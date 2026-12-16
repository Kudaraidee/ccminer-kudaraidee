// nebhash v2 attempts on CUDA from a table of per-sample gradients. The contract is in nebhash2_table_cuda.h.
//
// The gradient of an attempt is the sum of the gradients of its 16 samples, clipped afterwards, and the gradient of a
// sample depends on the model and on that sample only. For one model state the host evaluates every sample once with
// neb2_sample_grad of the C reference and uploads one row per sample. A row holds, per layer: every gradient entry of
// a convolution (8 or 16 bits, or 32 when a value does not fit), and for a linear layer its cout errors then its cin
// inputs, whose outer product is the gradient of the layer. One thread block evaluates one attempt: it gathers the
// factors of its 16 rows, transposed so that one entry of a linear layer is four dp4a, sums, clips, and hashes.
#include "nebhash2_table_cuda.h"
#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "nebhash2.h"
#include "cuda/blake3_device.cuh"

#ifndef THREADS
#define THREADS 128
#endif
#define CHUNK 65536u  // attempts per launch
// sm_6x: the launch shape (THREADS or 32 threads per attempt) is chosen per model. After each build, launches of at
// least TUNE_MIN attempts alternate the two shapes, timed after one warm-up, until each has TUNE_ATTEMPTS; the faster
// is kept. Both shapes give the same tickets, and the timed launches are real work.
#define TUNE_MIN 1024u
#define TUNE_ATTEMPTS 262144u
constexpr int combined_shapes[] = {32, 64, THREADS};
constexpr int combined_shape_count = sizeof(combined_shapes) / sizeof(combined_shapes[0]);
constexpr int combined_samples = 5;

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

#define QR(a, b, c, d) \
  x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12); \
  x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8);  x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7);

static __device__ void chacha8_block(const uint32_t key[8], uint32_t out[16], uint32_t counter) {
  uint32_t s[16], x[16];
  s[0] = 0x61707865u; s[1] = 0x3320646eu; s[2] = 0x79622d32u; s[3] = 0x6b206574u;
  for (int i = 0; i < 8; i++) s[4 + i] = key[i];
  s[12] = counter; s[13] = 0; s[14] = 0; s[15] = 0;
  for (int i = 0; i < 16; i++) x[i] = s[i];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15)
    QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14)
  }
  for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

enum { NARROW = 0, WIDE = 1, LINEAR = 2, NARROW8 = 3 };

// The layout of a row and of the shared memory of a block.
struct TPlan {
  int nlayers;
  int kind[NEB2_MAX_LAYERS], nw[NEB2_MAX_LAYERS], cin[NEB2_MAX_LAYERS], cout[NEB2_MAX_LAYERS];
  int at[NEB2_MAX_LAYERS];                             // offset of the layer in a row
  int sh_d[NEB2_MAX_LAYERS], sh_in[NEB2_MAX_LAYERS];   // linear: error words in shared; sh_in is unused (rows are reloaded)
  int row, shared_words;
  uint32_t linear_zero[8];
  // conv layers: blk = weights per output channel; am = offset of the layer's channel-activity word in a row (bit o:
  // some weight of output channel o has a non-zero gradient for this sample), -1 when cout > 32 (no mask)
  int blk[NEB2_MAX_LAYERS], am[NEB2_MAX_LAYERS];
};
static __device__ __constant__ TPlan P;

#ifdef NEB_NEGATIVE_CONTROL_TABLE_CLIP
#define CLIPV (NEB_CLIP - 1)  // wrong on purpose: the check must fail
#else
#define CLIPV NEB_CLIP
#endif

__device__ __forceinline__ uint32_t warp_sum(uint32_t v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);
#else
  for (int off = 16; off; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
#endif
}

__global__ void header_prefix(const uint32_t *header, uint32_t *cv, bool rebuild) {
  if (rebuild) {
    uint32_t first[16];
    for (int i = 0; i < 16; i++) first[i] = header[i];
    blake3_compress(blake3_iv(), first, 0, 64, BLAKE3_CHUNK_START, cv);
  }
  // Only column 1 of round zero depends on the nonce (message word 3).
  uint32_t s[16] = {};
  for (int i = 0; i < 8; ++i) s[i] = cv[i];
  for (int i = 0; i < 4; ++i) s[8 + i] = blake3_iv()[i];
  s[14] = 16;
  s[15] = BLAKE3_CHUNK_END | BLAKE3_ROOT;
  blake3_g(s, 0, 4, 8, 12, header[16], header[17]);
  blake3_g(s, 2, 6, 10, 14, 0, 0);
  blake3_g(s, 3, 7, 11, 15, 0, 0);
  for (int i = 0; i < 16; ++i) cv[8 + i] = s[i];
}

static __device__ __forceinline__ void nonce_key(const uint32_t *header, const uint32_t *cv,
                                                 uint32_t nonce, uint32_t *key) {
  uint32_t m[16] = {__ldg(header + 16), __ldg(header + 17), __ldg(header + 18), nonce};
  uint32_t s[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) s[i] = __ldg(cv + 8 + i);
  blake3_g(s, 1, 5, 9, 13, m[2], nonce);
  blake3_g(s, 0, 5, 10, 15, 0, 0);
  blake3_g(s, 1, 6, 11, 12, 0, 0);
  blake3_g(s, 2, 7, 8, 13, 0, 0);
  blake3_g(s, 3, 4, 9, 14, 0, 0);
  const int perm[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
#pragma unroll
  for (int r = 1; r < 7; ++r) {
    uint32_t tmp[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) tmp[i] = m[perm[i]];
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = tmp[i];
    blake3_round(s, m);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = s[i] ^ s[i + 8];
}

// One linear layer of an attempt (NT = threads per block). With FIXED (cin % 8 == 0; NT % 8 == 0), every entry f = o * cin + q of
// this thread has f & 7 == q & 7 == tid & 7, so it adds into ONE lane: a plain accumulator replaces the runtime-indexed
// lane[f & 7], which ptxas turned into an 8-way compare + predicated read and write per entry. Sums are mod 2^32, so
// the order of the additions does not change the ticket. !FIXED keeps the per-entry lane index.
static_assert(THREADS % 8 == 0, "the fixed lane index needs THREADS % 8 == 0");  // NT: 128 or 32
template <int NT, bool FIXED>
__device__ __forceinline__ void linear_layer(const uint8_t *__restrict__ rows, const uint32_t *rb, const int32_t *S,
                                             const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t base, uint32_t *lane) {
  if (!nact) return;
  const int cin = plan.cin[i];
  const int xat = plan.at[i] + plan.cout[i];
  uint32_t acc = 0;
  for (int q = tid; q < cin; q += NT) {
    int32_t x[4];
    for (int w = 0; w < 4; w++) {
      uint32_t v = 0;
      for (int b = 0; b < 4; b++)
        v |= (uint32_t)__ldg(&rows[rb[4 * w + b] + xat + q]) << (8 * b);
      x[w] = (int32_t)v;
    }
    for (int j = 0; j < nact; j++) {
      const int o = act[j];
      const int32_t *d = S + plan.sh_d[i] + 4 * o;
      int G = 0;
      G = __dp4a(d[0], x[0], G);
      G = __dp4a(d[1], x[1], G);
      G = __dp4a(d[2], x[2], G);
      G = __dp4a(d[3], x[3], G);
      const uint32_t f = (uint32_t)(o * cin + q);
      const int cg = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
      const uint32_t v = ((uint32_t)cg ^ (f + base)) - (f + base);
      if (FIXED) acc += v; else lane[f & 7] += v;
    }
  }
  if (FIXED) lane[tid & 7] += acc;
}

// Linear layer, two inputs per thread (needs cin % 8 == 0 and an even xat): one 16-bit load per sample brings
// x[q] and x[q+1] of that sample, so 16 loads serve two input columns instead of 32 byte loads. Bytes of four
// samples are transposed with PRMT into the sample-packed words the dp4a takes (byte k = sample 4w + k), exactly the
// words the byte-load path builds. Lane of every entry: q & 7 = (2 * tid + j) & 7, two fixed accumulators.
template <int NT>
__device__ __forceinline__ void linear_layer_pairs(const uint8_t *__restrict__ rows, const uint32_t *rb, const int32_t *S,
                                                   const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t base, uint32_t *lane) {
  if (!nact) return;
  const int cin = plan.cin[i];
  const int xat = plan.at[i] + plan.cout[i];
  uint32_t acc0 = 0, acc1 = 0;
  for (int q = 2 * tid; q < cin; q += 2 * NT) {
    int32_t x0[4], x1[4];
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const uint32_t a = __ldg((const unsigned short *)(rows + rb[4 * w + 0] + xat + q));
      const uint32_t b = __ldg((const unsigned short *)(rows + rb[4 * w + 1] + xat + q));
      const uint32_t c = __ldg((const unsigned short *)(rows + rb[4 * w + 2] + xat + q));
      const uint32_t d = __ldg((const unsigned short *)(rows + rb[4 * w + 3] + xat + q));
      const uint32_t t01 = a | (b << 16), t23 = c | (d << 16);  // bytes: s0q s0q1 s1q s1q1 | s2q s2q1 s3q s3q1
      x0[w] = (int32_t)__byte_perm(t01, t23, 0x6420);
      x1[w] = (int32_t)__byte_perm(t01, t23, 0x7531);
    }
    for (int j = 0; j < nact; j++) {
      const int o = act[j];
      const int32_t *d = S + plan.sh_d[i] + 4 * o;
      const int32_t d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
      int G0 = __dp4a(d0, x0[0], 0), G1 = __dp4a(d0, x1[0], 0);
      G0 = __dp4a(d1, x0[1], G0); G1 = __dp4a(d1, x1[1], G1);
      G0 = __dp4a(d2, x0[2], G0); G1 = __dp4a(d2, x1[2], G1);
      G0 = __dp4a(d3, x0[3], G0); G1 = __dp4a(d3, x1[3], G1);
      const uint32_t f0 = (uint32_t)(o * cin + q), f1 = f0 + 1;
      const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
      const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
      acc0 += ((uint32_t)c0 ^ (f0 + base)) - (f0 + base);
      acc1 += ((uint32_t)c1 ^ (f1 + base)) - (f1 + base);
    }
  }
  lane[(2 * tid) & 7] += acc0;
  lane[(2 * tid + 1) & 7] += acc1;
}

// For two to four active draws, one packed error word is sufficient for each output.
static __device__ __forceinline__ void linear_layer_few(const uint8_t *rows, const uint32_t *rb, const int32_t *S,
    const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t base, uint32_t *lane) {
  if (!nact) return;
  const int cin = plan.cin[i], xat = plan.at[i] + plan.cout[i];
  uint32_t acc0 = 0, acc1 = 0;
  for (int q = 2 * tid; q < cin; q += 64) {
    const uint32_t a = __ldg((const uint16_t *)(rows + rb[0] + xat + q));
    const uint32_t b = __ldg((const uint16_t *)(rows + rb[1] + xat + q));
    const uint32_t c = __ldg((const uint16_t *)(rows + rb[2] + xat + q));
    const uint32_t d = __ldg((const uint16_t *)(rows + rb[3] + xat + q));
    const uint32_t ab = a | (b << 16), cd = c | (d << 16);
    const int x0 = (int)__byte_perm(ab, cd, 0x6420), x1 = (int)__byte_perm(ab, cd, 0x7531);
    for (int j = 0; j < nact; ++j) {
      const int o = act[j], errors = S[plan.sh_d[i] + 4 * o];
      const int g0 = __dp4a(errors, x0, 0), g1 = __dp4a(errors, x1, 0);
      const int c0 = g0 < -CLIPV ? -CLIPV : (g0 > CLIPV ? CLIPV : g0);
      const int c1 = g1 < -CLIPV ? -CLIPV : (g1 > CLIPV ? CLIPV : g1);
      const uint32_t salt = (uint32_t)(o * cin + q) + base;
      acc0 += ((uint32_t)c0 ^ salt) - salt;
      acc1 += ((uint32_t)c1 ^ (salt + 1)) - (salt + 1);
    }
  }
  lane[(2 * tid) & 7] += acc0;
  lane[(2 * tid + 1) & 7] += acc1;
}

// Four aligned input columns for the compact 2–4 draw path.
static __device__ __forceinline__ void linear_layer_few_quads(const uint8_t *rows, const uint32_t *rb,
    const int32_t *S, const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t base, uint32_t *lane) {
  if (!nact) return;
  const int cin = plan.cin[i], xat = plan.at[i] + plan.cout[i];
  uint32_t acc[4] = {};
  for (int q = 4 * tid; q < cin; q += 128) {
    const uint32_t a = __ldg(reinterpret_cast<const uint32_t *>(rows + rb[0] + xat + q));
    const uint32_t b = __ldg(reinterpret_cast<const uint32_t *>(rows + rb[1] + xat + q));
    const uint32_t c = __ldg(reinterpret_cast<const uint32_t *>(rows + rb[2] + xat + q));
    const uint32_t d = __ldg(reinterpret_cast<const uint32_t *>(rows + rb[3] + xat + q));
    const uint32_t lo01 = __byte_perm(a, b, 0x5140), lo23 = __byte_perm(c, d, 0x5140);
    const uint32_t hi01 = __byte_perm(a, b, 0x7362), hi23 = __byte_perm(c, d, 0x7362);
    const int x[4] = {
        (int)__byte_perm(lo01, lo23, 0x5410), (int)__byte_perm(lo01, lo23, 0x7632),
        (int)__byte_perm(hi01, hi23, 0x5410), (int)__byte_perm(hi01, hi23, 0x7632)};
    for (int j = 0; j < nact; ++j) {
      const int o = act[j], errors = S[plan.sh_d[i] + 4 * o];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int g = __dp4a(errors, x[k], 0);
        const int clipped = g < -CLIPV ? -CLIPV : (g > CLIPV ? CLIPV : g);
        const uint32_t salt = (uint32_t)(o * cin + q + k) + base;
        acc[k] += ((uint32_t)clipped ^ salt) - salt;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) lane[(4 * tid + k) & 7] += acc[k];
}

// Launch bounds: sm_6x runs 8 blocks of 128 threads per SM (64 registers; this file is built without --maxrregcount,
// see the build rules) or 32 blocks of 32; sm_75 and newer keep the plain bound.
#ifndef NEB_SM6X_MINB
#define NEB_SM6X_MINB 8
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define NEB_TABLE_BOUNDS __launch_bounds__(NT, NT == 32 ? 32 : NT == 64 ? 16 : NEB_SM6X_MINB)
#else
#define NEB_TABLE_BOUNDS __launch_bounds__(NT)
#endif
struct CombinedDraws {
  uint32_t offset, few_mask, key[8], indices[NEB_NB];
};

// Rows are indexed by the unordered pair of active ranks, including repeats.
// Fill unused draws with a known zero-gradient sample, then run the normal
// table kernel so clipping happens AFTER adding the two gradients.
static __host__ __device__ inline uint32_t triangle(uint32_t x) { return x * (x + 1) / 2; }
// Number of multisets of size three drawn from x ranks (x <= 680).
static __host__ __device__ inline uint32_t triples(uint32_t x) { return x * (x + 1) * (x + 2) / 6; }

__global__ void pair_draws(CombinedDraws *queue, const uint32_t *active, uint32_t zero,
                           uint32_t start, uint32_t count, bool triple = false) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  uint32_t p = start + i;
  uint32_t third = zero;
  if (triple) {
    uint32_t z = 0;
#pragma unroll
    for (uint32_t step = 512; step; step >>= 1)
      if (triples(z + step) <= p) z += step;
    third = active[z];
    p -= triples(z);
  }
  uint32_t high = (uint32_t)((sqrtf(8.f * p + 1.f) - 1.f) * 0.5f);
  if (triangle(high) > p) --high;
  if (triangle(high + 1) <= p) ++high;
  CombinedDraws &q = queue[i];
  q.offset = start + i;
  q.few_mask = triple ? 7 : 3;
  for (int j = 0; j < 8; ++j) q.key[j] = 0;
  q.indices[0] = active[high];
  q.indices[1] = active[p - triangle(high)];
  q.indices[2] = third;
  for (int j = 3; j < NEB_NB; ++j) q.indices[j] = zero;
}

constexpr uint32_t sparse_chunk = 1u << 16;
struct SparseDraws {
  uint16_t offset, few_mask;  // Chunk-relative nonce and mask of the 16 draws.
  uint32_t other_sample, key[8], indices[NEB_NB];
};

// Table modes 1 and 2 write digest 0 and finish the combined ticket.
// Modes 3 and 4 walk model 0 and 1 respectively, with the other digest precomputed.
static __device__ __forceinline__ void load_combined_key(const uint4 *keys, uint32_t offset, uint32_t *key) {
  const uint4 lo = __ldg(keys + 2 * offset);
  const uint4 hi = __ldg(keys + 2 * offset + 1);
  key[0] = lo.x; key[1] = lo.y; key[2] = lo.z; key[3] = lo.w;
  key[4] = hi.x; key[5] = hi.y; key[6] = hi.z; key[7] = hi.w;
}

template <int Mode>
static __device__ __forceinline__ void finish_table_ticket(
    const uint32_t *lanes, const uint32_t *key, const uint32_t *bound, uint32_t *hits,
    uint32_t max_hits, uint32_t nonce, uint32_t offset, uint32_t *digests) {
  uint32_t blk[16], t[8];
  if (Mode == 1) {
    for (int i = 0; i < 8; ++i) digests[8 * offset + i] = lanes[i];
    return;
  }
  if (Mode >= 2) {
    uint32_t combined_cv[8];
    for (int i = 0; i < 8; ++i) {
      const uint32_t other = Mode >= 3 ? __ldg(digests + 8 * offset + i) : digests[8 * offset + i];
      blk[i] = Mode == 3 ? lanes[i] : other;
      blk[8 + i] = Mode == 3 ? other : lanes[i];
    }
    blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START, combined_cv);
    uint32_t tail[16] = {};
    for (int i = 0; i < 8; ++i) tail[i] = key[i];
    blake3_compress(combined_cv, tail, 0, 32, BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
  } else {
    for (int i = 0; i < 8; ++i) { blk[i] = lanes[i]; blk[8 + i] = key[i]; }
    blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
  }
  bool ok = true;
  for (int k = 7; k >= 0; k--) {
    if (t[k] != bound[k]) { ok = t[k] < bound[k]; break; }
  }
  if (ok) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) hits[1 + at] = nonce;
  }
}

// Complete inexpensive digests directly. Compact the remaining draws without a per-nonce atomic.
template <int Mode>
__global__ void classify_combined(const uint32_t *flags, const uint32_t *single, uint32_t n,
                                  const uint32_t *header, const uint32_t *cv, uint32_t start, uint32_t count,
                                  const uint32_t *bound, uint32_t *hits, uint32_t max_hits, uint32_t *digests,
                                  CombinedDraws *queue, uint32_t *queued) {
  const uint32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t key[8], indices[NEB_NB], sample = n, active = 0, draw_mask = 0;
  if (offset < count) {
    uint32_t tail[16] = { __ldg(header + 16), __ldg(header + 17), __ldg(header + 18), start + offset };
    uint32_t prefix[8], words[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) prefix[i] = __ldg(cv + i);
    blake3_compress(prefix, tail, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, key);
    chacha8_block(key, words, Mode == 2 ? 1 : 0);
#pragma unroll
    for (int i = 0; i < NEB_NB; ++i) {
      const uint32_t index = __umulhi(words[i], n);
      indices[i] = index;
      if ((__ldg(flags + (index >> 5)) >> (index & 31)) & 1u) {
        ++active;
        draw_mask |= 1u << i;
        sample = index;
      }
    }
  }

  const uint32_t mask = __ballot_sync(0xffffffffu, offset < count && active > 1);
  if (offset >= count) return;
  if (active <= 1) {
    uint32_t digest[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) digest[i] = __ldg(single + 8 * sample + i);
    finish_table_ticket<Mode>(digest, key, bound, hits, max_hits, start + offset, offset, digests);
  } else {
    const int leader = __ffs(mask) - 1;
    const int lane = threadIdx.x & 31;
    uint32_t base = lane == leader ? atomicAdd(queued, __popc(mask)) : 0;
    base = __shfl_sync(mask, base, leader);
    CombinedDraws &out = queue[base + __popc(mask & ((1u << lane) - 1))];
    out.offset = offset;
    out.few_mask = active <= 4 ? draw_mask : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) out.key[i] = key[i];
#pragma unroll
    for (int i = 0; i < NEB_NB; ++i) out.indices[i] = indices[i];
  }
}

// Select attempts with a precomputed digest for either model. Queue the key,
// draw indices, and short linear mask for the model that still needs a walk.
template <int Counter>
static __device__ __forceinline__ uint32_t sparse_draws(const uint32_t *key, const uint32_t *flags,
    uint32_t n, uint32_t &sample, uint32_t *indices) {
  uint32_t words[16], mask = 0;
  chacha8_block(key, words, Counter);
  sample = n;
#pragma unroll
  for (int i = 0; i < NEB_NB; ++i) {
    const uint32_t index = __umulhi(words[i], n);
    indices[i] = index;
    if ((__ldg(flags + (index >> 5)) >> (index & 31)) & 1u) {
      mask |= 1u << i;
      sample = index;
    }
  }
  return mask;
}

template <bool DirectOnly>
__global__ void __launch_bounds__(128) select_combined_sparse(
    const uint32_t *flags0, uint32_t *dig0, uint32_t n0,
    const uint32_t *flags1, const uint32_t *dig1, uint32_t n1,
    const uint32_t *header, const uint32_t *cv, uint32_t start, uint32_t count,
    const uint32_t *bound, uint32_t *hits, uint32_t max_hits,
    SparseDraws *queue_front, SparseDraws *queue_back, uint32_t *counts) {
  const uint32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t key[8], sample0 = n0, sample1 = n1;
  uint32_t indices0[NEB_NB], indices1[NEB_NB];
  uint32_t mask0 = 0, mask1 = 0;
  int active0 = 0, active1 = 0;
  if (offset < count) {
    nonce_key(header, cv, start + offset, key);
    mask0 = sparse_draws<0>(key, flags0, n0, sample0, indices0);
    mask1 = sparse_draws<1>(key, flags1, n1, sample1, indices1);
    active0 = __popc(mask0);
    active1 = __popc(mask1);
  }

  const bool walk0 = offset < count && active0 > 1 && active1 <= 1;
  const bool walk1 = offset < count && active1 > 1 && active0 <= 1;
  const bool direct = offset < count && active0 <= 1 && active1 <= 1;
  const uint32_t queue_mask0 = __ballot_sync(0xffffffffu, walk0);
  const uint32_t queue_mask1 = __ballot_sync(0xffffffffu, walk1);
  const uint32_t direct_mask = __ballot_sync(0xffffffffu, direct);
  const unsigned lane = threadIdx.x & 31;
  if (lane == 0 && direct_mask) atomicAdd(counts + (DirectOnly ? 0 : 2), (uint32_t)__popc(direct_mask));
  if (direct) {
    uint32_t digest[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) digest[i] = __ldg(dig1 + 8 * sample1 + i);
    finish_table_ticket<2>(digest, key, bound, hits, max_hits, start + offset, sample0, dig0);
  } else if (!DirectOnly && (walk0 || walk1)) {
    const uint32_t mask = walk0 ? queue_mask0 : queue_mask1;
    const unsigned leader = __ffs(mask) - 1;
    uint32_t base = lane == leader ? atomicAdd(counts + (walk0 ? 0 : 1), __popc(mask)) : 0u;
    base = __shfl_sync(mask, base, leader);
    const uint32_t position = base + __popc(mask & ((1u << lane) - 1));
    SparseDraws &out = walk0 ? *(queue_front + position) : *(queue_back - position);
#pragma unroll
    for (int i = 0; i < 8; ++i) out.key[i] = key[i];
#pragma unroll
    for (int i = 0; i < NEB_NB; ++i) out.indices[i] = walk0 ? indices0[i] : indices1[i];
    out.offset = offset;
    out.other_sample = walk0 ? sample1 : sample0;
    out.few_mask = walk0 ? (active0 <= 4 ? mask0 : 0u) : (active1 <= 4 ? mask1 : 0u);
  }
}

struct PairModel {
  const uint32_t *flags, *rank;
  uint32_t *single, *pairs;
  uint32_t n;
};

static __device__ __forceinline__ uint32_t *pair_lookup(PairModel m, const uint32_t *key, unsigned counter,
                                                         uint32_t *triple_table = nullptr) {
  uint32_t words[16], a = m.n, b = m.n, c = m.n, count = 0;
  chacha8_block(key, words, counter);
#pragma unroll
  for (int i = 0; i < NEB_NB; ++i) {
    const uint32_t id = __umulhi(words[i], m.n);
    const unsigned hit = (__ldg(m.flags + (id >> 5)) >> (id & 31)) & 1u;
    c = hit ? b : c;
    b = hit ? a : b;
    a = hit ? id : a;
    count += hit;
  }
  if (count > (triple_table ? 3u : 2u)) return nullptr;
  if (count < 2) return m.single + 8 * a;
  const uint32_t x = __ldg(m.rank + a), y = __ldg(m.rank + b);
  if (count == 3) {
    const uint32_t z = __ldg(m.rank + c);
    const uint32_t lo = min(min(x,y),z), hi = max(max(x,y),z);
    const uint32_t mid = x + y + z - lo - hi;
    return triple_table + 8 * (triples(hi) + triangle(mid) + lo);
  }
  return m.pairs + 8 * (triangle(max(x,y)) + min(x,y));
}

__global__ void __launch_bounds__(512) combined_pairs(
    PairModel dense, PairModel other, unsigned counter, const uint32_t *header,
    const uint32_t *cv, uint32_t start, uint32_t count, const uint32_t *bound,
    uint32_t *hits, uint32_t max_hits, uint32_t *evaluated) {
  const uint32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t key[8], *left = nullptr, *right = nullptr;
  if (offset < count) {
    nonce_key(header, cv, start + offset, key);
    // Reject the denser model first, but keep counters and digest order fixed.
    left = pair_lookup(dense, key, counter);
    if (left) right = pair_lookup(other, key, counter ^ 1u);
  }
  const uint32_t mask = __ballot_sync(0xffffffffu, right != nullptr);
  if (!(threadIdx.x & 31) && mask) atomicAdd(evaluated, __popc(mask));
  if (!right) return;
  uint32_t digest[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) digest[i] = __ldg((counter ? left : right) + i);
  finish_table_ticket<2>(digest, key, bound, hits, max_hits, start + offset, 0, counter ? right : left);
}

// Compact survivors of the dense model within each CTA. Each warp reserves
// one contiguous range; the second ChaCha block and final BLAKE3 run only in
// the packed warps. Keep the original nonce and model order for submission.
template <unsigned NT>
__global__ void __launch_bounds__(NT) compact_pairs(
    PairModel dense, PairModel other, unsigned counter, const uint32_t *header,
    const uint32_t *cv, uint32_t start, uint32_t count, const uint32_t *bound,
    uint32_t *hits, uint32_t max_hits, uint32_t *evaluated, uint32_t *triple_table) {
  __shared__ uint32_t keys[8][NT], nonces[NT], used;
  __shared__ uint32_t *digests[NT];
  const unsigned tid = threadIdx.x, lane = tid & 31;
  if (!tid) used = 0;
  uint32_t key[8], *left = nullptr;
  const uint32_t offset = blockIdx.x * compact_threads + tid;
  if (offset < count) {
    nonce_key(header, cv, start + offset, key);
    left = pair_lookup(dense, key, counter);
  }
  __syncthreads();
  const unsigned mask = __ballot_sync(0xffffffffu, left != nullptr);
  unsigned base = !lane && mask ? atomicAdd(&used, __popc(mask)) : 0;
  base = __shfl_sync(0xffffffffu, base, 0);
  if (left) {
    const unsigned pos = base + __popc(mask & ((1u << lane) - 1));
    nonces[pos] = start + offset;
    digests[pos] = left;
#pragma unroll
    for (int i = 0; i < 8; ++i) keys[i][pos] = key[i];
  }
  __syncthreads();
  if ((tid & ~31u) >= used) return;
  uint32_t *right = nullptr;
  if (tid < used) {
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = keys[i][tid];
    right = pair_lookup(other, key, counter ^ 1u, triple_table);
  }
  const unsigned done = __ballot_sync(0xffffffffu, right != nullptr);
  if (!lane && done) atomicAdd(evaluated, __popc(done));
  if (!right) return;
  left = digests[tid];
  uint32_t digest[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) digest[i] = __ldg((counter ? left : right) + i);
  finish_table_ticket<2>(digest, key, bound, hits, max_hits, nonces[tid], 0, counter ? right : left);
}

// Swap one bit of the sample and channel indices within each 16-lane group.
template <int Shift, uint32_t LowBits>
static __device__ __forceinline__ uint32_t transpose_activity_step(uint32_t bits, unsigned lane) {
  const uint32_t other = __shfl_xor_sync(0xffffffffu, bits, Shift);
  if (lane & Shift) return (bits & (LowBits << Shift)) | ((other >> Shift) & LowBits);
  return (bits & LowBits) | ((other & LowBits) << Shift);
}

template <int NT, int Mode = 0, bool DeviceQueue = false, bool ReuseKey = false,
          bool WideFewLoads = DeviceQueue>
__global__ void NEB_TABLE_BOUNDS table_kernel(const uint8_t *__restrict__ rows, uint32_t n,
                                                        const uint32_t *__restrict__ h0, uint32_t start,
                                                        const uint32_t *__restrict__ bound, uint32_t *hits,
                                                        uint32_t max_hits, const uint32_t *__restrict__ cv,
                                                        uint32_t *digests = nullptr, const TPlan *job_plan = nullptr,
                                                        const uint32_t *flags = nullptr, const uint32_t *single = nullptr,
                                                        const CombinedDraws *queue = nullptr, const uint32_t *queue_count = nullptr, uint32_t *keys = nullptr,
                                                        const SparseDraws *sparse_queue = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Linear cout is validated <= 32 in build(). Warp 0 can compact all
  // outputs while warp 1 transposes the convolution masks independently.
  constexpr bool BallotActive = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  constexpr bool BallotActive = NT == 32;
#else
  constexpr bool BallotActive = false;
#endif
  const TPlan &plan = Mode ? *job_plan : P;
  extern __shared__ int32_t S[];  // per linear layer: cout x 4 words of errors (inputs reloaded from rows)
  __shared__ uint32_t key[8], idx[NEB_NB], lanes[8], few_rows[4];
  __shared__ uint32_t wsum[8][NT / 32];
  __shared__ int active[NEB2_MAX_LAYERS][32], active_count[NEB2_MAX_LAYERS];
  // conv: bit b of cm[i][o] = sample b has a non-zero gradient in output channel o of layer i; a sample whose channel
  // is inactive contributes exact zeros to that channel's weights, so its loads are skipped
  __shared__ uint32_t cm[NEB2_MAX_LAYERS][32], smask[NEB2_MAX_LAYERS][NEB_NB];
  const int tid = threadIdx.x;
  const uint32_t end = DeviceQueue ? __ldg(queue_count) : blockIdx.x + 1;
  for (uint32_t work_index = blockIdx.x; work_index < end; work_index += gridDim.x) {
    const CombinedDraws *draws = Mode >= 1 && Mode <= 2 && queue ? queue + work_index : nullptr;
    const SparseDraws *sparse_draw = Mode == 3 ? sparse_queue + work_index
                                   : Mode == 4 ? sparse_queue - work_index : nullptr;
    const uint32_t offset = Mode >= 3 ? sparse_draw->offset : (draws ? draws->offset : work_index);
    const uint32_t nonce = start + offset;
    uint32_t few_mask = NT != 32 ? 0u : Mode >= 3 ? sparse_draw->few_mask : (draws ? draws->few_mask : 0u);
    int few_count = __popc(few_mask);
    if (tid < 8) lanes[tid] = 0;
    if (Mode >= 3 || draws) {
      const uint32_t *draw_key = Mode >= 3 ? sparse_draw->key : draws->key;
      const uint32_t *indices = Mode >= 3 ? sparse_draw->indices : draws->indices;
      if (tid < 8) key[tid] = draw_key[tid];
      if (tid < NEB_NB) idx[tid] = indices[tid];
      if (few_mask && tid < 4) {
        uint32_t selected = few_mask;
        for (int b = 0; b < tid && b < few_count - 1; ++b) selected &= selected - 1;
        few_rows[tid] = indices[__ffs(selected) - 1] * (uint32_t)plan.row;
      }
    } else if (tid == 0) {
      uint32_t k[8], u[16];
      if (ReuseKey && Mode == 2) {
        load_combined_key(reinterpret_cast<const uint4 *>(keys), offset, k);
      } else {
        uint32_t b1[16] = { h0[16], h0[17], h0[18], nonce };
        blake3_compress(cv, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
      }
      for (int i = 0; i < 8; i++) key[i] = k[i];
      chacha8_block(k, u, Mode == 2 ? 1 : 0);
      for (int j = 0; j < NEB_NB; j++) idx[j] = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
    }
    __syncthreads();
    if (ReuseKey && Mode == 1 && tid < 8) keys[8 * offset + tid] = key[tid];
    // A single active draw has the same digest as that row on its own.
    // Attempts with more active draws still take the full table path.
    if (Mode >= 1 && Mode <= 2 && NT == 32 && flags) {
      bool active_draw = false;
      if (tid < NEB_NB) {
        const uint32_t sample = idx[tid];
        active_draw = (__ldg(flags + (sample >> 5)) >> (sample & 31)) & 1u;
      }
      const uint32_t mask = __ballot_sync(0xffffffffu, active_draw);
      if ((mask & (mask - 1)) == 0) {
        if (tid == 0) {
          const uint32_t sample = mask ? idx[__ffs(mask) - 1] : n;
#pragma unroll
          for (int i = 0; i < 8; ++i) lanes[i] = __ldg(single + 8 * sample + i);
          finish_table_ticket<Mode>(lanes, key, bound, hits, max_hits, nonce, offset, digests);
        }
        return;
      }
      if (ReuseKey && Mode == 2) {
        const int count = __popc(mask);
        if (count <= 4) {
          few_mask = mask;
          few_count = count;
          if (tid < 4) {
            uint32_t selected = mask;
            for (int b = 0; b < tid && b < count - 1; ++b) selected &= selected - 1;
            few_rows[tid] = idx[__ffs(selected) - 1] * (uint32_t)plan.row;
          }
          __syncwarp();
        }
      }
    }
    // Row offsets fit in 32 bits for the official dataset (build() rejects a
    // larger table), which avoids a 64-bit multiply on every row byte load.
    uint32_t rb[NEB_NB];
#pragma unroll
    for (int b = 0; b < NEB_NB; b++) rb[b] = idx[b] * (uint32_t)plan.row;
    // Only the cout error words are staged; the cin input words are loaded once per input element and reused across
    // all outputs, so shared memory stays small. Lane sums are mod 2^32, so the loop order does not matter.
    for (int i = 0; i < plan.nlayers; i++) {
      if (plan.kind[i] != LINEAR) continue;
      const bool compact = few_mask && (plan.cin[i] & 7) == 0 && ((plan.at[i] + plan.cout[i]) & 1) == 0;
      bool used = false;
      for (int o = tid; o < plan.cout[i]; o += NT) {
        if (compact) {
          uint32_t packed = 0;
#pragma unroll
          for (int b = 0; b < 4; ++b)
            if (b < few_count) packed |= (uint32_t)__ldg(rows + few_rows[b] + plan.at[i] + o) << (8 * b);
          int32_t *s = S + plan.sh_d[i] + 4 * o;
          s[0] = (int32_t)packed;
          s[1] = s[2] = s[3] = 0;
          if (BallotActive) used = packed != 0;
          continue;
        }
        for (int w = 0; w < 4; w++) {
          uint32_t v = 0;
          for (int b = 0; b < 4; b++)
            v |= (uint32_t)__ldg(&rows[rb[4 * w + b] + plan.at[i] + o]) << (8 * b);
          S[plan.sh_d[i] + 4 * o + w] = (int32_t)v;
          if (BallotActive) used |= v != 0;
        }
      }
      // The lanes that packed the errors already know which outputs are active.
      if (BallotActive && tid < 32) {
        const uint32_t mask = __ballot_sync(0xffffffffu, used);
        if (used) active[i][__popc(mask & ((1u << tid) - 1))] = tid;
        if (tid == 0) active_count[i] = __popc(mask);
      }
    }
    if (!BallotActive && NT != 32 && tid < NEB_NB)
      for (int i = 0; i < plan.nlayers; i++)
        if (plan.kind[i] != LINEAR && plan.am[i] >= 0)
          smask[i][tid] = __ldg((const uint32_t *)(rows + idx[tid] * (uint32_t)plan.row + plan.am[i]));
    if (!BallotActive) __syncthreads();
    if (!BallotActive && tid < plan.nlayers && plan.kind[tid] == LINEAR) {
      int count = 0;
      for (int o = 0; o < plan.cout[tid]; o++) {
        const int32_t *d = S + plan.sh_d[tid] + 4 * o;
        if ((d[0] | d[1] | d[2] | d[3]) != 0) active[tid][count++] = o;
      }
      active_count[tid] = count;
    }
    // One warp transposes 16 sample masks into up to 32 channel masks.
    if (NT == 32 || (BallotActive && tid / 32 == 1)) {
      static_assert(NEB_NB == 16, "channel masks transpose 16 sample positions");
      const unsigned sample = tid & 15;
      const unsigned first_channel = tid & 16;
      for (int i = 0; i < plan.nlayers; ++i) {
        if (plan.kind[i] == LINEAR || plan.am[i] < 0) continue;
        uint32_t bits = __ldg(reinterpret_cast<const uint32_t *>(rows + idx[sample] * (uint32_t)plan.row + plan.am[i]));
        bits = (bits >> first_channel) & 0xffffu;
        bits = transpose_activity_step<1, 0x5555u>(bits, sample);
        bits = transpose_activity_step<2, 0x3333u>(bits, sample);
        bits = transpose_activity_step<4, 0x0f0fu>(bits, sample);
        bits = transpose_activity_step<8, 0x00ffu>(bits, sample);
        const int channel = tid & 31;
        if (channel < plan.cout[i]) cm[i][channel] = bits;
      }
    } else if (!BallotActive && tid >= 32) {
      const int o = tid - 32;
      for (int i = 0; i < plan.nlayers; i++) {
        if (plan.kind[i] == LINEAR || plan.am[i] < 0 || o >= plan.cout[i]) continue;
        uint32_t m = 0;
#pragma unroll
        for (int b = 0; b < NEB_NB; b++) m |= ((smask[i][b] >> o) & 1u) << b;
        cm[i][o] = m;
      }
    }
    __syncthreads();
    uint32_t lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < plan.nlayers; i++) {
      const uint32_t base = 7919u * (uint32_t)(i + 1);
      if (plan.kind[i] == LINEAR) {
        if ((plan.cin[i] & 7) == 0 && ((plan.at[i] + plan.cout[i]) & 1) == 0) {
          if ((WideFewLoads || (ReuseKey && Mode == 2)) && few_mask && ((plan.at[i] + plan.cout[i]) & 3) == 0)
            linear_layer_few_quads(rows, few_rows, S, plan, i, tid, active[i], active_count[i], base, lane);
          else if (few_mask)
            linear_layer_few(rows, few_rows, S, plan, i, tid, active[i], active_count[i], base, lane);
          else linear_layer_pairs<NT>(rows, rb, S, plan, i, tid, active[i], active_count[i], base, lane);
        }
        else if ((plan.cin[i] & 7) == 0)
          linear_layer<NT, true>(rows, rb, S, plan, i, tid, active[i], active_count[i], base, lane);
        else
          linear_layer<NT, false>(rows, rb, S, plan, i, tid, active[i], active_count[i], base, lane);
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        if (plan.kind[i] == NARROW && plan.am[i] >= 0 && plan.blk[i] == 40) {
          // KEP1: three 10-lane groups per warp. Each lane sums four
          // consecutive factors, keeping the channel mask and sample order.
          const int ln = tid & 31;
          const int group = ln / 10, local = ln % 10;
          uint32_t acc[4] = {};
          if (group < 3) {
            for (int o = 3 * (tid >> 5) + group; o < plan.cout[i]; o += 3 * (NT / 32)) {
              const int f = 40 * o + 4 * local;
              const uint8_t *rp = rows + plan.at[i] + 2 * f;
              int sum[4] = {};
              uint32_t mask = cm[i][o];
              while (mask) {
                const int sample = __ffs(mask) - 1;
                mask &= mask - 1;
                const uint2 value = __ldg(reinterpret_cast<const uint2 *>(rp + idx[sample] * (uint32_t)plan.row));
                sum[0] += (int16_t)(value.x & 0xffffu);
                sum[1] += (int)value.x >> 16;
                sum[2] += (int16_t)(value.y & 0xffffu);
                sum[3] += (int)value.y >> 16;
              }
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int clipped = sum[j] < -CLIPV ? -CLIPV : (sum[j] > CLIPV ? CLIPV : sum[j]);
                acc[j] += (uint32_t)clipped ^ ((uint32_t)(f + j) + base);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) lane[(4 * local + j) & 7] += acc[j];
        } else if (plan.kind[i] == NARROW && plan.am[i] >= 0 && (plan.blk[i] & 7) == 0 && plan.blk[i] <= 64) {
          // Pascal: one warp per channel, lane ln holds entries f, f + 1 (f = o * blk + 2 * ln), one 32-bit load per
          // sample active in the channel.
          const int ln = tid & 31, half = plan.blk[i] >> 1;
          uint32_t acc0 = 0, acc1 = 0;
          if (ln < half) {
            for (int o = tid >> 5; o < plan.cout[i]; o += NT / 32) {
              const int f = o * plan.blk[i] + 2 * ln;
              const uint8_t *rp = rows + plan.at[i] + 2 * f;
              int G0 = 0, G1 = 0;
              uint32_t m = cm[i][o];
              while (m) {
                int bb[4];
#pragma unroll
                for (int u = 0; u < 4; u++) { bb[u] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
                uint32_t v[4];
#pragma unroll
                for (int u = 0; u < 4; u++)
                  v[u] = bb[u] >= 0 ? __ldg((const uint32_t *)(rp + idx[bb[u]] * (uint32_t)plan.row)) : 0u;
#pragma unroll
                for (int u = 0; u < 4; u++) { G0 += (int)(int16_t)(v[u] & 0xffffu); G1 += (int)v[u] >> 16; }
              }
              const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
              const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
              acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
              acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
            }
          }
          lane[(2 * ln) & 7] += acc0;
          lane[(2 * ln + 1) & 7] += acc1;
        } else
#else
        if (plan.kind[i] == NARROW && plan.am[i] >= 0 && (plan.blk[i] & 7) == 0 && plan.blk[i] <= 128) {
          // A sample whose output channel o is inactive (no non-zero gradient in the channel's blk weights) adds exact
          // zeros there, so each channel loads only the samples active in it (cm[i][o]). A channel is blk / 4 lanes of
          // one 64-bit load each (entries f .. f + 3, f = o * blk + 4 * l), and a warp takes 32 / (blk / 4) channels
          // side by side. blk % 8 == 0 keeps the lanes (4 * l + j) & 7 fixed per thread.
          const int ln = tid & 31, q = plan.blk[i] >> 2, groups = 32 / q;
          const int g = ln / q, l = ln - g * q;
          uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
          if (g < groups) {
            for (int o = (tid >> 5) * groups + g; o < plan.cout[i]; o += (NT / 32) * groups) {
              const int f = o * plan.blk[i] + 4 * l;
              const uint8_t *rp = rows + plan.at[i] + 2 * f;
              int G0 = 0, G1 = 0, G2 = 0, G3 = 0;
              uint32_t m = cm[i][o];
              while (m) {
                int bb[4];
#pragma unroll
                for (int u = 0; u < 4; u++) { bb[u] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
                uint2 v[4];
#pragma unroll
                for (int u = 0; u < 4; u++)
                  v[u] = bb[u] >= 0 ? __ldg((const uint2 *)(rp + idx[bb[u]] * (uint32_t)plan.row)) : make_uint2(0u, 0u);
#pragma unroll
                for (int u = 0; u < 4; u++) {
                  G0 += (int)(int16_t)(v[u].x & 0xffffu);
                  G1 += (int)v[u].x >> 16;
                  G2 += (int)(int16_t)(v[u].y & 0xffffu);
                  G3 += (int)v[u].y >> 16;
                }
              }
              const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
              const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
              const int c2 = G2 < -CLIPV ? -CLIPV : (G2 > CLIPV ? CLIPV : G2);
              const int c3 = G3 < -CLIPV ? -CLIPV : (G3 > CLIPV ? CLIPV : G3);
              acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
              acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
              acc2 += (uint32_t)c2 ^ ((uint32_t)(f + 2) + base);
              acc3 += (uint32_t)c3 ^ ((uint32_t)(f + 3) + base);
            }
          }
          lane[(4 * l) & 7] += acc0;
          lane[(4 * l + 1) & 7] += acc1;
          lane[(4 * l + 2) & 7] += acc2;
          lane[(4 * l + 3) & 7] += acc3;
        } else
#endif
        if (plan.kind[i] == NARROW8) {
          // Four consecutive int8 factors occupy one aligned word. Transpose the
          // bytes of four rows so each resulting word holds one factor from four
          // samples, then dp4a sums those four samples with no 16-bit truncation.
          uint32_t acc4[4] = {0, 0, 0, 0};  // lane (4 * tid + j) & 7, fixed per thread and j
          for (int f0 = 4 * tid; f0 < plan.nw[i]; f0 += 4 * NT) {
            int G0 = 0, G1 = 0, G2 = 0, G3 = 0;
#pragma unroll
            for (int r = 0; r < NEB_NB; r += 4) {
              const uint32_t p0 = __ldg((const uint32_t *)(rows + rb[r + 0] + plan.at[i] + f0));
              const uint32_t p1 = __ldg((const uint32_t *)(rows + rb[r + 1] + plan.at[i] + f0));
              const uint32_t p2 = __ldg((const uint32_t *)(rows + rb[r + 2] + plan.at[i] + f0));
              const uint32_t p3 = __ldg((const uint32_t *)(rows + rb[r + 3] + plan.at[i] + f0));
              const uint32_t t0 = (p0 & 0xffu) | ((p1 & 0xffu) << 8) | ((p2 & 0xffu) << 16) | ((p3 & 0xffu) << 24);
              const uint32_t t1 = ((p0 >> 8) & 0xffu) | (((p1 >> 8) & 0xffu) << 8) | (((p2 >> 8) & 0xffu) << 16) | (((p3 >> 8) & 0xffu) << 24);
              const uint32_t t2 = ((p0 >> 16) & 0xffu) | (((p1 >> 16) & 0xffu) << 8) | (((p2 >> 16) & 0xffu) << 16) | (((p3 >> 16) & 0xffu) << 24);
              const uint32_t t3 = ((p0 >> 24) & 0xffu) | (((p1 >> 24) & 0xffu) << 8) | (((p2 >> 24) & 0xffu) << 16) | (((p3 >> 24) & 0xffu) << 24);
              G0 = __dp4a((int)t0, (int)0x01010101, G0);
              G1 = __dp4a((int)t1, (int)0x01010101, G1);
              G2 = __dp4a((int)t2, (int)0x01010101, G2);
              G3 = __dp4a((int)t3, (int)0x01010101, G3);
            }
            const int G[4] = {G0, G1, G2, G3};
#pragma unroll
            for (int j = 0; j < 4; j++) {
              const int f = f0 + j;
              if (f >= plan.nw[i]) break;
              const int cg = G[j] < -CLIPV ? -CLIPV : (G[j] > CLIPV ? CLIPV : G[j]);
              acc4[j] += (uint32_t)cg ^ ((uint32_t)f + base);
            }
          }
#pragma unroll
          for (int j = 0; j < 4; j++) lane[(4 * tid + j) & 7] += acc4[j];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
          // quads on Pascal only (slower than the pairs below on sm_86)
        } else if (plan.kind[i] == NARROW && (plan.nw[i] & 3) == 0) {
          // int16 factors in quads: one 64-bit load per sample brings f .. f+3 (layers and rows are 8-byte aligned,
          // 2 * f is a multiple of 8), a quarter of the loads of the per-factor gather. Sums stay 32-bit (exact).
          // f = 4 * tid + 4 * NT * k, so the lanes are (4 * tid + j) & 7: four fixed accumulators.
          uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
          for (int f = 4 * tid; f < plan.nw[i]; f += 4 * NT) {
            int G0 = 0, G1 = 0, G2 = 0, G3 = 0;
#pragma unroll
            for (int b = 0; b < NEB_NB; b++) {
              const uint2 v = __ldg((const uint2 *)(rows + rb[b] + plan.at[i] + 2 * f));
              G0 += (int)(int16_t)(v.x & 0xffffu);
              G1 += (int)v.x >> 16;
              G2 += (int)(int16_t)(v.y & 0xffffu);
              G3 += (int)v.y >> 16;
            }
            const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
            const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
            const int c2 = G2 < -CLIPV ? -CLIPV : (G2 > CLIPV ? CLIPV : G2);
            const int c3 = G3 < -CLIPV ? -CLIPV : (G3 > CLIPV ? CLIPV : G3);
            acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
            acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
            acc2 += (uint32_t)c2 ^ ((uint32_t)(f + 2) + base);
            acc3 += (uint32_t)c3 ^ ((uint32_t)(f + 3) + base);
          }
          lane[(4 * tid) & 7] += acc0;
          lane[(4 * tid + 1) & 7] += acc1;
          lane[(4 * tid + 2) & 7] += acc2;
          lane[(4 * tid + 3) & 7] += acc3;
#endif
        } else if (plan.kind[i] == NARROW && (plan.nw[i] & 1) == 0) {
          // int16 factors in pairs: one 32-bit load per sample brings entries f and f+1 (low / high half; at, the
          // row size and 2 * f are multiples of 4), halving the loads of the gather. Sums stay 32-bit, so they are
          // exact. f = 2 * tid + 2 * NT * k, so the lanes are (2 * tid + j) & 7: two fixed accumulators.
          uint32_t acc0 = 0, acc1 = 0;
          for (int f = 2 * tid; f < plan.nw[i]; f += 2 * NT) {
            int G0 = 0, G1 = 0;
#pragma unroll
            for (int b = 0; b < NEB_NB; b++) {
              const uint32_t v = __ldg((const uint32_t *)(rows + rb[b] + plan.at[i] + 2 * f));
              G0 += (int)(int16_t)(v & 0xffffu);
              G1 += (int)v >> 16;
            }
            const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
            const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
            acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
            acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
          }
          lane[(2 * tid) & 7] += acc0;
          lane[(2 * tid + 1) & 7] += acc1;
        } else {
          uint32_t acc = 0;  // lane tid & 7 for every f of this thread
          for (int f = tid; f < plan.nw[i]; f += NT) {
            int G = 0;
            if (plan.kind[i] == NARROW) {
              for (int b = 0; b < NEB_NB; b++) G += __ldg((const int16_t *)(rows + rb[b] + plan.at[i] + 2 * f));
            } else {
              for (int b = 0; b < NEB_NB; b++) G += __ldg((const int32_t *)(rows + rb[b] + plan.at[i] + 4 * f));
            }
            const int cg = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
            acc += (uint32_t)cg ^ ((uint32_t)f + base);
          }
          lane[tid & 7] += acc;
        }
      }
    }
    // One reduction per warp instead of 256 shared-memory atomics per lane.
    // Addition is modulo 2^32, so changing the accumulation order is safe.
    {
      const int warp = tid >> 5;
      for (int k = 0; k < 8; k++) {
        const uint32_t v = warp_sum(lane[k]);
        if (!(tid & 31)) wsum[k][warp] = v;
      }
      __syncthreads();
      if (tid < 8) {
        uint32_t v = 0;
#pragma unroll
        for (int w = 0; w < NT / 32; w++) v += wsum[tid][w];
        lanes[tid] = v + plan.linear_zero[tid];
      }
      if (warp == 0) __syncwarp();
    }
    if (tid == 0)
      finish_table_ticket<Mode>(lanes, key, bound, hits, max_hits, nonce,
                                Mode >= 3 ? sparse_draw->other_sample : offset, digests);
    // All lanes must finish reading shared data before the next queued item.
    if (DeviceQueue) __syncthreads();
  }
}

// Sparse scan. Many samples of a trained model have an all-zero gradient, and a zero entry adds the constant
// 0 ^ (f + base) to the digest, so the digest of an attempt depends only on its active draws (samples with a non-zero
// gradient). With none it is the zero digest dig[n], with one it is that sample's own digest dig[s], both built with
// the table. Every evaluated attempt has the same chance (the ticket is a BLAKE3 of digest and key), so this kernel
// evaluates only the attempts with at most one active draw: one thread per nonce, key + ChaCha8 + 16 bitmap lookups,
// one more BLAKE3 when selected. evald counts the evaluated attempts. DUMP writes nonce and ticket of every selected
// attempt instead of comparing (self-test).
template <bool DUMP>
__global__ void __launch_bounds__(256) sparse_kernel(const uint32_t *__restrict__ flags, const uint32_t *__restrict__ dig,
                                                     uint32_t n, const uint32_t *__restrict__ h0, uint32_t start,
                                                     uint32_t count, const uint32_t *__restrict__ bound, uint32_t *hits,
                                                     uint32_t max_hits, const uint32_t *__restrict__ cv, uint32_t *evald) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  bool sel = false;
  uint32_t k[8];
  uint32_t sidx = n;
  const uint32_t nonce = start + g;
  if (g < count) {
    uint32_t b1[16] = { __ldg(&h0[16]), __ldg(&h0[17]), __ldg(&h0[18]), nonce };
    uint32_t c[8], u[16];
#pragma unroll
    for (int i = 0; i < 8; i++) c[i] = __ldg(&cv[i]);
    blake3_compress(c, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
    chacha8_block(k, u, 0);
    int na = 0;
#pragma unroll
    for (int j = 0; j < NEB_NB; j++) {
      const uint32_t s = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
      if ((__ldg(&flags[s >> 5]) >> (s & 31)) & 1u) { na++; sidx = s; }
    }
    sel = na <= 1;
  }
  const uint32_t ball = __ballot_sync(0xffffffffu, sel);
  if ((threadIdx.x & 31) == 0 && ball) atomicAdd(evald, (uint32_t)__popc(ball));
  if (!sel) return;
  uint32_t blk[16], t[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { blk[i] = __ldg(&dig[8 * sidx + i]); blk[8 + i] = k[i]; }
  blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
  if (DUMP) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) {
      hits[1 + at] = nonce;
      for (int i = 0; i < 8; i++) hits[1 + max_hits + 8 * at + i] = t[i];
    }
    return;
  }
  bool ok = true;
  for (int i = 7; i >= 0; i--) {
    const uint32_t b = __ldg(&bound[i]);
    if (t[i] != b) { ok = t[i] < b; break; }
  }
  if (ok) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) hits[1 + at] = nonce;
  }
}

struct HostData {
  int arch;
  uint32_t n;
  std::vector<uint8_t> values, labels;
};

struct HostTable {
  TPlan plan;
  std::vector<uint8_t> rows;
  // One activity bit per sample and eight digest words per sample, followed by the zero digest.
  std::vector<uint32_t> flags, dig;
  uint32_t nactive = 0;
};

struct HostTableEntry {
  std::shared_ptr<const HostData> data;
  std::vector<int8_t> weights;
  std::mutex build_mutex;
  std::unique_ptr<const HostTable> table;
};

struct neb2t_scan {
  int device;
  uint32_t nactive;
  uint32_t *d_flags, *d_dig, *d_eval;
  bool sm6x;           // compute capability 6.x: the launch shape is measured per model
  int threads;         // threads per attempt for the current model; 0 while measuring
  int tune_warm;       // the next timed launch is the warm-up
  uint32_t tune_n[2];  // attempts timed per shape (THREADS, 32)
  float tune_ms[2];
  cudaEvent_t ev[2];
  int pin;             // >= 0: every launch uses that shape (neb2t_scan_pin_shape), untimed
  TPlan plan;
  uint32_t n, capacity, max_hits;
  std::shared_ptr<const HostData> data;
  std::shared_ptr<HostTableEntry> host_table;
  uint8_t *d_rows;
  size_t d_rows_bytes;
  uint32_t *d_header, *d_bound, *d_hits, *d_cv;
  uint8_t cached_header[80], cached_bound[32];
  bool header_ready, bound_ready;
  TPlan *d_combined_plan;
  bool combined_plan_ready;
  int combined_threads;
  int combined_preferred;
  int combined_pin;
  int combined_trials;
  float combined_rates[combined_shape_count][combined_samples];
  uint32_t *d_combined_digests, *d_combined_keys;
  CombinedDraws *d_combined_queue;
  uint32_t *d_combined_queued;
  SparseDraws *d_sparse_queue;
  uint32_t sparse_capacity;
  uint32_t *d_sparse_counts;
  uint32_t *d_pairs;
  uint32_t *d_triples;
  uint32_t triple_built, zero_sample;
  bool pairs_ready;
};

#define TRY(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return (int)e_; } while (0)

static void make_plan(const neb2_arch *A, const int *wide, const int *narrow8, TPlan *p) {
  memset(p, 0, sizeof *p);
  p->nlayers = A->nlayers;
  int at = 0, sh = 0;
  for (int i = 0; i < A->nlayers; i++) {
    const neb2_layer &L = A->l[i];
    p->nw[i] = L.nw;
    p->cin[i] = L.cin;
    p->cout[i] = L.cout;
    p->at[i] = at;
    if (L.kind == NEB2_LINEAR) {
      p->kind[i] = LINEAR;
      for (int f = 0; f < L.nw; f++)
        p->linear_zero[f & 7] += (uint32_t)f + 7919u * (uint32_t)(i + 1);
      at += L.cout + L.cin;
      p->sh_d[i] = sh; sh += 4 * L.cout;
      p->sh_in[i] = sh; // unused: input words are reloaded per q, not staged
    } else {
      p->kind[i] = wide[i] ? WIDE : (narrow8[i] ? NARROW8 : NARROW);
      at += wide[i] ? 4 * L.nw : (narrow8[i] ? ((L.nw + 3) & ~3) : 2 * L.nw);
    }
    at = (at + 7) & ~7;  // 8-byte aligned layers and rows: the int16 quad path loads 64 bits per sample
  }
  for (int i = 0; i < A->nlayers; i++) {
    const neb2_layer &L = A->l[i];
    p->am[i] = -1;
    if (L.kind == NEB2_LINEAR) continue;
    p->blk[i] = L.cout > 0 ? L.nw / L.cout : L.nw;
    if (L.cout <= 32 && L.cout > 0 && L.nw % L.cout == 0) { p->am[i] = at; at += 4; }
  }
  at = (at + 7) & ~7;
  p->row = at;
  p->shared_words = sh;
}

// Per-sample gradients of one model: the convolution entries as int32 (the table width of each layer is chosen
// afterwards from the range actually seen) and the linear factors (cout errors then cin inputs) as int8.
struct SampleGrads {
  std::vector<int32_t> conv;
  std::vector<int8_t> lin;
  int conv_w = 0, lin_w = 0;
};

// One evaluation of every sample with neb2_sample_table_row of the C reference (neb2_sample_grad without the linear
// gradients, which the row never reads: only their factors), on every host thread, recording the range of each
// convolution layer, so the widths are chosen after a single pass.
static void sample_grads(const HostData &data, const neb2_arch *A, const int8_t *weights, SampleGrads &sg,
                         int32_t lo[NEB2_MAX_LAYERS], int32_t hi[NEB2_MAX_LAYERS]) {
  neb2_model *m = (neb2_model *)calloc(1, sizeof *m);
  m->arch = data.arch;
  memcpy(m->w, weights, (size_t)A->nweights);
  for (int l = 0; l < A->nlayers; l++) {
    if (A->l[l].kind == NEB2_LINEAR) sg.lin_w += A->l[l].cout + A->l[l].cin;
    else sg.conv_w += A->l[l].nw;
  }
  sg.conv.assign((size_t)sg.conv_w * data.n, 0);
  sg.lin.assign((size_t)sg.lin_w * data.n, 0);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  std::vector<int32_t> tlo((size_t)nt * NEB2_MAX_LAYERS, 0), thi((size_t)nt * NEB2_MAX_LAYERS, 0);
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      std::vector<int32_t> g(NEB2_MAX_WEIGHTS);
      std::vector<int8_t> fac(2 * NEB2_MAX_WEIGHTS);
      int32_t *mylo = tlo.data() + (size_t)t * NEB2_MAX_LAYERS, *myhi = thi.data() + (size_t)t * NEB2_MAX_LAYERS;
      for (uint32_t i = t; i < data.n; i += nt) {
        neb2_sample_table_row(m, data.values.data() + (size_t)i * A->nin, data.labels[i], g.data(), fac.data());
        int32_t *c = sg.conv.data() + (size_t)i * sg.conv_w;
        int8_t *f = sg.lin.data() + (size_t)i * sg.lin_w;
        const int8_t *fp = fac.data();
        for (int l = 0; l < A->nlayers; l++) {
          const neb2_layer &L = A->l[l];
          if (L.kind == NEB2_LINEAR) {
            memcpy(f, fp, (size_t)(L.cout + L.cin));
            f += L.cout + L.cin;
            fp += L.cout + L.cin;
          } else {
            for (int k = 0; k < L.nw; k++) {
              const int32_t v = g[L.w_off + k];
              c[k] = v;
              if (v < mylo[l]) mylo[l] = v;
              if (v > myhi[l]) myhi[l] = v;
            }
            c += L.nw;
          }
        }
      }
    });
  for (auto &x : th) x.join();
  free(m);
  for (int l = 0; l < NEB2_MAX_LAYERS; l++) {
    lo[l] = hi[l] = 0;
    for (unsigned t = 0; t < nt; t++) {
      lo[l] = std::min(lo[l], tlo[(size_t)t * NEB2_MAX_LAYERS + l]);
      hi[l] = std::max(hi[l], thi[(size_t)t * NEB2_MAX_LAYERS + l]);
    }
  }
}

// Writes the row of every sample in the host table layout from the stored gradients, on every host thread.
static void pack_rows(const HostData &data, HostTable &table, const neb2_arch *A, const SampleGrads &sg) {
  const TPlan &p = table.plan;
  table.rows.assign((size_t)p.row * data.n, 0);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (uint32_t i = t; i < data.n; i += nt) {
        uint8_t *row = table.rows.data() + (size_t)i * p.row;
        const int32_t *c = sg.conv.data() + (size_t)i * sg.conv_w;
        const int8_t *f = sg.lin.data() + (size_t)i * sg.lin_w;
        for (int l = 0; l < A->nlayers; l++) {
          const neb2_layer &L = A->l[l];
          if (p.kind[l] == LINEAR) {
            memcpy(row + p.at[l], f, (size_t)(L.cout + L.cin));
            f += L.cout + L.cin;
            continue;
          }
          if (p.kind[l] == WIDE) {
            memcpy(row + p.at[l], c, (size_t)4 * L.nw);
          } else if (p.kind[l] == NARROW8) {
            uint8_t *o = row + p.at[l];
            for (int k = 0; k < L.nw; k++) o[k] = (uint8_t)(int8_t)c[k];
          } else {
            int16_t *o = (int16_t *)(row + p.at[l]);
            for (int k = 0; k < L.nw; k++) o[k] = (int16_t)c[k];
          }
          if (p.am[l] >= 0) {
            uint32_t act = 0;
            for (int ch = 0; ch < L.cout; ch++)
              for (int k = 0; k < p.blk[l]; k++)
                if (c[ch * p.blk[l] + k]) { act |= 1u << ch; break; }
            memcpy(row + p.am[l], &act, 4);
          }
          c += L.nw;
        }
      }
    });
  for (auto &x : th) x.join();
}

// Sparse scan tables: the active flag of every sample, the digest of every active sample alone and the zero digest
// (index n), as the reference computes them: lane f & 7, f the flat index in the layer, entry clip(G) ^ (f + 7919 *
// (layer + 1)). An entry of a linear layer is d[o] * x[q].
static void sparse_digests(const HostData &data, HostTable &table, const neb2_arch *A, const SampleGrads &sg) {
  const uint32_t n = data.n;
  table.flags.assign((n + 31) / 32, 0u);
  table.dig.assign((size_t)8 * (n + 1), 0u);
  std::vector<uint8_t> act(n, 0);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  // the digest of one sample, or of the zero gradient (i == n)
  auto digest = [&](uint32_t i, uint32_t *lane) {
    const int32_t *c = i < n ? sg.conv.data() + (size_t)i * sg.conv_w : NULL;
    const int8_t *fa = i < n ? sg.lin.data() + (size_t)i * sg.lin_w : NULL;
    for (int k = 0; k < 8; k++) lane[k] = 0;
    for (int l = 0; l < A->nlayers; l++) {
      const neb2_layer &L = A->l[l];
      const uint32_t base = 7919u * (uint32_t)(l + 1);
      if (L.kind == NEB2_LINEAR) {
        for (int o = 0; o < L.cout; o++)
          for (int q = 0; q < L.cin; q++) {
            const uint32_t f = (uint32_t)(o * L.cin + q);
            int G = fa ? (int)fa[o] * (int)fa[L.cout + q] : 0;
            G = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
            lane[f & 7] += (uint32_t)G ^ (f + base);
          }
        if (fa) fa += L.cout + L.cin;
      } else {
        for (int f = 0; f < L.nw; f++) {
          int G = c ? c[f] : 0;
          G = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
          lane[f & 7] += (uint32_t)G ^ ((uint32_t)f + base);
        }
        if (c) c += L.nw;
      }
    }
  };
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (uint32_t i = t; i < n; i += nt) {
        const int32_t *c = sg.conv.data() + (size_t)i * sg.conv_w;
        bool a = false;
        for (int k = 0; k < sg.conv_w && !a; k++) a = c[k] != 0;
        const int8_t *fa = sg.lin.data() + (size_t)i * sg.lin_w;
        for (int l = 0; l < A->nlayers && !a; l++) {
          const neb2_layer &L = A->l[l];
          if (L.kind != NEB2_LINEAR) continue;
          bool dz = false, xz = false;
          for (int o = 0; o < L.cout; o++) dz |= fa[o] != 0;
          for (int q = 0; q < L.cin; q++) xz |= fa[L.cout + q] != 0;
          a = dz && xz;
          fa += L.cout + L.cin;
        }
        act[i] = a;
        if (a) digest(i, &table.dig[(size_t)8 * i]);
      }
    });
  for (auto &x : th) x.join();
  digest(n, &table.dig[(size_t)8 * n]);
  table.nactive = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (act[i]) { table.flags[i >> 5] |= 1u << (i & 31); table.nactive++; }
    else memcpy(&table.dig[(size_t)8 * i], &table.dig[(size_t)8 * n], 32);
  }
}

static std::unique_ptr<const HostTable> build_host_table(const HostData &data, const neb2_arch *A,
                                                        const int8_t *weights) {
  std::unique_ptr<HostTable> table(new HostTable());
  SampleGrads sg;
  int32_t lo[NEB2_MAX_LAYERS], hi[NEB2_MAX_LAYERS];
  sample_grads(data, A, weights, sg, lo, hi);
  // Use the narrowest width that holds every entry of the layer.
  int wide[NEB2_MAX_LAYERS] = {0}, n8[NEB2_MAX_LAYERS] = {0};
  for (int i = 0; i < A->nlayers; i++) {
    if (A->l[i].kind == NEB2_LINEAR) continue;
    if (lo[i] >= -128 && hi[i] <= 127) n8[i] = 1;
    else if (lo[i] < -32768 || hi[i] > 32767) wide[i] = 1;
  }
  make_plan(A, wide, n8, &table->plan);
  if ((uint64_t)table->plan.row * data.n > UINT32_MAX) return nullptr;
  pack_rows(data, *table, A, sg);
  sparse_digests(data, *table, A, sg);
  return table;
}

// Hold weak references so dataset and model tables are released with their final scan handle.
static std::mutex host_cache_mutex;
static std::vector<std::weak_ptr<const HostData>> host_datasets;
static std::vector<std::weak_ptr<HostTableEntry>> host_tables;

static std::shared_ptr<const HostData> shared_host_data(const neb2_arch *A, const uint8_t *values,
                                                       const uint8_t *labels, uint32_t n) {
  const size_t bytes = (size_t)n * A->nin;
  std::lock_guard<std::mutex> lock(host_cache_mutex);
  for (auto it = host_datasets.begin(); it != host_datasets.end();) {
    auto data = it->lock();
    if (!data) {
      it = host_datasets.erase(it);
      continue;
    }
    if (data->arch == A->id && data->n == n && !memcmp(data->values.data(), values, bytes) &&
        !memcmp(data->labels.data(), labels, n))
      return data;
    ++it;
  }
  auto data = std::make_shared<HostData>();
  data->arch = A->id;
  data->n = n;
  data->values.assign(values, values + bytes);
  data->labels.assign(labels, labels + n);
  host_datasets.push_back(data);
  return data;
}

static std::shared_ptr<HostTableEntry> shared_host_table(const std::shared_ptr<const HostData> &data,
                                                      const neb2_arch *A, const int8_t *weights) {
  std::shared_ptr<HostTableEntry> entry;
  {
    std::lock_guard<std::mutex> lock(host_cache_mutex);
    for (auto it = host_tables.begin(); it != host_tables.end();) {
      auto cached = it->lock();
      if (!cached) {
        it = host_tables.erase(it);
        continue;
      }
      if (cached->data == data && !memcmp(cached->weights.data(), weights, (size_t)A->nweights)) {
        entry = cached;
        break;
      }
      ++it;
    }
    if (!entry) {
      entry = std::make_shared<HostTableEntry>();
      entry->data = data;
      entry->weights.assign(weights, weights + A->nweights);
      host_tables.push_back(entry);
    }
  }
  // Only handles requesting this dataset and model wait for this build.
  std::lock_guard<std::mutex> lock(entry->build_mutex);
  if (!entry->table) entry->table = build_host_table(*data, A, entry->weights.data());
  return entry->table ? entry : nullptr;
}

static int build(neb2t_scan *s, const int8_t *weights) {
  const neb2_arch *A = neb2_arch_get(s->data->arch);
  // The kernel lists the active outputs of a linear layer in a fixed shared array of 32.
  for (int i = 0; i < A->nlayers; i++)
    if (A->l[i].kind == NEB2_LINEAR && A->l[i].cout > 32) return (int)cudaErrorInvalidValue;
  const auto entry = shared_host_table(s->data, A, weights);
  if (!entry) return (int)cudaErrorInvalidValue;
  const HostTable &table = *entry->table;

  TRY(cudaSetDevice(s->device));
  if (!s->d_flags) TRY(cudaMalloc(&s->d_flags, table.flags.size() * sizeof(uint32_t)));
  if (!s->d_dig) TRY(cudaMalloc(&s->d_dig, table.dig.size() * sizeof(uint32_t)));
  // Reuse the GPU buffers where possible. A failed upload leaves the handle unavailable until a retry succeeds.
  s->host_table.reset();
  s->pairs_ready = false;
  s->triple_built = 0;
  if (s->d_triples) {
    TRY(cudaFree(s->d_triples));
    s->d_triples = nullptr;
  }
  if (s->d_pairs) {
    TRY(cudaFree(s->d_pairs));
    s->d_pairs = nullptr;
  }
  if (table.rows.size() != s->d_rows_bytes) {
    TRY(cudaFree(s->d_rows));
    s->d_rows = nullptr;
    s->d_rows_bytes = 0;
    TRY(cudaMalloc(&s->d_rows, table.rows.size()));
    s->d_rows_bytes = table.rows.size();
  }
  TRY(cudaMemcpy(s->d_flags, table.flags.data(), table.flags.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  TRY(cudaMemcpy(s->d_dig, table.dig.data(), table.dig.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  TRY(cudaMemcpy(s->d_rows, table.rows.data(), table.rows.size(), cudaMemcpyHostToDevice));

  s->host_table = entry;
  s->plan = table.plan;
  s->nactive = table.nactive;
  s->combined_plan_ready = false;
  s->combined_threads = s->sm6x ? 0 : THREADS;
  s->combined_trials = 0;
  s->combined_pin = 0;
  s->threads = s->sm6x ? 0 : THREADS;
  s->tune_warm = 1;
  s->tune_n[0] = s->tune_n[1] = 0;
  s->tune_ms[0] = s->tune_ms[1] = 0.f;
  s->pin = -1;
  return 0;
}

static cudaError_t upload_combined_plans(neb2t_scan *first, neb2t_scan *second) {
  for (neb2t_scan *s : {first, second}) {
    if (!s->combined_plan_ready) {
      if (!s->d_combined_plan) {
        const cudaError_t status = cudaMalloc(&s->d_combined_plan, sizeof s->plan);
        if (status != cudaSuccess) return status;
      }
      const cudaError_t status = cudaMemcpy(s->d_combined_plan, &s->plan, sizeof s->plan, cudaMemcpyHostToDevice);
      if (status != cudaSuccess) return status;
      s->combined_plan_ready = true;
    }
  }
  return cudaSuccess;
}

static bool combined_uses_warp(const neb2t_scan *s) {
  if (!s->sm6x) return false;
  if (s->combined_pin) return s->combined_pin == 32;
  if (s->pin >= 0) return s->pin == 1;
  return s->combined_threads == 32;
}

// Each combined stage has different register use and tunes independently.
template <int Mode>
static int launch_combined(neb2t_scan *model, neb2t_scan *job, uint32_t start, uint32_t count, uint32_t *digests,
                           uint32_t *keys) {
  if (keys) {
    const size_t shared = (size_t)model->plan.shared_words * sizeof(int32_t);
    const uint32_t *flags = model->nactive <= model->n / 4 ? model->d_flags : nullptr;
    table_kernel<32, Mode, false, true><<<count, 32, shared>>>(model->d_rows, model->n, job->d_header, start,
        job->d_bound, job->d_hits, job->max_hits, job->d_cv, digests, model->d_combined_plan,
        flags, model->d_dig, nullptr, nullptr, keys);
    return (int)cudaGetLastError();
  }
  const bool automatic = !model->combined_pin && model->pin < 0 && !model->combined_threads;
  const bool timed = automatic && count >= TUNE_MIN;
  const int shape = (model->combined_preferred + model->combined_trials) % combined_shape_count;
  const int threads = model->combined_pin ? model->combined_pin
                    : model->pin >= 0 ? (model->pin ? 32 : THREADS)
                    : model->combined_threads ? model->combined_threads
                    : combined_shapes[timed ? shape : model->combined_preferred];
  const size_t shared = (size_t)model->plan.shared_words * sizeof(int32_t);
  if (timed) TRY(cudaEventRecord(model->ev[0]));
  const uint32_t *flags = model->nactive <= model->n / 4 ? model->d_flags : nullptr;
  // Device-side traversal won at 8K on Pascal; keep the direct queue launch for large batches.
  const bool device_queue = count == 8192;
  if (threads == 32 && flags && (device_queue || count >= 32768)) {
    if (!model->d_combined_queue)
      TRY(cudaMalloc(&model->d_combined_queue, (size_t)model->capacity * sizeof(CombinedDraws)));
    if (!model->d_combined_queued)
      TRY(cudaMalloc(&model->d_combined_queued, sizeof(uint32_t)));
    TRY(cudaMemset(model->d_combined_queued, 0, sizeof(uint32_t)));
    classify_combined<Mode><<<(count + 127) / 128, 128>>>(model->d_flags, model->d_dig, model->n,
        job->d_header, job->d_cv, start, count, job->d_bound, job->d_hits, job->max_hits,
        digests, model->d_combined_queue, model->d_combined_queued);
    TRY(cudaGetLastError());
    if (device_queue) {
      const uint32_t grid = std::min(1024u, (count + 7) / 8);
      table_kernel<32, Mode, true><<<grid, 32, shared>>>(model->d_rows, model->n, job->d_header, start,
          job->d_bound, job->d_hits, job->max_hits, job->d_cv, digests, model->d_combined_plan,
          nullptr, nullptr, model->d_combined_queue, model->d_combined_queued);
    } else {
      uint32_t queued;
      TRY(cudaMemcpy(&queued, model->d_combined_queued, sizeof queued, cudaMemcpyDeviceToHost));
      if (queued)
        table_kernel<32, Mode, false, false, true><<<queued, 32, shared>>>(model->d_rows, model->n, job->d_header, start,
            job->d_bound, job->d_hits, job->max_hits, job->d_cv, digests, model->d_combined_plan,
            nullptr, nullptr, model->d_combined_queue);
    }
  } else if (threads == 32)
    table_kernel<32, Mode><<<count, 32, shared>>>(model->d_rows, model->n, job->d_header, start,
        job->d_bound, job->d_hits, job->max_hits, job->d_cv, digests, model->d_combined_plan, flags, model->d_dig);
  else if (threads == 64)
    table_kernel<64, Mode><<<count, 64, shared>>>(model->d_rows, model->n, job->d_header, start,
        job->d_bound, job->d_hits, job->max_hits, job->d_cv, digests, model->d_combined_plan);
  else
    table_kernel<THREADS, Mode><<<count, THREADS, shared>>>(model->d_rows, model->n, job->d_header, start,
        job->d_bound, job->d_hits, job->max_hits, job->d_cv, digests, model->d_combined_plan);
  TRY(cudaGetLastError());
  if (timed) {
    float ms;
    TRY(cudaEventRecord(model->ev[1]));
    TRY(cudaEventSynchronize(model->ev[1]));
    TRY(cudaEventElapsedTime(&ms, model->ev[0], model->ev[1]));
    if (ms <= 0.f) return 0;
    const int round = model->combined_trials++ / combined_shape_count;
    // Round zero warms each shape. Interleaved samples reduce clock and temperature bias.
    if (round > 0)
      model->combined_rates[shape][round - 1] = count / ms;
    if (model->combined_trials == combined_shape_count * (combined_samples + 1)) {
      int best = model->combined_preferred;
      float best_rate = 0.f;
      for (int i = 0; i < combined_shape_count; ++i) {
        const int k = (model->combined_preferred + i) % combined_shape_count;
        auto &rates = model->combined_rates[k];
        std::sort(rates, rates + combined_samples);
        // Prefer sustained throughput over a fast outlier or a noisy peak.
        if (rates[1] > best_rate) {
          best_rate = rates[1];
          best = k;
        }
      }
      model->combined_preferred = best;
      model->combined_threads = combined_shapes[best];
    }
  }
  return 0;
}

extern "C" {

int neb2t_scan_open(int device, int arch, const uint8_t *values, const uint8_t *labels, uint32_t n, const int8_t *weights,
                   uint32_t capacity, uint32_t max_hits, neb2t_scan **out) {
  const neb2_arch *A = neb2_arch_get(arch);
  if (!A || n == 0 || capacity == 0 || max_hits == 0) return (int)cudaErrorInvalidValue;
  neb2t_scan *s = new neb2t_scan();
  s->device = device;
  s->n = n;
  s->capacity = capacity;
  s->max_hits = max_hits;
  s->data = shared_host_data(A, values, labels, n);
  s->d_rows = NULL;
  s->d_rows_bytes = 0;
  s->d_header = s->d_bound = s->d_hits = NULL;
  s->d_cv = NULL;
  s->d_flags = s->d_dig = s->d_eval = NULL;
  s->nactive = 0;
  s->ev[0] = s->ev[1] = NULL;
  memset(&s->plan, 0, sizeof s->plan);
  cudaError_t e = cudaSetDevice(device);
  int major = 0;
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  s->sm6x = major == 6;
  if (e == cudaSuccess && s->sm6x) e = cudaEventCreate(&s->ev[0]);
  if (e == cudaSuccess && s->sm6x) e = cudaEventCreate(&s->ev[1]);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_header, 80);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_cv, 24 * sizeof(uint32_t));
  if (e == cudaSuccess) e = cudaMalloc(&s->d_bound, 32);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_hits, ((size_t)max_hits + 1) * 4);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_eval, 4);
  int st = (int)e;
  if (st == 0) st = build(s, weights);
  if (st != 0) {
    neb2t_scan_close(s);
    return st;
  }
  *out = s;
  return 0;
}

int neb2t_scan_set_model(neb2t_scan *s, const int8_t *weights) { return build(s, weights); }

// header, its BLAKE3 prefix (cached), the bound and a cleared hit count
static int upload_job(neb2t_scan *s, const uint8_t *header, const uint8_t *bound) {
  if (!s->host_table) return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(s->device));
  // Nonce ranges are kernel arguments. Keep the job resident across scans,
  // but check the target independently for same-header vardiff updates.
  if (!s->header_ready || memcmp(s->cached_header, header, 80)) {
    const bool rebuild = !s->header_ready || memcmp(s->cached_header, header, 64);
    s->header_ready = false;
    TRY(cudaMemcpy(s->d_header, header, 80, cudaMemcpyHostToDevice));
    header_prefix<<<1, 1>>>(s->d_header, s->d_cv, rebuild);
    TRY(cudaGetLastError());
    memcpy(s->cached_header, header, 80);
    s->header_ready = true;
  }
  if (bound && (!s->bound_ready || memcmp(s->cached_bound, bound, 32))) {
    s->bound_ready = false;
    TRY(cudaMemcpy(s->d_bound, bound, 32, cudaMemcpyHostToDevice));
    memcpy(s->cached_bound, bound, 32);
    s->bound_ready = true;
  }
  TRY(cudaMemset(s->d_hits, 0, 4));
  return 0;
}

// The device counter can exceed the number of nonces retained in d_hits.
static int copy_scan_hits(const neb2t_scan *s, uint32_t *hits, uint32_t *nhits) {
  uint32_t found = 0;
  TRY(cudaMemcpy(&found, s->d_hits, sizeof found, cudaMemcpyDeviceToHost));
  const uint32_t copied = found < s->max_hits ? found : s->max_hits;
  if (copied)
    TRY(cudaMemcpy(hits, s->d_hits + 1, (size_t)copied * sizeof(*hits), cudaMemcpyDeviceToHost));
  *nhits = copied;
  return 0;
}

#define SPARSE_CHUNK (1u << 22)  // nonces per sparse launch

int neb2t_scan_run_sparse(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound,
                          uint32_t *hits, uint32_t *nhits, uint32_t *evaluated) {
  if (count == 0) return (int)cudaErrorInvalidValue;
  const int st = upload_job(s, header, bound);
  if (st) return st;
  TRY(cudaMemset(s->d_eval, 0, 4));
  for (uint32_t done = 0; done < count;) {
    const uint32_t part = count - done < SPARSE_CHUNK ? count - done : SPARSE_CHUNK;
    sparse_kernel<false><<<(part + 255) / 256, 256>>>(s->d_flags, s->d_dig, s->n, s->d_header, start + done, part,
                                                      s->d_bound, s->d_hits, s->max_hits, s->d_cv, s->d_eval);
    TRY(cudaGetLastError());
    done += part;
  }
  TRY(cudaMemcpy(evaluated, s->d_eval, sizeof(*evaluated), cudaMemcpyDeviceToHost));
  return copy_scan_hits(s, hits, nhits);
}

int neb2t_scan_sparse_dump(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, uint32_t max,
                           uint32_t *nonces, uint8_t *tickets, uint32_t *ndump) {
  if (count == 0 || max == 0) return (int)cudaErrorInvalidValue;
  const int st = upload_job(s, header, NULL);
  if (st) return st;
  uint32_t *d = NULL;
  TRY(cudaMalloc(&d, ((size_t)9 * max + 1) * 4));
  cudaError_t e = cudaMemset(d, 0, 4);
  if (e == cudaSuccess) e = cudaMemset(s->d_eval, 0, 4);
  if (e == cudaSuccess) {
    sparse_kernel<true><<<(count + 255) / 256, 256>>>(s->d_flags, s->d_dig, s->n, s->d_header, start, count, s->d_bound,
                                                      d, max, s->d_cv, s->d_eval);
    e = cudaGetLastError();
  }
  uint32_t found = 0;
  if (e == cudaSuccess) e = cudaMemcpy(&found, d, 4, cudaMemcpyDeviceToHost);
  if (found > max) found = max;
  if (e == cudaSuccess && found) e = cudaMemcpy(nonces, d + 1, (size_t)found * 4, cudaMemcpyDeviceToHost);
  if (e == cudaSuccess && found) e = cudaMemcpy(tickets, d + 1 + max, (size_t)found * 32, cudaMemcpyDeviceToHost);
  cudaFree(d);
  *ndump = found;
  return (int)e;
}

uint32_t neb2t_scan_active(const neb2t_scan *s) { return s->host_table ? s->nactive : 0; }

int neb2t_scan_run(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound, uint32_t *hits,
                  uint32_t *nhits) {
  if (!s->host_table || count == 0 || count > s->capacity) return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(s->device));
  TRY(cudaMemcpyToSymbol(P, &s->plan, sizeof s->plan));
  const int st = upload_job(s, header, bound);
  if (st) return st;
  for (uint32_t done = 0; done < count; done += CHUNK) {
    const uint32_t part = count - done < CHUNK ? count - done : CHUNK;
    const size_t shm = (size_t)s->plan.shared_words * 4;
    const bool timed = s->pin < 0 && s->threads == 0 && part >= TUNE_MIN;
    const int k = s->pin >= 0 ? s->pin
                : s->threads ? (s->threads == 32) : (s->tune_n[1] < s->tune_n[0]);  // the less measured shape
    if (timed) TRY(cudaEventRecord(s->ev[0]));
    if (k)
      table_kernel<32><<<part, 32, shm>>>(s->d_rows, s->n, s->d_header, start + done, s->d_bound, s->d_hits,
                                          s->max_hits, s->d_cv);
    else
      table_kernel<THREADS><<<part, THREADS, shm>>>(s->d_rows, s->n, s->d_header, start + done, s->d_bound, s->d_hits,
                                                    s->max_hits, s->d_cv);
    TRY(cudaGetLastError());
    if (timed) {
      float ms = 0.f;
      TRY(cudaEventRecord(s->ev[1]));
      TRY(cudaEventSynchronize(s->ev[1]));
      TRY(cudaEventElapsedTime(&ms, s->ev[0], s->ev[1]));
      if (s->tune_warm) {
        s->tune_warm = 0;
      } else {
        s->tune_ms[k] += ms;
        s->tune_n[k] += part;
        if (s->tune_n[0] >= TUNE_ATTEMPTS && s->tune_n[1] >= TUNE_ATTEMPTS)
          s->threads = s->tune_ms[1] / s->tune_n[1] < s->tune_ms[0] / s->tune_n[0] ? 32 : THREADS;
      }
    }
  }
  return copy_scan_hits(s, hits, nhits);
}

int neb2t_scan_combined(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                        uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits) {
  if (!first->host_table || !second->host_table || !count || count > first->capacity || count > second->capacity ||
      first->device != second->device)
    return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(first->device));
  if (!first->d_combined_digests)
    TRY(cudaMalloc(&first->d_combined_digests, (size_t)first->capacity * 32));
  TRY(upload_combined_plans(first, second));
  const int st = upload_job(second, header, bound);
  if (st) return st;
  uint32_t *keys = nullptr;
  // The Pascal 16K warp scan bypasses the classifier and previously hashed
  // the same header independently in both table launches.
  if (count == 16384 && combined_uses_warp(first) && combined_uses_warp(second)) {
    if (!first->d_combined_keys)
      TRY(cudaMalloc(&first->d_combined_keys, (size_t)count * 8 * sizeof(uint32_t)));
    keys = first->d_combined_keys;
  }
  for (uint32_t done = 0; done < count; done += CHUNK) {
    const uint32_t part = count - done < CHUNK ? count - done : CHUNK;
    const int first_status = launch_combined<1>(first, second, start + done, part, first->d_combined_digests, keys);
    if (first_status) return first_status;
    const int second_status = launch_combined<2>(second, second, start + done, part, first->d_combined_digests, keys);
    if (second_status) return second_status;
  }
  return copy_scan_hits(second, hits, nhits);
}

static uint64_t pair_bytes(const neb2t_scan *s) {
  const uint64_t a = s->nactive;
  return 16 * a * (a + 1) + (s->n + a) * sizeof(uint32_t);
}

static int prepare_pairs(neb2t_scan *s) {
  if (s->pairs_ready) return 0;
  const uint32_t total = triangle(s->nactive);
  const size_t bytes = (size_t)pair_bytes(s);
  if (!s->d_combined_queue)
    TRY(cudaMalloc(&s->d_combined_queue, (size_t)s->capacity * sizeof(CombinedDraws)));
  if (!s->d_pairs) TRY(cudaMalloc(&s->d_pairs, bytes));
  std::vector<uint32_t> mapping((size_t)s->n + s->nactive);
  uint32_t zero = s->n, rank = 0;
  const auto &flags = s->host_table->table->flags;
  for (uint32_t i = 0; i < s->n; ++i) {
    if ((flags[i >> 5] >> (i & 31)) & 1u) {
      mapping[i] = rank;
      mapping[s->n + rank++] = i;
    } else zero = i;
  }
  if (zero == s->n || rank != s->nactive) return (int)cudaErrorInvalidValue;
  s->zero_sample = zero;
  uint32_t *ranks = s->d_pairs + total * 8;
  TRY(cudaMemcpy(ranks, mapping.data(), mapping.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  for (uint32_t start = 0; start < total;) {
    const uint32_t count = std::min(total - start, s->capacity);
    pair_draws<<<(count + 127) / 128, 128>>>(s->d_combined_queue, ranks + s->n, zero, start, count);
    TRY(cudaGetLastError());
    table_kernel<THREADS, 1><<<count, THREADS, s->plan.shared_words * sizeof(int32_t)>>>(
        s->d_rows, s->n, nullptr, 0, nullptr, nullptr, 0, nullptr, s->d_pairs,
        s->d_combined_plan, nullptr, nullptr, s->d_combined_queue);
    TRY(cudaGetLastError());
    start += count;
  }
  s->pairs_ready = true;
  return 0;
}

int neb2t_prepare_pairs(neb2t_scan *first, neb2t_scan *second, neb2t_pair_info *info) {
  *info = {};
  info->active[0] = first->nactive;
  info->active[1] = second->nactive;
  info->reason = "invalid model or no zero-gradient row";
  for (auto s : {first, second})
    if (!s->host_table || s->device != first->device || s->nactive >= s->n)
      return (int)cudaErrorInvalidValue;
  info->reason = "CUDA setup";
  TRY(cudaSetDevice(first->device));
  TRY(upload_combined_plans(first, second));
  size_t avail, capacity;
  TRY(cudaMemGetInfo(&avail, &capacity));
  info->free_bytes = avail;
  // Asymmetric slots can fit even when the denser slot alone exceeds 3200
  // active rows. Bound total build work as well as additional VRAM required.
  uint64_t needed = 0;
  for (auto s : {first, second}) {
    info->table_bytes += pair_bytes(s);
    if (!s->pairs_ready) {
      needed += pair_bytes(s);
      if (!s->d_combined_queue) needed += (uint64_t)s->capacity * sizeof(CombinedDraws);
    }
  }
  if (info->table_bytes > (512u << 20)) {
    info->reason = "over 512 MiB table budget";
    return (int)cudaErrorInvalidValue;
  }
  if (needed && needed + (128u << 20) > avail) {
    info->reason = "insufficient VRAM with 128 MiB reserve";
    return (int)cudaErrorMemoryAllocation;
  }
  info->reason = "CUDA table build";
  const bool had_first = first->pairs_ready, had_second = second->pairs_ready;
  int rc = prepare_pairs(first);
  if (!rc) rc = prepare_pairs(second);
  if (rc) {
    for (auto s : {first, second}) {
      if (s == first ? had_first : had_second) continue;
      cudaFree(s->d_pairs);
      s->d_pairs = nullptr;
      s->pairs_ready = false;
    }
    cudaGetLastError();
  }
  return rc;
}

static unsigned dense_slot(const neb2t_scan *a, const neb2t_scan *b) {
  return (uint64_t)b->nactive * a->n > (uint64_t)a->nactive * b->n;
}

int neb2t_build_triples(neb2t_scan *first, neb2t_scan *second, uint32_t *built, uint32_t *total) {
  neb2t_scan *s = dense_slot(first, second) ? first : second;
  if (!s->pairs_ready || !s->nactive || s->nactive > 680) return (int)cudaErrorInvalidValue;
  *total = triples(s->nactive);
  *built = s->triple_built;
  if (*built == *total) return 0;
  TRY(cudaSetDevice(s->device));
  if (!s->d_triples) {
    size_t avail, capacity;
    TRY(cudaMemGetInfo(&avail, &capacity));
    const size_t bytes = (size_t)*total * 32;
    if (bytes + (512u << 20) > avail) return (int)cudaErrorMemoryAllocation;
    cudaError_t e = cudaMalloc(&s->d_triples, bytes);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
  }
  const uint32_t *active = s->d_pairs + triangle(s->nactive) * 8 + s->n;
  const uint32_t count = std::min(*total - *built, s->capacity);
  pair_draws<<<(count + 127) / 128, 128>>>(s->d_combined_queue, active, s->zero_sample, *built, count, true);
  TRY(cudaGetLastError());
  table_kernel<32, 1, false, false, true><<<count, 32, s->plan.shared_words * sizeof(int32_t)>>>(
      s->d_rows, s->n, nullptr, 0, nullptr, nullptr, 0, nullptr, s->d_triples,
      s->d_combined_plan, nullptr, nullptr, s->d_combined_queue);
  TRY(cudaGetLastError());
  TRY(cudaStreamSynchronize(0));
  s->triple_built += count;
  *built = s->triple_built;
  return 0;
}

static PairModel pair_model(neb2t_scan *s) {
  return {s->d_flags, s->d_pairs + triangle(s->nactive) * 8, s->d_dig, s->d_pairs, s->n};
}

int neb2t_scan_compact(neb2t_scan *first, neb2t_scan *second, const uint8_t *header,
                       uint32_t start, uint32_t count, const uint8_t *bound,
                       uint32_t *hits, uint32_t *nhits, uint32_t *evaluated, int hybrid,
                       unsigned threads) {
  if (!first->pairs_ready || !second->pairs_ready || !count ||
      (threads != 128 && threads != 256 && threads != 512)) return (int)cudaErrorInvalidValue;
  const unsigned dense = dense_slot(first, second);
  neb2t_scan *other = dense ? first : second;
  if (hybrid && (!other->d_triples || other->triple_built != triples(other->nactive)))
    return (int)cudaErrorInvalidValue;
  const int st = upload_job(second, header, bound);
  if (st) return st;
  TRY(cudaMemset(second->d_eval, 0, sizeof(uint32_t)));
  if (threads == 128)
    compact_pairs<128><<<1 + (count - 1) / 128, 128>>>(
        pair_model(dense ? second : first), pair_model(other), dense, second->d_header, second->d_cv,
        start, count, second->d_bound, second->d_hits, second->max_hits, second->d_eval,
        hybrid ? other->d_triples : nullptr);
  else if (threads == 512)
    compact_pairs<512><<<1 + (count - 1) / 512, 512>>>(
        pair_model(dense ? second : first), pair_model(other), dense, second->d_header, second->d_cv,
        start, count, second->d_bound, second->d_hits, second->max_hits, second->d_eval,
        hybrid ? other->d_triples : nullptr);
  else
    compact_pairs<256><<<1 + (count - 1) / 256, 256>>>(
        pair_model(dense ? second : first), pair_model(other), dense, second->d_header, second->d_cv,
        start, count, second->d_bound, second->d_hits, second->max_hits, second->d_eval,
        hybrid ? other->d_triples : nullptr);
  TRY(cudaGetLastError());
  TRY(cudaMemcpy(evaluated, second->d_eval, sizeof(*evaluated), cudaMemcpyDeviceToHost));
  return copy_scan_hits(second, hits, nhits);
}

int neb2t_scan_pairs(neb2t_scan *first, neb2t_scan *second, const uint8_t *header,
                     uint32_t start, uint32_t count, const uint8_t *bound,
                     uint32_t *hits, uint32_t *nhits, uint32_t *evaluated, unsigned threads) {
  if (!first->pairs_ready || !second->pairs_ready || !count ||
      (threads != 128 && threads != 256 && threads != 512)) return (int)cudaErrorInvalidValue;
  const int st = upload_job(second, header, bound);
  if (st) return st;
  PairModel models[2] = {pair_model(first), pair_model(second)};
  const unsigned dense = dense_slot(first, second);
  TRY(cudaMemset(second->d_eval, 0, sizeof(uint32_t)));
  combined_pairs<<<1 + (count - 1) / threads, threads>>>(models[dense], models[1 - dense], dense,
      second->d_header, second->d_cv, start, count, second->d_bound, second->d_hits,
      second->max_hits, second->d_eval);
  TRY(cudaGetLastError());
  TRY(cudaMemcpy(evaluated, second->d_eval, sizeof(*evaluated), cudaMemcpyDeviceToHost));
  return copy_scan_hits(second, hits, nhits);
}

// When both draws have precomputed digests, skip queue writes, queue readback
// and both table kernels. Only completed tickets contribute to d_eval.
int neb2t_scan_combined_direct(neb2t_scan *first, neb2t_scan *second, const uint8_t *header,
                              uint32_t start, uint32_t count, const uint8_t *bound,
                              uint32_t *hits, uint32_t *nhits, uint32_t *evaluated) {
  if (!first->host_table || !second->host_table || !count || first->device != second->device)
    return (int)cudaErrorInvalidValue;
  const int st = upload_job(second, header, bound);
  if (st) return st;
  TRY(cudaMemset(second->d_eval, 0, sizeof(uint32_t)));
  select_combined_sparse<true><<<1 + (count - 1) / 128, 128>>>(
      first->d_flags, first->d_dig, first->n, second->d_flags, second->d_dig, second->n,
      second->d_header, second->d_cv, start, count, second->d_bound, second->d_hits,
      second->max_hits, nullptr, nullptr, second->d_eval);
  TRY(cudaGetLastError());
  TRY(cudaMemcpy(evaluated, second->d_eval, sizeof(*evaluated), cudaMemcpyDeviceToHost));
  return copy_scan_hits(second, hits, nhits);
}

int neb2t_scan_combined_sparse(neb2t_scan *first, neb2t_scan *second, const uint8_t *header,
                              uint32_t start, uint32_t count, const uint8_t *bound,
                              uint32_t *hits, uint32_t *nhits, uint32_t *evaluated) {
  if (!first->host_table || !second->host_table || !count || first->device != second->device)
    return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(first->device));
  const uint32_t needed = std::min(count, sparse_chunk);
  if (first->sparse_capacity < needed) {
    uint32_t capacity = std::max(1u, first->sparse_capacity);
    while (capacity < needed)
      capacity *= 2;
    TRY(cudaFree(first->d_sparse_queue));
    first->d_sparse_queue = nullptr;
    first->sparse_capacity = 0;
    TRY(cudaMalloc(&first->d_sparse_queue, capacity * sizeof(SparseDraws)));
    first->sparse_capacity = capacity;
  }
  // The two queues grow from opposite ends of the allocation. At most one
  // entry is queued per nonce, so neither queue can overwrite the other.
  SparseDraws *q0 = first->d_sparse_queue, *q1 = q0 + first->sparse_capacity - 1;
  uint32_t counts[3];  // Two queued walk counts, then the direct ticket count.
  if (!first->d_sparse_counts)
    TRY(cudaMalloc(&first->d_sparse_counts, sizeof counts));
  TRY(upload_combined_plans(first, second));
  const int st = upload_job(second, header, bound);
  if (st) return st;
  uint32_t evaluated_total = 0;
  for (uint32_t done = 0; done < count;) {
    const uint32_t part = std::min(count - done, sparse_chunk);
    TRY(cudaMemset(first->d_sparse_counts, 0, sizeof counts));
    select_combined_sparse<false><<<(part + 127) / 128, 128>>>(first->d_flags, first->d_dig, first->n,
        second->d_flags, second->d_dig, second->n, second->d_header, second->d_cv, start + done, part,
        second->d_bound, second->d_hits, second->max_hits, q0, q1, first->d_sparse_counts);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(counts, first->d_sparse_counts, sizeof counts, cudaMemcpyDeviceToHost));
    evaluated_total += counts[0] + counts[1] + counts[2];
    if (counts[0]) {
      const size_t shared0 = (size_t)first->plan.shared_words * sizeof(int32_t);
      if (first->sm6x)
        table_kernel<32, 3, false, false, true><<<counts[0], 32, shared0>>>(first->d_rows, first->n, second->d_header,
            start + done, second->d_bound, second->d_hits, second->max_hits, second->d_cv, second->d_dig,
            first->d_combined_plan, nullptr, nullptr, nullptr, nullptr, nullptr, q0);
      else
        table_kernel<THREADS, 3><<<counts[0], THREADS, shared0>>>(first->d_rows, first->n, second->d_header,
            start + done, second->d_bound, second->d_hits, second->max_hits, second->d_cv, second->d_dig,
            first->d_combined_plan, nullptr, nullptr, nullptr, nullptr, nullptr, q0);
      TRY(cudaGetLastError());
    }
    if (counts[1]) {
      const size_t shared1 = (size_t)second->plan.shared_words * sizeof(int32_t);
      if (second->sm6x)
        table_kernel<32, 4, false, false, true><<<counts[1], 32, shared1>>>(second->d_rows, second->n, second->d_header,
            start + done, second->d_bound, second->d_hits, second->max_hits, second->d_cv, first->d_dig,
            second->d_combined_plan, nullptr, nullptr, nullptr, nullptr, nullptr, q1);
      else
        table_kernel<THREADS, 4><<<counts[1], THREADS, shared1>>>(second->d_rows, second->n, second->d_header,
            start + done, second->d_bound, second->d_hits, second->max_hits, second->d_cv, first->d_dig,
            second->d_combined_plan, nullptr, nullptr, nullptr, nullptr, nullptr, q1);
      TRY(cudaGetLastError());
    }
    done += part;
  }
  *evaluated = evaluated_total;
  return copy_scan_hits(second, hits, nhits);
}

const uint32_t *neb2t_scan_flags(const neb2t_scan *s) { return s->host_table->table->flags.data(); }

void neb2t_scan_pin_combined_threads(neb2t_scan *s, int threads) {
  s->combined_pin = (threads == THREADS || (s->sm6x && (threads == 32 || threads == 64))) ? threads : 0;
}

int neb2t_scan_combined_threads(const neb2t_scan *s) { return s->combined_threads; }
int neb2t_scan_threads(const neb2t_scan *s) { return s->threads; }
int neb2t_scan_shapes(const neb2t_scan *s) { return s->sm6x ? 2 : 1; }
void neb2t_scan_pin_shape(neb2t_scan *s, int i) { s->pin = i >= 0 && i < neb2t_scan_shapes(s) ? i : -1; }

void neb2t_scan_close(neb2t_scan *s) {
  if (!s) return;
  cudaSetDevice(s->device);
  if (s->ev[0]) cudaEventDestroy(s->ev[0]);
  if (s->ev[1]) cudaEventDestroy(s->ev[1]);
  cudaFree(s->d_rows);
  cudaFree(s->d_header);
  cudaFree(s->d_cv);
  cudaFree(s->d_bound);
  cudaFree(s->d_hits);
  cudaFree(s->d_flags);
  cudaFree(s->d_dig);
  cudaFree(s->d_eval);
  cudaFree(s->d_combined_plan);
  cudaFree(s->d_combined_digests);
  cudaFree(s->d_combined_keys);
  cudaFree(s->d_combined_queue);
  cudaFree(s->d_pairs);
  cudaFree(s->d_triples);
  cudaFree(s->d_combined_queued);
  cudaFree(s->d_sparse_queue);
  cudaFree(s->d_sparse_counts);
  delete s;
}

}  // extern "C"
