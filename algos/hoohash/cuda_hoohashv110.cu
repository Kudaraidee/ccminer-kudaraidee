/*
 * HoohashV110 (PEPEPOW) - CUDA device kernels + launchers.
 *
 * The 64x64 matrix and its matdiv*v table depend only on the nonce-zeroed header, so
 * they are generated once per header (hoohash_gen_matrix keeps them while it repeats).
 *
 * Mining (hoo_scan): hoohash_q22_hash scans in fixed point with an error bound and lists
 * the nonces it cannot decide exactly; hoohash_gpu_hash, the exact double scan, re-hashes
 * those. See README.md.
 *
 * MUST be compiled with strict FP (no --use_fast_math; --fmad=false --prec-div=true
 * --prec-sqrt=true --ftz=false) - see the per-file build settings.
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "algos/hoohash/hoohash_device.cuh"  // matrix generation, transforms, hoo_sw_low
#include "algos/hoohash/hoohash_fx.cuh"      // fixed-point heavy term + error bound
#include "cuda/selftest_gate.cuh"            // selftest_gate / selftest_cuda_fault

// 80-byte header (be32enc'd consensus serialization); mining kernel overwrites nonce @76..79.
__constant__ uint8_t c_hoohash_header[80];

// Per-job matrix, generated once from the (nonce-zeroed) header. Per-device global.
__device__ double d_hoo_matrix[64][64];
// mat[i][j] * divider, the reference's intermediate for the cheap step.
__device__ double d_hoo_matrix_div[64][64];
// matdiv * v for every nibble value v: the cheap step's addend.
__device__ double d_hoo_tab[16 * 4096];
// round(matdiv * 2^22): the Q22 kernel's cheap-step addend (times v).
__device__ uint32_t d_hoo_q22[4096];

// HTN (Hoosat): the pool's pre-PoW hash seeds the matrix directly, and the 80-byte
// first-pass pre-image prePow | ts | 32 zero | nonce64 has a constant first block,
// compressed once per job on the host (c_htn_cv); the kernel finishes the 16-byte tail.
__constant__ uint8_t  c_htn_prepow[32];
__constant__ uint32_t c_htn_cv[8];

// Generate the per-job matrix: matrixSeed = BLAKE3(header80 with nonce bytes zeroed),
// then xoshiro-fill d_hoo_matrix. xoshiro is a sequential stream -> single thread.
__global__ void hoohash_gen_matrix_kernel()
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		uint8_t masked[80];
		#pragma unroll
		for (int i = 0; i < 80; i++) masked[i] = c_hoohash_header[i];
		masked[76] = masked[77] = masked[78] = masked[79] = 0;

		uint8_t seed[32];
		blake3_256(masked, 80, seed);
		hoo_generateMatrix(seed, d_hoo_matrix, d_hoo_matrix_div);
	}
}

__global__ void hoohash_tab_kernel()
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	const double md = (&d_hoo_matrix_div[0][0])[k];
	for (int v = 0; v < 16; v++) d_hoo_tab[v * 4096 + k] = md * (double)v;
	d_hoo_q22[k] = (uint32_t)(uint64_t)llrint(md * 4194304.0);
}

__global__ void hoosat_gen_matrix_kernel()
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		uint8_t seed[32];
		#pragma unroll
		for (int i = 0; i < 32; i++) seed[i] = c_htn_prepow[i];
		hoo_generateMatrix(seed, d_hoo_matrix, d_hoo_matrix_div);
	}
}

// The matrix in d_hoo_matrix depends only on the header with the nonce zeroed. The mining
// path keys it per device by those 76 bytes; any other generation (self-tests, HTN jobs)
// and a device reset (hoohash_forget_matrix) clear the key, so the next call regenerates.
static uint8_t s_mat_key[MAX_GPUS][76];
static bool    s_mat_ok[MAX_GPUS];

static int hoo_dev(void)
{
	int d = 0;
	cudaGetDevice(&d);
	return d;
}

static void hoo_mat_forget(void)
{
	const int d = hoo_dev();
	if (d >= 0 && d < MAX_GPUS) s_mat_ok[d] = false;
}

static void hoohash_gen_all(void)
{
	hoo_mat_forget();
	hoohash_gen_matrix_kernel<<<1, 1>>>();
	hoohash_tab_kernel<<<64, 64>>>();
}

static void hoosat_gen_all(void)
{
	hoo_mat_forget();
	hoosat_gen_matrix_kernel<<<1, 1>>>();
	hoohash_tab_kernel<<<64, 64>>>();
}

// Run a transform phase once this many lanes wait (or none can step); tuned per arch.
// sm_6x also trades registers for occupancy; sm_75+ must stay without bounds.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define HOO_WAIT_K 20
#define HOOHASH_GPU_HASH_BOUNDS __launch_bounds__(128, 10)
#else
#define HOO_WAIT_K 24
#define HOOHASH_GPU_HASH_BOUNDS
#endif

// Nibble j of firstPass (high nibble first), from four big-endian words held in registers.
static __device__ __forceinline__ uint8_t hoo_nibble(const uint64_t w[4], int j)
{
	const uint64_t x = j < 16 ? w[0] : j < 32 ? w[1] : j < 48 ? w[2] : w[3];
	return (uint8_t)((x >> (60 - 4 * (j & 15))) & 0xF);
}

// Q22 scan: nibbles j.. of the current word, next one in the top 4 bits. Call after j
// changed by +1 or was reset to 0; the word is selected only every 16 steps.
static __device__ __forceinline__ void hoo_nib_next(const uint64_t w[4], int j, uint64_t& cur)
{
	if (j & 15) cur <<= 4;
	else cur = j == 0 ? w[0] : j == 16 ? w[1] : j == 32 ? w[2] : w[3];
}

// firstPass of one nonce and nonceMod.
//  PEPEPOW: firstPass = BLAKE3(header80), nonce big-endian at bytes 76..79.
//  HTN:     firstPass = BLAKE3(prePow|ts|0^32|nonce64) from the c_htn_cv midstate.
// Keep this a macro: as an inlined helper, CUDA 11.8 miscompiled the exact kernel.
#define HOO_FIRST_PASS(HTN_, nonce_, nonceHi_, firstPass_, nonceMod_)              \
	if (HTN_) {                                                                    \
		/* 16-byte final block: 8 zero bytes, then the nonce little-endian. */     \
		uint32_t m_[16];                                                           \
		for (int k = 0; k < 16; k++) m_[k] = 0;                                    \
		m_[2] = (nonce_);                                                          \
		m_[3] = (nonceHi_);                                                        \
		blake3_final(c_htn_cv, m_, 16, false, firstPass_);                         \
		nonceMod_ = (double)((nonce_) & 0xFF);                                     \
	} else {                                                                       \
		uint8_t header_[80];                                                       \
		for (int k = 0; k < 80; k++) header_[k] = c_hoohash_header[k];             \
		/* be32enc(&edata[19], nonce): nonce stored BIG-ENDIAN at bytes 76..79. */ \
		header_[76] = (uint8_t)((nonce_) >> 24);                                   \
		header_[77] = (uint8_t)((nonce_) >> 16);                                   \
		header_[78] = (uint8_t)((nonce_) >> 8);                                    \
		header_[79] = (uint8_t)(nonce_);                                           \
		blake3_256(header_, 80, firstPass_);                                       \
		nonceMod_ = (double)(hoo_read_u32le(header_ + 76) & 0xFF);                 \
	}

// hashXor and the firstPass nibbles as four big-endian words.
static __device__ __forceinline__ double hoo_prep(const uint8_t firstPass[32], uint64_t nw[4])
{
	uint32_t H[8];
	for (int k = 0; k < 8; k++) H[k] = hoo_read_u32be(firstPass + k * 4);
	for (int k = 0; k < 4; k++) {
		uint64_t w = 0;
		for (int b = 0; b < 8; b++) w = (w << 8) | firstPass[8 * k + b];
		nw[k] = w;
	}
	return (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
}

// Final BLAKE3 and the store into the 64-byte slot (cuda_checkhash_64 compares word 7
// as the MSW): PEPEPOW's big-endian digest BYTE-REVERSED, HTN's little-endian PoW as is.
template <bool HTN>
static __device__ __forceinline__ void hoo_finish(const uint8_t firstPass[32], const uint8_t scaled[32], uint32_t* slot)
{
	uint8_t result[32], digest[32];
	for (int k = 0; k < 32; k++) result[k] = firstPass[k] ^ scaled[k];
	blake3_256(result, 32, digest);

	uint8_t* out = (uint8_t*)slot;
	#pragma unroll
	for (int k = 0; k < 32; k++) out[k] = HTN ? digest[k] : digest[31 - k];
}

// Exact scan: each lane walks its own (i, j) in reference order; lanes needing the
// transform wait and are evaluated together. With a list, lane t hashes nonce
// startNonce + list[t] (the Q22 kernel's ambiguous nonces) into that nonce's slot.
template <bool HTN>
__global__ void HOOHASH_GPU_HASH_BOUNDS hoohash_gpu_hash(uint32_t threads, uint32_t startNonce, uint32_t* outputHash,
	uint32_t nonceHi, const uint32_t* list)
{
	const unsigned lanes = __activemask();
	const uint32_t t = blockDim.x * blockIdx.x + threadIdx.x;
	const bool live = t < threads;   // tail lanes still take part in the votes
	const uint32_t thread = (live && list) ? list[t] : t;

	const uint32_t nonce = startNonce + thread;
	uint8_t firstPass[32];
	double nonceMod;
	HOO_FIRST_PASS(HTN, nonce, nonceHi, firstPass, nonceMod)
	uint64_t nw[4];
	const double hashXor = hoo_prep(firstPass, nw);
	const double multiplier = 1234;

	uint8_t scaled[32];
	int i = live ? 0 : 64, j = 0;
	double prod = 0.0;
	bool low = true;          // sw <= 0.02; sw starts at 0 and carries across rows
	uint64_t pend = 0;

	for (;;) {
		const bool done = (i >= 64);
		const uint8_t v = done ? 0 : hoo_nibble(nw, j);
		const bool needT = !done && v != 0 && low;   // v == 0 adds exactly +0.0 on either branch
		const unsigned mT = __ballot_sync(lanes, needT);
		const unsigned mC = __ballot_sync(lanes, !done && !needT);
		if (!(mT | mC)) break;
		bool step = false;
		if (mT && (__popc(mT) >= HOO_WAIT_K || !mC)) {
			if (needT) {
				const double input = (d_hoo_matrix[i][j] * hashXor * (double)v + nonceMod);
				prod += hoo_SafeComplexTransform(input) * (double)v * multiplier;
				step = true;
			}
		} else if (!done && !needT) {
			if (v) prod += d_hoo_tab[v * 4096 + i * 64 + j];
			step = true;
		}
		if (step) {
			low = hoo_sw_low(prod);
			if (++j == 64) {
				const uint64_t pv = (uint64_t)prod;
				if (i & 1) scaled[i >> 1] = (uint8_t)((pend + pv) & 0xFF);
				else pend = pv;
				i++; j = 0; prod = 0.0;
			}
		}
	}
	if (!live) return;
	hoo_finish<HTN>(firstPass, scaled, outputHash + thread * 16);
}

// ---------------------------------------------------------------------------
// Q22 scan: P = row sum mod 2^32 with 22 fraction bits (the wrap is the reference's
// mod 1024); E = error bound on P in half units. SLACK covers the reference's own
// double roundings within a row.
#define HOO_Q22_B     85899345u   // floor(0.02 * 1024 * 2^22)
#define HOO_Q22_SLACK 2u
#define HOO_Q22_TPB   128u        // 16 KB shared table per block
#define HOO_Q22_WAIT  10          // heavy phase once this many lanes wait
#define HOO_Q22_BURST 16          // cheap steps per pass while no lane waits

// Blocks/SM as the 16 KB table allows: 6 on sm_6x (96 KB), 5 on sm_80+ (100 KB, 1 KB
// reserved per block). Uncapped, the HTN kernel takes 98 registers = 4 blocks/SM.
// sm_75 (64 KB) is held at 4 by shared memory anyway.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define HOO_Q22_BOUNDS __launch_bounds__(HOO_Q22_TPB, 6)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define HOO_Q22_BOUNDS __launch_bounds__(HOO_Q22_TPB, 5)
#else
#define HOO_Q22_BOUNDS
#endif

// sw <= 0.02 decision; flags the nonce if P is within the bound of HOO_Q22_B or of the
// wrap. E == 0: all terms were 0, P is exact.
static __device__ __forceinline__ void hoo_q22_decide(uint32_t P, uint32_t E, bool& low, bool& amb)
{
	const uint32_t e = ((E + 1u) >> 1) + HOO_Q22_SLACK;
	if (E && ((uint32_t)(P - (HOO_Q22_B - e)) <= 2u * e + 1u || (uint32_t)(P + e) <= 2u * e)) amb = true;
	low = P <= HOO_Q22_B;
}

// Row end: the row byte is P >> 22; flags the nonce if the fraction is within the bound
// of an integer.
static __device__ __forceinline__ void hoo_q22_row_end(uint32_t& P, uint32_t& E, int& i, int& j,
	uint32_t& pend, uint8_t scaled[32], bool& amb)
{
	const uint32_t fr = P & 0x3FFFFFu, e = ((E + 1u) >> 1) + HOO_Q22_SLACK;
	if (E && (fr <= e || fr >= 0x400000u - e)) amb = true;
	if (i & 1) scaled[i >> 1] = (uint8_t)(pend + (P >> 22)); else pend = P >> 22;
	i++; j = 0; P = 0; E = 0;
}

// Ambiguous nonces are appended to ambList[1..], count in ambList[0] (zeroed by the host).
template <bool HTN>
__global__ void HOO_Q22_BOUNDS hoohash_q22_hash(uint32_t threads, uint32_t startNonce,
	uint32_t* outputHash, uint32_t nonceHi, uint32_t* ambList)
{
	__shared__ uint32_t s_tab[4096];
	for (int k = threadIdx.x; k < 4096; k += blockDim.x) s_tab[k] = d_hoo_q22[k];
	__syncthreads();

	const unsigned lanes = __activemask();
	const uint32_t thread = blockDim.x * blockIdx.x + threadIdx.x;
	const bool live = thread < threads;

	const uint32_t nonce = startNonce + thread;
	uint8_t firstPass[32];
	double nonceMod;
	HOO_FIRST_PASS(HTN, nonce, nonceHi, firstPass, nonceMod)
	uint64_t nw[4];
	const double hashXor = hoo_prep(firstPass, nw);

	uint8_t scaled[32];
	int i = live ? 0 : 64, j = 0;
	uint32_t P = 0, E = 0, pend = 0;
	bool low = true, amb = false;
	uint64_t cur = nw[0];   // hoo_nib_next state: nibble j in bits 63..60

	for (;;) {
		const bool done = (i >= 64);
		uint32_t v = done ? 0 : (uint32_t)(cur >> 60);
		const bool needT = !done && v != 0 && low;
		const unsigned mT = __ballot_sync(lanes, needT);
		const unsigned mC = __ballot_sync(lanes, !done && !needT);
		if (!(mT | mC)) break;
		if (mT && (__popc(mT) >= HOO_Q22_WAIT || !mC)) {
			if (needT) {
				const double input = (d_hoo_matrix[i][j] * hashXor * (double)v + nonceMod);
				uint32_t q, eh;
				if (!fx_term(input, v * 1234u, q, eh)) {
					// outside the fixed-point range: the exact term, rounded to Q22
					const double t = hoo_SafeComplexTransform(input) * (double)v * 1234.0;
					q = (uint32_t)(uint64_t)llrint(t * 4194304.0);
					eh = 1u;
				}
				P += q;
				E += eh;
				hoo_q22_decide(P, E, low, amb);
				if (++j == 64) hoo_q22_row_end(P, E, i, j, pend, scaled, amb);
				hoo_nib_next(nw, j, cur);
			}
		} else if (!done && !needT) {
			#pragma unroll 1
			for (int b = 0; b < HOO_Q22_BURST; b++) {
				P += s_tab[i * 64 + j] * v;
				E += v;
				hoo_q22_decide(P, E, low, amb);
				if (++j == 64) {
					hoo_q22_row_end(P, E, i, j, pend, scaled, amb);
					if (i >= 64) break;
				}
				hoo_nib_next(nw, j, cur);
				v = (uint32_t)(cur >> 60);
				if (low && v) break;   // the next step is heavy
			}
		}
	}
	if (!live) return;
	if (amb) ambList[1 + atomicAdd(&ambList[0], 1u)] = thread;
	else hoo_finish<HTN>(firstPass, scaled, outputHash + thread * 16);
}

// One mining launch: Q22 kernel, then the exact kernel on its ambiguous nonces.
// d_amb holds 1 + threads words. Returns false on a CUDA error, or on an ambiguous
// count above threads (*overflow set): each thread appends at most once, so that is a
// broken kernel, not a resource fault, and the self-test must fail on it.
template <bool HTN>
static bool hoo_scan(uint32_t threads, uint32_t startNonce, uint32_t nonceHi, uint32_t* d_hash, uint32_t* d_amb,
	bool* overflow = NULL)
{
	if (cudaMemsetAsync(d_amb, 0, sizeof(uint32_t)) != cudaSuccess) return false;
	hoohash_q22_hash<HTN><<<(threads + HOO_Q22_TPB - 1) / HOO_Q22_TPB, HOO_Q22_TPB>>>(threads, startNonce, d_hash, nonceHi, d_amb);
	uint32_t n = 0;
	if (cudaMemcpy(&n, d_amb, sizeof(n), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
	if (n > threads) {
		if (overflow) *overflow = true;
		return false;
	}
	if (n) hoohash_gpu_hash<HTN><<<(n + 63) / 64, 64>>>(n, startNonce, d_hash, nonceHi, d_amb + 1);
	return cudaGetLastError() == cudaSuccess;
}

extern "C" void hoohash_setBlock(const void* endiandata)
{
	cudaMemcpyToSymbol(c_hoohash_header, endiandata, 80, 0, cudaMemcpyHostToDevice);
}

// endiandata = the header just passed to hoohash_setBlock.
// The device memory was reset or freed: the cached matrix is gone.
extern "C" void hoohash_forget_matrix(void)
{
	hoo_mat_forget();
}

extern "C" void hoohash_gen_matrix(const void* endiandata)
{
	const int d = hoo_dev();
	const bool keyed = d >= 0 && d < MAX_GPUS;
	if (keyed && s_mat_ok[d] && memcmp(s_mat_key[d], endiandata, 76) == 0)
		return;
	hoohash_gen_all();
	if (keyed) {
		memcpy(s_mat_key[d], endiandata, 76);
		s_mat_ok[d] = true;
	}
}

extern "C" bool hoohash_cpu_hash(uint32_t threads, uint32_t startNonce, uint32_t* d_hash, uint32_t* d_amb)
{
	return hoo_scan<false>(threads, startNonce, 0, d_hash, d_amb);
}

// HTN job: matrix from prePow, first-pass midstate over prePow | ts LE | 24 zero bytes.
extern "C" void hoosat_setJob(const uint8_t prePow[32], int64_t ts)
{
	uint8_t blk[64];
	memcpy(blk, prePow, 32);
	for (int i = 0; i < 8; i++) blk[32 + i] = (uint8_t)((uint64_t)ts >> (8 * i));
	memset(blk + 40, 0, 24);
	uint32_t cv[8];
	blake3_prefix(blk, 1, cv);
	cudaMemcpyToSymbol(c_htn_prepow, prePow, 32, 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(c_htn_cv, cv, sizeof(cv), 0, cudaMemcpyHostToDevice);
	hoosat_gen_all();
}

extern "C" bool hoosat_cpu_hash(uint32_t threads, uint32_t startNonce, uint32_t nonceHi, uint32_t* d_hash, uint32_t* d_amb)
{
	return hoo_scan<true>(threads, startNonce, nonceHi, d_hash, d_amb);
}

// Real-block KAT (height 0x4734dd): this GPU's libdevice must match consensus libm (glibc).
// Header is the raw 80-byte on-chain serialization; expected is the big-endian block hash.
static const uint8_t hoohash_kat_header[80] = {
	0x00,0x40,0x00,0x20, 0xdf,0x13,0xf8,0xc7, 0x24,0x3b,0x6b,0x22, 0x6c,0x33,0x99,0xf4,
	0x85,0xe9,0x02,0x34, 0x7e,0x41,0xba,0x37, 0x0e,0x0c,0x8f,0xea, 0x75,0x67,0x2f,0x45,
	0x01,0x00,0x00,0x00, 0x22,0xda,0x19,0x46, 0xe7,0xdb,0xa6,0x53, 0x52,0xae,0x0f,0x65,
	0xce,0x77,0xdc,0xff, 0x51,0x05,0xe2,0xf4, 0x6a,0x44,0x3e,0x3a, 0x86,0xbb,0x35,0x9b,
	0xb6,0x78,0x8b,0xf9, 0x62,0xa2,0x41,0x6a, 0x33,0xce,0x01,0x1d, 0x4d,0x94,0xe7,0x55
};
static const uint8_t hoohash_kat_expected[32] = {
	0x00,0x00,0x00,0x01, 0x3e,0x74,0xaa,0xd7, 0x1e,0x79,0xfd,0x0e, 0x33,0x03,0xc5,0x14,
	0xaf,0x06,0xbc,0x1b, 0x9f,0x26,0xd6,0xa9, 0x94,0xb6,0x5e,0xb6, 0x6d,0x17,0x84,0x5d
};

// Hash n nonces from startNonce with the current job, either through the mining path
// (Q22 + fallback) or the exact kernel alone. out receives the first 32 bytes of each
// 64-byte slot. Returns false on a CUDA failure or an ambiguous-list overflow; only
// the former goes through selftest_cuda_fault(), the latter fails the self-test.
template <bool HTN>
static bool hoo_run(bool exact, uint32_t n, uint32_t startNonce, uint32_t nonceHi, uint8_t* out, uint32_t* ambOut)
{
	uint32_t *d_out = NULL, *d_amb = NULL;
	if (cudaMalloc(&d_out, (size_t)n * 64) != cudaSuccess)
		return selftest_cuda_fault();
	if (cudaMalloc(&d_amb, ((size_t)n + 1) * sizeof(uint32_t)) != cudaSuccess) {
		cudaFree(d_out);
		return selftest_cuda_fault();
	}
	bool ok, overflow = false;
	if (exact) {
		hoohash_gpu_hash<HTN><<<(n + 63) / 64, 64>>>(n, startNonce, d_out, nonceHi, NULL);
		ok = cudaGetLastError() == cudaSuccess;
	} else
		ok = hoo_scan<HTN>(n, startNonce, nonceHi, d_out, d_amb, &overflow);
	if (overflow) {
		cudaFree(d_out);
		cudaFree(d_amb);
		return false;
	}
	ok = ok && cudaDeviceSynchronize() == cudaSuccess;
	for (uint32_t k = 0; ok && k < n; k++)
		ok = cudaMemcpy(out + 32 * (size_t)k, (uint8_t*)d_out + 64 * (size_t)k, 32, cudaMemcpyDeviceToHost) == cudaSuccess;
	if (ok && ambOut)
		ok = cudaMemcpy(ambOut, d_amb, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
	cudaFree(d_out);
	cudaFree(d_amb);
	return ok ? true : selftest_cuda_fault();
}

// Mining path vs exact kernel over HOO_DIFF_N nonces of the current job: every digest
// must match, and the range must have sent nonces to the fallback (else it proved
// nothing about the bound).
#define HOO_DIFF_N 4133u   // not a multiple of either block size: ragged tails on both kernels
template <bool HTN>
static void hoo_diff(uint32_t startNonce, uint32_t nonceHi, bool& same, uint32_t& amb)
{
	uint8_t* a = (uint8_t*)malloc(32 * HOO_DIFF_N);
	uint8_t* b = (uint8_t*)malloc(32 * HOO_DIFF_N);
	same = false; amb = 0;
	if (a && b
		&& hoo_run<HTN>(false, HOO_DIFF_N, startNonce, nonceHi, a, &amb)
		&& hoo_run<HTN>(true, HOO_DIFF_N, startNonce, nonceHi, b, NULL))
		same = amb > 0 && memcmp(a, b, 32 * HOO_DIFF_N) == 0;
	free(a); free(b);
}

// One header through the mining path (exact = false) or the exact kernel. Returns false
// only on a CUDA failure.
static bool hoohash_kat_run(const uint8_t hdr[80], uint32_t nonce, bool exact, uint8_t out_be[32])
{
	if (cudaMemcpyToSymbol(c_hoohash_header, hdr, 80, 0, cudaMemcpyHostToDevice) != cudaSuccess)
		return selftest_cuda_fault();
	hoohash_gen_all();

	uint8_t got[32];
	if (!hoo_run<false>(exact, 1, nonce, 0, got, NULL))
		return false;
	// Stored byte-reversed; un-reverse to big-endian.
	for (int i = 0; i < 32; i++) out_be[i] = got[31 - i];
	return true;
}

// The CPU reference that re-verifies every candidate (hoohash.cu).
extern "C" void hoohash_ref_hash(const void* hdr80, uint8_t out_be[32]);

// Init self-test, fail-closed.
//   kat   - the real block above must hash to its published digest through the mining path.
//   exact - and through the exact kernel alone (the fallback path).
//   diff  - mining path == exact kernel over a range of the same job, with fallbacks in it.
//   neg   - a flipped header bit must change the digest.
//   cpu   - the CPU reference must hash the same block to the same digest, or it
//           would reject every share.
extern "C" bool hoohash_device_selftest(int thr_id)
{
	uint8_t got[32], ex[32], neg[32], cpu[32];
	bool kat_ok = false, exact_ok = false, diff_ok = false, neg_ok = false;
	uint32_t amb = 0;

	hoohash_ref_hash(hoohash_kat_header, cpu);
	const bool cpu_ok = (memcmp(cpu, hoohash_kat_expected, 32) == 0);

	if (hoohash_kat_run(hoohash_kat_header, 0x4d94e755u, false, got))
		kat_ok = (memcmp(got, hoohash_kat_expected, 32) == 0);
	if (hoohash_kat_run(hoohash_kat_header, 0x4d94e755u, true, ex))
		exact_ok = (memcmp(ex, hoohash_kat_expected, 32) == 0);
	hoo_diff<false>(0x4d94e755u - 2000u, 0, diff_ok, amb);   // job still the KAT header

	uint8_t bad[80];
	memcpy(bad, hoohash_kat_header, 80);
	bad[13] ^= 0x08;
	if (hoohash_kat_run(bad, 0x4d94e755u, false, neg))
		neg_ok = (memcmp(neg, got, 32) != 0);

	// Never leave the flipped header or its matrix in the device symbols.
	cudaMemcpyToSymbol(c_hoohash_header, hoohash_kat_header, 80, 0, cudaMemcpyHostToDevice);
	hoohash_gen_all();

	const bool passed = kat_ok && exact_ok && diff_ok && neg_ok && cpu_ok;
	if (!passed)
		gpulog(LOG_ERR, thr_id, "HoohashV110 self-test FAILED (kat %d exact %d diff %d [%u fallbacks] neg %d cpu %d)"
			" -- libdevice or host libm != consensus libm?", (int)kat_ok, (int)exact_ok, (int)diff_ok, amb,
			(int)neg_ok, (int)cpu_ok);

	return selftest_gate(thr_id, "HoohashV110", passed);
}

// ---------------------------------------------------------------------------
// HTN self-test: HTND mainnet vector 0 (block f0e9a631...), the first of the 183
// vectors the CPU harness checks.
static const uint8_t hoosat_kat_prepow[32] = {
	0x1a,0x15,0xbf,0xf2, 0x4e,0xb2,0x72,0xda, 0x4a,0xdc,0x88,0x0d, 0xba,0x1d,0xd1,0x7c,
	0xee,0x20,0x4d,0xc1, 0x2d,0x03,0x9e,0x92, 0xe7,0x6b,0x2d,0xc7, 0x34,0xe1,0x7c,0x73
};
static const int64_t  hoosat_kat_ts    = 1791717730261LL;
static const uint64_t hoosat_kat_nonce = 81001670438518223ULL;   // 0x011fc697:10b37dcf
// The multiplication's output bytes (the 4th submit param); read little-endian they are
// the PoW value 00000007c012c6b7...4bf3579bf5.
static const uint8_t hoosat_kat_expected[32] = {
	0xf5,0x9b,0x57,0xf3, 0x4b,0x7d,0x95,0x3e, 0x00,0x3e,0x00,0x28, 0x0d,0xaf,0x9a,0x9a,
	0xfa,0xcb,0x2e,0xa7, 0xd1,0x85,0x36,0x34, 0xb7,0xc6,0x12,0xc0, 0x07,0x00,0x00,0x00
};

static bool hoosat_kat_run(const uint8_t prePow[32], int64_t ts, uint64_t nonce, bool exact, uint8_t out[32])
{
	hoosat_setJob(prePow, ts);
	return hoo_run<true>(exact, 1, (uint32_t)nonce, (uint32_t)(nonce >> 32), out, NULL);
}

// The CPU reference that re-verifies every HTN candidate (hoohash.cu).
extern "C" void hoosat_ref_pow(const uint8_t prePow[32], int64_t ts, uint64_t nonce, uint8_t out[32]);

// Fail-closed: kat (mining path = mainnet vector), exact (exact kernel = vector), diff
// (mining path == exact kernel over a range, with fallbacks in it), neg (nonce bit 32
// flipped must change the digest, which also exercises the high nonce word), cpu
// (re-verify path = vector). The caller uploads its own job afterwards, so the KAT job
// left in the symbols is harmless.
extern "C" bool hoosat_device_selftest(int thr_id)
{
	uint8_t got[32], ex[32], neg[32], cpu[32];
	bool kat_ok = false, exact_ok = false, diff_ok = false, neg_ok = false;
	uint32_t amb = 0;

	hoosat_ref_pow(hoosat_kat_prepow, hoosat_kat_ts, hoosat_kat_nonce, cpu);
	const bool cpu_ok = (memcmp(cpu, hoosat_kat_expected, 32) == 0);

	if (hoosat_kat_run(hoosat_kat_prepow, hoosat_kat_ts, hoosat_kat_nonce, false, got))
		kat_ok = (memcmp(got, hoosat_kat_expected, 32) == 0);
	if (hoosat_kat_run(hoosat_kat_prepow, hoosat_kat_ts, hoosat_kat_nonce, true, ex))
		exact_ok = (memcmp(ex, hoosat_kat_expected, 32) == 0);
	hoo_diff<true>((uint32_t)hoosat_kat_nonce - 2000u, (uint32_t)(hoosat_kat_nonce >> 32), diff_ok, amb);
	if (hoosat_kat_run(hoosat_kat_prepow, hoosat_kat_ts, hoosat_kat_nonce ^ (1ULL << 32), false, neg))
		neg_ok = (memcmp(neg, got, 32) != 0);

	const bool passed = kat_ok && exact_ok && diff_ok && neg_ok && cpu_ok;
	if (!passed)
		gpulog(LOG_ERR, thr_id, "HoohashV110 (HTN) self-test FAILED (kat %d exact %d diff %d [%u fallbacks] neg %d cpu %d)"
			" -- libdevice or host libm != consensus libm?", (int)kat_ok, (int)exact_ok, (int)diff_ok, amb,
			(int)neg_ok, (int)cpu_ok);

	return selftest_gate(thr_id, "HoohashV110 (HTN)", passed);
}
