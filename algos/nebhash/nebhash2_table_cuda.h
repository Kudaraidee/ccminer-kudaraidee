#ifndef NEB_NEBHASH2_TABLE_CUDA_H
#define NEB_NEBHASH2_TABLE_CUDA_H
// Nonce scan of nebhash v2 (spec/nebhash-v2.md) on a CUDA device from a table of per-sample gradients. The miner checks
// that tickets match pow/ref/nebhash2.c bit for bit. For each model the host evaluates every sample of the dataset once with neb2_sample_grad and uploads
// one row per sample; an attempt then reads its 16 rows, adds them, clips the sum and hashes the digest. The status
// values are cudaError_t codes; 0 is success. A handle belongs to one device and must be used from one thread at a
// time.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct neb2t_scan neb2t_scan;

// Values contains n x nin entries in 0..7, labels contains n entries in 0..1, and weights are in model order.
// Handles with identical dataset contents and weights share the host table. Each device gets its own copy.
int neb2t_scan_open(int device, int arch, const uint8_t *values, const uint8_t *labels, uint32_t n, const int8_t *weights,
                    uint32_t capacity, uint32_t max_hits, neb2t_scan **out);
// Reuses or builds the shared host table for these weights and uploads it on this handle's device.
int neb2t_scan_set_model(neb2t_scan *s, const int8_t *weights);
// Scan functions report the number of hits copied, at most the handle's max_hits.
// Scans count nonces from start and reports hits whose ticket is at most bound.
int neb2t_scan_run(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound,
                   uint32_t *hits, uint32_t *nhits);
// Evaluates both models in slot order and compares the combined ticket.
int neb2t_scan_combined(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                        uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits);
// Optional model-local unordered pair tables, including repeated draws.
typedef struct {
  uint32_t active[2];
  uint64_t table_bytes, free_bytes;
  const char *reason;
} neb2t_pair_info;
int neb2t_prepare_pairs(neb2t_scan *first, neb2t_scan *second, neb2t_pair_info *info);
// One bounded build step on the less dense slot. Only complete tables can scan.
int neb2t_build_triples(neb2t_scan *first, neb2t_scan *second, uint32_t *built, uint32_t *total);
int neb2t_scan_compact(neb2t_scan *first, neb2t_scan *second, const uint8_t *header,
                       uint32_t start, uint32_t count, const uint8_t *bound,
                       uint32_t *hits, uint32_t *nhits, uint32_t *evaluated, int hybrid,
                       unsigned threads);
int neb2t_scan_pairs(neb2t_scan *first, neb2t_scan *second, const uint8_t *header,
                     uint32_t start, uint32_t count, const uint8_t *bound,
                     uint32_t *hits, uint32_t *nhits, uint32_t *evaluated, unsigned threads);
// Direct requires at most one active draw in EACH model; sparse requires
// that condition in at least one model and walks the other as needed.
// Only complete tickets count toward *evaluated.
int neb2t_scan_combined_direct(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                               uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits,
                               uint32_t *evaluated);
int neb2t_scan_combined_sparse(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                               uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits,
                               uint32_t *evaluated);

// Sparse scan: of the nonces start .. start + count - 1 (no capacity limit), evaluates only the attempts whose
// 16 draws hold at most one sample with a non-zero gradient (their digest is precomputed), and reports those whose
// ticket is not above bound. *evaluated gets the number of attempts evaluated: the work done, for the hash rate.
int neb2t_scan_run_sparse(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound,
                          uint32_t *hits, uint32_t *nhits, uint32_t *evaluated);
// Self-test of the sparse scan: the nonce and the ticket (32 bytes, little-endian words) of up to max attempts the
// sparse scan evaluates in that range, in no particular order; *ndump gets their number.
int neb2t_scan_sparse_dump(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, uint32_t max,
                           uint32_t *nonces, uint8_t *tickets, uint32_t *ndump);
// Samples of the current model with a non-zero gradient.
uint32_t neb2t_scan_active(const neb2t_scan *s);
// Active sample bitmap for the current model, valid until it is replaced or closed.
const uint32_t *neb2t_scan_flags(const neb2t_scan *s);
// Threads per attempt the scan uses for the current model; 0 while it is still timing both shapes (sm_6x, after each
// model build; the timed launches are ordinary scans).
// Pin a combined launch shape for correctness tests, or pass 0 to resume tuning.
void neb2t_scan_pin_combined_threads(neb2t_scan *s, int threads);
// Combined launch shape for this model, or 0 while tuning.
int neb2t_scan_combined_threads(const neb2t_scan *s);
int neb2t_scan_threads(const neb2t_scan *s);
// Launch shapes the scan may choose between (1, or 2 on sm_6x), and pinning one of them (i = -1: automatic again) so
// a self-test can check each; a pinned scan does not time its launches.
int neb2t_scan_shapes(const neb2t_scan *s);
void neb2t_scan_pin_shape(neb2t_scan *s, int i);
void neb2t_scan_close(neb2t_scan *s);

#ifdef __cplusplus
}
#endif
#endif
