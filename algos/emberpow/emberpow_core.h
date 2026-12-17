// SPDX-License-Identifier: GPL-3.0-or-later
//
// EmberPow core C interface. Isolates the ethash/C++-STL world (DAG state
// machine, NVRTC JIT, host ProgPoW reverify) from ccminer's bridge translation
// unit, which includes miner.h -- and miner.h pulls compat/stdbool.h, which
// macroizes `bool` and is incompatible with the C++ standard library headers
// ethash needs. The two never share a TU; they talk only through these
// plain-C signatures.

#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Callbacks on the mining thread only.
int emberpow_duty(int thr_id);
int emberpow_dag_control(int thr_id, uint32_t done, uint32_t total, double seconds);
void emberpow_log_tuning(int thr_id, uint64_t period, double baseline, double fast256,
                         double fast512, int winner);
void emberpow_log_jit(int thr_id, uint64_t period, const char* status, double compile_ms,
                      double lookup_ms, uint64_t hits, uint64_t misses);
void emberpow_log_block_tuning(int thr_id, uint32_t tpb, double r128, double r256, double r512);

// Opaque per-GPU core handle.
void* emberpow_core_create(int sm_arch, int thr_id);
void  emberpow_core_destroy(void* h);

// Ensure the DAG for `height`'s epoch is resident (may block on epoch change).
// Returns 1 on success, -1 on thermal pause, 0 on failure; *regenerated (if non-null) is set to 1 if
// a (re)build happened this call.
int emberpow_core_ensure(void* h, int height, int* regenerated);

// One-time differential self-test on the resident DAG (GPU == host + a negative
// check). Returns 1 on pass. Requires a prior successful ensure().
int emberpow_core_selftest(void* h, int height);

// Match the miner's submission slots. Each solution has its own full nonce
// and mix: a low 32-bit nonce alone is insufficient for mining.submit.
enum { EMBERPOW_MAX_SHARES = 7 };
struct emberpow_share {
    uint64_t nonce;
    unsigned char mix[32];
    unsigned char final_hash[32];
};
struct work;
void emberpow_select_share(int thr_id, struct work* work, int slot);

// Returns the number of CPU-verified shares, -1 on CUDA failure or -2 if
// every candidate failed verification.
int emberpow_core_search(void* h, const unsigned char* header32, uint64_t start_nonce,
    const unsigned char* target32, int height, uint32_t throughput, int duty,
    struct emberpow_share* shares);

#ifdef __cplusplus
}
#endif
