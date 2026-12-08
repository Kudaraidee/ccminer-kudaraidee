// SPDX-License-Identifier: GPL-3.0-or-later
//
// ProgPoW-family core (see ppmulti_core.h). The ethash/C++-STL side of the port:
// epoch/DAG state machine, per-period NVRTC kernel, device buffers, and the host
// ProgPoW reference (progpow_pp) used to re-verify every GPU candidate before it
// is reported. Mirrors algos/kawpow/kawpow_core.cpp; the variant is selected by
// the pp_params passed to ppmulti_core_create. No ccminer headers here.

#include "ppmulti_core.h"

#include <cuda_runtime.h>
#include <cuda.h>

#include "ppmulti_jit.h"
#include "ppmulti_dag.h"
#include "ppmulti_epoch.h"
#include "progpow_pp.hpp"

#include "../kawpow/ethash/ethash.hpp"
#include "../kawpow/ethash/ethash.h"
#include "../kawpow/ethash/ethash-internal.hpp"  // ethash::is_less_or_equal

#include <cstdio>
#include <cstring>

namespace {

struct core_state
{
    pp_params params;
    int sm_arch = 86;
    ppmulti_dag dag;
    ppmulti_jit* jit = nullptr;
    uint32_t* d_header = nullptr;
    ppmulti_result* d_result = nullptr;
    const ethash::epoch_context* host_ctx = nullptr;
    int host_epoch = -1;

    ~core_state()
    {
        if (jit) delete jit;
        if (d_header) cudaFree(d_header);
        if (d_result) cudaFree(d_result);
        if (host_ctx)
            ethash_destroy_epoch_context(const_cast<ethash_epoch_context*>(host_ctx));
    }
};

static uint64_t target_top64(const unsigned char* t)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | t[i];
    return v;
}

// Cached host epoch context (light path) for reverify + self-test. Returns
// nullptr if the context could not be built (e.g. OOM), never a null reference.
const ethash::epoch_context* host_ctx_for(core_state* s, int epoch)
{
    if (!s->host_ctx || s->host_epoch != epoch) {
        if (s->host_ctx)
            ethash_destroy_epoch_context(const_cast<ethash_epoch_context*>(s->host_ctx));
        s->host_ctx = nullptr;
        s->host_epoch = -1;
        // Same per-variant seed/light/full epochs as the GPU DAG (ppmulti_dag), so
        // host re-verification matches the kernel exactly.
        int se, le, fe;
        pp_dag_epochs(s->params, epoch, &se, &le, &fe);
        s->host_ctx = pp_create_epoch_context(se, le, fe, s->params.seal_mode == PP_SEAL_ZANO);
        if (!s->host_ctx) {
            fprintf(stderr, "ppmulti_core: host epoch context for epoch %d could not be built\n", epoch);
            return nullptr;
        }
        s->host_epoch = epoch;
    }
    return s->host_ctx;
}

ethash::hash256 header_from_bytes(const unsigned char* b)
{
    ethash::hash256 h;
    memcpy(h.bytes, b, 32);
    return h;
}

// Report and clear a CUDA runtime error. Clearing keeps a single bad memcpy or
// memset from wedging every later call on the thread.
bool cuda_ok(cudaError_t e, const char* what)
{
    if (e == cudaSuccess) return true;
    fprintf(stderr, "ppmulti_core: %s failed: %s\n", what, cudaGetErrorString(e));
    cudaGetLastError();
    return false;
}

// Check a driver-API result. The search/self-test kernels are launched through
// the driver API, so their asynchronous failures surface at cuCtxSynchronize().
bool cu_ok(CUresult r, const char* what)
{
    if (r == CUDA_SUCCESS) return true;
    const char* es = nullptr;
    cuGetErrorString(r, &es);
    fprintf(stderr, "ppmulti_core: %s failed: %s\n", what, es ? es : "?");
    return false;
}

} // namespace

extern "C" void* ppmulti_core_create(int sm_arch, const pp_params* p)
{
    core_state* s = new core_state();
    s->params = *p;
    s->sm_arch = sm_arch;
    s->jit = new ppmulti_jit(sm_arch, s->params);
    if (cudaMalloc(&s->d_header, 32) != cudaSuccess) { delete s; return nullptr; }
    if (cudaMalloc(&s->d_result, sizeof(ppmulti_result)) != cudaSuccess) { delete s; return nullptr; }
    return s;
}

extern "C" void ppmulti_core_destroy(void* h)
{
    if (h) delete static_cast<core_state*>(h);
}

// Consensus known-answer test for the ProgPoWZ host reference. The expected
// bytes were produced by zano-project/zano's own libethash
// (contrib/ethereum/libethash/progpow.cpp + ethash.cpp, where
// full_dataset_item_parents = 256) for height 300000, header bytes 0x00..0x1f
// and nonce 0x1122334455667788. Host re-verification is what decides whether a
// found share is submitted, so this guards it against silent divergence from
// Zano consensus (the GPU self-test alone cannot detect a wrong reference).
//
// Returns 1 on match, 0 on mismatch, -1 if the check could not run. Result is
// cached for the lifetime of the process; the epoch context is temporary.
extern "C" int ppmulti_core_kat(const pp_params* p)
{
    if (!p || p->seal_mode != PP_SEAL_ZANO)
        return 1;  // only the Zano lane/seed layout has a built-in vector

    static int cached = -2;  // -2 = not run yet
    if (cached != -2) return cached;

    static const unsigned char expected_mix[32] = {
        0x80, 0x60, 0xd9, 0x30, 0xa2, 0xec, 0x0f, 0xa9,
        0x5a, 0xe4, 0x25, 0x46, 0x2b, 0x7f, 0x1c, 0x56,
        0xfc, 0xf8, 0x3f, 0xf6, 0x21, 0x41, 0xe3, 0x01,
        0xe7, 0xad, 0x52, 0x10, 0xab, 0x6d, 0x17, 0x10 };
    static const unsigned char expected_final[32] = {
        0x61, 0xd5, 0x9f, 0x36, 0x2c, 0xac, 0xca, 0x52,
        0xd8, 0xe8, 0xe8, 0x89, 0x6b, 0x49, 0xae, 0xd8,
        0x5f, 0x58, 0x15, 0x1b, 0x1a, 0x0b, 0xf1, 0x5f,
        0xc4, 0x96, 0xca, 0xbe, 0x48, 0x9d, 0xc3, 0x82 };

    const int height = 300000;
    const int epoch = height / p->epoch_length;
    ethash::epoch_context* ctx = pp_create_epoch_context(epoch, epoch, epoch, true);
    if (!ctx) {
        fprintf(stderr, "ppmulti_core: ProgPoWZ KAT could not build an epoch context\n");
        return cached = -1;
    }

    ethash::hash256 header;
    for (int i = 0; i < 32; ++i) header.bytes[i] = (unsigned char)i;
    const ethash::result r =
        progpow_pp::hash(*ctx, *p, height, header, 0x1122334455667788ULL);
    ethash_destroy_epoch_context(ctx);

    const bool ok = memcmp(r.mix_hash.bytes, expected_mix, 32) == 0
                 && memcmp(r.final_hash.bytes, expected_final, 32) == 0;
    if (!ok) {
        fprintf(stderr, "ppmulti_core: ProgPoWZ consensus KAT FAILED "
            "(host reference diverged from Zano)\n");
        return cached = 0;
    }
    fprintf(stderr, "ppmulti_core: ProgPoWZ consensus KAT passed\n");
    return cached = 1;
}

extern "C" int ppmulti_core_ensure(void* h, int height, int* regenerated)
{
    core_state* s = static_cast<core_state*>(h);
    const int epoch = height / s->params.epoch_length;
    int se, le, fe;
    pp_dag_epochs(s->params, epoch, &se, &le, &fe);
    bool re = false;
    bool ok = s->dag.ensure(se, le, fe, &re, s->params.seal_mode == PP_SEAL_ZANO);
    if (regenerated) *regenerated = re ? 1 : 0;
    return ok ? 1 : 0;
}

extern "C" int ppmulti_core_selftest(void* h, int height)
{
    core_state* s = static_cast<core_state*>(h);
    const int epoch = height / s->params.epoch_length;
    const uint64_t period = (uint64_t)height / (uint64_t)s->params.period_length;
    const uint32_t items = s->dag.dataset_items_128() / 2u;  // 256-byte items
    CUfunction fn;
    if (!s->jit->get(period, items, &fn)) return -1;

    unsigned char hdr[32];
    for (int i = 0; i < 32; i++) hdr[i] = (unsigned char)(i * 7 + 1);
    const uint64_t start = 0x0123456789abcd00ULL;

    cudaError_t err = cudaMemcpy(s->d_header, hdr, 32, cudaMemcpyHostToDevice);
    if (err == cudaSuccess)
        err = cudaMemset(s->d_result, 0, sizeof(ppmulti_result));
    if (!cuda_ok(err, "self-test setup")) return -1;

    CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
    CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
    CUdeviceptr dres = (CUdeviceptr)s->d_result;
    uint64_t start_nonce = start;
    uint64_t target = ~0ull;  // accept anything
    uint32_t hack_false = 0;
    void* args[] = { &dhdr, &start_nonce, &ddag, &target, &dres, &hack_false };
    if (cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS)
        return -1;
    if (!cu_ok(cuCtxSynchronize(), "self-test kernel")) return -1;

    ppmulti_result r{};
    if (!cuda_ok(cudaMemcpy(&r, s->d_result, sizeof(r), cudaMemcpyDeviceToHost),
            "self-test result readback"))
        return -1;
    if (!r.found) return -1;  // every nonce should pass target = ~0
    if (r.nonce_lo >= 32) return -1;  // kernel wrote an out-of-range thread id

    const ethash::epoch_context* ctx = host_ctx_for(s, epoch);
    if (!ctx) return -1;

    const uint64_t nonce = start + r.nonce_lo;
    ethash::hash256 h256 = header_from_bytes(hdr);
    ethash::result hr = progpow_pp::hash(*ctx, s->params, height, h256, nonce);
    if (memcmp(r.mix, hr.mix_hash.bytes, 32) != 0 ||
        memcmp(r.final, hr.final_hash.bytes, 32) != 0)
        return 0;
    // Negative: a flipped header bit must change the final hash.
    h256.bytes[0] ^= 0x01;
    ethash::result hr2 = progpow_pp::hash(*ctx, s->params, height, h256, nonce);
    if (memcmp(hr2.final_hash.bytes, hr.final_hash.bytes, 32) == 0)
        return 0;
    return 1;
}

extern "C" int ppmulti_core_search(void* h, const unsigned char* header32, uint64_t start_nonce,
    const unsigned char* target32, int height, uint32_t throughput,
    uint64_t* nonce_out, unsigned char* mix_out, unsigned char* final_out)
{
    core_state* s = static_cast<core_state*>(h);
    const int epoch = height / s->params.epoch_length;
    const uint64_t period = (uint64_t)height / (uint64_t)s->params.period_length;
    const uint32_t items = s->dag.dataset_items_128() / 2u;  // 256-byte items
    CUfunction fn;
    if (!s->jit->get(period, items, &fn)) return -1;

    cudaError_t err = cudaMemcpy(s->d_header, header32, 32, cudaMemcpyHostToDevice);
    if (err == cudaSuccess)
        err = cudaMemset(s->d_result, 0, sizeof(ppmulti_result));
    if (!cuda_ok(err, "search setup")) return -1;

    const uint32_t tpb = 256;  // multiple of 16 (PROGPOW_LANES)
    // The caller rounds throughput to whole blocks (see ppmulti_scan), so this
    // division is exact and the kernel cannot scan nonces past the reported
    // range (which would make the cursor overlap the next launch).
    const uint32_t grid = (throughput + tpb - 1) / tpb;

    CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
    CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
    CUdeviceptr dres = (CUdeviceptr)s->d_result;
    uint64_t start = start_nonce;
    uint64_t target64 = target_top64(target32);
    uint32_t hack_false = 0;
    void* args[] = { &dhdr, &start, &ddag, &target64, &dres, &hack_false };
    if (cuLaunchKernel(fn, grid, 1, 1, tpb, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS)
        return -1;
    if (!cu_ok(cuCtxSynchronize(), "search kernel")) return -1;

    ppmulti_result r{};
    if (!cuda_ok(cudaMemcpy(&r, s->d_result, sizeof(r), cudaMemcpyDeviceToHost),
            "search result readback"))
        return -1;
    if (!r.found) return 0;
    if (r.nonce_lo >= throughput) return -1;  // corrupt result: outside the range

    const ethash::epoch_context* ctx = host_ctx_for(s, epoch);
    if (!ctx) return -1;

    const uint64_t nonce = start_nonce + r.nonce_lo;
    ethash::hash256 hh = header_from_bytes(header32);
    ethash::result hr = progpow_pp::hash(*ctx, s->params, height, hh, nonce);
    ethash::hash256 boundary;
    memcpy(boundary.bytes, target32, 32);
    if (!ethash::is_less_or_equal(hr.final_hash, boundary))
        return -2;  // GPU flagged but host rejected (local reject, never submitted)

    *nonce_out = nonce;
    memcpy(mix_out, hr.mix_hash.bytes, 32);
    memcpy(final_out, hr.final_hash.bytes, 32);
    return 1;
}
