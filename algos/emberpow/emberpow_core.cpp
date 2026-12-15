// SPDX-License-Identifier: GPL-3.0-or-later
//
// EmberPow core (see emberpow_core.h): the ethash/C++-STL side of the port.
// Owns the epoch/DAG state machine, the per-period NVRTC kernel, device
// buffers, and the host ProgPoW reference used to re-verify every GPU
// candidate before it is reported to the ccminer bridge. No ccminer headers
// here (bool-macro world).

#include "emberpow_core.h"
#include "emberpow_thermal.h"
#include "emberpow_tuning.h"
#include <thread>

#include <cuda_runtime.h>
#include <cuda.h>

#include "../progpow_multi/ppmulti_jit.h"
#include "emberpow_params.h"   // the single emberpow pp_params definition
#include "../progpow_multi/ppmulti_dag.h"
#include "../progpow_multi/ppmulti_epoch.h"   // pp_dag_epochs

#include "../kawpow/ethash/ethash.hpp"
#include "../kawpow/ethash/ethash.h"
#include "../kawpow/ethash/ethash-internal.hpp"  // ethash::is_less_or_equal
#include "../progpow_multi/progpow_pp.hpp"

#include <chrono>
#include <future>
#include <memory>
#include <cstdio>
#include <cstring>

namespace {

// Only the scan thread accesses the active module. Each worker owns a separate
// JIT and loads its module into the scan thread's CUDA context.
class emberpow_jit
{
    using module = std::unique_ptr<ppmulti_jit>;
    const int arch;
    const int thr_id;
    uint64_t hits = 0, misses = 0;
    module active;
    std::future<module> pending;
    uint64_t next_period = 0;
    uint32_t next_items = 0;

    static module prepare(CUcontext ctx, int sm, uint64_t period, uint32_t items)
    {
        module jit(new ppmulti_jit(sm, kPpEmberpow));
        if (cuCtxPushCurrent(ctx) != CUDA_SUCCESS)
            return nullptr;
        struct pop_context {
            ~pop_context() { CUcontext popped; cuCtxPopCurrent(&popped); }
        } guard;
        CUfunction fn;
        if (!jit->get(period, items, &fn)) return nullptr;
        return jit;
    }

    module collect()
    {
        try {
            return pending.get();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "EmberPow: precompile failed: %s\n", e.what());
            return nullptr;
        }
    }

public:
    emberpow_jit(int sm, int id) : arch(sm), thr_id(id), active(new ppmulti_jit(sm, kPpEmberpow)) {}
    ~emberpow_jit()
    {
        // Join before the DAG and CUDA context are released.
        if (pending.valid()) collect();
    }

    CUfunction ampere_fn() const { return active->ampere_fn(); }

    bool get(uint64_t period, uint32_t items, CUfunction* fn)
    {
        using clock = std::chrono::steady_clock;
        const auto start = clock::now();
        const char* status = nullptr;
        if (pending.valid() && next_period == period && next_items == items) {
            const bool cached = pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
            // Wait only when the requested kernel is already being compiled.
            auto ready = collect();
            if (ready) {
                active.swap(ready);
                status = cached ? "HIT (prefetched)" : "MISS (waited for precompile)";
                if (cached) ++hits; else ++misses;
            }
        }
        // Cold start, skipped period or failed precompile: use the normal JIT.
        const int before = active->compiles();
        if (!active->get(period, items, fn)) {
            ++misses;
            emberpow_log_jit(thr_id, period, "MISS (failed)", active->compile_ms(),
                std::chrono::duration<double, std::milli>(clock::now() - start).count(), hits, misses);
            return false;
        }
        if (!status) {
            if (active->compiles() != before) {
                status = "MISS (foreground)";
                ++misses;
            } else {
                ++hits;
            }
        }
        // Active-period hits occur on every scan. Report totals only on transitions.
        if (status)
            emberpow_log_jit(thr_id, period, status, active->compile_ms(),
                std::chrono::duration<double, std::milli>(clock::now() - start).count(), hits, misses);

        if (pending.valid()) {
            if (next_period == period + 1 && next_items == items) return true;
            // A reorg or pool switch made this work obsolete. Never wait for it.
            if (pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                return true;
            collect();
        }
        CUcontext ctx = nullptr;
        if (cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx) {
            next_period = period + 1;
            next_items = items;
            try {
                pending = std::async(std::launch::async, prepare, ctx, arch, next_period, items);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "EmberPow: cannot start precompile: %s\n", e.what());
            }
        }
        return true;
    }
};

struct core_state
{
    core_state(int sm, int id) : thr_id(id), jit(sm, id) {}
    const int thr_id;
    emberpow::clock::time_point next_launch{};
    ppmulti_dag dag;
    emberpow_jit jit;
    emberpow::launch_tuning tuning;
    uint32_t* d_header = nullptr;
    ppmulti_result* d_result = nullptr;

    ~core_state()
    {
        if (d_header) cudaFree(d_header);
        if (d_result) cudaFree(d_result);
    }
};

// Top 64 bits of a 256-bit big-endian (MSB-first) target, as the GPU screen.
static uint64_t target_top64(const unsigned char* t)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | t[i];
    return v;
}

ethash::hash256 header_from_bytes(const unsigned char* b)
{
    ethash::hash256 h;
    memcpy(h.bytes, b, 32);
    return h;
}

} // namespace

extern "C" void* emberpow_core_create(int sm_arch, int thr_id)
{
    core_state* s = new core_state(sm_arch, thr_id);
    if (cudaMalloc(&s->d_header, 32) != cudaSuccess) { delete s; return nullptr; }
    if (cudaMalloc(&s->d_result, EMBERPOW_MAX_SHARES * sizeof(ppmulti_result)) != cudaSuccess) { delete s; return nullptr; }
    return s;
}

extern "C" void emberpow_core_destroy(void* h)
{
    if (h) delete static_cast<core_state*>(h);
}

extern "C" int emberpow_core_ensure(void* h, int height, int* regenerated)
{
    core_state* s = static_cast<core_state*>(h);
    // Defer the idle interval until after any winning share has been returned.
    if (s->next_launch > emberpow::clock::now())
        std::this_thread::sleep_until(s->next_launch);
    bool re = false;
    // EmberPow uses a fixed DAG at epoch 192; pp_dag_epochs handles this via
    // dag_fixed_epoch while keeping the seed at the real epoch.
    const int epoch = height / kPpEmberpow.epoch_length;
    int seed_epoch = 0, light_epoch = 0, full_epoch = 0;
    pp_dag_epochs(kPpEmberpow, epoch, &seed_epoch, &light_epoch, &full_epoch);
    bool ok = s->dag.ensure(seed_epoch, light_epoch, full_epoch, &re, false, &kPpEmberpow,
                            emberpow_dag_control, s->thr_id);
    if (ok && s->dag.building()) return -1;
    if (regenerated) *regenerated = re ? 1 : 0;
    return ok ? 1 : 0;
}

static int test_kernel(core_state* s, int height, CUfunction fn, uint32_t threads)
{
    unsigned char hdr[32];
    for (int i = 0; i < 32; i++) hdr[i] = (unsigned char)(i * 7 + 1);
    const uint64_t start = 0x0123456789abcd00ULL;

    if (cudaMemcpy(s->d_header, hdr, 32, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(s->d_result, 0, sizeof(ppmulti_result)) != cudaSuccess)
        return 0;

    CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
    CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
    CUdeviceptr dres = (CUdeviceptr)s->d_result;
    uint64_t start_nonce = start;
    uint64_t target = ~0ull;  // accept anything
    uint32_t hack_false = 0;
    // Use the actual block size for the asynchronous shared-memory copies.
    void* args[] = { &dhdr, &start_nonce, &ddag, &target, &dres, &hack_false };
    if (cuLaunchKernel(fn, 1, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS)
        return 0;

    // The blocking copy follows the kernel on the same default stream.
    ppmulti_result results[EMBERPOW_MAX_SHARES];
    if (cuMemcpyDtoH(results, dres, sizeof(results)) != CUDA_SUCCESS)
        return 0;
    // Every thread must hit and retained slots must be distinct.
    const auto& r = results[0];
    if (r.found != threads) return 0;
    for (int i = 0; i < EMBERPOW_MAX_SHARES; ++i) {
        if (results[i].nonce_lo >= threads) return 0;
        for (int j = 0; j < i; ++j)
            if (results[j].nonce_lo == results[i].nonce_lo) return 0;
    }

    // Verify whichever lane's nonce the kernel reported against the host.
    const uint64_t nonce = start + r.nonce_lo;
    ethash::hash256 h256 = header_from_bytes(hdr);
    ethash::result hr = progpow_pp::hash(s->dag.host_context(), kPpEmberpow, height, h256, nonce);
    if (memcmp(r.mix, hr.mix_hash.bytes, 32) != 0 ||
        memcmp(r.final, hr.final_hash.bytes, 32) != 0)
        return 0;
    // Negative: a flipped header bit must change the final hash.
    h256.bytes[0] ^= 0x01;
    ethash::result hr2 = progpow_pp::hash(s->dag.host_context(), kPpEmberpow, height, h256, nonce);
    if (memcmp(hr2.final_hash.bytes, hr.final_hash.bytes, 32) == 0)
        return 0;
    return 1;
}

extern "C" int emberpow_core_selftest(void* h, int height)
{
    core_state* s = static_cast<core_state*>(h);
    const uint64_t period = (uint64_t)height / kPpEmberpow.period_length;
    const uint32_t items = s->dag.dataset_items_128() / 2u;  // 256-byte items
    CUfunction fn;
    if (!s->jit.get(period, items, &fn)) return 0;

    s->tuning = {};
    return test_kernel(s, height, fn, 32);
}

extern "C" int emberpow_core_search(void* h, const unsigned char* header32, uint64_t start_nonce,
    const unsigned char* target32, int height, uint32_t throughput, int duty,
    emberpow_share* shares)
{
    core_state* s = static_cast<core_state*>(h);
    const uint64_t period = (uint64_t)height / kPpEmberpow.period_length;
    const uint32_t items = s->dag.dataset_items_128() / 2u;  // 256-byte items
    CUfunction fn;
    if (!s->jit.get(period, items, &fn)) return -1;

    using tuning = emberpow::launch_tuning;
    auto& tune = s->tuning;
    const auto ampere = s->jit.ampere_fn();
    // Never introduce padding nonces or time throttled launches.
    const bool eligible = ampere && duty == 100 && throughput && throughput % 512 == 0;
    if (eligible && (tune.period != period || tune.batch != throughput)) {
        tune = {};
        tune.period = period;
        tune.batch = throughput;
        if (!test_kernel(s, height, ampere, 256) || !test_kernel(s, height, ampere, 512)) {
            tune.disabled = true;
            std::fprintf(stderr, "EmberPow GPU %d: SM86 test failed, using baseline\n", s->thr_id);
        }
    }
    // RTX 30/40 (sm_86/89/120): 512 threads per block hides DAG latency better
    // than 256 on shared-memory-limited ProgPoW kernels. Pascal/Volta keep 256.
    const bool use_512 = ampere && duty == 100;
    const uint32_t tpb = use_512 ? 512u : 256u;
    if (use_512 && !tune.disabled && tune.mode() != tuning::baseline) fn = ampere;

    // Restore the real header after testing, and clear only the atomic count.
    if (cudaMemcpy(s->d_header, header32, 32, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(s->d_result, 0, sizeof(uint32_t)) != cudaSuccess)
        return -1;

    const uint32_t grid = (throughput + tpb - 1) / tpb;

    CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
    CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
    CUdeviceptr dres = (CUdeviceptr)s->d_result;
    uint64_t start = start_nonce;
    uint64_t target64 = target_top64(target32);
    uint32_t hack_false = 0;
    void* args[] = { &dhdr, &start, &ddag, &target64, &dres, &hack_false };
    const auto begin = emberpow::clock::now();
    if (cuLaunchKernel(fn, grid, 1, 1, tpb, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS)
        return -1;

    // The blocking copy follows the kernel on the same default stream.
    ppmulti_result r;
    if (cuMemcpyDtoH(&r, dres, sizeof(r)) != CUDA_SUCCESS)
        return -1;
    const auto end = emberpow::clock::now();
    s->next_launch = emberpow::next_launch(begin, end, duty);
    if (eligible && !tune.disabled && !tune.complete()) {
        const double us = std::chrono::duration<double, std::micro>(end - begin).count();
        if (us > 0 && tune.record(throughput / us))
            emberpow_log_tuning(s->thr_id, period, tune.median(tuning::baseline),
                tune.median(tuning::ampere256), tune.median(tuning::ampere512), tune.winner);
    }
    if (!r.found) return 0;

    // The common empty or single-hit launch needs only one result transfer.
    ppmulti_result extra[EMBERPOW_MAX_SHARES - 1];
    const unsigned count = r.found > EMBERPOW_MAX_SHARES ? EMBERPOW_MAX_SHARES : r.found;
    if (count > 1 && cuMemcpyDtoH(extra, dres + sizeof(r), (count - 1) * sizeof(r)) != CUDA_SUCCESS)
        return -1;
    const auto header = header_from_bytes(header32);
    ethash::hash256 boundary;
    memcpy(boundary.bytes, target32, 32);
    int valid = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t gid = i ? extra[i - 1].nonce_lo : r.nonce_lo;
        if (gid >= throughput) continue;
        const uint64_t nonce = start_nonce + gid;
        const auto hr = progpow_pp::hash(s->dag.host_context(), kPpEmberpow, height, header, nonce);
        if (!ethash::is_less_or_equal(hr.final_hash, boundary)) continue;
        auto& share = shares[valid++];
        share.nonce = nonce;
        memcpy(share.mix, hr.mix_hash.bytes, 32);
        memcpy(share.final_hash, hr.final_hash.bytes, 32);
    }
    return valid ? valid : -2;
}
