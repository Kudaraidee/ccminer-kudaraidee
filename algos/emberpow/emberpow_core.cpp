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
    CUfunction persistent_fn() const { return active->persistent_fn(); }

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
    uint32_t* d_result_count = nullptr;
    int sm_count = 1;
    // Persistent-kernel block-size tuning: test 128/256/512 threads per block,
    // measure MH/s for each, then lock to the best. Prevents launch overhead
    // and keeps the GPU saturated between result readbacks.
    uint32_t tune_tpb = 256;
    bool tune_done = false;
    double tune_rates[3] = {};   // index 0=128, 1=256, 2=512
    bool tune_tested[3] = {};    // whether each size has been measured

    ~core_state()
    {
        if (d_header) cudaFree(d_header);
        if (d_result) cudaFree(d_result);
        if (d_result_count) cudaFree(d_result_count);
    }
};

// Pick a grid large enough to fill every SM at this block size, without
// launching more blocks than there is work. The persistent kernel grid-strides
// over the whole batch, so any grid size covers the exact nonce range.
static uint32_t launch_grid(CUfunction fn, uint32_t tpb, uint32_t total_count, int sm_count)
{
    int per_sm = 0;
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, (int)tpb, 0) != CUDA_SUCCESS || per_sm < 1)
        per_sm = 1;
    uint64_t grid = (uint64_t)sm_count * (uint64_t)per_sm;
    const uint64_t needed = ((uint64_t)total_count + tpb - 1) / tpb;
    if (grid > needed) grid = needed;
    if (grid < 1) grid = 1;
    return (uint32_t)grid;
}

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
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.multiProcessorCount > 0)
        s->sm_count = prop.multiProcessorCount;
    if (cudaMalloc(&s->d_header, 32) != cudaSuccess) { delete s; return nullptr; }
    if (cudaMalloc(&s->d_result, EMBERPOW_MAX_SHARES * sizeof(ppmulti_result)) != cudaSuccess) { delete s; return nullptr; }
    if (cudaMalloc(&s->d_result_count, sizeof(uint32_t)) != cudaSuccess) { delete s; return nullptr; }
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
    uint64_t target = ~0ull;
    // Use the actual block size for the asynchronous shared-memory copies.
    void* args[] = { &dhdr, &start_nonce, &ddag, &target, &dres };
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

// Differential check of the persistent grid-stride kernel: 32 nonces in one
// warp (two 16-lane groups), every nonce hits target = ~0 and must match the
// host reference. The kernel stores the first EMBERPOW_MAX_SHARES hits.
static int test_persistent(core_state* s, int height, CUfunction fn)
{
    unsigned char hdr[32];
    for (int i = 0; i < 32; i++) hdr[i] = (unsigned char)(i * 7 + 1);
    const uint64_t start = 0x0123456789abcd00ULL;
    uint64_t total = 32;

    if (cudaMemcpy(s->d_header, hdr, 32, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(s->d_result_count, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(s->d_result, 0, EMBERPOW_MAX_SHARES * sizeof(ppmulti_result)) != cudaSuccess)
        return 0;

    CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
    CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
    CUdeviceptr dres = (CUdeviceptr)s->d_result;
    CUdeviceptr drc = (CUdeviceptr)s->d_result_count;
    uint64_t start_nonce = start;
    uint64_t target = ~0ull;
    void* args[] = { &dhdr, &start_nonce, &total, &ddag, &target, &dres, &drc };
    if (cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS)
        return 0;
    if (cuCtxSynchronize() != CUDA_SUCCESS)
        return 0;

    uint32_t count = 0;
    if (cuMemcpyDtoH(&count, drc, sizeof(count)) != CUDA_SUCCESS || count != total)
        return 0;

    const unsigned stored = count > EMBERPOW_MAX_SHARES ? EMBERPOW_MAX_SHARES : count;
    ppmulti_result results[EMBERPOW_MAX_SHARES];
    if (cuMemcpyDtoH(results, dres, stored * sizeof(ppmulti_result)) != CUDA_SUCCESS)
        return 0;

    bool seen[32] = {};
    for (unsigned i = 0; i < stored; ++i) {
        const auto& r = results[i];
        if (!r.found || r.nonce_lo >= total || seen[r.nonce_lo]) return 0;
        seen[r.nonce_lo] = true;
        const uint64_t nonce = start + r.nonce_lo;
        ethash::hash256 h256 = header_from_bytes(hdr);
        ethash::result hr = progpow_pp::hash(s->dag.host_context(), kPpEmberpow, height, h256, nonce);
        if (memcmp(r.mix, hr.mix_hash.bytes, 32) != 0 ||
            memcmp(r.final, hr.final_hash.bytes, 32) != 0)
            return 0;
    }
    return stored == EMBERPOW_MAX_SHARES ? 1 : 0;
}

extern "C" int emberpow_core_selftest(void* h, int height)
{
    core_state* s = static_cast<core_state*>(h);
    const uint64_t period = (uint64_t)height / kPpEmberpow.period_length;
    const uint32_t items = s->dag.dataset_items_128() / 2u;  // 256-byte items
    CUfunction fn;
    if (!s->jit.get(period, items, &fn)) return 0;

    s->tuning = {};
    if (!test_kernel(s, height, fn, 32)) return 0;
    CUfunction pfn = s->jit.persistent_fn();
    if (!pfn) return 0;
    return test_persistent(s, height, pfn);
}

extern "C" int emberpow_core_search(void* h, const unsigned char* header32, uint64_t start_nonce,
    const unsigned char* target32, int height, uint32_t throughput, int duty,
    emberpow_share* shares)
{
    core_state* s = static_cast<core_state*>(h);
    const uint64_t period = (uint64_t)height / kPpEmberpow.period_length;
    const uint32_t items = s->dag.dataset_items_128() / 2u;  // 256-byte items

    // Get the JIT module for this period (compiles if needed), then prefer the
    // persistent kernel (grid-stride). Fall back to one-shot if unavailable.
    CUfunction dummy;
    if (!s->jit.get(period, items, &dummy)) return -1;
    CUfunction fn = s->jit.persistent_fn();
    if (!fn) fn = dummy;
    if ((throughput & 15u) != 0u) return -1;

    // --- Block-size tuning: measure 128/256/512 threads per block, pick best ---
    const uint32_t block_sizes[3] = {128u, 256u, 512u};
    if (!s->tune_done) {
        int idx = -1;
        for (int i = 0; i < 3; ++i) {
            if (!s->tune_tested[i]) { idx = i; break; }
        }
        if (idx >= 0) {
            const uint32_t tpb = block_sizes[idx];
            if (tpb <= throughput) {
                cudaMemset(s->d_result_count, 0, sizeof(uint32_t));
                cudaMemset(s->d_result, 0, EMBERPOW_MAX_SHARES * sizeof(ppmulti_result));
                cudaMemcpy(s->d_header, header32, 32, cudaMemcpyHostToDevice);

                const uint32_t grid = launch_grid(fn, tpb, throughput, s->sm_count);
                CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
                CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
                CUdeviceptr dres = (CUdeviceptr)s->d_result;
                CUdeviceptr drc = (CUdeviceptr)s->d_result_count;
                uint64_t start = start_nonce;
                uint64_t target64 = target_top64(target32);
                uint64_t total = throughput;
                void* args[] = { &dhdr, &start, &total, &ddag, &target64, &dres, &drc };
                const auto begin = emberpow::clock::now();
                if (cuLaunchKernel(fn, grid, 1, 1, tpb, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS &&
                    cuCtxSynchronize() == CUDA_SUCCESS) {
                    const auto end = emberpow::clock::now();
                    const double us = std::chrono::duration<double, std::micro>(end - begin).count();
                    if (us > 0)
                        s->tune_rates[idx] = (double)throughput / us;  // nonces/us = MH/s
                    // Respect the thermal duty cycle between tuning launches.
                    s->next_launch = emberpow::next_launch(begin, end, duty);
                }
            }
            s->tune_tested[idx] = true;
            // If all sizes tested, pick the best.
            bool all_done = true;
            for (int i = 0; i < 3; ++i) if (!s->tune_tested[i]) all_done = false;
            if (all_done) {
                s->tune_done = true;
                s->tune_tpb = 256;
                double best = 0;
                for (int i = 0; i < 3; ++i)
                    if (s->tune_rates[i] > best) { best = s->tune_rates[i]; s->tune_tpb = block_sizes[i]; }
                emberpow_log_block_tuning(s->thr_id, s->tune_tpb,
                    s->tune_rates[0], s->tune_rates[1], s->tune_rates[2]);
            }
            return 0;  // tuning launch: no real mining
        }
    }

    const uint32_t tpb = s->tune_tpb;
    const uint32_t grid = launch_grid(fn, tpb, throughput, s->sm_count);

    // Restore the real header and clear the atomic counter.
    if (cudaMemcpy(s->d_header, header32, 32, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(s->d_result_count, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(s->d_result, 0, EMBERPOW_MAX_SHARES * sizeof(ppmulti_result)) != cudaSuccess)
        return -1;

    CUdeviceptr dhdr = (CUdeviceptr)s->d_header;
    CUdeviceptr ddag = (CUdeviceptr)s->dag.dag();
    CUdeviceptr dres = (CUdeviceptr)s->d_result;
    CUdeviceptr drc = (CUdeviceptr)s->d_result_count;
    uint64_t start = start_nonce;
    uint64_t target64 = target_top64(target32);
    uint64_t total = throughput;
    void* args[] = { &dhdr, &start, &total, &ddag, &target64, &dres, &drc };
    const auto begin = emberpow::clock::now();
    if (cuLaunchKernel(fn, grid, 1, 1, tpb, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS)
        return -1;

    // Blocking readback follows the kernel on the same default stream.
    uint32_t found_count = 0;
    if (cuMemcpyDtoH(&found_count, drc, sizeof(uint32_t)) != CUDA_SUCCESS)
        return -1;
    const auto end = emberpow::clock::now();
    s->next_launch = emberpow::next_launch(begin, end, duty);

    if (!found_count) return 0;

    // Read back all hits.
    const unsigned count = found_count > EMBERPOW_MAX_SHARES ? EMBERPOW_MAX_SHARES : found_count;
    ppmulti_result results[EMBERPOW_MAX_SHARES];
    if (cuMemcpyDtoH(results, dres, count * sizeof(ppmulti_result)) != CUDA_SUCCESS)
        return -1;

    const auto header = header_from_bytes(header32);
    ethash::hash256 boundary;
    memcpy(boundary.bytes, target32, 32);
    int valid = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t gid = results[i].nonce_lo;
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
