// SPDX-License-Identifier: GPL-3.0-or-later
//
// ProgPoW-family epoch/DAG state machine (see ppmulti_dag.h). Builds the ethash
// light cache on the host with KawPoW's vendored reference, uploads it, and
// generates the GPU DAG with the generic kernel or EmberPow fixed-size chunks.

#include "ppmulti_dag.h"
#include "ppmulti_epoch.h"
#include "../emberpow/emberpow_thermal.h"
#include <thread>

#include "../kawpow/ethash/ethash.hpp"
#include "../kawpow/ethash/ethash-internal.hpp"
#include "../kawpow/ethash/ethash.h"

#include <cstdio>
#include <utility>
#include <cuda_runtime.h>

// Reused from algos/kawpow/cuda_kawpow.cu (single definition in the binary).
extern "C" cudaError_t kawpow_generate_dag_cpu(
    const uint32_t* d_light, uint32_t* d_dag, uint32_t dag_nodes, uint32_t light_nodes, uint32_t parents);

extern "C" cudaError_t emberpow_dag_chunk(const uint32_t*, uint32_t*, uint32_t, uint32_t);

ppmulti_dag::~ppmulti_dag() { release(); }

void ppmulti_dag::release()
{
    if (d_dag_)   { cudaFree(d_dag_);   d_dag_ = nullptr; }
    if (d_light_) { cudaFree(d_light_); d_light_ = nullptr; }
    host_.reset();
    next_node_ = 0;
    build_seconds_ = 0;
    epoch_ = -1;
    items_ = 0;
}

bool ppmulti_dag::ensure(int seed_epoch, int light_epoch, int full_epoch, bool* regenerated, bool zano,
                          const pp_params* p, dag_control control, int thr_id)
{
    if (regenerated) *regenerated = false;
    if (host_ && host_->epoch_number == seed_epoch && building())
        return finish_emberpow(regenerated, control, thr_id);
    if (d_dag_ && seed_epoch == epoch_)
        return true;  // already resident

    // Build the host epoch context: light cache sized for light_epoch and seeded
    // with seed_epoch, full dataset sized for full_epoch (per-variant DAG sizing;
    // see ppmulti_epoch.h). Its l1_cache is host-side only, used by the host
    // reference hash -- the kernel stages its L1 out of the DAG instead.
    ethash::epoch_context_ptr ctx{
        pp_create_epoch_context(seed_epoch, light_epoch, full_epoch, zano, p), ethash_destroy_epoch_context};
    if (!ctx)
    {
        fprintf(stderr, "ppmulti_dag: create_epoch_context(seed %d light %d full %d) OOM\n",
            seed_epoch, light_epoch, full_epoch);
        return false;
    }

    const uint32_t light_nodes = (uint32_t)ctx->light_cache_num_items;
    const uint32_t items = (uint32_t)ctx->full_dataset_num_items;  // 128-byte items
    const uint32_t dag_nodes = items * 2u;                         // 64-byte nodes
    const size_t light_bytes = (size_t)light_nodes * 64u;
    const size_t dag_bytes = (size_t)dag_nodes * 64u;

    release();

    // EmberPow fixes the DAG at a single epoch (e.g. 192 = 2.5 GiB). On 3-4 GB
    // cards with a desktop environment there may not be enough free, contiguous
    // VRAM for the full DAG plus the CUDA context. Check ahead so the error
    // message is actionable instead of a cryptic cudaMalloc failure.
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    const size_t needed = dag_bytes + light_bytes + (size_t)64 * 1024 * 1024;   // +64 MiB CUDA context slack
    if (free_vram < needed) {
        fprintf(stderr,
            "ppmulti_dag: not enough free VRAM for EmberPow DAG (need ~%zu MiB, have ~%zu MiB). "
            "EmberPow requires a fixed ~2.5 GiB DAG; close other GPU programs or use a card with more VRAM.\n",
            needed / (1024 * 1024), free_vram / (1024 * 1024));
        return false;
    }

    cudaError_t e;
    if ((e = cudaMalloc(&d_light_, light_bytes)) != cudaSuccess) goto fail;
    if ((e = cudaMemcpy(d_light_, ctx->light_cache, light_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((e = cudaMalloc(&d_dag_, dag_bytes)) != cudaSuccess) goto fail;
    if (p && p->dag_fixed_epoch == 192 && !zano) {
        if (light_nodes != 655357) {
            fprintf(stderr, "EmberPow: unexpected light cache size %u\n", light_nodes);
            release();
            return false;
        }
        host_ = std::move(ctx);
        return finish_emberpow(regenerated, control, thr_id);
    }
    if ((e = kawpow_generate_dag_cpu(d_light_, d_dag_, dag_nodes, light_nodes, zano ? 256 : 512)) != cudaSuccess) goto fail;

    // The light cache is only needed during DAG generation.
    cudaFree(d_light_);
    d_light_ = nullptr;

    epoch_ = seed_epoch;
    items_ = items;
    if (regenerated) *regenerated = true;
    return true;

fail:
    fprintf(stderr, "ppmulti_dag: epoch %d build failed: %s\n", seed_epoch, cudaGetErrorString(e));
    release();
    return false;
}

bool ppmulti_dag::finish_emberpow(bool* regenerated, dag_control control, int thr_id)
{
    const uint32_t nodes = host_->full_dataset_num_items * 2u;
    using emberpow::clock;
    while (next_node_ < nodes) {
        const int duty = control ? control(thr_id, next_node_, nodes, build_seconds_) : 100;
        if (!duty) return true;
        // Short bursts limit overshoot on display GPUs. Throttle on measured
        // GPU time, and exclude time spent parked from the ETA.
        const uint32_t chunk = emberpow::batch_size(1u << 17, duty, 128);
        const auto begin = clock::now();
        const uint32_t end = nodes - next_node_ > chunk ? next_node_ + chunk : nodes;
        const auto err = emberpow_dag_chunk(d_light_, d_dag_, next_node_, end);
        if (err != cudaSuccess) {
            fprintf(stderr, "EmberPow DAG at node %u: %s\n", next_node_, cudaGetErrorString(err));
            release();
            return false;
        }
        next_node_ = end;
        const auto finish = clock::now();
        if (duty < 100 && end < nodes)
            std::this_thread::sleep_until(emberpow::next_launch(begin, finish, duty));
        build_seconds_ += std::chrono::duration<double>(clock::now() - begin).count();
    }
    cudaFree(d_light_);
    d_light_ = nullptr;
    items_ = host_->full_dataset_num_items;
    epoch_ = host_->epoch_number;
    if (regenerated) *regenerated = true;
    return true;
}
