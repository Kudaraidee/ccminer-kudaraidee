// SPDX-License-Identifier: GPL-3.0-or-later
//
// ProgPoW-family epoch/DAG state machine, serving kawpow, meowpow, evrprogpow,
// firopow and meraki. Keyed on an explicit epoch number rather than a height --
// the core derives it with the variant's epoch_length -- so one class covers
// every epoch length and the offset/multiplier variants. Reuses KawPoW's ethash
// library. EmberPow also retains the host context for share verification.

#pragma once

#include <cstdint>
#include "pp_params.h"
#include "../kawpow/ethash/ethash.hpp"

class ppmulti_dag
{
public:
    ppmulti_dag() = default;
    ~ppmulti_dag();

    // Report completed nodes, total nodes and active seconds. A zero duty
    // pauses a partial DAG with building() true. Call ensure again to resume.
    using dag_control = int (*)(int, uint32_t, uint32_t, double);
    // Ensure the DAG for `seed_epoch` is resident in VRAM, building it if the
    // epoch changed (or on first call). The light cache is sized for light_epoch
    // and seeded with seed_epoch; the full dataset (DAG) is sized for full_epoch
    // (see ppmulti_epoch.h for the per-variant epochs). Returns true on success;
    // sets *regenerated to whether a (re)build happened this call (optional).
    // `p` selects the variant's pp_params (DAG sizing + epoch seed chain).
    bool ensure(int seed_epoch, int light_epoch, int full_epoch,
                bool* regenerated = nullptr, bool zano = false, const pp_params* p = nullptr,
                dag_control control = nullptr, int thr_id = 0);

    // EmberPow retains its verification cache and can resume a partial DAG.
    bool building() const { return d_light_ != nullptr; }
    const ethash::epoch_context& host_context() const { return *host_; }
    void release();

    const uint32_t* dag() const { return d_dag_; }         // full DAG, flat 64-byte nodes
    uint32_t dataset_items_128() const { return items_; }  // full_dataset_num_items
    int epoch() const { return epoch_; }

private:
    bool finish_emberpow(bool* regenerated, dag_control control, int thr_id);
    ethash::epoch_context_ptr host_{nullptr, ethash_destroy_epoch_context};
    uint32_t next_node_ = 0;
    double build_seconds_ = 0;
    int epoch_ = -1;
    uint32_t* d_dag_ = nullptr;
    uint32_t* d_light_ = nullptr;
    uint32_t items_ = 0;
};
