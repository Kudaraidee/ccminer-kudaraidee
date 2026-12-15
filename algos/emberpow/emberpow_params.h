// SPDX-License-Identifier: GPL-3.0-or-later
//
// EmberPow (Nember) ccminer bridge parameters: a KawPoW variant with a fixed
// 2.5 GiB DAG (ethash epoch 192) and the Nember seed chain.
//
// This header is included by both the ccminer bridge translation unit (which
// pulls miner.h and macroizes `bool`) and the C++-STL core, so it is POD-only.

#pragma once

#include "../progpow_multi/pp_params.h"

// EmberPow = KawPoW with:
//   * seal words "NEMBER-EMBERPOW" (instead of "RAVENCOINKAWPOW")
//   * fixed DAG at ethash epoch 192 (~2.5 GiB, never grows)
//   * epoch seed chain starts at keccak256("Nember")
//   * same 7500-block epoch, 3-block period, ProgPoW maths as KawPoW
static const pp_params kPpEmberpow = {
    /*epoch_length */ 7500,
    /*period_length*/ 3,
    /*num_regs     */ 32,
    /*cnt_cache    */ 11,
    /*cnt_math     */ 18,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 'N', 'E', 'M', 'B', 'E', 'R', '-', 'E', 'M', 'B', 'E', 'R', 'P', 'O', 'W' },
    /*name         */ "emberpow",
    /*dagchange_epoch*/ 0,
    /*dag_epoch_mul*/ 0,
    /*dag_full_epoch_offset*/ 0,
    /*dag_fixed_epoch*/ 192,               // fixed 2.5 GiB dataset (epoch 192)
    /*epoch_seed_init*/ (const uint8_t*)"Nember",  // keccak256("Nember") starts the seed chain
};
