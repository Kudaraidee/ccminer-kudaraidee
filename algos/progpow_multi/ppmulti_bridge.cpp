// SPDX-License-Identifier: GPL-3.0-or-later
//
// ccminer bridge for the parameterized ProgPoW variants. The shared scan
// routine uses the header, target and nonce fields carried in work->kawpow_*.
// One algorithm is active per process, so variants share per-GPU state.
//
// Core/JIT headers (which pull C++ STL) precede miner.h, which macroizes `bool`
// via compat/stdbool.h (codebase convention; see algos/kawpow/kawpow.cpp).

#include <cuda_runtime.h>
#include <cuda.h>
#include "ppmulti_core.h"

#include "miner.h"
#include "cuda/helper.cuh"

#include <openssl/rand.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// ---- Per-variant parameters -------------------------------------------------

static const pp_params PP_MEOWPOW = {
    /*epoch_length */ 7500,
    /*period_length*/ 6,
    /*num_regs     */ 16,
    /*cnt_cache    */ 6,
    /*cnt_math     */ 9,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x4D, 0x45, 0x4F, 0x57, 0x43, 0x4F, 0x49, 0x4E,   // MEOWCOIN
                        0x4D, 0x45, 0x4F, 0x57, 0x50, 0x4F, 0x57 },       // MEOWPOW
    /*name         */ "meowpow",
    /*dagchange    */ 110,   // Meowcoin: epoch >= 110 sizes the DAG for epoch*4
    /*dag_epoch_mul*/ 4,
    /*dag_full_off */ 0,     // (MeowPow scales via epoch*4, standard full init)
};

static const pp_params PP_EVRPROGPOW = {
    /*epoch_length */ 12000,
    /*period_length*/ 3,
    /*num_regs     */ 32,
    /*cnt_cache    */ 11,
    /*cnt_math     */ 18,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x45, 0x56, 0x52, 0x4D, 0x4F, 0x52, 0x45, 0x2D,   // EVRMORE-
                        0x50, 0x52, 0x4F, 0x47, 0x50, 0x4F, 0x57 },       // PROGPOW
    /*name         */ "evrprogpow",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 256,   // Evrmore: full_dataset_init_size 3x (1<<30 -> 3<<30)
};

static const pp_params PP_FIROPOW = {
    /*epoch_length */ 1300,
    /*period_length*/ 1,
    /*num_regs     */ 32,
    /*cnt_cache    */ 11,
    /*cnt_math     */ 18,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_VANILLA,
    /*seed_words   */ { 0 },
    /*name         */ "firopow",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 64,    // Firo: full_dataset_init_size 1.5x (1<<30 + 1<<29)
};

// Telestai (TLS). Reuses KawPoW's exact keccak seal (RAVENCOINKAWPOW seed words)
// but halves the ProgPoW main loop (cnt_dag 64 -> 32) and reshapes the per-loop
// op counts (cnt_cache 11 -> 12, cnt_math 18 -> 5). Standard ethash DAG sizing.
static const pp_params PP_MERAKI = {
    /*epoch_length */ 27500,
    /*period_length*/ 3,
    /*num_regs     */ 32,
    /*cnt_cache    */ 12,
    /*cnt_math     */ 5,
    /*cnt_dag      */ 32,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x72, 0x41, 0x56, 0x45, 0x4E, 0x43, 0x4F, 0x49,   // rAVENCOI  (kawpow's
                        0x4E, 0x4B, 0x41, 0x57, 0x50, 0x4F, 0x57 },       // NKAWPOW   1st word is 0x72)
    /*name         */ "meraki",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 0,     // Telestai: standard full_dataset_init_size (1<<30)
};

static const pp_params PP_PROGPOWZ = {
    /*epoch_length */ 30000,
    /*period_length*/ 50,
    /*num_regs     */ 32,
    /*cnt_cache    */ 12,
    /*cnt_math     */ 20,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_ZANO,
    /*seed_words   */ { 0 },
    /*name         */ "progpowz",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 0,
};

// ---- Shared per-GPU state (one algo active per process) ---------------------

static void*    s_core[MAX_GPUS]        = { 0 };
static bool     s_init[MAX_GPUS]        = { 0 };
static bool     s_selftest_done[MAX_GPUS] = { 0 };
static uint64_t s_selftest_epoch[MAX_GPUS] = { 0 };
static uint64_t s_selftest_period[MAX_GPUS] = { 0 };
static time_t   s_last_error[MAX_GPUS]  = { 0 };
static uint64_t s_cursor[MAX_GPUS]      = { 0 };
static uint32_t s_sig[MAX_GPUS]         = { 0 };
static bool     s_sig_set[MAX_GPUS]     = { 0 };
// Set when the host reference fails its consensus known-answer test. Mining is
// pointless in that state: host re-verification would accept hashes that Zano
// rejects, so every submitted share would be invalid.
static bool     s_kat_failed            = false;

static int ppmulti_scan(const pp_params* pp, int thr_id, struct work* work,
    uint32_t max_nonce, unsigned long* hashes_done)
{
    (void)max_nonce;
    const int dev_id = device_map[thr_id];
    const bool zano = pp->seal_mode == PP_SEAL_ZANO;

    // --benchmark: synthesize a deterministic job so the kernel can run.
    if (opt_benchmark && !work->is_kawpow) {
        work->is_kawpow = true;
        work->height = pp->epoch_length * 4;  // a stable mid-range epoch
        for (int i = 0; i < 32; i++) work->kawpow_header[i] = (unsigned char)(i + 1);
        memset(work->kawpow_target, 0, 32);
        work->kawpow_target[3] = 0xff;  // easy target
        work->kawpow_prefix = 0;
    }

    if (!work->is_kawpow) { *hashes_done = 0; return 0; }

    uint32_t throughput = cuda_default_throughput(thr_id, 1U << 20);
    // The search kernel runs 256-thread blocks with one nonce per thread. Round
    // the scanned range to whole blocks so the launch cannot cover nonces past
    // throughput (which would overlap the next launch's start_nonce), and so the
    // reported hashes_done matches exactly what was scanned.
    throughput &= ~255u;
    if (throughput == 0) throughput = 256;

    if (!s_init[thr_id]) {
        cudaSetDevice(dev_id);
        if (opt_cudaschedule == -1 && gpu_threads == 1) {
            cudaDeviceReset();
            cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        }
        // Bind the runtime primary context for the driver-API (NVRTC) launches.
        if (cuInit(0) != CUDA_SUCCESS) { gpulog(LOG_ERR, thr_id, "%s: cuInit failed", pp->name); usleep(1000 * 1000); return 0; }
        CUdevice cudev; CUcontext cuctx = NULL;
        cuDeviceGet(&cudev, dev_id);
        cuDevicePrimaryCtxRetain(&cuctx, cudev);
        cuCtxSetCurrent(cuctx);

        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev_id);
        const int sm_arch = prop.major * 10 + prop.minor;

        s_core[thr_id] = ppmulti_core_create(sm_arch, pp);
        if (!s_core[thr_id]) { gpulog(LOG_ERR, thr_id, "%s: core init failed", pp->name); usleep(1000 * 1000); return 0; }

        // One-time consensus check of the host reference against Zano's own
        // implementation (the GPU self-test cannot catch a wrong reference).
        if (zano) {
            const int kat = ppmulti_core_kat(pp);
            if (kat == 0) {
                s_kat_failed = true;
                gpulog(LOG_ERR, thr_id, "ProgPoWZ consensus KAT FAILED: host reference does not match Zano, refusing to mine");
            } else if (kat < 0) {
                gpulog(LOG_WARNING, thr_id, "ProgPoWZ consensus KAT could not run");
            }
        }

        gpulog(LOG_INFO, thr_id, "Intensity set to %g, %u cuda threads",
            throughput2intensity(throughput), throughput);
        s_init[thr_id] = true;
    }

    if (zano && s_kat_failed) { *hashes_done = 0; usleep(1000 * 1000); return 0; }

    int regenerated = 0;
    if (!ppmulti_core_ensure(s_core[thr_id], (int)work->height, &regenerated)) {
        gpulog(LOG_ERR, thr_id, "%s: DAG build failed for height %u", pp->name, work->height);
        *hashes_done = 0;
        usleep(1000 * 1000);
        return 0;
    }
    if (regenerated && !opt_quiet)
        gpulog(LOG_INFO, thr_id, "%s DAG ready (height %u)", pp->name, work->height);

    // Re-run the GPU/CPU self-test whenever the JIT program changes. The kernel
    // is specialized per period, so a one-shot test at startup would never see
    // later periods (and a fresh epoch rebuilds the DAG under it).
    const uint64_t cur_epoch = (uint64_t)work->height / (uint64_t)pp->epoch_length;
    const uint64_t cur_period = (uint64_t)work->height / (uint64_t)pp->period_length;
    if (!s_selftest_done[thr_id] || s_selftest_epoch[thr_id] != cur_epoch ||
        s_selftest_period[thr_id] != cur_period) {
        const int self = ppmulti_core_selftest(s_core[thr_id], (int)work->height);
        s_selftest_done[thr_id] = true;
        s_selftest_epoch[thr_id] = cur_epoch;
        s_selftest_period[thr_id] = cur_period;
        if (self == 0)
            gpulog(LOG_WARNING, thr_id, "%s self-test FAILED (GPU/CPU mismatch, epoch %llu period %llu)",
                pp->name, (unsigned long long)cur_epoch, (unsigned long long)cur_period);
        else if (self < 0)
            gpulog(LOG_ERR, thr_id, "%s self-test could not run (JIT/launch/readback error)", pp->name);
        else if (opt_debug)
            gpulog(LOG_DEBUG, thr_id, "%s self-test OK (epoch %llu period %llu)",
                pp->name, (unsigned long long)cur_epoch, (unsigned long long)cur_period);
    }

    // Job signature: reset the nonce cursor on a genuinely new job.
    uint32_t sig = 2166136261u;
    for (int i = 0; i < 32; i++) { sig ^= work->kawpow_header[i]; sig *= 16777619u; }
    for (int i = 0; i < 32; i++) { sig ^= work->kawpow_target[i]; sig *= 16777619u; }
    sig ^= work->height; sig *= 16777619u;
    if (!s_sig_set[thr_id] || sig != s_sig[thr_id]) {
        if (zano) {
            // EthProxy leaves the whole nonce to the miner. Randomize each
            // worker's starting point and reserve the top nibble for the GPU.
            uint64_t random_nonce;
            if (RAND_bytes(reinterpret_cast<unsigned char*>(&random_nonce), sizeof(random_nonce)) != 1) {
                gpulog(LOG_ERR, thr_id, "ProgPoWZ: could not initialize nonce");
                *hashes_done = 0;
                usleep(1000 * 1000);
                return 0;
            }
            s_cursor[thr_id] = random_nonce & 0x07ffffffffffffffULL;
        } else {
            s_cursor[thr_id] = (uint64_t)thr_id << 44;
        }
        s_sig[thr_id] = sig;
        s_sig_set[thr_id] = true;
    }

    // The nonce space below the top nibble is 60 bits wide for Zano (the whole
    // nonce is miner-controlled) and 48 bits wide for the ethproxy variants.
    // Wrap before a scan instead of letting start_nonce + throughput cross into
    // the reserved prefix bits, which would rescan another worker's range.
    if (zano) {
        const uint64_t lo = s_cursor[thr_id] & 0x0fffffffffffffffULL;
        s_cursor[thr_id] = (lo + throughput > 0x1000000000000000ULL) ? 0 : lo;
    } else {
        const uint64_t lo = s_cursor[thr_id] & 0xffffffffffffULL;
        s_cursor[thr_id] = (lo + throughput > 0x1000000000000ULL) ? 0 : lo;
    }
    const uint64_t start_nonce = zano
        ? ((uint64_t)thr_id << 60) | (s_cursor[thr_id] & 0x0fffffffffffffffULL)
        : ((uint64_t)work->kawpow_prefix << 48) | (s_cursor[thr_id] & 0xffffffffffffULL);

    uint64_t found_nonce = 0;
    unsigned char mix[32], final[32];
    int rc = ppmulti_core_search(s_core[thr_id], work->kawpow_header, start_nonce,
        work->kawpow_target, (int)work->height, throughput, &found_nonce, mix, final);

    if (rc == -1) {
        // JIT/launch/readback failed: nothing was scanned, so do not report
        // hashes or advance the nonce cursor. Rate-limit the log; a persistent
        // failure would otherwise print on every scanhash call.
        const time_t now = time(NULL);
        if (now - s_last_error[thr_id] >= 30) {
            gpulog(LOG_ERR, thr_id, "%s: kernel launch/readback failed", pp->name);
            s_last_error[thr_id] = now;
        }
        *hashes_done = 0;
        usleep(1000 * 1000);
        return 0;
    }

    *hashes_done = throughput;
    s_cursor[thr_id] += throughput;

    if (rc == 1) {
        work->kawpow_nonce = found_nonce;
        memcpy(work->kawpow_mix, mix, 32);
        work->nonces[0] = (uint32_t)found_nonce;
        work->valid_nonces = 1;
        uint32_t hash_le[8];
        for (int i = 0; i < 8; i++) hash_le[7 - i] = be32dec(final + 4 * i);
        bn_set_target_ratio(work, hash_le, 0);
        return 1;
    } else if (rc == -2) {
        gpu_increment_reject(thr_id);
        if (!opt_quiet)
            gpulog(LOG_WARNING, thr_id, "%s result does not validate on CPU!", pp->name);
    }

    return 0;
}

static void ppmulti_free(int thr_id)
{
    if (!s_init[thr_id]) return;
    if (s_core[thr_id]) { ppmulti_core_destroy(s_core[thr_id]); s_core[thr_id] = NULL; }
    s_sig_set[thr_id] = false;
    s_selftest_done[thr_id] = false;
    s_selftest_epoch[thr_id] = 0;
    s_selftest_period[thr_id] = 0;
    s_last_error[thr_id] = 0;
    s_init[thr_id] = false;
}

// ---- Per-variant ccminer entry points ---------------------------------------

extern "C" int scanhash_meowpow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_MEOWPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_evrprogpow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_EVRPROGPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_firopow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_FIROPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_progpowz(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_PROGPOWZ, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_meraki(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_MERAKI, thr_id, work, max_nonce, hashes_done); }

extern "C" void free_meowpow(int thr_id)    { ppmulti_free(thr_id); }
extern "C" void free_evrprogpow(int thr_id) { ppmulti_free(thr_id); }
extern "C" void free_firopow(int thr_id)    { ppmulti_free(thr_id); }
extern "C" void free_progpowz(int thr_id)   { ppmulti_free(thr_id); }
extern "C" void free_meraki(int thr_id)     { ppmulti_free(thr_id); }
