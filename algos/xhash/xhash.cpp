// SPDX-License-Identifier: GPL-3.0-or-later
//
// XHash (Parallax) ccminer bridge: scanhash_xhash + init/free.
//
// Work arrives through the shared KawPoW/ethproxy stratum path (see util.cpp
// and ccminer.cpp): header hash, seed hash, 256-bit target and extranonce
// prefix. The seed hash selects the epoch; every GPU candidate is re-verified
// against the CPU XHash reference before it can become a submitted share.

#include <cuda_runtime.h>
#include <cuda.h>

#include "xhash_core.h"
#include "miner.h"
#include "cuda/helper.cuh"

#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif

static void   *s_core[MAX_GPUS]   = { 0 };
static bool    s_init[MAX_GPUS]   = { 0 };
static bool    s_selftested[MAX_GPUS] = { 0 };
static bool    s_tuned[MAX_GPUS] = { 0 };
static bool    s_nojob_logged[MAX_GPUS] = { 0 };

struct nonce_range
{
	char job_id[sizeof(((struct work *)0)->job_id)];
	unsigned char header[32];
	unsigned char seed[32];
	uint64_t prefix;
	unsigned prefix_len;
	int epoch;
	uint64_t cursor;
	uint64_t last;
	bool initialized;
	bool exhausted;
};

static nonce_range s_ranges[MAX_GPUS] = {};

// Parallax seeds every 720 blocks. If the seed hash is not recognised, fall
// back to the height supplied by the pool.
static int xhash_epoch_for_work(struct work *work)
{
	int seed_epoch = -1;
	bool have_seed = false;
	for (int i = 0; i < 32; i++)
		if (work->kawpow_seed[i]) { have_seed = true; break; }
	if (have_seed)
		seed_epoch = xhash_core_epoch_from_seed(work->kawpow_seed);
	if (seed_epoch >= 0)
		return seed_epoch;
	return (int)(work->height / 720u);
}

extern "C" int scanhash_xhash(int thr_id, struct work *work, unsigned long *hashes_done,
	struct timeval *scan_start)
{
	*hashes_done = 0;
	const int dev_id = device_map[thr_id];

	// --benchmark: deterministic epoch-0 job with an easy share target.
	if (opt_benchmark && !work->is_kawpow) {
		work->is_kawpow = true;
		work->height = 0;
		for (int i = 0; i < 32; i++) {
			work->kawpow_header[i] = (unsigned char)(i + 1);
			work->kawpow_seed[i] = 0;
		}
		memset(work->kawpow_target, 0, 32);
		work->kawpow_target[0] = 0xff; // easy target for --benchmark
		work->xhash_prefix = 0;
		work->xhash_prefix_len = 0;
	}

	if (!work->is_kawpow) {
		if (!s_nojob_logged[thr_id]) {
			s_nojob_logged[thr_id] = true;
			gpulog(LOG_WARNING, thr_id, "XHash: job has no kawpow header/target");
		}
		return 0;
	}

	const uint32_t throughput = cuda_default_throughput(thr_id, 1U << 20);
	const int epoch = xhash_epoch_for_work(work);
	if (epoch < 0) {
		gpulog(LOG_ERR, thr_id, "XHash: could not determine epoch from seed/height");
		return 0;
	}

	const unsigned plen = work->xhash_prefix_len;
	if (plen >= 8) {
		gpulog(LOG_ERR, thr_id, "XHash: extranonce prefix consumes the whole nonce");
		return 0;
	}

	// A vardiff update changes which shares qualify while leaving the nonce range in progress.
	nonce_range &range = s_ranges[thr_id];
	if (!range.initialized || strcmp(range.job_id, work->job_id) ||
		range.prefix != work->xhash_prefix ||
		range.prefix_len != plen || range.epoch != epoch ||
		memcmp(range.header, work->kawpow_header, sizeof(range.header)) ||
		memcmp(range.seed, work->kawpow_seed, sizeof(range.seed))) {
		memcpy(range.job_id, work->job_id, sizeof(range.job_id));
		memcpy(range.header, work->kawpow_header, sizeof(range.header));
		memcpy(range.seed, work->kawpow_seed, sizeof(range.seed));
		range.prefix = work->xhash_prefix;
		range.prefix_len = plen;
		range.epoch = epoch;
		range.initialized = true;

		// Split the inclusive suffix range across miner threads without
		// forming mask + 1, which can overflow for an empty prefix.
		const uint64_t mask = UINT64_MAX >> (8 * plen);
		const uint64_t threads = opt_n_threads;
		const uint64_t thread = thr_id;
		const uint64_t per_thread = mask / threads;
		const uint64_t extra = mask % threads + 1;
		range.cursor = thread * per_thread + (thread < extra ? thread : extra);
		range.exhausted = per_thread == 0 && thread >= extra;
		if (!range.exhausted)
			range.last = range.cursor + per_thread - (thread >= extra);
	}

	if (range.exhausted || !throughput) {
		usleep(10000);
		return 0;
	}

	if (!s_init[thr_id]) {
		// The DAG pointer, header and target are shared CUDA symbols on each device.
		for (int thread = 0; thread < opt_n_threads; thread++) {
			if (thread != thr_id && device_map[thread] == dev_id) {
				gpulog(LOG_ERR, thr_id, "XHash requires one mining thread per GPU (check -d and -t)");
				proper_exit(EXIT_CODE_SW_INIT_ERROR);
				return 0;
			}
		}
		cudaSetDevice(dev_id);
		if (opt_cudaschedule == -1 && gpu_threads == 1) {
			cudaDeviceReset();
			cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
		}
		s_core[thr_id] = xhash_core_create();
		if (!s_core[thr_id]) {
			gpulog(LOG_ERR, thr_id, "XHash: core init failed");
			return 0;
		}
		gpulog(LOG_INFO, thr_id, "Intensity set to %g, %u cuda threads",
			throughput2intensity(throughput), throughput);
		s_init[thr_id] = true;
	}

	int regenerated = 0;
	if (!xhash_core_ensure(s_core[thr_id], epoch, &regenerated)) {
		gpulog(LOG_ERR, thr_id, "XHash: DAG build failed for epoch %d", epoch);
		return 0;
	}
	if (regenerated && !opt_quiet)
		gpulog(LOG_INFO, thr_id, "XHash DAG ready (epoch %d)", epoch);

	if (!s_selftested[thr_id]) {
		if (!xhash_core_selftest(s_core[thr_id], epoch)) {
			gpulog(LOG_ERR, thr_id, "XHash self-test failed");
			return 0;
		}
		s_selftested[thr_id] = true;
	}

	if (!s_tuned[thr_id]) {
		if (xhash_core_tune(s_core[thr_id], throughput) < 0)
			return 0;
		s_tuned[thr_id] = true;
	}

	const uint64_t last_offset = range.last - range.cursor;
	const uint32_t batch = last_offset < throughput ? (uint32_t)(last_offset + 1) : throughput;
	const uint64_t start_nonce = range.prefix | range.cursor;

	uint64_t found_nonce = 0;
	unsigned char mix[32], final[32];
	// Start timing after DAG generation, self-test and kernel tuning.
	gettimeofday(scan_start, NULL);
	int rc = xhash_core_search(s_core[thr_id], work->kawpow_header, start_nonce,
		work->kawpow_target, batch, &found_nonce, mix, final);

	if (rc == -1) {
		gpulog(LOG_ERR, thr_id, "XHash: search batch failed");
		return 0;
	}

	*hashes_done = batch;
	if (last_offset == batch - 1)
		range.exhausted = true;
	else
		range.cursor += batch;

	if (rc == 1) {
		work->kawpow_nonce = found_nonce;
		memcpy(work->kawpow_mix, mix, 32);
		work->nonces[0] = (uint32_t)found_nonce;
		work->valid_nonces = 1;
		// Final hash (MSB-first) -> LE words for --show-diff, as in kawpow.
		uint32_t hash_le[8];
		for (int i = 0; i < 8; i++) hash_le[7 - i] = be32dec(final + 4 * i);
		bn_set_target_ratio(work, hash_le, 0);
		return 1;
	}
	if (rc == -2) {
		gpu_increment_reject(thr_id);
		if (!opt_quiet)
			gpulog(LOG_WARNING, thr_id, "XHash result does not validate on CPU!");
	}
	return 0;
}

extern "C" void free_xhash(int thr_id)
{
	if (!s_init[thr_id]) return;
	if (s_core[thr_id]) { xhash_core_destroy(s_core[thr_id]); s_core[thr_id] = NULL; }
	s_ranges[thr_id].initialized = false;
	s_selftested[thr_id] = false;
	s_tuned[thr_id] = false;
	s_init[thr_id] = false;
}
