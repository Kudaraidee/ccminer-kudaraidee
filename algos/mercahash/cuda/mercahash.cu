// Mercatura-Core a2e485bfa85c621a9dbace3e6a587544ac3fafdd:
// src/mining/mercahash_gpu_specialized.h and cuda_backend.cu (V2 kernels).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#define MH_CUDA
#define MH_VERSION 2
namespace mh_v2 {
#include "mercahash_gpu_specialized.h"
}
#include "mercahash_v2_kernels.cuh"
#include "miner.h"

namespace {
constexpr unsigned capacity = 120;
constexpr size_t pad_bytes = MH_LINE_COUNT * MH_LINE_WORDS * sizeof(mh_v2::mh_u64);
static_assert(pad_bytes == 16 * 1024 * 1024, "MercaHash V2 scratchpad");

struct Batch {
	unsigned char headers[capacity * 80], hashes[capacity * 32];
	unsigned char *input, *output;
	mh_v2::mh_u64 *states, *pad;
	unsigned size;

	cudaError_t allocate()
	{
		size_t available, total;
		cudaError_t err = cudaMemGetInfo(&available, &total);
		if (err != cudaSuccess) return err;
		// Budget half the free VRAM for scratchpads. Keep the measured
		// Pascal batch size specific to the six-SM GTX 1050 Ti.
		int dev;
		cudaDeviceProp props;
		if ((err = cudaGetDevice(&dev)) != cudaSuccess ||
		    (err = cudaGetDeviceProperties(&props, dev)) != cudaSuccess)
			return err;
		const bool gp107 = props.major == 6 && props.minor == 1 && props.multiProcessorCount == 6;
		const unsigned limit = gp107 ? capacity : 64;
		size = (unsigned)(available / 2 / pad_bytes);
		if (size > limit) size = limit;
		if (size >= 8) size -= size % mh_v2::MIX_HASHES;
		if (size < 7) return cudaErrorMemoryAllocation;
		if ((err = cudaMalloc(&input, size * 80)) != cudaSuccess ||
		    (err = cudaMalloc(&output, size * 32)) != cudaSuccess ||
		    (err = cudaMalloc(&states, size * 16 * sizeof(*states))) != cudaSuccess)
			return err;
		return cudaMalloc(&pad, size * pad_bytes);
	}

	cudaError_t run(unsigned n)
	{
		using namespace mh_v2;
		cudaError_t err = cudaMemcpy(input, headers, n * 80, cudaMemcpyHostToDevice);
		if (err != cudaSuccess) return err;
		mh_init<<<n, 32>>>(input, states, n);
		if ((err = cudaGetLastError()) != cudaSuccess) return err;
		for (unsigned i = 0; i < MH_LINE_COUNT; i += 16384) {
			research_fill<<<(n + HASHES_PER_BLOCK - 1) / HASHES_PER_BLOCK, FILL_THREADS>>>(
				states, pad, n, i, i + 16384);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}
		for (unsigned i = 0; i < MH_BIND_BLOCK_COUNT; i += 64) {
			research_bind<<<n, 32>>>(states, pad, n, i, i + 64);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}
		// Mix uses one-based inclusive bounds (Core V2_MIX_STEPS).
		for (unsigned i = 1; i <= 16384; i += 256) {
			research_mix<<<(n + MIX_HASHES - 1) / MIX_HASHES, MIX_THREADS>>>(
				states, pad, n, i, i + 255);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}
		mh_final<<<n, 32>>>(input, states, pad, output, n, 0, 0);
		if ((err = cudaGetLastError()) != cudaSuccess) return err;
		return cudaMemcpy(hashes, output, n * 32, cudaMemcpyDeviceToHost);
	}

	// Frozen raw bytes from src/test/mercahash_v2_tests.cpp.
	bool verify(int thr)
	{
		static const char *const vectors[] = {
			"eb53364febf3cbe079be98c554f125ee3b78cc64d162fb831f4364f0f8b26dd8",
			"98c21c199742ff142100cc795857156909d73ac8fa81012a2803158dc0927b63",
			"306b4fd4000c5605e57f48395daf1e176c8cc92fd72a14440a9d028f4de93d62",
			"1328a9db2db6212d474953c5c5a5e20d91a04179d77c60c460ede9b61015243c",
			"2c3584c45afe5c1d9da5960519512a72fa8c2b12e2fef818ee4a11d9ce1b212d",
			"61660fe9341245f077278ebbf6ccd9f590848fc7ccd0d542fb546dc4944f575e",
			"921ed70fbd12e3cd51f03e34bfed923cc96e874ad22b05379c6ae14c610c8ede"
		};
		for (unsigned p = 0; p < size; ++p) {
			unsigned char *h = headers + 80 * p;
			unsigned k = p % 7;
			for (unsigned j = 0; j < 80; ++j)
				h[j] = k == 0 ? 0 : k == 1 ? j : k == 2 ? 255 : (j * 37 + 11) & 255;
			if (k >= 4) le32enc(h + 76, k - 3);
		}
		cudaError_t err = run(size);
		if (err != cudaSuccess) {
			gpulog(LOG_ERR, thr, "MercaHash V2 selftest: %s", cudaGetErrorString(err));
			return false;
		}
		for (unsigned p = 0; p < size; ++p) {
			char hex[65];
			for (unsigned j = 0; j < 32; ++j)
				sprintf(hex + 2 * j, "%02x", hashes[p * 32 + j]);
			if (strcmp(hex, vectors[p % 7])) {
				gpulog(LOG_ERR, thr, "MercaHash V2 vector %u mismatch: %s", p % 7, hex);
				return false;
			}
		}
		gpulog(LOG_INFO, thr, "MercaHash V2 selftest passed (7 vectors, batch %u)", size);
		return true;
	}
};
Batch batches[MAX_GPUS];
}

extern "C" void free_mercahash(int thr)
{
	Batch &b = batches[thr];
	if (!b.size) return;
	cudaSetDevice(device_map[thr]);
	cudaFree(b.pad);
	cudaFree(b.states);
	cudaFree(b.output);
	cudaFree(b.input);
	b = Batch{};
}

extern "C" int scanhash_mercahash(int thr, struct work *w, uint32_t last, unsigned long *done)
{
	*done = 0;
	w->valid_nonces = 0;
	Batch &b = batches[thr];
	cudaError_t err = cudaSetDevice(device_map[thr]);
	if (err == cudaSuccess && !b.size) {
		err = b.allocate();
		if (err == cudaSuccess && !b.verify(thr)) {
			free_mercahash(thr);
			return -1;
		}
	}
	const uint32_t first = w->data[19];
	if (err == cudaSuccess && first <= last) {
		// ccminer increments the last scanned nonce before the next call.
		unsigned n = last - first >= b.size ? b.size : last - first + 1;
		for (unsigned i = 0; i < n; ++i) {
			unsigned char *h = b.headers + 80 * i;
			for (unsigned j = 0; j < 19; ++j) be32enc(h + 4 * j, w->data[j]);
			be32enc(h + 76, first + i);
		}
		err = b.run(n);
		if (err == cudaSuccess) {
			for (unsigned i = 0; i < n; ++i) {
				uint32_t hash[8];
				memcpy(hash, b.hashes + 32 * i, sizeof(hash));
				w->data[19] = first + i;
				*done = i + 1;
				if (hash[7] > w->target[7] || !fulltest(hash, w->target)) continue;
				int slot = w->valid_nonces++;
				w->nonces[slot] = first + i;
				bn_set_target_ratio(w, hash, slot);
				if (w->valid_nonces == MAX_NONCES) break;
			}
			return w->valid_nonces;
		}
	}
	if (err == cudaSuccess) return 0;
	gpulog(LOG_ERR, thr, "MercaHash V2: %s", cudaGetErrorString(err));
	free_mercahash(thr);
	return -1;
}
