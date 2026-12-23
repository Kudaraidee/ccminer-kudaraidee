// Mercatura-Core a2e485bfa85c621a9dbace3e6a587544ac3fafdd:
// src/mining/mercahash_gpu_specialized.h and cuda_backend.cu (V2 kernels).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>

#define MH_CUDA
#define MH_VERSION 2
namespace mh_v2 {
#include "mercahash_gpu_specialized.h"
}
#include "mercahash_v2_kernels.cuh"
#include "mercahash_tune.h"
#include "../mercahash.h"
#include <cstdlib>
#include "miner.h"

namespace {
constexpr size_t pad_bytes = MH_LINE_COUNT * MH_LINE_WORDS * sizeof(mh_v2::mh_u64);
static_assert(pad_bytes == 16 * 1024 * 1024, "MercaHash V2 scratchpad");

struct Batch {
	// Device buffers allocated for `capacity` (max that fits in VRAM).
	unsigned char *input, *output;
	mh_v2::mh_u64 *states, *pad;
	// Phase 9: Pinned host buffers for double buffering (2 sets, one per stream).
	unsigned char *headers_pinned[2];
	unsigned char *hashes_pinned[2];
	// Device scratch is shared, so finish one batch before launching the next.
	cudaStream_t streams[2];
	int stream_idx = 0;
	cudaGraphExec_t graphs[2] = {};
	bool capture_attempted[2] = {};
	cudaEvent_t start = nullptr, stop = nullptr;
	mh_tune::GpuTuneState tune;
	char tune_path[512];
	int major, minor, sm_count;
	void *cpu_pad = nullptr;
	bool throttled = false;

	unsigned capacity;   // total device buffers allocated
	unsigned size;       // active batch size (<= capacity, auto-tuned)
	double last_temp_check = 0;   // steady_clock seconds of last temp read
	int cached_temp = -1;         // last GPU temperature (°C), -1 = unknown

	cudaError_t allocate(int dev, size_t available)
	{
		cudaDeviceProp props;
		cudaError_t err = cudaGetDeviceProperties(&props, dev);
		if (err != cudaSuccess) return err;

		const bool gp107 = props.major == 6 && props.minor == 1 && props.multiProcessorCount == 6;
		const unsigned hard_limit = gp107 ? 120u : 64u;
		unsigned max_batch = (unsigned)(available / 2 / pad_bytes);
		if (max_batch > hard_limit) max_batch = hard_limit;
		if (max_batch < 8) return cudaErrorMemoryAllocation;
		capacity = max_batch;

		major = props.major;
		minor = props.minor;
		sm_count = props.multiProcessorCount;
		tune = mh_tune::GpuTuneState{};

		// Load persisted tuning state if available so we skip re-probing on
		// every process start.
		const char* home = getenv("HOME");
		if (home && *home)
			snprintf(tune_path, sizeof(tune_path), "%s/.ccminer-mercahash-tune-%d.txt", home, dev);
		else
			snprintf(tune_path, sizeof(tune_path), "./.ccminer-mercahash-tune-%d.txt", dev);
		tune.load(tune_path, major, minor, sm_count, capacity);
		cpu_pad = malloc(pad_bytes);
		if (!cpu_pad) return cudaErrorMemoryAllocation;
		if ((err = cudaEventCreate(&start)) != cudaSuccess) return err;
		if ((err = cudaEventCreate(&stop)) != cudaSuccess) return err;

		// Allocate once for the maximum batch; size is tuned separately.
		if ((err = cudaMalloc(&input, capacity * 80)) != cudaSuccess) return err;
		if ((err = cudaMalloc(&output, capacity * 32)) != cudaSuccess) {
			cudaFree(input); input = nullptr;
			return err;
		}
		if ((err = cudaMalloc(&states, capacity * 16 * sizeof(*states))) != cudaSuccess) {
			cudaFree(input); input = nullptr;
			cudaFree(output); output = nullptr;
			return err;
		}
		if ((err = cudaMalloc(&pad, capacity * pad_bytes)) != cudaSuccess) {
			cudaFree(input); input = nullptr;
			cudaFree(output); output = nullptr;
			cudaFree(states); states = nullptr;
			return err;
		}
		if ((err = cudaStreamCreate(&streams[0])) != cudaSuccess) return err;
		if ((err = cudaStreamCreate(&streams[1])) != cudaSuccess) return err;

		// Phase 9: Allocate pinned host memory for double buffering.
		for (int i = 0; i < 2; ++i) {
			if ((err = cudaMallocHost(&headers_pinned[i], 120 * 80)) != cudaSuccess) return err;
			if ((err = cudaMallocHost(&hashes_pinned[i], 120 * 32)) != cudaSuccess) {
				cudaFreeHost(headers_pinned[i]);
				headers_pinned[i] = nullptr;
				return err;
			}
		}
		size = tune.batch();
		return cudaSuccess;
	}

	void free_resources()
	{
		for (int i = 0; i < 2; ++i) {
			if (streams[i]) cudaStreamSynchronize(streams[i]);
			if (graphs[i]) cudaGraphExecDestroy(graphs[i]);
			graphs[i] = nullptr;
			capture_attempted[i] = false;
			if (streams[i]) { cudaStreamDestroy(streams[i]); streams[i] = nullptr; }
			if (headers_pinned[i]) { cudaFreeHost(headers_pinned[i]); headers_pinned[i] = nullptr; }
			if (hashes_pinned[i]) { cudaFreeHost(hashes_pinned[i]); hashes_pinned[i] = nullptr; }
		}
		if (start) { cudaEventDestroy(start); start = nullptr; }
		if (stop) { cudaEventDestroy(stop); stop = nullptr; }
		free(cpu_pad);
		cpu_pad = nullptr;
		throttled = false;
		last_temp_check = 0;
		cached_temp = -1;
		cudaFree(pad);      pad = nullptr;
		cudaFree(states);   states = nullptr;
		cudaFree(output);   output = nullptr;
		cudaFree(input);    input = nullptr;
		capacity = 0;
		size = 0;
		stream_idx = 0;
	}

	// Capture and direct execution must use identical launch geometry.
	cudaError_t enqueue(unsigned n, cudaStream_t st, int stream_idx)
	{
		using namespace mh_v2;
		cudaError_t err;
		const auto current_config = tune.config();
		// H2D headers (async). Phase 9: use pinned buffer for this stream.
		err = cudaMemcpyAsync(input, headers_pinned[stream_idx], n * 80, cudaMemcpyHostToDevice, st);
		if (err != cudaSuccess) return err;

		// Stage 1: init
		mh_init<<<n, 32, 0, st>>>(input, states, n);
		if ((err = cudaGetLastError()) != cudaSuccess) return err;

		const unsigned sm_blocks = unsigned(sm_count) * 2;

		// Stage 2: fill, stride 16384 lines per launch.
		// Phase 10: Use tuned fill_threads from current_config.
		const unsigned fill_threads = current_config.fill_threads;
		const unsigned fill_blocks_req = (n + fill_threads - 1) / fill_threads;
		const unsigned fill_blocks = max(fill_blocks_req, max(sm_blocks, 8u));
		for (unsigned i = 0; i < MH_LINE_COUNT; i += 16384) {
			research_fill<<<fill_blocks, fill_threads, 0, st>>>(
				states, pad, n, i, i + 16384);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}

		// Stage 3: bind, 64 blocks per launch.
		// Phase 10: Use tuned bind configuration from current_config.
		const unsigned bind_hashes = current_config.bind_threads / 32;
		const unsigned bind_blocks = (n + bind_hashes - 1) / bind_hashes;
		const unsigned bind_threads = current_config.bind_threads;
		for (unsigned i = 0; i < MH_BIND_BLOCK_COUNT; i += 64) {
			research_bind<<<bind_blocks, bind_threads, 0, st>>>(states, pad, n, i, i + 64);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}

		// Stage 4: mix, one-based inclusive steps.
		const unsigned mix_hashes = MIX_HASHES;
		const unsigned mix_blocks_req = (n + mix_hashes - 1) / mix_hashes;
		const unsigned mix_blocks = max(mix_blocks_req, sm_blocks);
		const unsigned mix_threads = MIX_THREADS;
		for (unsigned i = 1; i <= 16384; i += 256) {
			research_mix<<<mix_blocks, mix_threads, 0, st>>>(
				states, pad, n, i, i + 255);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}

		// Stage 5: final
		mh_final<<<n, 32, 0, st>>>(input, states, pad, output, n, 0, 0);
		if ((err = cudaGetLastError()) != cudaSuccess) return err;

		// D2H hashes (async). Phase 9: use pinned buffer for this stream.
		err = cudaMemcpyAsync(hashes_pinned[stream_idx], output, n * 32, cudaMemcpyDeviceToHost, st);
		if (err != cudaSuccess) return err;

		return cudaSuccess;
	}

	cudaError_t capture(unsigned n, int si)
	{
		cudaStream_t st = streams[si];
		cudaError_t err = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
		if (err != cudaSuccess) return err;
		err = enqueue(n, st, si);
		cudaGraph_t graph = nullptr;
		cudaError_t end = cudaStreamEndCapture(st, &graph);
		if (err == cudaSuccess) err = end;
		if (err == cudaSuccess)
			err = cudaGraphInstantiate(&graphs[si], graph, nullptr, nullptr, 0);
		if (graph) cudaGraphDestroy(graph);
		return err;
	}

	cudaError_t run(unsigned n, int thr, int si, bool mining)
	{
		if (!n || n > size) return cudaErrorInvalidValue;
		cudaStream_t st = streams[si];
		const bool full = mining && !throttled && n == tune.batch();
		// Graph memcpy nodes retain both pinned addresses. Never replay a
		// graph for the other buffer, a partial scan or a tuning probe.
		const bool replay = full && tune.ready;
		if (replay && !capture_attempted[si]) {
			capture_attempted[si] = true;
			cudaError_t err = capture(n, si);
			if (err != cudaSuccess) {
				gpulog(LOG_WARNING, thr, "MercaHash V2 graph %d unavailable: %s", si, cudaGetErrorString(err));
				cudaGetLastError();
			}
		}
		const bool measure = full && !tune.ready;
		cudaError_t err;
		if (measure && (err = cudaEventRecord(start, st)) != cudaSuccess) return err;
		err = replay && graphs[si] ? cudaGraphLaunch(graphs[si], st) : enqueue(n, st, si);
		if (err != cudaSuccess) return err;
		if (measure && (err = cudaEventRecord(stop, st)) != cudaSuccess) return err;
		if ((err = cudaStreamSynchronize(st)) != cudaSuccess) return err;
		if (measure) {
			float ms;
			if ((err = cudaEventElapsedTime(&ms, start, stop)) != cudaSuccess) return err;
			tune.record(n, ms, capacity);
			size = tune.batch();
			if (tune.ready) {
				gpulog(LOG_INFO, thr, "MercaHash V2 tuned batch=%u fill=%u bind=%u",
				       size, tune.config().fill_threads, tune.config().bind_threads);
				if (!tune.save(tune_path, major, minor, sm_count, capacity))
					gpulog(LOG_WARNING, thr, "MercaHash V2 could not save tuning results");
			}
		}
		return cudaSuccess;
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
			unsigned char *h = headers_pinned[stream_idx] + 80 * p;
			unsigned k = p % 7;
			for (unsigned j = 0; j < 80; ++j)
				h[j] = k == 0 ? 0 : k == 1 ? j : k == 2 ? 255 : (j * 37 + 11) & 255;
			if (k >= 4) le32enc(h + 76, k - 3);
		}
		int si = stream_idx;
		stream_idx = 1 - stream_idx;
		cudaError_t err = run(size, thr, si, false);
		if (err != cudaSuccess) {
			gpulog(LOG_ERR, thr, "MercaHash V2 selftest: %s", cudaGetErrorString(err));
			return false;
		}
		for (unsigned p = 0; p < size; ++p) {
			char hex[65];
			for (unsigned j = 0; j < 32; ++j)
				sprintf(hex + 2 * j, "%02x", hashes_pinned[si][p * 32 + j]);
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

} // namespace

// Temperature readings come from ccminer's globals (set by --max-temp /
// --resume-temp). Mercahash reads the GPU temperature via nvidia-smi and
// throttles the batch size downward when the card gets hot.
extern double opt_max_temp;
extern double opt_resume_temp;

static int read_gpu_temp(int dev_index)
{
    // Query nvidia-smi for the GPU core temperature in °C.
    char cmd[256];
    snprintf(cmd, sizeof(cmd),
        "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -i %d 2>/dev/null",
        dev_index);
    FILE* f = popen(cmd, "r");
    if (!f) return -1;
    int temp = -1;
    if (fscanf(f, "%d", &temp) != 1) temp = -1;
    pclose(f);
    return temp;
}

extern "C" void free_mercahash(int thr)
{
	Batch &b = batches[thr];
	if (!b.size) return;
	cudaSetDevice(device_map[thr]);
	b.free_resources();
}

extern "C" int scanhash_mercahash(int thr, struct work *w, uint32_t last, unsigned long *done)
{
	*done = 0;
	w->valid_nonces = 0;
	Batch &b = batches[thr];
	cudaError_t err = cudaSetDevice(device_map[thr]);
	if (err == cudaSuccess && !b.size) {
		size_t available = 0, total = 0;
		cudaMemGetInfo(&available, &total);
		int dev;
		cudaGetDevice(&dev);
		err = b.allocate(dev, available);
		if (err == cudaSuccess && !b.verify(thr)) {
			b.free_resources();
			return -1;
		}
		gpulog(LOG_INFO, thr, "MercaHash V2 batch=%u capacity=%u (auto-tune)",
		       b.size, b.capacity);
	}
	const uint32_t first = w->data[19];
	if (err == cudaSuccess && first <= last) {
		// Thermal throttling: check GPU temperature periodically (max once per
		// 30 seconds) and reduce batch size if the card is too hot.
		if (opt_max_temp > 0.0) {
			auto now = std::chrono::steady_clock::now();
			double elapsed = std::chrono::duration<double>(now.time_since_epoch()).count();
			if (elapsed - b.last_temp_check > 30.0) {
				b.last_temp_check = elapsed;
				b.cached_temp = read_gpu_temp(device_map[thr]);
			}
			int temp = b.cached_temp;
			if (temp >= 0) {
				const double limit = opt_max_temp;
				const double resume = opt_resume_temp > 0 && opt_resume_temp < limit ?
					opt_resume_temp : (limit > 10 ? limit - 10 : limit * 0.9);
				if (temp >= (int)limit && !b.throttled) {
					b.throttled = true;
					if (b.tune.batch_idx > 0)
						b.size = mh_tune::CANDIDATES[b.tune.batch_idx - 1];
				} else if (temp <= (int)resume && b.throttled) {
					b.throttled = false;
					b.size = b.tune.batch();
				}
			}
		}
		// ccminer increments the last scanned nonce before the next call.
		unsigned n = last - first >= b.size ? b.size : last - first + 1;
		for (unsigned i = 0; i < n; ++i) {
			unsigned char *h = b.headers_pinned[b.stream_idx] + 80 * i;
			for (unsigned j = 0; j < 19; ++j) be32enc(h + 4 * j, w->data[j]);
			be32enc(h + 76, first + i);
		}
		int si = b.stream_idx;
		b.stream_idx = 1 - b.stream_idx;
		err = b.run(n, thr, si, true);
		if (err == cudaSuccess) {
			for (unsigned i = 0; i < n; ++i) {
				uint32_t hash[8];
				memcpy(hash, b.hashes_pinned[si] + 32 * i, sizeof(hash));
				w->data[19] = first + i;
				*done = i + 1;
				if (hash[7] > w->target[7] || !fulltest(hash, w->target)) continue;
				// Rebuild the header from the job, independently of pinned GPU input.
				unsigned char header[80];
				for (unsigned j = 0; j < 20; ++j) be32enc(header + 4 * j, w->data[j]);
				uint32_t cpu[8];
				mercahash_cpu_hash(reinterpret_cast<unsigned char *>(cpu), header, b.cpu_pad);
				if (memcmp(cpu, hash, sizeof(cpu)) || !fulltest(cpu, w->target)) {
					gpu_increment_reject(thr);
					gpulog(LOG_WARNING, thr, "MercaHash V2 CPU verification failed at nonce %08x", first + i);
					continue;
				}
				int slot = w->valid_nonces++;
				w->nonces[slot] = first + i;
				bn_set_target_ratio(w, cpu, slot);
				if (w->valid_nonces == MAX_NONCES) break;
			}
			return w->valid_nonces;
		}
	}
	if (err == cudaSuccess) return 0;
	gpulog(LOG_ERR, thr, "MercaHash V2: %s", cudaGetErrorString(err));
	b.free_resources();
	return -1;
}
