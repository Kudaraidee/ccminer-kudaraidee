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
	cudaStream_t streams[2];  // dual streams for H2D/kernel/D2H overlap
	int stream_idx = 0;       // alternates 0/1 on each scanhash call
	cudaEvent_t stream_events[2];  // completion event per stream
	bool stream_pending[2];        // whether a batch is in-flight on each stream
	// CUDA Graph for Phase 8: capture kernel launches once auto-tune settles
	cudaGraph_t graph = nullptr;
	cudaGraphExec_t graph_exec = nullptr;
	unsigned graph_batch = 0; // batch size the graph was captured for (0 = none)
	mh_tune::GpuTuneState tune;

	// Phase 10: Current kernel configuration being used.
	mh_tune::KernelConfig current_config = mh_tune::DEFAULT_CONFIG;
	bool config_exploring = false;  // true while exploring config candidates
	unsigned current_config_idx = 0; // index of config being explored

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

		// Phase 10: Identify GPU architecture for adaptive tuning.
		tune.arch_major = props.major;
		tune.arch_minor = props.minor;
		tune.sm_count = props.multiProcessorCount;
		tune.arch_identified = true;

		// Load persisted tuning state if available so we skip re-probing on
		// every process start.
		char tune_path[512];
		const char* home = getenv("HOME");
		if (home && *home)
			snprintf(tune_path, sizeof(tune_path), "%s/.ccminer-mercahash-tune-%d.txt", home, dev);
		else
			snprintf(tune_path, sizeof(tune_path), "./.ccminer-mercahash-tune-%d.txt", dev);
		tune.load(tune_path);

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
			stream_pending[i] = false;
			if ((err = cudaEventCreateWithFlags(&stream_events[i], cudaEventDisableTiming)) != cudaSuccess) return err;
		}

		// Start at the best-known batch, clamped to capacity. First launch:
		// tune.best_idx == 0 with no samples -> best_batch returns 8.
		unsigned b = tune.best_batch(capacity);
		if (b > capacity) b = capacity;
		if (b < 8) b = 8;
		// Round down to multiple of MIX_HASHES (8).
		b -= b % 8;
		size = b;

		// Phase 10: Set up configuration candidates if not already explored.
		// For first launch or when no persisted config state exists.
		if (tune.num_config_candidates == 0) {
			// Add default configuration first.
			tune.add_config_candidate(mh_tune::DEFAULT_CONFIG);
			// Add architecture-specific variations.
			// For GP107 (sm_61): try different thread counts.
			if (props.major == 6 && props.minor == 1) {
				// Try 64 threads for fill.
				mh_tune::KernelConfig cfg2 = mh_tune::DEFAULT_CONFIG;
				cfg2.fill_threads = 64;
				tune.add_config_candidate(cfg2);
				// Try 4 hashes/block for bind (128 threads).
				mh_tune::KernelConfig cfg3 = mh_tune::DEFAULT_CONFIG;
				cfg3.bind_threads = 128;
				cfg3.bind_hashes = 4;
				tune.add_config_candidate(cfg3);
			}
		}

		return cudaSuccess;
	}

	void free_resources()
	{
		// Phase 9: Free pinned memory and events.
		for (int i = 0; i < 2; ++i) {
			if (headers_pinned[i]) { cudaFreeHost(headers_pinned[i]); headers_pinned[i] = nullptr; }
			if (hashes_pinned[i]) { cudaFreeHost(hashes_pinned[i]); hashes_pinned[i] = nullptr; }
			if (stream_events[i]) { cudaEventDestroy(stream_events[i]); stream_events[i] = nullptr; }
			stream_pending[i] = false;
		}
		if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
		if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
		graph_batch = 0;
		if (streams[0]) { cudaStreamDestroy(streams[0]); streams[0] = nullptr; }
		if (streams[1]) { cudaStreamDestroy(streams[1]); streams[1] = nullptr; }
		cudaFree(pad);      pad = nullptr;
		cudaFree(states);   states = nullptr;
		cudaFree(output);   output = nullptr;
		cudaFree(input);    input = nullptr;
		capacity = 0;
		size = 0;
		stream_idx = 0;
	}

	// Phase 8: Capture a CUDA Graph for the given batch size and stream.
	// Replays all kernel launches + memcpys as a single graph exec to reduce
	// CPU launch overhead (146 kernel launches per batch on GTX 1050 Ti).
	// Phase 9: stream_idx selects the pinned host buffer set for double buffering.
	cudaError_t capture_graph(cudaStream_t st, unsigned n, int stream_idx)
	{
		using namespace mh_v2;
		if (n == 0 || n > size) return cudaErrorInvalidValue;

		// Destroy existing graph if any.
		if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
		if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
		graph_batch = 0;

		cudaError_t err = cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
		if (err != cudaSuccess) return err;

		// H2D headers (async). Phase 9: use pinned buffer for this stream.
		err = cudaMemcpyAsync(input, headers_pinned[stream_idx], n * 80, cudaMemcpyHostToDevice, st);
		if (err != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }

		// Stage 1: init
		mh_init<<<n, 32, 0, st>>>(input, states, n);
		if ((err = cudaGetLastError()) != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }

		// Query GPU SM count so launch configs scale across architectures.
		int dev_idx;
		cudaGetDevice(&dev_idx);
		int num_sm = 0;
		cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev_idx);
		const unsigned sm_blocks = (unsigned)num_sm * 2u; // 2 blocks/SM for occupancy

		// Stage 2: fill, stride 16384 lines per launch.
		constexpr unsigned fill_threads = 32;
		const unsigned fill_blocks_req = (n + fill_threads - 1) / fill_threads;
		const unsigned fill_blocks = max(fill_blocks_req, max(sm_blocks, 8u));
		for (unsigned i = 0; i < MH_LINE_COUNT; i += 16384) {
			research_fill<<<fill_blocks, fill_threads, 0, st>>>(
				states, pad, n, i, i + 16384);
			if ((err = cudaGetLastError()) != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }
		}

		// Stage 3: bind, 64 blocks per launch.
		for (unsigned i = 0; i < MH_BIND_BLOCK_COUNT; i += 64) {
			research_bind<<<(n + 7) / 8, 256, 0, st>>>(states, pad, n, i, i + 64);
			if ((err = cudaGetLastError()) != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }
		}

		// Stage 4: mix, one-based inclusive steps.
		const unsigned mix_blocks_req = (n + MIX_HASHES - 1) / MIX_HASHES;
		const unsigned mix_blocks = max(mix_blocks_req, sm_blocks);
		for (unsigned i = 1; i <= 16384; i += 256) {
			research_mix<<<mix_blocks, MIX_THREADS, 0, st>>>(
				states, pad, n, i, i + 255);
			if ((err = cudaGetLastError()) != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }
		}

		// Stage 5: final
		mh_final<<<n, 32, 0, st>>>(input, states, pad, output, n, 0, 0);
		if ((err = cudaGetLastError()) != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }

		// D2H hashes (async). Phase 9: use pinned buffer for this stream.
		err = cudaMemcpyAsync(hashes_pinned[stream_idx], output, n * 32, cudaMemcpyDeviceToHost, st);
		if (err != cudaSuccess) { cudaStreamEndCapture(st, nullptr); return err; }

		// End capture and instantiate.
		cudaGraph_t raw_graph = nullptr;
		err = cudaStreamEndCapture(st, &raw_graph);
		if (err != cudaSuccess) return err;
		graph = raw_graph;

		err = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
		if (err != cudaSuccess) return err;

		graph_batch = n;
		return cudaSuccess;
	}

	cudaError_t run(unsigned n, int thr, cudaStream_t st, int stream_idx)
	{
		using namespace mh_v2;
		if (n == 0 || n > size) return cudaErrorInvalidValue;

		cudaError_t err;

		// Phase 8: Use CUDA Graph if available and batch size matches.
		// Graph exec replaces 146 individual kernel launches per batch,
		// reducing CPU launch overhead (significant on GTX 1050 Ti).
		if (graph_exec && graph_batch == n) {
			cudaEventRecord(tune.stage_ev[0], st);
			err = cudaGraphLaunch(graph_exec, st);
			if (err != cudaSuccess) return err;
			cudaEventRecord(tune.stage_ev[1], st);
			cudaStreamSynchronize(st);
			float ms = 0.0f;
			cudaEventElapsedTime(&ms, tune.stage_ev[0], tune.stage_ev[1]);
			double elapsed = ms / 1000.0;
			tune.record(size, elapsed, n);
			return cudaSuccess;
		}

		// Bracket the entire batch with GPU events for accurate timing.
		cudaEventRecord(tune.stage_ev[0], st);

		// H2D headers (async). Phase 9: use pinned buffer for this stream.
		err = cudaMemcpyAsync(input, headers_pinned[stream_idx], n * 80, cudaMemcpyHostToDevice, st);
		if (err != cudaSuccess) return err;

		// Stage 1: init
		mh_init<<<n, 32, 0, st>>>(input, states, n);
		if ((err = cudaGetLastError()) != cudaSuccess) return err;

		// Query GPU SM count once so launch configs scale across architectures.
		int dev_idx;
		cudaGetDevice(&dev_idx);
		int num_sm = 0;
		cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev_idx);
		const unsigned sm_blocks = (unsigned)num_sm * 2u; // 2 blocks/SM for occupancy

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
		const unsigned bind_hashes = current_config.bind_hashes;
		const unsigned bind_blocks = (n + bind_hashes - 1) / bind_hashes;
		const unsigned bind_threads = current_config.bind_threads;
		for (unsigned i = 0; i < MH_BIND_BLOCK_COUNT; i += 64) {
			research_bind<<<bind_blocks, bind_threads, 0, st>>>(states, pad, n, i, i + 64);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
		}

		// Stage 4: mix, one-based inclusive steps.
		// Phase 10: Use tuned mix configuration from current_config.
		const unsigned mix_hashes = current_config.mix_hashes;
		const unsigned mix_blocks_req = (n + mix_hashes - 1) / mix_hashes;
		const unsigned mix_blocks = max(mix_blocks_req, sm_blocks);
		const unsigned mix_threads = current_config.mix_threads;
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

		cudaEventRecord(tune.stage_ev[1], st);
		cudaStreamSynchronize(st);
		float ms = 0.0f;
		cudaEventElapsedTime(&ms, tune.stage_ev[0], tune.stage_ev[1]);
		double elapsed = ms / 1000.0;
		tune.record(size, elapsed, n);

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
		cudaStream_t st = streams[stream_idx];
		int si = stream_idx;
		stream_idx = 1 - stream_idx;
		cudaError_t err = run(size, thr, st, si);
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
		// ccminer increments the last scanned nonce before the next call.
		unsigned n = last - first >= b.size ? b.size : last - first + 1;
		for (unsigned i = 0; i < n; ++i) {
			unsigned char *h = b.headers_pinned[b.stream_idx] + 80 * i;
			for (unsigned j = 0; j < 19; ++j) be32enc(h + 4 * j, w->data[j]);
			be32enc(h + 76, first + i);
		}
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
				if (temp >= (int)limit) {
					// Too hot: step down to the next smaller candidate batch.
					unsigned cur_idx = 0;
					while (cur_idx < mh_tune::MAX_CANDIDATES &&
					       mh_tune::CANDIDATES[cur_idx] != b.size)
						++cur_idx;
					if (cur_idx + 1 < mh_tune::MAX_CANDIDATES) {
						unsigned new_size = mh_tune::CANDIDATES[cur_idx + 1];
						if (new_size != b.size) {
							b.size = new_size;
							gpulog(LOG_INFO, thr, "MercaHash V2 thermal throttle: %d°C, batch=%u",
							       temp, b.size);
						}
					}
				} else if (temp <= (int)resume) {
					// Cooled down: restore to best-tuned batch size.
					unsigned best = b.tune.best_batch(b.capacity);
					if (best != b.size) {
						b.size = best;
						gpulog(LOG_INFO, thr, "MercaHash V2 thermal resume: %d°C, batch=%u",
						       temp, b.size);
					}
				}
			}
		}
		cudaStream_t st = b.streams[b.stream_idx];
		int si = b.stream_idx;
		b.stream_idx = 1 - b.stream_idx;
		err = b.run(n, thr, st, si);
		if (err == cudaSuccess) {
			// Auto-tune: after each completed scan, probe a new batch size
			// until all candidates are measured. Changing `size` does NOT
			// reallocate device buffers (they are sized for capacity).
			unsigned next = b.tune.next_probe(b.capacity);
			if (next != 0 && next != b.size) {
				b.size = next;
				gpulog(LOG_INFO, thr, "MercaHash V2 tune -> batch=%u", b.size);
			}
			// Phase 8: Capture CUDA Graph after auto-tune exploration settles
			// on a fixed batch size. Graph exec replaces 146 kernel launches
			// per batch, reducing CPU launch overhead on GTX 1050 Ti.
			if (!b.graph_exec && b.tune.explored && n == b.size) {
				cudaError_t gerr = b.capture_graph(st, b.size, si);
				if (gerr == cudaSuccess) {
					gpulog(LOG_INFO, thr, "MercaHash V2: CUDA Graph captured for batch=%u", b.size);
				} else {
					gpulog(LOG_ERR, thr, "MercaHash V2: CUDA Graph capture failed: %s",
					       cudaGetErrorString(gerr));
				}
			}
			// Persist tuning state once exploration is complete so future
			// runs skip the probing phase entirely. Only write once.
			if (b.tune.explored && !b.tune.saved) {
				char tune_path[512];
				const char* home = getenv("HOME");
				if (home && *home)
					snprintf(tune_path, sizeof(tune_path), "%s/.ccminer-mercahash-tune-%d.txt", home, thr);
				else
					snprintf(tune_path, sizeof(tune_path), "./.ccminer-mercahash-tune-%d.txt", thr);
				if (b.tune.save(tune_path))
					b.tune.saved = true;
			}
			for (unsigned i = 0; i < n; ++i) {
				uint32_t hash[8];
				memcpy(hash, b.hashes_pinned[si] + 32 * i, sizeof(hash));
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
	b.free_resources();
	return -1;
}
