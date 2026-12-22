// Auto-tune infrastructure for MercaHash V2 CUDA kernels.
// Tracks per-GPU measured H/s across candidate batch sizes and selects the
// best one at runtime. All tuning data is volatile (re-learned each process).

#ifndef MERCAHASH_TUNE_H
#define MERCAHASH_TUNE_H

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <fstream>
#include <algorithm>

namespace mh_tune {

// Maximum number of batch sizes to probe during the exploration phase.
constexpr unsigned MAX_CANDIDATES = 8;

// Candidate batch sizes (must be multiples of MIX_HASHES=8, <= 120).
// Ordered from small to large; the tuner walks upward while H/s improves.
static const unsigned CANDIDATES[MAX_CANDIDATES] = {
    8, 16, 24, 32, 48, 64, 96, 120
};

// Phase 10: Kernel configuration parameters for adaptive tuning.
// Each kernel stage can have different optimal configurations per GPU architecture.
struct KernelConfig {
    unsigned fill_threads;      // threads per block for research_fill
    unsigned bind_threads;      // threads per block for research_bind
    unsigned bind_hashes;       // hashes per block for research_bind
    unsigned mix_threads;       // threads per block for research_mix
    unsigned mix_hashes;        // hashes per block for research_mix
};

// Maximum number of configuration candidates to explore.
constexpr unsigned MAX_CONFIG_CANDIDATES = 4;

// Default configuration (current production values).
static const KernelConfig DEFAULT_CONFIG = {
    32,   // fill_threads
    256,  // bind_threads
    8,    // bind_hashes
    16,   // mix_threads
    16    // mix_hashes
};

// Pipeline stages timed separately for auto-tune diagnostics.
enum Stage : unsigned {
    STAGE_INIT = 0,
    STAGE_FILL = 1,
    STAGE_BIND = 2,
    STAGE_MIX = 3,
    STAGE_FINAL = 4,
    STAGE_H2D = 5,
    STAGE_D2H = 6,
    NUM_STAGES = 7
};

struct GpuTuneState {
    // Measured hashes-per-second for each candidate index (0 = unmeasured).
    double hps[MAX_CANDIDATES] = {0.0};
    // Number of successful measurements per candidate.
    unsigned samples[MAX_CANDIDATES] = {0};
    // Index of the best-measured candidate so far.
    unsigned best_idx = 0;
    // Current candidate index being probed during exploration.
    unsigned probe_idx = 0;
    // True once every candidate has been measured at least once.
    bool explored = false;
    // True once state has been persisted to disk (avoid repeated writes).
    bool saved = false;
    // CUDA events for timing kernel stages. One event per stage boundary so we
    // can record all boundaries async, synchronize once, then compute deltas.
    cudaEvent_t stage_ev[NUM_STAGES + 1] = {};
    // Per-stage elapsed milliseconds (last measurement).
    double stage_ms[NUM_STAGES] = {0.0};

    // Phase 10: GPU architecture identification.
    int arch_major = 0;
    int arch_minor = 0;
    int sm_count = 0;
    bool arch_identified = false;

    // Phase 10: Kernel configuration tuning.
    KernelConfig config_candidates[MAX_CONFIG_CANDIDATES];
    unsigned num_config_candidates = 0;
    unsigned config_probe_idx = 0;
    bool config_explored = false;
    double config_hps[MAX_CONFIG_CANDIDATES] = {0.0};
    unsigned config_samples[MAX_CONFIG_CANDIDATES] = {0};
    unsigned best_config_idx = 0;

    GpuTuneState() {
        for (unsigned i = 0; i <= NUM_STAGES; ++i)
            cudaEventCreate(&stage_ev[i], cudaEventBlockingSync);
    }
    ~GpuTuneState() {
        // Do not destroy CUDA events here: a static destructor may run after
        // the CUDA driver has been torn down, causing a crash at process exit.
        // Events are process-lifetime and reclaimed by the OS.
    }

    // Record a measurement for a given batch size and update best_idx.
    // batch_size must be one of CANDIDATES[].
    void record(unsigned batch_size, double elapsed_sec, unsigned hashes)
    {
        if (elapsed_sec <= 0.0) return;
        // Find the candidate index for this batch size.
        unsigned idx = 0;
        while (idx < MAX_CANDIDATES && CANDIDATES[idx] != batch_size) ++idx;
        if (idx >= MAX_CANDIDATES) return;
        double measured = (double)hashes / elapsed_sec;
        hps[idx] = measured;
        samples[idx]++;
        if (measured > hps[best_idx] || samples[best_idx] == 0)
            best_idx = idx;
    }

    // Record elapsed milliseconds for a single stage boundary.
    void stage_mark(Stage s, cudaStream_t stream)
    {
        cudaEventRecord(stage_ev[s], stream);
    }

    // After all marks are recorded and the stream is synchronized, compute
    // per-stage deltas (milliseconds).
    void stage_compute()
    {
        for (unsigned i = 0; i < NUM_STAGES; ++i) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, stage_ev[i], stage_ev[i + 1]);
            stage_ms[i] = (double)ms;
        }
    }

    // Print per-stage breakdown to stderr (debug only).
    void stage_dump(int thr) const
    {
        fprintf(stderr,
            "MercaHash V2[thr=%d] stage ms: init=%.1f fill=%.1f bind=%.1f mix=%.1f final=%.1f h2d=%.1f d2h=%.1f\n",
            thr, stage_ms[STAGE_INIT], stage_ms[STAGE_FILL], stage_ms[STAGE_BIND],
            stage_ms[STAGE_MIX], stage_ms[STAGE_FINAL], stage_ms[STAGE_H2D],
            stage_ms[STAGE_D2H]);
    }

    // Select the next candidate batch size to probe.
    // Returns 0 when exploration is complete (use best_idx thereafter).
    unsigned next_probe(unsigned max_batch)
    {
        if (!explored) {
            // Walk candidates in order, skipping those > max_batch.
            while (probe_idx < MAX_CANDIDATES &&
                   (CANDIDATES[probe_idx] > max_batch || samples[probe_idx] > 0))
                ++probe_idx;
            if (probe_idx < MAX_CANDIDATES)
                return CANDIDATES[probe_idx++];
            explored = true;
        }
        return 0;
    }

    // Best batch size to use for production mining.
    unsigned best_batch(unsigned max_batch) const
    {
        unsigned b = CANDIDATES[best_idx];
        if (b > max_batch) b = max_batch;
        // Round down to multiple of 8 (MIX_HASHES).
        b -= b % 8;
        if (b < 8) b = 8;
        return b;
    }

    // Phase 10: Identify GPU architecture and store it.
    void identify_arch()
    {
        if (arch_identified) return;
        cudaDeviceProp props;
        if (cudaGetDeviceProperties(&props, 0) == cudaSuccess) {
            arch_major = props.major;
            arch_minor = props.minor;
            sm_count = props.multiProcessorCount;
            arch_identified = true;
        }
    }

    // Phase 10: Add a configuration candidate for exploration.
    void add_config_candidate(const KernelConfig& cfg)
    {
        if (num_config_candidates < MAX_CONFIG_CANDIDATES) {
            config_candidates[num_config_candidates++] = cfg;
        }
    }

    // Phase 10: Get next configuration to probe. Returns false when done.
    bool next_config_probe(KernelConfig& cfg)
    {
        if (config_explored) return false;
        if (config_probe_idx >= num_config_candidates) {
            config_explored = true;
            return false;
        }
        cfg = config_candidates[config_probe_idx++];
        return true;
    }

    // Phase 10: Record a measurement for a configuration candidate.
    void record_config(unsigned cfg_idx, double elapsed_sec, unsigned hashes)
    {
        if (elapsed_sec <= 0.0 || cfg_idx >= MAX_CONFIG_CANDIDATES) return;
        double measured = (double)hashes / elapsed_sec;
        config_hps[cfg_idx] = measured;
        config_samples[cfg_idx]++;
        if (measured > config_hps[best_config_idx] || config_samples[best_config_idx] == 0)
            best_config_idx = cfg_idx;
    }

    // Phase 10: Get best configuration.
    const KernelConfig& best_config() const
    {
        return config_candidates[best_config_idx];
    }

    // Load persisted tuning state from a text file. Returns true on success.
    // File format:
    //   # MercaHash V2 auto-tune persistent state
    //   best_idx <n>
    //   samples <n0> <n1> ... <n7>
    //   hps <v0> <v1> ... <v7>
    //   explored <0|1>
    bool load(const char* path)
    {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            // Find the value part (after the first whitespace).
            const char* p = line.c_str();
            while (*p && *p != ' ' && *p != '\t') ++p;  // skip tag
            while (*p == ' ' || *p == '\t') ++p;          // skip whitespace
            if (*p == '\0') continue;
            // Determine tag from beginning of line.
            char tag[32] = {0};
            sscanf(line.c_str(), "%31s", tag);
            if (strcmp(tag, "best_idx") == 0) {
                unsigned v;
                if (sscanf(p, "%u", &v) == 1 && v < MAX_CANDIDATES)
                    best_idx = v;
            } else if (strcmp(tag, "samples") == 0) {
                for (unsigned i = 0; i < MAX_CANDIDATES; ++i) {
                    unsigned v;
                    if (sscanf(p, "%u", &v) == 1) samples[i] = v;
                    while (*p && *p != ' ' && *p != '\t') ++p;
                    while (*p == ' ' || *p == '\t') ++p;
                }
            } else if (strcmp(tag, "hps") == 0) {
                for (unsigned i = 0; i < MAX_CANDIDATES; ++i) {
                    double v;
                    if (sscanf(p, "%lf", &v) == 1) hps[i] = v;
                    while (*p && *p != ' ' && *p != '\t') ++p;
                    while (*p == ' ' || *p == '\t') ++p;
                }
            } else if (strcmp(tag, "explored") == 0) {
                int v;
                if (sscanf(p, "%d", &v) == 1) explored = (v != 0);
            } else if (strcmp(tag, "arch") == 0) {
                // Phase 10: Load architecture info.
                int major, minor, sm;
                if (sscanf(p, "%d %d %d", &major, &minor, &sm) == 3) {
                    arch_major = major;
                    arch_minor = minor;
                    sm_count = sm;
                    arch_identified = true;
                }
            } else if (strcmp(tag, "best_config_idx") == 0) {
                unsigned v;
                if (sscanf(p, "%u", &v) == 1 && v < MAX_CONFIG_CANDIDATES)
                    best_config_idx = v;
            } else if (strcmp(tag, "config_explored") == 0) {
                int v;
                if (sscanf(p, "%d", &v) == 1) config_explored = (v != 0);
            } else if (strcmp(tag, "config") == 0) {
                // Phase 10: Load configuration candidate.
                unsigned idx, ft, bt, bh, mt, mh, cs;
                double ch;
                if (sscanf(p, "%u %u %u %u %u %u %lf %u",
                    &idx, &ft, &bt, &bh, &mt, &mh, &ch, &cs) == 8) {
                    if (idx < MAX_CONFIG_CANDIDATES) {
                        config_candidates[idx] = {ft, bt, bh, mt, mh};
                        config_hps[idx] = ch;
                        config_samples[idx] = cs;
                        if (idx + 1 > num_config_candidates)
                            num_config_candidates = idx + 1;
                    }
                }
            }
        }
        // Recompute probe_idx based on loaded samples.
        probe_idx = 0;
        while (probe_idx < MAX_CANDIDATES && samples[probe_idx] > 0) ++probe_idx;
        if (probe_idx >= MAX_CANDIDATES) explored = true;

        // Phase 10: Recompute config_probe_idx.
        config_probe_idx = 0;
        while (config_probe_idx < num_config_candidates && config_samples[config_probe_idx] > 0)
            ++config_probe_idx;
        if (config_probe_idx >= num_config_candidates) config_explored = true;

        return true;
    }

    // Save current tuning state to a text file. Returns true on success.
    bool save(const char* path) const
    {
        FILE* f = fopen(path, "w");
        if (!f) return false;
        fprintf(f, "# MercaHash V2 auto-tune persistent state\n");
        fprintf(f, "best_idx %u\n", best_idx);
        fprintf(f, "samples");
        for (unsigned i = 0; i < MAX_CANDIDATES; ++i)
            fprintf(f, " %u", samples[i]);
        fprintf(f, "\n");
        fprintf(f, "hps");
        for (unsigned i = 0; i < MAX_CANDIDATES; ++i)
            fprintf(f, " %.3f", hps[i]);
        fprintf(f, "\n");
        fprintf(f, "explored %d\n", explored ? 1 : 0);

        // Phase 10: Save architecture and configuration tuning data.
        if (arch_identified) {
            fprintf(f, "arch %d %d %d\n", arch_major, arch_minor, sm_count);
            fprintf(f, "best_config_idx %u\n", best_config_idx);
            fprintf(f, "config_explored %d\n", config_explored ? 1 : 0);
            for (unsigned i = 0; i < num_config_candidates; ++i) {
                fprintf(f, "config %u %u %u %u %u %u %.3f %u\n",
                    i,
                    config_candidates[i].fill_threads,
                    config_candidates[i].bind_threads,
                    config_candidates[i].bind_hashes,
                    config_candidates[i].mix_threads,
                    config_candidates[i].mix_hashes,
                    config_hps[i],
                    config_samples[i]);
            }
        }

        fclose(f);
        return true;
    }
};

} // namespace mh_tune

#endif // MERCAHASH_TUNE_H
