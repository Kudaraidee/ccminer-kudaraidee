#ifndef MERCAHASH_TUNE_H
#define MERCAHASH_TUNE_H

#include <cstdio>

namespace mh_tune {

constexpr unsigned CANDIDATES[] = {8, 16, 24, 32, 48, 64, 96, 120};
constexpr unsigned BATCH_COUNT = sizeof(CANDIDATES) / sizeof(CANDIDATES[0]);

// Bind uses one full warp per hash. Mix has fixed geometry in the kernel.
struct KernelConfig {
    unsigned fill_threads;
    unsigned bind_threads;
};
constexpr KernelConfig CONFIGS[] = {{32, 256}, {64, 256}, {32, 128}, {64, 128}};
constexpr unsigned CONFIG_COUNT = sizeof(CONFIGS) / sizeof(CONFIGS[0]);

struct GpuTuneState {
    unsigned batch_idx = 0, config_idx = 0;
    unsigned best_idx = 0, best_config_idx = 0;
    unsigned samples = 0;
    double total_ms = 0, best_rate = 0;
    bool batch_done = false, ready = false;

    unsigned batch() const { return CANDIDATES[batch_idx]; }
    KernelConfig config() const { return CONFIGS[config_idx]; }

    // Compare batches using default kernels, then compare kernel configurations
    // at the winning batch size. Self-tests and partial scans are not samples.
    void record(unsigned n, double ms, unsigned capacity)
    {
        if (ready || n != batch() || !(ms > 0)) return;
        total_ms += ms;
        if (++samples < 3) return;
        const double rate = samples * n / total_ms;
        samples = 0;
        total_ms = 0;
        if (rate > best_rate) {
            best_rate = rate;
            best_idx = batch_idx;
            best_config_idx = config_idx;
        }
        if (!batch_done) {
            if (batch_idx + 1 < BATCH_COUNT && CANDIDATES[batch_idx + 1] <= capacity) {
                ++batch_idx;
                return;
            }
            batch_idx = best_idx;
            best_rate = 0;
            batch_done = true;
        } else if (++config_idx == CONFIG_COUNT) {
            config_idx = best_config_idx;
            ready = true;
        }
    }

    // Cache only completed searches. Never load arbitrary launch dimensions.
    bool load(const char *path, int major, int minor, int sm, unsigned capacity)
    {
        FILE *f = fopen(path, "r");
        if (!f) return false;
        int a, b, s;
        unsigned cap, bi, ci;
        const int fields = fscanf(f, "mh-tune-v2 %d %d %d %u %u %u", &a, &b, &s, &cap, &bi, &ci);
        fclose(f);
        if (fields != 6 || a != major || b != minor || s != sm || cap != capacity ||
            bi >= BATCH_COUNT || CANDIDATES[bi] > capacity || ci >= CONFIG_COUNT)
            return false;
        batch_idx = best_idx = bi;
        config_idx = best_config_idx = ci;
        batch_done = ready = true;
        return true;
    }

    bool save(const char *path, int major, int minor, int sm, unsigned capacity) const
    {
        if (!ready) return false;
        FILE *f = fopen(path, "w");
        if (!f) return false;
        const int written = fprintf(f, "mh-tune-v2 %d %d %d %u %u %u\n",
                                    major, minor, sm, capacity, batch_idx, config_idx);
        return fclose(f) == 0 && written > 0;
    }
};

} // namespace mh_tune
#endif
