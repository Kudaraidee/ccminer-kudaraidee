// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <chrono>
#include <cstdint>

namespace emberpow {
using clock = std::chrono::steady_clock;

// One controller per mining thread. A zero duty pauses new GPU work.
struct thermal_control {
    bool cooling = false;
    bool missing = false;
    bool started = false;
    bool rapid_trip = false;
    clock::time_point ramp_start{};
    clock::time_point next_log{};
    clock::time_point last_update{};
    clock::time_point cooler_since{};
    bool cooler = false;
    int ceiling = 100;
    double duty = 0;

    static int thermal_limit(double margin)
    {
        return margin > 5 ? 100 : margin > 4 ? 80 : margin > 3 ? 65 :
               margin > 2 ? 50 : margin > 1 ? 35 : 20;
    }

    int update(float temp, double limit, double resume, clock::time_point now)
    {
        missing = !(temp > 0);
        if (limit <= 0) return 100;
        if (missing) {
            started = false;
            return 0;
        }
        if (temp >= limit && !cooling) {
            // A card that overheats immediately after resuming can spend most
            // of its time parked. Back off on the next ramp, without raising
            // the configured temperature limit or resume threshold.
            rapid_trip = started && now - ramp_start < std::chrono::seconds(5);
            cooling = true;
        }
        if (cooling && temp <= resume) cooling = false;
        if (cooling) {
            started = false;
            return 0;
        }
        // Apply every hotter band immediately. Release it only after three
        // seconds in a cooler band with an extra degree of headroom.
        const double margin = limit - temp;
        const int target = thermal_limit(margin);
        if (!started) {
            started = true;
            ramp_start = last_update = now;
            ceiling = target;
            duty = rapid_trip ? 10 : 20;
            cooler = false;
        }
        if (target <= ceiling) {
            ceiling = target;
            cooler = false;
        } else if (thermal_limit(margin - 1) <= ceiling) {
            cooler = false;
        } else if (!cooler) {
            cooler = true;
            cooler_since = now;
        } else if (now - cooler_since >= std::chrono::seconds(3)) {
            ceiling = thermal_limit(margin - 1);
            cooler = false;
        }

        // Rate is per second, independent of launch size or polling frequency.
        // A long JIT or a gap between jobs must not bank a large duty increase.
        const double elapsed = std::chrono::duration<double>(now - last_update).count();
        last_update = now;
        const double rate = rapid_trip ? 2.0 : (ceiling < 100 ? 5.0 : 10.0);
        duty += rate * (elapsed < 1.0 ? elapsed : 1.0);
        if (duty > ceiling) duty = ceiling;
        return static_cast<int>(duty);
    }
};

// Track the last value actually printed so a change during the quiet window
// is reported at the next opportunity if it persists.
struct intensity_log {
    uint32_t last_batch = 0;
    clock::time_point next{};

    bool due(uint32_t batch, clock::time_point now)
    {
        if (last_batch == batch || now < next) return false;
        last_batch = batch;
        next = now + std::chrono::seconds(5);
        return true;
    }
};

// Only positive duty reaches the launch paths. Keep full CUDA blocks together.
inline uint32_t batch_size(uint32_t base, int duty, uint32_t block)
{
    if (duty <= 0) return 0;
    if (duty >= 100 || base < block) return base;
    const uint32_t scaled = uint32_t(uint64_t(base) * duty / 100);
    return scaled < block ? block : scaled - scaled % block;
}

// A smaller launch alone would still saturate the GPU. Space launches using
// measured execution time, excluding compilation, share submission and pauses.
inline clock::time_point next_launch(clock::time_point begin, clock::time_point end, int duty)
{
    return duty > 0 && duty < 100 ? end + (end - begin) * (100 - duty) / duty : end;
}
}
