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
        // Avoid an immediate full-power burst at startup or after cooling.
        if (!started) {
            started = true;
            ramp_start = now;
        }
        const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now - ramp_start).count();
        const int ramp = rapid_trip && seconds < 45 ? 10 + 10 * int(seconds / 5) :
                         seconds >= 8 ? 100 : 20 + 20 * int(seconds / 2);
        const double margin = limit - temp;
        const int target = margin > 5 ? 100 : margin > 4 ? 80 : margin > 3 ? 65 :
                           margin > 2 ? 50 : margin > 1 ? 35 : 20;
        return target < ramp ? target : ramp;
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
