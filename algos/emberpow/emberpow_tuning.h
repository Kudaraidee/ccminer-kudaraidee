// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>

namespace emberpow {

// Interleave real mining batches so clock changes affect all candidates.
// Use medians to ignore one-off scheduling stalls and cold module loads.
struct launch_tuning {
    enum { baseline, ampere256, ampere512, modes, samples = 15 };
    uint64_t period = UINT64_MAX;
    uint32_t batch = 0;
    unsigned launches = 0;
    int winner = baseline;
    bool disabled = false;
    double rates[modes][samples] = {};

    bool complete() const { return launches >= modes * (samples + 1); }
    int mode() const { return complete() ? winner : int(launches % modes); }
    double median(int i) const { return rates[i][samples / 2]; }

    // Returns true once, on the launch which completes tuning.
    bool record(double mh_s)
    {
        if (complete() || !(mh_s > 0)) return false;
        if (launches >= modes) rates[mode()][launches / modes - 1] = mh_s;
        ++launches;
        if (!complete()) return false;
        for (auto& row : rates)
            std::sort(row, row + samples);
        const int best = median(ampere512) > median(ampere256) ? ampere512 : ampere256;
        if (median(best) > median(baseline) * 1.005) winner = best;
        return true;
    }
};

} // namespace emberpow
