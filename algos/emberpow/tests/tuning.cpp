// SPDX-License-Identifier: GPL-3.0-or-later
// CPU-only checks for the SM86 launch selector (C++14, assertions enabled).
#include "../emberpow_tuning.h"
#include <cassert>

using emberpow::launch_tuning;

static void exercise(double fast256, double fast512, int expected)
{
    launch_tuning tuner;
    const double rates[] = {20.0, fast256, fast512};
    assert(!tuner.record(0.0));
    for (int round = 0; round <= launch_tuning::samples; ++round) {
        for (int mode = 0; mode < launch_tuning::modes; ++mode) {
            assert(tuner.mode() == mode);
            // Ignore the warmup and one outlier per candidate.
            const double sample = round == 0 ? 1.0 : round == 4 ? 100.0 : rates[mode];
            const bool last = round == launch_tuning::samples && mode == launch_tuning::ampere512;
            assert(tuner.record(sample) == last);
        }
    }
    assert(tuner.complete() && tuner.mode() == expected);
    assert(!tuner.record(999.0) && tuner.mode() == expected);
    for (int i = 0; i < launch_tuning::modes; ++i) assert(tuner.median(i) == rates[i]);
}

int main()
{
    exercise(19.0, 19.5, launch_tuning::baseline);
    exercise(20.09, 20.04, launch_tuning::baseline);
    exercise(20.3, 20.2, launch_tuning::ampere256);
    exercise(20.1, 20.4, launch_tuning::ampere512);
}
