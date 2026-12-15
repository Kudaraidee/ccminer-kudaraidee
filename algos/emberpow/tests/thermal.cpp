// SPDX-License-Identifier: GPL-3.0-or-later
// CPU-only regression test. Compile with a C++14 compiler and assertions enabled.
#include "../emberpow_thermal.h"
#include <cassert>

int main()
{
    using namespace std::chrono;
    using emberpow::clock;
    const clock::time_point start{};
    emberpow::thermal_control c;
    auto sample = [&](int ms, float temp) {
        return c.update(temp, 80, 70, start + milliseconds(ms));
    };

    for (int s = 0; s <= 8; ++s)
        assert(sample(s * 1000, 60) == 20 + 10 * s);
    assert(sample(8100, 75) == 80);
    assert(sample(8200, 78) == 35);
    assert(sample(8300, 79) == 20);

    // The 1050 Ti reported alternating 78/79 C on successive launches.
    for (int i = 1; i <= 6000; ++i)
        assert(sample(8300 + i * 10, 78 + i % 2) == 20);
    assert(sample(68400, 77) == 20);
    assert(sample(71300, 77) == 20);
    assert(sample(71400, 77) == 20);
    assert(sample(72400, 77) == 25);
    assert(sample(72401, 79) == 20);
    assert(sample(72402, 80) == 0);
    assert(sample(73000, 0) == 0);
    assert(sample(74000, 71) == 0);
    assert(sample(75000, 70) == 20);
    assert(sample(76000, 81) == 0);
    assert(sample(77000, 70) == 10);
    assert(sample(78000, 70) == 12);
    assert(sample(99000, 70) == 14); // no burst after a long gap

    emberpow::intensity_log log;
    int printed = 0;
    for (int i = 0; i < 6000; ++i)
        if (log.due(i % 2 ? 45824 : 26112, start + milliseconds(10 * i)))
            ++printed;
    assert(printed == 12);
    assert(!log.due(log.last_batch, start + seconds(65)));
    assert(log.due(524288, start + seconds(65)));
}
