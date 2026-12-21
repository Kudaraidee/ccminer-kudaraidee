#include "../core/dual_thermal.hpp"

#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using dualtune::Thermal;

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Default state is the coolest band.
    {
        Thermal t;
        assert(t.cap == 32768u);
        assert(t.delay_ms == 0u);
    }

    // Immediate escalation straight to the hottest band from the coolest start.
    {
        Thermal t;
        t.update(90.0, 90.0); // headroom 0
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }

    // Escalation bands by headroom (upper bounds inclusive).
    {
        Thermal t;
        t.update(89.0, 90.0); // headroom 1 -> band <= 1
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }
    {
        Thermal t;
        t.update(87.0, 90.0); // headroom 3 -> band <= 3
        assert(t.cap == 4096u);
        assert(t.delay_ms == 90u);
    }
    {
        Thermal t;
        t.update(85.0, 90.0); // headroom 5 -> band <= 5
        assert(t.cap == 8192u);
        assert(t.delay_ms == 45u);
    }
    {
        Thermal t;
        t.update(82.0, 90.0); // headroom 8 -> band <= 8
        assert(t.cap == 16384u);
        assert(t.delay_ms == 20u);
    }
    {
        Thermal t;
        t.update(80.0, 90.0); // headroom 10 -> coolest
        assert(t.cap == 32768u);
        assert(t.delay_ms == 0u);
    }

    // Invalid sensor readings are conservative (hottest band).
    {
        Thermal t;
        t.update(-1.0, 90.0); // temp <= 0
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }
    {
        Thermal t;
        t.update(0.0, 90.0); // temp == 0
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }
    {
        Thermal t;
        t.update(nan, 90.0); // nonfinite temp
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }
    {
        Thermal t;
        t.update(inf, 90.0); // nonfinite temp
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }

    // Recovery is limited to one band per update (headroom 10 throughout).
    {
        Thermal t;
        t.update(90.0, 90.0); // band 0 (hottest)
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);

        t.update(80.0, 90.0); // 10 >= 1 + 2 -> one band cooler
        assert(t.cap == 4096u);
        assert(t.delay_ms == 90u);

        t.update(80.0, 90.0); // 10 >= 3 + 2 -> one band cooler
        assert(t.cap == 8192u);
        assert(t.delay_ms == 45u);

        t.update(80.0, 90.0); // 10 >= 5 + 2 -> one band cooler
        assert(t.cap == 16384u);
        assert(t.delay_ms == 20u);

        t.update(80.0, 90.0); // 10 >= 8 + 2 -> coolest
        assert(t.cap == 32768u);
        assert(t.delay_ms == 0u);
    }

    // Not enough extra headroom: stay in the current band.
    {
        Thermal t;
        t.update(90.0, 90.0); // band 0
        t.update(88.0, 90.0); // headroom 2: needs >= 3 to leave band 0
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }
    {
        Thermal t;
        t.update(87.0, 90.0); // band 1
        t.update(85.5, 90.0); // headroom 4.5: needs >= 5 to leave band 1
        assert(t.cap == 4096u);
        assert(t.delay_ms == 90u);
    }

    // Headroom below zero (temp above limit) never underflows: hottest band.
    {
        Thermal t;
        t.update(100.0, 90.0); // headroom -10
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }

    // Recovery after an invalid reading still proceeds one band per update.
    {
        Thermal t;
        t.update(nan, 90.0); // hottest
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
        t.update(80.0, 90.0); // only one band cooler
        assert(t.cap == 4096u);
        assert(t.delay_ms == 90u);
    }

    return 0;
}
