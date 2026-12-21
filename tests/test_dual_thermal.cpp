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
        t.update(89.0, 90.0); // headroom 1 -> hottest band
        assert(t.cap == 2048u);
        assert(t.delay_ms == 110u);
    }
    {
        Thermal t;
        t.update(87.0, 90.0); // headroom 3
        assert(t.cap == 4096u);
    }
    {
        Thermal t;
        t.update(85.0, 90.0); // headroom 5
        assert(t.cap == 8192u);
    }
    {
        Thermal t;
        t.update(82.0, 90.0); // headroom 8
        assert(t.cap == 16384u);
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

        t.update(80.0, 90.0); // one band cooler
        assert(t.cap == 4096u);

        t.update(80.0, 90.0); // one band cooler
        assert(t.cap == 8192u);

        t.update(80.0, 90.0); // one band cooler
        assert(t.cap == 16384u);

        t.update(80.0, 90.0); // coolest
        assert(t.cap == 32768u);
        assert(t.delay_ms == 66u);
    }

    // Not enough extra headroom: stay in the current band.
    {
        Thermal t;
        t.update(90.0, 90.0); // band 0
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
        t.update(88.0, 90.0); // headroom 2: stays in band 0
        assert(t.cap == 2048u);
    }
    {
        Thermal t;
        t.update(87.0, 90.0); // band 1
        assert(t.cap == 4096u);
        t.update(85.5, 90.0); // headroom 4.5: needs >= 5 to leave band 1
        assert(t.cap == 4096u);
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
    }

    // Continuous controller: delay varies continuously with headroom,
    // limit 78 C.
    {
        Thermal t;
        // Headroom 3 C: delay rounds to 24 ms on the first update.
        t.update(75.0, 78.0);
        assert(t.delay_ms == 24u);

        // Same temperature again: 36 ms.
        t.update(75.0, 78.0);
        assert(t.delay_ms == 36u);

        // Repeated updates converge to 47 ms.
        for (int i = 0; i < 1000 && t.delay_ms != 47u; ++i) {
            t.update(75.0, 78.0);
        }
        assert(t.delay_ms == 47u);
    }

    {
        Thermal t;
        // Headroom 1 C: delay is at least 110 ms.
        t.update(77.0, 78.0);
        assert(t.delay_ms >= 110u);
    }

    {
        Thermal t;
        // Headroom 0 C: immediate escalation to the hottest band.
        t.update(78.0, 78.0);
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }

    {
        Thermal t;
        t.update(78.0, 78.0); // hottest: 160 ms
        assert(t.delay_ms == 160u);
        // Cooling to 60 C brings the delay to 128 ms.
        t.update(60.0, 78.0);
        assert(t.delay_ms == 128u);
        // Repeated cool updates gradually recover to zero.
        for (int i = 0; i < 1000 && t.delay_ms != 0u; ++i) {
            t.update(60.0, 78.0);
        }
        assert(t.delay_ms == 0u);
        assert(t.cap == 32768u);
    }

    // Invalid reading goes to the hottest band immediately.
    {
        Thermal t;
        t.update(nan, 78.0);
        assert(t.cap == 2048u);
        assert(t.delay_ms == 160u);
    }

    return 0;
}
