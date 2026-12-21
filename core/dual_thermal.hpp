#pragma once

#include <cmath>

namespace dualtune {

// Thermal limiter with stateful hysteresis.
// Bands (headroom = limit - temp):
//   headroom <= 1  -> cap 2048                 (hottest)
//   headroom <= 3  -> cap 4096
//   headroom <= 5  -> cap 8192
//   headroom <= 8  -> cap 16384
//   cooler         -> cap 32768                (coolest)
//
// Escalation is immediate (may jump several bands toward the hottest in one
// update). Recovery is limited to one band per update and requires at least
// 2 C of extra headroom beyond the current band's upper bound. The tuner
// starts at the coolest band. Invalid sensor readings (temp <= 0 or
// nonfinite) go straight to the conservative hottest band. No unsigned
// arithmetic is performed on headroom, so there is no unsigned underflow.
struct Thermal {
    unsigned cap = 32768u;
    unsigned delay_ms = 0u;

    void update(double temp, double limit) {
        // Invalid sensor: conservative hottest band.
        if (!(temp > 0.0) || !std::isfinite(temp) || !std::isfinite(limit)) {
            band_ = 0;
            applyBand();
            smooth = delay_ms = 160;
            return;
        }

        const double headroom = limit - temp;

        // Target band for the current headroom.
        int target = 4;
        if (headroom <= 1.0) target = 0;
        else if (headroom <= 3.0) target = 1;
        else if (headroom <= 5.0) target = 2;
        else if (headroom <= 8.0) target = 3;

        if (target < band_) {
            // Escalate immediately: may jump multiple bands toward hottest.
            band_ = target;
        } else if (target > band_) {
            // Recover at most one band per update, only with >= 2 C of extra
            // headroom beyond the current band's upper bound.
            if (headroom >= upperBound(band_) + 2.0) {
                band_ += 1;
            }
        }

        applyBand();

        // Smoothed delay: scales cubically from 160 ms (hottest) to 0 ms
        // (coolest), with fast attack and slow decay.
        double x = (9.0 - headroom) / 9.0;
        if (x < 0.0) x = 0.0;
        if (x > 1.0) x = 1.0;
        double target_ms = 160.0 * x * x * x;
        smooth += (target_ms - smooth) * (target_ms > smooth ? 0.5 : 0.2);
        if (headroom <= 1.0 && smooth < 110.0) smooth = 110.0;
        if (headroom <= 0.0) smooth = 160.0;
        delay_ms = (unsigned)(smooth + 0.5);
    }

private:
    int band_ = 4; // start at the coolest band
    double smooth = 0.0;

    static double upperBound(int band) {
        switch (band) {
            case 0: return 1.0;
            case 1: return 3.0;
            case 2: return 5.0;
            case 3: return 8.0;
            default: return 0.0; // coolest band: no recovery needed from here
        }
    }

    void applyBand() {
        switch (band_) {
            case 0: cap = 2048u; break;
            case 1: cap = 4096u; break;
            case 2: cap = 8192u; break;
            case 3: cap = 16384u; break;
            default: cap = 32768u; break;
        }
    }
};

} // namespace dualtune
