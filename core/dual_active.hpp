#pragma once
#include <cstdint>

namespace dualtune {

// Active (wall-clock) window for fused auto tuning. add() accumulates primary
// and secondary hashes together with the elapsed seconds of each completed
// batch. Once five active seconds have completed it reports the average rates
// over the window, resets, and returns true: short cool/resume cycles keep
// their samples instead of being discarded by a fixed five-second wall window.
class ActiveWindow {
public:
    static constexpr double kWindowSeconds = 5.0;

    ActiveWindow() : primary_(0), secondary_(0), active_(0.0) {}

    bool add(uint32_t primary, uint32_t secondary, double elapsed, unsigned workers,
             double& primary_khs, double& secondary_mhs)
    {
        if (elapsed <= 0.0 || workers == 0 || primary == 0 || secondary == 0) return false;
        primary_ += primary;
        secondary_ += secondary;
        active_ += elapsed;
        if (active_ < kWindowSeconds) return false;
        primary_khs = (double)primary_ / active_ / 1000.0 / (double)workers;
        secondary_mhs = (double)secondary_ / active_ / 1e6 / (double)workers;
        primary_ = 0;
        secondary_ = 0;
        active_ = 0.0;
        return true;
    }

private:
    uint64_t primary_;
    uint64_t secondary_;
    double active_;
};

} // namespace dualtune
