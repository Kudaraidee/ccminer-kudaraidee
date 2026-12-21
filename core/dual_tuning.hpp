#pragma once
namespace dualtune {
inline int clampInt(int value, int low, int high) {
    return value < low ? low : (value > high ? high : value);
}

const double kTargetDurationMs = 5.0;
const int kLaunchBatchMultiple = 256;
const int kMinLaunchBatch = 256;

inline int roundLaunchBatch(int value) {
    int quotient = value / kLaunchBatchMultiple;
    int remainder = value % kLaunchBatchMultiple;
    if (remainder >= kLaunchBatchMultiple / 2) {
        ++quotient;
    }
    return quotient * kLaunchBatchMultiple;
}

inline int adaptLaunchBatch(int currentBatch, double measuredDurationMs, int userCap) {
    int cap = (userCap / kLaunchBatchMultiple) * kLaunchBatchMultiple;
    if (cap < kMinLaunchBatch) cap = kMinLaunchBatch;
    int base = clampInt(currentBatch, kMinLaunchBatch, cap);
    if (!(measuredDurationMs > 0.0)) return cap;

    double scaled = static_cast<double>(base) * (kTargetDurationMs / measuredDurationMs);
    if (scaled <= static_cast<double>(kMinLaunchBatch)) return kMinLaunchBatch;
    if (scaled >= static_cast<double>(cap)) return cap;
    return clampInt(roundLaunchBatch(static_cast<int>(scaled + 0.5)), kMinLaunchBatch, cap);
}


const double kSecondaryTargetLowMH = 8.0;
const double kSecondaryTargetHighMH = 10.0;
const int kDutyMin = 5;
const int kDutyMax = 100;
const int kDutyStep = 5;
const double kDutyIntervalSeconds = 5.0;

inline int nextDuty(int duty, double primaryKH, double secondaryMH, double floorKH) {
    int current = clampInt(duty, kDutyMin, kDutyMax);
    if (primaryKH < floorKH) return clampInt(current - kDutyStep, kDutyMin, kDutyMax);
    if (secondaryMH > kSecondaryTargetHighMH) return clampInt(current - kDutyStep, kDutyMin, kDutyMax);
    if (secondaryMH < kSecondaryTargetLowMH) return clampInt(current + kDutyStep, kDutyMin, kDutyMax);
    return current;
}


// Estimate how much of the current secondary batch fits in the remaining
// primary budget. Limit each correction to avoid reacting to one noisy window.
inline unsigned batchLimit(unsigned limit, unsigned cap, double primary,
                           double secondary, double floor, double baseline) {
    double scale = 1;
    if (primary < floor) {
        scale = (baseline - floor) / (baseline - primary);
        if (scale < .6) scale = .6;
    } else if (secondary > 10) {
        scale = 9 / secondary;
    } else if (secondary < 8 && primary > floor + 1) {
        scale = 1.12;
    }
    return clampInt(roundLaunchBatch(int(limit * scale)), 256, cap);
}

// Fused auto tune thresholds, applied to per-GPU rates.
const double kFusedRatioVhDecreaseKh = 206.0; // decrease below this
const double kFusedRatioVhIncreaseKh = 207.0; // increase only at or above this
const double kFusedRatioShaDecreaseMh = 10.0; // decrease above this
const double kFusedRatioShaIncreaseMh = 8.0;  // increase only below this

// Pure fused ratio tuner: move the effective ratio by at most one per window,
// bounded [1, ceiling]. No side effects, no state.
inline int tuneFusedRatio(int current, int ceiling, double primaryKh,
                          double secondaryMh) {
    int next = clampInt(current, 1, ceiling);
    if (primaryKh < kFusedRatioVhDecreaseKh || secondaryMh > kFusedRatioShaDecreaseMh)
        --next;
    else if (secondaryMh < kFusedRatioShaIncreaseMh && primaryKh >= kFusedRatioVhIncreaseKh)
        ++next;
    return clampInt(next, 1, ceiling);
}
}
