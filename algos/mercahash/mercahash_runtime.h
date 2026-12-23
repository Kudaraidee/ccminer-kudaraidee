#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <cstdio>

namespace mh_runtime {
using Clock = std::chrono::steady_clock;

// At 76 C the 1050 Ti needed ~84 ms even for eight hashes. A fixed
// 60 ms budget alone could never discover a faster tier on that card.
struct SmallBatchTrial {
    Clock::time_point try_after{}, duty_after{};
    double baseline_ms = 0, trial_ms = 0;
    unsigned baseline_count = 0, trials = 0;
    bool probing = false, accepted = false;

    void reset(Clock::time_point now, int delay = 10)
    {
        *this = SmallBatchTrial{};
        try_after = now + std::chrono::seconds(delay);
        duty_after = now + std::chrono::seconds(15);
    }

    void sample(Clock::time_point now, unsigned count, double ms, unsigned &burst)
    {
        if (!count) return;
        if (probing || accepted) {
            // A short nonce tail is not a full probe. A slow scan is
            // always grounds to back off, even after accepting a tier.
            if (ms > 100 || (probing && count != 16)) {
                burst = 8;
                reset(now, 30);
            } else if (probing) {
                trial_ms += ms;
                if (++trials == 3) {
                    // 16 / mean trial time must beat 8 / baseline by 5%.
                    if (2 * trials * baseline_ms >= 1.05 * trial_ms) {
                        accepted = true;
                        probing = false;
                        duty_after = now + std::chrono::seconds(5);
                    } else {
                        burst = 8;
                        reset(now, 30);
                    }
                }
            }
        } else if (count == 8 && burst == 8) {
            baseline_ms = baseline_count ? 0.75 * baseline_ms + 0.25 * ms : ms;
            if (baseline_count < 4) ++baseline_count;
            if (baseline_count == 4 && now >= try_after && ms <= 100 && baseline_ms <= 100) {
                probing = true;
                burst = 16;
            }
        }
    }
};

struct Thermal {
    bool cooling = false;
    bool missing = false;
    int duty = 100;
    bool initialized = false;
    int learned = 100;
    double peak = 0, previous_peak = 0;
    Clock::time_point sample_start{}, next_learn{}, next_cut{}, rising_until{};
    Clock::time_point next_raise{}, last_resume{}, next_log{};
    bool resumed = false;
    unsigned burst = UINT32_MAX;
    unsigned learned_burst = UINT32_MAX;
    Clock::time_point next_grow{}, last_read{};
    unsigned measured_count = 0, last_batch = 0;
    double measured_ms = 0;
    bool scanned = false;
    SmallBatchTrial trial;
    const char *reduction = nullptr;
    Clock::time_point pressure_since{}, duty_hold{};
    unsigned slow_scans = 0;
    int held_duty = 100;
    double budget_ms = 0;
    bool duty_first = false;

    static unsigned smaller(unsigned n)
    {
        return n > 96 ? 96 : n > 64 ? 64 : n > 48 ? 48 : n > 32 ? 32 :
               n > 24 ? 24 : n > 16 ? 16 : 8;
    }

    static unsigned larger(unsigned n)
    {
        return n < 16 ? 16 : n < 24 ? 24 : n < 32 ? 32 : n < 48 ? 48 :
               n < 64 ? 64 : n < 96 ? 96 : UINT32_MAX;
    }

    Clock::time_point batch_start{};
    double busy = 0;

    void update(double temp, double limit, double resume, Clock::time_point now)
    {
        reduction = nullptr;
        duty_first = false;
        if (limit <= 0) {
            *this = Thermal{};
            return;
        }
        missing = !(temp > 0 && temp < 150);
        if (missing) {
            reduction = "temperature unavailable";
            duty = 0;
            return;
        }
        if (!(resume > 0 && resume < limit))
            resume = limit > 3 ? limit - 3 : limit * 0.9;
        using namespace std::chrono;
        const double margin = limit - temp;
        if (temp >= limit && !cooling) {
            // The card can reheat several seconds after a restart. Keep the
            // lower ceiling across the whole pause, even if cooling is slow.
            const bool repeat = resumed && now - last_resume < seconds(30);
            int safe = duty > 0 ? duty : learned;
            if (repeat && learned < safe) safe = learned;
            safe -= repeat ? 10 : 5;
            if (safe < 15) safe = 15;
            if (safe > 40) safe = 40;
            if (safe < learned) learned = safe;
            // A fresh start at 16 is enough after a large burst. If even
            // that trips, remember the smaller tier across the entire pause.
            unsigned lower = last_batch ? smaller(last_batch) : 16;
            if (lower > 16) lower = 16;
            if (repeat && learned_burst <= lower) lower = smaller(learned_burst);
            if (lower < learned_burst) learned_burst = lower;
            cooling = true;
        }
        if (cooling && temp > resume) {
            reduction = "thermal limit";
            duty = 0;
            return;
        }
        const bool gap = initialized && now - last_read > seconds(2);
        last_read = now;
        if (!initialized || cooling || duty == 0) {
            measured_count = slow_scans = 0;
            duty_hold = now;
            trial.reset(now);
            const bool restarting = cooling || duty == 0;
            if (cooling) {
                resumed = true;
                last_resume = now;
                last_batch = 0;
            }
            cooling = false;
            initialized = true;
            // A cool sensor at launch does not predict the temperature
            // after the first few scans. Start below the cached tuned size.
            duty = margin <= 2 ? 25 : 40;
            burst = 16;
            reduction = restarting ? "cooling recovery" : "gradual start";
            next_raise = now + seconds(2);
            next_grow = now + seconds(restarting ? 5 : 3);
            sample_start = rising_until = now;
            peak = previous_peak = temp;
            next_cut = next_learn = now + seconds(5);
        }

        // Compare peaks over time, not adjacent batch readings. A cooler
        // reading during the idle part of a duty cycle must not erase a peak.
        if (temp > peak) peak = temp;
        if (now - sample_start >= seconds(1)) {
            if (now - sample_start <= seconds(3) && peak >= previous_peak + 2)
                rising_until = now + seconds(2);
            previous_peak = peak;
            peak = temp;
            sample_start = now;
        }
        const bool rising = now < rising_until;
        // Wait for a completed scan before increasing either control.
        const bool fresh = measured_count != 0;
        // Do not increase both batch and duty during the comparison.
        const bool eligible = margin >= 2 && !rising && !gap;
        if (!eligible || burst > 16) {
            if (!eligible && (trial.probing || (trial.accepted && gap))) {
                burst = 8;
                reduction = gap ? "sensor gap during trial" : margin <= 1 ? "trial near thermal limit" : "rapid rise during trial";
            }
            trial.reset(now);
        } else if (burst == 8 || trial.probing || trial.accepted) {
            const bool was_probing = trial.probing;
            const unsigned before = burst;
            // Once validated, 16 follows the same duty-first policy as 24/32.
            if (!trial.accepted) trial.sample(now, measured_count, measured_ms, burst);
            if (burst < before)
                reduction = measured_ms > 100 ? "trial scan over 100 ms" :
                            was_probing && measured_count != 16 ? "incomplete trial" : "trial gain below 5%";
            if (trial.probing && learned_burst < 16) learned_burst = 16;
        }
        if (margin <= 1 && duty <= 30 && now >= next_cut) {
            // Leave headroom before the next trip on heat-soaked cards.
            const int lower = duty > 20 ? duty - 5 : 15;
            if (lower < learned) learned = lower;
            next_cut = now + seconds(5);
        }
        // With two degrees in reserve, allow a single 15 -> 20% step
        // after a stable interval. Any 77 C sample revokes it immediately.
        const bool low_recovery = eligible && burst <= 16 && duty <= 20 && measured_ms <= 100 &&
                                  now >= trial.duty_after && !trial.probing;
        if (margin < 3 || rising || gap || trial.probing) {
            next_learn = now + seconds(5);
        } else if (fresh && now >= next_learn && learned < 100) {
            learned += 5;
            if (learned > 100) learned = 100;
            next_learn = now + seconds(5);
        }

        int cap = margin <= 1 ? 20 : margin <= 2 ? 50 :
                  margin <= 3 ? 65 : margin <= 4 ? 80 :
                  margin <= 6 ? 90 : margin <= 8 ? 95 : 100;
        if (rising && margin <= 8) cap = cap > 25 ? cap - 10 : 15;
        if (learned < cap) cap = learned;
        if (low_recovery && margin < 3) cap = 20;
        else if (low_recovery && cap < 20) cap = 20;
        // On Pascal, 8, 16, 24 and 32 hashes can all cost about 90 ms.
        // Space out full batches before reducing parallelism. Do not treat
        // short nonce tails or idle sensor polls as additional slow scans.
        budget_ms = margin <= 1 ? 40 : margin <= 2 ? 60 :
                    margin <= 3 ? 85 : margin <= 4 ? 110 : 150;
        const bool full = fresh && measured_count >= 16 &&
                          (burst == UINT32_MAX || measured_count == burst);
        const bool slow = full && margin <= 8 && measured_ms > budget_ms;
        const bool preferred = measured_count >= 16 && measured_count <= 32;
        // At 77 C the 16-hash scan on Pascal takes ~89 ms even at low
        // duty. A single scan above 40 ms is not evidence of overheating.
        // Keep the 16 ceiling and reduce duty first. Trips still bypass this.
        const bool critical = measured_ms > 150;
        const bool pressure = slow && preferred && !critical && !trial.probing;
        if (gap || (fresh && (!pressure || measured_ms <= 100))) slow_scans = 0;
        if (pressure && !gap) {
            if (now >= duty_hold) {
                // Hold one reduction across idle polls instead of taking
                // another five points from each consecutive scan.
                held_duty = duty > 20 ? duty - 5 : (measured_ms <= 100 ? 20 : 15);
                duty_first = held_duty < duty;
                next_grow = now + seconds(5);
            }
            duty_hold = now + seconds(2);
            if (measured_ms > 100) {
                if (!slow_scans) pressure_since = now;
                ++slow_scans;
            }
        }
        const bool persistent = slow_scans >= 3 && now - pressure_since >= seconds(3);
        if (now < duty_hold && held_duty < cap) cap = held_duty;
        const int before_duty = duty;
        if (duty > cap) {
            duty = cap;
            next_raise = now + seconds(2);
        } else if (duty == cap) {
            next_raise = now + seconds(1);
        } else if (fresh && eligible && !trial.probing && (margin >= 3 || low_recovery) && now >= next_raise && duty < cap) {
            duty += 5;
            if (duty > cap) duty = cap;
            next_raise = now + seconds(1);
        }

        unsigned ceiling = margin <= 1 ? 16u : margin <= 4 ? 32u : UINT32_MAX;
        const char *reason = margin <= 1 ? "within 1 C of limit" :
                             margin <= 2 ? "within 2 C of limit" : "warm batch ceiling";
        if (slow && (!preferred || critical || persistent) && smaller(measured_count) < ceiling) {
            ceiling = smaller(measured_count);
            reason = measured_ms > 150 ? "scan over 150 ms" :
                     persistent ? "slow scans after duty reduction" : "large batch over scan budget";
        }
        // A 90 ms scan at 75 C is a good candidate for 16 -> 24 -> 32,
        // but never grow during sustained pressure or a rising trend.
        const bool efficient = burst >= 16 && burst < 32 && measured_ms <= 95;
        if (margin < 3 || rising || (slow && !efficient) || gap) next_grow = now + seconds(5);
        if (ceiling < burst) {
            burst = ceiling;
            reduction = reason;
            if (burst == 8) trial.reset(now, 30);
            slow_scans = 0;
            next_grow = now + seconds(5);
        } else if (fresh && !trial.probing && burst < ceiling && now >= next_grow && measured_count == burst &&
                   (burst != 8 || margin > 3) &&
                   (efficient || margin > 8 || measured_ms <= budget_ms * 0.85)) {
            // Increase only one control per scan, retaining any duty cut.
            if (duty > before_duty) duty = before_duty;
            next_raise = now + seconds(1);
            burst = larger(burst);
            if (burst > 16) trial.reset(now);
            if (burst > learned_burst) learned_burst = burst;
            next_grow = now + seconds(5);
        }
        if (burst > learned_burst) {
            burst = learned_burst;
            reduction = "previous thermal trip";
        }
        measured_count = 0;
    }

    unsigned batch_cap() const
    {
        return duty ? burst : 0;
    }

    // scanhash takes an inclusive end nonce. Never extend the assigned range.
    uint32_t last_nonce(uint32_t first, uint32_t last) const
    {
        const unsigned cap = batch_cap();
        if (!cap || cap == UINT32_MAX || last < first || last - first < cap) return last;
        return first + (cap - 1);
    }

    // Count CPU verification and submission toward the idle budget. Do not
    // carry long startup or driver delays into the next batch.
    void record_batch(Clock::time_point start, Clock::time_point end, double verify_sec, unsigned count)
    {
        batch_start = start;
        busy = std::chrono::duration<double>(end - start).count() - verify_sec;
        // The first call includes allocation, self-test and autotune setup.
        last_batch = count;
        measured_count = scanned && busy > 0 ? count : 0;
        measured_ms = busy * 1000;
        scanned = true;
        if (busy > 0.5) busy = 0.5;
    }

    // Use the most recent temperature, even if the last batch ran at 100%.
    Clock::time_point next_scan() const
    {
        if (duty <= 0 || duty >= 100 || busy <= 0) return batch_start;
        return batch_start + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(busy * 100 / duty));
    }
};

// Completed scans in (now - window, now]. Keep history out of Meter,
// which is copied for every stats snapshot. Idle time stays in the divisor.
struct Rolling {
    struct Sample { Clock::time_point time; uint64_t total; };
    std::deque<Sample> samples;
    Clock::time_point next_report{};
    uint64_t base = 0;

    void record(Clock::time_point now, uint64_t total)
    {
        while (!samples.empty() && samples.front().time <= now - std::chrono::seconds(600)) {
            base = samples.front().total;
            samples.pop_front();
        }
        if (total != (samples.empty() ? base : samples.back().total))
            samples.push_back({now, total});
    }

    double rate(Clock::time_point now, unsigned seconds) const
    {
        const auto cutoff = now - std::chrono::seconds(seconds);
        size_t lo = 0, hi = samples.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (samples[mid].time <= cutoff) lo = mid + 1;
            else hi = mid;
        }
        if (lo == samples.size()) return 0;
        return double(samples.back().total - (lo ? samples[lo - 1].total : base)) / seconds;
    }

    void format(char *out, size_t size, Clock::time_point now, double elapsed) const
    {
        char values[3][32] = {"--", "--", "--"};
        const unsigned spans[] = {60, 300, 600};
        for (unsigned i = 0; i < 3; ++i)
            if (elapsed >= spans[i])
                snprintf(values[i], sizeof(values[i]), "%.2f", rate(now, spans[i]));
        snprintf(out, size, "MercaHash H/s: 1m %s, 5m %s, 10m %s", values[0], values[1], values[2]);
    }
};

struct Meter {
    Clock::time_point start{}, window{};
    uint64_t total = 0;
    uint32_t hashes = 0, found = 0;
    double verification = 0;
    bool active = false;
    unsigned pauses = 0;
    bool paused = false;
    Clock::time_point pause_start{}, sampled{};
    double pause_seconds = 0, last_temp = 0, peak_temp = 0;
    double degree_seconds = 0, valid_seconds = 0;

    void observe(double temp, bool cooling, Clock::time_point now)
    {
        if (cooling != paused) {
            if (cooling) {
                ++pauses;
                pause_start = now;
            } else {
                pause_seconds += std::chrono::duration<double>(now - pause_start).count();
            }
            paused = cooling;
        }
        // Weight by time rather than batch count. Exclude sensor failures
        // and gaps between jobs instead of extending stale readings.
        const double dt = std::chrono::duration<double>(now - sampled).count();
        if (last_temp > 0 && dt > 0 && dt <= 2) {
            valid_seconds += dt;
            degree_seconds += last_temp * dt;
        }
        sampled = now;
        last_temp = temp > 0 && temp < 150 ? temp : 0;
        if (last_temp > peak_temp) peak_temp = last_temp;
    }

    double cooling_seconds(Clock::time_point now) const
    {
        return pause_seconds + (paused ? std::chrono::duration<double>(now - pause_start).count() : 0);
    }

    void begin(Clock::time_point now)
    {
        if (active) return;
        active = true;
        start = window = now;
    }

    double elapsed(Clock::time_point now) const
    {
        return std::chrono::duration<double>(now - start).count();
    }

    double average(Clock::time_point now) const
    {
        return active && now > start ? total / elapsed(now) : 0;
    }

    void add(uint32_t count, unsigned shares, double verify_sec)
    {
        hashes += count;
        total += count;
        found += shares;
        verification += verify_sec;
    }
};
} // namespace mh_runtime

// Caller holds stats_lock. Zero-hash cooling intervals still contribute time.
void stats_mercahash_window(int thr, uint32_t hashes, double seconds, uint8_t found, uint32_t height);
extern "C" double mercahash_verify_seconds(int thr);
