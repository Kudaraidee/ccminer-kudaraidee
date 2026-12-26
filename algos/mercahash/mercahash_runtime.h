#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <cstdio>

namespace mh_runtime {
using Clock = std::chrono::steady_clock;

// Compare completed work per wall second, including the inter-scan idle
// delay. This makes a larger batch earn its place even at a lower duty.
struct SmallBatchTrial {
    Clock::time_point try_after{}, duty_after{}, previous{};
    double baseline_ms = 0, trial_ms = 0;
    unsigned base = 0, baseline_count = 0, trials = 0;
    bool probing = false, accepted = false, previous_full = false;

    void reset(Clock::time_point now, int delay = 10)
    {
        *this = SmallBatchTrial{};
        try_after = now + std::chrono::seconds(delay);
        duty_after = now + std::chrono::seconds(15);
    }

    void sample(Clock::time_point now, unsigned count, double ms, unsigned &burst)
    {
        if (!count) return;
        if (!base) base = burst;
        const double interval = std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
        const bool usable = previous_full && interval > 0;
        previous_full = count == burst;
        if (!previous_full) return;
        if (probing) {
            if (ms > 100) {
                burst = base;
                reset(now, 30);
                return;
            }
            // A short nonce tail can also shorten the next idle period.
            if (!usable) return;
            trial_ms += interval;
            if (++trials == 3) {
                if (burst * trials * baseline_ms >= 1.05 * base * trial_ms) {
                    accepted = true;
                    probing = false;
                    duty_after = now + std::chrono::seconds(5);
                } else {
                    burst = base;
                    reset(now, 30);
                }
            }
        } else if (!accepted && count == base && burst == base) {
            if (usable)
                baseline_ms = baseline_ms ? 0.75 * baseline_ms + 0.25 * interval : interval;
            if (baseline_count < 4) ++baseline_count;
            if (baseline_count == 4 && baseline_ms > 0 && now >= try_after && ms <= 100) {
                probing = true;
                burst = base == 8 ? 16 : 24;
            }
        }
    }
};

// A per-GPU recovery window starts at the trip, so cooling time counts
// against throughput. A hot restart must not reset the window or the cap.
struct HeatRecovery {
    int cap = 0;
    Clock::time_point window{}, stable{}, cool{}, last_trip{};
    uint64_t hashes = 0;
    double rate = 0, before_raise = 0;

    void trip(Clock::time_point now)
    {
        if (!cap) {
            cap = 10;
            window = now;
        } else if (cap > 7) {
            --cap;
        }
        before_raise = 0;
        last_trip = stable = cool = now;
    }

    void update(Clock::time_point now, double margin, bool unstable, bool fresh)
    {
        using namespace std::chrono;
        if (!cap) return;
        if (unstable || margin < (cap == 10 ? 3 : 2)) stable = now;
        if (unstable || margin < 4) cool = now;
        if (!fresh || unstable) return;
        if (now - cool >= seconds(15)) {
            *this = HeatRecovery{};
            return;
        }
        const double elapsed = duration<double>(now - window).count();
        if (elapsed < 60) return;
        rate = hashes / elapsed;
        window = now;
        hashes = 0;
        // Roll back an unproductive increase. Only test another step
        // after a full minute without a trip and 15 s of headroom.
        if (before_raise && rate < before_raise * 0.95) {
            if (cap > 7) --cap;
            before_raise = 0;
        } else if (now - last_trip >= seconds(60) && now - stable >= seconds(15)) {
            if (cap < 10) {
                before_raise = rate;
                ++cap;
            } else {
                *this = HeatRecovery{};
            }
        } else {
            before_raise = 0;
        }
    }
};

// Compare full batches at a common duty. Discard the first completion
// of each size: its preceding idle interval belongs to the previous size.
struct BatchSweep {
    unsigned candidate = 0, best = 0, intervals = 0, reported = 0;
    int duty = 0;
    double best_rate = 0, rate = 0;
    Clock::time_point start{}, retry{}, deadline{};
    bool primed = false, wide_first = false;
    double startup_rate = 0;

    void stop(Clock::time_point now)
    {
        *this = BatchSweep{};
        retry = now + std::chrono::seconds(30);
    }

    void sample(Clock::time_point now, unsigned count, unsigned tuned)
    {
        if (!count) return;
        if (count != candidate) {
            primed = false;
            return;
        }
        if (!primed) {
            start = now;
            primed = true;
            intervals = 0;
            return;
        }
        if (++intervals < 3) return;
        const double elapsed = std::chrono::duration<double>(now - start).count();
        if (elapsed <= 0) { primed = false; return; }
        reported = candidate;
        rate = candidate * intervals / elapsed;
        // Measure 96 first on a cool start, but apply the same 5% gain
        // rule as the ascending comparison, independent of test order.
        if (wide_first && candidate == 96) {
            startup_rate = rate;
            candidate = 16;
            primed = false;
            return;
        }
        if (!best || rate >= best_rate * 1.05) {
            best_rate = rate;
            best = candidate;
        }
        const unsigned next = candidate == 96 ? 0 : candidate == 64 ? 96 : candidate * 2;
        if (wide_first && candidate == 64 && startup_rate >= best_rate * 1.05) {
            best = 96;
            best_rate = startup_rate;
        }
        candidate = next <= tuned && !(wide_first && next == 96) ? next : 0;
        primed = false;
        if (!candidate) retry = now + std::chrono::seconds(60);
    }
};

// Per-worker measurements survive an interrupted comparison, not a pool
// switch. Only compare completed samples taken at the same duty.
struct WideResult {
    double rate = 0;
    int duty = 0;
    bool preferred = false;
    Clock::time_point cut_after{};

    void observe(const BatchSweep &s)
    {
        if (!s.reported) return;
        if (s.reported == 96) {
            rate = s.rate;
            duty = s.duty;
            preferred = s.wide_first || s.best == 96;
        } else if (duty == s.duty && rate < s.rate * 1.05) {
            preferred = false;
        }
        if (!s.candidate && s.best != 96) preferred = false;
    }
};

// Collect full 96-hash completions before the temperature check can
// cancel a sweep. A single scan has a duration but no wall-rate interval.
struct Partial96 {
    unsigned scans = 0, intervals = 0;
    int duty = 0;
    double scan_ms = 0, seconds = 0;
    Clock::time_point previous{};
    bool consecutive = false;

    void record(Clock::time_point end, unsigned count, int percent, double ms)
    {
        if (count != 96 || ms <= 0) { consecutive = false; return; }
        if (consecutive && percent == duty && end > previous) {
            const double dt = std::chrono::duration<double>(end - previous).count();
            if (dt <= 2) { seconds += dt; ++intervals; }
        }
        ++scans;
        duty = percent;
        scan_ms = ms;
        previous = end;
        consecutive = true;
    }
    double rate() const { return seconds > 0 ? 96.0 * intervals / seconds : 0; }
};

// Each worker owns its history. Charge the idle/cooling delay to the size
// that preceded it, even if the next scan uses a different size.
struct BatchHistory {
    struct Result {
        double trial_rate = 0, work = 0, elapsed = 0;
        int trial_duty = 0;
        unsigned samples = 0;
        Clock::time_point last{};
        double rate() const { return elapsed > 0 ? work / elapsed : 0; }
    };
    // CUDA candidates are multiples of eight, up to 120.
    Result results[16]{};
    struct Timing {
        double seconds = 0, gpu = 0;
        uint64_t hashes = 0;
    };
    Timing totals[16]{}, by_duty[16][16]{};
    unsigned pending = 0;
    int pending_duty = 0;
    double pending_gpu = 0;
    Clock::time_point previous_start{};
    const Result &get(unsigned n) const { return results[n <= 120 && n % 8 == 0 ? n / 8 : 0]; }

    void record(Clock::time_point start, unsigned n, int percent = 0, double gpu = 0)
    {
        if (pending && start > previous_start) {
            auto &r = results[pending / 8];
            // Bound the influence of old observations to about a minute.
            if (r.elapsed >= 60) { r.elapsed *= 0.5; r.work *= 0.5; }
            const double dt = std::chrono::duration<double>(start - previous_start).count();
            r.elapsed += dt;
            auto &total = totals[pending / 8];
            total.seconds += dt;
            total.gpu += pending_gpu;
            total.hashes += pending;
            if (pending_duty > 0 && pending_duty <= 15) {
                auto &pair = by_duty[pending / 8][pending_duty];
                pair.seconds += dt;
                pair.gpu += pending_gpu;
                pair.hashes += pending;
            }
            r.work += pending;
            ++r.samples;
            r.last = start;
        }
        pending = n <= 120 && n % 8 == 0 ? n : 0;
        pending_duty = percent;
        pending_gpu = gpu;
        previous_start = start;
    }

    void remember(const BatchSweep &s)
    {
        if (!s.reported || s.reported > 120 || s.reported % 8) return;
        auto &r = results[s.reported / 8];
        r.trial_rate = s.rate;
        r.trial_duty = s.duty;
    }

    bool can_raise(unsigned from, unsigned to, Clock::time_point now, int percent = 0) const
    {
        const auto &a = get(from), &b = get(to);
        // Allow another trial after a minute instead of permanently
        // excluding a size that previously caused a long thermal pause.
        if (now - b.last >= std::chrono::seconds(60)) return true;
        // When both sizes were measured at this duty, compare like for like.
        if (percent > 0 && percent <= 15 && from <= 120 && to <= 120) {
            const auto &x = by_duty[from / 8][percent], &y = by_duty[to / 8][percent];
            if (x.seconds >= 5 && y.seconds >= 5 && x.hashes >= 3 * from && y.hashes >= 3 * to)
                return y.hashes / y.seconds >= 1.05 * x.hashes / x.seconds;
        }
        if (a.samples >= 3 && b.samples >= 3 && a.elapsed >= 5 && b.elapsed >= 5)
            return b.rate() >= 1.05 * a.rate();
        return !a.trial_rate || !b.trial_rate || a.trial_duty != b.trial_duty ||
               b.trial_rate >= 1.05 * a.trial_rate;
    }
};

// Three full launch-to-launch intervals per setting. An interrupted
// setting is retried from scratch without mixing in cooling or short tails.
struct LowDuty96 {
    int target = 3, reported = 0;
    bool active = false;
    unsigned intervals = 0;
    double seconds = 0, rate = 0;
    Clock::time_point deadline{}, retry{};
    const char *reason = nullptr;

    void stop(Clock::time_point now, const char *why)
    {
        if (!active) return;
        active = false;
        reason = why;
        retry = now + std::chrono::seconds(30);
        intervals = 0;
        seconds = 0;
    }

    void sample(const BatchHistory &h, Clock::time_point start, unsigned n, int duty)
    {
        if (!active) return;
        if (n != 96 || duty != target || h.pending != 96 || h.pending_duty != target ||
            start <= h.previous_start) {
            intervals = 0;
            seconds = 0;
            return;
        }
        seconds += std::chrono::duration<double>(start - h.previous_start).count();
        ++intervals;
    }

    bool run(Clock::time_point now, int cap, bool unstable, bool stalled, unsigned batch)
    {
        const char *why = stalled ? "slow scan" : unstable ? "temperature trend or sensor gap" :
                          batch != 96 || cap < target ? "thermal or batch cap" :
                          active && now >= deadline ? "trial timeout" : nullptr;
        if (why) {
            stop(now, why);
            return false;
        }
        if (target > 5 || now < retry) return false;
        if (!active) {
            active = true;
            deadline = now + std::chrono::seconds(60);
        }
        if (intervals >= 3) {
            rate = 96.0 * intervals / seconds;
            reported = target++;
            intervals = 0;
            seconds = 0;
            if (target > 5) active = false;
        }
        return active;
    }
};

struct Thermal {
    LowDuty96 low96;
    BatchHistory history;
    unsigned step_goal = 0;
    Clock::time_point step_after{};
    double stable_min = 0;
    bool emergency = false;
    bool stepped_up = false;

    void restart_window(Clock::time_point now, double temp)
    {
        stable_min = temp;
        step_after = now + std::chrono::seconds(30);
    }

    unsigned tuned_goal() const
    {
        return tuned >= 96 ? 96 : tuned >= 64 ? 64 : tuned >= 32 ? 32 : 16;
    }

    static unsigned batch_limit(double margin)
    {
        return margin <= 1 ? 16 : margin <= 2 ? 32 : margin <= 3 ? 64 : 96;
    }

    bool steady(Clock::time_point now, double temp, bool reset)
    {
        if (temp < stable_min) stable_min = temp;
        // Cooling is safe. Restart only on a rebound above the running low.
        if (reset || temp - stable_min > 1) restart_window(now, temp);
        return now >= step_after;
    }

    static int duty_limit(double margin)
    {
        return margin <= 2 ? 3 : margin <= 3 ? 4 :
               margin <= 4 ? 5 : margin <= 6 ? 7 : margin <= 9 ? 8 : 15;
    }

    // After calibration, keep the winner as the goal even across cooling.
    void regulate(Clock::time_point now, double temp, double margin, bool unstable, bool fresh)
    {
        using namespace std::chrono;
        const unsigned before = burst;
        const bool stalled = fresh && measured_ms > 150;
        const unsigned ceiling = batch_limit(margin);
        unsigned allowed = step_goal < ceiling ? step_goal : ceiling;
        if (stalled && allowed > 16) allowed = 16;
        if (emergency) allowed = 8;
        if (burst > allowed) {
            burst = allowed;
            reduction = emergency ? "emergency after minimum duty trip" :
                        stalled ? "scan over 150 ms" : "thermal batch step";
        }
        const unsigned next = burst <= 8 ? 16 : burst <= 16 ? 32 : burst <= 32 ? 64 : 96;
        const double required = next == 96 ? 6 : next == 64 ? 4 : 3;
        const bool ready = steady(now, temp, unstable || stalled || before != burst || margin < required);
        if (fresh && measured_count == burst && ready && next > burst &&
            next <= step_goal && next <= ceiling && (emergency || history.can_raise(burst, next, now, duty))) {
            emergency = false;
            burst = next;
            stepped_up = true;
            restart_window(now, temp);
        }
        int cap = duty_limit(margin);
        if (recovery.cap && recovery.cap < cap) cap = recovery.cap;
        if (emergency || stalled || (resumed && now - last_resume < seconds(30))) cap = 3;
        if (unstable && margin <= 8 && duty > 3 && now >= wide.cut_after) {
            if (cap >= duty) cap = duty - 1;
            wide.cut_after = now + seconds(3);
        }
        // Resume an interrupted higher setting only after the ordinary
        // ramp has reached it. Never raise batch and duty together.
        if ((low96.active || duty >= low96.target) && low96.run(now, cap, unstable, stalled, burst)) {
            duty = low96.target;
            next_raise = now + seconds(5);
        } else if (duty > cap || before != burst || unstable || low96.reported) {
            if (duty > cap) duty = cap;
            next_raise = now + seconds(5);
        } else if (fresh && duty < cap && now >= next_raise) {
            ++duty;
            next_raise = now + seconds(5);
        }
        sweep.best = burst;
        sweep.best_rate = history.get(burst).trial_rate;
        learned_burst = burst;
        measured_count = 0;
    }
    static constexpr double default_limit() { return 80.0; }
    Partial96 pending96, partial96;
    bool saved_partial = false, retry96 = false;
    Clock::time_point pause_start{}, next_warning{};
    const char *cooling_warning = nullptr;
    double resume_at = 0;
    WideResult wide;

    bool testing_batch() const { return sweep.candidate || trial.probing; }
    unsigned tuned = 0;
    BatchSweep sweep;
    bool startup_armed = false;
    const char *cancel_reason = nullptr;

    void cancel_sweep(Clock::time_point now, const char *why)
    {
        if (startup_armed || sweep.candidate || sweep.best) cancel_reason = why;
        if (sweep.candidate == 96 && pending96.scans) {
            partial96 = pending96;
            saved_partial = true;
            retry96 = partial96.scan_ms <= 150 && partial96.intervals && tuned >= 96;
        }
        pending96 = Partial96{};
        startup_armed = false;
        sweep.stop(now);
    }
    HeatRecovery recovery;
    bool cooling = false;
    bool missing = false;
    int duty = 100, last_scan_duty = 0;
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
        low96.reason = nullptr;
        low96.reported = 0;
        if (tuned < 96) low96.stop(now, "CUDA batch limit changed");
        cooling_warning = nullptr;
        saved_partial = false;
        stepped_up = false;
        cancel_reason = nullptr;
        sweep.reported = 0;
        reduction = nullptr;
        duty_first = false;
        if (limit <= 0) {
            *this = Thermal{};
            return;
        }
        missing = !(temp > 0 && temp < 150);
        if (missing) {
            low96.stop(now, "temperature unavailable");
            cancel_sweep(now, "temperature unavailable");
            reduction = "temperature unavailable";
            duty = 0;
            return;
        }
        if (!(resume > 0 && resume < limit))
            resume = limit >= 78 ? 72 : limit > 6 ? limit - 6 : limit * 0.9;
        resume_at = resume;
        using namespace std::chrono;
        const double margin = limit - temp;
        if (temp >= limit && !cooling) {
            if (tuned >= 16) {
                emergency = emergency || (last_batch == 16 && last_scan_duty == 3);
                if (!step_goal) step_goal = sweep.best ? sweep.best : tuned_goal();
            }
            const bool managed = sweep.candidate || sweep.best || step_goal;
            low96.stop(now, "thermal limit");
            cancel_sweep(now, "thermal limit");
            // The card can reheat several seconds after a restart. Keep the
            // lower ceiling across the whole pause, even if cooling is slow.
            const bool repeat = resumed && now - last_resume < seconds(30);
            pause_start = now;
            next_warning = now + seconds(30);
            if (repeat) {
                cooling_warning = "thermal limit reached again within 30 s of resuming";
                next_warning = now + seconds(60);
            }
            int safe = duty > 0 ? duty : learned;
            if (repeat && learned < safe) safe = learned;
            safe -= repeat ? 10 : 5;
            if (safe < 15) safe = 15;
            if (safe > 40) safe = 40;
            if (safe < learned) learned = safe;
            // Keep useful parallelism while duty can still be reduced.
            const bool exhausted = recovery.cap == 7;
            if (recovery.cap || ((last_batch == 16 || managed) && (duty <= 20 || repeat))) {
                recovery.trip(now);
                learned = recovery.cap;
            }
            const bool fallback = tuned >= 16 ? emergency :
                                  exhausted || (repeat && !recovery.cap) || last_batch == 8 ||
                                  (last_batch == 16 && measured_ms > 150);
            const unsigned lower = fallback ? 8 : 16;
            if (lower < learned_burst) learned_burst = lower;
            cooling = true;
        }
        if (cooling && temp > resume) {
            if (now >= next_warning) {
                cooling_warning = "GPU still above resume temperature while paused";
                next_warning = now + seconds(60);
            }
            reduction = "thermal limit";
            duty = 0;
            return;
        }
        const bool gap = initialized && !cooling && now - last_read > seconds(2);
        last_read = now;
        if (!initialized || cooling || duty == 0) {
            measured_count = slow_scans = 0;
            duty_hold = now;
            trial.reset(now, recovery.cap && learned_burst == 8 ? 30 : 10);
            if (recovery.cap) recovery.stable = recovery.cool = now;
            const bool restarting = cooling || duty == 0;
            if (cooling) {
                resumed = true;
                last_resume = now;
                last_batch = 0;
            }
            restart_window(now, temp);
            cooling = false;
            initialized = true;
            // A cool sensor at launch does not predict the temperature
            // after the first few scans. Start below the cached tuned size.
            duty = tuned >= 16 ? duty_limit(margin) : margin <= 2 ? 25 : 40;
            burst = emergency ? 8 : 16;
            reduction = emergency ? "emergency after minimum duty trip" : restarting ? "cooling recovery" : "gradual start";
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
        const bool recovering = recovery.cap != 0;
        recovery.update(now, margin, gap || rising, fresh);
        if (recovering && !recovery.cap) {
            learned = 10;
            next_learn = next_grow = now + seconds(5);
            if (!trial.probing) trial.reset(now);
        }
        if (tuned >= 16 && !sweep.candidate) {
            if (!step_goal && (sweep.best || wide.preferred || resumed || margin <= 6 || tuned < 32)) {
                if (startup_armed) cancel_sweep(now, "insufficient thermal headroom");
                step_goal = sweep.best ? sweep.best : tuned_goal();
                if (burst < 16 && !emergency) burst = 16;
                restart_window(now, temp);
                trial.reset(now);
            }
            if (step_goal) {
                retry96 = false;
                if (tuned < 96 || (fresh && measured_count == 96 && measured_ms > 150))
                    wide.preferred = false;
                if (tuned < step_goal) step_goal = tuned_goal();
                regulate(now, temp, margin, rising || gap, fresh);
                return;
            }
        }
        // Do not increase both batch and duty during the comparison.
        const bool eligible = margin >= 2 && !rising && !gap;
        // V7 aborted every 8 -> 16 probe as soon as it sampled 77 C.
        // At one degree of headroom finish the comparison at reduced duty.
        // A 24-hash probe still needs three degrees of headroom.
        const bool confirmed16 = trial.accepted && trial.base == 8;
        const bool low16 = !step_goal && !wide.preferred && !sweep.candidate && !sweep.best && !recovery.cap && burst == 16 && duty <= 20 && margin <= 3;
        if (trial.probing && (gap || (trial.base == 16 && (margin < 3 || rising)))) {
            burst = trial.base;
            reduction = gap ? "sensor gap during trial" : "24-hash trial lost headroom";
            trial.reset(now, 30);
            next_grow = now + seconds(30);
        } else if (trial.probing || (eligible && (burst == 8 || (low16 && margin >= 3)))) {
            if (trial.accepted && low16 && margin >= 3) trial.reset(now);
            const unsigned before = burst;
            trial.sample(now, measured_count, measured_ms, burst);
            if (burst < before) {
                reduction = measured_ms > 100 ? "trial scan over 100 ms" : "wall rate gain below 5%";
                next_grow = now + seconds(30);
            }
            if (trial.probing && learned_burst < burst) learned_burst = burst;
        } else if (!eligible || (trial.base && burst != trial.base && !trial.accepted) ||
                   (trial.base == 16 && margin < 3)) {
            // Retain the retry deadline across hot samples.
            const auto retry = trial.try_after;
            trial.reset(now);
            if (trial.try_after < retry) trial.try_after = retry;
        }
        if (!recovery.cap && margin <= 1 && burst == 16 && (trial.probing || confirmed16 || trial.accepted || duty <= 15)) {
            learned = 10;
            next_cut = now + seconds(5);
        }
        if (margin <= 1 && duty <= 30 && now >= next_cut) {
            // Leave headroom before the next trip on heat-soaked cards.
            const int lower = duty > 20 ? duty - 5 : 15;
            if (lower < learned) learned = lower;
            next_cut = now + seconds(5);
        }
        // With two degrees in reserve, allow a single 15 -> 20% step
        // after a stable interval. Any 77 C sample revokes it immediately.
        const bool low_recovery = !recovery.cap && eligible && burst <= 16 && duty <= 20 && measured_ms <= 100 &&
                                  now >= trial.duty_after && !trial.probing;
        if (recovery.cap || margin < 3 || rising || gap || trial.probing) {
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
        if (recovery.cap) learned = recovery.cap;
        if (learned < cap) cap = learned;
        if (low_recovery && margin < 3) {
            if (fresh && learned < 15) learned = 15;
            cap = learned < 15 ? 15 : 20;
        }
        else if (low_recovery && cap < 20) cap = 20;
        if (trial.probing && trial.base == 16 && cap > 15) cap = 15;
        // Compare only after the CUDA tuner is finished. Keep the initial
        // ramp and all safety stops independent of the comparison.
        const bool unstable = gap || (rising && margin <= 8);
        if (tuned < 96 || (fresh && measured_count == 96 && measured_ms > 150))
            wide.preferred = false;
        const unsigned hot_max = batch_limit(margin);
        if (tuned >= 16 && cap > duty_limit(margin)) cap = duty_limit(margin);
        const bool holding96 = !sweep.candidate && sweep.best == 96 && burst == 96;
        if (sweep.candidate || sweep.best) {
            const char *why = sweep.candidate && burst > hot_max ? "thermal batch step" :
                              margin < 2 ? "within 2 C of thermal limit" :
                              gap ? "sensor gap over 2 s" :
                              unstable && !holding96 ? "temperature rising rapidly" :
                              fresh && measured_ms > 150 ? "scan over 150 ms" :
                              tuned < burst || (sweep.wide_first && tuned < 96) ? "CUDA batch limit changed" :
                              sweep.candidate && cap < sweep.duty ? "duty cap reduced" :
                              sweep.candidate && now >= sweep.deadline ? "45 s trial timeout" :
                              sweep.candidate && margin < 3 && sweep.duty > 20 ? "insufficient thermal headroom" : nullptr;
            if (why) {
                const bool testing = sweep.candidate != 0;
                const bool keep_large = testing && cap < sweep.duty && !unstable && !rising &&
                                        (!fresh || measured_ms <= 150) && tuned >= burst && burst <= hot_max;
                cancel_sweep(now, why);
                if (keep_large) retry96 = false;
                if (!keep_large && (testing || holding96 || burst > tuned) && burst > 16) {
                    burst = burst > hot_max && !gap && measured_ms <= 150 && tuned >= hot_max ? hot_max : 16;
                    reduction = why;
                    if (burst > 16) {
                        step_goal = wide.preferred ? 96 : burst;
                        sweep.best = burst;
                        restart_window(now, temp);
                    }
                }
                next_grow = now + seconds(5);
            }
        }
        // The first 16-hash call initializes CUDA and runs the self-test.
        // Only a verified fan spin-up can arm this one-shot fast path.
        if (startup_armed && scanned) {
            startup_armed = false;
            const char *skip = !tuned ? "CUDA tuning incomplete" :
                               tuned < 96 ? "CUDA batch limit below 96" :
                               margin < 7 ? "less than 7 C of headroom" :
                               unstable ? "unstable temperature readings" :
                               recovery.cap || learned_burst < 96 ? "thermal recovery active" : nullptr;
            if (skip) {
                cancel_reason = skip;
            } else {
                sweep = BatchSweep{};
                sweep.wide_first = true;
                sweep.candidate = 96;
                duty = sweep.duty = cap < 10 ? cap : 10;
                sweep.deadline = now + seconds(45);
                trial.reset(now);
            }
        }
        if (tuned >= 16 && !sweep.candidate && cancel_reason && !retry96) {
            step_goal = tuned_goal();
            restart_window(now, temp);
            regulate(now, temp, margin, unstable, fresh);
            return;
        }
        // A fresh CUDA tuning run may finish after the startup ramp.
        // In that case drop to the common baseline before comparing.
        const bool first = !sweep.best && sweep.retry == Clock::time_point{};
        const bool hot_probe = recovery.cap && duty <= 10 && margin >= 2 &&
                               now - recovery.last_trip >= seconds(30);
        const bool waiting96 = wide.preferred && !sweep.candidate && !sweep.best;
        if (waiting96 && cap > 10) cap = 10;
        // An incomplete measurement only gives priority to a fresh trial.
        // Never mix interrupted samples with a later confirmed result.
        if (retry96 && !sweep.candidate && tuned >= 96) {
            if (!steady(now, temp, unstable || rising || margin < 7 || cancel_reason)) {
                if (duty > cap) duty = cap;
                measured_count = 0;
                return;
            }
        }
        if (retry96 && !waiting96 && !sweep.candidate && !sweep.best && !trial.probing &&
            now >= sweep.retry && tuned >= 96 && margin >= 6 && !gap && !rising &&
            (!resumed || now - last_resume >= seconds(30)) && fresh && burst >= 16 &&
            measured_count == burst && measured_ms <= 150 && learned_burst >= 16) {
            sweep = BatchSweep{};
            sweep.candidate = 96;
            sweep.wide_first = true;
            if (duty > 10) duty = 10;
            if (duty > cap) duty = cap;
            sweep.duty = duty;
            sweep.deadline = now + seconds(45);
            retry96 = false;
            trial.reset(now);
        }
        if (!waiting96 && !sweep.candidate && now >= sweep.retry && tuned >= 32 &&
            fresh && !trial.probing && !unstable && (margin >= 3 || hot_probe) &&
            ((burst == 16 && measured_count == 16 && measured_ms <= 100 && duty <= cap) ||
             (first && burst > 16 && measured_count >= 16 && measured_ms <= 150 && margin >= 5))) {
            sweep = BatchSweep{};
            sweep.candidate = 16;
            if (duty > 15) duty = 15;
            if (duty > cap) duty = cap;
            sweep.duty = duty;
            sweep.deadline = now + seconds(45);
            trial.reset(now);
        }
        if (sweep.candidate) {
            sweep.sample(now, measured_count, tuned);
            history.remember(sweep);
            wide.observe(sweep);
            if (sweep.reported == 96) {
                pending96 = partial96 = Partial96{};
                retry96 = false;
            }
            unsigned target = sweep.candidate ? sweep.candidate : sweep.best;
            if (target > hot_max) {
                if (sweep.candidate) {
                    cancel_sweep(now, "insufficient headroom for next batch");
                    target = burst > hot_max ? hot_max : burst;
                } else {
                    step_goal = target;
                    restart_window(now, temp);
                    target = sweep.best = hot_max;
                }
            }
            if (duty > cap) duty = cap;
            if (target < burst) reduction = sweep.candidate ? "fixed-duty baseline" : "best measured wall rate";
            burst = target;
            if (burst > learned_burst) learned_burst = burst;
            next_raise = now + seconds(1);
            slow_scans = measured_count = 0;
            return;
        }
        // Only the pre-tuning ramp and small CUDA allocations reach this path.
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
        } else if (fresh && eligible && !trial.probing && (margin >= 3 || low_recovery || recovery.cap) && now >= next_raise && duty < cap) {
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
            if (sweep.best) cancel_sweep(now, reason);
            burst = ceiling;
            reduction = reason;
            trial.reset(now, burst == 8 ? 30 : 10);
            slow_scans = 0;
            next_grow = now + seconds(5);
        } else if (fresh && !trial.probing && burst < ceiling && now >= next_grow && measured_count == burst &&
                   burst != 8 && !low16 && !recovery.cap && !waiting96 &&
                   (efficient || margin > 8 || measured_ms <= budget_ms * 0.85)) {
            // Increase only one control per scan, retaining any duty cut.
            if (duty > before_duty) duty = before_duty;
            next_raise = now + seconds(1);
            burst = larger(burst);
            trial.reset(now);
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
    void record_batch(Clock::time_point start, Clock::time_point end, double verify_sec, unsigned count, bool complete = true, double gpu = 0)
    {
        const unsigned expected = tuned && tuned < burst ? tuned : burst;
        const unsigned full = complete && scanned && count == expected ? count : 0;
        low96.sample(history, start, full, duty);
        history.record(start, full, duty, gpu);
        if (recovery.cap) recovery.hashes += count;
        if (!complete) count = 0;
        if (!count) sweep.primed = false;
        batch_start = start;
        busy = std::chrono::duration<double>(end - start).count() - verify_sec;
        // The first call includes allocation, self-test and autotune setup.
        last_scan_duty = duty;
        last_batch = count;
        measured_count = scanned && busy > 0 ? count : 0;
        measured_ms = busy * 1000;
        if (sweep.candidate == 96)
            pending96.record(end, measured_count, duty, measured_ms);
        scanned = true;
        if (busy > 0.5) busy = 0.5;
    }

    // Use the most recent temperature, even if the last batch ran at 100%.
    Clock::time_point next_scan() const
    {
        if (duty <= 0 || duty >= 100 || busy <= 0) return batch_start;
        // A higher target must not shorten the preceding low-duty interval.
        const int pacing = last_batch == 96 && last_scan_duty >= 3 && last_scan_duty <= 5 &&
                           duty > last_scan_duty ? last_scan_duty : duty;
        return batch_start + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(busy * 100 / pacing));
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
    double verification = 0, gpu = 0, report_gpu = 0, report_elapsed = 0;

    void format_duty(char *out, size_t size, Clock::time_point now, bool session) const
    {
        const double wall = elapsed(now) - (session ? 0 : report_elapsed);
        const double work = gpu - (session ? 0 : report_gpu);
        snprintf(out, size, "MercaHash actual duty %.2f%% (CUDA %.2f s / %.2f s, %s)",
                 wall > 0 ? 100 * work / wall : 0, work, wall, session ? "session" : "interval");
    }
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

    void add(uint32_t count, unsigned shares, double verify_sec, double gpu_sec = 0)
    {
        hashes += count;
        total += count;
        found += shares;
        verification += verify_sec;
        gpu += gpu_sec;
    }
};
} // namespace mh_runtime

// Caller holds stats_lock. Zero-hash cooling intervals still contribute time.
void stats_mercahash_window(int thr, uint32_t hashes, double seconds, uint8_t found, uint32_t height);
extern "C" unsigned mercahash_tuned_batch(int thr);
extern "C" double mercahash_gpu_seconds(int thr);
extern "C" double mercahash_verify_seconds(int thr);
