// Link this host-only regression test with core/stats.cpp.
#include "mercahash_runtime.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include "miner.h"
#include "algos.h"
#ifdef NDEBUG
#error This test requires assertions
#endif

volatile sha_algos opt_algo = ALGO_MERCAHASH;
int opt_n_threads = 1, opt_statsavg = 30;
volatile int cur_pooln = 0;
bool opt_debug = false;
short device_map[MAX_GPUS] = {};
pool_infos pools[MAX_POOLS] = {};
double net_diff = 0, stratum_diff = 0;
uint64_t global_hashrate = 685;
void applog(int, const char *, ...) {}

int main()
{
    using namespace mh_runtime;
    using namespace std::chrono;
    const Clock::time_point zero{};
    // Exercise the real startup ramp before testing steady-state limits.
    auto ramp = [&](Thermal &card) {
        card.update(65, 78, 0, zero - seconds(40));
        assert(card.duty == 40 && card.batch_cap() == 16);
        for (int i = 1; i <= 40; ++i) {
            const auto now = zero - seconds(40 - i);
            const int prior = card.duty;
            const unsigned batch = card.batch_cap();
            card.record_batch(now - milliseconds(90), now, 0, batch > 96 ? 96 : batch);
            card.update(65, 78, 0, now);
            assert(card.duty <= prior + 5);
            if (card.batch_cap() > batch) {
                assert(card.batch_cap() == Thermal::larger(batch));
                assert(card.duty <= prior);
            }
            if (i == 1) assert(card.duty == 40);
            if (i < 3) assert(card.batch_cap() == 16);
            if (i == 3) assert(card.batch_cap() == 24);
            if (i == 8) assert(card.batch_cap() == 32);
        }
        assert(card.duty == 100 && card.batch_cap() == UINT32_MAX);
    };
    Thermal t;
    ramp(t);
    assert(t.duty == 100);
    t.update(70, 78, 0, zero);
    assert(t.duty == 95);
    t.update(74, 78, 0, zero);
    assert(t.duty == 80);
    t.record_batch(zero, zero + milliseconds(190), 0.030, 96);
    assert(std::abs(duration<double>(t.next_scan() - zero).count() - 0.2) < 1e-6);
    t.update(75, 78, 0, zero);
    assert(t.duty == 65 && t.last_nonce(0, 95) == 31);
    t.update(76, 78, 0, zero);
    assert(t.duty == 50 && t.last_nonce(0, 95) == 31);
    t.update(77, 78, 0, zero);
    assert(t.duty == 20 && t.last_nonce(0, 95) == 15);
    t.update(78, 78, 0, zero);
    assert(t.cooling && !t.duty && !t.batch_cap());
    t.update(0, 78, 0, zero);
    assert(t.missing && !t.duty);
    t.update(76, 78, 0, zero);
    assert(t.cooling && !t.duty);
    t.update(72, 78, 0, zero);
    assert(!t.cooling && t.duty == 15 && t.batch_cap() == 16);
    t.update(73, 78, 0, zero + milliseconds(1999));
    assert(t.duty == 15 && t.batch_cap() == 16);
    // No recovery on a timer alone. Five seconds of completed, fast
    // batches with thermal headroom allow exactly one tier of growth.
    for (int i = 2; i <= 5; ++i) {
        const auto now = zero + seconds(i);
        t.record_batch(now - milliseconds(40), now, 0, 16);
        t.update(73, 78, 0, now);
        assert(t.batch_cap() == (i < 5 ? 16u : 24u));
    }
    assert(t.duty == 15);
    t.update(73, 78, 0, zero + seconds(5));
    assert(t.batch_cap() == 24);
    t.update(73, 78, 0, zero + seconds(20));
    assert(t.batch_cap() == 24);

    // Allocation and CPU verification must not look like a slow GPU.
    Thermal timing;
    ramp(timing);
    timing.scanned = false;
    timing.record_batch(zero, zero + milliseconds(400), 0, 96);
    timing.update(73, 78, 0, zero + milliseconds(400));
    assert(timing.batch_cap() == UINT32_MAX);
    timing.record_batch(zero + milliseconds(400), zero + milliseconds(540), 0.05, 96);
    timing.update(73, 78, 0, zero + milliseconds(540));
    assert(timing.batch_cap() == UINT32_MAX);
    timing.record_batch(zero + milliseconds(540), zero + milliseconds(710), 0, 96);
    timing.update(73, 78, 0, zero + milliseconds(710));
    assert(timing.batch_cap() == 64);
    timing.update(73, 78, 0, zero + milliseconds(720));
    assert(timing.batch_cap() == 64);
    timing.record_batch(zero + milliseconds(730), zero + milliseconds(900), 0, 64);
    timing.update(73, 78, 0, zero + milliseconds(900));
    assert(timing.batch_cap() == 48);

    // The last few cycles in the 1050 Ti log ran for 9 seconds, then
    // cooled for 35 seconds. Remember the trip across the entire pause.
    Thermal cycles;
    ramp(cycles);
    for (int i = 0; i < 5; ++i) {
        auto trip = zero + seconds(1 + i*44);
        cycles.update(78, 78, 0, trip);
        assert(cycles.cooling && !cycles.duty);
        cycles.update(76, 78, 0, trip + seconds(34));
        assert(cycles.cooling && !cycles.duty);
        cycles.update(72, 78, 0, trip + seconds(35));
        assert(cycles.duty == (i == 0 ? 40 : i == 1 ? 30 : i == 2 ? 20 : 15));
        assert(cycles.batch_cap() == (i == 0 ? 16u : 8u));
        for (int j = 36; j < 44; ++j) {
            cycles.update(76, 78, 0, trip + seconds(j));
            assert(cycles.batch_cap() <= 16 && cycles.duty <= cycles.learned);
        }
    }
    for (int i = 221; i < 320; ++i) {
        const auto now = zero + seconds(i);
        cycles.record_batch(now - milliseconds(45), now, 0,
                            cycles.batch_cap() > 96 ? 96 : cycles.batch_cap());
        cycles.update(69, 78, 0, now);
    }
    assert(cycles.duty == 100 && cycles.batch_cap() == UINT32_MAX);

    // A rise of two degrees in a second cuts duty even before the limit.
    Thermal trend;
    ramp(trend);
    trend.update(72, 78, 0, zero + milliseconds(900));
    trend.update(70, 78, 0, zero + seconds(1));
    assert(trend.duty == 85);
    trend.update(77, 78, 0, zero + seconds(5));
    assert(trend.duty <= 30);
    trend.update(77, 78, 0, zero + seconds(6));
    trend.update(76, 78, 0, zero + seconds(9));
    trend.update(77, 78, 0, zero + seconds(10));
    assert(trend.learned <= 25);

    Thermal warm;
    warm.update(74, 78, 0, zero);
    assert(warm.duty == 40 && warm.batch_cap() == 16);
    warm.update(0, 78, 0, zero);
    assert(!warm.duty && warm.missing);
    warm.update(72, 78, 0, zero + seconds(1));
    assert(warm.duty == 40);
    warm.update(76, 76, 70, zero + seconds(2));
    warm.update(71, 76, 70, zero + seconds(3));
    assert(!warm.duty);
    warm.update(70, 76, 70, zero + seconds(4));
    assert(warm.duty && warm.duty <= 40);
    warm.update(0, 0, 0, zero);
    assert(warm.duty == 100 && !warm.missing);

    const int trace[] = {83, 74, 81, 74, 82, 74, 81, 73, 81, 73, 81, 72};
    Thermal bursts;
    uint32_t first = 0;
    for (unsigned i = 0; i < sizeof(trace)/sizeof(trace[0]); ++i) {
        bursts.update(trace[i], 78, 75, zero + seconds(i));
        if (i % 2 == 0) assert(bursts.cooling && bursts.duty == 0);
        else {
            assert(!bursts.cooling && bursts.duty <= 40);
            const auto last = bursts.last_nonce(first, first + 95);
            assert(last == first + (i == 1 ? 15 : 7));
            first = last + 1;
        }
    }
    assert(first == 56);
    assert(bursts.last_nonce(UINT32_MAX-2, UINT32_MAX) == UINT32_MAX);
    assert(bursts.last_nonce(19, 19) == 19);
    bursts.update(75, 78, 75, zero + seconds(30));
    assert(bursts.batch_cap() == 8);
    bursts.update(75, 78, 75, zero + seconds(30));
    assert(bursts.batch_cap() == 8);

    // GTX 1050 Ti trace: eight hashes in 84 ms at 76 C, 15% duty.
    // Three efficient 16-hash probes must precede any duty increase.
    Thermal hot;
    hot.update(76, 78, 0, zero);
    hot.learned = hot.duty = 15;
    hot.learned_burst = hot.burst = 8;
    auto scan = [&](Thermal &card, int sec, int ms, int temp) {
        auto now = zero + seconds(sec);
        card.record_batch(now - milliseconds(ms), now, 0, card.batch_cap());
        card.update(temp, 78, 0, now);
    };
    for (int i = 1; i < 10; ++i) {
        scan(hot, i, 84, 76);
        assert(hot.batch_cap() == 8 && hot.duty == 15);
    }
    scan(hot, 10, 84, 76);
    assert(hot.trial.probing && hot.batch_cap() == 16 && hot.duty == 15);
    // V7 repeatedly abandoned the first 16-hash scan at 77 C. Include
    // idle polls and the full 10% duty period in the measured rate.
    Thermal heat_soaked;
    heat_soaked.update(76, 78, 0, zero);
    heat_soaked.learned = heat_soaked.duty = 15;
    heat_soaked.learned_burst = heat_soaked.burst = 8;
    for (int i = 1; i <= 18; ++i) {
        auto end = zero + milliseconds(560 * i);
        heat_soaked.record_batch(end - milliseconds(84), end, 0, 8);
        heat_soaked.update(76, 78, 0, end);
    }
    assert(heat_soaked.trial.probing && heat_soaked.batch_cap() == 16);
    auto tick = zero + milliseconds(560 * 18);
    for (int i = 0; i < 40; ++i) {
        for (int j = 1; j <= 4; ++j)
            heat_soaked.update(77, 78, 0, tick + milliseconds(200 * j));
        tick += milliseconds(870);
        heat_soaked.record_batch(tick - milliseconds(87), tick, 0, 16);
        heat_soaked.update(77, 78, 0, tick);
        assert(heat_soaked.batch_cap() == 16 && heat_soaked.duty == 10);
        if (i == 2) assert(heat_soaked.trial.accepted);
    }
    heat_soaked.update(78, 78, 0, tick + seconds(1));
    assert(heat_soaked.cooling && !heat_soaked.batch_cap());
    heat_soaked.update(72, 78, 0, tick + seconds(3));
    assert(heat_soaked.batch_cap() == 16 && heat_soaked.duty == 10);
    heat_soaked.record_batch(tick + seconds(4), tick + milliseconds(4087), 0, 16);
    heat_soaked.update(78, 78, 0, tick + seconds(5));
    assert(heat_soaked.cooling && !heat_soaked.batch_cap());
    heat_soaked.update(72, 78, 0, tick + seconds(7));
    assert(heat_soaked.batch_cap() == 16 && heat_soaked.duty == 9);
    Thermal repeated = heat_soaked;
    for (int i = 0; i < 3; ++i) {
        auto end = tick + seconds(9 + i * 4);
        repeated.record_batch(end - milliseconds(87), end, 0, 16);
        repeated.update(78, 78, 0, end);
        assert(repeated.cooling && repeated.batch_cap() == 0);
        repeated.update(76, 78, 0, end + seconds(1));
        assert(repeated.cooling && !repeated.duty);
        repeated.update(72, 78, 0, end + seconds(2));
        assert(repeated.duty == (i == 0 ? 8 : 7));
        assert(repeated.batch_cap() == (i < 2 ? 16u : 8u));
    }
    // The guard counts cooling against throughput and does not raise
    // duty on a short cool reading or a timer without completed work.
    Thermal steady = heat_soaked;
    for (int i = 8; i <= 61; ++i) {
        auto end = tick + seconds(i);
        steady.record_batch(end - milliseconds(87), end, 0, 16);
        steady.update(76, 78, 0, end);
        assert(steady.duty == 9 && steady.batch_cap() == 16);
    }
    assert(std::abs(steady.recovery.rate - (55 * 16 / 60.0)) < 1e-6);
    for (int i = 62; i <= 121; ++i) {
        auto end = tick + seconds(i);
        steady.record_batch(end - milliseconds(87), end, 0, 16);
        steady.update(76, 78, 0, end);
    }
    assert(steady.recovery.cap == 10 && steady.duty == 10);
    for (int i = 123; i <= 181; i += 2) {
        auto end = tick + seconds(i);
        steady.record_batch(end - milliseconds(87), end, 0, 16);
        steady.update(76, 78, 0, end);
    }
    assert(steady.duty == 9 && steady.recovery.rate == 8);
    for (int i = 182; i <= 240; ++i) {
        auto end = tick + seconds(i);
        steady.record_batch(end - milliseconds(87), end, 0, steady.batch_cap());
        steady.update(65, 78, 0, end);
    }
    assert(!steady.recovery.cap && steady.batch_cap() == UINT32_MAX);
    // One cool sample at the review boundary must not release the cap.
    HeatRecovery brief;
    brief.trip(zero);
    for (int i = 1; i <= 60; ++i)
        brief.update(zero + seconds(i), i == 60 ? 3 : 2, false, true);
    assert(brief.cap == 10);
    for (int i = 61; i <= 120; ++i)
        brief.update(zero + seconds(i), 3, false, true);
    assert(!brief.cap);
    Thermal floor = heat_soaked;
    floor.recovery.cap = floor.duty = 7;
    floor.record_batch(tick, tick + milliseconds(87), 0, 16);
    assert(duration_cast<milliseconds>(floor.next_scan() - tick).count() == 1242);
    floor.update(0, 78, 0, tick + seconds(8));
    assert(!floor.duty && floor.missing);
    floor.update(76, 78, 0, tick + seconds(9));
    assert(floor.duty == 7 && floor.batch_cap() == 16);
    floor.update(78, 78, 0, tick + seconds(10));
    assert(!floor.duty && floor.cooling);

    Thermal low;
    low.update(75, 78, 0, zero);
    low.learned = low.duty = 15;
    for (int i = 1; i <= 10; ++i) scan(low, i, 89, 75);
    assert(low.trial.probing && low.batch_cap() == 24 && low.duty <= 15);
    Thermal lost = low;
    scan(lost, 11, 90, 76);
    assert(lost.batch_cap() == 16 && lost.reduction);
    for (int i = 11; i <= 13; ++i) scan(low, i, 90, 75);
    assert(low.trial.accepted && low.batch_cap() == 24);

    Thermal slow = hot, spike = hot, missing = hot;
    for (int i = 11; i <= 18; ++i) {
        scan(hot, i, 90, 76);
        assert(hot.batch_cap() == 16 && hot.duty == (i < 18 ? 15 : 20));
    }
    assert(hot.trial.accepted);
    scan(hot, 19, 90, 77);
    assert(hot.batch_cap() == 16 && hot.duty == 10);
    scan(slow, 11, 101, 76);
    assert(!slow.trial.probing && slow.batch_cap() == 8);
    for (int i = 12; i < 41; ++i) {
        scan(slow, i, 84, 76);
        assert(slow.batch_cap() == 8);
    }
    scan(spike, 11, 84, 78);
    assert(spike.cooling && !spike.batch_cap() && !spike.duty);
    scan(missing, 11, 84, 0);
    assert(missing.missing && !missing.batch_cap());
    SmallBatchTrial inefficient;
    unsigned size = 8;
    for (int i = 0; i < 4; ++i) inefficient.sample(zero + milliseconds(300*i), 8, 45, size);
    assert(size == 16);
    for (int i = 0; i < 3; ++i) inefficient.sample(zero + milliseconds(1500+600*i), 16, 90, size);
    assert(size == 8 && !inefficient.accepted);

    // V5 log: 16/24/32 scans cost 89-93 ms. Keep parallelism at
    // 74-76 C and reduce duty first, including across idle rechecks.
    Thermal pascal;
    pascal.update(75, 78, 0, zero);
    for (int i = 1; i <= 20; ++i) {
        int ms = pascal.batch_cap() == 16 ? 89 : pascal.batch_cap() == 24 ? 90 : 92;
        scan(pascal, i, ms, 75);
        assert(pascal.batch_cap() >= 16 && pascal.batch_cap() <= 32);
        if (i == 2) assert(pascal.duty_first && pascal.duty < 55 && pascal.batch_cap() == 16);
    }
    assert(pascal.batch_cap() == 32);
    for (int i = 21; i <= 80; ++i) {
        scan(pascal, i, 92, i % 2 ? 74 : 76);
        assert(pascal.batch_cap() == 32 && pascal.duty <= 50);
    }
    Thermal over = pascal;
    scan(over, 81, 115, 76);
    assert(over.batch_cap() == 32 && !over.reduction);
    for (int i = 0; i < 5; ++i)
        over.update(76, 78, 0, zero + seconds(81) + milliseconds(i*100));
    assert(over.slow_scans == 1 && over.batch_cap() == 32);
    scan(over, 82, 92, 76);
    assert(over.slow_scans == 0);
    for (int i = 83; i <= 86; ++i) {
        scan(over, i, 115, 76);
        assert(over.batch_cap() == (i < 86 ? 32u : 24u));
    }
    assert(over.reduction && strstr(over.reduction, "after duty"));
    scan(over, 87, 160, 75);
    assert(over.batch_cap() == 16 && strstr(over.reduction, "150 ms"));
    scan(pascal, 81, 92, 77);
    assert(pascal.batch_cap() == 16 && pascal.duty <= 30 && pascal.reduction);
    scan(pascal, 82, 92, 78);
    assert(pascal.cooling && !pascal.duty && !pascal.batch_cap());
    assert(!strcmp(pascal.reduction, "thermal limit"));
    pascal.update(76, 78, 0, zero + seconds(83));
    assert(pascal.cooling);
    pascal.update(72, 78, 0, zero + seconds(84));
    assert(!pascal.cooling && pascal.batch_cap() <= 16);

    // Reproduce the V6 32 -> 16 -> 8 failure at 77 C: ordinary 89 ms
    // scans should stay at 16, even at the minimum duty.
    Thermal trace77;
    trace77.update(72, 78, 0, zero);
    for (int i = 1; i <= 9; ++i) scan(trace77, i, 90, 72);
    assert(trace77.batch_cap() == 32);
    for (int i = 10; i <= 90; ++i) {
        scan(trace77, i, 89, i % 3 ? 77 : 76);
        assert(trace77.batch_cap() == 16 && trace77.duty <= 20);
    }
    assert(trace77.duty == 10);
    Thermal stalled = trace77;
    for (int i = 91; i <= 94; ++i) scan(stalled, i, 110, 77);
    assert(stalled.batch_cap() == 8 && stalled.reduction);
    scan(trace77, 91, 89, 78);
    assert(trace77.cooling && !trace77.batch_cap() && !trace77.duty);
    Thermal hot_start;
    hot_start.update(77, 78, 0, zero);
    assert(hot_start.duty == 20 && hot_start.batch_cap() == 16);
    hot_start.update(78, 78, 0, zero + milliseconds(100));
    assert(!hot_start.duty && hot_start.cooling);

    // V10: use real completion intervals. The first scan at each new
    // size includes idle from the previous size and must not bias the rate.
    auto compare = [&](unsigned tuned, int last_period) {
        Thermal card;
        card.tuned = tuned;
        card.update(65, 78, 0, zero);
        auto now = zero;
        for (unsigned n : {16u, 32u, 64u, 96u}) {
            if (n > tuned) break;
            for (int i = 0; i < (n == 16 ? 5 : 4); ++i) {
                assert(card.batch_cap() == n && card.duty == 15);
                now += milliseconds(n == 96 && i ? last_period : 250);
                card.record_batch(now - milliseconds(95), now, 0, n);
                card.update(65, 78, 0, now);
            }
            assert(card.sweep.reported == n);
        }
        assert(!card.sweep.candidate);
        return card;
    };
    Thermal wide = compare(96, 300);
    assert(wide.batch_cap() == 96 && wide.sweep.best_rate == 320);
    Thermal slower = compare(96, 400);
    assert(slower.batch_cap() == 64 && slower.sweep.best_rate == 256);
    assert(compare(64, 250).batch_cap() == 64);
    assert(compare(32, 250).batch_cap() == 32);
    // Keep the measured winner while reducing duty, then yield to the
    // absolute temperature thresholds even during a comparison.
    static_assert(Thermal::default_limit() == 80, "V16 default pause");
    for (unsigned size : {16u, 32u, 64u, 96u}) {
        assert(wide.history.get(size).trial_rate > 0);
        assert(wide.history.get(size).trial_duty == 15);
    }
    // A calibrated 96 winner gets three full intervals at each low duty.
    Thermal probe96 = wide;
    auto time96 = zero + milliseconds(4400);
    probe96.update(65, 80, 0, time96);
    assert(probe96.low96.active && probe96.duty == 3);
    Thermal aborted = probe96;
    aborted.update(80, 80, 0, time96 + milliseconds(100));
    assert(aborted.cooling && !aborted.low96.active && aborted.low96.reason && !aborted.duty);
    Thermal missing96 = probe96;
    missing96.update(0, 80, 0, time96 + milliseconds(100));
    assert(!missing96.duty && !missing96.low96.active && missing96.low96.reason);
    Thermal short_run = probe96;
    short_run.record_batch(time96, time96 + milliseconds(120), 0, 96, false);
    assert(!short_run.low96.intervals);
    for (int d = 3; d <= 5; ++d) {
        for (int j = 0; j < 4; ++j) {
            assert(probe96.duty == d && probe96.batch_cap() == 96);
            auto end = time96 + milliseconds(120);
            probe96.record_batch(time96, end, 0, 96, true, 0.12);
            probe96.update(65, 80, 0, end);
            assert(probe96.low96.reported == (j == 3 ? d : 0));
            if (j == 3) assert(std::abs(probe96.low96.rate - 8.0 * d) < 0.001);
            auto next = probe96.next_scan();
            assert(std::abs(duration<double>(next - time96).count() - 12.0 / d) < 0.001);
            for (auto poll = end + milliseconds(200); poll < next; poll += milliseconds(200))
                probe96.update(65, 80, 0, poll);
            time96 = next;
        }
    }
    assert(!probe96.low96.active && probe96.low96.target == 6 && probe96.duty == 5);
    probe96.history.record(time96, 0);
    for (int d = 3; d <= 5; ++d) {
        const auto &pair = probe96.history.by_duty[12][d];
        assert(pair.hashes == 384 && std::abs(100 * pair.gpu / pair.seconds - d) < 0.001);
    }
    Meter utilization;
    char duty_text[160];
    utilization.begin(zero);
    utilization.add(96, 0, 0.03, 0.12);
    utilization.format_duty(duty_text, sizeof(duty_text), zero + seconds(4), true);
    assert(strstr(duty_text, "actual duty 3.00%"));
    utilization.report_gpu = 0.12;
    utilization.report_elapsed = 4;
    utilization.format_duty(duty_text, sizeof(duty_text), zero + seconds(8), false);
    assert(strstr(duty_text, "actual duty 0.00%"));
    Thermal warm96trial = wide;
    warm96trial.update(76, 80, 0, zero + milliseconds(4400));
    assert(warm96trial.low96.active && warm96trial.batch_cap() == 96 && warm96trial.duty == 3);
    warm96trial.update(77, 80, 0, zero + milliseconds(4500));
    assert(warm96trial.low96.reason && !warm96trial.low96.active && warm96trial.batch_cap() == 64);
    Thermal same_rate = wide;
    auto &medium = same_rate.history.by_duty[4][3];
    auto &large = same_rate.history.by_duty[8][3];
    medium.hashes = 96;
    large.hashes = 192;
    medium.seconds = 6;
    large.seconds = 15;
    assert(!same_rate.history.can_raise(32, 64, zero + seconds(6), 3));
    large.seconds = 9;
    assert(same_rate.history.can_raise(32, 64, zero + seconds(6), 3));
    Thermal cooling_trend;
    cooling_trend.restart_window(zero, 76);
    for (int i = 1; i <= 30; ++i)
        assert(cooling_trend.steady(zero + seconds(i), 76 - i / 10, false) == (i == 30));
    Thermal jump = wide;
    jump.update(79, 80, 0, zero + milliseconds(4450));
    assert(jump.batch_cap() == 16 && jump.duty <= 7);
    wide.update(74, 80, 0, zero + milliseconds(4400));
    assert(wide.batch_cap() == 96 && wide.duty == 3);
    wide.update(76, 80, 0, zero + milliseconds(4450));
    assert(wide.batch_cap() == 96 && wide.duty == 3);
    wide.update(77, 80, 0, zero + milliseconds(4550));
    assert(wide.batch_cap() == 64 && wide.duty <= 4);
    wide.update(78, 80, 0, zero + milliseconds(4650));
    assert(wide.batch_cap() == 32 && wide.duty == 3);
    wide.update(79, 80, 0, zero + milliseconds(4750));
    assert(wide.batch_cap() == 16 && wide.duty == 3);
    wide.update(80, 80, 0, zero + milliseconds(4850));
    assert(!wide.duty && wide.cooling && wide.resume_at == 72);
    wide.update(73, 80, 0, zero + seconds(20));
    assert(wide.cooling);
    wide.update(72, 80, 0, zero + seconds(30));
    assert(wide.batch_cap() == 16 && wide.history.get(96).trial_rate == 320);
    for (int i = 31; i <= 120; ++i) {
        auto end = zero + seconds(i);
        wide.record_batch(end - milliseconds(95), end, 0, wide.batch_cap());
        wide.update(72, 80, 0, end);
        assert(wide.batch_cap() == (i < 60 ? 16u : i < 90 ? 32u : i < 120 ? 64u : 96u));
    }
    // A two-degree excursion or a missed poll invalidates the whole window.
    for (bool gap : {false, true}) {
        Thermal fluctuating = jump;
        for (int i = 5; i <= 65; ++i) {
            if (gap && (i == 32 || i == 33)) continue;
            auto end = zero + seconds(i);
            fluctuating.record_batch(end - milliseconds(95), end, 0, fluctuating.batch_cap());
            fluctuating.update(!gap && i == 34 ? 70 : 72, 80, 0, end);
            if (i < (gap ? 64 : 65)) assert(fluctuating.batch_cap() == 16);
        }
        assert(fluctuating.batch_cap() == 32);
    }
    Thermal emergency = jump;
    emergency.record_batch(zero + seconds(5), zero + milliseconds(5090), 0, 16);
    emergency.update(80, 80, 0, zero + seconds(6));
    assert(emergency.cooling && emergency.emergency && !emergency.duty);
    emergency.update(72, 80, 0, zero + seconds(10));
    for (int i = 11; i <= 40; ++i) {
        assert(emergency.batch_cap() == 8 && emergency.duty == 3);
        auto end = zero + seconds(i);
        emergency.record_batch(end - milliseconds(90), end, 0, 8);
        emergency.update(72, 80, 0, end);
    }
    assert(!emergency.emergency && emergency.batch_cap() == 16);
    BatchHistory split;
    split.record(zero, 96, 10);
    split.record(zero + seconds(2), 96, 8);
    split.record(zero + seconds(5), 0);
    assert(split.totals[12].seconds == 5 && split.by_duty[12][10].seconds == 2);
    assert(split.by_duty[12][8].seconds == 3 && split.by_duty[12][8].hashes == 96);
    BatchHistory stats;
    for (int i = 0; i <= 6; ++i) stats.record(zero + seconds(i), 32);
    for (int i = 7; i <= 10; ++i) stats.record(zero + seconds(i), 64);
    stats.record(zero + seconds(50), 32);
    assert(stats.get(32).rate() == 32 && stats.get(64).rate() < 6);
    assert(!stats.can_raise(32, 64, zero + seconds(60)));
    assert(stats.can_raise(32, 64, zero + seconds(110)));
    for (unsigned size : {8u, 16u, 24u, 32u, 48u, 64u, 96u, 120u})
        stats.record(zero + seconds(200 + size), size);
    stats.record(zero + seconds(321), 0);
    for (unsigned size : {8u, 16u, 24u, 32u, 48u, 64u, 96u, 120u})
        assert(stats.get(size).samples > 0);
    Thermal probing;
    probing.tuned = 96;
    probing.update(70, 78, 0, zero);
    for (int i = 1; i <= 9; ++i) scan(probing, i, 90, 70);
    assert(probing.sweep.candidate == 64);
    Thermal paused = probing, no_sensor = probing, stalled_probe = probing;
    scan(paused, 10, 95, 78);
    assert(!paused.sweep.candidate && !paused.duty && paused.cooling);
    scan(no_sensor, 10, 95, 0);
    assert(!no_sensor.sweep.candidate && no_sensor.missing && !no_sensor.duty);
    scan(stalled_probe, 10, 155, 70);
    assert(!stalled_probe.sweep.candidate && stalled_probe.batch_cap() < 64);
    scan(probing, 10, 95, 77);
    assert(!probing.sweep.candidate && probing.batch_cap() == 16);
    assert(probing.last_nonce(100, 103) == 103);

    Thermal late;
    ramp(late);
    late.tuned = 96;
    late.record_batch(zero, zero + milliseconds(120), 0, 96);
    late.update(65, 78, 0, zero + milliseconds(120));
    assert(late.batch_cap() == 16 && late.duty == 15 && late.sweep.candidate == 16);
    // Sensor polls and short tails must not be treated as full scans.
    late.update(65, 78, 0, zero + milliseconds(140));
    assert(!late.sweep.primed);
    late.record_batch(zero + milliseconds(300), zero + milliseconds(395), 0, 9);
    late.update(65, 78, 0, zero + milliseconds(395));
    assert(!late.sweep.primed);
    Thermal hot_wide = heat_soaked;
    hot_wide.tuned = 96;
    for (int i = 8; i <= 49; ++i) {
        const auto end = tick + seconds(i);
        hot_wide.record_batch(end - milliseconds(90), end, 0, hot_wide.batch_cap());
        hot_wide.update(76, 78, 0, end);
        assert(hot_wide.duty > 0 && hot_wide.duty <= 9);
        if (i < 35) assert(!hot_wide.sweep.candidate && hot_wide.batch_cap() == 16);
    }
    assert(!hot_wide.sweep.candidate && hot_wide.batch_cap() <= 32);
    hot_wide.update(78, 78, 0, tick + seconds(50));
    assert(hot_wide.cooling && !hot_wide.batch_cap() && hot_wide.recovery.cap == 8);

    // V11 keeps the self-test small and starts the measured work at 96.
    Thermal early;
    early.startup_armed = true;
    early.update(59, 78, 0, zero);
    assert(early.batch_cap() == 16);
    early.record_batch(zero, zero + milliseconds(330), 0, 16);
    early.tuned = 96;
    Thermal capped = early, too_hot = early;
    capped.tuned = 64;
    capped.update(63, 78, 0, zero + milliseconds(330));
    assert(capped.cancel_reason && capped.batch_cap() == 16 && !capped.startup_armed);
    too_hot.update(74, 78, 0, zero + milliseconds(330));
    assert(too_hot.cancel_reason && too_hot.batch_cap() <= 16);
    early.update(63, 78, 0, zero + milliseconds(330));
    assert(early.sweep.candidate == 96 && early.duty == 10);
    assert(early.last_nonce(100, 120) == 120);
    Thermal warm_start = early;
    warm_start.update(72, 78, 0, zero + milliseconds(600));
    assert(warm_start.cancel_reason && warm_start.batch_cap() == 96 && warm_start.duty == 3);
    Thermal stop96 = early, warm96 = early, gap96 = early, lost96 = early;
    stop96.update(78, 78, 0, zero + seconds(1));
    assert(stop96.cooling && !stop96.duty && !strcmp(stop96.cancel_reason, "thermal limit"));
    warm96.update(77, 78, 0, zero + milliseconds(600));
    assert(warm96.batch_cap() == 16 && warm96.cancel_reason && !warm96.sweep.candidate);
    gap96.update(63, 78, 0, zero + seconds(3));
    assert(gap96.batch_cap() == 16 && strstr(gap96.cancel_reason, "sensor gap"));
    lost96.update(0, 78, 0, zero + seconds(1));
    assert(!lost96.duty && lost96.cancel_reason && !lost96.sweep.candidate);
    for (int last : {1000, 1600}) {
        Thermal run = early;
        auto end = zero + milliseconds(330);
        for (unsigned n : {96u, 16u, 32u, 64u}) {
            for (int j = 0; j < 4; ++j) {
                assert(run.batch_cap() == n && run.duty == 10);
                end += milliseconds(n == 96 ? last : 1000);
                run.record_batch(end - milliseconds(90), end, 0, n);
                run.update(63, 78, 0, end);
            }
            assert(run.sweep.reported == n);
        }
        assert(!run.sweep.candidate && run.batch_cap() == (last == 1000 ? 96u : 64u));
    }

    // V11 log: 96, 16 and 32 completed. A rapid rise at 70 C
    // cancelled 64. Never count a partial result as a completed rate.
    Thermal interrupted = early;
    for (int i = 1; i <= 12; ++i) {
        assert(interrupted.testing_batch());
        scan(interrupted, i, i <= 4 ? 120 : 90, 68);
    }
    assert(interrupted.sweep.candidate == 64 && interrupted.wide.preferred);
    assert(interrupted.wide.rate == 96 && interrupted.wide.duty == 10);
    Thermal tripped = interrupted;
    scan(interrupted, 13, 104, 70);
    assert(interrupted.cancel_reason && !interrupted.testing_batch());
    assert(interrupted.wide.preferred && interrupted.batch_cap() == 16);
    for (int i = 14; i <= 110; ++i) {
        scan(interrupted, i, 90, 70);
        if (i < 43) assert(interrupted.batch_cap() == 16);
    }
    assert(interrupted.batch_cap() == 96 && interrupted.duty <= 15);
    assert(interrupted.sweep.best_rate == 96);
    const int before_heat = interrupted.duty;
    scan(interrupted, 111, 120, 72);
    assert(interrupted.batch_cap() == 96 && interrupted.duty < before_heat);
    scan(interrupted, 112, 120, 76);
    assert(interrupted.batch_cap() == 32 && interrupted.duty <= 8);
    scan(interrupted, 113, 120, 77);
    assert(interrupted.batch_cap() == 16 && interrupted.wide.preferred);
    scan(interrupted, 114, 90, 78);
    assert(!interrupted.duty && interrupted.cooling);
    scan(tripped, 13, 104, 78);
    assert(!tripped.batch_cap() && tripped.wide.preferred && !tripped.testing_batch());
    tripped.update(72, 78, 0, zero + seconds(15));
    for (int i = 16; i < 45; ++i) {
        scan(tripped, i, 90, 75);
        assert(tripped.batch_cap() <= 16);
    }
    scan(tripped, 45, 90, 75);
    assert(tripped.batch_cap() <= 64 && tripped.duty <= 10);
    tripped.tuned = 64;
    scan(tripped, 46, 120, 75);
    assert(!tripped.wide.preferred && tripped.batch_cap() <= 64);
    assert(!stop96.wide.preferred && !slower.wide.preferred);
    Thermal slow96 = compare(96, 300);
    scan(slow96, 5, 160, 74);
    assert(!slow96.wide.preferred && slow96.batch_cap() < 96);
    // V12 trace: two completed scans including the one that tripped
    // the temperature trend. No setup time or post-trip idle enters H/s.
    Thermal partial = early;
    scan(partial, 1, 122, 64);
    auto second = zero + milliseconds(2250);
    partial.record_batch(second - milliseconds(122), second, 0, 96);
    partial.update(72, 78, 0, second);
    assert(partial.cancel_reason && partial.saved_partial && !partial.wide.preferred);
    assert(partial.partial96.scans == 2 && partial.partial96.intervals == 1);
    assert(std::abs(partial.partial96.rate() - 76.8) < 1e-6);
    assert(partial.retry96 && partial.batch_cap() == 16);
    for (int i = 3; i <= 36; ++i) scan(partial, i, 90, 70);
    assert(partial.sweep.candidate == 96 && partial.duty <= 10 && !partial.wide.preferred);
    for (int i = 37; i <= 40; ++i) scan(partial, i, 122, 70);
    assert(partial.wide.preferred && partial.wide.rate == 96 && !partial.partial96.scans);
    Thermal single = early;
    scan(single, 1, 120, 78);
    assert(single.cooling && single.saved_partial && !single.retry96);
    assert(single.partial96.scans == 1 && single.partial96.rate() == 0);
    assert(single.partial96.scan_ms == 120 && !single.wide.preferred);
    Thermal tail = early;
    tail.record_batch(zero, zero + milliseconds(122), 0, 96, false);
    tail.update(78, 78, 0, zero + seconds(1));
    assert(!tail.saved_partial && !tail.partial96.scans);
    single.update(75, 78, 0, zero + seconds(30));
    assert(single.cooling && !single.cooling_warning);
    single.update(76, 78, 0, zero + seconds(31));
    assert(single.cooling && single.cooling_warning);
    single.update(74, 78, 0, zero + seconds(90));
    assert(single.cooling && !single.cooling_warning);
    single.update(73, 78, 0, zero + seconds(91));
    assert(single.cooling && single.cooling_warning);
    single.update(72, 78, 0, zero + seconds(92));
    assert(!single.cooling && single.duty && !single.cooling_warning);
    single.update(78, 78, 0, zero + seconds(95));
    assert(single.cooling && single.cooling_warning && !single.duty);
    single.update(71, 78, 70, zero + seconds(96));
    assert(single.cooling);
    single.update(70, 78, 70, zero + seconds(97));
    assert(!single.cooling && single.duty);

    Rolling rates;
    char report[160];
    rates.record(zero + seconds(1), 600);
    rates.format(report, sizeof(report), zero + seconds(59), 59);
    assert(strstr(report, "1m --, 5m --, 10m --"));
    rates.record(zero + seconds(300), 1200);
    rates.record(zero + seconds(540), 1500);
    rates.record(zero + seconds(541), 1620);
    rates.record(zero + seconds(600), 1620);
    rates.format(report, sizeof(report), zero + seconds(600), 600);
    assert(strstr(report, "1m 2.00, 5m 1.40, 10m 2.70"));
    rates.record(zero + seconds(601), 1620);
    assert(rates.rate(zero + seconds(601), 60) == 0);
    assert(rates.rate(zero + seconds(601), 600) == 1.7);
    rates.record(zero + seconds(1300), 1620);
    assert(rates.samples.empty() && rates.rate(zero + seconds(1300), 600) == 0);
    rates.record(zero + seconds(1301), 1680);
    assert(rates.rate(zero + seconds(1301), 60) == 1);

    Meter meter;
    meter.begin(zero);
    meter.add(96, 0, 0);
    meter.add(96, 1, 0.03);
    meter.begin(zero + seconds(1));
    assert(meter.average(zero + seconds(2)) == 96);
    assert(meter.found == 1 && meter.verification == 0.03);

    // Timed summary includes an open pause and excludes missing readings.
    meter.observe(72, false, zero);
    meter.observe(78, true, zero + seconds(1));
    meter.observe(77, true, zero + seconds(2));
    meter.observe(0, true, zero + seconds(3));
    meter.observe(75, false, zero + seconds(4));
    meter.observe(78, true, zero + seconds(5));
    assert(meter.pauses == 2 && meter.cooling_seconds(zero + seconds(9)) == 7);
    assert(meter.valid_seconds == 4 && meter.degree_seconds == 302 && meter.peak_temp == 78);
    assert(meter.average(zero + seconds(600)) == 0.32);

    // Accepted shares use the same weighted speed as the GPU and API.
    stats_mercahash_window(0, 672, 1, 1, 1);
    stats_mercahash_window(0, 960, 2, 0, 1);
    assert(stats_get_speed(0, 562) == 544);
    stats_mercahash_window(0, 0, 1, 0, 1);
    assert(stats_get_speed(0, 562) == 408);
    opt_statsavg = 2;
    assert(stats_get_speed(0, 562) == 320);
    opt_statsavg = 1;
    assert(stats_get_speed(0, 562) == 0);
    stats_mercahash_window(0, 96, 1, 0, 1);
    assert(stats_get_speed(0, 562) == 96);
    stats_purge_all();
    opt_algo = ALGO_VERTHASH;
    stats_remember_speed(0, 96, 685, 0, 1);
    assert(stats_get_speed(0, 12) == 12);
    stats_remember_speed(0, 2000, 680, 0, 1);
    assert(stats_get_speed(0, 0) == 680);
    puts("MercaHash thermal, session and weighted stats checks passed");
}
