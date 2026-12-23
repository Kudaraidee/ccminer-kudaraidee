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
    t.update(75, 78, 0, zero);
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
        cycles.update(73, 78, 0, trip + seconds(35));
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
    Thermal slow = hot, spike = hot, missing = hot;
    for (int i = 11; i <= 18; ++i) {
        scan(hot, i, 90, 76);
        assert(hot.batch_cap() == 16 && hot.duty == (i < 18 ? 15 : 20));
    }
    assert(hot.trial.accepted);
    scan(hot, 19, 90, 77);
    assert(hot.batch_cap() == 16 && hot.duty == 15);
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
    for (int i = 0; i < 4; ++i) inefficient.sample(zero, 8, 45, size);
    assert(size == 16);
    for (int i = 0; i < 3; ++i) inefficient.sample(zero, 16, 90, size);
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
    pascal.update(75, 78, 0, zero + seconds(84));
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
    assert(trace77.duty == 15);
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
