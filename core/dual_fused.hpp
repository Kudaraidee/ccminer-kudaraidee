#pragma once
#include "../cuda/dual_fused.h"
#include "dual_ratio.hpp"
unsigned dual_ratio = 0;

// One outstanding SHA3t range per device. A pending request may expire while
// Verthash has no job. Once claimed, its device buffer lives until completion.
struct FusedSlot {
    enum State { idle, pending, running, complete } state = idle;
    std::mutex lock;
    std::condition_variable changed;
    FusedJob job = {};
};
static FusedSlot fused_slots[MAX_GPUS];

unsigned fused_submit(int device, FusedJob job)
{
    auto &s = fused_slots[device];
    std::unique_lock<std::mutex> guard(s.lock);
    s.job = job;
    s.state = FusedSlot::pending;
    s.changed.notify_one();
    if (!s.changed.wait_for(guard, std::chrono::milliseconds(500),
                            [&]{ return s.state != FusedSlot::pending; })) {
        s.state = FusedSlot::idle;
        return 0;
    }
    s.changed.wait(guard, [&]{ return s.state == FusedSlot::complete; });
    s.state = FusedSlot::idle;
    return s.job.count;
}

FusedJob fused_take(int device, unsigned primary)
{
    auto &s = fused_slots[device];
    std::unique_lock<std::mutex> guard(s.lock);
    if (s.state != FusedSlot::pending &&
        !s.changed.wait_for(guard, std::chrono::microseconds(1800),
                            [&]{ return s.state == FusedSlot::pending; })) return {};
    s.state = FusedSlot::running;
    uint64_t cap = uint64_t(primary) * dual::fused_effective_ratio();
    if (s.job.count > cap) s.job.count = (unsigned)cap;
    return s.job;
}

extern "C" void fused_count(unsigned n);
void fused_done(int device)
{
    auto &s = fused_slots[device];
    std::lock_guard<std::mutex> guard(s.lock);
    fused_count(s.job.count);
    s.state = FusedSlot::complete;
    s.changed.notify_one();
}
