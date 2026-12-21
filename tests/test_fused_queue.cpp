#include <mutex>
#include <condition_variable>
#include <thread>
#include <cassert>
#define MAX_GPUS 16
#include "../core/dual_fused.hpp"

static unsigned completed;
extern "C" void fused_count(unsigned n) { completed += n; }

int main()
{
    dual_ratio = 40;
    FusedJob request = {};
    request.first = 123;
    request.count = 100000;
    assert(fused_submit(0, request) == 0);
    assert(!fused_take(0, 512).count);
    for (unsigned n : {100000u, 1000u}) {
        request.count = n;
        unsigned actual = 0;
        std::thread worker([&]{ actual = fused_submit(0, request); });
        FusedJob job = {};
        for (int i = 0; i < 50 && !job.count; ++i) job = fused_take(0, 512);
        assert(job.first == request.first);
        assert(job.count == (n > 20480 ? 20480 : n));
        fused_done(0);
        worker.join();
        assert(actual == job.count);
    }
    // dual::fused_set_effective_ratio(17) caps fused_take actual work below
    // the fixed dual_ratio ceiling: 512 primary * 17 = 8704 fused.
    dual::fused_set_effective_ratio(17);
    request.count = 50000;
    {
        unsigned actual = 0;
        std::thread worker([&]{ actual = fused_submit(0, request); });
        FusedJob job = {};
        for (int i = 0; i < 50 && !job.count; ++i) job = fused_take(0, 512);
        assert(job.first == request.first);
        assert(job.count == 512u * 17u);
        fused_done(0);
        worker.join();
        assert(actual == job.count);
    }
    assert(completed == 21480 + 512u * 17u);
}
