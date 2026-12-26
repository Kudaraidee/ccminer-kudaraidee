// Host-only regression test for monitor shutdown before, during and after wait.
#include <cassert>
#include <thread>
#include <chrono>
#include "miner.h"
#include "core/gpu/monitor_sync.h"

#ifdef NDEBUG
#error Tests require assertions
#endif

int main()
{
    for (int i = 0; i < 300; ++i) {
        monitor_info m{};
        pthread_mutex_init(&m.lock, nullptr);
        pthread_cond_init(&m.sampling_signal, nullptr);
        volatile bool stopping = false;
        if (i % 3 == 0) {
            stopping = true;
            gpu_monitor::wake_shutdown(m);
        } else if (i % 3 == 1) {
            gpu_monitor::set_sampling(m, true);
            assert(gpu_monitor::wait_for_scan(m, stopping));
            assert(gpu_monitor::sampling(m));
            gpu_monitor::set_sampling(m, false);
        }
        std::thread waiter([&] { assert(!gpu_monitor::wait_for_scan(m, stopping)); });
        if (i % 3 != 0) {
            if (i % 3 == 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            pthread_mutex_lock(&m.lock);
            stopping = true;
            pthread_mutex_unlock(&m.lock);
            gpu_monitor::wake_shutdown(m);
        }
        waiter.join();
        assert(!gpu_monitor::sampling(m));
        assert(!pthread_cond_destroy(&m.sampling_signal));
        assert(!pthread_mutex_destroy(&m.lock));
    }
    puts("300 monitor shutdown checks passed");
}
