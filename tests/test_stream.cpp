#include <cassert>
#include <thread>

bool dual_stream_mode = false;

#include "cuda/dual_stream.cuh"

void dual_log_priority(bool secondary, int priority, int greatest, int least) {}

static cudaStream_t stream_from_thread() {
    cudaStream_t s = nullptr;
    std::thread t([&s]() { s = dual_stream(true); });
    t.join();
    return s;
}

int main() {
    dual_stream_mode = false;
    assert(dual_stream() == nullptr);

    dual_stream_mode = true;
    cudaStream_t s0 = dual_stream();
    assert(s0 != nullptr);
    assert(dual_stream() == s0);

    cudaStream_t s1 = stream_from_thread();
    assert(s1 != nullptr);
    assert(s1 != s0);
    assert(*static_cast<int*>(s0) == -1);
    assert(*static_cast<int*>(s1) == 0);
    delete static_cast<int*>(s0);
    delete static_cast<int*>(s1);

    return 0;
}
