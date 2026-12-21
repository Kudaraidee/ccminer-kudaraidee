#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

extern bool dual_stream_mode;
void dual_log_priority(bool secondary, int priority, int greatest, int least);

inline void dual_check(cudaError_t status)
{
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA stream failure: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

// One slot shared across the wrapper and kernel translation units on this host thread.
inline cudaStream_t dual_stream(bool secondary = false)
{
#ifdef __linux__
    if (dual_stream_mode) {
        static thread_local cudaStream_t stream = nullptr;
        if (!stream) {
            int least = 0, greatest = 0;
            dual_check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            int priority = secondary ? least : greatest;
            dual_check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority));
            dual_log_priority(secondary, priority, greatest, least);
        }
        return stream;
    }
#endif
    return nullptr;
}
