#ifndef FAKE_CUDA_RUNTIME_H
#define FAKE_CUDA_RUNTIME_H

#include <cstddef>

typedef void* cudaStream_t;
typedef int cudaError_t;

#define cudaSuccess 0
#define cudaStreamNonBlocking 1

inline cudaError_t cudaDeviceGetStreamPriorityRange(int *least, int *greatest) {
    *least = 0;
    *greatest = -1;
    return cudaSuccess;
}

inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
    if (flags != cudaStreamNonBlocking) return 1;
    *pStream = new int(priority);
    return cudaSuccess;
}

inline const char* cudaGetErrorString(cudaError_t error) {
    (void)error;
    return "fake cuda error";
}

#endif
