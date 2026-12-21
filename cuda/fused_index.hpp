#ifndef FUSED_INDEX_HPP
#define FUSED_INDEX_HPP

// CUDA 11.8 fused dual mining kernel scheduling helpers.
// C++11, usable from both host and device code.

#if defined(__CUDACC__)
#define FUSED_HD __host__ __device__
#else
#define FUSED_HD
#endif

namespace fused {

enum : int {
    kPrimaryNoncesPerBlock = 32,
    kPrimaryThreads = 128,
    kSecondaryThreads = 32,
    kThreadsPerBlock = kPrimaryThreads + kSecondaryThreads,
    kSecondaryPerPrimary = 40,
    kSecondaryPerBlock = kPrimaryNoncesPerBlock * kSecondaryPerPrimary
};

// Maps a thread index within a block to a secondary lane [0,32), or -1.
FUSED_HD inline int secondary_lane(int threadIdx) {
    int lane = threadIdx - kPrimaryThreads;
    if (lane < 0 || lane >= kSecondaryThreads) return -1;
    return lane;
}

// Grid-wide stride distributes partial batches across all SMs.
FUSED_HD inline unsigned first(unsigned block, int thread) {
    return block * kSecondaryThreads + secondary_lane(thread);
}
FUSED_HD inline unsigned stride(unsigned blocks) {
    return blocks * kSecondaryThreads;
}
}
#undef FUSED_HD
#endif
