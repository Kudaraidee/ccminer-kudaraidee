#include "mercahash.h"
#define MH_VERSION 2
#include "cuda/mercahash_gpu_specialized.h"

// Run the scalar stages independently of the optimized CUDA kernels.
void mercahash_cpu_hash(unsigned char *out, const unsigned char *header, void *scratch)
{
    mh_u64 state[16];
    auto *pad = static_cast<mh_u64 *>(scratch);
    mh_init(header, state, 1);
    FillScratchpad(state, pad, 0, MH_LINE_COUNT, 1, 0);
    BindScratchpad(state, pad, 0, MH_BIND_BLOCK_COUNT, 1, 0);
    MixScratchpad(state, pad, 1, 16384, 1, 0);
    mh_final(header, state, pad, out, 1, 0, 0);
}
