#pragma once
#include <stdint.h>

struct FusedJob {
    uint32_t header[19], first, count, hi, lo;
    uint32_t *result;
};
#ifdef __linux__
extern unsigned dual_ratio;
unsigned fused_submit(int device, FusedJob job);
FusedJob fused_take(int device, unsigned primary);
void fused_done(int device);
#endif
