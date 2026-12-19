#ifndef MERCAHASH_H
#define MERCAHASH_H

// Optional test oracle, compiled with Mercatura Core's C++20 sources.
// Caller provides 32 output bytes and 16 MiB of writable scratch space.
#ifdef __cplusplus
extern "C"
#endif
void mercahash_v2_hash(void* output, const void* input80, void* scratchpad);

#endif /* MERCAHASH_H */
