#ifndef MERCAHASH_H
#define MERCAHASH_H

// Built-in scalar verifier. Scratch space is 16 MiB aligned for 64-bit words.
void mercahash_cpu_hash(unsigned char *out, const unsigned char *header, void *scratch);

// Optional test oracle, compiled with Mercatura Core's C++20 sources.
// Caller provides 32 output bytes and 16 MiB of writable scratch space.
#ifdef __cplusplus
extern "C"
#endif
void mercahash_v2_hash(void* output, const void* input80, void* scratchpad);

#endif /* MERCAHASH_H */
