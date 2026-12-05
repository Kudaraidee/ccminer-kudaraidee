/*
 * HoohashV110 as Hoosat Network (HTN) mines it: the CPU reference wrapper.
 *
 * Same V110 core as PEPEPOW (ref/hoohash.c is Hoosat's own code), different
 * pre-image (HTND domain/consensus/utils/pow/pow.go, block version >= 5):
 *
 *   prePow    = header hash with timestamp and nonce zeroed (sent by the pool)
 *   matrix    = generateHoohashMatrix(prePow)            (no BLAKE3 in between)
 *   firstPass = BLAKE3(prePow[32] | ts i64 LE | 32 zero bytes | nonce u64 LE)
 *   pow       = HoohashMatrixMultiplication(matrix, firstPass, nonce64)
 *
 * The PoW value compared with the target is pow read as a LITTLE-endian 256-bit
 * number (HTND toBig), so pow[31] is the most significant byte.
 *
 * Include AFTER ref/hoohash.c: it uses that file's static functions.
 */
#ifndef HOOSAT_REF_H
#define HOOSAT_REF_H

#include <stdint.h>
#include <string.h>

/* The 80-byte first-pass pre-image; only the nonce (bytes 72..79) varies per hash. */
static inline void hoosat_preimage(uint8_t buf[80], const uint8_t prePow[32], int64_t ts, uint64_t nonce)
{
	memcpy(buf, prePow, 32);
	for (int i = 0; i < 8; i++) buf[32 + i] = (uint8_t)((uint64_t)ts >> (8 * i));
	memset(buf + 40, 0, 32);
	for (int i = 0; i < 8; i++) buf[72 + i] = (uint8_t)(nonce >> (8 * i));
}

/* PoW with a caller-provided matrix (generateHoohashMatrix(prePow, mat), once per job). */
static inline void hoosat_pow_mat(double mat[64][64], const uint8_t prePow[32], int64_t ts,
	uint64_t nonce, uint8_t out[32])
{
	uint8_t buf[80], firstPass[32];
	blake3_hasher h;
	hoosat_preimage(buf, prePow, ts, nonce);
	blake3_hasher_init(&h);
	blake3_hasher_update(&h, buf, 80);
	blake3_hasher_finalize(&h, firstPass, 32);
	HoohashMatrixMultiplication(mat, firstPass, out, nonce);
}

#endif
