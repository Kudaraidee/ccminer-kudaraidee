# hoohash - HoohashV110 (PEPEPOW)

## Files

- `hoohash.cu` - scan driver (`scanhash_hoohash`, `free_hoohash`) and the CPU check.
- `ref/` - the node's reference `hoohash.c` / `hoohash.h` (MIT, `ref/COPYING`); `blake3.h` maps its BLAKE3 API.
- `cuda_hoohashv110.cu` - device kernels, launchers and the init self-test.
- `hoohash_device.cuh` - matrix generation, the transforms and the branch predicate;
  BLAKE3 comes from the shared `cuda/blake3_device.cuh`.
- `hoohash_fx.cuh` - the transform in fixed point with an error bound (mining kernel);
  its constant tables come from `gen_fx_consts.py` (exact decimal arithmetic).

## Consensus-critical strict floating point

`cuda_hoohashv110.cu` **must** be compiled with strict FP so the on-device
transcendentals match the consensus reference (glibc libm) bit-for-bit. Both build
systems carry this per file; do not "clean it up":

- MSBuild: `FastMath=false`, `FmadOptimization=false`,
  `--fmad=false --prec-div=true --prec-sqrt=true --ftz=false`.
- Autotools: dedicated rule `algos/hoohash/cuda_hoohashv110.o` with
  `--maxrregcount=128 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false`.

Every candidate is re-hashed on the CPU with the node's reference code
(`ref/hoohash.c`, MIT, vendored unchanged; its BLAKE3 calls go through the
`blake3.h` shim onto `cuda/blake3_device.cuh`) and submitted on that digest; a
GPU/CPU disagreement is logged. The reference built with MSVC (UCRT, the miner's
`/O2 /MT`) and with glibc gives byte-identical digests (11,004,136 nonces checked),
and the nodes build it with openlibm. The fail-closed init self-test checks a real
block's published digest on the GPU and on the CPU path. Per
`docs/coding-guideline.md` it runs on every target arch, since libdevice code is
compiled per `sm_*`. `ref/hoohash.c` is `#include`d by `hoohash.cu`, which the build
systems do not track: touch `hoohash.cu` after editing anything under `ref/`.

## Mining path: integer scan + exact fallback

Each nonce is hashed by `hoohash_q22_hash` first:

- a row sum is a `uint32` with 22 fraction bits. Its 2^32 wrap is exactly the reference's
  `mod 1024`, so the branch test `sw <= 0.02` becomes `P <= 85899345` and the row byte is
  `P >> 22`;
- a cheap step adds `round(matdiv * 2^22) * v` from a 16 KB table in shared memory;
- an expensive step adds the transform from `hoohash_fx.cuh`: Payne-Hanek range
  reduction of the exact double argument (a 96-bit window of 4/pi per exponent), Taylor
  polynomials in Q31 for sin/cos/exp, `rsqrtf` for the 1/sqrt branch;
- every term adds its worst-case error to a per-row bound. The sin/cos/exp budgets were
  measured against libdevice double over **every** reduced input, not sampled.

A nonce with any branch decision or row-end rounding inside its bound (~1.5 %) is hashed
again by `hoohash_gpu_hash`, the exact double scan, so every digest is the reference's.
The init self-test checks the published vector through both kernels and compares them
over 4133 nonces of one job, which must include re-hashed nonces.

`--benchmark -a hoohash`, release 2026.12 -> this version: RTX 3060 1296 -> ~8200 kH/s,
GTX 1080 Ti 2643 -> ~8600 kH/s. `-a hoosat --benchmark` reads about the same (~8.3 / ~8.6
MH/s): after a find, the next call checks the rest of the launch instead of hashing it
again, and only whole launches count toward the rate.

## Hoosat Network (`-a hoosat`, alias `htn`)

Use one mining thread per GPU. Hoosat (HTN, block version >= 5) mines the same V110 core with a different
pre-image (HTND `domain/consensus/utils/pow/pow.go`, ISC):

- the pool sends the **pre-PoW hash** (the header hash with time and nonce zeroed)
  and the header timestamp; that hash seeds the matrix directly;
- first pass = `BLAKE3(prePow | timestamp i64 LE | 32 zero bytes | nonce u64 LE)`;
  its first 64-byte block is constant per job, so the kernel finishes only the
  16-byte tail from a host-computed midstate;
- the nonce is 64-bit; the PoW value is the output read as a little-endian number.

`hoosat_ref.h` is the CPU wrapper over `ref/hoohash.c`; it reproduces all 183
mainnet vectors HTND ships (`hoohash_v110_mainnet_vectors.json`), with MSVC and
with glibc, and the GPU kernel agrees with it. The fail-closed init self-test
checks one of those vectors on the GPU and on the CPU path. The notify carries no
block version, so a future HTN algorithm change would show up only as pool rejects.

Stratum is the htn-stratum-bridge dialect (MIT): subscribe answers
`[true, "EthereumStratum/1.0.0"]`; an optional extranonce follows authorize as
`set_extranonce` (no `mining.` prefix) and becomes the top bytes of the nonce;
`mining.set_difficulty` gives the share target `2^224 / diff`; `mining.notify` is
`[job_id, [four u64 words of the pre-PoW hash, little-endian], timestamp]` (words
above 2^63 are quoted before parsing, exactly); `mining.submit` sends
`[worker, job_id, nonce as 16 hex, PoW hash as 64 hex]`, and the bridge recomputes
the PoW and rejects a share whose hash differs. The worker must be a `hoosat:`
address.

The bridge sends a new job about every 0.5 s and keeps the last 32, so a find
from a scan interrupted by a new job is still submitted.

The tpfuemp fork reported these results on an HTN pool (45 min each): RTX 3060 ~1.32 MH/s, accepted 19/19;
GTX 1080 Ti ~2.35 MH/s, accepted 25/25; 0 rejects.
