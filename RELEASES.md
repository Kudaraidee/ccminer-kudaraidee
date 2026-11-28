# Releases

## v1.4.0 (draft)

### New mining algorithms

- **Nebhash (NEB)** with CUDA mining, support for the `neb-pool/1` Stratum protocol, and CPU verification of GPU hits before submission. Use `-a nebhash` and place `neb-datasets.bin` next to the miner or pass `--neb-dataset=PATH`.
- **XHash (Parallax)** with CUDA mining and automatic search-kernel tuning per GPU. Use `-a xhash`.
- **GhostRider, Equihash 144,5, WhirlpoolX2 (CapStash), Argon2d500 (Dynamic), and Argon2d4096 (Argentum and Myriad).**

### Pool connections and HiveOS

- Added TLS-encrypted Stratum via `stratum+ssl://` and `stratum+tcps://`. Pool reconnects preserve the original transport. Use `--cert` to supply a custom CA bundle.
- Added HiveOS custom-miner integration for configuration, startup, and stats. After building, run `./hive/package.sh` to create the installable archive.

### Nebhash performance and reliability

- Added a sparse CUDA scan, per-model kernel selection, and launch tuning for Pascal GPUs. Reduced model and gradient table build time.
- Added a GPU self-test when each model is uploaded. Run a CPU-verified benchmark without a pool using `ccminer -a nebhash --benchmark --neb-dataset=PATH`.
- Fixed CUDA nonce-range handling, Stratum job and session tracking, and duplicate submissions when pools resend jobs. Added support for pool-confirmed block notifications.
