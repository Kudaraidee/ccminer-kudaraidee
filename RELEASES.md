# Releases

## v1.4.0

### New mining algorithms

- **Nebhash (NEB)** with CUDA mining, support for the `neb-pool/1` Stratum protocol, and CPU verification of GPU hits before submission. Use `-a nebhash` and place `neb-datasets.bin` next to the miner or pass `--neb-dataset=PATH`.
- **XHash (Parallax)** with CUDA mining and automatic search-kernel tuning per GPU. Use `-a xhash`.
- **GhostRider, Equihash 144,5, WhirlpoolX2 (CapStash), Argon2d500 (Dynamic), and Argon2d4096 (Argentum and Myriad).**
- `progpow-telestai` is accepted as an alias for `meraki` (Telestai), so flight sheets using that pool algo name work without changing anything else.

### Pool connections and HiveOS

- Added TLS-encrypted Stratum via `stratum+ssl://` and `stratum+tcps://`. Pool reconnects preserve the original transport. Use `--cert` to supply a custom CA bundle.
- Added HiveOS custom-miner integration for configuration, startup, and stats. After building, run `./hive/package.sh` to create `ccminer-kudaraidee-linux-v1.4.0.tar.gz`.
- The published archive has a single `ccminer-kudaraidee-linux/` root folder and `CUSTOM_NAME=ccminer-kudaraidee-linux`, matching what `custom-get` expects. Install it with `custom-get <URL>/ccminer-kudaraidee-linux-v1.4.0.tar.gz`, select **Custom → ccminer-kudaraidee-linux** in the Flight Sheet, and set `--neb-dataset=/hive/miners/custom/ccminer-kudaraidee-linux/neb-datasets.bin`.
- When reinstalling the same version after an archive correction, use `custom-get <URL> -f`: HiveOS caches the tarball in `/hive/miners/custom/downloads/` and otherwise reuses the old copy.
- The HiveOS archive bundles a compatible `libgomp.so.1` so the miner works on images without the OpenMP runtime installed.
- The HiveOS archive now also bundles the official consensus-pinned `neb-datasets.bin` (ForgeMiner v2.1.2, SHA256 `57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174`), so `--neb-dataset=` is no longer needed for Nebhash.
- The binary is built to require only glibc 2.34 and older symbol versions, so it runs on HiveOS images with glibc 2.36 (no `GLIBC_2.38` requirement).
- HiveOS stats now query the API on `127.0.0.1` before `localhost`, emit both `hs`/`khs` arrays plus `total_khs`, and fall back to the summary hashrate, so the dashboard shows hashrate on images where `localhost` resolves to IPv6.

### Nebhash performance and reliability

- Added a sparse CUDA scan, per-model kernel selection, and launch tuning for Pascal GPUs. Reduced model and gradient table build time.
- Added a GPU self-test when each model is uploaded. Run a CPU-verified benchmark without a pool using `ccminer -a nebhash --benchmark --neb-dataset=PATH`.
- Fixed CUDA nonce-range handling, Stratum job and session tracking, and duplicate submissions when pools resend jobs. Added support for pool-confirmed block notifications.
