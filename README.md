# ccminer-kudaraidee

A CUDA miner for NVIDIA GPUs. This branch carries the restructured `algos/`,
`core/` and `cuda/` source tree and the algorithm set from
[tpfuemp/ccminer-tpfuemp](https://github.com/tpfuemp/ccminer-tpfuemp), itself
based on [ccminer-kudaraidee](https://github.com/Kudaraidee/ccminer-kudaraidee)
and [tpruvot/ccminer](https://github.com/tpruvot/ccminer). It targets **CUDA 11.8**
and modern NVIDIA hardware (Pascal sm_61 and newer).

Current version: **1.4.0**.

See [README.txt](README.txt) for the upstream feature/change history, and
[CREDITS.txt](CREDITS.txt) for lineage, contributor credits, and the donation
address.

Requirements
------------

> **This fork targets modern NVIDIA hardware. CUDA 11.8 ships; CUDA 12.9 builds.**

- **CUDA Toolkit:** 11.8 for the shipping build. Older toolkits (10.x, 11.0-11.7)
  are not supported. A second project, `ccminer-kudaraidee-cuda12.vcxproj`, builds the same
  sources against **CUDA 12.9** and is validated against a live pool; 11.8 remains
  the shipping configuration because the two measured within noise of each other.
  The texture-reference API that CUDA 12 removed is gone from the tree.
- **Build toolchain (Windows):** Visual Studio 2022, project file `ccminer-kudaraidee.vcxproj`
  (or `ccminer-kudaraidee-cuda12.vcxproj` for the CUDA 12.9 build).
- **Supported GPU architectures:** Pascal (`sm_61`, GTX 10-series) and newer —
  Turing (`sm_75`) and Ampere (`sm_86`). The default build ships native SASS for
  `sm_61 / sm_75 / sm_86` plus a `compute_86` PTX fallback for later cards.
- **Dropped architectures:** Maxwell (`sm_50/52`), Kepler and Fermi are no longer
  supported; all architecture-specific code paths below `sm_61` have been removed.

**On a pre-Pascal GPU (Maxwell/Kepler/Fermi), or need an older CUDA Toolkit?**
This fork has intentionally dropped that support. Use the upstream project, which
retains the wider hardware and toolkit range:
**https://github.com/tpruvot/ccminer**

Supported algorithms
---------------------

Select with `-a <name>`. Common aliases are shown in parentheses.

| `-a` name | Coin / description |
|---|---|
| `0x10` | ChainOX |
| `allium` | Blake-256 + Keccak + Lyra2 x2 + CubeHash + Skein + Groestl (Garlicoin) |
| `anime` | Animecoin |
| `argon2d500` | Dynamic (DYN) |
| `argon2d1000` | Zero Dynamics Cash |
| `argon2d4096` | Argentum / Myriad (XMY) |
| `argon2d16000` | Alterdot (ADOT) |
| `argon2id1024` | Bitweb (BTW) |
| `balloon` | Balloon hash |
| `bastion` | Hefty bastion |
| `bc3hash` (`bc3`) | BC3Hash (Bitcoin III, from block 64360) |
| `bitcore` (`timetravel10`) | Timetravel-10 |
| `blake` | Blake-256 (SFR) |
| `blake2b` | Blake2-B 512 (BCX) |
| `blake2s` | Blake2-S 256 (NEVA) |
| `blakecoin` | Fast Blake-256 (8 rounds) |
| `bmw` | BMW-256 |
| `bmw512` | BMW-512 |
| `c11` (`flax`) | X11 variant |
| `cryptolight` (`cryptonight-lite`) | AEON CryptoNight (MEM/2) |
| `cryptonight` | Monero-style CryptoNight |
| `curvehash` | CurvehashCoin (secp256k1 EC) |
| `decred` | Decred BLAKE3 (DCP-0011) |
| `deep` | Deepcoin |
| `dmd-gr` (`diamond`) | Diamond-Groestl |
| `equihash` (`equi`) | Equihash 200/9 (Zcash) |
| `equihash144` (`equihash144_5`) | Equihash 144/5 |
| `equihash192` (`equihash192_7`) | Equihash 192/7 |
| `evohash` | EvoAI |
| `evrprogpow` | EvrProgPow (Evrmore) |
| `firopow` | FiroPoW (Firo, StakeCube) |
| `flex` | Flex (Kylacoin, Lyncoin) |
| `fresh` | Freshcoin (Shavite-80) |
| `fugue256` | Fuguecoin |
| `ghostrider` (`gr`) | GhostRider (Raptoreum) |
| `gostcoin` | Double GOST R 34.11 |
| `groestl` | Groestlcoin |
| `heavy` | Heavycoin *(build-gated: `WITH_HEAVY_ALGO`)* |
| `heavyhash` | HeavyHash (oBTC) |
| `hmq1725` (`hmq17`) | HMQ1725 (Doubloons / Espers) |
| `homescrypt` | HomeScrypt v1.2 (Lumenite) |
| `hoohash` (`hoohashv110`, `pepepow`) | HoohashV110 (PEPEPOW) |
| `hoosat` (`htn`) | HoohashV110 (Hoosat Network, htn-stratum-bridge pools) |
| `hsr` (`hshare`) | HShare / HSR (X13 + SM3) |
| `jackpot` | JHA v8 |
| `jha` | JHA |
| `kawpow` | KawPoW (Ravencoin) |
| `keccak` | Keccak-256 (deprecated) |
| `keccakc` | Keccak-256 (CreativeCoin) |
| `lbry` | LBRY Credits (SHA/RIPEMD) |
| `luffa` (`doom`) | Joincoin |
| `lyra2` (`lyra2re`) | Lyra2RE (CryptoCoin) |
| `lyra2v2` (`lyra2rev2`) | Lyra2REv2 (VertCoin) |
| `lyra2z` | Lyra2Z (ZeroCoin) |
| `lyra2z330` | Lyra2Z330 |
| `meowpow` | MeowPow (Meowcoin) |
| `meraki` (`progpow-telestai`) | Meraki (Telestai) |
| `progpowz` | ProgPoWZ (Zano, EthProxy with block height) |
| `mike` | Mike (VKAX, FortuneBlock) |
| `minotaurx` | MinotaurX (Avian, Pulsar): yespower 1.0 r=8 behind an x16 walk |
| `mjollnir` | Mjollnir (Hefty hash) |
| `myr-gr` | Myriad-Groestl |
| `neoscrypt` | NeoScrypt (FeatherCoin, Phoenix, UFO…) |
| `xaya` (`neoscrypt-xaya`) | NeoScrypt (XAYA variant) |
| `nist5` | NIST5 (TalkCoin) |
| `odo` (`odocrypt`) | Odocrypt (DigiByte) |
| `pearlhash` (`pearl`) | Pearl (PRL), noisy int8 GEMM; rate in MAC/s |
| `penta` | Pentablake (5× Blake-512) |
| `phi` (`phi1612`) | PHI1612 (BHCoin) |
| `polytimos` | Polytimos |
| `quark` | Quark |
| `qubit` | Qubit |
| `rinhash` | RinHash (Blake3 + Argon2d + SHA3-256) |
| `s3` | S3 (1Coin) |
| `scrypt` | Scrypt |
| `scrypt-jane` | Scrypt-Jane (ChaCha) |
| `sha256csm` | SHA256csm (Galleoncoin) |
| `sha256d` (`bitcoin`, `sha256`) | SHA256d (Bitcoin) |
| `sha256dv` | SHA256d (Veil) |
| `sha256t` | SHA256 ×3 |
| `sha3d` | BSHA3 (Yilacoin, Kylacoin) |
| `sha3t` (`sha3-256t`) | SHA3-256T (Fjarcode, Bitcoin III before block 64360) |
| `sha512256d` | Double SHA-512/256 (Radiant) |
| `sia` | SIA (Blake2B) |
| `sib` | Sibcoin (X11 + Streebog) |
| `skein` | Skein-SHA2 (Skeincoin) |
| `skein2` | Double Skein (Woodcoin) |
| `skunk` | Skein-Cube-Fugue-Streebog |
| `skydoge` | SkyDoge |
| `soterg` | Soteria (X12R core-rotation) |
| `timetravel` | Timetravel (Machinecoin, permuted ×8) |
| `tribus` | Tribus (Denarius) |
| `vanilla` | Blake256-8 (VNL) |
| `veltor` (`thorsriddle`) | Veltor (Thorsriddle + Streebog) |
| `verthash` | Verthash (Vertcoin) |
| `verus` (`verushash`) | VerusHash 2.2 / 2.3 (Verus, PBaaS) |
| `whirlcoin` | Old Whirlcoin (Whirlpool) |
| `whirlpool` (`whirl`) | Whirlpool |
| `whirlpoolx` | WhirlpoolX |
| `whirlpoolx2` | WhirlpoolX2 (CapStash) |
| `wildkeccak` | Boolberry |
| `x11` | X11 (DarkCoin) |
| `x11evo` | Permuted X11 (Revolver) |
| `x13` | X13 (MaruCoin) |
| `x14` | X14 |
| `x15` | X15 |
| `x16r` | X16R (Ravencoin) |
| `x16rt` | X16RT (Veil) |
| `x16rv2` | X16Rv2 |
| `x16s` | X16S (Pigeoncoin) |
| `x17` | X17 |
| `x21s` | X21S |
| `x25x` | X25X (SUQA/SIN) |
| `yescrypt` | Yescrypt / Globalboost-Y (BSTY), custom `--yescrypt-param` |
| `yescryptr8` | BitZeny (ZNY) |
| `yescryptr16` | yescrypt r=16 (Yenten before it moved to `yespowerr16`) |
| `yescryptr16v2` | PPTP |
| `yescryptr24` | JagariCoinR |
| `yescryptr32` | WAVI |
| `yespower` | yespower 1.0, generic (r=32); coin presets below |
| `yespowerr16` | Yenten (YTN), yespower r=16 |
| `yespowereqpay` | EqPay: yespower 1.0 over a 181-byte Qtum-style header |
| `yespoweradvc` | AdventureCoin (ADVC) |
| `yespowersmt` | Smartiecoin (SMT), yespower N=256 r=8 |
| `power2b` (`yespower-b2b`) | yespower-b2b: BLAKE2b head/tail (MicroBitcoin) |
| `zr5` (`ziftr`) | ZR5 (ZiftrCoin) |

The yespower coins share one `-a` name and differ only in `(N, r, pers)`, which
the algo name alone cannot carry. Select one either with its own alias
(`yespowersugar`, `sugarchain`, `yespowerurx`, `yespowerltncg`, `yespowermgpc`,
`yespowertide`, `yespowersmt`, `yespowerarwn`, `yespoweradvc`, `yespoweric`, `yespoweriots`, `yespowerlitb`,
`cpupower`) or with the pool's `"algo"` field, which is honoured on a pool switch.

Run `ccminer --help` for the authoritative list and per-algo notes.

Building — Windows
-------------------

Open `ccminer-kudaraidee.vcxproj` in Visual Studio 2022 with the CUDA 11.8 toolkit
installed, and build the `Release|x64` configuration. From the command line:

    msbuild ccminer-kudaraidee.vcxproj /p:Configuration=Release /p:Platform=x64 /t:Build /m

The executable is produced at `x64\Release\ccminer.exe`.

The default targets are `sm_61 / sm_75 / sm_86` (the `CudaArchList` property in
the project). For a faster single-arch development build, pass `DevArch`:

    msbuild ccminer-kudaraidee.vcxproj /p:Configuration=Release /p:Platform=x64 /p:DevArch=86 /m

(or `build.cmd 86`). It builds into `x64\Release-sm86\ccminer-sm86.exe`, separate
from the release build, and runs only on that architecture.

Building — Linux
----------------

Requires the CUDA 11.8 toolkit and a C/C++ build toolchain
(`build-essential`, `autoconf`/`automake`, and the `curl`, `openssl` and `zlib`
development packages). Then:

    ./build.sh

`build.sh` regenerates the autotools configure script and builds **out-of-tree**
into `build-linux/`, so the resulting binary is `build-linux/ccminer` and the
source tree stays free of build artefacts.

- To change the target GPU architectures, edit `nvcc_ARCH` in `Makefile.am`
  (default `sm_61 / sm_75 / sm_86`) and re-run `./build.sh`.
- For a faster single-arch development build, run `./build.sh 86` (or `61`,
  `75`). It builds into `build-linux-sm86/` and runs only on that architecture.
- **WSL2:** the CUDA driver library `libcuda.so` lives in `/usr/lib/wsl/lib`
  rather than under the toolkit; `configure.sh` already adds it to `LDFLAGS`.

HiveOS
------

The `hive/` directory provides a HiveOS custom-miner integration: config
generation, launch, stats and a packaging helper. Build with `./build.sh`, run
`./hive/package.sh`, then install the resulting
`ccminer-kudaraidee-linux-v1.4.0.tar.gz` as a custom miner. See
[hive/README.md](hive/README.md) for Flight Sheet fields, the Nebhash dataset
option and the stats format.

Stratum over TLS
----------------

Pool URLs may use any of `stratum+tcp://`, `stratum+ssl://`,
`stratum+tcps://`, `http://` or `https://`. Both SSL spellings are mapped to
libcurl's `https://` transport, so the connection is a real TLS socket rather
than a plaintext one with an encrypted-looking scheme name. This also works
for URLs delivered by an `X-Stratum` header, and `mining.reconnect` keeps the
original scheme instead of falling back to plaintext. Use `--cert` to supply a
custom CA bundle. `--no-strict-ssl` skips
certificate and hostname verification for Stratum TLS and HTTPS mining RPC.
The server identity is unchecked in this mode.
libcurl 7.18.2 or newer is required (for
`curl_easy_send()`/`curl_easy_recv()`).

ProgPoWZ (Zano)
---------------

Use the TCP EthProxy endpoint of a Zano pool or a Zano node's mining server.
Jobs must include a block height so the miner can select the correct ProgPoWZ
program.

```sh
./ccminer -a progpowz -o stratum+tcp://POOL_HOST:PORT -u ZANO_WALLET.WORKER -p x
```

Nebhash
-------

`-a nebhash` mines NEB's `neb-pool/1` protocol (KEP1 convolutional model scan).
NEB pools that use the native binary work protocol accept `stratum+neb://`
(TCP) or `stratum+nebs://` (TLS). See the [NEB guide](algos/nebhash/README.md).

The dataset file is consensus-pinned: download `neb-datasets.bin` from the NEB
release page (verify it with `SHA256SUMS`), place it next to the binary or pass
`--neb-dataset=/path/to/neb-datasets.bin`. The HiveOS release archive already
bundles the official dataset, so no extra option is needed there. The miner compares the
pool's `dataset_hash` with the local file at subscribe time and refuses to mine
on a mismatch. It accepts `mining.set_target`, `mining.set_model` and the
object-form `mining.notify`, and re-checks GPU hits against the portable C
reference before submitting `mining.submit`. A pool may also send a
`mining.block` notification after its node accepts a candidate; ccminer then
counts and logs a real solved block instead of inferring one from share
difficulty.

Each model is self-tested on upload against the portable reference, and the
miner selects between the table scan and a sparse scan for attempts with at
most one active sample. On Pascal the 128-thread and one-warp launch shapes are
timed per model. `ccminer -a nebhash --benchmark --neb-dataset=PATH` runs a
synthetic, CPU-verified benchmark without a pool.

The reference implementation and CUDA kernel live in `algos/nebhash/` under
Apache-2.0 (`LICENSE.NEB`). Full documentation: [English](algos/nebhash/README.md),
[ภาษาไทย](algos/nebhash/README.th.md).

MercaHash V2 (Mercatura)
------------------------

Run a five-minute offline benchmark on GPU 0 with
`./ccminer -a mercahash -d 0 --benchmark --time-limit=300`.

Adaptive Thermal Control V16 pauses a GPU at **80°C** and resumes at
**72°C** by default. It checks the temperature between launches and
about every 200 ms while cooling. It cannot interrupt an in-flight scan.
A temperature jump can skip intermediate sizes. If a sensor fails, the
worker pauses. A warning appears if cooling takes 30 seconds or the card
trips again within 30 seconds of restarting.

After CUDA tuning, V16 lowers duty to retain large batches. For a
96-hash winner the default ceilings are as follows. Recovery, scan time
and temperature trends can lower these values further.

| GPU temperature | Maximum batch | Maximum duty |
|---|---:|---:|
| Up to 70°C | 96 | 15% |
| 71–73°C | 96 | 8% |
| 74–75°C | 96 | 7% |
| 76°C | 96 | 5% |
| 77°C | 64 | 4% |
| 78°C | 32 | 3% |
| 79°C | 16 | 3% |
| 80°C or higher | Paused | 0% |

After the initial comparison, when the controller can run 96 hashes,
it tests 3%, 4% and 5% duty in order. Each setting needs three full
start-to-start intervals at that duty. Look for `batch 96 low-duty result`.
Each setting has a 60-second timeout. Heat, sensor gaps, slow scans or a
lower batch limit interrupt the trial. The worker keeps completed results
and waits at least 30 seconds before retrying the unfinished setting.
Normal duty control resumes after the last setting.

Each recovery step needs a full scan and 30 continuous seconds of stable
or falling temperatures. A rebound more than 1°C above the lowest reading
in the window, rapid warming, sensor gaps over two seconds, slow scans
over 150 ms and batch changes restart the timer. Recovery requires
77°C or below for 16 or 32, 76°C for 64 and 74°C for 96. These thresholds
move with the configured limit. Duty rises by at most one percentage
point every five seconds and stays unchanged or falls on batch changes.

After a thermal pause the tuned controller starts at 16 hashes and
3% duty for 30 seconds. A trip after a 16-hash scan at 3% duty triggers
emergency batch 8 on restart. It retries 16 after a stable window.
CUDA tuning, the initial fixed-duty comparison, smaller device allocations
and short nonce ranges are separate from these recovery steps.

With fan control enabled, the miner requests full fan speed and waits
three seconds before the small initial scan and seven-vector self-test.
If NVML reports at least 90% fan speed, CUDA has tuned to at least 96
and there is at least 7°C of stable headroom, the first comparison
runs 96, 16, 32 and 64 hashes at up to 10% duty. Otherwise the normal comparison
can try 16, 32, 64 and 96 at up to 15% duty, subject to the tuned limit.
Each size is timed over three full intervals after a warm-up completion.
The larger size needs at least 5% more H/s. The comparison expires after
45 seconds. Interruptions produce a reason in the log. Incomplete 96-hash
measurements can prioritize a fresh trial but cannot confirm a winner.

Each worker remembers completed comparisons and tracks recent throughput
separately for each full batch size. It counts time from one scan start
to the next, charging idle time and cooling to the preceding size. After
60 accumulated seconds for a size, older work and elapsed time receive
half weight when another sample arrives. Short nonce tails and incomplete
scans are excluded. Once both sizes have at least three samples and five
seconds of data, an upward step needs a 5% gain. It compares results at
the current duty first when both have enough data, then recent throughput.
Otherwise the controller considers same-duty trial results. It allows a
new attempt after a size has gone unused for 60 seconds, provided the
temperature and timing checks pass. A timed run also logs recent H/s and
the full scan count and total time per size unless quiet. For duty values
from 1% to 15%, the summary also reports cumulative wall time and H/s
for each batch and duty pair, including subsequent idle and cooling time.

`MercaHash actual duty` divides completed mining time measured with CUDA
events by elapsed wall time. This includes stream transfers and kernels,
excludes the self-test and CPU verification, and is specific to this worker.
The first interval covers about a minute, followed by roughly 15-second
intervals. The timed summary gives session and per-setting duty. Idle/other
includes pacing, setup, host overhead and waiting for jobs. CPU verification
and thermal pauses are reported separately.

The recovery controller can reduce duty from 10% down to 7% on repeated
trips. It reviews throughput over intervals of at least 60 seconds and
undoes a duty increase if the next interval loses more than 5%.

After one minute each worker reports trailing 1, 5 and 10 minute H/s
about every 15 seconds unless quiet. Each window counts hashes completed
during that interval, including cooling and idle time in the divisor.
An incomplete window shows `--`. History resets on a pool or algorithm
switch. The timed summary also prints these rates.

The GPU log includes batch size, duty and scan time. With `--time-limit`,
look for `MercaHash V16 summary` at timeout in pool or benchmark mode.
With normal logging, `MercaHash workers and GPU monitor stopped` confirms
that the worker and monitoring threads have finished.
The summary reports completed hashes per elapsed second including cooling, thermal
pause count and duration (including an unfinished pause), and time-weighted
mean and peak sampled temperatures. The mean excludes unavailable readings
and gaps over two seconds. V16 does not automatically change power limits.

The driver controls the fan by default.
A missing temperature reading pauses that worker. Set `--max-temp` and
`--resume-temp` to override the thresholds, or `--max-temp=0` to disable
the miner's thermal control. Temperatures can overshoot between readings.

### Optional automatic fan control (Linux)

Add `--mercahash-fan` to use NVML for the selected GPUs during MercaHash.
For example, run `./ccminer -a mercahash -d 0 --mercahash-fan --benchmark --time-limit=300`.
Both fan options request 100% throughout mining, batch trials and
thermal pauses, including below 50°C. The watchdog checks activity every
250 ms. Without either option the driver retains control. The startup
check reads the percentage reported by NVML, which cannot verify physical
RPM. Restart manually launched helpers when updating the miner.

This requires NVML fan policy, count, set and reset APIs. If NVML denies
permission before any fan has been changed, a single-GPU, single-fan system
can fall back to `nvidia-settings` in the current X session. GPU UUIDs must
match and fan control must be automatic. The fallback uses the current user's
permissions and verifies the requested target by reading it back. Read access
alone does not guarantee write access. If a fan is already in manual mode, the miner leaves the board
alone. Avoid running another fan controller at the same time. Check the log
for driver errors and confirm actual fan operation before unattended use.
The miner requests driver control on sensor loss, algorithm change, three
seconds without a worker heartbeat, normal shutdown, Ctrl+C or SIGTERM.
A crash, SIGKILL or driver failure can prevent restoration. Check the fan
settings after an abnormal exit.

### MercaHash Fan Helper (Ubuntu x86-64)

Run the miner as your ordinary user. For a single-terminal setup, add
`--mercahash-fan-helper` to the MercaHash command. For example:

```sh
./build-linux/ccminer -a mercahash -d 0 --mercahash-fan-helper --benchmark --time-limit=60
```

On Linux with NVML, this explicit command-line option reuses an existing
watchdog or starts one per distinct selected GPU before mining. CUDA supplies
the UUID. Only the embedded watchdog requests sudo, which may prompt for your
password. It requires system Python 3 and sudo. No separate script is needed
at runtime. The miner never reads the password. A watchdog started this way
accepts heartbeats only from its launching miner and exits when that miner
closes its lifetime pipe. Background mode and config-only settings connect
to existing helpers without launching sudo. If startup fails the miner warns
and retains the configured thermal protection.

For a separate persistent watchdog, start it first in another terminal:

```sh
./build-linux/ccminer --mercahash-fan-start
```

A single visible CUDA GPU is detected automatically. With several GPUs,
choose a CUDA index (`--mercahash-fan-start 1` matches `-d 1` under the
same CUDA visibility settings) or pass a full GPU UUID. The standalone
`sudo /usr/bin/python3 -I -S ./mercahash-fan-helper.py GPU-<UUID>` command
also works. Use only trusted builds. Never grant passwordless Python access
or run the network miner as root.

The helper uses the system NVML library and Python standard library.
It accepts fixed one-byte heartbeats over a local Linux socket from
the user who invoked sudo. V16 sends T throughout the session. The helper
also accepts legacy M. Both request full speed and neither carries a
user-specified speed. The miner verifies that the peer is root. Run one helper
per GPU UUID. The helper flag takes precedence over direct fan control.
If no helper is available the miner retries with normal thermal protection.
Check the helper terminal for reported speeds and errors. A connection
message alone does not confirm fan operation.

On disconnect, missed heartbeats for three seconds, sensor failure or normal
shutdown, the helper requests and verifies automatic control for the fans it
changed. Stop the miner first, check for `Fan restored to AUTO (verified)`
if it took control, then press Ctrl+C if using a separate helper terminal. A standalone
watchdog also exits after two minutes without a client. Killing the helper with SIGKILL or a
driver failure may prevent restoration. NVML reports percentages, not physical
RPM. Check the hardware before leaving it unattended.

Run `python3 -I -S tests/test_mercahash_helper.py` without sudo for host tests.

### Hashrate reporting

GPU and accepted-share lines use completed hashes divided by elapsed time
over the last `--statsavg` windows (default 30, about one second each).
The GPU line also shows the session average, total hashes, elapsed time and
cumulative CPU verification time. The session begins at the first eligible
job and resets on a pool or algorithm change. Cooling, tuning and verification
count toward elapsed time. The final timed benchmark uses the session average.

Monitoring and control
----------------------

Two APIs are available and can run at the same time:

- **Binary/telnet API** on `--api-bind` (default `127.0.0.1:4068`), the upstream
  protocol, unchanged.
- **HTTP/JSON REST API**, added in 2026.09 and enabled with `--api-mode http` or
  `--api-mode both` (both protocols on the `--api-bind` port, or HTTP on a
  separate port with `--api-http-port`). Read-only status,
  plus optional **runtime control**: switch pool or algorithm, pause and resume
  mining, and apply per-algo parameters without restarting. It also exposes
  **Prometheus** metrics and a `/health` endpoint for container probes.

Control endpoints are refused unless enabled with `--api-control`;
`--api-token` requires a bearer token on every HTTP route, and `--api-remote`
separates "may read" from "may change" so a dashboard can be given status access
without the ability to redirect hashrate.

The contract is documented in [docs/api-rest.md](docs/api-rest.md) with an
OpenAPI schema in [docs/openapi.yaml](docs/openapi.yaml).

Source-code dependencies
------------------------

The build links against OpenSSL, libcurl and pthreads. For Windows, recent
prebuilt OpenSSL/curl `.lib` files for x86 and x64 are already included in the
tree (`compat/`). To rebuild curl from source, clone its submodule:

    git clone https://github.com/peters/curl-for-windows.git compat/curl-for-windows

Credits & donation
------------------

Lineage, contributor credits, and the donation address are in
[CREDITS.txt](CREDITS.txt).

### Experimental Linux dual mining with CUDA streams

After rebuilding, run `./ccminer --dual-check` to initialize GPU 0 and check
the Verthash and SHA3t kernels and constant symbols without opening a pool
connection. A successful check prints the selected CUDA architecture for each
module. It does not launch mining kernels or validate shares. Normal dual startup
runs the same check on all selected GPUs before loading the dataset.

Run this command with your own pools and credentials.

```sh
./ccminer -a verthash -d 0 -o stratum+tcp://POOL1:PORT -u WALLET1 -p x \
  --verthash-data ./verthash.dat --dual-algo sha3t \
  --dual-url stratum+tcp://POOL2:PORT --dual-user WALLET2 --dual-pass x \
  --dual-intensity 20 --auto-tune
```

The Linux binary runs both algorithms in one process with a separate nonblocking
CUDA stream per worker. No Python launcher is required. The startup log shows
the PID. GPU scheduling and resource use determine whether kernels overlap.
Use one primary worker per GPU (e.g. -d 0,1), one Verthash pool and a standard
Stratum V1 TCP secondary endpoint with a hostname or IPv4 address. Start the
API with `-b 127.0.0.1:4068 --api-mode both`. The TCP summary reports the
primary algorithm as KHS/ACC/REJ plus an extra ALGO2 sha3t block: KHS2 in
kH/s, ACC2, REJ2, RATIO, FUSED_AUTO and COOLING. JSON `GET /api/v1/summary`
exposes `summary.dual` with `hashrate_hs` in H/s, `accepted`, `rejected`,
`fused_ratio`, `fused_auto` and `cooling`. Each GPU gets its own SHA3t
connection. The compact [dual] line shows
[dual] GPU #0: Verthash ... kH/s A:... R:... | SHA3t ... MH/s A:... R:...,
aggregate rates from completed batches over the same elapsed time,
A accepted and R rejected per algorithm. Duty, batch and dt appear only
when --debug is enabled. With more than one miner thread only one aggregate
[dual] Total: line appears, summing both algorithms across threads. Per-share lines
show the algorithm, ACCEPTED or REJECTED, cumulative A/R counts and the
submitted share difficulty (diff). Each algorithm keeps its own counts
across reconnects. Missing difficulty is reported as n/a. Command-line
credentials may be visible to other local users.

Example compact output:

```
[dual] GPU #0: Verthash 209.33 kH/s A:12 R:1 | SHA3t 8.58 MH/s A:8 R:0
```

Verthash uses the highest available stream priority and SHA3t the lowest.
CUDA stream priorities are scheduling hints. Use -i for Verthash and
--dual-intensity for the SHA3t batch limit (exponent 8–25, default 20).
The secondary adapts launch size to elapsed time. Only the analysis script estimates
dt from compact log timestamps. The miner uses a monotonic clock.
With --auto-tune the miner waits until primary intensity tuning finishes
and measures a five-second baseline. It starts at 65% requested duty and
reviews both rates about every five seconds. Verthash takes priority. Use
--dual-duty 5..100 to set a fixed duty instead. Without either option, both
start immediately at full duty.

On Linux, enabling `--max-temp` with `--dual-fused` checks the temperature
every 32768 nonces at `-i 15`. Both streams pause above the limit.
When `--resume-temp` is set below the limit, mining resumes at or below that
temperature. The average rates include cooling pauses.
A resume threshold below the idle temperature can leave mining paused
indefinitely.

Experimental controls include --dual-blocks (0 for a full grid, 1–8 to cap
the grid at that many blocks times the SM count) and --dual-reserve (0–8192
bytes of extra shared memory per Verthash IO block). Both default to zero.
Ctrl+C stops both algorithms and prints the dual mining summary with
per-algo average hashrate, accepted and rejected shares. Elapsed time and
rates exclude pre-selftest initialization.

For an offline GPU benchmark, run from the repository root with a valid dataset.

```sh
python3 tests/dual_gpu.py ./ccminer /path/to/verthash.dat --seconds 90 --primary 15 >run.log 2>&1
python3 tests/dual_summary.py run.log
```

The harness uses local TCP sockets and polls GPU 0 with nvidia-smi, stopping
at 86 degrees Celsius by default. It checks SHA3t submissions with hashlib.
Verthash uses its built-in CPU/GPU self-test. The simulated primary pool
acknowledges submissions without independent verification. The summary weights
each paired window by duration and excludes the primary-only baseline.
The earlier two-process supervisor remains available via dual.py.

`tests/dual_summary.py` reads a dual log and reports the weighted average
Verthash/SHA3t hashrate. It accepts both old log lines (no ``batch``/``dt``
fields) and new debug lines (``| duty N% batch N dt N.NNN`` with microsecond
precision).

#### Experimental fused Linux kernel

Use `--dual-fused N` with `-i 15 --dual-intensity 21` (41 is a recommended
example). Fused mode only runs when `--dual-fused` is given; without it there
is no fused mode. Without `--auto-tune`, N is a fixed ratio and is unchanged;
the ratio caps SHA3t work per Verthash nonce. `--dual-fused` no longer
conflicts with `--auto-tune`: tuning starts at `min(41, N)` with upper bound
`N` and targets about 206 kH/s Verthash and 8–10 MH/s SHA3t per GPU —
targets only, no guarantee.
Each active block assigns four warps to Verthash and one to SHA3t. A
secondary worker supplies its own job header, threshold and nonce range. The
two algorithms keep independent CPU share verification and Stratum submission
paths. A completed kernel contributes to both rate counters in the same
reporting interval.

The SHA3t intensity also caps the range per launch. Verthash continues alone
when no secondary range is ready. SHA3t waits for Verthash work. Fused mode
remains incompatible with fixed duty (`--dual-duty`) and nonzero secondary
grid limits (`--dual-blocks`). The separate-stream mode remains available by
omitting the fused option. The temperature cutoff used in benchmarking
belongs to the external test runner. The fused option itself does not enforce
a temperature limit.

GTX 1050 Ti example:

```sh
./ccminer -a verthash -d 0 -o stratum+tcp://POOL1:PORT -u WALLET1 -p x \
  --verthash-data ./verthash.dat --dual-algo sha3t \
  --dual-url stratum+tcp://POOL2:PORT --dual-user WALLET2 --dual-pass x \
  -i 15 --dual-intensity 21 --dual-fused 44 --auto-tune
```

`--dual-fused 44 --auto-tune` starts at 41. The ratio re-evaluates after five
accumulated seconds of completed paired batches; unpaired batches and cooling
time do not count. It decreases by one when Verthash falls below 206 kH/s or
SHA3t exceeds 10 MH/s per GPU. It increases by one when Verthash is at least
207 kH/s and SHA3t is below 8 MH/s. The ratio stays within 1 to N. SHA3t is
notified on resume. The console window and final summary include wall time
spent cooling, and the real-time API displays zero while paused. Multi-GPU
retains the original wall-window tuner. `--benchmark` and API control are
unsupported in fused mode.

On Linux with `--max-temp`, NVML thermal adaptive auto-tune replaces the
fixed delay levels with a continuous delay: at `h` degrees below the
`--max-temp` target the delay is `160 * clamp((9 - h) / 9, 0, 1)^3` ms,
smoothed each update, with a 110 ms floor at <= 1 C margin and 160 ms at
the limit or an invalid sensor. The per-GPU nonce cap bands (32768 down
to 16384/8192/4096/2048) are unchanged, recovery steps one band at a
time with 2 C hysteresis. The original `--max-temp`/`--resume-temp`
pause remains; fan control is untouched, and the wall rate includes the
delays.

`--dual-lock-ratio` freezes the fused ratio at `--dual-fused N`: with
`--dual-fused 41 --auto-tune --dual-lock-ratio --max-temp 78 --resume-temp 75`
the ratio stays exactly 41 while NVML thermal control still adjusts the
nonce cap and delay around the 78 C target (resume at 75 C). A locked
reconfiguration is rejected unless both `--auto-tune` and `--dual-fused N`
are given.

While thermally limited (nonzero delay), the single-GPU fused ratio tuner
skips that batch so SHA3t is not starved during throttling: the effective
ratio holds until the next non-limited window.

RainbowMiner integration: the `Ccminer` class must expose the second (dual
SHA3t) fields and be configured with both algorithms, Verthash as primary and
SHA3t as secondary. The miner does not set up pools or wallets automatically;
both pool URLs and credentials must be provided on the command line.
