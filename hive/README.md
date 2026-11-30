# HiveOS custom miner

`hive/` contains the callbacks HiveOS expects from a custom miner. They use the
stock custom-miner variables (`CUSTOM_URL`, `CUSTOM_ALGO`, `CUSTOM_TEMPLATE`,
`CUSTOM_PASS`, `CUSTOM_USER_CONFIG`) and the binary/telnet API on port `4068`.
The miner is registered as `ccminer-kudaraidee-linux`, matching the archive name
and the single root folder inside it.

## Files

| File | Purpose |
| :-- | :-- |
| `h-manifest.conf` | Miner name, version, config/log paths and API port. |
| `h-config.sh` | Writes `CUSTOM_CONFIG_FILENAME` from the wallet/rig settings. |
| `h-run.sh` | Starts `./ccminer -b 127.0.0.1:$MINER_API_PORT <config>`. |
| `h-stats.sh` | Publishes `$khs` and `$stats` JSON for the HiveOS agent. |
| `package.sh` | Creates `ccminer-kudaraidee-linux-v<version>.tar.gz` for installation. |

The `.sh` files are executable in git; HiveOS requires that.

## Build and install

On a machine with the CUDA 11.8 toolkit:

```bash
./build.sh
./hive/package.sh
```

Copy `ccminer-kudaraidee-linux-v1.4.0.tar.gz` to the rig (for example with
`hive-shell` or scp) and install it with:

```bash
custom-get https://example.org/ccminer-kudaraidee-linux-v1.4.0.tar.gz
```

`custom-get` strips `-v1.4.0.tar.gz` from the filename and installs the single
root folder as `/hive/miners/custom/ccminer-kudaraidee-linux`. Do not rename the
archive or the root folder: a mismatch makes the agent report
`No ccminer-kudaraidee-linux/h-manifest.conf`.

The archive also contains `libgomp.so.1` (Ubuntu 18.04 gcc-8 build, LGPL with
the GCC Runtime Library Exception), and `h-run.sh` prepends the miner directory
to `LD_LIBRARY_PATH`. This avoids the `libgomp.so.1: cannot open shared object
file` error on HiveOS images that do not ship the OpenMP runtime.

`custom-get` keeps a copy of the archive in
`/hive/miners/custom/downloads/`. If you reinstall the same version after the
archive has changed (for example the corrected v1.4.0 package), use `-f` so the
cached copy is discarded:

```bash
custom-get https://example.org/ccminer-kudaraidee-linux-v1.4.0.tar.gz -f
```

Without `-f` the old cached file is reused and the extracted folder names in
the error message still show `ccminer-kudaraidee/`. Check the cached archive
with `sha256sum /hive/miners/custom/downloads/ccminer-kudaraidee-linux-v1.4.0.tar.gz`
and compare it with the digest on the GitHub release page.

Then select **Custom** as the miner in the Flight Sheet, choose
`ccminer-kudaraidee-linux` and fill in:

| Field | Value |
| :-- | :-- |
| Coin | Any coin; the algo is taken from the Algo field |
| Algo | ccminer `-a` name, e.g. `kawpow`, `nebhash`, `ethash` |
| URL | Pool URL, including `stratum+ssl://` when needed |
| Wallet | Template passed to `-u`, e.g. `wallet.worker` |
| Password | Passed to `-p`, e.g. `c=NEB` or `x=password` |

Everything in **User config** is appended verbatim. The archive includes the
official consensus-pinned `neb-datasets.bin` (SHA256
`57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174`) from
ForgeMiner v2.1.2, so Nebhash works with no extra option: `h-run.sh` starts the
miner in its own directory and ccminer uses `neb-datasets.bin` by default.

You only need `--neb-dataset=PATH` if you replace the bundled file or keep it
somewhere else. The pool's `dataset_hash` is checked at subscribe time; a
mismatched file is refused.

## Stats

`h-stats.sh` reads `summary` and `threads` from the binary API and emits:

- `$khs` — total hashrate in kH/s, summed from per-GPU `KHS=` (falls back to
  the summary's total `KHS` when per-GPU data is missing)
- `$stats` — JSON with `hs`, `khs`, `hs_units: "khs"`, `total_khs`, `temp`,
  `fan`, `uptime`, `ar: [accepted, rejected]`, `bus_numbers`, `algo` and `ver`

The API is queried on `127.0.0.1` first and then `localhost`, because some
HiveOS images resolve `localhost` to IPv6 while ccminer binds only IPv4.
A GPU reporting `TEMP=0.0` is treated as not mining and contributes `0` to
`$khs`. If the API cannot be reached, `$khs` is `0` and `$stats` is an empty
but valid JSON object, so the agent keeps reporting instead of breaking.

The API port is fixed at `4068` in `h-manifest.conf`; do not pass a different
`-b` value in User config unless you edit the manifest too.
