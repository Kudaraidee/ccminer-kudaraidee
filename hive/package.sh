#!/usr/bin/env bash
# Build the HiveOS custom-miner archive expected by /hive/miners/custom/custom-get.
# custom-get derives the install directory from the archive name by stripping
# "-v<version>.tar.gz", so the archive name, its single root folder, and
# CUSTOM_NAME in h-manifest.conf must all match.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
srcdir="$(cd "$here/.." && pwd)"
manifest="$here/h-manifest.conf"
miner_name="$(sed -n 's/^CUSTOM_NAME=//p' "$manifest" | head -n 1)"
version="$(sed -n 's/^CUSTOM_VERSION=//p' "$manifest" | head -n 1)"
binary="$srcdir/build-linux/ccminer"

# HiveOS images do not always ship libgomp.so.1. Bundle an old, widely
# compatible build (Ubuntu 18.04 gcc-8; needs only glibc <= 2.17) so the miner
# starts without touching the rig's apt repo.
libgomp="$here/libgomp.so.1"
libgomp_deb_url="http://archive.ubuntu.com/ubuntu/pool/main/g/gcc-8/libgomp1_8.4.0-1ubuntu1~18.04_amd64.deb"
libgomp_deb_sha="2fb511a931d0510d22313fad065c951e04431d75d4e6160e1d80d29e88748c8a"
libgomp_sha="52f2fd740a867ec93bb8404372f6c6e06690be52933911517fd03f16ac5fd322"

# The NEB dataset is consensus-pinned. Bundle the official copy so a HiveOS
# install works without a separate download and without --neb-dataset=PATH.
dataset="$here/neb-datasets.bin"
dataset_archive_url="https://github.com/0xHashRaptor/ForgeMiner/releases/download/v2.1.2/ForgeMiner-2.1.2-linux.tar.gz"
dataset_archive_sha="95d3071e031ca266ff7504a01e7f66c8bae2a2fd6fa01445c7d0ca4e87965367"
dataset_sha="57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174"

if [[ -z $miner_name || -z $version ]]; then
	echo "CUSTOM_NAME and CUSTOM_VERSION must be set in $manifest" >&2
	exit 1
fi

if [[ ! -x $binary ]]; then
	"$srcdir/build.sh"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ ! -f $libgomp ]]; then
	echo "Downloading libgomp.so.1 (Ubuntu 18.04 gcc-8) ..." >&2
	curl -fsSL -o "$tmp/libgomp1.deb" "$libgomp_deb_url"
	echo "$libgomp_deb_sha  $tmp/libgomp1.deb" | sha256sum -c - >/dev/null
	dpkg-deb -x "$tmp/libgomp1.deb" "$tmp/root"
	install -m 0755 "$tmp/root/usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0" "$libgomp"
fi
echo "$libgomp_sha  $libgomp" | sha256sum -c - >/dev/null

if [[ ! -f $dataset ]]; then
	echo "Downloading official NEB dataset (ForgeMiner v2.1.2) ..." >&2
	curl -fsSL -o "$tmp/forgeminer.tar.gz" "$dataset_archive_url"
	echo "$dataset_archive_sha  $tmp/forgeminer.tar.gz" | sha256sum -c - >/dev/null
	mkdir -p "$tmp/dataset"
	tar -xzf "$tmp/forgeminer.tar.gz" -C "$tmp/dataset" neb-datasets.bin
	install -m 0644 "$tmp/dataset/neb-datasets.bin" "$dataset"
fi
echo "$dataset_sha  $dataset" | sha256sum -c - >/dev/null

stage="$tmp/stage"
minerdir="$stage/$miner_name"
mkdir -p "$minerdir"

install -m 0755 "$binary" "$minerdir/ccminer"
install -m 0755 "$libgomp" "$minerdir/libgomp.so.1"
install -m 0644 "$dataset" "$minerdir/neb-datasets.bin"
install -m 0755 "$here/h-config.sh" "$minerdir/h-config.sh"
install -m 0755 "$here/h-run.sh" "$minerdir/h-run.sh"
install -m 0755 "$here/h-stats.sh" "$minerdir/h-stats.sh"
install -m 0644 "$manifest" "$minerdir/h-manifest.conf"
install -m 0644 "$here/README.md" "$minerdir/README.md"

archive="$srcdir/${miner_name}-v${version}.tar.gz"
tar -czf "$archive" -C "$stage" "$miner_name"
echo "$archive"
