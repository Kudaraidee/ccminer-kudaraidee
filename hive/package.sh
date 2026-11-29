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

if [[ -z $miner_name || -z $version ]]; then
	echo "CUSTOM_NAME and CUSTOM_VERSION must be set in $manifest" >&2
	exit 1
fi

if [[ ! -x $binary ]]; then
	"$srcdir/build.sh"
fi

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
minerdir="$stage/$miner_name"
mkdir -p "$minerdir"

install -m 0755 "$binary" "$minerdir/ccminer"
install -m 0755 "$here/h-config.sh" "$minerdir/h-config.sh"
install -m 0755 "$here/h-run.sh" "$minerdir/h-run.sh"
install -m 0755 "$here/h-stats.sh" "$minerdir/h-stats.sh"
install -m 0644 "$manifest" "$minerdir/h-manifest.conf"
install -m 0644 "$here/README.md" "$minerdir/README.md"

archive="$srcdir/${miner_name}-v${version}.tar.gz"
tar -czf "$archive" -C "$stage" "$miner_name"
echo "$archive"
