#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export WINEPREFIX="$tmp/test prefix"
dll="$(larp_wine_system32_dir)/d3dcompiler_47.dll"
mkdir -p "$(dirname "$dll")"

expect() {
  local rc=0
  larp_has_native_d3dcompiler >"$tmp/output" 2>&1 || rc=$?
  if [[ "$rc" != "$2" || -s "$tmp/output" ]]; then
    printf 'FAIL %s (expected %s, got %s)\n' "$1" "$2" "$rc" >&2
    cat "$tmp/output" >&2
    exit 1
  fi
}

# Write just the header fields file needs, including a Wine marker at 0x40.
header() { printf '%b' "$2" | dd of="$dll" bs=1 seek="$1" conv=notrunc status=none; }
expect missing 1
truncate -s 2000000 "$dll"
expect zeros 1
header 0 MZ
header 60 '\x80\0\0\0Wine builtin DLL'
header 128 'PE\0\0\x64\x86'
header 148 '\xf0\0\x22\x20\x0b\x02'
header 220 '\x03'
mv "$dll" "$tmp/target"
ln -s "$tmp/target" "$dll"
expect linked-x64-dll 0
header 150 '\x22\0'
expect executable 1
header 150 '\x22\x20'
header 132 '\x41\xa6'
expect arm64ec 1
header 132 '\x4c\x01'
header 152 '\x0b\x01'
expect i386 1
