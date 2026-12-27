#!/usr/bin/env bash
# Builds the engine for a CPU type, optimised with a profile of its own benchmark (PGO).
#   scripts/build-release.sh CPU OUTPUT      e.g. native, apple-m1, x86-64-v3, x86-64-v4
# Needs: rustup component add llvm-tools
set -euo pipefail
cpu=${1:?CPU} out=${2:?OUTPUT}
[[ $out = /* ]] || out=$PWD/$out
cd "$(dirname "$0")/.."

host=$(rustc -vV | sed -n 's/^host: //p')
profdata=$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-profdata
[[ -x $profdata ]] || { echo "missing llvm-profdata: rustup component add llvm-tools" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
exe='' flags=''
if [[ $host = *-windows-* ]]; then
    # Native programs need Windows paths. The C runtime is linked in, so
    # that the engine runs without installing anything.
    work=$(cygpath -m "$work")
    exe=.exe flags='-Ctarget-feature=+crt-static'
fi

# --target keeps the flags away from the build scripts.
build() {
    RUSTFLAGS="-Ctarget-cpu=$cpu $flags $1" CARGO_TARGET_DIR=$work/target \
        cargo build --quiet --release --package engine --target "$host"
}
binary=$work/target/$host/release/makalu$exe

build "-Cprofile-generate=$work/raw"
"$binary" bench 12 > /dev/null
"$profdata" merge -o "$work/merged.profdata" "$work/raw"
build "-Cprofile-use=$work/merged.profdata"
cp "$binary" "$out"
"$out" bench
