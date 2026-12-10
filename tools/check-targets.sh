#!/usr/bin/env bash
# Runs `cargo check --all-targets` for every device target (no linking): Android, iOS, Windows and macOS.
# Prints one line per target: name, ok or FAIL, seconds. Errors go to build/check-TARGET.txt.
set -uo pipefail
repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$repo_root"
mkdir -p build
status=0
# Each target on the CPU, with wgpu (Metal, Vulkan, DirectX 12) as the devices use it, and with
# the Metal backend (Metal Fused on Apple's systems).
for t in aarch64-linux-android aarch64-apple-ios x86_64-pc-windows-msvc aarch64-apple-darwin x86_64-apple-darwin; do
    for features in "" wgpu metal; do
        start=$SECONDS
        if cargo check -q --target "$t" --all-targets ${features:+--features "$features"} \
            2>"build/check-$t${features:+-$features}.txt"; then
            result=ok
        else
            result=FAIL
            status=1
        fi
        echo "$t ${features:-cpu} $result $((SECONDS - start))s"
    done
done
exit $status
