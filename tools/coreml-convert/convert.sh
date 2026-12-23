#!/bin/bash
# Builds coreml-convert under build/coreml-convert, then converts each model given to a Core ML
# package under build/coreml-packages and compiles it with `xcrun coremlcompiler` into OUT_DIR
# (models/coreml by default): OUT_DIR/NAME.19x19.mlmodelc, which kosumi-engine loads with
# MF_ENGINE=ane and KOSUMI_COREML_DIR=OUT_DIR. Mac only; needs Xcode, cmake, ninja, protobuf,
# abseil and pkg-config.
#
# Beside each, the model's header is written with `kosumi-engine net-header`
# (OUT_DIR/NAME.kosumi-net.json), which starts the engine on the Neural Engine without the model
# file. That needs target/release/kosumi-engine, built with `cargo build --release`.
#
# With -e, the nets are converted without the mask's work, for boards that all fill them
# (requireMaxBoardSize = true): OUT_DIR/NAME.19x19.exact.mlmodelc, beside the one with the mask.
#
# Usage: tools/coreml-convert/convert.sh [-o OUT_DIR] [-e] MODEL_FILE...
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$root/models/coreml"
packages="$root/build/coreml-packages"
if [ "${1:-}" = "-o" ]; then
  out="$2"
  shift 2
fi
# The converter's arguments after the folder: the net's size, and `exact` with -e.
size=()
if [ "${1:-}" = "-e" ]; then
  size=(19 19 exact)
  shift
fi
if [ $# -eq 0 ]; then
  echo "Usage: $0 [-o OUT_DIR] [-e] MODEL_FILE..." >&2
  exit 2
fi

engine="$root/target/release/kosumi-engine"
if [ ! -x "$engine" ]; then
  echo "$engine is not built: run cargo build --release first, for the nets' headers" >&2
  exit 2
fi
build="$root/build/coreml-convert"
cmake -S "$root/tools/coreml-convert" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C "$build"
mkdir -p "$out" "$packages"

for model in "$@"; do
  echo "== $model"
  start=$(date +%s)
  package="$("$build/coreml-convert" "$model" "$packages" ${size[@]+"${size[@]}"})"
  xcrun coremlcompiler compile "$package" "$out" > /dev/null
  compiled="$out/$(basename "${package%.mlpackage}").mlmodelc"
  echo "$(date '+%H:%M:%S') $compiled in $(( $(date +%s) - start )) s"
  du -sh "$package" "$compiled"
  echo "header: $("$engine" net-header -model "$model" -output "$out")"
done
