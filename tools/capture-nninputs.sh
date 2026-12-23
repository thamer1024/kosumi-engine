#!/usr/bin/env bash
# Runs tools/cpp-probe/nninputs_random for every game in tests/data/nninputs_games.txt and
# writes tests/data/nninputs/SEED-SIZE-RULES-NNLEN.jsonl.gz. Takes a few seconds.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
make -s -C "$repo_root/tools/cpp-probe"
mkdir -p "$repo_root/tests/data/nninputs"
grep -v '^#' "$repo_root/tests/data/nninputs_games.txt" | while read -r seed size rules n pass prevent nnlen breakko; do
    timeout 120 "$repo_root/build/cpp-probe-1.19.0/nninputs_random" "$seed" "$size" "$rules" "$n" "$pass" "$prevent" "$nnlen" "$breakko" \
        | gzip -9n >"$repo_root/tests/data/nninputs/$seed-$size-$rules-$nnlen.jsonl.gz"
done
du -sh "$repo_root/tests/data/nninputs"
