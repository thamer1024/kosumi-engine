#!/usr/bin/env bash
# Runs tools/cpp-probe/history_random for every game in tests/data/history_games.txt and
# writes tests/data/history/SEED-SIZE-RULES.jsonl.gz. Takes a few seconds.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
make -s -C "$repo_root/tools/cpp-probe"
grep -v '^#' "$repo_root/tests/data/history_games.txt" | while read -r seed size rules n pass hc prevent modes restart; do
    timeout 120 "$repo_root/build/cpp-probe-1.19.0/history_random" "$seed" "$size" "$rules" "$n" "$pass" "$hc" "$prevent" "$modes" "$restart" \
        | gzip -9n >"$repo_root/tests/data/history/$seed-$size-$rules.jsonl.gz"
done
ls -l "$repo_root"/tests/data/history/
