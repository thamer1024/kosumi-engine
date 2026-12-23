#!/usr/bin/env bash
# Runs tools/cpp-probe/board_random for every game in tests/data/board/random_games.txt and
# writes tests/data/board/random_SEED.jsonl.gz. Takes about a second.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
make -s -C "$repo_root/tools/cpp-probe"
grep -v '^#' "$repo_root/tests/data/board/random_games.txt" | while read -r seed x y n m; do
    timeout 120 "$repo_root/build/cpp-probe-1.19.0/board_random" "$seed" "$x" "$y" "$n" "$m" \
        | gzip -9n >"$repo_root/tests/data/board/random_$seed.jsonl.gz"
done
ls -l "$repo_root"/tests/data/board/
