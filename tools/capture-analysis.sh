#!/usr/bin/env bash
# Runs the C++ KataGo analysis engine on a request file and saves its responses.
#
# Usage:
#   tools/capture-analysis.sh REQUESTS.jsonl [TIMEOUT_SECONDS]
#
# Writes REQUESTS.katago.jsonl (stdout) next to the request file, and the stderr of the run
# to build/capture/NAME.stderr. Uses build/katago-1.19.0/katago (Eigen CPU), the b10c128 model and
# tests/data/config/analysis_threads4.cfg, with logs under build/katago-logs.
# Extra overrides can be given in the OVERRIDE environment variable ("key=value, ...").
# HUMAN=1 also passes the b18c384nbt-humanv0 model as -human-model. MODEL=FILE uses the model
# reference/model/FILE instead of b10c128.
set -euo pipefail

[ $# -ge 1 ] || { sed -n '4p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
requests=$1
limit=${2:-120}
repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
name=$(basename -- "$requests" .jsonl)
out="${requests%.jsonl}.katago.jsonl"
mkdir -p -- "$repo_root/build/capture"
overrides="logDir=$repo_root/build/katago-logs"
[ -n "${OVERRIDE:-}" ] && overrides="$overrides, $OVERRIDE"

human_args=()
[ -n "${HUMAN:-}" ] && human_args=(-human-model "$repo_root/reference/model/b18c384nbt-humanv0.bin.gz")

timeout --kill-after=10 "$limit" "$repo_root/build/katago-1.19.0/katago" analysis \
    -model "$repo_root/reference/model/${MODEL:-kata1-b10c128-s1141046784-d204142634.txt.gz}" \
    "${human_args[@]}" \
    -config "$repo_root/tests/data/config/analysis_threads4.cfg" \
    -override-config "$overrides" \
    <"$requests" >"$out" 2>"$repo_root/build/capture/$name.stderr"
echo "wrote $out ($(wc -l <"$out") lines)"
