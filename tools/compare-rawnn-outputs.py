#!/usr/bin/env python3
"""Compares raw net outputs of all positions with KataGo Eigen's, to see how far each run is.

Usage:
  tools/compare-rawnn-outputs.py EXPECTED.jsonl RUN.txt [RUN.txt ...]

EXPECTED.jsonl is tests/data/rawnn/b10c128.katago.jsonl (from tools/capture-rawnn.py).
Each RUN.txt is either KataGo's GTP output for tests/data/rawnn/all.gtp, or the output of
`examples/rawnn ... all`; the outputs are matched to the positions of positions.txt in order.
For each run, prints the largest and mean differences of the win probability, the lead, the
score, the policy and the ownership, and the positions with the largest lead differences.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_text(path):
    raw = pathlib.Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = raw.decode(enc)
            if "symmetry" in text:
                return text
        except UnicodeDecodeError:
            pass
    raise SystemExit(f"{path}: cannot read")


def parse_run(path, sizes):
    tokens = read_text(path).split()
    starts = [i for i, t in enumerate(tokens) if t == "symmetry"]
    outs = []
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(tokens)
        size = sizes[n]
        out = {}
        j = i
        while j < end:
            key = tokens[j]
            if key in ("policy", "whiteOwnership"):
                vals = tokens[j + 1:j + 1 + size * size]
                out[key] = [None if v == "NAN" or float(v) < 0 and key == "policy" else float(v) for v in vals]
                j += 1 + size * size
            elif j + 1 < end and key[0].isalpha():
                try:
                    out[key] = float(tokens[j + 1])
                except ValueError:
                    pass
                j += 2
            else:
                j += 1
        outs.append(out)
    return outs


def main():
    expected = [json.loads(l) for l in pathlib.Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    positions = [l.split() for l in (ROOT / "tests/data/rawnn/positions.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    sizes = [int(p[1]) for p in positions]
    by_id = {e["id"]: e for e in expected}
    for run in sys.argv[2:]:
        outs = parse_run(run, sizes)
        if len(outs) != len(positions):
            print(f"{run}: {len(outs)} outputs for {len(positions)} positions")
            continue
        diffs = {k: [] for k in ("whiteWin", "whiteLead", "whiteScoreSelfplay", "policy", "whiteOwnership")}
        leads = []
        for p, out in zip(positions, outs):
            e = by_id[p[0]]
            for k in ("whiteWin", "whiteLead", "whiteScoreSelfplay"):
                diffs[k].append(abs(out[k] - e[k]))
            leads.append((abs(out["whiteLead"] - e["whiteLead"]), p[0], out["whiteLead"], e["whiteLead"]))
            for k in ("policy", "whiteOwnership"):
                d = [abs(a - b) for a, b in zip(out[k], e[k]) if a is not None and b is not None]
                diffs[k].append(max(d) if d else 0.0)
        print(f"== {run} ({len(outs)} positions)")
        for k, d in diffs.items():
            print(f"  {k:20s} max {max(d):.4g}  mean {sum(d) / len(d):.4g}")
        leads.sort(reverse=True)
        print("  largest lead differences: " + ", ".join(f"{i} {a:.3f}/{b:.3f}" for _, i, a, b in leads[:5]))


main()
