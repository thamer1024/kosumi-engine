#!/usr/bin/env python3
"""Picks positions from the random games in tests/data/nninputs/ for comparing raw net outputs.

Usage: tools/make-rawnn-positions.py > tests/data/rawnn/positions.txt

Each output line is: ID SIZE RULES KOMI SYMMETRY MOVES..., where each move is COLOR:GTP_MOVE.
Positions are prefixes of each game, every STEP moves, up to the first two passes in a row
(so that no position is in an encore or finished), with komi and symmetry varied by position.
"""
import gzip
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
STEP = 23
KOMIS = ["7.5", "6.5", "0.5", "-3", "9", "5.5"]


def main():
    games = ROOT / "tests/data/nninputs_games.txt"
    n = 0
    print("# ID SIZE RULES KOMI SYMMETRY MOVES... : tools/make-rawnn-positions.py")
    for line in games.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        seed, size, rules = line.split()[:3]
        if "SPIGHT" in rules:
            continue  # Not supported by the b10c128 model (version 8).
        nnlen = line.split()[6]
        path = ROOT / f"tests/data/nninputs/{seed}-{size}-{rules}-{nnlen}.jsonl.gz"
        moves = []
        with gzip.open(path, "rt") as f:
            for row in f:
                d = json.loads(row)
                if "move" in d:
                    if d["move"].lower() == "pass" and moves and moves[-1].endswith(":pass"):
                        moves.pop()
                        break
                    moves.append(f"{d['pla']}:{d['move'].lower() if d['move'].lower() == 'pass' else d['move']}")
        for count in range(0, len(moves) + 1, STEP):
            print(f"{seed}-{count} {size} {rules} {KOMIS[n % len(KOMIS)]} {n % 8} {' '.join(moves[:count])}".rstrip())
            n += 1


main()
