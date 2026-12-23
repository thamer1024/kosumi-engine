#!/usr/bin/env python3
"""Runs KataGo's GTP kata-raw-nn on each position of a positions file and saves the outputs.

Usage:
  tools/capture-rawnn.py POSITIONS.txt OUT.jsonl [--human] [--model MODEL] [--timeout SECONDS]

POSITIONS.txt comes from tools/make-rawnn-positions.py. One JSON line per position is written
to OUT.jsonl as soon as it is read: {"id", "symmetry", and each kata-raw-nn key with its values,
NAN as null}. Positions already in OUT.jsonl are skipped, so an interrupted run resumes.
Progress goes to logs/capture-rawnn.log (watch with: tail -f logs/capture-rawnn.log).

Uses build/katago-1.19.0/katago (Eigen CPU), the b10c128 model (or --model, a path) and
tests/data/config/gtp_rawnn.cfg.
With --human, also loads the human model and runs kata-raw-human-nn with humanSLProfile
rank_5k instead.
"""
import argparse
import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAIN_MODEL = ROOT / "reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"
HUMAN_MODEL = ROOT / "reference/model/b18c384nbt-humanv0.bin.gz"


class Gtp:
    def __init__(self, human, timeout, model):
        cmd = ["timeout", "--kill-after=10", str(timeout), str(ROOT / "build/katago-1.19.0/katago"), "gtp",
               "-model", str(model), "-config", str(ROOT / "tests/data/config/gtp_rawnn.cfg"),
               "-override-config", f"logDir={ROOT / 'build/katago-logs'}"]
        if human:
            cmd += ["-human-model", str(HUMAN_MODEL)]
        (ROOT / "build/capture").mkdir(parents=True, exist_ok=True)
        self.stderr = open(ROOT / "build/capture/rawnn.stderr", "w")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True)

    def send(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"KataGo exited during: {command}")
            if line.strip() == "" and lines:
                break
            if line.strip():
                lines.append(line.rstrip("\n"))
        text = "\n".join(lines)
        if not text.startswith("="):
            raise RuntimeError(f"{command}: {text}")
        return text[1:].strip()

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.stderr.close()


def parse_raw_nn(text, size):
    tokens = text.split()
    out = {}
    i = 0
    while i < len(tokens):
        key = tokens[i]
        n = size * size if key in ("policy", "whiteOwnership") else 1
        vals = [None if t == "NAN" else float(t) for t in tokens[i + 1:i + 1 + n]]
        out[key] = vals if n > 1 else vals[0]
        i += 1 + n
    out["symmetry"] = int(out["symmetry"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("positions")
    ap.add_argument("out")
    ap.add_argument("--human", action="store_true")
    ap.add_argument("--model", default=str(MAIN_MODEL))
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}
    positions = [l.split() for l in pathlib.Path(args.positions).read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs/capture-rawnn.log", "a")
    start = time.time()

    def write_log(msg):
        log.write(f"{time.strftime('%H:%M:%S')} {msg} total={time.time() - start:.1f}s\n")
        log.flush()

    gtp = Gtp(args.human, args.timeout, args.model)
    if args.human:
        gtp.send("kata-set-param humanSLProfile rank_5k")
    with open(out_path, "a") as out:
        for n, (pid, size, rules, komi, symmetry, *moves) in enumerate(positions, 1):
            if pid in done:
                write_log(f"SKIP {n}/{len(positions)} {pid}")
                continue
            t0 = time.time()
            write_log(f"START {n}/{len(positions)} {pid}")
            gtp.send(f"boardsize {size}")
            gtp.send("clear_board")
            gtp.send(f"kata-set-rules {rules}")
            gtp.send(f"komi {komi}")
            for m in moves:
                color, loc = m.split(":")
                gtp.send(f"play {color} {loc}")
            command = "kata-raw-human-nn" if args.human else "kata-raw-nn"
            result = parse_raw_nn(gtp.send(f"{command} {symmetry}"), int(size))
            out.write(json.dumps({"id": pid, **result}) + "\n")
            out.flush()
            write_log(f"END {n}/{len(positions)} {pid} item={time.time() - t0:.1f}s")
    gtp.close()
    write_log("DONE")


main()
