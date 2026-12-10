#!/usr/bin/env python3
"""Runs the ONNX graph that examples/onnx_check.rs wrote in ONNX Runtime (CPU) and compares
its outputs with the CPU backend's, which that example wrote beside it.

    .venv-onnx/bin/python -I tools/onnx-check.py OUT_DIR

Prints the largest absolute difference of each output; exits 1 if any is above the
tolerance of DIFFERENCES.md for f32 (1e-3, loosened here to 2e-3 for ONNX Runtime's own
kernels).
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

TOLERANCE = 2e-3
LEN = 19
BATCH = 3


def load(d: Path, name: str) -> np.ndarray:
    return np.fromfile(d / f"{name}.bin", dtype="<f4")


def main() -> int:
    d = Path(sys.argv[1])
    model = onnx.load(str(d / "model.onnx"))
    onnx.checker.check_model(model, full_check=True)
    meta = {p.key: p.value for p in model.metadata_props}
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    feeds = {}
    for i in sess.get_inputs():
        c = i.shape[1]
        h, w = i.shape[2], i.shape[3]
        feeds[i.name] = load(d, i.name).reshape(BATCH, c, h, w)
    out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))

    pc = int(meta["katago.numPolicyChannels"])
    # The CPU's spatial outputs are NHWC.
    want = {
        "OutputPolicy": load(d, "policy").reshape(BATCH, LEN, LEN, pc).transpose(0, 3, 1, 2),
        "OutputPolicyPass": load(d, "policy_pass").reshape(BATCH, pc, 1, 1),
        "OutputValue": load(d, "value").reshape(BATCH, -1, 1, 1),
        "OutputScoreValue": load(d, "score_value").reshape(BATCH, -1, 1, 1),
        "OutputOwnership": load(d, "ownership").reshape(BATCH, 1, LEN, LEN),
    }
    # Scale 8 leaves the outputs divided by 8, decoded with outputScaleMultiplier.
    scale = 8.0 if meta["katago.build.scale8Applied"] == "true" else 1.0
    print(f"scale8Applied {meta['katago.build.scale8Applied']}, outputScaleMultiplier {meta['katago.postProcess.outputScaleMultiplier']}")
    mask = feeds["InputMask"]
    worst = 0.0
    for name, w in want.items():
        got = out[name] * scale
        if got.shape != w.shape:
            print(f"{name}: shape {got.shape}, expected {w.shape}")
            return 1
        diff = np.abs(got - w)
        if w.shape[2] == LEN:
            # Off the board the values mean nothing.
            diff = diff * mask
        m = float(diff.max())
        worst = max(worst, m)
        print(f"{name}: max |diff| {m:.3e}  (max |value| {float(np.abs(w).max()):.3e})")
    print(f"nodes {len(model.graph.node)}, initializers {len(model.graph.initializer)}")
    print("OK" if worst <= TOLERANCE else "TOO FAR")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
