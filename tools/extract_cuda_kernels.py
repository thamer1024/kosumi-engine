#!/usr/bin/env python3
"""Writes the device code of KataGo 1.19.0's CUDA backend into one source for NVRTC.

KataGo compiles reference/katago-src/cpp/neuralnet/cudahelpers.cu with nvcc. That file
includes cudaflashmma.cuh and cudaandrocmhelpers.inc, which mix the GPU kernels (__global__ and
__device__ functions) with their host launchers (C++ with <<<...>>>). This engine ports the
launchers to Rust and compiles the kernels with NVRTC, so this tool first resolves the
KATAGO_GPU_CUDA and KATAGO_GPU_HIP conditions as a CUDA build does, dropping the ROCm code, and
then keeps, in their order:

  - every other preprocessor line,
  - every top-level item whose declaration says __global__, __device__, __shared__ or
    __constant__ (with its template line), recursing into namespaces,
  - the host constants the kernels may read (static const, constexpr, static_assert),

and drops the host functions. Nothing kept is changed. The #includes that only the
dropped host code uses (<stdexcept> and <string>, which NVRTC does not have, and
tensorlimits.h) are dropped too. A prelude written here stands in for what cudahelpers.cu and the headers define
before the include (the macros KATAGO_GPU_*, activations.h's constants, and
CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE from cudaandrocmhelpers.h), each copied from those files.

Run from the repository root:

    python3 tools/extract_cuda_kernels.py
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
NN = ROOT / "reference/katago-src/cpp/neuralnet"
OUT = ROOT / "crates/kosumi-engine/src/nn/cuda/kernels/katago_kernels.cu"

DEVICE = re.compile(r"__global__|__device__|__shared__|__constant__")
HOST_CONSTANT = re.compile(r"^(static\s+const\b|static\s+constexpr\b|constexpr\b|static_assert\b)")
DROPPED_INCLUDES = {
    "#include <stdexcept>",
    "#include <string>",
    '#include "../neuralnet/tensorlimits.h"',
}


CONDITIONAL = re.compile(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b\s*(\w*)")
PLATFORMS = {"KATAGO_GPU_CUDA": True, "KATAGO_GPU_HIP": False}


def cuda_only(src):
    """src as a CUDA build reads it: the #ifdef and #ifndef of PLATFORMS resolved, with every
    other condition left as it is."""
    out = []
    # For each open condition, whether its current branch is compiled, "done" once a compiled
    # branch has ended, or None if not resolved.
    branches = []
    for line in src.splitlines(keepends=True):
        if re.match(r"\s*#\s*(el)?if\b.*KATAGO_GPU_(CUDA|HIP)\b", line):
            sys.exit(f"a platform condition other than #ifdef and #ifndef: {line!r}")
        m = CONDITIONAL.match(line)
        word = m.group(1) if m else None
        resolved = False
        if word in ("if", "ifdef", "ifndef"):
            defined = PLATFORMS.get(m.group(2)) if word != "if" else None
            branches.append(defined if defined is None or word == "ifdef" else not defined)
            resolved = defined is not None
        elif word is not None and branches[-1] is not None:
            resolved = True
            if word == "else":
                branches[-1] = branches[-1] is False
            elif word == "elif" and branches[-1] is False:
                # The skipped branch was the platform's, so this one starts the condition.
                line = re.sub(r"#\s*elif", "#if", line, count=1)
                branches[-1] = None
                resolved = False
            elif word == "elif":
                branches[-1] = "done"
        if not resolved and not any(b is False or b == "done" for b in branches):
            out.append(line)
        if word == "endif":
            branches.pop()
    return "".join(out)


def items(src):
    """Top-level pieces of C++ source: ('ws', text), ('comment', text), ('pp', line), or
    ('item', text) for a declaration or definition, with the text exactly as written."""
    out = []
    i, n = 0, len(src)
    while i < n:
        j = i
        while j < n and src[j] in " \t\r\n":
            j += 1
        if j > i:
            out.append(("ws", src[i:j]))
            i = j
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(("comment", src[i:j]))
            i = j
            continue
        if src.startswith("/*", i):
            j = src.index("*/", i) + 2
            out.append(("comment", src[i:j]))
            i = j
            continue
        if src[i] == "#":
            j = i
            while True:
                k = src.find("\n", j)
                k = n if k < 0 else k
                if src[k - 1] == "\\":
                    j = k + 1
                    continue
                break
            out.append(("pp", src[i:k]))
            i = k
            continue
        j = end_of_item(src, i)
        out.append(("item", src[i:j]))
        i = j
    return out


def end_of_item(src, i):
    """The end of the declaration or definition starting at i: after its ';' or its closing
    brace (and a ';' that follows it)."""
    n = len(src)
    depth = par = 0
    j = i
    while j < n:
        if src.startswith("//", j):
            j = src.index("\n", j)
            continue
        if src.startswith("/*", j):
            j = src.index("*/", j) + 2
            continue
        c = src[j]
        if c in "\"'":
            j += 1
            while src[j] != c:
                j += 2 if src[j] == "\\" else 1
            j += 1
            continue
        if c == "(":
            par += 1
        elif c == ")":
            par -= 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and par == 0:
                j += 1
                k = j
                while k < n and src[k] in " \t\r\n":
                    k += 1
                return k + 1 if k < n and src[k] == ";" else j
        elif c == ";" and depth == 0 and par == 0:
            return j + 1
        j += 1
    sys.exit(f"unterminated item at {src[i:i+80]!r}")


def head(text):
    return text.split("{", 1)[0]


def device_part(src):
    """The kept pieces of src, joined."""
    out = []
    for kind, text in items(src):
        if kind in ("ws", "comment"):
            out.append(text)
        elif kind == "pp":
            out.append("" if text.strip() in DROPPED_INCLUDES else text)
        elif re.match(r"namespace\b", text):
            open_at = text.index("{")
            close_at = text.rindex("}")
            out.append(text[: open_at + 1] + device_part(text[open_at + 1 : close_at]) + text[close_at:])
        elif DEVICE.search(head(text)) or HOST_CONSTANT.match(text):
            out.append(text)
    # Collapse the blank runs the dropped host functions leave.
    return re.sub(r"\n{3,}", "\n\n", "".join(out))


def copied_line(path, pattern):
    for line in (NN / path).read_text().splitlines():
        if re.search(pattern, line):
            return line
    sys.exit(f"{pattern!r} not found in {path}")


def prelude():
    activations = [
        copied_line("activations.h", rf"ACTIVATION_{name} =")
        for name in ("IDENTITY", "RELU", "MISH", "SILU", "MISH_SCALE8")
    ]
    lines = [
        "// Written by tools/extract_cuda_kernels.py from KataGo 1.19.0 cpp/neuralnet: the device",
        "// code of cudahelpers.cu, which includes cudaflashmma.cuh and cudaandrocmhelpers.inc, as",
        "// written there, without the host launchers (ported to Rust in nn/cuda/helpers.rs).",
        "// KataGo's code is under the MIT license (THIRD_PARTY_NOTICES.md). Do not edit.",
        "",
        "// cudahelpers.cu",
        "#if __CUDA_ARCH__ >= 530",
        "#define KATAGO_GPU_SUPPORTS_FP16",
        "#endif",
        "#define KATAGO_GPU_CUDA 1",
        "#define KATAGO_GPU_SINCOSF __sincosf",
        "#define KATAGO_HAS_FLASH_MMA 1",
        "",
        "// activations.h",
        *activations,
        "",
        "// cudaandrocmhelpers.h",
        copied_line("cudaandrocmhelpers.h", r"#define CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE"),
        "",
    ]
    return "\n".join(lines) + "\n"


def main():
    parts = [
        prelude(),
        "// ---- cudaflashmma.cuh ----\n",
        device_part(cuda_only((NN / "cudaflashmma.cuh").read_text())),
        "\n// ---- cudaandrocmhelpers.inc ----\n",
        device_part(cuda_only((NN / "cudaandrocmhelpers.inc").read_text())),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(parts))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
