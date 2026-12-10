#!/usr/bin/env python3
"""Writes the OpenCL kernel sources of KataGo 1.18.1 into crates/kosumi-engine/src/nn/opencl/kernels.

Each `string OpenCLKernels::NAME = ...;` in reference/katago-src/cpp/neuralnet/openclkernels.cpp
becomes NAME.cl, holding exactly the string KataGo builds at run time: its pieces (other kernel
strings, C++ raw string literals, plain string literals, and #include'd .opencl files, which are
raw string literals themselves) joined in order. Run from the repository root:

    python3 tools/extract_opencl_kernels.py
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CPP = ROOT / "reference/katago-src/cpp"
SRC = CPP / "neuralnet/openclkernels.cpp"
OUT = ROOT / "crates/kosumi-engine/src/nn/opencl/kernels"

RAW = re.compile(r'R"([^(\s]*)\((.*?)\)\1"', re.S)
PLAIN = re.compile(r'"((?:[^"\\]|\\.)*)"')


def unescape(s):
    return s.encode("latin-1").decode("unicode_escape")


def raw_body(path):
    text = path.read_text()
    m = RAW.search(text)
    if not m:
        sys.exit(f"no raw string in {path}")
    return m.group(2)


def pieces(expr, base, known):
    """The strings an initializer expression joins, in order."""
    out = []
    i = 0
    while i < len(expr):
        if expr[i].isspace() or expr[i] == "+":
            i += 1
            continue
        if expr.startswith("OpenCLKernels::", i):
            m = re.match(r"OpenCLKernels::(\w+)", expr[i:])
            out.append(known[m.group(1)])
            i += m.end()
            continue
        if expr.startswith("#include", i):
            m = re.match(r'#include\s+"([^"]+)"', expr[i:])
            out.append(raw_body((base / m.group(1)).resolve()))
            i += m.end()
            continue
        m = RAW.match(expr, i)
        if m:
            out.append(m.group(2))
            i = m.end()
            continue
        m = PLAIN.match(expr, i)
        if m:
            out.append(unescape(m.group(1)))
            i = m.end()
            continue
        if expr.startswith("//", i):
            i = expr.index("\n", i)
            continue
        sys.exit(f"cannot parse at: {expr[i:i + 60]!r}")
    return out


def main():
    text = SRC.read_text()
    start = re.compile(r"^(?:std::)?string OpenCLKernels::(\w+)\s*=", re.M)
    known = {}
    order = []
    for m in start.finditer(text):
        # The initializer runs to the first `;` outside a string literal.
        i = m.end()
        while True:
            raw = RAW.match(text, i)
            plain = PLAIN.match(text, i)
            if raw:
                i = raw.end()
            elif plain:
                i = plain.end()
            elif text[i] == ";":
                break
            else:
                i += 1
        known[m.group(1)] = "".join(pieces(text[m.end():i], SRC.parent, known))
        order.append(m.group(1))
    OUT.mkdir(parents=True, exist_ok=True)
    for name in order:
        if name.endswith("Define"):
            continue
        (OUT / f"{name}.cl").write_text(known[name])
    for name in order:
        if name.endswith("Define"):
            print(f"{name} = {known[name]!r}")
    print(f"wrote {sum(not n.endswith('Define') for n in order)} kernels to {OUT}")


main()
