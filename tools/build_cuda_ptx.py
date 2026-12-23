#!/usr/bin/env python3
"""Compiles KataGo's CUDA kernels (katago_kernels.cu, from tools/extract_cuda_kernels.py) to PTX.

KataGo builds its kernels with nvcc when KataGo is built, for a list of GPU architectures. This
engine does the same ahead of time with NVRTC, as PTX that the CUDA driver compiles for the
GPU when the module loads, so a machine needs only the driver to run them. NVRTC cannot do it
there itself: the kernels include NVIDIA's cuda_fp16.h, which NVRTC does not carry and the
driver does not install.

For each virtual architecture in ARCHS this writes katago_kernels.compute_XX.ptx, and once
katago_kernels.names.tsv: each kernel's C++ name (with its template arguments) and the mangled
name to look it up by in the PTX. KataGo's CUDA 13 build starts at compute capability 7.5; 8.0
has faster tensor-core flash attention kernels (cudaflashmma.cuh, `__CUDA_ARCH__ >= 800`).

Needs NVRTC and the CUDA headers (cuda_fp16.h): pass their places, for example from the pip
packages nvidia-cuda-nvrtc-cu12 and nvidia-cuda-runtime-cu12:

    python3 tools/build_cuda_ptx.py --nvrtc .venv-cuda/.../libnvrtc.so.12 \\
        --include .venv-cuda/.../nvidia/cuda_runtime/include
"""

import argparse
import ctypes
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNELS = ROOT / "crates/kosumi-engine/src/nn/cuda/kernels"
SOURCE = KERNELS / "katago_kernels.cu"
STUBS = ROOT / "tools/cuda_nvrtc_include"
ARCHS = (75, 80)

# The template kernels, with the arguments KataGo's host launchers instantiate them with
# (cudaandrocmhelpers.inc and cudaflashmma.cuh). batchedTranspose2DKernel is ROCm's only.
TEMPLATE_INSTANCES = [
    "channelConcatKernel<float>",
    "channelConcatKernel<half>",
    "extractChannel0KernelNHWC<float>",
    "extractChannel0KernelNHWC<half>",
    "extractChannel0KernelNCHW<float>",
    "extractChannel0KernelNCHW<half>",
    "swiGLUHalfStrideKernel<4>",
    *[f"rmsNormGammaBetaNHWCHalfVecKernel<{e}>" for e in (1, 2, 4)],
    *[f"residualAddRmsNormGammaBetaNHWCHalfVecKernel<{e}>" for e in (1, 2, 4)],
    *[f"spatialRMSNormSumSqKernel<{b}>" for b in ("true", "false")],
    *[f"spatialRMSNormSumSqHalfKernel<{b}>" for b in ("true", "false")],
    *[
        f"flashAttentionKernel{t}<{q}, {v}, 128, 32, 1>"
        for t in ("Float", "Half")
        for (q, v) in ((32, 32), (32, 16), (64, 64), (64, 32), (32, 64))
    ],
    *[f"flashmma::flashAttentionMmaKernel<{d}, {f16}>" for d in (32, 64) for f16 in ("true", "false")],
    # The activations are activations.h's: identity, ReLU, Mish, SiLU and Mish scale 8.
    *[
        f"applyCScaleBiasNHWCHalfVec8Kernel<{act}, {mask}>"
        for act in (0, 1, 2, 3, 12)
        for mask in ("false", "true")
    ],
    *[f"rmsNormWarpNHWCHalfKernel<{c}>" for c in range(128, 1025, 128)],
]

KERNEL = re.compile(
    r"(template\s*<[^>]*>\s*)?(?:static\s+)?__global__\s*(?:__launch_bounds__\([^)]*\)\s*)?void\s+(\w+)"
)


def plain_kernels(src):
    """The names of the kernels that are not templates, qualified by their namespace."""
    names = []
    for m in KERNEL.finditer(src):
        if m.group(1):
            continue
        before = src[: m.start()]
        # Inside `namespace flashmma {` when the last such opening is not yet closed.
        opened = before.rfind("namespace flashmma {")
        closed = before.rfind("}  // namespace flashmma")
        prefix = "flashmma::" if opened > closed else ""
        names.append(prefix + m.group(2))
    return names


def check(lib, prog, result, what):
    if result != 0:
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, log)
        sys.exit(f"{what} failed ({result}):\n{log.value.decode()}")


def compile_arch(lib, src, expressions, arch, includes):
    prog = ctypes.c_void_p()
    check(lib, prog, lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"katago_kernels.cu", 0, None, None), "nvrtcCreateProgram")
    for e in expressions:
        check(lib, prog, lib.nvrtcAddNameExpression(prog, f"&{e}".encode()), f"nvrtcAddNameExpression {e}")
    opts = [f"-arch=compute_{arch}", "-std=c++17", *[f"-I{i}" for i in includes]]
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    check(lib, prog, lib.nvrtcCompileProgram(prog, len(opts), arr), f"compute_{arch}")
    size = ctypes.c_size_t()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(prog, ptx)
    lowered = {}
    for e in expressions:
        name = ctypes.c_char_p()
        check(lib, prog, lib.nvrtcGetLoweredName(prog, f"&{e}".encode(), ctypes.byref(name)), f"nvrtcGetLoweredName {e}")
        lowered[e] = name.value.decode()
    return ptx.value.decode(), lowered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvrtc", required=True, help="the NVRTC library")
    ap.add_argument("--include", required=True, action="append", help="a folder with cuda_fp16.h")
    args = ap.parse_args()
    lib = ctypes.CDLL(args.nvrtc)
    major, minor = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    src = SOURCE.read_text()
    expressions = plain_kernels(src) + TEMPLATE_INSTANCES
    includes = [*args.include, str(STUBS)]
    names = None
    for arch in ARCHS:
        ptx, lowered = compile_arch(lib, src, expressions, arch, includes)
        if names is not None and lowered != names:
            sys.exit(f"compute_{arch} lowers names differently")
        names = lowered
        out = KERNELS / f"katago_kernels.compute_{arch}.ptx"
        out.write_text(ptx)
        print(f"wrote {out.relative_to(ROOT)} ({len(ptx)} bytes, NVRTC {major.value}.{minor.value})")
    tsv = KERNELS / "katago_kernels.names.tsv"
    tsv.write_text("".join(f"{e}\t{names[e]}\n" for e in expressions))
    print(f"wrote {tsv.relative_to(ROOT)} ({len(expressions)} kernels)")


if __name__ == "__main__":
    main()
