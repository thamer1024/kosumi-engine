// Stands in for the C library's math.h, which NVRTC does not have, when tools/build_cuda_ptx.py
// compiles KataGo's kernels: NVRTC declares the device math functions itself.
#pragma once
