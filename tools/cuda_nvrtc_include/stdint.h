// Stands in for the C library's stdint.h, which NVRTC does not have, when
// tools/build_cuda_ptx.py compiles KataGo's kernels. The widths are CUDA's on every platform.
#pragma once
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
