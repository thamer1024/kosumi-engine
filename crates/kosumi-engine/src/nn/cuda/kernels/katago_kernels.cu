// Written by tools/extract_cuda_kernels.py from KataGo 1.19.0 cpp/neuralnet: the device
// code of cudahelpers.cu, which includes cudaflashmma.cuh and cudaandrocmhelpers.inc, as
// written there, without the host launchers (ported to Rust in nn/cuda/helpers.rs).
// KataGo's code is under the MIT license (THIRD_PARTY_NOTICES.md). Do not edit.

// cudahelpers.cu
#if __CUDA_ARCH__ >= 530
#define KATAGO_GPU_SUPPORTS_FP16
#endif
#define KATAGO_GPU_CUDA 1
#define KATAGO_GPU_SINCOSF __sincosf
#define KATAGO_HAS_FLASH_MMA 1

// activations.h
static constexpr int ACTIVATION_IDENTITY = 0;
static constexpr int ACTIVATION_RELU = 1;
static constexpr int ACTIVATION_MISH = 2;
static constexpr int ACTIVATION_SILU = 3;
static constexpr int ACTIVATION_MISH_SCALE8 = 12;

// cudaandrocmhelpers.h
#define CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE 9   // SPATIAL_RMSNORM_BLOCKS_PER_BATCH (8) partials + 1 final

// ---- cudaflashmma.cuh ----
// Tensor-core (mma.sync) FlashAttention-style scaled dot product attention for the
// KataGo CUDA backend. Matches the semantics of customCudaFlashAttention in
// cudaandrocmhelpers.inc:
//   - Q/K/V/output are BSHD row-major FP16: element (b, s, h, d) at offset
//     ((b*seqLen + s)*numHeads + h)*headDim + d, with numKVHeads for K/V.
//   - GQA: query head h uses kv head (h * numKVHeads / numHeads).
//   - Softmax scale 1/sqrt(qHeadDim), applied to the QK^T sum after it is converted to FP32.
//   - mask: optional [batchSize, seqLen] FP16, NULL = no mask. mask[b*s+k] == 0 excludes
//     key position k (as if score were -inf). A query row whose own mask is 0, or whose
//     keys are all masked, outputs zeros.
//
// FlashAttention-2 style: online softmax in FP32, K/V tiled through shared memory,
// Q fragments held in registers, one warp per 16 query rows. P (the softmax numerator) is
// rounded to FP16 for the PV mma, as in standard FlashAttention implementations. The QK^T and
// PV mmas accumulate in FP16 (2x issue rate on consumer GeForce GPUs) or in FP32, selected per
// launch through the kernel's F16ACC template parameter. FP16 accumulation overflows when a raw
// QK^T sum exceeds the FP16 range, which bounds attention logits at about 65504/sqrt(head dim),
// or when the PV sum over one tile of 64 keys, of P (at most 1) times V, exceeds it. Sums across
// tiles are kept in FP32. python/export_model_pytorch.py checks a bound on each of these for
// every exported net.
//
// Requires sm_75+ at runtime. sm_80+ uses mma.sync.aligned.m16n8k16 with cp.async prefetch.
// sm_75 uses pairs of mma.sync.aligned.m16n8k8 and synchronous copies instead. For older archs
// the kernels compile to empty stubs, so the caller must check
// flashAttentionMmaSupportedOnCurrentDevice() before dispatching here.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <math.h>

namespace flashmma {

constexpr int FMMA_BLOCK_Q = 64;   // query rows per block (4 warps x 16 rows)
constexpr int FMMA_BLOCK_KV = 64;  // key/value rows per shared memory tile
constexpr int FMMA_NWARPS = 4;

// c += a * b with a 16x16 row-major f16, b 16x8 col-major f16, c 16x8 f32.
__device__ __forceinline__ void fmmaMma16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif __CUDA_ARCH__ >= 750
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(b[0]));
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

// Same as fmmaMma16816 but with FP16 accumulation: c is two f16x2 registers holding the same
// elements as the four floats of the f32 form. On GeForce Turing/Ampere/Ada tensor cores this
// issues at twice the rate of the f32-accumulate form.
__device__ __forceinline__ void fmmaMma16816F16(uint32_t c[2], const uint32_t a[4], const uint32_t b[2]) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(c[0]), "+r"(c[1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif __CUDA_ARCH__ >= 750
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
    : "+r"(c[0]), "+r"(c[1])
    : "r"(a[0]), "r"(a[1]), "r"(b[0]));
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
    : "+r"(c[0]), "+r"(c[1])
    : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

__device__ __forceinline__ float2 fmmaUnpackHalf2(uint32_t v) {
  return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

__device__ __forceinline__ uint32_t fmmaPackHalf2(float lo, float hi) {
  __half2 h = __float22half2_rn(make_float2(lo, hi));
  return *reinterpret_cast<uint32_t*>(&h);
}

// Fast 2^x (MUFU.EX2). Maps -inf to exactly 0, which the masking below relies on.
__device__ __forceinline__ float fmmaExp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// ldmatrix: load four 8x8 f16 tiles from shared memory into mma fragment layout.
// Lane i supplies the address of row i%8 of tile i/8 (all 32 lanes must participate).
__device__ __forceinline__ void fmmaLdmatrixX4(
  uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const half* rowPtr
) {
#if __CUDA_ARCH__ >= 750
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(rowPtr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}
__device__ __forceinline__ void fmmaLdmatrixX4Trans(
  uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const half* rowPtr
) {
#if __CUDA_ARCH__ >= 750
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(rowPtr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

// 16-byte global->shared copy, asynchronous (cp.async) on sm_80+. sm_75 has no cp.async,
// so it uses a plain synchronous copy instead and the commit/wait calls below do nothing.
// With valid == false the destination is zero-filled without touching global memory.
__device__ __forceinline__ void fmmaCpAsync16(void* smemDst, const void* gmemSrc, bool valid) {
#if __CUDA_ARCH__ >= 800
  uint32_t dst = (uint32_t)__cvta_generic_to_shared(smemDst);
  int srcSize = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmemSrc), "r"(srcSize));
#elif __CUDA_ARCH__ >= 750
  uint4 val = make_uint4(0, 0, 0, 0);
  if(valid)
    val = *reinterpret_cast<const uint4*>(gmemSrc);
  *reinterpret_cast<uint4*>(smemDst) = val;
#endif
}
__device__ __forceinline__ void fmmaCpAsyncCommit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n");
#elif __CUDA_ARCH__ >= 750
  // no-op
#endif
}
__device__ __forceinline__ void fmmaCpAsyncWaitAll() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n");
#elif __CUDA_ARCH__ >= 750
  // no-op
#endif
}

// Initial running row max. Large-magnitude negative rather than -inf so that when a row has
// seen no live keys yet, (rowMax - newMax) == 0 stays finite and alpha == 1. Masked scores
// are -inf, making their exp2 exactly 0, so a fully-masked row keeps sum == 0 and the final
// (sum > 0 ? 1/sum : 0) yields all-zero output, matching the scalar kernel.
#define FMMA_NEG_BIG (-1e30f)

// D = qHeadDim = vHeadDim; 32 or 64.
// F16ACC: QK^T accumulates in FP16 (its k = D is short), and PV accumulates each kv tile in FP16
// before being added into the FP32 running output, so FP16 rounding never compounds across kv
// tiles. Softmax statistics stay FP32. This matches the FP16-accumulate precision the FP16 path
// already uses for its GEMMs (cublasHgemm), and doubles tensor core throughput on GeForce cards.
template<int D, bool F16ACC>
__global__ void __launch_bounds__(FMMA_NWARPS * 32)
flashAttentionMmaKernel(
  const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
  const half* __restrict__ mask, half* __restrict__ out,
  int seqLen, int numHeads, int numKVHeads, float scale, int qStride, int kvStride
) {
#if __CUDA_ARCH__ >= 750
  constexpr int BQ = FMMA_BLOCK_Q;
  constexpr int BKV = FMMA_BLOCK_KV;
  constexpr int NTHREADS = FMMA_NWARPS * 32;
  constexpr int ST = D + 8;      // smem row stride (halfs): keeps 16B store alignment and
                                 // makes all fragment loads bank-conflict-free
  constexpr int VEC = 8;         // halfs per vectorized global load (uint4)
  constexpr int KT = D / 16;     // k-tiles along head dim for QK^T
  constexpr int NT_S = BKV / 8;  // n-tiles of the score matrix (8 kv cols each)
  constexpr int KT_PV = BKV / 16;// k-tiles along kv for PV
  constexpr int NT_O = D / 8;    // n-tiles of the output (8 dim cols each)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;   // row within 8-row fragment group
  const int q4 = lane & 3;    // quad index -> column pairs

  const int qBlockStart = blockIdx.x * BQ;
  const int h = blockIdx.y;
  const int n = blockIdx.z;
  const int kvh = h * numKVHeads / numHeads;

  // Per-token row strides of Q and of K/V are launch parameters so that Q/K/V may be
  // interior slices of a combined [tokens, q+k+v] projection output. K and V share a stride
  // (they always come from the same buffer and Dq == Dv). The output is always packed.
  const int oTotalDim = numHeads * D;

  // Double-buffered K/V/mask tiles for cp.async prefetch. Q is staged through buffer 1's
  // K/V space (same size, only needed until the Q fragments are in registers).
  // 16-byte alignment is required by cp.async, the uint4 stores, and ldmatrix, so enforce it
  // rather than relying on declaration order and ST making it work out.
  __shared__ __align__(16) half kTiles[2][BKV * ST];
  __shared__ __align__(16) half vTiles[2][BKV * ST];
  __shared__ float maskTiles[2][BKV];
  // Per-buffer live-key ballots (one word per 32 keys). A tile whose keys are all masked
  // or out-of-range contributes nothing and is skipped entirely.
  __shared__ int anyLiveParts[2][BKV / 32];
  static_assert(BKV % 32 == 0 && NTHREADS >= BKV, "mask ballot layout");
  static_assert(BQ <= BKV, "Q staging reuses buffer 1's K tile and must fit in it");

  const half* Kbase = K + (size_t)n * seqLen * kvStride + kvh * D;
  const half* Vbase = V + (size_t)n * seqLen * kvStride + kvh * D;
  const half* maskBase = (mask != NULL) ? mask + (size_t)n * seqLen : NULL;

  constexpr int KVVECS = BKV * (D / VEC);
  const int numKvTiles = (seqLen + BKV - 1) / BKV;

  // Async-load a K/V/mask tile into the given buffer. Rows past seqLen zero-fill, and their
  // mask bias is -inf so they are excluded from the softmax regardless.
  auto issueTileLoad = [&](int tile, int buf) {
    const int kvStart = tile * BKV;
    #pragma unroll
    for(int t = tid; t < KVVECS; t += NTHREADS) {
      int row = t / (D / VEC);
      int d0 = (t % (D / VEC)) * VEC;
      int g = kvStart + row;
      bool valid = g < seqLen;
      // With valid == false the zero-fill copy should not dereference the source, but keep the
      // address in range anyway rather than pointing up to a tile past the end of K/V.
      size_t off = (size_t)(valid ? g : 0) * kvStride + d0;
      fmmaCpAsync16(&kTiles[buf][row * ST + d0], Kbase + off, valid);
      fmmaCpAsync16(&vTiles[buf][row * ST + d0], Vbase + off, valid);
    }
    // Additive bias form: 0 for a live key, -inf for a masked or out-of-range key, so
    // scale+mask is a single fma and exp2 maps masked scores to exactly 0. Warps 0 and 1
    // also record live-key ballots for the whole-tile skip.
    if(tid < BKV) {
      int g = kvStart + tid;
      bool live = g < seqLen && (maskBase == NULL || (float)maskBase[g] != 0.0f);
      maskTiles[buf][tid] = live ? 0.0f : -CUDART_INF_F;
      uint32_t ballot = __ballot_sync(0xffffffff, live);
      if((tid & 31) == 0)
        anyLiveParts[buf][tid >> 5] = (int)ballot;
    }
    fmmaCpAsyncCommit();
  };

  // Prologue: start loading kv tile 0, and stage Q into buffer 1's K space (coalesced),
  // zero-filled past seqLen.
  issueTileLoad(0, 0);
  {
    half* qTile = kTiles[1];
    constexpr int QVECS = BQ * (D / VEC);
    #pragma unroll
    for(int t = tid; t < QVECS; t += NTHREADS) {
      int row = t / (D / VEC);
      int d0 = (t % (D / VEC)) * VEC;
      int qPos = qBlockStart + row;
      uint4 val = make_uint4(0, 0, 0, 0);
      if(qPos < seqLen)
        val = *reinterpret_cast<const uint4*>(Q + ((size_t)n * seqLen + qPos) * qStride + h * D + d0);
      *reinterpret_cast<uint4*>(&qTile[row * ST + d0]) = val;
    }
  }
  __syncthreads();

  // Q fragments in registers (A operand of m16n8k16, rows warp*16 .. warp*16+15).
  uint32_t qA[KT][4];
  {
    const half* qTile = kTiles[1];
    const int r0 = warp * 16 + gr;
    #pragma unroll
    for(int kt = 0; kt < KT; kt++) {
      int d0 = kt * 16 + q4 * 2;
      qA[kt][0] = *reinterpret_cast<const uint32_t*>(&qTile[r0 * ST + d0]);
      qA[kt][1] = *reinterpret_cast<const uint32_t*>(&qTile[(r0 + 8) * ST + d0]);
      qA[kt][2] = *reinterpret_cast<const uint32_t*>(&qTile[r0 * ST + d0 + 8]);
      qA[kt][3] = *reinterpret_cast<const uint32_t*>(&qTile[(r0 + 8) * ST + d0 + 8]);
    }
  }

  const float scaleLog2 = scale * 1.4426950408889634f;  // fold log2(e) into the scale

  float sFrag[NT_S][4];      // scores, later reused as softmax numerators p
  float oFrag[NT_O][4];      // output accumulator
  float rowMax[2] = {FMMA_NEG_BIG, FMMA_NEG_BIG};  // rows gr and gr+8 of this warp's 16
  float rowSum[2] = {0.0f, 0.0f};
  #pragma unroll
  for(int i = 0; i < NT_O; i++) {
    oFrag[i][0] = 0.0f; oFrag[i][1] = 0.0f; oFrag[i][2] = 0.0f; oFrag[i][3] = 0.0f;
  }

  for(int tile = 0; tile < numKvTiles; tile++) {
    // Wait for this tile's async loads, then start prefetching the next tile. The barrier
    // also guarantees the buffer being written was fully consumed two iterations ago
    // (and, on the first iteration, that all warps have read their Q fragments).
    fmmaCpAsyncWaitAll();
    __syncthreads();
    if(tile + 1 < numKvTiles)
      issueTileLoad(tile + 1, (tile + 1) & 1);

    // Skip tiles with no live keys: they contribute nothing to max, sum, or output.
    {
      int liveBits = 0;
      #pragma unroll
      for(int i = 0; i < BKV / 32; i++)
        liveBits |= anyLiveParts[tile & 1][i];
      if(liveBits == 0)
        continue;
    }

    const half* kTile = kTiles[tile & 1];
    const half* vTile = vTiles[tile & 1];
    const float* maskTile = maskTiles[tile & 1];

    // S = Q K^T for this warp's 16 rows x BKV cols. B fragments via ldmatrix: per
    // (kt, ntp) one x4 covers score n-tiles 2*ntp and 2*ntp+1 (kv rows ntp*16..+15,
    // head-dim cols kt*16..+15).
    if constexpr(F16ACC) {
      uint32_t sH[NT_S][2];
      #pragma unroll
      for(int nt = 0; nt < NT_S; nt++) { sH[nt][0] = 0u; sH[nt][1] = 0u; }
      #pragma unroll
      for(int kt = 0; kt < KT; kt++) {
        #pragma unroll
        for(int ntp = 0; ntp < NT_S / 2; ntp++) {
          uint32_t b[4];
          const half* rp = &kTile[(ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * ST
                                  + kt * 16 + ((lane >> 3) & 1) * 8];
          fmmaLdmatrixX4(b[0], b[1], b[2], b[3], rp);
          fmmaMma16816F16(sH[2 * ntp], qA[kt], b);
          fmmaMma16816F16(sH[2 * ntp + 1], qA[kt], b + 2);
        }
      }
      #pragma unroll
      for(int nt = 0; nt < NT_S; nt++) {
        float2 lo = fmmaUnpackHalf2(sH[nt][0]);
        float2 hi = fmmaUnpackHalf2(sH[nt][1]);
        sFrag[nt][0] = lo.x; sFrag[nt][1] = lo.y; sFrag[nt][2] = hi.x; sFrag[nt][3] = hi.y;
      }
    }
    else {
      #pragma unroll
      for(int nt = 0; nt < NT_S; nt++) {
        sFrag[nt][0] = 0.0f; sFrag[nt][1] = 0.0f; sFrag[nt][2] = 0.0f; sFrag[nt][3] = 0.0f;
      }
      #pragma unroll
      for(int kt = 0; kt < KT; kt++) {
        #pragma unroll
        for(int ntp = 0; ntp < NT_S / 2; ntp++) {
          uint32_t b[4];
          const half* rp = &kTile[(ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * ST
                                  + kt * 16 + ((lane >> 3) & 1) * 8];
          fmmaLdmatrixX4(b[0], b[1], b[2], b[3], rp);
          fmmaMma16816(sFrag[2 * ntp], qA[kt], b);
          fmmaMma16816(sFrag[2 * ntp + 1], qA[kt], b + 2);
        }
      }
    }

    // Scale (folded with log2(e) so exp becomes exp2) and add the key mask bias, then
    // find the per-row max of this tile.
    // C fragment layout: c0=(row gr, col 2*q4), c1=(gr, 2*q4+1), c2=(gr+8, 2*q4),
    // c3=(gr+8, 2*q4+1), col offset nt*8 within the tile.
    float pm0[NT_S], pm1[NT_S];
    #pragma unroll
    for(int nt = 0; nt < NT_S; nt++) {
      float b0 = maskTile[nt * 8 + q4 * 2];
      float b1 = maskTile[nt * 8 + q4 * 2 + 1];
      float s0 = fmaf(sFrag[nt][0], scaleLog2, b0);
      float s1 = fmaf(sFrag[nt][1], scaleLog2, b1);
      float s2 = fmaf(sFrag[nt][2], scaleLog2, b0);
      float s3 = fmaf(sFrag[nt][3], scaleLog2, b1);
      sFrag[nt][0] = s0; sFrag[nt][1] = s1; sFrag[nt][2] = s2; sFrag[nt][3] = s3;
      pm0[nt] = fmaxf(s0, s1);
      pm1[nt] = fmaxf(s2, s3);
    }
    // Tree reduction keeps the dependency chain short.
    #pragma unroll
    for(int w = NT_S / 2; w >= 1; w >>= 1) {
      #pragma unroll
      for(int i = 0; i < w; i++) {
        pm0[i] = fmaxf(pm0[i], pm0[i + w]);
        pm1[i] = fmaxf(pm1[i], pm1[i + w]);
      }
    }
    float tileMax0 = pm0[0];
    float tileMax1 = pm1[0];
    // Row stats live across the 4 lanes of a quad (same gr, different q4).
    tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffff, tileMax0, 1));
    tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffff, tileMax0, 2));
    tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffff, tileMax1, 1));
    tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffff, tileMax1, 2));

    // rowMax stays >= -1e30 (its initial value) even when the whole tile is masked
    // (tileMax == -inf), so alpha is well-defined and masked scores give
    // exp2(-inf - rowMax) == 0 exactly.
    const float newMax0 = fmaxf(rowMax[0], tileMax0);
    const float newMax1 = fmaxf(rowMax[1], tileMax1);
    const float alpha0 = fmmaExp2(rowMax[0] - newMax0);
    const float alpha1 = fmmaExp2(rowMax[1] - newMax1);
    rowMax[0] = newMax0;
    rowMax[1] = newMax1;

    // p = exp2(s - rowMax). Masked entries are exactly 0 via s == -inf.
    #pragma unroll
    for(int nt = 0; nt < NT_S; nt++) {
      float p0 = fmmaExp2(sFrag[nt][0] - newMax0);
      float p1 = fmmaExp2(sFrag[nt][1] - newMax0);
      float p2 = fmmaExp2(sFrag[nt][2] - newMax1);
      float p3 = fmmaExp2(sFrag[nt][3] - newMax1);
      sFrag[nt][0] = p0; sFrag[nt][1] = p1; sFrag[nt][2] = p2; sFrag[nt][3] = p3;
      pm0[nt] = p0 + p1;
      pm1[nt] = p2 + p3;
    }
    #pragma unroll
    for(int w = NT_S / 2; w >= 1; w >>= 1) {
      #pragma unroll
      for(int i = 0; i < w; i++) {
        pm0[i] += pm0[i + w];
        pm1[i] += pm1[i + w];
      }
    }
    float tsum0 = pm0[0];
    float tsum1 = pm1[0];
    tsum0 += __shfl_xor_sync(0xffffffff, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffff, tsum0, 2);
    tsum1 += __shfl_xor_sync(0xffffffff, tsum1, 1);
    tsum1 += __shfl_xor_sync(0xffffffff, tsum1, 2);
    rowSum[0] = rowSum[0] * alpha0 + tsum0;
    rowSum[1] = rowSum[1] * alpha1 + tsum1;

    // Rescale the running output by alpha.
    #pragma unroll
    for(int nt = 0; nt < NT_O; nt++) {
      oFrag[nt][0] *= alpha0;
      oFrag[nt][1] *= alpha0;
      oFrag[nt][2] *= alpha1;
      oFrag[nt][3] *= alpha1;
    }

    // Convert P to FP16 A fragments. The QK^T C fragment layout maps directly onto the
    // A fragment layout: score tiles 2*kt2 and 2*kt2+1 form the 16x16 A tile for PV k-tile kt2.
    uint32_t pA[KT_PV][4];
    #pragma unroll
    for(int kt2 = 0; kt2 < KT_PV; kt2++) {
      pA[kt2][0] = fmmaPackHalf2(sFrag[2 * kt2][0], sFrag[2 * kt2][1]);
      pA[kt2][1] = fmmaPackHalf2(sFrag[2 * kt2][2], sFrag[2 * kt2][3]);
      pA[kt2][2] = fmmaPackHalf2(sFrag[2 * kt2 + 1][0], sFrag[2 * kt2 + 1][1]);
      pA[kt2][3] = fmmaPackHalf2(sFrag[2 * kt2 + 1][2], sFrag[2 * kt2 + 1][3]);
    }

    // O += P V. B fragments via transposed ldmatrix: per (c, nt) one x4 covers PV
    // k-tiles 2*c and 2*c+1 (kv rows c*32 + lane, output cols nt*8..+7).
    if constexpr(F16ACC) {
      uint32_t oH[NT_O][2];
      #pragma unroll
      for(int nt = 0; nt < NT_O; nt++) { oH[nt][0] = 0u; oH[nt][1] = 0u; }
      #pragma unroll
      for(int c = 0; c < KT_PV / 2; c++) {
        #pragma unroll
        for(int nt = 0; nt < NT_O; nt++) {
          uint32_t b[4];
          const half* rp = &vTile[(c * 32 + lane) * ST + nt * 8];
          fmmaLdmatrixX4Trans(b[0], b[1], b[2], b[3], rp);
          fmmaMma16816F16(oH[nt], pA[2 * c], b);
          fmmaMma16816F16(oH[nt], pA[2 * c + 1], b + 2);
        }
      }
      #pragma unroll
      for(int nt = 0; nt < NT_O; nt++) {
        float2 lo = fmmaUnpackHalf2(oH[nt][0]);
        float2 hi = fmmaUnpackHalf2(oH[nt][1]);
        oFrag[nt][0] += lo.x; oFrag[nt][1] += lo.y; oFrag[nt][2] += hi.x; oFrag[nt][3] += hi.y;
      }
    }
    else {
      #pragma unroll
      for(int c = 0; c < KT_PV / 2; c++) {
        #pragma unroll
        for(int nt = 0; nt < NT_O; nt++) {
          uint32_t b[4];
          const half* rp = &vTile[(c * 32 + lane) * ST + nt * 8];
          fmmaLdmatrixX4Trans(b[0], b[1], b[2], b[3], rp);
          fmmaMma16816(oFrag[nt], pA[2 * c], b);
          fmmaMma16816(oFrag[nt], pA[2 * c + 1], b + 2);
        }
      }
    }
  }

  // Normalize and write output. Masked query rows (and rows whose keys were all masked,
  // via rowSum == 0) write zeros, matching the scalar kernel. The zeros are stored directly rather than
  // multiplied in, so that a nonfinite value in a masked row cannot survive as NaN.
  {
    const float inv0 = (rowSum[0] > 0.0f) ? (1.0f / rowSum[0]) : 0.0f;
    const float inv1 = (rowSum[1] > 0.0f) ? (1.0f / rowSum[1]) : 0.0f;
    const int r0 = qBlockStart + warp * 16 + gr;
    const int r1 = r0 + 8;
    if(r0 < seqLen) {
      float qm = (mask != NULL) ? (float)mask[(size_t)n * seqLen + r0] : 1.0f;
      const bool live = qm != 0.0f && rowSum[0] > 0.0f;
      half* o = out + ((size_t)n * seqLen + r0) * oTotalDim + h * D;
      #pragma unroll
      for(int nt = 0; nt < NT_O; nt++) {
        int d0 = nt * 8 + q4 * 2;
        *reinterpret_cast<uint32_t*>(o + d0) = live ? fmmaPackHalf2(oFrag[nt][0] * inv0, oFrag[nt][1] * inv0) : 0u;
      }
    }
    if(r1 < seqLen) {
      float qm = (mask != NULL) ? (float)mask[(size_t)n * seqLen + r1] : 1.0f;
      const bool live = qm != 0.0f && rowSum[1] > 0.0f;
      half* o = out + ((size_t)n * seqLen + r1) * oTotalDim + h * D;
      #pragma unroll
      for(int nt = 0; nt < NT_O; nt++) {
        int d0 = nt * 8 + q4 * 2;
        *reinterpret_cast<uint32_t*>(o + d0) = live ? fmmaPackHalf2(oFrag[nt][2] * inv1, oFrag[nt][3] * inv1) : 0u;
      }
    }
  }
#endif  // __CUDA_ARCH__ >= 750
}

#undef FMMA_NEG_BIG

}  // namespace flashmma

namespace flashmma {
__global__ void flashAttentionMmaSupportProbeKernel(int* out) {
#if __CUDA_ARCH__ >= 750
  *out = 1;
#else
  (void)out;
#endif
}
}  // namespace flashmma

// Whether the mma kernels as compiled (or JIT-compiled from PTX) for the current device contain
// their sm_75+ bodies. A device property check is not enough: a build whose arch list predates
// sm_75, JIT-run on a newer GPU, would launch the kernels as empty stubs and silently produce
// garbage attention output. Runs a tiny probe kernel on the calling thread's current device, so
// callers should probe once per compute handle (per-handle probing is deliberate: it evaluates
// the right device on machines mixing GPU architectures) rather than on any hot path.

namespace flashmma {

}  // namespace flashmma

// Whether the mma kernels support this attention shape at all. Callers may rely on this at
// model load time to commit to layouts that assume the mma path will be taken.

// Returns false if the shape, strides, or pointer alignment is unsupported, in which case the
// caller should fall back to another implementation. The caller must also have verified
// flashAttentionMmaSupportedOnCurrentDevice() once beforehand. qStride/kvStride are the
// per-token row strides of Q and of K/V in halfs (pass numHeads*qHeadDim and
// numKVHeads*qHeadDim for packed BSHD tensors).


// ---- cudaandrocmhelpers.inc ----
// Shared GPU kernel implementations for the CUDA and ROCm backends.
//
// This file is not compiled directly. It is #included by exactly one of
//   cudahelpers.cu   (CUDA backend, compiled by nvcc)
//   rocmhelpers.hip  (ROCm backend, compiled by hip clang)
// HIP is deliberately CUDA-syntax-compatible, so nearly everything here (chevron kernel launches,
// dim3, __half/half2 intrinsics, shared memory, libm device functions) compiles identically for
// both. The wrapper that includes this file must define:
//   KATAGO_GPU_CUDA or KATAGO_GPU_HIP - which platform is being compiled, used to gate the few
//     kernels that cannot be shared.
//   KATAGO_GPU_SUPPORTS_FP16 - defined iff the half-precision kernel bodies should be compiled.
//     On CUDA it is defined per-device-arch from __CUDA_ARCH__. On ROCm it comes from the build
//     system's HIP_SUPPORTS_FP16 for all archs at once, and its absence is queryable at runtime
//     via customCudaFp16KernelsCompiled() so the backend can refuse FP16 loudly instead of
//     silently running the empty kernel bodies.
//   KATAGO_GPU_SINCOSF - device sincosf used by the RoPE kernels. CUDA maps it to the fast
//     approximate __sincosf and ROCm to the precise sincosf, a deliberate precision/speed
//     divergence that preserves each backend's existing numerics even though HIP also provides
//     __sincosf. __expf exists on both platforms and is used directly below without a macro.
// The function names retain the historical customCuda* prefix on both platforms, which is
// unambiguous because only one backend is ever compiled into a build.
//
// When editing: anything outside a KATAGO_GPU_* ifdef must remain valid for BOTH compilers - in
// particular avoid warp-size assumptions (__shfl*_sync with 32-bit masks, hardcoded 32-lane
// reductions) outside KATAGO_GPU_CUDA regions. AMD wavefronts are 64 lanes on CDNA and either 32
// or 64 on RDNA, and one ROCm binary can target both, so warp width is not a compile-time constant
// there. Use warpReduceSumFloat below rather than open-coding a shuffle reduction.

#ifdef KATAGO_HELPERS_INC_INCLUDED
#error "cudaandrocmhelpers.inc may only be included once"
#endif
#define KATAGO_HELPERS_INC_INCLUDED 1

//TODO maybe tune this number, it varies by GPU
static const int targetNumThreads = 512;

// The custom kernels below compute flattened element indices in 32-bit int (e.g.
// (n*cSize+c)*xySize+xy). For every board/batch/channel size KataGo actually runs this stays well
// under INT_MAX, but an extreme size would silently overflow into out-of-bounds memory access rather
// than fail cleanly. Guard the launchers: throw loudly if the total element count exceeds
// TensorLimits::MAX_ELEMENTS_INT32_INDEXED, the same limit the backend checks at load. Takes the
// dimensions as int64 so the product itself can't overflow during the check.

//Mish is x * tanh(softplus(x)). Writing u = exp(x), tanh(log1p(u)) is exactly
//(u*u + 2u) / (u*u + 2u + 2), so one exp and one divide replace exp, log1p, and tanh. The
//elementwise activation kernels are the largest non-GEMM cost of a convnet forward and are
//dominated by those three library calls, so this roughly halves them.
//Above the cutoffs tanh is 1.0 to within float precision and x passes through unchanged. Below
//them the same cutoffs keep u*u five orders of magnitude away from overflowing.
//This is an exact identity evaluated in ordinary float, not a fast-math substitution, but it is
//not bit-for-bit equal: over all 65536 half inputs it differs from the three-call form on a few
//of them (1 to 4, depending on the platform's libm), by one half ulp each.
__forceinline__ __device__ float mishTanhSoftplus(float u) {
  float t = u * u + 2.0f * u;
  return t / (t + 2.0f);
}
__forceinline__ __device__ float mishf(float a) {
  return a < 20.0f ? a * mishTanhSoftplus(expf(a)) : a;
}
__forceinline__ __device__ float mishf_scale8(float a) {
  return a < 2.5f ? a * mishTanhSoftplus(expf(a*8.0f)) : a;
}

#ifdef KATAGO_GPU_SUPPORTS_FP16
__forceinline__ __device__ half mishh(half h) {
  return __float2half(mishf(__half2float(h)));
}
__forceinline__ __device__ half mishh_scale8(half h) {
  return __float2half(mishf_scale8(__half2float(h)));
}
__forceinline__ __device__ half siluh(half h) {
  float a = __half2float(h);
  return __float2half(a / (1.0f + expf(-a)));
}
#endif

__forceinline__ __device__ float siluf(float x) {
  return x / (1.0f + expf(-x));
}

//--------------------------------------------------------------------------------------------------------------

template <typename T>
__global__
void channelConcatKernel(
  const T* inA,
  const T* inB,
  T* out,
  int chwA,
  int chwB,
  int numBlocksA,
  int numBlocksB,
  int n
) {
  if(blockIdx.x < numBlocksA) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index < chwA) {
      int nchwA = n*chwA;
      int chwOut = (chwA+chwB);

      int aIdx = index;
      int outIdx = index;
      while(aIdx < nchwA) {
        out[outIdx] = inA[aIdx];
        aIdx += chwA;
        outIdx += chwOut;
      }
    }
  }
  else {
    int index = (blockIdx.x - numBlocksA) * blockDim.x + threadIdx.x;
    if(index < chwB) {
      int nchwB = n*chwB;
      int chwOut = (chwA+chwB);

      int bIdx = index;
      int outIdx = chwA+index;
      while(bIdx < nchwB) {
        out[outIdx] = inB[bIdx];
        bIdx += chwB;
        outIdx += chwOut;
      }
    }
  }
}

//--------------------------------------------------------------------------------------------------------------

template <typename T>
__global__
void extractChannel0KernelNHWC(const T *in, T* out, int nhwSize, int cSize)
{
  int nhwIdx = blockIdx.x * blockDim.x + threadIdx.x;
  if(nhwIdx < nhwSize) {
    out[nhwIdx] = in[nhwIdx*cSize];
  }
}

template <typename T>
__global__
void extractChannel0KernelNCHW(const T *in, T* out, int nSize, int cSize, int hwSize)
{
  int hwIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(hwIdx < hwSize && nIdx < nSize) {
    out[nIdx * hwSize + hwIdx] = in[nIdx * cSize * hwSize + hwIdx];
  }
}

//--------------------------------------------------------------------------------------------------------------

__global__
void sumChannelsNCHWKernel(const float* in, float* out, int cSize, int xySize, float scaleSum)
{
  extern __shared__ float sumPoolNCHWShared[];
  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  float acc = 0.0f;
  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      acc += in[xyIdx + cIdx * xySize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  //Store unconditionally (like the NHWC variants) so the reduction below never reads
  //uninitialized shared memory in rows where cIdx >= cSize.
  sumPoolNCHWShared[sharedIdx] = acc;
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNCHWShared[sharedIdx] += sumPoolNCHWShared[sharedIdx + s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize)
    out[cIdx + nIdx * cSize] = sumPoolNCHWShared[sharedIdx] * scaleSum;
}
__global__
void valueHeadPoolChannelsNCHWKernel(const float* in, float* out, int nSize, int cSize, int xySize, const float* maskSum)
{
  extern __shared__ float sumPoolNCHWShared[];
  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  float acc = 0.0f;
  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      acc += in[xyIdx + cIdx * xySize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  sumPoolNCHWShared[sharedIdx] = acc;
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNCHWShared[sharedIdx] += sumPoolNCHWShared[sharedIdx + s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumPoolNCHWShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;
    out[cIdx + nIdx * cSize*3] = mean;
    out[cIdx + nIdx * cSize*3 + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * cSize*3 + cSize*2] = mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f);
  }
}
__global__
void gPoolChannelsNCHWKernel(const float* in, float* out, int cSize, int xySize, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[xyIdx + cIdx * xySize + nIdx * xycSize];
      accSum += a;
      accMax = fmaxf(accMax, a);
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}
__global__
void gPoolChannelsNCHWMaskKernel(const float* in, float* out, int cSize, int xySize, const float* mask, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[xyIdx + cIdx * xySize + nIdx * xycSize];
      accSum += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      // We're relying on all padded space being equal to 0 because this gpool only ever follows a BN+Activate with a mask.
      accMax = fmaxf(accMax, a + (mask[xyIdx + nIdx * xySize] - 1.0f));
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}

//--------------------------------------------------------------------------------------------------------------

__global__
void gPoolChannelsNCHWHalfKernel(const half* in, half* out, int cSize, int xySize, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[xyIdx + cIdx * xySize + nIdx * xycSize]);
      accSum += a;
      accMax = fmaxf(accMax, a);
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void gPoolChannelsNCHWHalfMaskKernel(const half* in, half* out, int cSize, int xySize, const half* mask, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[xyIdx + cIdx * xySize + nIdx * xycSize]);
      accSum += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      accMax = fmaxf(accMax, a + (__half2float(mask[xyIdx + nIdx * xySize]) - 1.0f));
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------

__global__
void sumChannelsNHWCKernel(const float* in, float* out, int xySize, int cSize, float scaleSum)
{
  extern __shared__ float sumPoolNHWCShared[];
  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumPoolNHWCShared[sharedIdx] = 0;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      sumPoolNHWCShared[sharedIdx] += in[cIdx + xyIdx * cSize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNHWCShared[sharedIdx] += sumPoolNHWCShared[sharedIdx + cBlockDim * s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize)
    out[cIdx + nIdx * cSize] = sumPoolNHWCShared[sharedIdx] * scaleSum;
}
__global__
void valueHeadPoolChannelsNHWCKernel(const float* in, float* out, int nSize, int xySize, int cSize, const float* maskSum)
{
  extern __shared__ float sumPoolNHWCShared[];
  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumPoolNHWCShared[sharedIdx] = 0;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      sumPoolNHWCShared[sharedIdx] += in[cIdx + xyIdx * cSize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNHWCShared[sharedIdx] += sumPoolNHWCShared[sharedIdx + cBlockDim * s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumPoolNHWCShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;
    out[cIdx + nIdx * cSize*3] = mean;
    out[cIdx + nIdx * cSize*3 + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * cSize*3 + cSize*2] = mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f);
  }
}
__global__
void gPoolChannelsNHWCKernel(const float* in, float* out, int xySize, int cSize, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[cIdx + xyIdx * cSize + nIdx * xycSize];
      sumShared[sharedIdx] += a;
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a);
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}
__global__
void gPoolChannelsNHWCMaskKernel(const float* in, float* out, int xySize, int cSize, const float* mask, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[cIdx + xyIdx * cSize + nIdx * xycSize];
      sumShared[sharedIdx] += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a + (mask[xyIdx + nIdx * xySize] - 1.0f));
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}

//--------------------------------------------------------------------------------------------------------------

__global__
void gPoolChannelsNHWCHalfKernel(const half* in, half* out, int xySize, int cSize, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[cIdx + xyIdx * cSize + nIdx * xycSize]);
      sumShared[sharedIdx] += a;
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a);
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void gPoolChannelsNHWCHalfMaskKernel(const half* in, half* out, int xySize, int cSize, const half* mask, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[cIdx + xyIdx * cSize + nIdx * xycSize]);
      sumShared[sharedIdx] += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a + (__half2float(mask[xyIdx + nIdx * xySize]) - 1.0f));
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------

__global__
void copyToHalfKernel(const float *in, half* out, int n)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < n) {
    out[idx] = __float2half(in[idx]);
  }
}
__global__
void copyFromHalfKernel(const half *in, float* out, int n)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < n) {
    out[idx] = __half2float(in[idx]);
  }
}

//--------------------------------------------------------------------------------------------------------------

__global__
void addTensorInplaceHalfKernel(half *buf, const half* biases, int nSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < nSize) {
    buf[idx] = __hadd(buf[idx],biases[idx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void addTensorInplaceKernel(float *buf, const float* biases, int nSize)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < nSize) {
    buf[idx] += biases[idx];
  }
}

//--------------------------------------------------------------------------------------------------------------
// Whether the half-precision kernel bodies in this file were compiled with real implementations.
// On ROCm, KATAGO_GPU_SUPPORTS_FP16 comes from the build system uniformly for all target archs
// (see the file header comment), so if it is absent every half kernel above is an empty stub.
// On CUDA this is always true: KATAGO_GPU_SUPPORTS_FP16 is evaluated per-arch from __CUDA_ARCH__
// during nvcc's device compilation passes (and is undefined during the host pass, so it cannot
// be tested here), and the backend separately refuses FP16 at runtime on pre-5.3 compute
// capability devices before any half kernel could run.

//--------------------------------------------------------------------------------------------------------------

__global__
void addCBiasInplaceNCKernel(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = buf[idx] + biases[cIdx];
  }
}
__global__
void addCBiasInplaceNCHalfKernel(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = __hadd(buf[idx],biases[cIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void addCBiasInplaceNCKernelRelu(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = fmaxf(buf[idx] + biases[cIdx],0.0f);
  }
}
__global__
void addCBiasInplaceNCHalfKernelRelu(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    const half halfzero = __float2half(0.0f);
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void addCBiasInplaceNCKernelMish(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = mishf(buf[idx] + biases[cIdx]);
  }
}
__global__
void addCBiasInplaceNCHalfKernelMish(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void addCBiasInplaceNCKernelMishScale8(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = mishf_scale8(buf[idx] + biases[cIdx]);
  }
}
__global__
void addCBiasInplaceNCHalfKernelMishScale8(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void addCBiasInplaceNCKernelSilu(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = siluf(buf[idx] + biases[cIdx]);
  }
}
__global__
void addCBiasInplaceNCHalfKernelSilu(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------

__global__
void addNCBiasInplaceNCHWKernel(float *buf, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = ncIdx * sSize + sIdx;
    buf[idx] = buf[idx] + biases[ncIdx];
  }
}
__global__
void addNCBiasInplaceNCHWHalfKernel(half *buf, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = ncIdx * sSize + sIdx;
    buf[idx] = __hadd(buf[idx],biases[ncIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------

__global__
void addNCBiasInplaceNHWCKernel(float *buf, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    buf[idx] = buf[idx] + biases[ncIdx];
  }
}
__global__
void addNCBiasInplaceNHWCHalfKernel(half *buf, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    buf[idx] = __hadd(buf[idx],biases[ncIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------

__global__
void applyCScaleBiasNCHWKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = in[idx] * scale[cIdx] + biases[cIdx];
  }
}
__global__
void applyCScaleBiasNCHWReluKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f);
  }
}
__global__
void applyCScaleBiasNCHWMishKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNCHWMishScale8Kernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNCHWSiluKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNCHWMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = (in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWReluMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWMishMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWMishScale8MaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWSiluMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = __hfma(in[idx],scale[cIdx],biases[cIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWReluHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishScale8HalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWSiluHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWReluMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishScale8MaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWSiluMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------

__global__
void applyCScaleBiasNHWCKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = in[idx] * scale[cIdx] + biases[cIdx];
  }
}
__global__
void applyCScaleBiasNHWCReluKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f);
  }
}
__global__
void applyCScaleBiasNHWCMishKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNHWCMishScale8Kernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNHWCSiluKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNHWCMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = (in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCReluMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCMishMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCMishScale8MaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCSiluMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = __hfma(in[idx],scale[cIdx],biases[cIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCReluHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishScale8HalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCSiluHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCReluMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishScale8MaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCSiluMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//==============================================================================================
// Vectorized elementwise kernels, CUDA only except where marked (ROCm has its own versions of the
// others further down). Same per-element math as the scalar kernels they
// replace, but each thread moves 8 halfs per memory op and RMSNorm uses one warp per position
// with shuffle-only reductions instead of one block per position. These ops are memory/latency
// bound, and on a mid-size GPU running two NN server threads they take a large share of SM time.
//==============================================================================================
// out = act((in*scale + bias) [* mask]), NHWC, cSize % 8 == 0. ACT is one of the ACTIVATION_
// constants handled below. Each element goes through the same operations as in the scalar kernels.
template<int ACT, bool MASK>
__global__ void applyCScaleBiasNHWCHalfVec8Kernel(
  const half* __restrict__ in, half* __restrict__ out, const half* __restrict__ scale, const half* __restrict__ biases,
  const half* __restrict__ mask, int cSize, int totalVec8
) {
  static_assert(
    ACT == ACTIVATION_IDENTITY || ACT == ACTIVATION_RELU || ACT == ACTIVATION_MISH ||
    ACT == ACTIVATION_MISH_SCALE8 || ACT == ACTIVATION_SILU,
    "applyCScaleBiasNHWCHalfVec8Kernel: unhandled activation");
#ifdef KATAGO_GPU_SUPPORTS_FP16
  for(int v = blockIdx.x * blockDim.x + threadIdx.x; v < totalVec8; v += gridDim.x * blockDim.x) {
    const int e0 = v * 8;
    const int c0 = e0 % cSize;
    uint4 x = reinterpret_cast<const uint4*>(in)[v];
    uint4 sc = *reinterpret_cast<const uint4*>(scale + c0);
    uint4 bi = *reinterpret_cast<const uint4*>(biases + c0);
    const half* xh = reinterpret_cast<const half*>(&x);
    const half* sh = reinterpret_cast<const half*>(&sc);
    const half* bh = reinterpret_cast<const half*>(&bi);
    half m = MASK ? mask[e0 / cSize] : __float2half(1.0f);
    uint4 o;
    half* oh = reinterpret_cast<half*>(&o);
    #pragma unroll
    for(int j = 0; j < 8; j++) {
      half a = __hfma(xh[j], sh[j], bh[j]);
      if(MASK) a = __hmul(a, m);
      if(ACT == ACTIVATION_RELU) {
        const half halfzero = __float2half(0.0f);
        a = __hgt(a, halfzero) ? a : halfzero;
      }
      else if(ACT == ACTIVATION_MISH) a = mishh(a);
      else if(ACT == ACTIVATION_MISH_SCALE8) a = mishh_scale8(a);
      else if(ACT == ACTIVATION_SILU) a = siluh(a);
      oh[j] = a;
    }
    reinterpret_cast<uint4*>(out)[v] = o;
  }
#endif
}

// The two helpers below are shared with the ROCm vectorized kernel further down. HIP counts a CU
// as a multiprocessor on CDNA, and a WGP (two CUs) on RDNA.
// Number of streaming multiprocessors of the calling thread's current device, or 0 if unknown.

// Returns whether a call that covers totalElements values should use
// applyCScaleBiasNHWCHalfVec8Kernel. In that kernel each thread computes 8 values one after
// another, so it uses an eighth as many threads as the scalar kernels. Mish is expensive to
// compute. When a mish call is small, the vectorized kernel leaves much of a large GPU idle and
// the scalar kernel is faster. In measurements on NVIDIA GPUs with 68 to 170 multiprocessors, the
// two kernels were equally fast for mish at 4000 to 7000 values per multiprocessor, and the same
// threshold held on a 304-CU MI300X.

// RMSNorm over C channels, one warp per (n, xy) position. C must be a multiple of 128, so that
// each of the 32 lanes takes a whole number of 4-half groups. Same math as
// rmsNormGammaBetaNHWCHalfVecKernel: v = in*mask, rms = rsqrt(mean(v^2) + eps),
// o = act(v*rms*gamma + beta) * mask.
template<int C>
__global__ void __launch_bounds__(256) rmsNormWarpNHWCHalfKernel(
  const half* __restrict__ in, half* __restrict__ out, const half* __restrict__ gamma, const half* __restrict__ beta,
  const half* __restrict__ mask, int totalPositions, float epsilon, int activation
) {
  static_assert(C > 0 && C % 128 == 0, "rmsNormWarpNHWCHalfKernel needs a channel count that is a multiple of 128");
#ifdef KATAGO_GPU_SUPPORTS_FP16
  constexpr int PER = C / 128;  // uint2 (4 halfs) per lane
  const int pos = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if(pos >= totalPositions)
    return;
  const float maskVal = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
  const uint2* row = reinterpret_cast<const uint2*>(in + (size_t)pos * C);
  float v[PER * 4];
  float acc = 0.0f;
  #pragma unroll
  for(int j = 0; j < PER; j++) {
    uint2 u = row[j * 32 + lane];
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[4*j+0] = a.x * maskVal; v[4*j+1] = a.y * maskVal; v[4*j+2] = b.x * maskVal; v[4*j+3] = b.y * maskVal;
    acc += v[4*j+0] * v[4*j+0] + v[4*j+1] * v[4*j+1];
    acc += v[4*j+2] * v[4*j+2] + v[4*j+3] * v[4*j+3];
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  const float rms = rsqrtf(acc / (float)C + epsilon);
  uint2* orow = reinterpret_cast<uint2*>(out + (size_t)pos * C);
  #pragma unroll
  for(int j = 0; j < PER; j++) {
    const int idx = j * 32 + lane;
    uint2 g = reinterpret_cast<const uint2*>(gamma)[idx];
    uint2 bb = reinterpret_cast<const uint2*>(beta)[idx];
    float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&g.x));
    float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&g.y));
    float2 b01 = __half22float2(*reinterpret_cast<const half2*>(&bb.x));
    float2 b23 = __half22float2(*reinterpret_cast<const half2*>(&bb.y));
    float o[4] = {v[4*j+0] * rms * g01.x + b01.x, v[4*j+1] * rms * g01.y + b01.y,
                  v[4*j+2] * rms * g23.x + b23.x, v[4*j+3] * rms * g23.y + b23.y};
    #pragma unroll
    for(int t = 0; t < 4; t++) {
      if(activation == ACTIVATION_RELU) o[t] = fmaxf(o[t], 0.0f);
      else if(activation == ACTIVATION_MISH) o[t] = mishf(o[t]);
      else if(activation == ACTIVATION_SILU) o[t] = siluf(o[t]);
      o[t] *= maskVal;
    }
    half2 lo = __halves2half2(__float2half(o[0]), __float2half(o[1]));
    half2 hi = __halves2half2(__float2half(o[2]), __float2half(o[3]));
    uint2 w;
    w.x = *reinterpret_cast<uint32_t*>(&lo);
    w.y = *reinterpret_cast<uint32_t*>(&hi);
    orow[idx] = w;
  }
#endif
}

// Shared with ROCm.
// Learnable 2D RoPE on Q and K, one thread per (token, kv head, group of 4 pairs). Same math as
// applyRoPEQKLearnableRecomputeHalfKernel, with each cos/sin computed once and applied to K and
// to every query head sharing that kv head. Requires numPairs % 4 == 0 and 16-byte aligned rows.
__global__ void applyRoPEQKLearnableRecomputeHalfVecKernel(
  half* qBuf, half* kBuf, const float* __restrict__ freqs,
  int totalTokens, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int groupsPerHead = numPairs / 4;
  const int perToken = numKVHeads * groupsPerHead;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= totalTokens * perToken)
    return;
  const int tok = t / perToken;
  const int r = t % perToken;
  const int kvh = r / groupsPerHead;
  const int p0 = (r % groupsPerHead) * 4;
  const int xy = tok % seqLen;
  const int x = xy % nnXLen;
  const int y = xy / nnXLen;
  float cs[4], sn[4];
  #pragma unroll
  for(int j = 0; j < 4; j++) {
    float freqX = freqs[(kvh * numPairs + p0 + j) * 2 + 0];
    float freqY = freqs[(kvh * numPairs + p0 + j) * 2 + 1];
    float angle = (float)x * freqX + (float)y * freqY;
    KATAGO_GPU_SINCOSF(angle, &sn[j], &cs[j]);
  }
  auto rot = [&](half* p) {
    uint4 u = *reinterpret_cast<uint4*>(p);
    half2* h = reinterpret_cast<half2*>(&u);
    #pragma unroll
    for(int j = 0; j < 4; j++) {
      float q0 = __low2float(h[j]);
      float q1 = __high2float(h[j]);
      h[j] = __halves2half2(__float2half(q0 * cs[j] - q1 * sn[j]), __float2half(q0 * sn[j] + q1 * cs[j]));
    }
    *reinterpret_cast<uint4*>(p) = u;
  };
  rot(kBuf + (size_t)tok * kTotalDim + kvh * qHeadDim + 2 * p0);
  const int qPerKV = numHeads / numKVHeads;
  for(int i = 0; i < qPerKV; i++) {
    int h = kvh * qPerKV + i;
    rot(qBuf + (size_t)tok * qTotalDim + h * qHeadDim + 2 * p0);
  }
#endif
}

//==============================================================================================
// Transformer support kernels
//==============================================================================================

//--------------------------------------------------------------------------------------------------------------
//--------------------------------------------------------------------------------------------------------------
// RoPE: Apply rotary position embeddings in-place.
// buf: [totalDim, seqLen*batchSize] column-major (totalDim = numBufHeads*qHeadDim, fast-moving).
// Each thread handles one (pair, xy, n, h) combination.

// See coalescing comment on applyRoPEHalfKernel below for the layout reasoning.
__global__
void applyRoPEKernel(
  float* buf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int learnableRope
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int tableIdx;
  if(learnableRope) {
    int kvh = h * numKVHeads / numBufHeads;
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  } else {
    tableIdx = pairIdx * seqLen + xy;
  }

  float cosVal = cosTable[tableIdx];
  float sinVal = sinTable[tableIdx];
  float x0 = buf[idx0];
  float x1 = buf[idx1];
  buf[idx0] = x0 * cosVal - x1 * sinVal;
  buf[idx1] = x0 * sinVal + x1 * cosVal;
}

// RoPE for BSHD-laid-out Q or K buffer. Buffer linear index is:
//   buf[h*qHeadDim + d + (n*seqLen + xy) * totalDim]   where totalDim = numBufHeads*qHeadDim.
// For a warp to coalesce, consecutive threads must access consecutive memory addresses.
// The contiguous axis is "channel within position": (h, d) jointly varying with d innermost.
// So threadIdx.x walks over channel pairs within a single (n, xy) row, and grid.x walks over xy.
//
// Each thread processes one pair (d=2*pairIdx, d=2*pairIdx+1) for one head: c0 = h*qHeadDim + 2*p.
// We pack the (h, p) pair index into threadIdx.x: hp = h*numPairs + p, range 0..numBufHeads*numPairs.
//
// Memory access pattern: for fixed (n, xy), consecutive hp threads read consecutive (c0, c1)
// halfs, which are 2 halfs = 4 bytes apart. 32 threads = 128 bytes = 2 cache lines, fully
// coalesced.

__global__
void applyRoPEHalfKernel(
  half* buf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int learnableRope
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;  // hp = h * numPairs + pairIdx
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int tableIdx;
  if(learnableRope) {
    int kvh = h * numKVHeads / numBufHeads;
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  } else {
    tableIdx = pairIdx * seqLen + xy;
  }

  float cosVal = __half2float(cosTable[tableIdx]);
  float sinVal = __half2float(sinTable[tableIdx]);
  float x0 = __half2float(buf[idx0]);
  float x1 = __half2float(buf[idx1]);
  buf[idx0] = __float2half(x0 * cosVal - x1 * sinVal);
  buf[idx1] = __float2half(x0 * sinVal + x1 * cosVal);
#else
  //Do nothing, FP16 not supported
#endif
}

// Learnable RoPE, table-free variant: recompute cos/sin in-kernel from the per-head frequencies
// instead of reading a precomputed [numKVHeads, numPairs, seqLen] cos/sin table.
//
// The precomputed table is numKVHeads-times larger than the fixed-RoPE table (per-head rather than
// shared), and for many heads its aggregate footprint across all transformer blocks exceeds L2, so
// the (non-coalesced, stride-seqLen) table reads spill to DRAM and dominate the kernel. The
// frequencies are tiny (numKVHeads*numPairs*2 floats, ~KB) and stay resident in cache, so we read
// those and compute angle = x*freqX + y*freqY with __sincosf. The (x,y) decode is uniform across the
// block (one block == one xy), and buf access is unchanged (still coalesced over channel pairs).
//
// freqs layout: (numKVHeads, numPairs, 2) flattened; [...,0]=freqX (width/x), [...,1]=freqY (height/y).
__global__
void applyRoPELearnableRecomputeKernel(
  float* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int nnXLen
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int kvh = h * numKVHeads / numBufHeads;
  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  float x0 = buf[idx0];
  float x1 = buf[idx1];
  buf[idx0] = x0 * cosVal - x1 * sinVal;
  buf[idx1] = x0 * sinVal + x1 * cosVal;
}

__global__
void applyRoPELearnableRecomputeHalfKernel(
  half* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int kvh = h * numKVHeads / numBufHeads;
  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  float x0 = __half2float(buf[idx0]);
  float x1 = __half2float(buf[idx1]);
  buf[idx0] = __float2half(x0 * cosVal - x1 * sinVal);
  buf[idx1] = __float2half(x0 * sinVal + x1 * cosVal);
#else
  //Do nothing, FP16 not supported
#endif
}

// One block per (xy, n). threadIdx.x = h*numPairs + pairIdx covers all channel pairs for the
// position. Block dim is rounded up to a multiple of 32 for warp alignment; out-of-range threads
// short-circuit.

// Table-free learnable RoPE: same block/thread mapping as customCudaApplyRoPE, but recomputes cos/sin
// in-kernel from the per-head frequencies (numKVHeads, numPairs, 2) flattened. See kernel comment.

// Fused Q+K RoPE: one launch rotates both the Q and the K buffer, sharing the cos/sin work.
// Thread mapping covers Q's (head, pair) space like the single-buffer kernels above. The K buffer
// has numKVHeads heads and uses the same angles as the Q heads mapping onto them, so the first Q
// head of each KV group also rotates the corresponding K pair.

__global__
void applyRoPEQKKernel(
  float* qBuf, float* kBuf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int learnableRope
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int tableIdx;
  if(learnableRope)
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  else
    tableIdx = pairIdx * seqLen + xy;
  float cosVal = cosTable[tableIdx];
  float sinVal = sinTable[tableIdx];

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = qBuf[qIdx0];
  float q1 = qBuf[qIdx0+1];
  qBuf[qIdx0] = q0 * cosVal - q1 * sinVal;
  qBuf[qIdx0+1] = q0 * sinVal + q1 * cosVal;

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = kBuf[kIdx0];
    float k1 = kBuf[kIdx0+1];
    kBuf[kIdx0] = k0 * cosVal - k1 * sinVal;
    kBuf[kIdx0+1] = k0 * sinVal + k1 * cosVal;
  }
}

__global__
void applyRoPEQKHalfKernel(
  half* qBuf, half* kBuf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int learnableRope
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int tableIdx;
  if(learnableRope)
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  else
    tableIdx = pairIdx * seqLen + xy;
  float cosVal = __half2float(cosTable[tableIdx]);
  float sinVal = __half2float(sinTable[tableIdx]);

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = __half2float(qBuf[qIdx0]);
  float q1 = __half2float(qBuf[qIdx0+1]);
  qBuf[qIdx0] = __float2half(q0 * cosVal - q1 * sinVal);
  qBuf[qIdx0+1] = __float2half(q0 * sinVal + q1 * cosVal);

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = __half2float(kBuf[kIdx0]);
    float k1 = __half2float(kBuf[kIdx0+1]);
    kBuf[kIdx0] = __float2half(k0 * cosVal - k1 * sinVal);
    kBuf[kIdx0+1] = __float2half(k0 * sinVal + k1 * cosVal);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void applyRoPEQKLearnableRecomputeKernel(
  float* qBuf, float* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = qBuf[qIdx0];
  float q1 = qBuf[qIdx0+1];
  qBuf[qIdx0] = q0 * cosVal - q1 * sinVal;
  qBuf[qIdx0+1] = q0 * sinVal + q1 * cosVal;

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = kBuf[kIdx0];
    float k1 = kBuf[kIdx0+1];
    kBuf[kIdx0] = k0 * cosVal - k1 * sinVal;
    kBuf[kIdx0+1] = k0 * sinVal + k1 * cosVal;
  }
}

__global__
void applyRoPEQKLearnableRecomputeHalfKernel(
  half* qBuf, half* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = __half2float(qBuf[qIdx0]);
  float q1 = __half2float(qBuf[qIdx0+1]);
  qBuf[qIdx0] = __float2half(q0 * cosVal - q1 * sinVal);
  qBuf[qIdx0+1] = __float2half(q0 * sinVal + q1 * cosVal);

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = __half2float(kBuf[kIdx0]);
    float k1 = __half2float(kBuf[kIdx0+1]);
    kBuf[kIdx0] = __float2half(k0 * cosVal - k1 * sinVal);
    kBuf[kIdx0+1] = __float2half(k0 * sinVal + k1 * cosVal);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//Wrapper for the CUDA-only tensor-core flash attention (see cudaflashmma.cuh). On builds
//without it (ROCm), always reports unsupported so the caller falls back.

//--------------------------------------------------------------------------------------------------------------
// FlashAttention-style scaled dot product attention with online softmax (tiled).
// Grid: (numQGroups, numHeads, batchSize), block: BLOCK_Q threads.
// Each thread handles Q_PER_THREAD query positions, separated by BLOCK_Q within a workgroup.
// BLOCK_KV K/V rows are loaded into shared memory and reused across BLOCK_Q*Q_PER_THREAD queries.
// Layout: BSHD row-major (see header). Templated on qHeadDim/vHeadDim so inner loops unroll.
//
// Coalescing notes: K/V row stride in memory is qHeadDim/vHeadDim (== inner D dim of BSHD), so the
// cooperative tile-load loop reads consecutive D values across the warp -> fully coalesced if
// qHeadDim is a multiple of 32 (or BLOCK_Q divides qHeadDim cleanly).

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD, typename T>
__device__ __forceinline__
void flashAttentionTiledImpl(
  const T* Q, const T* K, const T* V, const T* mask, T* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
  const int tid = threadIdx.x;
  const int qBlockStart = blockIdx.x * (BLOCK_Q * Q_PER_THREAD);
  const int n = blockIdx.z;
  const int h = blockIdx.y;
  const int kvh = h * numKVHeads / numHeads;

  const int qTotalDim = numHeads * qHeadDim;
  const int kTotalDim = numKVHeads * qHeadDim;
  const int vTotalDim = numKVHeads * vHeadDim;
  const int oTotalDim = numHeads * vHeadDim;

  constexpr int K_TILE_STRIDE = qHeadDim;
  constexpr int V_TILE_STRIDE = vHeadDim;
  __shared__ float kTile[BLOCK_KV * K_TILE_STRIDE];
  __shared__ float vTile[BLOCK_KV * V_TILE_STRIDE];
  __shared__ float kMaskTile[BLOCK_KV];

  float qReg[Q_PER_THREAD * qHeadDim];
  float qMask[Q_PER_THREAD];
  float runningMax[Q_PER_THREAD];
  float runningSum[Q_PER_THREAD];
  float acc[Q_PER_THREAD * vHeadDim];

  // Load Q for the Q_PER_THREAD positions this thread owns.
  #pragma unroll
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * BLOCK_Q + tid;
    qMask[qi] = 0.0f;
    if(qPos < seqLen) {
      if(mask != NULL) {
        qMask[qi] = (float)mask[n * seqLen + qPos];
      } else {
        qMask[qi] = 1.0f;
      }
      if(qMask[qi] != 0.0f) {
        const T* qPtr = Q + ((size_t)n * seqLen + qPos) * qTotalDim + h * qHeadDim;
        #pragma unroll
        for(int d = 0; d < qHeadDim; d++) qReg[qi * qHeadDim + d] = (float)qPtr[d];
      }
    }
    runningMax[qi] = -1e30f;
    runningSum[qi] = 0.0f;
    #pragma unroll
    for(int d = 0; d < vHeadDim; d++) acc[qi * vHeadDim + d] = 0.0f;
  }

  // Iterate over K/V in BLOCK_KV-row tiles.
  for(int kvStart = 0; kvStart < seqLen; kvStart += BLOCK_KV) {
    // Cooperatively load K tile: BLOCK_KV rows of qHeadDim values (stride K_TILE_STRIDE).
    #pragma unroll
    for(int t = tid; t < BLOCK_KV * qHeadDim; t += BLOCK_Q) {
      int tileKPos = t / qHeadDim;
      int tileD = t % qHeadDim;
      int globalKPos = kvStart + tileKPos;
      float v = 0.0f;
      if(globalKPos < seqLen) {
        const T* kPtr = K + ((size_t)n * seqLen + globalKPos) * kTotalDim + kvh * qHeadDim;
        v = (float)kPtr[tileD];
      }
      kTile[tileKPos * K_TILE_STRIDE + tileD] = v;
    }
    // Cooperatively load V tile: BLOCK_KV rows of vHeadDim values (stride V_TILE_STRIDE).
    #pragma unroll
    for(int t = tid; t < BLOCK_KV * vHeadDim; t += BLOCK_Q) {
      int tileKPos = t / vHeadDim;
      int tileD = t % vHeadDim;
      int globalKPos = kvStart + tileKPos;
      float v = 0.0f;
      if(globalKPos < seqLen) {
        const T* vPtr = V + ((size_t)n * seqLen + globalKPos) * vTotalDim + kvh * vHeadDim;
        v = (float)vPtr[tileD];
      }
      vTile[tileKPos * V_TILE_STRIDE + tileD] = v;
    }
    // Cooperatively load mask tile.
    for(int t = tid; t < BLOCK_KV; t += BLOCK_Q) {
      int globalKPos = kvStart + t;
      float m = 0.0f;
      if(globalKPos < seqLen) {
        m = (mask != NULL) ? (float)mask[n * seqLen + globalKPos] : 1.0f;
      }
      kMaskTile[t] = m;
    }
    __syncthreads();

    int kvEnd = min(BLOCK_KV, seqLen - kvStart);

    // Each thread updates its Q_PER_THREAD queries against the shared K/V tile.
    #pragma unroll
    for(int qi = 0; qi < Q_PER_THREAD; qi++) {
      int qPos = qBlockStart + qi * BLOCK_Q + tid;
      if(qPos >= seqLen || qMask[qi] == 0.0f) continue;

      for(int tk = 0; tk < kvEnd; tk++) {
        if(kMaskTile[tk] == 0.0f) continue;

        float dot = 0.0f;
        #pragma unroll
        for(int d = 0; d < qHeadDim; d++) {
          dot += qReg[qi * qHeadDim + d] * kTile[tk * K_TILE_STRIDE + d];
        }
        dot *= scale;

        float newMax = fmaxf(runningMax[qi], dot);
        float expOldMax = __expf(runningMax[qi] - newMax);
        float expCur = __expf(dot - newMax);

        #pragma unroll
        for(int d = 0; d < vHeadDim; d++) {
          acc[qi * vHeadDim + d] = acc[qi * vHeadDim + d] * expOldMax + expCur * vTile[tk * V_TILE_STRIDE + d];
        }
        runningSum[qi] = runningSum[qi] * expOldMax + expCur;
        runningMax[qi] = newMax;
      }
    }
    __syncthreads();
  }

  // Write outputs.
  #pragma unroll
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * BLOCK_Q + tid;
    if(qPos >= seqLen) continue;
    T* outRow = output + ((size_t)n * seqLen + qPos) * oTotalDim + h * vHeadDim;
    if(qMask[qi] == 0.0f) {
      #pragma unroll
      for(int d = 0; d < vHeadDim; d++) outRow[d] = (T)0.0f;
    } else {
      float invSum = (runningSum[qi] > 0.0f) ? (1.0f / runningSum[qi]) : 0.0f;
      #pragma unroll
      for(int d = 0; d < vHeadDim; d++) outRow[d] = (T)(acc[qi * vHeadDim + d] * invSum);
    }
  }
}

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD>
__global__
void flashAttentionKernelFloat(
  const float* Q, const float* K, const float* V, const float* mask, float* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
  flashAttentionTiledImpl<qHeadDim, vHeadDim, BLOCK_Q, BLOCK_KV, Q_PER_THREAD, float>(
    Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);
}

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD>
__global__
void flashAttentionKernelHalf(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  flashAttentionTiledImpl<qHeadDim, vHeadDim, BLOCK_Q, BLOCK_KV, Q_PER_THREAD, half>(
    Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);
#endif
}

// Dispatch: pick template instantiation by (qHeadDim, vHeadDim). Add more shapes as needed.

#define FA_LAUNCH_FLOAT(QD, VD, BQ, BKV, QPT)                                   \
  do {                                                                          \
    int totalQPerBlock = (BQ) * (QPT);                                          \
    dim3 grid((seqLen + totalQPerBlock - 1) / totalQPerBlock, numHeads, batchSize); \
    flashAttentionKernelFloat<(QD), (VD), (BQ), (BKV), (QPT)><<<grid, (BQ), 0, stream>>>( \
      Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);              \
  } while(0)

#define FA_LAUNCH_HALF(QD, VD, BQ, BKV, QPT)                                    \
  do {                                                                          \
    int totalQPerBlock = (BQ) * (QPT);                                          \
    dim3 grid((seqLen + totalQPerBlock - 1) / totalQPerBlock, numHeads, batchSize); \
    flashAttentionKernelHalf<(QD), (VD), (BQ), (BKV), (QPT)><<<grid, (BQ), 0, stream>>>(  \
      Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);              \
  } while(0)

#undef FA_LAUNCH_FLOAT
#undef FA_LAUNCH_HALF

//--------------------------------------------------------------------------------------------------------------
// Convert mask [batchSize, seqLen] (0/1) into a fully-materialized additive attention bias of shape
// [batchSize, seqLen, seqLen] suitable for cuDNN SDPA's `[B, 1, S, S]` bias input.
//   bias[b, q, k] = (mask[b, k] != 0 ? 0 : -3e4).
// Note: the q dim is fully replicated since the mask only depends on k.
//
// The constant must be a large finite negative to avoid any chance of misbehavior in
// cuDNN's softmax, and it must fit in fp16 (max ~65504) since the bias tensor's dtype must match
// Q/K/V's. We use -3e4, the largest round value that leaves fp16 headroom for the model's own
// logits on top. Measured logit magnitudes on real models as of mid-2026 are < ~500.
//
// Threading: one thread per (b, q, k). Inner-most (warp) axis = k so we write contiguous bytes per
// (b, q) row. Each thread broadcast-reads mask[b, k], so within a warp all 32 lanes read consecutive
// halfs from mask[b, k..k+32) - fully coalesced.

__global__
void maskToAttnBiasFullKernel(const float* mask, float* outBias, int seqLen) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int q = blockIdx.y;
  int b = blockIdx.z;
  if(k >= seqLen)
    return;
  float m = mask[b * seqLen + k];
  outBias[((size_t)b * seqLen + q) * seqLen + k] = (m != 0.0f) ? 0.0f : -3e4f;
}

__global__
void maskToAttnBiasFullHalfKernel(const half* mask, half* outBias, int seqLen) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int q = blockIdx.y;
  int b = blockIdx.z;
  if(k >= seqLen)
    return;
  float m = __half2float(mask[b * seqLen + k]);
  outBias[((size_t)b * seqLen + q) * seqLen + k] = __float2half((m != 0.0f) ? 0.0f : -3e4f);
#endif
}

//--------------------------------------------------------------------------------------------------------------
// SwiGLU: out[i] = SiLU(a[i]) * b[i]

__global__
void swiGLUKernel(const float* a, const float* b, float* out, int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < size) {
    out[idx] = siluf(a[idx]) * b[idx];
  }
}

// Grid-stride pattern (mirrors OpenCL transformerSwiGLU): each thread handles ELTS_PER_THREAD
// half2 pairs separated by blockDim.x. swiGLU is purely memory-bound, so the win is issuing wide
// (32-bit half2) loads/stores instead of scalar 16-bit ones to better use memory bandwidth.
// Operates on pairCount = size/2 half2 elements; a scalar tail handles an odd final element.
template<int ELTS_PER_THREAD>
__global__
void swiGLUHalfStrideKernel(const half* a, const half* b, half* out, int size)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const half2* a2 = reinterpret_cast<const half2*>(a);
  const half2* b2 = reinterpret_cast<const half2*>(b);
  half2* out2 = reinterpret_cast<half2*>(out);
  int pairCount = size >> 1;
  int tileStart = blockIdx.x * blockDim.x * ELTS_PER_THREAD;
  int lid = threadIdx.x;
  #pragma unroll
  for(int d = 0; d < ELTS_PER_THREAD; d++) {
    int p = tileStart + d * blockDim.x + lid;
    if(p < pairCount) {
      half2 av = a2[p];
      half2 bv = b2[p];
      float a0 = __half2float(__low2half(av));
      float a1 = __half2float(__high2half(av));
      float b0 = __half2float(__low2half(bv));
      float b1 = __half2float(__high2half(bv));
      out2[p] = __halves2half2(__float2half(siluf(a0) * b0), __float2half(siluf(a1) * b1));
    }
  }
  // Tail: if size is odd, the last element isn't covered by any half2 pair. Handle it once.
  if((size & 1) != 0) {
    int last = size - 1;
    if(blockIdx.x == 0 && lid == 0) {
      float av = __half2float(a[last]);
      float bv = __half2float(b[last]);
      out[last] = __float2half(siluf(av) * bv);
    }
  }
#else
  (void)a; (void)b; (void)out; (void)size;
#endif
}

//--------------------------------------------------------------------------------------------------------------
// Masked residual add: trunk[i] += residual[i] * mask[spatial_idx]
// NCHW: trunk/residual [n, c, xy], mask [n, xy]
// NHWC: trunk/residual [n, xy, c], mask [n, xy]

__global__
void maskedResidualAddNCHWKernel(float* trunk, const float* residual, const float* mask, int cSize, int xySize)
{
  int xyIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(xyIdx >= xySize || cIdx >= cSize)
    return;
  int idx = (nIdx * cSize + cIdx) * xySize + xyIdx;
  float m = (mask != NULL) ? mask[nIdx * xySize + xyIdx] : 1.0f;
  trunk[idx] += residual[idx] * m;
}

__global__
void maskedResidualAddNCHWHalfKernel(half* trunk, const half* residual, const half* mask, int cSize, int xySize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xyIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(xyIdx >= xySize || cIdx >= cSize)
    return;
  int idx = (nIdx * cSize + cIdx) * xySize + xyIdx;
  float m = (mask != NULL) ? __half2float(mask[nIdx * xySize + xyIdx]) : 1.0f;
  trunk[idx] = __float2half(__half2float(trunk[idx]) + __half2float(residual[idx]) * m);
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void maskedResidualAddNHWCKernel(float* trunk, const float* residual, const float* mask, int xySize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int xyIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx >= cSize || xyIdx >= xySize)
    return;
  int idx = (nIdx * xySize + xyIdx) * cSize + cIdx;
  float m = (mask != NULL) ? mask[nIdx * xySize + xyIdx] : 1.0f;
  trunk[idx] += residual[idx] * m;
}

__global__
void maskedResidualAddNHWCHalfKernel(half* trunk, const half* residual, const half* mask, int xySize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int xyIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx >= cSize || xyIdx >= xySize)
    return;
  int idx = (nIdx * xySize + xyIdx) * cSize + cIdx;
  float m = (mask != NULL) ? __half2float(mask[nIdx * xySize + xyIdx]) : 1.0f;
  trunk[idx] = __float2half(__half2float(trunk[idx]) + __half2float(residual[idx]) * m);
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------
// RMSNorm with gamma/beta/activation (for trunk tip, non-spatial mode).
// NHWC: input/output [n, xy, c], gamma/beta [c], mask [n, xy]
// Each block handles one (n, xy) position.

__global__
void rmsNormGammaBetaNHWCKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x; // n * xySize + xy
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;

  const float* inRow = in + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = inRow[c] * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  float* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = inRow[c] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = val;
  }
}

// Lane count of a warp (CUDA) / wavefront (ROCm), for device code. On CUDA this is a literal so
// the reduction unrolls and the warp-id arithmetic stays a shift. On ROCm it has to be the runtime
// warpSize: wavefronts are 64 lanes on CDNA and either width on RDNA, and one binary can target
// both, so there is no compile-time answer.
#define KATAGO_WARP_LANES 32

// Sum one value per lane across a warp/wavefront.
__device__ __forceinline__ float warpReduceSumFloat(float acc) {
  #pragma unroll
  for(int off = KATAGO_WARP_LANES / 2; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

// Thread-block sizes for the shuffle-reducing kernels below must be a whole number of warps. This
// is the host-side multiple to round to: 64 on ROCm regardless of the actual wavefront width,
// which is a multiple of 32 and so is warp-aligned on wave32 RDNA as well.
static constexpr int gpuWarpBlockMultiple = 32;

// Vectorized half2 path: each thread loads ELTS_PER_THREAD half2 values (= 2*ELTS_PER_THREAD halfs).
// Block size = cSize / (2 * ELTS_PER_THREAD), which the launcher only picks when it is a whole
// number of warps. In-row values are kept in registers across the two passes so the kernel reads
// `in` only once. Per-warp shuffle reduction, then one inter-warp reduction in shared memory.
//
// Requires cSize % (2 * ELTS_PER_THREAD) == 0.

template<int ELTS_PER_THREAD>
__global__
void rmsNormGammaBetaNHWCHalfVecKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  constexpr int VALS_PER_THREAD = 2 * ELTS_PER_THREAD;
  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  const half2* inRow2 = reinterpret_cast<const half2*>(in + (size_t)pos * cSize);
  const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
  const half2* beta2  = reinterpret_cast<const half2*>(beta);
  half2* outRow2 = reinterpret_cast<half2*>(out + (size_t)pos * cSize);

  // Stage 1: load all of this thread's values into registers, compute sum of squares.
  float vals[VALS_PER_THREAD];
  float acc = 0.0f;
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;       // half2-pair index
    half2 v2 = inRow2[idx2];
    float v0 = __half2float(__low2half(v2)) * maskVal;
    float v1 = __half2float(__high2half(v2)) * maskVal;
    vals[2*e]     = v0;
    vals[2*e + 1] = v1;
    acc += v0 * v0 + v1 * v1;
  }

  // Stage 2: warp reduce, then inter-warp reduce via shared memory.
  acc = warpReduceSumFloat(acc);
  __shared__ float warpSums[32];  // blockDim is capped at 512, so at most 16 warps are used.
  int warpId = tid / KATAGO_WARP_LANES;
  int laneId = tid % KATAGO_WARP_LANES;
  if(laneId == 0) warpSums[warpId] = acc;
  __syncthreads();

  // First warp combines per-warp sums. blockDim is at most 512 and a warp is at least 32 lanes,
  // so numWarps is at most 16 and always fits in one warp.
  int numWarps = ((int)blockDim.x + KATAGO_WARP_LANES - 1) / KATAGO_WARP_LANES;
  float total = 0.0f;
  if(tid < numWarps) total = warpSums[tid];
  if(tid < KATAGO_WARP_LANES) {
    total = warpReduceSumFloat(total);
    if(tid == 0) warpSums[0] = total;
  }
  __syncthreads();
  float rms = rsqrtf(warpSums[0] / (float)cSize + epsilon);

  // Stage 3: compute output, reusing `vals` from registers.
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 g2 = gamma2[idx2];
    half2 b2 = beta2[idx2];
    float g0 = __half2float(__low2half(g2));
    float g1 = __half2float(__high2half(g2));
    float b0 = __half2float(__low2half(b2));
    float b1 = __half2float(__high2half(b2));
    float o0 = vals[2*e]     * rms * g0 + b0;
    float o1 = vals[2*e + 1] * rms * g1 + b1;
    if(activation == ACTIVATION_RELU) {
      o0 = fmaxf(o0, 0.0f);
      o1 = fmaxf(o1, 0.0f);
    } else if(activation == ACTIVATION_MISH) {
      o0 = mishf(o0);
      o1 = mishf(o1);
    } else if(activation == ACTIVATION_SILU) {
      o0 = siluf(o0);
      o1 = siluf(o1);
    }
    o0 *= maskVal;
    o1 *= maskVal;
    outRow2[idx2] = __halves2half2(__float2half(o0), __float2half(o1));
  }
#else
  (void)in; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)nSize; (void)xySize; (void)cSize; (void)epsilon; (void)activation;
#endif
}

// Generic (scalar) fallback for shapes the vectorized path can't handle.
__global__
void rmsNormGammaBetaNHWCHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  const half* inRow = in + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(inRow[c]) * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  half* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(inRow[c]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

// Fused masked residual add + RMSNorm: trunk += delta * mask (rounded to storage precision),
// then RMSNorm of the updated trunk into out. Numerically identical to
// customCudaMaskedResidualAddNHWC followed by customCudaRMSNormGammaBetaNHWC, but reads the
// data once instead of twice plus an extra round trip. out may alias delta: each row's delta
// values are fully consumed before anything is written to that row of out.

__global__
void residualAddRmsNormGammaBetaNHWCKernel(
  float* trunk, const float* delta, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;

  float* trunkRow = trunk + (size_t)pos * cSize;
  const float* deltaRow = delta + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float t = trunkRow[c] + deltaRow[c] * maskVal;
    trunkRow[c] = t;
    float val = t * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  float* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = trunkRow[c] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = val;
  }
}

__global__
void residualAddRmsNormGammaBetaNHWCHalfKernel(
  half* trunk, const half* delta, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  half* trunkRow = trunk + (size_t)pos * cSize;
  const half* deltaRow = delta + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    // Round through half so the stored trunk and the norm input match the unfused kernels.
    half th = __float2half(__half2float(trunkRow[c]) + __half2float(deltaRow[c]) * maskVal);
    trunkRow[c] = th;
    float val = __half2float(th) * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  half* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(trunkRow[c]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

// Vectorized variant of the fused kernel, mirroring rmsNormGammaBetaNHWCHalfVecKernel
// (same layout and reduction, see the comments there).
template<int ELTS_PER_THREAD>
__global__
void residualAddRmsNormGammaBetaNHWCHalfVecKernel(
  half* trunk, const half* delta, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  constexpr int VALS_PER_THREAD = 2 * ELTS_PER_THREAD;
  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  half2* trunkRow2 = reinterpret_cast<half2*>(trunk + (size_t)pos * cSize);
  const half2* deltaRow2 = reinterpret_cast<const half2*>(delta + (size_t)pos * cSize);
  const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
  const half2* beta2  = reinterpret_cast<const half2*>(beta);
  half2* outRow2 = reinterpret_cast<half2*>(out + (size_t)pos * cSize);

  // Stage 1: residual add (rounded through half, matching the unfused kernels), write the
  // updated trunk, keep the values in registers, and accumulate the sum of squares.
  float vals[VALS_PER_THREAD];
  float acc = 0.0f;
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 t2 = trunkRow2[idx2];
    half2 d2 = deltaRow2[idx2];
    half th0 = __float2half(__half2float(__low2half(t2)) + __half2float(__low2half(d2)) * maskVal);
    half th1 = __float2half(__half2float(__high2half(t2)) + __half2float(__high2half(d2)) * maskVal);
    trunkRow2[idx2] = __halves2half2(th0, th1);
    float v0 = __half2float(th0) * maskVal;
    float v1 = __half2float(th1) * maskVal;
    vals[2*e]     = v0;
    vals[2*e + 1] = v1;
    acc += v0 * v0 + v1 * v1;
  }

  // Stage 2: warp reduce, then inter-warp reduce via shared memory.
  acc = warpReduceSumFloat(acc);
  __shared__ float warpSums[32];
  int warpId = tid / KATAGO_WARP_LANES;
  int laneId = tid % KATAGO_WARP_LANES;
  if(laneId == 0) warpSums[warpId] = acc;
  __syncthreads();

  int numWarps = ((int)blockDim.x + KATAGO_WARP_LANES - 1) / KATAGO_WARP_LANES;
  float total = 0.0f;
  if(tid < numWarps) total = warpSums[tid];
  if(tid < KATAGO_WARP_LANES) {
    total = warpReduceSumFloat(total);
    if(tid == 0) warpSums[0] = total;
  }
  __syncthreads();
  float rms = rsqrtf(warpSums[0] / (float)cSize + epsilon);

  // Stage 3: compute output, reusing `vals` from registers.
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 g2 = gamma2[idx2];
    half2 b2 = beta2[idx2];
    float o0 = vals[2*e]     * rms * __half2float(__low2half(g2)) + __half2float(__low2half(b2));
    float o1 = vals[2*e + 1] * rms * __half2float(__high2half(g2)) + __half2float(__high2half(b2));
    if(activation == ACTIVATION_RELU) {
      o0 = fmaxf(o0, 0.0f);
      o1 = fmaxf(o1, 0.0f);
    } else if(activation == ACTIVATION_MISH) {
      o0 = mishf(o0);
      o1 = mishf(o1);
    } else if(activation == ACTIVATION_SILU) {
      o0 = siluf(o0);
      o1 = siluf(o1);
    }
    o0 *= maskVal;
    o1 *= maskVal;
    outRow2[idx2] = __halves2half2(__float2half(o0), __float2half(o1));
  }
#else
  (void)trunk; (void)delta; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)nSize; (void)xySize; (void)cSize; (void)epsilon; (void)activation;
#endif
}

// NCHW variant: input/output [n, c, xy], gamma/beta [c], mask [n, xy]
// Each block handles one (n, xy) position. Need to stride over channels.
__global__
void rmsNormGammaBetaNCHWKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation
) {
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x; // n * xySize + xy
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = in[(n * cSize + c) * xySize + xy] * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = in[(n * cSize + c) * xySize + xy] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    out[(n * cSize + c) * xySize + xy] = val;
  }
}

__global__
void rmsNormGammaBetaNCHWHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(in[(n * cSize + c) * xySize + xy]) * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(in[(n * cSize + c) * xySize + xy]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    out[(n * cSize + c) * xySize + xy] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//--------------------------------------------------------------------------------------------------------------
// Spatial RMSNorm: normalize over all C*H*W per batch element.
// NHWC: input/output [n, xy, c], gamma/beta [c], mask [n, xy], maskSum [n]
// NCHW: input/output [n, c, xy], gamma/beta [c], mask [n, xy], maskSum [n]
//
// Three-pass, deterministic:
//   Pass 1 (SumSq):  grid (numBlocksPerBatch, nSize). Many blocks per batch element grid-stride over
//                    the flat C*xy range, reduce in-block, write one partial per block into partialBuf.
//   Pass 2 (Reduce): grid (nSize). One block per batch element sums its numBlocksPerBatch partials
//                    (fixed order) into sumSqBuf[n].
//   Pass 3 (Apply):  grid (numApplyBlocks, nSize). Normalize + activation + remask, vectorized.
//
// The reduction in pass 1 is layout-agnostic: the value array is flat [n, C*xy] in both NHWC and NCHW,
// so we load it flat (half2-vectorized). Only the mask's xy derivation differs by layout.
//
// sumSqBuf layout: [nSize * (SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1)] floats.
//   [n * stride + 0 .. + numBlocksPerBatch-1] = pass-1 partials, written by pass 1, read by pass 2.
//   [n * stride + numBlocksPerBatch]          = final sum of squares, written by pass 2, read by pass 3.

static const int SPATIAL_RMSNORM_BLOCKS_PER_BATCH = 8;
// partialStride is always CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE; keep them in sync with the backend's alloc.
static_assert(CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE == SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1,
  "CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE must equal SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1");

// Choose how many blocks per batch element to launch for pass 1. Capped so each block gets enough
// work to amortize launch/reduction, and so pass 2 can reduce the partials within a single block.

// Pass 1: partial sum of squares. One block computes one partial over a strided slice of the flat range.
template<bool IS_NHWC>
__global__
void spatialRMSNormSumSqKernel(
  const float* in, const float* mask, float* partialBuf,
  int totalElems, int cSize, int xySize, int numBlocksPerBatch, int partialStride
) {
  extern __shared__ float srmsShared[];
  int n = blockIdx.y;
  int blk = blockIdx.x;
  int tid = threadIdx.x;

  const float* inRow = in + (size_t)n * totalElems;

  float acc = 0.0f;
  // Grid-stride over the flat range, this block covers indices blk, blk+numBlocksPerBatch, ... in tiles.
  for(int i = blk * blockDim.x + tid; i < totalElems; i += blockDim.x * numBlocksPerBatch) {
    int xy = IS_NHWC ? (i / cSize) : (i % xySize);
    float m = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * m;
    acc += val * val;
  }
  srmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) srmsShared[tid] += srmsShared[tid + s];
    __syncthreads();
  }
  if(tid == 0) partialBuf[n * partialStride + blk] = srmsShared[0];
}

template<bool IS_NHWC>
__global__
void spatialRMSNormSumSqHalfKernel(
  const half* in, const half* mask, float* partialBuf,
  int totalElems, int cSize, int xySize, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float srmsShared[];
  int n = blockIdx.y;
  int blk = blockIdx.x;
  int tid = threadIdx.x;

  const half* inRow = in + (size_t)n * totalElems;

  float acc = 0.0f;
  // For NHWC, two consecutive flat elements share the same xy (same mask), so vectorize with half2.
  if(IS_NHWC && (cSize & 1) == 0) {
    int totalPairs = totalElems >> 1;
    const half2* inRow2 = reinterpret_cast<const half2*>(inRow);
    int cPairs = cSize >> 1;
    for(int p = blk * blockDim.x + tid; p < totalPairs; p += blockDim.x * numBlocksPerBatch) {
      int xy = p / cPairs;
      float m = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      half2 v2 = inRow2[p];
      float v0 = __half2float(__low2half(v2)) * m;
      float v1 = __half2float(__high2half(v2)) * m;
      acc += v0 * v0 + v1 * v1;
    }
  }
  else {
    for(int i = blk * blockDim.x + tid; i < totalElems; i += blockDim.x * numBlocksPerBatch) {
      int xy = IS_NHWC ? (i / cSize) : (i % xySize);
      float m = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      float val = __half2float(inRow[i]) * m;
      acc += val * val;
    }
  }
  srmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) srmsShared[tid] += srmsShared[tid + s];
    __syncthreads();
  }
  if(tid == 0) partialBuf[n * partialStride + blk] = srmsShared[0];
#else
  //Do nothing, FP16 not supported
#endif
}

// Pass 2: reduce numBlocksPerBatch partials per batch element to a single value, in fixed order.
__global__
void spatialRMSNormReduceKernel(
  const float* partialBuf, float* sumSqBuf, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.x;
  // numBlocksPerBatch is small (<= SPATIAL_RMSNORM_BLOCKS_PER_BATCH); a single thread sums in fixed order.
  if(threadIdx.x != 0)
    return;
  float total = 0.0f;
  const float* row = partialBuf + (size_t)n * partialStride;
  for(int b = 0; b < numBlocksPerBatch; b++)
    total += row[b];
  sumSqBuf[n * partialStride + numBlocksPerBatch] = total;
}

// Pass 3 (apply): NHWC. grid (numApplyBlocks, nSize). Flat over C*xy; recover c = i % cSize, xy = i / cSize.
__global__
void spatialRMSNormApplyNHWCKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const float* inRow = in + (size_t)n * totalElems;
  float* outRow = out + (size_t)n * totalElems;

  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
    int xy = i / cSize;
    int c = i - xy * cSize;
    float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[i] = val;
  }
}

__global__
void spatialRMSNormApplyNHWCHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const half* inRow = in + (size_t)n * totalElems;
  half* outRow = out + (size_t)n * totalElems;

  // half2 path: a pair (i, i+1) shares xy/mask; gamma/beta indexed at c, c+1.
  if((cSize & 1) == 0) {
    int totalPairs = totalElems >> 1;
    int cPairs = cSize >> 1;
    const half2* inRow2 = reinterpret_cast<const half2*>(inRow);
    const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
    const half2* beta2 = reinterpret_cast<const half2*>(beta);
    half2* outRow2 = reinterpret_cast<half2*>(outRow);
    for(int p = blockIdx.x * blockDim.x + threadIdx.x; p < totalPairs; p += blockDim.x * gridDim.x) {
      int xy = p / cPairs;
      int cp = p - xy * cPairs;
      float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      half2 v2 = inRow2[p];
      half2 g2 = gamma2[cp];
      half2 b2 = beta2[cp];
      float o0 = __half2float(__low2half(v2)) * maskVal * rms * __half2float(__low2half(g2)) + __half2float(__low2half(b2));
      float o1 = __half2float(__high2half(v2)) * maskVal * rms * __half2float(__high2half(g2)) + __half2float(__high2half(b2));
      if(activation == ACTIVATION_RELU) { o0 = fmaxf(o0, 0.0f); o1 = fmaxf(o1, 0.0f); }
      else if(activation == ACTIVATION_MISH) { o0 = mishf(o0); o1 = mishf(o1); }
      else if(activation == ACTIVATION_SILU) { o0 = siluf(o0); o1 = siluf(o1); }
      o0 *= maskVal; o1 *= maskVal;
      outRow2[p] = __halves2half2(__float2half(o0), __float2half(o1));
    }
  }
  else {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
      int xy = i / cSize;
      int c = i - xy * cSize;
      float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      float val = __half2float(inRow[i]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
      if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
      else if(activation == ACTIVATION_MISH) val = mishf(val);
      else if(activation == ACTIVATION_SILU) val = siluf(val);
      val *= maskVal;
      outRow[i] = __float2half(val);
    }
  }
#else
  //Do nothing, FP16 not supported
#endif
}

// Pass 3 (apply): NCHW. Flat over C*xy; recover c = i / xySize, xy = i % xySize.
__global__
void spatialRMSNormApplyNCHWKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const float* inRow = in + (size_t)n * totalElems;
  float* outRow = out + (size_t)n * totalElems;

  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
    int c = i / xySize;
    int xy = i - c * xySize;
    float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[i] = val;
  }
}

__global__
void spatialRMSNormApplyNCHWHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const half* inRow = in + (size_t)n * totalElems;
  half* outRow = out + (size_t)n * totalElems;

  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
    int c = i / xySize;
    int xy = i - c * xySize;
    float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
    float val = __half2float(inRow[i]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[i] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//-- Host launchers ----------------------------------------------------------------------------------

