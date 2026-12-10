// =============================================================================
// mf_simd_gemm.h — Metal Fused バックエンド: simdgroup_matrix による GEMM の共通部品（Metal シェーダー用ヘッダー）
//
//   Neural Accelerator を持たない M1〜M4 向けの経路（M5 でも比較用に使える）。
//   エンジン（mf_kernels_simdgroup.metal）と mfbench（gemm_simd2.metal）の両方から include する。
//   Metal 3.1 の機能だけを使う（macOS 14 以降・M1 以降で動く）。
//
//   構成: 1 threadgroup が BM x BN の出力タイルを担当し、SGM x SGN 個の simdgroup で分担する。
//         各 simdgroup は (BM/SGM) x (BN/SGN) を 8x8 の行列片（FP32 累積）で持つ。
//         K 方向は BK ずつ threadgroup メモリに FP16 のまま読み込み（half4 単位、行に 8 要素の余白）、
//         half x half -> float で積和する（2026-11-05 の改良。旧版は FP32 に変換して置いていて約 1.7 倍遅かった）。
//   threadgroup メモリは「A・B の読み込み用」と「結果の書き出し用」で同じ領域を使い回す
//   （旧 simd_64x64 は 24KB を使っていて 1 コアに 1 threadgroup しか載らず、極端に遅かった）。
//
//   M3 以降（Dynamic Caching）では大きいタイル（多くのレジスタ）でも同時実行数が落ちにくい。
//   どの構成が速いかはチップごとに違うので、複数の構成を実体化してベンチ・自動選択で選ぶ。
// =============================================================================
#ifndef MF_SIMD_GEMM_H
#define MF_SIMD_GEMM_H

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

template <int BM_, int BN_, int BK_, int SGM_, int SGN_>
struct MFSimdCfg {
  static constant constexpr const int BM = BM_, BN = BN_, BK = BK_, SGM = SGM_, SGN = SGN_;
  static constant constexpr const int NSG = SGM * SGN;
  static constant constexpr const int NT = NSG * 32;          // threads / threadgroup
  static constant constexpr const int TM = BM / SGM;          // simdgroup あたりの行
  static constant constexpr const int TN = BN / SGN;          // simdgroup あたりの列
  static constant constexpr const int FM = TM / 8;
  static constant constexpr const int FN = TN / 8;
  static constant constexpr const int ALD = BK + 8;           // A タイルの行の幅（half、余白でバンク衝突を減らす）
  static constant constexpr const int BLD = BN + 8;           // B タイルの行の幅（half）
  static constant constexpr const int A_V = BM * BK / 4;      // A タイルの half4 の個数
  static constant constexpr const int B_V = BK * BN / 4;      // B タイルの half4 の個数
  static constant constexpr const int AB_HALF = BM * ALD + BK * BLD;
  static constant constexpr const int C_ELEMS = BM * BN;
  static constant constexpr const int SMEM = (AB_HALF + 1) / 2 > C_ELEMS ? (AB_HALF + 1) / 2 : C_ELEMS;  // float の個数
  static_assert(TM % 8 == 0 && TN % 8 == 0 && BK % 8 == 0 && BN % 4 == 0, "tile sizes must be multiples of 8");
};

template <typename Cfg>
struct MFSimdAcc {
  simdgroup_float8x8 f[Cfg::FM][Cfg::FN];
};

template <typename Cfg>
inline void mf_simd_zero(thread MFSimdAcc<Cfg>& acc) {
  for(int i = 0; i < Cfg::FM; ++i)
    for(int j = 0; j < Cfg::FN; ++j)
      acc.f[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
}

// acc += A[row0 .. row0+BM, 0..K] * B[0..K, col0 .. col0+BN]
//   A: 行優先、行の幅 lda、有効な行は 0..rowsA-1（範囲外は 0 として読む）
//   B: 行優先、行の幅 ldb、有効な列は 0..ncols-1
//   畳み込みでは A の先頭をタップごとにずらして何回も呼ぶ（ずらし GEMM）。
//   lda・ldb・K・ncols がすべて 4 の倍数なら half4 で読む（KataGo の形はほぼすべて）。そうでなければ 1 要素ずつ読む。
template <typename Cfg>
inline void mf_simd_accumulate(thread MFSimdAcc<Cfg>& acc, threadgroup float* smem,
                               device const half* A, int lda, int rowsA, int row0,
                               device const half* B, int ldb, int K, int ncols, int col0,
                               uint sgid, uint tid) {
  threadgroup half* As = (threadgroup half*)smem;     // [BM][ALD]
  threadgroup half* Bs = As + Cfg::BM * Cfg::ALD;     // [BK][BLD]
  const int sr = (int)(sgid / Cfg::SGN) * Cfg::TM;
  const int sc = (int)(sgid % Cfg::SGN) * Cfg::TN;
  const bool vec = ((lda | ldb | K | ncols) & 3) == 0;

  for(int k0 = 0; k0 < K; k0 += Cfg::BK) {
    for(int v = (int)tid; v < Cfg::A_V; v += Cfg::NT) {
      const int r = v / (Cfg::BK / 4), c = (v % (Cfg::BK / 4)) * 4;
      const int gr = row0 + r, gk = k0 + c;
      half4 x = half4(0.0h);
      if(gr < rowsA) {
        device const half* src = A + (long)gr * lda + gk;
        if(vec) { if(gk < K) x = *(device const half4*)src; }
        else {
          for(int q = 0; q < 4; ++q) if(gk + q < K) x[q] = src[q];
        }
      }
      *(threadgroup half4*)(As + r * Cfg::ALD + c) = x;
    }
    for(int v = (int)tid; v < Cfg::B_V; v += Cfg::NT) {
      const int r = v / (Cfg::BN / 4), c = (v % (Cfg::BN / 4)) * 4;
      const int gk = k0 + r, gc = col0 + c;
      half4 x = half4(0.0h);
      if(gk < K) {
        device const half* src = B + (long)gk * ldb + gc;
        if(vec) { if(gc < ncols) x = *(device const half4*)src; }
        else {
          for(int q = 0; q < 4; ++q) if(gc + q < ncols) x[q] = src[q];
        }
      }
      *(threadgroup half4*)(Bs + r * Cfg::BLD + c) = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(int kk = 0; kk < Cfg::BK; kk += 8) {
      simdgroup_half8x8 a[Cfg::FM], b[Cfg::FN];
      for(int i = 0; i < Cfg::FM; ++i) simdgroup_load(a[i], As + (sr + i * 8) * Cfg::ALD + kk, Cfg::ALD);
      for(int j = 0; j < Cfg::FN; ++j) simdgroup_load(b[j], Bs + kk * Cfg::BLD + sc + j * 8, Cfg::BLD);
      for(int i = 0; i < Cfg::FM; ++i)
        for(int j = 0; j < Cfg::FN; ++j)
          simdgroup_multiply_accumulate(acc.f[i][j], a[i], b[j], acc.f[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 累積結果を threadgroup メモリ（smem を [BM][BN] として再利用）に書き出す。
// 呼び出し後は全スレッドが smem[r * BN + c] でタイル内の任意の値を読める（後処理用）。
template <typename Cfg>
inline void mf_simd_stage(thread MFSimdAcc<Cfg>& acc, threadgroup float* smem, uint sgid) {
  const int sr = (int)(sgid / Cfg::SGN) * Cfg::TM;
  const int sc = (int)(sgid % Cfg::SGN) * Cfg::TN;
  threadgroup_barrier(mem_flags::mem_threadgroup);   // A・B の読み込み領域を使い終えてから上書き
  for(int i = 0; i < Cfg::FM; ++i)
    for(int j = 0; j < Cfg::FN; ++j)
      simdgroup_store(acc.f[i][j], smem + (sr + i * 8) * Cfg::BN + sc + j * 8, Cfg::BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#endif  // MF_SIMD_GEMM_H
