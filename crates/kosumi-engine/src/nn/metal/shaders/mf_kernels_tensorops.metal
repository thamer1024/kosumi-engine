// =============================================================================
// mf_kernels_tensorops.metal — Metal Fused: TensorOps 段階のカーネル（-std=metal4.0 → mf_tensorops.metallib）
//   Metal Performance Primitives（TensorOps）を使う。M5 以降では GPU の Neural Accelerator で動く。
//   macOS 26 以降が必要。読み込めない環境では、エンジンは自動で simdgroup 版を使う。
//   同じ処理の simdgroup 版（mf_kernels_simdgroup.metal）とは、名前の "tensorops"/"simdgroup" 以外を揃える。
// =============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mf_kernels_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

// -----------------------------------------------------------------------------
// KxK 畳み込み（ずらし GEMM, TensorOps）+ 後処理（MFConvParams::flags）
//   タイル TM 行 x TN 列、4 simdgroup。インスタンス:
//     mf_conv_tensorops        64 x 32（simdgroup 版と同じ形。出力チャンネルが 64 の倍数でないとき）
//     mf_conv_tensorops_64x64  64 x 64（mfbench の gemm_bench でほぼすべての形で最速）
//   後処理は cooperative tensor 上で行う（get_multidimensional_index で行・列を取る）。
//   融合した後処理（MF_EPI_STAGED）のときは、タイルを threadgroup メモリ T（型 ST）に置いてから列の組で処理する。
// -----------------------------------------------------------------------------
template <int TM, int TN, typename ST>
inline void mf_conv_tensorops_body(device half* X, device half* Wt, device half* Y, constant MFConvParams& p,
                                   device const float* bias, device const float* mask, constant MFEpiParams& ep,
                                   device const float* rowScale, device const float* cosT, device const float* sinT,
                                   threadgroup ST* T, uint2 tgid, uint tid, uint nthreads) {
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const int row0 = (int)tgid.y * TM;
    const int col0 = (int)tgid.x * TN;
    const int rad = p.ksize / 2;

    auto mY  = tensor(Y + (size_t)p.guard * p.cout, dextents<int, 2>{p.cout, p.rows}, array<int, 2>{1, p.cout});
    auto mA0 = tensor(X + (size_t)p.guard * p.cin, dextents<int, 2>{p.cin, p.rows}, array<int, 2>{1, p.cin});
    auto mB0 = tensor(Wt, dextents<int, 2>{p.cout, p.cin}, array<int, 2>{1, p.cout});
    auto tA0 = mA0.slice(0, row0);
    auto tB0 = mB0.slice(col0, 0);

    // 有効でない要素（タイル外）も含めて全要素を 0 にする。
    // ※ SDK ヘッダーの説明には cT.get_mask(i) で有効か判定する例があるが、実装側の名前は is_valid_element で、
    //   どちらが cooperative_tensor のメンバー名か確認できないので使わない。読み書きは下で範囲チェックしている。
    auto cD = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cD.get_capacity(); ++i)
        cD[i] = 0.0f;

    const int taps = p.ksize * p.ksize;
    for (int t = 0; t < taps; ++t) {
        const int off = (t / p.ksize - rad) * p.pw + (t % p.ksize - rad);
        auto mA = tensor(X + (size_t)(p.guard + off) * p.cin, dextents<int, 2>{p.cin, p.rows}, array<int, 2>{1, p.cin});
        auto mB = tensor(Wt + (size_t)t * p.cin * p.cout, dextents<int, 2>{p.cout, p.cin}, array<int, 2>{1, p.cout});
        auto tA = mA.slice(0, row0);
        auto tB = mB.slice(col0, 0);
        op.run(tA, tB, cD);
    }

    // 融合した後処理（SwiGLU / RoPE / RMSNorm の倍率）
    if (p.flags & MF_EPI_STAGED) {
        #pragma unroll
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            auto ids = cD.get_multidimensional_index(i);   // (列, 行)
            const int c = (int)ids[0], r = (int)ids[1];
            if (c < TN && r < TM) T[r * TN + c] = (ST)cD[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mf_epilogue_staged<TM, TN, ST>(T, row0, col0, p, ep, Y, mask, rowScale, cosT, sinT, tid, nthreads);
        return;
    }

    // 後処理（simdgroup 版と同じ）
    auto oD = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), half>();
    #pragma unroll
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        auto ids = cD.get_multidimensional_index(i);   // タイル内の (列, 行)。extents と同じく {N 方向, M 方向} の順
        const int col = col0 + (int)ids[0];
        const int row = row0 + (int)ids[1];
        float v = 0.0f;
        if (row < p.rows && col < p.cout) {
            v = cD[i];
            if (p.flags & MF_EPI_BOARD_BIAS) v += bias[(size_t)(row / p.boardRows) * p.cout + col];
            if (p.flags & MF_EPI_RESIDUAL) v += (float)Y[(size_t)(p.guard + row) * p.cout + col];
            if (p.flags & MF_EPI_BNACT) v = mf_activate(v * cosT[col] + sinT[col], ep.bnAct);   // cosT = BN の scale、sinT = bias
            // 最後にマスク（掛け算でなく選択）。余白・盤外は必ず 0 になる
            v = (mask[row] != 0.0f) ? v : 0.0f;
        }
        oD[i] = (half)v;
    }
    auto tY = mY.slice(col0, row0);
    oD.store(tY);
}

// T の型: 64x32 は float（8KB）、64x64 は threadgroup メモリを 8KB に抑えるため half
#define MF_DEF_CONV_TENSOROPS(NAME, TM, TN, ST)                                                        \
kernel void NAME(device half* X               [[buffer(0)]],                                           \
                 device half* Wt              [[buffer(1)]],                                           \
                 device half* Y               [[buffer(2)]],                                           \
                 constant MFConvParams& p     [[buffer(3)]],                                           \
                 device const float* bias     [[buffer(4)]],                                           \
                 device const float* mask     [[buffer(5)]],                                           \
                 constant MFEpiParams& ep     [[buffer(6)]],                                           \
                 device const float* rowScale [[buffer(7)]],                                           \
                 device const float* cosT     [[buffer(8)]],                                           \
                 device const float* sinT     [[buffer(9)]],                                           \
                 uint2 tgid [[threadgroup_position_in_grid]],                                          \
                 uint tid   [[thread_index_in_threadgroup]],                                           \
                 uint2 ntg  [[threads_per_threadgroup]]) {                                             \
    threadgroup ST T[TM * TN];                                                                         \
    mf_conv_tensorops_body<TM, TN, ST>(X, Wt, Y, p, bias, mask, ep, rowScale, cosT, sinT, T, tgid, tid, ntg.x); \
}

MF_DEF_CONV_TENSOROPS(mf_conv_tensorops, 64, 32, float)
MF_DEF_CONV_TENSOROPS(mf_conv_tensorops_64x64, 64, 64, half)

// -----------------------------------------------------------------------------
// 線形層 + SwiGLU（TensorOps、1x1 だけ）: Y[r][c] = mask ? silu(a) * g : 0、a = rs·(X·W1)[r][c]、g = rs·(X·Wg)[r][c]
//   W は [cin][2F]（列 0..F-1 = linear1、F..2F-1 = gate。交互に並べない）。p.cout = 2F、出力の行の幅 = F。
//   linear1 と gate のタイルを、同じ形の 2 つの cooperative tensor に累積する（要素の並びが同じなので、
//   threadgroup メモリを経由せず要素ごとに組み合わせられる）。rs = rowScale[row]（MF_EPI_ROWSCALE のとき）。
//   タイル 64 行 x 64 列（出力の列）、4 simdgroup。dispatch は registry の tileN = 128（重みの列）で ceil(2F/128) 列。
// -----------------------------------------------------------------------------
kernel void mf_linear_swiglu_tensorops(device half* X               [[buffer(0)]],
                                       device half* Wt              [[buffer(1)]],
                                       device half* Y               [[buffer(2)]],
                                       constant MFConvParams& p     [[buffer(3)]],
                                       device const float* bias     [[buffer(4)]],
                                       device const float* mask     [[buffer(5)]],
                                       constant MFEpiParams& ep     [[buffer(6)]],
                                       device const float* rowScale [[buffer(7)]],
                                       device const float* cosT     [[buffer(8)]],
                                       device const float* sinT     [[buffer(9)]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr int TM = 64, TN = 64;
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const int F = p.cout / 2;
    const int row0 = (int)tgid.y * TM;
    const int col0 = (int)tgid.x * TN;

    auto mA  = tensor(X + (size_t)p.guard * p.cin, dextents<int, 2>{p.cin, p.rows}, array<int, 2>{1, p.cin});
    auto mB1 = tensor(Wt, dextents<int, 2>{F, p.cin}, array<int, 2>{1, p.cout});
    auto mBg = tensor(Wt + F, dextents<int, 2>{F, p.cin}, array<int, 2>{1, p.cout});
    auto mY  = tensor(Y + (size_t)p.guard * F, dextents<int, 2>{F, p.rows}, array<int, 2>{1, F});
    auto tA  = mA.slice(0, row0);
    auto tB1 = mB1.slice(col0, 0);
    auto tBg = mBg.slice(col0, 0);

    auto cA = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cA.get_capacity(); ++i) { cA[i] = 0.0f; cG[i] = 0.0f; }
    op.run(tA, tB1, cA);
    op.run(tA, tBg, cG);

    auto oD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), half>();
    #pragma unroll
    for (uint16_t i = 0; i < cA.get_capacity(); ++i) {
        auto ids = cA.get_multidimensional_index(i);   // (列, 行)
        const int col = col0 + (int)ids[0];
        const int row = row0 + (int)ids[1];
        float v = 0.0f;
        if (row < p.rows && col < F && mask[row] != 0.0f) {
            const float rs = (p.flags & MF_EPI_ROWSCALE) ? rowScale[row] : 1.0f;
            const float a = cA[i] * rs, g = cG[i] * rs;
            v = a / (1.0f + exp(-a)) * g;
        }
        oD[i] = (half)v;
    }
    auto tY = mY.slice(col0, row0);
    oD.store(tY);
}

// -----------------------------------------------------------------------------
// 融合 attention（TensorOps）: mfbench/attn_mpp.metal をエンジンの並びに合わせたもの。tf3（ヘッドの次元 32）向け。
//   1 threadgroup = (クエリ 16 行, ヘッド h, 盤 b)。次の 3 段を 1 カーネルで行い、スコア行列をデバイスメモリに書き出さない:
//     1) S = Q·K^T（TensorOps、右を転置）→ threadgroup メモリ（型 ST）
//     2) P = softmax(scale·S)（行ごと。盤外・余白のキーは除く）→ 同じ場所に FP16 で上書き
//     3) O = P·V（TensorOps、cooperative tensor）→ 範囲を確かめて 1 要素ずつ書き出す
//   系列 = 盤 1 枚の行（パディング付きなら 441 行、詰めた並びなら 361 行）。boardRows <= LP のときだけ使う。
//   余白・盤外のクエリ行も計算するが、次の出力射影（1x1 畳み込み）の後処理で 0 になるので問題ない。
//   インスタンスは mf_attention_tensorops（クエリ 16 行、キー 448 まで、スコアは float、threadgroup メモリ 28KB）だけ。
//   2026-11-04 に試した キー 384 まで（float / half）・クエリ 32 行（half）の版は速くならなかったので削除した（mfbench/README.md）。
//   既定では、盤いっぱいの回は MPSGraph の scaledDotProductAttention を使い、このカーネルはそれ以外の回で使う。
//   引数・バッファは基準実装 mf_attention と同じ。dispatch: threadgroups (ceil(boardRows/16), numHeads, B), threads 128
// -----------------------------------------------------------------------------
constant constexpr int MF_ATTN_TO_D  = 32;   // ヘッドの次元（Q・V とも）

template <int BQ, int LP, typename ST>
inline void mf_attention_tensorops_body(device half* QKV, device half* out, device const float* mask,
                                        constant MFAttnParams& p, threadgroup ST* S,
                                        uint3 tg, uint sgid, uint lane) {
    constexpr int D = MF_ATTN_TO_D;
    constexpr int NSG = 4, RPS = BQ / NSG, CPL = LP / 32;

    const int q0 = (int)tg.x * BQ, h = (int)tg.y, b = (int)tg.z;
    const int L = p.boardRows;
    const int kvh = h / (p.numHeads / p.numKVHeads);
    const long base = (long)p.guard + (long)b * L;
    device half* Qb = QKV + base * p.ld + h * D;
    device half* Kb = QKV + base * p.ld + p.kOffset + kvh * D;
    device half* Vb = QKV + base * p.ld + p.vOffset + kvh * D;
    device half* Ob = out + base * p.outLd + h * D;
    device const float* mk = mask + (long)b * L;

    auto mQ = tensor(Qb, dextents<int, 2>{D, L}, array<int, 2>{1, p.ld});
    auto mK = tensor(Kb, dextents<int, 2>{D, L}, array<int, 2>{1, p.ld});
    auto mV = tensor(Vb, dextents<int, 2>{D, L}, array<int, 2>{1, p.ld});
    auto tS = tensor(S, dextents<int, 2>{LP, BQ}, array<int, 2>{1, LP});

    // 1) S = Q K^T : M = BQ, N = 64（キーのタイル）, K = D
    constexpr auto d1 = matmul2d_descriptor(BQ, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<d1, execution_simdgroups<NSG>> op1;
    auto tQ = mQ.slice(0, q0);
    for (int kt = 0; kt < LP; kt += 64) {
        if (kt >= L) break;
        auto tK = mK.slice(0, kt);
        auto tSk = tS.slice(kt, 0);
        op1.run(tQ, tK, tSk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) softmax
    threadgroup half* Ph = (threadgroup half*)S;   // P[r][c]（行の幅は LP のまま）
    // float のスコア: 全行をレジスタに読んでから、FP16 で書き戻す（P は S と並びが違うので一度に読む）
    float vals[RPS][CPL];
    for (int rr = 0; rr < RPS; ++rr) {
        const int r = (int)sgid * RPS + rr;
        float m = -INFINITY;
        for (int j = 0; j < CPL; ++j) {
            const int c = (int)lane + 32 * j;
            const bool ok = c < L && mk[c] != 0.0f;
            const float sv = ok ? (float)S[r * LP + c] : -INFINITY;
            vals[rr][j] = sv;
            m = max(m, sv);
        }
        m = simd_max(m);
        float sum = 0.0f;
        for (int j = 0; j < CPL; ++j) {
            const float e = (vals[rr][j] == -INFINITY) ? 0.0f : exp((vals[rr][j] - m) * p.scale);
            vals[rr][j] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int j = 0; j < CPL; ++j) vals[rr][j] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int rr = 0; rr < RPS; ++rr) {
        const int r = (int)sgid * RPS + rr;
        for (int j = 0; j < CPL; ++j) {
            const int c = (int)lane + 32 * j;
            Ph[r * LP + c] = (half)vals[rr][j];   // c >= L は 0（下の K = L の範囲外なので読まれない）
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) O = P V : M = BQ, N = D, K = L
    auto tP = tensor(Ph, dextents<int, 2>{L, BQ}, array<int, 2>{1, LP});
    constexpr auto d3 = matmul2d_descriptor(BQ, D, dynamic_length_v<int>, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d3, execution_simdgroups<NSG>> op3;
    auto cO = op3.template get_destination_cooperative_tensor<decltype(tP), decltype(mV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
    op3.run(tP, mV, cO);
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        auto ids = cO.get_multidimensional_index(i);   // (列, 行)
        const int col = (int)ids[0], row = q0 + (int)ids[1];
        if (row < L && row < q0 + BQ && col < D) Ob[(long)row * p.outLd + col] = (half)cO[i];
    }
}

#define MF_DEF_ATTN_TENSOROPS(NAME, BQ, LP, ST)                                                  \
kernel void NAME(device half* QKV           [[buffer(0)]],                                   \
                 device half* out           [[buffer(1)]],                                   \
                 device const float* mask   [[buffer(2)]],                                   \
                 constant MFAttnParams& p   [[buffer(3)]],                                   \
                 uint3 tg   [[threadgroup_position_in_grid]],                                \
                 uint sgid  [[simdgroup_index_in_threadgroup]],                              \
                 uint lane  [[thread_index_in_simdgroup]]) {                                 \
    threadgroup ST S[BQ * LP];                                                               \
    mf_attention_tensorops_body<BQ, LP, ST>(QKV, out, mask, p, S, tg, sgid, lane);           \
}

MF_DEF_ATTN_TENSOROPS(mf_attention_tensorops, 16, 448, float)

// -----------------------------------------------------------------------------
// Winograd F(2x2,3x3) の 16 枚の行列計算（TensorOps、grid の z = ξ）。MFWinoParams を参照
//   M[ξ] (T x cout) = V[ξ] (T x cin) · U[ξ] (cin x cout)、FP32 累積 → FP16。タイル 64x64、4 simdgroup
// -----------------------------------------------------------------------------
kernel void mf_wino_gemm_tensorops(device half* V              [[buffer(0)]],
                                   device half* U              [[buffer(1)]],
                                   device half* Mm             [[buffer(2)]],
                                   constant MFWinoParams& p    [[buffer(3)]],
                                   uint3 tgid [[threadgroup_position_in_grid]]) {
    const long z = (long)tgid.z;
    auto mA = tensor(V + z * p.T * p.cin, dextents<int, 2>{p.cin, p.T}, array<int, 2>{1, p.cin});
    auto mB = tensor(U + z * p.cin * p.cout, dextents<int, 2>{p.cout, p.cin}, array<int, 2>{1, p.cout});
    auto mC = tensor(Mm + z * p.T * p.cout, dextents<int, 2>{p.cout, p.T}, array<int, 2>{1, p.cout});
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = mA.slice(0, (int)tgid.y * 64);
    auto tB = mB.slice((int)tgid.x * 64, 0);
    auto tC = mC.slice((int)tgid.x * 64, (int)tgid.y * 64);
    op.run(tA, tB, tC);
}
