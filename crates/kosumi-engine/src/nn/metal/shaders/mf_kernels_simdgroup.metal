// =============================================================================
// mf_kernels_simdgroup.metal — Metal Fused: 基本段階のカーネル（-std=metal3.1 → mf_simdgroup.metallib）
//   Metal 3.1 の機能（simdgroup_matrix）だけを使うので、macOS 14 以降・M1 以降で動く。
//   どの GPU でも使う処理（入力の変換、BatchNorm + 活性化など）もここに置く。
//   同じ処理の tensorops 版（mf_kernels_tensorops.metal）とは、名前の "simdgroup"/"tensorops" 以外を揃える。
// =============================================================================
#include <metal_stdlib>
#include "mf_kernels_common.h"
#include "mf_simd_gemm.h"

using namespace metal;

// -----------------------------------------------------------------------------
// 入力の変換: 本家の float・NCHW [B][C][H][W] → FP16・パディング付き NHWC [guard + rows + guard][ld]
//   ld >= C（余ったチャンネルは 0）。あわせてマスク（チャンネル 0）を float [rows] に書き出す（余白は 0）。
//   スレッド: x = チャンネル (0..ld-1), y = パディング座標の行 (0..rows-1)
// -----------------------------------------------------------------------------
kernel void mf_pack_input(device const float* in      [[buffer(0)]],
                          device half* out            [[buffer(1)]],
                          device float* mask          [[buffer(2)]],
                          constant MFPadLayout& L     [[buffer(3)]],
                          constant int2& cl           [[buffer(4)]],   // (C, ld)
                          uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x, r = (int)gid.y;
    const int C = cl.x, ld = cl.y;
    if (c >= ld || r >= L.rows) return;
    const int boardRows = L.PH * L.PW;
    const int b = r / boardRows, rem = r % boardRows;
    const int y = rem / L.PW - L.P, x = rem % L.PW - L.P;
    const bool inside = (y >= 0 && y < L.H && x >= 0 && x < L.W);
    float v = 0.0f;
    if (inside && c < C) v = in[(((size_t)b * C + c) * L.H + y) * L.W + x];
    out[(size_t)(L.guard + r) * ld + c] = (half)v;
    if (c == 0) mask[r] = inside ? in[(((size_t)b * C) * L.H + y) * L.W + x] : 0.0f;
}

// -----------------------------------------------------------------------------
// KxK 畳み込み（ずらし GEMM, simdgroup_matrix）+ 後処理（MFConvParams::flags）
//   Y[r] = mask[r] ? (Σ_tap X[r + off(tap)] · W_tap [+ bias[b(r)]] [+ Y_old[r]]) : 0
//   X: [guard + rows + guard][cin] FP16、W: [K*K][cin][cout] FP16、Y: [guard + rows + guard][cout] FP16
//   bias: [B][cout] float、mask: [rows] float
//   タイル 64 x 32（mf_conv_simdgroup）と 64 x 64（mf_conv_simdgroup_64x64、cout % 64 == 0 のとき）、
//   どちらも 4 simdgroup（2 x 2）、BK = 32。dispatch は tensorops 版と同じ。
// -----------------------------------------------------------------------------
template <typename Cfg>
inline void mf_conv_simdgroup_body(device const half* X, device const half* Wt, device half* Y,
                                   constant MFConvParams& p, device const float* bias, device const float* mask,
                                   constant MFEpiParams& ep, device const float* rowScale,
                                   device const float* cosT, device const float* sinT,
                                   threadgroup float* smem, uint2 tgid, uint sgid, uint tid) {
    const int row0 = (int)tgid.y * Cfg::BM;
    const int col0 = (int)tgid.x * Cfg::BN;
    const int rad = p.ksize / 2;

    MFSimdAcc<Cfg> acc;
    mf_simd_zero<Cfg>(acc);
    const int taps = p.ksize * p.ksize;
    for (int t = 0; t < taps; ++t) {
        const int off = (t / p.ksize - rad) * p.pw + (t % p.ksize - rad);
        mf_simd_accumulate<Cfg>(acc, smem,
                                X + (long)(p.guard + off) * p.cin, p.cin, p.rows, row0,
                                Wt + (long)t * p.cin * p.cout, p.cout, p.cin, p.cout, col0,
                                sgid, tid);
    }
    mf_simd_stage<Cfg>(acc, smem, sgid);

    if (p.flags & MF_EPI_STAGED) {   // 融合した後処理（SwiGLU / RoPE / RMSNorm の倍率）
        mf_epilogue_staged<Cfg::BM, Cfg::BN, float>(smem, row0, col0, p, ep, Y, mask, rowScale, cosT, sinT, tid, Cfg::NT);
        return;
    }

    // 後処理（tensorops 版と同じ）
    for (int e = (int)tid; e < Cfg::BM * Cfg::BN; e += Cfg::NT) {
        const int r = e / Cfg::BN, c = e % Cfg::BN;
        const int row = row0 + r, col = col0 + c;
        if (row >= p.rows || col >= p.cout) continue;
        float v = smem[e];
        if (p.flags & MF_EPI_BOARD_BIAS) v += bias[(long)(row / p.boardRows) * p.cout + col];
        const long yi = (long)(p.guard + row) * p.cout + col;
        if (p.flags & MF_EPI_RESIDUAL) v += (float)Y[yi];
        if (p.flags & MF_EPI_BNACT) v = mf_activate(v * cosT[col] + sinT[col], ep.bnAct);   // cosT = BN の scale、sinT = bias
        // 最後にマスク（掛け算でなく選択）。余白・盤外は必ず 0 になり、次の畳み込みのゼロ埋めとしてそのまま使える
        v = (mask[row] != 0.0f) ? v : 0.0f;
        Y[yi] = (half)v;
    }
}

#define MF_DEF_CONV_SIMDGROUP(NAME, BM, BN, BK, SGM, SGN)                                          \
kernel void NAME(device const half* X           [[buffer(0)]],                                     \
                 device const half* Wt          [[buffer(1)]],                                     \
                 device half* Y                 [[buffer(2)]],                                     \
                 constant MFConvParams& p       [[buffer(3)]],                                     \
                 device const float* bias       [[buffer(4)]],                                     \
                 device const float* mask       [[buffer(5)]],                                     \
                 constant MFEpiParams& ep       [[buffer(6)]],                                     \
                 device const float* rowScale   [[buffer(7)]],                                     \
                 device const float* cosT       [[buffer(8)]],                                     \
                 device const float* sinT       [[buffer(9)]],                                     \
                 uint2 tgid [[threadgroup_position_in_grid]],                                      \
                 uint sgid  [[simdgroup_index_in_threadgroup]],                                    \
                 uint tid   [[thread_index_in_threadgroup]]) {                                     \
    using Cfg = MFSimdCfg<BM, BN, BK, SGM, SGN>;                                                   \
    threadgroup float smem[Cfg::SMEM];                                                             \
    mf_conv_simdgroup_body<Cfg>(X, Wt, Y, p, bias, mask, ep, rowScale, cosT, sinT, smem, tgid, sgid, tid); \
}

MF_DEF_CONV_SIMDGROUP(mf_conv_simdgroup,       64, 32, 32, 2, 2)
MF_DEF_CONV_SIMDGROUP(mf_conv_simdgroup_64x64, 64, 64, 32, 2, 2)
// 小さいバッチ用（threadgroup の数がコア数に比べて少ないとき。cout % 64 == 0）
MF_DEF_CONV_SIMDGROUP(mf_conv_simdgroup_32x64, 32, 64, 32, 2, 2)

// -----------------------------------------------------------------------------
// BatchNorm（統合済み scale/bias）+ 活性化 + マスク（NormActConv の Norm 部分。Eigen の BatchNormLayer と同じ）
//   Z[r][c] = mask[r] ? act((X[r][c] [+ boardBias[b(r)][c]]) * scale[c] + bias[c]) : 0
//   X と Z は同じバッファでもよい（各要素を同じスレッドが読んでから書く）。
//   スレッド: x = チャンネル, y = パディング座標の行
// -----------------------------------------------------------------------------
kernel void mf_bn_act_mask(device const half* X          [[buffer(0)]],
                           device half* Z                [[buffer(1)]],
                           device const float* scale     [[buffer(2)]],
                           device const float* bias      [[buffer(3)]],
                           device const float* mask      [[buffer(4)]],
                           constant MFBnActParams& p     [[buffer(5)]],
                           device const float* boardBias [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x, r = (int)gid.y;
    if (c >= p.ch || r >= p.rows) return;
    const long i = (long)(p.guard + r) * p.ch + c;
    float v = 0.0f;
    if (mask[r] != 0.0f) {
        float x = (float)X[i];
        if (p.hasBoardBias) x += boardBias[(long)(r / p.boardRows) * p.ch + c];
        v = mf_activate(x * scale[c] + bias[c], p.act);
    }
    Z[i] = (half)v;
}

// -----------------------------------------------------------------------------
// global pooling（mode 0: Eigen の poolRowsGPool、mode 1: poolRowsValueHead と同じ）
//   out[b][c] = 平均、out[b][ch + c] = 平均 * (sqrt(盤のマス数) - 14) * 0.1、
//   out[b][2ch + c] = 最大（mode 0）/ 平均 * ((sqrt(盤のマス数) - 14)^2 * 0.01 - 0.1)（mode 1）
//   盤のマス数 = その盤のマスクの合計（小さい盤にも対応）。最大は盤外・余白を -1 として取る。
//   スレッド: x = チャンネル, y = 盤
// -----------------------------------------------------------------------------
kernel void mf_gpool(device const half* X         [[buffer(0)]],
                     device const float* mask     [[buffer(1)]],
                     device float* out            [[buffer(2)]],
                     constant MFPoolParams& p     [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x, b = (int)gid.y;
    if (c >= p.ch || b >= p.B) return;
    float s = 0.0f, m = -1.0f, msum = 0.0f;
    const long base = (long)p.guard + (long)b * p.boardRows;
    for (int r = 0; r < p.boardRows; ++r) {
        const float x = (float)X[(base + r) * p.ch + c];
        const float mk = mask[(long)b * p.boardRows + r];
        s += x;
        msum += mk;
        m = max(m, x + (mk - 1.0f));
    }
    const float mean = s / msum;
    const float sq = sqrt(msum) - 14.0f;
    device float* o = out + (long)b * 3 * p.ch;
    o[c] = mean;
    o[p.ch + c] = mean * sq * 0.1f;
    o[2 * p.ch + c] = (p.mode == 0) ? m : mean * (sq * sq * 0.01f - 0.1f);
}

// -----------------------------------------------------------------------------
// 盤ごとの行列ベクトル積（小さい: gpool の bias、policy の pass、value ヘッド）
//   out[b][o] = act(Σ_i in[b][i] * W[i][o] [+ bias[o]])。スレッド: x = 出力チャンネル, y = 盤
// -----------------------------------------------------------------------------
kernel void mf_matvec(device const float* in       [[buffer(0)]],
                      device const float* Wt       [[buffer(1)]],
                      device float* out            [[buffer(2)]],
                      constant MFMatVecParams& p   [[buffer(3)]],
                      device const float* bias     [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const int o = (int)gid.x, b = (int)gid.y;
    if (o >= p.outC || b >= p.B) return;
    const device float* x = in + (long)b * p.inC;
    float acc = 0.0f;
    for (int i = 0; i < p.inC; ++i) acc += x[i] * Wt[(long)i * p.outC + o];
    if (p.hasBias) acc += bias[o];
    out[(long)b * p.outC + o] = mf_activate(acc, p.act);
}

// -----------------------------------------------------------------------------
// 出力の書き出し: パディング付き NHWC（FP16）→ float NCHW [B][ch][H*W]（本家の policyResults / ownershipResults と同じ並び）
//   スレッド: x = 盤上の位置（y*W+x）, y = チャンネル, z = 盤
// -----------------------------------------------------------------------------
kernel void mf_unpack_spatial(device const half* X        [[buffer(0)]],
                              device float* out           [[buffer(1)]],
                              constant MFUnpackParams& p  [[buffer(2)]],
                              uint3 gid [[thread_position_in_grid]]) {
    const int pos = (int)gid.x, c = (int)gid.y, b = (int)gid.z;
    if (pos >= p.H * p.W || c >= p.ch || b >= p.B) return;
    const int y = pos / p.W, x = pos % p.W;
    const long r = (long)b * p.boardRows + (long)(y + p.P) * p.PW + (x + p.P);
    out[((long)b * p.ch + c) * (p.H * p.W) + pos] = (float)X[((long)p.guard + r) * p.ch + c];
}

// =============================================================================
// transformer（M3）の部品。どれも「1 行 = 1 マス」のパディング付き NHWC（FP16）の上で動く。
//   1 simdgroup = 32 スレッド（Apple GPU）を前提にする。threadgroup は 4 simdgroup（128 スレッド）。
// =============================================================================

// RMSNorm + マスク。X と Z は同じバッファでもよい（各要素を同じスレッドが読んでから書く）
//   dispatch: threadgroups (ceil(rows/4)), threads 128
kernel void mf_rmsnorm(device const half* X          [[buffer(0)]],
                       device half* Z                [[buffer(1)]],
                       device const float* w         [[buffer(2)]],
                       device const float* mask      [[buffer(3)]],
                       constant MFRmsNormParams& p   [[buffer(4)]],
                       uint tg   [[threadgroup_position_in_grid]],
                       uint sg   [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const int row = (int)tg * 4 + (int)sg;
    if (row >= p.rows) return;
    const long base = (long)(p.guard + row) * p.ch;
    if (mask[row] == 0.0f) {
        for (int c = (int)lane; c < p.ch; c += 32) Z[base + c] = 0.0h;
        return;
    }
    float ss = 0.0f;
    for (int c = (int)lane; c < p.ch; c += 32) { const float x = (float)X[base + c]; ss += x * x; }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)p.ch + p.eps);
    for (int c = (int)lane; c < p.ch; c += 32) Z[base + c] = (half)((float)X[base + c] * r * w[c]);
}

// RoPE: 隣り合う 2 チャンネル (2i, 2i+1) を回す（Eigen と同じ）。盤外・余白の行は触らない（0 のまま）
//   スレッド: x = ペア, y = ヘッド（Q のヘッド → K のヘッドの順）, z = 行
kernel void mf_rope(device half* QKV                [[buffer(0)]],
                    device const float* cosT        [[buffer(1)]],
                    device const float* sinT        [[buffer(2)]],
                    device const float* mask        [[buffer(3)]],
                    constant MFRopeParams& p        [[buffer(4)]],
                    uint3 gid [[thread_position_in_grid]]) {
    const int pr = (int)gid.x, hh = (int)gid.y, r = (int)gid.z;
    if (pr >= p.numPairs || hh >= p.numQHeads + p.numKHeads || r >= p.rows) return;
    if (mask[r] == 0.0f) return;
    const int rem = r % p.boardRows;
    const int y = rem / p.PW - p.P, x = rem % p.PW - p.P;
    if (y < 0 || y >= p.H || x < 0 || x >= p.W) return;
    const bool isK = hh >= p.numQHeads;
    const int h = isK ? hh - p.numQHeads : hh;
    const int col = (isK ? p.kOffset : 0) + h * p.headDim + 2 * pr;
    // 学習済み RoPE の表は KV ヘッドごと。Q のヘッド h は KV ヘッド h*numKHeads/numQHeads の表を使う
    const int th = (p.tableHeads == 1) ? 0 : (isK ? h : h * p.numKHeads / p.numQHeads);
    const int ti = (th * p.numPairs + pr) * (p.H * p.W) + y * p.W + x;
    const float cs = cosT[ti], sn = sinT[ti];
    device half* v = QKV + (long)(p.guard + r) * p.ld + col;
    const float x0 = (float)v[0], x1 = (float)v[1];
    v[0] = (half)(x0 * cs - x1 * sn);
    v[1] = (half)(x0 * sn + x1 * cs);
}

// attention（素直な実装: 1 クエリ行・1 ヘッドを 1 simdgroup、各レーンがキーを 32 個おきに受け持つオンライン softmax）
//   正しさの確認用の基準実装。速い版（TensorOps の融合 attention）は registry に別の候補として足す。
//   dispatch: threadgroups (ceil(rows/4), numHeads), threads 128
kernel void mf_attention(device const half* QKV      [[buffer(0)]],
                         device half* out            [[buffer(1)]],
                         device const float* mask    [[buffer(2)]],
                         constant MFAttnParams& p    [[buffer(3)]],
                         uint2 tg  [[threadgroup_position_in_grid]],
                         uint sg   [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const int rows = p.B * p.boardRows;
    const int qr = (int)tg.x * 4 + (int)sg, h = (int)tg.y;
    if (qr >= rows || h >= p.numHeads) return;
    device half* o = out + (long)(p.guard + qr) * p.outLd + h * p.vhd;
    if (mask[qr] == 0.0f) {
        for (int d = (int)lane; d < p.vhd; d += 32) o[d] = 0.0h;
        return;
    }
    const int kvh = h / (p.numHeads / p.numKVHeads);
    float q[MF_ATTN_MAX_HD], acc[MF_ATTN_MAX_HD];
    const device half* qp = QKV + (long)(p.guard + qr) * p.ld + h * p.qhd;
    for (int d = 0; d < p.qhd; ++d) q[d] = (float)qp[d] * p.scale;
    for (int d = 0; d < p.vhd; ++d) acc[d] = 0.0f;
    float m = -1e30f, l = 0.0f;
    const int b0 = (qr / p.boardRows) * p.boardRows;
    for (int kr = (int)lane; kr < p.boardRows; kr += 32) {
        const int row = b0 + kr;
        if (mask[row] == 0.0f) continue;
        const device half* kp = QKV + (long)(p.guard + row) * p.ld + p.kOffset + kvh * p.qhd;
        float s = 0.0f;
        for (int d = 0; d < p.qhd; ++d) s += q[d] * (float)kp[d];
        const float mn = max(m, s);
        const float corr = exp(m - mn), e = exp(s - mn);
        l = l * corr + e;
        const device half* vp = QKV + (long)(p.guard + row) * p.ld + p.vOffset + kvh * p.vhd;
        for (int d = 0; d < p.vhd; ++d) acc[d] = acc[d] * corr + e * (float)vp[d];
        m = mn;
    }
    const float M = simd_max(m);
    const float f = exp(m - M);
    const float L = simd_sum(l * f);
    const float invL = 1.0f / L;
    for (int d = 0; d < p.vhd; ++d) {
        const float v = simd_sum(acc[d] * f);
        if ((d & 31) == (int)lane) o[d] = (half)(v * invL);
    }
}

// SwiGLU + マスク。スレッド: x = チャンネル (0..F-1), y = 行
kernel void mf_swiglu(device const half* X          [[buffer(0)]],
                      device half* Z                [[buffer(1)]],
                      device const float* mask      [[buffer(2)]],
                      constant MFSwiGLUParams& p    [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x, r = (int)gid.y;
    if (c >= p.F || r >= p.rows) return;
    float v = 0.0f;
    if (mask[r] != 0.0f) {
        const long xi = (long)(p.guard + r) * (2 * p.F);
        const float a = (float)X[xi + c], g = (float)X[xi + p.F + c];
        v = a / (1.0f + exp(-a)) * g;
    }
    Z[(long)(p.guard + r) * p.F + c] = (half)v;
}

// RMSNorm の行ごとの倍率（mf_kernels_common.h の MFRowScaleParams）
kernel void mf_rms_rowscale(device const half* X          [[buffer(0)]],
                            device float* r               [[buffer(1)]],
                            device const float* mask      [[buffer(2)]],
                            constant MFRowScaleParams& p  [[buffer(3)]],
                            uint tg   [[threadgroup_position_in_grid]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const int row = (int)tg * 4 + (int)sg;
    if (row >= p.rows) return;
    if (mask[row] == 0.0f) { if (lane == 0) r[row] = 0.0f; return; }
    const long base = (long)(p.guard + row) * p.ch;
    float ss = 0.0f;
    for (int c = (int)lane; c < p.ch; c += 32) { const float x = (float)X[base + c]; ss += x * x; }
    ss = simd_sum(ss);
    if (lane == 0) r[row] = rsqrt(ss / (float)p.ch + p.eps);
}

// -----------------------------------------------------------------------------
// Winograd F(2x2,3x3)（MFWinoParams を参照。MF_WINO=1 のときだけ使う）
//   B^T = [[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]]、A^T = [[1,1,1,0],[0,1,-1,-1]]
// -----------------------------------------------------------------------------
// 1) 入力の変換。スレッド: x = 入力チャンネル, y = タイル番号
kernel void mf_wino_input(device const half* X        [[buffer(0)]],
                          device half* V              [[buffer(1)]],
                          constant MFWinoParams& p    [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x, t = (int)gid.y;
    if (c >= p.cin || t >= p.T) return;
    const int perB = p.tilesX * p.tilesY;
    const int b = t / perB, tt = t % perB, ty = tt / p.tilesX, tx = tt % p.tilesX;
    // 出力 (2ty, 2tx) の 3x3 は、パディング座標で (2ty + P - 1, 2tx + P - 1) から 4x4 を読む（はみ出しは 0）
    const int py0 = 2 * ty + p.P - 1, px0 = 2 * tx + p.P - 1;
    float d[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const int py = py0 + i, px = px0 + j;
            d[i][j] = (py < p.PH && px < p.PW)
                ? (float)X[(long)(p.guard + b * p.boardRows + py * p.PW + px) * p.cin + c] : 0.0f;
        }
    float u[4][4];   // B^T d
    for (int j = 0; j < 4; ++j) {
        u[0][j] = d[0][j] - d[2][j];
        u[1][j] = d[1][j] + d[2][j];
        u[2][j] = d[2][j] - d[1][j];
        u[3][j] = d[1][j] - d[3][j];
    }
    const long plane = (long)p.T * p.cin;
    device half* o = V + (long)t * p.cin + c;
    for (int i = 0; i < 4; ++i) {   // (B^T d) B
        o[(i * 4 + 0) * plane] = (half)(u[i][0] - u[i][2]);
        o[(i * 4 + 1) * plane] = (half)(u[i][1] + u[i][2]);
        o[(i * 4 + 2) * plane] = (half)(u[i][2] - u[i][1]);
        o[(i * 4 + 3) * plane] = (half)(u[i][1] - u[i][3]);
    }
}

// 3) 出力の変換 + 後処理。スレッド: x = 出力チャンネル, y = タイル番号（0..T-1）、
//    y >= T の分は「余白の行に 0 を書く」役（行 r = y - T、0..B*boardRows-1。盤の中の行は何もしない）
kernel void mf_wino_output(device const half* Mm       [[buffer(0)]],
                           device half* Y              [[buffer(1)]],
                           constant MFWinoParams& p    [[buffer(2)]],
                           device const float* bias    [[buffer(3)]],
                           device const float* mask    [[buffer(4)]],
                           device const float* bnScale [[buffer(5)]],
                           device const float* bnBias  [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x;
    if (c >= p.cout) return;
    if ((int)gid.y >= p.T) {
        const int r = (int)gid.y - p.T;
        if (r >= p.B * p.boardRows) return;
        const int rem = r % p.boardRows, py = rem / p.PW, px = rem % p.PW;
        if (py >= p.P && py < p.P + p.H && px >= p.P && px < p.P + p.W) return;
        Y[(long)(p.guard + r) * p.cout + c] = (half)0.0f;
        return;
    }
    const int t = (int)gid.y;
    const int perB = p.tilesX * p.tilesY;
    const int b = t / perB, tt = t % perB, ty = tt / p.tilesX, tx = tt % p.tilesX;
    const long plane = (long)p.T * p.cout;
    device const half* src = Mm + (long)t * p.cout + c;
    float m[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) m[i][j] = (float)src[(i * 4 + j) * plane];
    float a[2][4];   // A^T m
    for (int j = 0; j < 4; ++j) {
        a[0][j] = m[0][j] + m[1][j] + m[2][j];
        a[1][j] = m[1][j] - m[2][j] - m[3][j];
    }
    for (int i = 0; i < 2; ++i) {
        const float out[2] = {a[i][0] + a[i][1] + a[i][2], a[i][1] - a[i][2] - a[i][3]};
        for (int j = 0; j < 2; ++j) {
            const int y = 2 * ty + i, x = 2 * tx + j;
            if (y >= p.H || x >= p.W) continue;
            const int row = b * p.boardRows + (y + p.P) * p.PW + (x + p.P);
            const long yi = (long)(p.guard + row) * p.cout + c;
            float v = out[j];
            if (p.flags & MF_EPI_BOARD_BIAS) v += bias[(long)b * p.cout + c];
            if (p.flags & MF_EPI_RESIDUAL) v += (float)Y[yi];
            if (p.flags & MF_EPI_BNACT) v = mf_activate(v * bnScale[c] + bnBias[c], p.act);
            Y[yi] = (half)((mask[row] != 0.0f) ? v : 0.0f);
        }
    }
}

// 2) 16 枚の行列計算（simdgroup 版、grid の z = ξ）。タイル 64x64、4 simdgroup
kernel void mf_wino_gemm_simdgroup(device const half* V      [[buffer(0)]],
                                   device const half* U      [[buffer(1)]],
                                   device half* Mm           [[buffer(2)]],
                                   constant MFWinoParams& p  [[buffer(3)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint sgid  [[simdgroup_index_in_threadgroup]],
                                   uint tid   [[thread_index_in_threadgroup]]) {
    using Cfg = MFSimdCfg<64, 64, 32, 2, 2>;
    threadgroup float smem[Cfg::SMEM];
    const long z = (long)tgid.z;
    const int row0 = (int)tgid.y * Cfg::BM, col0 = (int)tgid.x * Cfg::BN;
    MFSimdAcc<Cfg> acc;
    mf_simd_zero<Cfg>(acc);
    mf_simd_accumulate<Cfg>(acc, smem, V + z * p.T * p.cin, p.cin, p.T, row0,
                            U + z * p.cin * p.cout, p.cout, p.cin, p.cout, col0, sgid, tid);
    mf_simd_stage<Cfg>(acc, smem, sgid);
    device half* C = Mm + z * p.T * p.cout;
    for (int e = (int)tid; e < Cfg::BM * Cfg::BN; e += Cfg::NT) {
        const int r = e / Cfg::BN, cc = e % Cfg::BN;
        const int row = row0 + r, col = col0 + cc;
        if (row < p.T && col < p.cout) C[(long)row * p.cout + col] = (half)smem[e];
    }
}
