// =============================================================================
// mf_kernels_common.h — Metal Fused バックエンド: カーネル間で共通の構造体（Metal シェーダー用ヘッダー）
//   ホスト側（mf_engine.mm）の同名構造体と、フィールドの並びを必ず一致させること。
//
//   データの並び（畳み込み系、DESIGN.md 2.2）:
//     パディング付き NHWC。盤面ごとに (H+2P) x (W+2P) のマスを行優先で並べ、それを B 枚つなげる。
//     前後にガード行を置く: バッファの行 = guard + B*PH*PW + guard、各行が ld チャンネル（FP16）。
//     余白（パディング）と盤外のマスは常に 0 にしておく（次の畳み込みがそのまま使えるように）。
// =============================================================================
#ifndef MF_KERNELS_COMMON_H
#define MF_KERNELS_COMMON_H

#include <metal_stdlib>
using namespace metal;

struct MFPadLayout {
    int B;       // バッチ数（今回の apply で使う分）
    int H, W;    // 盤の大きさ（nnYLen, nnXLen）
    int P;       // パディング幅（最大のカーネル半径）
    int PH, PW;  // H+2P, W+2P
    int guard;   // 前後のガード行数（>= P*PW + P）
    int rows;    // B*PH*PW
};

// 畳み込みの後処理の指定（MFConvParams::flags のビット）
#define MF_EPI_BOARD_BIAS 1   // 盤ごとの bias（[B][cout] float）を足す（入力層: global 特徴由来）
#define MF_EPI_RESIDUAL   2   // 出力先の既存の値に足し込む（残差: trunk += conv(...)）
// 以下は transformer の融合（M4）。タイルを threadgroup メモリに置いてから後処理する（隣の列と組で扱うため）
#define MF_EPI_ROWSCALE   4   // 行ごとの倍率 rowScale[row] を掛ける（RMSNorm の重みを次の線形層に畳み込んだ残り）
#define MF_EPI_ROPE       8   // 列の組 (2i, 2i+1) を回す（Q・K の列だけ。MFEpiParams.ropeCols 未満）
#define MF_EPI_SWIGLU     16  // 列の組 (2c, 2c+1) = (linear1, gate) から silu(a)*g を出力列 c に書く（出力の幅は cout/2）
// 行の並びの付け替え（transformer の入れ子ブロックを、余白なしの「詰めた並び」で計算するため）
//   詰めた並び: 盤 1 枚 = H*W 行（盤上のマスだけ）。行 = b*H*W + y*W + x
#define MF_EPI_TO_COMPACT 32  // 入力はパディング付き、出力は詰めた並び（盤外・余白の行は書かない）
#define MF_EPI_TO_PADDED  64  // 入力は詰めた並び、出力はパディング付き（MF_EPI_RESIDUAL と組み合わせて残差を足す）
// BatchNorm（統合済み scale/bias）+ 活性化を融合: v = act(v * scale[c] + bias[c])、そのあとマスク。
//   MF_EPI_STAGED・BOARD_BIAS・RESIDUAL とは組み合わせない。scale は buffer(8)、bias は buffer(9)（RoPE の表と同じ場所。
//   RoPE は STAGED なので同時には使わない）、活性化の番号は MFEpiParams.bnAct
#define MF_EPI_BNACT      128
#define MF_EPI_STAGED     (MF_EPI_ROWSCALE | MF_EPI_ROPE | MF_EPI_SWIGLU | MF_EPI_TO_COMPACT | MF_EPI_TO_PADDED)

// KxK 畳み込み（ずらし GEMM）+ 後処理の引数。tensorops 版と simdgroup 版で共通。
//   どちらもタイルは 64 行 x 32 列、4 simdgroup。
//   後処理: v = conv [+ 盤ごとの bias] [+ 出力先の既存の値]、最後に盤外・余白を 0 にする
struct MFConvParams {
    int rows;       // B*PH*PW
    int cin;        // GEMM の K（= 入力の行の幅。余ったチャンネルの重みは 0）
    int cout;
    int guard;
    int pw;
    int ksize;      // 奇数（1 なら 1x1 畳み込み）
    int boardRows;  // PH*PW
    int flags;      // MF_EPI_*
};

// 融合する後処理の追加の引数（MF_EPI_STAGED のときだけ使う。それ以外では中身は見ない）
struct MFEpiParams {
    int outLd;                 // 出力の行の幅（SWIGLU なら cout/2、それ以外は cout）
    int ropeCols;              // RoPE を掛ける列の数（Q と K の列。V の列は掛けない）
    int headDim, numQHeads, numKHeads, kOffset, tableHeads, numPairs;
    int H, W, P, PW;           // 行 → 盤上の位置（RoPE の表を引く / 並びの付け替え。P・PW はパディング付きの側）
    int padBoardRows;          // パディング付きの盤 1 枚の行数（PH*PW。並びの付け替え用）
    int bnAct;                 // MF_EPI_BNACT の活性化の番号（mf_activate と同じ）
};

// BatchNorm（統合済み scale/bias）+ 活性化 + マスク: z = act((x [+ boardBias[b][c]]) * scale[c] + bias[c])、盤外・余白は 0
//   boardBias は global pooling ブロックの「盤ごとの bias」（Eigen の addNCBiasInplace）を次の BN に融合したもの
struct MFBnActParams {
    int rows;          // B*PH*PW
    int ch;            // チャンネル数（= 行の幅）
    int guard;
    int act;           // activations.h と同じ番号（0 identity, 1 relu, 2 mish, 3 silu, 12 mish_scale8）
    int boardRows;     // PH*PW（boardBias の盤番号の計算用）
    int hasBoardBias;  // 0/1
};

// global pooling（Eigen の poolRowsGPool）: 盤ごと・チャンネルごとに [平均, 平均*(sqrt(盤のマス数)-14)*0.1, 最大] を出す
//   最大は「盤外・余白 = -1」として取る（直前が BN+活性化+マスクなので盤外は 0 → 0 + (0 - 1) = -1）
//   mode=1 は value ヘッド用（Eigen の poolRowsValueHead）: [平均, 平均*(√s-14)*0.1, 平均*((√s-14)^2*0.01-0.1)]
struct MFPoolParams {
    int B;
    int ch;
    int guard;
    int boardRows;     // PH*PW
    int mode;          // 0 = global pooling ブロック / policy ヘッド、1 = value ヘッド
};

// 盤ごとの行列ベクトル積: out[b][o] = act(Σ_i in[b][i] * W[i][o] [+ bias[o]])（W は float、MatMulLayerDesc と同じ inC x outC）
struct MFMatVecParams {
    int B;
    int inC;
    int outC;
    int hasBias;       // 0/1
    int act;           // activations.h の番号（0 = そのまま）
};

// パディング付き NHWC（FP16）→ 本家の出力配列と同じ float NCHW [B][ch][H*W]（policy / ownership の書き出し）
struct MFUnpackParams {
    int B, ch, guard;
    int H, W, P, PW, boardRows;
};

// ---- transformer（M3）----
// RMSNorm（Eigen の TransformerRMSNormLayer）: z = mask ? x * rsqrt(mean(x^2) + eps) * w[c] : 0。1 行を 1 simdgroup で処理
struct MFRmsNormParams {
    int rows, ch, guard;
    float eps;
};

// RoPE（回転位置埋め込み）を Q と K に掛ける。QKV は 1 つのバッファ（行の幅 ld、Q は列 0〜、K は列 kOffset〜）
//   表は [tableHeads][numPairs][H*W]（Eigen の computeRopeCosSin と同じ）。学習済み RoPE は tableHeads = KV ヘッド数、固定は 1
struct MFRopeParams {
    int rows, ld, guard;
    int headDim, numPairs, numQHeads, numKHeads, kOffset, tableHeads;
    int H, W, P, PW, boardRows;
};

// attention（Eigen の TransformerAttentionBlock の Step 4 と同じ。盤ごと・ヘッドごと、盤外のキーは除く）
//   1 つのクエリ行・1 ヘッドを 1 simdgroup で処理（オンライン softmax）。出力は [rows][numHeads*vhd]
#define MF_ATTN_MAX_HD 64
struct MFAttnParams {
    int B, boardRows, guard, ld;
    int numHeads, numKVHeads, qhd, vhd, kOffset, vOffset, outLd;
    float scale;
};

// SwiGLU: z[c] = silu(x[c]) * x[F + c]（x は linear1 と gate をつないだ [rows][2F]、z は [rows][F]）
struct MFSwiGLUParams {
    int rows, F, guard;
};

// 活性化関数（activations.h / Eigen と同じ定義）
inline float mf_activate(float x, int act) {
    if (act == 1) return max(x, 0.0f);
    if (act == 2) { float sp = (x > 20.0f) ? x : log(1.0f + exp(x)); return x * precise::tanh(sp); }
    if (act == 3) return x / (1.0f + exp(-x));
    if (act == 12) { float y = 8.0f * x; float sp = (y > 20.0f) ? y : log(1.0f + exp(y)); return x * precise::tanh(sp); }
    return x;
}

// Winograd F(2x2,3x3) の 3x3 畳み込み（MF_WINO=1、2026-11-05）
//   1) mf_wino_input: 入力 4x4 タイル d → V[ξ][t][ci] = (B^T d B)[ξ]（ξ = 0..15、t = タイル番号）
//   2) mf_wino_gemm_*: M[ξ] (T x cout) = V[ξ] (T x cin) · U[ξ] (cin x cout)（U = G g G^T は読み込み時に CPU で変換）
//   3) mf_wino_output: Y(2x2) = A^T M A + 後処理（盤ごとの bias / 残差 / BN+活性化 / マスク）。余白の行には 0 を書く
struct MFWinoParams {
    int B, H, W, P, PH, PW, guard;
    int cin, cout;
    int tilesX, tilesY, T;     // T = B * tilesY * tilesX
    int boardRows;             // PH*PW
    int flags;                 // MF_EPI_BOARD_BIAS / MF_EPI_RESIDUAL / MF_EPI_BNACT だけ
    int act;                   // MF_EPI_BNACT の活性化の番号
};

// ---- 融合した後処理（tensorops 版・simdgroup 版の畳み込みで共通）----
//   T: このタイルの結果 [BM][BN]（float か half、threadgroup メモリ）。row0/col0: タイルの左上。
//   列を組 (2i, 2i+1) で扱う（BN と col0 は偶数）。最後に盤外・余白の行を 0 にする。
template <int BM, int BN, typename ST>
inline void mf_epilogue_staged(threadgroup const ST* T, int row0, int col0,
                               constant MFConvParams& p, constant MFEpiParams& e,
                               device half* Y, device const float* mask, device const float* rowScale,
                               device const float* cosT, device const float* sinT,
                               uint tid, uint nthreads) {
    const int HW = e.H * e.W;
    for (int k = (int)tid; k < BM * (BN / 2); k += (int)nthreads) {
        const int r = k / (BN / 2), cp = k % (BN / 2);
        const int row = row0 + r, col = col0 + 2 * cp;
        if (row >= p.rows || col >= p.cout) continue;

        // 出力の行（並びの付け替え）
        int orow = row;
        if (p.flags & MF_EPI_TO_COMPACT) {
            const int b = row / p.boardRows, rem = row % p.boardRows;
            const int y = rem / e.PW - e.P, x = rem % e.PW - e.P;
            if (y < 0 || y >= e.H || x < 0 || x >= e.W) continue;   // 盤外・余白の行は詰めた並びに無い
            orow = b * HW + y * e.W + x;
        } else if (p.flags & MF_EPI_TO_PADDED) {
            const int b = row / HW, pos = row % HW;
            orow = b * e.padBoardRows + (pos / e.W + e.P) * e.PW + (pos % e.W + e.P);
        }

        const bool on = mask[row] != 0.0f;
        const float rs = (p.flags & MF_EPI_ROWSCALE) ? rowScale[row] : 1.0f;
        float a = (float)T[r * BN + 2 * cp] * rs;
        float b = (col + 1 < p.cout) ? (float)T[r * BN + 2 * cp + 1] * rs : 0.0f;
        const long yrow = (long)(p.guard + orow) * e.outLd;
        if (p.flags & MF_EPI_SWIGLU) {
            const float v = on ? a / (1.0f + exp(-a)) * b : 0.0f;
            Y[yrow + col / 2] = (half)v;
            continue;
        }
        if ((p.flags & MF_EPI_ROPE) && on && col < e.ropeCols) {
            const int rem = row % p.boardRows;
            const int y = rem / e.PW - e.P, x = rem % e.PW - e.P;
            if (y >= 0 && y < e.H && x >= 0 && x < e.W) {
                const bool isK = col >= e.kOffset;
                const int h = (isK ? col - e.kOffset : col) / e.headDim;
                const int pr = (col % e.headDim) / 2;
                const int th = (e.tableHeads == 1) ? 0 : (isK ? h : h * e.numKHeads / e.numQHeads);
                const int ti = (th * e.numPairs + pr) * HW + y * e.W + x;
                const float cs = cosT[ti], sn = sinT[ti];
                const float a2 = a * cs - b * sn, b2 = a * sn + b * cs;
                a = a2; b = b2;
            }
        }
        if (p.flags & MF_EPI_RESIDUAL) {
            a += (float)Y[yrow + col];
            if (col + 1 < p.cout) b += (float)Y[yrow + col + 1];
        }
        Y[yrow + col] = (half)(on ? a : 0.0f);
        if (col + 1 < p.cout) Y[yrow + col + 1] = (half)(on ? b : 0.0f);
    }
}

// RMSNorm の行ごとの倍率だけを出す（重みは次の線形層に畳み込み済み）: r[row] = mask ? rsqrt(mean(x^2) + eps) : 0
//   dispatch: threadgroups (ceil(rows/4)), threads 128（1 行 = 1 simdgroup）
struct MFRowScaleParams {
    int rows, ch, guard;
    float eps;
};

#endif  // MF_KERNELS_COMMON_H
