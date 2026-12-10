
#ifndef PRECISION_STORAGE
  #define PRECISION_STORAGE 32
#endif
#if PRECISION_STORAGE == 16
  #pragma OPENCL EXTENSION cl_khr_fp16: enable
  typedef half realstore;
  #define LOAD(__buf,__x) vload_half((__x),(__buf))
  #define STORE(__buf,__x,__y) vstore_half((__y),(__x),(__buf))
#else
  typedef float realstore;
  #define LOAD(__buf,__x) ((__buf)[(__x)])
  #define STORE(__buf,__x,__y) ((__buf)[(__x)] = (__y))
#endif

#ifndef Q_PER_THREAD
  #define Q_PER_THREAD 1
#endif

__kernel void scaledDotProductAttention(
  __global realstore* Q,       // (N*numHeads, headDim, seqLen)
  __global realstore* K,       // (N*numKVHeads, headDim, seqLen)
  __global realstore* V,       // (N*numKVHeads, vHeadDim, seqLen)
  __global realstore* output,  // (N*numHeads, vHeadDim, seqLen)
  __global realstore* mask,    // (N, seqLen) - 0 for masked positions
  int seqLen,
  int numHeads,
  int numKVHeads,
  float scale                  // 1/sqrt(headDim)
) {
  const int localIdx = get_local_id(0);   // 0..ATTN_BLOCK_Q-1
  const int qBlockStart = get_group_id(0) * (ATTN_BLOCK_Q * Q_PER_THREAD);
  const int bh = get_global_id(1);        // batch * numHeads + head

  const int n = bh / numHeads;
  const int h = bh % numHeads;
  const int kvh = h / (numHeads / numKVHeads);
  const int kvBase = n * numKVHeads + kvh;

  // Local memory for K and V tiles
  __local float kTile[ATTN_BLOCK_KV * ATTN_HEAD_DIM];
  __local float vTile[ATTN_BLOCK_KV * ATTN_V_HEAD_DIM];
  __local float kMaskTile[ATTN_BLOCK_KV];

  // Load query vectors and masks for all Q_PER_THREAD positions into private registers
  float q[Q_PER_THREAD * ATTN_HEAD_DIM];
  float qMask[Q_PER_THREAD];
  float runningMax[Q_PER_THREAD];
  float runningSum[Q_PER_THREAD];
  float acc[Q_PER_THREAD * ATTN_V_HEAD_DIM];

  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * ATTN_BLOCK_Q + localIdx;
    qMask[qi] = 0.0f;
    if(qPos < seqLen) {
      qMask[qi] = LOAD(mask, n * seqLen + qPos);
      if(qMask[qi] != 0.0f) {
        for(int d = 0; d < ATTN_HEAD_DIM; d++) {
          q[qi * ATTN_HEAD_DIM + d] = LOAD(Q, (bh * ATTN_HEAD_DIM + d) * seqLen + qPos);
        }
      }
    }
    runningMax[qi] = -1e30f;
    runningSum[qi] = 0.0f;
    for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
      acc[qi * ATTN_V_HEAD_DIM + d] = 0.0f;
    }
  }

  // Iterate over key/value positions in tiles
  for(int kvStart = 0; kvStart < seqLen; kvStart += ATTN_BLOCK_KV) {
    // Cooperatively load K tile into local memory
    for(int t = localIdx; t < ATTN_BLOCK_KV * ATTN_HEAD_DIM; t += ATTN_BLOCK_Q) {
      int tileKPos = t / ATTN_HEAD_DIM;
      int tileD = t % ATTN_HEAD_DIM;
      int globalKPos = kvStart + tileKPos;
      if(globalKPos < seqLen) {
        kTile[tileKPos * ATTN_HEAD_DIM + tileD] = LOAD(K, (kvBase * ATTN_HEAD_DIM + tileD) * seqLen + globalKPos);
      } else {
        kTile[tileKPos * ATTN_HEAD_DIM + tileD] = 0.0f;
      }
    }

    // Cooperatively load V tile
    for(int t = localIdx; t < ATTN_BLOCK_KV * ATTN_V_HEAD_DIM; t += ATTN_BLOCK_Q) {
      int tileKPos = t / ATTN_V_HEAD_DIM;
      int tileD = t % ATTN_V_HEAD_DIM;
      int globalKPos = kvStart + tileKPos;
      if(globalKPos < seqLen) {
        vTile[tileKPos * ATTN_V_HEAD_DIM + tileD] = LOAD(V, (kvBase * ATTN_V_HEAD_DIM + tileD) * seqLen + globalKPos);
      } else {
        vTile[tileKPos * ATTN_V_HEAD_DIM + tileD] = 0.0f;
      }
    }

    // Cooperatively load mask for this KV tile
    for(int t = localIdx; t < ATTN_BLOCK_KV; t += ATTN_BLOCK_Q) {
      int globalKPos = kvStart + t;
      if(globalKPos < seqLen) {
        kMaskTile[t] = LOAD(mask, n * seqLen + globalKPos);
      } else {
        kMaskTile[t] = 0.0f;
      }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    int kvEnd = min(ATTN_BLOCK_KV, seqLen - kvStart);

    // Each thread processes Q_PER_THREAD query positions against the shared KV tile
    for(int qi = 0; qi < Q_PER_THREAD; qi++) {
      int qPos = qBlockStart + qi * ATTN_BLOCK_Q + localIdx;
      if(qPos < seqLen && qMask[qi] != 0.0f) {
        for(int tileK = 0; tileK < kvEnd; tileK++) {
          if(kMaskTile[tileK] == 0.0f)
            continue;

          // Dot product Q . K
          float dot = 0.0f;
          for(int d = 0; d < ATTN_HEAD_DIM; d++) {
            dot += q[qi * ATTN_HEAD_DIM + d] * kTile[tileK * ATTN_HEAD_DIM + d];
          }
          dot *= scale;

          // Online softmax update
          float newMax = fmax(runningMax[qi], dot);
          float expOldMax = exp(runningMax[qi] - newMax);
          float expCur = exp(dot - newMax);

          for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
            acc[qi * ATTN_V_HEAD_DIM + d] *= expOldMax;
          }
          runningSum[qi] = runningSum[qi] * expOldMax + expCur;
          runningMax[qi] = newMax;

          for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
            acc[qi * ATTN_V_HEAD_DIM + d] += expCur * vTile[tileK * ATTN_V_HEAD_DIM + d];
          }
        }
      }
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Write output for all Q_PER_THREAD positions
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * ATTN_BLOCK_Q + localIdx;
    if(qPos < seqLen) {
      if(qMask[qi] == 0.0f) {
        for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
          STORE(output, (bh * ATTN_V_HEAD_DIM + d) * seqLen + qPos, 0.0f);
        }
      } else {
        float invSum = (runningSum[qi] > 0.0f) ? (1.0f / runningSum[qi]) : 0.0f;
        for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
          float result = acc[qi * ATTN_V_HEAD_DIM + d] * invSum;
          STORE(output, (bh * ATTN_V_HEAD_DIM + d) * seqLen + qPos, result);
        }
      }
    }
  }
}
