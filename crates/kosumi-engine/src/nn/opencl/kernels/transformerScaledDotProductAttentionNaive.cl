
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

__kernel void scaledDotProductAttentionNaive(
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
  const int qPos = get_global_id(0);
  const int bh = get_global_id(1);  // batch * numHeads + head

  const int n = bh / numHeads;
  const int h = bh % numHeads;
  const int kvh = h / (numHeads / numKVHeads);
  const int kvBase = n * numKVHeads + kvh;

  if(qPos >= seqLen)
    return;

  float qMask = LOAD(mask, n * seqLen + qPos);
  if(qMask == 0.0f) {
    for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
      STORE(output, (bh * ATTN_V_HEAD_DIM + d) * seqLen + qPos, 0.0f);
    }
    return;
  }

  // Load query vector into private registers
  float q[ATTN_HEAD_DIM];
  for(int d = 0; d < ATTN_HEAD_DIM; d++) {
    q[d] = LOAD(Q, (bh * ATTN_HEAD_DIM + d) * seqLen + qPos);
  }

  // Online softmax: iterate over all key positions
  float runningMax = -1e30f;
  float runningSum = 0.0f;
  float acc[ATTN_V_HEAD_DIM];
  for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
    acc[d] = 0.0f;
  }

  for(int kPos = 0; kPos < seqLen; kPos++) {
    float kMask = LOAD(mask, n * seqLen + kPos);
    if(kMask == 0.0f)
      continue;

    // Dot product Q . K
    float dot = 0.0f;
    for(int d = 0; d < ATTN_HEAD_DIM; d++) {
      float kVal = LOAD(K, (kvBase * ATTN_HEAD_DIM + d) * seqLen + kPos);
      dot += q[d] * kVal;
    }
    dot *= scale;

    // Online softmax update
    float newMax = fmax(runningMax, dot);
    float expOldMax = exp(runningMax - newMax);
    float expCur = exp(dot - newMax);

    for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
      acc[d] *= expOldMax;
    }
    runningSum = runningSum * expOldMax + expCur;
    runningMax = newMax;

    for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
      float vVal = LOAD(V, (kvBase * ATTN_V_HEAD_DIM + d) * seqLen + kPos);
      acc[d] += expCur * vVal;
    }
  }

  // Normalize and write output
  float invSum = (runningSum > 0.0f) ? (1.0f / runningSum) : 0.0f;
  for(int d = 0; d < ATTN_V_HEAD_DIM; d++) {
    float result = acc[d] * invSum;
    STORE(output, (bh * ATTN_V_HEAD_DIM + d) * seqLen + qPos, result);
  }
}
