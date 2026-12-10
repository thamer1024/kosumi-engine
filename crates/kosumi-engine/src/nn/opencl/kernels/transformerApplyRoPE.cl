
#ifndef PRECISION
  #define PRECISION 32
#endif
#ifndef PRECISION_STORAGE
  #define PRECISION_STORAGE 32
#endif

#if PRECISION == 16
  #pragma OPENCL EXTENSION cl_khr_fp16: enable
  typedef half real;
  #define ZERO 0.0h
  #define ONE 1.0h
  #define HUNDRED 100.0h
  #define FOURTEEN 14.0h
  #define TEN 10.0h
  #define EIGHT 8.0h
  #define FIVE 5.0h
  #define FOUR 4.0h
  #define TWO 2.0h
  #define HALF 0.5h
  #define TWOP5 2.5h
  #define SQRT8 2.82842712475h
  #define SQRT2 1.41421356237h
  #define SQRTHALF 0.70710678118h
  #define SQRTEIGHTH 0.35355339059h
  #define LOG1PEXPTHRESHOLD 20.0f
  #define floatToReal(_r) (convert_half(_r))

#elif PRECISION == 32
  typedef float real;
  #define ZERO 0.0f
  #define ONE 1.0f
  #define HUNDRED 100.0f
  #define FOURTEEN 14.0f
  #define TEN 10.0f
  #define EIGHT 8.0f
  #define FIVE 5.0f
  #define FOUR 4.0f
  #define TWO 2.0f
  #define HALF 0.5f
  #define TWOP5 2.5f
  #define SQRT8 2.82842712475f
  #define SQRT2 1.41421356237f
  #define SQRTHALF 0.70710678118f
  #define SQRTEIGHTH 0.35355339059f
  #define LOG1PEXPTHRESHOLD 20.0f
  #define floatToReal(_r) (_r)
#endif

#if PRECISION_STORAGE == 16
  typedef half realstore;
  #if PRECISION == 16
    #define LOAD(__buf,__x) ((__buf)[(__x)])
    #define STORE(__buf,__x,__y) ((__buf)[(__x)] = (__y))
  #elif PRECISION == 32
    #define LOAD(__buf,__x) vload_half((__x),(__buf))
    #define STORE(__buf,__x,__y) vstore_half((__y),(__x),(__buf))
  #endif
#elif PRECISION_STORAGE == 32
  typedef float realstore;
  #define LOAD(__buf,__x) ((__buf)[(__x)])
  #define STORE(__buf,__x,__y) ((__buf)[(__x)] = (__y))
#endif


__kernel void transformerApplyRoPE(
  __global realstore* data,     // N, numBufHeads, headDim, HW - modified in place
  __global float* cosTable,     // numKVHeads, numPairs, HW (learnable) or numPairs, HW (fixed)
  __global float* sinTable,     // same layout as cosTable
  int nSize,
  int numBufHeads,
  int numKVHeads,
  int headDim,
  int xySize,
  int numPairs,
  int learnableRope   // 1 = per-head tables, 0 = shared tables
) {
  const int xy = get_global_id(0);
  const int pairIdx = get_global_id(1);  // which pair within headDim (0..numPairs-1)
  const int nh = get_global_id(2);       // n * numBufHeads + h

  int n = nh / numBufHeads;
  int h = nh % numBufHeads;

  if(n < nSize && pairIdx < numPairs && xy < xySize) {
    int idx0 = ((n * numBufHeads + h) * headDim + pairIdx * 2) * xySize + xy;
    int idx1 = ((n * numBufHeads + h) * headDim + pairIdx * 2 + 1) * xySize + xy;

    float x0 = LOAD(data, idx0);
    float x1 = LOAD(data, idx1);

    int tableIdx;
    if(learnableRope) {
      int kvh = h * numKVHeads / numBufHeads;
      tableIdx = (kvh * numPairs + pairIdx) * xySize + xy;
    } else {
      tableIdx = pairIdx * xySize + xy;
    }

    float cosVal = cosTable[tableIdx];
    float sinVal = sinTable[tableIdx];

    float out0 = x0 * cosVal - x1 * sinVal;
    float out1 = x0 * sinVal + x1 * cosVal;

    STORE(data, idx0, floatToReal(out0));
    STORE(data, idx1, floatToReal(out1));
  }
}
