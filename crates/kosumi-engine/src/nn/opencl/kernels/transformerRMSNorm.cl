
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


__kernel void transformerRMSNorm(
  __global realstore* input,   // N, C, H, W (NCHW)
  __global realstore* output,  // N, C, H, W (NCHW)
  __global float* weight,      // C (gamma)
  __global float* beta,        // C (per-channel bias added after scaling)
  __global realstore* mask,    // N, H, W
  int nSize,
  int cSize,
  int xySize,
  float epsilon
) {
  // Thread decomposition: adjacent threads get adjacent xy for coalesced NCHW access
  const int lid = get_local_id(0);
  const int lid_xy = lid % WG_XY_SIZE;
  const int lid_c = lid / WG_XY_SIZE;
  const int xy = get_group_id(0) * WG_XY_SIZE + lid_xy;
  const int n = get_group_id(1);
  if(n >= nSize) return;

  float maskVal = (xy < xySize) ? LOAD(mask, n * xySize + xy) : 0.0f;

  // Phase 1: Each thread accumulates sum of squares for its channels
  float acc = 0.0f;
  for(int base = lid_c * C_PER_THREAD; base < cSize; base += WG_C_SIZE * C_PER_THREAD) {
    #pragma unroll
    for(int dc = 0; dc < C_PER_THREAD; dc++) {
      int c = base + dc;
      if(c < cSize && xy < xySize) {
        float val = LOAD(input, (n * cSize + c) * xySize + xy) * maskVal;
        acc += val * val;
      }
    }
  }

  // Phase 2: Reduce across C dimension in local memory
  // partials[lid_xy][lid_c] - each xy position reduces independently
  __local float partials[WG_XY_SIZE * WG_C_SIZE];
  partials[lid_xy * WG_C_SIZE + lid_c] = acc;
  for(int span = WG_C_SIZE / 2; span > 0; span /= 2) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid_c < span)
      partials[lid_xy * WG_C_SIZE + lid_c] += partials[lid_xy * WG_C_SIZE + lid_c + span];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float rms = rsqrt(partials[lid_xy * WG_C_SIZE] / (float)cSize + epsilon);

  // Phase 3: Apply normalization
  for(int base = lid_c * C_PER_THREAD; base < cSize; base += WG_C_SIZE * C_PER_THREAD) {
    #pragma unroll
    for(int dc = 0; dc < C_PER_THREAD; dc++) {
      int c = base + dc;
      if(c < cSize && xy < xySize) {
        float val = LOAD(input, (n * cSize + c) * xySize + xy);
        float result = (val * rms * weight[c] + beta[c]) * maskVal;
        STORE(output, (n * cSize + c) * xySize + xy, floatToReal(result));
      }
    }
  }
}
