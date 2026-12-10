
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


#ifndef XY_ELTS_PER_THREAD
  #define XY_ELTS_PER_THREAD 1
#endif
#ifndef NC_ELTS_PER_THREAD
  #define NC_ELTS_PER_THREAD 1
#endif
__kernel void addChannelBiasesNCHW(
  __global realstore* accum,  //NC, HW
  __global float* biases, //NC
  int ncSize,
  int xySize
) {
  const int xyOffsetInTile = get_local_id(0);
  const int xyTileStart = get_group_id(0) * (get_local_size(0) * XY_ELTS_PER_THREAD);
  const int ncBase = get_global_id(1) * NC_ELTS_PER_THREAD;

  #pragma unroll
  for(int r = 0; r < NC_ELTS_PER_THREAD; r++) {
    const int nc = ncBase + r;
    if(nc >= ncSize)
      return;
    real bias = floatToReal(biases[nc]);
    int baseIdx = nc * xySize;
    #pragma unroll
    for(int d = 0; d < XY_ELTS_PER_THREAD; d++) {
      int xy = xyTileStart + d * get_local_size(0) + xyOffsetInTile;
      if(xy < xySize) {
        int idx = baseIdx + xy;
        real result = LOAD(accum,idx) + bias;
        STORE(accum, idx, result);
      }
    }
  }
}
