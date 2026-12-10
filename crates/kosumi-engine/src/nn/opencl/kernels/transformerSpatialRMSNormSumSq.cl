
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


//Defines:
//TILE_SIZE - workgroup size (power of two)

__kernel void transformerSpatialRMSNormSumSq(
  __global realstore* input,   // N, C, xySize (NCHW)
  __global realstore* mask,    // N, xySize
  __global float* output,      // N, numCHWWorkgroups (partial sums)
  int nSize,
  int cSize,
  int xySize,
  int tilesPerGroup
) {
  const int lid = get_local_id(0);
  const int n = get_group_id(1);
  if(n >= nSize) return;

  const int groupIdx = get_group_id(0);
  const int totalElems = cSize * xySize;
  const int chunkStart = groupIdx * TILE_SIZE * tilesPerGroup;

  float acc = 0.0f;
  for(int t = 0; t < tilesPerGroup; t++) {
    int idx = chunkStart + t * TILE_SIZE + lid;
    if(idx < totalElems) {
      int c = idx / xySize;
      int xy = idx % xySize;
      float maskVal = LOAD(mask, n * xySize + xy);
      float val = LOAD(input, (n * cSize + c) * xySize + xy) * maskVal;
      acc += val * val;
    }
  }

  __local float partials[TILE_SIZE];
  partials[lid] = acc;
  for(int span = TILE_SIZE / 2; span > 0; span /= 2) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < span)
      partials[lid] += partials[lid + span];
  }

  if(lid == 0) {
    int numWorkgroups = get_num_groups(0);
    output[n * numWorkgroups + groupIdx] = partials[0];
  }
}
