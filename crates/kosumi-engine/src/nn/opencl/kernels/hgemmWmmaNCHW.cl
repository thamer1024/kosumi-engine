
// =================================================================================================

// Parameters set by the tuner or by the database. Here they are given a basic default value in case
// this file is used outside of the CLBlast library.
#ifndef PRECISION
  #define PRECISION 32      // Data-types: half, single or double precision, complex or regular
#endif

// =================================================================================================

#ifndef PRECISION_STORAGE
  #define PRECISION_STORAGE 32
#endif

#if PRECISION_STORAGE == 16
  typedef half realstore;
  #if PRECISION == 16
    typedef half2 realstore2;
    typedef half4 realstore4;
    typedef half8 realstore8;
    typedef half16 realstore16;
  #else
    //If we don't have true fp16 compute support, halfn vector types won't exist, so substitute
    //another type with the same datawidth. The vload and vstore functions and such will still work.
    typedef short2 realstore2;
    typedef short4 realstore4;
    typedef short8 realstore8;
    typedef short16 realstore16;
  #endif
#elif PRECISION_STORAGE == 32
  typedef float realstore;
  typedef float2 realstore2;
  typedef float4 realstore4;
  typedef float8 realstore8;
  typedef float16 realstore16;
#endif

// =================================================================================================

#ifndef CUDA
  // Enable support for double-precision
  #if PRECISION == 16
    #pragma OPENCL EXTENSION cl_khr_fp16: enable
  #endif

  // Enable support for double-precision
  #if PRECISION == 64 || PRECISION == 6464
    #pragma OPENCL EXTENSION cl_khr_fp64: enable
  #endif
#endif

// Half-precision
#if PRECISION == 16
  typedef half real;
  typedef half2 real2;
  typedef half4 real4;
  typedef half8 real8;
  typedef half16 real16;
  #define ZERO 0
  #define ONE 1
  #define SMALLEST -1.0e14

// Single-precision
#elif PRECISION == 32
  typedef float real;
  typedef float2 real2;
  typedef float4 real4;
  typedef float8 real8;
  typedef float16 real16;
  #define ZERO 0.0f
  #define ONE 1.0f
  #define SMALLEST -1.0e37f

// Double-precision
#elif PRECISION == 64
  typedef double real;
  typedef double2 real2;
  typedef double4 real4;
  typedef double8 real8;
  typedef double16 real16;
  #define ZERO 0.0
  #define ONE 1.0
  #define SMALLEST -1.0e37

// Complex single-precision
#elif PRECISION == 3232
  typedef float2 real;
  typedef struct cfloat2 {real x; real y;} real2;
  typedef struct cfloat4 {real x; real y; real z; real w;} real4;
  typedef struct cfloat8 {real s0; real s1; real s2; real s3;
                          real s4; real s5; real s6; real s7;} real8;
  typedef struct cfloat16 {real s0; real s1; real s2; real s3;
                           real s4; real s5; real s6; real s7;
                           real s8; real s9; real sA; real sB;
                           real sC; real sD; real sE; real sF;} real16;
  #define ZERO 0.0f
  #define ONE 1.0f
  #define SMALLEST -1.0e37f

// Complex double-precision
#elif PRECISION == 6464
  typedef double2 real;
  typedef struct cdouble2 {real x; real y;} real2;
  typedef struct cdouble4 {real x; real y; real z; real w;} real4;
  typedef struct cdouble8 {real s0; real s1; real s2; real s3;
                           real s4; real s5; real s6; real s7;} real8;
  typedef struct cdouble16 {real s0; real s1; real s2; real s3;
                            real s4; real s5; real s6; real s7;
                            real s8; real s9; real sA; real sB;
                            real sC; real sD; real sE; real sF;} real16;
  #define ZERO 0.0
  #define ONE 1.0
  #define SMALLEST -1.0e37
#endif

// Single-element version of a complex number
#if PRECISION == 3232
  typedef float singlereal;
#elif PRECISION == 6464
  typedef double singlereal;
#else
  typedef real singlereal;
#endif

// Converts a 'real argument' value to a 'real' value as passed to the kernel. Normally there is no
// conversion, but half-precision is not supported as kernel argument so it is converted from float.
#if PRECISION == 16
  typedef float real_arg;
  #define GetRealArg(x) (half)x
#else
  typedef real real_arg;
  #define GetRealArg(x) x
#endif

// Pointers to local memory objects (using a define because CUDA doesn't need them)
#ifndef LOCAL_PTR
  #define LOCAL_PTR __local
#endif

// =================================================================================================

// Don't use the non-IEEE754 compliant OpenCL built-in mad() instruction per default. For specific
// devices, this is enabled (see src/routine.cpp).
#ifndef USE_CL_MAD
  #define USE_CL_MAD 0
#endif

// Sets a variable to zero
#if PRECISION == 3232 || PRECISION == 6464
  #define SetToZero(a) a.x = ZERO; a.y = ZERO
#else
  #define SetToZero(a) a = ZERO
#endif

// Sets a variable to zero (only the imaginary part)
#if PRECISION == 3232 || PRECISION == 6464
  #define ImagToZero(a) a.y = ZERO
#else
  #define ImagToZero(a)
#endif

// Sets a variable to one
#if PRECISION == 3232 || PRECISION == 6464
  #define SetToOne(a) a.x = ONE; a.y = ZERO
#else
  #define SetToOne(a) a = ONE
#endif

// Determines whether a variable is zero
#if PRECISION == 3232 || PRECISION == 6464
  #define IsZero(a) ((a.x == ZERO) && (a.y == ZERO))
#else
  #define IsZero(a) (a == ZERO)
#endif

// The absolute value (component-wise)
#if PRECISION == 3232 || PRECISION == 6464
  #define AbsoluteValue(value) value.x = fabs(value.x); value.y = fabs(value.y)
#else
  #define AbsoluteValue(value) value = fabs(value)
#endif

// Negation (component-wise)
#if PRECISION == 3232 || PRECISION == 6464
  #define Negate(value) value.x = -(value.x); value.y = -(value.y)
#else
  #define Negate(value) value = -(value)
#endif

// Adds two complex variables
#if PRECISION == 3232 || PRECISION == 6464
  #define Add(c,a,b) c.x = a.x + b.x; c.y = a.y + b.y
#else
  #define Add(c,a,b) c = a + b
#endif

// Subtracts two complex variables
#if PRECISION == 3232 || PRECISION == 6464
  #define Subtract(c,a,b) c.x = a.x - b.x; c.y = a.y - b.y
#else
  #define Subtract(c,a,b) c = a - b
#endif

// Multiply two complex variables (used in the defines below)
#if PRECISION == 3232 || PRECISION == 6464
  #define MulReal(a,b) a.x*b.x - a.y*b.y
  #define MulImag(a,b) a.x*b.y + a.y*b.x
#endif

// The scalar multiply function
#if PRECISION == 3232 || PRECISION == 6464
  #define Multiply(c,a,b) c.x = MulReal(a,b); c.y = MulImag(a,b)
#else
  #define Multiply(c,a,b) c = a * b
#endif

// The scalar multiply-add function
#if PRECISION == 3232 || PRECISION == 6464
  #define MultiplyAdd(c,a,b) c.x += MulReal(a,b); c.y += MulImag(a,b)
#else
  #if USE_CL_MAD == 1
    #define MultiplyAdd(c,a,b) c = mad(a, b, c)
  #else
    #define MultiplyAdd(c,a,b) c += a * b
  #endif
#endif

// The scalar multiply-subtract function
#if PRECISION == 3232 || PRECISION == 6464
  #define MultiplySubtract(c,a,b) c.x -= MulReal(a,b); c.y -= MulImag(a,b)
#else
  #define MultiplySubtract(c,a,b) c -= a * b
#endif

// The scalar division function: full division
#if PRECISION == 3232 || PRECISION == 6464
  #define DivideFull(c,a,b) singlereal num_x = (a.x * b.x) + (a.y * b.y); singlereal num_y = (a.y * b.x) - (a.x * b.y); singlereal denom = (b.x * b.x) + (b.y * b.y); c.x = num_x / denom; c.y = num_y / denom
#else
  #define DivideFull(c,a,b) c = a / b
#endif

// The scalar AXPBY function
#if PRECISION == 3232 || PRECISION == 6464
  #define AXPBY(e,a,b,c,d) e.x = MulReal(a,b) + MulReal(c,d); e.y = MulImag(a,b) + MulImag(c,d)
#else
  #define AXPBY(e,a,b,c,d) e = a*b + c*d
#endif

// The complex conjugate operation for complex transforms
#if PRECISION == 3232 || PRECISION == 6464
  #define COMPLEX_CONJUGATE(value) value.x = value.x; value.y = -value.y
#else
  #define COMPLEX_CONJUGATE(value)
#endif

// =================================================================================================

// Force inlining functions or not: some compilers don't support the inline keyword
#ifdef USE_INLINE_KEYWORD
  #define INLINE_FUNC inline
#else
  #define INLINE_FUNC
#endif

// =================================================================================================

// Shuffled workgroup indices to avoid partition camping, see below. For specific devices, this is
// enabled (see src/routine.cc).
#ifndef USE_STAGGERED_INDICES
  #define USE_STAGGERED_INDICES 0
#endif

// Staggered/shuffled group indices to avoid partition camping (AMD GPUs). Formula's are taken from:
// http://docs.nvidia.com/cuda/samples/6_Advanced/transpose/doc/MatrixTranspose.pdf
// More details: https://github.com/CNugteren/CLBlast/issues/53
#if USE_STAGGERED_INDICES == 1 && GEMMK == 0
  INLINE_FUNC int GetGroupIDFlat() {
    return get_group_id(0) + get_num_groups(0) * get_group_id(1);
  }
  INLINE_FUNC int GetGroupID1() {
    return (GetGroupIDFlat()) % get_num_groups(1);
  }
  INLINE_FUNC int GetGroupID0() {
    return ((GetGroupIDFlat() / get_num_groups(1)) + GetGroupID1()) % get_num_groups(0);
  }
#else
  INLINE_FUNC int GetGroupID1() { return get_group_id(1); }
  INLINE_FUNC int GetGroupID0() { return get_group_id(0); }
#endif

// =================================================================================================

// End of the C++11 raw string literal


//External parameters
#ifndef MWG
  //Size in m dimension of the tile that every local workgroup is responsible for
  #define MWG 32
#endif
#ifndef NWG
  //Size in n dimension of the tile that every local workgroup is responsible for
  #define NWG 32
#endif
#ifndef KWG
  //Size in k dimension of the tile that we load into local memory at a time.
  //Each workgroup processes the *entire* k dimension at a time, in chunks of this size.
  #define KWG 32
#endif
#ifndef MWAVE
  //Total amount of M that we process in parallel across an entire workgroup per wave of wmma calls
  //by all the warps in a workgroup
  #define MWAVE 32
#endif
#ifndef NWAVE
  //Total amount of N that we process in parallel across an entire workgroup per wave of wmma calls
  //by all the warps in a workgroup
  #define NWAVE 32
#endif
#ifndef MWARP
  //Total amount of M that we process per wmma call, by a single warp
  #define MWARP 16
#endif
#ifndef NWARP
  //Total amount of N that we process per wmma call, by a single warp
  #define NWARP 16
#endif

//Vector width for loading data
#ifndef VWM
  //Vector width for loading data
  #define VWM 1
#endif

#ifndef VWN
  //Vector width for loading data
  #define VWN 1
#endif

// SA is not used - A is loaded directly from global buffer.
// The input hwSize must be a multiple of MWARP (and at least 16) for WMMA .global load alignment.
// The dispatch covers roundUp(hwSize, MWG) positions; out-of-bounds fragments are skipped.
// This avoids both:
// 1) NVIDIA OpenCL compiler bug: __local ptrs passed to PTX .shared WMMA loads return zeros
// 2) WMMA .global loads requiring stride to be a multiple of 16 (in f16 elements)

#ifndef SB
  //Use local memory?
  #define SB 0
#endif

#define KDIM_WMMA 16
#define WARP_SIZE 32

//Number of waves handled by a workgroup
#define MWI (MWG/MWAVE)
#define NWI (NWG/NWAVE)

#if MWARP == 16 && NWARP == 16
#define WMMA_LOAD_A "wmma.load.a.sync.aligned.col.m16n16k16.global.f16"
#elif MWARP == 8 && NWARP == 32
#define WMMA_LOAD_A "wmma.load.a.sync.aligned.col.m8n32k16.global.f16"
#elif MWARP == 32 && NWARP == 8
#define WMMA_LOAD_A "wmma.load.a.sync.aligned.col.m32n8k16.global.f16"
#endif

#if SB == 1
  #if MWARP == 16 && NWARP == 16
  #define WMMA_LOAD_B "wmma.load.b.sync.aligned.row.m16n16k16.shared.f16"
  #elif MWARP == 8 && NWARP == 32
  #define WMMA_LOAD_B "wmma.load.b.sync.aligned.row.m8n32k16.shared.f16"
  #elif MWARP == 32 && NWARP == 8
  #define WMMA_LOAD_B "wmma.load.b.sync.aligned.row.m32n8k16.shared.f16"
  #endif
#else
  #if MWARP == 16 && NWARP == 16
  #define WMMA_LOAD_B "wmma.load.b.sync.aligned.row.m16n16k16.global.f16"
  #elif MWARP == 8 && NWARP == 32
  #define WMMA_LOAD_B "wmma.load.b.sync.aligned.row.m8n32k16.global.f16"
  #elif MWARP == 32 && NWARP == 8
  #define WMMA_LOAD_B "wmma.load.b.sync.aligned.row.m32n8k16.global.f16"
  #endif
#endif

#if MWARP == 16 && NWARP == 16
#define WMMA_MMA "wmma.mma.sync.aligned.col.row.m16n16k16.f16.f16"
#define WMMA_STORE "wmma.store.d.sync.aligned.col.m16n16k16.shared.f16"
#elif MWARP == 8 && NWARP == 32
#define WMMA_MMA "wmma.mma.sync.aligned.col.row.m8n32k16.f16.f16"
#define WMMA_STORE "wmma.store.d.sync.aligned.col.m8n32k16.shared.f16"
#elif MWARP == 32 && NWARP == 8
#define WMMA_MMA "wmma.mma.sync.aligned.col.row.m32n8k16.f16.f16"
#define WMMA_STORE "wmma.store.d.sync.aligned.col.m32n8k16.shared.f16"
#endif

#define LOAD1M(__buf,__x) ((__buf)[(__x)])
#define STORE1M(__buf,__x,__val) ((__buf)[(__x)] = (__val))

#if VWM == 1
  #define LOADM(__buf,__x) ((__buf)[(__x)])
  #define STOREM(__buf,__x,__val) ((__buf)[(__x)] = (__val))
#elif VWM == 2
  #define LOADM(__buf,__x) vload2((__x),(__buf))
  #define STOREM(__buf,__x,__val) vstore2((__val),(__x),(__buf))
#elif VWM == 4
  #define LOADM(__buf,__x) vload4((__x),(__buf))
  #define STOREM(__buf,__x,__val) vstore4((__val),(__x),(__buf))
#elif VWM == 8
  #define LOADM(__buf,__x) vload8((__x),(__buf))
  #define STOREM(__buf,__x,__val) vstore8((__val),(__x),(__buf))
#elif VWM == 16
  #define LOADM(__buf,__x) vload16((__x),(__buf))
  #define STOREM(__buf,__x,__val) vstore16((__val),(__x),(__buf))
#endif

#if VWN == 1
  #define LOADN(__buf,__x) ((__buf)[(__x)])
  #define STOREN(__buf,__x,__val) ((__buf)[(__x)] = (__val))
#elif VWN == 2
  #define LOADN(__buf,__x) vload2((__x),(__buf))
  #define STOREN(__buf,__x,__val) vstore2((__val),(__x),(__buf))
#elif VWN == 4
  #define LOADN(__buf,__x) vload4((__x),(__buf))
  #define STOREN(__buf,__x,__val) vstore4((__val),(__x),(__buf))
#elif VWN == 8
  #define LOADN(__buf,__x) vload8((__x),(__buf))
  #define STOREN(__buf,__x,__val) vstore8((__val),(__x),(__buf))
#elif VWN == 16
  #define LOADN(__buf,__x) vload16((__x),(__buf))
  #define STOREN(__buf,__x,__val) vstore16((__val),(__x),(__buf))
#endif


#if SB == 1
//Loads a KWG * NWG sized chunk from bgm to blm
//K is the outer dimension
INLINE_FUNC void GlobalToLocalB(
  const __global short* restrict bgm, LOCAL_PTR short* blm,
  const int tid, const int ocSize, const int numThreads
) {
  const int tileSizeInVecs = NWG * KWG / VWN;
  const int srcStrideInVecs = ocSize / VWN;
  #pragma unroll
  for(int i = tid; i < tileSizeInVecs; i += numThreads) {
    int n = i % (NWG / VWN);
    int k = i / (NWG / VWN);
    int srcIdx = n + k*srcStrideInVecs;
    int dstIdx = i;
    STOREN(blm, dstIdx, LOADN(bgm, srcIdx));
  }
}
#endif


//Stores a NWG * MWG sized chunk from clm to cgm, skipping where hw goes out of bounds.
//N is the outer dimension.
//NWG goes across oc, MWG goes across hw.
//Unlike GlobalToLocalB, expects cgm to point to the start of the hw dimension, rather than be pre-offset for the chunk
//to be loaded, and makes up for it by passing the offset, hwStart, here.
INLINE_FUNC void LocalToGlobalCEdge(
  __global short* restrict cgm, const LOCAL_PTR short* clm,
  const int tid, const int hwStart, const int hwSize, const int numThreads
) {
  const int tileSize = MWG * NWG;
  const int dstStride = hwSize;
  #pragma unroll
  for(int i = tid; i < tileSize; i += numThreads) {
    int m = i % MWG;
    int n = i / MWG;
    int hw = m+hwStart;

    if(hw < hwSize) {
      int dstIdx = hw + n*dstStride;
      int srcIdx = i;
      STORE1M(cgm, dstIdx, LOAD1M(clm, srcIdx));
    }
  }
}

//Handles complete tiles, does not check hwSize, vectorized transfer
INLINE_FUNC void LocalToGlobalCComplete(
  __global short* restrict cgm, const LOCAL_PTR short* clm,
  const int tid, const int hwStart, const int hwSize, const int numThreads
) {
  const int tileSizeInVecs = MWG * NWG / VWM;
  #pragma unroll
  for(int i = tid; i < tileSizeInVecs; i += numThreads) {
    int m = i % (MWG / VWM);
    int n = i / (MWG / VWM);

    int dstIdx = m;
    int srcIdx = i;
    STOREM((cgm+hwStart+n*hwSize), dstIdx, LOADM(clm, srcIdx));
  }
}

// Pad-copy kernel: copies [batchSize * cSize, hwSize] -> [batchSize * cSize, hwSizePadded]
// with zero-fill for positions hwSize <= hw < hwSizePadded.
// This is run before hgemmWmmaNCHW to prepare aligned input for WMMA .global loads.
// Uses short* (same size as half) to avoid needing cl_khr_fp16 for arithmetic.
// Each thread handles ELTS_PER_THREAD consecutive hw positions and ROWS_PER_THREAD consecutive rows
// to reduce total thread count and improve efficiency.
#ifndef ELTS_PER_THREAD
  #define ELTS_PER_THREAD 1
#endif
#ifndef ROWS_PER_THREAD
  #define ROWS_PER_THREAD 1
#endif
__kernel void padHalfInputNCHW(
  const __global short* restrict src,
  __global short* restrict dst,
  const int hwSize,
  const int hwSizePadded,
  const int totalRows  // batchSize * cSize
) {
  const int hwOffsetInTile = get_local_id(0);
  const int hwTileStart = get_group_id(0) * (get_local_size(0) * ELTS_PER_THREAD);
  const int rowBase = get_global_id(1) * ROWS_PER_THREAD;
  #pragma unroll
  for(int r = 0; r < ROWS_PER_THREAD; r++) {
    const int row = rowBase + r;
    if(row >= totalRows)
      return;
    const int srcOffset = row * hwSize;
    const int dstOffset = row * hwSizePadded;
    // Grid-stride within tile: adjacent threads access adjacent elements
    #pragma unroll
    for(int d = 0; d < ELTS_PER_THREAD; d++) {
      int hw = hwTileStart + d * get_local_size(0) + hwOffsetInTile;
      if(hw < hwSizePadded) {
        short val = (hw < hwSize) ? src[srcOffset + hw] : (short)0;
        dst[dstOffset + hw] = val;
      }
    }
  }
}


// A has shape [C, hwSize] (per batch element), where hwSize must be a multiple of MWARP
// (and at least 16) for WMMA .global load alignment. The dispatch covers
// roundUp(hwSize, MWG) positions, so the last workgroup may contain WMMA fragments
// that extend past hwSize. Those fragments skip their WMMA load/mma/store operations
// (the condition is warp-uniform so this is safe per the PTX spec).
// B is shape [C, OC], row major.
// Output C is shape [OC, hwSize] (per batch element), same stride as input.
// The output store uses local memory (clm) + LocalToGlobalC{Complete,Edge} to handle
// the hw edge, since .shared WMMA stores work correctly.
INLINE_FUNC void hGemmWmmaCHWBody(
  const int cSize, const int hwSize, const int ocSize,
  const __global half* restrict agm, const __global half* restrict bgm,
  __global half* cgm
  #if SB == 1
  , LOCAL_PTR short* blm, LOCAL_PTR short* clm
  #else
  , LOCAL_PTR short* clm
  #endif
) {
  const int groupId0 = get_group_id(0);
  const int groupId1 = get_group_id(1);
  const int wmmaBlockId0 = get_local_id(0) / WARP_SIZE;
  const int wmmaBlockId1 = get_local_id(1);
  const int tid = get_local_id(0) + get_local_id(1) * get_local_size(0);
  const int numThreads = get_local_size(0) * get_local_size(1);

  #pragma promote_to_registers
  int c0Acc[NWI][MWI];
  #pragma promote_to_registers
  int c1Acc[NWI][MWI];
  #pragma promote_to_registers
  int c2Acc[NWI][MWI];
  #pragma promote_to_registers
  int c3Acc[NWI][MWI];
  #pragma unroll
  for(int bWaveId = 0; bWaveId < NWI; bWaveId++) {
    #pragma unroll
    for(int aWaveId = 0; aWaveId < MWI; aWaveId++) {
      c0Acc[bWaveId][aWaveId] = 0;
      c1Acc[bWaveId][aWaveId] = 0;
      c2Acc[bWaveId][aWaveId] = 0;
      c3Acc[bWaveId][aWaveId] = 0;
    }
  }

  // Process KWG-size chunks of cSize at a time.
  for(int kwg = 0; kwg < cSize; kwg += KWG) {
    #if SB == 1
      GlobalToLocalB((const __global short*)(bgm + (kwg*ocSize + groupId1 * NWG)), blm, tid, ocSize, numThreads);
      barrier(CLK_LOCAL_MEM_FENCE);
    #endif

    // Process KDIM_WMMA-size chunks of the KWG-sized chunk of K.
    for(int kWaveOffset = 0; kWaveOffset<KWG; kWaveOffset += KDIM_WMMA) {

      // Load A from global buffer. Stride = hwSize (must be multiple of MWARP for WMMA alignment).
      // Skip fragments that extend past hwSize to avoid out-of-bounds reads.
      // The check is warp-uniform (aOffset depends only on aWaveId, wmmaBlockId0, groupId0).
      #pragma promote_to_registers
      int a[MWI][8];
      for(int aWaveId = 0; aWaveId<MWI; aWaveId++) {
        const int aOffset = aWaveId * MWAVE + wmmaBlockId0 * MWARP + groupId0 * MWG;
        if(aOffset < hwSize) {
          const int aStride = hwSize;
          const __global half* aSrc = agm + (aOffset + (kWaveOffset+kwg)*aStride);

          asm("{" WMMA_LOAD_A " {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;}" :
            "=r"(a[aWaveId][0]),
            "=r"(a[aWaveId][1]),
            "=r"(a[aWaveId][2]),
            "=r"(a[aWaveId][3]),
            "=r"(a[aWaveId][4]),
            "=r"(a[aWaveId][5]),
            "=r"(a[aWaveId][6]),
            "=r"(a[aWaveId][7])
            :
            "l"(aSrc),
            "r"(aStride)
          );
        }
      }

      // Process NWAVE-sized chunks of NWG at a time
      for(int bWaveId = 0; bWaveId<NWI; bWaveId++) {
        const int bLocalOffset = bWaveId * NWAVE + wmmaBlockId1 * NWARP;
        #if SB == 1
          const int bStride = NWG;
          const LOCAL_PTR half* bSrc = (const LOCAL_PTR half*)(blm + (bLocalOffset + kWaveOffset*bStride));
        #else
          const int bStride = ocSize;
          const __global half* bSrc = bgm + (bLocalOffset + groupId1*NWG + (kWaveOffset+kwg)*bStride);
        #endif

        #pragma promote_to_registers
        int b[8];
        asm("{" WMMA_LOAD_B " {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;}" :
          "=r"(b[0]),
          "=r"(b[1]),
          "=r"(b[2]),
          "=r"(b[3]),
          "=r"(b[4]),
          "=r"(b[5]),
          "=r"(b[6]),
          "=r"(b[7])
          :
          "l"(bSrc),
          "r"(bStride)
        );

        // Matrix multiply-accumulate (skip for out-of-bounds A fragments)
        for(int aWaveId = 0; aWaveId<MWI; aWaveId++) {
          const int aOffset = aWaveId * MWAVE + wmmaBlockId0 * MWARP + groupId0 * MWG;
          if(aOffset < hwSize) {
            int r0,r1,r2,r3;
            asm("{" WMMA_MMA " {%0,%1,%2,%3}, {%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23};}" :
              "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
              :
              "r"(a[aWaveId][0]), "r"(a[aWaveId][1]), "r"(a[aWaveId][2]), "r"(a[aWaveId][3]), "r"(a[aWaveId][4]), "r"(a[aWaveId][5]), "r"(a[aWaveId][6]), "r"(a[aWaveId][7]),
              "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7]),
              "r"(c0Acc[bWaveId][aWaveId]), "r"(c1Acc[bWaveId][aWaveId]), "r"(c2Acc[bWaveId][aWaveId]), "r"(c3Acc[bWaveId][aWaveId])
            );
            c0Acc[bWaveId][aWaveId] = r0;
            c1Acc[bWaveId][aWaveId] = r1;
            c2Acc[bWaveId][aWaveId] = r2;
            c3Acc[bWaveId][aWaveId] = r3;
          }
        }
      } //Close bWaveId loop

    } //Close kWaveOffset

    #if SB == 1
      barrier(CLK_LOCAL_MEM_FENCE);
    #endif
  } //Close kwg loop

  // Store results to local memory then copy to global (with edge handling for hw dimension)
  // Skip wmma.store for out-of-bounds fragments (their accumulators are zero and their
  // local memory positions will be ignored by LocalToGlobalCEdge anyway).
  #pragma unroll
  for(int bWaveId = 0; bWaveId<NWI; bWaveId++) {
    const int bLocalOffset = bWaveId * NWAVE + wmmaBlockId1 * NWARP;
    #pragma unroll
    for(int aWaveId = 0; aWaveId<MWI; aWaveId++) {
      const int aLocalOffset = aWaveId * MWAVE + wmmaBlockId0 * MWARP;
      const int aOffset = aLocalOffset + groupId0 * MWG;
      if(aOffset < hwSize) {
        const int c0 = c0Acc[bWaveId][aWaveId];
        const int c1 = c1Acc[bWaveId][aWaveId];
        const int c2 = c2Acc[bWaveId][aWaveId];
        const int c3 = c3Acc[bWaveId][aWaveId];
        const int mStride = MWG;
        LOCAL_PTR half* dst = (LOCAL_PTR half*)(clm + (mStride * bLocalOffset + aLocalOffset));
        asm("{" WMMA_STORE " [%0], {%1,%2,%3,%4}, %5;}" :
          :
          "l"(dst), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(mStride)
        );
      }
    }
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  // Output uses hwSize stride (not padded) - edge handling needed for last groupId0
  if((groupId0+1) * MWG <= hwSize) {
    LocalToGlobalCComplete((__global short*)(cgm + ((groupId1 * NWG)*hwSize)), clm, tid, groupId0 * MWG, hwSize, numThreads);
  }
  else {
    LocalToGlobalCEdge((__global short*)(cgm + ((groupId1 * NWG)*hwSize)), clm, tid, groupId0 * MWG, hwSize, numThreads);
  }
}

__kernel __attribute__((reqd_work_group_size(MWAVE/MWARP*WARP_SIZE, NWAVE/NWARP, 1)))
void hgemmWmmaNCHW(
  const int cSize, const int hwSize, const int ocSize,
  const __global half* restrict agm,
  const __global half* restrict bgm,
  __global half* restrict cgm
  ) {
  const int batch = get_group_id(2);
  const int a_offset = batch * cSize * hwSize;
  const int c_offset = batch * ocSize * hwSize;
  const __global half* restrict agm_ = &agm[a_offset];
  const __global half* restrict bgm_ = bgm;
  __global half* restrict cgm_ = &cgm[c_offset];

  #if SB == 1
    __local short blm[KWG * NWG] __attribute__ ((aligned (32)));
  #endif
  __local short clm[NWG * MWG] __attribute__ ((aligned (32)));

  #if SB == 1
    hGemmWmmaCHWBody(cSize, hwSize, ocSize, agm_, bgm_, cgm_, blm, clm);
  #else
    hGemmWmmaCHWBody(cSize, hwSize, ocSize, agm_, bgm_, cgm_, clm);
  #endif
}

