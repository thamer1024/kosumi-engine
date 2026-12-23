//! The vector instructions that the CPU kernels use, one type for each instruction set.
//!
//! KataGo 1.19.0 `cpp/neuralnet/eigenkernels.h` is written over Eigen's packets, whose
//! instruction set is fixed when KataGo is built. Here the engine picks one when it runs
//! ([`Isa::detect`]), since one build goes to every machine (DIFFERENCES.md).

/// A vector of `f32`s. KataGo's `EigenKernels::Packet` and Eigen's operations on it.
///
/// # Safety
///
/// Every function may only be called on a processor with the type's instruction set, and the
/// pointers given to `load` and `store` must be valid for `LANES` values.
pub(super) trait Simd: Copy {
    type V: Copy;
    /// What the values left over after whole vectors are computed with, one at a time.
    type Tail: Simd<V = f32>;
    const LANES: usize;
    /// The most rows the matrix kernel takes at once. KataGo `GEMM_MR`: 8 with 32 vector
    /// registers, 6 with 16, else 2.
    const MR: usize;

    unsafe fn splat(x: f32) -> Self::V;
    unsafe fn load(p: *const f32) -> Self::V;
    unsafe fn store(p: *mut f32, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    /// The smaller, or `a` if either is NaN, as Eigen's `pmin` follows `std::min`.
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    /// The larger, or `a` if either is NaN.
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c`, rounded once where the instruction set has it.
    unsafe fn mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// The bits of each value shifted left by 23, which moves an integer into the exponent.
    unsafe fn shift_into_exponent(a: Self::V) -> Self::V;
    unsafe fn sum(a: Self::V) -> f32;
    unsafe fn largest(a: Self::V) -> f32;
    /// Asks for a cache line that will be read soon; any address is allowed.
    unsafe fn prefetch(p: *const u8);
}

/// Defines a one-value [`Simd`] with the given `mul_add`.
macro_rules! scalar {
    ($(#[$doc:meta])* $name:ident, |$a:ident, $b:ident, $c:ident| $mul_add:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy)]
        pub(super) struct $name;

        impl Simd for $name {
            type V = f32;
            type Tail = Self;
            const LANES: usize = 1;
            const MR: usize = 2;

            #[inline(always)]
            unsafe fn splat(x: f32) -> f32 {
                x
            }
            #[inline(always)]
            unsafe fn load(p: *const f32) -> f32 {
                unsafe { *p }
            }
            #[inline(always)]
            unsafe fn store(p: *mut f32, v: f32) {
                unsafe { *p = v }
            }
            #[inline(always)]
            unsafe fn add(a: f32, b: f32) -> f32 {
                a + b
            }
            #[inline(always)]
            unsafe fn sub(a: f32, b: f32) -> f32 {
                a - b
            }
            #[inline(always)]
            unsafe fn mul(a: f32, b: f32) -> f32 {
                a * b
            }
            #[inline(always)]
            unsafe fn div(a: f32, b: f32) -> f32 {
                a / b
            }
            #[inline(always)]
            unsafe fn min(a: f32, b: f32) -> f32 {
                if b < a { b } else { a }
            }
            #[inline(always)]
            unsafe fn max(a: f32, b: f32) -> f32 {
                if a < b { b } else { a }
            }
            #[inline(always)]
            unsafe fn mul_add($a: f32, $b: f32, $c: f32) -> f32 {
                $mul_add
            }
            #[inline(always)]
            unsafe fn shift_into_exponent(a: f32) -> f32 {
                f32::from_bits(a.to_bits() << 23)
            }
            #[inline(always)]
            unsafe fn sum(a: f32) -> f32 {
                a
            }
            #[inline(always)]
            unsafe fn largest(a: f32) -> f32 {
                a
            }
            #[inline(always)]
            unsafe fn prefetch(_: *const u8) {}
        }
    };
}

#[cfg(not(target_arch = "aarch64"))]
scalar!(
    /// One value at a time, without a fused multiply-add, which would be a library call.
    Plain,
    |a, b, c| a * b + c
);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
scalar!(
    /// One value at a time, with a fused multiply-add.
    Fused,
    |a, b, c| a.mul_add(b, c)
);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{Fused, Plain, Simd};

    /// SSE2, which every 64-bit x86 processor has.
    #[derive(Debug, Clone, Copy)]
    pub(in super::super) struct Baseline;

    impl Simd for Baseline {
        type V = __m128;
        type Tail = Plain;
        const LANES: usize = 4;
        const MR: usize = 6;

        #[inline(always)]
        unsafe fn splat(x: f32) -> __m128 {
            unsafe { _mm_set1_ps(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m128 {
            unsafe { _mm_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m128) {
            unsafe { _mm_storeu_ps(p, v) }
        }
        #[inline(always)]
        unsafe fn add(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_add_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_sub_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_mul_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_div_ps(a, b) }
        }
        // The instructions give their second operand if either is NaN.
        #[inline(always)]
        unsafe fn min(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_min_ps(b, a) }
        }
        #[inline(always)]
        unsafe fn max(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_max_ps(b, a) }
        }
        #[inline(always)]
        unsafe fn mul_add(a: __m128, b: __m128, c: __m128) -> __m128 {
            unsafe { _mm_add_ps(_mm_mul_ps(a, b), c) }
        }
        #[inline(always)]
        unsafe fn shift_into_exponent(a: __m128) -> __m128 {
            unsafe { _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_castps_si128(a))) }
        }
        #[inline(always)]
        unsafe fn sum(a: __m128) -> f32 {
            unsafe {
                let pairs = _mm_add_ps(a, _mm_movehl_ps(a, a));
                _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)))
            }
        }
        #[inline(always)]
        unsafe fn largest(a: __m128) -> f32 {
            unsafe {
                let pairs = _mm_max_ps(a, _mm_movehl_ps(a, a));
                _mm_cvtss_f32(_mm_max_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)))
            }
        }
        #[inline(always)]
        unsafe fn prefetch(p: *const u8) {
            unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
        }
    }

    /// AVX2 with FMA, as KataGo's AVX2 builds use.
    #[derive(Debug, Clone, Copy)]
    pub(in super::super) struct Avx2;

    impl Simd for Avx2 {
        type V = __m256;
        type Tail = Fused;
        const LANES: usize = 8;
        const MR: usize = 6;

        #[inline(always)]
        unsafe fn splat(x: f32) -> __m256 {
            unsafe { _mm256_set1_ps(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m256 {
            unsafe { _mm256_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m256) {
            unsafe { _mm256_storeu_ps(p, v) }
        }
        #[inline(always)]
        unsafe fn add(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_add_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_sub_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_mul_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_div_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_min_ps(b, a) }
        }
        #[inline(always)]
        unsafe fn max(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_max_ps(b, a) }
        }
        #[inline(always)]
        unsafe fn mul_add(a: __m256, b: __m256, c: __m256) -> __m256 {
            unsafe { _mm256_fmadd_ps(a, b, c) }
        }
        #[inline(always)]
        unsafe fn shift_into_exponent(a: __m256) -> __m256 {
            unsafe { _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_castps_si256(a))) }
        }
        #[inline(always)]
        unsafe fn sum(a: __m256) -> f32 {
            unsafe {
                Baseline::sum(_mm_add_ps(
                    _mm256_castps256_ps128(a),
                    _mm256_extractf128_ps::<1>(a),
                ))
            }
        }
        #[inline(always)]
        unsafe fn largest(a: __m256) -> f32 {
            unsafe {
                Baseline::largest(_mm_max_ps(
                    _mm256_castps256_ps128(a),
                    _mm256_extractf128_ps::<1>(a),
                ))
            }
        }
        #[inline(always)]
        unsafe fn prefetch(p: *const u8) {
            unsafe { Baseline::prefetch(p) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::{Fused, Simd};

    /// NEON, which every 64-bit ARM processor has.
    #[derive(Debug, Clone, Copy)]
    pub(in super::super) struct Baseline;

    impl Simd for Baseline {
        type V = float32x4_t;
        type Tail = Fused;
        const LANES: usize = 4;
        const MR: usize = 8;

        #[inline(always)]
        unsafe fn splat(x: f32) -> float32x4_t {
            unsafe { vdupq_n_f32(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> float32x4_t {
            unsafe { vld1q_f32(p) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: float32x4_t) {
            unsafe { vst1q_f32(p, v) }
        }
        #[inline(always)]
        unsafe fn add(a: float32x4_t, b: float32x4_t) -> float32x4_t {
            unsafe { vaddq_f32(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: float32x4_t, b: float32x4_t) -> float32x4_t {
            unsafe { vsubq_f32(a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: float32x4_t, b: float32x4_t) -> float32x4_t {
            unsafe { vmulq_f32(a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: float32x4_t, b: float32x4_t) -> float32x4_t {
            unsafe { vdivq_f32(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: float32x4_t, b: float32x4_t) -> float32x4_t {
            unsafe { vbslq_f32(vcltq_f32(b, a), b, a) }
        }
        #[inline(always)]
        unsafe fn max(a: float32x4_t, b: float32x4_t) -> float32x4_t {
            unsafe { vbslq_f32(vcltq_f32(a, b), b, a) }
        }
        #[inline(always)]
        unsafe fn mul_add(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
            unsafe { vfmaq_f32(c, a, b) }
        }
        #[inline(always)]
        unsafe fn shift_into_exponent(a: float32x4_t) -> float32x4_t {
            unsafe { vreinterpretq_f32_u32(vshlq_n_u32::<23>(vreinterpretq_u32_f32(a))) }
        }
        #[inline(always)]
        unsafe fn sum(a: float32x4_t) -> f32 {
            unsafe { vaddvq_f32(a) }
        }
        #[inline(always)]
        unsafe fn largest(a: float32x4_t) -> f32 {
            unsafe { vmaxvq_f32(a) }
        }
        #[inline(always)]
        unsafe fn prefetch(p: *const u8) {
            // SAFETY: a prefetch of any address has no effect but on the cache.
            unsafe {
                std::arch::asm!(
                    "prfm pldl1keep, [{p}]",
                    p = in(reg) p,
                    options(nostack, preserves_flags, readonly)
                );
            }
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(super) use Plain as Baseline;
#[cfg(target_arch = "aarch64")]
pub(super) use arm::Baseline;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::{Avx2, Baseline};

/// The instruction set the kernels use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Isa {
    /// What every processor of the target has: SSE2, NEON, or one value at a time.
    Baseline,
    /// AVX2 with FMA. Only made where the processor has both.
    #[cfg(target_arch = "x86_64")]
    Avx2(HasAvx2),
}

/// Proof that the processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HasAvx2(());

impl Isa {
    /// The best one this processor has. The standard library remembers the answer.
    pub(super) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Self::Avx2(HasAvx2(()));
        }
        Self::Baseline
    }

    /// Every one this processor has.
    #[cfg(test)]
    pub(super) fn all() -> Vec<Self> {
        let mut all = vec![Self::Baseline, Self::detect()];
        all.dedup();
        all
    }

    /// The output channels the matrix kernel computes at once. KataGo `GEMM_NR`.
    pub(super) fn nr(self) -> usize {
        match self {
            Self::Baseline => 2 * Baseline::LANES,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(_) => 2 * Avx2::LANES,
        }
    }

    /// The most rows the matrix kernel computes at once. KataGo `GEMM_MR`.
    pub(super) fn mr(self) -> usize {
        match self {
            Self::Baseline => Baseline::MR,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(_) => Avx2::MR,
        }
    }
}
