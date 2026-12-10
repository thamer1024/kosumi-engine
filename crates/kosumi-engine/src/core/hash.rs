//! 128-bit hashes. KataGo 1.18.1 `cpp/core/hash.h` `Hash128`.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{BitXor, BitXorAssign};

/// A 128-bit hash, compared first by `hash1` then by `hash0` as KataGo does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Hash128 {
    /// The low 64 bits.
    pub hash0: u64,
    /// The high 64 bits.
    pub hash1: u64,
}

impl Hash128 {
    /// The all-zero hash.
    pub const ZERO: Self = Self { hash0: 0, hash1: 0 };

    /// Makes a hash from its two halves.
    pub const fn new(hash0: u64, hash1: u64) -> Self {
        Self { hash0, hash1 }
    }
}

impl Ord for Hash128 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hash1
            .cmp(&other.hash1)
            .then(self.hash0.cmp(&other.hash0))
    }
}

impl PartialOrd for Hash128 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl BitXor for Hash128 {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self {
        Self::new(self.hash0 ^ rhs.hash0, self.hash1 ^ rhs.hash1)
    }
}

impl BitXorAssign for Hash128 {
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = *self ^ rhs;
    }
}

/// 32 uppercase hex digits, `hash1` first. KataGo 1.18.1 `Hash128::toString`.
impl fmt::Display for Hash128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016X}{:016X}", self.hash1, self.hash0)
    }
}

/// The finalizer of MurmurHash3. KataGo 1.18.1 `cpp/core/hash.cpp` `Hash::murmurMix`.
pub const fn murmur_mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

/// One SplitMix64 step. KataGo 1.18.1 `cpp/core/hash.cpp` `Hash::splitMix64`.
pub const fn split_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A basic linear congruential step. KataGo 1.18.1 `cpp/core/hash.cpp` `Hash::basicLCong`.
pub const fn basic_lcong(x: u64) -> u64 {
    2_862_933_555_777_941_757u64
        .wrapping_mul(x)
        .wrapping_add(3_037_000_493)
}

/// The PCG linear congruential step. KataGo 1.18.1 `cpp/core/hash.cpp` `Hash::basicLCong2`.
pub const fn basic_lcong2(x: u64) -> u64 {
    6_364_136_223_846_793_005u64
        .wrapping_mul(x)
        .wrapping_add(1_442_695_040_888_963_407)
}

/// Two 32-bit halves as one 64-bit value. KataGo `Hash::combine`.
#[must_use]
pub const fn combine(hi: u32, lo: u32) -> u64 {
    ((hi as u64) << 32) | lo as u64
}

/// A bit mixer. KataGo `Hash::nasam`.
#[must_use]
pub const fn nasam(mut x: u64) -> u64 {
    x ^= x.rotate_right(25) ^ x.rotate_right(47);
    x = x.wrapping_mul(0x9e6c_63d0_676a_9a99);
    x ^= (x >> 23) ^ (x >> 51);
    x = x.wrapping_mul(0x9e6d_62d0_6f6a_9a9b);
    x ^= (x >> 23) ^ (x >> 51);
    x
}

/// Pelle Evensen's rrmxmx mixer. KataGo 1.18.1 `cpp/core/hash.cpp` `Hash::rrmxmx`.
pub const fn rrmxmx(mut x: u64) -> u64 {
    x ^= x.rotate_right(49) ^ x.rotate_right(24);
    x = x.wrapping_mul(0x9fb2_1c65_1e98_df25);
    x ^= x >> 28;
    x = x.wrapping_mul(0x9fb2_1c65_1e98_df25);
    x ^ (x >> 28)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_and_orders_like_katago() {
        let h = Hash128::new(0xab, 0x1);
        assert_eq!(h.to_string(), "000000000000000100000000000000AB");
        assert!(Hash128::new(5, 0) < Hash128::new(0, 1));
        assert_eq!(h ^ h, Hash128::ZERO);
    }
}
