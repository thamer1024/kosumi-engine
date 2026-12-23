//! KataGo's random number generator, reproduced exactly so that seeded sequences (such as the
//! Zobrist hashes) are the same as in KataGo.
//!
//! KataGo 1.18.1 `cpp/core/rand.h`, `rand.cpp`, `rand_helpers.h`.

use md5::{Digest as _, Md5};
use sha2::Sha256;

/// Number of 64-bit words of [`XorShift1024Mult`]. KataGo `XorShift1024Mult::XORMULT_LEN`.
const XORMULT_LEN: usize = 16;

/// KataGo 1.18.1 `cpp/core/rand_helpers.h` `XorShift1024Mult`.
#[derive(Debug, Clone)]
struct XorShift1024Mult {
    a: [u64; XORMULT_LEN],
    a_idx: usize,
}

impl XorShift1024Mult {
    fn new(init_a: [u64; XORMULT_LEN]) -> Self {
        Self {
            a: init_a,
            a_idx: 0,
        }
    }

    fn next_u32(&mut self) -> u32 {
        let mut a0 = self.a[self.a_idx];
        self.a_idx = (self.a_idx + 1) % XORMULT_LEN;
        let mut a1 = self.a[self.a_idx];
        a1 ^= a1 << 31;
        a1 ^= a1 >> 11;
        a0 ^= a0 >> 30;
        self.a[self.a_idx] = a0 ^ a1;
        let result = self.a[self.a_idx].wrapping_mul(1_181_783_497_276_652_981);
        (result >> 32) as u32
    }
}

/// KataGo 1.18.1 `cpp/core/rand_helpers.h` `PCG32`.
#[derive(Debug, Clone)]
struct Pcg32 {
    s: u64,
}

impl Pcg32 {
    fn next_u32(&mut self) -> u32 {
        self.s = self
            .s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let x = (((self.s >> 18) ^ self.s) >> 27) as u32;
        let rot = (self.s >> 59) as u32;
        x.rotate_right(rot)
    }
}

/// A seeded random number generator: PCG32 plus XorShift1024Mult.
///
/// KataGo 1.18.1 `cpp/core/rand.h` `Rand`.
#[derive(Debug, Clone)]
pub struct Rand {
    xorm: XorShift1024Mult,
    pcg32: Pcg32,
    stored_gaussian: Option<f64>,
}

impl Rand {
    /// Seeds from a string. KataGo 1.18.1 `Rand::init(const string&)`.
    pub fn from_seed(seed: &str) -> Self {
        let md5 = Md5::digest(seed.as_bytes());
        let md5_word0 = u32::from_le_bytes([md5[0], md5[1], md5[2], md5[3]]);
        let s = format!("|{md5_word0}|{seed}");

        let mut counter: u64 = 0;
        let mut words: Vec<u64> = Vec::new();
        let mut next_nonzero = || loop {
            if words.is_empty() {
                let digest = Sha256::digest(format!("{counter}{s}").as_bytes());
                counter += 37;
                // Big-endian words, taken in order: KataGo `CONVERT_DIGEST_UINT64`.
                words = digest
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .rev()
                    .map(|c| u64::from_be_bytes(*c))
                    .collect();
            }
            let value = words.pop().expect("refilled above");
            if value != 0 {
                return value;
            }
        };
        let init_a = std::array::from_fn(|_| next_nonzero());
        let pcg_state = next_nonzero();
        Self {
            xorm: XorShift1024Mult::new(init_a),
            pcg32: Pcg32 { s: pcg_state },
            stored_gaussian: None,
        }
    }

    /// Seeds from a number, through its 16-digit uppercase hex text.
    /// KataGo 1.18.1 `Rand::init(uint64_t)`.
    pub fn from_u64_seed(seed: u64) -> Self {
        Self::from_seed(&format!("{seed:016X}"))
    }

    /// KataGo `Rand::nextUInt()`.
    pub fn next_u32(&mut self) -> u32 {
        self.pcg32.next_u32().wrapping_add(self.xorm.next_u32())
    }

    /// A uniform value in `0..n`. KataGo `Rand::nextUInt(uint32_t n)`.
    pub fn next_u32_below(&mut self, n: u32) -> u32 {
        assert!(n > 0, "next_u32_below needs a positive bound");
        loop {
            let bits = self.next_u32();
            let val = bits % n;
            if (bits - val).checked_add(n - 1).is_some() {
                return val;
            }
        }
    }

    /// KataGo `Rand::nextUInt64()`: the first call gives the low half.
    pub fn next_u64(&mut self) -> u64 {
        let lower = u64::from(self.next_u32());
        let upper = u64::from(self.next_u32()) << 32;
        lower | upper
    }

    /// A uniform value in `0..n`. KataGo `Rand::nextUInt64(uint64_t n)`.
    pub fn next_u64_below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "next_u64_below needs a positive bound");
        loop {
            let bits = self.next_u64();
            let val = bits % n;
            // Reject when bits - val + (n - 1) overflows.
            if (bits - val).checked_add(n - 1).is_some() {
                return val;
            }
        }
    }

    /// A uniform value in `[0, 1)`. KataGo `Rand::nextDouble()`.
    pub fn next_f64(&mut self) -> f64 {
        loop {
            let bits = self.next_u64() & ((1 << 53) - 1);
            #[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
            let x = bits as f64 / (1u64 << 53) as f64;
            if (0.0..1.0).contains(&x) {
                return x;
            }
        }
    }

    /// An index into `cum_rel_probs`, the running sums of relative probabilities, drawn by
    /// them. KataGo `Rand::nextIndexCumulative`.
    ///
    /// # Panics
    ///
    /// `cum_rel_probs` is empty, or its last sum is not positive and finite, where KataGo
    /// throws.
    pub fn next_index_cumulative(&mut self, cum_rel_probs: &[f64]) -> usize {
        let sum = *cum_rel_probs.last().expect("at least one probability");
        assert!(sum.is_finite() && sum > 0.0, "the probabilities have a sum");
        let d = self.next_f64() * sum;
        let idx = cum_rel_probs.partition_point(|&c| c <= d);
        if idx < cum_rel_probs.len() {
            return idx;
        }
        // Only when `d` rounds to `sum`: the last index with a positive probability.
        cum_rel_probs.partition_point(|&c| c < sum)
    }

    /// A gamma-distributed value with shape `a` and scale 1, by Marsaglia and Tsang's
    /// method. KataGo `Rand::nextGamma`.
    ///
    /// # Panics
    ///
    /// `a` is not positive, where KataGo throws.
    pub fn next_gamma(&mut self, a: f64) -> f64 {
        assert!(a > 0.0, "Rand::nextGamma: invalid value for a: {a}");
        if a <= 1.0 {
            let r = self.next_gamma(a + 1.0);
            let inva = 1.0 / a;
            let scale = if inva == 0.0 {
                1.0
            } else {
                self.next_f64().powf(inva)
            };
            return r * scale;
        }
        let d = a - 1.0 / 3.0;
        let c = (1.0 / 3.0) / d.sqrt();
        loop {
            let x = self.next_gaussian();
            let vtmp = 1.0 + c * x;
            if vtmp <= 0.0 {
                continue;
            }
            let v = vtmp * vtmp * vtmp;
            let u = self.next_f64();
            let xx = x * x;
            if u < 1.0 - 0.0331 * xx * xx {
                return d * v;
            }
            if u == 0.0 || u.ln() < 0.5 * xx + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// True with probability `prob`. KataGo `Rand::nextBool`.
    pub fn next_bool(&mut self, prob: f64) -> bool {
        self.next_f64() < prob
    }

    /// A standard normal value, by the polar method, keeping the second value of each pair
    /// for the next call. KataGo `Rand::nextGaussian`.
    pub fn next_gaussian(&mut self) -> f64 {
        if let Some(g) = self.stored_gaussian.take() {
            return g;
        }
        loop {
            let v1 = self.next_f64() * 2.0 - 1.0;
            let v2 = self.next_f64() * 2.0 - 1.0;
            let s = v1 * v1 + v2 * v2;
            if s < 1.0 && s != 0.0 {
                let multiplier = (-2.0 * s.ln() / s).sqrt();
                self.stored_gaussian = Some(v2 * multiplier);
                return v1 * multiplier;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// KataGo 1.18.1 `cpp/core/rand.cpp` `PCG32::test`.
    #[test]
    fn pcg32_matches_katago() {
        let mut pcg = Pcg32 { s: 123 };
        let expected = [
            0xb376_6cbd,
            0x65fd_d305,
            0x2a3b_9b9c,
            0x09a2_dee9,
            0x1a86_aabc,
            0x36a9_8234,
            0x82e6_e2b4,
            0x10c0_77e5,
            0x2975_5fc7,
            0xf7fa_7b5c,
            0x1cb7_ae7d,
            0xcce0_e3d9,
            0x065e_c08b,
            0x505d_1cdb,
            0x8b77_8f3c,
            0xdb72_f217,
        ];
        for e in expected {
            assert_eq!(pcg.next_u32(), e);
        }
    }

    /// KataGo 1.19.0 `cpp/core/rand.cpp` `Rand::runTests`, "nextIndexCumulative tests".
    #[test]
    fn next_index_cumulative_matches_katago() {
        let mut rand = Rand::from_seed("nextIndexCumulative tests");
        let cum_probs = [1.0, 5.0, 7.5, 8.0, 10.0];
        let mut frequencies = [0; 5];
        for _ in 0..10000 {
            frequencies[rand.next_index_cumulative(&cum_probs)] += 1;
        }
        assert_eq!(frequencies, [1014, 3923, 2469, 525, 2069]);
        // An index without probability is never drawn.
        assert_eq!(rand.next_index_cumulative(&[0.0, 1.0, 1.0]), 1);
        // Nor with the smallest sum, half of whose draws round to the sum itself.
        let tiny = f64::from_bits(1);
        for _ in 0..20 {
            assert_eq!(rand.next_index_cumulative(&[0.0, tiny, tiny]), 1);
        }
    }

    /// The start of the expected output of KataGo 1.18.1 `cpp/core/rand.cpp` `Rand::runTests`.
    #[test]
    fn string_seed_matches_katago() {
        let mut rand = Rand::from_seed("abc");
        let first: Vec<u32> = (0..16).map(|_| rand.next_u32()).collect();
        assert_eq!(
            first,
            [
                476_808_125,
                4_218_845_147,
                1_770_424_533,
                2_748_129_731,
                3_501_022_071,
                2_408_095_342,
                579_150_456,
                3_608_809_805,
                694_088_449,
                2_852_964_936,
                192_049_595,
                1_340_578_043,
                649_387_339,
                2_025_290_779,
                589_057_531,
                402_360_262,
            ]
        );
        let below: Vec<u32> = (0..8).map(|_| rand.next_u32_below(27)).collect();
        assert_eq!(below, [5, 3, 15, 8, 18, 15, 12, 0]);
        for _ in 8..16 {
            rand.next_u32_below(27);
        }
        for _ in 0..16 {
            rand.next_u32();
        }
        for _ in 0..16 {
            rand.next_u32_below(17);
        }
        let wide: Vec<u64> = (0..4).map(|_| rand.next_u64()).collect();
        assert_eq!(
            wide,
            [
                10_638_269_307_294_496_533,
                18_411_047_602_699_644_662,
                866_485_615_523_685_959,
                11_468_038_378_131_977_312
            ]
        );
        for _ in 4..16 {
            rand.next_u64();
        }
        assert_eq!(rand.next_u64_below(0xFF_FFFF_FFFF), 0x1F_6569_C181);
    }

    /// KataGo 1.18.1 `cpp/core/rand.cpp` `XorShift1024Mult::test`.
    #[test]
    fn xorshift_matches_katago() {
        let mut x = XorShift1024Mult::new([
            15_148_282_349_006_049_087,
            3_601_266_951_833_665_894,
            16_929_445_066_801_446_424,
            13_475_938_501_103_070_154,
            15_713_138_009_143_754_412,
            4_148_159_782_736_716_337,
            16_035_594_834_001_032_141,
            5_555_591_070_439_871_209,
            4_101_130_512_537_511_022,
            12_821_547_636_792_886_909,
            9_050_874_162_294_428_797,
            6_187_760_405_891_629_771,
            10_053_646_276_519_763_308,
            2_219_782_655_280_501_359,
            3_719_698_449_347_562_208,
            5_421_263_376_768_154_227,
        ]);
        let expected = [
            0x7497_46d1,
            0x9242_ca14,
            0x98db_98a1,
            0x1348_e491,
            0xde60_e668,
            0x77e3_7a69,
            0xeb51_a9d3,
            0xd44b_4727,
            0x3418_95b0,
            0xc7b1_b3f4,
            0xe7ef_0529,
            0x8e72_ea7e,
            0x5855_da19,
            0xfffc_d2b2,
            0xa684_e430,
            0xb76a_7e0d,
            0x5af3_820e,
            0x320b_0699,
            0xdbb8_5ee0,
            0xc1dc_d25c,
            0x4b39_5e3e,
            0x4007_756f,
            0x76a0_c667,
            0xaa60_41f6,
            0x756f_94bb,
            0x3952_7d1b,
            0x6e12_32ef,
            0xb302_7668,
            0x776e_a832,
            0x35a0_ed1b,
            0x1f2f_0268,
            0xadd5_9669,
        ];
        for e in expected {
            assert_eq!(x.next_u32(), e);
        }
    }

    /// KataGo `Rand::runTests` draws these after the other kinds from the seed "abc".
    #[test]
    fn gamma_has_its_shape_as_mean() {
        let mut rand = Rand::from_seed("gamma test");
        for a in [0.05, 0.5, 1.0, 3.0, 20.0] {
            let n = 20000;
            let mean = (0..n).map(|_| rand.next_gamma(a)).sum::<f64>() / f64::from(n);
            assert!((mean - a).abs() < 0.05 * a.max(1.0), "{a}: {mean}");
        }
    }

    #[test]
    fn gaussian_matches_katago() {
        let mut rand = Rand::from_seed("abc");
        for _ in 0..16 {
            rand.next_u32();
        }
        for _ in 0..16 {
            rand.next_u32_below(27);
        }
        for _ in 0..16 {
            rand.next_u32();
        }
        for _ in 0..16 {
            rand.next_u32_below(17);
        }
        for _ in 0..16 {
            rand.next_u64();
        }
        for _ in 0..16 {
            rand.next_u64_below(0xFF_FFFF_FFFF);
        }
        for _ in 0..48 {
            rand.next_f64();
        }
        let expected = [
            -0.967_472,
            -0.863_108,
            -1.427_61,
            1.432_27,
            0.091_819_9,
            -0.418_531,
            1.153_32,
            0.723_536,
            0.483_234,
            -0.662_346,
            0.360_351,
            -0.374_887,
            -1.081_84,
            0.789_806,
            -0.013_795_3,
            1.434_38,
        ];
        for e in expected {
            let g = rand.next_gaussian();
            assert!((g - e).abs() < 1e-5, "{g} {e}");
        }
    }
}
