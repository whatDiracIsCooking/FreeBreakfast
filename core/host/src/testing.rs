//! What the crates' tests share: the seeded streams and the fills drawn
//! from them, the comparers of a result against its reference, and the
//! gates' fast switch. A test build alone: `cfg(test)` for this crate's
//! own tests, and the crate's `test-support` feature, which a dependent's
//! dev-dependency turns on, for theirs.
//!
//! **A stream's sequence is pinned.** The committed references were taken
//! over the copies these replace, so each generator here is the bit-for-bit
//! sequence of the copies it stands for, and a unit test holds each one's
//! first values against a copy's: [`Seeded::splitmix64`], the common one,
//! [`Seeded::lcg64`] and [`Seeded::xorshift64`]. A draw is the top 53 bits
//! as a double in `[-1, 1)`. A copy that drew in `±½` is `0.5 *` the
//! draw, the same double, since halving is exact.

#![forbid(unsafe_code)]

use contracts::debug_requires;

use crate::eq;

/// A seeded stream of 64-bit words, the generator one of three.
#[derive(Clone, Debug)]
pub struct Seeded {
    state: u64,
    generator: Generator,
}

/// The three generators the crates' tests drew from.
#[derive(Clone, Copy, Debug)]
enum Generator {
    SplitMix64,
    Lcg64,
    XorShift64,
}

/// The golden-ratio increment, splitmix64's step and xorshift64's seed
/// mixer.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

impl Seeded {
    /// splitmix64 from `seed`, the state the seed itself.
    #[must_use]
    pub const fn splitmix64(seed: u64) -> Self {
        Self {
            state: seed,
            generator: Generator::SplitMix64,
        }
    }

    /// The 64-bit linear congruential generator over Knuth's MMIX
    /// constants, from `seed`, the state the seed itself.
    #[must_use]
    pub const fn lcg64(seed: u64) -> Self {
        Self {
            state: seed,
            generator: Generator::Lcg64,
        }
    }

    /// Marsaglia's xorshift64 (13, 7, 17), its state `seed` times the
    /// golden-ratio constant with the low bit set, so never zero.
    #[must_use]
    pub const fn xorshift64(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(GOLDEN) | 1,
            generator: Generator::XorShift64,
        }
    }

    /// The next word.
    pub fn next_u64(&mut self) -> u64 {
        match self.generator {
            Generator::SplitMix64 => {
                self.state = self.state.wrapping_add(GOLDEN);
                let mut z = self.state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            Generator::Lcg64 => {
                self.state = self
                    .state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                self.state
            }
            Generator::XorShift64 => {
                self.state ^= self.state << 13;
                self.state ^= self.state >> 7;
                self.state ^= self.state << 17;
                self.state
            }
        }
    }

    /// The next draw, uniform in `[-1, 1)`: the word's top 53 bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }

    /// `len` draws.
    pub fn uniform(&mut self, len: usize) -> Vec<f64> {
        (0..len).map(|_| self.next_f64()).collect()
    }

    /// A symmetric `n × n`: `n²` draws `x`, then `½ (x + xᵀ)`.
    pub fn symmetric(&mut self, n: usize) -> Vec<f64> {
        let x = self.uniform(n * n);
        (0..n * n)
            .map(|k| 0.5 * (x[k] + x[(k % n) * n + k / n]))
            .collect()
    }

    /// An antisymmetric `n × n`: `n²` draws `x`, then `½ (x - xᵀ)`, `x`
    /// read column-major.
    pub fn antisymmetric(&mut self, n: usize) -> Vec<f64> {
        let x = self.uniform(n * n);
        (0..n * n)
            .map(|k| 0.5 * (x[k] - x[(k % n) * n + k / n]))
            .collect()
    }

    /// An orthogonal `n × n`, column-major: `n²` draws as its columns,
    /// each made orthogonal to those before it by modified Gram–Schmidt
    /// twice, then normalized.
    pub fn orthogonal(&mut self, n: usize) -> Vec<f64> {
        let mut q = self.uniform(n * n);
        for j in 0..n {
            for _ in 0..2 {
                for p in 0..j {
                    let dot: f64 = (0..n).map(|i| q[i + n * p] * q[i + n * j]).sum();
                    for i in 0..n {
                        q[i + n * j] -= dot * q[i + n * p];
                    }
                }
            }
            let norm = (0..n)
                .map(|i| q[i + n * j] * q[i + n * j])
                .sum::<f64>()
                .sqrt();
            for i in 0..n {
                q[i + n * j] /= norm;
            }
        }
        q
    }
}

/// The largest `|a_i - b_i|`, 0 for empty slices; a NaN on either side
/// counts as infinity, so it fails any bar.
#[must_use]
#[debug_requires(eq!(a.len(), b.len()), "a and b are one length")]
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |worst, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() {
            f64::INFINITY
        } else {
            worst.max(d)
        }
    })
}

/// [`max_abs_diff`] of `got` and `want` over `want`'s largest magnitude.
#[must_use]
#[debug_requires(eq!(got.len(), want.len()), "got and want are one length")]
pub fn relative_diff(got: &[f64], want: &[f64]) -> f64 {
    max_abs_diff(got, want) / want.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// That every element of `got` is within `bar` of `want`'s.
///
/// # Panics
///
/// At the first element past the bar, or a NaN, naming `what`, the
/// element's index and both values.
#[debug_requires(eq!(got.len(), want.len()), "got and want are one length")]
pub fn assert_within(what: &str, got: &[f64], want: &[f64], bar: f64) {
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= bar,
            "{what}: element {at} is {g:e}, against {w:e}, past the bar {bar:.1e}"
        );
    }
}

/// Each element's bit pattern, for a comparison bit for bit.
#[must_use]
pub fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads
/// it (`docs/testing.md`, "Slow cases").
#[must_use]
pub fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit Frobenius norm, as the copies the fills are pinned against
    /// scale theirs.
    fn unit(x: Vec<f64>) -> Vec<f64> {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        x.into_iter().map(|v| v / norm).collect()
    }

    /// `integrals/gpu/tests/device/three_center_gradient.rs`' `uniform`
    /// at its `SEED`.
    #[test]
    fn splitmix64_is_the_three_center_gradients_uniform() {
        let want = [
            0.897_394_518_166_752_2,
            -0.561_314_451_623_517_6,
            0.417_548_200_621_447_93,
            -0.981_778_155_864_048_8,
        ];
        assert_eq!(bits(&Seeded::splitmix64(0x2099).uniform(4)), bits(&want));
    }

    /// `mcscf/gpu/tests/device/cubic_exyz_rotated_device.rs`' `seeded`,
    /// in `±½`, at its `SEED`: half the draw.
    #[test]
    fn half_a_splitmix64_draw_is_the_exyz_rotated_seeded() {
        let want = [
            0.061_084_096_131_884_26,
            0.318_325_588_929_465_7,
            0.086_961_558_595_262_33,
            0.152_283_887_792_473_48,
        ];
        let got: Vec<f64> = Seeded::splitmix64(0x4945)
            .uniform(4)
            .into_iter()
            .map(|x| 0.5 * x)
            .collect();
        assert_eq!(bits(&got), bits(&want));
    }

    /// `mcscf/gpu/src/nevpt2/pc_second/tests.rs`' `symmetric` and
    /// `orthogonal` at seed 7, `n = 3`.
    #[test]
    fn symmetric_and_orthogonal_are_pc_seconds() {
        let symmetric = [
            -0.177_439_476_070_339_08,
            -0.322_345_293_160_290_5,
            0.296_923_906_866_038_15,
            -0.322_345_293_160_290_5,
            -0.076_596_768_264_026_16,
            -0.340_231_195_083_506_35,
            0.296_923_906_866_038_15,
            -0.340_231_195_083_506_35,
            -0.589_061_156_608_648_1,
        ];
        let orthogonal = [
            -0.172_851_405_047_783_07,
            -0.758_134_078_907_071_9,
            0.628_772_701_516_798_4,
            0.257_095_465_035_556_97,
            -0.650_978_950_496_199_7,
            -0.714_232_684_682_672,
            -0.950_801_931_861_288_3,
            -0.038_198_487_019_674_696,
            -0.307_435_459_825_716_63,
        ];
        assert_eq!(
            bits(&unit(Seeded::splitmix64(7).symmetric(3))),
            bits(&symmetric)
        );
        assert_eq!(
            bits(&Seeded::splitmix64(7).orthogonal(3)),
            bits(&orthogonal)
        );
    }

    /// `mcscf/gpu/tests/device/cubic_exyz_rotated_device.rs`' κ, its
    /// `seeded` in `±½` made antisymmetric and normalized, at `m = 3`.
    #[test]
    fn antisymmetric_is_the_exyz_rotated_kappa() {
        let (a, b, c) = (
            0.270_051_086_745_665_14,
            0.363_389_000_795_559_7,
            0.543_158_213_275_183_8,
        );
        let want = [0.0, a, -b, -a, 0.0, -c, b, c, 0.0];
        assert_eq!(
            bits(&unit(Seeded::splitmix64(0x4945).antisymmetric(3))),
            bits(&want)
        );
    }

    /// `stamps/src/atomic_scf/svd.rs`' `random` at seed 4, in `[-1, 1)`,
    /// and `mcscf/gpu/tests/device/nac_device.rs`' `arbitrary` at seed
    /// 11, in `±½`.
    #[test]
    fn lcg64_is_the_svds_random_and_half_of_it_the_nac_arbitrary() {
        let random = [
            -0.083_578_562_288_057_38,
            0.465_066_981_289_006_7,
            0.554_935_215_956_043_7,
            -0.344_390_098_105_722_85,
        ];
        let arbitrary = [
            0.373_214_330_816_907,
            0.086_494_268_752_996_37,
            -0.421_279_892_654_598_4,
            -0.300_664_741_362_145_27,
        ];
        assert_eq!(bits(&Seeded::lcg64(4).uniform(4)), bits(&random));
        let half: Vec<f64> = Seeded::lcg64(11)
            .uniform(4)
            .into_iter()
            .map(|x| 0.5 * x)
            .collect();
        assert_eq!(bits(&half), bits(&arbitrary));
    }

    /// `integrals/gpu/tests/common/centres.rs`' `seeded`, in `±½`, at
    /// seed 5.
    #[test]
    fn half_an_xorshift64_draw_is_the_centres_seeded() {
        let want = [
            0.243_883_504_226_661_5,
            -0.389_262_821_622_826,
            0.470_483_909_383_788_37,
            -0.127_689_738_285_148_85,
        ];
        let got: Vec<f64> = Seeded::xorshift64(5)
            .uniform(4)
            .into_iter()
            .map(|x| 0.5 * x)
            .collect();
        assert_eq!(bits(&got), bits(&want));
    }

    /// The largest difference passes over nothing: a NaN is infinity.
    #[test]
    fn a_nan_is_an_infinite_difference() {
        assert_eq!(max_abs_diff(&[1.0, 2.0], &[1.5, 1.0]), 1.0);
        assert_eq!(max_abs_diff(&[], &[]), 0.0);
        assert_eq!(max_abs_diff(&[f64::NAN, 0.0], &[0.0, 0.0]), f64::INFINITY);
        assert_eq!(max_abs_diff(&[0.0, 0.0], &[0.0, f64::NAN]), f64::INFINITY);
        assert_eq!(relative_diff(&[1.0, 4.5], &[1.0, 4.0]), 0.125);
        assert_within("a pair", &[1.0, 2.0], &[1.0, 2.0 + 1e-12], 1e-11);
    }
}
