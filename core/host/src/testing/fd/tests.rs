use super::*;

use crate::testing::{Seeded, bits};

/// The ratio window the copies hold.
const WINDOW: (f64, f64) = (4.0, 0.8);

/// A seeded ladder of `components` elements over `coordinates`:
/// `D(s) = a + b s² + c s⁴ + σ u`, a, b, c and u seeded draws, at the
/// steps h, 2h and 4h, and each component's σ.
fn seeded(seed: u64, components: usize, coordinates: usize, h: f64) -> ([Vec<f64>; 3], Vec<f64>) {
    let n = components * coordinates;
    let mut rng = Seeded::splitmix64(seed);
    let [a, b, c] = [0; 3].map(|_| rng.uniform(n));
    let sigma: Vec<f64> = rng
        .uniform(components)
        .iter()
        .map(|x| 1e-13 * (2.0 + x))
        .collect();
    let d = [1.0, 2.0, 4.0].map(|k| {
        let s: f64 = k * h;
        let noise = rng.uniform(n);
        (0..n)
            .map(|e| a[e] + b[e] * s * s + c[e] * s.powi(4) + sigma[e % components] * noise[e])
            .collect()
    });
    (d, sigma)
}

/// `mrpt/gpu/tests/common/nevpt2_cubic/zc.rs`' `Ladder::richardson` and
/// `Ladder::ratios`, its `RATIO` and `RESOLVED`, as they stand there but
/// for the errors' messages.
mod zc {
    pub(super) struct Ladder {
        pub h: f64,
        pub len: usize,
        pub d: [Vec<f64>; 3],
        pub rounding: Vec<f64>,
    }

    #[derive(Debug)]
    pub(super) struct Ratios {
        pub resolved: usize,
        pub worst: f64,
        pub visibility: f64,
    }

    const RATIO: (f64, f64) = (4.0, 0.8);
    const RESOLVED: f64 = 10.0;

    impl Ladder {
        fn spread_rounding(&self, c: usize) -> f64 {
            1.5 * self.rounding[c % self.len] / self.h
        }

        pub(super) fn richardson(&self) -> (Vec<f64>, Vec<f64>) {
            let [d1, d2, d4] = &self.d;
            (0..d1.len())
                .map(|c| {
                    let r1 = (4.0 * d1[c] - d2[c]) / 3.0;
                    let r2 = (4.0 * d2[c] - d4[c]) / 3.0;
                    (r1, (r1 - r2).abs() + self.spread_rounding(c))
                })
                .unzip()
        }

        pub(super) fn ratios(&self, range: std::ops::Range<usize>) -> Result<Ratios, String> {
            let [d1, d2, d4] = &self.d;
            let mut out = Ratios {
                resolved: 0,
                worst: RATIO.0,
                visibility: 0.0,
            };
            for c in (0..d1.len()).filter(|c| range.contains(&(c % self.len))) {
                let (s1, s2) = (d1[c] - d2[c], d2[c] - d4[c]);
                let noise = self.spread_rounding(c);
                if noise > 0.0 {
                    out.visibility = out.visibility.max(s1.abs() / noise);
                }
                if s1.abs() <= RESOLVED * noise || noise == 0.0 {
                    continue;
                }
                out.resolved += 1;
                let ratio = s2 / s1;
                if (ratio - RATIO.0).abs() > (out.worst - RATIO.0).abs() {
                    out.worst = ratio;
                }
                if (ratio - RATIO.0).abs() > RATIO.1 {
                    return Err(format!("component {c}: {ratio}"));
                }
            }
            match out.resolved {
                0 => Err("none".to_owned()),
                _ => Ok(out),
            }
        }
    }
}

/// `mrpt/gpu/tests/common/nevpt2_cubic/skeleton.rs`' `Ladder::richardson`
/// and the rounding its `Ladder::ratios` reads against, a third
/// difference at one σ.
fn skeleton(d: &[Vec<f64>; 3], h: f64, sigma: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let [d1, d2, d4] = d;
    let rounding = 1.375 * sigma / h.powi(3);
    let (r, bar) = (0..d1.len())
        .map(|e| {
            let r1 = (4.0 * d1[e] - d2[e]) / 3.0;
            let r2 = (4.0 * d2[e] - d4[e]) / 3.0;
            (r1, (r1 - r2).abs() + rounding)
        })
        .unzip();
    (r, bar, 1.125 * sigma / h.powi(3))
}

/// R(h), its bar and the ratio check are the zc ladder's, bit for bit, on
/// a seeded first-difference ladder of 7 components along 3 coordinates,
/// over every component and over a range of them.
#[test]
fn the_ladder_is_the_zc_ladders_bit_for_bit() {
    let h = 1e-2;
    let (d, sigma) = seeded(0x6867, 7, 3, h);
    let copy = zc::Ladder {
        h,
        len: 7,
        d: d.clone(),
        rounding: sigma.clone(),
    };
    let ladder = Ladder {
        d: [&d[0], &d[1], &d[2]],
        h,
        derivative: 1,
        sigma: &sigma,
    };
    let ((r, bar), (want_r, want_bar)) = (ladder.richardson(), copy.richardson());
    assert_eq!(bits(&r), bits(&want_r), "R(h)");
    assert_eq!(bits(&bar), bits(&want_bar), "its bar");
    for range in [0..7, 2..5] {
        let got = ladder.ratios(range.clone(), WINDOW).unwrap();
        let want = copy.ratios(range).unwrap();
        assert!(want.resolved > 0);
        assert_eq!(got.resolved, want.resolved);
        assert_eq!(got.worst.to_bits(), want.worst.to_bits());
        assert_eq!(got.visibility.to_bits(), want.visibility.to_bits());
    }
}

/// R(h) and its bar are the skeleton ladder's, bit for bit, on a seeded
/// third-difference ladder at one σ, and the ratio check resolves exactly
/// the elements past ten times that ladder's rounding.
#[test]
fn the_ladder_is_the_skeleton_ladders_bit_for_bit() {
    let h = 1e-2;
    let (d, _) = seeded(0x6868, 1, 12, h);
    let sigma = 3e-16;
    let ladder = Ladder {
        d: [&d[0], &d[1], &d[2]],
        h,
        derivative: 3,
        sigma: &[sigma],
    };
    let (want_r, want_bar, noise) = skeleton(&d, h, sigma);
    let (r, bar) = ladder.richardson();
    assert_eq!(bits(&r), bits(&want_r), "R(h)");
    assert_eq!(bits(&bar), bits(&want_bar), "its bar");
    let resolved = (0..12)
        .filter(|&e| (d[0][e] - d[1][e]).abs() > RESOLVED * noise)
        .count();
    assert!(resolved > 0);
    assert_eq!(ladder.ratios(0..1, WINDOW).unwrap().resolved, resolved);
}

/// A ladder whose spreads shrink at first order, ratio 2, fails the check
/// and names its element; one whose spreads are rounding fails it too.
#[test]
fn an_off_order_or_unresolved_ladder_fails_the_ratio_check() {
    let h = 0.25;
    let d = [1.0, 2.0, 4.0].map(|k| vec![1.0 + k * h]);
    let first = Ladder {
        d: [&d[0], &d[1], &d[2]],
        h,
        derivative: 1,
        sigma: &[1e-14],
    };
    let e = first.ratios(0..1, WINDOW).unwrap_err();
    assert!(e.contains("element 0") && e.contains("ratio is 2"), "{e}");
    let quiet = Ladder {
        sigma: &[1.0],
        ..first
    };
    assert!(
        quiet
            .ratios(0..1, WINDOW)
            .unwrap_err()
            .contains("no element")
    );
}

/// `extrapolated` is `(4 fine − coarse) / 3`, so exact on `a + b s²`.
#[test]
fn extrapolation_cancels_the_square_term() {
    let (a, b, s) = (0.75, -3.0, 0.5);
    assert_eq!(extrapolated(a + b * s * s, a + b * 4.0 * s * s), a);
}
