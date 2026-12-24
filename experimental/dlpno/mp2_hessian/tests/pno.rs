//! The PNO stage's tangents (#6097) against differences of
//! `fb_dlpno_mp2::pno`'s functions.
//!
//! The draws are `../mp2_gradient/tests/pno_eigen.rs`'s: K in ±0.1, PAO
//! energies in (0.05, 5), n from 5 to 20; a pair density either planted,
//! `Q diag(n) Qᵀ` with a gap of [`GAP`] at the cut, or the pair's own at its
//! widest gap, at least [`GAP`] of the largest occupation. Every input moves
//! at once, each along its own unit direction. At `φ = diag(ε) + h φ^v =
//! W e Wᵀ` the forward functions run in the basis W, their inputs carried
//! there and their results back.
//!
//! The bar, by the issue: [`BAR`], 1e-6 of the tangent's largest element.
//! The kept space expands in `h ‖D^v‖ / gap`, 1e-2 at [`STEP`] for a planted
//! density, so the five-point difference truncates at 1e-8; a pair's own D
//! has a smaller gap and moves the less for it. Rounding is 1e-16 over the
//! relative gap and the step, 1e-10. `notes/pno.md` has the step scan.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, pair_at_count, pair_density};
use fb_dlpno_mp2_gradient::pno::Input;
use fb_dlpno_mp2_hessian::pno::{
    PnoInputTangent, PnosTangent, amplitudes_tangent, correction_tangent, pnos_tangent,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const GAP: f64 = 1e-2;
const CASES: usize = 100;

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    let a = random(rng, n * n, scale);
    (0..n * n)
        .map(|x| a[(x % n).max(x / n) + (x % n).min(x / n) * n])
        .collect()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// The largest element of `tangent − reference` over `tangent`'s largest.
fn error(tangent: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(tangent.len(), reference.len(), "the layouts agree");
    let apart = tangent
        .iter()
        .zip(reference)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    apart / max_abs(tangent)
}

/// The five-point central difference at `step` of a family of arrays.
fn central(step: f64, value: impl Fn(f64) -> Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let at = [-2.0, -1.0, 1.0, 2.0].map(|k| value(k * step));
    (0..at[0].len())
        .map(|q| {
            (0..at[0][q].len())
                .map(|x| {
                    let [a, b, c, d] = [0, 1, 2, 3].map(|p: usize| at[p][q][x]);
                    (8.0 * (c - b) - (d - a)) / (12.0 * step)
                })
                .collect()
        })
        .collect()
}

/// `Wᵀ A W`, or `W A Wᵀ` with `back`; W is `rows × cols`.
fn carried(a: &[f64], w: &[f64], (rows, cols): (usize, usize), back: bool) -> Vec<f64> {
    let inner = if back { cols } else { rows };
    let half = matmul(w, (rows, cols), !back, a, (inner, inner), false);
    let outer = if back { rows } else { cols };
    matmul(&half, (outer, inner), false, w, (rows, cols), back)
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|x| 0.5 * (a[x] + a[x / n + (x % n) * n]))
        .collect()
}

/// `Q diag(values) Qᵀ`.
fn with_spectrum(rng: &mut XorShiftRng, values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let q = eigh(&symmetric(rng, n, 1.0), n).expect("eigh converges").1;
    let scaled: Vec<f64> = (0..n * n).map(|x| q[x] * values[x / n]).collect();
    symmetrized(&matmul(&scaled, (n, n), false, &q, (n, n), true), n)
}

/// One pair and the direction it moves along.
struct Draw {
    diagonal: bool,
    k: Vec<f64>,
    paos: Vec<f64>,
    f: [f64; 2],
    v: PnoInputTangent,
}

/// A [`Draw`] at step h, in the basis W of its PAO Fock block.
struct Moved {
    k: Vec<f64>,
    paos: Vec<f64>,
    f: [f64; 2],
    w: Vec<f64>,
}

impl Draw {
    fn new(rng: &mut XorShiftRng, diagonal: bool) -> Draw {
        let n = rng.random_range(5..=20);
        let block = |rng: &mut XorShiftRng, scale| {
            if diagonal {
                symmetric(rng, n, scale)
            } else {
                random(rng, n * n, scale)
            }
        };
        let k = block(rng, 0.1);
        let k_v = unit(block(rng, 1.0));
        let f_ii = rng.random_range(-2.0..-0.3);
        let f_v = unit(random(rng, 2, 1.0));
        let other = rng.random_range(-2.0..-0.3);
        Draw {
            diagonal,
            k,
            paos: (0..n).map(|_| rng.random_range(0.05..5.0)).collect(),
            f: [f_ii, if diagonal { f_ii } else { other }],
            v: PnoInputTangent {
                exchange: k_v,
                fock: unit(symmetric(rng, n, 1.0)),
                f_ii: f_v[0],
                f_jj: f_v[usize::from(!diagonal)],
            },
        }
    }

    fn n(&self) -> usize {
        self.paos.len()
    }

    fn input(&self) -> Input<'_> {
        Input {
            pair: [3, if self.diagonal { 3 } else { 7 }],
            exchange: &self.k,
            energies: &self.paos,
            f_ii: self.f[0],
            f_jj: self.f[1],
        }
    }

    fn at(&self, h: f64) -> Moved {
        let n = self.n();
        let mut phi: Vec<f64> = self.v.fock.iter().map(|x| h * x).collect();
        (0..n).for_each(|a| phi[a + a * n] += self.paos[a]);
        let (paos, w) = eigh(&phi, n).expect("eigh converges");
        Moved {
            k: carried(&moved(&self.k, h, &self.v.exchange), &w, (n, n), false),
            paos,
            f: [self.f[0] + h * self.v.f_ii, self.f[1] + h * self.v.f_jj],
            w,
        }
    }
}

/// `d dᵀ`, `d f dᵀ` and `d (dᵀ k d) dᵀ`: what a rotation of the PNOs leaves
/// alone.
fn frame_free(pnos: &Pnos, k: &[f64]) -> Vec<Vec<f64>> {
    let (n, m) = (pnos.n, pnos.len());
    let d = &pnos.transform;
    let mut unit = vec![0.0; m * m];
    let mut f = vec![0.0; m * m];
    for a in 0..m {
        unit[a + a * m] = 1.0;
        f[a + a * m] = pnos.energies[a];
    }
    [unit, f, pnos.exchange(k)]
        .iter()
        .map(|x| carried(x, d, (n, m), true))
        .collect()
}

/// [`frame_free`]'s derivatives by the product rule over `pnos_v`.
fn frame_free_tangent(pnos: &Pnos, k: &[f64], pnos_v: &PnosTangent) -> Vec<Vec<f64>> {
    let (n, m) = (pnos.n, pnos.len());
    let (d, d_v) = (&pnos.transform, &pnos_v.transform);
    let mut unit = vec![0.0; m * m];
    let mut f = vec![0.0; m * m];
    for a in 0..m {
        unit[a + a * m] = 1.0;
        f[a + a * m] = pnos.energies[a];
    }
    let still = vec![0.0; m * m];
    [
        (unit, &still),
        (f, &pnos_v.fock),
        (pnos.exchange(k), &pnos_v.exchange),
    ]
    .iter()
    .map(|(x, x_v)| {
        let mut out = carried(x_v, d, (n, m), true);
        let left = matmul(d_v, (n, m), false, x, (m, m), false);
        let left = matmul(&left, (n, m), false, d, (n, m), true);
        let right = matmul(d, (n, m), false, x, (m, m), false);
        let right = matmul(&right, (n, m), false, d_v, (n, m), true);
        for ((out, a), b) in out.iter_mut().zip(&left).zip(&right) {
            *out += a + b;
        }
        out
    })
    .collect()
}

/// The largest element of `dᵀ d^v` over `d^v`'s.
fn kept_rotation(pnos: &Pnos, pnos_v: &PnosTangent) -> f64 {
    let (n, m) = (pnos.n, pnos.len());
    let inside = matmul(
        &pnos.transform,
        (n, m),
        true,
        &pnos_v.transform,
        (n, m),
        false,
    );
    max_abs(&inside) / max_abs(&pnos_v.transform)
}

fn show(worst: &[f64]) -> String {
    let each: Vec<String> = worst.iter().map(|x| format!("{x:.1e}")).collect();
    each.join(", ")
}

fn keep_worst(worst: &mut [f64], errors: &[f64], bar: f64, case: usize) {
    for (worst, error) in worst.iter_mut().zip(errors) {
        *worst = worst.max(*error);
    }
    assert!(
        errors.iter().all(|&e| e <= bar),
        "case {case}: {}, bar {bar:e}",
        show(errors)
    );
}

/// `t^v` and `D^v`, whose only denominators are Δ ≥ 0.7.
#[test]
fn the_amplitudes_and_the_density() {
    let mut rng = XorShiftRng::seed_from_u64(6097);
    let mut worst = [0.0_f64; 2];
    for case in 0..CASES {
        let x = Draw::new(&mut rng, case % 4 == 0);
        let n = x.n();
        let tangent = amplitudes_tangent(&x.input(), &x.v);
        let along = central(STEP, |h| {
            let y = x.at(h);
            let t = amplitudes(&y.k, &y.paos, y.f[0], y.f[1]);
            let d = pair_density(&t, n, x.diagonal);
            [t, d]
                .iter()
                .map(|a| carried(a, &y.w, (n, n), true))
                .collect()
        });
        let errors = [
            error(&tangent.amplitudes_v, &along[0]),
            error(&tangent.density_v, &along[1]),
        ];
        keep_worst(&mut worst, &errors, BAR, case);
    }
    println!("worst t, D: {}", show(&worst));
}

/// The PNOs of a planted density moving along its own direction, two kept
/// and two dropped occupations equal, and every PAO energy equal, in some.
#[test]
fn the_pnos_at_a_planted_cut() {
    let mut rng = XorShiftRng::seed_from_u64(60970);
    let mut worst = [0.0_f64; 3];
    let mut worst_rotation = 0.0_f64;
    for case in 0..CASES {
        let mut x = Draw::new(&mut rng, case % 4 == 0);
        let n = x.n();
        if case % 5 == 0 {
            x.paos = vec![0.7; n];
        }
        let m = rng.random_range(1..n);
        let cut = rng.random_range(0.05..0.8);
        let mut values: Vec<f64> = (0..n)
            .map(|x| match x {
                0 => 1.0,
                _ if x + 1 == m => cut + GAP,
                _ if x < m => rng.random_range(cut + GAP..1.0),
                _ if x == m => cut,
                _ => rng.random_range(0.0..cut),
            })
            .collect();
        if case % 3 == 0 {
            if m > 2 {
                values[m - 2] = values[m - 1];
            }
            if m + 1 < n {
                values[m + 1] = values[m];
            }
        }
        let density = with_spectrum(&mut rng, &values);
        let density_v = unit(symmetric(&mut rng, n, 1.0));
        let pnos = Pnos::at_count(&density, &x.paos, m).expect("the PNOs");
        let pnos_v = pnos_tangent(&x.input(), &x.v, &pnos, &density, &density_v).expect("a gap");
        let gap = pnos_v.cut.as_ref().expect("a cut").gap();
        assert!((gap - values[m - 1] + values[m]).abs() <= 1e-13);

        let along = central(STEP, |h| {
            let y = x.at(h);
            let d = symmetrized(
                &carried(&moved(&density, h, &density_v), &y.w, (n, n), false),
                n,
            );
            let pnos = Pnos::at_count(&d, &y.paos, m).expect("the PNOs");
            frame_free(&pnos, &y.k)
                .iter()
                .map(|a| carried(a, &y.w, (n, n), true))
                .collect()
        });
        let errors: Vec<f64> = frame_free_tangent(&pnos, &x.k, &pnos_v)
            .iter()
            .zip(&along)
            .map(|(a, b)| error(a, b))
            .collect();
        keep_worst(&mut worst, &errors, BAR, case);
        // XᵀU's rounding: n eps, carried by a turn of d^v's own size.
        let rotation = kept_rotation(&pnos, &pnos_v);
        worst_rotation = worst_rotation.max(rotation);
        assert!(rotation <= 1e-13, "case {case}: dᵀ d^v {rotation:e}");
    }
    println!(
        "worst d dᵀ, d f dᵀ, d K dᵀ: {}; dᵀ d^v {worst_rotation:.1e}",
        show(&worst)
    );
}

/// The whole chain of a pair, its density following its inputs, `ΔE_PNO`
/// among the outputs; no PNO kept, and every one, in one case of ten each.
#[test]
fn a_whole_pair() {
    let mut rng = XorShiftRng::seed_from_u64(60971);
    let mut worst = [0.0_f64; 4];
    let mut taken = 0;
    while taken < CASES {
        let x = Draw::new(&mut rng, taken % 4 == 0);
        let n = x.n();
        let tangent = amplitudes_tangent(&x.input(), &x.v);
        let all = Pnos::at_count(&tangent.density, &x.paos, n)
            .expect("the PNOs")
            .occupations;
        let gap = |m: usize| (all[m - 1] - all[m]) / all[0];
        let widest = (1..n)
            .max_by(|&a, &b| gap(a).total_cmp(&gap(b)))
            .expect("n > 1");
        if gap(widest) < GAP {
            continue;
        }
        let count = match taken % 10 {
            8 => n,
            9 => 0,
            _ => widest,
        };
        let pnos = Pnos::at_count(&tangent.density, &x.paos, count).expect("the PNOs");
        let pnos_v = pnos_tangent(
            &x.input(),
            &x.v,
            &pnos,
            &tangent.density,
            &tangent.density_v,
        )
        .expect("a gap");
        assert_eq!(pnos_v.cut.is_some(), count == widest);
        let energy_v = correction_tangent(&x.input(), &x.v, &pnos, &pnos_v);

        let along = central(STEP, |h| {
            let y = x.at(h);
            let pair =
                pair_at_count(&y.k, &y.paos, y.f[0], y.f[1], x.diagonal, count).expect("the pair");
            let mut out: Vec<Vec<f64>> = frame_free(&pair.pnos, &y.k)
                .iter()
                .map(|a| carried(a, &y.w, (n, n), true))
                .collect();
            out.push(vec![pair.correction]);
            out
        });
        let mut errors = [0.0; 4];
        if count > 0 {
            let tangents = frame_free_tangent(&pnos, &x.k, &pnos_v);
            // With every PNO kept d dᵀ = 1 does not move.
            for q in usize::from(count == n)..3 {
                errors[q] = error(&tangents[q], &along[q]);
            }
        }
        if count == n {
            // ΔE_PNO is identically zero: its rounding, and over the step.
            assert!(pnos_v.transform.iter().all(|&d| d == 0.0));
            assert!(energy_v.abs() <= 1e-14, "ΔE_PNO^v {energy_v:e}");
        } else {
            errors[3] = error(&[energy_v], &along[3]);
        }
        keep_worst(&mut worst, &errors, BAR, taken);
        taken += 1;
    }
    println!("worst d dᵀ, d f dᵀ, d K dᵀ, ΔE_PNO: {}", show(&worst));
}

/// Two equal occupations, one kept and one dropped: an error naming the
/// pair. The same two both kept are none.
#[test]
fn a_degenerate_cut_is_an_error() {
    let mut rng = XorShiftRng::seed_from_u64(60972);
    let density = with_spectrum(&mut rng, &[1.0, 0.5, 0.5, 0.1, 0.01]);
    let mut x = Draw::new(&mut rng, false);
    while x.n() != 5 {
        x = Draw::new(&mut rng, false);
    }
    let at = |count: usize| {
        let pnos = Pnos::at_count(&density, &x.paos, count).expect("the PNOs");
        pnos_tangent(&x.input(), &x.v, &pnos, &density, &x.v.fock)
    };
    let error = at(2).expect_err("the cut splits a degenerate pair");
    assert!(error.to_string().contains("pair (3, 7)"), "{error}");
    assert!(at(3).is_ok());
}
