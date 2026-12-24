//! `projector`'s two functions (#6100), on seeded random inputs, those of
//! `../mp2_gradient/tests/pao.rs`: `S = A Aᵀ + 1`, C uniform and so not
//! orthonormal, `F_ao` symmetric. Every argument moves at once, each along
//! its own seeded unit direction.
//!
//! The bars, by the issue. [`BAR`], 1e-6 of the tangent's largest element
//! against a central difference at [`STEP`], h² = 1e-8 times the third
//! derivative; [`PAIRING_BAR`], 1e-11, and [`SYMMETRY_BAR`], 1e-10: products
//! and one normalization, so rounding alone, with what `p₀ᵀ S p₀` loses to
//! cancellation.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, ReferenceAdjoint, projector_adjoint};
use fb_dlpno_mp2_hessian::projector::{
    ReferenceTangent, projector_adjoint_tangent, projector_tangent,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const PAIRING_BAR: f64 = 1e-11;
const SYMMETRY_BAR: f64 = 1e-10;
const CASES: u64 = 40;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// `C_occ`, S and `F_ao`: a point, or a direction.
type Reference = [Vec<f64>; 3];
/// The adjoint of `P̃`, `S̃` and `F̃`, or its direction.
type Bar = [Vec<f64>; 3];

/// A seeded projector.
struct Case {
    n: usize,
    at: Reference,
}

impl Case {
    fn new(rng: &mut XorShiftRng) -> Case {
        let n = rng.random_range(3..20);
        let o = rng.random_range(1..n);
        let a = uniform(rng, n * n);
        let mut s = symmetrized(&matmul(&a, (n, n), false, &a, (n, n), true), n);
        (0..n).for_each(|k| s[k * (n + 1)] += 1.0);
        let c = uniform(rng, n * o);
        let f = symmetrized(&uniform(rng, n * n), n);
        Case { n, at: [c, s, f] }
    }

    fn direction(&self, rng: &mut XorShiftRng) -> Reference {
        let n = self.n;
        [
            uniform(rng, self.at[0].len()),
            symmetrized(&uniform(rng, n * n), n),
            symmetrized(&uniform(rng, n * n), n),
        ]
        .map(unit)
    }

    /// Not symmetric where the outputs are: the forward symmetrizes.
    fn bar(&self, rng: &mut XorShiftRng) -> Bar {
        [0, 1, 2].map(|_| uniform(rng, self.n * self.n))
    }

    fn zeros(&self) -> Bar {
        [0, 1, 2].map(|_| vec![0.0; self.n * self.n])
    }

    fn moved(&self, h: f64, v: &Reference) -> Case {
        Case {
            n: self.n,
            at: [0, 1, 2].map(|k| moved(&self.at[k], h, &v[k])),
        }
    }

    fn paos(&self) -> Paos {
        let [c, s, f] = &self.at;
        Paos::from_fock(s, c, f, vec![0; self.n]).expect("a PAO has a norm")
    }

    /// `projector_adjoint`'s three outputs.
    fn adjoint(&self, bar: &Bar) -> Reference {
        let [c, s, f] = &self.at;
        let mut out = ReferenceAdjoint::zeros(self.n, c.len() / self.n);
        projector_adjoint(&self.paos(), s, c, f, &paos_adjoint(bar), &mut out);
        [out.c_occ, out.s, out.f_ao]
    }

    /// `P̃^v`, `S̃^v` and `F̃^v`.
    fn tangent(&self, v: &Reference) -> Bar {
        let [c, s, f] = &self.at;
        let t = projector_tangent(&self.paos(), s, c, f, &borrowed(v));
        [t.coefficients, t.overlap, t.fock]
    }

    /// `projector_adjoint_tangent`'s three outputs, checked to accumulate.
    fn adjoint_tangent(&self, v: &Reference, bar: &Bar, bar_v: &Bar) -> Reference {
        let [c, s, f] = &self.at;
        let paos = self.paos();
        let paos_v = projector_tangent(&paos, s, c, f, &borrowed(v));
        let (bar, bar_v) = (paos_adjoint(bar), paos_adjoint(bar_v));
        let mut out = ReferenceAdjoint::zeros(self.n, c.len() / self.n);
        let add = |out: &mut ReferenceAdjoint| {
            projector_adjoint_tangent(&paos, s, c, f, &borrowed(v), &paos_v, &bar, &bar_v, out);
        };
        add(&mut out);
        let once = [out.c_occ.clone(), out.s.clone(), out.f_ao.clone()];
        add(&mut out);
        for (twice, once) in [out.c_occ, out.s, out.f_ao].iter().zip(&once) {
            let apart = max_abs(&moved(twice, -2.0, once));
            assert!(apart <= 1e-13 * max_abs(once), "it accumulates: {apart:e}");
        }
        once
    }
}

fn borrowed(v: &Reference) -> ReferenceTangent<'_> {
    ReferenceTangent {
        c_occ: &v[0],
        s: &v[1],
        f_ao: &v[2],
    }
}

fn paos_adjoint(bar: &Bar) -> PaosAdjoint {
    let [coefficients, overlap, fock] = bar.clone();
    PaosAdjoint {
        coefficients,
        overlap,
        fock,
    }
}

/// Each output's largest error against the central difference of `value`,
/// relative to the tangent's largest element.
fn errors(tangent: &[Vec<f64>; 3], value: impl Fn(f64) -> [Vec<f64>; 3]) -> [f64; 3] {
    let (up, down) = (value(STEP), value(-STEP));
    [0, 1, 2].map(|k| {
        let apart = (0..tangent[k].len()).fold(0.0_f64, |m, x| {
            m.max((tangent[k][x] - (up[k][x] - down[k][x]) / (2.0 * STEP)).abs())
        });
        apart / max_abs(&tangent[k])
    })
}

fn check(what: &str, bar: f64, worst: &mut [f64], errors: &[f64], case: u64) {
    for (worst, &error) in worst.iter_mut().zip(errors) {
        assert!(error <= bar, "case {case}, {what}: {errors:?}");
        *worst = worst.max(error);
    }
}

fn show(errors: &[f64]) -> String {
    let each: Vec<String> = errors.iter().map(|x| format!("{x:.1e}")).collect();
    each.join(", ")
}

#[test]
fn the_tangents_are_the_differences() {
    let mut rng = XorShiftRng::seed_from_u64(6100);
    let (mut forward, mut backward) = ([0.0_f64; 3], [0.0_f64; 3]);
    for case in 0..CASES {
        let x = Case::new(&mut rng);
        let v = x.direction(&mut rng);
        let tangent = x.tangent(&v);
        let found = errors(&tangent, |h| {
            let paos = x.moved(h, &v).paos();
            [paos.coefficients, paos.overlap, paos.fock]
        });
        check("P̃, S̃, F̃", BAR, &mut forward, &found, case);

        let (bar, bar_v) = (x.bar(&mut rng), x.bar(&mut rng).map(unit));
        let tangent = x.adjoint_tangent(&v, &bar, &bar_v);
        let found = errors(&tangent, |h| {
            let at = [0, 1, 2].map(|k| moved(&bar[k], h, &bar_v[k]));
            x.moved(h, &v).adjoint(&at)
        });
        check("C̄_occ, S̄, F̄_ao", BAR, &mut backward, &found, case);
    }
    println!(
        "P̃, S̃, F̃: {}; C̄_occ, S̄, F̄_ao: {}",
        show(&forward),
        show(&backward)
    );
}

/// `⟨X̄, projector_tangent(v)⟩ = ⟨projector_adjoint(X̄), v⟩`, relative to the
/// largest of the six terms.
#[test]
fn the_tangent_pairs_with_the_adjoint() {
    let mut rng = XorShiftRng::seed_from_u64(61000);
    let mut worst = [0.0_f64];
    for case in 0..CASES {
        let x = Case::new(&mut rng);
        let (v, bar) = (x.direction(&mut rng), x.bar(&mut rng));
        let (tangent, adjoint) = (x.tangent(&v), x.adjoint(&bar));
        let error = disagreement(
            [0, 1, 2].map(|k| dot(&bar[k], &tangent[k])),
            [0, 1, 2].map(|k| dot(&adjoint[k], &v[k])),
        );
        check("pairing", PAIRING_BAR, &mut worst, &[error], case);
    }
    println!("pairing {:.1e}", worst[0]);
}

/// `⟨u, H v⟩ = ⟨v, H u⟩`, H the second derivative of a seeded linear
/// functional of `(P̃, S̃, F̃)`, relative to the largest of the six terms.
#[test]
fn a_linear_functionals_hessian_is_symmetric() {
    let mut rng = XorShiftRng::seed_from_u64(61001);
    let mut worst = [0.0_f64];
    for case in 0..CASES {
        let x = Case::new(&mut rng);
        let bar = x.bar(&mut rng);
        let (u, v) = (x.direction(&mut rng), x.direction(&mut rng));
        let term = |along: &Reference, against: &Reference| {
            let h = x.adjoint_tangent(along, &bar, &x.zeros());
            [0, 1, 2].map(|k| dot(&h[k], &against[k]))
        };
        let error = disagreement(term(&u, &v), term(&v, &u));
        check("symmetry", SYMMETRY_BAR, &mut worst, &[error], case);
    }
    println!("asymmetry {:.1e}", worst[0]);
}

fn disagreement(a: [f64; 3], b: [f64; 3]) -> f64 {
    let apart = a.iter().sum::<f64>() - b.iter().sum::<f64>();
    apart.abs() / max_abs(&a).max(max_abs(&b))
}
