//! The orbital response of an energy to first order (#6114), on h2o and
//! h2o_dimer: `F̄_response^v` and `(C W̄ Cᵀ)^v` against the four-point
//! difference of `relax` over the harness's displaced SCFs, two seeded
//! directions, [`BAR`].
//!
//! The energy is `../../mp2_gradient/tests/gradient.rs`'s seeded functional
//! of the core's and the valence's projectors and of `F_ao`, made quadratic
//! in each, `Σ_t ⟨X_t, Q_t⟩ + ½ ⟨Q_t, Y_t Q_t Y_t⟩`, so that its adjoints
//! move: `Q̄_t = X_t + Y_t Q_t Y_t`. One Q at a time, then all three. No
//! DLPNO number enters.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{Frozen, ao_fock};
use fb_dlpno_mp2_gradient::gradient::{Relaxed, relax, scf};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::{Golden, Point, STEP, direction, load, stencil};
use fb_dlpno_mp2_hessian::orbital_response::{OrbitalResponse, ScfReference, orbital_response};
use fb_dlpno_mp2_hessian::relax::{RelaxReference, relax_tangent};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Of the derivative's largest element: the displaced SCFs' residual, 1e-9,
/// and the z-vector's, 1e-10, over the step, 1e-3 bohr.
const BAR: f64 = 1e-6;

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The functional, `(X_t, Y_t)` for the core's projector, the valence's and
/// `F_ao`; a pair left out is zero.
struct Functional {
    nao: usize,
    terms: [Option<(Vec<f64>, Vec<f64>)>; 3],
}

impl Functional {
    /// `Y Q Y`.
    fn sandwich(&self, y: &[f64], q: &[f64]) -> Vec<f64> {
        let square = (self.nao, self.nao);
        let half = matmul(y, square, false, q, square, false);
        matmul(&half, square, false, y, square, false)
    }

    /// `Q̄_t` at `q`.
    fn adjoint(&self, t: usize, q: &[f64]) -> Vec<f64> {
        match &self.terms[t] {
            Some((x, y)) => sum(x, &self.sandwich(y, q)),
            None => vec![0.0; q.len()],
        }
    }

    /// `Q̄_t^v` at `q_v`.
    fn adjoint_tangent(&self, t: usize, q_v: &[f64]) -> Vec<f64> {
        match &self.terms[t] {
            Some((_, y)) => self.sandwich(y, q_v),
            None => vec![0.0; q_v.len()],
        }
    }

    /// `A Bᵀ`, `nao × nao`.
    fn outer(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let shape = (self.nao, a.len() / self.nao);
        matmul(a, shape, false, b, shape, true)
    }

    /// `2 X C`.
    fn twice(&self, x: &[f64], c: &[f64]) -> Vec<f64> {
        let square = (self.nao, self.nao);
        let mut out = matmul(x, square, false, c, (self.nao, c.len() / self.nao), false);
        out.iter_mut().for_each(|x| *x *= 2.0);
        out
    }

    /// `([C̄_core, C̄_val], F̄_ao)` at an SCF's canonical orbitals.
    fn adjoints(&self, scf: &Golden) -> (Vec<f64>, Vec<f64>) {
        let (core, valence) = scf.occupied().split_at(self.nao * scf.n_frozen);
        let bar = |t: usize, c: &[f64]| self.twice(&self.adjoint(t, &self.outer(c, c)), c);
        let c_bar = [bar(0, core), bar(1, valence)].concat();
        (c_bar, self.adjoint(2, &ao_fock(scf)))
    }

    /// Their derivatives where the SCF moves by `response`.
    fn adjoint_tangents(&self, scf: &Golden, response: &OrbitalResponse) -> (Vec<f64>, Vec<f64>) {
        let (core, valence) = scf.occupied().split_at(self.nao * scf.n_frozen);
        let bar = |t: usize, c: &[f64], c_v: &[f64]| {
            let q_v = sum(&self.outer(c_v, c), &self.outer(c, c_v));
            let moved = self.twice(&self.adjoint_tangent(t, &q_v), c);
            sum(
                &moved,
                &self.twice(&self.adjoint(t, &self.outer(c, c)), c_v),
            )
        };
        let c_bar = [
            bar(0, core, &response.c_core),
            bar(1, valence, &response.c_val),
        ];
        (c_bar.concat(), self.adjoint_tangent(2, &response.f_ao))
    }

    /// `relax` at a point's SCF.
    fn relaxed(&self, point: &Point<'_>) -> Relaxed {
        let (c_bar, f_bar) = self.adjoints(&point.scf);
        let at = scf(&point.molecule, &point.scf).unwrap();
        let overlap = &point.integrals.overlap;
        relax(&at, overlap, point.scf.n_frozen, &c_bar, &f_bar).unwrap()
    }
}

fn check(name: &str) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let here = Point::reference(&molecule, &frozen).unwrap();
    let nao = frozen.nao();
    let reference = ScfReference::new(&molecule, &here.scf).unwrap();
    let mut rng = XorShiftRng::seed_from_u64(6114);
    let mut pair = || Some((symmetric(&mut rng, nao), symmetric(&mut rng, nao)));
    let functionals = [
        ("core", [pair(), None, None]),
        ("valence", [None, pair(), None]),
        ("F_ao", [None, None, pair()]),
        ("all", [pair(), pair(), pair()]),
    ]
    .map(|(what, terms)| (what, Functional { nao, terms }));
    let relaxed: Vec<RelaxReference> = functionals
        .iter()
        .map(|(_, f)| {
            let (c_bar, f_bar) = f.adjoints(&here.scf);
            RelaxReference::new(&reference, &c_bar, &f_bar, &f.relaxed(&here))
        })
        .collect();
    for seed in [1, 2] {
        let v = direction(&molecule, seed);
        let overlap_v = IntegralsTangent::new(&here.integrals, frozen.origin, &v).overlap;
        let response = orbital_response(&reference, &overlap_v, &v).unwrap();
        let difference = stencil(&molecule, &v, STEP, |m| {
            let p = Point::new(m, &frozen)?;
            let all = functionals.iter().flat_map(|(_, f)| {
                let at = f.relaxed(&p);
                [at.fock_response, at.overlap].concat()
            });
            Ok(all.collect())
        })
        .unwrap();
        let mut rest = &difference[..];
        for ((what, f), relaxed) in functionals.iter().zip(&relaxed) {
            let (c_bar_v, f_bar_v) = f.adjoint_tangents(&here.scf, &response);
            let got =
                relax_tangent(&reference, relaxed, &response, &c_bar_v, &f_bar_v, &v).unwrap();
            for (field, got_v) in [("F̄", &got.fock_response), ("C W̄ Cᵀ", &got.overlap)] {
                let (want, tail) = rest.split_at(got_v.len());
                rest = tail;
                let error = got_v.iter().zip(want).map(|(a, b)| (a - b).abs());
                let error = error.fold(0.0, f64::max) / max_abs(want);
                println!(
                    "{name:10} {seed} {what:8} {field:8} {error:.1e} of {:.1e}, {} builds",
                    max_abs(want),
                    got.iterations
                );
                assert!(error <= BAR, "{name} {what} {field}: {error:e}");
            }
        }
        assert!(rest.is_empty());
    }
}

#[test]
fn h2o() {
    check("h2o");
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer");
}
