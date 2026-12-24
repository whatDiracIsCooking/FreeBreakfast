//! `localize`'s tangent (#6103), at the converged LMOs of the goldens:
//! against central differences of `localize_from_fock` over displaced
//! localizations, and against `../mp2_gradient`'s `localize_adjoint` by the
//! pairing. The directions are seeded unit vectors in one of `(C_val,
//! dipoles, F_ao)` at a time and in all three at once, the last two
//! symmetric; every displaced localization starts at the reference's U and
//! converges to 1e-12 rad.
//!
//! The bars, by the issue. [`BAR`], 1e-6 of the tangent's largest element at
//! [`STEP`]: the difference truncates at h² = 1e-8 times the map's third
//! derivative, which carries the Boys Hessian's inverse (1.3 bohr² and up),
//! and the localizations' 1e-12 over h is 1e-8. [`PAIRING_BAR`], 1e-9: the
//! two solves' 1e-11 of their right-hand sides, each times the other's
//! solution.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::{
    Localized, Options, Start, charge_center, dipole_integrals, localize_from_fock,
};
use fb_dlpno_mp2::molecules::{self, Golden};
use fb_dlpno_mp2_gradient::localize::{LocalizeAdjoint, localize_adjoint};
use fb_dlpno_mp2_hessian::localize::{LocalizeInputTangent, LocalizedTangent, localize_tangent};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const PAIRING_BAR: f64 = 1e-9;
const MOLECULES: [&str; 3] = ["h2o", "h2o_dimer", "butane"];
const DIRECTIONS: [&str; 4] = ["C_val", "dipoles", "F_ao", "all"];
const DRAWS: usize = 6;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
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

/// `S C ε Cᵀ S` over every orbital, the AO Fock matrix.
fn ao_fock(g: &Golden) -> Vec<f64> {
    let (nao, nmo) = (g.nao, g.nmo);
    let sc = matmul(&g.s, (nao, nao), false, &g.c, (nao, nmo), false);
    let mut sce = sc.clone();
    for (column, e) in sce.chunks_exact_mut(nao).zip(&g.mo_energy) {
        column.iter_mut().for_each(|x| *x *= e);
    }
    matmul(&sce, (nao, nmo), false, &sc, (nao, nmo), true)
}

/// `C_locᵀ M^x C_loc`, the three of them.
fn lmo_dipoles(dipoles: &[f64], c: &[f64], nao: usize, n: usize) -> Vec<f64> {
    dipoles
        .chunks_exact(nao * nao)
        .flat_map(|m| {
            let m_c = matmul(m, (nao, nao), false, c, (nao, n), false);
            matmul(c, (nao, n), true, &m_c, (nao, n), false)
        })
        .collect()
}

/// A golden's three arguments and the converged localization at them.
struct Case {
    nao: usize,
    origin: [f64; 3],
    /// `C_val`, the dipoles, `F_ao`.
    at: [Vec<f64>; 3],
    reference: Localized,
}

impl Case {
    fn new(name: &str) -> Case {
        let test = molecules::load(name).unwrap();
        let g = test.golden().unwrap();
        let origin = charge_center(&test.molecule);
        let dipoles = dipole_integrals(&test.basis().unwrap(), origin);
        let at = [g.valence().to_vec(), dipoles, ao_fock(&g)];
        let reference = forward(&at, g.nao, origin, Start::Canonical);
        Case {
            nao: g.nao,
            origin,
            at,
            reference,
        }
    }

    /// A unit direction in argument `which`, or in each at `which = 3`.
    fn direction(&self, rng: &mut XorShiftRng, which: usize) -> [Vec<f64>; 3] {
        let mut v = [
            uniform(rng, self.at[0].len()),
            (0..3).flat_map(|_| symmetric(rng, self.nao)).collect(),
            symmetric(rng, self.nao),
        ]
        .map(unit);
        for (k, v) in v.iter_mut().enumerate() {
            if which < 3 && which != k {
                v.fill(0.0);
            }
        }
        v
    }

    fn tangent(&self, v: &[Vec<f64>; 3]) -> LocalizedTangent {
        let inputs_v = LocalizeInputTangent {
            c_val: &v[0],
            dipoles: &v[1],
            f_ao: &v[2],
        };
        localize_tangent(
            &self.reference,
            &self.at[1],
            self.nao,
            &self.at[2],
            &inputs_v,
        )
        .unwrap()
    }

    /// `C_loc`, `F_ij` and D with the arguments moved by `t v`.
    fn outputs(&self, v: &[Vec<f64>; 3], t: f64) -> [Vec<f64>; 3] {
        let mut at = self.at.clone();
        for (x, v) in at.iter_mut().zip(v) {
            x.iter_mut().zip(v).for_each(|(x, v)| *x += t * v);
        }
        let start = Start::Given(&self.reference.unitary);
        let lmo = forward(&at, self.nao, self.origin, start);
        let d = lmo_dipoles(&at[1], &lmo.coefficients, self.nao, lmo.n);
        [lmo.coefficients, lmo.fock, d]
    }
}

fn forward(at: &[Vec<f64>; 3], nao: usize, origin: [f64; 3], start: Start) -> Localized {
    let options = Options {
        tolerance: 1e-12,
        start,
        ..Options::default()
    };
    localize_from_fock(&at[1], nao, &at[0], &at[2], origin, &options).unwrap()
}

/// `C_loc^v`, `F_ij^v` and `D^{x,v}`, elementwise. `F_ao` moves `F_ij` alone.
#[test]
fn the_tangent_is_the_localizations_difference() {
    for name in MOLECULES {
        let case = Case::new(name);
        let mut rng = XorShiftRng::seed_from_u64(6103);
        for (which, what) in DIRECTIONS.iter().enumerate() {
            let mut worst = [0.0_f64; 3];
            for _ in 0..DRAWS {
                let v = case.direction(&mut rng, which);
                let t = case.tangent(&v);
                let (up, down) = (case.outputs(&v, STEP), case.outputs(&v, -STEP));
                for (k, tangent) in [&t.coefficients, &t.fock, &t.dipoles].iter().enumerate() {
                    let apart = (0..tangent.len()).fold(0.0_f64, |m, x| {
                        let difference = (up[k][x] - down[k][x]) / (2.0 * STEP);
                        m.max((tangent[x] - difference).abs())
                    });
                    if which == 2 && k != 1 {
                        assert_eq!(max_abs(tangent), 0.0, "{name}: F_ao moves an LMO");
                        assert_eq!(apart, 0.0, "{name}: F_ao moves an LMO");
                    } else {
                        worst[k] = worst[k].max(apart / max_abs(tangent));
                    }
                }
            }
            println!(
                "{name:9} {what:7} C_loc {:.1e}  F_ij {:.1e}  D {:.1e}",
                worst[0], worst[1], worst[2]
            );
            for (error, what_out) in worst.iter().zip(["C_loc", "F_ij", "D"]) {
                assert!(*error <= BAR, "{name}, {what_out} along {what}: {error:e}");
            }
        }
    }
}

/// `⟨C̄_loc, C_loc^v⟩ + ⟨F̄_ij, F_ij^v⟩` is the adjoint's pairing with the
/// arguments' tangents, relative to the larger of the two sides' terms.
#[test]
fn the_tangent_pairs_with_the_adjoint() {
    for name in MOLECULES {
        let case = Case::new(name);
        let mut rng = XorShiftRng::seed_from_u64(61030);
        for (which, what) in DIRECTIONS.iter().enumerate() {
            let mut worst = 0.0_f64;
            for _ in 0..DRAWS {
                let c_bar = uniform(&mut rng, case.at[0].len());
                let f_bar = uniform(&mut rng, case.reference.fock.len());
                let mut out = case.at.each_ref().map(|a| vec![0.0; a.len()]);
                let [c_val, dipoles, f_ao] = &mut out;
                let mut target = LocalizeAdjoint {
                    c_val,
                    dipoles,
                    f_ao,
                };
                localize_adjoint(
                    &case.reference,
                    &case.at[1],
                    case.nao,
                    &case.at[2],
                    &c_bar,
                    &f_bar,
                    &mut target,
                )
                .unwrap();
                let v = case.direction(&mut rng, which);
                let t = case.tangent(&v);
                let forwards = [dot(&c_bar, &t.coefficients), dot(&f_bar, &t.fock)];
                let backwards = [0, 1, 2].map(|k| dot(&out[k], &v[k]));
                let apart = forwards.iter().sum::<f64>() - backwards.iter().sum::<f64>();
                let scale = max_abs(&forwards).max(max_abs(&backwards));
                worst = worst.max(apart.abs() / scale);
            }
            println!("{name:9} {what:7} pairing {worst:.1e}");
            assert!(worst <= PAIRING_BAR, "{name}, {what}: {worst:e}");
        }
    }
}
