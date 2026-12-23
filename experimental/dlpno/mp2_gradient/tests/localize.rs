//! `localize`'s adjoint against central differences of
//! `localize_from_fock` (#5761), at the converged LMOs of the goldens:
//! `⟨Jᵀ w, v⟩` against `⟨w, (f(x + h v) − f(x − h v)) / 2h⟩`, w seeded and
//! uniform over `(C_loc, F_ij)`, v a seeded unit direction in one of
//! `(C_val, dipoles, F_ao)` at a time, the last two symmetric. Every
//! displaced localization starts at the reference's U and converges to
//! 1e-12.
//!
//! The bar, by the issue: [`BAR`], of the largest element of that
//! argument's adjoint, at [`STEP`]: h² times the inverse of the Boys
//! Hessian's smallest eigenvalue, which the test prints, and the
//! localization's tolerance over h, 1e-8.

use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::localize::{
    Localized, Options, Start, charge_center, dipole_integrals, localize_from_fock,
};
use fb_dlpno_mp2::molecules::{self, Golden};
use fb_dlpno_mp2_gradient::boys::{hessian_vector, pair_count};
use fb_dlpno_mp2_gradient::localize::{LocalizeAdjoint, localize_adjoint};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const SPAN_BAR: f64 = 1e-10;
const MOLECULES: [&str; 3] = ["h2o", "h2o_dimer", "butane"];
const ARGUMENTS: [&str; 3] = ["C_val", "dipoles", "F_ao"];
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

    /// Zeros in the shapes of the three arguments.
    fn zeros(&self) -> [Vec<f64>; 3] {
        self.at.each_ref().map(|a| vec![0.0; a.len()])
    }

    fn adjoint(&self, w: &Weights, out: &mut [Vec<f64>; 3]) -> Result<()> {
        let [c_val, dipoles, f_ao] = out;
        localize_adjoint(
            &self.reference,
            &self.at[1],
            self.nao,
            &self.at[2],
            &w.c_loc,
            &w.fock,
            &mut LocalizeAdjoint {
                c_val,
                dipoles,
                f_ao,
            },
        )
    }

    /// `⟨w, f⟩` with argument `which` moved by `t v`.
    fn value(&self, w: &Weights, which: usize, v: &[f64], t: f64) -> f64 {
        let mut at = self.at.clone();
        at[which].iter_mut().zip(v).for_each(|(x, v)| *x += t * v);
        let lmo = forward(
            &at,
            self.nao,
            self.origin,
            Start::Given(&self.reference.unitary),
        );
        dot(&w.c_loc, &lmo.coefficients) + dot(&w.fock, &lmo.fock)
    }

    /// The worst error over the draws of w and v, per argument, at step `h`.
    fn errors(&self, h: f64) -> [f64; 3] {
        let mut rng = XorShiftRng::seed_from_u64(5761);
        let mut worst = [0.0_f64; 3];
        for _ in 0..DRAWS {
            let w = Weights::new(&mut rng, self);
            let mut out = self.zeros();
            self.adjoint(&w, &mut out).unwrap();
            for (which, bar) in out.iter().enumerate() {
                let v = unit(match which {
                    0 => uniform(&mut rng, bar.len()),
                    1 => (0..3).flat_map(|_| symmetric(&mut rng, self.nao)).collect(),
                    _ => symmetric(&mut rng, self.nao),
                });
                let difference =
                    (self.value(&w, which, &v, h) - self.value(&w, which, &v, -h)) / (2.0 * h);
                let error = (difference - dot(bar, &v)).abs() / max_abs(bar);
                worst[which] = worst[which].max(error);
            }
        }
        worst
    }

    /// The Boys Hessian's eigenvalue nearest zero at the reference, and its
    /// farthest.
    fn hessian_range(&self) -> (f64, f64) {
        let (nao, n, c) = (self.nao, self.reference.n, &self.reference.coefficients);
        let d: Vec<f64> = self.at[1]
            .chunks_exact(nao * nao)
            .flat_map(|m| {
                let mc = matmul(m, (nao, nao), false, c, (nao, n), false);
                matmul(c, (nao, n), true, &mc, (nao, n), false)
            })
            .collect();
        let pairs = pair_count(n);
        let dense: Vec<f64> = (0..pairs)
            .flat_map(|k| {
                let mut e = vec![0.0; pairs];
                e[k] = 1.0;
                hessian_vector(&d, n, &e)
            })
            .collect();
        let (values, _) = eigh(&dense, pairs).unwrap();
        (values[pairs - 1], values[0])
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

/// The seeded `C̄_loc` and `F̄_ij`, the latter not symmetric.
struct Weights {
    c_loc: Vec<f64>,
    fock: Vec<f64>,
}

impl Weights {
    fn new(rng: &mut XorShiftRng, case: &Case) -> Weights {
        Weights {
            c_loc: uniform(rng, case.reference.coefficients.len()),
            fock: uniform(rng, case.reference.fock.len()),
        }
    }
}

#[test]
fn the_adjoint_is_the_localizations_difference() {
    for name in MOLECULES {
        let case = Case::new(name);
        let (soft, stiff) = case.hessian_range();
        let errors = case.errors(STEP);
        println!(
            "{name:9} Boys Hessian {soft:.3e} .. {stiff:.3e} bohr²  C_val {:.1e}  dipoles {:.1e}  \
             F_ao {:.1e}",
            errors[0], errors[1], errors[2]
        );
        assert!(soft < 0.0, "{name}: not a maximum, {soft:e}");
        for (what, error) in ARGUMENTS.iter().zip(errors) {
            assert!(error <= BAR, "{name}, {what}: {error:e}");
        }
    }
}

/// A second call adds, and what it adds to the symmetric arguments is
/// symmetric.
#[test]
fn it_accumulates_symmetric_adjoints() {
    let case = Case::new("h2o_dimer");
    let w = Weights::new(&mut XorShiftRng::seed_from_u64(57611), &case);
    let mut out = case.zeros();
    case.adjoint(&w, &mut out).unwrap();
    let once = out.clone();
    case.adjoint(&w, &mut out).unwrap();
    for (twice, once) in out.iter().flatten().zip(once.iter().flatten()) {
        assert_eq!(*twice, 2.0 * once);
    }
    let n = case.nao;
    for m in once[1].chunks_exact(n * n).chain([once[2].as_slice()]) {
        assert!((0..n * n).all(|k| m[k] == m[k / n + (k % n) * n]));
    }
}

/// `⟨G, C_loc C_locᵀ⟩ + tr F_ij` is the same at any U, so its multipliers
/// and the dipoles' adjoint vanish, and `C̄_val = 2 (G + F_ao) C_val`: at
/// [`SPAN_BAR`], two products against three.
#[test]
fn an_energy_of_the_span_alone_has_no_localization_response() {
    for name in MOLECULES {
        let case = Case::new(name);
        let (nao, n) = (case.nao, case.reference.n);
        let g = symmetric(&mut XorShiftRng::seed_from_u64(57612), nao);
        let c = &case.reference.coefficients;
        let twice = |c: &[f64]| -> Vec<f64> {
            let g_c = matmul(&g, (nao, nao), false, c, (nao, n), false);
            g_c.iter().map(|x| 2.0 * x).collect()
        };
        let mut fock = vec![0.0; n * n];
        (0..n).for_each(|k| fock[k * (n + 1)] = 1.0);
        let w = Weights {
            c_loc: twice(c),
            fock,
        };
        let mut out = case.zeros();
        case.adjoint(&w, &mut out).unwrap();
        let mut want = twice(&case.at[0]);
        let f_c = matmul(&case.at[2], (nao, nao), false, &case.at[0], (nao, n), false);
        want.iter_mut().zip(&f_c).for_each(|(x, f)| *x += 2.0 * f);
        let error = want
            .iter()
            .zip(&out[0])
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / max_abs(&want);
        let dipoles = max_abs(&out[1]) / max_abs(&want);
        println!("{name:9} C_val {error:.1e}  dipoles {dipoles:.1e}");
        assert!(error <= SPAN_BAR, "{name}: {error:e}");
        assert!(dipoles <= SPAN_BAR, "{name}: {dipoles:e}");
    }
}
