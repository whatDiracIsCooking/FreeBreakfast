//! The tangent of `localize_adjoint` (#6110): the Boys Hessian's part alone
//! against an exact stencil on seeded D, then, at the converged LMOs of the
//! goldens, the three outputs against central differences of
//! `../mp2_gradient`'s `localize_adjoint` over displaced localizations, and
//! the Hessian-vector product of a linear functional of `(C_loc, F_ij)`
//! against its transpose. Directions and displaced localizations are
//! `tests/localize.rs`'s; the adjoints put in are seeded, and held but in
//! the last of [`DIRECTIONS`].
//!
//! The bars, by the issue. [`STENCIL_BAR`]: `H z` is quadratic in D, so the
//! difference has no truncation and 1e-12 is its rounding. [`BAR`], 1e-6 of
//! the tangent's largest element at [`STEP`]: h² = 1e-8 times the map's third
//! derivative; the localizations' 1e-12 rad and the multipliers' 1e-11
//! relative over h, 1e-8 and 1e-7. [`SYMMETRY_BAR`], 1e-8: the solves' 1e-11
//! of their right-hand sides, times the Hessian's conditioning, about 100.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::{
    Localized, Options, Start, charge_center, dipole_integrals, localize_from_fock,
};
use fb_dlpno_mp2::molecules::{self, Golden};
use fb_dlpno_mp2_gradient::boys::{hessian_vector, pair_count};
use fb_dlpno_mp2_gradient::localize::{LocalizeAdjoint, localize_adjoint};
use fb_dlpno_mp2_hessian::localize::{LocalizeInputTangent, localize_tangent};
use fb_dlpno_mp2_hessian::localize_adjoint::{
    LocalizedAdjoint, hessian_vector_tangent, localize_adjoint_tangent,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const STENCIL_BAR: f64 = 1e-12;
const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const SYMMETRY_BAR: f64 = 1e-8;
const MOLECULES: [&str; 3] = ["h2o", "h2o_dimer", "butane"];
const DIRECTIONS: [&str; 5] = ["C_val", "dipoles", "F_ao", "all", "all, bars"];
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

    /// `localize_adjoint` of `w` with the arguments moved by `t v`.
    fn adjoint(&self, w: &Weights, v: &[Vec<f64>; 3], t: f64) -> [Vec<f64>; 3] {
        let mut at = self.at.clone();
        for (x, v) in at.iter_mut().zip(v) {
            x.iter_mut().zip(v).for_each(|(x, v)| *x += t * v);
        }
        let start = Start::Given(&self.reference.unitary);
        let lmo = forward(&at, self.nao, self.origin, start);
        let mut out = self.zeros();
        let [c_val, dipoles, f_ao] = &mut out;
        let mut target = LocalizeAdjoint {
            c_val,
            dipoles,
            f_ao,
        };
        localize_adjoint(
            &lmo,
            &at[1],
            self.nao,
            &at[2],
            &w.c_loc,
            &w.fock,
            &mut target,
        )
        .unwrap();
        out
    }

    /// The tangent of [`Case::adjoint`] along v and, for `w`, `w_v`, added
    /// to `out`.
    fn tangent(&self, w: &Weights, w_v: &Weights, v: &[Vec<f64>; 3], out: &mut [Vec<f64>; 3]) {
        let inputs_v = LocalizeInputTangent {
            c_val: &v[0],
            dipoles: &v[1],
            f_ao: &v[2],
        };
        let [dipoles, f_ao] = [&self.at[1], &self.at[2]];
        let localized_v =
            localize_tangent(&self.reference, dipoles, self.nao, f_ao, &inputs_v).unwrap();
        let [c_val_v, dipoles_v, f_ao_v] = out;
        localize_adjoint_tangent(
            &self.reference,
            dipoles,
            self.nao,
            f_ao,
            &inputs_v,
            &localized_v,
            &w.borrowed(),
            &w_v.borrowed(),
            &mut LocalizeAdjoint {
                c_val: c_val_v,
                dipoles: dipoles_v,
                f_ao: f_ao_v,
            },
        )
        .unwrap();
    }

    fn zeros(&self) -> [Vec<f64>; 3] {
        self.at.each_ref().map(|a| vec![0.0; a.len()])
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

/// The adjoint put in, or its tangent.
struct Weights {
    c_loc: Vec<f64>,
    fock: Vec<f64>,
}

impl Weights {
    /// Seeded, the Fock matrix's not symmetric.
    fn new(rng: &mut XorShiftRng, case: &Case) -> Weights {
        Weights {
            c_loc: uniform(rng, case.reference.coefficients.len()),
            fock: uniform(rng, case.reference.fock.len()),
        }
    }

    fn held(case: &Case) -> Weights {
        Weights {
            c_loc: vec![0.0; case.reference.coefficients.len()],
            fock: vec![0.0; case.reference.fock.len()],
        }
    }

    fn moved(&self, t: f64, by: &Weights) -> Weights {
        let along = |x: &[f64], v: &[f64]| x.iter().zip(v).map(|(x, v)| x + t * v).collect();
        Weights {
            c_loc: along(&self.c_loc, &by.c_loc),
            fock: along(&self.fock, &by.fock),
        }
    }

    fn borrowed(&self) -> LocalizedAdjoint<'_> {
        LocalizedAdjoint {
            c_loc: &self.c_loc,
            fock: &self.fock,
        }
    }
}

/// `H^v z` on seeded symmetric D, `D^v` from 1e-4 to 1e2 of it in size: the
/// difference at a step of 0.3 of their ratio, no step of the function's own.
#[test]
fn the_boys_hessians_tangent_is_its_exact_stencil() {
    let mut rng = XorShiftRng::seed_from_u64(6110);
    let mut worst = 0.0_f64;
    for case in 0..60 {
        let n = rng.random_range(2..=13);
        let mut dipoles = || -> Vec<f64> { (0..3).flat_map(|_| symmetric(&mut rng, n)).collect() };
        let (d, mut d_v) = (dipoles(), dipoles());
        let scale = 10.0_f64.powi(case % 7 - 4);
        d_v.iter_mut().for_each(|x| *x *= scale);
        let z = uniform(&mut rng, pair_count(n));
        let tangent = hessian_vector_tangent(&d, &d_v, n, &z);
        let h = 0.3 / scale;
        let at = |h: f64| {
            let moved: Vec<f64> = d.iter().zip(&d_v).map(|(d, v)| d + h * v).collect();
            hessian_vector(&moved, n, &z)
        };
        let apart = at(h)
            .iter()
            .zip(at(-h))
            .zip(&tangent)
            .fold(0.0_f64, |m, ((up, down), t)| {
                m.max(((up - down) / (2.0 * h) - t).abs())
            });
        let error = apart / max_abs(&tangent);
        assert!(error <= STENCIL_BAR, "case {case}, n = {n}: {error:e}");
        worst = worst.max(error);
    }
    println!("H^v z: {worst:.1e}");
    let still = hessian_vector_tangent(&[1.0; 12], &[0.0; 12], 2, &[1.0]);
    assert_eq!(still, [0.0], "a D that does not move");
}

/// The three outputs, elementwise.
#[test]
fn the_tangent_is_the_adjoints_difference() {
    for name in MOLECULES {
        let case = Case::new(name);
        let mut rng = XorShiftRng::seed_from_u64(61100);
        for (which, what) in DIRECTIONS.iter().enumerate() {
            let mut worst = [0.0_f64; 3];
            for _ in 0..DRAWS {
                let w = Weights::new(&mut rng, &case);
                let w_v = if which == 4 {
                    Weights::new(&mut rng, &case)
                } else {
                    Weights::held(&case)
                };
                let v = case.direction(&mut rng, which);
                let mut tangent = case.zeros();
                case.tangent(&w, &w_v, &v, &mut tangent);
                let up = case.adjoint(&w.moved(STEP, &w_v), &v, STEP);
                let down = case.adjoint(&w.moved(-STEP, &w_v), &v, -STEP);
                for (k, tangent) in tangent.iter().enumerate() {
                    let apart = (0..tangent.len()).fold(0.0_f64, |m, x| {
                        m.max((tangent[x] - (up[k][x] - down[k][x]) / (2.0 * STEP)).abs())
                    });
                    if which == 2 && k == 2 {
                        // F̄_ao = C_loc F̄_ij C_locᵀ does not see F_ao.
                        assert_eq!(max_abs(tangent), 0.0, "{name}");
                        assert_eq!(apart, 0.0, "{name}");
                    } else {
                        worst[k] = worst[k].max(apart / max_abs(tangent));
                    }
                }
            }
            println!(
                "{name:9} {what:9} C_val {:.1e}  dipoles {:.1e}  F_ao {:.1e}",
                worst[0], worst[1], worst[2]
            );
            for (error, out) in worst.iter().zip(DIRECTIONS) {
                assert!(*error <= BAR, "{name}, {out} along {what}: {error:e}");
            }
        }
    }
}

/// `⟨u, H v⟩ = ⟨v, H u⟩`, H the second derivative of
/// `⟨w_C, C_loc⟩ + ⟨w_F, F_ij⟩`, relative to the largest of the terms by
/// argument; and a second call adds what the first did, symmetric where the
/// argument is.
#[test]
fn a_linear_functionals_hessian_is_symmetric() {
    for name in MOLECULES {
        let case = Case::new(name);
        let mut rng = XorShiftRng::seed_from_u64(61101);
        let mut worst = 0.0_f64;
        for _ in 0..DRAWS {
            let w = Weights::new(&mut rng, &case);
            let held = Weights::held(&case);
            let along = [case.direction(&mut rng, 3), case.direction(&mut rng, 3)];
            let terms = [0, 1].map(|k| {
                let mut out = case.zeros();
                case.tangent(&w, &held, &along[k], &mut out);
                let once = out.clone();
                case.tangent(&w, &held, &along[k], &mut out);
                for (twice, once) in out.iter().flatten().zip(once.iter().flatten()) {
                    assert_eq!(*twice, 2.0 * once, "{name}: it accumulates");
                }
                let n = case.nao;
                for m in once[1].chunks_exact(n * n).chain([once[2].as_slice()]) {
                    assert!((0..n * n).all(|k| m[k] == m[k / n + (k % n) * n]));
                }
                [0, 1, 2].map(|a| dot(&once[a], &along[1 - k][a]))
            });
            let [one, other] = terms.map(|t| t.iter().sum::<f64>());
            let scale = max_abs(&terms[0]).max(max_abs(&terms[1]));
            worst = worst.max((one - other).abs() / scale);
        }
        println!("{name:9} asymmetry {worst:.1e}");
        assert!(worst <= SYMMETRY_BAR, "{name}: {worst:e}");
    }
}
