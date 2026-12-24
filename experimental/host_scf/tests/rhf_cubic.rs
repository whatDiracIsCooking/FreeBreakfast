//! `fb_host_scf::rhf_cubic` (#6548), at SCFs and responses converged to
//! 1e-11, on every molecule at exchange fractions of 1, 0.2 and 0:
//!
//! - along both pairs of directions of `reference/data/rhf_cubic/`, against
//!   its differences of `rhf_hessian`'s product
//!   (`experimental/grid`'s `grid_ks_cubic_reference`, #6515): 1e-7
//!   hartree/bohr³, the bar the files' own error estimates are under;
//! - summing to zero over the atoms, and at 0.2, where J and K are
//!   both in it, symmetric in the two directions, to 1e-9: both are first
//!   order in the residuals.
//!
//! And under a hook (#6562), on water, against the five-point difference of
//! `rhf_hessian`'s product under the same hook, 1e-3 bohr a step, every
//! displaced point its own SCF: 1e-7 hartree/bohr³.
//!
//! - **Electrostatic embedding** in `reference/hook.py`'s seeded point
//!   charges (`hook::embedding_cubic`): it moves with the nuclei and has no
//!   kernel.
//! - **`hook::quadratic` in a fixed `M`** (`hook::quadratic_cubic`): a kernel
//!   and nothing else.
//! - **A term cubic in `D` and in an `M` that moves**, `E = λ/3 tr (D M)³`,
//!   which has every term the contract names.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;

use std::ops::Range;
use std::time::Instant;

use common::{STEP, distance, largest};
use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_host_scf::cphf;
use fb_host_scf::hook::{
    CubicHook, CubicKernel, CubicTerm, Embedding, HessianHook, HessianTerm, Hook, embedding_cubic,
    embedding_hessian, quadratic, quadratic_cubic,
};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_cubic::rhf_cubic;
use fb_host_scf::rhf_hessian::rhf_hessian;
use fb_integrals_host::v_potential_en::PointCharge;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use three_center_common::{direction, displaced_along, dot, five_point, times};

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-9;
const RESPONSE: cphf::Options = cphf::Options {
    tolerance: 1e-11,
    max_iterations: 100,
};

fn converged(test: &TestMolecule, exchange: f64, hook: Option<&mut Hook<'_>>) -> Scf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        tolerance: 1e-11,
        exchange,
        ..Options::default()
    };
    rhf(&test.molecule, &basis, &aux, &core, hook, &options).unwrap()
}

fn cubic(
    test: &TestMolecule,
    scf: &Scf,
    a: &[f64],
    b: &[f64],
    hook: Option<CubicHook<'_>>,
) -> Vec<f64> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    rhf_cubic(&test.molecule, &basis, &aux, scf, a, b, hook, &RESPONSE).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    let values = value.as_array().unwrap().iter();
    values.map(|x| x.as_f64().unwrap()).collect()
}

fn check(name: &str) {
    let test = molecules::load(name).unwrap();
    let golden = molecules::read_json(&format!("rhf_cubic/{name}.json")).unwrap();
    let fractions = golden["fractions"].as_array().unwrap();
    let exchanges: Vec<_> = fractions.iter().map(|f| f["exchange"].as_f64()).collect();
    assert_eq!(exchanges, [Some(1.0), Some(0.2), Some(0.0)]);
    for fraction in fractions {
        let exchange = fraction["exchange"].as_f64().unwrap();
        let scf = converged(&test, exchange, None);
        let pairs = fraction["pairs"].as_array().unwrap();
        assert_eq!(pairs.len(), 2);
        for (at, pair) in pairs.iter().enumerate() {
            let [a, b, want] = ["a", "b", "difference"].map(|key| numbers(&pair[key]));
            let start = Instant::now();
            let got = cubic(&test, &scf, &a, &b, None);
            let seconds = start.elapsed().as_secs_f64();
            let error = distance(&got, &want);
            let sums = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum()));
            println!(
                "{name:13} x {exchange} pair {at} max {:.2e}  difference {error:.1e}  sum over \
                 the atoms {sums:.1e}  {seconds:.2} s",
                largest(want)
            );
            assert!(error <= BAR, "{name}, {exchange}: {error:e}");
            assert!(sums <= INVARIANCE_BAR, "{name}, {exchange}: {sums:e}");
            if at == 0 && exchange == 0.2 {
                let asymmetry = distance(&got, &cubic(&test, &scf, &b, &a, None));
                println!("{name:13} x {exchange} exchanged {asymmetry:.1e}");
                assert!(
                    asymmetry <= INVARIANCE_BAR,
                    "{name}, {exchange}: {asymmetry:e}"
                );
            }
        }
    }
}

#[test]
fn water_matches_the_difference_of_the_hessians() {
    check("water");
}

#[test]
fn formaldehyde_matches_the_difference_of_the_hessians() {
    check("formaldehyde");
}

#[test]
fn h2s_matches_the_difference_of_the_hessians() {
    check("h2s");
}

/// `tests/hook.rs`' strength of the quadratic term.
const LAMBDA: f64 = 0.05;

/// Water, two seeded directions, and `reference/hook.py`'s charges for it.
fn hooked() -> (TestMolecule, Vec<f64>, Vec<f64>, Vec<PointCharge>) {
    let test = molecules::load("water").unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(6562);
    let (a, b) = (direction(&mut rng, 3), direction(&mut rng, 3));
    let golden = molecules::read_json("hook/water.json").unwrap();
    let charges = golden["charges"].as_array().unwrap().iter();
    let charges = charges.map(|c| PointCharge {
        position: numbers(&c["position"]).try_into().unwrap(),
        charge: c["charge"].as_f64().unwrap(),
    });
    (test, a, b, charges.collect())
}

fn hessian(test: &TestMolecule, scf: &Scf, hook: HessianHook<'_>) -> Vec<f64> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let hessian = rhf_hessian(&test.molecule, &basis, &aux, scf, Some(hook), &RESPONSE);
    hessian.unwrap().total
}

/// The hooked cubic `got` against the difference of `product`, `H b` at a
/// displaced geometry, along `a`, and against `plain`, the cubic of the same
/// SCF without its hook: the check sees the hook.
fn check_hooked(
    label: &str,
    test: &TestMolecule,
    a: &[f64],
    [got, plain]: [&[f64]; 2],
    product: impl Fn(&TestMolecule) -> Vec<f64>,
) {
    let want = five_point(STEP, |by| product(&displaced_along(test, a, by)));
    let (error, without) = (distance(got, &want), distance(plain, &want));
    println!(
        "water, {label:9} max {:.2e}  difference {error:.1e}, without the hook {without:.1e}",
        largest(want)
    );
    assert!(error <= BAR, "{label}: {error:e}");
    assert!(
        without > BAR,
        "{label}: the hook is worth {without:e} alone"
    );
}

#[test]
fn embedded_water_matches_the_difference_of_the_hessians() {
    let (test, a, b, charges) = hooked();
    let embedded = |test: &TestMolecule| {
        let embedding = Embedding::new(&test.basis().unwrap(), &test.molecule, &charges);
        converged(test, 1.0, Some(&mut embedding.hook()))
    };
    let scf = embedded(&test);
    let basis = test.basis().unwrap();
    let hook = embedding_cubic(&basis, &test.molecule, &charges);
    let got = cubic(&test, &scf, &a, &b, Some(hook));
    let plain = cubic(&test, &scf, &a, &b, None);
    check_hooked("embedding", &test, &a, [&got, &plain], |test| {
        let basis = test.basis().unwrap();
        let mut term = |d: &[f64]| embedding_hessian(&basis, &test.molecule, &charges, d);
        let hook = HessianHook {
            term: &mut term,
            kernel: None,
        };
        times(&hessian(test, &embedded(test), hook), &b)
    });
}

#[test]
fn a_quadratic_term_reaches_the_cubic_by_its_kernel() {
    let (test, a, b, charges) = hooked();
    let basis = test.basis().unwrap();
    let n = basis.nao_sphe() as usize;
    // One matrix for every geometry: the charges' potential at this one.
    let m = Embedding::new(&basis, &test.molecule, &charges).potential;
    let in_the_term =
        |test: &TestMolecule| converged(test, 1.0, Some(&mut quadratic(&m, n, LAMBDA)));
    let scf = in_the_term(&test);
    let got = cubic(&test, &scf, &a, &b, Some(quadratic_cubic(&m, n, LAMBDA, 3)));
    let plain = cubic(&test, &scf, &a, &b, None);
    check_hooked("quadratic", &test, &a, [&got, &plain], |test| {
        let mut term = |d: &[f64]| HessianTerm {
            second: vec![0.0; 81],
            potentials: vec![vec![0.0; d.len()]; 9],
        };
        let mut response = quadratic(&m, n, LAMBDA);
        let mut kernel = |d: &[f64]| response(d).0;
        let hook = HessianHook {
            term: &mut term,
            kernel: Some(&mut kernel),
        };
        times(&hessian(test, &in_the_term(test), hook), &b)
    });
}

/// A matrix along up to three directions at once, `Σ_S t^S X_S` with each
/// `t² = 0`: `X_S` at the bits of `S`.
#[derive(Clone)]
struct Jet([Mat<f64>; 8]);

impl Jet {
    /// `parts` of `(S, X_S)`, the rest 0.
    fn new(n: usize, parts: &[(usize, &[f64])]) -> Jet {
        let mut jet = Jet(std::array::from_fn(|_| Mat::zeros(n, n)));
        for &(s, x) in parts {
            jet.0[s] += MatRef::from_column_major_slice(x, n, n);
        }
        jet
    }

    fn times(&self, other: &Jet) -> Jet {
        let n = self.0[0].nrows();
        Jet(std::array::from_fn(|s| {
            (0..8)
                .filter(|t| t & s == *t)
                .fold(Mat::zeros(n, n), |sum, t| {
                    sum + &self.0[t] * &other.0[s ^ t]
                })
        }))
    }
}

/// `E = λ/3 tr (D M)³`, `M` the charges' potential on the electrons, which
/// moves with the basis: each derivative the coefficient of a product of
/// [`Jet`]s.
struct MovingCubic {
    basis: BasisSet,
    test: TestMolecule,
    charges: Vec<PointCharge>,
    m: Vec<f64>,
    /// `∂M/∂R_x`.
    first: Vec<Vec<f64>>,
}

const A: usize = 1;
const B: usize = 2;
const X: usize = 4;

impl MovingCubic {
    fn new(test: &TestMolecule, charges: &[PointCharge]) -> MovingCubic {
        let basis = test.basis().unwrap();
        let m = Embedding::new(&basis, &test.molecule, charges).potential;
        let first = embedding_hessian(&basis, &test.molecule, charges, &m).potentials;
        MovingCubic {
            basis,
            test: test.clone(),
            charges: charges.to_vec(),
            m,
            first,
        }
    }

    fn coordinates(&self) -> Range<usize> {
        0..self.first.len()
    }

    fn unit(&self, x: usize) -> Vec<f64> {
        self.coordinates().map(|y| f64::from(x == y)).collect()
    }

    fn jet(&self, parts: &[(usize, &[f64])]) -> Jet {
        Jet::new(self.m.len().isqrt(), parts)
    }

    fn along(&self, a: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.m.len()];
        for (m, a) in self.first.iter().zip(a) {
            for (o, m) in out.iter_mut().zip(m) {
                *o += a * m;
            }
        }
        out
    }

    /// The charges' own cubic: `(∂³ Σ D M, ∂²M)` along `a` and `b`.
    fn embedded(&self, d: &[f64], a: &[f64], b: &[f64]) -> CubicTerm {
        let mut hook = embedding_cubic(&self.basis, &self.test.molecule, &self.charges);
        (hook.term)(d, a, b)
    }

    /// `V = λ M D M D M`, all its coefficients.
    fn potential(&self, d: &Jet, m: &Jet) -> Jet {
        let md = m.times(d);
        let mut v = md.times(&md).times(m);
        for v in &mut v.0 {
            *v *= LAMBDA;
        }
        v
    }

    /// `E`'s coefficient of all three directions.
    fn energy(&self, d: &Jet, m: &Jet) -> f64 {
        let e = d.times(&self.potential(d, m));
        (0..e.0[7].nrows()).map(|i| e.0[7][(i, i)]).sum::<f64>() / 3.0
    }

    fn matrix(m: &Mat<f64>) -> Vec<f64> {
        m.col_iter().flat_map(|c| c.iter().copied()).collect()
    }

    /// `f(M_x, M_xa)` for every coordinate.
    fn each(&self, a: &[f64], f: impl Fn(&[f64], &[f64]) -> f64) -> Vec<f64> {
        let still = vec![0.0; self.m.len()];
        self.coordinates()
            .map(|x| {
                f(
                    &self.first[x],
                    &self.embedded(&still, &self.unit(x), a).second,
                )
            })
            .collect()
    }

    fn hook(&self, d: &[f64]) -> (Vec<f64>, f64) {
        let v = self.potential(&self.jet(&[(0, d)]), &self.jet(&[(0, &self.m)]));
        let v = Self::matrix(&v.0[0]);
        let energy = dot(d, &v) / 3.0;
        (v, energy)
    }

    fn potentials(&self, d: &[f64]) -> Vec<Vec<f64>> {
        let each = self.first.iter().map(|x| {
            let m = self.jet(&[(0, &self.m), (X, x)]);
            Self::matrix(&self.potential(&self.jet(&[(0, d)]), &m).0[X])
        });
        each.collect()
    }

    /// `∂/∂R Σ δ V_a`, `V = ∂E/∂D`.
    fn potential_gradient(&self, d: &[f64], dd: &[f64], a: &[f64]) -> Vec<f64> {
        let m_a = self.along(a);
        let d = self.jet(&[(0, d), (B, dd)]);
        self.each(a, |m_x, m_xa| {
            let m = self.jet(&[(0, &self.m), (A, &m_a), (X, m_x), (X | A, m_xa)]);
            self.energy(&d, &m)
        })
    }

    /// `δ -> V`'s coefficient of `at` at `D + t_A δ + t_B δ'` and `M + t_X
    /// M_a`.
    fn response(&self, d: &[f64], dd: [&[f64]; 2], a: &[f64], at: usize) -> Vec<f64> {
        let d = self.jet(&[(0, d), (A, dd[0]), (B, dd[1])]);
        let m = self.jet(&[(0, &self.m), (X, &self.along(a))]);
        Self::matrix(&self.potential(&d, &m).0[at])
    }

    fn cubic_term(&self, d: &[f64], a: &[f64], b: &[f64]) -> CubicTerm {
        let (m_a, m_b) = (self.along(a), self.along(b));
        let still = vec![0.0; d.len()];
        let m_ab = self.embedded(&still, a, b).second;
        let at_d = self.jet(&[(0, d)]);
        let m = [(0, &self.m[..]), (A, &m_a), (B, &m_b), (A | B, &m_ab)];
        let second = Self::matrix(&self.potential(&at_d, &self.jet(&m)).0[A | B]);
        // `Σ G M_xab`, `G = ∂E/∂M = λ D M D M D`, and the rest by the jets.
        let g = self.potential(&self.jet(&[(0, &self.m)]), &at_d);
        let (with, without) = (
            self.embedded(&Self::matrix(&g.0[0]), a, b).third,
            self.embedded(&still, a, b).third,
        );
        let third = self.coordinates().map(|x| {
            let unit = self.unit(x);
            let m_xa = self.embedded(&still, &unit, a).second;
            let m_xb = self.embedded(&still, &unit, b).second;
            let x_parts = [(X, &self.first[x][..]), (X | A, &m_xa), (X | B, &m_xb)];
            let m = self.jet(&[&m[..], &x_parts].concat());
            self.energy(&at_d, &m) + with[x] - without[x]
        });
        CubicTerm {
            third: third.collect(),
            potentials: self.potentials(d),
            second,
        }
    }

    fn cubic_hook<'a>(&'a self, d: &'a [f64]) -> CubicHook<'a> {
        let zero = vec![0.0; self.first.len()];
        let still = vec![0.0; d.len()];
        let (also_zero, also_still) = (zero.clone(), still.clone());
        CubicHook {
            term: Box::new(|d, a, b| self.cubic_term(d, a, b)),
            potential_gradient: Box::new(|dd, a| self.potential_gradient(d, dd, a)),
            kernel: Some(CubicKernel {
                response: Box::new(move |dd| self.response(d, [dd, &still], &zero, A)),
                second: Box::new(move |dd, other| self.response(d, [dd, other], &also_zero, A | B)),
                derivative: Box::new(move |dd, a| self.response(d, [dd, &also_still], a, A | X)),
                gradient: Box::new(|dd, other| {
                    let d = self.jet(&[(0, d), (A, dd), (B, other)]);
                    let each = self
                        .first
                        .iter()
                        .map(|m_x| self.energy(&d, &self.jet(&[(0, &self.m), (X, m_x)])));
                    each.collect()
                }),
            }),
        }
    }
}

#[test]
fn a_moving_cubic_term_reaches_the_cubic_by_every_part() {
    let (test, a, b, charges) = hooked();
    let in_the_term = |test: &TestMolecule| {
        let toy = MovingCubic::new(test, &charges);
        let scf = converged(test, 1.0, Some(&mut |d: &[f64]| toy.hook(d)));
        (toy, scf)
    };
    let (toy, scf) = in_the_term(&test);
    let got = cubic(&test, &scf, &a, &b, Some(toy.cubic_hook(&scf.density)));
    let plain = cubic(&test, &scf, &a, &b, None);
    check_hooked("cubic", &test, &a, [&got, &plain], |test| {
        let (toy, scf) = in_the_term(test);
        // `E_xy` a column at a time: `Σ D V_xy = 3 E_xy`, `V`'s second
        // derivatives alone.
        let column = |d: &[f64], y: usize| -> Vec<f64> {
            let third = toy.potential_gradient(d, d, &toy.unit(y));
            third.iter().map(|x| x / 3.0).collect()
        };
        let mut term = |d: &[f64]| HessianTerm {
            second: toy.coordinates().flat_map(|y| column(d, y)).collect(),
            potentials: toy.potentials(d),
        };
        let still = vec![0.0; scf.density.len()];
        let mut kernel = |dd: &[f64]| toy.response(&scf.density, [dd, &still], &[0.0; 9], A);
        let hook = HessianHook {
            term: &mut term,
            kernel: Some(&mut kernel),
        };
        times(&hessian(test, &scf, hook), &b)
    });
}
