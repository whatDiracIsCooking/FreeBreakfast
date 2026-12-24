//! What the tests of the fitted two-electron energy's derivatives share: a
//! molecule at a seeded random density, the gradient's two-electron terms
//! there, and the rounding of what is differenced, bounded before anything
//! is run.

#![allow(
    dead_code,
    reason = "each test of the derivatives uses its own part of this"
)]

use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_host_scf::jk::Fit;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::Scf;
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::three_center::pair_count;
use fb_integrals_host::df_metric::metric;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::three_center_common::{inputs, tensor};

/// A molecule in its sets at a seeded random symmetric density.
pub struct Case {
    pub test: TestMolecule,
    pub basis: BasisSet,
    pub aux: BasisSet,
    pub fit: Fit,
    pub density: Vec<f64>,
}

pub fn case(name: &str, seed: u64) -> Case {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (density, _, _) = inputs(&mut rng, basis.nao_sphe() as usize, 0);
    let fit = Fit::new(&basis, &aux).unwrap();
    Case {
        test,
        basis,
        aux,
        fit,
        density,
    }
}

/// The gradient's Coulomb and exchange terms, one after the other, at
/// `test`'s geometry with the fit built there: `rhf_gradient`'s of an `Scf`
/// that holds `density`, whose other fields reach neither.
pub fn gradient_terms(test: &TestMolecule, density: &[f64], exchange: f64) -> Vec<f64> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let scf = Scf {
        energy: 0.0,
        c: Vec::new(),
        orbital_energies: Vec::new(),
        density: density.to_vec(),
        fock: vec![0.0; density.len()],
        occupied: 0,
        iterations: 0,
        exchange,
        fit: Fit::new(&basis, &aux).unwrap(),
        long_range: None,
    };
    let terms = rhf_gradient(&test.molecule, &basis, &aux, &scf, None).terms;
    [&terms[3][..], &terms[4][..]].concat()
}

/// The sizes the roundings of a fitted quantity are bounded by, each the
/// root of a sum of squares: every element of `A = (P|μν)` is off by a
/// fixed fraction of itself and every one of `M = (P|Q)` by that of
/// `sqrt(M_PP M_QQ)` (a Cholesky solve's backward error), with random
/// signs, and `Aᵀ M⁻¹ A` moves by `δAᵀ C + Cᵀ δA − Cᵀ δM C`.
pub struct Sizes {
    n: usize,
    naux: usize,
    /// `A²`, `C²`, element by element, in the tensor's layout.
    a2: Vec<f64>,
    c2: Vec<f64>,
    /// `D²`, element by element.
    d2: Vec<f64>,
    /// `M_PP`.
    m: Vec<f64>,
    /// `Σ_λσ (A_P,λσ D_λσ)²`.
    s: Vec<f64>,
    /// `c_P²`, `c = C·D`.
    fitted2: Vec<f64>,
}

impl Sizes {
    pub fn new(case: &Case) -> Sizes {
        let (n, naux) = (case.fit.nao(), case.fit.naux());
        let square = |x: Vec<f64>| -> Vec<f64> { x.iter().map(|x| x * x).collect() };
        let a = tensor(&case.basis, &case.aux);
        let c = case.fit.fitting_coefficients();
        let packed = metric(&case.aux);
        let (mut s, mut fitted) = (vec![0.0; naux], vec![0.0; naux]);
        for mu in 0..n {
            for nu in 0..n {
                let k = lower_index(mu.max(nu), mu.min(nu)) * naux;
                let d = case.density[mu + n * nu];
                for p in 0..naux {
                    s[p] += (a[k + p] * d).powi(2);
                    fitted[p] += c[k + p] * d;
                }
            }
        }
        Sizes {
            n,
            naux,
            a2: square(a),
            c2: square(c),
            d2: square(case.density.clone()),
            m: (0..naux).map(|p| packed[lower_index(p, p)]).collect(),
            s,
            fitted2: square(fitted),
        }
    }

    /// The largest of J's elements' sizes: `Σ_P C (δA·D)`, `Σ_P δA c` and
    /// `Σ_PQ C δM c`.
    pub fn coulomb(&self) -> f64 {
        let t = self.metric_size();
        (0..pair_count(self.n))
            .map(|k| {
                (0..self.naux)
                    .map(|p| {
                        let (a2, c2) = (self.a2[k * self.naux + p], self.c2[k * self.naux + p]);
                        c2 * self.s[p] + a2 * self.fitted2[p] + c2 * self.m[p] * t
                    })
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
            .sqrt()
    }

    /// The largest of K's: `Σ_P C D δA`, its transpose and
    /// `Σ_PQ C_P D C_Q δM_PQ`.
    pub fn exchange(&self) -> f64 {
        let n = self.n;
        let terms = self.exchange_squares();
        (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| terms[0][i + n * j] + terms[0][j + n * i] + terms[1][i + n * j])
            .fold(0.0, f64::max)
            .sqrt()
    }

    /// `½ tr(D J)`'s size, `‖(A·D) c‖` and `½ ‖c M c‖`: of the energy the
    /// Coulomb part differentiates.
    pub fn coulomb_energy(&self) -> f64 {
        let three: f64 = self.s.iter().zip(&self.fitted2).map(|(s, c)| s * c).sum();
        (three + 0.25 * self.metric_size().powi(2)).sqrt()
    }

    /// `(x/4) tr(D K)`'s at the fraction `x`.
    pub fn exchange_energy(&self, x: f64) -> f64 {
        let n = self.n;
        let [three, metric] = self.exchange_squares();
        // `tr(D C D δA)` and `tr(D C D C) δM`, each `D` squared.
        let trace = |m: &[f64]| -> f64 { (0..n * n).map(|at| self.d2[at] * m[at]).sum() };
        0.25 * x * (4.0 * trace(&three) + trace(&metric)).sqrt()
    }

    /// `Σ_P M_PP c_P²`.
    fn metric_size(&self) -> f64 {
        self.m.iter().zip(&self.fitted2).map(|(m, c)| m * c).sum()
    }

    /// `Σ_P C_P² D² A_P²` and `U D² U`, `U = Σ_P M_PP C_P²`, the squares
    /// element by element and the products of matrices.
    fn exchange_squares(&self) -> [Vec<f64>; 2] {
        let (n, naux) = (self.n, self.naux);
        let k = |i: usize, j: usize| lower_index(i.max(j), i.min(j)) * naux;
        let mut three = vec![0.0; n * n];
        let mut u = vec![0.0; n * n];
        for p in 0..naux {
            let slice =
                |x: &[f64]| -> Vec<f64> { (0..n * n).map(|at| x[k(at % n, at / n) + p]).collect() };
            let (a, c) = (slice(&self.a2), slice(&self.c2));
            let cda = product(&product(&c, &self.d2, n), &a, n);
            for at in 0..n * n {
                three[at] += cda[at];
                u[at] += self.m[p] * c[at];
            }
        }
        [three, product(&product(&u, &self.d2, n), &u, n)]
    }
}

/// The product of two column-major `n × n` matrices.
fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for (out, b) in out.chunks_exact_mut(n).zip(b.chunks_exact(n)) {
        for (a, b) in a.chunks_exact(n).zip(b) {
            for (o, a) in out.iter_mut().zip(a) {
                *o += a * b;
            }
        }
    }
    out
}
