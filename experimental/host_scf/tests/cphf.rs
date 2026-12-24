//! `fb_host_scf::cphf` (#5663): the coupled-perturbed solver and the
//! polarizability, by four checks.
//!
//! - **(c) The product is symmetric**: `⟨a, H b⟩ = ⟨b, H a⟩` at seeded
//!   random occupied-virtual vectors, 1e-10 relative, without a kernel (the
//!   plain SCF), with the overlap toy's `λ S δD S` (the SCF run with
//!   `hook::overlap_toy`), and with `hook::quadratic`'s `λ M δD M` in the
//!   seeded charges' potential (#5662's term that moves `D`); and with no
//!   hook at the exchange fractions x = 0 and 0.2 (#6046).
//! - **(a) The polarizability is the dipole's derivative**: against the
//!   central difference of `μ_k = −tr(D M_k)` under a finite field
//!   `core + E_l M_l` (step h = 1e-3 a.u., the SCFs to 1e-10), every
//!   element within 1e-5 a.u. The difference is the five-point one,
//!   `(8 (μ(h) − μ(−h)) − (μ(2h) − μ(−2h))) / 12h`: the three-point one's
//!   error is `γ h² / 6`, and these molecules' second hyperpolarizabilities
//!   (to about 900 a.u., formaldehyde's) put it at 4e-5 to 1.5e-4, past
//!   the bar, scaling as h² (printed beside it); the five-point one's
//!   truncation is `h⁴`, and what remains is the SCFs' convergence. The same with the overlap toy in both (its kernel in
//!   the solver, its hook in the SCFs), and with the quadratic term. The
//!   toy shifts the occupied orbital energies by `2λ`, which its kernel
//!   cancels exactly; the quadratic term moves `D`. With each, the
//!   solution without the kernel misses the finite difference by far more
//!   than the bar, so the kernel's check bites. The same again with no hook
//!   at x = 0 and x = 0.2, a scaled-exchange Hartree-Fock: there the
//!   solution at the other of the two fractions is the one that must miss
//!   (at the whole exchange the product is not even positive definite at
//!   the x = 0 orbitals).
//! - **A right-hand side of the caller's**: `−C_virᵀ h¹ C_occ` formed here
//!   and given to `solve_right_hand_sides` returns `solve`'s `U`, `δD` and
//!   product counts bit for bit.
//! - **The golden**: the plain polarizability of every molecule against
//!   PySCF's DF-RHF one (`reference/cphf.py`), 1e-6 a.u. per element.

use std::time::Instant;

use faer::MatRef;
use fb_host_scf::cphf::{self, Kernel, dipole_matrices, polarizability, product};
use fb_host_scf::hook::{Embedding, Hook, overlap_toy, quadratic};
use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, Scf, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::v_potential_en::PointCharge;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SYMMETRY_BAR: f64 = 1e-10;
const FIELD_BAR: f64 = 1e-5;
const GOLDEN_BAR: f64 = 1e-6;
/// The finite field's step, a.u.
const FIELD_STEP: f64 = 1e-3;
/// The SCFs of the finite difference are converged to this.
const SCF_TOLERANCE: f64 = 1e-10;
/// #5662's strengths: the overlap toy's, and the quadratic term's in the
/// charges' potential over its largest element.
const OVERLAP_LAMBDA: f64 = 0.1;
const FIELD_LAMBDA: f64 = 0.05;
const SEED: u64 = 5663;

fn charges(golden: &serde_json::Value) -> Vec<PointCharge> {
    golden["charges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let p = c["position"].as_array().unwrap();
            PointCharge {
                position: [0, 1, 2].map(|k| p[k].as_f64().unwrap()),
                charge: c["charge"].as_f64().unwrap(),
            }
        })
        .collect()
}

/// The terms the checks run with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Term {
    Plain,
    OverlapToy,
    Quadratic,
    /// No hook, at this fraction of the exact exchange.
    Exchange(f64),
}

const TERMS: [Term; 5] = [
    Term::Plain,
    Term::OverlapToy,
    Term::Quadratic,
    Term::Exchange(0.0),
    Term::Exchange(0.2),
];

/// A molecule's set-up: its bases, `h`, and the term's `M` and `λ`.
struct Setup {
    test: TestMolecule,
    basis: fb_basis::BasisSet,
    aux: fb_basis::BasisSet,
    n: usize,
    core: Vec<f64>,
    kind: Term,
    /// `M` and `λ` of the term, `None` for the plain SCF.
    term: Option<(Vec<f64>, f64)>,
}

impl Setup {
    fn new(test: TestMolecule, term: Term) -> Setup {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let n = basis.nao_sphe() as usize;
        let core = core_hamiltonian(&basis, &test.molecule);
        let kind = term;
        let term = match term {
            Term::Plain | Term::Exchange(_) => None,
            Term::OverlapToy => Some((unpack_lower(n, &overlap(&basis)), OVERLAP_LAMBDA)),
            Term::Quadratic => {
                let golden = molecules::read_json(&format!("hook/{}.json", test.name)).unwrap();
                let embedding = Embedding::new(&basis, &test.molecule, &charges(&golden));
                let scale = embedding
                    .potential
                    .iter()
                    .fold(0.0_f64, |m, x| m.max(x.abs()));
                let m = embedding.potential.iter().map(|v| v / scale).collect();
                Some((m, FIELD_LAMBDA))
            }
        };
        Setup {
            test,
            basis,
            aux,
            n,
            core,
            kind,
            term,
        }
    }

    /// The SCF in `core + Σ field_l M_l`, the term through the hook.
    fn scf(&self, field: Option<(&[f64], f64)>) -> Scf {
        let core: Vec<f64> = match field {
            None => self.core.clone(),
            Some((m, e)) => self.core.iter().zip(m).map(|(h, m)| h + e * m).collect(),
        };
        let options = rhf::Options {
            tolerance: SCF_TOLERANCE,
            exchange: match self.kind {
                Term::Exchange(x) => x,
                _ => 1.0,
            },
            ..rhf::Options::default()
        };
        let (mol, basis, aux) = (&self.test.molecule, &self.basis, &self.aux);
        match &self.term {
            None => rhf(mol, basis, aux, &core, None, &options),
            Some((m, lambda)) if self.kind == Term::OverlapToy => {
                let mut hook = overlap_toy(m, self.n, *lambda);
                let hook: &mut Hook<'_> = &mut hook;
                rhf(mol, basis, aux, &core, Some(hook), &options)
            }
            Some((m, lambda)) => {
                let mut hook = quadratic(m, self.n, *lambda);
                let hook: &mut Hook<'_> = &mut hook;
                rhf(mol, basis, aux, &core, Some(hook), &options)
            }
        }
        .unwrap()
    }

    /// The term's response kernel, `λ M δD M`, or `None`.
    fn kernel(&self) -> Option<impl FnMut(&[f64]) -> Vec<f64> + '_> {
        self.term.as_ref().map(|(m, lambda)| {
            let mut q = quadratic(m, self.n, *lambda);
            move |d: &[f64]| q(d).0
        })
    }

    /// The polarizability at `scf`, with the term's kernel if `with_kernel`.
    fn alpha(&self, scf: &Scf, with_kernel: bool) -> [[f64; 3]; 3] {
        let options = cphf::Options::default();
        let mut kernel = self.kernel().filter(|_| with_kernel);
        let kernel = kernel.as_mut().map(|k| k as &mut Kernel<'_>);
        polarizability(scf, &self.basis, kernel, &options).unwrap()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest_difference(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    (0..9).fold(0.0_f64, |m, x| {
        m.max((a[x / 3][x % 3] - b[x / 3][x % 3]).abs())
    })
}

#[test]
fn the_product_is_symmetric() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    for term in TERMS {
        let mut worst = (0.0_f64, String::new());
        for test in molecules::all().unwrap() {
            let setup = Setup::new(test, term);
            let scf = setup.scf(None);
            let len = (scf.nmo() - scf.occupied) * scf.occupied;
            let mut random =
                || -> Vec<f64> { (0..len).map(|_| rng.random_range(-1.0..1.0)).collect() };
            let (a, b) = (random(), random());
            let mut kernel = setup.kernel();
            let mut apply = |u: &[f64]| {
                let kernel = kernel.as_mut().map(|k| k as &mut Kernel<'_>);
                product(&scf, u, kernel)
            };
            let (ha, hb) = (apply(&a), apply(&b));
            let (ahb, bha) = (dot(&a, &hb), dot(&b, &ha));
            let relative = (ahb - bha).abs() / ahb.abs().max(bha.abs());
            // The kernel is in the product: without it, H b moves.
            let plain = product(&scf, &b, None);
            let moved = plain
                .iter()
                .zip(&hb)
                .fold(0.0_f64, |m, (p, h)| m.max((p - h).abs()));
            println!(
                "{:?} {:13} ⟨a, Hb⟩ {ahb:+.12e}  relative asymmetry {relative:.1e}  \
                 |Hb − H₀b| {moved:.1e}",
                term, setup.test.name
            );
            assert!(
                relative <= SYMMETRY_BAR,
                "{term:?} {}: ⟨a, Hb⟩ − ⟨b, Ha⟩ is {relative:e} relative",
                setup.test.name
            );
            if setup.term.is_some() {
                assert!(moved > 1e-3, "{term:?}: the kernel moved H b by {moved:e}");
            }
            if relative > worst.0 {
                worst = (relative, setup.test.name.clone());
            }
        }
        println!("{term:?} largest asymmetry: {:.1e} ({})", worst.0, worst.1);
    }
}

/// `μ_k = −tr(D M_k)`, the electrons' dipole (the nuclei's is constant).
fn dipole(scf: &Scf, m: &[Vec<f64>; 3]) -> [f64; 3] {
    std::array::from_fn(|k| -dot(&scf.density, &m[k]))
}

#[test]
fn the_polarizability_is_the_dipoles_field_derivative() {
    for term in TERMS {
        let mut worst = (0.0_f64, String::new());
        for test in molecules::all().unwrap() {
            let start = Instant::now();
            let setup = Setup::new(test, term);
            let m = dipole_matrices(&setup.basis);
            let scf = setup.scf(None);
            let alpha = setup.alpha(&scf, true);
            let solved = start.elapsed().as_secs_f64();
            // μ at ±h and ±2h along each axis: the five-point central
            // difference at step h, and the three-point one beside it.
            let mut finite = [[0.0; 3]; 3];
            let mut three_point = [[0.0; 3]; 3];
            for l in 0..3 {
                let at = |e: f64| dipole(&setup.scf(Some((&m[l], e))), &m);
                let (p1, m1) = (at(FIELD_STEP), at(-FIELD_STEP));
                let (p2, m2) = (at(2.0 * FIELD_STEP), at(-2.0 * FIELD_STEP));
                for k in 0..3 {
                    three_point[k][l] = (p1[k] - m1[k]) / (2.0 * FIELD_STEP);
                    finite[k][l] = (8.0 * (p1[k] - m1[k]) - (p2[k] - m2[k])) / (12.0 * FIELD_STEP);
                }
            }
            let three_point_error = largest_difference(&alpha, &three_point);
            let error = largest_difference(&alpha, &finite);
            // The wrong response: the kernel left out, or the other fraction.
            let wrong = match term {
                Term::Plain => None,
                Term::OverlapToy | Term::Quadratic => Some(setup.alpha(&scf, false)),
                Term::Exchange(x) => {
                    let mut other = scf.clone();
                    other.exchange = 0.2 - x;
                    Some(setup.alpha(&other, false))
                }
            };
            let without = wrong.map(|alpha| largest_difference(&alpha, &finite));
            println!(
                "{:?} {:13} α diag {:.6} {:.6} {:.6}  |α − FD| {error:.1e}  \
                 (three-point {three_point_error:.1e})  the wrong response {}  \
                 CPHF {solved:.3} s, all {:.2} s",
                term,
                setup.test.name,
                alpha[0][0],
                alpha[1][1],
                alpha[2][2],
                without.map_or("—".to_string(), |w| format!("{w:.1e}")),
                start.elapsed().as_secs_f64()
            );
            assert!(
                error <= FIELD_BAR,
                "{term:?} {}: α is {error:e} a.u. off the finite difference",
                setup.test.name
            );
            if let Some(without) = without {
                assert!(
                    without > 1e2 * FIELD_BAR,
                    "{term:?} {}: the wrong response's α is only {without:e} off, so the \
                     check does not bite",
                    setup.test.name
                );
            }
            if error > worst.0 {
                worst = (error, setup.test.name.clone());
            }
        }
        println!("{term:?} largest |α − FD|: {:.1e} ({})", worst.0, worst.1);
    }
}

#[test]
fn the_polarizability_matches_pyscf() {
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let golden = molecules::read_json(&format!("cphf/{}.json", test.name)).unwrap();
        let want: [[f64; 3]; 3] = std::array::from_fn(|k| {
            std::array::from_fn(|l| golden["alpha"][k][l].as_f64().unwrap())
        });
        let setup = Setup::new(test, Term::Plain);
        let scf = setup.scf(None);
        let options = cphf::Options::default();
        let m = dipole_matrices(&setup.basis);
        let perturbations: Vec<&[f64]> = m.iter().map(Vec::as_slice).collect();
        let start = Instant::now();
        let response = cphf::solve(&scf, &perturbations, None, &options).unwrap();
        let time = start.elapsed().as_secs_f64();
        let alpha = setup.alpha(&scf, false);
        let error = largest_difference(&alpha, &want);
        println!(
            "{:13} α diag {:.6} {:.6} {:.6}  |α − golden| {error:.1e}  products {:?}  {time:.3} s",
            setup.test.name, alpha[0][0], alpha[1][1], alpha[2][2], response.iterations
        );
        assert!(
            error <= GOLDEN_BAR,
            "{}: α is {error:e} a.u. off PySCF's",
            setup.test.name
        );
        if error > worst.0 {
            worst = (error, setup.test.name.clone());
        }
    }
    println!("largest |α − golden|: {:.1e} ({})", worst.0, worst.1);
}

/// `−C_virᵀ h¹ C_occ` in the solver's own association, so that the two
/// entries start from the same bits.
#[test]
fn a_right_hand_side_of_the_callers_is_solves() {
    for term in [Term::Plain, Term::Quadratic, Term::Exchange(0.2)] {
        for test in molecules::all().unwrap() {
            let setup = Setup::new(test, term);
            let scf = setup.scf(None);
            let (n, nocc) = (setup.n, scf.occupied);
            let c = MatRef::from_column_major_slice(&scf.c, n, scf.nmo());
            let (occ, vir) = c.split_at_col(nocc);
            let dipoles = dipole_matrices(&setup.basis);
            let right: Vec<Vec<f64>> = dipoles
                .iter()
                .map(|h| {
                    let h = MatRef::from_column_major_slice(h, n, n);
                    let b = vir.transpose() * h * occ;
                    (0..nocc)
                        .flat_map(|i| (0..vir.ncols()).map(move |a| (a, i)))
                        .map(|(a, i)| -b[(a, i)])
                        .collect()
                })
                .collect();
            let perturbations: Vec<&[f64]> = dipoles.iter().map(Vec::as_slice).collect();
            let right: Vec<&[f64]> = right.iter().map(Vec::as_slice).collect();
            let options = cphf::Options::default();
            let (mut one, mut two) = (setup.kernel(), setup.kernel());
            let one = one.as_mut().map(|k| k as &mut Kernel<'_>);
            let two = two.as_mut().map(|k| k as &mut Kernel<'_>);
            let want = cphf::solve(&scf, &perturbations, one, &options).unwrap();
            let got = cphf::solve_right_hand_sides(&scf, &right, two, &options).unwrap();
            let bits = |v: &[Vec<f64>]| -> Vec<Vec<u64>> {
                v.iter()
                    .map(|v| v.iter().map(|x| x.to_bits()).collect())
                    .collect()
            };
            let name = &setup.test.name;
            assert_eq!(bits(&got.solutions), bits(&want.solutions), "{name}");
            assert_eq!(bits(&got.densities), bits(&want.densities), "{name}");
            assert_eq!(got.iterations, want.iterations, "{name}");
        }
    }
}

#[test]
fn a_held_solver_is_an_error() {
    let test = molecules::load("water").unwrap();
    let setup = Setup::new(test, Term::Plain);
    let scf = setup.scf(None);
    let options = cphf::Options {
        max_iterations: 2,
        ..cphf::Options::default()
    };
    let result = polarizability(&scf, &setup.basis, None, &options);
    assert!(result.is_err(), "two products converged");
}
