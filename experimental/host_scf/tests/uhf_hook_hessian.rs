//! The unrestricted hook's terms of the Hessian (#6282), at SCFs converged to
//! 1e-10. Triplet methylene, each matrix against the five-point difference of
//! `uhf_gradient` with the same term as its hook, 1e-3 bohr a step, every
//! displaced point its own SCF: 1e-6 hartree/bohr², and symmetric to 1e-7,
//! first order in the response's residual of 1e-8:
//!
//! - **point charges seen by the α electrons (and the nuclei) alone**
//!   (`hook::embedding_hessian` at `D_α`): a term that moves with the nuclei,
//!   differently for each spin, and has no kernel;
//! - **`(λ/2) tr(m M m M)` of `m = D_α − D_β` in a fixed `M`**: no nuclear
//!   derivative at all, so its whole effect past the SCF's is its kernel's,
//!   which couples the spins.
//!
//! A term of the total density, the charges' field and `hook::quadratic`
//! together, so a second derivative, a potential and a kernel at once:
//!
//! - on methylene, `UhfHessianHook::Total` against the same term written as a
//!   `Spin` one, bit by bit: the two build the same sums;
//! - on water, `Total` against `rhf_hessian` with the same `HessianHook`,
//!   1e-7, `tests/uhf_hessian.rs`' closed-shell bar.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod hessian_common;

use common::{distance, largest};
use faer::Mat;
use fb_host_scf::cphf;
use fb_host_scf::hook::{
    Embedding, HessianHook, HessianTerm, SpinHessianHook, SpinHessianTerm, UhfGradientHook,
    UhfHessianHook, UhfHook, embedding_gradient, embedding_hessian, quadratic,
};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::rhf_hessian::{NuclearHessian, rhf_hessian};
use fb_host_scf::uhf::{Uhf, uhf};
use fb_host_scf::uhf_gradient::uhf_gradient;
use fb_host_scf::uhf_hessian::uhf_hessian;
use fb_integrals_host::df_hessian::symmetrize;
use fb_integrals_host::v_potential_en::PointCharge;
use hessian_common::difference;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BAR: f64 = 1e-6;
const SYMMETRY_BAR: f64 = 1e-7;
const SINGLET_BAR: f64 = 1e-7;
/// `tests/uhf.rs`' strength of the spin term.
const LAMBDA: f64 = 0.2;
/// `tests/hook_hessian.rs`' strength of the total density's.
const TOTAL_LAMBDA: f64 = 0.05;
const SEED: u64 = 6282;

fn options() -> Options {
    Options {
        tolerance: 1e-10,
        ..Options::default()
    }
}

/// The charges of a golden's list.
fn charges(golden: &serde_json::Value) -> Vec<PointCharge> {
    let charges = golden.as_array().unwrap().iter();
    charges
        .map(|c| PointCharge {
            position: [0, 1, 2].map(|k| c["position"][k].as_f64().unwrap()),
            charge: c["charge"].as_f64().unwrap(),
        })
        .collect()
}

/// Triplet methylene, and the charges `reference/uhf.py` embeds it in.
fn methylene() -> (TestMolecule, Vec<PointCharge>) {
    let test = molecules::load("methylene").unwrap();
    assert_eq!(test.molecule.multiplicity(), 3);
    let golden = molecules::read_json("uhf/methylene.json").unwrap();
    (test, charges(&golden["embedded"]["charges"]))
}

fn nao(test: &TestMolecule) -> usize {
    test.basis().unwrap().nao_sphe() as usize
}

fn converged(test: &TestMolecule, hook: UhfHook<'_>) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    uhf(&test.molecule, &basis, &aux, &core, Some(hook), &options()).unwrap()
}

fn gradient(test: &TestMolecule, scf: &Uhf, hook: Option<UhfGradientHook<'_>>) -> Vec<f64> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    uhf_gradient(&test.molecule, &basis, &aux, scf, hook).total
}

fn hessian(test: &TestMolecule, scf: &Uhf, hook: UhfHessianHook<'_>) -> NuclearHessian {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = cphf::Options::default();
    uhf_hessian(&test.molecule, &basis, &aux, scf, Some(hook), &options).unwrap()
}

/// Holds `got` to the difference `want` and to its own transpose.
fn check(name: &str, got: &[f64], want: &[f64]) {
    let error = distance(got, want);
    let asymmetry = symmetrize(&mut got.to_vec(), got.len().isqrt());
    println!(
        "{name}  |H|∞ {:.6}  difference {error:.1e}  asymmetry {asymmetry:.1e}",
        largest(got.iter().copied())
    );
    assert!(error <= BAR, "{name}: {error:e}");
    assert!(asymmetry <= SYMMETRY_BAR, "{name}: {asymmetry:e}");
}

/// The two spins see different terms, so the densities in the wrong order, or
/// `∂V_α` in both spins' equations, is another matrix.
#[test]
fn a_field_on_one_spin_matches_the_difference() {
    let (test, charges) = methylene();
    let embedded = |test: &TestMolecule| {
        let embedding = Embedding::new(&test.basis().unwrap(), &test.molecule, &charges);
        let mut field = embedding.hook();
        converged(
            test,
            UhfHook::Spin(&mut |da: &[f64], db: &[f64]| {
                let (v, energy) = field(da);
                (v, vec![0.0; db.len()], energy)
            }),
        )
    };
    let scf = embedded(&test);
    let mut calls = 0;
    let mut term = |da: &[f64], db: &[f64]| {
        calls += 1;
        assert_eq!(da, scf.alpha.density, "the first is the converged D_α");
        assert_eq!(db, scf.beta.density, "the second is the converged D_β");
        let basis = test.basis().unwrap();
        let HessianTerm { second, potentials } =
            embedding_hessian(&basis, &test.molecule, &charges, da);
        let none = vec![vec![0.0; db.len()]; potentials.len()];
        SpinHessianTerm {
            second,
            potentials: [potentials, none],
        }
    };
    let hook = UhfHessianHook::Spin(SpinHessianHook {
        term: &mut term,
        kernel: None,
    });
    let got = hessian(&test, &scf, hook);
    assert_eq!(calls, 1);

    let want = difference(&test, |test| {
        let basis = test.basis().unwrap();
        let mut hook =
            |da: &[f64], _: &[f64]| embedding_gradient(&basis, &test.molecule, &charges, da);
        let hook = UhfGradientHook::Spin(&mut hook);
        gradient(test, &embedded(test), Some(hook))
    });
    println!("of the hook {:.6}", largest(got.hook.unwrap()));
    check("alpha-embedded methylene", &got.total, &want);
}

/// `E = (λ/2) tr(m M m M)` of `m = D_α − D_β`: `V_α = λ M m M = −V_β`.
fn spin_term(m: &[f64]) -> impl FnMut(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>, f64) + '_ {
    let mut term = quadratic(m, m.len().isqrt(), LAMBDA);
    move |da, db| {
        let spin: Vec<f64> = da.iter().zip(db).map(|(a, b)| a - b).collect();
        let (va, energy) = term(&spin);
        let vb = va.iter().map(|v| -v).collect();
        (va, vb, energy)
    }
}

/// `R Rᵀ / n` of a seeded `R`, one matrix for every geometry: positive
/// semidefinite, as `tests/uhf.rs`' is and for its reason.
fn fixed_matrix(n: usize) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let r = Mat::from_fn(n, n, |_, _| rng.random_range(-1.0..1.0));
    let m = &r * r.transpose() * (1.0 / n as f64);
    m.col_iter().flat_map(|c| c.iter().copied()).collect()
}

/// The same matrix with the kernel left out is off by more than the bar, so
/// the check sees the kernel.
#[test]
fn a_spin_quadratic_term_reaches_the_hessian_by_its_kernel() {
    let (test, _) = methylene();
    let m = fixed_matrix(nao(&test));
    let in_the_term = |test: &TestMolecule| {
        let mut term = spin_term(&m);
        converged(test, UhfHook::Spin(&mut term))
    };
    let scf = in_the_term(&test);
    let n3 = 3 * test.molecule.atoms().len();
    let mut still = |da: &[f64], _: &[f64]| SpinHessianTerm {
        second: vec![0.0; n3 * n3],
        potentials: [0, 1].map(|_| vec![vec![0.0; da.len()]; n3]),
    };
    // Linear in the densities: its response is its own matrices.
    let mut term = spin_term(&m);
    let mut kernel = |da: &[f64], db: &[f64]| {
        let (va, vb, _) = term(da, db);
        (va, vb)
    };
    let hook = UhfHessianHook::Spin(SpinHessianHook {
        term: &mut still,
        kernel: Some(&mut kernel),
    });
    let got = hessian(&test, &scf, hook).total;
    let hook = UhfHessianHook::Spin(SpinHessianHook {
        term: &mut still,
        kernel: None,
    });
    let without = hessian(&test, &scf, hook).total;

    let want = difference(&test, |test| gradient(test, &in_the_term(test), None));
    let missing = distance(&without, &want);
    println!("without the kernel {missing:.1e}");
    check("spin-quadratic methylene", &got, &want);
    assert!(missing > BAR, "the kernel is worth {missing:e} alone");
}

/// The charges' field and `quadratic` in their potential at `test`'s own
/// geometry, one term of the total density.
struct TotalTerm {
    charges: Vec<PointCharge>,
    field: Embedding,
    n: usize,
}

impl TotalTerm {
    fn new(test: &TestMolecule, charges: Vec<PointCharge>) -> TotalTerm {
        TotalTerm {
            field: Embedding::new(&test.basis().unwrap(), &test.molecule, &charges),
            charges,
            n: nao(test),
        }
    }

    fn quadratic(&self) -> impl FnMut(&[f64]) -> (Vec<f64>, f64) + '_ {
        quadratic(&self.field.potential, self.n, TOTAL_LAMBDA)
    }

    fn hook(&self) -> impl FnMut(&[f64]) -> (Vec<f64>, f64) + '_ {
        let (mut field, mut quadratic) = (self.field.hook(), self.quadratic());
        move |d| {
            let ((mut v, e), (w, f)) = (field(d), quadratic(d));
            v.iter_mut().zip(&w).for_each(|(v, w)| *v += w);
            (v, e + f)
        }
    }

    /// The field's parts: `M` is held where it is, so the quadratic term has
    /// none.
    fn parts(&self, test: &TestMolecule, d: &[f64]) -> HessianTerm {
        embedding_hessian(&test.basis().unwrap(), &test.molecule, &self.charges, d)
    }

    fn kernel(&self) -> impl FnMut(&[f64]) -> Vec<f64> + '_ {
        let mut quadratic = self.quadratic();
        move |d| quadratic(d).0
    }
}

fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

#[test]
fn a_total_term_is_the_spin_term_it_is() {
    let (test, charges) = methylene();
    let total = TotalTerm::new(&test, charges);
    let scf = converged(&test, UhfHook::Total(&mut total.hook()));

    let mut term = |d: &[f64]| total.parts(&test, d);
    let mut kernel = total.kernel();
    let hook = HessianHook {
        term: &mut term,
        kernel: Some(&mut kernel),
    };
    let got = hessian(&test, &scf, UhfHessianHook::Total(hook));

    let mut term = |da: &[f64], db: &[f64]| {
        let HessianTerm { second, potentials } = total.parts(&test, &sum(da, db));
        SpinHessianTerm {
            second,
            potentials: [potentials.clone(), potentials],
        }
    };
    let mut response = total.kernel();
    let mut kernel = |da: &[f64], db: &[f64]| {
        let v = response(&sum(da, db));
        (v.clone(), v)
    };
    let hook = SpinHessianHook {
        term: &mut term,
        kernel: Some(&mut kernel),
    };
    let want = hessian(&test, &scf, UhfHessianHook::Spin(hook));
    assert_eq!(got, want);
}

#[test]
fn a_singlets_total_term_is_the_restricted_hook() {
    let test = molecules::load("water").unwrap();
    let golden = molecules::read_json("hook/water.json").unwrap();
    let total = TotalTerm::new(&test, charges(&golden["charges"]));
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let mut hook = total.hook();
    let scf = rhf(
        &test.molecule,
        &basis,
        &aux,
        &core,
        Some(&mut hook),
        &options(),
    )
    .unwrap();
    let mut term = |d: &[f64]| total.parts(&test, d);
    let mut kernel = total.kernel();
    let hook = HessianHook {
        term: &mut term,
        kernel: Some(&mut kernel),
    };
    let options = cphf::Options::default();
    let want = rhf_hessian(&test.molecule, &basis, &aux, &scf, Some(hook), &options).unwrap();

    let scf = converged(&test, UhfHook::Total(&mut total.hook()));
    let mut term = |d: &[f64]| total.parts(&test, d);
    let mut kernel = total.kernel();
    let hook = HessianHook {
        term: &mut term,
        kernel: Some(&mut kernel),
    };
    let got = hessian(&test, &scf, UhfHessianHook::Total(hook));
    let error = distance(&got.total, &want.total);
    println!("singlet water, a total term  {error:.1e}");
    assert!(error <= SINGLET_BAR, "{error:e}");
}
