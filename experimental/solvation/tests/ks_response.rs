//! `fb_solvation::ks_response` (#6407): `lda,vwn`, `pbe,pbe` and B3LYP on
//! the level-1 SSF grid, IEF-PCM in water, the solvent's response at the
//! static ε and at the optical 1.78.
//!
//! - **(c)** `⟨a, K b⟩ = ⟨b, K a⟩` of the summed kernel at seeded random
//!   symmetric pairs: 1e-10 relative;
//! - **(a)** the kernel against the five-point difference of `ks::term`'s
//!   matrix along a seeded random δD: 1e-7 relative;
//! - `optical`'s kernel against `nonequilibrium::vertical`'s Fock term, whose
//!   slow charges are frozen: 1e-10 relative;
//! - the polarizabilities at converged SCFs against PySCF's
//!   (`reference/ks_response.py`) and against the five-point difference of
//!   the dipole in a finite field, the slow charges the field-free ones' for
//!   the optical one: 1e-5 a.u.

use fb_grid::ao::Ao;
use fb_grid::ks::vxc;
use fb_grid::ks_kernel::KsKernel;
use fb_grid::ks_scf::{self, Rks};
use fb_grid::xc::Functional;
use fb_host_scf::cphf::{self, dipole_matrices};
use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian, rhf};
use fb_solvation::energy::Pcm;
use fb_solvation::ks::{solvated_rks, term};
use fb_solvation::ks_response::{kernel, optical, polarizability};
use fb_solvation::matrices::Method;
use fb_solvation::nonequilibrium::Nonequilibrium;
use fb_solvation::reference;
use fb_solvation::response;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SYMMETRY_BAR: f64 = 1e-10;
const DERIVATIVE_BAR: f64 = 1e-7;
const BAR: f64 = 1e-5;
const LEVEL: usize = 1;
/// The solvent's, `reference/ks_response.py`'s.
const OPTICAL: f64 = 1.78;
/// The density's step along δD, whose elements are in [−1, 1].
const STEP: f64 = 1e-3;
/// The field's step, a.u.
const FIELD: f64 = 1e-3;
/// Every SCF's residual in the finite fields.
const TOLERANCE: f64 = 1e-11;

const FUNCTIONALS: [(&str, Functional); 3] = [
    ("lda_vwn", Functional::SlaterVwn5),
    ("pbe", Functional::Pbe),
    ("b3lyp", Functional::B3lyp),
];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The largest `|a_i − b_i|` over the largest `|b_i|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    largest(a.iter().zip(b).map(|(a, b)| a - b)) / largest(b.iter().copied())
}

fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (x[k] + x[k / n + n * (k % n)]))
        .collect()
}

/// The five-point derivative at 0 of `f`, `step` its unit.
fn five_point(f: impl Fn(f64) -> Vec<f64>, step: f64) -> Vec<f64> {
    let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| f(t * step));
    (0..p1.len())
        .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * step))
        .collect()
}

/// The three SCFs of molecule `name`, and the two cavities.
fn converged(name: &str, tolerance: f64) -> (Vec<Rks>, [(&'static str, Pcm); 2]) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let solvents = reference::solvents().unwrap();
    let epsilon = solvents.iter().find(|s| s.name == "water").unwrap().epsilon;
    let (molecule, surface) = (&test.molecule, Options::default());
    let pcm = Pcm::new(molecule, &basis, Method::IefPcm, epsilon, &surface).unwrap();
    let options = rhf::Options {
        tolerance,
        ..rhf::Options::default()
    };
    let scfs = FUNCTIONALS.map(|(_, functional)| {
        let got = solvated_rks(molecule, &basis, &aux, LEVEL, functional, &pcm, &options);
        got.unwrap().rks
    });
    let fast = optical(&pcm, OPTICAL);
    (scfs.into(), [("static", pcm), ("optical", fast)])
}

/// At `D = C Cᵀ`, C `nao × 2 nao`, positive definite so that ρ is positive
/// at every displaced density.
#[test]
fn the_kernel_is_symmetric_and_the_fock_terms_derivative() {
    let mut rng = ChaCha8Rng::seed_from_u64(6407);
    for name in ["water", "formaldehyde", "h2s"] {
        // The SCFs are not read, only their grid.
        let (scfs, pcms) = converged(name, 1e-6);
        let (grid, basis) = (&scfs[0].grid, &scfs[0].basis);
        let (ao, n) = (Ao::new(basis), basis.nao_sphe() as usize);
        let c: Vec<f64> = (0..2 * n * n)
            .map(|_| rng.random_range(-1.0..1.0) / (2.0 * n as f64).sqrt())
            .collect();
        let element =
            |i: usize, j: usize| -> f64 { (0..2 * n).map(|k| c[i + n * k] * c[j + n * k]).sum() };
        let d: Vec<f64> = (0..n * n).map(|at| element(at % n, at / n)).collect();
        let (a, b) = (symmetric(&mut rng, n), symmetric(&mut rng, n));
        let moved = |t: f64| -> Vec<f64> { d.iter().zip(&a).map(|(d, a)| d + t * a).collect() };
        for (key, functional) in FUNCTIONALS {
            let xc = KsKernel::new(grid, &ao, &d, functional);
            for (regime, pcm) in &pcms {
                let (ka, kb) = (kernel(&xc, pcm, &a), kernel(&xc, pcm, &b));
                let (left, right) = (dot(&a, &kb), dot(&b, &ka));
                let symmetry = ((left - right) / left).abs();
                let at = |t: f64| term(grid, &ao, functional, pcm, &moved(t)).unwrap().matrix;
                let derivative = relative(&ka, &five_point(at, STEP));
                let solvent = relative(&xc.apply(&a), &ka);
                println!(
                    "{name:13} {key:8} {regime:8} symmetry {symmetry:.1e}  derivative \
                     {derivative:.1e}  the solvent's share {solvent:.2}"
                );
                assert!(symmetry <= SYMMETRY_BAR, "{name} {key}: {symmetry:e}");
                assert!(derivative <= DERIVATIVE_BAR, "{name} {key}: {derivative:e}");
                assert!(solvent > 1e4 * DERIVATIVE_BAR, "the check does not bite");
            }
        }
        let [(_, pcm), (_, fast)] = &pcms;
        let split = Nonequilibrium::new(pcm, OPTICAL);
        let (there, here) = (split.vertical(&d, &moved(1.0)).0, split.vertical(&d, &d).0);
        let change: Vec<f64> = there.iter().zip(&here).map(|(t, h)| t - h).collect();
        let error = relative(&response::kernel(fast, &a), &change);
        println!("{name:13} the optical kernel against `vertical`'s {error:.1e}");
        assert!(error <= SYMMETRY_BAR, "{name}: {error:e}");
    }
}

/// The electrons' dipole of `rks`'s SCF redone in the field `t` along
/// `field`'s dipole matrix, the solvent the static `pcm`'s or, given
/// `split`, its slow charges frozen at `rks`'s density.
fn dipole(
    rks: &Rks,
    pcm: &Pcm,
    split: Option<&Nonequilibrium<'_>>,
    moments: &[Vec<f64>; 3],
    field: &[f64],
    t: f64,
) -> Vec<f64> {
    let ao = Ao::new(&rks.basis);
    let core = core_hamiltonian(&rks.basis, &rks.molecule);
    let core: Vec<f64> = core.iter().zip(field).map(|(h, m)| h + t * m).collect();
    let mut hook = |d: &[f64]| {
        let xc = vxc(&rks.grid, &ao, d, rks.functional).unwrap();
        let (mut f, g) =
            split.map_or_else(|| pcm.term(d), |split| split.vertical(&rks.scf.density, d));
        f.iter_mut().zip(&xc.matrix).for_each(|(f, v)| *f += v);
        (f, xc.exc + g)
    };
    let options = rhf::Options {
        tolerance: TOLERANCE,
        exchange: rks.functional.exact_exchange(),
        ..rhf::Options::default()
    };
    let (molecule, basis, aux) = (&rks.molecule, &rks.basis, &rks.aux);
    let scf = rhf(molecule, basis, aux, &core, Some(&mut hook), &options).unwrap();
    moments.iter().map(|m| -dot(&scf.density, m)).collect()
}

fn the_polarizability(name: &str) {
    let golden = reference::read_json(&format!("ks_response/{name}.json")).unwrap();
    let (scfs, pcms) = converged(name, TOLERANCE);
    let moments = dipole_matrices(&scfs[0].basis);
    let split = Nonequilibrium::new(&pcms[0].1, OPTICAL);
    let options = cphf::Options::default();
    for ((key, _), rks) in FUNCTIONALS.iter().zip(&scfs) {
        let frozen = ks_scf::polarizability(rks, &options).unwrap();
        for (regime, pcm) in &pcms {
            let alpha = polarizability(rks, pcm, &options).unwrap();
            let golden = &golden[*key][*regime];
            let pyscf = largest(
                (0..9).map(|i| alpha[i / 3][i % 3] - golden[i / 3][i % 3].as_f64().unwrap()),
            );
            let split = (*regime == "optical").then_some(&split);
            let difference = largest((0..3).flat_map(|l| {
                let at = |t: f64| dipole(rks, &pcms[0].1, split, &moments, &moments[l], t);
                let column = five_point(at, FIELD);
                [0, 1, 2].map(|k| alpha[k][l] - column[k])
            }));
            let mean = |a: &[[f64; 3]; 3]| (a[0][0] + a[1][1] + a[2][2]) / 3.0;
            println!(
                "{name:13} {key:8} {regime:8} α {:.4}, the solvent frozen {:.4}  PySCF {pyscf:.1e}  \
                 difference {difference:.1e}",
                mean(&alpha),
                mean(&frozen)
            );
            assert!(pyscf <= BAR, "{name} {key} {regime}, PySCF: {pyscf:e}");
            assert!(difference <= BAR, "{name} {key} {regime}: {difference:e}");
        }
    }
}

#[test]
fn the_polarizability_water() {
    the_polarizability("water");
}

#[test]
fn the_polarizability_formaldehyde() {
    the_polarizability("formaldehyde");
}

#[test]
fn the_polarizability_h2s() {
    the_polarizability("h2s");
}
