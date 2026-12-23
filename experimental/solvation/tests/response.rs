//! `fb_solvation::response` (#5674), every molecule, method and solvent.
//!
//! - **(c)** `⟨a, K b⟩ = ⟨b, K a⟩` at seeded random symmetric pairs: 1e-10
//!   relative. The control: with the charges `K⁻¹ R v` alone, IEF-PCM's and
//!   SS(V)PE's kernels miss it by a hundred times the bar.
//! - **(a)** Against the central difference of `Pcm::term`'s Fock matrix
//!   along a seeded random `δD`: the term is linear in `D`, so step 1 is
//!   exact, 1e-11 relative.
//! - The polarizability of the converged solvated DF-RHF, the kernel handed
//!   to `fb_host_scf::cphf`, against PySCF's: 1e-6 a.u., host_scf's `cphf`
//!   bar. Without the kernel it misses by far more.

use fb_host_scf::cphf::{self, polarizability};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::response::kernel;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const SYMMETRY_BAR: f64 = 1e-10;
const DERIVATIVE_BAR: f64 = 1e-11;
const GOLDEN_BAR: f64 = 1e-6;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (x[k] + x[k / n + n * (k % n)]))
        .collect()
}

/// `check` over every molecule and case, in parallel, each line printed.
fn every_case(check: impl Fn(&TestMolecule, &str, &Pcm) -> String + Sync) {
    let (tests, solvents) = (molecules::all().unwrap(), reference::solvents().unwrap());
    let mut cases = Vec::new();
    for test in &tests {
        for (key, method) in METHODS {
            for solvent in &solvents {
                cases.push((test, format!("{key}_{}", solvent.name), method, solvent));
            }
        }
    }
    let run = |(test, case, method, solvent): &(&TestMolecule, String, Method, &_)| {
        let solvent: &reference::Solvent = solvent;
        let (basis, options) = (test.basis().unwrap(), Options::default());
        let pcm = Pcm::new(&test.molecule, &basis, *method, solvent.epsilon, &options).unwrap();
        format!("{:13} {case:14} {}", test.name, check(test, case, &pcm))
    };
    let lines: Vec<String> = cases.par_iter().map(run).collect();
    println!("{}", lines.join("\n"));
}

#[test]
fn the_kernel_is_symmetric_and_the_fock_terms_derivative() {
    every_case(|_, case, pcm| {
        let n = pcm.basis.nao_sphe() as usize;
        let mut rng = ChaCha8Rng::seed_from_u64(5674);
        let [a, b, d] = std::array::from_fn(|_| symmetric(&mut rng, n));
        let (ka, kb) = (kernel(pcm, &a), kernel(pcm, &b));
        let (left, right) = (dot(&a, &kb), dot(&b, &ka));
        let symmetry = (left - right).abs() / left.abs();
        assert!(symmetry <= SYMMETRY_BAR, "{case}: {symmetry:e}");

        let plain = |x: &[f64]| pcm.fock(&pcm.solver.solve(&pcm.electronic(x)));
        let control = (dot(&a, &plain(&b)) - dot(&b, &plain(&a))).abs() / left.abs();
        assert!(
            pcm.method == Method::CPcm || control > 100.0 * SYMMETRY_BAR,
            "{case}: the control passes, {control:e}"
        );

        let at = |t: f64| {
            let d: Vec<f64> = d.iter().zip(&a).map(|(d, a)| d + t * a).collect();
            pcm.term(&d).0
        };
        let (plus, minus) = (at(1.0), at(-1.0));
        let difference = plus.iter().zip(&minus).map(|(p, m)| 0.5 * (p - m));
        let derivative =
            largest(difference.zip(&ka).map(|(w, g)| g - w)) / largest(ka.iter().copied());
        assert!(derivative <= DERIVATIVE_BAR, "{case}: {derivative:e}");
        format!("symmetry {symmetry:.1e} (K⁻¹R alone {control:.1e})  derivative {derivative:.1e}")
    });
}

#[test]
fn the_polarizability_in_solvent_matches_pyscf() {
    every_case(|test, case, pcm| {
        let (basis, aux) = (&pcm.basis, test.aux().unwrap());
        let core = core_hamiltonian(basis, &test.molecule);
        let options = rhf::Options::default();
        let got = solvated_rhf(&test.molecule, basis, &aux, &core, pcm, &options).unwrap();
        let options = cphf::Options::default();
        let mut response = |d: &[f64]| kernel(pcm, d);
        let alpha = polarizability(&got.scf, basis, Some(&mut response), &options).unwrap();
        let without = polarizability(&got.scf, basis, None, &options).unwrap();
        let golden = reference::read_json(&format!("response/{}.json", test.name)).unwrap();
        let error = |alpha: &[[f64; 3]; 3]| {
            largest((0..9).map(|i| {
                let (k, l) = (i / 3, i % 3);
                alpha[k][l] - golden[case][k][l].as_f64().unwrap()
            }))
        };
        let (with, without) = (error(&alpha), error(&without));
        assert!(with <= GOLDEN_BAR, "{case}: {with:e}");
        assert!(without > 1e3 * GOLDEN_BAR, "{case}: {without:e}");
        let mean = (alpha[0][0] + alpha[1][1] + alpha[2][2]) / 3.0;
        format!("α {mean:.6}  error {with:.1e} (without the kernel {without:.1e})")
    });
}
