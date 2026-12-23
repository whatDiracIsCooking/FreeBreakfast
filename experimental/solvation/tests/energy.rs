//! `fb_solvation::energy` (#5669).
//!
//! - The charges and `G` of every molecule, method and solvent at two seeded
//!   random densities and the vacuum RHF's, against
//!   `pyscf.solvent.pcm.PCM._get_vind`: 1e-9 relative, the solve's κ ε
//!   (#5667).
//! - **(a)** The Fock term is `∂G/∂D`: `⟨F, δD⟩` against the central
//!   difference of `G` along a seeded random `δD`, exact at any step since
//!   `G` is quadratic in `D`, so at step 1: 1e-11 relative. The control: the
//!   Fock term of `K⁻¹ R v` alone misses it for IEF-PCM and SS(V)PE by at
//!   least a hundred times the bar.

use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::energy::{Pcm, symmetric_charges};
use fb_solvation::esp;
use fb_solvation::matrices::Method;
use fb_solvation::reference::{self, Solvent};
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-9;
const DERIVATIVE_BAR: f64 = 1e-11;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let largest = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0_f64, |m, x| m.max(x.abs()));
    largest(&mut got.iter().zip(want).map(|(g, w)| g - w)) / largest(&mut want.iter().copied())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (x[k] + x[k / n + n * (k % n)]))
        .collect()
}

/// `check` over every molecule, method and solvent, in parallel, each case's
/// line printed in order.
fn every_case(check: impl Fn(&TestMolecule, &str, Method, &Solvent, u64) -> String + Sync) {
    let (tests, solvents) = (molecules::all().unwrap(), reference::solvents().unwrap());
    let cases: Vec<_> = tests
        .iter()
        .flat_map(|t| METHODS.iter().map(move |m| (t, m)))
        .flat_map(|(t, m)| solvents.iter().map(move |s| (t, m, s)))
        .collect();
    let lines: Vec<String> = cases
        .par_iter()
        .enumerate()
        .map(|(i, (test, (key, method), solvent))| check(test, key, *method, solvent, i as u64))
        .collect();
    println!("{}", lines.join("\n"));
}

#[test]
fn the_charges_and_the_energy_match_pyscf() {
    every_case(|test, key, method, solvent, _| {
        let basis = test.basis().unwrap();
        let nao = basis.nao_sphe() as usize;
        let seeded = reference::read_reference(&format!("esp/{}_d", test.name)).unwrap();
        let vacuum = molecules::read_reference(&format!("rhf/{}_d", test.name)).unwrap();
        let mut densities: Vec<&[f64]> = seeded.data.chunks_exact(nao * nao).collect();
        densities.push(&vacuum.data);
        let energies = reference::read_json(&format!("energy/{}.json", test.name)).unwrap();
        let case = format!("{key}_{}", solvent.name);
        let golden = reference::read_reference(&format!("energy/{}_{case}_q", test.name)).unwrap();
        let options = Options::default();
        let pcm = Pcm::new(&test.molecule, &basis, method, solvent.epsilon, &options).unwrap();
        let n = pcm.surface.len();
        assert_eq!(golden.shape, [n, 6]);
        let mut worst = [0.0_f64; 3];
        let mut last = 0.0;
        for (k, d) in densities.iter().enumerate() {
            let v = pcm.potential(d);
            let (_, g) = pcm.term(d);
            let want = energies[&case][k].as_f64().unwrap();
            let column = |c: usize| &golden.data[c * n..(c + 1) * n];
            worst[0] = worst[0].max(relative(&pcm.solver.solve(&v), column(2 * k)));
            let q = symmetric_charges(&pcm.solver, &v);
            worst[1] = worst[1].max(relative(&q, column(2 * k + 1)));
            worst[2] = worst[2].max(((g - want) / want).abs());
            last = g;
        }
        assert!(worst.iter().all(|w| *w <= BAR), "{case}: {worst:?}");
        format!(
            "{:13} {case:14} q {:.1e}  q_sym {:.1e}  G {:.1e}  G(vacuum) {last:.10}",
            test.name, worst[0], worst[1], worst[2]
        )
    });
}

#[test]
fn the_fock_term_is_the_derivative_of_the_energy() {
    every_case(|test, key, method, solvent, seed| {
        let mut rng = ChaCha8Rng::seed_from_u64(5669 + seed);
        let basis = test.basis().unwrap();
        let nao = basis.nao_sphe() as usize;
        let options = Options::default();
        let pcm = Pcm::new(&test.molecule, &basis, method, solvent.epsilon, &options).unwrap();
        let (d, direction) = (symmetric(&mut rng, nao), symmetric(&mut rng, nao));
        let at = |t: f64| {
            let d: Vec<f64> = d.iter().zip(&direction).map(|(d, x)| d + t * x).collect();
            pcm.term(&d).1
        };
        let difference = 0.5 * (at(1.0) - at(-1.0));
        let slope = dot(&pcm.term(&d).0, &direction);
        let error = ((slope - difference) / difference).abs();
        // The one-sided charges' Fock term.
        let q = pcm.solver.solve(&pcm.potential(&d));
        let one_sided = dot(&pcm.fock(&q), &direction);
        let control = ((one_sided - difference) / difference).abs();
        assert!(error <= DERIVATIVE_BAR, "{} {key}: {error:e}", test.name);
        if method.has_double_layer() {
            assert!(
                control > 100.0 * DERIVATIVE_BAR,
                "{} {key}: {control:e}",
                test.name
            );
        }
        format!(
            "{:13} {key:6} {:8} ∂G {error:.1e}, with K⁻¹Rv alone {control:.1e}",
            test.name, solvent.name
        )
    });
}

/// The tensor's two contractions are `esp`'s direct ones: the same integrals.
#[test]
fn the_held_tensor_contracts_as_esp_does() {
    let mut rng = ChaCha8Rng::seed_from_u64(56_690);
    let test = molecules::load("water").unwrap();
    let basis = test.basis().unwrap();
    let options = Options::default();
    let pcm = Pcm::new(&test.molecule, &basis, Method::CPcm, 78.3553, &options).unwrap();
    let d = symmetric(&mut rng, basis.nao_sphe() as usize);
    let direct = esp::electronic(&basis, &pcm.aux, &d);
    assert!(relative(&pcm.electronic(&d), &direct) <= 1e-12);
    let q: Vec<f64> = d.iter().cycle().take(pcm.surface.len()).copied().collect();
    let direct = esp::fock(&basis, &pcm.aux, &q);
    assert!(relative(&pcm.fock(&q), &direct) <= 1e-12);
}
