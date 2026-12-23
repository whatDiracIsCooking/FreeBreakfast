//! `fb_solvation::nonequilibrium` (#5675), every molecule, method and
//! solvent, at seeded random symmetric densities.
//!
//! - At `ε∞ = ε` `vertical(D_i, D_f)` is the equilibrium `G(D_f)`, and at
//!   `D_f = D_i` it is `G(D_i)` for any `ε∞`: 1e-10 relative.
//! - **(a)** `vertical`'s Fock term against its central difference in
//!   `D_f`, exact at step 1 since it is quadratic: 1e-11 relative.
//! - One state at weight 1 is `energy`'s term, 1e-12 relative. Three states:
//!   the weighted energies sum to `G(D̄)`, and each penalty is the state's
//!   energy less its own `G`, 1e-10 relative, and is not negative.
//! - PySCF's linear-response share of a TDA excitation, formaldehyde in
//!   water, is `vertical`'s second difference along the transition density:
//!   1e-8 hartree.

use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::nonequilibrium::{Nonequilibrium, state_averaged};
use fb_solvation::reference;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const LIMIT_BAR: f64 = 1e-10;
const DERIVATIVE_BAR: f64 = 1e-11;
const ONE_STATE_BAR: f64 = 1e-12;
const GOLDEN_BAR: f64 = 1e-8;
/// PySCF's optical permittivity, water's.
const OPTICAL: f64 = 1.78;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn along(d: &[f64], t: f64, x: &[f64]) -> Vec<f64> {
    d.iter().zip(x).map(|(d, x)| d + t * x).collect()
}

fn relative(got: f64, want: f64) -> f64 {
    ((got - want) / want).abs()
}

fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (x[k] + x[k / n + n * (k % n)]))
        .collect()
}

/// `check` over every case, three seeded densities each, each line printed.
fn every_case(check: impl Fn(&str, &Pcm, &[Vec<f64>; 3]) -> String + Sync) {
    let (tests, solvents) = (molecules::all().unwrap(), reference::solvents().unwrap());
    let mut cases = Vec::new();
    for test in &tests {
        for (key, method) in METHODS {
            for solvent in &solvents {
                let name = format!("{:13} {key}_{}", test.name, solvent.name);
                cases.push((test, name, method, solvent.epsilon));
            }
        }
    }
    let run = |(test, name, method, epsilon): &(&TestMolecule, String, Method, f64)| {
        let (basis, options) = (test.basis().unwrap(), Options::default());
        let pcm = Pcm::new(&test.molecule, &basis, *method, *epsilon, &options).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(5675);
        let n = basis.nao_sphe() as usize;
        let densities = std::array::from_fn(|_| symmetric(&mut rng, n));
        format!("{name:29} {}", check(name, &pcm, &densities))
    };
    let lines: Vec<String> = cases.par_iter().map(run).collect();
    println!("{}", lines.join("\n"));
}

#[test]
fn the_vertical_energys_limits_and_fock_term() {
    every_case(|name, pcm, [initial, last, direction]| {
        let equilibrium = Nonequilibrium::new(pcm, pcm.epsilon);
        let same = relative(equilibrium.vertical(initial, last).1, pcm.term(last).1);
        let optical = Nonequilibrium::new(pcm, OPTICAL);
        let still = relative(optical.vertical(initial, initial).1, pcm.term(initial).1);
        assert!(same.max(still) <= LIMIT_BAR, "{name}: {same:e}, {still:e}");

        let at = |t: f64| optical.vertical(initial, &along(last, t, direction)).1;
        let difference = 0.5 * (at(1.0) - at(-1.0));
        let slope = dot(&optical.vertical(initial, last).0, direction);
        let derivative = relative(slope, difference);
        assert!(derivative <= DERIVATIVE_BAR, "{name}: {derivative:e}");
        format!("ε∞ = ε {same:.1e}  D_f = D_i {still:.1e}  ∂G {derivative:.1e}")
    });
}

#[test]
fn the_state_averaged_field() {
    every_case(|name, pcm, densities| {
        let (fock, energy) = pcm.term(&densities[0]);
        let one = state_averaged(pcm, &[&densities[0]], &[1.0]);
        let scale = fock.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let fock_error =
            (fock.iter().zip(&one.fock)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let single = (fock_error / scale)
            .max(relative(one.energy, energy))
            .max(relative(one.energies[0], energy));
        assert!(single <= ONE_STATE_BAR, "{name}: {single:e}");
        assert!(
            one.penalties[0].abs() <= ONE_STATE_BAR * energy.abs(),
            "{name}"
        );

        let states: Vec<&[f64]> = densities.iter().map(Vec::as_slice).collect();
        let weights = [0.5, 0.3, 0.2];
        let got = state_averaged(pcm, &states, &weights);
        let mut mean = vec![0.0; fock.len()];
        for (d, w) in states.iter().zip(weights) {
            mean = along(&mean, w, d);
        }
        let mut worst = relative(got.energy, pcm.term(&mean).1)
            .max(relative(dot(&weights, &got.energies), got.energy));
        for (k, d) in states.iter().enumerate() {
            let own = pcm.term(d).1;
            worst = worst.max(((got.energies[k] - got.penalties[k] - own) / own).abs());
            assert!(got.penalties[k] >= 0.0, "{name}: {:e}", got.penalties[k]);
        }
        assert!(worst <= LIMIT_BAR, "{name}: {worst:e}");
        format!("one state {single:.1e}  three states {worst:.1e}")
    });
}

#[test]
fn the_linear_response_share_matches_pyscf() {
    let test = molecules::load("formaldehyde").unwrap();
    let (basis, options) = (test.basis().unwrap(), Options::default());
    let epsilon = reference::solvents().unwrap()[0].epsilon;
    for (key, method) in METHODS {
        let pcm = Pcm::new(&test.molecule, &basis, method, epsilon, &options).unwrap();
        let solvent = Nonequilibrium::new(&pcm, OPTICAL);
        let ground = reference::read_reference(&format!("scf/formaldehyde_{key}_water_d")).unwrap();
        let golden = reference::read_json(&format!("nonequilibrium/{key}.json")).unwrap();
        let transitions = reference::read_reference(&format!("nonequilibrium/{key}_t")).unwrap();
        let at = |d: &[f64]| solvent.vertical(&ground.data, d).1;
        let states = golden["states"].as_array().unwrap();
        for (t, want) in transitions.data.chunks_exact(ground.data.len()).zip(states) {
            let [plus, minus] = [1.0, -1.0].map(|s| at(&along(&ground.data, s, t)));
            let got = plus + minus - 2.0 * at(&ground.data);
            let error = (got - want["solvent"].as_f64().unwrap()).abs();
            println!(
                "{key:7} ω {}  solvent {got:.10}  {error:.1e}",
                want["omega"]
            );
            assert!(error <= GOLDEN_BAR, "{key}: {error:e}");
        }
        assert_eq!(states.len() * ground.data.len(), transitions.data.len());
    }
}
