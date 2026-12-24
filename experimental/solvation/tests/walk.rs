//! `fb_solvation::walk` (#5908): the walked potential and Fock term against
//! the held tensor's, the same contraction by another route.
//!
//! The bars: 1e-12 of the largest element of F, and of G; 1e-13 for a block
//! against its vectors one at a time, the same sums under another product;
//! 1e-10 hartree for the SCF's energy, which is held to 1e-8 of PySCF's.

use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::response::kernel;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::surface::Options;
use fb_solvation::walk::{focks, potentials};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-12;
const BLOCK_BAR: f64 = 1e-13;
const ENERGY_BAR: f64 = 1e-10;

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

fn vector(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let x = vector(rng, n * n);
    (0..n * n)
        .map(|k| 0.5 * (x[k] + x[k / n + n * (k % n)]))
        .collect()
}

#[test]
fn the_walked_term_is_the_held_one() {
    let mut rng = ChaCha8Rng::seed_from_u64(5908);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let d = symmetric(&mut rng, basis.nao_sphe() as usize);
        let mut worst = [0.0_f64; 3];
        for (key, method) in METHODS {
            for solvent in reference::solvents().unwrap() {
                let options = Options::default();
                let (molecule, epsilon) = (&test.molecule, solvent.epsilon);
                let held = Pcm::new(molecule, &basis, method, epsilon, &options).unwrap();
                let (f, g) = held.term(&d);
                let response = kernel(&held, &d);
                for batch in [1, 64, held.surface.len() + 1] {
                    let walked =
                        Pcm::walked(molecule, &basis, method, epsilon, &options, batch).unwrap();
                    let (walked_f, walked_g) = walked.term(&d);
                    let mut errors = [relative(&walked_f, &f), (walked_g - g).abs() / g.abs(), 0.0];
                    // `response` runs through the same two passes; once.
                    if batch == 64 {
                        errors[2] = relative(&kernel(&walked, &d), &response);
                    }
                    let case = format!("{} {key} {} batch {batch}", test.name, solvent.name);
                    assert!(errors.iter().all(|e| *e <= BAR), "{case}: {errors:?}");
                    worst = [0, 1, 2].map(|k| worst[k].max(errors[k]));
                }
            }
        }
        println!(
            "{:13} F {:.1e}  G {:.1e}  response {:.1e}",
            test.name, worst[0], worst[1], worst[2]
        );
    }
}

#[test]
fn a_block_is_its_vectors_one_at_a_time() {
    let mut rng = ChaCha8Rng::seed_from_u64(59_080);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let options = Options::default();
        let pcm = Pcm::walked(&test.molecule, &basis, Method::CPcm, 78.3553, &options, 1).unwrap();
        let aux = &pcm.aux;
        let d = [0; 3].map(|_| symmetric(&mut rng, basis.nao_sphe() as usize));
        let q = [0; 3].map(|_| vector(&mut rng, pcm.surface.len()));
        let (d, q) = (
            d.each_ref().map(Vec::as_slice),
            q.each_ref().map(Vec::as_slice),
        );
        let (v, f) = (potentials(&basis, aux, &d, 64), focks(&basis, aux, &q, 64));
        let mut worst = 0.0_f64;
        for k in 0..3 {
            worst = worst
                .max(relative(&v[k], &potentials(&basis, aux, &[d[k]], 64)[0]))
                .max(relative(&f[k], &focks(&basis, aux, &[q[k]], 64)[0]));
        }
        println!("{:13} {worst:.1e}", test.name);
        assert!(worst <= BLOCK_BAR, "{}: {worst:e}", test.name);
        assert!(potentials(&basis, aux, &[], 64).is_empty());
    }
}

#[test]
fn the_walked_scf_is_the_golden_one_on_water() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let golden = reference::read_json("scf/water.json").unwrap();
    let cases: Vec<_> = METHODS
        .iter()
        .flat_map(|m| {
            reference::solvents()
                .unwrap()
                .into_iter()
                .map(move |s| (m, s))
        })
        .collect();
    let lines: Vec<String> = cases
        .par_iter()
        .map(|((key, method), solvent)| {
            let surface = Options::default();
            let (epsilon, options) = (solvent.epsilon, rhf::Options::default());
            let pcm = Pcm::walked(&test.molecule, &basis, *method, epsilon, &surface, 64).unwrap();
            let got = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options).unwrap();
            let case = format!("{key}_{}", solvent.name);
            let errors = [
                (got.scf.energy - golden[&case]["energy"].as_f64().unwrap()).abs(),
                (got.solvation - golden[&case]["solvation"].as_f64().unwrap()).abs(),
            ];
            assert!(errors[0] <= ENERGY_BAR, "{case}: {errors:?}");
            format!("{case:14} ΔE {:.1e}  ΔG {:.1e}\n", errors[0], errors[1])
        })
        .collect();
    print!("{}", lines.concat());
}
