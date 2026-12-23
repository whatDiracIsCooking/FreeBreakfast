//! `fb_solvation::esp` (#5668): the surface potential and the Fock term
//! against `pyscf.solvent.pcm`'s at seeded random densities and charges,
//! and the two contractions as each other's transpose.
//!
//! The bars: 1e-10 of each array's largest element, host_scf's for
//! `(μν|P)` against PySCF (#5658); 1e-12 relative for the adjoint pair, one
//! sum in two orders.

use std::time::Instant;

use fb_host_scf::molecules;
use fb_solvation::esp::{aux_set, electronic, fock, nuclear};
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BAR: f64 = 1e-10;
const ADJOINT_BAR: f64 = 1e-12;

fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let largest = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0_f64, |m, x| m.max(x.abs()));
    largest(&mut got.iter().zip(want).map(|(g, w)| g - w)) / largest(&mut want.iter().copied())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn the_potential_and_the_fock_term_match_pyscf() {
    for test in molecules::all().unwrap() {
        let read = |what: &str| {
            reference::read_reference(&format!("esp/{}_{what}", test.name))
                .unwrap()
                .data
        };
        let basis = test.basis().unwrap();
        let nao = basis.nao_sphe() as usize;
        let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
        let (aux, n) = (aux_set(&surface), surface.len());
        let (d, v, q, f) = (read("d"), read("v"), read("q"), read("f"));

        let nuclei = nuclear(&test.molecule, &surface);
        let mut worst = [relative(&nuclei, &v[..n]), 0.0, 0.0];
        let mut seconds = [0.0, 0.0];
        for k in 0..2 {
            let start = Instant::now();
            let electrons = electronic(&basis, &aux, &d[k * nao * nao..(k + 1) * nao * nao]);
            seconds[0] = start.elapsed().as_secs_f64();
            let total: Vec<f64> = nuclei.iter().zip(&electrons).map(|(n, e)| n + e).collect();
            worst[1] = worst[1].max(relative(&total, &v[(k + 1) * n..(k + 2) * n]));
            let start = Instant::now();
            let term = fock(&basis, &aux, &q[k * n..(k + 1) * n]);
            seconds[1] = start.elapsed().as_secs_f64();
            worst[2] = worst[2].max(relative(&term, &f[k * nao * nao..(k + 1) * nao * nao]));
        }
        println!(
            "{:13} nuclei {:.1e}  v {:.1e} ({:.3} s)  F {:.1e} ({:.3} s)",
            test.name, worst[0], worst[1], seconds[0], worst[2], seconds[1]
        );
        assert!(worst.iter().all(|w| *w <= BAR), "{}: {worst:?}", test.name);
    }
}

#[test]
fn the_two_contractions_are_adjoint() {
    let mut rng = ChaCha8Rng::seed_from_u64(5668);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let nao = basis.nao_sphe() as usize;
        let aux = aux_set(&Surface::new(&test.molecule, &Options::default()).unwrap());
        // Not symmetric: the identity does not need it.
        let d: Vec<f64> = (0..nao * nao)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let q: Vec<f64> = (0..aux.nao_sphe())
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let v = electronic(&basis, &aux, &d);
        let f = fock(&basis, &aux, &q);
        let (left, right) = (dot(&q, &v), dot(&d, &f));
        let error = (left - right).abs() / left.abs();
        println!("{:13} ⟨q, v(D)⟩ − ⟨D, F(q)⟩: {error:.1e}", test.name);
        assert!(error <= ADJOINT_BAR, "{}: {error:e}", test.name);
    }
}
