//! `fb_solvation::excitations` (#6410): water and formaldehyde, `pbe,pbe`
//! and B3LYP on the level-1 SSF grid, IEF-PCM in water, at SCFs converged to
//! 1e-10.
//!
//! - The six lowest TDA and TDDFT energies in both regimes against PySCF's
//!   dense solves (`reference/excitations.py`): 1e-6 hartree; the strengths
//!   of the states further than 1e-3 hartree from their neighbours: 1e-5;
//! - `K∞ = 0` (`ε∞ = 1`) is `fb_grid::ks_excitations` on the solvated
//!   orbitals: 1e-12;
//! - `state_specific_shift` against `Nonequilibrium::vertical`'s change less
//!   its first order: 1e-10 hartree.

use faer::{Mat, MatRef};
use fb_grid::ks_excitations::{self, Excitations, tda, tddft};
use fb_grid::ks_scf::Rks;
use fb_grid::xc::Functional;
use fb_host_scf::molecules;
use fb_host_scf::rhf;
use fb_integrals_host::s_overlap::overlap;
use fb_solvation::energy::Pcm;
use fb_solvation::excitations::{difference_density, matrices, state_specific_shift};
use fb_solvation::ks::solvated_rks;
use fb_solvation::ks_response::optical;
use fb_solvation::matrices::Method;
use fb_solvation::nonequilibrium::Nonequilibrium;
use fb_solvation::reference;
use fb_solvation::surface::Options;
use serde_json::Value;

const ENERGY_BAR: f64 = 1e-6;
const STRENGTH_BAR: f64 = 1e-5;
const DEGENERATE: f64 = 1e-3;
const FROZEN_BAR: f64 = 1e-12;
const SHIFT_BAR: f64 = 1e-10;
const STATES: usize = 6;
/// The solvent's, PySCF's for a vertical excitation.
const OPTICAL: f64 = 1.78;
const EV: f64 = 27.211_386_245_988;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

fn numbers(list: &Value) -> Vec<f64> {
    let list = list.as_array().unwrap();
    list.iter().map(|x| x.as_f64().unwrap()).collect()
}

fn converged(name: &str, functional: Functional) -> (Rks, Pcm) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let solvents = reference::solvents().unwrap();
    let epsilon = solvents.iter().find(|s| s.name == "water").unwrap().epsilon;
    let (molecule, surface) = (&test.molecule, Options::default());
    let pcm = Pcm::new(molecule, &basis, Method::IefPcm, epsilon, &surface).unwrap();
    let options = rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    };
    let got = solvated_rks(molecule, &basis, &aux, 1, functional, &pcm, &options).unwrap();
    (got.rks, pcm)
}

/// The lowest six against PySCF's `golden`: the energies' error, the
/// strengths', and how many strengths were compared.
fn against(got: &Excitations, golden: &Value) -> (f64, f64, usize) {
    let (energies, strengths) = (numbers(&golden["energies"]), numbers(&golden["strengths"]));
    assert_eq!(energies.len(), STATES + 1);
    let alone = |i: &usize| {
        let gap = |j: usize| (energies[*i] - energies[j]).abs() > DEGENERATE;
        (*i == 0 || gap(i - 1)) && gap(i + 1)
    };
    let compared: Vec<usize> = (0..STATES).filter(alone).collect();
    (
        distance(&got.energies[..STATES], &energies[..STATES]),
        largest(compared.iter().map(|&i| got.strengths[i] - strengths[i])),
        compared.len(),
    )
}

fn check(name: &str, key: &str, functional: Functional) {
    let golden = reference::read_json(&format!("excitations/{name}.json")).unwrap();
    let golden = &golden[key];
    let (rks, pcm) = converged(name, functional);
    let fast = optical(&pcm, OPTICAL);

    let bare = ks_excitations::matrices(&rks);
    let none = matrices(&rks, &optical(&pcm, 1.0));
    let zero = distance(&none.a, &bare.a).max(distance(&none.b, &bare.b));
    let frozen = tda(&rks, &bare).unwrap();
    let error = |a: &Excitations, b: &Excitations| distance(&a.energies, &b.energies);
    let zero = zero
        .max(error(&tda(&rks, &none).unwrap(), &frozen))
        .max(error(
            &tddft(&rks, &none).unwrap(),
            &tddft(&rks, &bare).unwrap(),
        ));
    println!("{name:13} {key:6} K∞ = 0: {zero:.1e}");
    assert!(zero <= FROZEN_BAR, "{name} {key}: {zero:e}");

    let mut regimes = Vec::new();
    for (regime, cavity) in [("vertical", &fast), ("equilibrium", &pcm)] {
        let built = matrices(&rks, cavity);
        let states = [tda(&rks, &built).unwrap(), tddft(&rks, &built).unwrap()];
        for (kind, states) in ["tda", "tddft"].iter().zip(&states) {
            let (energy, strength, count) = against(states, &golden[regime][kind]);
            println!(
                "{name:13} {key:6} {regime:11} {kind:5}  energies {energy:.1e}  {count} strengths \
                 {strength:.1e}"
            );
            let what = format!("{name} {key} {regime} {kind}");
            assert!(energy <= ENERGY_BAR, "{what}: {energy:e}");
            assert!(strength <= STRENGTH_BAR, "{what}, f: {strength:e}");
        }
        regimes.push(states);
    }

    let split = Nonequilibrium::new(&pcm, OPTICAL);
    let ground = &rks.scf.density;
    let (field, start) = split.vertical(ground, ground);
    let s = fb_host_scf::linalg::unpack_lower(rks.scf.fit.nao(), &overlap(&rks.basis));
    let projector = {
        let n = rks.scf.fit.nao();
        let of = |m| MatRef::from_column_major_slice(m, n, n);
        let product: Mat<f64> = of(&s) * of(ground) * of(&s);
        product
            .col_iter()
            .flat_map(|c| c.iter().copied().collect::<Vec<f64>>())
            .collect::<Vec<f64>>()
    };
    let vacuum = ["tda", "tddft"].map(|kind| numbers(&golden["vacuum"][kind]));
    for (i, x) in (frozen.x.chunks_exact(bare.pairs).take(STATES)).enumerate() {
        let delta = difference_density(&rks, x);
        // One electron leaves the occupied space and none is lost:
        // tr(D₀ S ΔD S) = −2, tr(ΔD S) = 0.
        let (electrons, hole) = (dot(&delta, &s), dot(&delta, &projector));
        assert!(electrons.abs() <= 1e-10, "ΔD holds {electrons:e} electrons");
        assert!((hole + 2.0).abs() <= 1e-10, "ΔD's hole is {hole}");
        let there: Vec<f64> = ground.iter().zip(&delta).map(|(d, x)| d + x).collect();
        let want = split.vertical(ground, &there).1 - start - dot(&field, &delta);
        let shift = state_specific_shift(&fast, &delta);
        let error = (shift - want).abs();
        println!(
            "{name:13} {key:6} state {}, eV: TDA vacuum {:.3}, frozen {:.3}, vertical {:.3}, \
             equilibrium {:.3}, corrected {:.3} (shift {:+.3}, off {error:.1e} Eh)  TDDFT vacuum \
             {:.3}, vertical {:.3}, equilibrium {:.3}",
            i + 1,
            EV * vacuum[0][i],
            EV * frozen.energies[i],
            EV * regimes[0][0].energies[i],
            EV * regimes[1][0].energies[i],
            EV * (frozen.energies[i] + shift),
            EV * shift,
            EV * vacuum[1][i],
            EV * regimes[0][1].energies[i],
            EV * regimes[1][1].energies[i],
        );
        assert!(error <= SHIFT_BAR, "{name} {key} {i}: {error:e}");
        assert!(shift < -1e3 * SHIFT_BAR, "{name} {key} {i}: {shift:e}");
    }
}

#[test]
fn pbe_water() {
    check("water", "pbe", Functional::Pbe);
}

#[test]
fn b3lyp_water() {
    check("water", "b3lyp", Functional::B3lyp);
}

#[test]
fn pbe_formaldehyde() {
    check("formaldehyde", "pbe", Functional::Pbe);
}

#[test]
fn b3lyp_formaldehyde() {
    check("formaldehyde", "b3lyp", Functional::B3lyp);
}
