//! The path of `examples/gly5.rs` (#5910), the walked integrals and the
//! iterated charges started from the last build's, on formaldehyde against
//! `reference/scf.py`'s golden: 1e-8 hartree for the energy and for `G`,
//! `tests/scf.rs`' bars.

use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::iterative;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::scf::Iterated;
use fb_solvation::surface::{Options, Surface};

const BAR: f64 = 1e-8;

#[test]
fn the_walked_and_iterated_scf_matches_pyscf() {
    let test = molecules::load("formaldehyde").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let golden = reference::read_json("scf/formaldehyde.json").unwrap();
    let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
    for (key, method) in [
        ("cpcm", Method::CPcm),
        ("iefpcm", Method::IefPcm),
        ("ssvpe", Method::SsVPe),
    ] {
        for solvent in reference::solvents().unwrap() {
            let krylov = iterative::Options::default();
            let mut term = Iterated::new(
                &test.molecule,
                &basis,
                &surface,
                method,
                solvent.epsilon,
                krylov,
                64,
            );
            let (mut g, mut iterations) = (0.0, Vec::new());
            let mut hook = |d: &[f64]| {
                let (f, energy, cost) = term.term(d).unwrap();
                g = energy;
                iterations.push(cost.iterations);
                (f, energy)
            };
            let options = rhf::Options::default();
            let molecule = &test.molecule;
            let got = rhf::rhf(molecule, &basis, &aux, &core, Some(&mut hook), &options).unwrap();
            let want = &golden[format!("{key}_{}", solvent.name)];
            let errors = [
                (got.energy - want["energy"].as_f64().unwrap()).abs(),
                (g - want["solvation"].as_f64().unwrap()).abs(),
            ];
            println!(
                "{key:6} {:7} ΔE {:.1e}  ΔG {:.1e}  iterations {iterations:?}",
                solvent.name, errors[0], errors[1]
            );
            assert!(errors.iter().all(|e| *e <= BAR), "{key}: {errors:?}");
            // The start vector is used: the last build's solve is shorter.
            assert!(iterations[iterations.len() - 1][0] < iterations[0][0]);
        }
    }
}
