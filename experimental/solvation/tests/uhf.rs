//! `fb_solvation::uhf` (#5919), converged points on both sides:
//!
//! - triplet methylene and the OH radical, every method and solvent, against
//!   PySCF's (`reference/uhf.py`, each a minimum): 1e-8 hartree for the
//!   total energy and `G`, 1e-6 for `⟨S²⟩` and for the dipole moment (a.u.),
//!   `tests/scf.rs`' and host_scf's `tests/uhf.rs`' bars;
//! - the closed-shell molecules at a singlet against `solvated_rhf`: 1e-9
//!   hartree.

use fb_basis::molecule::nuclear_charge;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::surface::Options;
use fb_solvation::uhf::solvated_uhf;
use rayon::prelude::*;

const ENERGY_BAR: f64 = 1e-8;
const FIRST_ORDER_BAR: f64 = 1e-6;
const SINGLET_BAR: f64 = 1e-9;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

/// The default stopping rule, with room for the OH radical: only the
/// surface's points hold its hole's turn about the bond (the README's `uhf`),
/// so the DIIS takes over 100 builds.
fn options() -> rhf::Options {
    rhf::Options {
        max_iterations: 300,
        ..rhf::Options::default()
    }
}

/// Every method and solvent: the golden's key and the molecule's [`Pcm`].
fn cases(test: &TestMolecule) -> Vec<(String, Pcm)> {
    let basis = test.basis().unwrap();
    let mut out = Vec::new();
    for (key, method) in METHODS {
        for solvent in reference::solvents().unwrap() {
            let surface = Options::default();
            let pcm = Pcm::new(&test.molecule, &basis, method, solvent.epsilon, &surface);
            out.push((format!("{key}_{}", solvent.name), pcm.unwrap()));
        }
    }
    out
}

fn dipole(test: &TestMolecule, moments: &[Vec<f64>; 3], d: &[f64]) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let atoms = test.molecule.atoms().iter();
        let nuclei: f64 = atoms
            .map(|a| {
                let r = [a.position.x, a.position.y, a.position.z];
                f64::from(nuclear_charge(a)) * r[k]
            })
            .sum();
        nuclei - d.iter().zip(&moments[k]).map(|(d, m)| d * m).sum::<f64>()
    })
}

/// One open-shell molecule's lines.
fn check(test: &TestMolecule) -> String {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let golden = reference::read_json(&format!("uhf/{}.json", test.name)).unwrap();
    let moments = dipole_matrices(&basis);
    let vacuum = fb_host_scf::uhf::uhf(&test.molecule, &basis, &aux, &core, None, &options());
    let vacuum = vacuum.unwrap();
    let length = |mu: [f64; 3]| mu.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut lines = format!(
        "{:10} vacuum E {:.8}  <S²> {:.6}  |μ| {:.6}  {} builds\n",
        test.name,
        vacuum.energy,
        vacuum.s_squared,
        length(dipole(test, &moments, &vacuum.density())),
        vacuum.iterations
    );
    for (case, pcm) in cases(test) {
        let got = solvated_uhf(&test.molecule, &basis, &aux, &core, &pcm, &options()).unwrap();
        assert_eq!(got.charges.len(), pcm.surface.len());
        let want = &golden[&case];
        let number = |key: &str| want[key].as_f64().unwrap();
        let mu = dipole(test, &moments, &got.scf.density());
        let energy = (got.scf.energy - number("energy")).abs();
        let g = (got.solvation - number("solvation")).abs();
        let spin = (got.scf.s_squared - number("s_squared")).abs();
        let moment = (0..3)
            .map(|k| (mu[k] - want["dipole"][k].as_f64().unwrap()).abs())
            .fold(0.0, f64::max);
        lines += &format!(
            "{:10} {case:14} E {:.8} (from the vacuum's {:.3} mEh)  G {:.8}  <S²> {:.6}  \
             |μ| {:.6}  ΔE {energy:.1e}  ΔG {g:.1e}  Δ<S²> {spin:.1e}  Δμ {moment:.1e}  \
             {} builds\n",
            test.name,
            got.scf.energy,
            1e3 * (got.scf.energy - vacuum.energy),
            got.solvation,
            got.scf.s_squared,
            length(mu),
            got.scf.iterations,
        );
        assert!(energy <= ENERGY_BAR, "{case}: E is {energy:e} off");
        assert!(g <= ENERGY_BAR, "{case}: G is {g:e} off");
        assert!(spin <= FIRST_ORDER_BAR, "{case}: <S²> is {spin:e} off");
        assert!(moment <= FIRST_ORDER_BAR, "{case}: μ is {moment:e} off");
    }
    lines
}

#[test]
fn the_solvated_open_shells_match_pyscf() {
    let tests = molecules::open_shell().unwrap();
    let lines: Vec<String> = tests.par_iter().map(check).collect();
    print!("{}", lines.concat());
}

#[test]
fn a_closed_shell_singlet_is_the_solvated_rhf() {
    molecules::all().unwrap().par_iter().for_each(|test| {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        for (case, pcm) in cases(test) {
            let restricted =
                solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options()).unwrap();
            let got = solvated_uhf(&test.molecule, &basis, &aux, &core, &pcm, &options()).unwrap();
            let energy = (got.scf.energy - restricted.scf.energy).abs();
            let g = (got.solvation - restricted.solvation).abs();
            println!("{:13} {case:14} ΔE {energy:.1e}  ΔG {g:.1e}", test.name);
            assert!(energy <= SINGLET_BAR, "{} {case}: {energy:e}", test.name);
            assert!(g <= SINGLET_BAR, "{} {case}: {g:e}", test.name);
        }
    });
}
