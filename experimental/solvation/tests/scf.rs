//! `fb_solvation::scf` (#5670): the solvated DF-RHF of every molecule,
//! method and solvent against PySCF's, converged points on both sides.
//!
//! The bars: 1e-8 hartree for the total energy and for `G`, host_scf's
//! `rhf`'s; 1e-6 a.u. for the dipole moment, first order in the density's
//! error.

use fb_basis::molecule::nuclear_charge;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::surface::Options;
use rayon::prelude::*;

const ENERGY_BAR: f64 = 1e-8;
const DIPOLE_BAR: f64 = 1e-6;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

/// One molecule's lines: the vacuum SCF and every solvated one.
fn check(test: &molecules::TestMolecule) -> String {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let golden = reference::read_json(&format!("scf/{}.json", test.name)).unwrap();
    let moments = dipole_matrices(&basis);
    let dipole = |d: &[f64]| {
        [0, 1, 2].map(|k| {
            let nuclei: f64 = test
                .molecule
                .atoms()
                .iter()
                .map(|a| {
                    let r = [a.position.x, a.position.y, a.position.z];
                    f64::from(nuclear_charge(a)) * r[k]
                })
                .sum();
            nuclei - d.iter().zip(&moments[k]).map(|(d, m)| d * m).sum::<f64>()
        })
    };
    let mut lines = String::new();
    let mut report = |case: &str, energy: f64, g: f64, d: &[f64], builds: usize| {
        let want = &golden[case];
        let mu = dipole(d);
        let errors = [
            (energy - want["energy"].as_f64().unwrap()).abs(),
            (g - want["solvation"].as_f64().unwrap()).abs(),
        ];
        let moment = (0..3)
            .map(|k| (mu[k] - want["dipole"][k].as_f64().unwrap()).abs())
            .fold(0.0, f64::max);
        lines += &format!(
            "{:13} {case:14} E {energy:.8}  G {g:.8}  |μ| {:.6}  ΔE {:.1e}  ΔG {:.1e}  \
             Δμ {moment:.1e}  {builds} builds (PySCF's {})\n",
            test.name,
            mu.iter().map(|x| x * x).sum::<f64>().sqrt(),
            errors[0],
            errors[1],
            want["cycles"],
        );
        assert!(
            errors.iter().all(|e| *e <= ENERGY_BAR),
            "{case}: {errors:?}"
        );
        assert!(moment <= DIPOLE_BAR, "{case}: {moment:e}");
    };

    let options = rhf::Options::default();
    let vacuum = rhf::rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
    report(
        "vacuum",
        vacuum.energy,
        0.0,
        &vacuum.density,
        vacuum.iterations,
    );
    for (key, method) in METHODS {
        for solvent in reference::solvents().unwrap() {
            let surface = Options::default();
            let pcm = Pcm::new(&test.molecule, &basis, method, solvent.epsilon, &surface).unwrap();
            let got = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options).unwrap();
            assert_eq!(got.charges.len(), pcm.surface.len());
            report(
                &format!("{key}_{}", solvent.name),
                got.scf.energy,
                got.solvation,
                &got.scf.density,
                got.scf.iterations,
            );
        }
    }
    lines
}

#[test]
fn the_solvated_scf_matches_pyscf() {
    let tests = molecules::all().unwrap();
    let lines: Vec<String> = tests.par_iter().map(check).collect();
    print!("{}", lines.concat());
}
