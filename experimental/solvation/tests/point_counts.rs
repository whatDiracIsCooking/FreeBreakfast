//! The solvated DF-RHF at 110, 194 and 590 points a sphere (#5907) against
//! PySCF's, C-PCM and IEF-PCM in both solvents, one test a molecule.
//!
//! The bars are `scf`'s: 1e-8 hartree for the total energy and `G`, 1e-6
//! a.u. for the dipole moment; the kept count is PySCF's. 302 points are
//! `scf`'s golden, held here again as the table's fourth column. The lines
//! printed are each count's distance from 590 points, a measurement: signed
//! for the energy, `G` and the lengths of the dipole and of the solvent's
//! gradient term, and the largest component's for that term.

use fb_basis::molecule::nuclear_charge;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::gradient::solvent_gradient;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::surface::Options;
use rayon::prelude::*;

const ENERGY_BAR: f64 = 1e-8;
const DIPOLE_BAR: f64 = 1e-6;
/// The last is what the others are measured from.
const COUNTS: [usize; 4] = [110, 194, 302, 590];

/// One solvated SCF's numbers.
struct Case {
    points: usize,
    energy: f64,
    solvation: f64,
    dipole: [f64; 3],
    gradient: Vec<f64>,
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn check(name: &str) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let moments = dipole_matrices(&basis);
    let dipole = |d: &[f64]| {
        [0, 1, 2].map(|k| {
            let atoms = test.molecule.atoms().iter();
            let nuclei = atoms.map(|a| {
                let r = [a.position.x, a.position.y, a.position.z];
                f64::from(nuclear_charge(a)) * r[k]
            });
            nuclei.sum::<f64>() - d.iter().zip(&moments[k]).map(|(d, m)| d * m).sum::<f64>()
        })
    };
    let coarse = reference::read_json(&format!("point_counts/{name}.json")).unwrap();
    let default = reference::read_json(&format!("scf/{name}.json")).unwrap();
    let run = |method, epsilon, points_per_sphere| {
        let options = Options {
            points_per_sphere,
            ..Options::default()
        };
        let pcm = Pcm::new(&test.molecule, &basis, method, epsilon, &options).unwrap();
        let options = rhf::Options::default();
        let got = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options).unwrap();
        Case {
            points: pcm.surface.len(),
            energy: got.scf.energy,
            solvation: got.solvation,
            dipole: dipole(&got.scf.density),
            gradient: solvent_gradient(&pcm, &got.scf.density).unwrap(),
        }
    };
    for (key, method) in [("cpcm", Method::CPcm), ("iefpcm", Method::IefPcm)] {
        for solvent in reference::solvents().unwrap() {
            let case = format!("{key}_{}", solvent.name);
            let cases = COUNTS.par_iter();
            let cases: Vec<Case> = cases.map(|n| run(method, solvent.epsilon, *n)).collect();
            let finest = &cases[COUNTS.len() - 1];
            for (points, got) in COUNTS.iter().zip(&cases) {
                let want = if *points == 302 {
                    &default[&case]
                } else {
                    let want = &coarse[format!("{case}_{points}")];
                    assert_eq!(want["points"].as_u64(), Some(got.points as u64), "{case}");
                    want
                };
                let value = |key: &str| want[key].as_f64().unwrap();
                let error = (got.energy - value("energy"))
                    .abs()
                    .max((got.solvation - value("solvation")).abs());
                let moment = (0..3)
                    .map(|k| (got.dipole[k] - want["dipole"][k].as_f64().unwrap()).abs())
                    .fold(0.0, f64::max);
                let slope = got.gradient.iter().zip(&finest.gradient);
                println!(
                    "{name:12} {case:14} {points:3}: {:4} kept  errors {error:.1e} {moment:.1e}  \
                     from 590: E {:+.2} G {:+.2} μEh  |μ| {:+.2e}  |∂G| {:+.2e} of {:.5}, \
                     component {:.1e}",
                    got.points,
                    1e6 * (got.energy - finest.energy),
                    1e6 * (got.solvation - finest.solvation),
                    norm(&got.dipole) - norm(&finest.dipole),
                    norm(&got.gradient) - norm(&finest.gradient),
                    norm(&finest.gradient),
                    slope.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max),
                );
                assert!(error <= ENERGY_BAR, "{case} {points}: {error:e}");
                assert!(moment <= DIPOLE_BAR, "{case} {points}: {moment:e}");
            }
        }
    }
}

#[test]
fn water_at_every_point_count() {
    check("water");
}

#[test]
fn formaldehyde_at_every_point_count() {
    check("formaldehyde");
}

#[test]
fn h2s_at_every_point_count() {
    check("h2s");
}
