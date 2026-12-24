//! `fb_solvation::smd_hessian` (#6405): water and formaldehyde in water, H2S
//! in toluene, at SCFs converged to 1e-10.
//!
//! - **(a)** three columns each against the difference of
//!   `smd_gradient::gradient`, five-point at 1e-3 bohr, the surface, its
//!   equations and the SCF redone at each displacement: 1e-6 hartree/bohr²;
//! - **(c)** symmetric as it stands: 1e-8, and its sums over the atoms zero:
//!   1e-8;
//! - against PySCF's (`reference/smd_hessian.py`): the electrostatic part
//!   1e-6; `G_CDS`'s, which PySCF differences, that difference's own error,
//!   which the golden states.
//!
//! By hand, `--ignored`: what `solvent_hessian` takes at 302 and 590 points a
//! sphere, and what the count changes in the matrix.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::cphf;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_integrals_host::df_hessian::{sum_rule, symmetrize};
use fb_solvation::cds_hessian::free_energy_hessian;
use fb_solvation::energy::Pcm;
use fb_solvation::hessian::solvent_hessian;
use fb_solvation::reference;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::smd::{self, Solvent};
use fb_solvation::smd_gradient::{Smd, gradient, smd_rhf};
use fb_solvation::smd_hessian::hessian;
use fb_solvation::surface::Options;
use rayon::prelude::*;
use serde_json::Value;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-8;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 1e-3;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    largest(got.iter().zip(want).map(|(a, b)| a - b))
}

/// `test` with coordinate `3 A + k` moved by `by` bohr.
fn displaced(test: &TestMolecule, coordinate: usize, by: f64) -> TestMolecule {
    let mut atoms: Vec<Atom> = test.molecule.atoms().to_vec();
    let r = atoms[coordinate / 3].position;
    let mut r = [r.x, r.y, r.z];
    r[coordinate % 3] += by;
    let [x, y, z] = r;
    atoms[coordinate / 3].position = Double3 { x, y, z };
    TestMolecule {
        molecule: Molecule::new(atoms, 0, 1),
        ..test.clone()
    }
}

fn solvent(name: &str) -> Solvent {
    let mut solvents = smd::solvents().unwrap().into_iter();
    solvents.find(|s| s.name == name).unwrap()
}

fn scf_options() -> rhf::Options {
    rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    }
}

fn converged(test: &TestMolecule, solvent: &Solvent) -> Smd {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    smd_rhf(&test.molecule, &basis, &aux, &core, solvent, &scf_options()).unwrap()
}

fn check(name: &str, solvent_name: &str, columns: [usize; 3]) {
    let test = molecules::load(name).unwrap();
    let solvent = solvent(solvent_name);
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let size = 3 * test.molecule.atoms().len();
    let smd = converged(&test, &solvent);
    let start = Instant::now();
    let got = hessian(
        &test.molecule,
        &basis,
        &aux,
        &smd,
        &cphf::Options::default(),
    )
    .unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let h = &got.total;

    let difference = columns.into_par_iter().map(|x| {
        let at = |t: f64| {
            let there = displaced(&test, x, t * STEP);
            let (basis, aux) = (there.basis().unwrap(), there.aux().unwrap());
            let smd = converged(&there, &solvent);
            let gradient = gradient(&there.molecule, &basis, &aux, &smd);
            gradient.unwrap().total
        };
        let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
        largest((0..size).map(|r| {
            let want = (8.0 * (p1[r] - m1[r]) - (p2[r] - m2[r])) / (12.0 * STEP);
            h[r * size + x] - want
        }))
    });
    let difference = largest(difference.collect::<Vec<f64>>());

    let golden = reference::read_json(&format!("smd_hessian/{name}_{solvent_name}.json")).unwrap();
    let read = |key: &str| -> Vec<f64> {
        let rows = golden[key].as_array().unwrap().iter();
        rows.flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    let own = golden.get("cds_error").and_then(Value::as_f64).unwrap();
    let cds = free_energy_hessian(&test.molecule, &solvent).unwrap();
    let electrostatic: Vec<f64> = h.iter().zip(&cds).map(|(h, c)| h - c).collect();
    let pyscf = error(&electrostatic, &read("electrostatic"));
    let pyscf_cds = error(&cds, &read("cds"));
    let shift = sum_rule(h, size);
    let skew = symmetrize(&mut h.clone(), size);
    println!(
        "{name:13} {solvent_name:8} {} points, {seconds:.1} s, |H|∞ {:.6}  SMD's explicit {:.6}  \
         G_CDS {:.2e}  difference {difference:.1e}  PySCF {pyscf:.1e}, G_CDS {pyscf_cds:.2e} \
         (its own {own:.2e})  asymmetry {skew:.1e}  translation {shift:.1e}",
        smd.pcm.surface.len(),
        largest(h.iter().copied()),
        largest(got.hook.unwrap()),
        largest(cds.iter().copied()),
    );
    assert!(difference <= BAR, "{name}: {difference:e}");
    assert!(pyscf <= BAR, "{name}: PySCF {pyscf:e}");
    // The two estimates of that error differ by the golden's own rounding.
    assert!(pyscf_cds <= 1.1 * own, "{name}: G_CDS {pyscf_cds:e}");
    assert!(skew <= INVARIANCE_BAR, "{name}: asymmetry {skew:e}");
    assert!(shift <= INVARIANCE_BAR, "{name}: translation {shift:e}");
}

#[test]
fn smds_hessian_water() {
    check("water", "water", [0, 4, 8]);
}

#[test]
fn smds_hessian_formaldehyde() {
    check("formaldehyde", "water", [2, 3, 10]);
}

#[test]
fn smds_hessian_h2s() {
    check("h2s", "toluene", [2, 4, 8]);
}

/// The process's peak resident memory since the last [`reset_peak`], MiB.
/// `MALLOC_MMAP_THRESHOLD_=65536` has a freed array leave it at once: without
/// it the SCF's freed ones hide what comes after.
fn peak() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM")).unwrap();
    let kib = line.split_whitespace().nth(1).unwrap();
    kib.parse::<f64>().unwrap() / 1024.0
}

fn reset_peak() {
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
}

#[test]
#[ignore = "a measurement, by hand: MALLOC_MMAP_THRESHOLD_=65536 with --ignored --nocapture --test-threads=1"]
fn what_the_point_count_costs_and_changes() {
    for (name, solvent_name) in [
        ("water", "water"),
        ("formaldehyde", "water"),
        ("h2s", "toluene"),
    ] {
        let test = molecules::load(name).unwrap();
        let (molecule, solvent) = (&test.molecule, solvent(solvent_name));
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, molecule);
        let matrices = [302, 590].map(|points_per_sphere| {
            let cavity = Options {
                points_per_sphere,
                ..smd::options(molecule, &solvent).unwrap()
            };
            let mut smd = converged(&test, &solvent);
            let (method, epsilon) = (smd.pcm.method, smd.pcm.epsilon);
            smd.pcm = Pcm::new(molecule, &basis, method, epsilon, &cavity).unwrap();
            let solvated = solvated_rhf(molecule, &basis, &aux, &core, &smd.pcm, &scf_options());
            smd.solvated = solvated.unwrap();
            reset_peak();
            let (before, start) = (peak(), Instant::now());
            solvent_hessian(&smd.pcm, &smd.solvated.scf.density).unwrap();
            let (seconds, memory) = (start.elapsed().as_secs_f64(), peak() - before);
            let start = Instant::now();
            let got = hessian(molecule, &basis, &aux, &smd, &cphf::Options::default()).unwrap();
            println!(
                "{name:13} {solvent_name:8} {points_per_sphere} a sphere, {} points: \
                 solvent_hessian {seconds:.2} s, {memory:.0} MiB; all {:.1} s; E {:.8}",
                smd.pcm.surface.len(),
                start.elapsed().as_secs_f64(),
                smd.energy(),
            );
            got.total
        });
        println!(
            "{name:13} {solvent_name:8} 302 points change it by {:.1e}",
            error(&matrices[0], &matrices[1])
        );
    }
}
