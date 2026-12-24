//! The two-component track measured on heavy atoms (#6178;
//! `notes/spinor_heavy.md`): spin-orbit coupling in the SCF against the
//! first order, over the `ghf` of an atom averaged over its p shell.
//!
//! - Br, I and Tl: the ²P splitting of p⁵ or p¹, bare and screened, in the
//!   spin-free X2C orbitals (first order) and in the two-component ones
//!   (SCF), against `reference/spinor_heavy.py` (PySCF's GHF with the same
//!   occupations and fitting set, and the one-hole formula) to 0.5 cm⁻¹.
//!   The levels are `spinor_ci`'s, 1e-8 hartree in each is 0.002 cm⁻¹; the
//!   rest of the bar is the orbitals' convergence, which the splitting is
//!   linear in: the reference's residual is under 1e-7 hartree, over a gap
//!   of 0.3 and times a coupling of a hartree 0.07 cm⁻¹.
//! - HBr at the four distances of its curve, over the molecule's decoupling
//!   and the atom-by-atom one: the energies to 1e-8 hartree and the occupied
//!   spinor energies to 1e-6, `ghf`'s bars. `r_e` and the force constant are
//!   printed beside the reference's.
//! - A single atom's two decouplings are the same bits.
//!
//! The screening is `spinor_dlu::screening` at the density of the atom's own
//! spin-free run. By hand, for their minutes: Tl, the heavier hydrides (no
//! bar: TlH's and AuH's `h` are not good to one) and the ratio against the
//! coupling's strength,
//! `cargo test --test spinor_heavy -- --ignored --nocapture --test-threads 1`.

use std::time::Instant;

use faer::c64;
use fb_basis::BasisStamp;
use fb_basis::molecule::atom::Atom;
use fb_basis::molecule::{Molecule, nuclear_charge, nuclear_repulsion_energy};
use fb_host_scf::jk::Fit;
use fb_integrals_host::s_overlap::overlap;
use fb_relativistic::ghf::{Ghf, Options, aufbau, averaged_shell, ghf};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction, uncontracted};
use fb_relativistic::spinor_ci::{active_space, spinor_ci};
use fb_relativistic::spinor_dlu::{screening, spinor_dlu_parts};
use fb_relativistic::spinor_x2c::{
    NuclearModel, add_spin_orbit, spin_block, spin_diagonal, spinor_core_hamiltonian,
};
use fb_relativistic::x2c::{uncontraction, x2c_core_hamiltonian};
use serde_json::Value;

const SPLITTING_BAR: f64 = 0.5;
const ENERGY_BAR: f64 = 1e-8;
const SPINOR_BAR: f64 = 1e-6;
/// Between the levels' rounding and the splittings, 1.5e-2 hartree and up.
const DEGENERATE: f64 = 1e-6;
const HYDRIDE_SET: BasisName = BasisName::X2cSvpAll2c;
/// The point of a hydride's curve whose spinor energies the reference keeps.
const SPINORS_AT: usize = 2;
const HARTREE_TO_CM: f64 = 219_474.631_370_2;
/// Over the rounding floor of I's residual in its uncontracted 2c set, 4e-10.
const TOLERANCE: f64 = 1e-9;
/// Uncontracted Tl's: its residual's rounding floor is 9e-9, cond(S) being
/// 4e12.
const TOLERANCE_TL: f64 = 1e-7;

/// Of an element: the filled spinors below the open shell, the shell's
/// spinors and its electrons. Au is 5d¹⁰ 6s¹.
fn shell(z: i32) -> (usize, usize, usize) {
    match z {
        1 => (0, 2, 1),
        35 => (30, 6, 5),
        53 => (48, 6, 5),
        79 => (78, 2, 1),
        81 => (80, 6, 1),
        _ => panic!("Z = {z} is not in the table"),
    }
}

/// What every SCF over one molecule and basis shares.
struct System {
    molecule: Molecule,
    /// The orbital set, uncontracted already if the case is.
    stamp: BasisStamp,
    s: Vec<f64>,
    fit: Fit,
    tolerance: f64,
}

impl System {
    fn new(molecule: Molecule, set: BasisName, contraction: Contraction) -> System {
        let stamp = match contraction {
            Contraction::Contracted => set.stamp().unwrap(),
            Contraction::Uncontracted => uncontracted(&set.stamp().unwrap()),
        };
        let place = |stamp: &BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
        let basis = place(&stamp);
        let fit = Fit::new(&basis, &place(&set.aux_stamp().unwrap())).unwrap();
        let s = unpack_lower(fit.nao(), &overlap(&basis));
        System {
            molecule,
            stamp,
            s,
            fit,
            tolerance: TOLERANCE,
        }
    }

    fn solve(&self, core: &[c64], occupations: &[f64], guess: &[c64]) -> Ghf {
        ghf(
            core,
            &self.s,
            &self.fit,
            nuclear_repulsion_energy(&self.molecule),
            occupations,
            guess,
            &Options {
                tolerance: self.tolerance,
                ..Options::default()
            },
        )
        .unwrap()
    }

    fn spin_free_core(&self) -> Vec<c64> {
        let c = molecules::light_speed().unwrap();
        let h = x2c_core_hamiltonian(&self.stamp, &self.molecule, c).unwrap();
        spin_diagonal(&h, self.fit.nao())
    }

    fn molecular_core(&self) -> Vec<c64> {
        let c = molecules::light_speed().unwrap();
        spinor_core_hamiltonian(&self.stamp, &self.molecule, c, NuclearModel::Point).unwrap()
    }

    fn atomic_core(&self) -> Vec<c64> {
        let c = molecules::light_speed().unwrap();
        spinor_dlu_parts(&self.stamp, &self.molecule, c, NuclearModel::Point)
            .unwrap()
            .core_hamiltonian()
    }

    /// The SAD density of the contracted `set`, over this system's functions:
    /// Tl's own SAD does not converge over the uncontracted set.
    fn sad(&self, set: BasisName, contraction: Contraction) -> Vec<f64> {
        let contracted = set.stamp().unwrap();
        let basis = contracted
            .primitive_normalized()
            .place(&self.molecule)
            .unwrap();
        let d = fb_stamps::sad_density(
            &basis,
            self.molecule.atoms(),
            Some(fb_io::sad::builtin_sad_density),
        )
        .unwrap();
        if contraction == Contraction::Contracted {
            return d;
        }
        // P D Pᵀ.
        let u = uncontraction(&contracted, &self.molecule).unwrap();
        let (rows, n) = (u.n_uncontracted, u.n_contracted);
        let p = faer::MatRef::from_column_major_slice(&u.p, rows, n);
        let full = p * faer::MatRef::from_column_major_slice(&d, n, n) * p.transpose();
        (0..rows * rows)
            .map(|k| full[(k % rows, k / rows)])
            .collect()
    }

    /// The atom averaged over its open shell, over the spin-free `h`.
    fn averaged_spin_free(&self, set: BasisName, contraction: Contraction) -> Ghf {
        let mut guess = spin_diagonal(&self.sad(set, contraction), self.fit.nao());
        guess.iter_mut().for_each(|z| *z *= 0.5);
        self.solve(&self.spin_free_core(), &self.shell_occupations(), &guess)
    }

    fn shell_occupations(&self) -> Vec<f64> {
        let (core, spinors, electrons) = shell(nuclear_charge(&self.molecule.atoms()[0]));
        averaged_shell(core, spinors, electrons)
    }

    /// The X2C-AMFI blocks of `density`, two-component.
    fn screening(&self, density: &[c64]) -> [Vec<f64>; 3] {
        let n = self.fit.nao();
        let (a, b) = (spin_block(density, n, 0, 0), spin_block(density, n, 1, 1));
        let total: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a.re + b.re).collect();
        let c = molecules::light_speed().unwrap();
        screening(&self.stamp, &self.molecule, c, &total).unwrap()
    }

    /// The levels, J = 1/2 first, of the open p shell of `orbitals` under
    /// `core`.
    fn levels(&self, core: &[c64], orbitals: &Ghf) -> [f64; 2] {
        let (closed, spinors, electrons) = shell(nuclear_charge(&self.molecule.atoms()[0]));
        let rows = 2 * self.fit.nao();
        let (closed, rest) = orbitals.c.split_at(rows * closed);
        let space = active_space(&self.fit, core, 0.0, closed, &rest[..rows * spinors]);
        let levels = spinor_ci(&space, electrons).unwrap().levels(DEGENERATE);
        let of = |degeneracy| {
            let mut found = levels.iter().filter(|l| l.degeneracy() == degeneracy);
            let energy = found.next().expect("the shell has the level").energy;
            assert!(found.next().is_none());
            energy
        };
        assert_eq!(levels.len(), 2);
        [of(2), of(4)]
    }
}

fn screened(core: &[c64], h2e: &[Vec<f64>; 3]) -> Vec<c64> {
    let mut h = core.to_vec();
    add_spin_orbit(&mut h, h2e[0].len().isqrt(), h2e);
    h
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

/// One atom's four splittings against the reference's.
fn check_atom(name: &str, set: BasisName, contraction: Contraction, tolerance: f64) {
    let start = Instant::now();
    let test = molecules::load(name).unwrap();
    let case = test.case(set, contraction);
    let want = &molecules::read_json("spinor_heavy/atoms.json").unwrap()[&case]["fitted"];
    let mut system = System::new(test.molecule, set, contraction);
    system.tolerance = tolerance;
    let fitted = start.elapsed().as_secs_f64();
    let spin_free = system.averaged_spin_free(set, contraction);
    let bare = system.molecular_core();
    assert_eq!(
        bare,
        system.atomic_core(),
        "{case}: one atom, one decoupling"
    );
    let h2e = system.screening(&spin_free.density);
    for (operator, core) in [("bare", bare.clone()), ("screened", screened(&bare, &h2e))] {
        let relaxed = system.solve(&core, &system.shell_occupations(), &spin_free.density);
        for (what, orbitals) in [("first_order", &spin_free), ("scf", &relaxed)] {
            let levels = system.levels(&core, orbitals);
            let splitting = (levels[1] - levels[0]).abs() * HARTREE_TO_CM;
            let want = &want[operator][what];
            let error = (splitting - number(&want["splitting_cm"])).abs();
            let worst = (0..2).fold(0.0_f64, |m, i| {
                m.max((levels[i] - number(&want["levels"][i])).abs())
            });
            println!(
                "{case:36} {operator:8} {what:11} {splitting:9.2} cm⁻¹  error {error:.1e}, \
                 levels {worst:.1e} hartree, {} builds",
                orbitals.iterations
            );
            assert!(
                error <= SPLITTING_BAR,
                "{case} {operator} {what}: {error} cm⁻¹"
            );
        }
    }
    println!(
        "{case}: the fit {fitted:.1} s, in all {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// The atom of nuclear charge and position `atom` alone.
fn alone(atom: &Atom) -> Molecule {
    Molecule::new(vec![*atom], 0, 2)
}

/// `h2e` of a hydride from its atoms' own spin-free runs, on the diagonal.
fn hydride_screening(molecule: &Molecule) -> [Vec<f64>; 3] {
    let blocks: Vec<[Vec<f64>; 3]> = molecule
        .atoms()
        .iter()
        .map(|atom| {
            let system = System::new(alone(atom), HYDRIDE_SET, Contraction::Contracted);
            let run = system.averaged_spin_free(HYDRIDE_SET, Contraction::Contracted);
            system.screening(&run.density)
        })
        .collect();
    let sizes: Vec<usize> = blocks.iter().map(|b| b[0].len().isqrt()).collect();
    let n: usize = sizes.iter().sum();
    std::array::from_fn(|k| {
        let mut out = vec![0.0; n * n];
        let mut at = 0;
        for (block, &size) in blocks.iter().zip(&sizes) {
            for (j, column) in block[k].chunks_exact(size).enumerate() {
                out[(at + j) * n + at..][..size].copy_from_slice(column);
            }
            at += size;
        }
        out
    })
}

const HAMILTONIANS: [&str; 5] = [
    "spin_free",
    "molecular_bare",
    "molecular_screened",
    "atomic_bare",
    "atomic_screened",
];

/// `(r_e, k)`: the minimum of the cubic through the energies `e` at
/// `r[2] + (−2, −1, 0, 1) h`, and its second derivative there.
fn minimum(r: &[f64], e: &[f64]) -> (f64, f64) {
    let h = r[1] - r[0];
    let first = (e[0] - 6.0 * e[1] + 3.0 * e[2] + 2.0 * e[3]) / 6.0;
    let second = e[1] - 2.0 * e[2] + e[3];
    let third = e[3] - 3.0 * e[2] + 3.0 * e[1] - e[0];
    let x = -2.0 * first / (second + (second * second - 2.0 * first * third).sqrt());
    (r[2] + h * x, (second + third * x) / (h * h))
}

/// A hydride's five curves against the reference's energies and, at
/// [`SPINORS_AT`], its occupied spinor energies; the largest error of each
/// kind, hartree.
fn compare_hydride(name: &str) -> (f64, f64) {
    let want = &molecules::read_json("spinor_heavy/hydrides.json").unwrap()[name];
    let test = molecules::load(name).unwrap();
    let h2e = hydride_screening(&test.molecule);
    let electrons = test.molecule.electron_count() as usize;
    let (mut energy_error, mut spinor_error) = (0.0_f64, 0.0_f64);
    let distances: Vec<f64> = (0..4).map(|at| number(&want["distances"][at])).collect();
    let mut energies = [[0.0; 4]; 5];
    for (at, &distance) in distances.iter().enumerate() {
        let start = Instant::now();
        let mut atoms = test.molecule.atoms().to_vec();
        for (atom, z) in atoms.iter_mut().zip([0.0, distance]) {
            (atom.position.x, atom.position.y, atom.position.z) = (0.0, 0.0, z);
        }
        let system = System::new(
            Molecule::new(atoms, 0, 1),
            HYDRIDE_SET,
            Contraction::Contracted,
        );
        let (molecular, atomic) = (system.molecular_core(), system.atomic_core());
        let mut density = spin_diagonal(
            &system.sad(HYDRIDE_SET, Contraction::Contracted),
            system.fit.nao(),
        );
        density.iter_mut().for_each(|z| *z *= 0.5);
        let cores = [
            system.spin_free_core(),
            molecular.clone(),
            screened(&molecular, &h2e),
            atomic.clone(),
            screened(&atomic, &h2e),
        ];
        for ((label, core), curve) in HAMILTONIANS.iter().zip(cores).zip(&mut energies) {
            let run = system.solve(&core, &aufbau(electrons), &density);
            density = run.density;
            curve[at] = run.energy;
            let error = (run.energy - number(&want[*label]["energies"][at])).abs();
            print!(
                "{name} at {distance:.2} {label:18} E {:.8}  ΔE {error:.1e}",
                run.energy
            );
            energy_error = energy_error.max(error);
            if at == SPINORS_AT {
                let spinors = want[*label]["spinor_energies"].as_array().unwrap();
                assert_eq!(2 * spinors.len(), electrons);
                let error = (0..electrons).fold(0.0_f64, |m, i| {
                    m.max((run.spinor_energies[i] - number(&spinors[i / 2])).abs())
                });
                print!("  Δε {error:.1e}");
                spinor_error = spinor_error.max(error);
            }
            println!();
        }
        println!(
            "{name} at {distance:.2} bohr: {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
    for (label, curve) in HAMILTONIANS.iter().zip(&energies) {
        let (r, k) = minimum(&distances, curve);
        let of = |what: &str| number(&want[*label][what]);
        println!(
            "{name} {label:18} r_e {r:.6} (reference {:.6}) bohr, k {k:.6} ({:.6}) hartree/bohr²",
            of("r_e"),
            of("k")
        );
    }
    (energy_error, spinor_error)
}

#[test]
fn bromine() {
    check_atom(
        "br",
        BasisName::CcPvdz,
        Contraction::Uncontracted,
        TOLERANCE,
    );
    check_atom(
        "br",
        BasisName::X2cSvpAll2c,
        Contraction::Contracted,
        TOLERANCE,
    );
    check_atom(
        "br",
        BasisName::X2cSvpAll2c,
        Contraction::Uncontracted,
        TOLERANCE,
    );
}

#[test]
fn iodine() {
    check_atom(
        "i",
        BasisName::X2cSvpAll,
        Contraction::Uncontracted,
        TOLERANCE,
    );
    check_atom(
        "i",
        BasisName::X2cSvpAll2c,
        Contraction::Contracted,
        TOLERANCE,
    );
    check_atom(
        "i",
        BasisName::X2cSvpAll2c,
        Contraction::Uncontracted,
        TOLERANCE,
    );
}

#[test]
#[ignore = "minutes: N = 240; by hand for the note"]
fn thallium_uncontracted() {
    check_atom(
        "tl",
        BasisName::X2cSvpAll2c,
        Contraction::Uncontracted,
        TOLERANCE_TL,
    );
}

#[test]
#[ignore = "minutes: Tl's contracted three-centre integrals; by hand for the note"]
fn thallium_contracted() {
    check_atom(
        "tl",
        BasisName::X2cSvpAll2c,
        Contraction::Contracted,
        TOLERANCE,
    );
}

#[test]
fn hydrogen_bromide() {
    let (energy, spinor) = compare_hydride("hbr");
    assert!(energy <= ENERGY_BAR, "{energy:e} hartree");
    assert!(spinor <= SPINOR_BAR, "{spinor:e} hartree");
}

#[test]
#[ignore = "an hour: contracted three-centre integrals; by hand for the note"]
fn heavier_hydrides() {
    for name in ["hi", "tlh", "auh"] {
        let (energy, spinor) = compare_hydride(name);
        println!("{name}: energies within {energy:.1e}, spinors within {spinor:.1e} hartree");
    }
}

/// The SCF's splitting over the first order's with the two-component part of
/// the screened `h` scaled by `λ`: what is left at small `λ` is linear in the
/// coupling, the orbitals' response the first order leaves out.
#[test]
#[ignore = "a measurement for the note, no bar"]
fn the_ratio_against_the_coupling() {
    let contraction = Contraction::Uncontracted;
    for (name, set, tolerance) in [
        ("br", BasisName::CcPvdz, TOLERANCE),
        ("i", BasisName::X2cSvpAll, TOLERANCE),
        ("tl", BasisName::X2cSvpAll2c, TOLERANCE_TL),
    ] {
        let mut system = System::new(molecules::load(name).unwrap().molecule, set, contraction);
        system.tolerance = tolerance;
        let spin_free = system.averaged_spin_free(set, contraction);
        let from = system.spin_free_core();
        let to = screened(
            &system.molecular_core(),
            &system.screening(&spin_free.density),
        );
        for lambda in [0.1, 0.5, 1.0] {
            let core: Vec<c64> = from
                .iter()
                .zip(&to)
                .map(|(a, b)| a + (b - a) * lambda)
                .collect();
            let relaxed = system.solve(&core, &system.shell_occupations(), &spin_free.density);
            let [first, scf] = [&spin_free, &relaxed].map(|orbitals| {
                let levels = system.levels(&core, orbitals);
                (levels[1] - levels[0]).abs() * HARTREE_TO_CM
            });
            println!(
                "{name} λ {lambda}: first order {first:.2}, SCF {scf:.2} cm⁻¹, ratio {:.4}",
                scf / first
            );
        }
    }
}
