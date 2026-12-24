//! `fb_relativistic::ghf` (#6172): the two-component SCF over the
//! one-electron X2C core Hamiltonian with its spin-orbit term.
//!
//! - Against PySCF's `scf.GHF(mol).x2c1e().density_fit()` in the same
//!   fitting set (`reference/ghf.py`): the energy to 1e-8 hartree and every
//!   spinor energy to 1e-6, on water and HBr (cc-pVDZ, cc-pVDZ-JKFIT) and
//!   HI (x2c-SVPall-2c, its acCD set), and on the Br atom (cc-pVDZ) with 5/6
//!   of an electron in each spinor of its open shell.
//! - Over a spin-free core, `fb_host_scf::rhf`'s energy to 1e-9 hartree.
//! - A closed shell's spinors are Kramers pairs, degenerate to 1e-8
//!   hartree, and a guess without the symmetry converges to the same state.
//!
//! `cargo test --test ghf -- --ignored --nocapture` measures what
//! `notes/ghf.md` quotes: TlH, and I and Tl averaged over their p shells.

use std::sync::LazyLock;
use std::time::Instant;

use faer::c64;
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_host_scf::jk::Fit;
use fb_host_scf::rhf::{self, rhf};
use fb_integrals_host::s_overlap::overlap;
use fb_relativistic::ghf::{Ghf, Options, aufbau, averaged_shell, ghf};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::spinor_x2c::{
    NuclearModel, spin_diagonal, spinor_core_hamiltonian, time_reversed,
};
use fb_relativistic::x2c::x2c_core_hamiltonian;

const ENERGY_BAR: f64 = 1e-8;
const SPINOR_BAR: f64 = 1e-6;
const SPIN_FREE_BAR: f64 = 1e-9;
const KRAMERS_BAR: f64 = 1e-8;

const MOLECULES: [(&str, BasisName); 3] = [
    ("water", BasisName::CcPvdz),
    ("hbr", BasisName::CcPvdz),
    ("hi", BasisName::X2cSvpAll2c),
];

/// A molecule's SCF input: everything of [`ghf`]'s but the occupations and
/// the guess.
struct System {
    test: TestMolecule,
    set: BasisName,
    core: Vec<c64>,
    s: Vec<f64>,
    fit: Fit,
}

impl System {
    /// An open shell's: its own fit.
    fn new(name: &str, set: BasisName) -> System {
        let test = molecules::load(name).unwrap();
        let basis = test.basis_in(set, Contraction::Contracted).unwrap();
        let fit = Fit::new(&basis, &test.aux_in(set).unwrap()).unwrap();
        System::over(test, set, fit)
    }

    /// A closed shell's, with the RHF over the spin-free core, whose fit it
    /// takes (HI's is 40 s).
    fn closed(name: &str, set: BasisName) -> (System, rhf::Scf) {
        let test = molecules::load(name).unwrap();
        let closed = rhf(
            &test.molecule,
            &test.basis_in(set, Contraction::Contracted).unwrap(),
            &test.aux_in(set).unwrap(),
            &spin_free_core(&test, set),
            None,
            &rhf::Options::default(),
        )
        .unwrap();
        (System::over(test, set, closed.fit.clone()), closed)
    }

    fn over(test: TestMolecule, set: BasisName, fit: Fit) -> System {
        let basis = test.basis_in(set, Contraction::Contracted).unwrap();
        let core = spinor_core_hamiltonian(
            &set.stamp().unwrap(),
            &test.molecule,
            molecules::light_speed().unwrap(),
            NuclearModel::Point,
        )
        .unwrap();
        let s = unpack_lower(fit.nao(), &overlap(&basis));
        System {
            test,
            set,
            core,
            s,
            fit,
        }
    }

    fn case(&self) -> String {
        self.test.case(self.set, Contraction::Contracted)
    }

    fn electrons(&self) -> usize {
        self.test.molecule.electron_count() as usize
    }

    /// `1 ⊗ D / 2` of the SAD density.
    fn sad_guess(&self) -> Vec<c64> {
        let basis = self
            .test
            .basis_in(self.set, Contraction::Contracted)
            .unwrap();
        let d = fb_stamps::sad_density(
            &basis,
            self.test.molecule.atoms(),
            Some(fb_io::sad::builtin_sad_density),
        )
        .unwrap();
        spin_guess(&d, [0.5, 0.5])
    }

    fn solve(&self, core: &[c64], occupations: &[f64], guess: &[c64], options: &Options) -> Ghf {
        ghf(
            core,
            &self.s,
            &self.fit,
            nuclear_repulsion_energy(&self.test.molecule),
            occupations,
            guess,
            options,
        )
        .unwrap()
    }
}

/// The spin-free X2C core Hamiltonian, contracted.
fn spin_free_core(test: &TestMolecule, set: BasisName) -> Vec<f64> {
    x2c_core_hamiltonian(
        &set.stamp().unwrap(),
        &test.molecule,
        molecules::light_speed().unwrap(),
    )
    .unwrap()
}

/// `diag(a, b) ⊗ D`, `[a, b]` the spins' shares.
fn spin_guess(d: &[f64], shares: [f64; 2]) -> Vec<c64> {
    let n = d.len().isqrt();
    let mut guess = spin_diagonal(d, n);
    for (k, z) in guess.iter_mut().enumerate() {
        *z *= shares[k / (2 * n * n)];
    }
    guess
}

/// Each of [`MOLECULES`]' input, its RHF over the spin-free core, and its
/// GHF from that RHF's density, solved once for every test here.
static SOLVED: LazyLock<Vec<(System, rhf::Scf, Ghf)>> = LazyLock::new(|| {
    MOLECULES
        .iter()
        .map(|&(name, set)| {
            let start = Instant::now();
            let (system, closed) = System::closed(name, set);
            let input = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let solved = system.solve(
                &system.core,
                &aufbau(system.electrons()),
                &spin_guess(&closed.density, [0.5, 0.5]),
                &Options::default(),
            );
            println!(
                "{:27} fit, h and RHF {input:.1} s, GHF {:.1} s",
                system.case(),
                start.elapsed().as_secs_f64()
            );
            (system, closed, solved)
        })
        .collect()
});

/// The largest gap between spinors `2i` and `2i + 1`.
fn kramers_splitting(spinor_energies: &[f64]) -> f64 {
    spinor_energies
        .chunks_exact(2)
        .fold(0.0, |max, pair| max.max(pair[1] - pair[0]))
}

/// `max |D − Θ D Θ⁻¹|`.
fn time_odd(d: &[c64]) -> f64 {
    d.iter()
        .zip(time_reversed(d, (d.len() / 4).isqrt()))
        .fold(0.0, |max, (a, b)| max.max((a - b).norm()))
}

/// The errors of the energy and of the worst spinor energy against
/// `reference/ghf.py`'s, printed with the worst occupied one's.
fn reference_errors(case: &str, got: &Ghf) -> (f64, f64) {
    let reference = molecules::read_json("ghf/energies.json").unwrap();
    let want = &reference[case];
    let energy = (got.energy - want["energy"].as_f64().unwrap()).abs();
    let spinors: Vec<f64> = want["spinor_energies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_f64().unwrap())
        .collect();
    assert_eq!(spinors.len(), got.nmo(), "{case}");
    let worst = |count: usize| {
        got.spinor_energies[..count]
            .iter()
            .zip(&spinors)
            .fold(0.0_f64, |max, (g, w)| max.max((g - w).abs()))
    };
    let spinor = worst(got.nmo());
    let occupied = worst(got.occupations.iter().filter(|&&f| f > 0.0).count());
    println!(
        "{case:27} E {:.10}  ΔE {energy:.1e}  Δε {spinor:.1e} (occupied {occupied:.1e})  {} builds",
        got.energy, got.iterations
    );
    (energy, spinor)
}

fn hold_to_reference(case: &str, got: &Ghf) {
    let (energy, spinor) = reference_errors(case, got);
    assert!(energy <= ENERGY_BAR, "{case}: the energy is {energy:e} off");
    assert!(
        spinor <= SPINOR_BAR,
        "{case}: a spinor energy is {spinor:e} off"
    );
}

#[test]
fn closed_shells_match_pyscfs_ghf() {
    for (system, _, solved) in SOLVED.iter() {
        hold_to_reference(&system.case(), solved);
    }
}

#[test]
fn an_averaged_p_shell_matches_pyscfs_ghf() {
    let br = System::new("br", BasisName::CcPvdz);
    let solved = br.solve(
        &br.core,
        &averaged_shell(30, 6, 5),
        &br.sad_guess(),
        &Options::default(),
    );
    println!(
        "4p {:?}, sublevels within {:.1e}",
        [30, 32].map(|i| solved.spinor_energies[i]),
        kramers_splitting(&solved.spinor_energies)
    );
    hold_to_reference("br_contracted", &solved);
}

/// From the SAD density, not the RHF's: the loop runs.
#[test]
fn a_spin_free_core_gives_the_rhf_energy() {
    for (system, closed, _) in SOLVED.iter() {
        let core = spin_diagonal(&spin_free_core(&system.test, system.set), system.fit.nao());
        let solved = system.solve(
            &core,
            &aufbau(system.electrons()),
            &system.sad_guess(),
            &Options::default(),
        );
        let error = (solved.energy - closed.energy).abs();
        println!(
            "{:27} {error:.1e}  {} builds (the RHF's {})",
            system.case(),
            solved.iterations,
            closed.iterations
        );
        assert!(error <= SPIN_FREE_BAR, "{}: {error:e}", system.case());
    }
}

#[test]
fn closed_shells_are_kramers_pairs() {
    for (system, _, solved) in SOLVED.iter() {
        let splitting = kramers_splitting(&solved.spinor_energies);
        println!(
            "{:27} pairs within {splitting:.1e}, D's time-odd part {:.1e}",
            system.case(),
            time_odd(&solved.density)
        );
        assert!(splitting <= KRAMERS_BAR, "{}: {splitting:e}", system.case());
    }
}

/// A guess with 0.6 of the density in alpha: no restriction, and the loop
/// loses the polarization by itself.
#[test]
fn a_guess_without_time_reversal_converges_to_the_same_state() {
    for (system, closed, solved) in SOLVED.iter() {
        let polarized = system.solve(
            &system.core,
            &aufbau(system.electrons()),
            &spin_guess(&closed.density, [0.6, 0.4]),
            &Options::default(),
        );
        let error = (polarized.energy - solved.energy).abs();
        let splitting = kramers_splitting(&polarized.spinor_energies);
        println!(
            "{:27} ΔE {error:.1e}, pairs within {splitting:.1e}, {} builds",
            system.case(),
            polarized.iterations
        );
        assert!(error <= ENERGY_BAR, "{}: {error:e}", system.case());
        assert!(splitting <= KRAMERS_BAR, "{}: {splitting:e}", system.case());
    }
}

/// `W = C f ε C†` is `D F D` at integer occupations (`D` idempotent over
/// `S`), and both run at the gradient's 1e-10.
#[test]
fn the_energy_weighted_density_is_dfd() {
    let tight = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    for (system, _, solved) in SOLVED.iter() {
        let tight = system.solve(
            &system.core,
            &aufbau(system.electrons()),
            &solved.density,
            &tight,
        );
        let m = 2 * system.fit.nao();
        let view = |a| faer::MatRef::from_column_major_slice(a, m, m);
        let want = view(&tight.density) * view(&tight.fock) * view(&tight.density);
        let w = tight.energy_weighted_density();
        let (mut error, mut scale) = (0.0_f64, 0.0_f64);
        for j in 0..m {
            for i in 0..m {
                error = error.max((w[i + m * j] - want[(i, j)]).norm());
                scale = scale.max(w[i + m * j].norm());
            }
        }
        println!("{:27} {:.1e} of {scale:.1e}", system.case(), error / scale);
        assert!(error <= 1e-9 * scale, "{}: {error:e}", system.case());
    }
}

/// The note's TlH: its error and times, no bar. The elements of `h` are
/// good to 1e-5 hartree here (`notes/spinor_x2c.md`, "TlH").
#[test]
#[ignore = "a measurement for the note, no bar"]
fn tlh_error_and_time() {
    let start = Instant::now();
    let (system, closed) = System::closed("tlh", BasisName::X2cSvpAll2c);
    println!(
        "fit, h and RHF {:.10}, {} builds, {:.1} s",
        closed.energy,
        closed.iterations,
        start.elapsed().as_secs_f64()
    );
    let start = Instant::now();
    let solved = system.solve(
        &system.core,
        &aufbau(system.electrons()),
        &spin_guess(&closed.density, [0.5, 0.5]),
        &Options::default(),
    );
    println!(
        "GHF {:.1} s, pairs within {:.1e} (occupied {:.1e}), D's time-odd part {:.1e}",
        start.elapsed().as_secs_f64(),
        kramers_splitting(&solved.spinor_energies),
        kramers_splitting(&solved.spinor_energies[..system.electrons()]),
        time_odd(&solved.density)
    );
    reference_errors(&system.case(), &solved);
}

/// The note's I and Tl, from the SAD density at 1e-10: that the averaged
/// heavy atoms converge, and their p levels.
#[test]
#[ignore = "a measurement for the note, no bar"]
fn averaged_heavy_atoms() {
    for (name, core, electrons) in [("i", 48, 5), ("tl", 80, 1)] {
        let system = System::new(name, BasisName::X2cSvpAll2c);
        let start = Instant::now();
        let solved = system.solve(
            &system.core,
            &averaged_shell(core, 6, electrons),
            &system.sad_guess(),
            &Options {
                tolerance: 1e-10,
                ..Options::default()
            },
        );
        println!(
            "{name}: E {:.8}, {} builds, {:.1} s, around the p shell {:.6?}",
            solved.energy,
            solved.iterations,
            start.elapsed().as_secs_f64(),
            &solved.spinor_energies[core - 2..core + 8]
        );
    }
}
