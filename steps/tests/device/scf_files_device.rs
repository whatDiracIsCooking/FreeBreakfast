//! The SCF's files on a card (tier 4): its round trip through
//! `common::round_trip` (`docs/step_files.md`, "The round-trip tests"),
//! water's closed shell under `[scf]` with `[gradient]` with the gradient
//! downstream of the loaded SCF, and the water cation's doublet with its
//! `fock.npy`; both cc-pVDZ over cc-pVDZ-JKFIT.
//!
//! **The bars, by analysis, one run each.** What a load reads from a file
//! is bitwise: C, ε, the open shell's Fock matrix and every scalar of
//! `scf.json` are the bytes the first run wrote, read back with no
//! arithmetic between them (serde_json writes each double in its shortest
//! round-trip form and reads it back exactly). The load runs no loop, so
//! its step has no `loop` scope. D, which a load rebuilds from C on gpu0 by the loop's routine, is
//! held to `rohf_device.rs`'s density bar, `1e-12 max|D|`: the closed
//! shell's is the same product of the same C, and the open shell's is
//! formed from the published C, whose open columns the canonicalization
//! rotated after the run formed its D, a rotation that leaves D but for
//! round-off. The gradient after the loaded SCF is held to
//! `gradient_device.rs`'s bar on each component, 1e-8 hartree/bohr: it
//! reads C and D, the first bitwise and the second within round-off.
//!
//! Under the NaN fill and the allocation record every test binary of the
//! steps installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;
use fb_steps::Scf;
use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Gradient, Run, ScfStep};

use common::{max_abs, max_abs_difference};

/// D's bar, relative to its largest element: `rohf_device.rs`'s.
const DENSITY_BAR: f64 = 1e-12;
/// The gradient's bar on each component, hartree/bohr:
/// `gradient_device.rs`'s.
const GRADIENT_BAR: f64 = 1e-8;

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The loaded SCF's `Output` against the one that ran: every field read
/// from a file bitwise, no loop run, and D at its bar. `name` labels
/// the report.
fn loaded_equals_ran(name: &str, ran: &Run, loaded: &Run) {
    let (a, b) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
    assert_eq!(a.energy().to_bits(), b.energy().to_bits(), "{name}: energy");
    assert_eq!(
        a.residual().to_bits(),
        b.residual().to_bits(),
        "{name}: residual"
    );
    assert_eq!(a.iterations(), b.iterations(), "{name}: iterations");
    assert_eq!(a.converged(), b.converged(), "{name}: converged");
    assert_eq!(a.fp32_iterations(), b.fp32_iterations(), "{name}: fp32");
    assert_eq!(a.guess_rank(), b.guess_rank(), "{name}: guess_rank");
    assert!(bitwise(a.c(), b.c()), "{name}: C");
    assert!(bitwise(a.epsilon(), b.epsilon()), "{name}: ε");
    assert!(
        common::scope(loaded, "scf", "loop").is_none(),
        "{name}: the load ran no loop"
    );
    let error = max_abs_difference(b.d(), a.d()) / max_abs(a.d());
    println!("{name}: max |D_loaded - D| / max |D| = {error:.2e} (bar {DENSITY_BAR:e})");
    assert!(
        !error.is_nan() && error <= DENSITY_BAR,
        "{name}: D {error:e}"
    );
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    assert!(
        !dir.join("d.npy").exists() && !dir.join("c.npy").exists(),
        "{name}: the density is not written, nor the old names"
    );
    let n = a.epsilon().len();
    let orbitals = fb_io::npy::read_npy(&dir.join("orbitals.npy")).unwrap();
    assert_eq!(orbitals.shape, [n, n], "{name}: C square");
    let energies = fb_io::npy::read_npy(&dir.join("orbital_energies.npy")).unwrap();
    assert_eq!(energies.shape, [n], "{name}: ε, one per AO");
}

/// Water's gradient with the SCF written, then loaded: the SCF's `Output`
/// bitwise where read, D at its bar, and the gradient at its own.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_scf_gives_the_same_gradient() {
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    let text = "[gradient]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [resources]\nnan_fill = true\n[scf]\n";
    let (ran, loaded) = common::round_trip::<ScfStep>(
        text,
        Backing::Real,
        "scf_files_device_closed",
        &["scf.json", "orbitals.npy", "orbital_energies.npy"],
    );
    loaded_equals_ran("water", &ran, &loaded);
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    assert!(!dir.join("fock.npy").exists(), "a closed shell has none");

    let g = |run: &Run| {
        run.plan
            .output(Gradient::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
    let (want, got) = (g(&ran), g(&loaded));
    let off = max_abs_difference(&got, &want);
    println!("water: max |g_loaded - g| = {off:.2e} (bar {GRADIENT_BAR:e})");
    assert!(!off.is_nan() && off <= GRADIENT_BAR, "{off:e}");
}

/// The water cation's doublet with the SCF written, then loaded: as the
/// closed shell's, and `fock.npy`, its effective Fock matrix, on gpu0
/// bitwise.
///
/// Slow (#4103): `waters_loaded_scf_gives_the_same_gradient` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cations_loaded_scf_holds_its_fock_matrix() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n\
                [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [resources]\nnan_fill = true\n[scf]\n";
    let (ran, loaded) = common::round_trip::<ScfStep>(
        text,
        Backing::Real,
        "scf_files_device_open",
        &[
            "scf.json",
            "orbitals.npy",
            "orbital_energies.npy",
            "fock.npy",
        ],
    );
    let dims = &loaded.plan.bus().shared().dims;
    assert_eq!((dims.n_alpha, dims.n_beta), (5, 4), "the doublet");
    loaded_equals_ran("water cation", &ran, &loaded);
    let fock = |run: &Run| common::download(0, run.plan.output(ScfStep).fock().unwrap());
    let (want, got) = (fock(&ran), fock(&loaded));
    assert!(bitwise(&got, &want), "the Fock matrix on gpu0");
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let file = fb_io::npy::read_npy(&dir.join("fock.npy")).unwrap();
    assert!(bitwise(&file.data, &want), "fock.npy is the Fock matrix");
}

/// An SCF that does not converge is an error, so its step never finishes
/// and writes none of its files, though it writes by default
/// (`docs/step_files.md`, "Loading").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_unconverged_scf_writes_nothing() {
    let dir = common::fresh_output("scf_files_device_unconverged");
    let mut config = common::chain_with("h2o.xyz", "[scf]\nmax_iterations = 2\n");
    config.output = Some(dir.clone());
    let Err(error) = fb_steps::run(config, Backing::Real) else {
        panic!("two iterations do not converge water");
    };
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::MaxIterationsExceeded,
        "{}",
        error.message
    );
    assert!(
        dir.join("budget.txt").is_file(),
        "the run's record was made"
    );
    for file in ["scf.json", "orbitals.npy", "orbital_energies.npy"] {
        assert!(!dir.join(file).exists(), "{file} is not written");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
