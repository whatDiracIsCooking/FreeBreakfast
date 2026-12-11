//! The guess from orbitals on a card (tier 4): an SCF seeded by `[guess]
//! type = "orbitals"` from a converged run's `orbitals.npy`
//! (`docs/step_files.md`, "The guess's paths", "The round-trip tests"),
//! water's closed shell and the water cation's doublet, cc-pVDZ over
//! cc-pVDZ-JKFIT.
//!
//! **The bars, by analysis, one run each.** The guess's D is the converged
//! run's density: the same product of the same C by the same routine for
//! the closed shell, and for the open shell the spin densities of the
//! published C, whose open columns the canonicalization rotated after the
//! run formed its D, a rotation that leaves D but for round-off; so it is
//! held to `rohf_device.rs`'s density bar, `1e-12 max|D|`, as
//! `scf_files_device.rs` holds a loaded SCF's rebuilt D. The first pass's
//! width is the occupied count, `n_alpha`: the closed shell's factor's
//! rank, and the open shell's C's alpha columns, which the SCF starts from
//! as a replay does (`docs/step_files.md`, "The guess's paths"). The seeded
//! SCF then starts at the converged density and converges to the same
//! stationary point: its energy is held to the SCF tests' own bar, 1e-9
//! (`common::ENERGY_BAR`, `chain_device.rs`'s and `rohf_device.rs`'s
//! analyses). The iteration count is not gated. The guess writes
//! `guess.npy` on this path as on every other: the file is its D's host
//! copy, which is D on gpu0, bitwise.
//!
//! Under the NaN fill and the allocation record every test binary of the
//! steps installs (`tests/common`). These are their family's
//! representatives, so they are no slow cases (`docs/testing.md`, "Slow
//! cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, GuessStep, ScfStep, run};

use common::{ENERGY_BAR, max_abs, max_abs_difference};

/// D's bar, relative to its largest element: `rohf_device.rs`'s.
const DENSITY_BAR: f64 = 1e-12;

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's chain in cc-pVDZ over cc-pVDZ-JKFIT with the `[molecule]`
/// lines `spin`, NaN-filled, with `extra` appended after `[scf]`.
fn config(spin: &str, extra: &str) -> Config {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{spin}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\nnan_fill = true\n\
         [scf]\n{extra}"
    );
    Config::parse(&text, &common::geometry("")).unwrap()
}

/// A converged run written into `<name>_ref`, then an SCF seeded from its
/// `orbitals.npy` and written into `<name>_seeded`: the guess's D at the
/// density bar against the reference's, its factor's rank `n_alpha`,
/// `guess.npy` its D bitwise, and the seeded SCF's energy at the SCF's bar.
fn seeded_reaches_the_reference(name: &str, spin: &str) {
    let input = common::fresh_output(&format!("{name}_ref"));
    let mut first = config(spin, "");
    first.output = Some(input.clone());
    let reference = run(first, Backing::Real).expect("the reference runs");
    let want = reference.plan.output(ScfStep);
    assert!(want.converged(), "{name}: the reference converged");

    let output = common::fresh_output(&format!("{name}_seeded"));
    let mut seeded = config(spin, "[guess]\ntype = \"orbitals\"\nwrite = true\n");
    seeded.input = Some(input.clone());
    seeded.output = Some(output.clone());
    let seeded = run(seeded, Backing::Real).expect("the seeded run");
    let dims = &seeded.plan.bus().shared().dims;
    let n = dims.n_ao;

    let guess = seeded.plan.output(GuessStep);
    let d = common::download(0, guess.d());
    let error = max_abs_difference(&d, want.d()) / max_abs(want.d());
    println!("{name}: max |D_guess - D| / max |D| = {error:.2e} (bar {DENSITY_BAR:e})");
    assert!(
        !error.is_nan() && error <= DENSITY_BAR,
        "{name}: D {error:e}"
    );
    let file = fb_io::npy::read_npy(&output.join("guess.npy")).unwrap();
    assert_eq!(file.shape, [n, n], "{name}: guess.npy's shape");
    assert!(bitwise(&file.data, &d), "{name}: guess.npy is D");
    // From orbitals D lives on gpu0 alone: the write downloaded it.
    assert!(guess.d_host().is_none(), "{name}: no host copy of D");

    let got = seeded.plan.output(ScfStep);
    assert!(got.converged(), "{name}: the seeded SCF converged");
    assert_eq!(got.guess_rank(), dims.n_alpha, "{name}: the guess's rank");
    let miss = (got.energy() - want.energy()).abs();
    println!(
        "{name}: E = {:.12}, seeded {:.12} in {} builds ({miss:.1e}, bar {ENERGY_BAR:e})",
        want.energy(),
        got.energy(),
        got.iterations()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |ΔE| = {miss:e}");
    std::fs::remove_dir_all(&input).unwrap();
    std::fs::remove_dir_all(&output).unwrap();
}

/// Water's closed shell, seeded from its own converged orbitals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_seeded_from_orbitals_reaches_the_same_energy() {
    seeded_reaches_the_reference("guess_orbitals_device_water", "");
}

/// The water cation's doublet, seeded from its own converged orbitals,
/// the SCF starting from the guess's C and its two spins.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_seeded_from_orbitals_reaches_the_same_energy() {
    seeded_reaches_the_reference(
        "guess_orbitals_device_cation",
        "charge = 1\nmultiplicity = 2\n",
    );
}
