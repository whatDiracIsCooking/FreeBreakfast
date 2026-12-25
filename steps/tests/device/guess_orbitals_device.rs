//! The guess from orbitals on a card (tier 4): an SCF seeded by `[guess]
//! type = "orbitals"` from a converged run's `orbitals.npy`
//! (`docs/step_files.md`, "The guess's paths", "The round-trip tests"),
//! water's closed shell and the water cation's doublet, cc-pVDZ over
//! cc-pVDZ-JKFIT, at the reference's geometry, where the carry into this
//! run's overlap is the identity to rounding, and at the oxygen moved
//! 0.02 bohr, an MD step's nearby geometry.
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
//! analyses). The iteration count is not gated.
//!
//! **Moved 0.02 bohr**, the guess's D is the carried orbitals' projector:
//! its electron count `tr(D S)` in this run's S is `n_alpha + n_beta` to
//! rounding, `CᵀSC = 1` by the Löwdin carry, each element a sum of
//! `n_ao² = 576` products of O(1) terms at 1.1e-16, so the count over ten
//! electrons is good to about 1e-12 and is held to `COUNT_BAR`, 1e-10;
//! the file's orbitals uncarried miss it by the overlap's change, which
//! the case prints and requires past a hundred bars, so it tells the two
//! apart. The seeded SCF then converges to the moved geometry's SAD
//! SCF's energy at the SCF's bar. The guess writes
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
use fb_steps::{Config, GuessStep, OverlapStep, ScfStep, run};

use common::{ENERGY_BAR, max_abs_difference};
use fb_core::primitives::max_abs;
use fb_core::testing::bits;

/// D's bar, relative to its largest element: `rohf_device.rs`'s.
const DENSITY_BAR: f64 = 1e-12;

/// The carried guess's electron count's bar, absolute: the module doc's.
const COUNT_BAR: f64 = 1e-10;

/// Water with its oxygen moved 0.02 bohr along z, in Angstrom.
const MOVED: &str = "3\nwater, oxygen moved 0.02 bohr\n\
                     O    0.000000    0.000000    0.127883544\n\
                     H    0.000000    0.757200   -0.469200\n\
                     H    0.000000   -0.757200   -0.469200\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// Water's chain in cc-pVDZ over cc-pVDZ-JKFIT with the `[molecule]`
/// lines `spin`, NaN-filled, with `extra` appended after `[scf]`.
fn config(spin: &str, extra: &str) -> Config {
    at("h2o.xyz", &common::geometry(""), spin, extra)
}

/// [`config`]'s chain over the geometry `xyz` in `dir`.
fn at(xyz: &str, dir: &std::path::Path, spin: &str, extra: &str) -> Config {
    let text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n{spin}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\nnan_fill = true\n\
         [scf]\n{extra}"
    );
    let mut config = Config::parse(&text, dir).unwrap();
    config.output = None;
    config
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

/// A converged run at water's geometry written into `<name>_ref`, then at
/// the oxygen moved 0.02 bohr an SCF from SAD and one seeded from the
/// reference's `orbitals.npy`: the seeded guess's electron count in the
/// moved S at [`COUNT_BAR`], the uncarried file's past a hundred bars,
/// and the seeded energy the SAD one's at the SCF's bar; each SCF's build
/// count printed, not gated.
fn carried_reaches_the_moved_energy(name: &str, spin: &str) {
    let input = common::fresh_output(&format!("{name}_ref"));
    let mut first = config(spin, "");
    first.output = Some(input.clone());
    let reference = run(first, Backing::Real).expect("the reference runs");
    assert!(reference.plan.output(ScfStep).converged(), "{name}: ref");

    let dir = common::fresh_output(&format!("{name}_moved"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("moved.xyz"), MOVED).unwrap();
    let cold = run(at("moved.xyz", &dir, spin, ""), Backing::Real).expect("SAD at the move");
    let want = cold.plan.output(ScfStep);
    assert!(want.converged(), "{name}: the SAD SCF converged");

    let mut seeded = at("moved.xyz", &dir, spin, "[guess]\ntype = \"orbitals\"\n");
    seeded.input = Some(input.clone());
    let seeded = run(seeded, Backing::Real).expect("the carried run");
    let dims = &seeded.plan.bus().shared().dims;
    let (n, na, nb) = (dims.n_ao, dims.n_alpha, dims.n_beta);
    let s = common::download(0, seeded.plan.output(OverlapStep).s());
    let d = common::download(0, seeded.plan.output(GuessStep).d());
    let electrons = (na + nb) as f64;
    let count: f64 = d.iter().zip(&s).map(|(x, y)| x * y).sum();
    let c = fb_io::npy::read_npy(&input.join("orbitals.npy"))
        .unwrap()
        .data;
    let norm = |i: usize| -> f64 {
        let col = &c[i * n..(i + 1) * n];
        (0..n)
            .map(|m| col[m] * (0..n).map(|v| s[m + n * v] * col[v]).sum::<f64>())
            .sum()
    };
    let uncarried = (0..na).map(norm).sum::<f64>() + (0..nb).map(norm).sum::<f64>();
    let (miss, raw) = ((count - electrons).abs(), (uncarried - electrons).abs());
    println!("{name}: tr(D S) - N = {miss:.1e} carried, {raw:.1e} uncarried (bar {COUNT_BAR:e})");
    assert!(miss <= COUNT_BAR, "{name}: carried count {miss:e}");
    assert!(raw > 100.0 * COUNT_BAR, "{name}: uncarried count {raw:e}");

    let got = seeded.plan.output(ScfStep);
    assert!(got.converged(), "{name}: the carried SCF converged");
    let miss = (got.energy() - want.energy()).abs();
    println!(
        "{name}: E = {:.12} in {} builds from SAD, {:.12} in {} carried ({miss:.1e}, bar \
         {ENERGY_BAR:e})",
        want.energy(),
        want.iterations(),
        got.energy(),
        got.iterations()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |ΔE| = {miss:e}");
    std::fs::remove_dir_all(&input).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Water's closed shell at the oxygen moved 0.02 bohr, seeded from the
/// unmoved run's orbitals carried into the moved overlap.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_carried_from_a_nearby_geometry_reaches_its_energy() {
    carried_reaches_the_moved_energy("guess_orbitals_device_moved", "");
}

/// The water cation's doublet moved and carried the same way, its SCF
/// starting from the carried C.
///
/// Slow (`docs/testing.md`, "Slow cases"): the open shell's carry is the
/// closed shell's routine over a third block;
/// `water_carried_from_a_nearby_geometry_reaches_its_energy` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_carried_from_a_nearby_geometry_reaches_its_energy() {
    if fb_core::testing::fast_tests() {
        return;
    }
    carried_reaches_the_moved_energy(
        "guess_orbitals_device_moved_cation",
        "charge = 1\nmultiplicity = 2\n",
    );
}
