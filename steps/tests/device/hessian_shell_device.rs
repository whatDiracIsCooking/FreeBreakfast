//! The `hessian_shell` step's files on a card (tier 4): its round trip
//! through `common::round_trip` (`docs/step_files.md`, "The round-trip
//! tests"), water's DF-RHF Hessian in cc-pVDZ over cc-pVDZ-JKFIT under
//! `[scf]` with `[hessian]`, under the NaN fill and the allocation
//! record every test binary of the steps installs (`tests/common`).
//!
//! **The bars, by analysis, one run.** What a load reads from a file is
//! bitwise: each store is the bytes the first run wrote, read back with no
//! arithmetic between them. The Hessian after the loaded store is held to
//! `hessian_device.rs`'s bar of one run against another of the tree, 1e-10
//! of its largest element, not bitwise: the loading run makes the SCF, the
//! gradient, the explicit pass and the CPHF again on the card.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Hessian, HessianShellOutput, HessianShellStep, Run, Scf};

use common::{max_abs, max_abs_difference};

/// The bar of one run's Hessian against another's, of its largest element:
/// `hessian_device.rs`'s `SAME_BAR`.
const SAME_BAR: f64 = 1e-10;

/// Water's Hessian calculation, every table but the step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// The step's seven files.
const FILES: [&str; 7] = [
    "hessian_shell_overlap.npy",
    "hessian_shell_kinetic.npy",
    "hessian_shell_potential.npy",
    "hessian_shell_overlap_first.npy",
    "hessian_shell_kinetic_first.npy",
    "hessian_shell_potential_first.npy",
    "hessian_shell_metric_first.npy",
];

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The seven stores of `run`.
fn stores(run: &Run) -> [Vec<f64>; 7] {
    let o: &HessianShellOutput = &run.plan.output(HessianShellStep);
    [
        o.overlap().to_vec(),
        o.kinetic().to_vec(),
        o.potential().to_vec(),
        o.overlap_first().to_vec(),
        o.kinetic_first().to_vec(),
        o.potential_first().to_vec(),
        o.metric_first().to_vec(),
    ]
}

/// Water's store written, then loaded: each file the store's bytes, the
/// loaded stores bitwise, and the Hessian after them at its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow (#4103): `hessian_files_device.rs`' `waters_hessian_round_trips_through_its_files` is its fast representative.
fn waters_loaded_store_gives_the_same_hessian() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (ran, loaded) = common::round_trip::<HessianShellStep>(
        &format!("{WATER}[hessian]\n[hessian_shell]\n"),
        Backing::Real,
        "hessian_shell_device",
        &FILES,
    );
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    for ((file, want), got) in FILES.iter().zip(stores(&ran)).zip(stores(&loaded)) {
        let read = fb_io::npy::read_npy(&dir.join(file)).unwrap();
        assert_eq!(read.shape, [want.len()], "{file}: one-dimensional");
        assert!(bitwise(&read.data, &want), "{file} holds the store's bytes");
        assert!(bitwise(&got, &want), "the loaded {file}");
    }
    let h = |run: &Run| {
        run.plan
            .output(Hessian::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
    let largest = max_abs(&h(&ran));
    let off = max_abs_difference(&h(&loaded), &h(&ran));
    println!(
        "water, store loaded: the stores bitwise; max |H_loaded - H| = {off:.2e} of max |H| \
         {largest:.4} (bar {SAME_BAR:e} of it)"
    );
    assert!(!off.is_nan() && off <= SAME_BAR * largest, "{off:e}");
}
