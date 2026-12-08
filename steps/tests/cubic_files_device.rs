//! The cubic's three part steps' files on a card (tier 4): each one's
//! round trip through `common::round_trip` (`docs/step_files.md`, "The
//! round-trip tests"), water's DF-RHF cubic in cc-pVDZ over cc-pVDZ-JKFIT
//! under `[scf]` with `[cubic]`, under the NaN fill and the allocation
//! record every test binary of the steps installs (`tests/common`).
//!
//! **The bars, by analysis, one run each.** What a load reads from a file
//! is bitwise: each `(3 n_atom)³` term is the bytes the first run wrote,
//! read back with no arithmetic between them, so the loaded `Output` is
//! the ran one's, bit for bit, and each file holds the ran `Output`'s
//! bytes. The cubic after a loaded part is held to the bar of one run
//! against another of the tree, 1e-10 of its largest element, as
//! `hessian_files_device.rs` holds the Hessian after a loaded term, not
//! bitwise: the loading run makes the SCF, the Hessian's response and the
//! other two parts again on the card, whose kernels add in the card's
//! order.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Step};
use fb_steps::{CubicResponseStep, CubicStep, DfCubicStep, MainBus, OneElectronCubicStep, Run};

use common::{max_abs, max_abs_difference};

/// The bar of one run's cubic against another's, of its largest element:
/// `hessian_files_device.rs`'s `SAME_BAR` for the Hessian.
const SAME_BAR: f64 = 1e-10;

/// Water's cubic calculation, every table but the step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Step `S`'s round trip over `files`, its terms by `terms`: each file of
/// the ran output `(3 n_atom)³` in C order holding the ran term's bytes,
/// the loaded terms bitwise, and the cubic after the load at
/// [`SAME_BAR`].
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn round_trip<S: Step<MainBus>>(name: &str, files: &[&str], terms: impl Fn(&Run) -> Vec<Vec<f64>>) {
    let (ran, loaded) = common::round_trip::<S>(
        &format!("{WATER}[cubic]\n[{}]\n", S::NAME),
        Backing::Real,
        name,
        files,
    );
    let shared = ran.plan.bus().shared();
    let (dir, x) = (
        shared.config.output.clone().unwrap(),
        3 * shared.dims.n_atom,
    );
    for ((file, want), got) in files.iter().zip(terms(&ran)).zip(terms(&loaded)) {
        let read = fb_io::npy::read_npy(&dir.join(file)).unwrap();
        assert_eq!(read.shape, [x, x, x], "{file}: the coordinates cubed");
        // `read_npy` is Fortran order: element (a, b, c) at a + x b + x² c.
        let held: Vec<f64> = (0..x * x * x)
            .map(|i| read.data[i / (x * x) + x * (i / x % x) + x * x * (i % x)])
            .collect();
        assert!(bitwise(&held, &want), "{file} holds the Output's bytes");
        assert!(bitwise(&got, &want), "the loaded {file}");
    }
    let total = |run: &Run| run.plan.output(CubicStep).total().to_vec();
    let largest = max_abs(&total(&ran));
    let off = max_abs_difference(&total(&loaded), &total(&ran));
    println!(
        "water, {} loaded: its terms bitwise, max |E_loaded - E| = {off:.2e} of max |E| \
         {largest:.4} (bar {SAME_BAR:e} of it)",
        S::NAME
    );
    assert!(!off.is_nan() && off <= SAME_BAR * largest, "{off:e}");
}

/// Water's one-electron terms written, then loaded: the seven files each
/// the term's bytes, the loaded `Output` bitwise, the cubic after it at
/// its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_one_electron_cubic_gives_the_same_cubic() {
    round_trip::<OneElectronCubicStep>(
        "cubic_files_device_one_electron",
        &[
            "kinetic_cubic.npy",
            "potential_cubic.npy",
            "overlap_cubic.npy",
            "nuclear_repulsion_cubic.npy",
            "kinetic_cubic_first_order.npy",
            "potential_cubic_first_order.npy",
            "overlap_cubic_first_order.npy",
        ],
        |run| {
            let out = run.plan.output(OneElectronCubicStep);
            let terms = out.third().into_iter().chain(out.second());
            terms.map(<[f64]>::to_vec).collect()
        },
    );
}

/// Water's fit parts written, then loaded: the six files each the part's
/// bytes, the loaded `Output` bitwise, the cubic after it at its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_df_cubic_gives_the_same_cubic() {
    round_trip::<DfCubicStep>(
        "cubic_files_device_df",
        &[
            "df_cubic_e3_coulomb.npy",
            "df_cubic_e3_exchange.npy",
            "df_cubic_e2_coulomb.npy",
            "df_cubic_e2_exchange.npy",
            "df_cubic_e1_coulomb.npy",
            "df_cubic_e1_exchange.npy",
        ],
        |run| {
            let out = run.plan.output(DfCubicStep);
            let parts = out.e3().into_iter().chain(out.e2()).chain(out.e1());
            parts.map(<[f64]>::to_vec).collect()
        },
    );
}

/// Water's response groups written, then loaded: the two files each the
/// group's bytes, the loaded `Output` bitwise, the cubic after it at its
/// bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_cubic_response_gives_the_same_cubic() {
    round_trip::<CubicResponseStep>(
        "cubic_files_device_response",
        &["cubic_response_e1.npy", "cubic_response_e0.npy"],
        |run| {
            let out = run.plan.output(CubicResponseStep);
            Vec::from([out.e1().to_vec(), out.e0().to_vec()])
        },
    );
}
