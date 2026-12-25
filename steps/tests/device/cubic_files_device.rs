//! The cubic's four steps' files on a card (tier 4): each one's round
//! trip through `common::round_trip` (`docs/step_files.md`, "The
//! round-trip tests"), water's DF-RHF cubic in cc-pVDZ over cc-pVDZ-JKFIT
//! under `[scf]` with `[cubic]`, under the NaN fill and the allocation
//! record every test binary of the steps installs (`tests/common`); and
//! the `cubic` step's groups under `[cubic] terms`, which no load reads.
//!
//! **The bars, by analysis, one run each.** What a load reads from a file
//! is bitwise: each `(3 n_atom)³` term and the total are the bytes the
//! first run wrote, read back with no arithmetic between them, so the
//! loaded `Output` is the ran one's, bit for bit, and each file holds the
//! ran `Output`'s bytes; `cubic.json`'s `asymmetry` and `sum_rule` are
//! serde_json's shortest round-trip form read back exactly. The cubic
//! after a loaded part is held to the bar of one run against another of
//! the tree, 1e-10 of its largest element, as `hessian_files_device.rs`
//! holds the Hessian after a loaded term, not bitwise: the loading run
//! makes the SCF, the Hessian's response and the other two parts again on
//! the card, whose kernels add in the card's order.
//!
//! A loaded `cubic` transforms the total it read into the normal modes
//! again, over the Hessian the loading run makes again, so that part is
//! rebuilt and held to a bar of its own. The frequencies are held to
//! `hessian_files_device.rs`'s 1e-3 cm⁻¹. Φ moves only by the modes' turn:
//! the Hessian within 1e-10 of its largest element moves the mass-weighted
//! one by at most `x · 1e-10 max|H| / m_min` in norm (`x = 3 n_atom`), each
//! eigenvector turning by at most that over g, the least gap between the
//! mass-weighted eigenvalues, the rigid motions' zero among them; L =
//! M^(−1/2) V then turns by that over `√m_min`, and each of Φ's three
//! contractions with L moves it by at most `x^(3/2) max|E| / m_min^(3/2)`
//! times the turn. That first-order bound, computed from the run's own
//! frequencies, masses and largest elements, is Φ's bar, after each mode's
//! sign, which the eigensolve leaves free, is matched by `cubic.json`'s L.
//! `cubic.json`'s normal modes are a report the loading run writes again,
//! so it is held key by key, not byte for byte. Nothing reads the cubic,
//! so its round trip is its whole test.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Step};
use fb_steps::{
    Config, Cubic, CubicResponseStep, DfCubic, Hessian, MainBus, OneElectronCubicStep, Run, Scf,
    run,
};
use serde_json::Value;

use common::max_abs_difference;
use fb_core::primitives::max_abs;
use fb_core::testing::bits;

/// The bar of one run's cubic against another's, of its largest element:
/// `hessian_files_device.rs`'s `SAME_BAR` for the Hessian.
const SAME_BAR: f64 = 1e-10;
/// The bar on each frequency, cm⁻¹: `hessian_files_device.rs`'s.
const FREQUENCY_BAR: f64 = 1e-3;

/// Water's cubic calculation, every table but the step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// `file` of `run`'s output, `(3 n_atom)³`, in C order: element `(a, b,
/// c)` at `(a 3 n_atom + b) 3 n_atom + c`.
fn cube_file(run: &Run, file: &str) -> Vec<f64> {
    let shared = run.plan.bus().shared();
    let (dir, x) = (
        shared.config.output.clone().unwrap(),
        3 * shared.dims.n_atom,
    );
    let read = fb_io::npy::read_npy(&dir.join(file)).unwrap();
    assert_eq!(read.shape, [x, x, x], "{file}: the coordinates cubed");
    // `read_npy` is Fortran order: element (a, b, c) at a + x b + x² c.
    (0..x * x * x)
        .map(|i| read.data[i / (x * x) + x * (i / x % x) + x * x * (i % x)])
        .collect()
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
    for ((file, want), got) in files.iter().zip(terms(&ran)).zip(terms(&loaded)) {
        assert!(
            bitwise(&cube_file(&ran, file), &want),
            "{file} holds the Output's bytes"
        );
        assert!(bitwise(&got, &want), "the loaded {file}");
    }
    let total = |run: &Run| run.plan.output(Cubic::<Scf>(PhantomData)).total().to_vec();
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
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `carbon_monoxides_cubic_round_trips_through_its_files` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_one_electron_cubic_gives_the_same_cubic() {
    if fb_core::testing::fast_tests() {
        return;
    }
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
///
/// Slow: `carbon_monoxides_cubic_round_trips_through_its_files` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_df_cubic_gives_the_same_cubic() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    round_trip::<DfCubic<Scf>>(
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
            let out = run.plan.output(DfCubic::<Scf>(PhantomData));
            let parts = out.e3().into_iter().chain(out.e2()).chain(out.e1());
            parts.map(<[f64]>::to_vec).collect()
        },
    );
}

/// Water's response groups written, then loaded: the two files each the
/// group's bytes, the loaded `Output` bitwise, the cubic after it at its
/// bar.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `carbon_monoxides_cubic_round_trips_through_its_files` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_cubic_response_gives_the_same_cubic() {
    if fb_core::testing::fast_tests() {
        return;
    }
    round_trip::<CubicResponseStep>(
        "cubic_files_device_response",
        &["cubic_response_e1.npy", "cubic_response_e0.npy"],
        |run| {
            let out = run.plan.output(CubicResponseStep);
            Vec::from([out.e1().to_vec(), out.e0().to_vec()])
        },
    );
}

/// `cubic.json` of `run`'s output.
fn record(run: &Run) -> Value {
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    serde_json::from_str(&std::fs::read_to_string(dir.join("cubic.json")).unwrap()).unwrap()
}

/// Water's cubic written, then loaded: `cubic.npy` the total's bytes; the
/// loaded total, asymmetry and sum rule bitwise, and `cubic.json`'s
/// `asymmetry`, `sum_rule` and `max_abs`; the frequencies at
/// [`FREQUENCY_BAR`] and Φ at its bar of the modes' turn (the header's),
/// the transform made again over the Hessian the loading run makes again.
/// Nothing reads the cubic, so its round trip is its whole test.
///
/// Slow (`docs/testing.md`, "Slow cases"): two chains to the cubic;
/// `carbon_monoxides_cubic_round_trips_through_its_files` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_cubic_round_trips_through_its_files() {
    if fb_core::testing::fast_tests() {
        return;
    }
    the_cubic_round_trips(WATER, "cubic_files_device_cubic");
}

/// The same on carbon monoxide in 6-31G, two atoms and one mode: the
/// gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_cubic_round_trips_through_its_files() {
    let tables = WATER
        .replace("h2o.xyz", "co.xyz")
        .replace("\"cc-pvdz\"", "\"6-31g\"");
    the_cubic_round_trips(&tables, "cubic_files_device_co");
}

/// The round trip of the cubic of `tables`, its directories by `name`.
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn the_cubic_round_trips(tables: &str, name: &str) {
    let _card = common::hold_the_card();
    // cubic.json's normal modes are the loading run's transform: its read
    // keys are compared below, not its bytes.
    let (ran, loaded) = common::round_trip_reporting::<Cubic<Scf>>(
        &format!("{tables}[cubic]\n"),
        Backing::Real,
        name,
        &["cubic.npy", "cubic.json"],
        &["cubic.json"],
    );
    let (ran_json, loaded_json) = (record(&ran), record(&loaded));
    for key in ["asymmetry", "sum_rule", "max_abs"] {
        assert_eq!(
            loaded_json[key].as_f64().map(f64::to_bits),
            ran_json[key].as_f64().map(f64::to_bits),
            "cubic.json's {key}"
        );
    }
    let (a, b) = (
        ran.plan.output(Cubic::<Scf>(PhantomData)),
        loaded.plan.output(Cubic::<Scf>(PhantomData)),
    );
    assert!(
        bitwise(&cube_file(&ran, "cubic.npy"), a.total()),
        "cubic.npy holds the total's bytes"
    );
    assert!(bitwise(b.total(), a.total()), "the loaded total");
    for (what, got, want) in [
        ("asymmetry", b.asymmetry(), a.asymmetry()),
        ("sum rule", b.sum_rule(), a.sum_rule()),
    ] {
        assert_eq!(got.to_bits(), want.to_bits(), "{what}");
    }

    let m = a.frequencies().len();
    assert_eq!(b.frequencies().len(), m, "the modes");
    let off = max_abs_difference(b.frequencies(), a.frequencies());
    println!(
        "{name}: loaded cubic bitwise, frequencies {:?} cm⁻¹ within {off:.1e} (bar \
         {FREQUENCY_BAR:e})",
        b.frequencies()
    );
    assert!(off <= FREQUENCY_BAR, "{off:e}");

    // Φ's bar: the modes' turn θ ≤ x SAME_BAR max|H| / (m_min g), g the
    // least gap of the mass-weighted eigenvalues, the rigid motions' zero
    // among them; then |δΦ| ≤ 3 θ x^(3/2) max|E| / m_min^(3/2).
    let shared = ran.plan.bus().shared();
    let x = 3 * shared.dims.n_atom;
    let m_min = shared
        .molecule
        .masses()
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let mut lambda: Vec<f64> = (a.frequencies().iter())
        .map(|w| w.signum() * (w / WAVENUMBERS_PER_HARTREE).powi(2) * ELECTRON_MASSES_PER_DALTON)
        .chain([0.0])
        .collect();
    lambda.sort_by(f64::total_cmp);
    let gap = lambda
        .windows(2)
        .map(|l| l[1] - l[0])
        .fold(f64::INFINITY, f64::min);
    let h = max_abs(ran.plan.output(Hessian::<Scf>(PhantomData)).total());
    let x_f = x as f64;
    let turn = x_f * SAME_BAR * h / (m_min * gap);
    let bar = 3.0 * turn * x_f.powf(1.5) * max_abs(a.total()) / m_min.powf(1.5);
    // Each mode's sign, which the eigensolve leaves free, from cubic.json's
    // L, `x` rows of a value a mode.
    let l = |json: &Value| -> Vec<f64> {
        (json["normal_modes"]["modes"].as_array().unwrap().iter())
            .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
            .collect()
    };
    let (l_a, l_b) = (l(&ran_json), l(&loaded_json));
    assert_eq!((l_a.len(), l_b.len()), (x * m, x * m), "L, x × m");
    let sign: Vec<f64> = (0..m)
        .map(|i| {
            (0..x)
                .map(|r| l_a[r * m + i] * l_b[r * m + i])
                .sum::<f64>()
                .signum()
        })
        .collect();
    let phi: Vec<f64> = (b.normal_mode_constants().iter().enumerate())
        .map(|(n, p)| p * sign[n / (m * m)] * sign[n / m % m] * sign[n % m])
        .collect();
    let off = max_abs_difference(&phi, a.normal_mode_constants());
    println!(
        "{name}: Φ within {off:.2e} of max |Φ| {:.4e} (bar {bar:.2e}: least gap {gap:.3e}, turn \
         {turn:.1e})",
        max_abs(a.normal_mode_constants())
    );
    assert!(!off.is_nan() && off <= bar, "Φ, {off:e}");
}

/// Water's cubic under `[cubic] terms`, written: the four groups' files
/// `(3 n_atom)³`, each one's Frobenius norm `cubic.json`'s `terms`' norm
/// bitwise, the same sum over the same bytes in the same order; and a
/// load beside `[cubic] terms` refused at a dry setup. No load reads the
/// groups, so this is their whole test.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): the chain again with
/// `[cubic] terms`; `carbon_monoxides_cubic_round_trips_through_its_files`,
/// the cubic's files written and read back, is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the run writing the groups runs the chain.
fn waters_cubic_writes_its_groups_apart() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let text = format!("{WATER}[cubic]\nterms = true\n");
    let dir = common::fresh_output("cubic_files_device_terms");
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = Some(dir.clone());
    let ran = run(config, Backing::Real).expect("the run writing the groups");
    ran.write().unwrap();
    let json = record(&ran);
    for group in ["e3", "e2", "e1", "e0"] {
        let held = cube_file(&ran, &format!("cubic_{group}.npy"));
        let norm = held.iter().map(|e| e * e).sum::<f64>().sqrt();
        assert_eq!(
            Some(norm.to_bits()),
            json["terms"][group]["norm"].as_f64().map(f64::to_bits),
            "cubic_{group}.npy holds the group's bytes"
        );
    }

    let mut config = Config::parse(&format!("{text}load = true\n"), &common::geometry("")).unwrap();
    (config.input, config.output) = (Some(dir), None);
    let Err(error) = run(config, Backing::Dry) else {
        panic!("a load beside [cubic] terms is refused at setup");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("[cubic] load = true") && error.message.contains("terms"),
        "{}",
        error.message
    );
}
