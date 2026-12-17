//! The three Hessian steps' files on a card (tier 4): each one's round
//! trip through `common::round_trip` (`docs/step_files.md`, "The
//! round-trip tests"), water's DF-RHF Hessian in cc-pVDZ over
//! cc-pVDZ-JKFIT under `[scf]` with `[hessian]`, under the NaN fill and
//! the allocation record every test binary of the steps installs
//! (`tests/common`).
//!
//! **The bars, by analysis, one run each.** What a load reads from a file
//! is bitwise: each `3 n_atom × 3 n_atom` term and the total are the bytes
//! the first run wrote, read back with no arithmetic between them, and
//! `hessian.json`'s `asymmetry`, `sum_rule` and `gradient_max_abs` are
//! serde_json's shortest round-trip form read back exactly. The Hessian
//! after a loaded `one_electron_hessian` or `df_hessian` is held to
//! `hessian_device.rs`'s bar of one run against another of the tree,
//! 1e-10 of its largest element, not bitwise: the loading run makes the
//! SCF, the gradient, the explicit pass and the CPHF again on the card. A
//! loaded `hessian` runs the harmonic analysis again on the total it read,
//! so its frequencies are held to `hessian_device.rs`'s 1e-3 cm⁻¹; nothing
//! reads the Hessian, so its round trip is its whole test. Its
//! `hessian.json` is held key by key, not byte for byte: the keys a load
//! reads bitwise, and the report's (`cphf`, `dipole_derivative`,
//! `intensities`) not at all, since the loading run takes them from a
//! `hessian_response` it runs again on the card (`docs/step_files.md`,
//! "Files"), whose derivative J/K adds its split cells in
//! the card's order (#2535).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{
    Config, DfHessian, Hessian, OneElectronHessian, OneElectronHessianOutput, Run, Scf, run,
};

use common::{max_abs, max_abs_difference};

/// The bar of one run's Hessian against another's, of its largest element:
/// `hessian_device.rs`'s `SAME_BAR`.
const SAME_BAR: f64 = 1e-10;
/// The bar on each frequency, cm⁻¹: `hessian_device.rs`'s.
const FREQUENCY_BAR: f64 = 1e-3;

/// Water's Hessian calculation, every table but the step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// `file` of `run`'s output is `3 n_atom × 3 n_atom` and holds `h`, at
/// `x 3 n_atom + y`, bitwise.
fn square_file_holds(run: &Run, file: &str, h: &[f64]) {
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let x = 3 * run.plan.bus().shared().dims.n_atom;
    let read = fb_io::npy::read_npy(&dir.join(file)).unwrap();
    assert_eq!(read.shape, [x, x], "{file}: coordinates square");
    // `read_npy` is Fortran order: element (r, c) at r + x c.
    let held: Vec<f64> = (0..x * x).map(|i| read.data[i / x + x * (i % x)]).collect();
    assert!(bitwise(&held, h), "{file} holds the Output's bytes");
}

/// The Hessian after the loaded step against the one that ran, at
/// [`SAME_BAR`] of its largest element.
fn same_hessian(name: &str, ran: &Run, loaded: &Run) {
    let h = |run: &Run| {
        run.plan
            .output(Hessian::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
    let largest = max_abs(&h(ran));
    let off = max_abs_difference(&h(loaded), &h(ran));
    println!(
        "{name}: max |H_loaded - H| = {off:.2e} of max |H| {largest:.4} (bar {SAME_BAR:e} of it)"
    );
    assert!(
        !off.is_nan() && off <= SAME_BAR * largest,
        "{name}: {off:e}"
    );
}

/// `text` with `input` set to `input` refused at a dry setup, its
/// `InvalidConfig` opening with `opening` and naming `names`.
fn refused(text: &str, input: Option<&std::path::Path>, opening: &str, names: &str) {
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    config.input = input.map(std::path::Path::to_path_buf);
    let Err(error) = run(config, Backing::Dry) else {
        panic!("{opening} … {names} is refused at setup");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with(opening) && error.message.contains(names),
        "{}",
        error.message
    );
}

/// Water's one-electron terms written, then loaded: the four files
/// `3 n_atom × 3 n_atom`, each the term's bytes; the loaded `Output`
/// bitwise, term for term; the Hessian after it at its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow (#4103): `waters_hessian_round_trips_through_its_files` is its fast representative.
fn waters_loaded_one_electron_hessian_gives_the_same_hessian() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let files = [
        "kinetic_hessian.npy",
        "potential_hessian.npy",
        "overlap_hessian.npy",
        "nuclear_repulsion_hessian.npy",
    ];
    let (ran, loaded) = common::round_trip::<OneElectronHessian<Scf>>(
        &format!("{WATER}[hessian]\n[one_electron_hessian]\n"),
        Backing::Real,
        "hessian_files_device_one_electron",
        &files,
    );
    let (a, b) = (
        ran.plan.output(OneElectronHessian::<Scf>(PhantomData)),
        loaded.plan.output(OneElectronHessian::<Scf>(PhantomData)),
    );
    let terms = |o: &OneElectronHessianOutput| {
        [
            o.kinetic().to_vec(),
            o.potential().to_vec(),
            o.overlap().to_vec(),
            o.nuclear_repulsion().to_vec(),
        ]
    };
    for ((file, want), got) in files.iter().zip(terms(&a)).zip(terms(&b)) {
        square_file_holds(&ran, file, &want);
        assert!(bitwise(&got, &want), "the loaded {file}");
    }
    println!("water: the loaded one-electron terms bitwise");
    same_hessian("water, one-electron loaded", &ran, &loaded);
}

/// Water's explicit pass written, then loaded: the three-center term and
/// the two cross terms bitwise; the Hessian after it at its bar. A write
/// and a load beside `[hessian] terms` are each refused at a dry setup.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow (#4103): `waters_hessian_round_trips_through_its_files` is its fast representative.
fn waters_loaded_df_hessian_gives_the_same_hessian() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let files = [
        "three_center_hessian.npy",
        "coulomb_cross_hessian.npy",
        "exchange_cross_hessian.npy",
    ];
    let (ran, loaded) = common::round_trip::<DfHessian<Scf>>(
        &format!("{WATER}[hessian]\n[df_hessian]\n"),
        Backing::Real,
        "hessian_files_device_df",
        &files,
    );
    let (a, b) = (
        ran.plan.output(DfHessian::<Scf>(PhantomData)),
        loaded.plan.output(DfHessian::<Scf>(PhantomData)),
    );
    let [cross_j, cross_k] = a.cross();
    let [loaded_j, loaded_k] = b.cross();
    for (file, want, got) in [
        (files[0], a.three_center(), b.three_center()),
        (files[1], cross_j, loaded_j),
        (files[2], cross_k, loaded_k),
    ] {
        square_file_holds(&ran, file, want);
        assert!(bitwise(got, want), "the loaded {file}");
    }
    println!("water: the loaded three-center and cross terms bitwise");
    same_hessian("water, explicit pass loaded", &ran, &loaded);

    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    refused(
        &format!("{WATER}[hessian]\nterms = true\n[df_hessian]\nload = true\n"),
        Some(&dir),
        "[df_hessian] load = true",
        "terms",
    );
    refused(
        &format!("{WATER}[hessian]\nterms = true\n[df_hessian]\nwrite = true\n"),
        None,
        "[df_hessian] write = true",
        "terms",
    );
}

/// Water's Hessian written, then loaded: `hessian.npy` the total's bytes,
/// the loaded total, asymmetry, sum rule and gradient's largest component
/// bitwise and no terms; the frequencies, the harmonic analysis's again,
/// at their bar. A load beside `[hessian] terms`, and a `hessian.json`
/// that is not the record, are refused at a dry setup.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_hessian_round_trips_through_its_files() {
    // hessian.json's report is recomputed by the loading run: its read
    // keys are compared below, not its bytes.
    let (ran, loaded) = common::round_trip_reporting::<Hessian<Scf>>(
        &format!("{WATER}[hessian]\n"),
        Backing::Real,
        "hessian_files_device_hessian",
        &["hessian.json", "hessian.npy"],
        &["hessian.json"],
    );
    let json = |run: &Run| -> serde_json::Value {
        let dir = run.plan.bus().shared().config.output.clone().unwrap();
        serde_json::from_str(&std::fs::read_to_string(dir.join("hessian.json")).unwrap()).unwrap()
    };
    let (ran_json, loaded_json) = (json(&ran), json(&loaded));
    for key in ["asymmetry", "sum_rule", "gradient_max_abs"] {
        assert_eq!(
            loaded_json[key].as_f64().map(f64::to_bits),
            ran_json[key].as_f64().map(f64::to_bits),
            "hessian.json's {key}, which a load reads"
        );
    }
    let (a, b) = (
        ran.plan.output(Hessian::<Scf>(PhantomData)),
        loaded.plan.output(Hessian::<Scf>(PhantomData)),
    );
    square_file_holds(&ran, "hessian.npy", a.total());
    assert!(bitwise(b.total(), a.total()), "the loaded Hessian");
    for (what, got, want) in [
        ("asymmetry", b.asymmetry(), a.asymmetry()),
        ("sum rule", b.sum_rule(), a.sum_rule()),
        ("gradient max", b.gradient_max_abs(), a.gradient_max_abs()),
    ] {
        assert_eq!(got.to_bits(), want.to_bits(), "{what}");
    }
    assert_eq!(b.terms().count(), 0, "no terms");
    assert_eq!(b.frequencies().len(), a.frequencies().len(), "the modes");
    let off = max_abs_difference(b.frequencies(), a.frequencies());
    println!(
        "water: loaded Hessian bitwise, frequencies {:?} cm⁻¹ within {off:.1e} (bar {FREQUENCY_BAR:e})",
        b.frequencies()
    );
    assert!(off <= FREQUENCY_BAR, "{off:e}");

    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    refused(
        &format!("{WATER}[hessian]\nterms = true\nload = true\n"),
        Some(&dir),
        "[hessian] load = true",
        "terms",
    );
    let input = common::fresh_output("hessian_files_device_record");
    std::fs::create_dir(&input).unwrap();
    std::fs::copy(dir.join("hessian.npy"), input.join("hessian.npy")).unwrap();
    std::fs::write(input.join("hessian.json"), "{ \"frequencies\": [] }\n").unwrap();
    refused(
        &format!("{WATER}[hessian]\nload = true\n"),
        Some(&input),
        "[hessian] load = true",
        "hessian.json",
    );
    std::fs::remove_dir_all(&input).unwrap();
}
