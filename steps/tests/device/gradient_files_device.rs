//! The gradient's steps' files on a card (tier 4): each one's round
//! trip through `common::round_trip` (`docs/step_files.md`, "The
//! round-trip tests"), water's DF-RHF gradient in cc-pVDZ over
//! cc-pVDZ-JKFIT under `[scf]` with `[gradient]`, under the NaN fill and
//! the allocation record every test binary of the steps installs
//! (`tests/common`).
//!
//! **The bars, by analysis, one run each.** What a load reads from a file
//! is bitwise: D and W, on the host and on gpu0, each `n_atom × 3` term,
//! W_PQ and the fitted pairs are the
//! bytes the first run wrote, read back with no arithmetic between them,
//! and `df_gradient.json`'s batch width and `gradient.json`'s residual are
//! serde_json's shortest round-trip form read back exactly. The gradient
//! after a loaded `densities`, `one_electron_gradient` or `df_gradient`
//! is held to
//! `gradient_device.rs`'s bar on each component, 1e-8 hartree/bohr, not
//! bitwise: the loading run makes the SCF and the gradient pass again on
//! the card. Nothing reads the gradient, so its round trip is its whole
//! test.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use std::marker::PhantomData;

use fb_steps::{
    Config, Densities, DfGradient, Gradient, OneElectronGradient, Run, Scf, ScfStep, run,
};

use common::max_abs_difference;

/// The gradient's bar on each component, hartree/bohr:
/// `gradient_device.rs`'s.
const GRADIENT_BAR: f64 = 1e-8;

/// Water's gradient calculation, every table but the step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// `file` of `run`'s output is `n_atom × 3` and holds `g`, at `3 A + k`,
/// bitwise.
fn rows_file_holds(run: &Run, file: &str, g: &[f64]) {
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let n_atom = run.plan.bus().shared().dims.n_atom;
    let read = fb_io::npy::read_npy(&dir.join(file)).unwrap();
    assert_eq!(read.shape, [n_atom, 3], "{file}: atoms by axes");
    // `read_npy` is Fortran order: atom a's axis k at a + n_atom k.
    let held: Vec<f64> = (0..n_atom)
        .flat_map(|a| (0..3).map(move |k| (a, k)))
        .map(|(a, k)| read.data[a + n_atom * k])
        .collect();
    assert!(bitwise(&held, g), "{file} holds the Output's bytes");
}

/// The gradient after the loaded step against the one that ran, at
/// [`GRADIENT_BAR`].
fn same_gradient(name: &str, ran: &Run, loaded: &Run) {
    let g = |run: &Run| {
        run.plan
            .output(Gradient::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
    let off = max_abs_difference(&g(loaded), &g(ran));
    println!("{name}: max |g_loaded - g| = {off:.2e} (bar {GRADIENT_BAR:e})");
    assert!(!off.is_nan() && off <= GRADIENT_BAR, "{name}: {off:e}");
}

/// `text` with `input` set to `input` refused at a dry setup, its
/// `InvalidConfig` opening with `opening` and naming `names`.
fn refused(text: &str, input: &std::path::Path, opening: &str, names: &str) {
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    config.input = Some(input.to_path_buf());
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

/// Water's D and W written, then loaded: the two files `n_ao × n_ao`,
/// each the host copy's bytes in Fortran order; the loaded `Output`
/// bitwise on the host and on gpu0; the gradient after it at its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_loaded_densities_give_the_same_gradient() {
    let files = ["density.npy", "energy_weighted_density.npy"];
    let (ran, loaded) = common::round_trip::<Densities<Scf>>(
        &format!("{WATER}[gradient]\n[densities]\n"),
        Backing::Real,
        "gradient_files_device_densities",
        &files,
    );
    let (a, b) = (
        ran.plan.output(Densities::<Scf>(PhantomData)),
        loaded.plan.output(Densities::<Scf>(PhantomData)),
    );
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let n = ran.plan.bus().shared().dims.n_ao;
    let device = ran.plan.bus().shared().config.resources.devices[0];
    for (file, want, got, want_gpu0, got_gpu0) in [
        (files[0], a.d(), b.d(), a.d_gpu0(), b.d_gpu0()),
        (files[1], a.w(), b.w(), a.w_gpu0(), b.w_gpu0()),
    ] {
        let read = fb_io::npy::read_npy(&dir.join(file)).unwrap();
        assert_eq!(read.shape, [n, n], "{file}: n_ao × n_ao");
        assert!(
            bitwise(&read.data, want),
            "{file} holds the host copy's bytes"
        );
        assert!(bitwise(got, want), "the loaded {file}");
        let (want_gpu0, got_gpu0) = (
            common::download(device, want_gpu0),
            common::download(device, got_gpu0),
        );
        assert!(bitwise(&want_gpu0, want), "{file}: gpu0's the host copy's");
        assert!(bitwise(&got_gpu0, want), "{file}: the loaded gpu0 copy");
    }
    same_gradient("water, densities loaded", &ran, &loaded);
}

/// Water's one-electron terms written, then loaded: the four files
/// `n_atom × 3`, each the term's bytes; the loaded `Output` bitwise, term
/// for term; the gradient after it at its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_loaded_one_electron_gradient_gives_the_same_gradient() {
    let files = [
        "kinetic_gradient.npy",
        "potential_gradient.npy",
        "overlap_gradient.npy",
        "nuclear_repulsion_gradient.npy",
    ];
    let (ran, loaded) = common::round_trip::<OneElectronGradient<Scf>>(
        &format!("{WATER}[gradient]\n[one_electron_gradient]\n"),
        Backing::Real,
        "gradient_files_device_one_electron",
        &files,
    );
    let (a, b) = (
        ran.plan.output(OneElectronGradient::<Scf>(PhantomData)),
        loaded.plan.output(OneElectronGradient::<Scf>(PhantomData)),
    );
    let terms = |o: &fb_steps::OneElectronGradientOutput| {
        [
            o.kinetic().to_vec(),
            o.potential().to_vec(),
            o.overlap().to_vec(),
            o.nuclear_repulsion().to_vec(),
        ]
    };
    for ((file, want), got) in files.iter().zip(terms(&a)).zip(terms(&b)) {
        rows_file_holds(&ran, file, &want);
        assert!(bitwise(&got, &want), "the loaded {file}");
    }
    same_gradient("water, one-electron loaded", &ran, &loaded);
}

/// Water's gradient pass written, then loaded: the three-center term, W
/// and the fitted pairs bitwise, the batch width and the fused pass
/// (the step's report line) the same; the gradient after it at its bar.
/// A load beside `[gradient] terms` is refused at a dry setup.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_loaded_df_gradient_gives_the_same_gradient() {
    let (ran, loaded) = common::round_trip::<DfGradient<Scf>>(
        &format!("{WATER}[gradient]\n[df_gradient]\n"),
        Backing::Real,
        "gradient_files_device_df",
        &[
            "df_gradient.json",
            "three_center_gradient.npy",
            "metric_weight.npy",
            "fitted_pairs.npy",
        ],
    );
    let (a, b) = (
        ran.plan.output(DfGradient::<Scf>(PhantomData)),
        loaded.plan.output(DfGradient::<Scf>(PhantomData)),
    );
    let dims = &ran.plan.bus().shared().dims;
    let (q, n_occ) = (dims.eri.n_aux, dims.n_beta);
    rows_file_holds(&ran, "three_center_gradient.npy", a.three_center());
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let w = fb_io::npy::read_npy(&dir.join("metric_weight.npy")).unwrap();
    assert_eq!(w.shape, [q, q], "W's shape");
    assert!(bitwise(&w.data, a.w()), "metric_weight.npy is W");
    let pairs = fb_io::npy::read_npy(&dir.join("fitted_pairs.npy")).unwrap();
    assert_eq!(pairs.shape, [q, n_occ, n_occ], "the pairs' shape");
    assert!(
        bitwise(&pairs.data, a.pairs()),
        "fitted_pairs.npy is the store"
    );
    assert!(
        bitwise(b.three_center(), a.three_center()),
        "the loaded term"
    );
    assert!(bitwise(b.w(), a.w()), "the loaded W");
    assert!(bitwise(b.pairs(), a.pairs()), "the loaded pairs");
    let line = |run: &Run| {
        run.report()
            .into_iter()
            .find(|l| l.starts_with("df_gradient:"))
            .unwrap()
    };
    assert_eq!(line(&loaded), line(&ran), "the batch width, fused");
    println!("water: {}, loaded bitwise", line(&loaded));
    same_gradient("water, pass loaded", &ran, &loaded);

    refused(
        &format!("{WATER}[gradient]\nterms = true\n[df_gradient]\nload = true\n"),
        &dir,
        "[df_gradient] load = true",
        "terms",
    );
}

/// Water's gradient written, then loaded: `gradient.npy` `n_atom × 3`
/// the gradient's bytes, the loaded total and residual bitwise and no
/// terms. A load beside `[gradient] terms`, and a `gradient.json` that is
/// not the record, are refused at a dry setup.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_gradient_round_trips_through_its_files() {
    let (ran, loaded) = common::round_trip::<Gradient<Scf>>(
        &format!("{WATER}[gradient]\n"),
        Backing::Real,
        "gradient_files_device_gradient",
        &["gradient.json", "gradient.npy"],
    );
    let (a, b) = (
        ran.plan.output(Gradient::<Scf>(PhantomData)),
        loaded.plan.output(Gradient::<Scf>(PhantomData)),
    );
    rows_file_holds(&ran, "gradient.npy", a.total());
    assert!(bitwise(b.total(), a.total()), "the loaded gradient");
    assert_eq!(b.residual().to_bits(), a.residual().to_bits(), "residual");
    assert_eq!(
        a.residual().to_bits(),
        ran.plan.output(ScfStep).residual().to_bits(),
        "the SCF's commutator"
    );
    assert_eq!(b.terms().count(), 0, "no terms");
    println!(
        "water: loaded gradient {:?}, residual {:e}, bitwise",
        b.total(),
        b.residual()
    );

    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    refused(
        &format!("{WATER}[gradient]\nterms = true\nload = true\n"),
        &dir,
        "[gradient] load = true",
        "terms",
    );
    let input = common::fresh_output("gradient_files_device_record");
    std::fs::create_dir(&input).unwrap();
    std::fs::copy(dir.join("gradient.npy"), input.join("gradient.npy")).unwrap();
    std::fs::write(input.join("gradient.json"), "{ \"rms\": 1.0 }\n").unwrap();
    refused(
        &format!("{WATER}[gradient]\nload = true\n"),
        &input,
        "[gradient] load = true",
        "gradient.json",
    );
    std::fs::remove_dir_all(&input).unwrap();
}
