//! The DF-CASSCF gradient's and coupling's steps through their files on a
//! card (tier 4, `docs/step_files.md`, "The round-trip tests"): water's
//! SA-2 CAS(4,4) in 6-31G over cc-pVDZ-JKFIT, root 1's gradient and the
//! (0, 1) coupling, each step written by one run and loaded by the next.
//!
//! - The CASSCF's `df_gradient` and `gradient`, each through
//!   `common::round_trip`: the loaded step's `Output` bitwise where read
//!   from a file, and for the one the sum reads, the gradient within
//!   [`GRADIENT_BAR`] of the run's.
//! - `casscf_response` written and loaded by hand beside the CASSCF it
//!   was solved at, whose CI phases and orbitals its z_c and z_o are in,
//!   the one load of it setup takes: its `Output` bitwise and the
//!   gradient within [`GRADIENT_BAR`].
//! - `nac`, `Nac<Casscf>`, written and loaded by hand:
//!   the coupling, its numerator and CSF term, the energies and the
//!   Z-vector's report bitwise.
//! - The refusals no shape check sees, each `InvalidConfig` from the load
//!   naming the step's file: `gradient.json` of root 1 loaded at root 0
//!   and at `dynamic_weights_beta`, `casscf_response.json` of no mix
//!   loaded at `dynamic_weights_beta`, `nac.json` at `mult_ediff = false`
//!   loaded at `mult_ediff = true`; and `[gradient] load` beside
//!   `[gradient] terms`, at a dry budget's setup.
//!
//! **The bar.** A loaded step's downstream gradient comes from a second
//! CASSCF, a recomputation on the card, so it is compared at twice the
//! state-specific gradient's bar against PySCF (`docs/casscf_gradient.md`,
//! "The bars": 1e-8 hartree/bohr, first order in the two solves'
//! residuals, here `conv_tol_grad` 1e-9 and the Z-vector's 1e-10): each
//! run within 1e-8 of the converged gradient, the two within 2e-8 of one
//! another.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's configs and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, ErrorKind};
use fb_core_gpu::budget::Backing;
use std::marker::PhantomData;

use fb_steps::{Casscf, CasscfResponseStep, Config, DfGradient, Gradient, Nac, Run, run};

/// Two runs' gradients, each within 1e-8 hartree/bohr of the converged
/// one: twice the state-specific bar.
const GRADIENT_BAR: f64 = 2e-8;

/// Water's SA-2 CAS(4,4), its CASSCF polished to `conv_tol_grad` 1e-9,
/// then `tables`.
// FULL CHAIN: the round trips, which run the chain to write their files.
fn text(casscf: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"6-31g\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n\
         [casscf]\nncas = 4\nnelecas = 4\nnroots = 2\nconv_tol_grad = 1e-9\n{casscf}{tables}"
    )
}

/// `[gradient]` at root 1, whose plan holds `casscf_response`.
// FULL CHAIN: the round trips', which run the chain to write their files.
const GRADIENT: &str = "[gradient]\nroot = 1\n";

/// The directory `common::round_trip` wrote its first run into.
fn ran_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_ran"))
}

/// `text` parsed over `tests/data`'s geometries, reading `input`.
fn config(text: &str, input: Option<&Path>) -> Config {
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    config.input = input.map(Path::to_path_buf);
    config
}

/// The error of a run of `config` on `backing`, which is refused
/// `InvalidConfig` naming `file`.
fn refused(what: &str, config: Config, backing: Backing, file: &str) -> Error {
    let Err(error) = run(config, backing) else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{what}: {error}");
    assert!(error.message.contains(file), "{what}: {error}");
    error
}

/// The bits of `x`.
fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The two runs' gradients within [`GRADIENT_BAR`].
fn same_gradient(what: &str, ran: &Run, loaded: &Run) {
    let g = |run: &Run| {
        run.plan
            .output(Gradient::<Casscf>(PhantomData))
            .total()
            .to_vec()
    };
    let off = common::max_abs_difference(&g(loaded), &g(ran));
    println!("{what} loaded: the gradient {off:.1e} off");
    assert!(!off.is_nan() && off <= GRADIENT_BAR, "{what}: {off:e}");
}

/// `casscf_response` written, then loaded beside the CASSCF it solved
/// at: its rotations, residuals, products and mix bitwise, the loading
/// run saying it loaded the two alone, and the gradient the sum reads
/// within the bar; then its files, of no mix and no roots' z_r and g_r,
/// refused at `dynamic_weights_beta`, the CASSCF loaded beside it: the
/// first the load misses is the roots' z_o. By hand, not
/// through `common::round_trip`, which loads its step alone: z_c and z_o
/// are in the CASSCF's CI phases and orbitals, which a second CASSCF need
/// not share, so a response loads only with the CASSCF it was solved at,
/// and alone is refused at setup (`casscf_gradient_host.rs`).
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_casscf_response_round_trips_through_its_files() {
    let _card = common::hold_the_card();
    let ran_at = common::fresh_output("casscf_gradient_files_response_ran");
    let tables = |key: &str| format!("{GRADIENT}[casscf_response]\n{key} = true\n");
    let mut first = config(&text("write = true\n", &tables("write")), None);
    first.output = Some(ran_at.clone());
    let ran = run(first, Backing::Real).expect("the run writing the response's files");
    ran.write().unwrap();
    for file in [
        "casscf_response.json",
        "casscf_z_orbital.npy",
        "casscf_z_ci.npy",
    ] {
        assert!(ran_at.join(file).is_file(), "{file} is written");
    }
    let loaded = run(
        config(&text("load = true\n", &tables("load")), Some(&ran_at)),
        Backing::Real,
    )
    .expect("the run loading the CASSCF and the response");
    for step in ["casscf", "casscf_response", "df_gradient", "gradient"] {
        assert!(!ran.loaded(step), "the first run computes {step}");
        let want = matches!(step, "casscf" | "casscf_response");
        assert_eq!(loaded.loaded(step), want, "{step}");
    }
    let (a, b) = (
        ran.plan.output(CasscfResponseStep),
        loaded.plan.output(CasscfResponseStep),
    );
    assert_eq!(bits(b.theta()), bits(a.theta()), "Θ");
    assert_eq!(bits(b.residuals()), bits(a.residuals()), "the residuals");
    assert_eq!(b.products(), a.products(), "the products");
    assert_eq!(bits(b.mix()), bits(a.mix()), "the mix");
    same_gradient("casscf_response", &ran, &loaded);

    refused(
        "a response of no mix loaded at dynamic_weights_beta",
        config(
            &text("load = true\ndynamic_weights_beta = 3.0\n", &tables("load")),
            Some(&ran_at),
        ),
        Backing::Real,
        "casscf_roots_z_orbital.npy",
    );
}

/// The CASSCF's `df_gradient` written, then loaded: its three-center
/// term, W, D and W bitwise, and the gradient the sum reads within the
/// bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow (#4103): `waters_casscf_response_round_trips_through_its_files` is its fast representative.
fn waters_casscf_df_gradient_round_trips_through_its_files() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let (ran, loaded) = common::round_trip::<DfGradient<Casscf>>(
        &text("", &format!("{GRADIENT}[df_gradient]\n")),
        Backing::Real,
        "casscf_gradient_files_df",
        &[
            "casscf_three_center_gradient.npy",
            "casscf_metric_weight.npy",
            "casscf_densities.npy",
        ],
    );
    let (a, b) = (
        ran.plan.output(DfGradient::<Casscf>(PhantomData)),
        loaded.plan.output(DfGradient::<Casscf>(PhantomData)),
    );
    let ((da, wa, qa, ta), (db, wb, qb, tb)) = (a.pass(0), b.pass(0));
    assert_eq!(bits(tb), bits(ta), "the three-center term");
    assert_eq!(bits(qb), bits(qa), "W_PQ");
    assert_eq!(bits(db), bits(da), "D");
    assert_eq!(bits(wb), bits(wa), "the energy-weighted density");
    same_gradient("df_gradient", &ran, &loaded);
}

/// The CASSCF's `gradient` written, then loaded: the gradient, the energy, ‖g‖
/// and the Z-vector's report bitwise. Its record of root 1 is refused at
/// root 0 and at `dynamic_weights_beta`, and a load beside `[gradient]
/// terms` at a dry budget's setup.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow (#4103): `waters_casscf_response_round_trips_through_its_files` is its fast representative.
fn waters_casscf_gradient_round_trips_through_its_files() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let name = "casscf_gradient_files_sum";
    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        &text("", GRADIENT),
        Backing::Real,
        name,
        &["gradient.json", "gradient.npy"],
    );
    let (a, b) = (
        ran.plan.output(Gradient::<Casscf>(PhantomData)),
        loaded.plan.output(Gradient::<Casscf>(PhantomData)),
    );
    assert_eq!(bits(b.total()), bits(a.total()), "the gradient");
    let (a, b) = (a.casscf().unwrap(), b.casscf().unwrap());
    assert_eq!(b.energy().to_bits(), a.energy().to_bits(), "the energy");
    assert_eq!(
        b.gradient_norm().to_bits(),
        a.gradient_norm().to_bits(),
        "‖g‖"
    );
    assert_eq!(b.response(), a.response(), "the Z-vector's report");
    assert!(a.response().is_some(), "two roots solve a Z-vector");

    let input = ran_dir(name);
    let loads = "load = true\n";
    refused(
        "root 1's gradient loaded at root 0",
        config(
            &text("", &format!("[gradient]\nroot = 0\n{loads}")),
            Some(&input),
        ),
        Backing::Real,
        "gradient.json",
    );
    refused(
        "a gradient of no mix loaded at dynamic_weights_beta",
        config(
            &text(
                "dynamic_weights_beta = 3.0\n",
                &format!("{GRADIENT}{loads}"),
            ),
            Some(&input),
        ),
        Backing::Real,
        "gradient.json",
    );
    let terms = format!("[gradient]\nroot = 1\nterms = true\n{loads}");
    let error = refused(
        "a load beside [gradient] terms",
        config(&text("", &terms), Some(&input)),
        Backing::Dry,
        "[gradient] terms",
    );
    assert!(error.message.contains("[gradient] load"), "{error}");
}

/// `Nac<Casscf>` written, then loaded: the coupling,
/// its numerator and CSF term, the energies and the Z-vector's report
/// bitwise, the loading run saying it loaded `nac` alone; then its
/// record at `mult_ediff = false` refused at `mult_ediff = true`.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow (#4103): `waters_casscf_response_round_trips_through_its_files` is its fast representative.
fn waters_casscf_nac_round_trips_through_its_files() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let nac = "[nac]\nstates = [0, 1]\n";
    let ran_at = common::fresh_output("casscf_gradient_files_nac_ran");
    let mut first = config(&text("", &format!("{nac}write = true\n")), None);
    first.output = Some(ran_at.clone());
    let ran = run(first, Backing::Real).expect("the run writing nac's files");
    ran.write().unwrap();
    for file in ["nac.json", "nac.npy"] {
        assert!(ran_at.join(file).is_file(), "{file} is written");
    }
    let loads = format!("{nac}load = true\n");
    let loaded = run(config(&text("", &loads), Some(&ran_at)), Backing::Real)
        .expect("the run loading nac's files");
    for step in ["casscf", "casscf_response", "df_gradient", "nac"] {
        assert!(!ran.loaded(step), "the first run computes {step}");
        assert_eq!(loaded.loaded(step), step == "nac", "{step}");
    }
    let (a, b) = (
        ran.plan.output(Nac::<Casscf>(PhantomData)),
        loaded.plan.output(Nac::<Casscf>(PhantomData)),
    );
    assert_eq!(bits(b.total()), bits(a.total()), "the coupling");
    assert_eq!(bits(b.numerator()), bits(a.numerator()), "h_IJ");
    assert_eq!(bits(b.csf()), bits(a.csf()), "the CSF term");
    let (a, b) = (a.casscf().expect("a record"), b.casscf().expect("a record"));
    assert_eq!(
        [b.energies().0.to_bits(), b.energies().1.to_bits()],
        [a.energies().0.to_bits(), a.energies().1.to_bits()],
        "the energies"
    );
    assert_eq!(b.response(), a.response(), "the Z-vector's report");

    refused(
        "a coupling at mult_ediff = false loaded at true",
        config(
            &text("", &format!("{loads}mult_ediff = true\n")),
            Some(&ran_at),
        ),
        Backing::Real,
        "nac.json",
    );
}
