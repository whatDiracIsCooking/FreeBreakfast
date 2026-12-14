//! The `multipoles` step on the card (tier 4): water's dipole, quadrupole
//! and octupole about a non-zero origin from the SCF loaded from the
//! committed run `runs/h2o_ccpvdz`, against PySCF's DF-RHF over the same
//! basis and aux set (`tests/data/multipoles.json`,
//! `multipoles_reference.py`); the nuclear part against its closed form;
//! and the step's file round trip.
//!
//! **The bar, by analysis, one run.** A moment is `tr(D M^e)` plus a
//! constant, first order in the density. The two densities differ from
//! the exact SCF solution's by rotations `κ = M_H⁻¹ F_vo`, `M_H` the real
//! singlet orbital Hessian `A + B` and `F_vo` the Fock matrix's
//! virtual-occupied block at the converged orbitals (the RHF Hessian is
//! `4 M_H` against the gradient `4 F_vo`), so `‖κ‖ ≤ ‖F_vo‖ / λ_min`. Ours
//! is the fixture's: its commutator `‖[F', D']‖_F = 2√2 ‖F_vo‖` is
//! `scf.json`'s `residual`; PySCF's is the reference's own `f_vo` (its
//! gradient is `2 F_vo`). A rotation moves the MO-basis density by `2 κ_ai`
//! in each of the `(a, i)` and `(i, a)` blocks, so a moment by `4 Σ κ_ai
//! M'_ai`, `M' = Cᵀ M C`, at most `4 ‖κ‖ ‖M'_vo‖_F`; second order in κ is
//! under 1e-18. Each component is held to `4 (‖F_vo‖ + ‖F_vo‖_PySCF) /
//! λ_min · ‖M'_vo‖_F` plus the contraction's rounding, `2 n_ao² ε Σ |D
//! M|`, the reference's `vo_norm` and `abs_sum`. The fitted set and the
//! Schwarz screen are the same (`[eri] schwarz_threshold = 0` against
//! PySCF's unscreened DF), so the fit adds nothing to the miss.
//!
//! The nuclear part is held to its closed form `Σ_A Z_A Π_k (R_A,k −
//! O_k)^e_k`, evaluated here by `powi`, to 1e-13 relative: the rounding
//! of a sum over three atoms of products of at most three factors.
//!
//! The round trip is bitwise: what a load reads from `multipoles.json` is
//! the bytes serde_json wrote in its shortest round-trip form.
//!
//! `moment_matrices.npy` (`[multipoles] moment_matrices`) contracted with
//! the run's density gives the record's electronic parts to the
//! contraction's rounding, `2 n_ao² ε Σ |D M|`: the step's own sum over
//! the same matrices and density, the file's bytes the matrices it held.
//! A loaded step builds them again on the host, so its file is the run's
//! bytes, and a load reads no matrices, so it runs with the file gone.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use std::marker::PhantomData;

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_integrals_host::r_moment::components;
use fb_integrals_host::v_potential_en::point_charges;
use fb_steps::{Config, Moments, Multipoles, Scf, ScfStep, run};

/// The fixture the SCF is loaded from (`tests/data/runs`).
const CASE: &str = "h2o_ccpvdz";

/// The moment matrices' file, under `[multipoles] moment_matrices`.
const MATRICES: &str = "moment_matrices.npy";

/// Each order's name in the reference and in `multipoles.json`.
const ORDERS: [&str; 3] = ["dipole", "quadrupole", "octupole"];

/// The nuclear part's bar against its closed form, relative.
const NUCLEAR_BAR: f64 = 1e-13;

/// `multipoles.json`'s reference (`tests/data/multipoles_reference.py`).
fn reference() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(common::data("multipoles.json")).unwrap())
        .unwrap()
}

/// A JSON array of numbers.
fn numbers(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// The fixture's config, `[scf]` its own, its SCF loaded, with
/// `[multipoles]` about `origin`: `output` unset, NaN-filled.
fn loaded(origin: &[f64]) -> Config {
    let path = common::runs().join(format!("{CASE}.toml"));
    let fixture = std::fs::read_to_string(&path).unwrap();
    let text = format!(
        "input = \"{CASE}\"\n{fixture}[multipoles]\n\
         origin = [{}, {}, {}]\n",
        origin[0], origin[1], origin[2]
    );
    let mut config = Config::parse(&text, &common::runs()).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config.options_mut::<ScfStep>().load = true;
    config
}

/// Water's moments through the octupole about the reference's origin,
/// each total component against PySCF's at the module's bar, and the
/// nuclear part against its closed form.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_moments_match_pyscfs_df_rhf() {
    let reference = reference();
    let origin = numbers(&reference["origin"]);
    let case = &reference["cases"][CASE];
    let run = run(loaded(&origin), Backing::Real).unwrap();
    assert!(run.loaded("scf"), "the SCF is the fixture's");
    let shared = run.plan.bus().shared();
    let n = shared.dims.n_ao;
    assert_eq!(n as u64, case["nao"].as_u64().unwrap(), "the basis");
    let residual = run.plan.output(ScfStep).residual();
    let f_vo = residual / (2.0 * std::f64::consts::SQRT_2) + case["f_vo"].as_f64().unwrap();
    let kappa = f_vo / case["lambda_min"].as_f64().unwrap();
    println!("residual {residual:.2e}, |kappa| <= {kappa:.2e}");
    let out = run.plan.output(Multipoles::<Scf>(PhantomData));
    let moments: &Moments = out.moments();
    assert_eq!(moments.max_order(), 3, "the default order");
    let charges = point_charges(&shared.molecule);
    for (k, name) in ORDERS.iter().enumerate() {
        let order = k + 1;
        let want = &case["orders"][order.to_string()];
        let (total, vo, abs) = (
            numbers(&want["total"]),
            numbers(&want["vo_norm"]),
            numbers(&want["abs_sum"]),
        );
        for (c, power) in components(order).into_iter().enumerate() {
            let bar = 4.0 * kappa * vo[c] + 2.0 * (n * n) as f64 * f64::EPSILON * abs[c];
            let got = moments.total(order)[c];
            let off = (got - total[c]).abs();
            println!("{name} {power:?}: {got:.12} off {off:.2e} (bar {bar:.2e})");
            assert!(off <= bar, "{name} {power:?}: {got} against {} ", total[c]);

            let closed: f64 = charges
                .iter()
                .map(|q| {
                    (0..3).fold(q.charge, |p, a| {
                        p * (q.position[a] - origin[a]).powi(power[a] as i32)
                    })
                })
                .sum();
            let nuclear = moments.nuclear(order)[c];
            assert!(
                (nuclear - closed).abs() <= NUCLEAR_BAR * closed.abs().max(f64::MIN_POSITIVE),
                "{name} {power:?}: nuclear {nuclear} against {closed}"
            );
            let sum = moments.electronic(order)[c] + nuclear;
            assert_eq!(got.to_bits(), sum.to_bits(), "{name} {power:?}: the sum");
        }
    }
}

/// The step's round trip through `common::round_trip`: `multipoles.json`
/// written, loaded in a fresh plan, the load's parts the run's bitwise and
/// its file the run's bytes; and the refusals of a load with no input or
/// no file.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_moments_round_trip_through_multipoles_json() {
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    let text = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [resources]\nnan_fill = true\n[multipoles]\norigin = [0.3, -0.2, 0.5]\n";
    let (ran, loaded) = common::round_trip::<Multipoles<Scf>>(
        text,
        Backing::Real,
        "multipoles_device",
        &["multipoles.json"],
    );
    let (a, b) = (
        ran.plan.output(Multipoles::<Scf>(PhantomData)),
        loaded.plan.output(Multipoles::<Scf>(PhantomData)),
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for order in 1..=3 {
        let (a, b) = (a.moments(), b.moments());
        assert_eq!(
            bits(a.electronic(order)),
            bits(b.electronic(order)),
            "{order}"
        );
        assert_eq!(bits(a.nuclear(order)), bits(b.nuclear(order)), "{order}");
        assert_eq!(bits(a.total(order)), bits(b.total(order)), "{order}");
    }
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    assert!(
        !dir.join(MATRICES).exists(),
        "no moment matrices without the option"
    );
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multipoles.json")).unwrap())
            .unwrap();
    assert_eq!(json["max_order"], 3);
    assert_eq!(json["scf"]["quadrupole"]["components"][1], "xy");
    let theta = numbers(&json["scf"]["traceless_quadrupole"]);
    let trace = theta[0] + theta[3] + theta[5];
    assert!(trace.abs() <= 1e-12 * theta.iter().fold(0.0_f64, |m, t| m.max(t.abs())));
}

/// `[multipoles] moment_matrices`: `moment_matrices.npy` written, `19 ×
/// n_ao × n_ao`, each order's components in turn, its contraction with
/// the run's density each electronic part of `multipoles.json` at the
/// module's bar; a loaded step's file the run's bytes; and a load from a
/// run's files without it holding the run's parts bitwise.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_moment_matrices_give_the_records_electronic_parts() {
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    let text = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [resources]\nnan_fill = true\n[multipoles]\norigin = [0.3, -0.2, 0.5]\n\
                moment_matrices = true\n";
    let (ran, loaded) = common::round_trip::<Multipoles<Scf>>(
        text,
        Backing::Real,
        "multipoles_matrices_device",
        &["multipoles.json"],
    );
    let shared = ran.plan.bus().shared();
    let n = shared.dims.n_ao;
    let dir = shared.config.output.clone().unwrap();
    let path = dir.join(MATRICES);
    assert_eq!(
        fb_io::npy::read_npy_shape(&path).unwrap(),
        [19, n, n],
        "the components by n_ao by n_ao"
    );
    let mut matrices = vec![0.0; 19 * n * n];
    fb_io::npy::read_npy_c_into(&path, &[19, n, n], &mut matrices).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multipoles.json")).unwrap())
            .unwrap();
    let scf = ran.plan.output(ScfStep);
    let d = scf.d();
    let mut m = matrices.chunks_exact(n * n);
    for (k, name) in ORDERS.iter().enumerate() {
        let electronic = numbers(&json["scf"][name]["electronic"]);
        for (c, power) in components(k + 1).into_iter().enumerate() {
            let m = m.next().unwrap();
            let got = -d.iter().zip(m).map(|(d, m)| d * m).sum::<f64>();
            let abs: f64 = d.iter().zip(m).map(|(d, m)| (d * m).abs()).sum();
            let bar = 2.0 * (n * n) as f64 * f64::EPSILON * abs;
            let off = (got - electronic[c]).abs();
            println!("{name} {power:?}: off {off:.2e} (bar {bar:.2e})");
            assert!(
                off <= bar,
                "{name} {power:?}: {got} against {}",
                electronic[c]
            );
        }
    }
    let loaded_dir = loaded.plan.bus().shared().config.output.clone().unwrap();
    assert_eq!(
        std::fs::read(loaded_dir.join(MATRICES)).unwrap(),
        std::fs::read(&path).unwrap(),
        "the loaded step builds the run's matrices"
    );

    std::fs::remove_file(&path).unwrap();
    let mut config = Config::parse(&format!("{text}load = true\n"), &common::geometry("")).unwrap();
    config.input = Some(dir);
    config.output = None;
    config.options_mut::<ScfStep>().load = true;
    let again = run(config, Backing::Real).expect("a load without the matrices");
    assert!(again.loaded("multipoles"), "the step loads");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (a, b) = (
        ran.plan.output(Multipoles::<Scf>(PhantomData)),
        again.plan.output(Multipoles::<Scf>(PhantomData)),
    );
    for order in 1..=3 {
        let (a, b) = (a.moments(), b.moments());
        assert_eq!(bits(a.total(order)), bits(b.total(order)), "{order}");
    }
}
