//! `[nevpt2_response] start = "input"` on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "Config"): a dynamics step's QD-NEVPT2
//! gradient and coupling, `[gradient] root = 1` beside `[nac] states =
//! [0, 1]` (`pieces = false`, h_PQ's column the folded one), its
//! `nevpt2_response` started from the step before's files, each column
//! carried to this geometry and its ρ H̃'s, against the same step cold,
//! in one process. The points are x₀ and x₁, one atom moved +0.02 bohr
//! along x; x₀'s chain runs from the SCF, and x₁'s CASSCF, cold and
//! carried alike, starts from x₀'s files (`[casscf] start = "input"`), so
//! both converge to one stationary point.
//!
//! **The bars, by analysis, one run.** The two runs solve the same
//! systems at the same point from different starts, so they differ by
//! the Z-vectors' stops and the reduction order alone:
//! - **Each column's unreduced residual at or under its tolerance t**, the
//!   solve's own check, from any start.
//! - **The gradient within 1e-8 hartree/bohr and the coupling within
//!   1e-8 / |E_Q − E_P|**, the coupling's overall sign aligned (each run's
//!   CASSCF picks its roots' gauge), the joint case's bars
//!   (`qd_nevpt2_gradient_and_nac_device.rs`, "The bars"): each Z-vector
//!   within 2t/ρ of the exact one, from either start (printed, not gated).
//! - **No probe column**: the carried run's ρ is the record's, bit for
//!   bit, which a probe would have replaced.
//! - **Fewer products of H̃**, the solves' own, the probe's not counted:
//!   the carried start leaves the transport's error, ‖λ₁ − T(λ₀)‖ / ‖λ₁‖
//!   a few 1e-3 on water and 1e-2 on decapentaene in the prototype
//!   (`experimental/zvector_solves`' `path`), against 1 from zero.
//!

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::PathBuf;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, Nac, Nevpt2, Nevpt2ResponseStep, run};

/// The gradient's bar, and the coupling's numerator's (the module's).
const APART: f64 = 1e-8;

/// A case: its geometry, the xyz line (0-based) of the atom moved, its
/// `[casscf]` lines and its contraction.
struct Case<'a> {
    name: &'a str,
    xyz: PathBuf,
    line: usize,
    casscf: &'a str,
    contraction: &'a str,
}

/// What a run at x₁ says: the gradient, the coupling, H_eff's spectrum,
/// `nevpt2_response`'s ρ and products, and each column's residual and
/// tolerance.
#[derive(Debug)]
struct Step {
    gradient: Vec<f64>,
    coupling: Vec<f64>,
    spectrum: Vec<f64>,
    rho: Option<f64>,
    products: usize,
    residuals: [(f64, f64); 2],
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `case`'s step: x₀'s chain written, then x₁ cold and carried; their
/// [`Step`]s and x₀'s ρ.
// FULL CHAIN: x₀ runs from its SCF; x₁'s CASSCF starts from x₀'s files.
fn step(case: &Case<'_>) -> (Step, Step, f64, f64) {
    let dir = common::fresh_output(&format!("qd_nevpt2_carried_start_{}", case.name));
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string(&case.xyz).unwrap();
    let xyz = |k: usize| {
        let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
        let fields: Vec<&str> = lines[case.line].split_whitespace().collect();
        let x: f64 = fields[1].parse().unwrap();
        let moved = x + k as f64 * 0.02 / fb_core::constants::BOHR_PER_ANGSTROM;
        lines[case.line] = format!("{} {moved:.12} {} {}", fields[0], fields[2], fields[3]);
        let at = dir.join(format!("x{k}.xyz"));
        std::fs::write(&at, lines.join("\n") + "\n").unwrap();
        at.display().to_string()
    };
    let tables = format!(
        "[nevpt2]\nquasi_degenerate = true\ncontraction = \"{}\"\n\
         [gradient]\nroot = 1\n[nac]\nstates = [0, 1]\n",
        case.contraction
    );
    let point = |k: usize, extra: &str| {
        let mut config = common::chain_with(
            &xyz(k),
            &format!("[casscf]\n{}{extra}{tables}", case.casscf),
        );
        if k > 0 {
            config.options_mut::<CasscfStep>().active.clear();
            config.input = Some(dir.join("x0"));
        }
        config
    };
    // x₀ writes its `nevpt2_response` files, which no run writes unasked.
    let mut first = point(0, "");
    first.output = Some(dir.join("x0"));
    first
        .set_table("nevpt2_response", "write = true\n")
        .unwrap();
    let started = std::time::Instant::now();
    let ran = run(first, Backing::Real).unwrap_or_else(|e| panic!("{} x0: {e}", case.name));
    ran.write().unwrap();
    println!(
        "{} x0: ran in {:.1} s",
        case.name,
        started.elapsed().as_secs_f64()
    );
    let rho = (ran.plan.output(Nevpt2ResponseStep).rho()).expect("x0's ρ");
    drop(ran);
    let from = "start = \"input\"\n";
    let tolerance = point(1, from).options::<CasscfStep>().response_tolerance;
    let at_x1 = |label: &str, config: Config| {
        let started = std::time::Instant::now();
        let ran =
            run(config, Backing::Real).unwrap_or_else(|e| panic!("{} {label}: {e}", case.name));
        println!(
            "{} x1 {label}: ran in {:.1} s",
            case.name,
            started.elapsed().as_secs_f64()
        );
        let response = ran.plan.output(Nevpt2ResponseStep);
        let (residual, _) = response.residual(0);
        let (_, _, _, _, [residuals, tolerances]) =
            response.coupling_report().expect("the coupling");
        let nac = ran.plan.output(Nac::<Nevpt2>(PhantomData));
        let record = nac.nevpt2().expect("NEVPT2's record");
        Step {
            gradient: (ran.plan.output(Gradient::<Casscf>(PhantomData)).total()).to_vec(),
            coupling: nac.total().to_vec(),
            spectrum: record.spectrum().0.to_vec(),
            rho: response.rho(),
            products: response.products(),
            residuals: [(residual, tolerance), (residuals[0], tolerances[0])],
        }
    };
    let cold = at_x1("cold", point(1, from));
    let mut carried = point(1, from);
    carried.set_table("nevpt2_response", from).unwrap();
    let carried = at_x1("carried", carried);
    (cold, carried, rho, tolerance)
}

/// [`step`]'s bars (the module's).
fn carries(case: &Case<'_>) {
    let (cold, carried, rho, tolerance) = step(case);
    println!("{}: cold {cold:?}; carried {carried:?}", case.name);
    for (label, run) in [("cold", &cold), ("carried", &carried)] {
        for (column, (residual, t)) in run.residuals.iter().enumerate() {
            assert!(
                residual <= t,
                "{label}: column {column}'s residual {residual:e} over {t:e}"
            );
        }
    }
    let gap = (carried.spectrum[1] - carried.spectrum[0]).abs();
    // The coupling's overall sign is each run's root gauge: aligned first.
    let dot: f64 = (carried.coupling.iter().zip(&cold.coupling))
        .map(|(a, b)| a * b)
        .sum();
    let aligned: Vec<f64> = (cold.coupling.iter()).map(|x| x * dot.signum()).collect();
    let (gradient, coupling) = (
        worst(&carried.gradient, &cold.gradient),
        worst(&carried.coupling, &aligned),
    );
    println!(
        "{}: the gradient max |d| {gradient:.1e} (bar {APART:.0e}), the coupling {coupling:.1e} \
         (bar {:.1e}, gap {gap:.3e}); 2t/ρ {:.1e} at ρ {rho:.4e}; products {} cold, {} carried",
        case.name,
        APART / gap,
        2.0 * tolerance / rho,
        cold.products,
        carried.products
    );
    assert!(gradient <= APART, "the gradient: |d| = {gradient:e}");
    assert!(coupling <= APART / gap, "the coupling: |d| = {coupling:e}");
    assert_eq!(
        carried.rho,
        Some(rho),
        "a probe column replaced the carried ρ"
    );
    assert!(
        carried.products < cold.products,
        "{} products carried, {} cold",
        carried.products,
        cold.products
    );
}

/// Skew water's SA(3)-CAS(4,4) at unequal weights (every pair rotating,
/// so each column carries a Θ), its first H moved: [`carries`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_carried_start_is_the_cold_steps_in_fewer_products_water() {
    carries(&Case {
        name: "water",
        xyz: std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        contraction: "sc",
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, its first C
/// moved, in `contraction`, in a test binary, its allocation record
/// armed: [`carries`].
fn decapentaene(name: &str, contraction: &str) {
    carries(&Case {
        name,
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nactive = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n\
                 nroots = 2\n",
        contraction,
    });
}

/// [`decapentaene`] in SC. A slow case, the nightly's (`docs/testing.md`,
/// "Slow cases"), the water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_carried_start_is_the_cold_steps_in_fewer_products_decapentaene() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    decapentaene("decapentaene", "sc");
}

/// [`decapentaene`] in PC. A slow case, the nightly's (`docs/testing.md`,
/// "Slow cases"), the water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_carried_start_is_the_cold_steps_in_fewer_products_decapentaene_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    decapentaene("decapentaene_pc", "pc");
}
