//! `[casscf] earlier_input` on a card (tier 4): the CASSCF's start from
//! orbitals extrapolated over the two points before it along a step,
//! C = orth(2 C₁′ − C₀′) (`docs/step_files.md`, "The CASSCF's start"),
//! against the start from the last point's carried alone, through
//! [`fb_steps::run`]: the step's own start, no method crate's, so its
//! subject is the chain. The points are x_k = x₀ + k (x₁ − x₀), x₁ one
//! atom moved +0.02 bohr along x, each converged from the one before
//! (`experimental/zvector_solves`' `path`).
//!
//! **The bars, by analysis, one run.**
//! - **The extrapolated start reaches the carried start's weighted energy
//!   at 1e-10 hartree**: both converge to one stationary point at
//!   `conv_tol_grad`, the energy quadratic in what each leaves (‖g‖² over
//!   H̃'s least eigenvalue, ~1e-12 at 1e-6). Its first ‖g‖ is first order
//!   in the extrapolation's error, second order in the step (the
//!   prototype's 3.5e-4 on water and 5.6e-4 on decapentaene, against the
//!   carried start's 1.3e-2 and 2.1e-2, `experimental/zvector_solves`'
//!   `casscf_start.md`): under 1e-3 and fewer macro iterations.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, run};

/// The extrapolated start's energy against the carried start's, hartree.
const RESTART_BAR: f64 = 1e-10;

/// `[casscf]`'s lines for each point of [`along`].
struct Along<'a> {
    name: &'a str,
    /// `tests/data/` or `examples/` geometry, Angstrom.
    xyz: PathBuf,
    /// The xyz line, 0-based, of the atom moved along x.
    line: usize,
    casscf: &'a str,
}

/// One start's CASSCF at the step's third point: its weighted energy,
/// its macro iterations, and ‖g‖ at its start and at its end.
#[derive(Debug)]
struct Started {
    energy: f64,
    macro_iterations: usize,
    start: f64,
    gradient_norm: f64,
}

/// `case`'s three points x_k = x₀ + k (x₁ − x₀), x₁ its atom at `line`
/// moved +0.02 bohr along x, each a CASSCF in cc-pVDZ over cc-pVDZ-JKFIT,
/// k = 1 and 2 started from k − 1's files (`start = "input"`, `active`
/// dropped: the files are in the CASSCF's own order); and k = 2 again
/// from orbitals extrapolated over k = 0 and 1 (`earlier_input`). The
/// carried start's and the extrapolated one's runs at k = 2.
// FULL CHAIN: each point's CASSCF starts from the files the point before
// wrote, and its SCF is that geometry's alone.
fn along(case: &Along<'_>) -> (Started, Started) {
    let dir = common::fresh_output(&format!("casscf_extrapolated_{}", case.name));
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
    let point = |k: usize, start: &str, input: Option<PathBuf>, output: Option<PathBuf>| {
        let mut config = common::chain_with(&xyz(k), &format!("[casscf]\n{}{start}", case.casscf));
        if input.is_some() {
            config.options_mut::<CasscfStep>().active.clear();
        }
        (config.input, config.output) = (input, output);
        config
    };
    let from = "start = \"input\"\n";
    for k in 0..2 {
        let (start, input) = match k {
            0 => ("", None),
            _ => (from, Some(dir.join("k0"))),
        };
        let ran = run(
            point(k, start, input, Some(dir.join(format!("k{k}")))),
            Backing::Real,
        )
        .unwrap_or_else(|e| panic!("{} k = {k}: {e}", case.name));
        ran.write().unwrap();
    }
    let started = |config: Config| {
        let ran = run(config, Backing::Real).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let out = ran.plan.output(CasscfStep);
        Started {
            energy: out.energy(),
            macro_iterations: out.macro_iterations(),
            start: out.start_gradient_norm().expect("a run's start"),
            gradient_norm: out.gradient_norm(),
        }
    };
    let carried = started(point(2, from, Some(dir.join("k1")), None));
    let mut config = point(2, from, Some(dir.join("k1")), None);
    config.options_mut::<CasscfStep>().earlier_input = Some(dir.join("k0"));
    let extrapolated = started(config);
    println!(
        "{} k = 2: carried {carried:?}; extrapolated {extrapolated:?}; |dE| = {:.1e}",
        case.name,
        (extrapolated.energy - carried.energy).abs()
    );
    (carried, extrapolated)
}

/// [`along`]'s bars: the extrapolated start reaches the carried start's
/// weighted energy at [`RESTART_BAR`], converged under `conv_tol_grad`,
/// from a first ‖g‖ at or under 1e-3, in at most `most` macro
/// iterations, fewer than the carried start's.
fn starts_closer(case: &Along<'_>, conv_tol_grad: f64, most: usize) {
    let (carried, extrapolated) = along(case);
    let miss = (extrapolated.energy - carried.energy).abs();
    assert!(miss <= RESTART_BAR, "|dE| = {miss:e} over {RESTART_BAR:e}");
    for (start, run) in [("carried", &carried), ("extrapolated", &extrapolated)] {
        assert!(
            run.gradient_norm < conv_tol_grad,
            "{start}: |g| {}",
            run.gradient_norm
        );
    }
    assert!(
        extrapolated.start <= 1e-3,
        "first |g| {:e}",
        extrapolated.start
    );
    assert!(
        extrapolated.macro_iterations <= most
            && extrapolated.macro_iterations < carried.macro_iterations,
        "{} macro iterations, carried {}",
        extrapolated.macro_iterations,
        carried.macro_iterations
    );
}

/// Skew water's SA(3)-CAS(4,4) along a step, its first H moved: the start
/// from orbitals extrapolated over k = 0 and 1 reaches the carried
/// start's energy at k = 2 closer and sooner ([`starts_closer`]; the
/// prototype's 4 macro iterations carried, 3 extrapolated).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_extrapolated_start_starts_closer() {
    let case = Along {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nconv_tol_grad = 1e-8\n",
    };
    starts_closer(&case, 1e-8, 3);
}

/// Decapentaene's SA(2)-CAS(10,10) over its π space along a step, its
/// first C moved: [`starts_closer`] in at most 3 macro iterations (the
/// prototype's 5 carried). A slow case: four decapentaene chains in
/// cc-pVDZ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn decapentaenes_extrapolated_start_converges_in_three() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let case = Along {
        name: "decapentaene",
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nnroots = 2\n\
                 active = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n",
    };
    starts_closer(&case, 1e-6, 3);
}
