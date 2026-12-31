//! `[nevpt2_response] start = "input"` beside `[casscf] earlier_input`
//! on a card (tier 4, `docs/nevpt2_gradient.md`, "Config"): a dynamics
//! step's QD-NEVPT2 gradients and coupling in
//! `experimental/step_redundancy/step.toml`'s shape (PC, `[gradient] roots
//! = [0, 1]` beside `[nac] states = [0, 1]`, the gate off at
//! `response_tolerance = 1e-6`) on a three-point path, x_k one atom moved
//! k 0.02 bohr along x: x₀'s chain from its SCF, written; x₁ carried from
//! it (`[casscf]` and `[nevpt2_response] start = "input"`), written; then
//! x₂ carried from x₁, and x₂ from x₁ with `earlier_input` x₀, each QD
//! column started from 2 T(λ₁) − T(λ₀) and the CASSCF from orbitals
//! extrapolated over the two, in one process. And over four points: x₄
//! from x₃ and x₂, and from x₃, x₂, x₁ and x₀.
//!
//! **The bars, by analysis, one run.** The two runs at the last x solve the same
//! systems at the same point to the same stops from different starts, the
//! CASSCF's included, so they differ by the solves' stops alone:
//! - **Each column's unreduced residual at or under its tolerance t**, the
//!   solve's own check, from any start.
//! - **The gradients within 1e-6 hartree/bohr and the coupling within 1e-6
//!   of its largest component**, its overall sign aligned (each run's
//!   CASSCF picks its roots' gauge), the carried step's bars
//!   (`experimental/step_tolerances/tolerances.md`): at t = 1e-6 each
//!   Z-vector is within 2t/ρ of the exact one from either start, and each
//!   CASSCF within its `conv_tol_grad`.
//! - **No more products of H̃** from the extrapolated start, the solves'
//!   own: its error is second order in the step, the carried one's first
//!   (`experimental/zvector_solves/extrapolated.md`), and over four points
//!   fourth.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, Nac, Nevpt2, Nevpt2ResponseStep, run};

use crate::common;

/// The gradients' bar, hartree/bohr, and the coupling's, of its largest
/// component (the module's).
const BAR: f64 = 1e-6;

/// The Z-vectors' `response_tolerance`, the carried step's.
const TOLERANCE: f64 = 1e-6;

/// A case: its geometry, the xyz line (0-based) of the atom moved and
/// its `[casscf]` lines.
struct Case<'a> {
    name: &'a str,
    xyz: PathBuf,
    line: usize,
    casscf: &'a str,
    /// The points behind the last x that its two starts are taken over.
    points: [usize; 2],
}

/// What a run at the last x says: the gradients, the coupling, `nevpt2_response`'s
/// products, and each column's residual and tolerance.
#[derive(Debug)]
struct Step {
    gradient: Vec<f64>,
    coupling: Vec<f64>,
    products: usize,
    residuals: Vec<(f64, f64)>,
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `case`'s path: every x before the last written, each carried from the
/// one before, then the last from each of `case.points`; the bars (the
/// module's).
#[expect(
    clippy::too_many_lines,
    reason = "a path of runs, each started from the files of the one before, then their bars"
)]
// FULL CHAIN: x₀ runs from its SCF; each later CASSCF starts from the
// point before's files.
fn extrapolates(case: &Case<'_>) {
    let dir = common::fresh_output(&format!("qd_nevpt2_extrapolated_start_{}", case.name));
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
    let tables = "[nevpt2]\ncontraction = \"pc\"\nquasi_degenerate = true\nfrozen_core = false\n\
                  [gradient]\nroots = [0, 1]\n[nac]\nstates = [0, 1]\n";
    let carried = "start = \"input\"\n";
    // x_k's config over `points` points: from x_{k−1}'s directory past x₀,
    // those before it its `earlier_input`, and its `nevpt2_response` files
    // written or not.
    let point = |k: usize, points: usize, write: bool| {
        let from = if k > 0 { carried } else { "" };
        let mut config = common::chain_with(
            &xyz(k),
            &format!(
                "[casscf]\n{}response_tolerance = {TOLERANCE:e}\n{from}{tables}",
                case.casscf
            ),
        );
        let response = format!("symmetry_gate = false\nwrite = {write}\n{from}");
        config.set_table("nevpt2_response", &response).unwrap();
        if k > 0 {
            config.options_mut::<CasscfStep>().active.clear();
            config.input = Some(dir.join(format!("x{}", k - 1)));
            config.options_mut::<CasscfStep>().earlier_input = (2..=points)
                .map(|back| dir.join(format!("x{}", k - back)))
                .collect();
        }
        config
    };
    let go = |label: &str, config: Config| {
        let started = std::time::Instant::now();
        let ran =
            run(config, Backing::Real).unwrap_or_else(|e| panic!("{} {label}: {e}", case.name));
        println!(
            "{} {label}: ran in {:.1} s",
            case.name,
            started.elapsed().as_secs_f64()
        );
        ran
    };
    let last = case.points[1];
    for k in 0..last {
        let mut config = point(k, 1, true);
        config.output = Some(dir.join(format!("x{k}")));
        go(&format!("x{k}"), config).write().unwrap();
    }
    let at_last = |points: usize| {
        let label = format!("x{last} over {points}");
        let ran = go(&label, point(last, points, false));
        let response = ran.plan.output(Nevpt2ResponseStep);
        let tolerance = TOLERANCE;
        let (_, _, _, _, [residuals, tolerances]) =
            response.coupling_report().expect("the coupling");
        let mut each: Vec<(f64, f64)> = (0..2)
            .map(|k| (response.residual(k).0, tolerance))
            .collect();
        each.push((residuals[0], tolerances[0]));
        Step {
            gradient: (ran.plan.output(Gradient::<Casscf>(PhantomData)).total()).to_vec(),
            coupling: ran.plan.output(Nac::<Nevpt2>(PhantomData)).total().to_vec(),
            products: response.products(),
            residuals: each,
        }
    };
    // Named as the first pair of points is: carried alone, extrapolated.
    let [carried, extrapolated] = case.points.map(at_last);
    println!(
        "{}: carried {carried:?}; extrapolated {extrapolated:?}",
        case.name
    );
    for (label, run) in [("carried", &carried), ("extrapolated", &extrapolated)] {
        for (column, &(residual, t)) in run.residuals.iter().enumerate() {
            assert!(
                residual <= t,
                "{label}: column {column}'s residual {residual:e} over {t:e}"
            );
        }
    }
    // The coupling's overall sign is each run's root gauge: aligned first.
    let dot: f64 = (extrapolated.coupling.iter().zip(&carried.coupling))
        .map(|(a, b)| a * b)
        .sum();
    let aligned: Vec<f64> = (carried.coupling.iter())
        .map(|x| x * dot.signum())
        .collect();
    let largest = max_abs(&aligned);
    let (gradient, coupling) = (
        worst(&extrapolated.gradient, &carried.gradient),
        worst(&extrapolated.coupling, &aligned) / largest,
    );
    println!(
        "{}: the gradients max |d| {gradient:.1e} (bar {BAR:.0e}), the coupling {coupling:.1e} \
         of its largest {largest:.3e} (bar {BAR:.0e}); products {} carried, {} extrapolated",
        case.name, carried.products, extrapolated.products
    );
    assert!(gradient <= BAR, "the gradients: |d| = {gradient:e}");
    assert!(coupling <= BAR, "the coupling: |d| / max = {coupling:e}");
    assert!(
        extrapolated.products <= carried.products,
        "{} products extrapolated, {} carried",
        extrapolated.products,
        carried.products
    );
}

/// Skew water's SA(3)-CAS(4,4) at unequal weights (every pair rotating,
/// so each column carries a Θ), its first H moved: [`extrapolates`]. A
/// slow case, the nightly's (`docs/testing.md`, "Slow cases"), the
/// carried start's water its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_extrapolated_start_is_the_carried_steps_in_no_more_products_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    extrapolates(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        points: [1, 2],
    });
}

/// The same water and step from four points against two: [`extrapolates`].
/// A slow case (`docs/testing.md`, "Slow cases"), the carried start's
/// water its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_four_point_start_is_the_two_point_steps_in_no_more_products_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    extrapolates(&Case {
        name: "water_four",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        points: [2, 4],
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, its first C
/// moved, `step.toml`'s own: [`extrapolates`]. A heavy case
/// (`docs/testing.md`, "Heavy cases"): the start does not depend on the
/// active space's size, so the water holds its bars each night, and the
/// production shape alone shows `extrapolated.products <=
/// carried.products` where the counts are not small. The carried start's
/// water is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_extrapolated_start_is_the_carried_steps_in_no_more_products_decapentaene() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
        return;
    }
    extrapolates(&Case {
        name: "decapentaene",
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nactive = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n\
                 nroots = 2\n",
        points: [1, 2],
    });
}
