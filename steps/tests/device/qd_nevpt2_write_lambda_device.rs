//! `[nevpt2_response] write_lambda = false` on a card (tier 4,
//! `docs/step_files.md`, "The idea", "Files"): a dynamics step's QD-NEVPT2
//! gradients and coupling in `experimental/step_redundancy/step.toml`'s
//! shape (PC, `[gradient] roots = [0, 1]` beside `[nac] states = [0, 1]`,
//! the gate off at `response_tolerance = 1e-6`), x₀'s chain from its SCF
//! writing its `nevpt2_response` files but Λ's two, then x₁'s carried
//! step (`[casscf]` and `[nevpt2_response] start = "input"`) from that
//! directory and from it with Λ's two files added, in one process. The
//! points are x₀ and x₁, one atom moved +0.02 bohr along x. The gate's
//! representative takes x₀ and x₁ from the lean set from
//! `common::qd_water::carried`, in its shape (SC, `[gradient] root = 1`,
//! the gate and `response_tolerance` at their defaults), and runs x₁ from
//! the full set; the waters' full cases, the Cs one's SA(2) and the C1
//! one's SA(3) at unequal weights, are the nightly's.
//!
//! **The bars, by analysis, one run.**
//! - **The write's files**: every `nevpt2_response` file of the config
//!   but `nevpt2_adjoint_lambda.npy` and `nevpt2_hpq_adjoint_lambda.npy`.
//! - **x₁ from the full set reads no Λ**: its added Λ files are of a
//!   full write's shapes and all NaN, so a read of any byte of them would
//!   show in every number downstream; every gradient and coupling
//!   component of both runs is finite.
//! - **x₁ from either directory gives the same gradients and coupling**,
//!   within 1e-8 hartree/bohr and 1e-8 / |E_1 − E_0|, the coupling's
//!   overall sign aligned (each run's CASSCF picks its roots' gauge), the
//!   carried start's bars (`qd_nevpt2_carried_start_device.rs`, "The
//!   bars"): the two runs read the same bytes and solve the same systems
//!   from the same starts, so they differ by the reduction order alone,
//!   and through it at most by the Z-vectors' stops. Not bitwise: two runs
//!   of one process on one card differ in the last bits (`docs/testing.md`,
//!   "Acceptance criteria: one run, a bar from analysis").

#![expect(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use std::path::{Path, PathBuf};

use common::qd_water::{Said, apart, said};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::DeviceSlice;
use fb_steps::{CasscfStep, Nevpt2ResponseStep, run};

use crate::common;

/// Λ's two files, which the write leaves out.
const LAMBDA: [&str; 2] = ["nevpt2_adjoint_lambda.npy", "nevpt2_hpq_adjoint_lambda.npy"];

/// The config's other `nevpt2_response` files, every one the write keeps.
const KEPT: [&str; 14] = [
    "nevpt2_response.json",
    "nevpt2_z_orbital.npy",
    "nevpt2_z_ci.npy",
    "nevpt2_inactive.npy",
    "nevpt2_adjoint_h.npy",
    "nevpt2_adjoint_x.npy",
    "nevpt2_hpq_z_orbital.npy",
    "nevpt2_hpq_z_ci.npy",
    "nevpt2_hpq_inactive.npy",
    "nevpt2_hpq_adjoint_h.npy",
    "nevpt2_hpq_adjoint_x.npy",
    "nevpt2_nac_z_orbital.npy",
    "nevpt2_nac_z_ci.npy",
    "nevpt2_nac_motion.npy",
];

/// A case: its geometry, the xyz line (0-based) of the atom moved and
/// its `[casscf]` lines.
struct Case<'a> {
    name: &'a str,
    xyz: PathBuf,
    line: usize,
    casscf: &'a str,
}

/// The gradient's bar, and the coupling's numerator's (the module's).
const APART: f64 = 1e-8;

/// `case`'s step: x₀ written without Λ, then x₁ carried from that
/// directory and from it with NaN Λ files beside; the bars (the module's).
// FULL CHAIN: x₀ runs from its SCF; x₁'s CASSCF starts from x₀'s files.
fn carries_without_lambda(case: &Case<'_>) {
    let dir = common::fresh_output(&format!("qd_nevpt2_write_lambda_{}", case.name));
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
    let point = |k: usize, extra: &str| {
        common::chain_with(
            &xyz(k),
            &format!(
                "[casscf]\n{}response_tolerance = 1e-6\n{extra}{tables}",
                case.casscf
            ),
        )
    };
    let lean = dir.join("lean");
    let mut first = point(0, "");
    first.output = Some(lean.clone());
    first
        .set_table(
            "nevpt2_response",
            "symmetry_gate = false\nwrite = true\nwrite_lambda = false\n",
        )
        .unwrap();
    let ran = run(first, Backing::Real).unwrap_or_else(|e| panic!("{} x0: {e}", case.name));
    // Λ's doubles, its device rows' and its host rows'.
    let state = {
        let response = ran.plan.output(Nevpt2ResponseStep);
        let (device, host) = response.adjoint(0).lambda;
        host.len() + device.iter().flatten().map(DeviceSlice::len).sum::<usize>()
    };
    drop(ran);
    let full = full_set(&dir, &lean, state);
    let carried = "start = \"input\"\n";
    let at_x1 = |input: &Path| {
        let mut config = point(1, carried);
        config.options_mut::<CasscfStep>().active.clear();
        config.input = Some(input.to_path_buf());
        config
            .set_table(
                "nevpt2_response",
                &format!("symmetry_gate = false\n{carried}"),
            )
            .unwrap();
        said(
            &format!("{} x1 from {}", case.name, input.display()),
            config,
        )
    };
    let (from_lean, from_full) = (at_x1(&lean), at_x1(&full));
    same(case.name, &from_lean, &from_full);
}

/// The full write's set beside `lean` in `dir`: `lean`'s files, which
/// [`LAMBDA`]'s are not among and [`KEPT`]'s all are, and Λ's two of a
/// full write's shapes, `state` doubles, all NaN.
fn full_set(dir: &Path, lean: &Path, state: usize) -> PathBuf {
    for file in LAMBDA {
        assert!(!lean.join(file).exists(), "{file} is not written");
    }
    for file in KEPT {
        assert!(lean.join(file).is_file(), "{file} is written");
    }
    let full = dir.join("full");
    std::fs::create_dir_all(&full).unwrap();
    for entry in std::fs::read_dir(lean).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, full.join(path.file_name().unwrap())).unwrap();
    }
    let shape = |file: &str| fb_io::npy::read_npy_shape(&lean.join(file)).unwrap();
    for (file, beside) in LAMBDA
        .into_iter()
        .zip(["nevpt2_adjoint_h.npy", "nevpt2_hpq_adjoint_h.npy"])
    {
        let square = shape(beside);
        let n = square[0] * square[1];
        let mut dims = Vec::from([state / n]);
        dims.extend(square);
        let len = dims.iter().product();
        fb_io::npy::write_npy(&full.join(file), &dims, &vec![f64::NAN; len]).unwrap();
    }
    full
}

/// The module's bars on `name`'s x₁ from the lean set and from the full one.
fn same(name: &str, from_lean: &Said, from_full: &Said) {
    for (label, run) in [("lean", from_lean), ("full", from_full)] {
        let finite = run
            .gradient
            .iter()
            .chain(&run.coupling)
            .all(|x| x.is_finite());
        assert!(
            finite,
            "x1 from {label}: {:?} {:?}",
            run.gradient, run.coupling
        );
    }
    let gap = from_full.gap;
    let (gradient, coupling) = apart(from_lean, from_full);
    println!(
        "{name}: the gradients max |d| {gradient:.1e} (bar {APART:.0e}), the coupling {coupling:.1e} \
         (bar {:.1e}, gap {gap:.3e})",
        APART / gap
    );
    assert!(gradient <= APART, "the gradients: |d| = {gradient:e}");
    assert!(coupling <= APART / gap, "the coupling: |d| = {coupling:e}");
}

/// [`common::qd_water::carried`]'s Cs water, x₀ its lean write and x₁
/// from it its carried step, then x₁ from the full set beside it:
/// [`same`]. The gate's representative of the family, its x₀ and x₁
/// shared with `qd_nevpt2_carried_start_device.rs`'.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_step_without_lambda_carries_as_a_full_write_shared_water() {
    let runs = common::qd_water::carried();
    let full = full_set(&runs.dir, &runs.lean, runs.lambda);
    let from_full = said(
        "shared water x1 from full",
        common::qd_water::carried_step(&runs.dir, &full, true),
    );
    same("shared water", &runs.carried, &from_full);
}

/// Skew water's SA(2)-CAS(4,4), its first H moved:
/// [`carries_without_lambda`]. A slow case, the nightly's
/// (`docs/testing.md`, "Slow cases"), the shared water's its
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_step_without_lambda_carries_as_a_full_write_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    carries_without_lambda(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 2\n",
    });
}

/// C1 water's SA(3)-CAS(4,4) at unequal weights, both O-H bonds
/// stretched, its first H moved: [`carries_without_lambda`]. No symmetry
/// cancels a term of its coupling. A slow case, the nightly's
/// (`docs/testing.md`, "Slow cases"), the shared water's its
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_step_without_lambda_carries_as_a_full_write_skew_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    carries_without_lambda(&Case {
        name: "skew_water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
    });
}
