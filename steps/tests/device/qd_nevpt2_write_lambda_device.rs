//! `[nevpt2_response] write_lambda = false` on a card (tier 4,
//! `docs/step_files.md`, "The idea", "Files"): a dynamics step's QD-NEVPT2
//! gradients and coupling in `experimental/step_redundancy/step.toml`'s
//! shape (PC, `[gradient] roots = [0, 1]` beside `[nac] states = [0, 1]`,
//! the gate off at `response_tolerance = 1e-6`), x₀'s chain from its SCF
//! writing its `nevpt2_response` files but Λ's two, then x₁'s carried
//! step (`[casscf]` and `[nevpt2_response] start = "input"`) from that
//! directory and from it with Λ's two files added, in one process. The
//! points are x₀ and x₁, one atom moved +0.02 bohr along x.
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

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::DeviceSlice;
use fb_steps::{Casscf, CasscfStep, Gradient, Nac, Nevpt2, Nevpt2ResponseStep, run};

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

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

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
    let (lean, full) = (dir.join("lean"), dir.join("full"));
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
        host.len() + device.iter().flatten().map(|p| p.len()).sum::<usize>()
    };
    drop(ran);
    for file in LAMBDA {
        assert!(!lean.join(file).exists(), "{file} is not written");
    }
    for file in KEPT {
        assert!(lean.join(file).is_file(), "{file} is written");
    }
    // The full write's set: the lean one's files and Λ's two, all NaN.
    std::fs::create_dir_all(&full).unwrap();
    for entry in std::fs::read_dir(&lean).unwrap() {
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
        let started = std::time::Instant::now();
        let ran = run(config, Backing::Real)
            .unwrap_or_else(|e| panic!("{} x1 from {}: {e}", case.name, input.display()));
        println!(
            "{} x1 from {}: ran in {:.1} s",
            case.name,
            input.display(),
            started.elapsed().as_secs_f64()
        );
        let gradient = (ran.plan.output(Gradient::<Casscf>(PhantomData)).total()).to_vec();
        let nac = ran.plan.output(Nac::<Nevpt2>(PhantomData));
        let spectrum = nac.nevpt2().expect("NEVPT2's record").spectrum().0.to_vec();
        (gradient, nac.total().to_vec(), spectrum)
    };
    let (from_lean, from_full) = (at_x1(&lean), at_x1(&full));
    for (label, (gradient, coupling, _)) in [("lean", &from_lean), ("full", &from_full)] {
        let finite = gradient.iter().chain(coupling).all(|x| x.is_finite());
        assert!(finite, "x1 from {label}: {gradient:?} {coupling:?}");
    }
    let gap = (from_full.2[1] - from_full.2[0]).abs();
    // The coupling's overall sign is each run's root gauge: aligned first.
    let dot: f64 = (from_full.1.iter().zip(&from_lean.1))
        .map(|(a, b)| a * b)
        .sum();
    let aligned: Vec<f64> = (from_lean.1.iter()).map(|x| x * dot.signum()).collect();
    let (gradient, coupling) = (
        worst(&from_full.0, &from_lean.0),
        worst(&from_full.1, &aligned),
    );
    println!(
        "{}: the gradients max |d| {gradient:.1e} (bar {APART:.0e}), the coupling {coupling:.1e} \
         (bar {:.1e}, gap {gap:.3e})",
        case.name,
        APART / gap
    );
    assert!(gradient <= APART, "the gradients: |d| = {gradient:e}");
    assert!(coupling <= APART / gap, "the coupling: |d| = {coupling:e}");
}

/// Skew water's SA(2)-CAS(4,4), its first H moved:
/// [`carries_without_lambda`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_step_without_lambda_carries_as_a_full_write_water() {
    carries_without_lambda(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 2\n",
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, its first C
/// moved, `step.toml`'s own: [`carries_without_lambda`]. A slow case, the
/// nightly's (`docs/testing.md`, "Slow cases"), the water's its
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_step_without_lambda_carries_as_a_full_write_decapentaene() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    carries_without_lambda(&Case {
        name: "decapentaene",
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nactive = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n\
                 nroots = 2\n",
    });
}
