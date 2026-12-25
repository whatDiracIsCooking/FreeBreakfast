//! `DfGradient<Casscf>`'s Γ stores and partner resident on gpu0 beside
//! `nevpt2_response` on a card (tier 4, `docs/memory.md`, "Batched
//! only"): a dynamics step's QD-NEVPT2 gradients and coupling in
//! `experimental/step_redundancy/step.toml`'s shape (PC, `[gradient]
//! roots = [0, 1]` beside `[nac] states = [0, 1]`), the derivative pass's
//! stores and partner whole on gpu0, then cut to their leading rows
//! (`STORE_ROWS`, a run past the occupied rows), against the same step
//! with them on the host alone (`STORE_ROWS = 0`), today's host pass, in
//! one process. Λ and B in the MO basis stay as their claims grant them
//! in all three. Each loads its CASSCF from a first run's (`prep`) beside
//! x₀'s files, so all are at the same orbitals, whose phases two CASSCFs
//! of one process may pick apart, and start their carried solves from the
//! same input. Decapentaene's is x₁'s carried step from x₀'s files;
//! water's, the gate's representative, one cold point.
//!
//! **The bars, by analysis, one run.** The pass's arithmetic on the
//! device rows is the host's but for the order of the fit's and the
//! kernels' sums (`fb_mcscf`'s `gradient_adjoints_device.rs` holds the
//! pass alone within 1e-12). Two runs of the step in one process still
//! differ at rounding, about 2e-15 on the gradients, where atomics' sums
//! land in another order (`docs/testing.md`, "Acceptance criteria: one
//! run, a bar from analysis"), and with them the h_PQ and Z-vector
//! solves' right-hand sides. Each solve stops at the first iterate whose
//! residual is under `[casscf] response_tolerance` t = 1e-6, and a
//! rounding-size change of its input moves which iterate that is, so the
//! runs' solutions are no closer than their stops: each within 2t/ρ of
//! the exact one, from either run (`qd_nevpt2_carried_start_device.rs`,
//! "The bars"). The rest is linear in them, so the bars are
//! `qd_nevpt2_lambda_resident_device.rs`':
//! - **The gradients within 1e-8 hartree/bohr**: the stop's error through
//!   ‖∂g‖.
//! - **The coupling within 1e-8 / |E_Q − E_P|**, its overall sign aligned:
//!   the same numerator error over the gap the total divides it by.
//! - **The budget table** of the whole run grants `GammaStores` every
//!   orbital row, the cut run's the rows it asks for, and the host run's
//!   none.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, Nac, Nevpt2, STORE_ROWS, run};

/// The gradients' bar and the coupling's numerator's (the module's).
const APART: f64 = 1e-8;

/// A case: its geometry, the xyz line (0-based) of the atom moved, its
/// `[casscf]` lines, whether it is x₁'s carried step (else one cold
/// point), and the rows the cut run claims, past the occupied ones and
/// short of the last.
struct Case<'a> {
    name: &'a str,
    xyz: PathBuf,
    line: usize,
    casscf: &'a str,
    carried: bool,
    cut: usize,
}

/// What a run says: the gradients, the coupling, H_eff's gap and the
/// budget table.
struct Said {
    gradient: Vec<f64>,
    coupling: Vec<f64>,
    gap: f64,
    table: String,
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `case`'s runs and their bars (the module's).
// FULL CHAIN: each run from its SCF; a carried x₁'s CASSCF and response
// start from x₀'s files.
fn resident(case: &Case<'_>) {
    let dir = common::fresh_output(&format!("qd_nevpt2_gamma_stores_resident_{}", case.name));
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
    let gate = "symmetry_gate = false\n";
    let point = |k: usize, extra: &str| {
        common::chain_with(
            &xyz(k),
            &format!(
                "[casscf]\n{}response_tolerance = 1e-6\n{extra}{tables}",
                case.casscf
            ),
        )
    };
    let x = usize::from(case.carried);
    if case.carried {
        let mut first = point(0, "");
        first.output = Some(dir.join("x0"));
        first
            .set_table("nevpt2_response", &format!("{gate}write = true\n"))
            .unwrap();
        let ran = run(first, Backing::Real).unwrap_or_else(|e| panic!("{} x0: {e}", case.name));
        ran.write().unwrap();
    }
    // The step at x with `rows` of the stores claimed: `prep`'s CASSCF its own
    // (carried from x₀ where the case is), written, and each compared
    // run's loaded from it beside x₀'s files.
    let (prep_dir, mixed) = (dir.join("prep"), dir.join("mixed"));
    let step = |label: &str, rows: usize, first: bool| {
        let start = "start = \"input\"\n";
        let mut config = point(x, if case.carried && first { start } else { "" });
        let mut response = String::from(gate);
        if case.carried || !first {
            config.options_mut::<CasscfStep>().active.clear();
            config.input = Some(if first { dir.join("x0") } else { mixed.clone() });
        }
        if case.carried {
            response.push_str(start);
        }
        config.options_mut::<CasscfStep>().load = !first;
        if first {
            config.output = Some(prep_dir.clone());
            config.options_mut::<CasscfStep>().write = Some(true);
        }
        config.set_table("nevpt2_response", &response).unwrap();
        said(case, label, rows, config)
    };
    let _ = step("prep", usize::MAX, true);
    gather(&mixed, &[(&dir.join("x0"), true), (&prep_dir, false)]);
    let host = step("host", 0, false);
    let whole = step("whole", usize::MAX, false);
    let cut = step("cut", case.cut, false);
    STORE_ROWS.store(usize::MAX, Ordering::Relaxed);
    let mut failed = Vec::new();
    for (label, run) in [("whole", &whole), ("cut", &cut)] {
        let dot: f64 = (run.coupling.iter().zip(&host.coupling))
            .map(|(a, b)| a * b)
            .sum();
        let aligned: Vec<f64> = (run.coupling.iter()).map(|x| x * dot.signum()).collect();
        let (gradient, coupling) = (
            worst(&run.gradient, &host.gradient),
            worst(&aligned, &host.coupling),
        );
        let bar = APART / host.gap;
        println!(
            "{} {label}: the gradients max |d| {gradient:.1e} (bar {APART:.0e}), the coupling \
             {coupling:.1e} (bar {bar:.1e}, gap {:.3e})",
            case.name, host.gap,
        );
        if gradient > APART || coupling > bar {
            failed.push(format!(
                "{label}: the gradients {gradient:e}, the coupling {coupling:e}"
            ));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    // The claim's granted units and its units; a claim of none has no line.
    let granted = |run: &Said| {
        let Some(line) = (run.table.lines()).find(|l| l.contains("GammaStores, df_gradient takes"))
        else {
            return (0, 0);
        };
        println!("{} {line}", case.name);
        let units: Vec<usize> = (line.split_whitespace())
            .filter_map(|w| w.parse().ok())
            .collect();
        (units[0], units[1])
    };
    let (taken, of) = granted(&whole);
    assert!(
        taken == of && of > case.cut,
        "the whole run's GammaStores takes {taken} of {of}"
    );
    assert_eq!(
        granted(&cut),
        (case.cut, case.cut),
        "the cut run's GammaStores"
    );
    assert_eq!(granted(&host), (0, 0), "the host run claims no row");
}

/// `into` made of each of `dirs`' files, in order, each `(dir, every)`'s
/// every file, else its files but `nevpt2_*`.
fn gather(into: &Path, dirs: &[(&Path, bool)]) {
    std::fs::create_dir_all(into).unwrap();
    for (from, every) in dirs.iter().filter(|(d, _)| d.is_dir()) {
        for entry in std::fs::read_dir(from).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if *every || !name.starts_with("nevpt2_") {
                std::fs::copy(&path, into.join(&name)).unwrap();
            }
        }
    }
}

/// A run of `config` with `rows` of the stores claimed: what it says.
fn said(case: &Case<'_>, label: &str, rows: usize, config: Config) -> Said {
    STORE_ROWS.store(rows, Ordering::Relaxed);
    let (started, writes) = (std::time::Instant::now(), config.output.is_some());
    let ran = run(config, Backing::Real).unwrap_or_else(|e| panic!("{} {label}: {e}", case.name));
    if writes {
        ran.write().unwrap();
    }
    println!(
        "{} {label}: ran in {:.1} s",
        case.name,
        started.elapsed().as_secs_f64()
    );
    let nac = ran.plan.output(Nac::<Nevpt2>(PhantomData));
    let response = ran.plan.output(fb_steps::Nevpt2ResponseStep);
    let gap = (response.coupling_report().map(|r| r.0.abs())).unwrap_or(1.0);
    Said {
        gradient: (ran.plan.output(Gradient::<Casscf>(PhantomData)).total()).to_vec(),
        coupling: nac.total().to_vec(),
        gap,
        table: ran.table.clone(),
    }
}

/// C1 water's SA(3)-CAS(4,4) at unequal weights at one cold point, both
/// O-H bonds stretched, cut at 12 of its 24 rows (7 occupied):
/// [`resident`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_stores_resident_give_the_host_steps_water() {
    resident(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        carried: false,
        cut: 12,
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, x₁'s carried step,
/// its first C moved, cut at 100 of its 200 rows (41 occupied):
/// [`resident`]. A slow case, the nightly's
/// (`docs/testing.md`, "Slow cases"), the water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_stores_resident_give_the_host_steps_decapentaene() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    resident(&Case {
        name: "decapentaene",
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nactive = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n\
                 nroots = 2\n",
        carried: true,
        cut: 100,
    });
}
