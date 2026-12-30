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
//! same input. The carried water's and decapentaene's are x₁'s carried
//! step from x₀'s files; water's, one cold point. The gate's
//! representative takes its runs from
//! `common::qd_water::resident`, which `qd_nevpt2_b_mo_resident_device.rs`'
//! and `qd_nevpt2_lambda_resident_device.rs`' share: its prep a CASSCF
//! alone, its host run every claim's at none, its cut run B's corners alone
//! beside the cut stores.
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

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use common::qd_water::{Said, apart, gather, granted};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, STORE_ROWS, run};

use crate::common;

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
    holds(case.name, &host, &whole, &cut, case.cut);
}

/// The module's bars on `name`'s `host`, `whole` and `cut` runs, the last
/// cut at `rows`.
fn holds(name: &str, host: &Said, whole: &Said, cut: &Said, rows: usize) {
    let mut failed = Vec::new();
    for (label, run) in [("whole", whole), ("cut", cut)] {
        let (gradient, coupling) = apart(run, host);
        let bar = APART / host.gap;
        println!(
            "{name} {label}: the gradients max |d| {gradient:.1e} (bar {APART:.0e}), the coupling \
             {coupling:.1e} (bar {bar:.1e}, gap {:.3e})",
            host.gap,
        );
        if gradient > APART || coupling > bar {
            failed.push(format!(
                "{label}: the gradients {gradient:e}, the coupling {coupling:e}"
            ));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    let granted = |run: &Said| granted(&run.table, "GammaStores", "df_gradient");
    let (taken, of) = granted(whole);
    println!(
        "{name}: GammaStores takes {taken} of {of} whole, {:?} cut",
        granted(cut)
    );
    assert!(
        taken == of && of > rows,
        "the whole run's GammaStores takes {taken} of {of}"
    );
    assert_eq!(granted(cut), (rows, rows), "the cut run's GammaStores");
    assert_eq!(granted(host), (0, 0), "the host run claims no row");
}

/// A run of `config` with `rows` of the stores claimed: what it says.
fn said(case: &Case<'_>, label: &str, rows: usize, config: Config) -> Said {
    STORE_ROWS.store(rows, Ordering::Relaxed);
    common::qd_water::said(&format!("{} {label}", case.name), config)
}

/// [`common::qd_water::resident`]'s C1 water at its cold point, its prep a
/// CASSCF alone, the host run every claim's at none, the cut run B's
/// corners alone beside it: [`holds`]. The gate's representative of the
/// family, its runs shared with `qd_nevpt2_b_mo_resident_device.rs`' and
/// `qd_nevpt2_lambda_resident_device.rs`'.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_stores_resident_give_the_host_steps_shared_water() {
    let runs = common::qd_water::resident();
    holds(
        "shared water",
        &runs.host,
        &runs.whole,
        &runs.cut,
        common::qd_water::STORE_CUT,
    );
}

/// C1 water's SA(3)-CAS(4,4) at unequal weights at one cold point, both
/// O-H bonds stretched, cut at 12 of its 24 rows (7 occupied):
/// [`resident`]. A slow case, the nightly's (`docs/testing.md`, "Slow
/// cases"), the shared water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_stores_resident_give_the_host_steps_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    resident(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        carried: false,
        cut: 12,
    });
}

/// The water's C1 point and SA(3)-CAS(4,4), x₁'s carried step from x₀'s
/// files, its first H moved, cut at 12 of its 24 rows (7 occupied):
/// [`resident`]. A slow case, the nightly's (`docs/testing.md`, "Slow
/// cases"), the shared water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_stores_resident_give_the_host_steps_carried_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    resident(&Case {
        name: "carried_water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        carried: true,
        cut: 12,
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, x₁'s carried step,
/// its first C moved, cut at 100 of its 200 rows (41 occupied):
/// [`resident`]. A heavy case (`docs/testing.md`, "Heavy cases"): the
/// carried water holds its bars each night, but its 576 columns are one
/// chunk of the fit. Only here are the stores' columns on gpu0, 40,000
/// whole and 20,000 cut, past the 16,384 `EriManager::fit` takes at a
/// time there.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_stores_resident_give_the_host_steps_decapentaene() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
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
