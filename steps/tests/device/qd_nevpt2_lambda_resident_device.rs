//! `nevpt2_response`'s Λ resident on gpu0 on a card (tier 4,
//! `docs/memory.md`, "Batched only"; `docs/nevpt2_gradient.md`, "What it
//! holds"): a dynamics step's QD-NEVPT2 gradients and coupling in
//! `experimental/step_redundancy/step.toml`'s shape (PC, `[gradient]
//! roots = [0, 1]` beside `[nac] states = [0, 1]`, three seeds), its Λ's
//! rows on gpu0 whole, then the `LambdaCore` claim's alone
//! (`LAMBDA_ROWS` at the core), against the same step with Λ all on the
//! host (`LAMBDA_ROWS = 0`), in one process. Each loads its CASSCF from
//! a first run's (`prep`), so all are at the same orbitals, whose phases
//! two CASSCFs of one process may pick apart. The whole run writes its
//! `nevpt2_response` files, and a load of them (`[nevpt2_response] load =
//! true`) gives the step again. The carried water's and decapentaene's
//! are x₁'s carried step from x₀'s files, the core's run beside it;
//! water's, one cold point with no core run. The gate's
//! representative takes its runs but the load from
//! `common::qd_water::resident`, which
//! `qd_nevpt2_gamma_stores_resident_device.rs`' and
//! `qd_nevpt2_b_mo_resident_device.rs`' share: its prep a CASSCF alone,
//! its host run every claim's at none. A NEVPT2 Hessian's plan claims no row:
//! `steps/tests/data/dry/nevpt2_hessian.budget.txt` holds no claim of the
//! step's.
//!
//! **The bars, by analysis, one run.** Every run loads one CASSCF, so all
//! solve the same systems. Where Λ's rows lie moves the order of its sums:
//! a resident run adds the walks' bars onto Λ on gpu0 and the orbital
//! source reads it through its two-part slab (`docs/nevpt2_gradient.md`,
//! "What it holds"), the all-host run does both on the host, so Λ, and
//! with it the h_PQ and Z-vector solves' right-hand sides, differ at
//! rounding, about √N·ε (`docs/testing.md`, "Acceptance criteria: one run,
//! a bar from analysis"). Each solve stops at the first iterate whose
//! residual is under `[casscf] response_tolerance` t = 1e-6 (h_PQ's at
//! 2.3e-8 on water), and a rounding-size change of its input moves which
//! iterate that is, so the two runs' solutions are no closer than their
//! stops: each within 2t/ρ of the exact one, from either run
//! (`qd_nevpt2_carried_start_device.rs`, "The bars"). The rest is linear
//! in them:
//! - **The gradients within 1e-8 hartree/bohr**: the stop's error through
//!   ‖∂g‖, the rigid bar of `qd_nevpt2_gradient_and_nac_device.rs`.
//! - **The coupling within 1e-8 / |E_Q − E_P|**, its overall sign aligned
//!   (each run's CASSCF picks its roots' gauge): the same numerator error
//!   over the gap the total divides it by. These two are the bars of
//!   `qd_nevpt2_write_lambda_device.rs`, the same comparison of two
//!   runs of the step.
//! - **Λ's two files** of the whole run against the all-host run's within
//!   1e-8 of their largest element: Λ holds the solves' two-electron terms
//!   beside the amplitudes', so it carries the same stops.
//! - **A load rewrites Λ's files byte for byte**: the loading run reads the
//!   whole run's files into its seeds' device and host rows and writes them
//!   again, which no sum touches.
//! - **The budget table** of the whole run holds both claims, each granted
//!   all its units, and the core run's `LambdaRest` none.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use common::qd_water::{Said, apart, gather, granted};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, LAMBDA_ROWS, run};

use crate::common;

/// Λ's two files.
const LAMBDA: [&str; 2] = ["nevpt2_adjoint_lambda.npy", "nevpt2_hpq_adjoint_lambda.npy"];

/// The gradients' bar, the coupling's numerator's and Λ's files' (the
/// module's).
const APART: f64 = 1e-8;

/// A case: its geometry, the xyz line (0-based) of the atom moved, its
/// `[casscf]` lines, its core orbitals, and whether it is x₁'s carried
/// step (else one cold point).
struct Case<'a> {
    name: &'a str,
    xyz: PathBuf,
    line: usize,
    casscf: &'a str,
    core: usize,
    carried: bool,
}

/// The largest |a − b| over the largest |b|, or over 1 with `absolute`.
fn worst(a: &[f64], b: &[f64], absolute: bool) -> f64 {
    let d = (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    let scale = max_abs(b);
    if absolute { d } else { d / scale }
}

/// `case`'s runs and their bars (the module's).
// FULL CHAIN: each run from its SCF; a carried x₁'s CASSCF and response
// start from x₀'s files.
fn resident(case: &Case<'_>) {
    let dir = common::fresh_output(&format!("qd_nevpt2_lambda_resident_{}", case.name));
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
    // The step at x, `rows` of Λ claimed, written to `out`: `prep`'s
    // CASSCF its own (carried from x₀ where the case is), each compared
    // run's loaded from it, so every one is at the same orbitals, whose
    // phases two CASSCFs of one process may pick apart.
    let mixed = dir.join("mixed");
    let step = |label: &str, rows: usize, out: Option<&Path>, first: bool| {
        let start = "start = \"input\"\n";
        let carried = case.carried && first;
        let mut config = point(x, if carried { start } else { "" });
        let mut response = String::from(gate);
        if case.carried || !first {
            config.options_mut::<CasscfStep>().active.clear();
            config.input = Some(if first { dir.join("x0") } else { mixed.clone() });
        }
        if case.carried {
            response.push_str(start);
        }
        config.options_mut::<CasscfStep>().load = !first;
        if let Some(out) = out {
            config.output = Some(out.to_path_buf());
            config.options_mut::<CasscfStep>().write = Some(first);
            response.push_str(if first { "" } else { "write = true\n" });
        }
        config.set_table("nevpt2_response", &response).unwrap();
        said(case, label, rows, config)
    };
    let (prep_dir, whole_dir, host_dir) = (dir.join("prep"), dir.join("whole"), dir.join("host"));
    let _ = step("prep", usize::MAX, Some(&prep_dir), true);
    // x₀'s files (the carried start's), then the prep's CASSCF's.
    gather(&mixed, &[(&dir.join("x0"), true), (&prep_dir, false)]);
    let whole = step("whole", usize::MAX, Some(&whole_dir), false);
    let host = step("host", 0, Some(&host_dir), false);
    let mut runs = Vec::from([("whole", &whole)]);
    let core = case.carried.then(|| step("core", case.core, None, false));
    runs.extend(core.as_ref().map(|c| ("core", c)));
    let loaded = load(case.name, &dir, &prep_dir, &whole_dir, point(x, ""));
    runs.push(("loaded", &loaded));
    LAMBDA_ROWS.store(usize::MAX, Ordering::Relaxed);
    holds(
        case.name,
        &host,
        &runs,
        [&whole_dir, &host_dir],
        &dir.join("rewritten"),
    );
    if let Some(core) = &core {
        assert_eq!(
            granted(&core.table, "LambdaRest", "nevpt2_response").1,
            0,
            "the core run claims no other row"
        );
    }
}

/// `name`'s step from `prep`'s CASSCF beside the whole run's files in
/// `whole` (gathered into `dir`'s `reload`), `loading` its config at the
/// point, Λ resident whole, rewriting its files into `dir`'s `rewritten`:
/// what it says.
fn load(name: &str, dir: &Path, prep: &Path, whole: &Path, mut loading: Config) -> Said {
    let reload = dir.join("reload");
    gather(&reload, &[(prep, false), (whole, true)]);
    loading.options_mut::<CasscfStep>().active.clear();
    loading.options_mut::<CasscfStep>().load = true;
    loading.options_mut::<CasscfStep>().write = Some(false);
    loading.input = Some(reload);
    loading.output = Some(dir.join("rewritten"));
    loading
        .set_table(
            "nevpt2_response",
            "symmetry_gate = false\nload = true\nwrite = true\n",
        )
        .unwrap();
    LAMBDA_ROWS.store(usize::MAX, Ordering::Relaxed);
    common::qd_water::said(&format!("{name} loaded"), loading)
}

/// The module's bars on `name`'s `runs` against `host`, the whole and
/// host runs' files in `[whole, host]` and the load's rewrite of them in
/// `rewritten`, the whole run first among `runs`.
fn holds(
    name: &str,
    host: &Said,
    runs: &[(&str, &Said)],
    [whole_dir, host_dir]: [&Path; 2],
    rewritten: &Path,
) {
    let mut failed = Vec::new();
    for (label, run) in runs {
        let (gradient, coupling) = apart(run, host);
        let bar = APART / host.gap;
        println!(
            "{name} {label}: the gradients max |d| {gradient:.1e} (bar {APART:.0e}), the coupling \
             {coupling:.1e} (bar {bar:.1e}, gap {:.3e}); products {}",
            host.gap, run.products,
        );
        if gradient > APART || coupling > bar {
            failed.push(format!(
                "{label}: the gradients {gradient:e}, the coupling {coupling:e}"
            ));
        }
    }
    for file in LAMBDA {
        let read = |d: &Path| fb_io::npy::read_npy(&d.join(file)).unwrap();
        let (a, b) = (read(whole_dir), read(host_dir));
        assert_eq!(a.shape, b.shape, "{file}'s shape");
        let d = worst(&a.data, &b.data, false);
        println!("{name} {file}: max |d| {d:.1e} of its largest");
        if d > APART {
            failed.push(format!("{file}: |d| = {d:e}"));
        }
        let bytes = |d: &Path| std::fs::read(d.join(file)).unwrap();
        if bytes(whole_dir) != bytes(rewritten) {
            failed.push(format!(
                "{file}: the load's rewrite is not the whole run's bytes"
            ));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    let whole = runs[0].1;
    for rank in ["LambdaCore", "LambdaRest"] {
        let (taken, of) = granted(&whole.table, rank, "nevpt2_response");
        println!("{name}: {rank} takes {taken} of {of}");
        assert!(taken == of && of > 0, "{rank} takes {taken} of {of}");
    }
}

/// A run of `config` at `rows` of Λ claimed: what it says.
fn said(case: &Case<'_>, label: &str, rows: usize, config: Config) -> Said {
    LAMBDA_ROWS.store(rows, Ordering::Relaxed);
    common::qd_water::said(&format!("{} {label}", case.name), config)
}

/// [`common::qd_water::resident`]'s C1 water at its cold point, its prep a
/// CASSCF alone, the host run every claim's at none, with no core run,
/// and a load of the whole run's files: [`holds`]. The gate's
/// representative of the family, its runs shared with
/// `qd_nevpt2_gamma_stores_resident_device.rs`' and
/// `qd_nevpt2_b_mo_resident_device.rs`'.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_resident_gives_the_host_steps_shared_water() {
    let runs = common::qd_water::resident();
    let dir = common::fresh_output("qd_nevpt2_lambda_resident_shared_water");
    let loaded = load(
        "shared water",
        &dir,
        &runs.prep,
        &runs.whole_dir,
        common::qd_water::resident_step(&runs.prep, ""),
    );
    holds(
        "shared water",
        &runs.host,
        &[("whole", &runs.whole), ("loaded", &loaded)],
        [&runs.whole_dir, &runs.host_dir],
        &dir.join("rewritten"),
    );
}

/// C1 water's SA(3)-CAS(4,4) at unequal weights at one cold point, both
/// O-H bonds stretched: [`resident`]. No symmetry, so h_PQ's right-hand
/// side is not cancelled by it to its terms' rounding. A slow case, the
/// nightly's (`docs/testing.md`, "Slow cases"), the shared water's its
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_resident_gives_the_host_steps_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    resident(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        core: 3,
        carried: false,
    });
}

/// The water's C1 point and SA(3)-CAS(4,4), x₁'s carried step from x₀'s
/// files, its first H moved, and the run of its 3 core rows alone:
/// [`resident`]. A slow case, the nightly's (`docs/testing.md`, "Slow
/// cases"), the shared water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_resident_gives_the_host_steps_carried_water() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    resident(&Case {
        name: "carried_water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        core: 3,
        carried: true,
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, x₁'s carried step,
/// its first C moved: [`resident`]. A heavy case (`docs/testing.md`,
/// "Heavy cases"): the carried water holds its bars each night, but in one
/// run of rows. Only here is a seed's Λ past the tile cap
/// (`fb_mrpt::nevpt2::adjoint::TILE_BYTES`, 256 MiB, 171 of its 200 rows
/// of 976 aux functions), so the step forms Λ, and the all-host run's
/// orbital source reads it, in more than one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_resident_gives_the_host_steps_decapentaene() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
        return;
    }
    resident(&Case {
        name: "decapentaene",
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nactive = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n\
                 nroots = 2\n",
        core: 31,
        carried: true,
    });
}
