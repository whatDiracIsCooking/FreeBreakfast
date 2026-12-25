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
//! true`) gives the step again. Decapentaene's is x₁'s carried step from
//! x₀'s files; water's, the gate's representative, one cold point with no
//! core run. A NEVPT2 Hessian's plan claims no row:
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

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, LAMBDA_ROWS, Nac, Nevpt2, run};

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

/// What a run says: the gradients, the coupling, H_eff's gap and the
/// budget table.
struct Said {
    gradient: Vec<f64>,
    coupling: Vec<f64>,
    gap: f64,
    table: String,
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
    let (mixed, reload) = (dir.join("mixed"), dir.join("reload"));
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
    // The whole run's files loaded beside the prep's CASSCF, Λ resident
    // whole.
    gather(&reload, &[(&prep_dir, false), (&whole_dir, true)]);
    let mut loading = point(x, "");
    loading.options_mut::<CasscfStep>().active.clear();
    loading.options_mut::<CasscfStep>().load = true;
    loading.options_mut::<CasscfStep>().write = Some(false);
    loading.input = Some(reload.clone());
    let rewritten = dir.join("rewritten");
    loading.output = Some(rewritten.clone());
    loading
        .set_table(
            "nevpt2_response",
            &format!("{gate}load = true\nwrite = true\n"),
        )
        .unwrap();
    let loaded = said(case, "loaded", usize::MAX, loading);
    runs.push(("loaded", &loaded));
    LAMBDA_ROWS.store(usize::MAX, Ordering::Relaxed);
    let mut failed = Vec::new();
    for (label, run) in &runs {
        let dot: f64 = (run.coupling.iter().zip(&host.coupling))
            .map(|(a, b)| a * b)
            .sum();
        let aligned: Vec<f64> = (run.coupling.iter()).map(|x| x * dot.signum()).collect();
        let (gradient, coupling) = (
            worst(&run.gradient, &host.gradient, true),
            worst(&aligned, &host.coupling, true),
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
    for file in LAMBDA {
        let read = |d: &Path| fb_io::npy::read_npy(&d.join(file)).unwrap();
        let (a, b) = (read(&whole_dir), read(&host_dir));
        assert_eq!(a.shape, b.shape, "{file}'s shape");
        let d = worst(&a.data, &b.data, false);
        println!("{} {file}: max |d| {d:.1e} of its largest", case.name);
        if d > APART {
            failed.push(format!("{file}: |d| = {d:e}"));
        }
        let bytes = |d: &Path| std::fs::read(d.join(file)).unwrap();
        if bytes(&whole_dir) != bytes(&rewritten) {
            failed.push(format!(
                "{file}: the load's rewrite is not the whole run's bytes"
            ));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    // A claim's granted units and its units; a claim of none has no line.
    let granted = |table: &str, rank: &str| {
        let Some(line) =
            (table.lines()).find(|l| l.contains(&format!("{rank}, nevpt2_response takes")))
        else {
            return (0, 0);
        };
        println!("{} {line}", case.name);
        let units: Vec<usize> = (line.split_whitespace())
            .filter_map(|w| w.parse().ok())
            .collect();
        (units[0], units[1])
    };
    let (taken, of) = granted(&whole.table, "LambdaCore");
    assert!(taken == of && of > 0, "LambdaCore takes {taken} of {of}");
    let (taken, of) = granted(&whole.table, "LambdaRest");
    assert!(taken == of && of > 0, "LambdaRest takes {taken} of {of}");
    if let Some(core) = &core {
        assert_eq!(
            granted(&core.table, "LambdaRest").1,
            0,
            "the core run claims no other row"
        );
    }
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

/// A run of `config` at `rows` of Λ claimed: what it says.
fn said(case: &Case<'_>, label: &str, rows: usize, config: Config) -> Said {
    LAMBDA_ROWS.store(rows, Ordering::Relaxed);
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
    println!("{} {label}: products {}", case.name, response.products());
    Said {
        gradient: (ran.plan.output(Gradient::<Casscf>(PhantomData)).total()).to_vec(),
        coupling: nac.total().to_vec(),
        gap,
        table: ran.table.clone(),
    }
}

/// C1 water's SA(3)-CAS(4,4) at unequal weights at one cold point, both
/// O-H bonds stretched: [`resident`]. No symmetry, so h_PQ's right-hand
/// side is not cancelled by it to its terms' rounding.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_resident_gives_the_host_steps_water() {
    resident(&Case {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n",
        core: 3,
        carried: false,
    });
}

/// Decapentaene's SA(2)-CAS(10,10) over its π orbitals, x₁'s carried step,
/// its first C moved: [`resident`]. A slow case, the nightly's
/// (`docs/testing.md`, "Slow cases"), the water's its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_resident_gives_the_host_steps_decapentaene() {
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
        core: 31,
        carried: true,
    });
}
