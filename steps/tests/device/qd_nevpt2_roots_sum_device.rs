//! Several QD states' gradients and the coupling from one plan on a card
//! (tier 4, `docs/nevpt2_gradient.md`, "Steps"): `[gradient] roots`
//! beside `[nac] states = [0, 1]` over `[nevpt2] quasi_degenerate`, the
//! states part once, `gradient`'s total a state's after another's, and its
//! files (`docs/step_files.md`, "Files").
//!
//! - **Decapentaene** (`tests/data/decapentaene.xyz`, SA(2)-CAS(10,10) in
//!   cc-pVDZ / cc-pVDZ-JKFIT, PC), one plan at `roots = [0, 1]` against
//!   the two joint runs of `root = 0` and `root = 1`, each beside the same
//!   `[nac]`, the SCF and the CASSCF loaded from one converged run, each
//!   run the binary's, read back from its files. A slow
//!   case, the nightly's (`docs/testing.md`, "Slow cases"):
//!   [`a_roots_plans_gradient_json_loads_back_byte_for_byte`] is its fast
//!   representative.
//! - **The load**, on `fb-mcscf`'s carried `h8_ring_sto3g_sa3` (SC) at
//!   `roots = [0, 2]`: a second run loading the first's `gradient` writes
//!   `gradient.json` and `gradient.npy` again byte for byte, and a record of
//!   other states is refused naming the key and the file.
//!
//! **The bars, by analysis, one run** (`qd_nevpt2_gradient_and_nac_device.rs`,
//! "The bars", the same): the plan and the joint runs solve each state's
//! Z-vector apart, each to `[casscf] response_tolerance` t, over one loaded
//! CASSCF, so a gradient differs by ‖∂g‖ t / ρ and the derivative pass's
//! rounding, not bit for bit:
//! - **Each state's energy and gradient within [`APART`], 1e-8
//!   hartree(/bohr)**.
//! - **The coupling within 1e-8 / |E_1 − E_0|**, the numerator's error over
//!   the gap it divides by.
//! - **Every solve's true residual under t**, each state's and the
//!   coupling's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;
use std::process::Command;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Run, run};

/// The gradient's and the energy's bar, and the coupling's numerator's
/// (the module's "The bars").
const APART: f64 = 1e-8;
/// Decapentaene's SA(2)-CASSCF over its π CAS(10,10), as
/// `experimental/step_redundancy/converged.toml` runs it.
// FULL CHAIN: one converged SA(2)-CASSCF of the case's own, which its three plans load.
const DECAPENTAENE: &str = "[basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\n\
                            ncas = 10\nnelecas = 10\nactive = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n\
                            nroots = 2\n";
/// The coupling beside every decapentaene plan.
const NAC: &str = "[nevpt2]\ncontraction = \"pc\"\nquasi_degenerate = true\n[nac]\n\
                   states = [0, 1]\n";

/// `config` run, `label` naming it in its lines.
fn ran(label: &str, config: Config) -> Run {
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    ran
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `text` written to `<dir>.toml` in `base` and run through the binary,
/// which writes into `<dir>`: exit 0. The binary's allocation record is
/// report-only, as a calculation's is.
fn binary(base: &Path, dir: &str, text: &str) {
    let config = base.join(format!("{dir}.toml"));
    std::fs::write(&config, format!("output = \"{dir}\"\n{text}")).unwrap();
    let started = std::time::Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_free-breakfast"))
        .arg(&config)
        .current_dir(base)
        .output()
        .expect("free-breakfast starts");
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "{dir} exits 0");
    println!("{dir}: ran in {:.1} s", started.elapsed().as_secs_f64());
}

/// `<file>` of `dir`'s record.
fn json(dir: &Path, file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
}

/// What run `dir` gives of each state and of the coupling, read from its
/// files: the states' energies and `gradient.npy` (as `read_npy` holds
/// it, column-major, the state fastest), the coupling's `nac.npy` and
/// E_1 − E_0, each solve's residual held to `tolerance`.
fn products(dir: &Path, tolerance: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let list = |v: &serde_json::Value| match v.as_array() {
        Some(a) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
        None => Vec::from([v.as_f64().unwrap()]),
    };
    let (gradient, response, nac) = (
        json(dir, "gradient.json"),
        json(dir, "nevpt2_response.json"),
        json(dir, "nac.json"),
    );
    let residuals = list(&response["residual"]);
    let coupling = list(&nac["residuals"]);
    println!(
        "{}: the states' Z-vectors {residuals:?}, the coupling's {coupling:?}",
        dir.display()
    );
    for r in residuals.iter().chain(&coupling) {
        assert!(
            *r <= tolerance,
            "{}: a solve's residual {r:e}",
            dir.display()
        );
    }
    let npy = |file: &str| fb_io::npy::read_npy(&dir.join(file)).unwrap().data;
    (
        list(&gradient["energy"]),
        npy("gradient.npy"),
        npy("nac.npy"),
        nac["ediff"].as_f64().unwrap(),
    )
}

/// `roots = [0, 1]` beside the coupling on decapentaene: each state's
/// energy and gradient and the coupling the joint runs' of `root = 0` and
/// `root = 1` within the module's bars, every solve under t, and the
/// plan's `gradient.npy` two states by atoms by axes. Each run is the
/// binary's.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: one converged SA(2)-CASSCF of the case's own, which its three plans load.
fn decapentaenes_two_states_and_coupling_are_the_joint_runs() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let base = common::fresh_output("qd_nevpt2_roots_sum_decapentaene");
    std::fs::create_dir_all(&base).unwrap();
    let xyz = common::geometry("decapentaene.xyz");
    let molecule = format!("[molecule]\nxyz = \"{}\"\n{DECAPENTAENE}", xyz.display());
    binary(&base, "converged", &molecule);
    let loaded = |keys: &str| {
        let casscf = molecule.replace("[casscf]\n", "[scf]\nload = true\n[casscf]\nload = true\n");
        format!(
            "input = \"converged\"\n{casscf}{NAC}[gradient]\n{keys}[nevpt2_response]\nwrite = true\n"
        )
    };
    let tolerance = Config::parse(&loaded("roots = [0, 1]\n"), &base)
        .unwrap()
        .options::<CasscfStep>()
        .response_tolerance;
    binary(&base, "roots", &loaded("roots = [0, 1]\n"));
    let (energies, totals, coupling, ediff) = products(&base.join("roots"), tolerance);
    let g = fb_io::npy::read_npy(&base.join("roots/gradient.npy")).unwrap();
    assert_eq!(g.shape, [2, 22, 3], "the states by atoms by axes");
    let len = totals.len() / 2;
    let bar = APART / ediff.abs();
    for root in [0, 1] {
        let dir = format!("root_{root}");
        binary(&base, &dir, &loaded(&format!("root = {root}\n")));
        let (energy, total, coupled, _) = products(&base.join(&dir), tolerance);
        let (de, dg, dc) = (
            (energies[root] - energy[0]).abs(),
            worst(
                &(0..len).map(|j| totals[root + 2 * j]).collect::<Vec<_>>(),
                &total,
            ),
            worst(&coupling, &coupled),
        );
        println!(
            "state {root}: E {:.12} against {:.12}, |dE| {de:.1e}, the gradient's max |d| \
             {dg:.1e} (bar {APART:.0e}); the coupling's {dc:.1e} (bar {bar:.1e}, gap {ediff:.3e})",
            energies[root], energy[0]
        );
        assert!(de <= APART, "state {root}'s energy: |d| = {de:e}");
        assert!(dg <= APART, "state {root}'s gradient: |d| = {dg:e}");
        assert!(dc <= bar, "the coupling beside root = {root}: |d| = {dc:e}");
    }
}

/// The carried ring's case, the SCF and the CASSCF loaded from its run
/// directory, `keys` in `[gradient]`, writing into `output`.
fn ring(keys: &str, output: &Path) -> Config {
    const RING: &str = "h8_ring_sto3g_sa3";
    let path = common::data(&format!("nevpt2_gradient/{RING}.toml"));
    let text = std::fs::read_to_string(path).unwrap();
    let tables = format!(
        "{}contraction = \"sc\"\n[gradient]\n{keys}",
        common::from_casscf(&text)
    );
    let mut config = common::loaded(RING, &tables);
    config.output = Some(output.to_path_buf());
    config
}

/// `roots = [0, 2]` on the ring written, then `gradient` loaded from it:
/// `gradient.json` and `gradient.npy` written again byte for byte, the
/// record's `roots` the list; its record refused at `roots = [0, 1]` and at
/// `root = 0`, naming the key and the file.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_roots_plans_gradient_json_loads_back_byte_for_byte() {
    let (written, again) = (
        common::fresh_output("qd_nevpt2_roots_sum_written"),
        common::fresh_output("qd_nevpt2_roots_sum_loaded"),
    );
    let first = ran("roots = [0, 2]", ring("roots = [0, 2]\n", &written));
    first.write().unwrap();
    drop(first);
    let text = std::fs::read_to_string(written.join("gradient.json")).unwrap();
    println!("gradient.json: {text}");
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(record["roots"], serde_json::json!([0, 2]), "{record}");
    assert_eq!(record["state"], serde_json::json!([0, 2]), "{record}");
    let g = fb_io::npy::read_npy(&written.join("gradient.npy")).unwrap();
    assert_eq!(g.shape[0], 2, "the states leading");

    let loading = |keys: &str| {
        let mut config = ring(&format!("{keys}load = true\n"), &again);
        config.input = Some(written.clone());
        config
    };
    let loaded = ran("gradient loaded", loading("roots = [0, 2]\n"));
    assert!(loaded.loaded("gradient"), "the run loads gradient");
    loaded.write().unwrap();
    drop(loaded);
    for file in ["gradient.json", "gradient.npy"] {
        let bytes = |dir: &Path| std::fs::read(dir.join(file)).unwrap();
        assert!(
            bytes(&written) == bytes(&again),
            "{file}: loaded and written again"
        );
    }
    for (keys, names) in [
        (
            "roots = [0, 1]\n",
            "'gradient.json' is of roots [0, 2], not the config's roots [0, 1]",
        ),
        ("root = 0\n", "gradient.npy"),
    ] {
        let mut config = loading(keys);
        config.output = None;
        let Err(error) = run(config, Backing::Dry) else {
            panic!("{keys:?}: the record of roots [0, 2] is refused");
        };
        println!("{keys:?}: {error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains(names), "{error}");
    }
}
