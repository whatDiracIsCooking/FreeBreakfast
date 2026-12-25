//! `[rasscf]` on a card (tier 4): `examples/rasscf_sa.toml`'s two-root
//! average, ammonia with two N–H bonds stretched in 6-31G over `ras = [1,
//! 2, 1]` at one hole and one electron, against the DF RASSCF reference
//! (`docs/rasscf.md`, "The bars"), the step's files' round trip
//! (`docs/step_files.md`, "The round-trip tests") and a run started from
//! them (`[rasscf] start = "input"`, "The CASSCF's start"), in one run of
//! the chain, one load and one start; and the same from the reference's
//! minimum written as a start ([`minimum_start`]), its files loaded and
//! a run started from them. The state-specific case's energy is
//! `fb-mcscf`'s (`solve_ras_device.rs`); `tests/device/examples.rs`'
//! `rasscf_examples` runs both examples through the binary against the
//! same reference.
//!
//! Every run is NaN-filled and under the allocation record
//! (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStart, Config, RasscfStep, run};

use common::max_abs_difference;

/// Each root against the reference's minimum, hartree, at `conv_tol_grad`
/// 1e-9: first order in ‖g‖ (`docs/rasscf.md`, "The bars"); and a
/// restart's against its first run's, the same bar.
const ROOT_BAR: f64 = 1e-8;

/// The example's config, its xyz read from `examples/`.
fn text() -> String {
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/ammonia_stretched.xyz");
    format!(
        "[molecule]\nxyz = {:?}\n[basis]\nname = \"6-31g\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\nenergy_tolerance = 1e-12\n\
         commutator_tolerance = 1e-10\n\
         [rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n\
         nroots = 2\nweights = [0.5, 0.5]\nconv_tol_grad = 1e-9\n",
        xyz.display().to_string()
    )
}

/// `rasscf_df.json`'s `nh3_str2_631g_ras121_sa2`, the example's average.
fn reference() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/rasscf_df.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    (reference["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "nh3_str2_631g_ras121_sa2")
        .expect("the example's ammonia is in the reference")
        .clone()
}

/// The reference's minimum's roots' energies.
fn minimum_roots(case: &serde_json::Value) -> Vec<f64> {
    (case["minimum"]["roots"].as_array().unwrap().iter())
        .map(|r| r["energy"].as_f64().unwrap())
        .collect()
}

/// The reference's minimum, its orbitals (`n_ao × n_mo`, row-major there)
/// and its roots' CI in the space's block order, written as a `[rasscf]
/// start = "input"` directory `name` in the target's scratch: orbitals
/// made elsewhere, so held to the size check alone (`docs/step_files.md`,
/// "The CASSCF's start").
pub(crate) fn minimum_start(name: &str) -> PathBuf {
    let minimum = &reference()["minimum"];
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let shape: Vec<usize> = (minimum["c"]["shape"].as_array().unwrap().iter())
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let (rows, columns) = (shape[0], shape[1]);
    let c = numbers(&minimum["c"]["values"]);
    // Fortran order, as the step's own file.
    let orbitals: Vec<f64> = (0..rows * columns)
        .map(|k| c[(k % rows) * columns + k / rows])
        .collect();
    let roots = minimum["roots"].as_array().unwrap();
    let ci: Vec<f64> = roots
        .iter()
        .flat_map(|r| numbers(&r["ci"]["values"]))
        .collect();
    let dir = common::fresh_output(name);
    std::fs::create_dir_all(&dir).unwrap();
    fb_io::npy::write_npy(
        &dir.join("rasscf_orbitals.npy"),
        &[rows, columns],
        &orbitals,
    )
    .unwrap();
    fb_io::npy::write_npy(
        &dir.join("rasscf_ci.npy"),
        &[ci.len() / roots.len(), roots.len()],
        &ci,
    )
    .unwrap();
    dir
}

/// The example's two-root RASSCF writes its five files and gives
/// `rasscf_df.json`'s `nh3_str2_631g_ras121_sa2` minimum at [`ROOT_BAR`] a
/// root, ‖g‖ under `conv_tol_grad`; the load reads the files back into the
/// same `Output`, bitwise; and a run started from them (`start =
/// "input"`) converges with every root within [`ROOT_BAR`] of the first
/// run's.
///
/// Slow (`docs/testing.md`, "Slow cases"): 24 macro iterations from the
/// RHF, 2.7 s on the GH200;
/// `the_rasscf_from_the_references_minimum_holds_its_roots_and_restarts_from_its_files`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rasscf_reaches_the_references_roots_and_restarts_from_its_files() {
    // FULL CHAIN: the step's one chain run, its files' round trip and the
    // start from them.
    if fb_core::testing::fast_tests() {
        return;
    }
    let name = "rasscf";
    let files = [
        "rasscf.json",
        "rasscf_orbitals.npy",
        "rasscf_orbital_energies.npy",
        "rasscf_ci.npy",
        "rasscf_rdm1.npy",
    ];
    let (ran, loaded) = common::round_trip::<RasscfStep>(&text(), Backing::Real, name, &files);
    let (ran, loaded) = (ran.plan.output(RasscfStep), loaded.plan.output(RasscfStep));
    let want = minimum_roots(&reference());
    let miss = max_abs_difference(ran.energies(), &want);
    println!(
        "rasscf: {:?} against {want:?}, max |dE| = {miss:.1e}, |g| = {:.1e}, {} macro \
         iterations; <S^2> {:?}",
        ran.energies(),
        ran.gradient_norm(),
        ran.macro_iterations(),
        ran.spin_squares()
    );
    assert!(miss <= ROOT_BAR, "max |dE| = {miss:e} over {ROOT_BAR:e}");
    assert!(ran.gradient_norm() < 1e-9, "|g| over conv_tol_grad");
    assert_eq!(ran.ras().map(|s| s.ras()), Some([1, 2, 1]));
    assert_eq!(ran.energies(), loaded.energies());
    assert_eq!(ran.spin_squares(), loaded.spin_squares());
    assert_eq!(ran.weights(), loaded.weights());
    assert_eq!(
        (ran.energy(), ran.gradient_norm()),
        (loaded.energy(), loaded.gradient_norm())
    );
    assert_eq!(ran.orbital_energies(), loaded.orbital_energies());

    // The start from the first run's files, the frontier over them its
    // own space.
    let mut config = Config::parse(&text(), &common::geometry("")).unwrap();
    config.output = None;
    config.input = Some(Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_ran")));
    config.options_mut::<RasscfStep>().start = CasscfStart::Input;
    let restarted = run(config, Backing::Real).expect("the start from the files");
    let restarted = restarted.plan.output(RasscfStep);
    let miss = max_abs_difference(restarted.energies(), ran.energies());
    println!(
        "from its own files: max |dE| = {miss:.1e} in {} macro iterations (from the RHF: {})",
        restarted.macro_iterations(),
        ran.macro_iterations()
    );
    assert!(miss <= ROOT_BAR, "max |dE| = {miss:e} over {ROOT_BAR:e}");
}

/// From the reference's minimum ([`minimum_start`]) the two-root RASSCF
/// holds its roots at [`ROOT_BAR`], ‖g‖ under `conv_tol_grad`, and writes
/// its five files; a load reads them back into the same `Output`,
/// bitwise; and a run started from them, its `rasscf.json` held to the
/// spec, is within [`ROOT_BAR`] a root of the first.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rasscf_from_the_references_minimum_holds_its_roots_and_restarts_from_its_files() {
    // FULL CHAIN: a warm start from the reference's own orbitals and CI,
    // then the load of its files and the start from them.
    let config = |input: &Path, keys: &str| {
        let mut config =
            Config::parse(&format!("{}{keys}", text()), &common::geometry("")).unwrap();
        config.output = None;
        config.input = Some(input.to_path_buf());
        config
    };
    let start = "start = \"input\"\n";
    let dir = common::fresh_output("rasscf_minimum_ran");
    let mut first = config(&minimum_start("rasscf_minimum"), start);
    first.output = Some(dir.clone());
    let ran = run(first, Backing::Real).expect("the start from the minimum");
    ran.write().unwrap();
    let ran = ran.plan.output(RasscfStep);
    let want = minimum_roots(&reference());
    let miss = max_abs_difference(ran.energies(), &want);
    println!(
        "rasscf from the minimum: {:?} against {want:?}, max |dE| = {miss:.1e}, |g| = {:.1e}, \
         {} macro iterations",
        ran.energies(),
        ran.gradient_norm(),
        ran.macro_iterations()
    );
    assert!(miss <= ROOT_BAR, "max |dE| = {miss:e} over {ROOT_BAR:e}");
    assert!(ran.gradient_norm() < 1e-9, "|g| over conv_tol_grad");
    assert_eq!(ran.ras().map(|s| s.ras()), Some([1, 2, 1]));

    let loaded = run(config(&dir, "load = true\n"), Backing::Real).expect("the load");
    let loaded = loaded.plan.output(RasscfStep);
    assert_eq!(ran.energies(), loaded.energies());
    assert_eq!(ran.spin_squares(), loaded.spin_squares());
    assert_eq!(ran.weights(), loaded.weights());
    assert_eq!(
        (ran.energy(), ran.gradient_norm()),
        (loaded.energy(), loaded.gradient_norm())
    );
    assert_eq!(ran.orbital_energies(), loaded.orbital_energies());

    let restarted = run(config(&dir, start), Backing::Real).expect("the start from the files");
    let restarted = restarted.plan.output(RasscfStep);
    let miss = max_abs_difference(restarted.energies(), ran.energies());
    println!(
        "from its own files: max |dE| = {miss:.1e} in {} macro iterations",
        restarted.macro_iterations()
    );
    assert!(miss <= ROOT_BAR, "max |dE| = {miss:e} over {ROOT_BAR:e}");
}
