//! `[casscf]` with no device (tier 3, `docs/casscf.md`, "Config"): the
//! plan and the config's and the plan's refusals, each an `Error` value
//! from setup or a dry budget.
//!
//! - Water's CAS(4,4) plans the chain to the SCF and `casscf`, the run's
//!   method, and budgets dry.
//! - A `nelecas` and multiplicity that do not fit `ncas`, `InvalidConfig`
//!   naming `[casscf] nelecas`, at setup, before anything is allocated.
//! - `weights` that are no average, `InvalidConfig` naming `[casscf]
//!   weights`, `dynamic_weights_beta` not above 0, and the loop's bars out
//!   of range; `dynamic_weights_beta` beside `weights`, naming both.
//! - `start = "input"` with no `input`, beside `load`, and with its files
//!   missing, each `InvalidConfig` naming the key.
//! - `earlier_input` without `start = "input"`, and with orbitals of
//!   another basis or CI of other roots than `input`'s, each
//!   `InvalidConfig` naming the key and both files; of four directories,
//!   or with a file missing or of another active space in `input` or at
//!   any of three.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - A property table under `[casscf]` it does not implement, its
//!   multipoles, `InvalidConfig` naming the property and the method.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Run, run};

use crate::common;

/// Water in cc-pVDZ, `molecule` appended to `[molecule]`, `eri` the
/// `[eri]` table's keys and `tables` after them.
fn text(molecule: &str, eri: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n{eri}\
         {tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(molecule: &str, eri: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(molecule, eri, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused.
fn refused(what: &str, result: Result<Run>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

const FITTED: &str = "aux_basis = \"cc-pvdz-jkfit\"\n";

/// The example's CAS(4,4) plans `casscf` after the SCF and budgets dry.
#[test]
fn waters_casscf_plans_and_budgets() {
    let tables = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\nweights = [0.7, 0.3]\n";
    let run = dry("", FITTED, tables).unwrap();
    for step in ["scf", "eri", "casscf"] {
        assert!(run.table.contains(step), "{step}: {}", run.table);
    }
    // A dry budget allocates nothing: the roots are charged, not made.
    assert_eq!(run.plan.output(CasscfStep).energies(), [] as [f64; 0]);
}

/// A `nelecas` and multiplicity that do not fit `ncas` are refused at
/// setup, naming the key: an odd count at a singlet, two unpaired
/// electrons over one, and N_alpha past `ncas`.
#[test]
fn a_nelecas_that_does_not_fit_is_refused_naming_the_key() {
    let cases = [
        ("", "ncas = 4\nnelecas = 3\n"),
        ("multiplicity = 3\n", "ncas = 4\nnelecas = 0\n"),
        ("multiplicity = 5\n", "ncas = 3\nnelecas = 4\n"),
    ];
    for (molecule, keys) in cases {
        let error = refused(keys, dry(molecule, FITTED, &format!("[casscf]\n{keys}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains("[casscf] nelecas"), "{error}");
        assert!(
            error.message.contains("config:"),
            "at the table's line: {error}"
        );
    }
}

/// Weights that are no average of `nroots`, and the loop's bars out of
/// range, are refused at setup naming the key.
#[test]
fn the_weights_and_the_bars_are_refused_naming_the_key() {
    let space = "[casscf]\nncas = 4\nnelecas = 4\n";
    let cases = [
        ("nroots = 2\nweights = [0.5]\n", "[casscf] weights"),
        ("nroots = 2\nweights = [1.2, -0.2]\n", "[casscf] weights"),
        ("nroots = 2\nweights = [0.6, 0.3]\n", "[casscf] weights"),
        ("conv_tol = 0.0\n", "[casscf] conv_tol"),
        ("conv_tol_grad = -1e-6\n", "[casscf] conv_tol"),
        ("max_cycle = 0\n", "max_cycle"),
        ("response_tolerance = 0.0\n", "[casscf] response_tolerance"),
        ("nroots = 0\n", "[casscf] nroots"),
        (
            "dynamic_weights_beta = 0.0\n",
            "[casscf] dynamic_weights_beta",
        ),
        (
            "dynamic_weights_beta = -3.0\n",
            "[casscf] dynamic_weights_beta",
        ),
    ];
    for (keys, want) in cases {
        let error = refused(keys, dry("", FITTED, &format!("{space}{keys}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains(want), "{error}");
    }
}

/// `dynamic_weights_beta` beside `weights` is refused at setup, a config
/// error naming both keys; alone it plans and budgets dry.
#[test]
fn dynamic_weights_beside_weights_are_refused_naming_both_keys() {
    let space = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\ndynamic_weights_beta = 3.0\n";
    let both = format!("{space}weights = [0.7, 0.3]\n");
    let error = refused("both", dry("", FITTED, &both));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("weights") && error.message.contains("dynamic_weights_beta"),
        "{error}"
    );
    dry("", FITTED, space).unwrap();
}

/// `start = "input"` is refused with no `input`, beside `load`, and with
/// its files missing, each naming the key.
#[test]
fn a_start_from_input_is_refused_without_its_files() {
    let start = "[casscf]\nncas = 4\nnelecas = 4\nstart = \"input\"\n";
    let error = refused("no input", dry("", FITTED, start));
    assert!(error.message.contains("no input is set"), "{error}");
    let error = refused(
        "beside load",
        dry("", FITTED, &format!("{start}load = true\n")),
    );
    assert!(error.message.contains("beside load"), "{error}");
    let empty = common::fresh_output("casscf_start_empty");
    std::fs::create_dir(&empty).unwrap();
    let mut config = Config::parse(&text("", FITTED, start), &common::geometry("")).unwrap();
    (config.output, config.input) = (None, Some(empty));
    let error = refused("no files", run(config, Backing::Dry));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[casscf] start = \"input\"")
            && error.message.contains("casscf_orbitals.npy")
            && error.message.contains("missing"),
        "{error}"
    );
}

/// `earlier_input` is refused without `start = "input"`, and beside
/// `input`'s files with orbitals of another basis or CI of other roots,
/// naming the key and both files; a relative path is the config
/// directory's.
#[test]
fn an_earlier_input_of_another_frame_is_refused() {
    let space = "[casscf]\nncas = 4\nnelecas = 4\n";
    let error = refused(
        "without start",
        dry("", FITTED, &format!("{space}earlier_input = \"k0\"\n")),
    );
    assert!(
        error.message.contains("[casscf] earlier_input")
            && error.message.contains("without start = \"input\""),
        "{error}"
    );
    // Water in cc-pVDZ, 24 AOs; CAS(4,4)'s singlet, 36 determinants.
    let root = common::fresh_output("casscf_earlier");
    let write = |dir: &str, file: &str, shape: &[usize]| {
        let dir = root.join(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let zeros: Vec<f64> = std::iter::repeat_n(0.0, shape.iter().product()).collect();
        fb_io::npy::write_npy(&dir.join(file), shape, &zeros).unwrap();
    };
    write("k1", "casscf_orbitals.npy", &[24, 24]);
    write("k1", "casscf_ci.npy", &[36, 1]);
    write("k0", "casscf_orbitals.npy", &[23, 23]);
    let relative = format!("{space}start = \"input\"\nearlier_input = \"k0\"\n");
    let mut config = Config::parse(&text("", FITTED, &relative), &common::geometry("")).unwrap();
    assert_eq!(
        config.options_mut::<CasscfStep>().earlier_input,
        [common::geometry("").join("k0")],
        "a relative path is the config directory's"
    );
    let start = format!(
        "{space}start = \"input\"\nearlier_input = \"{}\"\n",
        root.join("k0").display()
    );
    let refused_beside = |file: &str| {
        let mut config = Config::parse(&text("", FITTED, &start), &common::geometry("")).unwrap();
        (config.output, config.input) = (None, Some(root.join("k1")));
        let error = refused(file, run(config, Backing::Dry));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        let (k0, k1) = (root.join("k0").join(file), root.join("k1").join(file));
        assert!(
            error.message.contains("[casscf] earlier_input")
                && error.message.contains(&*k0.to_string_lossy())
                && error.message.contains(&*k1.to_string_lossy()),
            "{error}"
        );
    };
    refused_beside("casscf_orbitals.npy");
    write("k0", "casscf_orbitals.npy", &[24, 24]);
    write("k0", "casscf_ci.npy", &[36, 2]);
    refused_beside("casscf_ci.npy");
}

/// Four points: a start whose `input` or whose any one of three earlier
/// runs is of another active space, by its CI's shape or, where that is
/// the config's, its record, or misses its CI, is refused naming the key
/// and the file; and a fourth earlier run by its count.
#[test]
fn four_points_are_each_refused_in_another_active_space() {
    let root = common::fresh_output("casscf_four_points");
    let zeros = |len: usize| -> Vec<f64> { std::iter::repeat_n(0.0, len).collect() };
    let vectors = |k: usize, dim: usize| {
        let at = root.join(format!("k{k}/casscf_ci.npy"));
        fb_io::npy::write_npy(&at, &[dim, 1], &zeros(dim)).unwrap();
    };
    for k in 0..4 {
        std::fs::create_dir_all(root.join(format!("k{k}"))).unwrap();
        let at = root.join(format!("k{k}/casscf_orbitals.npy"));
        fb_io::npy::write_npy(&at, &[24, 24], &zeros(24 * 24)).unwrap();
        vectors(k, 36);
    }
    // k3 is `input`, k2, k1 and k0 the runs before it.
    let ran = |earlier: &[&str]| {
        let dirs: Vec<_> = earlier.iter().map(|k| root.join(k)).collect();
        let start = format!(
            "[casscf]\nncas = 4\nnelecas = 4\nstart = \"input\"\nearlier_input = {dirs:?}\n"
        );
        let mut config = Config::parse(&text("", FITTED, &start), &common::geometry("")).unwrap();
        assert_eq!(config.options_mut::<CasscfStep>().earlier_input, dirs);
        (config.output, config.input) = (None, Some(root.join("k3")));
        run(config, Backing::Dry)
    };
    let three = ["k2", "k1", "k0"];
    ran(&three).unwrap();
    ran(&[]).unwrap();
    let error = refused("four", ran(&["k2", "k1", "k0", "k0"]));
    assert!(
        error
            .message
            .contains("[casscf] earlier_input: 4 directories"),
        "{error}"
    );
    for k in 0..4 {
        let names = |what: &str, file: &str| {
            let error = refused(what, ran(&three));
            let key = if k == 3 {
                "start = \"input\""
            } else {
                "earlier_input"
            };
            let path = root.join(format!("k{k}")).join(file);
            assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
            assert!(
                error.message.contains(&format!("[casscf] {key}"))
                    && error.message.contains(&*path.to_string_lossy()),
                "{what} at k{k}: {error}"
            );
        };
        // CAS(4, 3)'s nine determinants, then no CI.
        vectors(k, 9);
        names("another space's CI", "casscf_ci.npy");
        std::fs::remove_file(root.join(format!("k{k}/casscf_ci.npy"))).unwrap();
        names("no CI", "casscf_ci.npy");
        vectors(k, 36);
        // The step holds `input`'s own record where it starts
        // (`a_start_refuses_another_spaces_record`).
        if k < 3 {
            let record = root.join(format!("k{k}/casscf.json"));
            let other = r#"{"ncas": 4, "nelecas": 4, "n_core": 2, "energy": 0.0,
                "energies": [0.0], "spin_squares": [0.0], "weights": [1.0],
                "gradient_norm": 0.0, "macro_iterations": 2, "hessian_products": 0,
                "jk_passes": 0}"#;
            std::fs::write(&record, other).unwrap();
            names("another core's record", "casscf.json");
            std::fs::remove_file(record).unwrap();
        }
    }
}

/// `[eri] mode = "conventional"` is refused `Unsupported`, naming the key:
/// the CASSCF is density-fitted alone.
#[test]
fn the_conventional_eri_is_refused_naming_the_key() {
    let error = refused(
        "conventional",
        dry(
            "",
            "mode = \"conventional\"\n",
            "[casscf]\nncas = 4\nnelecas = 4\n",
        ),
    );
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[eri] mode = \"conventional\""),
        "{error}"
    );
}

/// A property table under `[casscf]` that it does not implement, its
/// multipoles, is refused naming the property and the method.
#[test]
fn a_property_of_the_casscf_is_refused() {
    let error = refused(
        "[multipoles]",
        dry(
            "",
            FITTED,
            "[casscf]\nncas = 4\nnelecas = 4\n[multipoles]\n",
        ),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[multipoles]") && error.message.contains("casscf"),
        "{error}"
    );
}
