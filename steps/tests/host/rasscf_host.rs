//! `[rasscf]` with no device (tier 3, `docs/rasscf.md`, "Config"): the
//! plan, the config's and the plan's refusals, each an `Error` value from
//! setup or a dry budget, and what the step declares.
//!
//! - The example's ammonia `ras = [1, 2, 1]` plans the chain to the SCF
//!   and `rasscf`, the run's method, and budgets dry, its scratch on gpu0
//!   declared (its bytes the examples' dry goldens',
//!   `tests/data/dry/rasscf.budget.txt` and, at `dynamic_weights_beta`,
//!   `rasscf_dw.budget.txt`).
//! - Each of `fb_mcscf::ras`'s refusals, `InvalidConfig` naming its key at
//!   the table's line, as `[rasci]`'s; `ras` missing, and `ncas`, a key
//!   `[rasscf]` has not.
//! - `dynamic_weights_beta` beside `weights`, naming both keys, and at
//!   β ≤ 0, naming it (`docs/rasscf.md`, "Dynamic weights").
//! - `nroots` past the space's determinants and `weights` not an average,
//!   `InvalidConfig` naming the key.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - `[rasscf]` beside `[rasci]`, `[casci]`, `[casscf]`, `[gradient]`,
//!   `[nac]`, `[hessian]` or `[nevpt2]`, `InvalidConfig` naming both
//!   tables.
//! - `min_holes` without `hold_ras1`, naming both keys, and `hold_ras1`
//!   with no RAS1.
//! - `start = "input"` with no `input`, and beside a `rasscf.json` of
//!   another `ras` over files of this space's shapes, naming the key; over
//!   one of other limits or roots it takes the orbitals and asks for no CI.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own input files, outside any step's body"
)]

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, RasscfStep, Run, run};

use crate::common;

/// The examples' ammonia, two N–H bonds stretched, in 6-31G over
/// cc-pVDZ-JKFIT, `eri` the `[eri]` table's keys and `tables` after them.
fn text(eri: &str, tables: &str) -> String {
    let xyz =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/ammonia_stretched.xyz");
    format!(
        "[molecule]\nxyz = {:?}\n[basis]\nname = \"6-31g\"\n[eri]\n{eri}{tables}",
        xyz.display().to_string()
    )
}

/// `text`'s config, its `input` the directory given.
fn config(eri: &str, tables: &str, input: Option<&std::path::Path>) -> Result<Config> {
    let mut config = Config::parse(&text(eri, tables), &common::geometry(""))?;
    config.output = None;
    config.input = input.map(std::path::Path::to_path_buf);
    Ok(config)
}

/// `text`'s run on a dry budget.
fn dry(eri: &str, tables: &str) -> Result<Run> {
    run(config(eri, tables, None)?, Backing::Dry)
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

/// The examples' space: four electrons in RAS1, RAS2 and RAS3 of one, two
/// and one orbitals, at most one hole and one electron.
const RASSCF: &str = "[rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";

/// The space's determinants: two electrons a spin in four orbitals, six
/// strings a spin in classes (holes, electrons) of 2, 1, 1 and 2 strings,
/// (0, 0), (0, 1), (1, 0) and (1, 1); the pairs at most one hole and one
/// electron, 4 + 2 + 2 + 4 + 2 + 1 + 2 + 1 + 4.
const DIM: usize = 22;

/// The examples' RASSCF, at fixed and at dynamic weights, plans `rasscf`
/// after the SCF and budgets dry, its scratch on gpu0 declared, device
/// and pinned.
#[test]
fn the_ammonia_rasscf_plans_and_budgets() {
    for weights in ["", "dynamic_weights_beta = 3.0\n"] {
        let run = dry(FITTED, &format!("{RASSCF}nroots = 2\n{weights}")).unwrap();
        for step in ["scf", "eri", "rasscf"] {
            assert!(run.table.contains(step), "{step}: {}", run.table);
        }
        assert!(!run.table.contains("casscf"), "{}", run.table);
        // A dry budget allocates nothing: the roots are charged, not made.
        assert_eq!(run.plan.output(RasscfStep).energies(), [] as [f64; 0]);
        let regions = run.plan.bus().ledger().regions();
        for kind in [Kind::Device, Kind::Pinned] {
            let region = (regions.iter())
                .find(|r| r.step == "rasscf" && r.gpu == 0 && r.kind == kind)
                .expect("rasscf declares its scratch");
            println!("{weights}{kind:?}: {} B", region.bytes);
            assert!(region.bytes > 0);
        }
    }
}

/// Each of the spec's refusals (`docs/rasscf.md`, "The refusals") at
/// setup, `InvalidConfig` naming its key at the table's line: a zero
/// limit, a limit at the most its subspace holds (two holes in RAS1, two
/// electrons in RAS3), a CAS, a limit missing for a full subspace; and
/// `ras` missing, and `ncas`, which is not a key.
#[test]
fn each_refusal_of_the_spec_names_its_key() {
    let cases = [
        (
            "ras = [1, 2, 1]\nmax_holes = 0\nmax_electrons = 1\n",
            "max_holes = 0",
        ),
        (
            "ras = [1, 2, 1]\nmax_holes = 2\nmax_electrons = 1\n",
            "max_holes = 2",
        ),
        (
            "ras = [1, 2, 1]\nmax_holes = 1\nmax_electrons = 2\n",
            "max_electrons = 2",
        ),
        ("ras = [0, 4, 0]\n", "use [casscf]"),
        (
            "ras = [1, 2, 1]\nmax_holes = 1\n",
            "max_electrons is required",
        ),
        ("max_holes = 1\nmax_electrons = 1\n", "ras: is required"),
    ];
    for (keys, names) in cases {
        let tables = format!("[rasscf]\nnelecas = 4\n{keys}");
        let error = refused(keys, dry(FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[rasscf]") && error.message.contains(names),
            "{names}: {error}"
        );
        assert!(
            error.message.contains("config:"),
            "at the table's line: {error}"
        );
    }
    let error = refused("ncas", dry(FITTED, &format!("{RASSCF}ncas = 4\n")));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("ncas"), "{error}");
}

/// `dynamic_weights_beta` beside `weights` is refused naming both keys,
/// and at β ≤ 0 naming it, `InvalidConfig` at setup, as `[casscf]`
/// refuses them (`docs/rasscf.md`, "Dynamic weights").
#[test]
fn dynamic_weights_beside_weights_or_at_beta_not_above_0_are_refused() {
    let beside = format!("{RASSCF}nroots = 2\nweights = [0.5, 0.5]\ndynamic_weights_beta = 3.0\n");
    let error = refused("weights beside dynamic ones", dry(FITTED, &beside));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[rasscf] weights")
            && error.message.contains("dynamic_weights_beta"),
        "{error}"
    );
    for beta in ["0.0", "-3.0"] {
        let keys = format!("{RASSCF}nroots = 2\ndynamic_weights_beta = {beta}\n");
        let error = refused(beta, dry(FITTED, &keys));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[rasscf] dynamic_weights_beta"),
            "{error}"
        );
    }
}

/// Roots past the space's [`DIM`] determinants are refused naming
/// `nroots`, and weights that are no average naming `weights`.
#[test]
fn roots_past_the_space_and_bad_weights_are_refused() {
    let past = format!("{RASSCF}nroots = {}\n", DIM + 1);
    let error = refused("roots past the space", dry(FITTED, &past));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error
            .message
            .contains(&format!("[rasscf] nroots = {}", DIM + 1))
            && error.message.contains(&DIM.to_string()),
        "{error}"
    );
    let weights = format!("{RASSCF}nroots = 2\nweights = [0.7, 0.7]\n");
    let error = refused("weights", dry(FITTED, &weights));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[rasscf] weights"), "{error}");
}

/// `[eri] mode = "conventional"` is refused, `Unsupported` naming the key.
#[test]
fn the_conventional_eri_is_refused_naming_the_key() {
    let error = refused("conventional", dry("mode = \"conventional\"\n", RASSCF));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[eri] mode = \"conventional\""),
        "{error}"
    );
}

/// `[rasscf]` beside another CI, or a table that reads a CASCI's or a
/// CASSCF's result, is refused at setup, naming both tables.
#[test]
fn a_table_beside_it_is_refused_naming_both() {
    let space = "ncas = 4\nnelecas = 4\n";
    let ras = "ras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";
    for (other, keys) in [
        ("rasci", ras),
        ("casci", space),
        ("casscf", space),
        ("gradient", ""),
        ("nac", ""),
        ("hessian", ""),
        ("nevpt2", ""),
    ] {
        let tables = format!("{RASSCF}[{other}]\n{keys}");
        let error = refused(other, dry(FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[rasscf]") && error.message.contains(&format!("[{other}]")),
            "{other}: {error}"
        );
    }
}

/// `start = "input"` is refused naming the key with no `input`, and
/// beside a `rasscf.json` whose spec is not this table's, though the
/// orbitals and the CI are of this space's shapes (15 AOs, [`DIM`]
/// determinants): the CI's shape alone need not show a changed spec.
/// The same files beside the record of this spec pass.
#[test]
fn a_start_from_input_is_refused_without_its_input_or_with_another_spec() {
    let start = format!("{RASSCF}nroots = 2\nstart = \"input\"\n");
    let error = refused("no input", dry(FITTED, &start));
    assert!(
        error.message.contains("[rasscf] start = \"input\"")
            && error.message.contains("no input is set"),
        "{error}"
    );
    let input = common::fresh_output("rasscf_another_spec");
    std::fs::create_dir(&input).unwrap();
    let n = 15;
    fb_io::npy::write_npy(
        &input.join("rasscf_orbitals.npy"),
        &[n, n],
        &vec![0.0; n * n],
    )
    .unwrap();
    fb_io::npy::write_npy(&input.join("rasscf_ci.npy"), &[DIM, 2], &vec![0.0; DIM * 2]).unwrap();
    let record = |ras: [usize; 3]| {
        serde_json::json!({
            "ncas": 4, "nelecas": 4, "n_core": 3,
            "ras": ras, "max_holes": 1, "max_electrons": 1,
            "energy": 0.0, "energies": [0.0, 0.0], "spin_squares": [0.0, 0.0],
            "weights": [0.5, 0.5], "gradient_norm": 0.0,
            "macro_iterations": 2, "hessian_products": 0, "jk_passes": 0
        })
        .to_string()
    };
    std::fs::write(input.join("rasscf.json"), record([1, 1, 2])).unwrap();
    let error = refused(
        "another spec",
        run(config(FITTED, &start, Some(&input)).unwrap(), Backing::Dry),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[rasscf] start = \"input\"")
            && error.message.contains("ras = [1, 1, 2]")
            && error.message.contains("ras = [1, 2, 1]"),
        "{error}"
    );
    std::fs::write(input.join("rasscf.json"), record([1, 2, 1])).unwrap();
    run(config(FITTED, &start, Some(&input)).unwrap(), Backing::Dry)
        .expect("the record of this spec");
}

/// `min_holes` above 0 without `hold_ras1 = true` is refused naming both
/// keys, and `hold_ras1` over an empty RAS1 naming it, `InvalidConfig` at
/// the table's line; the two together budget (`docs/rasscf.md`, "The
/// refusals").
#[test]
fn a_core_hole_needs_ras1_held_and_a_hold_a_ras1() {
    let error = refused("no hold", dry(FITTED, &format!("{RASSCF}min_holes = 1\n")));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    for part in ["config:", "[rasscf] min_holes = 1", "hold_ras1 = true"] {
        assert!(error.message.contains(part), "{part}: {error}");
    }
    let empty = "[rasscf]\nras = [0, 3, 1]\nnelecas = 4\nmax_electrons = 1\nhold_ras1 = true\n";
    let error = refused("no RAS1", dry(FITTED, empty));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    for part in ["config:", "[rasscf] hold_ras1 = true", "ras = [0, 3, 1]"] {
        assert!(error.message.contains(part), "{part}: {error}");
    }
    dry(
        FITTED,
        &format!("{RASSCF}min_holes = 1\nhold_ras1 = true\n"),
    )
    .expect("both keys");
}

/// `start = "input"` over a `rasscf.json` of this space and other limits,
/// or another count of roots, takes the orbitals alone: `rasscf_ci.npy`
/// may be of any shape or absent, where at the record's own limits and
/// roots it is held to its shape. A record written before `min_holes` was
/// a key is one of no lower limit. An `active` naming other columns than
/// the file's is refused either way.
#[test]
fn a_start_over_other_limits_or_roots_asks_for_no_ci() {
    let input = common::hexs_input_with("rasscf_other_limits", |record| {
        record.as_object_mut().unwrap().remove("min_holes");
    });
    std::fs::remove_file(input.join("rasscf_ci.npy")).unwrap();
    let table = "[rasscf]\nras = [1, 4, 0]\nnelecas = 6\nmax_holes = 1\nhold_ras1 = true\n\
                 start = \"input\"\n";
    let start = |keys: &str| {
        let config = config(FITTED, &format!("{table}{keys}"), Some(&input)).unwrap();
        run(config, Backing::Dry)
    };
    let error = refused("its own limits and roots, no CI", start(""));
    assert!(error.message.contains("rasscf_ci.npy"), "{error}");
    let error = refused("the same limits spelled", start("min_holes = 0\n"));
    assert!(error.message.contains("rasscf_ci.npy"), "{error}");
    start("min_holes = 1\n").expect("other limits");
    start("nroots = 2\n").expect("other roots");
    let error = refused(
        "other columns",
        start("min_holes = 1\nactive = [0, 3, 4, 5, 6]\n"),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("leave active out"), "{error}");
}
