//! The gradient pass's files refused at setup, with no device (tier 3): a
//! dry budget of water's gradient in cc-pVDZ over cc-pVDZ-JKFIT
//! (`docs/step_files.md`, "Files"). Under `[gradient] terms` the pass
//! holds Coulomb's three-center term and W alone, which a later load
//! without the key would read as the fused ones, so `[df_gradient] write`
//! beside it is `InvalidConfig` naming `[df_gradient]`, not a file that
//! loads wrong. A `[gradient] load` under `[mp2]` or `[ccsd]` refuses a
//! `gradient.json` without the method's hook fields, naming the first,
//! and under `[casscf]` one without the fields its plan writes, a state
//! average's response and `[nevpt2]`'s record. The round trip itself is
//! `gradient_files_device.rs`'s.

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, run};

/// Water's gradient with the tables `tables` appended, run on a dry budget.
fn dry(tables: &str) -> fb_core::error_handling::Result<fb_steps::Run> {
    // The request, but a table `tables` spells.
    let request: String = ["[scf]\n", "[gradient]\n"]
        .into_iter()
        .filter(|h| !tables.contains(h))
        .collect();
    let text = format!(
        "{request}[molecule]\nxyz = \"h2o.xyz\"\n\
         [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    run(config, Backing::Dry)
}

/// `[df_gradient] write = true` beside `[gradient] terms = true` is
/// refused at a dry setup, naming the table and the key; either alone
/// passes.
#[test]
fn a_df_gradient_write_beside_terms_is_a_config_error() {
    let Err(error) = dry("[gradient]\nterms = true\n[df_gradient]\nwrite = true\n") else {
        panic!("a df_gradient write beside terms is refused at setup");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("[df_gradient] write = true") && error.message.contains("terms"),
        "{}",
        error.message
    );
    assert!(dry("[gradient]\nterms = true\n").is_ok(), "terms alone");
    assert!(
        dry("[df_gradient]\nwrite = true\n").is_ok(),
        "the write alone"
    );
}

/// A `gradient.json` load requires the run's method's hook fields
/// (`GradientHook::FIELDS`): water's `gradient.json` and `gradient.npy`
/// in `input`, `[gradient] load` at a dry setup. The SCF's record, its
/// `residual` alone, is refused under `[mp2]` naming `response_residual`
/// and under `[ccsd]` naming `lambda_update`, and MP2's, which lacks Λ's
/// update, under `[ccsd]` too; each method's own record loads, and the
/// SCF takes any of them.
#[test]
fn a_gradient_load_requires_the_methods_hook_fields() {
    let input = common::fresh_output("gradient_files_host_hook_fields");
    std::fs::create_dir(&input).unwrap();
    fb_io::npy::write_npy(&input.join("gradient.npy"), &[3, 3], &[0.0; 9]).unwrap();
    let dry = |method: &str, record: &str| {
        std::fs::write(input.join("gradient.json"), record).unwrap();
        let text = format!(
            "{method}[gradient]\nload = true\n[molecule]\nxyz = \"h2o.xyz\"\n\
             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
        );
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        (config.output, config.input) = (None, Some(input.clone()));
        run(config, Backing::Dry)
    };
    let scf = r#"{"residual": 1e-9, "max_abs": 0.0}"#;
    let mp2 = r#"{"residual": 1e-9, "response_residual": 1e-10}"#;
    let ccsd = r#"{"residual": 1e-9, "lambda_update": 1e-8, "response_residual": 1e-10}"#;
    for (method, record, field) in [
        ("[mp2]\n", scf, "response_residual"),
        ("[ccsd]\n", scf, "lambda_update"),
        ("[ccsd]\n", mp2, "lambda_update"),
    ] {
        let Err(error) = dry(method, record) else {
            panic!("{method}: {record} is refused");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        assert_eq!(
            error.message,
            format!("[gradient] load = true: 'gradient.json': missing field `{field}`"),
            "{method}: {record}"
        );
    }
    for (method, record) in [
        ("[mp2]\n", mp2),
        ("[ccsd]\n", ccsd),
        ("[scf]\n", scf),
        ("[scf]\n", ccsd),
    ] {
        let loaded = dry(method, record);
        assert!(loaded.is_ok(), "{method}: {record}: {:?}", loaded.err());
    }
    std::fs::remove_dir_all(&input).unwrap();
}

/// A CASSCF `gradient.json` load requires the fields the run's plan
/// writes (`Gradient<Casscf>`'s read-back): water's `gradient.json` and
/// `gradient.npy` in `input`, `[gradient] load` at a dry setup. A one-root
/// record is refused under a state average naming `response_residual`,
/// and under `[nevpt2]` naming `contraction`, the NEVPT2 record's first
/// field; a state average's record lacking `response_products` is refused
/// naming it. The one-root record loads at one root, the state average's
/// under its state average, and NEVPT2's beside `[nevpt2]`.
#[test]
fn a_casscf_gradient_load_requires_the_plans_record_fields() {
    let input = common::fresh_output("gradient_files_host_casscf_fields");
    std::fs::create_dir(&input).unwrap();
    fb_io::npy::write_npy(&input.join("gradient.npy"), &[3, 3], &[0.0; 9]).unwrap();
    let dry = |tables: &str, record: &str| {
        std::fs::write(input.join("gradient.json"), record).unwrap();
        let text = format!(
            "[casscf]\nncas = 4\nnelecas = 4\n{tables}[gradient]\nload = true\n\
             [molecule]\nxyz = \"h2o.xyz\"\n\
             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
        );
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        (config.output, config.input) = (None, Some(input.clone()));
        run(config, Backing::Dry)
    };
    let (averaged, nevpt2) = ("nroots = 2\n", "[nevpt2]\n");
    let one = r#"{"energy": -76.1, "gradient_norm": 1e-7, "root": 0, "weights": [1.0]}"#;
    let partial = r#"{"energy": -76.1, "gradient_norm": 1e-7, "root": 0, "weights": [0.5, 0.5],
                      "response_residual": 1e-9}"#;
    let sa = r#"{"energy": -76.1, "gradient_norm": 1e-7, "root": 0, "weights": [0.5, 0.5],
                 "response_residual": 1e-9, "response_products": 12}"#;
    let pt2 = r#"{"energy": -76.3, "gradient_norm": 1e-7, "root": 0, "weights": [1.0],
                  "contraction": "sc", "e_casscf": -76.1, "e_corr": -0.2, "max_zc": 1e-3,
                  "min_inactive_gap": 0.5, "asymmetry": [0, 0, 0, 0, 0, 0]}"#;
    for (tables, record, field) in [
        (averaged, one, "response_residual"),
        (averaged, partial, "response_products"),
        (nevpt2, one, "contraction"),
    ] {
        let Err(error) = dry(tables, record) else {
            panic!("{tables}: {record} is refused");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        assert_eq!(
            error.message,
            format!("[gradient] load = true: 'gradient.json': missing field `{field}`"),
            "{tables}: {record}"
        );
    }
    for (tables, record) in [("", one), (averaged, sa), (nevpt2, pt2)] {
        let loaded = dry(tables, record);
        assert!(loaded.is_ok(), "{tables}: {record}: {:?}", loaded.err());
    }
    std::fs::remove_dir_all(&input).unwrap();
}
