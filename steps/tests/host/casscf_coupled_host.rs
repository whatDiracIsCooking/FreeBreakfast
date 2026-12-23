//! `[casscf] response_solve` with no device (tier 3,
//! `docs/casscf_gradient.md`, "Config"): the plans that take the coupled
//! solve, and its refusals, each an `Error` value from setup on a dry
//! budget, before anything is allocated.
//!
//! - Water's SA-2 CAS(4,4) at equal weights budgets dry with `"coupled"`,
//!   its gradient and a QD-NEVPT2 state's.
//! - `"coupled"` at one root, beside `dynamic_weights_beta`, at weights
//!   that rotate a pair of roots, beside `[nevpt2_response] start =
//!   "input"` and beside a NEVPT2 `[hessian]`: each `InvalidConfig` naming
//!   the key, the start's naming `[nevpt2_response] start` too.

use crate::common;

use std::path::{Path, PathBuf};

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, ResponseSolve, Run, run};

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, its CAS(4,4) with the coupled
/// solve and `casscf` further keys, then `tables`, on a dry budget over
/// `input`.
fn dry(casscf: &str, tables: &str, input: Option<&Path>) -> Result<Run> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
         [casscf]\nncas = 4\nnelecas = 4\nresponse_solve = \"coupled\"\n{casscf}{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    (config.output, config.input) = (None, input.map(Path::to_path_buf));
    run(config, Backing::Dry)
}

/// A carried start's files for QD state 1 of water's SA-2, zeros of the
/// shapes `[nevpt2_response] start = "input"`'s own check reads, in a
/// fresh directory: 24 AOs, 36 determinants a root, 131 pairs over 3
/// core orbitals.
fn carried() -> PathBuf {
    let dir = common::fresh_output("casscf_coupled_carried");
    std::fs::create_dir_all(&dir).unwrap();
    let write = |file: &str, shape: &[usize]| {
        let zeros: Vec<f64> = std::iter::repeat_n(0.0, shape.iter().product()).collect();
        fb_io::npy::write_npy(&dir.join(file), shape, &zeros).unwrap();
    };
    write("casscf_orbitals.npy", &[24, 24]);
    write("casscf_ci.npy", &[36, 2]);
    write("nevpt2_z_orbital.npy", &[131]);
    write("nevpt2_z_ci.npy", &[72]);
    let record = "{\"rho\": 1e-3, \"quasi_degenerate\": {\"state\": 1, \"mix\": [0.5, 0.5]}}";
    std::fs::write(dir.join("nevpt2_response.json"), record).unwrap();
    dir
}

/// The key parses, absent the block solve, and an SA-2's gradient and a
/// QD-NEVPT2 state's plan and budget dry with the coupled solve.
#[test]
fn the_coupled_solve_plans_and_budgets() {
    let block = Config::parse(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[casscf]\nncas = 4\n\
         nelecas = 4\n",
        &common::geometry(""),
    )
    .unwrap();
    let solve = block.options::<CasscfStep>().response_solve;
    assert_eq!(solve, ResponseSolve::Block);
    let nevpt2 = "[nevpt2]\nquasi_degenerate = true\n[gradient]\n";
    for tables in ["[gradient]\nroot = 1\n", nevpt2] {
        let run = dry("nroots = 2\n", tables, None).unwrap();
        println!("{}", run.table);
        assert!(run.table.contains("_response"), "{}", run.table);
    }
}

/// Each plan the coupled solve does not take, `InvalidConfig` naming the
/// key and why.
#[test]
fn the_coupled_solve_is_refused_where_it_takes_no_part() {
    let cases = [
        ("", "[gradient]\n", "at one root"),
        (
            "nroots = 2\ndynamic_weights_beta = 3.0\n",
            "[gradient]\n",
            "dynamic_weights_beta",
        ),
        (
            "nroots = 2\nweights = [0.7, 0.3]\n",
            "[gradient]\n",
            "rotate a pair",
        ),
        (
            "nroots = 2\n",
            "[nevpt2]\nquasi_degenerate = true\n[nevpt2_response]\nstart = \"input\"\n\
             [gradient]\nroot = 1\n",
            "[nevpt2_response] start = \"input\"",
        ),
        (
            "nroots = 2\n",
            "[nevpt2]\nquasi_degenerate = true\n[hessian]\n",
            "NEVPT2 [hessian]",
        ),
    ];
    let input = carried();
    for (casscf, tables, why) in cases {
        let Err(error) = dry(casscf, tables, Some(&input)) else {
            panic!("{why}: the coupled solve is refused");
        };
        println!("{why}: {error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        let said = error.message.as_str();
        assert!(
            said.contains("[casscf] response_solve = \"coupled\"") && said.contains(why),
            "{error}"
        );
    }
}
