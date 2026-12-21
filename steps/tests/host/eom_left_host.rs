//! The transition properties' plan with no device (tier 3,
//! `docs/eom_ccsd.md`, "Steps", "Config"): `[eom] properties = true` plans
//! `ccsd_lambda`, `eom_left` and `eom_transition` after `eom`, and the two
//! EOM tables are refused by rule 4 where `properties` is not true.

use crate::common;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Run, run};

/// Water in cc-pVDZ / cc-pVDZ-JKFIT with `tables`, parsed and run on a
/// dry budget.
fn dry(tables: &str) -> Result<Run> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// `properties = true` plans `eom_transition` last, reading the SCF, the
/// MO store, the amplitudes, the ground state's Λ and both vectors;
/// `eom_left` before it, reading the SCF, the core Hamiltonian, the MO
/// store, the amplitudes and the right vectors.
#[test]
fn properties_plan_the_transition_chain() {
    let run = dry("[eom]\nroots = 4\nproperties = true\n").expect("the properties' budget");
    let edges = run.plan.edges();
    let (last, reads) = edges.last().expect("a plan");
    assert_eq!(*last, "eom_transition", "{edges:?}");
    for step in ["scf", "mo_store", "ccsd", "ccsd_lambda", "eom", "eom_left"] {
        assert!(reads.contains(&step), "{step}: {reads:?}");
    }
    let (_, reads) = (edges.iter())
        .find(|(step, _)| *step == "eom_left")
        .expect("eom_left is planned");
    for step in ["scf", "core_hamiltonian", "mo_store", "ccsd", "eom"] {
        assert!(reads.contains(&step), "{step}: {reads:?}");
    }
}

/// `[eom_left]` with `properties` unset is a table whose step the plan
/// does not hold, refused naming it.
#[test]
fn the_left_table_without_properties_is_refused() {
    let Err(error) = dry("[eom]\nroots = 4\n[eom_left]\nwrite = true\n") else {
        panic!("[eom_left] without properties is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[eom_left] is set"), "{error}");
}

/// `[eom_transition]` with `properties` unset is a table whose step the
/// plan does not hold, refused naming it.
#[test]
fn the_transition_table_without_properties_is_refused() {
    let Err(error) = dry("[eom]\nroots = 4\n[eom_transition]\nwrite = true\n") else {
        panic!("[eom_transition] without properties is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[eom_transition] is set"), "{error}");
}
