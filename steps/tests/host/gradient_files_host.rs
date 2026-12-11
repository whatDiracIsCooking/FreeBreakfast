//! The gradient pass's files refused at setup, with no device (tier 3): a
//! dry budget of water's gradient in cc-pVDZ over cc-pVDZ-JKFIT
//! (`docs/step_files.md`, "Files"). Under `[gradient] terms` the pass
//! holds Coulomb's three-center term and W alone, which a later load
//! without the key would read as the fused ones, so `[df_gradient] write`
//! beside it is `InvalidConfig` naming `[df_gradient]`, not a file that
//! loads wrong. The round trip itself is `gradient_files_device.rs`'s.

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
