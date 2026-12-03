//! `[eri] mode = "conventional"` with no device (tier 3,
//! `docs/conventional_eri.md`, "What refuses the mode"): the key's
//! refusals at setup, the derivative steps' at planning, and the dry
//! budget of the mode's closed and open shells, which plans `metric` with
//! nothing to hold.

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, MainBus, plan, run};

/// The config of water, or its cation, in cc-pVDZ with `calculation` and
/// `[eri]`'s `eri` keys.
fn water(calculation: &str, cation: bool, eri: &str) -> Config {
    let spin = if cation {
        "charge = 1\nmultiplicity = 2\n"
    } else {
        ""
    };
    let text = format!(
        "calculation = \"{calculation}\"\n[molecule]\nxyz = \"h2o.xyz\"\n{spin}\
         [basis]\nname = \"cc-pvdz\"\n[eri]\n{eri}\n"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// Setup refuses an aux basis beside the mode and none without it, each
/// `InvalidConfig` naming the key; and the keys the mode keeps none of
/// yet, `Unsupported`.
#[test]
fn the_key_is_refused_beside_an_aux_basis_and_the_unkept_keys() {
    let refused = |eri: &str| {
        let config = water("rhf", false, eri);
        MainBus::setup(config, Backing::Dry).err().expect("refused")
    };
    let e = refused("mode = \"conventional\"\naux_basis = \"cc-pvdz-jkfit\"");
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{}", e.message);
    assert!(e.message.contains("aux_basis"), "{}", e.message);
    let e = refused("ring = 2");
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{}", e.message);
    assert!(e.message.contains("no aux_basis"), "{}", e.message);
    for key in ["fp32_copy", "load", "write"] {
        let e = refused(&format!("mode = \"conventional\"\n{key} = true"));
        assert_eq!(e.kind, ErrorKind::Unsupported, "{}", e.message);
        assert!(e.message.contains(key), "{}", e.message);
    }
}

/// A plan with the gradient or the Hessian beside the mode is refused at
/// planning, `Unsupported` naming the first step that needs the fitted
/// derivatives.
#[test]
fn the_gradient_and_the_hessian_are_refused_at_planning() {
    for calculation in ["gradient", "hessian"] {
        let config = water(calculation, false, "mode = \"conventional\"");
        let bus = MainBus::setup(config, Backing::Dry).unwrap();
        let e = plan(bus).err().expect("refused");
        println!("{calculation}: {}", e.message);
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert!(
            e.message.starts_with("the df_gradient step"),
            "{}",
            e.message
        );
        assert!(e.message.contains("conventional"), "{}", e.message);
    }
}

/// The mode's closed and open shells are budgeted dry: `eri`'s rows in
/// the table, and `metric` planned, with nothing to hold, so no row.
#[test]
fn the_closed_and_open_shells_are_budgeted() {
    for cation in [false, true] {
        let config = water("rhf", cation, "mode = \"conventional\"");
        let run = run(config, Backing::Dry).expect("budgeted");
        assert!(run.table.contains("eri"), "{}", run.table);
        let steps: Vec<&str> = run.plan.edges().into_iter().map(|(n, _)| n).collect();
        assert!(steps.contains(&"metric"), "{steps:?}");
    }
}
