//! The `stability` step with no device: `[stability]`'s keys refused out
//! of range and at a triplet, the table refused beside a calculation that
//! does not read it and planned by `calculation = "rhf"` only when set,
//! and its scratch budgeted exactly, dry (`docs/programming_model.md`,
//! "The MainBus and its steps").

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Kind, Layout};
use fb_core_gpu::flow::{Bus, Executor};
use fb_scf::Davidson;
use fb_steps::{Config, EriManager, MainBus, plan};

/// The ledger's alignment of a region.
const ALIGN: u64 = 256;

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `calculation = "rhf"`, and the
/// TOML `tail` after.
fn water(tail: &str) -> String {
    format!(
        "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n{tail}[basis]\n\
         name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
    )
}

/// The setup of `text` over `tests/data`'s geometries, dry: its error.
fn refused(text: &str) -> fb_core::error_handling::Error {
    let config = Config::parse(text, &common::geometry("")).unwrap();
    match MainBus::setup(config, Backing::Dry) {
        Ok(_) => panic!("refused: {text}"),
        Err(error) => error,
    }
}

/// Each key out of range is `InvalidConfig` naming it at the table's line:
/// `roots` of 0 and past water's 95 rotations, a tolerance of 0, negative,
/// NaN or infinite, `max_iterations` of 0; a triplet is `Unsupported` at
/// `[molecule]`'s spin line; and the table beside `calculation =
/// "gradient"`, which does not read it, is refused at its line.
#[test]
fn the_tables_values_out_of_range_and_a_triplet_are_refused() {
    for (key, value) in [
        ("roots", "0"),
        ("roots", "96"),
        ("tolerance", "0.0"),
        ("tolerance", "-1e-5"),
        ("tolerance", "nan"),
        ("tolerance", "inf"),
        ("max_iterations", "0"),
    ] {
        let text = format!("{}[stability]\n{key} = {value}\n", water(""));
        let error = refused(&text);
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{key} = {value}");
        assert!(
            error.message.starts_with("config:8: [stability] ") && error.message.contains(key),
            "{key} = {value}: {}",
            error.message
        );
    }
    let accepted = format!("{}[stability]\nroots = 95\n", water(""));
    let config = Config::parse(&accepted, &common::geometry("")).unwrap();
    assert!(
        MainBus::setup(config, Backing::Dry).is_ok(),
        "every rotation"
    );

    let triplet = format!("{}[stability]\n", water("multiplicity = 3\n"));
    let error = refused(&triplet);
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    assert!(
        error
            .message
            .starts_with("config:4: [molecule] multiplicity = 3: [stability]"),
        "{}",
        error.message
    );

    let gradient = water("").replace("\"rhf\"", "\"gradient\"") + "[stability]\n";
    let error = Config::parse(&gradient, &common::geometry("")).unwrap_err();
    assert!(
        error
            .message
            .starts_with("config:8: [stability] is set, but calculation = \"gradient\""),
        "{}",
        error.message
    );
}

/// `calculation = "rhf"` plans the step only with `[stability]`, and its
/// dry budget holds the step's scratch on gpu0 exactly: the gaps and the
/// preconditioner, the product's left factors, `G C_o` blocks and sums at
/// the pass's width, the Ritz vectors and the Davidson's tenants at a
/// subspace of eight a root and at least 24; and their pinned ends.
#[test]
fn the_steps_scratch_is_budgeted_exactly() {
    let dir = common::geometry("");
    let config = Config::parse(&water(""), &dir).unwrap();
    let plain = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    assert!(
        plain.edges().iter().all(|(name, _)| *name != "stability"),
        "no [stability], no step"
    );

    let roots = 4;
    let config = Config::parse(
        &format!("{}[stability]\nroots = {roots}\n", water("")),
        &dir,
    )
    .unwrap();
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    plan.budget(&Executor::new(2)).unwrap();
    let shared = plan.bus().shared();
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let vo = (n - o) * o;
    let eri = shared.config.eri.as_ref().unwrap();
    let w = roots.min(EriManager::jk_densities(
        &dims.eri,
        (Some(o), 1),
        (1, eri.ring),
        eri.mem_per_gpu,
        (0, 0),
        1,
    ));
    assert!(w >= 1, "a pass of one density");
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _ = (device.span::<f64>(2 * vo), pinned.span::<f64>(2 * vo));
    let _ = (device.span::<f64>(n * o * w), device.span::<f64>(n * o * w));
    for _ in 0..w {
        let _ = device.span::<f64>(n * n);
    }
    let block = fb_scf::davidson_block(vo, roots);
    let _ = device.span::<f64>(vo * block);
    let _ = Davidson::new(
        &mut device,
        &mut pinned,
        vo,
        block,
        (8 * roots).max(24).min(vo),
    );
    let aligned = |bytes: usize| (bytes as u64).div_ceil(ALIGN) * ALIGN;
    let ledger = plan.bus().ledger();
    let region = |kind: Kind| {
        ledger
            .regions()
            .iter()
            .find(|r| r.gpu == 0 && r.kind == kind && r.step == "stability")
            .map(|r| r.bytes)
    };
    assert_eq!(region(Kind::Device), Some(aligned(device.bytes())));
    assert_eq!(region(Kind::Pinned), Some(aligned(pinned.bytes())));
}
