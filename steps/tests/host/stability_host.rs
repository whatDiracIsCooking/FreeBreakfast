//! The `stability` step with no device: `[scf.stability]`'s keys refused out
//! of range, every kind's at a triplet too, the table read beside `[scf]` alone,
//! `[scf.localization]`, `[gradient]` and `[hessian]`, which plan the
//! step after the SCF only when it is set, and its scratch budgeted
//! exactly, dry (`docs/programming_model.md`, "The MainBus and its
//! steps").

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Kind, Layout};
use fb_core_gpu::flow::{Bus, Executor};
use fb_recipes::davidson::Davidson;
use fb_steps::{Config, EriManager, EriStep, MainBus, PassSize, plan};

use crate::common;

/// The ledger's alignment of a region.
const ALIGN: u64 = 256;

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `[scf]`, and the
/// TOML `tail` after.
fn water(tail: &str) -> String {
    format!(
        "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n{tail}[basis]\n\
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
/// NaN or infinite, `max_iterations` of 0; a `kind` but `"singlet"`,
/// `"triplet"` and `"both"` at its own line; and at a triplet every kind
/// is accepted, `roots` held to the kind's rotations: ROHF's 116 for
/// `"singlet"` and `"both"`, UHF's 188 for `"triplet"`, ROHF → UHF.
#[test]
fn the_tables_values_out_of_range_are_refused() {
    for (key, value) in [
        ("roots", "0"),
        ("roots", "96"),
        ("tolerance", "0.0"),
        ("tolerance", "-1e-5"),
        ("tolerance", "nan"),
        ("tolerance", "inf"),
        ("max_iterations", "0"),
    ] {
        let text = format!("{}[scf.stability]\n{key} = {value}\n", water(""));
        let error = refused(&text);
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{key} = {value}");
        assert!(
            error.message.starts_with("config:8: [scf.stability] ") && error.message.contains(key),
            "{key} = {value}: {}",
            error.message
        );
    }
    let accepted = format!("{}[scf.stability]\nroots = 95\n", water(""));
    let config = Config::parse(&accepted, &common::geometry("")).unwrap();
    assert!(
        MainBus::setup(config, Backing::Dry).is_ok(),
        "every rotation"
    );

    for kind in ["singlet", "triplet", "both"] {
        let text = format!("{}[scf.stability]\nkind = \"{kind}\"\n", water(""));
        let config = Config::parse(&text, &common::geometry("")).unwrap();
        assert!(MainBus::setup(config, Backing::Dry).is_ok(), "{kind}");
    }
    for kind in ["quintet", "Singlet", "rhf"] {
        let text = format!("{}[scf.stability]\nkind = \"{kind}\"\n", water(""));
        let error = Config::parse(&text, &common::geometry("")).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{kind}");
        assert!(
            error.message.starts_with("config:9: ") && error.message.contains(kind),
            "{kind}: {}",
            error.message
        );
    }

    let open = |kind: &str, roots: usize| {
        format!(
            "{}[scf.stability]\nkind = \"{kind}\"\nroots = {roots}\n",
            water("multiplicity = 3\n")
        )
    };
    for (kind, rotations) in [("singlet", 116), ("triplet", 188), ("both", 116)] {
        let config = Config::parse(&open(kind, rotations), &common::geometry("")).unwrap();
        assert!(MainBus::setup(config, Backing::Dry).is_ok(), "{kind}");
        let error = refused(&open(kind, rotations + 1));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{kind}");
        assert!(
            error
                .message
                .contains(&format!("the {rotations} rotations")),
            "{kind}: {}",
            error.message
        );
    }
}

/// `[scf.stability]` is read beside `[scf.localization]`, `[gradient]`
/// and `[hessian]` as beside `[scf]` alone: each plans the step when the
/// table is set, after the SCF (it reads `scf` and `eri`), and not
/// without it.
#[test]
fn the_check_is_planned_after_the_scf_beside_the_later_requests() {
    let dir = common::geometry("");
    for request in ["", "[scf.localization]\n", "[gradient]\n", "[hessian]\n"] {
        let base = format!("{}{request}", water(""));
        let plain =
            plan(MainBus::setup(Config::parse(&base, &dir).unwrap(), Backing::Dry).unwrap())
                .unwrap();
        assert!(
            plain.edges().iter().all(|(name, _)| *name != "stability"),
            "{request}: no [scf.stability], no step"
        );
        let text = format!("{base}[scf.stability]\nkind = \"both\"\n");
        let config = Config::parse(&text, &dir).unwrap();
        let planned = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        let edges = planned.edges();
        let reads = edges
            .iter()
            .find(|(name, _)| *name == "stability")
            .map(|(_, reads)| reads.clone());
        let reads = reads.unwrap_or_else(|| panic!("{request}: [scf.stability] plans the step"));
        assert!(
            reads.contains(&"scf") && reads.contains(&"eri"),
            "{request}: the check reads the SCF and the ERI: {reads:?}"
        );
        planned.budget(&Executor::new(2)).unwrap();
    }
}

/// `[scf]` plans the step only with `[scf.stability]`, and its
/// dry budget holds the step's scratch on gpu0 exactly: the gaps and the
/// preconditioner, the product's left factors, `G C_o` blocks and sums at
/// the pass's width, the Ritz vectors and the Davidson's tenants at a
/// subspace of eight a root and at least 24, on either side of the
/// Jacobi kernel's 64; and their pinned ends. The water cation's too,
/// ROHF's: its rotations, two densities a column of `n_alpha` columns, and
/// the spin Fock matrices after the sums; and at `kind = "both"` there a
/// second solve after the first, ROHF → UHF's at UHF's rotations.
#[test]
fn the_steps_scratch_is_budgeted_exactly() {
    let dir = common::geometry("");
    let config = Config::parse(&water(""), &dir).unwrap();
    let plain = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    assert!(
        plain.edges().iter().all(|(name, _)| *name != "stability"),
        "no [scf.stability], no step"
    );

    for roots in [4, 9] {
        the_scratch_is_exact_at(&dir, ("", "singlet"), roots);
    }
    let cation = "charge = 1\nmultiplicity = 2\n";
    the_scratch_is_exact_at(&dir, (cation, "singlet"), 4);
    the_scratch_is_exact_at(&dir, (cation, "both"), 4);
}

/// `the_steps_scratch_is_budgeted_exactly` at `roots`: 4, a subspace of 32,
/// the Jacobi kernel's; 9, a subspace of 72, syevd's, whose work a dry
/// budget's query sizes 0 and whose flag has a device and a pinned end.
fn the_scratch_is_exact_at(dir: &std::path::Path, (molecule, kind): (&str, &str), roots: usize) {
    let config = Config::parse(
        &format!(
            "{}[scf.stability]\nroots = {roots}\nkind = \"{kind}\"\n",
            water(molecule)
        ),
        dir,
    )
    .unwrap();
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    plan.budget(&Executor::new(2)).unwrap();
    let shared = plan.bus().shared();
    let dims = &shared.dims;
    let (n, a, o) = (dims.n_ao, dims.n_alpha, dims.n_beta);
    let rotations =
        |alpha, beta| fb_scf::OrbitalHessian::rotations(fb_scf::Occupations { n, alpha, beta });
    let per = 1 + usize::from(a > o);
    let eri = shared.config.options::<EriStep>();
    let w = (roots * per).min(EriManager::jk_densities(
        &dims.eri,
        (Some(a), 1),
        PassSize::new(per, eri.ring),
        eri.mem_per_gpu,
        (0, 0),
        1,
    )) / per
        * per;
    assert!(w >= per, "a pass of one column");
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _ = (device.span::<f64>(n * a * w), device.span::<f64>(n * a * w));
    for _ in 0..w {
        let _ = device.span::<f64>(n * n);
    }
    if a > o {
        let _ = (device.span::<f64>(n * n), device.span::<f64>(n * n));
    }
    let mut orders = Vec::from([rotations(a, o)]);
    if a > o && kind == "both" {
        orders.push(rotations(a, a) + rotations(o, o));
    }
    for vo in orders {
        let _ = (device.span::<f64>(2 * vo), pinned.span::<f64>(2 * vo));
        let block = fb_orbital_opt::follow::davidson_block(vo, roots);
        let _ = device.span::<f64>(vo * block);
        let subspace = (8 * roots).max(24).min(vo);
        assert_eq!(subspace > 64, roots == 9, "one case a side of 64");
        let _ = Davidson::new(&mut device, &mut pinned, vo, block, subspace, |_| Ok(0)).unwrap();
    }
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
