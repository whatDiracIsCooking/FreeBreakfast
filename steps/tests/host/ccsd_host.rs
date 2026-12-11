//! `[ccsd]` with no device (tier 3, `docs/ccsd.md`, "Config", "What it
//! holds"): setup's refusals, each an `Error` value from parsing, setup or
//! a dry budget naming its key, and the dry budget's lines.
//!
//! - A multiplicity above 1, `Unsupported` at `[molecule]`'s spin line.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - `[ccsd]` beside `[mp2]` or `[casscf]`, `InvalidConfig` naming both.
//! - A frozen count at or past the occupied orbitals, and a basis with no
//!   virtual orbital, `InvalidConfig` naming `[ccsd]`.
//! - A tolerance that is no positive finite number and a `diis_space` of 0
//!   or past the solve's bound, `InvalidConfig` naming the key.
//! - A `[ccsd] mem_per_gpu` under the least, `InvalidConfig` naming the
//!   bytes and the resident `t2`'s.
//! - An unknown key, an `aux_basis` among them, at its line.
//! - The default `[ccsd] mem_per_gpu` on gly5, whose least is past 2 GiB:
//!   the residual phase's blocks of 8 occupied orbitals and the density
//!   phase's batches of 128 aux rows, in `ccsd_lambda` and `ccsd_density`.
//! - The host buffers past the host cap, `Unsupported` from `ccsd`'s
//!   `mem_budget` naming their bytes and the cap's, as `--budget-only` is.

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{CcsdDensityStep, CcsdLambdaStep, CcsdStep, Config, MainBus, Run, run};

/// `[ccsd]` over `xyz` in `basis` / cc-pVDZ-JKFIT, `molecule` appended to
/// `[molecule]`, `eri` to `[eri]` and `tables` after them.
fn text(xyz: &str, basis: &str, molecule: &str, eri: &str, tables: &str) -> String {
    let request = if tables.contains("[ccsd]\n") {
        ""
    } else {
        "[ccsd]\n"
    };
    format!(
        "{request}[molecule]\nxyz = \"{xyz}\"\n{molecule}[basis]\nname = \"{basis}\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n{eri}{tables}"
    )
}

/// Water's CCSD with `tables` appended, parsed and run on a dry budget.
fn dry(tables: &str) -> Result<Run> {
    let text = text("h2o.xyz", "cc-pvdz", "", "", tables);
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused, of `kind`, its message
/// holding each of `holds`.
fn refused(result: Result<Run>, kind: ErrorKind, holds: &[&str]) -> Error {
    let Err(error) = result else {
        panic!("{holds:?} is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, kind, "{error}");
    for part in holds {
        assert!(error.message.contains(part), "{part}: {error}");
    }
    error
}

/// Water's plan at the table's defaults budgets dry: the chain to the SCF,
/// `mo_store` and `ccsd`; oxygen's 1s frozen; every phase in one block,
/// `B̃_vv` held on the device; each GPU's scratch, the heap's amplitudes
/// and slabs charged. The report's lines are `steps/tests/data/dry/ccsd.report.txt`'s.
#[test]
fn waters_plan_budgets_with_the_core_frozen() {
    let run = dry("").expect("water's CCSD budgets");
    assert!(run.table.contains("mo_store") && run.table.contains("ccsd"));
    let out = run.plan.output(CcsdStep);
    assert_eq!(out.frozen(), 1, "oxygen's 1s");
    assert_eq!(out.widths(), ([116, 4, 4], [true, true]), "one block each");
    let ledger = run.plan.bus().ledger();
    let regions: Vec<_> = (ledger.regions().into_iter())
        .filter(|r| r.step == "ccsd")
        .map(|r| (r.gpu, r.kind == Kind::Pinned))
        .collect();
    assert_eq!(regions, [(0, false), (0, true)], "gpu0's device and pinned");
    // t2, 4² 19² doubles, and B̃_vo, 116 × 19 × 4, are among the heap's;
    // B̃_vv, held on the device, has no host slab.
    assert!(ledger.heap_total() >= 8 * (16 * 361 + 116 * 76));
}

/// A doublet is refused at setup, `Unsupported` at `[molecule]`'s spin
/// line.
#[test]
fn a_multiplicity_above_one_is_refused() {
    let text = text(
        "h2o.xyz",
        "cc-pvdz",
        "charge = 1\nmultiplicity = 2\n",
        "",
        "",
    );
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        (error.message).starts_with("config:5: [molecule] multiplicity = 2: [ccsd]"),
        "{error}"
    );
}

/// The conventional ERI is refused at setup, `Unsupported` naming `[eri]
/// mode`.
#[test]
fn a_conventional_eri_is_refused() {
    let text = text("h2o.xyz", "cc-pvdz", "", "mode = \"conventional\"\n", "");
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        (error.message).contains("[eri] mode = \"conventional\": [ccsd]"),
        "{error}"
    );
}

/// `[ccsd]` beside another correlated method's table is refused by name.
#[test]
fn ccsd_beside_another_method_is_refused() {
    for other in ["mp2", "casscf"] {
        let extra = if other == "casscf" {
            "[casscf]\nncas = 2\nnelecas = 2\n"
        } else {
            "[mp2]\n"
        };
        refused(
            dry(extra),
            ErrorKind::InvalidConfig,
            &[&format!("[ccsd] beside [{other}]")],
        );
    }
}

/// A frozen count at or past water's five occupied orbitals is refused,
/// naming the key; four is taken. Neon in STO-3G, its five orbitals
/// occupied, has no virtual, refused naming `[ccsd]`.
#[test]
fn a_frozen_count_past_the_occupied_orbitals_or_no_virtual_is_refused() {
    for count in [5, 6] {
        refused(
            dry(&format!("[ccsd]\nfrozen_core = {count}\n")),
            ErrorKind::InvalidConfig,
            &[&format!(
                "[ccsd] frozen_core = {count} freezes {count} of the 5 occupied"
            )],
        );
    }
    let four = dry("[ccsd]\nfrozen_core = 4\n").expect("one active orbital");
    assert_eq!(four.plan.output(CcsdStep).frozen(), 4);

    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("ccsd_host_ne");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ne.xyz"), "1\nneon\nNe 0.0 0.0 0.0\n").unwrap();
    let text = text("ne.xyz", "sto-3g", "", "", "[ccsd]\nfrozen_core = false\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = None;
    refused(
        run(config, Backing::Dry),
        ErrorKind::InvalidConfig,
        &["[ccsd]: the basis has no virtual orbital"],
    );
}

/// A tolerance that is no positive finite number, and a `diis_space` of
/// 0 or past the solve's bound, refused naming the key.
#[test]
fn a_tolerance_or_a_ring_out_of_range_is_refused() {
    for (key, value) in [
        ("energy_tolerance", "0.0"),
        ("amplitude_tolerance", "-1e-8"),
        ("energy_tolerance", "nan"),
    ] {
        refused(
            dry(&format!("[ccsd]\n{key} = {value}\n")),
            ErrorKind::InvalidConfig,
            &[&format!("[ccsd] {key} = "), "not a positive finite number"],
        );
    }
    for space in [0, 65, 1000] {
        refused(
            dry(&format!("[ccsd]\ndiis_space = {space}\n")),
            ErrorKind::InvalidConfig,
            &[&format!("[ccsd] diis_space = {space}, outside 1 to 64")],
        );
    }
    dry("[ccsd]\ndiis_space = 64\n").expect("the solve's bound");
}

/// The least `[ccsd] mem_per_gpu` water's plan takes, by bisection over
/// dry budgets.
fn least() -> u64 {
    let takes = |limit: u64| dry(&format!("[ccsd]\nmem_per_gpu = {limit}\n")).is_ok();
    let (mut lo, mut hi) = (0u64, 1u64 << 31);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if takes(mid) { hi = mid } else { lo = mid }
    }
    hi
}

/// `[ccsd] mem_per_gpu` a byte under the least is refused at setup,
/// naming the bytes and the resident `t2`'s, 8 × 4² × 19²; the least
/// itself plans the residual phase at its narrowest, `B̃_vv` streamed.
#[test]
fn a_limit_under_the_least_is_refused() {
    let least = least();
    let error = refused(
        dry(&format!("[ccsd]\nmem_per_gpu = {}\n", least - 1)),
        ErrorKind::InvalidConfig,
        &[
            &format!(
                "[ccsd] mem_per_gpu = {} is under the {least} bytes",
                least - 1
            ),
            &format!("the resident t2 {}", 8 * 16 * 361),
        ],
    );
    assert!(error.message.starts_with("config:7: "), "{error}");
    let run = dry(&format!("[ccsd]\nmem_per_gpu = {least}\n")).expect("the least");
    let (widths, resident) = run.plan.output(CcsdStep).widths();
    assert_eq!(
        (widths[2], resident[1]),
        (1, false),
        "{widths:?} {resident:?}"
    );
}

/// gly5's gradient chain at the default `[ccsd] mem_per_gpu`, 59 active
/// occupied and 299 virtual orbitals over 1861 aux functions, budgets dry
/// with no cap: each step's least is past 2 GiB, and the default holds the
/// residual phase's blocks of 8 occupied orbitals with `B̃_vv` held on the
/// device beside it, 13 at the bytes that hold 8 since gpu0's update
/// shares the phase's scratch and is the larger, and the density phase's
/// batches of 128 aux rows in `ccsd_lambda` and `ccsd_density`, where each
/// step's own least runs blocks of 6 and batches of one row
/// (`docs/ccsd.md`, "Config").
#[test]
fn the_default_limit_holds_wide_blocks_on_gly5() {
    let text = text("gly5.xyz", "cc-pvdz", "", "", "[gradient]\n");
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    let run = run(config, Backing::Dry).expect("gly5's chain budgets dry");
    let (ccsd, resident) = run.plan.output(CcsdStep).widths();
    assert_eq!((ccsd[2], resident[1]), (13, true), "{ccsd:?} {resident:?}");
    let (lambda, _) = run.plan.output(CcsdLambdaStep).widths();
    assert_eq!(lambda[2], 128, "{lambda:?}");
    let (density, _) = run.plan.output(CcsdDensityStep).widths();
    assert_eq!(density[2], 128, "{density:?}");
}

/// An unknown `[ccsd]` key, an `aux_basis` among them, is refused at its
/// line.
#[test]
fn an_unknown_key_is_refused() {
    let error = refused(
        dry("[ccsd]\naux_basis = \"cc-pvdz-rifit\"\n"),
        ErrorKind::InvalidConfig,
        &["unknown field `aux_basis`"],
    );
    assert!(error.message.starts_with("config:8: "), "{error}");
}

/// Benzene's amplitudes and host slabs, 15 active occupied and 93
/// virtual orbitals over cc-pVDZ-JKFIT, near 45 MB on one GPU, where
/// `B̃_vv` is held on the device and has no host slab, past a host cap of
/// 40 MiB that the MO store, near 33 MB, is under: `ccsd`'s `mem_budget`
/// refuses them, `Unsupported`, naming the bytes and the cap's, before
/// the budget's table would.
#[test]
fn host_buffers_past_the_host_cap_are_refused() {
    let text = text("benzene.xyz", "cc-pvdz", "", "", "");
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.resources.host_cap_mib = Some(40);
    refused(
        run(config, Backing::Dry),
        ErrorKind::Unsupported,
        &[
            "the ccsd step's amplitudes and host buffers take",
            &format!(
                "bytes of the host heap, past the host cap's {}",
                40u64 << 20
            ),
        ],
    );
}

/// A DIIS ring past gpu0's device cap beside the grant: the budget's
/// refusal names `[ccsd] diis_space` and the ring's bytes, 2 × 64 columns
/// of `o v + o² v²` doubles, the most of gpu0's bytes beside the grant.
#[test]
fn a_ring_past_gpu0s_device_cap_names_diis_space() {
    let text = text("h2o.xyz", "cc-pvdz", "", "", "[ccsd]\ndiis_space = 64\n");
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.resources.device_cap_mib = Some(8);
    let ring = 8 * 2 * 64 * (16 * 361 + 4 * 19);
    let error = refused(
        run(config, Backing::Dry),
        ErrorKind::Allocation,
        &["past gpu 0's device cap"],
    );
    let named = format!("[ccsd] diis_space = 64: gpu0 holds the DIIS ring's {ring} bytes");
    assert!(error.context.iter().any(|c| c.contains(&named)), "{error}");
}
