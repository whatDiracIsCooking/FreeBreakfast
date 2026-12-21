//! `[eom]` with no device (tier 3, `docs/eom_ccsd.md`, "Config", "What it
//! holds"): the plan and setup's refusals, each an `Error` value from
//! parsing, setup or a dry budget naming its key.
//!
//! - `[eom]` alone plans `ccsd` by closure, the run's method EOM-CCSD.
//! - `roots` absent, 0 or past `o v`; a `tolerance` that is no positive
//!   finite number, a `max_iterations` of 0, a `space` under 2 and a
//!   subspace past `FB_HESSENBERG_QR_MAX_ORDER`, `InvalidConfig` naming
//!   the key; an unknown key at its line.
//! - What `[ccsd]` refuses under `[eom]` alone: a multiplicity above 1 and
//!   `[eri] mode = "conventional"`, `Unsupported`; the chemical core at
//!   the occupied orbitals and a basis with no virtual, `[ccsd]`'s own
//!   `InvalidConfig` naming its key at `[eom]`'s line.
//! - A flat property beside `[eom]`, rule 2's missing-property refusal
//!   naming the method.
//! - `properties = true`, `Unsupported` naming it.
//! - A `[ccsd] mem_per_gpu` the amplitudes take but a sigma does not,
//!   `InvalidConfig` naming the key and the bytes.
//! - A subspace past gpu0's device cap, the budget's refusal naming `[eom]
//!   space` and the Davidson's bytes, as `--budget-only` is.

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, EomStep, MainBus, Run, run};

/// Water in cc-pVDZ / cc-pVDZ-JKFIT, `molecule` appended to `[molecule]`,
/// `eri` to `[eri]` and `tables` after them.
fn text(molecule: &str, eri: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n{eri}{tables}"
    )
}

/// Water with `tables`, parsed and run on a dry budget.
fn dry(tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text("", "", tables), &common::geometry(""))?;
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

/// `[eom]` alone plans the chain to the SCF, `mo_store`, `ccsd` and `eom`,
/// `[ccsd]` unwritten: its method is EOM-CCSD's.
#[test]
fn eom_alone_plans_ccsd() {
    let run = dry("[eom]\nroots = 4\n").expect("water's EOM-CCSD budgets");
    let planned: Vec<_> = run.plan.edges().into_iter().map(|(n, _)| n).collect();
    for step in ["scf", "mo_store", "ccsd", "eom"] {
        assert!(planned.contains(&step), "{step}: {planned:?}");
    }
    assert_eq!(planned.last(), Some(&"eom"), "{planned:?}");
    let config = &run.plan.bus().shared().config;
    assert!(config.written::<EomStep>() && !config.written::<fb_steps::CcsdStep>());
}

/// `roots` absent, 0 or past water's 4 × 19 singles (oxygen's 1s frozen)
/// is refused naming the key; 76 is taken.
#[test]
fn roots_absent_zero_or_past_o_v_are_refused() {
    refused(
        dry("[eom]\n"),
        ErrorKind::InvalidConfig,
        &["[eom] roots is required"],
    );
    for roots in [0, 77] {
        refused(
            dry(&format!("[eom]\nroots = {roots}\n")),
            ErrorKind::InvalidConfig,
            &[&format!("[eom] roots = {roots}, outside 1 to o v = 76")],
        );
    }
    dry("[eom]\nroots = 76\nspace = 2\n").expect("every single");
}

/// A tolerance that is no positive finite number, a `max_iterations` of
/// 0, a `space` under 2 and a subspace past the projected problem's
/// device solver, each refused naming the key; an unknown key at its line.
#[test]
fn a_key_out_of_range_or_unknown_is_refused() {
    for tolerance in ["0.0", "-1e-6", "inf", "nan"] {
        refused(
            dry(&format!("[eom]\nroots = 1\ntolerance = {tolerance}\n")),
            ErrorKind::InvalidConfig,
            &["[eom] tolerance = ", "not a positive finite number"],
        );
    }
    refused(
        dry("[eom]\nroots = 1\nmax_iterations = 0\n"),
        ErrorKind::InvalidConfig,
        &["[eom] max_iterations = 0"],
    );
    for space in [0, 1] {
        refused(
            dry(&format!("[eom]\nroots = 1\nspace = {space}\n")),
            ErrorKind::InvalidConfig,
            &[&format!(
                "[eom] space = {space}: the subspace holds 2 vectors"
            )],
        );
    }
    refused(
        dry("[eom]\nroots = 4\nspace = 129\n"),
        ErrorKind::InvalidConfig,
        &[
            "[eom] space = 129: a subspace of 516 vectors",
            "FB_HESSENBERG_QR_MAX_ORDER = 512",
        ],
    );
    let error = refused(
        dry("[eom]\nroots = 1\nshift = 0.5\n"),
        ErrorKind::InvalidConfig,
        &["unknown field `shift`"],
    );
    assert!(error.message.starts_with("config:9: "), "{error}");
}

/// Under `[eom]` alone, `[ccsd]` unwritten, a doublet and the conventional
/// ERI are refused at setup, `Unsupported`, as under `[ccsd]`.
#[test]
fn what_ccsd_refuses_is_refused_under_eom() {
    let text = text("charge = 1\nmultiplicity = 2\n", "", "[eom]\nroots = 1\n");
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        (error.message).starts_with("config:4: [molecule] multiplicity = 2: [eom]"),
        "{error}"
    );
    let text = self::text("", "mode = \"conventional\"\n", "[eom]\nroots = 1\n");
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        (error.message).contains("[eri] mode = \"conventional\": [eom]"),
        "{error}"
    );
}

/// Under `[eom]` alone, `[ccsd]` unwritten, `[ccsd]`'s own check refuses
/// as under `[ccsd]`, at `[eom]`'s line: Ne⁸⁺ in cc-pVDZ, whose one
/// occupied orbital is the chemical core `frozen_core = true` freezes,
/// and neutral neon in STO-3G, its five orbitals occupied, with no
/// virtual.
#[test]
fn ccsds_frozen_and_virtual_refusals_run_under_eom() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("eom_host_ne");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ne.xyz"), "1\nneon\nNe 0.0 0.0 0.0\n").unwrap();
    let neon = |molecule: &str, basis: &str| {
        let text = format!(
            "[molecule]\nxyz = \"ne.xyz\"\n{molecule}[basis]\nname = \"{basis}\"\n[eri]\n\
             aux_basis = \"cc-pvdz-jkfit\"\n[eom]\nroots = 1\n"
        );
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        run(config, Backing::Dry)
    };
    let error = refused(
        neon("charge = 8\n", "cc-pvdz"),
        ErrorKind::InvalidConfig,
        &["[ccsd] frozen_core = true freezes 1 of the 1 occupied orbitals"],
    );
    assert!(error.message.starts_with("config:8: "), "{error}");
    let error = refused(
        neon("", "sto-3g"),
        ErrorKind::InvalidConfig,
        &["[ccsd]: the basis has no virtual orbital"],
    );
    assert!(error.message.starts_with("config:7: "), "{error}");
}

/// `[eom]` with `[gradient]`, or any flat property, is refused by rule 2's
/// missing-property message naming the method.
#[test]
fn a_flat_property_beside_eom_is_refused_naming_the_method() {
    for property in ["gradient", "hessian", "cubic", "multipoles", "nac"] {
        refused(
            dry(&format!("[eom]\nroots = 1\n[{property}]\n")),
            ErrorKind::InvalidConfig,
            &[&format!("[{property}]: eom has no ")],
        );
    }
}

/// `properties = true` is `Unsupported`, naming it.
#[test]
fn properties_are_unsupported() {
    refused(
        dry("[eom]\nroots = 1\nproperties = true\n"),
        ErrorKind::Unsupported,
        &["[eom] properties = true"],
    );
}

/// The least `[ccsd] mem_per_gpu` the amplitudes take, from `[ccsd]`'s
/// own refusal of a byte: a sigma's least is past it, so the grant is
/// refused under `[eom]`, naming the key and the sigma's bytes, which are
/// taken.
#[test]
fn a_grant_the_amplitudes_take_but_a_sigma_does_not_is_refused() {
    let error = refused(
        dry("[ccsd]\nmem_per_gpu = 1\n"),
        ErrorKind::InvalidConfig,
        &["[ccsd] mem_per_gpu = 1 is under the "],
    );
    let bytes = |message: &str, after: &str| -> u64 {
        let tail = &message[message.find(after).unwrap() + after.len()..];
        tail.split(' ').next().unwrap().parse().unwrap()
    };
    let amplitudes = bytes(&error.message, "is under the ");
    dry(&format!("[ccsd]\nmem_per_gpu = {amplitudes}\n")).expect("the amplitudes' least");
    let error = refused(
        dry(&format!(
            "[ccsd]\nmem_per_gpu = {amplitudes}\n[eom]\nroots = 1\n"
        )),
        ErrorKind::InvalidConfig,
        &[
            &format!("[ccsd] mem_per_gpu = {amplitudes}"),
            "the EOM-CCSD right sigma takes at least",
        ],
    );
    let sigma = bytes(&error.message, "takes at least ");
    assert!(sigma > amplitudes, "{sigma} over {amplitudes}");
    dry(&format!(
        "[ccsd]\nmem_per_gpu = {sigma}\n[eom]\nroots = 1\n"
    ))
    .expect("a sigma's least");
}

/// A subspace past gpu0's device cap beside the grant: the budget's
/// refusal names `[eom] space` and the Davidson's V and AV, 2 × 60 × 4
/// vectors of `o v + o² v²` doubles, the most of gpu0's bytes beside the
/// grant; at a cap of 150 MiB, which the default space's plan, its BLAS
/// workspace of 128 MiB the most of it, fits.
#[test]
fn a_subspace_past_gpu0s_device_cap_names_space() {
    let budget = |space: usize| {
        let tables = format!("[eom]\nroots = 4\nspace = {space}\n");
        let mut config = Config::parse(&text("", "", &tables), &common::geometry("")).unwrap();
        config.output = None;
        config.resources.device_cap_mib = Some(150);
        run(config, Backing::Dry)
    };
    budget(8).expect("the default space at 150 MiB");
    let error = refused(
        budget(60),
        ErrorKind::Allocation,
        &["past gpu 0's device cap"],
    );
    let davidson = 8 * 2 * 240 * (16 * 361 + 4 * 19);
    let named = format!("[eom] space = 60: gpu0 holds the Davidson's V and AV, {davidson} bytes");
    assert!(error.context.iter().any(|c| c.contains(&named)), "{error}");
}
