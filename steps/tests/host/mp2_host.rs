//! `[mp2]` with no device (tier 3, `docs/mp2.md`, "Config",
//! "What it holds"): the config's and the plan's refusals, each an `Error`
//! value from parsing, setup or a dry budget, and what `frozen_core`
//! resolves to.
//!
//! - A multiplicity above 1, `Unsupported` at `[molecule]`'s spin line.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - An unknown `[mp2]` key (an `aux_basis` among them: the steps read the
//!   SCF's fit), `InvalidConfig` at its line.
//! - A frozen count at or past the occupied orbitals, `InvalidConfig`
//!   naming `[mp2] frozen_core`.
//! - A `[mp2] mem_per_gpu` under the pair phase's least, `InvalidConfig`
//!   naming the bytes.
//! - A B_ia past the host heap, `Unsupported` from `mp2_pairs`'
//!   `mem_budget` naming its bytes and the cap's: gly10's 1.9 GB under a
//!   host cap of 1 GiB, refused by a dry budget, as `--budget-only` is.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, MainBus, Mp2PairsStep, Mp2Step, Run, run};

use crate::common;

/// `[mp2]` over `xyz` in cc-pVDZ / cc-pVDZ-JKFIT, `molecule`
/// appended to `[molecule]`, `eri` to `[eri]` and `tables` after them.
fn text(xyz: &str, molecule: &str, eri: &str, tables: &str) -> String {
    // The request, but a table `tables` spells.
    let request: String = ["[mp2]\n"]
        .into_iter()
        .filter(|h| !tables.contains(h))
        .collect();
    format!(
        "{request}[molecule]\nxyz = \"{xyz}\"\n{molecule}[basis]\nname = \
         \"cc-pvdz\"\n[eri]\n{eri}{tables}"
    )
}

/// Water's MP2 with `tables` appended, parsed and run on a dry budget.
fn dry(tables: &str) -> Result<Run> {
    let text = text("h2o.xyz", "", "aux_basis = \"cc-pvdz-jkfit\"\n", tables);
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused.
fn refused(what: &str, result: Result<Run>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// Water's plan with the table at its defaults budgets dry: both steps
/// planned, oxygen's 1s frozen, B_ia's 116 × 4 × 19 doubles on the heap,
/// and the pair phase resident in one block.
#[test]
fn waters_plan_budgets_with_the_core_frozen() {
    let run = dry("").expect("water's MP2 budgets");
    assert!(run.table.contains("mp2_pairs") && run.table.contains("mp2"));
    let out = run.plan.output(Mp2Step);
    assert_eq!(out.frozen(), 1, "oxygen's 1s");
    assert!(out.resident() && out.block_width() == 4, "one block");
    let dims = &run.plan.bus().shared().dims;
    assert_eq!((dims.n_core, dims.n_beta, dims.eri.n_aux), (1, 5, 116));
    // A dry budget allocates nothing: the slab is charged, not made.
    assert_eq!(run.plan.output(Mp2PairsStep).b(), [] as [f64; 0]);
    assert!(run.plan.bus().ledger().heap_total() >= 8 * 116 * 4 * 19);
}

/// `frozen_core = true` is the chemical core's count and `false` is 0: the
/// table resolves to the count, and the plan under the key is the plan
/// under the count, the same bytes charged and the same pair phase.
#[test]
fn frozen_core_resolves_to_a_count() {
    for (spelled, count) in [("true", 1), ("false", 0)] {
        let keyed = dry(&format!("[mp2]\nfrozen_core = {spelled}\n")).unwrap();
        let counted = dry(&format!("[mp2]\nfrozen_core = {count}\n")).unwrap();
        let shared = keyed.plan.bus().shared();
        let table = shared.config.options::<Mp2Step>();
        assert_eq!(table.frozen(&shared.dims), count, "{spelled}");
        assert_eq!(keyed.plan.output(Mp2Step).frozen(), count, "{spelled}");
        let plan = |run: &Run| {
            let (ledger, out) = (run.plan.bus().ledger(), run.plan.output(Mp2Step));
            let charged = (ledger.heap_total(), ledger.device_total(0));
            (charged, out.frozen(), out.block_width(), out.resident())
        };
        assert_eq!(plan(&keyed), plan(&counted), "{spelled}: one plan");
    }
}

/// A doublet is refused at setup, `Unsupported` at `[molecule]`'s spin
/// line, as the gradient refuses it.
#[test]
fn a_multiplicity_above_one_is_refused() {
    let text = text(
        "h2o.xyz",
        "charge = 1\nmultiplicity = 2\n",
        "aux_basis = \"cc-pvdz-jkfit\"\n",
        "",
    );
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error
            .message
            .starts_with("config:5: [molecule] multiplicity = 2: [mp2]"),
        "{error}"
    );
}

/// The conventional ERI is refused at setup, `Unsupported` naming `[eri]
/// mode` at the table's line: the MP2 reads the SCF's fitted ERI.
#[test]
fn a_conventional_eri_is_refused() {
    let text = text("h2o.xyz", "", "mode = \"conventional\"\n", "");
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error
            .message
            .starts_with("config:6: [eri] mode = \"conventional\": [mp2]"),
        "{error}"
    );
}

/// An unknown `[mp2]` key is refused as parsing refuses one, at its line:
/// an `aux_basis` of its own, and a value `frozen_core` does not take.
#[test]
fn an_unknown_key_is_refused() {
    let error = refused("aux_basis", dry("[mp2]\naux_basis = \"cc-pvdz-rifit\"\n"));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error
            .message
            .starts_with("config:8: unknown field `aux_basis`"),
        "{error}"
    );
    for value in ["\"core\"", "-1", "1.5"] {
        let error = refused(value, dry(&format!("[mp2]\nfrozen_core = {value}\n")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error
                .message
                .starts_with("config:8: [mp2] frozen_core: invalid ")
                && error
                    .message
                    .contains("true, false or a count of frozen orbitals"),
            "{error}"
        );
    }
    // A table of a step the SCF's run does not plan, refused at its line.
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[mp2_pairs]\n";
    let config = Config::parse(text, &common::geometry("")).unwrap();
    let error = refused("[mp2_pairs]", run(config, Backing::Dry));
    assert!(
        error.message.starts_with("config:8: [mp2_pairs] is set"),
        "{error}"
    );
}

/// A frozen count at or past water's five occupied orbitals is refused at
/// setup, naming the key, its value and the counts; four is taken.
#[test]
fn a_frozen_count_past_the_occupied_orbitals_is_refused() {
    for count in [5, 6, 400] {
        let error = refused("frozen", dry(&format!("[mp2]\nfrozen_core = {count}\n")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.starts_with(&format!(
                "config:7: [mp2] frozen_core = {count} freezes {count} of the 5 occupied"
            )),
            "{error}"
        );
    }
    let run = dry("[mp2]\nfrozen_core = 4\n").expect("one active orbital");
    assert_eq!(run.plan.output(Mp2Step).frozen(), 4);
}

/// `[mp2] mem_per_gpu` a byte under the pair phase's least is refused at
/// setup, naming the key and the bytes; the least itself plans a streamed
/// phase of one orbital a block.
#[test]
fn a_limit_under_the_pair_phases_least_is_refused() {
    // Water, the core frozen: 116 aux, 4 occupied, 19 virtual.
    let least = fb_mp2::PairPhase::least_bytes(116, 4, 19);
    assert_eq!(least, 8 * (2 * 116 * 19 + 19 * 19));
    let error = refused(
        "a byte under",
        dry(&format!("[mp2]\nmem_per_gpu = {}\n", least - 1)),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.starts_with(&format!(
            "config:7: [mp2] mem_per_gpu = {} holds no pair block",
            least - 1
        )) && error.message.contains(&format!("need {least} bytes")),
        "{error}"
    );
    let run = dry(&format!("[mp2]\nmem_per_gpu = {least}\n")).expect("the least");
    let out = run.plan.output(Mp2Step);
    assert!(!out.resident() && out.block_width() == 1);
}

/// gly10's B_ia, 3606 aux functions × 114 active occupied × 579 virtual
/// orbitals, 1.9 GB, under a host cap of 1 GiB: `mp2_pairs`' `mem_budget`
/// refuses it by name, `Unsupported`, its bytes and the cap's in the
/// message, before the budget's table would.
#[test]
fn a_b_ia_past_the_host_heap_is_refused() {
    let text = text("gly10.xyz", "", "aux_basis = \"cc-pvdz-jkfit\"\n", "");
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.resources.host_cap_mib = Some(1024);
    let error = refused("gly10 under 1 GiB", run(config, Backing::Dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let bytes = 8u64 * 3606 * 114 * 579;
    assert!(
        error.message.contains(&format!(
            "B_ia, 3606 aux functions × 114 occupied × 579 virtual orbitals, takes {bytes} bytes \
             of the host heap, past the host cap's {}",
            1u64 << 30
        )),
        "{error}"
    );
}
