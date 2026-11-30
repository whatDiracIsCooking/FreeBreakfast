//! The ERI step's budget with no device (tier 3): `[eri] mem_per_gpu` one
//! byte under the least that holds a batch is refused, naming the key, its
//! value and the bytes needed, and the least itself is accepted; a ring
//! of neither 1 nor 2 is refused; the budget at the default `[eri]
//! schwarz_threshold` is the budget at 0, and a threshold under 0 or not a
//! number is refused; the resident rows of B are charged to `eri`'s
//! device column; and with the key unset the rows are the remainder of
//! each GPU's device cap: gly10 and gly20 fully resident and gly30 partly
//! on two 40 GiB cards, by dry budgets, and no plan the 2 GiB default
//! accepted refused or left fewer rows.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own ledger, outside any step's run"
)]

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, device_margin};
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{DEFAULT_MEM_PER_GPU, Dims, EriManager, EriStep, MainBus, plan};

/// Water's plan with `[eri]` given `mem_per_gpu` and `ring`, budgeted dry.
fn budget(mem_per_gpu: u64, ring: usize) -> fb_core::error_handling::Status {
    let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let eri = config.eri.as_mut().unwrap();
    (eri.mem_per_gpu, eri.ring) = (Some(mem_per_gpu), ring);
    plan(MainBus::setup(config, Backing::Dry).unwrap())
        .unwrap()
        .budget(&Executor::new(2))
}

#[test]
fn a_mem_per_gpu_a_byte_under_the_least_is_refused_and_the_least_accepted() {
    let config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let dims = MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    for ring in [1, 2] {
        let least = EriStep::least_mem_per_gpu(&dims, ring);
        let error = budget(least - 1, ring).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        let named = format!("[eri] mem_per_gpu = {} holds no batch", least - 1);
        assert!(error.message.contains(&named), "{}", error.message);
        assert!(
            error.message.contains(&format!("need {least} bytes")),
            "{}",
            error.message
        );
        budget(least, ring).unwrap();
    }
}

#[test]
fn a_ring_of_neither_one_nor_two_is_refused() {
    let error = budget(1 << 30, 3).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error.message.contains("[eri] ring = 3"),
        "{}",
        error.message
    );
}

/// Benzene's dry budget at the default `[eri] schwarz_threshold` is its
/// budget at 0, row for row of the table (its caps' rows aside): B and the build's ring stay at the
/// unscreened bound `Dims` gives (`docs/memory.md`, "Batched only").
#[test]
fn the_dry_budget_is_the_same_at_the_default_threshold_and_at_0() {
    let table = |threshold: Option<f64>| {
        let mut config = common::config("benzene.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        let eri = config.eri.as_mut().unwrap();
        assert_eq!(eri.schwarz_threshold, 1e-12, "the default");
        if let Some(t) = threshold {
            eri.schwarz_threshold = t;
        }
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let ledger = plan.bus().ledger();
        // Every row of the table but its caps', which read the machine's
        // free memory as it is now.
        let rows: Vec<String> = ledger
            .table()
            .lines()
            .filter(|l| !l.contains(" against "))
            .map(str::to_owned)
            .collect();
        (rows, ledger.device_total(0), ledger.heap_total())
    };
    assert_eq!(table(None), table(Some(0.0)));
}

/// Water's resident rows of B are in `eri`'s device column of the budget
/// table: at the least `[eri] mem_per_gpu` that gives the widest batches
/// the buffer takes all of it and no row is resident, and at 1 GiB, the
/// same batches, every row is, the column larger by exactly B's bytes.
#[test]
fn the_resident_rows_are_charged_to_eris_device_column() {
    let at = |mem: u64| {
        let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        config.eri.as_mut().unwrap().mem_per_gpu = Some(mem);
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let eri = plan.output(EriStep);
        let ledger = plan.bus().ledger();
        let row = ledger
            .table()
            .lines()
            .find(|l| l.starts_with("eri "))
            .expect("eri's row")
            .to_owned();
        (
            (eri.width(), eri.jk_width()),
            eri.resident_rows().to_vec(),
            ledger.device_total(0),
            row,
            eri.n_aux() * eri.n_col() * 8,
        )
    };
    let all = at(1 << 30);
    // The least limit that gives the widest batches, by bisection: the
    // widths do not fall as the limit rises. A limit that holds no batch
    // is refused before it is reached, so the search starts a byte under
    // the least that holds one.
    let config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let dims = MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    let (mut lo, mut hi) = (EriStep::least_mem_per_gpu(&dims, 2) - 1, 1 << 30);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if at(mid).0 == all.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let none = at(hi);
    assert_eq!(none.1, [0], "no room beside the buffer");
    assert_eq!(all.1, [dims.eri.n_aux], "every row");
    assert_eq!(all.2 - none.2, all.4 as u64, "B's bytes, in eri's row");
    assert_ne!(all.3, none.3, "eri's row of the table");
}

/// A threshold under 0, or not a number, is refused, naming the key.
#[test]
fn a_negative_or_nan_threshold_is_refused() {
    for t in [-1e-12, f64::NAN] {
        let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        config.eri.as_mut().unwrap().schwarz_threshold = t;
        let error = plan(MainBus::setup(config, Backing::Dry).unwrap())
            .unwrap()
            .budget(&Executor::new(2))
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        assert!(
            error.message.contains("[eri] schwarz_threshold"),
            "{}",
            error.message
        );
    }
}

/// The device cap of a 40 GiB card, defaulted: its memory less the device
/// margin, 38 GiB (`docs/memory.md`, "Caps and margins").
const CARD_40: u64 = 40 << 30;

/// `xyz`'s dimensions in cc-pVDZ / cc-pVDZ-JKFIT, counted with no device.
fn dims_of(xyz: &str) -> Dims {
    let config = common::config(xyz, "cc-pvdz", Some("cc-pvdz-jkfit"));
    MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone()
}

/// The `eri` step's budget of `dims` on two 40 GiB cards with `[eri]
/// mem_per_gpu` unset, beside a stand-in for every other step's device
/// memory on each card, and the final node, dry: each GPU's granted rows,
/// its share of the rows, and the bytes of the card's cap the plan leaves.
/// The stand-in is what a replicated SCF and its inputs hold at `n` AOs,
/// 30 `n²` doubles (`docs/memory.md`, "Step scratch"), and the metric,
/// `n_aux²`. The host has no cap here: gly30's B, 183 GiB, is no question
/// of the cards'.
fn on_two_40_gib_cards(dims: &Dims) -> Vec<(usize, usize, u64)> {
    let cap = Cap::resolve(None, Some(CARD_40), device_margin(CARD_40));
    assert_eq!(cap.used, 38 << 30);
    let caps = Caps {
        device: vec![cap; 2],
        host: Cap::resolve(None, None, 0),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let eri = EriManager::new(&dims.eri, 1, 2, None, 0.0, &ledger.budget("eri"));
    assert_eq!(eri.resident_rows(), [0, 0], "none charged before the grant");
    for gpu in 0..2 {
        let _ = ledger
            .budget("others")
            .device::<f64>(gpu, 30 * n * n + q * q);
    }
    ledger
        .finish(&["eri", "others"], &[vec![], vec![0]])
        .expect("the cards hold the plan");
    let row = (dims.eri.n_col * 8) as u64;
    println!("{}", ledger.table());
    (0..2)
        .map(|gpu| {
            let granted = ledger.remainder(gpu);
            assert_eq!(granted % row, 0, "whole rows");
            let share = q / 2 + usize::from(gpu < q % 2);
            (
                (granted / row) as usize,
                share,
                cap.used - ledger.device_total(gpu),
            )
        })
        .collect()
}

/// With no key set, two 40 GiB cards keep all of gly10's B and all of
/// gly20's, and part of gly30's: as many whole rows as each card's cap
/// leaves, under one row's bytes left over. Dry budgets of the real
/// dimensions; the cards are not here.
#[test]
fn two_40_gib_cards_keep_gly10_and_gly20_whole_and_gly30_in_part() {
    for (xyz, n_ao, whole) in [
        ("gly10.xyz", 734, true),
        ("gly20.xyz", 1444, true),
        ("gly30.xyz", 2154, false),
    ] {
        let dims = dims_of(xyz);
        assert_eq!(dims.n_ao, n_ao, "{xyz}");
        let row = (dims.eri.n_col * 8) as u64;
        let cards = on_two_40_gib_cards(&dims);
        println!(
            "{xyz}: {} AOs, {} aux, rows of {row} bytes: resident {cards:?} (rows, share, \
             bytes left)",
            dims.n_ao, dims.eri.n_aux
        );
        for (rows, share, left) in cards {
            if whole {
                assert_eq!(rows, share, "{xyz}: every row of the share");
            } else {
                assert!(0 < rows && rows < share, "{xyz}: {rows} of {share}");
                assert!(left < row, "{xyz}: every whole row the cap holds");
            }
        }
    }
}

/// gly10's whole chain with `[eri] mem_per_gpu` as given, on one GPU held
/// to a device cap of `cap_mib`, budgeted dry: accepted or not, and then
/// the GPU's resident rows and its device total.
fn gly10_chain(mem_per_gpu: Option<u64>, cap_mib: Option<u64>) -> Option<(usize, u64)> {
    let mut config = common::chain("gly10.xyz");
    config.eri.as_mut().unwrap().mem_per_gpu = mem_per_gpu;
    config.resources.device_cap_mib = cap_mib;
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    if let Err(error) = plan.budget(&Executor::new(2)) {
        // The final node's refusal, a value carrying the table.
        assert_eq!(error.kind, ErrorKind::Allocation, "{}", error.message);
        assert!(error.message.contains("memory budget: REFUSED"), "{error}");
        return None;
    }
    let ledger = plan.bus().ledger();
    let eri = plan.output(EriStep);
    let row = (eri.n_col() * 8) as u64;
    let rows = match mem_per_gpu {
        Some(_) => eri.resident_rows()[0],
        None => (ledger.remainder(0) / row) as usize,
    };
    Some((rows, ledger.device_total(0)))
}

/// Plans that fit at the 2 GiB default still fit with the key unset, and
/// keep no fewer rows; the unset key refuses a plan only if it holds no
/// resident row at all. gly10's chain on one GPU, dry, over device caps
/// from under the plan to past all of B: at 2 GiB 963 of its 3606 rows
/// are resident, so the caps between the plan without a row and the plan
/// at 2 GiB are where the two rules part.
#[test]
fn a_plan_the_default_limit_accepted_still_fits_and_keeps_no_fewer_rows() {
    let mib = |bytes: u64| bytes.div_ceil(1 << 20);
    let dims = dims_of("gly10.xyz");
    let (row, q) = ((dims.eri.n_col * 8) as u64, dims.eri.n_aux);
    // With no cap: the old default's plan, and the unset key's, every row
    // granted.
    let (old_rows, old_total) = gly10_chain(Some(DEFAULT_MEM_PER_GPU), None).unwrap();
    let (all, new_total) = gly10_chain(None, None).unwrap();
    assert_eq!(all, q, "no cap: every row");
    assert!(0 < old_rows && old_rows < q, "2 GiB holds part: {old_rows}");
    // What the plan charges without a resident row: the same batches.
    let base = new_total - q as u64 * row;
    assert_eq!(base, old_total - old_rows as u64 * row, "the same buffer");
    let mut parted = 0;
    for cap in [
        mib(base) - 1,
        mib(base),
        mib(base + old_rows as u64 * row / 2),
        mib(old_total) - 1,
        mib(old_total),
        mib(old_total + 100 * row),
        mib(new_total) - 1,
        mib(new_total),
        38 << 10,
    ] {
        let old = gly10_chain(Some(DEFAULT_MEM_PER_GPU), Some(cap));
        let new = gly10_chain(None, Some(cap));
        println!("cap {cap} MiB: at 2 GiB {old:?}, unset {new:?}");
        // The rule, exactly: accepted when the plan without a row fits,
        // and then every whole row the cap leaves, up to all of them.
        let fits = (cap << 20) >= base;
        assert_eq!(new.is_some(), fits, "cap {cap} MiB");
        if let Some((rows, total)) = new {
            let want = (((cap << 20) - base) / row).min(q as u64);
            assert_eq!(rows as u64, want, "cap {cap} MiB");
            assert_eq!(total, base + want * row);
            assert!(total <= cap << 20, "never past the cap");
        }
        // Against the 2 GiB default: accepted wherever it was, with no
        // fewer rows.
        match (old, new) {
            (Some((old_rows, _)), Some((rows, _))) => assert!(rows >= old_rows),
            (Some(_), None) => panic!("cap {cap} MiB: a plan that fit is refused"),
            (None, Some(_)) => parted += 1,
            (None, None) => {}
        }
    }
    assert!(
        parted >= 2,
        "caps the default refused and the unset key holds"
    );
}
