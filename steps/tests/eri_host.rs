//! The ERI step's budget with no device (tier 3): `[eri] mem_per_gpu` one
//! byte under the least that holds a batch is refused at setup, naming the
//! key, its value and the bytes needed, and the least itself is accepted; a
//! ring of neither 1 nor 2 is refused; the budget at the default `[eri]
//! schwarz_threshold` is the budget at 0, and a threshold under 0 or not a
//! number is refused; the resident rows of B are charged to `eri`'s
//! device column; and with the key unset the rows are the remainder of
//! each GPU's device cap: gly10 and gly20 fully resident and gly30 partly
//! on two 40 GiB cards, by dry budgets, and no plan the 2 GiB default
//! accepted refused or left fewer rows; and the resident rows' host bytes
//! of B are given back by the plan, all of B when every GPU holds its
//! whole share of the rows, on one GPU and on two, the heap's sum and
//! accept or refuse the same either way.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own ledger, outside any step's run"
)]

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, bytes, device_margin};
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{DEFAULT_MEM_PER_GPU, Dims, EriManager, EriStep, MainBus, plan};

/// Water's plan with `[eri]` given `mem_per_gpu` and `ring`, set up and
/// budgeted dry.
fn budget(mem_per_gpu: u64, ring: usize) -> fb_core::error_handling::Status {
    let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let eri = config.eri.as_mut().unwrap();
    (eri.mem_per_gpu, eri.ring) = (Some(mem_per_gpu), ring);
    plan(MainBus::setup(config, Backing::Dry)?)?.budget(&Executor::new(2))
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

/// A threshold under 0, or not a number, is refused at setup, naming the
/// key.
#[test]
fn a_negative_or_nan_threshold_is_refused() {
    for t in [-1e-12, f64::NAN] {
        let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        config.eri.as_mut().unwrap().schwarz_threshold = t;
        let Err(error) = MainBus::setup(config, Backing::Dry) else {
            panic!("a threshold of {t} is refused");
        };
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
/// The stand-in is what the SCF and its inputs hold on gpu0 at `n` AOs,
/// 30 `n²` doubles (`docs/memory.md`, "Step scratch"), charged on each
/// card as a bound, and the metric, `n_aux²`. The host has no cap here: gly30's B, 183 GiB, is no question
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
    let eri = EriManager::new(
        &dims.eri,
        1,
        2,
        None,
        (0.0, false),
        (0, 0),
        &ledger.budget("eri"),
    );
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

/// `xyz`'s whole chain on one GPU, dry, at `mem_per_gpu` under a device
/// cap of `cap_mib`: the heap bytes `eri`'s run gives back, B's bytes,
/// the GPU's resident rows of B's, the budgeted heap and the table.
fn host_b(
    xyz: &str,
    mem_per_gpu: Option<u64>,
    cap_mib: Option<u64>,
) -> (u64, u64, (usize, usize), u64, String) {
    let mut config = common::chain(xyz);
    config.eri.as_mut().unwrap().mem_per_gpu = mem_per_gpu;
    config.resources.device_cap_mib = cap_mib;
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    plan.budget(&Executor::new(2)).unwrap();
    let (ledger, eri) = (plan.bus().ledger(), plan.output(EriStep));
    let row = (eri.n_col() * 8) as u64;
    let rows = match mem_per_gpu {
        Some(_) => eri.resident_rows()[0],
        None => (ledger.remainder(0) / row) as usize,
    };
    (
        ledger.given_back("eri"),
        eri.n_aux() as u64 * row,
        (rows, eri.n_aux()),
        ledger.heap_total(),
        ledger.table(),
    )
}

/// The plan gives back the host bytes of the rows the one GPU holds: all
/// of B with a limit that holds every row, or no key and a cap that
/// leaves them. The least limit holds no row and declares nothing; no key
/// under a cap that leaves part of B gives back that part's rows, and the
/// table says which remainder is short. The budgeted heap is the same in
/// all four, the build's peak, and the table's total once given back is
/// under it by the bytes given back.
#[test]
fn bs_host_bytes_are_given_back_for_the_rows_resident() {
    let dims = dims_of("h2o.xyz");
    let least = EriStep::least_mem_per_gpu(&dims, 2);
    // No key and no cap: every row. The cap that holds the plan a row
    // short of all of B, from that plan's device total.
    let (given, b, (rows, q), heap, table) = host_b("h2o.xyz", None, None);
    assert_eq!((given, rows), (b, q), "no cap: every row, B given back");
    assert!(
        table.contains(&format!("heap of eri: {b} bytes")) && table.contains("given back by its"),
        "{table}"
    );
    // The heap cell, the last, of a row of the table.
    let heap_cell = |table: &str, row: &str| {
        let line = table.lines().find(|l| l.starts_with(row));
        line.map(|l| l.rsplitn(3, ' ').take(2).collect::<Vec<_>>().join(" "))
    };
    let steady = |table: &str| heap_cell(table, "total, given back");
    let total = |table: &str| heap_cell(table, "total ").unwrap();
    assert_ne!(steady(&table).unwrap(), total(&table), "{table}");

    let (given, _, (rows, _), heap_set, table) = host_b("h2o.xyz", Some(1 << 30), None);
    assert_eq!((given, rows, heap_set), (b, q, heap), "a limit holding B");
    assert_ne!(steady(&table).unwrap(), total(&table), "{table}");

    let (given, _, (rows, _), heap_part, table) = host_b("h2o.xyz", Some(least), None);
    assert_eq!(rows, 0, "the least limit holds no row");
    assert_eq!((given, heap_part), (0, heap), "every row streamed: B kept");
    assert!(!table.contains("heap of eri"), "nothing declared:\n{table}");

    // No key, under the device cap of benzene's plan without a row, to
    // the MiB above: under a MiB is left, and a part of benzene's B.
    let (given, b, (rows, q), heap, _) = host_b("benzene.xyz", None, None);
    assert_eq!((given, rows), (b, q), "benzene, no cap: every row");
    let row = b / q as u64;
    let all_plan =
        plan(MainBus::setup(common::chain("benzene.xyz"), Backing::Dry).unwrap()).unwrap();
    all_plan.budget(&Executor::new(2)).unwrap();
    let base = all_plan.bus().ledger().device_total(0) - b;
    let cap_mib = base.div_ceil(1 << 20) + 1;
    let want = ((cap_mib << 20) - base) / row;
    assert!(0 < want && want < q as u64, "part of B: {want} of {q}");
    let (given, _, (rows, _), heap_cap, table) = host_b("benzene.xyz", None, Some(cap_mib));
    assert_eq!(rows as u64, want);
    assert_eq!(
        (given, heap_cap),
        (want * row, heap),
        "rows short: theirs given back, the rest kept"
    );
    assert!(
        table.contains(&format!(
            "heap of eri: {b} bytes, {}, {given} bytes, {}, given back by its run, the rest \
             kept: device 0's remainder holds {want} of {q} units",
            bytes(b),
            bytes(given)
        )),
        "{table}"
    );
    assert_ne!(steady(&table).unwrap(), total(&table), "{table}");
}

/// `dims`'s `eri` budget on two GPUs with no key, each held to its own
/// device cap, on a host held to `host` bytes: accepted or not, the bytes given back, each GPU's granted
/// rows, and the table.
fn on_two_caps(dims: &Dims, device: [u64; 2], host: u64) -> (bool, u64, Vec<u64>, String) {
    let cap = |bytes: u64| Cap {
        written: Some(bytes),
        used: bytes,
    };
    let caps = Caps {
        device: device.iter().map(|&bytes| cap(bytes)).collect(),
        host: cap(host),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
    let _eri = EriManager::new(
        &dims.eri,
        1,
        2,
        None,
        (0.0, false),
        (0, 0),
        &ledger.budget("eri"),
    );
    let accepted = ledger.finish(&["eri"], &[vec![]]).is_ok();
    let row = (dims.eri.n_col * 8) as u64;
    (
        accepted,
        ledger.given_back("eri"),
        (0..2).map(|gpu| ledger.remainder(gpu) / row).collect(),
        ledger.table(),
    )
}

/// On two GPUs each holds its own share of the rows, so all of B's host
/// bytes are given back only when both hold theirs whole: one GPU a single
/// row short keeps that row's bytes alone, whichever GPU it is. And the host's
/// accept or refuse is the build's peak either way: a host cap a byte
/// under the plan refuses it, given back or not. Dry budgets of benzene's
/// dimensions: no two-card run.
#[test]
fn two_gpus_give_back_the_rows_each_holds() {
    let dims = dims_of("benzene.xyz");
    let (q, row) = (dims.eri.n_aux as u64, (dims.eri.n_col * 8) as u64);
    let shares = [q / 2 + q % 2, q / 2];
    let roomy = 1 << 40;
    // What each GPU holds beside its rows, from a plan with room for all.
    let (ok, given, rows, table) = on_two_caps(&dims, [roomy; 2], roomy);
    assert!(ok && rows == shares, "{rows:?} of {shares:?}");
    assert_eq!(given, q * row, "both whole: all of B\n{table}");
    let host_line = table.lines().find(|l| l.starts_with("host: ")).unwrap();
    println!("{table}");

    // The caps that hold each share exactly: the plan's device totals.
    let whole: Vec<u64> = {
        let caps = Caps {
            device: vec![
                Cap {
                    written: Some(roomy),
                    used: roomy
                };
                2
            ],
            host: Cap {
                written: Some(roomy),
                used: roomy,
            },
        };
        let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
        let _eri = EriManager::new(
            &dims.eri,
            1,
            2,
            None,
            (0.0, false),
            (0, 0),
            &ledger.budget("eri"),
        );
        ledger.finish(&["eri"], &[vec![]]).unwrap();
        (0..2).map(|gpu| ledger.device_total(gpu)).collect()
    };
    let (ok, given, rows, _) = on_two_caps(&dims, [whole[0], whole[1]], roomy);
    assert!(ok && rows == shares && given == q * row, "exactly whole");
    for short in 0..2 {
        let mut device = [whole[0], whole[1]];
        device[short] -= 1;
        let (ok, given, rows, table) = on_two_caps(&dims, device, roomy);
        assert!(ok, "a row short refuses nothing");
        assert_eq!(rows[short], shares[short] - 1, "gpu {short} a row short");
        assert_eq!(rows[1 - short], shares[1 - short], "the other whole");
        assert_eq!(
            given,
            (q - 1) * row,
            "gpu {short} a row short: that row kept"
        );
        assert!(
            table.contains(&format!(
                "given back by its run, the rest kept: device {short}'s remainder holds {} of {} \
                 units",
                shares[short] - 1,
                shares[short]
            )),
            "{table}"
        );
        assert_eq!(
            table.lines().find(|l| l.starts_with("host: ")).unwrap(),
            host_line,
            "the host's sum is the build's"
        );
    }

    // The host cap that holds the plan, to the byte, and one under: the
    // table rounds, so the sum of B and the pinned staging is found by
    // bisection on accept or refuse.
    let host: u64 = {
        let (mut lo, mut hi) = (0u64, roomy);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if on_two_caps(&dims, [roomy; 2], mid).0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };
    assert!(host >= q * row, "the host holds all of B at the build");
    // Both whole, so B is given back, and still refused a byte under.
    assert!(on_two_caps(&dims, [roomy; 2], host).0);
    assert!(
        !on_two_caps(&dims, [roomy; 2], host - 1).0,
        "a byte under the build's peak is refused, B given back or not"
    );
    // And a GPU a row short, a row kept: the same host cap, to the byte.
    let short = [whole[0] - 1, whole[1]];
    assert!(on_two_caps(&dims, short, host).0);
    assert!(!on_two_caps(&dims, short, host - 1).0);
}

/// Water's manager on a dry budget under a written 4 GiB device cap, at
/// `[eri] mem_per_gpu = mem` or unset, with the fp32 copy or without:
/// the rows resident (with the key unset, the whole rows the granted
/// remainder holds, at `unit` bytes a row), the `Output`s' device bytes
/// before the final node, the remainder's bytes, the heap's and the heap
/// given back.
fn fp32_plan(dims: &Dims, mem: Option<u64>, fp32: bool) -> (usize, u64, u64, u64, u64) {
    let cap = Cap {
        written: Some(4 << 30),
        used: 4 << 30,
    };
    let caps = Caps {
        device: vec![cap],
        host: Cap::resolve(None, None, 0),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    let eri = EriManager::new(
        &dims.eri,
        1,
        2,
        mem,
        (0.0, fp32),
        (0, 0),
        &ledger.budget("eri"),
    );
    let outputs = ledger.device_total(0);
    ledger
        .finish(&["eri"], &[vec![]])
        .expect("the cap holds water");
    let unit = (dims.eri.n_col * if fp32 { 12 } else { 8 }) as u64;
    let rows = match mem {
        Some(_) => eri.resident_rows()[0],
        None => (ledger.remainder(0) / unit) as usize,
    };
    (
        rows,
        outputs,
        ledger.remainder(0),
        ledger.heap_total(),
        ledger.given_back("eri"),
    )
}

/// `[eri] fp32_copy` charges the copy at half again B's bytes: water's
/// plan streaming every row (the least `mem_per_gpu`), holding every row
/// (1 GiB), and with the key unset (the remainder of a 4 GiB cap, every
/// row) has 1.5 times the fp64 plan's heap, B's host copy, and of its
/// given-back bytes, and its resident rows 1.5 times the device bytes,
/// the ERI buffer and L unchanged. Without the key, or with it false, the
/// whole table is the same: the plan as it was.
#[test]
fn the_fp32_copy_charges_half_again_b_and_its_resident_rows() {
    let config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let dims = MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    let (q, b64) = (dims.eri.n_aux, (8 * dims.eri.n_aux * dims.eri.n_col) as u64);
    let least = EriStep::least_mem_per_gpu(&dims, 2);
    for (what, mem) in [
        ("streamed", Some(least)),
        ("resident", Some(1 << 30)),
        ("unset", None),
    ] {
        let (off, on) = (fp32_plan(&dims, mem, false), fp32_plan(&dims, mem, true));
        println!("{what}: fp64 {off:?}, with the fp32 copy {on:?}");
        let rows = if what == "streamed" { 0 } else { q };
        assert_eq!((off.0, on.0), (rows, rows), "{what}: the rows resident");
        // The host copy, both precisions.
        assert_eq!((off.3, 2 * on.3), (b64, 3 * b64), "{what}: the heap");
        // The resident rows' bytes on the device: in eri's `Output`s with
        // a limit, beside the same buffer and L; the granted remainder
        // without one.
        let (r64, r32) = match mem {
            Some(_) => (b64 * rows as u64 / q as u64, on.1 - off.1),
            None => (off.2, on.2 - off.2),
        };
        assert_eq!(r64, b64 * rows as u64 / q as u64, "{what}: the f64 rows");
        assert_eq!(2 * r32, r64, "{what}: the f32 rows, half again");
        // Given back: the resident rows' host bytes, of both slabs.
        assert_eq!((off.4, 2 * on.4), (r64, 3 * r64), "{what}: given back");
    }
    // The key absent and false: the same table, row for row (its caps'
    // rows aside, which read the machine).
    let table = |fp32: Option<bool>| {
        let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        if let Some(on) = fp32 {
            config.eri.as_mut().unwrap().fp32_copy = on;
        }
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let ledger = plan.bus().ledger();
        let rows: Vec<String> = (ledger.table().lines())
            .filter(|l| !l.contains(" against "))
            .map(str::to_owned)
            .collect();
        (rows, ledger.device_total(0), ledger.heap_total())
    };
    let absent = table(None);
    assert_eq!(absent, table(Some(false)));
    assert_ne!(absent, table(Some(true)));
}
