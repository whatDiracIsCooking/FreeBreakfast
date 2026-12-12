//! The ERI step's budget with no device (tier 3): `[eri] mem_per_gpu` one
//! byte under the least that holds a batch is refused at setup, naming the
//! key, its value and the bytes needed, and the least itself is accepted; a
//! ring of neither 1 nor 2 is refused; the budget at the default `[eri]
//! schwarz_threshold` is the budget at 0, and a threshold under 0 or not a
//! number is refused; the resident rows of B are charged to `eri`'s
//! device column; no plan the 2 GiB default accepted is refused or left
//! fewer rows with the key unset; on one GPU `eri`'s heap is the rows of B
//! that stream; and `[eri] fp32_copy` absent or false leaves the plan as it
//! was. The manager's own budget on dry ledgers (the rows resident on two
//! 40 GiB cards, the host cap of the streamed rows, the fp32 copy's
//! charge, the rows given back on two GPUs) is fb-integrals'
//! (`tests/host/eri_host.rs`). With B on disk (`[eri] write` or `load`)
//! the slab is whole: `eri`'s heap is all of B on one GPU and two, every
//! row and none resident, nothing given back; and a load's `b.npy` is
//! checked at setup, `[n_aux, n_col]` at any `schwarz_threshold`, missing
//! or of the wrong shape a config error. A set limit that holds a
//! batch but is a byte under a planned call's least, the most the plan hands
//! the manager, is refused by `eri`'s budget, `Unsupported` naming the key,
//! its value and the bytes, and that least plans: the DF-MP2 gradient's
//! three-center derivatives and the DF-MP2 Hessian's cross terms, on water.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own ledger, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, bytes};
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{DEFAULT_MEM_PER_GPU, Dims, EriManager, EriStep, MainBus, plan};

/// Water's plan with `[eri]` given `mem_per_gpu` and `ring`, set up and
/// budgeted dry.
fn budget(mem_per_gpu: u64, ring: usize) -> fb_core::error_handling::Status {
    let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let eri = config.options_mut::<EriStep>();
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
        let eri = config.options_mut::<EriStep>();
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
        config.options_mut::<EriStep>().mem_per_gpu = Some(mem);
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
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
        config.options_mut::<EriStep>().schwarz_threshold = t;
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

/// `xyz`'s dimensions in cc-pVDZ / cc-pVDZ-JKFIT, counted with no device.
fn dims_of(xyz: &str) -> Dims {
    let config = common::config(xyz, "cc-pvdz", Some("cc-pvdz-jkfit"));
    MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone()
}

/// gly10's whole chain with `[eri] mem_per_gpu` as given, on one GPU held
/// to a device cap of `cap_mib`, budgeted dry: accepted or not, and then
/// the GPU's resident rows and its device total.
fn gly10_chain(mem_per_gpu: Option<u64>, cap_mib: Option<u64>) -> Option<(usize, u64)> {
    let mut config = common::chain("gly10.xyz");
    config.options_mut::<EriStep>().mem_per_gpu = mem_per_gpu;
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
    let eri = eri.fitted().unwrap();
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
/// cap of `cap_mib`, with the fp32 copy or without: the heap bytes `eri`'s
/// run gives back, a row's bytes in the precisions held, the GPU's
/// resident rows of B's, the budgeted heap and the table.
fn host_b(
    xyz: &str,
    mem_per_gpu: Option<u64>,
    cap_mib: Option<u64>,
    fp32: bool,
) -> (u64, u64, (usize, usize), u64, String) {
    let mut config = common::chain(xyz);
    let eri = config.options_mut::<EriStep>();
    (eri.mem_per_gpu, eri.fp32_copy) = (mem_per_gpu, fp32);
    config.resources.device_cap_mib = cap_mib;
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    plan.budget(&Executor::new(2)).unwrap();
    let (ledger, eri) = (plan.bus().ledger(), plan.output(EriStep));
    let eri = eri.fitted().unwrap();
    let row = (eri.n_col() * if fp32 { 12 } else { 8 }) as u64;
    let rows = match mem_per_gpu {
        Some(_) => eri.resident_rows()[0],
        None => (ledger.remainder(0) / row) as usize,
    };
    (
        ledger.given_back("eri"),
        row,
        (rows, eri.n_aux()),
        ledger.heap_total(),
        ledger.table(),
    )
}

/// On one GPU `eri`'s heap is the rows that stream, in both precisions
/// with the fp32 copy, and nothing is given back: every row resident (a
/// limit that holds B, or no key and no cap), none (the least limit), and
/// part (no key, under a cap that leaves part of benzene's B). The table
/// says how many rows the device holds, and the rest of the plan's heap
/// is the same in all of them.
#[test]
fn on_one_gpu_eris_heap_is_the_rows_that_stream() {
    let dims = dims_of("h2o.xyz");
    let least = EriStep::least_mem_per_gpu(&dims, 2);
    // Benzene's device cap that leaves part of its B: the plan's device
    // total without a row, to the MiB above, and a MiB more.
    let base = |fp32: bool| {
        let (_, row, (rows, q), ..) = host_b("benzene.xyz", None, None, fp32);
        assert_eq!(rows, q, "benzene, no cap: every row");
        let mut config = common::chain("benzene.xyz");
        config.options_mut::<EriStep>().fp32_copy = fp32;
        let all = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        all.budget(&Executor::new(2)).unwrap();
        all.bus().ledger().device_total(0) - q as u64 * row
    };
    for fp32 in [false, true] {
        let mut rest = Vec::new();
        let cap_mib = base(fp32).div_ceil(1 << 20) + 1;
        for (what, xyz, mem, cap) in [
            ("a limit holding B", "h2o.xyz", Some(1 << 30), None),
            ("no key, no cap", "h2o.xyz", None, None),
            ("the least limit", "h2o.xyz", Some(least), None),
            (
                "no key, a cap leaving part",
                "benzene.xyz",
                None,
                Some(cap_mib),
            ),
        ] {
            let (given, row, (rows, q), heap, table) = host_b(xyz, mem, cap, fp32);
            let held = (q - rows) as u64 * row;
            println!("{what}, fp32 {fp32}: {rows} of {q} rows resident, eri's heap {held}");
            match what {
                "the least limit" => assert_eq!(rows, 0, "{what}: no row"),
                "no key, a cap leaving part" => assert!(0 < rows && rows < q, "{what}"),
                _ => assert_eq!(rows, q, "{what}: every row"),
            }
            assert_eq!(given, 0, "{what}: nothing given back\n{table}");
            // A line per slab, each element's bytes: B's, and its copy's.
            let n_col = (row / if fp32 { 12 } else { 8 }) as usize;
            for size in if fp32 { &[8, 4][..] } else { &[8][..] } {
                let slab = (size * q * n_col) as u64;
                let held = (size * (q - rows) * n_col) as u64;
                assert!(
                    table.contains(&format!(
                        "heap of eri: {held} bytes, {}, held of a slab of {slab}, its first \
                         {rows} rows on a device",
                        bytes(held)
                    )),
                    "{what}, {size}-byte elements:\n{table}"
                );
            }
            assert!(
                !table.contains("given back by its body"),
                "{what}:\n{table}"
            );
            rest.push((xyz, heap - held));
        }
        // The rest of the plan's heap: B's host copy is all that moved.
        assert_eq!(rest[0].1, rest[1].1, "fp32 {fp32}");
        assert_eq!(rest[0].1, rest[2].1, "fp32 {fp32}");
    }
}

/// `[eri] fp32_copy` absent or false leaves the plan as it was: the whole
/// table the same, row for row (its caps' rows aside, which read the
/// machine), and true changes it. What the copy charges is fb-integrals'
/// (`tests/host/eri_host.rs`, `the_fp32_copy_charges_half_again_b_and_its_resident_rows`).
#[test]
fn the_fp32_copy_absent_or_false_is_the_plan_as_it_was() {
    let table = |fp32: Option<bool>| {
        let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        if let Some(on) = fp32 {
            config.options_mut::<EriStep>().fp32_copy = on;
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

/// `xyz`'s chain on `gpus` logical GPUs of one card, dry, at
/// `mem_per_gpu`, with the fp32 copy or without, `[eri]`'s further keys
/// `keys` and `input` given: the budgeted heap, the bytes `eri`'s run gives
/// back, and a row of B's bytes in the precisions held with each GPU's
/// resident rows.
fn heap_of(
    gpus: usize,
    mem_per_gpu: Option<u64>,
    fp32: bool,
    keys: (Option<bool>, bool),
    input: Option<&std::path::Path>,
) -> fb_core::error_handling::Result<(u64, u64, u64, Vec<usize>)> {
    let mut config = common::chain("h2o.xyz");
    let eri = config.options_mut::<EriStep>();
    (eri.mem_per_gpu, eri.fp32_copy) = (mem_per_gpu, fp32);
    (eri.write, eri.load) = keys;
    config.resources.devices = vec![0; gpus];
    config.input = input.map(std::path::Path::to_owned);
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&Executor::new(2))?;
    let (ledger, eri) = (plan.bus().ledger(), plan.output(EriStep));
    let eri = eri.fitted().unwrap();
    let row = (eri.n_col() * if fp32 { 12 } else { 8 }) as u64;
    let rows = match mem_per_gpu {
        Some(_) => eri.resident_rows().to_vec(),
        None => (0..gpus)
            .map(|g| (ledger.remainder(g) / row) as usize)
            .collect(),
    };
    Ok((ledger.heap_total(), ledger.given_back("eri"), row, rows))
}

/// With B on disk, `[eri] write = true` or `load = true`, `eri`'s slab is
/// whole ("The whole slab", on `EriManager`), and nothing of it is given
/// back. On one GPU the plan's heap is the plan without the keys' plus
/// its resident rows' bytes, which that plan never charges; on two the
/// heap is that plan's, which charges all of B and gives the resident
/// rows' bytes back, and now gives none. On one GPU and two, with every row
/// resident (no key, and a limit holding B) and none (the least limit),
/// with the fp32 copy and without. Without the keys the budget is the one
/// `on_one_gpu_eris_heap_is_the_rows_that_stream` and the two-GPU tests
/// pin, unchanged.
#[test]
fn with_b_on_disk_eris_slab_is_whole() {
    let input = common::fresh_output("eri_host_whole");
    std::fs::create_dir(&input).unwrap();
    let dims = dims_of("h2o.xyz");
    let (q, n_col) = (dims.eri.n_aux, dims.eri.n_col);
    fb_io::npy::write_npy_c(&input.join("b.npy"), &[q, n_col], &vec![0.0; q * n_col]).unwrap();
    let least = EriStep::least_mem_per_gpu(&dims, 2);
    for gpus in [1, 2] {
        for fp32 in [false, true] {
            for (what, mem) in [
                ("no key", None),
                ("a limit holding B", Some(1 << 30)),
                ("the least limit", Some(least)),
            ] {
                let (heap, given, row, rows) =
                    heap_of(gpus, mem, fp32, (None, false), None).unwrap();
                let resident = rows.iter().sum::<usize>() as u64 * row;
                // What the plan without the keys leaves off the host: rows
                // never charged on one GPU, rows given back on two.
                let (off, charged) = if gpus == 1 {
                    (resident, resident)
                } else {
                    (given, 0)
                };
                for keys in [(Some(true), false), (Some(false), true)] {
                    let at = keys.1.then_some(input.as_path());
                    let (whole, given_whole, ..) = heap_of(gpus, mem, fp32, keys, at).unwrap();
                    println!(
                        "{gpus} GPU(s), {what}, fp32 {fp32}, {keys:?}: heap {whole}, without the \
                         keys {heap} with {off} off the host"
                    );
                    assert_eq!(
                        given_whole, 0,
                        "{gpus}, {what}, {fp32}, {keys:?}: nothing given back"
                    );
                    assert_eq!(
                        whole,
                        heap + charged,
                        "{gpus}, {what}, {fp32}, {keys:?}: all of B"
                    );
                }
                if mem == Some(least) {
                    assert!(rows.iter().all(|&r| r == 0), "{what}: no row resident");
                    assert_eq!(off, 0, "{what}: all of B on the host already");
                } else {
                    assert_eq!(rows.iter().sum::<usize>(), q, "{what}: every row resident");
                    assert!(off > 0, "{what}: the plan without the keys leaves rows off");
                }
            }
        }
    }
    std::fs::remove_dir_all(&input).unwrap();
}

/// A load's `b.npy` is checked at setup, under a dry budget, against
/// `[n_aux, n_col]`, the unscreened pair columns: accepted at
/// `schwarz_threshold` 0 and at the default; missing, and one row longer,
/// each a config error naming `[eri]`, not a panic.
#[test]
fn a_loads_b_npy_is_the_two_bases_shape_at_any_threshold() {
    let input = common::fresh_output("eri_host_load_shape");
    std::fs::create_dir(&input).unwrap();
    let dims = dims_of("h2o.xyz");
    let (q, n_col) = (dims.eri.n_aux, dims.eri.n_col);
    let load = |threshold: Option<f64>| {
        let mut config = common::chain("h2o.xyz");
        let eri = config.options_mut::<EriStep>();
        eri.load = true;
        if let Some(t) = threshold {
            eri.schwarz_threshold = t;
        }
        config.input = Some(input.clone());
        fb_steps::run(config, Backing::Dry).map(|_| ())
    };
    let refused = |why: &str| {
        let error = load(None).expect_err(why);
        assert_eq!(
            error.kind,
            ErrorKind::InvalidConfig,
            "{why}: {}",
            error.message
        );
        assert!(
            error.message.starts_with("[eri] load = true") && error.message.contains("b.npy"),
            "{why}: {}",
            error.message
        );
    };
    refused("b.npy missing");
    let b = input.join("b.npy");
    fb_io::npy::write_npy_c(&b, &[q + 1, n_col], &vec![0.0; (q + 1) * n_col]).unwrap();
    refused("b.npy one row longer");
    fb_io::npy::write_npy_c(&b, &[q, n_col], &vec![0.0; q * n_col]).unwrap();
    for threshold in [Some(0.0), None] {
        load(threshold).unwrap_or_else(|e| panic!("{threshold:?}: {}", e.message));
    }
    std::fs::remove_dir_all(&input).unwrap();
}

/// The run the TOML tables `request` ask for over `xyz` in cc-pVDZ /
/// cc-pVDZ-JKFIT, `[eri]` at `ring` and `mem_per_gpu`, `tables` after
/// it, on a dry budget.
fn dry_run(
    (request, xyz): (&str, &str),
    (ring, mem_per_gpu): (usize, u64),
    tables: &str,
) -> fb_core::error_handling::Result<fb_steps::Run> {
    let text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\nring = {ring}\nmem_per_gpu = \
         {mem_per_gpu}\n{request}{tables}"
    );
    let mut config = fb_steps::Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    fb_steps::run(config, Backing::Dry)
}

/// A planned call's least device bytes `least`, the most of the plan's,
/// over the least that holds one batch at `ring`: `[eri] mem_per_gpu` a
/// byte under it is refused by `eri`'s budget, `Unsupported` naming the
/// key, its value and the bytes, and the least itself plans.
fn a_byte_under_is_refused(case: (&str, &str), ring: usize, tables: &str, least: usize) {
    let (request, xyz) = case;
    let dims = MainBus::setup(
        common::config(xyz, "cc-pvdz", Some("cc-pvdz-jkfit")),
        Backing::Dry,
    )
    .unwrap()
    .shared()
    .dims
    .clone();
    let least = least as u64;
    assert!(
        EriStep::least_mem_per_gpu(&dims, ring) < least,
        "{case:?}: setup's refusal"
    );
    let error = dry_run(case, (ring, least - 1), tables)
        .err()
        .unwrap_or_else(|| panic!("{request} over {xyz} a byte under {least}"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let named = format!("[eri] mem_per_gpu = {}: the plan's calls", least - 1);
    assert!(error.message.contains(&named), "{}", error.message);
    assert!(
        error.message.contains(&format!("take {least} bytes")),
        "{}",
        error.message
    );
    dry_run(case, (ring, least), tables)
        .unwrap_or_else(|e| panic!("{request} over {xyz} at {least}: {}", e.message));
}

// The plan's other calls of the manager (the orbital-block transform, the
// Lagrangian's passes, the fitted Coulomb vector, the fit, the MO store and
// the explicit orbital Hessian) take fewer device bytes at their least than
// the J/K pass at one aux row, setup's least, on water and benzene in
// cc-pVDZ and water in cc-pVTZ at either ring: no limit setup accepts is
// under theirs, and a Hessian's own atom batch is sized within the limit.

/// The DF-MP2 gradient's pass two of the three-center derivatives
/// (`EriManager::three_center_least`, at k = `n_mo` and two Coulomb pairs
/// on one GPU), water's largest call at a ring of one.
#[test]
fn a_limit_under_the_three_center_derivatives_least_is_refused_by_eri() {
    let config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let bus = MainBus::setup(config, Backing::Dry).unwrap();
    let (d, aux) = (&bus.shared().dims, bus.shared().aux.as_ref().unwrap());
    let least = EriManager::three_center_least(&d.eri, aux, (d.n_beta, d.n_ao), 2, 1).0;
    a_byte_under_is_refused(("[mp2]\n[gradient]\n", "h2o.xyz"), 1, "", least);
}

/// `[mp2]` with `[hessian]` on water: `[eri] mem_per_gpu` a byte
/// under the least of every call of its plan (the gradient's chain's,
/// `hessian_response`'s and the three parts', the DF-MP2 Hessian's cross
/// terms' `EriManager::hessian_least` at a column a side among them) is
/// refused, `Unsupported` naming the key and its value, and the least
/// itself is accepted: the fold holds every call the plan makes.
/// Since the derivative J/K at P's least is a block of one column a factor
/// (#2746), the largest is `hessian_response`'s batch of one atom, whose
/// own budget refuses the byte under before `eri`'s does.
#[test]
fn a_limit_under_the_mp2_hessians_least_is_refused() {
    let text = "[mp2]\n[hessian]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
                \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
    let config = fb_steps::Config::parse(text, &common::geometry("")).unwrap();
    let least = common::mp2_hessian_least_eri(&config, 1);
    let case = ("[mp2]\n[hessian]\n", "h2o.xyz");
    let error = dry_run(case, (2, least - 1), "")
        .err()
        .expect("a byte under is refused");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let named = format!("[eri] mem_per_gpu = {}:", least - 1);
    assert!(error.message.contains(&named), "{}", error.message);
    dry_run(case, (2, least), "")
        .unwrap_or_else(|e| panic!("mp2_hessian over h2o.xyz at {least}: {}", e.message));
}
