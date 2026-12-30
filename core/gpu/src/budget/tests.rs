//! The device-free tests: the ledger on the plain heap ([`Backing::Host`]),
//! with the steps' budget calls made directly, since the step DAG is not in
//! this module.
//!
//! Five fake steps: `a`; `b` and `c`, which read `a`; `d`, which reads
//! `b` and `c`; and `e`, which reads nothing and so is ordered against no
//! one. Each owns 1 MiB of device `Output` and declares device scratch of
//! 4, 3, 2, 6 and 1 MiB, and no lock: the holders of one lock overlap in
//! scratch, so a lock the five took would order every pair.

#![expect(
    clippy::float_cmp,
    clippy::let_underscore_must_use,
    reason = "a test module"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

use fb_core::error_handling::{ErrorKind, Status};

use super::*;

const MIB: u64 = 1 << 20;
const N: usize = 5;
const NAMES: [&str; N] = ["a", "b", "c", "d", "e"];
const PREDS: [&[usize]; N] = [&[], &[0], &[0], &[1, 2], &[]];
const SCRATCH: [u64; N] = [4 * MIB, 3 * MIB, 2 * MIB, 6 * MIB, MIB];
const ROOMY: u64 = 1 << 40;

fn cap(used: u64) -> Cap {
    Cap {
        written: Some(used),
        used,
        reading: None,
    }
}

fn ledger(device_cap: u64, host_cap: u64) -> Ledger {
    Ledger::new(
        Caps {
            device: vec![cap(device_cap)],
            host: cap(host_cap),
        },
        Backing::Host,
        vec![0],
        false,
    )
}

/// Step `i`'s `mem_budget`: its device `Output`, its heap and its scratch.
fn budget_step(ledger: &Ledger, i: usize, heap: u64) -> (DeviceBuf<f64>, HeapBuf<f64>) {
    let budget = ledger.budget(NAMES[i]);
    let mut layout = Layout::new();
    let _ = layout.span::<f64>(SCRATCH[i] as usize / 8);
    budget.scratch(0, Kind::Device, layout.bytes());
    (
        budget.device(0, MIB as usize / 8),
        budget.heap(heap as usize / 8),
    )
}

/// Budget every step in `order`, then finish over the steps named
/// in `names_order`: the DAG's own order, which the offsets must not
/// depend on either.
fn run(ledger: &Ledger, order: &[usize], names_order: &[usize]) -> Status {
    let outputs: Vec<_> = order.iter().map(|&i| budget_step(ledger, i, 0)).collect();
    let names: Vec<&'static str> = names_order.iter().map(|&i| NAMES[i]).collect();
    let preds: Vec<Vec<usize>> = names_order
        .iter()
        .map(|&i| {
            PREDS[i]
                .iter()
                .map(|p| names_order.iter().position(|q| q == p).unwrap())
                .collect()
        })
        .collect();
    let status = ledger.finish(&names, &preds);
    drop(outputs);
    status
}

/// Every permutation of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    for p in permutations(n - 1) {
        for at in 0..=p.len() {
            let mut q = p.clone();
            q.insert(at, n - 1);
            out.push(q);
        }
    }
    out
}

#[test]
fn bytes_are_printed_in_binary_units() {
    assert_eq!(bytes(512), "512 B");
    assert_eq!(bytes(1536), "1.50 KiB");
    assert_eq!(bytes(3 << 30), "3.00 GiB");
    assert_eq!(bytes(u64::MAX), "none");
}

#[test]
fn a_cap_is_clamped_to_the_reading() {
    let gib = 1u64 << 30;
    // Defaulted: the reading less the margin.
    assert_eq!(Cap::resolve(None, Some(10 * gib), gib).used, 9 * gib);
    // Explicit and within the machine: as written.
    assert_eq!(
        Cap::resolve(Some(4 * gib), Some(10 * gib), gib).used,
        4 * gib
    );
    // Explicit and past it: the reading itself, no margin taken.
    assert_eq!(
        Cap::resolve(Some(64 * gib), Some(10 * gib), gib).used,
        10 * gib
    );
    // No reading: as written, or none.
    assert_eq!(Cap::resolve(Some(gib), None, gib).used, gib);
    assert_eq!(Cap::resolve(None, None, gib).used, u64::MAX);
    // The 4 GiB floor up to an 80 GiB card, 5% past it.
    assert_eq!(device_margin(10 * gib), 4 * gib);
    assert_eq!(device_margin(48 * gib), 4 * gib);
    assert_eq!(device_margin(80 * gib), 4 * gib);
    assert_eq!(device_margin(100 * gib), 5 * gib);
    assert_eq!(host_margin(8 * gib), gib);
    assert_eq!(host_margin(64 * gib), 64 * gib / 20);
}

#[test]
fn a_host_cap_past_the_machine_is_clamped_and_the_table_prints_both() {
    let written = 1u64 << 50;
    let caps = Caps::read(&[], &[], Some(written), Backing::Host).unwrap();
    let reading = host_available().unwrap();
    // The host moves between two readings; the clamp is to the first.
    assert!(caps.host.used < written && caps.host.used > 0);
    assert!(
        caps.host.used.abs_diff(reading) < reading / 10,
        "{} against {reading}",
        caps.host.used
    );
    assert_eq!(caps.host.written, Some(written));
    let ledger = Ledger::new(caps.clone(), Backing::Host, vec![], false);
    ledger.finish(&[], &[]).unwrap();
    let line = format!(
        "against {} used ({} as written)",
        bytes(caps.host.used),
        bytes(written)
    );
    assert!(ledger.table().contains(&line), "{}", ledger.table());
}

#[test]
fn a_cgroup_limit_bounds_the_host_reading() {
    let dir = std::env::temp_dir().join(format!("fb-budget-cgroup-{}", std::process::id()));
    let leaf = dir.join("a/b");
    std::fs::create_dir_all(&leaf).unwrap();
    std::fs::write(dir.join("a/memory.max"), "1048576\n").unwrap();
    std::fs::write(dir.join("a/memory.current"), "262144\n").unwrap();
    std::fs::write(leaf.join("memory.max"), "max\n").unwrap();
    std::fs::write(leaf.join("memory.current"), "4096\n").unwrap();
    let meminfo = "MemTotal: 100 kB\nMemAvailable:    8192 kB\n";
    assert_eq!(
        host::available_under(meminfo, &dir, Some("0::/a/b\n")).unwrap(),
        1_048_576 - 262_144
    );
    assert_eq!(
        host::available_under(meminfo, &dir, None).unwrap(),
        8192 * 1024
    );
    assert!(host::available_under("MemTotal: 1 kB\n", &dir, None).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_fake_graph_packs_to_its_lower_bound() {
    let ledger = ledger(ROOMY, ROOMY);
    run(&ledger, &[0, 1, 2, 3, 4], &[0, 1, 2, 3, 4]).unwrap();
    // a, then d, lie on one path and overlap from offset 0; b and c are
    // unordered with each other; e is unordered with everyone. The
    // heaviest antichain is {d, e} = 7 MiB, and {b, c, e} = 6.
    let at = |step: &str| {
        let r = ledger
            .regions()
            .into_iter()
            .find(|r| r.step == step)
            .unwrap();
        (r.offset, r.bytes)
    };
    assert_eq!(at("d"), (0, 6 * MIB));
    assert_eq!(at("a"), (0, 4 * MIB));
    assert_eq!(at("e"), (6 * MIB, MIB));
    // The outputs are a sum, the scratch the packed peak (the bound, 7 MiB),
    // and the fixed BLAS-handle workspace is on top.
    assert_eq!(
        ledger.device_total(0),
        5 * MIB + 7 * MIB + crate::device::HANDLE_WORKSPACE_BYTES as u64
    );
}

#[test]
fn the_holders_of_one_lock_overlap_in_scratch_and_no_one_else_does() {
    // The fake graph, b and c declaring the manager's lock, as steps that
    // call the ERI manager do, and d and e gpu0's. Unordered by the DAG, b
    // and c overlap from offset 0, and e overlaps d's bytes. The lock orders
    // its holders and nothing they reach: e stays clear of a, b and c,
    // which reach d.
    let locked_ledger = ledger(ROOMY, ROOMY);
    let outputs: Vec<_> = (0..N).map(|i| budget_step(&locked_ledger, i, 0)).collect();
    for i in [1, 2] {
        locked_ledger
            .budget(NAMES[i])
            .locks([LockId::Manager(ManagerId::Eri)]);
    }
    for i in [3, 4] {
        locked_ledger
            .budget(NAMES[i])
            .locks([LockId::Gpu(0), LockId::Gpu(0)]);
    }
    let preds: Vec<Vec<usize>> = PREDS.iter().map(|p| p.to_vec()).collect();
    locked_ledger.finish(&NAMES, &preds).unwrap();
    drop(outputs);
    let at = |step: &str| {
        let r = locked_ledger
            .regions()
            .into_iter()
            .find(|r| r.step == step)
            .unwrap();
        (r.offset, r.bytes)
    };
    assert_eq!(at("b"), (0, 3 * MIB));
    assert_eq!(at("c"), (0, 2 * MIB), "c overlaps b's bytes under the lock");
    assert_eq!(
        at("e"),
        (4 * MIB, MIB),
        "e overlaps d's bytes under gpu0's lock, clear of a's"
    );
    assert_eq!(
        locked_ledger.locks_of("b"),
        [LockId::Manager(ManagerId::Eri)]
    );
    assert_eq!(
        locked_ledger.locks_of("d"),
        [LockId::Gpu(0)],
        "a lock declared twice is held once"
    );
    // Without the locks, c is packed clear of b and e clear of d.
    let apart = ledger(ROOMY, ROOMY);
    run(&apart, &[0, 1, 2, 3, 4], &[0, 1, 2, 3, 4]).unwrap();
    let offset = |step: &str| {
        apart
            .regions()
            .into_iter()
            .find(|r| r.step == step)
            .unwrap()
            .offset
    };
    assert_eq!(offset("c"), 3 * MIB);
    assert_eq!(offset("e"), 6 * MIB);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted, 242 whole plans of 1 MiB host buffers"
)]
fn accept_refuse_and_the_offsets_are_the_same_under_any_budget_order() {
    // Outputs 5 MiB, packed scratch 7, workspace 128: 140 MiB in all.
    let need = 140 * MIB;
    let reference = {
        let ledger = ledger(need, ROOMY);
        run(&ledger, &[0, 1, 2, 3, 4], &[0, 1, 2, 3, 4]).unwrap();
        (ledger.regions(), ledger.table())
    };
    let refusal = {
        let ledger = ledger(need - 1, ROOMY);
        run(&ledger, &[0, 1, 2, 3, 4], &[0, 1, 2, 3, 4])
            .unwrap_err()
            .message
    };
    let orders = permutations(N);
    assert_eq!(orders.len(), 120);
    for (k, order) in orders.iter().enumerate() {
        // The DAG's own order moves too, a different permutation each time.
        let names = &orders[(k * 7 + 3) % orders.len()];
        let accepted = ledger(need, ROOMY);
        run(&accepted, order, names).expect("a plan at its cap is accepted");
        assert_eq!(accepted.device_total(0), need);
        assert_eq!(accepted.regions(), reference.0, "order {order:?}");
        assert_eq!(accepted.table(), reference.1, "order {order:?}");

        let refused = ledger(need - 1, ROOMY);
        let error = run(&refused, order, names).expect_err("a plan one byte over is refused");
        assert_eq!(error.kind, ErrorKind::Allocation);
        assert_eq!(error.message, refusal, "order {order:?}");
    }
    // The whole table, not whichever step crossed the line: every step's
    // line, the packed scratch, its lower bound, the workspace, the totals.
    for line in [
        "a ",
        "b ",
        "c ",
        "d ",
        "e ",
        "scratch (packed)",
        "lower bound",
        "blas workspace",
        "total",
        "cap used",
    ] {
        assert!(
            refusal
                .lines()
                .any(|l| l.starts_with(line) || l.trim_start().starts_with(line)),
            "the refusal lacks '{line}':\n{refusal}"
        );
    }
    assert!(refusal.contains("memory budget: REFUSED"), "{refusal}");
}

#[test]
fn over_the_cap_is_a_refusal_with_the_table_not_a_panic() {
    // Over at the first step's charge: every later charge is counted and
    // allocates nothing, and finish refuses.
    let ledger = ledger(MIB / 2, ROOMY);
    let (device, _) = budget_step(&ledger, 0, 0);
    assert!(ledger.over());
    assert_eq!(crate::device::DeviceSlice::len(&device), 0);
    let error = ledger.finish(&["a"], &[vec![]]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Allocation);
    assert!(error.message.contains("REFUSED"), "{error}");
    assert!(error.message.contains("\na "), "{error}");
    assert_eq!(ledger.allocations(), 0);
}

#[test]
fn a_heap_buffer_cannot_grow_and_an_over_cap_one_is_never_touched() {
    let ledger = ledger(ROOMY, ROOMY);
    let (_, heap) = budget_step(&ledger, 0, MIB);
    // A boxed slice: a length and no capacity, no push, no reserve.
    let heap: &[f64] = &heap;
    assert_eq!(heap.len(), MIB as usize / 8);
    assert_eq!(ledger.heap_total(), MIB);

    // The touch writes each page's first element and reads none: what it
    // writes is the element's own value, a default that is not zero too.
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct Seven(u64);
    impl Default for Seven {
        fn default() -> Self {
            Self(7)
        }
    }
    let sevens = ledger.budget("b").heap::<Seven>(3 * 4096 / 8 + 1);
    assert!(sevens.iter().all(|&s| s == Seven(7)));
    let zeros = ledger.budget("c").heap::<f64>(3 * 4096 / 8 + 1);
    assert!(zeros.iter().all(|&z| z.to_bits() == 0));

    // The host cap is checked at the call, before the buffer exists: one
    // past the cap is charged, flagged, and never allocated.
    let refused = self::ledger(ROOMY, MIB - 1);
    let (_, heap) = budget_step(&refused, 0, MIB);
    assert_eq!(heap.len(), 0, "never made, never touched");
    assert_eq!(refused.heap_total(), MIB, "and still counted");
    assert!(refused.over());
}

#[test]
fn a_lease_carves_its_region_and_keeps_tenants_apart() {
    let ledger = ledger(ROOMY, ROOMY);
    let mut layout = Layout::new();
    let first = layout.span::<f64>(3);
    let second = layout.span::<i32>(5);
    assert_eq!(layout.bytes(), 64 + 20, "each tenant on a 64-byte boundary");
    ledger.budget("a").scratch(0, Kind::Pinned, layout.bytes());
    ledger.budget("a").scratch(0, Kind::Device, 8);
    ledger.finish(&["a"], &[vec![]]).unwrap();

    let lease = ledger.lease("a");
    assert_eq!(
        lease.bytes(0, Kind::Pinned),
        256,
        "rounded to the alignment"
    );
    let mut f = lease.pinned(0, first);
    let mut i = lease.pinned(0, second);
    f.fill(1.5);
    i.fill(-2);
    assert_eq!((&f[..], &i[..]), (&[1.5; 3][..], &[-2; 5][..]));
    let mut device = lease.device(0, Layout::new().span::<f64>(1));
    device.host().expect("host-backed")[0] = 4.0;
    assert_eq!(crate::device::DeviceSlice::len(&device), 1);
}

#[test]
#[should_panic(expected = "which meet the tenant already carved")]
fn two_layouts_cannot_carve_one_tenant_twice() {
    let ledger = ledger(ROOMY, ROOMY);
    ledger.budget("a").scratch(0, Kind::Pinned, 64);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    let lease = ledger.lease("a");
    let _first = lease.pinned(0, Layout::new().span::<f64>(4));
    let _again = lease.pinned(0, Layout::new().span::<f64>(4));
}

#[test]
#[should_panic(expected = "already holds a lease")]
fn a_step_holds_one_lease_at_a_time() {
    let ledger = ledger(ROOMY, ROOMY);
    ledger.budget("a").scratch(0, Kind::Pinned, 64);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    let first = ledger.lease("a");
    drop(ledger.lease("b"));
    drop(first);
    let _again = ledger.lease("a");
    let _twice = ledger.lease("a");
}

#[test]
#[should_panic(expected = "a run carves what its mem_budget declared")]
fn a_run_that_carves_past_its_declaration_is_stopped() {
    let ledger = ledger(ROOMY, ROOMY);
    ledger.budget("a").scratch(0, Kind::Pinned, 256);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    let lease = ledger.lease("a");
    let _ = lease.pinned(0, Layout::new().span::<f64>(33));
}

#[test]
fn the_test_fill_is_nan_and_without_it_contents_stay() {
    let ledger = ledger(ROOMY, ROOMY);
    ledger.budget("a").scratch(0, Kind::Pinned, 64);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    {
        let lease = ledger.lease("a");
        lease.pinned(0, Layout::new().span::<f64>(8)).fill(5.0);
    }
    {
        // No fill: what the run before left, the contents undefined, not
        // cleared.
        let lease = ledger.lease("a");
        assert!(
            lease
                .pinned(0, Layout::new().span::<f64>(8))
                .iter()
                .all(|&x| x == 5.0)
        );
    }
    let mut lease = ledger.lease("a");
    lease.fill_host();
    assert!(
        lease
            .pinned(0, Layout::new().span::<f64>(8))
            .iter()
            .all(|x| x.is_nan())
    );
}

#[test]
fn a_refusal_on_a_defaulted_device_cap_prints_the_cards_reading() {
    const GIB: u64 = 1 << 30;
    let refusal = |device: Cap| {
        let caps = Caps {
            device: vec![device],
            host: cap(ROOMY),
        };
        let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
        let _ = ledger.budget("a").device::<f64>(0, 2 * GIB as usize / 8);
        ledger.finish(&["a"], &[vec![]]).unwrap_err().message
    };
    // A 10 GiB card with 4.8 GiB of it held by another tenant.
    let defaulted = refusal(Cap::resolve(None, Some(26 * GIB / 5), 4 * GIB));
    let cells = |name: &str| {
        let line = defaulted.lines().find(|l| l.starts_with(name));
        line.map(|l| {
            l[name.len()..]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
    };
    assert_eq!(cells("cap used").as_deref(), Some("1.20 GiB - -"));
    assert_eq!(cells("  card free").as_deref(), Some("5.20 GiB - -"));
    assert_eq!(cells("  margin taken").as_deref(), Some("4.00 GiB - -"));
    // A written cap is the user's: no reading beside it, read or not.
    for written in [
        Cap::resolve(Some(GIB), Some(26 * GIB / 5), 4 * GIB),
        cap(GIB),
    ] {
        let explicit = refusal(written);
        assert!(explicit.contains("memory budget: REFUSED"), "{explicit}");
        assert!(!explicit.contains("card free"), "{explicit}");
        assert!(!explicit.contains("margin taken"), "{explicit}");
    }
    // An accepted plan's table is as it was.
    let caps = Caps {
        device: vec![Cap::resolve(None, Some(10 * GIB), 4 * GIB)],
        host: cap(ROOMY),
    };
    let accepted = Ledger::new(caps, Backing::Dry, vec![0], false);
    accepted.finish(&[], &[]).unwrap();
    assert!(
        !accepted.table().contains("card free"),
        "{}",
        accepted.table()
    );
}

#[test]
#[should_panic(expected = "budgets on a sealed ledger")]
fn nothing_is_budgeted_on_a_sealed_ledger() {
    let ledger = ledger(ROOMY, ROOMY);
    ledger.finish(&[], &[]).unwrap();
    ledger.budget("late").scratch(0, Kind::Device, 8);
}

#[test]
fn a_dry_budget_counts_and_allocates_nothing() {
    let ledger = Ledger::new(
        Caps {
            device: vec![Cap {
                written: None,
                used: ROOMY,
                reading: None,
            }],
            host: cap(ROOMY),
        },
        Backing::Dry,
        vec![0],
        false,
    );
    let (device, _) = budget_step(&ledger, 0, MIB);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    assert_eq!(ledger.allocations(), 0);
    assert_eq!(crate::device::DeviceSlice::len(&device), 0);
    assert_eq!(
        ledger.device_total(0),
        MIB + SCRATCH[0] + crate::device::HANDLE_WORKSPACE_BYTES as u64,
        "counted as if allocated"
    );
    assert!(ledger.table().contains("default"), "{}", ledger.table());
}

/// The message and the line of the panic `f` raises on this thread.
fn panic_at(f: impl FnOnce()) -> (String, u32) {
    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    thread_local!(static LINE: Cell<u32> = const { Cell::new(0) });
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            LINE.set(info.location().map_or(0, std::panic::Location::line));
            previous(info);
        }));
    });
    let payload = catch_unwind(AssertUnwindSafe(f)).expect_err("the call panics");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    (message, LINE.get())
}

/// One `Output` of 256 pinned bytes and 256 device bytes, host-backed.
fn tenanted(ledger: &Ledger) -> (PinnedBuf<u8>, DeviceBuf<u8>) {
    let budget = ledger.budget("a");
    (budget.pinned(0, 256), budget.device(0, 256))
}

#[test]
fn two_live_tenants_over_one_byte_panic_at_the_callers_line() {
    let ledger = ledger(ROOMY, ROOMY);
    let (mut pinned, mut device) = tenanted(&ledger);
    let (mut first, mut second) = (Layout::new(), Layout::new());
    let (a, b) = (first.span::<f64>(3), second.span::<i32>(2));
    let _a = pinned.tenant(&a);
    let line = line!() + 1;
    let (message, at) = panic_at(|| drop(pinned.tenant(&b)));
    assert_eq!(at, line, "the panic is at the caller's line: {message}");
    assert!(
        message.contains(
            "a tenant of a pinned buffer carves bytes 0..8, which meet the tenant carved at 0..24"
        ),
        "{message}"
    );
    let _a = device.tenant(&a);
    let line = line!() + 1;
    let (message, at) = panic_at(|| drop(device.tenant(&b)));
    assert_eq!(at, line, "the panic is at the caller's line: {message}");
    assert!(
        message.contains("a tenant of a device buffer carves bytes 0..8"),
        "{message}"
    );
}

#[test]
fn a_tenant_dropped_is_carved_again_and_apart_ones_live_together() {
    let ledger = ledger(ROOMY, ROOMY);
    let (mut pinned, mut device) = tenanted(&ledger);
    let mut layout = Layout::new();
    let (f, i) = (layout.span::<f64>(3), layout.span::<i32>(5));
    for turn in 0..2 {
        let mut a = pinned.tenant(&f);
        let mut b = pinned.tenant(&i);
        a.fill(f64::from(turn));
        b.fill(-turn);
        assert_eq!(
            (&a[..], &b[..]),
            (&[f64::from(turn); 3][..], &[-turn; 5][..])
        );
        let (x, y) = (device.tenant(&f), device.tenant(&i));
        assert_eq!(
            (
                crate::device::DeviceSlice::len(&x),
                crate::device::DeviceSlice::len(&y)
            ),
            (3, 5)
        );
    }
    // Every tenant dropped: the whole is reached again, holding the bytes
    // the tenants wrote.
    assert_eq!(pinned[0..8], 1.0f64.to_ne_bytes());
    assert!(device.host().is_some());
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: forgets a tenant on purpose, a leak Miri reports at exit"
)]
fn a_leaked_tenant_keeps_its_record_and_the_whole_is_not_reached() {
    let ledger = ledger(ROOMY, ROOMY);
    let (mut pinned, _) = tenanted(&ledger);
    let mut layout = Layout::new();
    let span = layout.span::<f64>(4);
    // What a copy's `Pending` dropped unsynced does to its host end.
    std::mem::forget(pinned.tenant(&span));
    let (message, _) = panic_at(|| drop(pinned.tenant(&span)));
    assert!(
        message.contains(
            "a tenant of a pinned buffer carves bytes 0..32, which meet the tenant carved at 0..32"
        ),
        "{message}"
    );
    let line = line!() + 2;
    let (message, at) = panic_at(|| {
        let _ = pinned.len();
    });
    assert_eq!(at, line, "the panic is at the caller's line: {message}");
    assert!(
        message.contains("a pinned buffer is reached whole while its bytes 0..32 are a tenant's"),
        "{message}"
    );
}

#[test]
#[should_panic(expected = "a device buffer is reached whole while its bytes 0..8 are a tenant's")]
fn a_device_buffer_with_a_live_tenant_is_not_reached_whole() {
    let ledger = ledger(ROOMY, ROOMY);
    let (_, mut device) = tenanted(&ledger);
    let _tenant = device.tenant(&Layout::new().span::<f64>(1));
    let _ = crate::device::DeviceSlice::as_ptr(&device);
}

/// `DeviceSliceMut::as_mut_ptr` is reached through its contract's wrapper,
/// which is not `#[track_caller]`; `write_address` meets the refusal in
/// `as_ptr` first, so it is located at the caller's line, and the
/// wrapper's own refusal is never the one raised.
#[test]
fn a_device_buffer_with_a_live_tenant_is_refused_at_the_writers_line() {
    let ledger = ledger(ROOMY, ROOMY);
    let (_, mut device) = tenanted(&ledger);
    let _tenant = device.tenant(&Layout::new().span::<f64>(1));
    let line = line!() + 2;
    let (message, at) = panic_at(|| {
        let _ = crate::device::write_address(&mut device);
    });
    assert_eq!(at, line, "the panic is at the caller's line: {message}");
    assert!(
        message.contains("a device buffer is reached whole while its bytes 0..8 are a tenant's"),
        "{message}"
    );
}

/// The same refusal through each of `Stream`'s writes to a device end,
/// located at the line that called it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_stream_write_to_a_carved_buffer_panics_at_its_caller() {
    use crate::device::Stream;
    let ledger = ledger(ROOMY, ROOMY);
    let (pinned, mut device) = tenanted(&ledger);
    let (_, other) = tenanted(&ledger);
    let _tenant = device.tenant(&Layout::new().span::<f64>(1));
    let stream = Stream::new(0);
    let zero_at = line!() + 1;
    let zero = panic_at(|| drop(stream.zero(&mut device)));
    let fill_at = line!() + 1;
    let fill = panic_at(|| drop(stream.fill(&mut device, 0xFF)));
    let upload_at = line!() + 1;
    let upload = panic_at(|| drop(stream.upload(&mut device, pinned)));
    let copy_at = line!() + 1;
    let copy = panic_at(|| drop(stream.copy_device(&mut device, &other)));
    let lines = [
        (zero_at, zero),
        (fill_at, fill),
        (upload_at, upload),
        (copy_at, copy),
    ];
    for (line, (message, at)) in lines {
        assert_eq!(at, line, "the panic is at the caller's line: {message}");
        assert!(
            message.contains("a device buffer is reached whole while its bytes 0..8"),
            "{message}"
        );
    }
}

/// A ledger over `caps`, one gpu each, and the plan of the remainder's
/// tests on it: on every gpu step `a` owns 8 MiB of device `Output` and
/// declares 4 MiB of device scratch, and step `b`, which reads it, claims
/// the remainder in `most` units of `unit` bytes, before or after `a`
/// budgets. With the handle workspace that is 140 MiB a gpu before the
/// remainder.
fn remainder_plan(
    caps: &[u64],
    backing: Backing,
    (unit, most): (usize, usize),
    claim_first: bool,
) -> (Ledger, Vec<Claim>, Status) {
    let ledger = Ledger::new(
        Caps {
            device: caps.iter().map(|&c| cap(c)).collect(),
            host: cap(ROOMY),
        },
        backing,
        vec![0; caps.len()],
        false,
    );
    let claim = || -> Vec<Claim> {
        (0..caps.len())
            .map(|gpu| {
                ledger
                    .budget("b")
                    .claim(gpu, Rank::EriRows, 0, vec![(unit, 0); most])
            })
            .collect()
    };
    let mut claims = if claim_first { claim() } else { Vec::new() };
    let outputs: Vec<DeviceBuf<u8>> = (0..caps.len())
        .map(|gpu| {
            let a = ledger.budget("a");
            a.scratch(gpu, Kind::Device, 4 << 20);
            a.device(gpu, 8 << 20)
        })
        .collect();
    if !claim_first {
        claims = claim();
    }
    let status = ledger.finish(&["a", "b"], &[vec![], vec![0]]);
    drop(outputs);
    (ledger, claims, status)
}

/// What the remainder's plan charges a gpu before the remainder.
const BEFORE_REMAINDER: u64 = 140 * MIB;

#[test]
fn the_remainder_is_the_whole_units_the_cap_leaves_after_every_other_charge() {
    let unit = 3 * MIB as usize;
    for (cap, most, units) in [
        // Nothing left, a byte short of a unit, one unit, a unit and a
        // half, the claim's most, and no cap at all.
        (BEFORE_REMAINDER, 100, 0),
        (BEFORE_REMAINDER + 3 * MIB - 1, 100, 0),
        (BEFORE_REMAINDER + 3 * MIB, 100, 1),
        (BEFORE_REMAINDER + 9 * MIB / 2, 100, 1),
        (BEFORE_REMAINDER + 400 * MIB, 100, 100),
        (u64::MAX, 7, 7),
    ] {
        let mut tables = Vec::new();
        for backing in [Backing::Dry, Backing::Host] {
            for claim_first in [false, true] {
                let (ledger, mut claims, status) =
                    remainder_plan(&[cap], backing, (unit, most), claim_first);
                status.expect("a claim refuses no plan");
                let granted = units * unit as u64;
                assert_eq!(ledger.remainder(0), granted, "cap {cap}, {backing:?}");
                assert_eq!(ledger.device_total(0), BEFORE_REMAINDER + granted);
                assert_eq!(claims[0].units() as u64, units);
                tables.push(ledger.table());
                // The memory is the claim's, once, and only on a plan with
                // bytes behind it.
                let len = (claims[0].take()).map_or(0, |b| crate::device::DeviceSlice::len(&b));
                if backing == Backing::Host {
                    assert_eq!(len as u64, granted);
                } else {
                    assert_eq!(len, 0);
                    assert_eq!(ledger.allocations(), 0, "a dry budget allocates nothing");
                }
                assert!(claims[0].take().is_none(), "taken once");
            }
        }
        // A dry budget's table is the run's, under either budget order.
        assert!(tables.iter().all(|t| *t == tables[0]), "cap {cap}");
        let row = format!("b takes {units} of {most} units of {unit} bytes");
        assert!(tables[0].contains(&row), "{}", tables[0]);
        assert!(
            tables[0].lines().any(|l| l.starts_with("remainder ")),
            "{}",
            tables[0]
        );
    }
}

#[test]
fn a_claim_on_the_remainder_refuses_no_plan_and_rescues_none() {
    // A byte under what the plan charges without the claim: refused, with
    // the claim or without, and nothing granted.
    let (ledger, mut claims, status) =
        remainder_plan(&[BEFORE_REMAINDER - 1], Backing::Host, (1, 1), false);
    assert_eq!(status.unwrap_err().kind, ErrorKind::Allocation);
    assert_eq!(ledger.remainder(0), 0);
    assert_eq!(ledger.device_total(0), BEFORE_REMAINDER);
    assert!(claims[0].take().is_none());
}

#[test]
fn each_gpu_grants_its_own_remainder() {
    let unit = MIB as usize;
    let caps = [BEFORE_REMAINDER + 5 * MIB, BEFORE_REMAINDER + 50 * MIB];
    let (ledger, _claims, status) = remainder_plan(&caps, Backing::Dry, (unit, 20), false);
    status.unwrap();
    assert_eq!(ledger.remainder(0), 5 * MIB);
    assert_eq!(ledger.remainder(1), 20 * MIB, "the claim's most");
}

#[test]
#[should_panic(
    expected = "step 'b' claims the remainder of gpu 0 at rank LambdaCore, which step 'a' \
                claimed"
)]
fn two_claims_of_one_rank_on_a_gpu_are_refused() {
    let ledger = Ledger::new(
        Caps {
            device: vec![cap(ROOMY); 2],
            host: cap(ROOMY),
        },
        Backing::Dry,
        vec![0, 1],
        false,
    );
    // Other ranks on the gpu, and the rank on another gpu, are claimed.
    let a = ledger.budget("a");
    let _held = [
        a.claim(0, Rank::EriRows, 0, vec![]),
        a.claim(0, Rank::LambdaCore, 0, vec![]),
        a.claim(0, Rank::LambdaRest, 0, vec![]),
        a.claim(1, Rank::LambdaCore, 0, vec![]),
    ];
    let _b = ledger
        .budget("b")
        .claim(0, Rank::LambdaCore, 0, vec![(8, 1)]);
}

/// Two steps claim gpu 0's remainder at two ranks, `eri`'s rows and Λ's
/// core rows, on a cap that holds the first whole and part of the second:
/// budgeted in either order, the grants and the table are the same, its
/// claims' lines in rank order.
#[test]
fn ranked_claims_are_granted_in_rank_order_whatever_the_budgeting_order() {
    let unit = MIB as usize;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let plan = |core_first: bool| {
        let ledger = ledger(workspace + 7 * MIB, ROOMY);
        let eri = || (ledger.budget("eri")).claim(0, Rank::EriRows, 0, vec![(unit, 0); 4]);
        let core =
            || (ledger.budget("lambda")).claim(0, Rank::LambdaCore, 0, vec![(2 * unit, 0); 3]);
        let both = if core_first {
            let c = core();
            [eri(), c]
        } else {
            let e = eri();
            [e, core()]
        };
        ledger
            .finish(&["eri", "lambda"], &[vec![], vec![]])
            .unwrap();
        (
            both.each_ref().map(Claim::units),
            ledger.remainder(0),
            ledger.table(),
        )
    };
    let (units, remainder, table) = plan(false);
    assert_eq!(
        units,
        [4, 1],
        "eri's rows whole, then one of the core rows' units"
    );
    assert_eq!(remainder, 6 * MIB);
    assert_eq!(plan(true), (units, remainder, table.clone()));
    let lines: Vec<&str> = (table.lines())
        .filter(|l| l.starts_with("remainder device"))
        .collect();
    assert_eq!(
        lines,
        [
            format!(
                "remainder device 0: EriRows, eri takes 4 of 4 units of {unit} bytes, 4.00 MiB"
            ),
            format!(
                "remainder device 0: LambdaCore, lambda takes 1 of 3 units of {} bytes, 2.00 MiB",
                2 * unit
            ),
        ],
        "{table}"
    );
}

/// One step claims Λ's core rows from row 0 and its other rows from the
/// core rows' end on gpu 0, into two [`Resident::Direct`] buffers of its
/// own, a seed's each: a cap that holds the core rows and part of the rest
/// grants the core rows whole and the rest's leading units, each buffer's
/// resident range both grants joined; a cap short of the core rows grants
/// the rest nothing, though its first unit is smaller than the core rows'
/// next one and would fit.
#[test]
fn a_grant_cut_below_the_last_rank_keeps_the_core_rows_whole() {
    const ROW: usize = 100;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let plan = |left: u64| {
        let ledger = ledger(workspace + left, ROOMY);
        let a = ledger.budget("lambda");
        // Three core rows of 2 MiB from element 0, four other rows of a
        // MiB from the core rows' end.
        let claims = [
            a.claim(0, Rank::LambdaRest, 3 * ROW, vec![(MIB as usize, ROW); 4]),
            a.claim(0, Rank::LambdaCore, 0, vec![(2 * MIB as usize, ROW); 3]),
        ];
        let seeds = [(); 2].map(|()| a.heap_resident::<f64>(7 * ROW, Resident::Direct));
        ledger.finish(&["lambda"], &[vec![]]).unwrap();
        let ranges = seeds.each_ref().map(|buf| {
            (buf.ranges().iter())
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>()
        });
        (
            claims.each_ref().map(Claim::units),
            ledger.remainder(0),
            ranges,
        )
    };
    let both = |end: usize| [vec![(0, end)], vec![(0, end)]];
    assert_eq!(
        plan(8 * MIB),
        ([2, 3], 8 * MIB, both(500)),
        "the core rows whole, two of the rest"
    );
    assert_eq!(
        plan(5 * MIB),
        ([0, 2], 4 * MIB, both(200)),
        "the core rows cut at two, the rest none though a MiB is left"
    );
}

/// `eri`'s rows are cut short, Λ's core rows are claimed with no unit and
/// B's corners with one that fits what is left: the empty claim between
/// them, granted all of nothing, does not open the later rank.
#[test]
fn an_empty_claim_after_one_cut_short_opens_no_later_rank() {
    let unit = MIB as usize;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let ledger = ledger(workspace + 3 * MIB, ROOMY);
    let a = ledger.budget("a");
    let claims = [
        a.claim(0, Rank::EriRows, 0, vec![(4 * unit, 0)]),
        a.claim(0, Rank::LambdaCore, 0, vec![]),
        a.claim(0, Rank::BMoCorners, 0, vec![(unit, 0)]),
    ];
    ledger.finish(&["a"], &[vec![]]).unwrap();
    assert_eq!(claims.each_ref().map(Claim::units), [0, 0, 0]);
    assert_eq!(ledger.remainder(0), 0);
}

/// One step claims Λ's core rows, B in the MO basis's corners, B whole
/// and Λ's other rows on gpu 0, beside `eri`'s rows: budgeted in either
/// order, each is granted in its rank, B's units make no element of the
/// step's resident heap buffer resident, and a short grant keeps B's
/// corners first, B_cv's rows before B_vc's, granting B whole and Λ's
/// other rows nothing though their bytes would fit.
#[test]
fn b_mo_claims_are_granted_in_their_ranks_and_a_short_grant_keeps_the_corners() {
    const ROW: usize = 100;
    let unit = MIB as usize;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let plan = |left: u64, eri_first: bool| {
        let ledger = ledger(workspace + left, ROOMY);
        let eri = || (ledger.budget("eri")).claim(0, Rank::EriRows, 0, vec![(unit, 0); 2]);
        let response = || {
            let a = ledger.budget("nevpt2_response");
            // B_cv's two rows of 2 MiB, then B_vc's three of a MiB; B
            // whole one unit; Λ's rows a MiB each.
            let corners = [[(2 * unit, 0); 2].as_slice(), &[(unit, 0); 3]].concat();
            let claims = [
                a.claim(0, Rank::LambdaRest, 2 * ROW, vec![(unit, ROW); 2]),
                a.claim(0, Rank::BMoCorners, 0, corners),
                a.claim(0, Rank::BMoWhole, 0, vec![(8 * unit, 0)]),
                a.claim(0, Rank::LambdaCore, 0, vec![(unit, ROW); 2]),
            ];
            (claims, a.heap_resident::<f64>(4 * ROW, Resident::Direct))
        };
        let (rows, (claims, lambda)) = if eri_first {
            let e = eri();
            (e, response())
        } else {
            let r = response();
            (eri(), r)
        };
        ledger
            .finish(&["eri", "nevpt2_response"], &[vec![], vec![]])
            .unwrap();
        (
            rows.units(),
            claims.each_ref().map(Claim::units),
            (lambda.ranges().iter())
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
        )
    };
    for eri_first in [false, true] {
        assert_eq!(
            plan(21 * MIB, eri_first),
            (2, [2, 5, 1, 2], vec![(0, 400)]),
            "every claim whole"
        );
        assert_eq!(
            plan(18 * MIB, eri_first),
            (2, [0, 5, 0, 2], vec![(0, 200)]),
            "the corners whole, then nothing though 7 MiB are left"
        );
        assert_eq!(
            plan(9 * MIB, eri_first),
            (2, [0, 3, 0, 2], vec![(0, 200)]),
            "B_cv's rows and one of B_vc's"
        );
    }
}

/// `df_gradient` claims the Γ stores' rows on gpu 0 beside `eri`'s rows
/// and `nevpt2_response`'s four claims: budgeted in any order of the
/// three steps, each is granted in its rank, the stores' after B whole
/// and before Λ's other rows, and a short cap gives up Λ's other rows
/// first, then the stores' last rows, granting Λ's other rows nothing
/// though a unit's bytes would fit.
#[test]
fn the_stores_claim_is_granted_in_its_rank_and_a_short_cap_gives_up_lambda_rest_first() {
    const ROW: usize = 100;
    let unit = MIB as usize;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let plan = |left: u64, order: [usize; 3]| {
        let ledger = ledger(workspace + left, ROOMY);
        let (mut rows, mut response, mut stores) = (None, None, None);
        for step in order {
            match step {
                0 => {
                    let e = ledger.budget("eri");
                    rows = Some(e.claim(0, Rank::EriRows, 0, vec![(unit, 0); 2]));
                }
                1 => {
                    let a = ledger.budget("nevpt2_response");
                    let claims = [
                        a.claim(0, Rank::LambdaRest, 2 * ROW, vec![(unit, ROW); 2]),
                        a.claim(0, Rank::BMoCorners, 0, vec![(unit, 0); 3]),
                        a.claim(0, Rank::BMoWhole, 0, vec![(4 * unit, 0)]),
                        a.claim(0, Rank::LambdaCore, 0, vec![(unit, ROW); 2]),
                    ];
                    let lambda = a.heap_resident::<f64>(4 * ROW, Resident::Direct);
                    response = Some((claims, lambda));
                }
                _ => {
                    let g = ledger.budget("df_gradient");
                    // Three orbital rows of 2 MiB, each adjoint's store's
                    // row and the partner's.
                    stores = Some(g.claim(0, Rank::GammaStores, 0, vec![(2 * unit, 0); 3]));
                }
            }
        }
        let names = ["df_gradient", "eri", "nevpt2_response"];
        ledger.finish(&names, &[vec![], vec![], vec![]]).unwrap();
        let (claims, lambda) = response.unwrap();
        (
            rows.unwrap().units(),
            claims.each_ref().map(Claim::units),
            stores.unwrap().units(),
            (lambda.ranges().iter())
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
        )
    };
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    // eri 2 MiB, Λ's core rows 2, B's corners 3, B whole 4, the stores 6
    // and Λ's other rows 2: 19 MiB whole.
    for order in orders {
        assert_eq!(
            plan(19 * MIB, order),
            (2, [2, 3, 1, 2], 3, vec![(0, 400)]),
            "every claim whole, {order:?}"
        );
        assert_eq!(
            plan(18 * MIB, order),
            (2, [1, 3, 1, 2], 3, vec![(0, 300)]),
            "one of Λ's other rows given up, {order:?}"
        );
        assert_eq!(
            plan(17 * MIB, order),
            (2, [0, 3, 1, 2], 3, vec![(0, 200)]),
            "Λ's other rows given up, the stores whole, {order:?}"
        );
        assert_eq!(
            plan(16 * MIB, order),
            (2, [0, 3, 1, 2], 2, vec![(0, 200)]),
            "then the stores' last row, and Λ's other rows nothing though a MiB is left, {order:?}"
        );
        assert_eq!(
            plan(11 * MIB, order),
            (2, [0, 3, 1, 2], 0, vec![(0, 200)]),
            "B whole kept, no row of the stores, {order:?}"
        );
    }
}

/// A [`Resident::ViaHost`] buffer's resident rows are released by its
/// body, whether the step claims before or after it declares the buffer;
/// the heap's sum, checked against the host cap, is the whole buffer, and the
/// table has the total once released. The buffer keeps its length and
/// reads zero in the released pages.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted, six plans' MiB buffers filled and read"
)]
fn a_via_host_buffer_releases_its_resident_rows_and_stays_in_the_sum() {
    // Eight units of a MiB, each an eighth of the buffer: a cap that holds
    // them beside the workspace, or one short.
    const UNIT: usize = MIB as usize / 8;
    let plan = |claim_first: bool, units: u64| {
        let ledger = ledger(
            crate::device::HANDLE_WORKSPACE_BYTES as u64 + units * MIB,
            ROOMY,
        );
        let a = ledger.budget("a");
        let claim = || a.claim(0, Rank::EriRows, 0, vec![(MIB as usize, UNIT); 8]);
        let first = claim_first.then(claim);
        let mut buf = a.heap_resident::<f64>(MIB as usize, Resident::ViaHost);
        let _claim = first.unwrap_or_else(claim);
        assert_eq!(ledger.released("a"), 0, "undecided while open");
        ledger.finish(&["a"], &[vec![]]).unwrap();
        buf.fill(1.0);
        let resident = (ledger.released("a") / 8) as usize;
        let given = buf.release_resident();
        assert_eq!(buf.len(), MIB as usize);
        if cfg!(target_os = "linux") && resident > 0 {
            // All but the ends' pages, a page at most 64 KiB (aarch64's).
            assert!(given + 2 * 65536 >= 8 * resident, "{given}");
            assert_eq!(buf[resident / 2], 0.0);
        }
        assert!(buf[resident..].iter().all(|&v| v == 1.0), "the rest stays");
        (ledger.released("a"), ledger.heap_total(), ledger.table())
    };
    for claim_first in [false, true] {
        let (given, heap, table) = plan(claim_first, 8);
        assert_eq!((given, heap), (8 * MIB, 8 * MIB));
        assert!(table.contains("heap of a: 8388608 bytes, 8.00 MiB, given back by its body"));
        let (given, heap, kept) = plan(claim_first, 7);
        assert_eq!((given, heap), (7 * MIB, 8 * MIB));
        assert!(
            kept.contains(
                "heap of a: 8388608 bytes, 8.00 MiB, 7340032 bytes, 7.00 MiB, given back by its \
                 body, the rest kept: device 0's remainder holds 7 of 8 units"
            ),
            "{kept}"
        );
        let (given, heap, kept) = plan(claim_first, 0);
        assert_eq!((given, heap), (0, 8 * MIB));
        assert!(
            kept.contains(
                "heap of a: 8388608 bytes, 8.00 MiB, kept: device 0's remainder holds 0 of 8 units"
            ),
            "{kept}"
        );
    }
}

/// A remainder claimed in rows of both precisions, 12 bytes an element,
/// and split at the f64 rows' end into the two copies: the ledger counts
/// the claim once, at its granted units, releases exactly `granted × unit`
/// heap bytes of the two buffers, and the two parts are apart, each
/// reached whole while the other has a tenant carved; a cut that leaves the
/// second part misaligned is refused.
#[test]
fn a_remainder_split_in_two_precisions_is_charged_and_released_once() {
    const COLS: usize = 1000;
    let unit = 12 * COLS;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    // Room for seven rows of the claim's ten.
    let ledger = ledger(workspace + 7 * unit as u64 + 5, ROOMY);
    let a = ledger.budget("a");
    let mut claim = a.claim(0, Rank::EriRows, 0, vec![(unit, COLS); 10]);
    let _wide = a.heap_resident::<f64>(10 * COLS, Resident::ViaHost);
    let _narrow = a.heap_resident::<f32>(10 * COLS, Resident::ViaHost);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    assert_eq!(ledger.remainder(0), 7 * unit as u64);
    assert_eq!(ledger.device_total(0), workspace + 7 * unit as u64);
    assert_eq!(ledger.released("a"), 7 * unit as u64);

    let rows = claim.take().expect("granted");
    assert_eq!(rows.len, 7 * unit);
    let (mut wide, mut narrow) = rows.split_at::<f64, f32>(8 * 7 * COLS);
    assert_eq!((wide.len, narrow.len), (7 * COLS, 7 * COLS));
    wide.host().unwrap().fill(1.0);
    narrow.host().unwrap().fill(2.0);
    assert!(wide.host().unwrap().iter().all(|&v| v == 1.0));
    let tenant = wide.tenant(&Layout::new().span::<f64>(7 * COLS));
    assert!(narrow.host().unwrap().iter().all(|&v| v == 2.0));
    drop(tenant);

    let dry = Ledger::new(
        Caps {
            device: vec![cap(ROOMY)],
            host: cap(ROOMY),
        },
        Backing::Dry,
        vec![0],
        false,
    );
    let buf = dry.budget("b").device::<u8>(0, 12);
    let (message, _) = panic_at(|| drop(buf.split_at::<f64, f32>(6)));
    assert!(message.contains("each part starts aligned"), "{message}");
}

/// A range released that starts and ends inside a page: the whole pages
/// inside it read zero, and the pages at its ends and the rest of the
/// buffer keep their values. A buffer of 64 KiB, so Miri runs it through
/// its arm of `release_pages` where the cases of MiB buffers are too slow.
#[test]
fn a_heap_buffer_released_zeroes_the_whole_pages_inside_the_range_alone() {
    let ledger = ledger(ROOMY, ROOMY);
    let len = 8 << 10;
    let mut heap = ledger.budget("a").heap::<f64>(len);
    heap.fill(1.0);
    let (start, end) = (100, len - 100);
    let given = heap.release_pages(start..end);
    #[cfg(target_os = "linux")]
    {
        let page = raw::page_size();
        let base = heap.as_ptr().addr();
        let first = (base + 8 * start).next_multiple_of(page);
        let last = (base + 8 * end) / page * page;
        assert_eq!(given, last.saturating_sub(first));
        for (i, &v) in heap.iter().enumerate() {
            let inside = (first..last).contains(&(base + 8 * i));
            assert_eq!(v, if inside { 0.0 } else { 1.0 }, "element {i}");
        }
    }
    #[cfg(not(target_os = "linux"))]
    assert_eq!(given, 0);
}

/// A [`Resident::Direct`] buffer is charged its streamed rows alone, by
/// finish: rows a limit holds (units of no bytes), rows the remainder
/// grants, both, and none. A host cap that fits the streamed rows to the
/// byte accepts the plan, a byte under refuses it, and a dry budget's heap
/// is the allocating one's. The buffer is whole, its streamed rows written
/// and read.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted, six plans' buffers of 160 Ki elements filled and read"
)]
fn a_direct_buffer_is_charged_its_streamed_rows_by_finish() {
    const ROW: usize = 1 << 14;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let row = 8 * ROW as u64;
    // Ten rows of f64 and their f32 copy, `fixed` a limit holds and
    // `units` granted of a claim for the rest.
    let plan = |backing: Backing, fixed: usize, units: u64, host: u64| {
        let ledger = Ledger::new(
            Caps {
                device: vec![cap(workspace + units * 12 * ROW as u64)],
                host: cap(host),
            },
            backing,
            vec![0],
            false,
        );
        let a = ledger.budget("a");
        let mut each = vec![(0, ROW); fixed];
        each.extend(vec![(12 * ROW, ROW); 10 - fixed]);
        let _claim = a.claim(0, Rank::EriRows, 0, each);
        let wide = a.heap_resident::<f64>(10 * ROW, Resident::Direct);
        let narrow = a.heap_resident::<f32>(10 * ROW, Resident::Direct);
        let status = ledger.finish(&["a"], &[vec![]]);
        (ledger, status, wide, narrow)
    };
    for (fixed, units) in [(0, 0), (0, 4), (3, 0), (3, 4), (3, 7), (10, 0)] {
        let streamed = (10 - fixed as u64 - units) * row * 3 / 2;
        let (ledger, status, mut wide, narrow) = plan(Backing::Host, fixed, units, ROOMY);
        status.unwrap();
        assert_eq!(
            ledger.heap_total(),
            streamed,
            "{fixed} fixed, {units} granted"
        );
        let resident = fixed as u64 + units;
        assert!(
            ledger.table().contains(&format!(
                "heap of a: {} bytes, {}, held of a slab of {}, its first {resident} rows on a \
                 device",
                streamed * 2 / 3,
                bytes(streamed * 2 / 3),
                10 * row
            )),
            "{}",
            ledger.table()
        );
        assert_eq!((wide.len(), narrow.len()), (10 * ROW, 10 * ROW));
        let first = resident as usize * ROW;
        wide[first..].fill(1.0);
        assert!(wide[first..].iter().all(|&v| v == 1.0));
        assert!(narrow[first..].iter().all(|&v| v == 0.0));
        let (dry, status, ..) = plan(Backing::Dry, fixed, units, ROOMY);
        status.unwrap();
        assert_eq!(dry.heap_total(), streamed, "the dry budget's heap");
        assert!(plan(Backing::Dry, fixed, units, streamed).1.is_ok());
        if streamed > 0 {
            assert!(plan(Backing::Dry, fixed, units, streamed - 1).1.is_err());
        }
    }
}

/// A claim in unequal units is granted its leading units whose bytes the
/// cap holds, never a later one past a unit that does not fit; the
/// granted units' elements are the resident rows, charged to no
/// [`Resident::Direct`] buffer and released from a [`Resident::ViaHost`]
/// one, and the table names the units granted of the claim's.
#[test]
fn a_claim_in_unequal_units_is_granted_its_leading_units_and_their_rows() {
    // The workspace's 128 MiB, then units of 2, 4 and 1 MiB: 5 MiB holds
    // the first alone, the third fitting but behind the second.
    let units = vec![
        (2 * MIB as usize, 10),
        (4 * MIB as usize, 20),
        (MIB as usize, 30),
    ];
    for (left, granted, rows) in [(MIB, 0, 0), (5 * MIB, 1, 10), (7 * MIB, 3, 60)] {
        for backing in [Backing::Host, Backing::Dry] {
            let plan = |resident: Resident| {
                let ledger = Ledger::new(
                    Caps {
                        device: vec![cap(128 * MIB + left)],
                        host: cap(ROOMY),
                    },
                    backing,
                    vec![0],
                    false,
                );
                let a = ledger.budget("a");
                let claim = a.claim(0, Rank::EriRows, 0, units.clone());
                let _ = a.heap_resident::<f64>(100, resident);
                ledger.finish(&["a"], &[vec![]]).unwrap();
                (ledger, claim)
            };
            let what = format!("{left} bytes left, {backing:?}");
            let bytes: u64 = units[..granted].iter().map(|u| u.0 as u64).sum();
            let (ledger, mut claim) = plan(Resident::Direct);
            assert_eq!(ledger.remainder(0), bytes, "{what}: the grant");
            assert_eq!(claim.units(), granted, "{what}: the units");
            assert_eq!(ledger.device_total(0), 128 * MIB + bytes, "{what}");
            assert_eq!(ledger.heap_total(), 8 * (100 - rows), "{what}: the heap");
            assert!(
                ledger.table().contains(&format!(
                    "remainder device 0: EriRows, a takes {granted} of 3 units, "
                )),
                "{what}: {}",
                ledger.table()
            );
            if backing == Backing::Host && granted > 0 {
                let buf = claim.take().expect("granted");
                let len = crate::device::DeviceSlice::len(&buf) as u64;
                assert_eq!(len, bytes, "{what}: the claim's take");
            }
            let (ledger, _claim) = plan(Resident::ViaHost);
            assert_eq!(ledger.released("a"), 8 * rows, "{what}: released");
        }
    }
}

/// A span's length is its slice's elements, never its bytes, and a
/// buffer's, through the slice trait every copy takes, its own elements.
/// Catches a span or a slice that reports its bytes, or calls an empty
/// slice full, which every caller sizing a copy by them would trust.
#[test]
fn a_spans_and_a_buffers_length_are_their_elements() {
    let mut layout = Layout::new();
    let (three, none) = (layout.span::<f64>(3), layout.span::<f64>(0));
    assert_eq!((three.len(), three.is_empty()), (3, false));
    assert_eq!((none.len(), none.is_empty()), (0, true));
    let ledger = ledger(ROOMY, ROOMY);
    let buf = ledger.budget("a").device::<f64>(0, 2);
    let slice: &dyn crate::device::DeviceSlice<f64> = &buf;
    assert_eq!((slice.len(), slice.is_empty()), (2, false));
}

/// The test task of `widest` (`docs/memory.md`, "Adaptive widths"): no
/// chemistry, its scratch at a width `w` one layout per kind, `w` rows of
/// 4 KiB on the device and `w²` of 1 KiB pinned, so the device binds at
/// one room and the pinned staging at the other. The width kept is the one
/// whose scratch finish accepts within caps of the room, and the
/// next admissible width's is refused.
#[test]
fn the_widest_width_is_the_widest_finish_accepts() {
    let layouts = |w: usize| {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        device.span::<u8>(w << 12);
        pinned.span::<u8>((w * w) << 10);
        (device, pinned)
    };
    let bytes = |w: usize| {
        let (device, pinned) = layouts(w);
        (device.bytes(), pinned.bytes())
    };
    let widths = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];
    let accepted = |w: usize, room: (u64, u64)| {
        let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
        let ledger = ledger(room.0 + workspace, room.1);
        let (device, pinned) = layouts(w);
        let budget = ledger.budget("task");
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        ledger.finish(&["task"], &[vec![]]).is_ok()
    };
    for (room, kept) in [
        // The device binds: 50 KiB holds 12 rows of 4 KiB.
        ((50 << 10, MIB), 12),
        // The pinned staging binds: 50 KiB holds 6² rows of 1 KiB.
        ((MIB, 50 << 10), 6),
        // Both hold the most the task wants.
        ((MIB, MIB), 32),
    ] {
        let w = widest(&widths, room, bytes).unwrap();
        assert_eq!(w, kept, "at room {room:?}");
        assert!(accepted(w, room), "{w} at room {room:?} is accepted");
        if let Some(&next) = widths.iter().find(|&&n| n > w) {
            assert!(!accepted(next, room), "{next} at room {room:?} is refused");
        }
    }
    // Not even the least: none, which the task refuses.
    assert_eq!(widest(&widths, ((4 << 10) - 1, MIB), bytes), None);
}

/// On several gpus each gpu's resident rows, the first of its run, are a
/// range of one buffer the build never writes on the host. [`Resident::Direct`] charges the buffer its length
/// less those ranges, both precisions alike, and the plan is the same on a
/// dry budget as on one that allocates.
#[test]
fn several_gpus_direct_charge_the_rest_with_the_first_rows_of_each_run_resident() {
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    // Three gpus' runs of 10, 6 and 4 rows of 100 elements, a unit a row
    // of both precisions; the caps hold 7, 6 and 0 units.
    const ROW: usize = 100;
    let unit = 12 * ROW;
    let runs = [(0, 10), (10, 6), (16, 4)];
    let granted = [7, 6, 0];
    for backing in [Backing::Dry, Backing::Host] {
        let ledger = Ledger::new(
            Caps {
                device: granted
                    .iter()
                    .map(|&n| cap(workspace + (n * unit) as u64))
                    .collect(),
                host: cap(ROOMY),
            },
            backing,
            vec![0; 3],
            false,
        );
        let a = ledger.budget("a");
        let mut claims: Vec<Claim> = (runs.iter().enumerate())
            .map(|(g, &(at, rows))| a.claim(g, Rank::EriRows, at * ROW, vec![(unit, ROW); rows]))
            .collect();
        let wide = a.heap_resident::<f64>(20 * ROW, Resident::Direct);
        let narrow = a.heap_resident::<f32>(20 * ROW, Resident::Direct);
        assert_eq!(ledger.heap_total(), 0, "charged by finish");
        ledger.finish(&["a"], &[vec![]]).unwrap();
        let resident = [0..7 * ROW, 10 * ROW..16 * ROW];
        assert_eq!(wide.ranges(), resident, "{backing:?}");
        assert_eq!(narrow.ranges(), resident, "{backing:?}");
        assert_eq!(ledger.heap_total(), (12 * 7 * ROW) as u64, "{backing:?}");
        for (g, claim) in claims.iter_mut().enumerate() {
            assert_eq!(claim.units(), granted[g]);
            assert_eq!(
                ledger.device_total(g),
                workspace + (granted[g] * unit) as u64
            );
            let len = claim
                .take()
                .map_or(0, |b| crate::device::DeviceSlice::len(&b));
            let made = backing == Backing::Host && granted[g] > 0;
            assert_eq!(len, if made { granted[g] * unit } else { 0 });
            assert!(claim.take().is_none(), "taken once");
        }
        let made = if backing == Backing::Host {
            20 * ROW
        } else {
            0
        };
        assert_eq!((wide.len(), narrow.len()), (made, made), "the full length");
    }
}

/// The whole pages strictly inside `bytes` bytes from `ptr`, each whether
/// the system holds it now.
#[cfg(target_os = "linux")]
fn in_core(ptr: *const u8, bytes: usize) -> Vec<bool> {
    let page = raw::page_size();
    let first = ptr.addr().next_multiple_of(page);
    let last = (ptr.addr() + bytes) / page * page;
    let pages = last.saturating_sub(first) / page;
    let mut pages_in = vec![0u8; pages];
    if pages > 0 {
        let start = ptr.cast_mut().with_addr(first).cast();
        // SAFETY: whole pages of one live allocation, and a vector of a
        // byte per page.
        let status = unsafe { libc::mincore(start, pages * page, pages_in.as_mut_ptr()) };
        assert_eq!(status, 0, "mincore");
    }
    pages_in.iter().map(|&h| h & 1 == 1).collect()
}

/// An allocating plan makes a [`Resident::Direct`] buffer whole and never
/// touches its resident ranges' pages, one per gpu's run, so the system
/// holds none of them and every page of the rest; a [`Resident::ViaHost`]
/// buffer beside it is touched whole until its body releases the same
/// ranges. 64 MiB of f64, past the allocator's largest mapping threshold,
/// so its pages are fresh ones.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore = "miri: mincore is a foreign call")]
fn direct_resident_ranges_are_not_touched_at_creation() {
    const RUN: usize = 4 << 20;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    // Two gpus, each granted half its run: two units of four.
    let ledger = Ledger::new(
        Caps {
            device: vec![cap(workspace + 2 * MIB); 2],
            host: cap(ROOMY),
        },
        Backing::Host,
        vec![0; 2],
        false,
    );
    let a = ledger.budget("a");
    let unit = (MIB as usize, RUN / 4);
    let _claims = [
        a.claim(0, Rank::EriRows, 0, vec![unit; 4]),
        a.claim(1, Rank::EriRows, RUN, vec![unit; 4]),
    ];
    let direct = a.heap_resident::<f64>(2 * RUN, Resident::Direct);
    let mut via = a.heap_resident::<f64>(2 * RUN, Resident::ViaHost);
    ledger.finish(&["a"], &[vec![]]).unwrap();
    assert_eq!(direct.ranges(), [0..RUN / 2, RUN..RUN + RUN / 2]);
    assert_eq!(ledger.heap_total(), 8 * (RUN + 2 * RUN) as u64);
    let pages = |buf: &[f64], range: std::ops::Range<usize>| {
        in_core(buf[range.clone()].as_ptr().cast(), 8 * range.len())
    };
    for (resident, rest) in [
        (0..RUN / 2, RUN / 2..RUN),
        (RUN..RUN + RUN / 2, RUN + RUN / 2..2 * RUN),
    ] {
        assert!(
            pages(&direct, resident.clone()).iter().all(|&h| !h),
            "{resident:?}"
        );
        assert!(pages(&direct, rest.clone()).iter().all(|&h| h), "{rest:?}");
        assert!(
            pages(&via, resident).iter().all(|&h| h),
            "ViaHost holds them"
        );
    }
    assert!(via.release_resident() > 0);
    for resident in direct.ranges().to_vec() {
        assert!(pages(&via, resident).iter().all(|&h| !h), "released");
    }
    assert_eq!(via.len(), 2 * RUN);
}

/// The table names what finish made of a [`Budget::claim`] and a
/// [`Budget::heap_resident`] buffer: a claim on memory, the `remainder`
/// line and its units' line; a [`Resident::Direct`] buffer with one
/// resident range at its start, its first rows; a [`Resident::ViaHost`]
/// one, the bytes its body releases. A `Direct` buffer with ranges on
/// several gpus names them, and a claim of zero-byte units alone prints
/// nothing of the remainder.
#[test]
fn the_table_shows_each_claim_and_resident_heap_buffer() {
    const ROW: usize = 100;
    let workspace = crate::device::HANDLE_WORKSPACE_BYTES as u64;
    let unit = 8 * ROW;
    // Runs of 4 rows of 100 elements, a unit a row, from `at`, each gpu's
    // cap holding `granted` units.
    let table = |runs: &[(usize, u64)], zero: bool| {
        let ledger = Ledger::new(
            Caps {
                device: (runs.iter())
                    .map(|&(_, granted)| cap(workspace + granted * unit as u64))
                    .collect(),
                host: cap(ROOMY),
            },
            Backing::Dry,
            vec![0; runs.len()],
            false,
        );
        let a = ledger.budget("a");
        let bytes = if zero { 0 } else { unit };
        let _claims: Vec<Claim> = (runs.iter().enumerate())
            .map(|(g, &(at, _))| a.claim(g, Rank::EriRows, at * ROW, vec![(bytes, ROW); 4]))
            .collect();
        let _direct = a.heap_resident::<f64>(8 * ROW, Resident::Direct);
        let _via = a.heap_resident::<f32>(8 * ROW, Resident::ViaHost);
        ledger.finish(&["a"], &[vec![]]).unwrap();
        ledger.table()
    };
    let has = |table: &str, line: &str| assert!(table.contains(line), "{line}\n{table}");
    let row = |table: &str| {
        (table.lines())
            .find(|l| l.starts_with("remainder ") && !l.starts_with("remainder device"))
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
    };
    // One gpu, 3 of its 4 rows granted.
    let one = table(&[(0, 3)], false);
    let granted = bytes(3 * unit as u64);
    has(
        &one,
        &format!("remainder device 0: EriRows, a takes 3 of 4 units of {unit} bytes, {granted}"),
    );
    assert_eq!(row(&one), Some(format!("remainder {granted} - -")), "{one}");
    has(
        &one,
        &format!(
            "heap of a: {0} bytes, {1}, held of a slab of {2}, its first 3 rows on a device",
            8 * 5 * ROW,
            bytes((8 * 5 * ROW) as u64),
            8 * 8 * ROW
        ),
    );
    has(
        &one,
        &format!(
            "heap of a: {0} bytes, {1}, {2} bytes, {3}, given back by its body, the rest kept: \
             device 0's remainder holds 3 of 4 units",
            4 * 8 * ROW,
            bytes((4 * 8 * ROW) as u64),
            4 * 3 * ROW,
            bytes((4 * 3 * ROW) as u64)
        ),
    );
    assert!(one.contains("total, given back"), "{one}");
    // Two gpus, 3 and 1 of their rows granted.
    let two = table(&[(0, 3), (4, 1)], false);
    has(
        &two,
        &format!(
            "remainder device 1: EriRows, a takes 1 of 4 units of {unit} bytes, {}",
            bytes(unit as u64)
        ),
    );
    has(
        &two,
        &format!(
            "heap of a: {0} bytes, {1}, held of a slab of {2}, its elements [0..{3}, {4}..{5}] \
             on the devices",
            8 * 4 * ROW,
            bytes((8 * 4 * ROW) as u64),
            8 * 8 * ROW,
            3 * ROW,
            4 * ROW,
            5 * ROW
        ),
    );
    // Rows a limit holds: every row resident, no remainder printed.
    let limit = table(&[(0, 0)], true);
    assert_eq!(row(&limit), None, "{limit}");
    assert!(!limit.contains("remainder device"), "{limit}");
    has(
        &limit,
        &format!(
            "heap of a: {} bytes, {}, held of a slab of {}, its first 4 rows on a device",
            8 * 4 * ROW,
            bytes((8 * 4 * ROW) as u64),
            8 * 8 * ROW
        ),
    );
}
