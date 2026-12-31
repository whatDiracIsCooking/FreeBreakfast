//! A step's lease: what it carves, what it refuses and its test fill.

use super::*;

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

/// Two steps the DAG orders share their scratch's bytes, and a third on no
/// path with them has its own: the two are leased one after the other, the
/// third beside either, and the second while the first's lease lives is
/// refused by name, in each kind of scratch.
#[test]
fn a_lease_that_meets_another_steps_live_one_is_refused() {
    for kind in [Kind::Pinned, Kind::Device] {
        let ledger = ledger(ROOMY, ROOMY);
        for step in ["a", "b", "c"] {
            ledger.budget(step).scratch(0, kind, 256);
        }
        ledger
            .finish(&["a", "b", "c"], &[vec![], vec![0], vec![]])
            .unwrap();
        let offsets: Vec<u64> = ledger.regions().iter().map(|r| r.offset).collect();
        assert_eq!(offsets, [0, 0, 256], "a and b share their bytes");

        drop(ledger.lease("a"));
        drop(ledger.lease("b"));
        let first = ledger.lease("a");
        let apart = ledger.lease("c");
        let (message, _) = panic_at(|| drop(ledger.lease("b")));
        assert!(
            message.contains(&format!(
                "step 'b' leases bytes 0..256 of the {kind:?} scratch on gpu 0, which meet bytes \
                 0..256 that step 'a' holds a lease of"
            )),
            "{message}"
        );
        // The refused lease left no record, and the first's drop clears its.
        drop(first);
        drop(ledger.lease("b"));
        drop(apart);
    }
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
