//! The `EriManager`'s budget with no device (tier 3), on dry ledgers:
//! with no `[eri] mem_per_gpu` the rows resident are the remainder of each
//! GPU's device cap, gly10 and gly20 fully resident and gly30 partly on two
//! 40 GiB cards; on one GPU what the host cap holds is the rows of B that
//! stream, every row, some or none resident, with the fp32 copy or
//! without, and the fp32 copy charges half again B and its resident rows;
//! and on two the resident rows' host bytes of B are given back, all of B
//! when every GPU holds its whole share, the host's accept or refuse the
//! build's peak either way. The `eri` step's own budget, its refusals and
//! its files are fb-steps' (`tests/host/eri_host.rs`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own ledger, outside any step's body"
)]

use std::path::Path;

use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, device_margin};
use fb_integrals::df_eri::{EriDims, EriManager};

/// The device cap of a 40 GiB card, defaulted: its memory less the device
/// margin, 36 GiB (`docs/memory.md`, "Caps and margins").
const CARD_40: u64 = 40 << 30;

/// The ERI's dimensions of `xyz` (the workspace's `tests/data`) in cc-pVDZ
/// / cc-pVDZ-JKFIT, counted with no device.
fn dims_of(xyz: &str) -> EriDims {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(xyz);
    let m = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    EriDims::count(&basis, Some(&aux))
}

/// The manager's budget of `dims` on two 40 GiB cards with `[eri]
/// mem_per_gpu` unset, beside a stand-in for every other step's device
/// memory on each card, and the final node, dry: each GPU's granted rows,
/// its share of the rows, and the bytes of the card's cap the plan leaves.
/// The stand-in is what the SCF and its inputs hold on gpu0 at `n` AOs,
/// 30 `n²` doubles (`docs/memory.md`, "Step scratch"), charged on each
/// card as a bound, and the metric, `n_aux²`. The host has no cap here: gly30's B, 183 GiB, is no question
/// of the cards'.
fn on_two_40_gib_cards(dims: &EriDims) -> Vec<(usize, usize, u64)> {
    let cap = Cap::resolve(None, Some(CARD_40), device_margin(CARD_40));
    assert_eq!(cap.used, 36 << 30);
    let caps = Caps {
        device: vec![cap; 2],
        host: Cap::resolve(None, None, 0),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
    let (n, q) = (dims.n_ao, dims.n_aux);
    let eri = EriManager::new(
        dims,
        1,
        2,
        None,
        (0.0, false, false),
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
    let row = (dims.n_col * 8) as u64;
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
        let dims = &dims_of(xyz);
        assert_eq!(dims.n_ao, n_ao, "{xyz}");
        let row = (dims.n_col * 8) as u64;
        let cards = on_two_40_gib_cards(dims);
        println!(
            "{xyz}: {} AOs, {} aux, rows of {row} bytes: resident {cards:?} (rows, share, \
             bytes left)",
            dims.n_ao, dims.n_aux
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

/// `dims`'s manager's budget on two GPUs with no key, each held to its own
/// device cap, on a host held to `host` bytes: accepted or not, the bytes given back, each GPU's granted
/// rows, and the table.
fn on_two_caps(dims: &EriDims, device: [u64; 2], host: u64) -> (bool, u64, Vec<u64>, String) {
    let cap = |bytes: u64| Cap {
        written: Some(bytes),
        used: bytes,
        reading: None,
    };
    let caps = Caps {
        device: device.iter().map(|&bytes| cap(bytes)).collect(),
        host: cap(host),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
    let _eri = EriManager::new(
        dims,
        1,
        2,
        None,
        (0.0, false, false),
        (0, 0),
        &ledger.budget("eri"),
    );
    let accepted = ledger.finish(&["eri"], &[vec![]]).is_ok();
    let row = (dims.n_col * 8) as u64;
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
    let dims = &dims_of("benzene.xyz");
    let (q, row) = (dims.n_aux as u64, (dims.n_col * 8) as u64);
    let shares = [q / 2 + q % 2, q / 2];
    let roomy = 1 << 40;
    // What each GPU holds beside its rows, from a plan with room for all.
    let (ok, given, rows, table) = on_two_caps(dims, [roomy; 2], roomy);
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
                    used: roomy,
                    reading: None,
                };
                2
            ],
            host: Cap {
                written: Some(roomy),
                used: roomy,
                reading: None,
            },
        };
        let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
        let _eri = EriManager::new(
            dims,
            1,
            2,
            None,
            (0.0, false, false),
            (0, 0),
            &ledger.budget("eri"),
        );
        ledger.finish(&["eri"], &[vec![]]).unwrap();
        (0..2).map(|gpu| ledger.device_total(gpu)).collect()
    };
    let (ok, given, rows, _) = on_two_caps(dims, [whole[0], whole[1]], roomy);
    assert!(ok && rows == shares && given == q * row, "exactly whole");
    for short in 0..2 {
        let mut device = [whole[0], whole[1]];
        device[short] -= 1;
        let (ok, given, rows, table) = on_two_caps(dims, device, roomy);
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
                "given back by its body, the rest kept: device {short}'s remainder holds {} of {} \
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
            if on_two_caps(dims, [roomy; 2], mid).0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };
    assert!(host >= q * row, "the host holds all of B at the build");
    // Both whole, so B is given back, and still refused a byte under.
    assert!(on_two_caps(dims, [roomy; 2], host).0);
    assert!(
        !on_two_caps(dims, [roomy; 2], host - 1).0,
        "a byte under the build's peak is refused, B given back or not"
    );
    // And a GPU a row short, a row kept: the same host cap, to the byte.
    let short = [whole[0] - 1, whole[1]];
    assert!(on_two_caps(dims, short, host).0);
    assert!(!on_two_caps(dims, short, host - 1).0);
}

/// Water's manager on a dry budget under a written device cap of
/// `device` bytes and a host cap of `host` (none when `None`), at `[eri]
/// mem_per_gpu = mem` or unset, with the fp32 copy or without: `None`
/// where the final node refuses, else the rows resident (with the key
/// unset, the whole rows the granted remainder holds, at `unit` bytes a
/// row), the `Output`s' device bytes before the final node, the
/// remainder's bytes, the heap's and the heap given back.
fn water_plan(
    dims: &EriDims,
    mem: Option<u64>,
    fp32: bool,
    (device, host): (u64, Option<u64>),
) -> Option<(usize, u64, u64, u64, u64)> {
    let caps = Caps {
        device: vec![Cap {
            written: Some(device),
            used: device,
            reading: None,
        }],
        host: Cap::resolve(host, None, 0),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    let eri = EriManager::new(
        dims,
        1,
        2,
        mem,
        (0.0, fp32, false),
        (0, 0),
        &ledger.budget("eri"),
    );
    let outputs = ledger.device_total(0);
    ledger.finish(&["eri"], &[vec![]]).ok()?;
    let unit = (dims.n_col * if fp32 { 12 } else { 8 }) as u64;
    let rows = match mem {
        Some(_) => eri.resident_rows()[0],
        None => (ledger.remainder(0) / unit) as usize,
    };
    Some((
        rows,
        outputs,
        ledger.remainder(0),
        ledger.heap_total(),
        ledger.given_back("eri"),
    ))
}

/// [`water_plan`] under a 4 GiB device cap and no host cap, which hold
/// water.
fn fp32_plan(dims: &EriDims, mem: Option<u64>, fp32: bool) -> (usize, u64, u64, u64, u64) {
    water_plan(dims, mem, fp32, (4 << 30, None)).expect("the caps hold water")
}

/// The host cap holds `eri`'s streamed rows alone on one GPU: with the
/// key unset, under device caps that leave every row, some and none, the
/// least host cap that accepts water's plan falls by exactly the rows
/// resident, in both precisions with the fp32 copy, and a byte under it
/// refuses. Before, the cap held all of B whatever was resident.
#[test]
fn on_one_gpu_the_host_cap_holds_the_streamed_rows_alone() {
    let dims = &dims_of("h2o.xyz");
    let q = dims.n_aux as u64;
    for fp32 in [false, true] {
        let unit = (dims.n_col * if fp32 { 12 } else { 8 }) as u64;
        // The device the plan holds beside its rows, from a roomy cap.
        let base = {
            let caps = Caps {
                device: vec![Cap {
                    written: Some(1 << 40),
                    used: 1 << 40,
                    reading: None,
                }],
                host: Cap::resolve(None, None, 0),
            };
            let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
            let _eri = EriManager::new(
                dims,
                1,
                2,
                None,
                (0.0, fp32, false),
                (0, 0),
                &ledger.budget("eri"),
            );
            ledger.finish(&["eri"], &[vec![]]).unwrap();
            ledger.device_total(0) - ledger.remainder(0)
        };
        // The least host cap that accepts, by bisection, at a device cap
        // leaving `k` rows and half a row over.
        let least_host = |k: u64| {
            let device = base + k * unit + unit / 2;
            let (mut lo, mut hi) = (0u64, 1u64 << 40);
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if water_plan(dims, None, fp32, (device, Some(mid))).is_some() {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let (rows, .., heap, given) = water_plan(dims, None, fp32, (device, Some(hi))).unwrap();
            assert_eq!((rows as u64, given), (k, 0), "{k} rows, nothing given back");
            assert_eq!(heap, (q - k) * unit, "{k} rows: the streamed rows' bytes");
            assert!(water_plan(dims, None, fp32, (device, Some(hi - 1))).is_none());
            hi
        };
        let none = least_host(0);
        for k in [1, q / 2, q] {
            assert_eq!(
                none - least_host(k),
                k * unit,
                "fp32 {fp32}: {k} rows resident"
            );
        }
    }
}

/// `[eri] fp32_copy` charges the copy at half again B's bytes: water's
/// plan streaming every row (the least `mem_per_gpu`), holding every row
/// (1 GiB), and with the key unset (the remainder of a 4 GiB cap, every
/// row) has 1.5 times the fp64 plan's heap, B's streamed rows, none
/// given back, and its resident rows 1.5 times the device bytes,
/// the ERI buffer and L unchanged. That the key absent or false leaves the
/// `eri` step's plan as it was is fb-steps' (`tests/host/eri_host.rs`).
#[test]
fn the_fp32_copy_charges_half_again_b_and_its_resident_rows() {
    let dims = &dims_of("h2o.xyz");
    let (q, b64) = (dims.n_aux, (8 * dims.n_aux * dims.n_col) as u64);
    // The least `[eri] mem_per_gpu`, a closed shell's one density at a
    // ring of two (the `eri` step's).
    let least = EriManager::least_mem_per_gpu(dims, 1, 2);
    for (what, mem) in [
        ("streamed", Some(least)),
        ("resident", Some(1 << 30)),
        ("unset", None),
    ] {
        let (off, on) = (fp32_plan(dims, mem, false), fp32_plan(dims, mem, true));
        println!("{what}: fp64 {off:?}, with the fp32 copy {on:?}");
        let rows = if what == "streamed" { 0 } else { q };
        assert_eq!((off.0, on.0), (rows, rows), "{what}: the rows resident");
        // The host copy, both precisions.
        let streamed = b64 * (q - rows) as u64 / q as u64;
        assert_eq!(
            (off.3, 2 * on.3),
            (streamed, 3 * streamed),
            "{what}: the heap"
        );
        // The resident rows' bytes on the device: in eri's `Output`s with
        // a limit, beside the same buffer and L; the granted remainder
        // without one.
        let (r64, r32) = match mem {
            Some(_) => (b64 * rows as u64 / q as u64, on.1 - off.1),
            None => (off.2, on.2 - off.2),
        };
        assert_eq!(r64, b64 * rows as u64 / q as u64, "{what}: the f64 rows");
        assert_eq!(2 * r32, r64, "{what}: the f32 rows, half again");
        // Nothing given back: the host never held a resident row.
        assert_eq!((off.4, on.4), (0, 0), "{what}: given back");
    }
}
