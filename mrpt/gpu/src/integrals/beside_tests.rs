//! A streamed source's fetch and the streamed bars' drain beside the
//! kernels' stream, on GPU 0 (tier 4), against the host's own doubles, and
//! with one wait of a slot's reuse left out at a time.
//!
//! - **Exact.** The products are copies and the sums are of integers, so
//!   every order of the adds gives the same doubles, and each case is
//!   compared bit for bit, beside and serial, with the slots NaN before a
//!   copy writes them.
//! - **A missing fork** is played by holding the kernels' stream
//!   ([`Stream::capture`]) while the side copy runs to its end, then
//!   letting it go: the copy up lands in a slot its last reader has not
//!   read, the copy down leaves before the products.
//! - **The fork is there**: with it, a side copy made while the kernels'
//!   stream is held is held too, so the walk's own wait for it is refused
//!   ([`refused`]). Without it the copy runs and lands, whatever the
//!   timing, and the walk goes on to its end.
//! - **A missing landing** is played by the slot's next user running first
//!   ([`Plant::Landing`]).
//!
//! No case waits a time or repeats: each plant, and each fork deleted from
//! its module, fails by the order alone.

#![expect(clippy::panic_in_result_fn, reason = "a test module")]

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, PartMut, Stream, part, part_mut};
use fb_core_gpu::testing::{download, ledger, upload};

use super::left_out::{PLANT, Plant};
use super::source::with_spare;
use super::*;

/// Six core rows of B_cv, 20 doubles each, and four of B_vc, 30 each.
const COUNTS: Counts = Counts {
    aux: 5,
    core: 6,
    act: 2,
    virt: 4,
};
/// The frozen orbitals before the frame.
const FROZEN: usize = 1;
/// The orbitals of Λ and of B.
const N_MO: usize = 13;
/// Two slots of 48 doubles, cut in three of 32: a row of either block.
const SOURCE: usize = 96;

/// `seed`'s `n` integers of either sign, no zero among them.
fn integers(seed: usize, n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| ((k * 7919 + seed * 104_729) % 1999) as f64 - 999.5)
        .map(|x| 2.0 * x)
        .collect()
}

/// `len` doubles on gpu0, each a NaN.
fn nans(budget: &Budget<'_>, gpu: &GpuResources, len: usize) -> DeviceBuf<f64> {
    upload(budget, 0, gpu.stream(), &[f64::NAN].repeat(len)).unwrap()
}

/// Everything enqueued on `stream` run.
#[expect(
    clippy::disallowed_methods,
    reason = "a test orders the side copy before the kernels by waiting for it"
)]
fn run_out(stream: &Stream) {
    stream.sync().unwrap();
}

/// Panics unless `walk` stops at the host's wait for a side copy: the copy
/// is in the hold of the kernels' stream it was forked from, where the
/// runtime refuses the wait (`ForkStream`'s "Graph capture").
///
/// The walk has a thread of its own: the refusal stays the thread's last
/// error, which the next kernel launch there would return as its status.
#[track_caller]
#[expect(
    clippy::disallowed_methods,
    reason = "a refused wait's last error ends with its thread"
)]
fn refused<T: Send>(walk: impl FnOnce() -> Result<T> + Send, what: &str) {
    let of = std::thread::scope(|s| s.spawn(walk).join());
    match of.expect("the walk returns") {
        Ok(_) => panic!("{what}: the side copy landed while the kernels' stream was held"),
        Err(e) => {
            let e = e.to_string();
            assert!(e.contains("wwr_event_synchronize"), "{what}: {e}");
        }
    }
}

/// B's two blocks over every orbital of a `[p][q][Q]` B.
fn corners() -> [HostBlock; 2] {
    let (q, line) = (COUNTS.aux, N_MO * COUNTS.aux);
    let (core, virt) = (FROZEN, FROZEN + COUNTS.core + COUNTS.act);
    let strides = [line, q];
    [
        HostBlock {
            at: core * line + virt * q,
            strides,
        },
        HostBlock {
            at: virt * line + core * q,
            strides,
        },
    ]
}

/// `run`'s doubles in the host B `b`.
fn rows_of(b: &[f64], run: &Run) -> Vec<f64> {
    let HostBlock { at, strides } = corners()[usize::from(run.block == Mo::Vc)];
    let line = run.block.extents(&COUNTS)[1] * COUNTS.aux;
    run.rows
        .clone()
        .flat_map(|x| b[at + x * strides[0]..][..line].to_vec())
        .collect()
}

fn run(block: Mo, row: usize) -> Run {
    Run {
        block,
        rows: row..row + 1,
    }
}

/// What a source hands, `calls` its pairs in order with the pair each is
/// told comes next; `held` holds the kernels' stream over those calls
/// until the side stream has run out. Each pair's doubles as the products
/// read them, and as they are in B.
///
/// # Errors
/// A call's, a landing refused in the hold among them.
fn handed(
    calls: &[([Run; 2], bool)],
    owned: bool,
    beside: bool,
    held: Range<usize>,
) -> Result<Vec<(Vec<f64>, Vec<f64>)>> {
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let side = ForkStream::new(0);
    let b = integers(1, N_MO * N_MO * COUNTS.aux);
    let mut b_end = Some(budget.pinned::<f64>(0, b.len()));
    b_end.as_mut().unwrap().copy_from_slice(&b);
    let mut end = Some(budget.pinned::<f64>(0, SOURCE / 2));
    let mut slots = nans(&budget, &gpu, SOURCE);
    let room = 2 * 30;
    let mut out = nans(&budget, &gpu, calls.len() * room);
    {
        let none = budget.device::<f64>(0, 0);
        let resident = [part(&none, 0, 0); 3];
        let from: BHost<'_, PinnedBuf<f64>> = if owned {
            BHost::Owned(&mut b_end)
        } else {
            BHost::Lent(&b)
        };
        let source = Streamed::beside(
            &COUNTS,
            resident,
            (from, corners()),
            part_mut(&mut slots, 0, SOURCE),
            beside.then_some(&side),
            &mut end,
        );
        let mut capture = None;
        for (t, (pair, told)) in calls.iter().enumerate() {
            if t == held.start && !held.is_empty() {
                capture = Some(gpu.stream().capture().unwrap());
            }
            let next = calls.get(t + 1).filter(|_| *told).map(|(next, _)| next);
            source.operands(&gpu, &COUNTS, pair.clone(), next, |x, y| {
                for (k, of) in [x, y].into_iter().enumerate() {
                    let at = (2 * t + k) * 30;
                    let mut to = part_mut(&mut out, at, of.len());
                    gpu.stream().copy_device(&mut to, &of)?;
                }
                Ok(())
            })?;
            if t + 1 == held.end
                && let Some(capture) = capture.take()
            {
                run_out(side.stream());
                drop(capture.launch().unwrap());
            }
        }
    }
    assert!(end.is_some(), "the staging end is home after the last call");
    assert!(
        !owned || b_end.as_deref() == Some(&b[..]),
        "B is home, whole"
    );
    let out = download(&budget, 0, gpu.stream(), &part(&out, 0, out.len())).unwrap();
    let pairs = calls.iter().zip(out.chunks(room));
    Ok(pairs
        .map(|((pair, _), got)| {
            let [x, y] = pair.each_ref().map(|r| rows_of(&b, r));
            let read = [&got[..x.len()], &got[30..30 + y.len()]].concat();
            (read, [x, y].concat())
        })
        .collect())
}

/// Two sweeps of B_cv's rows against B_vc's tiles, each told the next.
fn sweeps() -> Vec<([Run; 2], bool)> {
    let sweep = |_| (0..COUNTS.core).flat_map(|x| (0..COUNTS.virt).map(move |y| (x, y)));
    (0..2)
        .flat_map(sweep)
        .map(|(x, y)| ([run(Mo::Cv, x), run(Mo::Vc, y)], true))
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_fetch_beside_the_gemms_hands_bs_own_doubles() {
    for owned in [true, false] {
        for beside in [false, true] {
            for (t, (got, want)) in handed(&sweeps(), owned, beside, 0..0)
                .unwrap()
                .iter()
                .enumerate()
            {
                assert_eq!(got, want, "owned {owned}, beside {beside}, call {t}");
            }
        }
    }
}

/// B_vc's row 0 is read last in call 2, and call 3's fetch ahead takes its
/// slot: forked, the copy waits with call 2's product, so call 4's landing
/// is refused; unforked, it runs while that product waits.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_fetch_not_forked_from_the_gemms_overwrites_what_they_read() {
    let pair = |y| [run(Mo::Cv, 0), run(Mo::Vc, y)];
    let calls = [
        (pair(0), false),
        (pair(1), false),
        (pair(0), false),
        (pair(1), true),
        (pair(2), false),
    ];
    for owned in [true, false] {
        for (t, (got, want)) in handed(&calls, owned, true, 0..0)
            .unwrap()
            .iter()
            .enumerate()
        {
            assert_eq!(got, want, "forked, owned {owned}, call {t}");
        }
        refused(
            || handed(&calls, owned, true, 2..5),
            &format!("forked, owned {owned}"),
        );
        PLANT.set(Some(Plant::Fork));
        let planted = handed(&calls, owned, true, 2..4).unwrap();
        PLANT.set(None);
        let wrong: Vec<bool> = planted.iter().map(|(got, want)| got != want).collect();
        assert_eq!(
            wrong,
            [false, false, true, false, false],
            "the slot's last reader alone read the next run, owned {owned}"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_fetch_read_before_it_lands_is_caught() {
    PLANT.set(Some(Plant::Landing));
    let planted = handed(&sweeps(), true, true, 0..0).unwrap();
    PLANT.set(None);
    let wrong = planted.iter().filter(|(got, want)| got != want).count();
    assert!(
        wrong > planted.len() / 2,
        "{wrong} of {} calls read a slot no copy wrote",
        planted.len()
    );
}

/// What two seeds' bars leave on each Λ.
struct Drained {
    /// Λ, its device rows put back in place.
    got: Vec<f64>,
    want: Vec<f64>,
}

/// `lambda` with twice each of `blocks`' bars, B_cv's and B_vc's in
/// `bars`, at B_cv's corner.
fn wanted(mut lambda: Vec<f64>, blocks: &[Mo], bars: [&[f64]; 2]) -> Vec<f64> {
    let q = COUNTS.aux;
    for &m in blocks {
        let ny = m.extents(&COUNTS)[1];
        let ([x0, y0], swapped) = m.corner(&COUNTS, FROZEN);
        for (at, b) in bars[usize::from(m == Mo::Vc)].iter().enumerate() {
            let (x, y) = (at / (ny * q), at / q % ny);
            let (p, r) = if swapped { (y, x) } else { (x, y) };
            lambda[((x0 + p) * N_MO + y0 + r) * q + at % q] += 2.0 * b;
        }
    }
    lambda
}

/// Two passes over every row of `blocks`, seed 0 and 1 in turn, onto two
/// Λ of `on_card` rows on gpu0, `held` with the kernels' stream held until
/// the last copy down has run.
///
/// # Errors
/// A drain's, a landing refused in the hold among them.
fn drained(blocks: &[Mo], on_card: usize, beside: bool, held: bool) -> Result<[Drained; 2]> {
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let side = ForkStream::new(0);
    let (q, row) = (COUNTS.aux, N_MO * COUNTS.aux);
    let len = N_MO * row;
    // Each seed's two slots of 40, or of 32 with a spare.
    let total = 160;
    let each = if beside {
        with_spare(&COUNTS, total, 2).unwrap()
    } else {
        40
    };
    let mut slots: Vec<_> = (0..5).map(|_| nans(&budget, &gpu, each)).collect();
    let mut end = Some(budget.pinned::<f64>(0, each));
    let mut lambdas = [integers(2, len), integers(3, len)];
    let mut cards = lambdas
        .each_ref()
        .map(|l| upload(&budget, 0, gpu.stream(), &l[..on_card * row]).unwrap());
    let zeros = |n: usize| upload(&budget, 0, gpu.stream(), &[0.0].repeat(n)).unwrap();
    let lens = COUNTS.lens();
    let mut resident = [0, 1].map(|_| [zeros(lens.aa), zeros(lens.ca), zeros(lens.va)]);
    let products: Vec<_> = (0..4)
        .map(|k| {
            let bar = integers(10 + k, lens.cv);
            let up = upload(&budget, 0, gpu.stream(), &bar).unwrap();
            (bar, up)
        })
        .collect();
    let block = |m: Mo| usize::from(m == Mo::Vc);
    let wants = [0, 1].map(|seed| {
        let bars = [0, 1].map(|k| &products[2 * seed + k].0[..]);
        wanted(lambdas[seed].clone(), blocks, bars)
    });
    {
        let mut rows = Vec::new();
        for (host, card) in lambdas.iter_mut().zip(cards.iter_mut()) {
            let n = card.len();
            rows.push(LambdaRows::new([Some(whole(card, n)), None], host, row));
        }
        let mut drains = Drains::new(rows, FROZEN, &mut end);
        let (spare, own) = slots.split_first_mut().unwrap();
        if beside {
            drains = drains.beside(whole(spare, each), &side);
        }
        let mut bars: Vec<_> = own
            .chunks_mut(2)
            .zip(resident.iter_mut())
            .enumerate()
            .map(|(seed, (two, resident))| {
                let [cv, vc] = two else { unreachable!() };
                let resident = resident.each_mut().map(|r| {
                    let n = r.len();
                    whole(r, n)
                });
                let slots = [whole(cv, each), whole(vc, each)];
                StreamedBars::new(COUNTS, resident, slots, &drains, seed)
            })
            .collect();
        let capture = held.then(|| gpu.stream().capture().unwrap());
        for _pass in 0..2 {
            for (&m, x) in blocks
                .iter()
                .flat_map(|m| (0..m.extents(&COUNTS)[0]).map(move |x| (m, x)))
            {
                let line = m.extents(&COUNTS)[1] * q;
                for (seed, bars) in bars.iter_mut().enumerate() {
                    bars.open(&gpu, &COUNTS, m, x..x + 1)?;
                    let (mut onto, stride, swapped) = bars.seat(&COUNTS, m, [x, 0]);
                    assert_eq!((stride, swapped), (line, false), "rows with no gap");
                    let from = part(&products[2 * seed + block(m)].1, x * line, line);
                    fb_recipes::axpy(&gpu, 1.0, &from, &mut part_mut(&mut onto, 0, line)).unwrap();
                }
            }
        }
        for bars in &mut bars {
            bars.flush(&gpu)?;
        }
        if let Some(capture) = capture {
            drop(capture.launch().unwrap());
        }
    }
    assert!(end.is_some(), "the host end is home after the flush");
    let mut wants = wants.into_iter();
    let mut cards = cards.iter();
    Ok(lambdas.map(|mut got| {
        let card = cards.next().unwrap();
        let card = download(&budget, 0, gpu.stream(), &part(card, 0, card.len())).unwrap();
        got[..card.len()].copy_from_slice(&card);
        Drained {
            got,
            want: wants.next().unwrap(),
        }
    }))
}

/// The first `n` doubles of `of`, to write.
fn whole(of: &mut DeviceBuf<f64>, n: usize) -> PartMut<'_, f64> {
    part_mut(of, 0, n)
}

/// Λ's rows on gpu0: none, the frozen and two of the core's, the core's
/// every one, all.
const ON_CARD: [usize; 4] = [0, 3, 7, N_MO];

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_drain_beside_the_gemms_adds_each_seeds_own_bars() {
    for on_card in ON_CARD {
        for beside in [false, true] {
            for (seed, of) in drained(&[Mo::Cv, Mo::Vc], on_card, beside, false)
                .unwrap()
                .iter()
                .enumerate()
            {
                assert!(
                    of.got == of.want,
                    "{on_card} rows on gpu0, beside {beside}, seed {seed}"
                );
            }
        }
    }
}

/// B_cv's slot and B_vc's, which lands with its pair swapped, each with
/// `plant` left out: every host row of the block's corner of Λ is wrong
/// and every row on gpu0, added by a permute, right.
fn a_drain_is_caught(plant: Plant) {
    let (first, last) = (3, FROZEN + COUNTS.core);
    let row = N_MO * COUNTS.aux;
    for m in [Mo::Cv, Mo::Vc] {
        PLANT.set(Some(plant));
        let planted = drained(&[m], first, true, plant == Plant::Fork).unwrap();
        PLANT.set(None);
        for (seed, of) in planted.iter().enumerate() {
            let wrong: Vec<usize> = (0..N_MO)
                .filter(|p| of.got[p * row..][..row] != of.want[p * row..][..row])
                .collect();
            let host: Vec<usize> = (first..last).collect();
            assert_eq!(wrong, host, "{plant:?} left out, {m:?}, seed {seed}");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_drain_not_forked_from_the_gemms_is_caught_in_either_block() {
    for m in [Mo::Cv, Mo::Vc] {
        refused(|| drained(&[m], 3, true, true), &format!("forked, {m:?}"));
    }
    a_drain_is_caught(Plant::Fork);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_slot_reused_before_its_drain_lands_is_caught_in_either_block() {
    a_drain_is_caught(Plant::Landing);
}

/// The cut takes no double more than the slots it cuts, holds a row of
/// each block in every slot, and is none where the block moves once.
#[test]
fn a_spare_slot_is_cut_from_the_slots_own_doubles() {
    let row = COUNTS.aux * COUNTS.core.max(COUNTS.virt);
    for seeds in 1..4 {
        for len in 2 * seeds..1000 {
            let slot = len / (2 * seeds);
            match with_spare(&COUNTS, len, seeds) {
                Some(each) => {
                    assert!((2 * seeds + 1) * each <= len && row <= each);
                    assert!(slot < COUNTS.lens().cv);
                }
                None => assert!(slot >= COUNTS.lens().cv || len / (2 * seeds + 1) < row),
            }
        }
    }
}
