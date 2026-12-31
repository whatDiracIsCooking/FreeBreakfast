//! `fb_mrpt::integrals::StreamedBars` on GPU 0 (tier 4): SC's and
//! PC's eight classes of the first state walked backwards, and h2e's
//! adjoint of a random bar, onto the streamed bars, B_cv's and B_vc's
//! flushed onto Λ's host rows and the resident three added after by
//! `mo_blocks_adjoint`, against the same walks onto the whole Λ, on
//! `qd_nevpt2/`'s `h2co_ccpvdz_sa2` (6 core, 3 active, 29 virtual
//! orbitals), all-electron and with one frozen orbital before the frame.
//!
//! - **One slot a block**: the slots at the tile's whole cap hold B_cv
//!   and B_vc whole, over the resident blocks, so each slot is one flush
//!   onto a zeroed Λ, `x + 0` exact.
//! - **Three runs or more a block**: the slots sized under a cap of one
//!   byte (`with_tile_cap`), one row of B_cv (six runs) and four of B_vc
//!   (eight), over a `Streamed` source of the same slot length, so every
//!   run and tile the source hands a gemm is rows a slot holds; the whole
//!   Λ's walk reads the same source, so each gemm's products are the same
//!   in both.
//! - **The bar** is 1e-13 of Λ's largest element in both
//!   (`docs/nevpt2_gradient.md`, "The bars", its row "A walk in batches,
//!   an adjoint in tiles": the same sums). One slot a block is the block
//!   bars' own sums (`nevpt2_lambda_target_device.rs`): each element the
//!   same products, by one gemm onto a slot where the whole Λ takes a
//!   batch, but for B_vc's bar as X, which the whole Λ adds at B_cv's
//!   corner in turn with B_cv's and a slot adds after. In three runs or more the flushes regroup a walk's adds onto
//!   an element, whole gemms' outputs summed in the slot then added onto
//!   Λ, as a walk's batches and a streamed source's tiles regroup them
//!   (`nevpt2_streamed_device.rs`, at the same bar).
//! - **A run wider than its slot is refused**, the tile cap named: Sijrs's
//!   adjoint over the resident blocks hands Ȳ's gemm all six core rows of
//!   B_cv against a slot of one: an `InvalidConfig` naming the slot's rows
//!   and the cap, read on the host.
//!
//! The gate's case walks at one frozen orbital; all-electron beside it is
//! slow (`docs/testing.md`, "Slow cases").
//!
//! Measured on the gfx1200 (HIP): one slot within 2.7e-16 of Λ's largest
//! element, three runs or more within 1.0e-16, h2e's adjoint bit for bit;
//! 5 s.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use common::qd_point::{OnCard, Point, bar_buffers, ledger, load};
use fb_core_gpu::budget::{Budget, DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::integrals::{
    BHost, BlockSource, Counts, Drains, ExtBlock, HostBlock, LambdaTarget, MoBlocks, Streamed,
    StreamedBars, h2e_adjoint, h2e_scratch, mo_blocks_adjoint, slab_adjoint, streamed_scratch,
};
use fb_mrpt::nevpt2::adjoint::TILE_BYTES;
use fb_mrpt::nevpt2::pc_adjoint;
use fb_mrpt::nevpt2::sc_adjoint::{self, EnergyBars};

use crate::common;

/// The streamed bars against the whole Λ, relative to its largest
/// element.
const SAME_SUMS: f64 = 1e-13;
/// B_cv and B_vc each in three runs or more under the one-byte cap.
const CASE: &str = "h2co_ccpvdz_sa2";
/// The walks' batch.
const WIDTH: Batch = Batch::Width(1);
/// PC's conditioning floor: the round-off cut alone.
const FLOOR: f64 = 0.0;
/// The frozen orbitals before the correlated frame.
const FROZEN: [usize; 2] = [0, 1];

/// What is walked backwards: SC's or PC's eight classes of the first
/// state, or h2e's adjoint of a random bar.
#[derive(Clone, Copy, Debug)]
enum Walk {
    Sc,
    Pc,
    H2e,
}

/// Two device slots and a pinned host end, each `len` doubles.
struct Staging {
    slots: [DeviceBuf<f64>; 2],
    host: Option<PinnedBuf<f64>>,
}

impl Staging {
    fn new(budget: &Budget<'_>, len: usize) -> Self {
        Self {
            slots: [budget.device::<f64>(0, len), budget.device::<f64>(0, len)],
            host: Some(budget.pinned::<f64>(0, len)),
        }
    }

    /// The slots and the host end, lent.
    fn parts(&mut self) -> ([PartMut<'_, f64>; 2], &mut Option<PinnedBuf<f64>>) {
        let [s0, s1] = &mut self.slots;
        let (l0, l1) = (s0.len(), s1.len());
        ([part_mut(s0, 0, l0), part_mut(s1, 0, l1)], &mut self.host)
    }
}

/// B_cv's own doubles on the host, `[n_core][n_virt][Q]`, and B_vc the
/// same read swapped.
fn host_blocks<'a>(c: &Counts, data: &'a [f64]) -> (BHost<'a, PinnedBuf<f64>>, [HostBlock; 2]) {
    let (q, nv) = (c.aux, c.virt);
    (
        BHost::Lent(data),
        [
            HostBlock {
                at: 0,
                strides: [nv * q, q],
            },
            HostBlock {
                at: 0,
                strides: [q, nv * q],
            },
        ],
    )
}

/// `which` over `blocks` at `p` onto `target`, its other bars into fresh
/// buffers.
fn backward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, p, card): (&Counts, &Point, &OnCard),
    blocks: &impl BlockSource,
    which: Walk,
    target: impl LambdaTarget,
) {
    let stream = gpu.stream();
    if let Walk::H2e = which {
        let n = h2e_scratch(c.act);
        let bar: Vec<f64> = (0..n)
            .map(|k| ((k * 7919) % 211) as f64 / 105.0 - 1.0)
            .collect();
        let bar = upload(budget, 0, stream, &bar).unwrap();
        let mut scratch = budget.device::<f64>(0, n);
        h2e_adjoint(gpu, c, blocks, &bar, target, &mut scratch).unwrap();
        return;
    }
    let (mut bufs, lens) = bar_buffers(budget, stream, p);
    let mut e_core = vec![0.0; c.core];
    let mut e_virt = vec![0.0; c.virt];
    let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
        unreachable!()
    };
    let mut bars = EnergyBars {
        h1e: part_mut(h1e, 0, lens[0]),
        h2e: part_mut(h2e, 0, lens[1]),
        h1e_v_sr: part_mut(sr, 0, lens[2]),
        h1e_v_si: part_mut(si, 0, lens[3]),
        h1e_v_sir: part_mut(sir, 0, lens[4]),
        dm1: part_mut(dm1, 0, lens[5]),
        dm2: part_mut(dm2, 0, lens[6]),
        dm3: part_mut(dm3, 0, lens[7]),
        f3ca: part_mut(f3ca, 0, lens[8]),
        f3ac: part_mut(f3ac, 0, lens[9]),
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    let pairs = card.pairs(p);
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    let lw = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = match which {
        Walk::Sc => sc_adjoint::class_energies_adjoint_scratch(c, WIDTH),
        _ => pc_adjoint::class_energies_adjoint_scratch(c, WIDTH, lw),
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    match which {
        Walk::Sc => sc_adjoint::class_energies_adjoint(
            gpu, c, blocks, &pairs[0], WIDTH, &mut bars, target, &mut host, &mut work,
        )
        .map(drop)
        .unwrap(),
        _ => pc_adjoint::class_energies_adjoint(
            gpu,
            c,
            blocks,
            &pairs[0],
            WIDTH,
            FLOOR,
            &mut bars,
            target,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .map(drop)
        .unwrap(),
    }
}

/// Λ over `frozen` frozen orbitals from `which` onto the whole Λ.
fn onto_whole(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    on: (&Counts, &Point, &OnCard),
    blocks: &impl BlockSource,
    (which, frozen): (Walk, usize),
) -> Vec<f64> {
    let c = on.0;
    let len = c.aux * (frozen + c.core + c.act + c.virt).pow(2);
    let mut lambda = upload(budget, 0, gpu.stream(), &vec![0.0; len]).unwrap();
    backward(
        budget,
        gpu,
        on,
        blocks,
        which,
        (&mut part_mut(&mut lambda, 0, len), frozen),
    );
    download(budget, 0, gpu.stream(), &part(&lambda, 0, len)).unwrap()
}

/// Λ over `frozen` frozen orbitals from `which` onto the streamed bars
/// over `staging`'s slots and host end, flushed, then the resident bars
/// added by `mo_blocks_adjoint`.
fn onto_streamed(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    on: (&Counts, &Point, &OnCard),
    blocks: &impl BlockSource,
    (which, frozen): (Walk, usize),
    staging: &mut Staging,
) -> Vec<f64> {
    let c = on.0;
    let stream = gpu.stream();
    let len = c.aux * (frozen + c.core + c.act + c.virt).pow(2);
    let mut lambda = vec![0.0; len];
    let lens = c.lens();
    let zeros = |n: usize| upload(budget, 0, stream, &vec![0.0; n]).unwrap();
    let (mut aa, mut ca, mut va) = (zeros(lens.aa), zeros(lens.ca), zeros(lens.va));
    {
        let (slots, host) = staging.parts();
        let drains = Drains::new(vec![(&mut lambda[..]).into()], frozen, host);
        let mut bars = StreamedBars::new(
            *c,
            [
                part_mut(&mut aa, 0, lens.aa),
                part_mut(&mut ca, 0, lens.ca),
                part_mut(&mut va, 0, lens.va),
            ],
            slots,
            &drains,
            0,
        );
        backward(budget, gpu, on, blocks, which, &mut bars);
        bars.flush(gpu).unwrap();
    }
    let mut whole = upload(budget, 0, stream, &lambda).unwrap();
    let none = part(&aa, 0, 0);
    let resident: MoBlocks<Part<'_, f64>> = MoBlocks {
        aa: part(&aa, 0, lens.aa),
        ca: part(&ca, 0, lens.ca),
        va: part(&va, 0, lens.va),
        cv: none,
        vc: none,
    };
    mo_blocks_adjoint(
        gpu,
        c,
        &resident,
        &none,
        &none,
        (&mut part_mut(&mut whole, 0, len), frozen),
    )
    .unwrap();
    download(budget, 0, stream, &part(&whole, 0, len)).unwrap()
}

/// The largest difference of `got` from `want` over the largest of
/// `want`, asserted within `SAME_SUMS`.
fn same(what: &str, want: &[f64], got: &[f64]) {
    assert_eq!(want.len(), got.len(), "{what}: the lengths");
    let largest = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = want
        .iter()
        .zip(got)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!(
        "{what}: {:.1e} of Λ's largest {largest:.1e} off the whole Λ's",
        worst / largest
    );
    assert!(largest > 0.0, "{what}: all zero");
    assert!(
        worst <= SAME_SUMS * largest,
        "{what}: the streamed bars are {worst:e} off the whole Λ, past {SAME_SUMS:e} of \
         {largest:e}"
    );
}

/// One slot a block and three runs or more a block, at each of `frozen`.
fn streamed_bars_are_the_whole_lambda(frozen: &[usize]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, p) = load(CASE);
    let card = OnCard::new(&budget, gpu.stream(), &c, &p);
    let on = (&c, &p, &card);

    // One slot a block, over the resident blocks.
    let whole_len = streamed_scratch(&c, TILE_BYTES);
    assert_eq!(whole_len, c.lens().cv, "a slot holds B_cv whole");
    let mut one = Staging::new(&budget, whole_len);
    for which in [Walk::Sc, Walk::Pc, Walk::H2e] {
        for &frozen in frozen {
            let want = onto_whole(&budget, &gpu, on, &card.blocks, (which, frozen));
            let got = onto_streamed(&budget, &gpu, on, &card.blocks, (which, frozen), &mut one);
            same(&format!("{which:?} frozen {frozen}, one slot"), &want, &got);
        }
    }

    // Three runs or more a block, over a source of the same slots.
    let len = streamed_scratch(&c, 1);
    let (run_cv, run_vc) = (len / (c.virt * c.aux), len / (c.core * c.aux));
    assert!(
        c.core.div_ceil(run_cv) >= 3 && c.virt.div_ceil(run_vc) >= 3,
        "B_cv's and B_vc's bars in three runs or more"
    );
    let data = download(
        &budget,
        0,
        gpu.stream(),
        &part(&card.blocks.cv, 0, c.lens().cv),
    )
    .unwrap();
    let mut source_staging = Staging::new(&budget, len);
    let b = &card.blocks;
    let (source_slots, source_host) = source_staging.parts();
    let source = Streamed::new(
        [
            part(&b.aa, 0, b.aa.len()),
            part(&b.ca, 0, b.ca.len()),
            part(&b.va, 0, b.va.len()),
        ],
        host_blocks(&c, &data),
        source_slots,
        source_host,
    );
    let mut runs = Staging::new(&budget, len);
    for which in [Walk::Sc, Walk::Pc, Walk::H2e] {
        for &frozen in frozen {
            let want = onto_whole(&budget, &gpu, on, &source, (which, frozen));
            let got = onto_streamed(&budget, &gpu, on, &source, (which, frozen), &mut runs);
            same(
                &format!("{which:?} frozen {frozen}, runs of {run_cv} and {run_vc} rows"),
                &want,
                &got,
            );
        }
    }
}

/// At one frozen orbital, the gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs_frozen_1() {
    streamed_bars_are_the_whole_lambda(&[1]);
}

/// All-electron and at one frozen orbital, slow ("Slow cases"): the gate
/// runs one frozen orbital.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs() {
    if fb_core::testing::fast_tests() {
        return;
    }
    streamed_bars_are_the_whole_lambda(&FROZEN);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_run_wider_than_its_slot_is_refused_naming_the_cap() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, p) = load(CASE);
    let card = OnCard::new(&budget, gpu.stream(), &c, &p);
    let len = streamed_scratch(&c, 1);
    assert!(
        len / (c.virt * c.aux) < c.core,
        "the slot holds less than B_cv"
    );
    let mut staging = Staging::new(&budget, len);
    let lens = c.lens();
    let zeros = |n: usize| upload(&budget, 0, gpu.stream(), &vec![0.0; n]).unwrap();
    let (mut aa, mut ca, mut va) = (zeros(lens.aa), zeros(lens.ca), zeros(lens.va));
    let mut lambda = vec![0.0; c.aux * (c.core + c.act + c.virt).pow(2)];
    let (slots, host) = staging.parts();
    let drains = Drains::new(vec![(&mut lambda[..]).into()], 0, host);
    let mut bars = StreamedBars::new(
        c,
        [
            part_mut(&mut aa, 0, lens.aa),
            part_mut(&mut ca, 0, lens.ca),
            part_mut(&mut va, 0, lens.va),
        ],
        slots,
        &drains,
        0,
    );
    // Sijrs over one core row: Ȳ's gemm writes every core row of B_cv.
    let block = ExtBlock::Sijrs;
    let shape = block.shape(&c);
    let bar = zeros(shape.iter().product::<usize>() / shape[block.batch_axis()]);
    let mut scratch = budget.device::<f64>(0, block.scratch(&c, 1).max(1));
    let err = slab_adjoint(
        &gpu,
        &c,
        &card.blocks,
        block,
        0..1,
        &bar,
        &mut bars,
        &mut scratch,
    )
    .unwrap_err()
    .to_string();
    eprintln!("refused: {err}");
    assert!(
        err.contains("past its slot") && err.contains("tile cap ([nevpt2] tile_mib"),
        "the refusal names the slot and the cap: {err}"
    );
}
