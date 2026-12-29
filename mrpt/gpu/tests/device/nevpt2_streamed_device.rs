//! `fb_mrpt::integrals::Streamed` on GPU 0 (tier 4): the class
//! walks over B_cv and B_vc streamed from the host, against the same
//! walks over the five blocks resident, on `qd_nevpt2/`'s
//! `h2co_ccpvdz_sa2` (6 core, 3 active, 29 virtual orbitals, two states).
//!
//! - **Forced runs**: the slots are sized under a cap of one byte
//!   (`with_tile_cap`), so each holds one row of B_cv, 29 aux rows: B_cv
//!   streams in six runs of one row and B_vc in eight of at most four,
//!   and every slab with B_cv or B_vc as Y (Sijrs's j, SrsiT's) is formed
//!   in as many tiles; the walks take batches of one row (`Batch::Width`).
//! - **Both host ends**: B over every orbital at its (core, virtual)
//!   corner, as the gradient's would be read, and B_cv's own doubles,
//!   B_vc the same read swapped, as `[nevpt2]` leaves them.
//! - **Forward**: SC's and PC's effective Hamiltonians of both states (the
//!   diagonal's eight classes of each, and the one pair's couplings both
//!   ways), each class energy and coupling within 1e-13 of the largest.
//! - **Backward**: SC's and PC's eight classes of the first state and the
//!   QD couplings' walks onto the whole Λ, all-electron and with one
//!   frozen orbital before the frame, within 1e-13 of Λ's largest element.
//! - **The bar** (`docs/nevpt2_gradient.md`, "The bars", its row "A walk
//!   in batches, an adjoint in tiles"): a run of X's rows and a tile of
//!   Y's regroup the gemms' sums over the slab's rows and columns, as the
//!   batches already do, so the two differ in the last bits alone.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use common::qd_point::{OnCard, Point, bar_buffers, ledger, load};
use fb_core_gpu::budget::{Budget, DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::integrals::{
    BHost, BlockSource, Counts, HostBlock, LambdaTarget, Streamed, streamed_scratch,
};
use fb_mrpt::nevpt2::qd::{pc_effective_hamiltonian, sc_effective_hamiltonian};
use fb_mrpt::nevpt2::sc::EnergyInputs;
use fb_mrpt::nevpt2::sc_adjoint::{self, EnergyBars};
use fb_mrpt::nevpt2::{pc, pc_adjoint, sc};

/// The streamed walks against the resident ones, relative to the largest
/// value compared.
const SAME_SUMS: f64 = 1e-13;
/// Two states, B_cv and B_vc each in three runs or more.
const CASE: &str = "h2co_ccpvdz_sa2";
/// The walks' batch.
const WIDTH: Batch = Batch::Width(1);
/// PC's conditioning floor: the round-off cut alone.
const FLOOR: f64 = 0.0;
/// The frozen orbitals before the correlated frame.
const FROZEN: [usize; 2] = [0, 1];

/// The host end the source reads: B over every orbital, or B_cv's own.
#[derive(Clone, Copy, Debug)]
enum End {
    Whole,
    Own,
}

/// B_cv's and B_vc's host blocks over `data`, `end`'s layout.
fn host_blocks<'a>(
    c: &Counts,
    end: End,
    data: &'a [f64],
) -> (BHost<'a, PinnedBuf<f64>>, [HostBlock; 2]) {
    let blocks = {
        let (q, nc, nv) = (c.aux, c.core, c.virt);
        match end {
            End::Whole => {
                let line = (nc + c.act + nv) * q;
                let at = (nc + c.act) * q;
                [
                    HostBlock {
                        at,
                        strides: [line, q],
                    },
                    HostBlock {
                        at,
                        strides: [q, line],
                    },
                ]
            }
            End::Own => [
                HostBlock {
                    at: 0,
                    strides: [nv * q, q],
                },
                HostBlock {
                    at: 0,
                    strides: [q, nv * q],
                },
            ],
        }
    };
    (BHost::Lent(data), blocks)
}

/// The doubles `end` lays B_cv and B_vc out of.
fn end_data(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    p: &Point,
    card: &OnCard,
    end: End,
) -> Vec<f64> {
    match end {
        End::Whole => p.b.clone(),
        End::Own => download(
            budget,
            0,
            gpu.stream(),
            &part(&card.blocks.cv, 0, card.blocks.cv.len()),
        )
        .unwrap(),
    }
}

/// A source's staging: two slots and a host end of the capped length.
struct Staging {
    slots: [DeviceBuf<f64>; 2],
    host: Option<PinnedBuf<f64>>,
}

impl Staging {
    fn new(budget: &Budget<'_>, c: &Counts) -> Staging {
        let len = streamed_scratch(c, 1);
        assert!(len < c.lens().cv, "the slot holds less than B_cv");
        Staging {
            slots: [budget.device::<f64>(0, len), budget.device::<f64>(0, len)],
            host: Some(budget.pinned::<f64>(0, len)),
        }
    }

    /// The source over `card`'s resident blocks and `blocks` on the host.
    fn source<'a>(
        &'a mut self,
        card: &'a OnCard,
        blocks: (BHost<'a, PinnedBuf<f64>>, [HostBlock; 2]),
    ) -> Streamed<'a, PinnedBuf<f64>> {
        let b = &card.blocks;
        let whole = |x: &'a DeviceBuf<f64>| part(x, 0, x.len());
        let [s0, s1] = &mut self.slots;
        let (l0, l1) = (s0.len(), s1.len());
        Streamed::new(
            [whole(&b.aa), whole(&b.ca), whole(&b.va)],
            blocks,
            [part_mut(s0, 0, l0), part_mut(s1, 0, l1)],
            &mut self.host,
        )
    }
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
    eprintln!("{what}: {worst:.1e} off the resident walk's, of its largest {largest:.1e}");
    assert!(largest > 0.0, "{what}: all zero");
    assert!(
        worst <= SAME_SUMS * largest,
        "{what}: the streamed walk is {worst:e} off the resident one, past {SAME_SUMS:e} of \
         {largest:e}"
    );
}

/// SC's and PC's effective Hamiltonians of every pair over `blocks`:
/// each element's class energies, then its total, SC's then PC's.
fn forward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, p, card): (&Counts, &Point, &OnCard),
    blocks: &impl BlockSource,
) -> Vec<f64> {
    let pairs: Vec<Option<EnergyInputs<'_>>> = card.pairs(p).into_iter().map(Some).collect();
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    let lw = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (sd, sp) = sc::class_energies_scratch(c, WIDTH).unwrap();
    let (pd, pp) = pc::class_energies_scratch(c, WIDTH, lw).unwrap();
    let mut work = budget.device::<f64>(0, sd.max(pd).max(1));
    let mut host = Some(budget.pinned::<f64>(0, sp.max(pp).max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut out = Vec::new();
    let sc =
        sc_effective_hamiltonian(gpu, c, blocks, &pairs, &[], WIDTH, &mut host, &mut work).unwrap();
    for e in sc.iter().flatten() {
        out.extend(e.classes.iter().map(|k| k.energy));
        out.push(e.total);
    }
    let pc = pc_effective_hamiltonian(
        gpu,
        c,
        blocks,
        &pairs,
        &[],
        WIDTH,
        FLOOR,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    for e in pc.iter().flatten() {
        out.extend(e.classes.iter().map(|k| k.energy));
        out.push(e.total);
    }
    assert_eq!(out.len(), 2 * 9 * p.n * p.n, "every element of both");
    out
}

/// A walk backwards the test runs: SC's or PC's eight classes of the
/// first state, or the QD couplings of every state.
#[derive(Clone, Copy, Debug)]
enum Walk {
    Sc,
    ScQd,
    Pc,
    PcQd,
}

/// `walk` over `blocks` at `p` onto `target`, its other bars into fresh
/// buffers.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, an arm a walk"
)]
fn backward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, p, card): (&Counts, &Point, &OnCard),
    blocks: &impl BlockSource,
    which: Walk,
    target: impl LambdaTarget,
) {
    let stream = gpu.stream();
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut bars: Vec<EnergyBars<'_>> = sets
        .iter_mut()
        .zip(cores.iter_mut().zip(virts.iter_mut()))
        .map(|((bufs, lens), (e_core, e_virt))| {
            let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
                unreachable!()
            };
            EnergyBars {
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
                e_core,
                e_virt,
            }
        })
        .collect();
    let pairs = card.pairs(p);
    // A fixed non-symmetric W̄.
    let w: Vec<f64> = (0..n * n).map(|k| 1.0 + 0.25 * k as f64).collect();
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    let lw = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = match which {
        Walk::Sc => sc_adjoint::class_energies_adjoint_scratch(c, WIDTH),
        Walk::ScQd => sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(c, WIDTH),
        Walk::Pc => pc_adjoint::class_energies_adjoint_scratch(c, WIDTH, lw),
        Walk::PcQd => pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(c, n, WIDTH, lw),
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    match which {
        Walk::Sc => sc_adjoint::class_energies_adjoint(
            gpu,
            c,
            blocks,
            &pairs[0],
            WIDTH,
            &mut bars[0],
            target,
            &mut host,
            &mut work,
        )
        .map(drop)
        .unwrap(),
        Walk::ScQd => sc_adjoint::sc_effective_hamiltonian_adjoint(
            gpu,
            c,
            blocks,
            &pairs,
            &w,
            WIDTH,
            &mut bars,
            target,
            |_, _, _| Ok(()),
            &mut host,
            &mut work,
        )
        .map(drop)
        .unwrap(),
        Walk::Pc => pc_adjoint::class_energies_adjoint(
            gpu,
            c,
            blocks,
            &pairs[0],
            WIDTH,
            FLOOR,
            &mut bars[0],
            target,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .map(drop)
        .unwrap(),
        Walk::PcQd => pc_adjoint::pc_effective_hamiltonian_adjoint(
            gpu,
            c,
            blocks,
            &pairs,
            &w,
            WIDTH,
            FLOOR,
            &mut bars,
            target,
            |_, _, _| Ok(()),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .map(drop)
        .unwrap(),
    }
}

/// Λ over `frozen` frozen orbitals from `add`.
fn onto_whole(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen): (&Counts, usize),
    add: impl FnOnce((&mut PartMut<'_, f64>, usize)),
) -> Vec<f64> {
    let len = c.aux * (frozen + c.core + c.act + c.virt).pow(2);
    let mut lambda = upload(budget, 0, gpu.stream(), &vec![0.0; len]).unwrap();
    add((&mut part_mut(&mut lambda, 0, len), frozen));
    download(budget, 0, gpu.stream(), &part(&lambda, 0, len)).unwrap()
}

/// Slow: `nevpt2_streamed_bars_device.rs`'s
/// `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_walk_over_streamed_cv_and_vc_is_the_resident_walk() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, p) = load(CASE);
    assert!(p.n >= 2, "{CASE} has a transition pair");
    let card = OnCard::new(&budget, gpu.stream(), &c, &p);
    let on = (&c, &p, &card);
    let resident = forward(&budget, &gpu, on, &card.blocks);
    let mut staging = Staging::new(&budget, &c);
    for end in [End::Whole, End::Own] {
        let data = end_data(&budget, &gpu, &p, &card, end);
        let source = staging.source(&card, host_blocks(&c, end, &data));
        let (run_cv, run_vc) = (
            streamed_scratch(&c, 1) / (c.virt * c.aux),
            streamed_scratch(&c, 1) / (c.core * c.aux),
        );
        assert!(
            c.core.div_ceil(run_cv) >= 3 && c.virt.div_ceil(run_vc) >= 3,
            "B_cv and B_vc stream in three runs or more"
        );
        let streamed = forward(&budget, &gpu, on, &source);
        same(&format!("{CASE} {end:?} forward"), &resident, &streamed);
        for which in [Walk::Sc, Walk::ScQd, Walk::Pc, Walk::PcQd] {
            for frozen in FROZEN {
                let frame = (&c, frozen);
                let want = onto_whole(&budget, &gpu, frame, |lambda| {
                    backward(&budget, &gpu, on, &card.blocks, which, lambda);
                });
                let got = onto_whole(&budget, &gpu, frame, |lambda| {
                    backward(&budget, &gpu, on, &source, which, lambda);
                });
                same(
                    &format!("{CASE} {end:?} {which:?} frozen {frozen}"),
                    &want,
                    &got,
                );
            }
        }
    }
}
