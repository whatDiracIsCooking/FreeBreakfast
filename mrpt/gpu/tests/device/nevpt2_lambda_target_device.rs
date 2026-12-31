//! `fb_mrpt::integrals`' Λ target on GPU 0 (tier 4): every
//! adjoint and every class walk backwards onto the block bars, then
//! `mo_blocks_adjoint_rows` onto a zeroed Λ in three runs of its rows,
//! against the same call onto the whole Λ, with no frozen orbital and with
//! one before the correlated frame.
//!
//! - **The walks** (`docs/nevpt2_gradient.md`, "The reverse pass and the
//!   orbital source term"): SC's eight classes and PC's eight of one state
//!   (`sc_adjoint::class_energies_adjoint`,
//!   `pc_adjoint::class_energies_adjoint`), and the QD couplings of two,
//!   whose transition pairs walk the same classes
//!   (`sc_effective_hamiltonian_adjoint`,
//!   `pc_effective_hamiltonian_adjoint`), on `qd_nevpt2/`'s
//!   `h6_631g_sa2` (`common::qd_point`), each slab walked in batches of two
//!   so a bar lands past its block's first row. The frozen frame is the
//!   same walk, its Λ one orbital wider: what a frozen core changes in a
//!   walk is where its bars land.
//! - **h2e's and every slab's adjoint** over a random B in Λ's layout and
//!   random bars, in `nevpt2_integrals_adjoint_device.rs`'s two frames; and
//!   by duality on the new target, ⟨Λ, D⟩ against the three-point
//!   difference `(⟨bar, f(B + D)⟩ − ⟨bar, f(B − D)⟩) / 2`, exact in
//!   arithmetic for a quadratic, within 1e-12 of the sum of the inner
//!   products' terms' magnitudes.
//! - **The rows form of the builders' bars**, the five blocks', B_cc's and
//!   B_vv's diagonal's, in three runs against `mo_blocks_adjoint` whole.
//! - **The bar** is 1e-13 of Λ's largest element (`docs/nevpt2_gradient.md`,
//!   "The bars", its row "A walk in batches, an adjoint in tiles"): each element gets the same
//!   products, stored densely first, and x + 0 is exact. A gemm onto a
//!   block bar is one gemm where onto the whole Λ it is a batch
//!   (`fb_mrpt::integrals`, "The adjoints"), so this holds the two forms
//!   to each other. B_vc's bar as a slab's X the whole Λ adds at B_cv's
//!   corner in turn with B_cv's, and a block bar adds after.
//!
//! Measured on the RTX 3080 (CUDA): the block bars by rows within 3.5e-16
//! of Λ's largest element (most of them bit for bit), duality within
//! 1e-16; 3 s.

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use common::qd_point::{OnCard, Point, bar_buffers, corner, ledger, load};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Part, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::integrals::{
    Counts, ExtBlock, LambdaTarget, MoBlocks, h2e, h2e_adjoint, h2e_scratch, mo_blocks_adjoint,
    mo_blocks_adjoint_rows, slab, slab_adjoint,
};
use fb_mrpt::nevpt2::pc_adjoint;
use fb_mrpt::nevpt2::sc_adjoint::{self, EnergyBars};

use crate::common;

/// The block bars onto Λ against the whole Λ, relative to its largest
/// element.
const SAME_SUMS: f64 = 1e-13;
/// Duality's bar, relative to the inner products' terms.
const DUALITY: f64 = 1e-12;
/// The walks' case, two states.
const CASE: &str = "h6_631g_sa2";
/// The frozen orbitals before the correlated frame.
const FROZEN: [usize; 2] = [0, 1];
/// The slabs' batch in the walks.
const WIDTH: Batch = Batch::Width(2);
/// PC's conditioning floor: the round-off cut alone.
const FLOOR: f64 = 0.0;

/// The adjoints' two frames: the counts and the frozen orbitals before
/// them.
const FRAMES: [(Counts, usize); 2] = [
    (
        Counts {
            aux: 7,
            core: 2,
            act: 3,
            virt: 4,
        },
        1,
    ),
    (
        Counts {
            aux: 6,
            core: 4,
            act: 2,
            virt: 5,
        },
        0,
    ),
];

/// A deterministic stream of values in [−1, 1).
// Stays: xorshift64*, not `fb_core::testing::Seeded`'s xorshift64 (13, 7, 17).
struct Random(u64);

impl Random {
    fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| {
                // xorshift64*
                self.0 ^= self.0 >> 12;
                self.0 ^= self.0 << 25;
                self.0 ^= self.0 >> 27;
                let bits = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
                bits as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }
}

/// The frame's orbital count over every orbital.
fn n_mo(c: &Counts, frozen: usize) -> usize {
    frozen + c.core + c.act + c.virt
}

fn zeros(budget: &Budget<'_>, gpu: &GpuResources, len: usize) -> DeviceBuf<f64> {
    upload(budget, 0, gpu.stream(), &vec![0.0; len]).unwrap()
}

/// Zeroed bars on the five blocks, each `Counts::lens`' length.
fn zero_bars(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts) -> MoBlocks<DeviceBuf<f64>> {
    let lens = c.lens();
    let z = |len| zeros(budget, gpu, len);
    MoBlocks {
        aa: z(lens.aa),
        ca: z(lens.ca),
        va: z(lens.va),
        cv: z(lens.cv),
        vc: z(lens.vc),
    }
}

/// `bars` each its block's length, read.
fn view<'a>(bars: &'a MoBlocks<DeviceBuf<f64>>, c: &Counts) -> MoBlocks<Part<'a, f64>> {
    let lens = c.lens();
    MoBlocks {
        aa: part(&bars.aa, 0, lens.aa),
        ca: part(&bars.ca, 0, lens.ca),
        va: part(&bars.va, 0, lens.va),
        cv: part(&bars.cv, 0, lens.cv),
        vc: part(&bars.vc, 0, lens.vc),
    }
}

/// Λ over `frozen` frozen orbitals for `add` onto the whole Λ.
fn onto_whole(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen): (&Counts, usize),
    add: impl FnOnce((&mut fb_core_gpu::device::PartMut<'_, f64>, usize)),
) -> Vec<f64> {
    let len = c.aux * n_mo(c, frozen).pow(2);
    let mut lambda = zeros(budget, gpu, len);
    add((&mut part_mut(&mut lambda, 0, len), frozen));
    download(budget, 0, gpu.stream(), &part(&lambda, 0, len)).unwrap()
}

/// The bars `add` adds onto the five blocks.
fn onto_blocks(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    add: impl FnOnce(&mut MoBlocks<fb_core_gpu::device::PartMut<'_, f64>>),
) -> MoBlocks<DeviceBuf<f64>> {
    let mut bars = zero_bars(budget, gpu, c);
    let lens = c.lens();
    {
        let mut target = MoBlocks {
            aa: part_mut(&mut bars.aa, 0, lens.aa),
            ca: part_mut(&mut bars.ca, 0, lens.ca),
            va: part_mut(&mut bars.va, 0, lens.va),
            cv: part_mut(&mut bars.cv, 0, lens.cv),
            vc: part_mut(&mut bars.vc, 0, lens.vc),
        };
        add(&mut target);
    }
    bars
}

/// Λ over `frozen` frozen orbitals from `bars`, `cc` and `vv` by
/// `mo_blocks_adjoint_rows`, in three runs of its rows each onto zeroed
/// rows, cut inside the active and the virtual orbitals.
fn in_runs(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen): (&Counts, usize),
    bars: &MoBlocks<Part<'_, f64>>,
    (cc, vv): (&Part<'_, f64>, &Part<'_, f64>),
) -> Vec<f64> {
    let n = n_mo(c, frozen);
    let line = n * c.aux;
    let cuts = [
        0,
        frozen + c.core + c.act / 2,
        frozen + c.core + c.act + c.virt / 2,
        n,
    ];
    let mut lambda = Vec::with_capacity(n * line);
    for run in cuts.windows(2) {
        let len = (run[1] - run[0]) * line;
        let mut rows = zeros(budget, gpu, len);
        mo_blocks_adjoint_rows(
            gpu,
            c,
            bars,
            cc,
            vv,
            (&mut part_mut(&mut rows, 0, len), frozen),
            run[0]..run[1],
        )
        .unwrap();
        lambda.extend(download(budget, 0, gpu.stream(), &part(&rows, 0, len)).unwrap());
    }
    lambda
}

/// The block bars' Λ by rows against the whole Λ's: the largest
/// difference over the largest element, asserted within `SAME_SUMS`.
fn same(what: &str, whole: &[f64], by_rows: &[f64]) {
    assert_eq!(whole.len(), by_rows.len(), "{what}: Λ's length");
    let largest = whole.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = whole
        .iter()
        .zip(by_rows)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("{what}: {worst:.1e} off the whole Λ's, of its largest {largest:.1e}");
    assert!(largest > 0.0, "{what}: Λ is zero");
    assert!(
        worst <= SAME_SUMS * largest,
        "{what}: the block bars by rows are {worst:e} off the whole Λ, past {SAME_SUMS:e} of \
         {largest:e}"
    );
}

/// ⟨a, b⟩ and the sum of its terms' magnitudes.
fn dot(a: &[f64], b: &[f64]) -> (f64, f64) {
    a.iter()
        .zip(b)
        .fold((0.0, 0.0), |(s, m), (x, y)| (s + x * y, m + (x * y).abs()))
}

/// The five blocks of `b`, Λ's layout, at the frame's corners; B_vc from
/// the (core, virtual) one, swapped.
fn blocks_of(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    b: &[f64],
    (c, frozen): (&Counts, usize),
) -> MoBlocks<DeviceBuf<f64>> {
    let on = (c, n_mo(c, frozen));
    let (core, act, virt) = (frozen, frozen + c.core, frozen + c.core + c.act);
    let (nc, na, nv) = (c.core, c.act, c.virt);
    let up = |v: Vec<f64>| upload(budget, 0, gpu.stream(), &v).unwrap();
    MoBlocks {
        aa: up(corner(b, on, (act, na), (act, na), false)),
        ca: up(corner(b, on, (core, nc), (act, na), false)),
        va: up(corner(b, on, (virt, nv), (act, na), false)),
        cv: up(corner(b, on, (core, nc), (virt, nv), false)),
        vc: up(corner(b, on, (core, nc), (virt, nv), true)),
    }
}

/// h2e's (`None`) or `block`'s forward, whole, at `b`, and its length.
fn forward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    frame: (&Counts, usize),
    b: &[f64],
    map: Option<ExtBlock>,
) -> Vec<f64> {
    let c = frame.0;
    let blocks = blocks_of(budget, gpu, b, frame);
    let blocks = view(&blocks, c);
    let (len, work) = map_lens(map, c);
    let mut out = zeros(budget, gpu, len);
    let mut scratch = zeros(budget, gpu, work);
    let mut to = part_mut(&mut out, 0, len);
    match map {
        None => h2e(gpu, c, &blocks, &mut to, &mut scratch).unwrap(),
        Some(block) => {
            let extent = block.shape(c)[block.batch_axis()];
            slab(gpu, c, &blocks, block, 0..extent, &mut to, &mut scratch).unwrap();
        }
    }
    download(budget, 0, gpu.stream(), &part(&out, 0, len)).unwrap()
}

/// A map's whole bar's length and its scratch's.
fn map_lens(map: Option<ExtBlock>, c: &Counts) -> (usize, usize) {
    match map {
        None => (h2e_scratch(c.act), h2e_scratch(c.act)),
        Some(block) => {
            let shape = block.shape(c);
            let extent = shape[block.batch_axis()];
            (shape.iter().product(), block.scratch(c, extent))
        }
    }
}

/// h2e's (`None`) or `block`'s adjoint, whole, for `bar` at `blocks` onto
/// `target`.
fn adjoint(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    c: &Counts,
    blocks: &MoBlocks<Part<'_, f64>>,
    (map, bar): (Option<ExtBlock>, &Part<'_, f64>),
    target: impl LambdaTarget,
) {
    let (_, work) = map_lens(map, c);
    let mut scratch = zeros(budget, gpu, work);
    match map {
        None => h2e_adjoint(gpu, c, blocks, bar, target, &mut scratch).unwrap(),
        Some(block) => {
            let extent = block.shape(c)[block.batch_axis()];
            slab_adjoint(gpu, c, blocks, block, 0..extent, bar, target, &mut scratch).unwrap();
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_adjoint_onto_the_block_bars_is_onto_the_whole_lambda_and_its_forwards_dual() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let maps = std::iter::once(None).chain(ExtBlock::ALL.into_iter().map(Some));
    for (seed, (c, frozen)) in FRAMES.into_iter().enumerate() {
        let frame = (&c, frozen);
        let mut random = Random(4065 + seed as u64);
        let len = c.aux * n_mo(&c, frozen).pow(2);
        let (b, d) = (random.values(len), random.values(len));
        let blocks = blocks_of(&budget, &gpu, &b, frame);
        let blocks = view(&blocks, &c);
        let none = zeros(&budget, &gpu, 1);
        let empty = (&part(&none, 0, 0), &part(&none, 0, 0));
        for map in maps.clone() {
            let what = format!("frame {seed} {map:?}");
            let (n, _) = map_lens(map, &c);
            let values = random.values(n);
            let bar = upload(&budget, 0, stream, &values).unwrap();
            let bar = (map, &part(&bar, 0, n));
            let whole = onto_whole(&budget, &gpu, frame, |lambda| {
                adjoint(&gpu, &budget, &c, &blocks, bar, lambda);
            });
            let bars = onto_blocks(&budget, &gpu, &c, |target| {
                adjoint(&gpu, &budget, &c, &blocks, bar, target);
            });
            let by_rows = in_runs(&budget, &gpu, frame, &view(&bars, &c), empty);
            same(&what, &whole, &by_rows);

            // Duality on the new target: ⟨Λ, D⟩ against the three-point
            // difference along D, exact for a quadratic.
            let (lhs, lhs_scale) = dot(&by_rows, &d);
            let moved = |t: f64| -> Vec<f64> { b.iter().zip(&d).map(|(x, y)| x + t * y).collect() };
            let (plus, plus_scale) = dot(&forward(&budget, &gpu, frame, &moved(1.0), map), &values);
            let (minus, minus_scale) =
                dot(&forward(&budget, &gpu, frame, &moved(-1.0), map), &values);
            let rhs = (plus - minus) / 2.0;
            let scale = lhs_scale.max((plus_scale + minus_scale) / 2.0);
            let e = (lhs - rhs).abs() / scale;
            eprintln!("{what}: duality {e:.1e}");
            assert!(
                e < DUALITY,
                "{what}: the adjoint onto the block bars is {e:e} off its dual"
            );
        }

        // The builders' bars, B_cc's and B_vv's diagonal's with them, by
        // rows against mo_blocks_adjoint whole.
        let lens = c.lens();
        let mut up = |n: usize| upload(&budget, 0, stream, &random.values(n)).unwrap();
        let bars = MoBlocks {
            aa: up(lens.aa),
            ca: up(lens.ca),
            va: up(lens.va),
            cv: up(lens.cv),
            vc: up(lens.vc),
        };
        let (cc_len, vv_len) = (c.aux * (frozen + c.core).pow(2), c.aux * c.virt);
        let (cc, vv) = (up(cc_len), up(vv_len));
        let (cc, vv) = (part(&cc, 0, cc_len), part(&vv, 0, vv_len));
        let bars = view(&bars, &c);
        let whole = onto_whole(&budget, &gpu, frame, |lambda| {
            mo_blocks_adjoint(&gpu, &c, &bars, &cc, &vv, lambda).unwrap();
        });
        let by_rows = in_runs(&budget, &gpu, frame, &bars, (&cc, &vv));
        same(&format!("frame {seed} mo_blocks"), &whole, &by_rows);
    }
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

/// `walk` at `p` onto `target`, its other bars into fresh buffers.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, an arm a walk"
)]
fn walk(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, p, card): (&Counts, &Point, &OnCard),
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
    let blocks = &card.blocks;
    match which {
        Walk::Sc => {
            sc_adjoint::class_energies_adjoint(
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
            .unwrap();
        }
        Walk::ScQd => {
            sc_adjoint::sc_effective_hamiltonian_adjoint(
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
            .unwrap();
        }
        Walk::Pc => {
            pc_adjoint::class_energies_adjoint(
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
            .unwrap();
        }
        Walk::PcQd => {
            pc_adjoint::pc_effective_hamiltonian_adjoint(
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
            .unwrap();
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_walk_onto_the_block_bars_by_rows_is_onto_the_whole_lambda() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, p) = load(CASE);
    assert!(p.n >= 2, "{CASE} has a transition pair");
    let card = OnCard::new(&budget, gpu.stream(), &c, &p);
    let on = (&c, &p, &card);
    let none = zeros(&budget, &gpu, 1);
    let empty = (&part(&none, 0, 0), &part(&none, 0, 0));
    for which in [Walk::Sc, Walk::ScQd, Walk::Pc, Walk::PcQd] {
        let bars = onto_blocks(&budget, &gpu, &c, |target| {
            walk(&budget, &gpu, on, which, target);
        });
        for frozen in FROZEN {
            let whole = onto_whole(&budget, &gpu, (&c, frozen), |lambda| {
                walk(&budget, &gpu, on, which, lambda);
            });
            let by_rows = in_runs(&budget, &gpu, (&c, frozen), &view(&bars, &c), empty);
            same(
                &format!("{CASE} {which:?} frozen {frozen}"),
                &whole,
                &by_rows,
            );
        }
    }
}
