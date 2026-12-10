//! `fb_mcscf::nevpt2::integrals`' adjoints onto Λ on GPU 0 (tier 4), over
//! a random B in Λ's layout, `n_aux × n_mo × n_mo`, and random bars, in
//! two frames: one frozen orbital before the correlated frame, and none.
//! The five blocks are B's at the frame's corners, B_vc read from the
//! (core, virtual) one, as `mo_blocks` builds them; B_cc is over the whole
//! core and B_vv's diagonal over the virtuals.
//!
//! - **Each adjoint by duality against its forward**, within 1e-12 of
//!   the sum of the inner product's terms' magnitudes: `mo_blocks`' maps,
//!   linear, against ⟨Λ, B⟩; `h2e` and every slab of the ten whole,
//!   quadratic in B, against the three-point difference
//!   `(⟨bar, f(B + D)⟩ − ⟨bar, f(B − D)⟩) / 2`, exact in arithmetic for a
//!   quadratic, so the two sides differ by rounding alone.
//! - **Every adjoint onto one Λ is the sum of each alone**, within 1e-13
//!   of Λ's largest element: one gemm's `beta = 1` addition against the
//!   host's.
//! - **Every slab walked in batches of three onto one Λ is the slab
//!   whole**, within 1e-13 of Λ's largest element: the same sums, split by
//!   the batch. The frames' extents are 2 to 5, so every batch axis has
//!   a partial last batch in one of them.
//!
//! Measured on the RTX A6000 (CUDA): duality within 3e-16, the sums and
//! the batches within 3e-16 of Λ's largest element; 2 s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part};
use fb_mcscf::nevpt2::integrals::{
    Counts, ExtBlock, MoBlocks, h2e, h2e_adjoint, h2e_scratch, mo_blocks_adjoint, slab,
    slab_adjoint,
};

/// Duality's bar, relative to the inner product's terms.
const DUALITY: f64 = 1e-12;
/// An addition's or a batching's bar, relative to Λ's largest element.
const SAME_SUMS: f64 = 1e-13;

/// The two frames: the counts and the frozen orbitals before them.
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

fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    (ledger, GpuResources::new(0, 0))
}

fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

fn download(budget: &Budget<'_>, stream: &Stream, buf: &DeviceBuf<f64>, len: usize) -> Vec<f64> {
    let out = budget.pinned::<f64>(0, len.max(1));
    let out = stream.download(out, &part(buf, 0, len.max(1))).unwrap();
    out.sync().unwrap()[..len].to_vec()
}

/// The frame's orbital count over every orbital.
fn n_mo(c: &Counts, frozen: usize) -> usize {
    frozen + c.core + c.act + c.virt
}

/// The five blocks of `b`, Λ's layout, at the frame's corners, each
/// `[x][y][Q]`; B_vc from the (core, virtual) corner, swapped.
fn blocks_of(b: &[f64], c: &Counts, frozen: usize) -> MoBlocks<Vec<f64>> {
    let (n, q) = (n_mo(c, frozen), c.aux);
    let (core, act, virt) = (frozen, frozen + c.core, frozen + c.core + c.act);
    let corner = |x0: usize, nx: usize, y0: usize, ny: usize, swap: bool| {
        let mut out = Vec::with_capacity(q * nx * ny);
        for x in 0..nx {
            for y in 0..ny {
                let (p, r) = if swap {
                    (y0 + y, x0 + x)
                } else {
                    (x0 + x, y0 + y)
                };
                out.extend_from_slice(&b[(p * n + r) * q..][..q]);
            }
        }
        out
    };
    MoBlocks {
        aa: corner(act, c.act, act, c.act, false),
        ca: corner(core, c.core, act, c.act, false),
        va: corner(virt, c.virt, act, c.act, false),
        cv: corner(core, c.core, virt, c.virt, false),
        vc: corner(virt, c.virt, core, c.core, true),
    }
}

/// B_cc over the whole core, `[i][j][Q]`.
fn cc_of(b: &[f64], c: &Counts, frozen: usize) -> Vec<f64> {
    let (n, q, nc) = (n_mo(c, frozen), c.aux, frozen + c.core);
    (0..nc)
        .flat_map(|i| (0..nc).flat_map(move |j| (0..q).map(move |l| b[(i * n + j) * q + l])))
        .collect()
}

/// B_vv's diagonal, `[a][Q]`.
fn vv_of(b: &[f64], c: &Counts, frozen: usize) -> Vec<f64> {
    let (n, q) = (n_mo(c, frozen), c.aux);
    (n - c.virt..n)
        .flat_map(|a| (0..q).map(move |l| b[(a * n + a) * q + l]))
        .collect()
}

/// `MoBlocks` on the device.
fn up(budget: &Budget<'_>, stream: &Stream, b: &MoBlocks<Vec<f64>>) -> MoBlocks<DeviceBuf<f64>> {
    MoBlocks {
        aa: upload(budget, stream, &b.aa),
        ca: upload(budget, stream, &b.ca),
        va: upload(budget, stream, &b.va),
        cv: upload(budget, stream, &b.cv),
        vc: upload(budget, stream, &b.vc),
    }
}

/// ⟨a, b⟩ and the sum of its terms' magnitudes.
fn dot(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold((0.0, 0.0), |(s, m), (x, y)| (s + x * y, m + (x * y).abs()))
}

/// The largest absolute difference over the larger's largest element.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max)
        / scale
}

/// A slab's length over a batch of `width`.
fn slab_len(block: ExtBlock, c: &Counts, width: usize) -> usize {
    let mut shape = block.shape(c);
    shape[block.batch_axis()] = width;
    shape.iter().product()
}

/// One frame's inputs: B, a direction D, and the device blocks of B.
struct Frame {
    counts: Counts,
    frozen: usize,
    b: Vec<f64>,
    d: Vec<f64>,
    random: Random,
}

impl Frame {
    fn new((counts, frozen): (Counts, usize), seed: u64) -> Frame {
        let mut random = Random(seed);
        let len = counts.aux * n_mo(&counts, frozen).pow(2);
        let b = random.values(len);
        let d = random.values(len);
        Frame {
            counts,
            frozen,
            b,
            d,
            random,
        }
    }

    fn lambda_len(&self) -> usize {
        self.b.len()
    }

    /// B + s D.
    fn moved(&self, s: f64) -> Vec<f64> {
        self.b.iter().zip(&self.d).map(|(b, d)| b + s * d).collect()
    }
}

/// A zeroed Λ on the device.
fn zeroed(budget: &Budget<'_>, stream: &Stream, len: usize) -> DeviceBuf<f64> {
    let mut lambda = budget.device::<f64>(0, len);
    stream.zero(&mut lambda).unwrap();
    lambda
}

/// ⟨bar, slab(blocks)⟩ (`None` for h2e) over the whole batch axis, on the
/// device.
fn forward_dot(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    frame: &Frame,
    b: &[f64],
    block: Option<ExtBlock>,
    bar: &[f64],
) -> f64 {
    let stream = gpu.stream();
    let c = &frame.counts;
    let blocks = up(budget, stream, &blocks_of(b, c, frame.frozen));
    let mut out = budget.device::<f64>(0, bar.len().max(1));
    match block {
        None => {
            let mut scratch = budget.device::<f64>(0, h2e_scratch(c.act).max(1));
            h2e(gpu, c, &blocks, &mut out, &mut scratch).unwrap();
        }
        Some(block) => {
            let extent = block.shape(c)[block.batch_axis()];
            let mut scratch = budget.device::<f64>(0, block.scratch(c, extent).max(1));
            slab(gpu, c, &blocks, block, 0..extent, &mut out, &mut scratch).unwrap();
        }
    }
    dot(&download(budget, stream, &out, bar.len()), bar).0
}

/// Λ for `bar` on h2e (`None`) or on `block` over `range`, added onto
/// `lambda`.
#[allow(clippy::too_many_arguments, reason = "a test's helper")]
fn add_adjoint(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    frame: &Frame,
    blocks: &MoBlocks<DeviceBuf<f64>>,
    block: Option<ExtBlock>,
    range: std::ops::Range<usize>,
    bar: &[f64],
    lambda: &mut DeviceBuf<f64>,
) {
    let stream = gpu.stream();
    let c = &frame.counts;
    let buf = upload(budget, stream, bar);
    let bar = part(&buf, 0, bar.len());
    match block {
        None => {
            let mut scratch = budget.device::<f64>(0, h2e_scratch(c.act).max(1));
            h2e_adjoint(gpu, c, blocks, &bar, (lambda, frame.frozen), &mut scratch).unwrap();
        }
        Some(block) => {
            let mut scratch = budget.device::<f64>(0, block.scratch(c, range.len()).max(1));
            slab_adjoint(
                gpu,
                c,
                blocks,
                block,
                range,
                &bar,
                (lambda, frame.frozen),
                &mut scratch,
            )
            .unwrap();
        }
    }
}

/// The blocks' bars, B_cc's and B_vv's diagonal's, random, and Λ for them
/// on the device, added onto `lambda`.
struct BlockBars {
    blocks: MoBlocks<Vec<f64>>,
    cc: Vec<f64>,
    vv: Vec<f64>,
}

impl BlockBars {
    fn random(frame: &mut Frame) -> BlockBars {
        let c = frame.counts;
        let lens = c.lens();
        let r = &mut frame.random;
        BlockBars {
            blocks: MoBlocks {
                aa: r.values(lens.aa),
                ca: r.values(lens.ca),
                va: r.values(lens.va),
                cv: r.values(lens.cv),
                vc: r.values(lens.vc),
            },
            cc: r.values(c.aux * (frame.frozen + c.core).pow(2)),
            vv: r.values(c.aux * c.virt),
        }
    }

    fn add(
        &self,
        gpu: &GpuResources,
        budget: &Budget<'_>,
        frame: &Frame,
        lambda: &mut DeviceBuf<f64>,
    ) {
        let stream = gpu.stream();
        let bars = up(budget, stream, &self.blocks);
        let lens = frame.counts.lens();
        let view = MoBlocks {
            aa: part(&bars.aa, 0, lens.aa),
            ca: part(&bars.ca, 0, lens.ca),
            va: part(&bars.va, 0, lens.va),
            cv: part(&bars.cv, 0, lens.cv),
            vc: part(&bars.vc, 0, lens.vc),
        };
        let cc = upload(budget, stream, &self.cc);
        let vv = upload(budget, stream, &self.vv);
        mo_blocks_adjoint(
            gpu,
            &frame.counts,
            &view,
            &part(&cc, 0, self.cc.len()),
            &part(&vv, 0, self.vv.len()),
            (lambda, frame.frozen),
        )
        .unwrap();
    }

    /// ⟨bars, the maps of b⟩.
    fn dot(&self, b: &[f64], frame: &Frame) -> (f64, f64) {
        let (c, f) = (&frame.counts, frame.frozen);
        let blocks = blocks_of(b, c, f);
        [
            dot(&self.blocks.aa, &blocks.aa),
            dot(&self.blocks.ca, &blocks.ca),
            dot(&self.blocks.va, &blocks.va),
            dot(&self.blocks.cv, &blocks.cv),
            dot(&self.blocks.vc, &blocks.vc),
            dot(&self.cc, &cc_of(b, c, f)),
            dot(&self.vv, &vv_of(b, c, f)),
        ]
        .iter()
        .fold((0.0, 0.0), |(s, m), (x, y)| (s + x, m + y))
    }
}

/// h2e (`None`) and the ten slabs.
fn every_map() -> impl Iterator<Item = Option<ExtBlock>> {
    std::iter::once(None).chain(ExtBlock::ALL.into_iter().map(Some))
}

/// The bar's length on a map, whole.
fn bar_len(map: Option<ExtBlock>, c: &Counts) -> usize {
    match map {
        None => h2e_scratch(c.act),
        Some(block) => slab_len(block, c, block.shape(c)[block.batch_axis()]),
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_adjoint_is_its_forwards_dual() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for (seed, setup) in FRAMES.into_iter().enumerate() {
        let mut frame = Frame::new(setup, 17 + seed as u64);
        let c = frame.counts;
        let len = frame.lambda_len();

        // The blocks' maps, linear: ⟨Λ, B⟩ = ⟨bars, maps(B)⟩.
        let bars = BlockBars::random(&mut frame);
        let mut lambda = zeroed(&budget, stream, len);
        bars.add(&gpu, &budget, &frame, &mut lambda);
        let (lhs, scale) = dot(&download(&budget, stream, &lambda, len), &frame.b);
        let (rhs, _) = bars.dot(&frame.b, &frame);
        let e = (lhs - rhs).abs() / scale;
        eprintln!("frame {seed} mo_blocks: {e:.1e}");
        assert!(
            e < DUALITY,
            "frame {seed}: mo_blocks' adjoint is {e:e} off its dual"
        );

        // h2e and the slabs, quadratic: ⟨Λ(B), D⟩ against the three-point
        // difference along D.
        let blocks = up(&budget, stream, &blocks_of(&frame.b, &c, frame.frozen));
        let (plus, minus) = (frame.moved(1.0), frame.moved(-1.0));
        for map in every_map() {
            let n = bar_len(map, &c);
            let bar = frame.random.values(n);
            let extent = map.map_or(c.act, |b| b.shape(&c)[b.batch_axis()]);
            let mut lambda = zeroed(&budget, stream, len);
            add_adjoint(
                &gpu,
                &budget,
                &frame,
                &blocks,
                map,
                0..extent,
                &bar,
                &mut lambda,
            );
            let (lhs, scale) = dot(&download(&budget, stream, &lambda, len), &frame.d);
            let rhs = (forward_dot(&gpu, &budget, &frame, &plus, map, &bar)
                - forward_dot(&gpu, &budget, &frame, &minus, map, &bar))
                / 2.0;
            let e = (lhs - rhs).abs() / scale;
            eprintln!("frame {seed} {map:?}: {e:.1e}");
            assert!(
                e < DUALITY,
                "frame {seed}: {map:?}'s adjoint is {e:e} off its dual"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_adjoint_onto_one_lambda_is_the_sum_of_each_alone() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for (seed, setup) in FRAMES.into_iter().enumerate() {
        let mut frame = Frame::new(setup, 41 + seed as u64);
        let c = frame.counts;
        let len = frame.lambda_len();
        let blocks = up(&budget, stream, &blocks_of(&frame.b, &c, frame.frozen));
        let bars = BlockBars::random(&mut frame);
        let map_bars: Vec<_> = every_map()
            .map(|map| (map, frame.random.values(bar_len(map, &c))))
            .collect();

        let mut together = zeroed(&budget, stream, len);
        let mut sum = vec![0.0; len];
        let mut alone = |add: &dyn Fn(&mut DeviceBuf<f64>)| {
            let mut lambda = zeroed(&budget, stream, len);
            add(&mut lambda);
            for (s, x) in sum.iter_mut().zip(download(&budget, stream, &lambda, len)) {
                *s += x;
            }
        };
        alone(&|l| bars.add(&gpu, &budget, &frame, l));
        bars.add(&gpu, &budget, &frame, &mut together);
        for (map, bar) in &map_bars {
            let extent = map.map_or(c.act, |b| b.shape(&c)[b.batch_axis()]);
            let add = |l: &mut DeviceBuf<f64>| {
                add_adjoint(&gpu, &budget, &frame, &blocks, *map, 0..extent, bar, l);
            };
            alone(&add);
            add(&mut together);
        }
        let e = relative(&download(&budget, stream, &together, len), &sum);
        eprintln!("frame {seed} together: {e:.1e}");
        assert!(
            e < SAME_SUMS,
            "frame {seed}: one Λ is {e:e} off the sum of each alone"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_slab_adjoint_in_batches_of_three_is_the_slab_whole() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for (seed, setup) in FRAMES.into_iter().enumerate() {
        let mut frame = Frame::new(setup, 73 + seed as u64);
        let c = frame.counts;
        let len = frame.lambda_len();
        let blocks = up(&budget, stream, &blocks_of(&frame.b, &c, frame.frozen));
        for block in ExtBlock::ALL {
            let shape = block.shape(&c);
            let axis = block.batch_axis();
            let extent = shape[axis];
            let bar = frame.random.values(shape.iter().product());
            let mut whole = zeroed(&budget, stream, len);
            add_adjoint(
                &gpu,
                &budget,
                &frame,
                &blocks,
                Some(block),
                0..extent,
                &bar,
                &mut whole,
            );

            // The bar's batches cut along the batch axis.
            let outer: usize = shape[..axis].iter().product();
            let inner: usize = shape[axis + 1..].iter().product();
            let mut batched = zeroed(&budget, stream, len);
            let mut b0 = 0;
            while b0 < extent {
                let b1 = (b0 + 3).min(extent);
                let nb = b1 - b0;
                let mut cut = Vec::with_capacity(outer * nb * inner);
                for o in 0..outer {
                    let from = (o * extent + b0) * inner;
                    cut.extend_from_slice(&bar[from..from + nb * inner]);
                }
                add_adjoint(
                    &gpu,
                    &budget,
                    &frame,
                    &blocks,
                    Some(block),
                    b0..b1,
                    &cut,
                    &mut batched,
                );
                b0 = b1;
            }
            let e = relative(
                &download(&budget, stream, &batched, len),
                &download(&budget, stream, &whole, len),
            );
            eprintln!("frame {seed} {block:?} in threes: {e:.1e}");
            assert!(
                e < SAME_SUMS,
                "frame {seed}: {block:?}'s adjoint in batches of three is {e:e} off whole"
            );
        }
    }
}
