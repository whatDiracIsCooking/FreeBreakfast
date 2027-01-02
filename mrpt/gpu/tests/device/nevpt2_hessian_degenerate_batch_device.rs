//! `fb_mrpt::nevpt2::hessian`'s degenerate pairs by their three functions
//! (tier 4; `docs/nevpt2_hessian.md`, "A degenerate inactive pair"), against
//! `degenerate_terms`, the same three at one pair a batch over a stack of
//! Ḃ.
//!
//! Four pairs, two sharing a virtual, one apart from them and one in the
//! core, over three coordinates, at one root and at two with a state's W
//! and a weight slot. The pairs' part, of
//!
//! - one pair a batch and all in one, and
//! - a walk fed the stack of Ḃ, and one fed W and T with Ḃ = W + O(B, T):
//!   ⟨W_i, Λ̇_P⟩ + ⟨T_i, O*_B(Λ̇_P)⟩, `one_index_adjoint` against
//!   `one_index`, the dot-product test of the walk,
//!
//! is today's within `BAR` of its largest element. The W and the T rows
//! are each past `BITES` of that feed's largest row, so a lost one shows.
//!
//! **The bar, by analysis.** Every way takes the same products at the same
//! doubles. Two calls of one product differ by the order of the builders'
//! sums, a few ε, times at most 1 / `FLOOR`: 1e-13. The walk's rows are
//! sums of `n_aux n_mo²` terms, 810, in another order: 1e-13 at worst.
//!
//! The inputs are seeded, h's diagonal spread over the core, active and
//! virtual orbitals so that no denominator nears zero; no pair is really
//! degenerate, which the readings, Taylor terms at any pair, do not ask.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::primitives::{chunk_ranges, max_abs};
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, ledger, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian::{
    DegenerateTerms, PairReadings, QdReading, ReadingPoint, ReadingRun, degenerate_pairing,
    degenerate_part, degenerate_readings, degenerate_readings_scratch, degenerate_scratch,
    degenerate_terms,
};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_pool, pc_hessian_product_scratch, qd_pc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::hessian_tangents::{one_index, one_index_adjoint};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

/// 10 auxiliary functions over 2 core, 2 active and 5 virtual orbitals.
const SHAPE: Functional = Functional {
    counts: Counts {
        aux: 10,
        core: 2,
        act: 2,
        virt: 5,
    },
    frozen: 0,
    electrons: 2,
    tile_bytes: TILE_BYTES,
};
/// The pairs: the first two share orbital 7.
const PAIRS: [[usize; 2]; 4] = [[8, 7], [7, 5], [6, 4], [1, 0]];
/// The coordinates.
const K: usize = 3;
/// The two states' weights and the state's vector R of W = R Rᵀ.
const WEIGHTS: [f64; 2] = [0.6, 0.4];
const R: [f64; 2] = [0.8, 0.6];
/// The products' conditioning floor (the module's doc, "The bar").
const FLOOR: f64 = 1e-3;
/// The products' batch: each walk at its whole extent.
const BATCH: Batch = Batch::Width(0);
/// A part against today's, of its largest element (the module's doc).
const BAR: f64 = 1e-12;
/// The least a feed's W rows and T rows reach, of its largest row.
const BITES: f64 = 1e-3;

/// The seeded inputs on the host.
struct Inputs {
    h: Vec<f64>,
    b: Vec<f64>,
    vector: Vec<f64>,
    h_dot: Vec<f64>,
    c_dot: Vec<f64>,
    w_stack: Vec<f64>,
    t_stack: Vec<f64>,
    phi: Vec<f64>,
    split: Vec<f64>,
    w_dot: Vec<f64>,
}

/// A seeded `[p][q][Q]` tensor over [`SHAPE`], symmetric in (p, q).
fn symmetric_slabs(seeded: &mut Seeded, scale: f64) -> Vec<f64> {
    let (q, m) = (SHAPE.counts.aux, SHAPE.n_mo());
    let slabs: Vec<Vec<f64>> = (0..q).map(|_| seeded.symmetric(m)).collect();
    (0..m * m)
        .flat_map(|pair| slabs.iter().map(move |slab| scale * slab[pair]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `count` orthonormal seeded vectors of `dim`, one after another.
fn orthonormal(seeded: &mut Seeded, count: usize, dim: usize) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for _ in 0..count {
        let mut v = seeded.uniform(dim);
        for u in out.chunks_exact(dim) {
            let along = dot(u, &v);
            v.iter_mut().zip(u).for_each(|(v, u)| *v -= along * u);
        }
        let norm = dot(&v, &v).sqrt();
        out.extend(v.iter().map(|x| x / norm));
    }
    out
}

impl Inputs {
    fn new(roots: usize, dim: usize, np: usize) -> Self {
        let seeded = &mut Seeded::xorshift64(7939);
        let (m, c) = (SHAPE.n_mo(), SHAPE.counts);
        let mut h: Vec<f64> = seeded.symmetric(m).iter().map(|x| 0.05 * x).collect();
        for p in 0..m {
            h[p * (m + 1)] += match p {
                p if p < c.core => -4.0 - 0.3 * p as f64,
                p if p < c.core + c.act => 0.1 * (p - c.core) as f64,
                p => 4.0 + 0.3 * (p - c.core - c.act) as f64,
            };
        }
        let w_dot = (0..K)
            .flat_map(|_| {
                let x = 0.1 * seeded.uniform(1)[0];
                [x, -x]
            })
            .collect();
        Self {
            h,
            b: symmetric_slabs(seeded, 0.1),
            vector: orthonormal(seeded, roots, dim),
            h_dot: (0..K).flat_map(|_| seeded.symmetric(m)).collect(),
            c_dot: seeded.uniform(K * roots * dim),
            w_stack: (0..K).flat_map(|_| symmetric_slabs(seeded, 1.0)).collect(),
            t_stack: seeded.uniform(K * m * m),
            phi: seeded.uniform(K * np),
            split: seeded.uniform(K * np),
            w_dot,
        }
    }
}

/// The card, the strings on it and the product's scratch at one root and
/// at two.
struct Rig<'a> {
    gpu: &'a GpuResources,
    budget: &'a Budget<'a>,
    /// The first of [`PAIRS`] taken.
    pairs: &'a [[usize; 2]],
    strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    lwork: usize,
    lens: [(usize, usize, usize); 2],
}

/// The operands on the card, and what a product and the readings write.
struct Card {
    h: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    w_stack: DeviceBuf<f64>,
    /// Ḃ = W + O(B, T).
    b_dot: DeviceBuf<f64>,
}

struct Room {
    held: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    work: Vec<f64>,
    pool: HeldPool,
}

impl Rig<'_> {
    fn up(&self, host: &[f64]) -> DeviceBuf<f64> {
        upload(self.budget, 0, self.gpu.stream(), host).unwrap()
    }

    fn card(&self, x: &Inputs) -> Card {
        let (m2, bq) = (x.h.len(), x.b.len());
        let [h, b, mut b_dot] = [&x.h, &x.b, &x.w_stack].map(|host| self.up(host));
        let mut h_out = self.up(&vec![0.0; m2]);
        for (i, t) in x.t_stack.chunks_exact(m2).enumerate() {
            one_index(
                self.gpu,
                &SHAPE,
                part(&h, 0, m2),
                part(&b, 0, bq),
                &self.up(t),
                &mut h_out,
                &mut part_mut(&mut b_dot, i * bq, bq),
            )
            .unwrap();
        }
        Card {
            h,
            b,
            vector: self.up(&x.vector),
            h_dot: self.up(&x.h_dot),
            c_dot: self.up(&x.c_dot),
            w_stack: self.up(&x.w_stack),
            b_dot,
        }
    }

    /// The scratch of `roots`, every double of the readings' a NaN: none is
    /// read before it is written.
    fn room(&self, x: &Inputs, roots: usize) -> Room {
        let (device, pinned, work) = self.lens[roots - 1];
        let ny = x.vector.len();
        let (held, most) = degenerate_readings_scratch(&SHAPE, ny, K, self.pairs.len());
        let held = held.max(degenerate_scratch(&SHAPE, ny, K).0);
        Room {
            held: self.up(&vec![f64::NAN; held]),
            lambda: self.up(&vec![f64::NAN; self.pairs.len() * x.b.len()]),
            scratch: self.budget.device(0, device),
            info: self.budget.device(0, 1),
            host: Some(self.budget.pinned(0, pinned.max(most))),
            host_info: Some(self.budget.pinned(0, 1)),
            work: vec![0.0; work],
            pool: HeldPool::new(
                pc_hessian_product_pool(&SHAPE.counts, roots)
                    .map(|len| self.budget.heap(len))
                    .collect(),
            ),
        }
    }

    /// ⟨T_i, O*_B(Λ̇_P)⟩, `i + k P`, over the columns of `lambda`.
    fn t_rows(&self, x: &Inputs, card: &Card, lambda: &DeviceBuf<f64>, b: usize) -> Vec<f64> {
        let (m2, bq) = (x.h.len(), x.b.len());
        let mut adjoint = self.up(&vec![f64::NAN; m2]);
        (0..b)
            .flat_map(|p| {
                let column = part(lambda, p * bq, bq);
                one_index_adjoint(self.gpu, &SHAPE, &card.b, &column, &mut adjoint).unwrap();
                let down = download(self.budget, 0, self.gpu.stream(), &adjoint).unwrap();
                let rows = x.t_stack.chunks_exact(m2).map(|t| dot(t, &down));
                rows.collect::<Vec<f64>>()
            })
            .collect()
    }

    /// The rows of `stack` against `b` columns of `lambda`.
    fn rows(&self, stack: &DeviceBuf<f64>, lambda: &DeviceBuf<f64>, b: usize) -> Vec<f64> {
        let bq = stack.len() / K;
        let mut pairing = self.up(&vec![0.0; K * b]);
        let columns = part(lambda, 0, b * bq);
        degenerate_pairing(self.gpu, &SHAPE, stack, &columns, &mut pairing).unwrap();
        download(self.budget, 0, self.gpu.stream(), &pairing).unwrap()
    }

    /// The part by the three functions at `b` pairs a batch, its walk fed
    /// the stack of Ḃ, then W and T.
    fn by_three(
        &self,
        x: &Inputs,
        card: &Card,
        at: &ReadingPoint<'_>,
        sigma: &mut Sigma<'_>,
        room: &mut Room,
        b: usize,
    ) -> [DegenerateTerms; 2] {
        let bq = x.b.len();
        let mut run = ReadingRun {
            sigma,
            host: &mut room.host,
            host_info: &mut room.host_info,
            work: &mut room.work,
            pool: &room.pool,
            held: &mut room.held,
            scratch: &mut room.scratch,
            info: &mut room.info,
        };
        let mut read = PairReadings::new(self.pairs, K);
        let (mut whole, mut apart) = (Vec::new(), Vec::new());
        for batch in chunk_ranges(0..self.pairs.len(), b) {
            let count = batch.len();
            let mut lambda = part_mut(&mut room.lambda, 0, count * bq);
            degenerate_readings(self.gpu, at, &mut read, batch, &mut lambda, &mut run).unwrap();
            whole.extend(self.rows(&card.b_dot, &room.lambda, count));
            let w = self.rows(&card.w_stack, &room.lambda, count);
            let t = self.t_rows(x, card, &room.lambda, count);
            let sum: Vec<f64> = w.iter().zip(&t).map(|(w, t)| w + t).collect();
            let least = BITES * max_abs(&sum);
            assert!(
                max_abs(&w) > least && max_abs(&t) > least,
                "both feeds count"
            );
            apart.extend(sum);
        }
        [whole, apart].map(|rows| {
            let mut read = read.clone();
            read.add_walk(0..self.pairs.len(), &rows);
            degenerate_part(
                self.gpu,
                at,
                &read,
                &x.phi,
                &x.split,
                &mut room.lambda,
                &mut run,
            )
            .unwrap()
        })
    }

    /// Today's part, by `degenerate_terms`.
    fn today(
        &self,
        x: &Inputs,
        card: &Card,
        at: &ReadingPoint<'_>,
        sigma: &mut Sigma<'_>,
        room: &mut Room,
    ) -> DegenerateTerms {
        degenerate_terms(
            self.gpu,
            &SHAPE,
            (at.h_mo, at.b_mo),
            (sigma, self.strings),
            (at.vector, at.qd.map(|qd| (qd.weights, qd.w, qd.w_dot))),
            (at.batch, at.floor, at.lwork),
            (self.pairs, &x.phi, &x.split, at.energy),
            (at.h_dot, part(&card.b_dot, 0, card.b_dot.len()), at.c_dot),
            &mut room.held,
            (
                &mut room.host,
                &mut room.host_info,
                &mut room.work,
                &room.pool,
            ),
            &mut room.scratch,
            &mut room.info,
        )
        .unwrap()
    }

    /// The module's comparisons at `roots`, at each of `batches` pairs a
    /// batch.
    fn compare(&self, sigma: &mut Sigma<'_>, roots: usize, dim: usize, batches: &[usize]) {
        let x = Inputs::new(roots, dim, self.pairs.len());
        let (card, mut room) = (self.card(&x), self.room(&x, roots));
        let w: Vec<f64> = (0..4).map(|k| R[k / 2] * R[k % 2]).collect();
        let at = ReadingPoint {
            f: &SHAPE,
            h_mo: part(&card.h, 0, x.h.len()),
            b_mo: part(&card.b, 0, x.b.len()),
            vector: part(&card.vector, 0, x.vector.len()),
            strings: self.strings,
            qd: (roots == 2).then_some(QdReading {
                weights: &WEIGHTS,
                w: &w,
                w_dot: Some(&x.w_dot),
            }),
            batch: BATCH,
            floor: FLOOR,
            lwork: self.lwork,
            energy: 0.0,
            h_dot: part(&card.h_dot, 0, x.h_dot.len()),
            c_dot: part(&card.c_dot, 0, x.c_dot.len()),
        };
        let today = self.today(&x, &card, &at, sigma, &mut room);
        let scale = max_abs(&today.part);
        for &b in batches {
            let got = self.by_three(&x, &card, &at, sigma, &mut room, b);
            for (feed, got) in ["Ḃ", "W and T"].iter().zip(got) {
                let off = max_abs_diff(&got.part, &today.part) / scale;
                let shift = (got.rotation_shift - today.rotation_shift).abs();
                println!(
                    "{roots} root(s), {b} pair(s) a batch, fed {feed}: the part off by {off:.1e} \
                     of {scale:.2e} (bar {BAR:.0e}), the energy's shift by {shift:.1e} of {:.2e}",
                    today.rotation_shift
                );
                assert!(off <= BAR, "the part is off by {off:e}");
                assert!(
                    shift <= BAR * today.rotation_shift,
                    "the shift is off by {shift:e}"
                );
            }
        }
    }
}

/// The two pairs that share an orbital, in one batch at one root.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_pairs_in_one_batch_are_the_terms_pair_by_pair() {
    at_roots(1, &PAIRS[..2], &[2]);
}

/// The four pairs at one root.
///
/// Slow: `two_pairs_in_one_batch_are_the_terms_pair_by_pair` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn four_pairs_in_one_batch_or_four_are_the_terms_pair_by_pair() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    at_roots(1, &PAIRS, &[1, 4]);
}

/// The four pairs at a QD state with a weight slot.
///
/// Slow: `two_pairs_in_one_batch_are_the_terms_pair_by_pair` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_qd_states_four_pairs_in_one_batch_or_four_are_the_terms_pair_by_pair() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    at_roots(2, &PAIRS, &[1, 4]);
}

/// The module's comparisons of `pairs` at `roots` and `batches`, on the
/// card.
fn at_roots(roots: usize, pairs: &[[usize; 2]], batches: &[usize]) {
    fb_ci::check_library().unwrap();
    let books = ledger(&[0]).unwrap();
    let budget = books.budget("degenerate pairs");
    let gpu = GpuResources::new(0, 0);
    let gpu = &*gpu.lock().unwrap();
    let act = SHAPE.counts.act;
    let set = StringSet::new(act, SHAPE.electrons / 2).unwrap();

    // The strings and the sigma, tenants of a lease of their own.
    let mut layout = Layout::new();
    let len = DeviceStringSet::staging_len(&set);
    let tables = [layout.span(len), layout.span(len)];
    let spans = SigmaSpans::new(&mut layout, &set, &set).unwrap();
    let leased = ledger(&[0]).unwrap();
    (leased.budget("tables")).scratch(0, Kind::Device, layout.bytes());
    leased.finish(&["tables"], &[vec![]]).unwrap();
    let lease = leased.lease("tables");
    let [alpha, beta] = tables.map(|table| {
        let mut copy = DeviceStringSet::new(lease.device(0, table), &set);
        let staging = budget.pinned::<u64>(0, len);
        drop(
            copy.upload(gpu.stream(), &set, staging)
                .unwrap()
                .sync()
                .unwrap(),
        );
        copy
    });

    // The largest order a walk solves, Sr's and Si's bases.
    let lwork = syevd_lwork(1..=act.pow(3), |n| gpu.syevd_lwork(n)).unwrap();
    let rig = Rig {
        gpu,
        budget: &budget,
        pairs,
        strings: (&alpha, &beta),
        lwork,
        lens: [
            pc_hessian_product_scratch(&SHAPE, &spans, 1, (BATCH, lwork)).unwrap(),
            qd_pc_hessian_product_scratch(&SHAPE, &spans, 2, 1, (BATCH, lwork)).unwrap(),
        ],
    };
    let mut sigma = spans.carve(&lease, 0);
    rig.compare(&mut sigma, roots, set.count().pow(2), batches);
}
