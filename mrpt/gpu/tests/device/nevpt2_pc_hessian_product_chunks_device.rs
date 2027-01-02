//! `fb_mrpt::nevpt2::hessian_product::pc_hessian_product` taken in chunks
//! (tier 4; `docs/nevpt2_hessian.md`, "PC"): every
//! chunk of directions reads one store of the base walks' S, K and S₁, the
//! first chunk's base walks filling it and every later chunk's walk
//! backwards the fixed walk at them. Check (c) on `common::water`'s mixed
//! point (cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), all-electron, PC at
//! `common::water::PC_FLOOR`, z seeded on the host as
//! `nevpt2_pc_hessian_product_device.rs` seeds it), along three seeded
//! directions, (ḣ, Ḃ, 0), (0, 0, ċ) and (ḣ, Ḃ, ċ), each ċ a unit singlet
//! orthogonal to the root:
//!
//! - **Symmetry**: with a scratch for one direction, so three chunks, the
//!   3 × 3 matrix ⟨t_a, product(t_b)⟩ over (h, B, c) symmetric within
//!   `SYMMETRIC` = 1e-9 of its largest element.
//! - **Chunks**: that product against the product of one chunk over the
//!   three (the scratch of every direction), each element within
//!   `CHUNKED` = 1e-10 of the one-chunk product's largest element; the
//!   class energies and Φ, the first chunk's, the same.
//!
//! The same two checks of `qd_pc_hessian_product` on `common::water`'s SA2
//! point at W = (0.64, 0.48; 0.48, 0.36), every pair at
//! `common::water::SA_PC_FLOOR`, each direction's ċ_r a unit singlet
//! orthogonal to every root, ṗ and Φ^SA beside the scalars. Its three
//! chunks run under `Batch::Budget` over the host end of a batch of one
//! row, `Batch::Width(1)`'s, and its one chunk over the whole classes', so
//! the chunks' check holds the walks' batches and the multipliers' tiles
//! too.
//!
//! Both bars are rounding's: the two calls' base walks differ by the
//! builders' atomics times a solve's 1 / kept, at most 1e5 at the floors.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::fd;
use common::nevpt2_water::{
    self as water, BATCH, Cas, EriS, PC_FLOOR, Run, SA_PC_FLOOR, Sa, Shared,
};
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mrpt::class::Batch;
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    qd_pc_hessian_product, qd_pc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

/// The directions: (ḣ, Ḃ, 0), (0, 0, ċ) and (ḣ, Ḃ, ċ).
const K: usize = 3;
/// The seeds of z, the two (ḣ, Ḃ) and the two ċ.
const SEEDS: [u64; 5] = [42_010, 42_011, 42_012, 42_013, 42_014];
/// The k × k product's asymmetry, of its largest element.
const SYMMETRIC: f64 = 1e-9;
/// The chunked product against the one chunk's, of its largest element.
const CHUNKED: f64 = 1e-10;

/// What the probe saw.
#[derive(Default)]
struct Got {
    hd: Vec<f64>,
    bd: Vec<f64>,
    cd: Vec<f64>,
    /// Over three chunks and over one: the product, and the class
    /// energies with Φ.
    chunked: (Vec<f64>, Vec<f64>),
    whole: (Vec<f64>, Vec<f64>),
}

struct Bufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

struct ProbeOutput {
    cas: Cas,
    /// The scratch of one direction and of every one.
    scratch: Option<(Span<f64>, Span<f64>)>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// z on the host: symmetric over the core–core and virtual–virtual pairs
/// off the diagonal, 0.05 in scale, as z^c is laid out.
fn multipliers(m: usize, nc: usize, v0: usize) -> Vec<f64> {
    let r = fd::direction(SEEDS[0], m * m);
    let mut z = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..p {
            if (p < nc && qq < nc) || (p >= v0 && qq >= v0) {
                let v = 0.05 * m as f64 * r[p * m + qq];
                z[p * m + qq] = v;
                z[qq * m + p] = v;
            }
        }
    }
    z
}

/// ḣ (symmetric `m²`) and Ḃ (each Ḃ_L symmetric in its pair, `[p][r][Q]`)
/// from `seed`, each of unit norm.
fn direction(seed: u64, m: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let h = fd::direction(seed * 100, m * m);
    let b = fd::direction(seed * 100 + 1, m * m * q);
    let h: Vec<f64> = (0..m * m)
        .map(|k| 0.5 * (h[k] + h[(k % m) * m + k / m]))
        .collect();
    let b: Vec<f64> = (0..m * m * q)
        .map(|k| {
            let (p, r, l) = (k / (m * q), (k / q) % m, k % q);
            0.5 * (b[k] + b[(r * m + p) * q + l])
        })
        .collect();
    let unit = |v: Vec<f64>| {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.into_iter().map(|x| x / n).collect::<Vec<f64>>()
    };
    (unit(h), unit(b))
}

/// A unit singlet orthogonal to the root `c`, from `seed`.
fn ci_direction(s: &Shared<()>, c: &[f64], seed: u64) -> Vec<f64> {
    let mut u = common::singlet(&s.alpha, &s.beta, &fd::direction(seed, s.dim()));
    let along: f64 = u.iter().zip(c).map(|(u, c)| u * c).sum();
    u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    u.iter().map(|u| u / norm).collect()
}

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let (got, e) = download_at(held.gpu(0).stream(), device, (0, len), e)?;
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let e = end.take().expect("the host end is home");
    *end = Some(upload_at(held.gpu(0).stream(), host, device, 0, e)?);
    Ok(())
}

impl Step<Run<ProbeOutput, ()>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, ()>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<()>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<()>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, ()>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (one, _, _) = pc_hessian_product_scratch(&f, &spans, 1, (BATCH, s.lwork))?;
        let (every, host, work) = pc_hessian_product_scratch(&f, &spans, K, (BATCH, s.lwork))?;
        let scratch = (device.span(one), device.span(every));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, dim);
        Ok(ProbeOutput {
            cas,
            scratch: Some(scratch),
            bufs: Bufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * dim),
                z: dev(m2),
                product: dev(len),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(
                    pc_hessian_product_pool(&f.counts, 1)
                        .map(|len| budget.heap(len))
                        .collect(),
                ),
            },
            got: Got::default(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let w = &s.water;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = water::host_b_mo(&s.dims, &s.basis, &b_rows, &w.c, m);
        let host_h = water::host_h_mo(n, &w.h, &w.c, m);
        let (one, every) = out.scratch.take().expect("laid out once");
        let mut scratch = [lease.device(0, one), lease.device(0, every)];
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let mut c = download(held, &p.vector, dim, &mut bufs.host)?;
            let top = (0..dim)
                .max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))
                .unwrap_or(0);
            if c[top] < 0.0 {
                c.iter_mut().for_each(|x| *x = -*x);
            }
            upload(held, &c, &mut bufs.vector, &mut bufs.host)?;
            upload(held, &host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &host_b, &mut bufs.b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let z = multipliers(m, nc, nc + f.counts.act);
            upload(held, &z, &mut bufs.z, &mut bufs.host)?;
            let (h0, b0) = direction(SEEDS[1], m, q);
            let (h2, b2) = direction(SEEDS[2], m, q);
            got.hd = [h0, vec![0.0; m2], h2].concat();
            got.bd = [b0, vec![0.0; qm2], b2].concat();
            got.cd = [
                vec![0.0; dim],
                ci_direction(s, &c, SEEDS[3]),
                ci_direction(s, &c, SEEDS[4]),
            ]
            .concat();
            upload(held, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(held, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;

            let len = K * product_len(&f, dim);
            for (scratch, into) in scratch.iter_mut().zip([&mut got.chunked, &mut got.whole]) {
                let result = pc_hessian_product(
                    held.gpu(0),
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    part(&bufs.vector, 0, dim),
                    part(&bufs.z, 0, m2),
                    (BATCH, PC_FLOOR, s.lwork),
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, K * dim),
                    ),
                    &mut part_mut(&mut bufs.product, 0, len),
                    (
                        &mut bufs.host,
                        &mut bufs.host_info,
                        &mut bufs.work,
                        &bufs.pool,
                    ),
                    scratch,
                    &mut bufs.info,
                )?;
                let mut energies: Vec<f64> =
                    result.energies.classes.iter().map(|c| c.energy).collect();
                energies.push(result.phi);
                *into = (
                    download(held, &bufs.product, len, &mut bufs.host)?,
                    energies,
                );
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// ⟨t_a, product(t_b)⟩ over (h, B, c), the product laid out field by field
/// over the directions (h̄, then Λ, then y).
fn pairing(
    got: &Got,
    product: &[f64],
    (a, b): (usize, usize),
    (m2, qm2, dim): (usize, usize, usize),
) -> f64 {
    let mut value = 0.0;
    for (t, at, n) in [
        (&got.hd, 0, m2),
        (&got.bd, K * m2, qm2),
        (&got.cd, K * (m2 + qm2), dim),
    ] {
        let p = &product[at + b * n..at + (b + 1) * n];
        value += t[a * n..(a + 1) * n]
            .iter()
            .zip(p)
            .map(|(x, y)| x * y)
            .sum::<f64>();
    }
    value
}

/// Both checks over `got` (the module's doc), `dim` the CI's doubles a
/// direction.
fn checks(got: &Got, (m2, qm2, dim): (usize, usize, usize), what: &str) {
    let ((chunked, at_chunked), (whole, at_whole)) = (&got.chunked, &got.whole);
    let pairings: Vec<f64> = (0..K * K)
        .map(|e| pairing(got, chunked, (e / K, e % K), (m2, qm2, dim)))
        .collect();
    let scale = max_abs(&pairings);
    let off = (0..K)
        .flat_map(|a| (0..a).map(move |b| (a, b)))
        .fold(0.0_f64, |l, (a, b)| {
            l.max((pairings[a * K + b] - pairings[b * K + a]).abs())
        });
    println!(
        "{what}: the {K} × {K} product over three chunks {pairings:?}: asymmetric by {off:.1e} \
         of {scale:.3e} ({:.1e})",
        off / scale
    );
    assert!(
        off <= SYMMETRIC * scale,
        "{what}: the chunked product is asymmetric by {off:e}, past {:e}",
        SYMMETRIC * scale
    );
    let scale = max_abs(whole);
    let off = chunked
        .iter()
        .zip(whole)
        .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    println!(
        "{what}: three chunks off one by {off:.1e} of {scale:.3e} ({:.1e})",
        off / scale
    );
    assert!(
        off <= CHUNKED * scale,
        "{what}: three chunks are {off:e} off one, past {:e}",
        CHUNKED * scale
    );
    let (off, scale) = (
        at_chunked
            .iter()
            .zip(at_whole)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs())),
        max_abs(at_whole),
    );
    println!("{what}: the scalars off one chunk's by {off:.1e} of {scale:.3e}");
    assert!(
        off <= CHUNKED * scale,
        "{what}: the scalars are {off:e} off one chunk's, past {:e}",
        CHUNKED * scale
    );
}

/// PC's checks, over one run (the module's doc).
///
/// Slow: `nevpt2_pc_hvp_walk_device.rs`'s `the_whole_walk_is_symmetric` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_chunk_reads_one_store() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Probe, ());
    let s = &plan.bus().shared;
    let f = s.functional();
    let sizes = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    checks(&plan.output(Probe).got, sizes, "PC");
}

/// The QD point's weights and W.
const SA2: [f64; 2] = [0.5, 0.5];
const W: [f64; 4] = [0.64, 0.48, 0.48, 0.36];

struct QdOutput {
    sa: Sa,
    scratch: Option<(Span<f64>, Span<f64>)>,
    /// The host end of a batch of one row, the chunks'.
    narrow: Option<PinnedBuf<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct QdProbe;

impl Step<Run<QdOutput, ()>> for QdProbe {
    const NAME: &'static str = "probe";
    type Output = QdOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<QdOutput, ()>) -> &Slot<QdOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<()>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<()>, _: usize, on: &mut Demands<'_, Run<QdOutput, ()>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<QdOutput> {
        let f = s.functional();
        let (m, q, n) = (f.n_mo(), f.counts.aux, SA2.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (one, _, _) = qd_pc_hessian_product_scratch(&f, &spans, n, 1, (BATCH, s.lwork))?;
        let (every, host, work) =
            qd_pc_hessian_product_scratch(&f, &spans, n, K, (BATCH, s.lwork))?;
        let (_, row, _) =
            qd_pc_hessian_product_scratch(&f, &spans, n, K, (Batch::Width(1), s.lwork))?;
        let scratch = (device.span(one), device.span(every));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, ny);
        Ok(QdOutput {
            sa,
            scratch: Some(scratch),
            narrow: Some(budget.pinned(0, row)),
            bufs: Bufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(ny),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * ny),
                z: dev(m2),
                product: dev(len),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len).max(qm2))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(
                    pc_hessian_product_pool(&f.counts, n)
                        .map(|len| budget.heap(len))
                        .collect(),
                ),
            },
            got: Got::default(),
        })
    }

    fn compute(
        out: &mut QdOutput,
        view: &View<'_, Run<QdOutput, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
        let (one, every) = out.scratch.take().expect("laid out once");
        let (mut one, mut every) = (lease.device(0, one), lease.device(0, every));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.sa.run(s, manager, held, lease, |held, p| {
            let roots = download(held, &p.roots, ny, &mut bufs.host)?;
            upload(held, &roots, &mut bufs.vector, &mut bufs.host)?;
            upload(held, p.host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, p.host_b, &mut bufs.b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let z = multipliers(m, nc, nc + f.counts.act);
            upload(held, &z, &mut bufs.z, &mut bufs.host)?;
            // Each root's ċ_r a unit singlet orthogonal to every root.
            let ci = |seed: u64| -> Vec<f64> {
                (0..n)
                    .flat_map(|r| {
                        let mut u = common::singlet(
                            &s.alpha,
                            &s.beta,
                            &fd::direction(seed + r as u64, dim),
                        );
                        for c in roots.chunks(dim) {
                            let along: f64 = u.iter().zip(c).map(|(u, c)| u * c).sum();
                            u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
                        }
                        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                        u.into_iter().map(move |u| u / norm)
                    })
                    .collect()
            };
            let (h0, b0) = direction(SEEDS[1], m, q);
            let (h2, b2) = direction(SEEDS[2], m, q);
            got.hd = [h0, vec![0.0; m2], h2].concat();
            got.bd = [b0, vec![0.0; qm2], b2].concat();
            got.cd = [vec![0.0; ny], ci(SEEDS[3] * 10), ci(SEEDS[4] * 10)].concat();
            upload(held, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(held, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;

            let len = K * product_len(&f, ny);
            let none = part(&bufs.h_dot, 0, 0);
            for (scratch, narrow, into) in [
                (&mut one, true, &mut got.chunked),
                (&mut every, false, &mut got.whole),
            ] {
                let (batch, end) = if narrow {
                    (Batch::Budget, &mut out.narrow)
                } else {
                    (BATCH, &mut bufs.host)
                };
                let result = qd_pc_hessian_product(
                    held.gpu(0),
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    (&SA2, part(&bufs.vector, 0, ny)),
                    (&W, part(&bufs.z, 0, m2)),
                    (batch, SA_PC_FLOOR, s.lwork),
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, K * ny),
                        None,
                    ),
                    (none, none, none),
                    &mut part_mut(&mut bufs.product, 0, len),
                    (end, &mut bufs.host_info, &mut bufs.work, &bufs.pool),
                    scratch,
                    &mut bufs.info,
                )?;
                let mut scalars = result.p_dot;
                scalars.push(result.phi);
                *into = (download(held, &bufs.product, len, &mut bufs.host)?, scalars);
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<QdOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<QdOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// PC-QD's checks, over one run (the module's doc).
///
/// Slow: `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_qd_chunk_reads_one_store() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(QdProbe, ());
    let s = &plan.bus().shared;
    let f = s.functional();
    let m2 = f.n_mo().pow(2);
    let sizes = (m2, f.counts.aux * m2, SA2.len() * s.dim());
    checks(&plan.output(QdProbe).got, sizes, "PC-QD");
}
