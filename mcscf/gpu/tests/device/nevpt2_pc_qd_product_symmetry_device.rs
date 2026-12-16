//! `fb_mcscf::nevpt2::hessian_product::qd_pc_hessian_product` symmetric at
//! unequal weights and a thin kept span (tier 4, #4218;
//! `docs/nevpt2_hessian.md`, "PC"): on `common::water`'s SA3 point at the
//! weights (0.5, 0.3, 0.2) (`sa_water_sa3_unequal`, in a fixed gauge),
//! W = R Rᵀ at R = (0.6, 0.64, 0.48), z seeded on the host, along three
//! seeded directions, (ḣ, Ḃ, 0), (0, 0, {ċ_r}) and (ḣ, Ḃ, {ċ_r}), each ċ_r
//! a unit singlet orthogonal to every root, every pair at the floor
//! `FLOOR` = 3e-7, which keeps the near-null modes
//! `common::water::PC_FLOOR`'s note names down to 3.6e-7 of their metric's
//! largest eigenvalue (at the round-off cut they are intruders):
//!
//! - **Symmetry**: the 3 × 3 matrix ⟨t_a, product(t_b)⟩ over (h, B,
//!   {c_r}) symmetric within `SYMMETRIC` = 1e-12 of its largest element.
//!
//! The bar is rounding's: the solves amplify a build's rounding in Ṡ and K̇
//! by 1 / kept. With Ṡ and K̇ the class metrics' own polarization
//! (`pc_hvp`'s "Exact by degree") the asymmetry was 7e-14 to 1.7e-13 of
//! the largest over three runs on the gfx1200; summed from the line's six
//! rungs, as before #4218, 2.6e-12 to 5.9e-12.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_pc_hessian_product, qd_pc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;

use crate::common;

use common::fd;
use common::water::{self, BATCH, Cas, EriS, Run, Sa, Shared};

/// The directions: (ḣ, Ḃ, 0), (0, 0, {ċ_r}) and (ḣ, Ḃ, {ċ_r}).
const K: usize = 3;
/// The seeds of z, the two (ḣ, Ḃ) and the two {ċ_r}.
const SEEDS: [u64; 5] = [42_180, 42_181, 42_182, 42_183, 42_184];
/// The k × k product's asymmetry, of its largest element.
const SYMMETRIC: f64 = 1e-12;
/// The point's gauge (`Sa::gauged`, #3988).
const GAUGE: [u64; 2] = [42_185, 42_186];
/// The state average's weights.
const WEIGHTS: [f64; 3] = [0.5, 0.3, 0.2];
/// R of W = R Rᵀ, a unit vector over the three roots.
const R: [f64; 3] = [0.6, 0.64, 0.48];
/// The floor, of each metric's largest eigenvalue.
const FLOOR: f64 = 3e-7;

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

/// What the probe saw: the directions and the product.
#[derive(Default)]
struct Got {
    hd: Vec<f64>,
    bd: Vec<f64>,
    cd: Vec<f64>,
    product: Vec<f64>,
    ny: usize,
}

struct Output {
    sa: Sa,
    scratch: Option<Span<f64>>,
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

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = held
        .gpu(0)
        .stream()
        .download(e, &part(device, 0, len))?
        .sync()?;
    let got = e[..len].to_vec();
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut e = end.take().expect("the host end is home");
    e[..host.len()].copy_from_slice(host);
    let e = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// W = R Rᵀ, row-major.
fn w() -> Vec<f64> {
    R.iter()
        .flat_map(|&a| R.iter().map(move |&b| a * b))
        .collect()
}

impl Step<Run<Output, ()>> for Probe {
    const NAME: &'static str = "probe";
    type Output = Output;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<Output, ()>) -> &Slot<Output> {
        &bus.probe
    }

    fn placement(_: &Shared<()>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<()>, _: usize, on: &mut Demands<'_, Run<Output, ()>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<Output> {
        let f = s.functional();
        let (m, q, n) = (f.n_mo(), f.counts.aux, WEIGHTS.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?.gauged(GAUGE);
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (every, host, work) =
            qd_pc_hessian_product_scratch(&f, &spans, n, K, (BATCH, s.lwork))?;
        let scratch = device.span(every);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, ny);
        Ok(Output {
            sa,
            scratch: Some(scratch),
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
        out: &mut Output,
        view: &View<'_, Run<Output, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), WEIGHTS.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        let w = w();
        out.sa.run(s, manager, held, lease, |held, p| {
            let roots = download(held, &p.roots, ny, &mut bufs.host)?;
            got.ny = ny;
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
            let result = qd_pc_hessian_product(
                held.gpu(0),
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (&mut *p.spare, p.sets),
                (&WEIGHTS, part(&bufs.vector, 0, ny)),
                (&w, part(&bufs.z, 0, m2)),
                (BATCH, FLOOR, s.lwork),
                (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * ny),
                    None,
                ),
                (none, none, none),
                &mut part_mut(&mut bufs.product, 0, len),
                (
                    &mut bufs.host,
                    &mut bufs.host_info,
                    &mut bufs.work,
                    &bufs.pool,
                ),
                &mut scratch,
                &mut bufs.info,
            )?;
            let kept = result
                .adjoint
                .walked
                .iter()
                .step_by(n + 1)
                .flat_map(|e| e.classes.iter().map(|c| c.kept))
                .filter(|&k| k > 0.0)
                .fold(f64::INFINITY, f64::min);
            println!(
                "PC-QD at floor {:e}: the smallest kept over the kets {kept:.3e}",
                FLOOR
            );
            got.product = download(held, &bufs.product, len, &mut bufs.host)?;
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<Output, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<Output, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// ⟨t_a, product(t_b)⟩ over (h, B, {c_r}), the product laid out field by
/// field over the directions (h̄, then Λ, then y).
fn pairing(got: &Got, (a, b): (usize, usize), (m2, qm2, ny): (usize, usize, usize)) -> f64 {
    let mut value = 0.0;
    for (t, at, n) in [
        (&got.hd, 0, m2),
        (&got.bd, K * m2, qm2),
        (&got.cd, K * (m2 + qm2), ny),
    ] {
        let p = &got.product[at + b * n..at + (b + 1) * n];
        value += t[a * n..(a + 1) * n]
            .iter()
            .zip(p)
            .map(|(x, y)| x * y)
            .sum::<f64>();
    }
    value
}

/// The module's doc.
///
/// Slow (#4218): `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_product_is_symmetric_at_unequal_weights_and_a_thin_kept() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Probe, ());
    let s = &plan.bus().shared;
    let f = s.functional();
    let m2 = f.n_mo().pow(2);
    let got = &plan.output(Probe).got;
    let sizes = (m2, f.counts.aux * m2, got.ny);
    let pairings: Vec<f64> = (0..K * K)
        .map(|e| pairing(got, (e / K, e % K), sizes))
        .collect();
    let scale = largest(&pairings);
    let off = (0..K)
        .flat_map(|a| (0..a).map(move |b| (a, b)))
        .fold(0.0_f64, |l, (a, b)| {
            l.max((pairings[a * K + b] - pairings[b * K + a]).abs())
        });
    println!(
        "PC-QD at {:?}: the {K} × {K} product {pairings:?}: asymmetric by {off:.1e} of \
         {scale:.3e} ({:.1e})",
        WEIGHTS,
        off / scale
    );
    assert!(
        off <= SYMMETRIC * scale,
        "the product is asymmetric by {off:e}, past {:e}",
        SYMMETRIC * scale
    );
}
