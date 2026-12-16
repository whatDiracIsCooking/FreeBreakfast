//! `fb_mcscf::nevpt2::hessian::degenerate_terms`' weight slot at a QD
//! state (tier 4, #4275; `docs/nevpt2_hessian.md`, "A degenerate inactive
//! pair": at dynamic weights each π/4 reading's G^P_j gains
//! ⟨ẇ^j, ∂p/∂δ_P⟩), by the product's symmetry at seeded inputs: on
//! `common::water`'s SA3 point at the weights (0.5, 0.3, 0.2)
//! (`sa_water_sa3_unequal`, in a fixed gauge), W = R Rᵀ at R = (0.6, 0.64,
//! 0.48), PC's floor `FLOOR` = 3e-7 (as
//! `nevpt2_pc_qd_product_symmetry_device.rs` takes it), one forced pair P
//! of virtuals, (23, 17), in one irrep of the point's C2v (no degeneracy
//! needed: the readings are the Taylor terms at any pair), K = 2
//! coordinates of seeded ḣ and Ḃ,
//! ċ = 0, seeded φ^P and d^P, and a seeded weight slot ẇ^j summing to 0:
//!
//! - **The slot's share**: the part with the slot less the part without,
//!   D, is φ^P_i a_j + φ^P_j a_i, a_j = Σ_r ẇ^j_r ∂p_r/∂δ_P (K^P_j's only
//!   change), where a_j is read **the other way round**: one
//!   `qd_pc_hessian_product` at z = 0 at the pair's π/4 turned point (Uᵀ h
//!   U, Uᵀ B_Q U, turned on the host) along the weight slot alone, (0, 0,
//!   0, ẇ^j), its h̄'s change paired with the reading's direction, h̄̇_pp −
//!   h̄̇_qq. The two sides agree by the symmetry of the product's (h, ω)
//!   block, so a wrong layout of ẇ (`r + n j`), a wrong reading or a lost
//!   turn shows.
//!
//! **The bar, by analysis**: `BAR` = 1e-10 of the largest element of
//! either part. The two sides are different product calls at one point:
//! the product's own asymmetry at this point and floor is under 1e-12 of
//! its largest pairing (`the_qd_pc_product_is_symmetric_at_unequal_weights_
//! and_a_thin_kept`), and D a difference of two parts whose rest, taken
//! twice in one process, agrees within #4127's 1e-10 of the largest on the
//! gfx1200. The slot's share is more than `BITES` (1e4) bars, so the check
//! can fail. A pair across two irreps would not do: there a_j is 0 (the
//! page's "zero at a pair symmetry makes"; on the 3080 the pairs (23, 21),
//! (23, 19) and (23, 18) gave |a| under 1e-16, (23, 20), (23, 17) and
//! (23, 16) 1e-7 to 8e-6).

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
use fb_mcscf::nevpt2::hessian::{degenerate_scratch, degenerate_terms};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_pc_hessian_product, qd_pc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;

use crate::common;

use common::fd;
use common::water::{self, BATCH, Cas, EriS, Run, Sa, Shared};

/// The coordinates.
const K: usize = 2;
/// The seeds of the two (ḣ, Ḃ), φ and d, and ẇ.
const SEEDS: [u64; 5] = [42_750, 42_751, 42_752, 42_753, 42_754];
/// The point's gauge (`Sa::gauged`, #3988), the symmetry case's.
const GAUGE: [u64; 2] = [42_185, 42_186];
/// The state average's weights.
const WEIGHTS: [f64; 3] = [0.5, 0.3, 0.2];
/// R of W = R Rᵀ, a unit vector over the three roots.
const R: [f64; 3] = [0.6, 0.64, 0.48];
/// The floor, of each metric's largest eigenvalue.
const FLOOR: f64 = 3e-7;
/// D against the other way round, of the largest element of either part.
const BAR: f64 = 1e-10;
/// The slot's share is past this many bars.
const BITES: f64 = 1e4;

struct Bufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    held: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

/// What the probe saw: the two parts, φ and the other way round's a.
#[derive(Default)]
struct Got {
    with: Vec<f64>,
    without: Vec<f64>,
    phi: Vec<f64>,
    a: Vec<f64>,
}

struct Output {
    sa: Sa,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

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

/// (h, B) turned by π/4 within `(p, q)` as `degenerate_terms` turns them:
/// column p′ = cos p + sin q, column q′ = −sin p + cos q, so Uᵀ X U turns
/// rows and columns alike; B `[p][r][Q]`, each index of the pair turned.
fn turned(h: &[f64], b: &[f64], (m, q): (usize, usize), (p, o): (usize, usize)) -> [Vec<f64>; 2] {
    let (sin, cos) = std::f64::consts::FRAC_PI_4.sin_cos();
    let mut h = h.to_vec();
    let mut b = b.to_vec();
    let rotate = |x: &mut Vec<f64>, at: &dyn Fn(usize, usize) -> usize, n: usize| {
        for rest in 0..n {
            let (ip, io) = (at(p, rest), at(o, rest));
            let (xp, xo) = (x[ip], x[io]);
            (x[ip], x[io]) = (cos * xp + sin * xo, -sin * xp + cos * xo);
        }
    };
    // h's rows, then its columns.
    rotate(&mut h, &|i, r| i * m + r, m);
    rotate(&mut h, &|i, r| r * m + i, m);
    // B's first orbital index, then its second, over every (other, Q).
    rotate(&mut b, &|i, r| i * m * q + r, m * q);
    rotate(&mut b, &|i, r| ((r / q) * m + i) * q + r % q, m * q);
    [h, b]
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
        let (held, pinned) = degenerate_scratch(&f, ny, K);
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
                held: dev(held),
                product: dev(len),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len).max(qm2).max(pinned))),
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

    #[allow(
        clippy::too_many_lines,
        reason = "the point, the two parts, then the other way round"
    )]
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
        // The pair, as the records name it: the highest virtual and the
        // seventh below it, one irrep (the module's doc).
        let pair = [m - 1, m - 7];
        out.sa.run(s, manager, held, lease, |held, p| {
            let roots = download(held, &p.roots, ny, &mut bufs.host)?;
            upload(held, &roots, &mut bufs.vector, &mut bufs.host)?;
            upload(held, p.host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, p.host_b, &mut bufs.b_mo, &mut bufs.host)?;
            let (h0, b0) = direction(SEEDS[0], m, q);
            let (h1, b1) = direction(SEEDS[1], m, q);
            upload(held, &[h0, h1].concat(), &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &[b0, b1].concat(), &mut bufs.b_dot, &mut bufs.host)?;
            upload(held, &vec![0.0; K * ny], &mut bufs.c_dot, &mut bufs.host)?;
            upload(held, &vec![0.0; m2], &mut bufs.z, &mut bufs.host)?;
            // φ^P and d^P, 0.1 in scale; ẇ^j at `r + n j`, each summing
            // to 0, 0.1 in scale.
            let phi: Vec<f64> = fd::direction(SEEDS[2], K).iter().map(|x| 0.1 * x).collect();
            let split: Vec<f64> = fd::direction(SEEDS[3], K).iter().map(|x| 0.1 * x).collect();
            let raw = fd::direction(SEEDS[4], K * n);
            let w_dot: Vec<f64> = raw
                .chunks(n)
                .flat_map(|d| {
                    let mean = d.iter().sum::<f64>() / n as f64;
                    d.iter().map(move |x| 0.1 * (x - mean))
                })
                .collect();

            let mut part_of = |held: &mut Held<'_>, slot: Option<&[f64]>| -> Result<Vec<f64>> {
                Ok(degenerate_terms(
                    held.gpu(0),
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    (
                        part(&bufs.vector, 0, ny),
                        Some((&WEIGHTS[..], &w[..], slot)),
                    ),
                    (BATCH, FLOOR, s.lwork),
                    (&[pair], &phi, &split, 0.0),
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, K * ny),
                    ),
                    &mut bufs.held,
                    (
                        &mut bufs.host,
                        &mut bufs.host_info,
                        &mut bufs.work,
                        &bufs.pool,
                    ),
                    &mut scratch,
                    &mut bufs.info,
                )?
                .part)
            };
            got.with = part_of(held, Some(&w_dot))?;
            got.without = part_of(held, None)?;
            got.phi = phi;

            // The other way round: at the π/4 turned point along the weight
            // slot alone, h̄̇_pp − h̄̇_qq a coordinate.
            let [h_t, b_t] = turned(p.host_h, p.host_b, (m, q), (pair[0], pair[1]));
            upload(held, &h_t, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &b_t, &mut bufs.b_mo, &mut bufs.host)?;
            upload(held, &vec![0.0; K * m2], &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &vec![0.0; K * qm2], &mut bufs.b_dot, &mut bufs.host)?;
            let len = K * product_len(&f, ny);
            let none = part(&bufs.h_dot, 0, 0);
            qd_pc_hessian_product(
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
                    Some(&w_dot),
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
            let h_bar = download(held, &bufs.product, K * m2, &mut bufs.host)?;
            let [pp, qq] = pair.map(|o| o * (m + 1));
            got.a = (0..K)
                .map(|j| h_bar[j * m2 + pp] - h_bar[j * m2 + qq])
                .collect();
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

/// The module's doc.
///
/// Slow (#4275): `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_degenerate_pairs_weight_slot_is_the_products_other_way_round() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let started = std::time::Instant::now();
    let plan = water::run(Probe, ());
    let got = &plan.output(Probe).got;
    let d: Vec<f64> = got
        .with
        .iter()
        .zip(&got.without)
        .map(|(a, b)| a - b)
        .collect();
    let want: Vec<f64> = (0..K * K)
        .map(|e| {
            let (i, j) = (e % K, e / K);
            got.phi[i] * got.a[j] + got.phi[j] * got.a[i]
        })
        .collect();
    let scale = largest(&got.with).max(largest(&got.without));
    let miss = d
        .iter()
        .zip(&want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    let bar = BAR * scale;
    println!(
        "the pair's part {:?} without the slot, {:?} with; D {d:?} against the other way \
         round {want:?} (a {:?}): off by {miss:.2e}, the bar {bar:.2e} (1e-10 of {scale:.3e}); \
         the slot's share {:.1} bars; {:.1} s",
        got.without,
        got.with,
        got.a,
        largest(&want) / bar,
        started.elapsed().as_secs_f64()
    );
    assert!(
        miss <= bar,
        "D off the other way round by {miss:e}, past {bar:e}"
    );
    assert!(
        largest(&want) > BITES * bar,
        "the slot's share {:e} is under {BITES} bars",
        largest(&want)
    );
}
