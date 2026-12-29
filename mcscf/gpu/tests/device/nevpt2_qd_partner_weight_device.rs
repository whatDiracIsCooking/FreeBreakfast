//! `fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product`'s weight
//! slot with partners in play (tier 4; `docs/nevpt2_hessian.md`,
//! "The Hessian-vector product", "SC", "Dynamic weights"), at a symmetric
//! point: `common::water`'s SA2 (0.5, 0.5) water (`Sa`), C2v, at its
//! canonical orbitals, **unmixed** (where `nevpt2_qd_hessian_product_device.rs`
//! mixes the core and the virtuals, which breaks the symmetry), in
//! `Sa::gauged`'s gauge (that file's seeds `GAUGE`), W = R Rᵀ at
//! R = (0.8, 0.6) and that file's seeded multipliers z. There root 0's
//! tables have one Sijr tuple empty by symmetry, |N| ≤ 1e-14, and a seeded
//! direction b = (ḣ_a, Ḃ_a), each of unit norm and symmetry-breaking,
//! populates it at second order (N^uu 3.1e-7), as does its partner
//! v = (ḣ_b, Ḃ_b), a second seeded one: the walk scores the pair by ρ_τ,
//! its weighted defect 1.1e-8 (measured), accepted under 1e-6. So the
//! partner's tables are read, unlike off the symmetric point.
//!
//! Three directions, each partnered by v: (b, ẇ_a), (b, 0) and (0, ẇ_a),
//! ẇ_a a unit vector of two weights summing to 0 (`TAKEN.directions`'
//! first seed), as a dynamic weights' ẇ = W′ ė. A partner takes no weight
//! slot: its ẇ would move γ_SA alone, which reaches the walk only
//! through ε, and so only Δ and the line's step, which no table the walk
//! scores reads (`hessian_product`'s "The QD product").
//!
//! - **The weight slot against the difference, partners in play**:
//!   (b, ẇ_a) less (b, 0), and (0, ẇ_a), each's ḣ̄, ẏ, Λ̇ (at the samples
//!   and in one contraction), Ẋ, Ȧ and ṗ, against the committed five-point
//!   difference at w ± h ẇ_a, ± 2h ẇ_a (`TAKEN.h` = 2⁻¹², (h, B, {c_r})
//!   and z held) of `qd_adjoint` (SC's pair walk at W) plus `zc::adjoint`
//!   and of N_r by the gradient's route, as
//!   `nevpt2_qd_hessian_product_device.rs` takes it
//!   (`tests/data/nevpt2_qd_partner_weight_device_fd.json`, the generator
//!   below), within `DIFFERENCE` = 1e-7 of each output's largest element:
//!   the product is linear in its weight slot past the ray's limit, which
//!   ẇ does not reach, so the difference of the two partnered directions is
//!   the slot's column. The guard: every pair walk element's class
//!   energies, Φ^SA, N and Λ's contraction at the point, within 1e-9.
//!   Written on the gfx1200: the ladder from h to h / 2 moved by at most
//!   6.6e-10 of an output's largest element (A's).
//! - **Partners in play**: root 0's report along each of (b, ·) names the
//!   populated Sijr tuple, and its weighted defect against v is above
//!   1e-12 and under the refusal's 1e-6; along (0, ẇ_a) nothing is
//!   populated.
//!
//! Slow: the SA solve and a partnered product, each direction's walk
//! with its partner's twelve shifted passes a class.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product_pool;
use fb_mcscf::nevpt2::hessian_product::{
    product_len, qd_sc_hessian_product, qd_sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::qd_adjoint::{adjoint_scratch, arrays_len};
use fb_mcscf::nevpt2::qd_hvp::QdEmptyReport;
use fb_mcscf::nevpt2::sc::Class;
use fb_mcscf::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_scratch;
use fb_mcscf::nevpt2::zc;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

use common::fd;
use common::nevpt2_water::{self as water, BATCH, Cas, EriS, Run, Sa, Shared};

use super::nevpt2_qd_hessian_product_device::{
    Bufs, Fields, GAUGE, Held3, SA2, SEED, W, adjoint, direction, dot, download, fields, held3,
    multipliers, projected, samples, upload, weight_direction,
};

const TEST: &str = "nevpt2_qd_partner_weight_device";
/// The difference's step, Λ's samples' seed (`nevpt2_qd_hessian_product_device`'s,
/// which `Held3` and `samples` read) and ẇ_a's seed beside a second, unread,
/// kept so the committed reference's `TAKEN` still matches.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 40_880,
    directions: [42_311, 42_312],
};
/// The directions a call: (b, ẇ_a), (b, 0) and (0, ẇ_a).
const K: usize = 3;
/// The seeds of b's and v's (ḣ, Ḃ), through that file's `direction`.
const B_SEED: u64 = SEED + 50;
const V_SEED: u64 = SEED + 51;
/// The product against the difference, of each output's largest element.
const DIFFERENCE: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-9;
/// A weighted defect above this reads the partner's tables; the walk
/// refuses one past 1e-6.
const SCORED: f64 = 1e-12;
const REFUSED: f64 = 1e-6;

/// The partnered call's product over the `K` directions, ṗ and reports.
struct Run1 {
    fields: Fields,
    p_dot: Vec<f64>,
    reports: Vec<QdEmptyReport>,
}

#[derive(Default)]
struct Got {
    run: Option<Run1>,
    guard: Vec<f64>,
    roots: Vec<f64>,
    base: Held3,
    /// Under the generator, the difference along ẇ_a at `TAKEN.h` and at
    /// half of it.
    difference: Vec<f64>,
    half: Vec<f64>,
}

struct Output {
    sa: Sa,
    mo: [DeviceBuf<f64>; 2],
    partner: [DeviceBuf<f64>; 3],
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<Output, bool>> for Probe {
    const NAME: &'static str = "probe";
    type Output = Output;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<Output, bool>) -> &Slot<Output> {
        &bus.probe
    }

    fn placement(_: &Shared<bool>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<bool>, _: usize, on: &mut Demands<'_, Run<Output, bool>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<bool>, budget: &Budget<'_>) -> Result<Output> {
        let f = s.functional();
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?.gauged(GAUGE);
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH)?;
        let qd = adjoint_scratch(&f, dim, walk)?;
        let phi = zc::adjoint_scratch(&f, n, &spans);
        let all = [
            qd_sc_hessian_product_scratch(&f, &spans, n, 2 * K, BATCH)?,
            (qd.0, qd.1, 0),
            phi,
        ];
        let (need, host, work) = all.iter().fold((0, 0, 0), |(d, p, w), &(a, b, c)| {
            (d.max(a), p.max(b), w.max(c))
        });
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, n * dim);
        let (arrays, bars) = arrays_len(&f, n);
        Ok(Output {
            sa,
            scratch: Some(scratch),
            mo: [dev(m2), dev(qm2)],
            partner: [dev(K * m2), dev(K * qm2), dev(K * n * dim)],
            bufs: Bufs {
                vectors: dev(n * dim),
                skewed: dev(1),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * n * dim),
                z: dev(m2),
                arrays: dev(arrays),
                bars: dev(bars),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(n * dim),
                w_act: dev(f.counts.act.pow(2)),
                product: dev(len),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len))),
                info: budget.device(0, 1),
                host_info: Some(budget.pinned(0, 1)),
                pool: HeldPool::new(
                    qd_sc_hessian_product_pool(&f.counts, n)
                        .map(|len| budget.heap(len))
                        .collect(),
                ),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut Output,
        view: &View<'_, Run<Output, bool>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got, [h_mo, b_mo], [ph, pb, pc]) =
            (&mut out.bufs, &mut out.got, &mut out.mo, &mut out.partner);
        out.sa.run(s, manager, held, lease, |held, p| {
            let gpu = held.gpu(0);
            let roots = download(gpu, &p.roots, (0, ny), &mut bufs.host)?;
            upload(gpu, &roots, &mut bufs.vectors, &mut bufs.host)?;
            let (host_h, host_b) = (p.host_h.to_vec(), p.host_b.to_vec());
            upload(gpu, &host_h, h_mo, &mut bufs.host)?;
            upload(gpu, &host_b, b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(gpu, &zs, &mut bufs.z, &mut bufs.host)?;
            let integrals = (part(&*h_mo, 0, m2), part(&*b_mo, 0, qm2));

            let w_a = weight_direction(TAKEN.directions[0], n);
            let (ha, ba) = direction(B_SEED, m, q);
            let (hb, bb) = direction(V_SEED, m, q);
            let zero = |len: usize| vec![0.0; len];
            // The directions: (b, ẇ_a), (b, 0), (0, ẇ_a).
            let mut hd = Vec::new();
            let mut bd = Vec::new();
            let mut wd = Vec::new();
            for k in 0..K {
                let on = k < 2;
                hd.extend(if on { ha.clone() } else { zero(m2) });
                bd.extend(if on { ba.clone() } else { zero(qm2) });
                wd.extend(if k == 1 { zero(n) } else { w_a.clone() });
            }
            upload(gpu, &hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(gpu, &zero(K * ny), &mut bufs.c_dot, &mut bufs.host)?;
            upload(gpu, &zero(K * ny), pc, &mut bufs.host)?;

            let (energies, phi, n_r) = adjoint(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                &roots,
                &SA2,
                bufs,
                &mut scratch,
            )?;
            got.base = held3(gpu, bufs, (&host_h, &host_b), (m, q, ny), &n_r)?;
            got.guard = energies;
            got.guard.push(phi);
            got.guard.extend(&n_r);
            got.guard.push(got.base.contraction);
            got.roots = roots.clone();

            if s.extra {
                let mut at = |o: f64| -> Result<Vec<f64>> {
                    let weights: Vec<f64> = SA2.iter().zip(&w_a).map(|(w, d)| w + o * d).collect();
                    let (_, _, n_r) = adjoint(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        &roots,
                        &weights,
                        bufs,
                        &mut scratch,
                    )?;
                    Ok(held3(gpu, bufs, (&host_h, &host_b), (m, q, ny), &n_r)?.flat())
                };
                for (step, into) in [(TAKEN.h, 0), (TAKEN.h / 2.0, 1)] {
                    let mut d = vec![0.0; got.base.flat().len()];
                    // Each term over W h as it lands, not accumulate's one division.
                    for &(o, wt) in FIRST_5.points() {
                        let (o, wt) = (f64::from(o), f64::from(wt));
                        for (d, x) in d.iter_mut().zip(at(o * step)?) {
                            *d += wt * x / (f64::from(FIRST_5.denominator()) * step);
                        }
                    }
                    match into {
                        0 => got.difference = d,
                        _ => got.half = d,
                    }
                }
            }

            // Every direction partnered by v = (ḣ_b, Ḃ_b).
            let (mut ph_all, mut pb_all) = (Vec::new(), Vec::new());
            for _ in 0..K {
                ph_all.extend(&hb);
                pb_all.extend(&bb);
            }
            upload(gpu, &ph_all, ph, &mut bufs.host)?;
            upload(gpu, &pb_all, pb, &mut bufs.host)?;
            let len = K * product_len(&f, ny);
            {
                let result = qd_sc_hessian_product(
                    gpu,
                    &f,
                    integrals,
                    (&mut *p.spare, p.sets),
                    (&SA2, part(&bufs.vectors, 0, ny)),
                    (&W, part(&bufs.z, 0, m2)),
                    BATCH,
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, K * ny),
                        Some(&wd),
                    ),
                    (
                        part(&*ph, 0, K * m2),
                        part(&*pb, 0, K * qm2),
                        part(&*pc, 0, K * ny),
                    ),
                    &mut part_mut(&mut bufs.product, 0, len),
                    (&mut bufs.host, &mut bufs.work, &bufs.pool),
                    &mut scratch,
                )?;
                got.run = Some(Run1 {
                    fields: fields(gpu, (&bufs.product, K), (m2, qm2, ny), &mut bufs.host)?,
                    p_dot: result.p_dot,
                    reports: result.reports,
                });
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<Output, bool>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<Output, bool>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Every check over one run (the module's doc).
///
/// Slow: `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
/// fast representative.
/// `qd_sc_hessian_product`'s weight slot on the unmixed, symmetric water
/// SA2, partners in play at an empty tuple, against the five-point
/// difference along ẇ.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the checks, in the module doc's order"
)]
fn at_the_symmetric_point_the_weight_slot_is_the_difference_with_partners_in_play() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Probe, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let (n, ny) = (SA2.len(), SA2.len() * dim);
    let with = got.run.as_ref().expect("the partnered call ran");

    // Partners in play: root 0's Sijr tuple, populated along b and v.
    let sijr = Class::ALL.iter().position(|c| *c == Class::Sijr).unwrap();
    for (k, report) in with.reports.iter().enumerate() {
        let ket = &report.kets[0];
        let populated: usize = ket.populated.iter().map(Vec::len).sum();
        let defect = ket.defects[0];
        println!(
            "direction {k}, root 0: {populated} populated (Sijr {}), N^uu {:.3e}, weighted \
             defect against v {defect:.3e}",
            ket.populated[sijr].len(),
            ket.population
        );
        if k < 2 {
            assert!(
                !ket.populated[sijr].is_empty(),
                "direction {k} populates no empty Sijr tuple: the point is not the symmetric one"
            );
            assert!(
                defect > SCORED && defect < REFUSED,
                "direction {k}: the partner's weighted defect {defect:e} is not in ({SCORED:e}, \
                 {REFUSED:e}): its tables were not read, or the pair is refused"
            );
        } else {
            assert_eq!(populated, 0, "along ẇ alone nothing is populated");
        }
    }

    // The weight slot against the difference, partners in play.
    let reference = fd::read(TEST, &TAKEN, "weights");
    let moved = fd::guard(TEST, &reference, &got.guard, GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    let d = got.base.unflat(&reference.difference[0]);
    let y_d = projected(&d.y, &got.roots, dim);
    let at = |v: &[f64], k: usize, len: usize| v[k * len..(k + 1) * len].to_vec();
    let column = |v: &[f64], len: usize, k: Option<usize>| -> Vec<f64> {
        match k {
            Some(k) => at(v, k, len),
            None => at(v, 0, len)
                .iter()
                .zip(at(v, 1, len))
                .map(|(a, b)| a - b)
                .collect(),
        }
    };
    let w = fd::direction(TAKEN.seed + 1, qm2);
    for (how, k) in [("(b, ẇ_a) less (b, 0)", None), ("(0, ẇ_a)", Some(2))] {
        let t = &with.fields;
        let lambda_k = column(&t.lambda, qm2, k);
        let lambda: Vec<f64> = samples(qm2).iter().map(|&i| lambda_k[i]).collect();
        let (h, y, x, a) = (
            column(&t.h, m2, k),
            column(&t.y, ny, k),
            column(&t.x, m2, k),
            column(&t.a, m2, k),
        );
        let p_dot = column(&with.p_dot, n, k);
        for (what, analytic, difference, scale) in [
            ("ḣ̄", &h[..], &d.h[..], max_abs(&h)),
            ("ẏ", &y[..], &y_d[..], max_abs(&y)),
            ("Λ̇", &lambda[..], &d.lambda[..], max_abs(&lambda_k)),
            ("Ẋ", &x[..], &d.x[..], max_abs(&x)),
            ("Ȧ", &a[..], &d.a[..], max_abs(&a)),
            ("ṗ", &p_dot[..], &d.n[..], max_abs(&d.n)),
        ] {
            let off = max_abs_diff(analytic, difference);
            println!(
                "{how}: {what} off the difference by {off:.2e} of its largest {scale:.3e} \
                 ({:.1e})",
                off / scale
            );
            assert!(
                off <= DIFFERENCE * scale,
                "{how}: {what} is {off:e} off the difference, past {:e}",
                DIFFERENCE * scale
            );
        }
        let contraction = dot(&lambda_k, &w);
        let scale: f64 = lambda_k.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum();
        let off = (contraction - d.contraction).abs();
        println!(
            "{how}: Λ̇'s contraction {contraction:.6e} off by {off:.2e} of its scale {scale:.3e} \
             ({:.1e})",
            off / scale
        );
        assert!(
            off <= DIFFERENCE * scale,
            "{how}: Λ̇'s contraction is {off:e} off, past {:e}",
            DIFFERENCE * scale
        );
    }
}

/// The generator: the five-point difference along ẇ_a of `qd_adjoint` plus
/// `zc::adjoint` and of N, X and A at the symmetric point, at `TAKEN.h`,
/// its ladder against `h / 2` printed, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let plan = water::run(Probe, true);
    let got = &plan.output(Probe).got;
    let (d, half) = (got.base.unflat(&got.difference), got.base.unflat(&got.half));
    for (what, at, h) in [
        ("h̄", &d.h, &half.h),
        ("y", &d.y, &half.y),
        ("Λ", &d.lambda, &half.lambda),
        ("X", &d.x, &half.x),
        ("A", &d.a, &half.a),
        ("N", &d.n, &half.n),
    ] {
        let (moved, scale) = (max_abs_diff(at, h), max_abs(at));
        println!(
            "along ẇ: {what}'s ladder moves by {moved:.2e} of {scale:.3e} ({:.1e}) from h to h / 2",
            moved / scale
        );
    }
    let mut cases = BTreeMap::new();
    cases.insert(
        "weights".to_owned(),
        fd::Case {
            value: got.guard.clone(),
            difference: vec![got.difference.clone()],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
