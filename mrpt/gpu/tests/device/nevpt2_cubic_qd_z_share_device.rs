//! `fb_mrpt::nevpt2::cubic_response::qd_z_share` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state", "The
//! bars"): b^A's Z share at the unequal-weight QD point, SC and PC, its
//! joint and frame parts apart.
//!
//! - **Check (a)**: at the harness's unequal-weight point, the joint part
//!   plus the frame part over every coordinate, the operators built there
//!   by an SA-3 `water::Sa` started at the point's C₀ and gauged as it is,
//!   against the harness's `z` part of `qd_unequal_b_shares` (the
//!   Richardson difference of Z·g's part of L[W^P]_x along (A, x^A)),
//!   within twice its error bar, every coordinate and every (κ_nr, roots,
//!   pairs) row; the κ_oo rows within twice their bar of zero, the
//!   share's. Every row: the skew H₂CO is C₁.
//! - **The frame part is seen**: the joint part alone misses by more than
//!   ten times the bar on some row.
//!
//! Slow: no fast representative; `nevpt2_cubic_qd_unequal_b_shares_device`'s
//! fast case is the harness's.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::{b_shares, lx};
use common::pass::upload;
use common::reference_point::GAUGE;
use common::water::{self, Cas, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared};
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::third_derivative::{Rotations, Spans, ThirdDerivative};
use fb_mrpt::nevpt2::cubic_response::qd_z_share::{qd_z_share, qd_z_share_scratch};
use fb_mrpt::nevpt2::cubic_response::z_share::ZShare;

use crate::{common, nevpt2_cubic_qd_unequal_b_shares_device as unequal};

/// What the probe takes from the point, on the host: C₀, the roots and
/// weights, each contraction's λ = (Z, {z_r}), the coordinates' integral
/// derivatives and x^A's κ and ċ.
pub(crate) struct Extra {
    pub(crate) c: Vec<f64>,
    pub(crate) weights: Vec<f64>,
    pub(crate) lambdas: Vec<(Vec<f64>, Vec<f64>)>,
    pub(crate) h_x: Vec<f64>,
    pub(crate) tau: Vec<f64>,
    pub(crate) w: Vec<f64>,
    pub(crate) kappa: Vec<f64>,
    pub(crate) c_dot: Vec<f64>,
}

pub(crate) struct ProbeOutput {
    sa: Sa,
    spans: Option<Spans>,
    /// h^x, τ^x, W^x and λ on gpu0, and the share's scratch.
    bufs: [DeviceBuf<f64>; 4],
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    /// Each contraction's share, then the solve's roots.
    pub(crate) got: Mutex<Option<(Vec<ZShare>, Vec<f64>)>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "qd_z_share";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Extra>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>) {
        let m = s.water.n_mo;
        let (cas, transform) = (
            Cas::demands(s),
            EriManager::transform_least(&s.dims, (m, m)),
        );
        on.bytes(EriS, cas.0.max(transform.0), cas.1.max(transform.1));
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let n3 = 3 * w.molecule.natoms() as usize;
        let nr = s.extra.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let spans = Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            (m, nc, a),
            nr,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (scratch, host) = qd_z_share_scratch(&sizing, (m, nc, a), nr, n3)?;
        let size = s.count() + nr * s.dim() + nr * (nr - 1) / 2;
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Some(spans),
            bufs: [n3 * m * m, n3 * m * m, n3 * q * m * m, size].map(dev),
            scratch: dev(scratch),
            host: Some(budget.pinned(0, host.max(n3 * q * m * m).max(nr * s.dim()))),
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let e = &s.extra;
        let w = &s.water;
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let len = e.weights.len() * s.dim();
        let ProbeOutput {
            sa,
            spans,
            bufs,
            scratch,
            host,
            got,
        } = out;
        let mut tenants = spans.take().expect("laid out once").carve(lease);
        let [h_x, tau, w_x, z] = bufs;
        let shares = sa.run(s, manager, held, lease, |held, p| {
            for (from, to) in [(&e.h_x, &mut *h_x), (&e.tau, &mut *tau), (&e.w, &mut *w_x)] {
                upload(held, host, from, to)?;
            }
            let roots = part(&p.roots, 0, len);
            let end = host.take().expect("the host end is home");
            let end = held.gpu(0).stream().download(end, &roots)?.sync()?;
            let solved = end[..len].to_vec();
            *host = Some(end);
            let mut shares = Vec::with_capacity(e.lambdas.len());
            for (z_o, z_c) in &e.lambdas {
                let pairs = e.weights.len() * (e.weights.len() - 1) / 2;
                let lambda: Vec<f64> = (z_o.iter().chain(z_c))
                    .copied()
                    .chain(std::iter::repeat_n(0.0, pairs))
                    .collect();
                upload(held, host, &lambda, z)?;
                let mut third = ThirdDerivative::with_rotations(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.c, p.h_ao),
                    p.sets,
                    (roots, p.weights),
                    part(z, 0, lambda.len()),
                    &mut tenants,
                    Rotations::Every,
                )?;
                let n = scratch.len();
                shares.push(qd_z_share(
                    held,
                    (&mut third, p.relaxed),
                    (p.spare, p.sets),
                    (m, nc, a),
                    (roots, (z_o, z_c)),
                    (
                        &part(h_x, 0, h_x.len()),
                        &part(tau, 0, tau.len()),
                        &part(w_x, 0, w_x.len()),
                    ),
                    (&e.kappa, &e.c_dot),
                    &mut part_mut(scratch, 0, n),
                    host,
                )?);
            }
            Ok((shares, solved))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(shares);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Check (a) (the module's doc): the joint part plus the frame part is
/// the harness's `z` part within twice its bar, and the joint part alone
/// is not.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the probe's run, then each contraction's rows"
)]
fn qd_z_share_is_the_harnesss_z_part_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    let point = start.elapsed().as_secs_f64();
    let r = &p.responses;
    let extra = Extra {
        c: p.water.c.clone(),
        weights: p.weights.clone(),
        lambdas: (p.qd.iter())
            .map(|qd| (qd.z_o.clone(), qd.z_c.clone()))
            .collect(),
        h_x: r.h_x.clone(),
        tau: r.tau.clone(),
        w: r.w.clone(),
        kappa: p.tangents.kappa.clone(),
        c_dot: p.tangents.c_dot.clone(),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let (shares, solved) =
        (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
    println!(
        "the point {point:.1} s, the shares {:.1} s",
        start.elapsed().as_secs_f64() - point
    );
    let off = (solved.iter().zip(&p.roots)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    assert!(
        off < 1e-6,
        "the probe's roots are off the point's by {off:e}"
    );
    let nr = p.weights.len();
    let dim = p.roots.len() / nr;
    let w = &p.water;
    let oo = inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len();
    let [count, len, pairs, _] = lx::blocks(&p);
    for ((share, qd), contraction) in shares.iter().zip(&p.qd).zip(CONTRACTIONS) {
        assert_eq!(qd.contraction, contraction, "the point's QD states' order");
        let along =
            (0..nr)
                .flat_map(|r| (0..nr).map(move |s| (r, s)))
                .fold(0.0_f64, |l, (r, s)| {
                    let d: f64 = (qd.z_c[r * dim..(r + 1) * dim].iter())
                        .zip(&p.roots[s * dim..(s + 1) * dim])
                        .map(|(z, c)| z * c)
                        .sum();
                    l.max(d.abs())
                });
        let shares_z = b_shares::read(unequal::SET, contraction);
        let [n_param, n3] = shares_z.shape;
        let per = n_param - oo;
        assert_eq!(
            n_param,
            lx::n_param(&p),
            "{contraction:?}: the shares' rows"
        );
        assert_eq!(per, count + len + pairs, "{contraction:?}: the CAS rows");
        assert_eq!(share.joint.len(), per * n3, "{contraction:?}: the rows");
        let z = b_shares::PARTS
            .iter()
            .position(|&n| n == "z")
            .expect("a z part");
        let block = |i: usize| match i {
            i if i < count => 0,
            i if i < count + len => 1,
            i if i < per => 2,
            _ => 3,
        };
        let (mut worst, mut joint_miss, mut checked) = ([0.0_f64; 4], 0.0_f64, 0);
        let mut failures = Vec::new();
        for x in 0..n3 {
            for i in 0..n_param {
                let (want, bar) = (shares_z.value[z][i * n3 + x], shares_z.bar[z][i * n3 + x]);
                let (got, joint) = match i < per {
                    true => {
                        let j = share.joint[x * per + i];
                        (j + share.frame[x * per + i], j)
                    }
                    false => (0.0, 0.0),
                };
                let allowance = 2.0 * bar;
                let ratio = (got - want).abs() / allowance;
                if ratio > 1.0 {
                    failures.push(format!(
                        "row {i} (block {}), coordinate {x}: share {got:e} (joint {joint:e}), \
                         z {want:e}, bar {bar:e}",
                        block(i)
                    ));
                }
                worst[block(i)] = worst[block(i)].max(ratio);
                joint_miss = joint_miss.max((joint - want).abs() / bar);
                checked += 1;
            }
        }
        println!(
            "{contraction:?}: max |z_r·c_s| {along:.1e}; {checked} components, |share − z| at \
             most {:?} of twice the bar (κ_nr, roots, pairs, κ_oo); the joint part \
             alone misses by {joint_miss:.2e} bars",
            worst.map(|r| format!("{r:.2e}"))
        );
        assert!(
            failures.is_empty(),
            "{contraction:?}: {} rows past twice the bar, the first {:#?}",
            failures.len(),
            &failures[..failures.len().min(12)]
        );
        assert!(
            joint_miss > 10.0,
            "{contraction:?}: the joint part alone is within {joint_miss:.2e} bars of z"
        );
    }
}
