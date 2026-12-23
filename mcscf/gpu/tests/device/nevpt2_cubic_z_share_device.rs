//! `fb_mcscf::nevpt2::cubic_response::z_share` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "The bars"): b^A's Z
//! share at one root, SC and PC, its joint and frame parts apart.
//!
//! - **Check (a)**: at the harness's point, the joint part plus the frame
//!   part over every coordinate, its operators built at the point by a
//!   one-root `water::Sa` started there, against the harness's b_z, the
//!   Richardson difference of Z·g's part of L_x along (A, x^A)
//!   (`b_shares`), within twice b_z's error bar, every coordinate and
//!   every (κ_nr, c) row; b_z's κ_oo rows within twice their bar of zero,
//!   the share's. Under SC the in-irrep rows alone (`b::cross_irrep`).
//! - **The frame part is seen**: the joint part alone misses b_z by more
//!   than ten times the bar on some row.
//!
//! Slow: no fast representative; `nevpt2_cubic_n_share_device`'s fast
//! case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::nevpt2::cubic_response::z_share::{ZShare, z_share, z_share_scratch};
use fb_mcscf::third_derivative::{Spans, ThirdDerivative};

use crate::common;

use common::nevpt2_cubic::b::{self, inactive_pairs};
use common::nevpt2_cubic::b_shares;
use common::nevpt2_cubic::point::{self, Point};
use common::pass::upload;
use common::reference_point::GAUGE;
use common::water::{self, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared};

/// What the probe takes from the point, on the host: C₀, λ = (Z, z), the
/// coordinates' integral derivatives and x^A's κ and c^A.
struct Extra {
    c: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
    h_x: Vec<f64>,
    tau: Vec<f64>,
    w: Vec<f64>,
    kappa: Vec<f64>,
    c_dot: Vec<f64>,
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<Spans>,
    /// h^x, τ^x, W^x and λ on gpu0, and z_share's scratch.
    bufs: [DeviceBuf<f64>; 4],
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    got: Mutex<Option<(ZShare, f64)>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "z_share";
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
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let spans = Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            (m, nc, a),
            1,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (scratch, host) = z_share_scratch(&sizing, (m, nc, a), n3)?;
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Some(spans),
            bufs: [n3 * m * m, n3 * m * m, n3 * q * m * m, s.count() + s.dim()].map(dev),
            scratch: dev(scratch),
            host: Some(budget.pinned(0, host.max(n3 * q * m * m))),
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
        let (m, nc, a, dim) = (w.n_mo, w.n_core, w.n_act, s.dim());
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
        let lambda: Vec<f64> = e.z_o.iter().chain(&e.z_c).copied().collect();
        let share = sa.run(s, manager, held, lease, |held, p| {
            for (from, to) in [
                (&e.h_x, &mut *h_x),
                (&e.tau, &mut *tau),
                (&e.w, &mut *w_x),
                (&lambda, &mut *z),
            ] {
                upload(held, host, from, to)?;
            }
            let root = part(&p.roots, 0, dim);
            let mut third = ThirdDerivative::new(
                manager,
                (&s.dims, &s.basis),
                held,
                (p.c, p.h_ao),
                p.sets,
                (root, p.weights),
                part(z, 0, lambda.len()),
                &mut tenants,
            )?;
            let len = scratch.len();
            let share = z_share(
                held,
                (&mut third, p.relaxed),
                (p.spare, p.sets),
                (m, nc, a),
                (root, (&e.z_o, &e.z_c)),
                (
                    &part(h_x, 0, h_x.len()),
                    &part(tau, 0, tau.len()),
                    &part(w_x, 0, w_x.len()),
                ),
                (&e.kappa, &e.c_dot),
                &mut part_mut(scratch, 0, len),
                host,
            )?;
            Ok((share, p.energies[0]))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(share);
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `z_share` over every coordinate at `p`, and the probe's E_cas.
fn share_at(p: &Point) -> (ZShare, f64) {
    let r = &p.responses;
    let extra = Extra {
        c: p.water.c.clone(),
        z_o: p.multipliers.z_o.clone(),
        z_c: p.multipliers.z_c.clone(),
        h_x: r.h_x.clone(),
        tau: r.tau.clone(),
        w: r.w.clone(),
        kappa: p.tangents.kappa.clone(),
        c_dot: p.tangents.c_dot.clone(),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// Check (a) (the module's doc): the joint part plus the frame part is
/// the harness's b_z within twice its bar, and the joint part alone is
/// not.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn z_share_is_the_harnesss_b_z_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (share, e_cas) = share_at(&p);
        println!(
            "{contraction:?}: the point and the share, {:.1} s; E_cas {e_cas} against the \
             point's {}",
            start.elapsed().as_secs_f64(),
            p.e_cas
        );
        let shares = b_shares::read(contraction);
        let [n_param, n3] = shares.shape;
        let w = &p.water;
        let oo = inactive_pairs(w.n_mo, (w.n_core, w.n_act));
        let per = n_param - oo.len();
        assert_eq!(n_param, b::n_param(&p), "{contraction:?}: the shares' rows");
        assert_eq!(share.joint.len(), per * n3, "{contraction:?}: the rows");
        let kept: Vec<bool> = match contraction {
            Contraction::Sc => b::cross_irrep(&p).iter().map(|c| !c).collect(),
            Contraction::Pc => vec![true; n_param],
        };
        let (mut worst, mut worst_oo, mut joint_miss, mut checked) = (0.0_f64, 0.0_f64, 0.0_f64, 0);
        for x in 0..n3 {
            for i in (0..n_param).filter(|&i| kept[i]) {
                let (want, bar) = (shares.value[2][i * n3 + x], shares.bar[2][i * n3 + x]);
                let allowance = 2.0 * bar;
                let (got, joint) = match i < per {
                    true => {
                        let j = share.joint[x * per + i];
                        (j + share.frame[x * per + i], j)
                    }
                    false => (0.0, 0.0),
                };
                let ratio = (got - want).abs() / allowance;
                assert!(
                    ratio <= 1.0,
                    "{contraction:?}: row {i}, coordinate {x}: z_share {got:e} (joint {joint:e}), \
                     b_z {want:e}, bar {bar:e}"
                );
                match i < per {
                    true => worst = worst.max(ratio),
                    false => worst_oo = worst_oo.max(ratio),
                }
                joint_miss = joint_miss.max((joint - want).abs() / bar);
                checked += 1;
            }
        }
        println!(
            "{contraction:?}: {checked} components, |z_share − b_z| at most {worst:.2e} of twice \
             the bar, {worst_oo:.2e} on the κ_oo rows; the joint part alone misses by \
             {joint_miss:.2e} bars"
        );
        assert!(
            joint_miss > 10.0,
            "{contraction:?}: the joint part alone is within {joint_miss:.2e} bars of b_z"
        );
    }
}
