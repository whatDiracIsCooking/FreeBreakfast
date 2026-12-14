//! `fb_mcscf::nevpt2::hessian_tangents::qd_tangents` at one root (tier 4,
//! `docs/nevpt2_hessian.md`, "The parameter response and the tangent"), on
//! `common::water`'s point: `casscf_fock.json`'s water, cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4), its converged one-root CASSCF's orbitals with
//! the core and the virtuals canonicalized over f at the root's γ,
//! all-electron. A run of two coordinates of random inputs laid out as
//! `derivative::Tenants::integrals` and the CP solve lay them out: h^x and
//! τ^x symmetric, W^x symmetric in its orbital pair, the packed z_o and a
//! singlet z_c orthogonal to c.
//!
//! - **At one root of weight 1 it is the single-state tangent**
//!   (`at_one_root_the_qd_tangent_is_the_single_state_one`): ḣ, Ḃ and κ
//!   against [`tangents`]' over the same inputs in the same run, each at
//!   1e-12 of its largest element (the same gemms in the same order; f^SA
//!   is f at γ_SA = γ, built by the QD builders' path), ċ z_c exactly (no
//!   pair to rotate), no θ, the same max |κ_oo| at 1e-12 and no pair
//!   recorded by either. Both run in one process on the same point, so the
//!   comparison holds on any card and needs no committed reference.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::hessian_tangents::{
    qd_tangents, qd_tangents_scratch, tangents, tangents_scratch,
};

use crate::common;

use common::water::{self, Cas, EriS, Run, Shared};
use common::{fd, singlet};

/// The inputs' seed.
const SEED: u64 = 33_560;
/// The coordinates of the run.
const K: usize = 2;
/// Each stack against the single-state one's, of its largest element.
const SAME: f64 = 1e-12;

/// One call's stacks, read back.
#[derive(Default)]
struct Stacks {
    h_dot: Vec<f64>,
    b_dot: Vec<f64>,
    kappa: Vec<f64>,
    c_dot: Vec<f64>,
    max_kappa_oo: f64,
    recorded: usize,
}

#[derive(Default)]
struct Got {
    z_c: Vec<f64>,
    single: Stacks,
    qd: Stacks,
    theta: Vec<f64>,
    max_theta: f64,
}

struct Bufs {
    h_x: DeviceBuf<f64>,
    tau: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// A symmetric `m × m` from `seed`, scaled by `scale`.
fn symmetric(seed: u64, m: usize, scale: f64) -> Vec<f64> {
    let v = fd::direction(seed, m * m);
    let mut out = vec![0.0; m * m];
    for q in 0..m {
        for p in 0..m {
            out[p + m * q] = scale * (v[p + m * q] + v[q + m * p]);
        }
    }
    out
}

/// The run's random inputs: h^x, τ^x, W^x, z_o and z_c, `K` coordinates
/// each.
fn inputs(s: &Shared<()>, c: &[f64]) -> [Vec<f64>; 5] {
    let f = s.functional();
    let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
    let mut out: [Vec<f64>; 5] = Default::default();
    for j in 0..K {
        let seed = SEED + 10 * j as u64;
        out[0].extend(symmetric(seed, m, 1.0));
        out[1].extend(symmetric(seed + 1, m, 0.1));
        let v = fd::direction(seed + 2, q * m * m);
        for pp in 0..m {
            for qq in 0..m {
                for l in 0..q {
                    let (a, b) = (l + q * (pp + m * qq), l + q * (qq + m * pp));
                    out[2].push(5.0 * (v[a] + v[b]));
                }
            }
        }
        out[3].extend(fd::direction(seed + 3, count).iter().map(|x| 0.3 * x));
        let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed + 4, dim));
        let along: f64 = d.iter().zip(c).map(|(d, c)| d * c).sum();
        for (d, c) in d.iter_mut().zip(c) {
            *d = 0.1 * (*d - along * c);
        }
        out[4].extend(d);
    }
    out
}

/// The head `len` of `device` down through `end`.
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
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let single = tangents_scratch(&f, dim, K)?;
        let qd = qd_tangents_scratch(&f, dim, 1, K)?;
        let scratch = device.span(single.0.max(qd.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let host = single.1.max(qd.1).max(K * q * m * m);
        Ok(ProbeOutput {
            cas,
            scratch: Some(scratch),
            bufs: Bufs {
                h_x: dev(K * m * m),
                tau: dev(K * m * m),
                w: dev(K * q * m * m),
                z_o: dev(K * count),
                z_c: dev(K * dim),
                h_dot: dev(K * m * m),
                b_dot: dev(K * q * m * m),
                c_dot: dev(K * dim),
                kappa: dev(K * m * m),
                host: Some(budget.pinned(0, host)),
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
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = download(held, &p.vector, dim, &mut bufs.host)?;
            let i = inputs(s, &c);
            for (host, device) in i.iter().zip([
                &mut bufs.h_x,
                &mut bufs.tau,
                &mut bufs.w,
                &mut bufs.z_o,
                &mut bufs.z_c,
            ]) {
                upload(held, host, device, &mut bufs.host)?;
            }
            got.z_c.clone_from(&i[4]);
            let integrals = (
                part(&bufs.h_x, 0, K * m2),
                part(&bufs.tau, 0, K * m2),
                part(&bufs.w, 0, K * qm2),
            );
            let z_o = part(&bufs.z_o, 0, i[3].len());
            let z_c = part(&bufs.z_c, 0, K * dim);

            let single = tangents(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                p.sets,
                &p.vector,
                integrals,
                (z_o, z_c),
                (0, false),
                (
                    &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                    &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                    &mut part_mut(&mut bufs.kappa, 0, K * m2),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            got.single = Stacks {
                h_dot: download(held, &bufs.h_dot, K * m2, &mut bufs.host)?,
                b_dot: download(held, &bufs.b_dot, K * qm2, &mut bufs.host)?,
                kappa: download(held, &bufs.kappa, K * m2, &mut bufs.host)?,
                c_dot: Vec::new(),
                max_kappa_oo: single.max_kappa_oo,
                recorded: single.degenerate.len(),
            };

            let qd = qd_tangents(
                held.gpu(0),
                &f,
                (&[1.0], &[p.energy]),
                (p.h_mo, p.b_mo),
                p.sets,
                &p.vector,
                integrals,
                (z_o, z_c, &[]),
                (0, false),
                (
                    &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                    &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                    &mut part_mut(&mut bufs.c_dot, 0, K * dim),
                    &mut part_mut(&mut bufs.kappa, 0, K * m2),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            got.qd = Stacks {
                h_dot: download(held, &bufs.h_dot, K * m2, &mut bufs.host)?,
                b_dot: download(held, &bufs.b_dot, K * qm2, &mut bufs.host)?,
                kappa: download(held, &bufs.kappa, K * m2, &mut bufs.host)?,
                c_dot: download(held, &bufs.c_dot, K * dim, &mut bufs.host)?,
                max_kappa_oo: qd.inactive.max_kappa_oo,
                recorded: qd.inactive.degenerate.len(),
            };
            got.theta = qd.theta;
            got.max_theta = qd.max_theta;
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The largest |a − b| over the largest |b|.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the same stack");
    let scale = b.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
        / scale
}

/// The module's doc.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_qd_tangent_is_the_single_state_one() {
    let plan = water::run(Probe, ());
    let got = &plan.output(Probe).got;
    let (one, qd) = (&got.single, &got.qd);
    for (name, a, b) in [
        ("ḣ", &qd.h_dot, &one.h_dot),
        ("Ḃ", &qd.b_dot, &one.b_dot),
        ("κ", &qd.kappa, &one.kappa),
    ] {
        let off = relative(a, b);
        println!("{name}: {off:.1e} of its largest element");
        assert!(
            off <= SAME,
            "{name} is {off:.1e} off the single-state one's"
        );
    }
    assert_eq!(qd.c_dot, got.z_c, "ċ is z_c at one root");
    assert!(
        got.theta.is_empty() && got.max_theta == 0.0,
        "no pair to rotate"
    );
    assert!(
        (qd.max_kappa_oo - one.max_kappa_oo).abs() <= SAME * one.max_kappa_oo,
        "max |κ_oo| {:e} against {:e}",
        qd.max_kappa_oo,
        one.max_kappa_oo
    );
    assert_eq!((qd.recorded, one.recorded), (0, 0), "SC records no pair");
}
