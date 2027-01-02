//! The NEVPT2 cubic harness's b^A shares (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx), SC and PC, at `point`'s point: b^A = D_A L_x
//! (`b`) apart by L's parts, each L_x part (`b::Evaluated::parts`, the
//! fixture's own frame, G′_Z + [K(Z), G]) differenced along (A, x^A) on
//! b^A's ladder.
//!
//! - **b_n**, N's (E_corr + Φ at the held z^c): what `n_share` is held to.
//! - **b_cas**, E_cas's: at one root the CP-CASSCF's own residual on the
//!   (κ_nr, c) rows, G^A + 𝒜 x^A, and zero on the κ_oo rows, so a piece
//!   states it zero.
//! - **b_z**, Z·g's (Z and z at the point's multipliers): what `z_share`
//!   is held to.
//!
//! Under SC the arrays keep the in-irrep rows alone (`b::cross_irrep`),
//! the rest zero; PC's keep every row.
//!
//! [`z_share_at`] is `z_share` at the point, its operators built there by
//! a one-root `water::Sa` started at the point's C₀ and gauged as it is.

use std::sync::Mutex;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;
use fb_io::npy;
use fb_mcscf::third_derivative::{Spans, ThirdDerivative};
use fb_mrpt::nevpt2::cubic_response::z_share::{ZShare, z_share, z_share_scratch};

use super::super::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use super::super::pass::upload;
use super::super::reference_point::GAUGE;
use super::point::Point;
use super::{command, path};

/// The set.
pub(crate) const SET: &str = "b_shares";
/// The parts, in `b::Evaluated::parts`' order and the arrays' first axis.
pub(crate) const PARTS: [&str; 3] = ["n", "cas", "z"];

/// A scheme's committed shares: each part's R(h) and its error bar,
/// `shape` (`n_param × 3 n_atom`) in C order (rows as `b::n_param` lays
/// them, column `3 A + k`), in [`PARTS`]' order.
pub(crate) struct Shares {
    pub shape: [usize; 2],
    pub value: [Vec<f64>; 3],
    pub bar: [Vec<f64>; 3],
}

/// The arrays' file stem of the set `<prefix>b_shares` under
/// `contraction`: `<prefix>b_shares_<sc|pc>`.
pub(crate) fn stem(prefix: &str, contraction: Contraction) -> String {
    let key = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    format!("{prefix}{SET}_{key}")
}

/// `contraction`'s committed shares in the set `<prefix>b_shares`.
///
/// # Panics
/// If an array is missing, unreadable, not `3 × rows × columns` or the
/// two arrays' shapes differ, naming the command that writes them.
pub(crate) fn read(prefix: &str, contraction: Contraction) -> Shares {
    let one = |file: String| {
        let at = path(&file);
        let again = |e: &dyn std::fmt::Display| -> ! {
            panic!(
                "{}: {e}; write it with `{}`",
                at.display(),
                command(&format!("{prefix}{SET}"))
            )
        };
        let shape = npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
        if shape.len() != 3 || shape[0] != PARTS.len() {
            again(&format!("its shape is {shape:?}, not [3, rows, columns]"));
        }
        let mut v = vec![0.0; shape.iter().product()];
        npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
        let len = shape[1] * shape[2];
        let part = |k: usize| v[k * len..(k + 1) * len].to_vec();
        ([shape[1], shape[2]], [part(0), part(1), part(2)])
    };
    let stem = stem(prefix, contraction);
    let (shape, value) = one(format!("{stem}.npy"));
    let (bar_shape, bar) = one(format!("{stem}_error_bar.npy"));
    assert_eq!(shape, bar_shape, "{stem}: the array's and its bar's shapes");
    Shares { shape, value, bar }
}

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
        crate::common::lock_eri_and_every_gpu(budget);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `cubic_response::z_share` over every coordinate at `p`, its operators
/// built at the point by a one-root `water::Sa` started there, and that
/// run's E_cas.
///
/// # Panics
/// If the plan fails.
pub(crate) fn z_share_at(p: &Point) -> (ZShare, f64) {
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
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}
