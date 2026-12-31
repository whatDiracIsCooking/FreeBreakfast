//! `nevpt2_cubic_cas_parts_device`'s probe, which the assembly sums:
//! `fb_mrpt::nevpt2::cubic::cas_parts::groups` at the harness's one-root
//! point, in one plan there.

use std::sync::Mutex;

use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::pass::{download_part, upload};
use common::water::{self, Cas, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{self, K2Average, K2Inputs, K2Spans, K10Spans, k2_z_magnitude};
use fb_mcscf::hessian_response::Columns;
use fb_mrpt::nevpt2::cubic::cas_parts;

use super::condition;
use crate::common;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];

/// What the probe takes: C₀, the CP columns in the operator's layout and
/// the Lagrangian's multiplier, the packed pairs then the root's part, and
/// whether it takes [`Got::magnitudes`].
struct Extra {
    c: Vec<f64>,
    lambda: Vec<f64>,
    z: Vec<f64>,
    magnitudes: bool,
}

/// What the probe saw: the root, `cas` and `z_terms`.
#[derive(Default)]
pub(crate) struct Got {
    pub root: Vec<f64>,
    pub parts: [Vec<f64>; 2],
    /// What `z_terms`' rounding is bounded by, if asked for: k = 2's
    /// stencil's magnitudes (`k2_z_magnitude`) and the aux metric's
    /// condition number κ(M).
    pub magnitudes: Option<(Vec<f64>, f64)>,
}

/// gpu0's buffers: the metric and M¹, the active space's four, and the
/// host staging.
struct Bufs {
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    host: Option<PinnedBuf<f64>>,
}

/// The active space's four in `bufs`, over `m` orbitals, `a` active.
fn active_into(bufs: &mut [DeviceBuf<f64>; 4], m: usize, a: usize) -> ActiveSpaceInto<'_> {
    let [h_eff, eri, ppaa, papa] = bufs;
    ActiveSpaceInto {
        h_eff: part_mut(h_eff, 0, a * a),
        eri: part_mut(eri, 0, a.pow(4)),
        ppaa: part_mut(ppaa, 0, m * m * a * a),
        papa: part_mut(papa, 0, m * m * a * a),
    }
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<(K2Spans, K10Spans)>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "cas_parts";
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
        let w = &s.water;
        let calls = [
            reference_point::least(s),
            Cas::demands(s),
            df_cubic::response_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), 1),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (m, a, q) = (w.n_mo, w.n_act, s.dims.n_aux);
        let n_atom = w.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let spans = cas_parts::spans(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (m, w.n_core, a),
            &(s.alpha.clone(), s.beta.clone()),
            &WEIGHTS,
            n_atom,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let host = [3 * q * q, a.pow(4), s.dim()]
            .into_iter()
            .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Some(spans),
            bufs: Bufs {
                metric: dev(q * q),
                m1: dev(3 * q * q),
                active: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
                host: Some(budget.pinned(0, host)),
            },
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
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let dim = s.dim();
        let n3 = (3 * w.molecule.natoms() as usize).pow(3);
        let ProbeOutput {
            sa,
            spans,
            bufs,
            got,
        } = out;
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&w.molecule);
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let root = download_part(held, &mut bufs.host, &p.roots, dim)?;
            let gamma = download_part(held, &mut bufs.host, &p.rdms.0, a * a)?;
            let gamma2 = download_part(held, &mut bufs.host, &p.rdms.1, a.pow(4))?;
            upload(held, &mut bufs.host, &s.metric, &mut bufs.metric)?;
            upload(held, &mut bufs.host, &m1, &mut bufs.m1)?;
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));
            let mut into = active_into(&mut bufs.active, m, a);
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (p.h_ao, p.c, m),
                (nc, a),
                w.e_nuc,
                (&mut *p.work, &mut *p.slab),
                &mut into,
            )?;
            let point = DerivativePoint {
                c: p.c,
                h: p.h_ao,
                fock: p.fock,
                integrals: p.ppaa_papa,
                rdms: p.rdms,
                roots: part(&p.roots, 0, dim),
                weights: &WEIGHTS,
            };
            let input = K2Inputs {
                basis: (&s.basis, &s.aux),
                charges: &charges,
                point: &point,
                active: (e_core, &into),
                rdms: (&gamma, &gamma2),
                fit,
                first: (&s_x, &h_x),
                lambda: &e.lambda,
            };
            let (k2, k10) = spans.take().expect("laid out once");
            let (mut k2, mut k10) = (k2.carve(lease), k10.carve(lease));
            let zero = vec![0.0; e.lambda.len()];
            let mut parts = [vec![0.0; n3], vec![0.0; n3]];
            let [cas, z_terms] = &mut parts;
            cas_parts::groups(
                manager,
                &s.dims,
                held,
                (&mut k2, &mut k10, &mut *p.spare, p.sets),
                &input,
                (&e.z, &zero),
                [cas, z_terms],
            )?;
            let magnitudes = match e.magnitudes {
                true => {
                    let average = K2Average {
                        point: &point,
                        rdms: (&gamma, &gamma2),
                        z: &e.z,
                        zx: &zero,
                    };
                    let mut stencil = vec![0.0; n3];
                    k2_z_magnitude(
                        manager,
                        &s.dims,
                        held,
                        (&mut k2, &mut *p.spare, p.sets),
                        &input,
                        &average,
                        0..3 * w.molecule.natoms() as usize,
                        &mut stencil,
                    )?;
                    Some((stencil, condition(&s.metric, q)))
                }
                false => None,
            };
            Ok(Got {
                root,
                parts,
                magnitudes,
            })
        })?;
        *got.get_mut().expect("unpoisoned") = Some(seen);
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

/// The probe's plan at the point `p`.
pub(crate) fn probe_at(p: &Point) -> Got {
    probe_with(p, false)
}

/// [`probe_at`], with [`Got::magnitudes`] when `magnitudes`.
pub(crate) fn probe_with(p: &Point, magnitudes: bool) -> Got {
    let r = &p.responses;
    let (x, count, dim) = (p.coordinates(), p.multipliers.z_o.len(), p.root.len());
    let size = count + dim;
    let columns = Columns::new((&r.z_o, &r.z_c, &[]), (count, dim), x);
    let mut lambda = vec![0.0; x * size];
    for (i, column) in lambda.chunks_mut(size).enumerate() {
        columns.pack(i, column);
    }
    let z = [&p.multipliers.z_o[..], &p.multipliers.z_c[..]].concat();
    let extra = Extra {
        c: p.water.c.clone(),
        lambda,
        z,
        magnitudes,
    };
    let water = p.water_at(&vec![0.0; x], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}
