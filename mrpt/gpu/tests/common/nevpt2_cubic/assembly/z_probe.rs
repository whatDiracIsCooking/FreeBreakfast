//! `nevpt2_cubic_multiplier_z_device`'s probe, which the assembly sums:
//! `fb_mrpt::nevpt2::cubic::multiplier_z` over `sa_terms::Tenants::z_terms`
//! at the harness's one-root point, in one plan there.

use std::ops::Range;
use std::sync::Mutex;

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point as DerivativePoint};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::cubic::multiplier_z;

use crate::common;

use common::fd;
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::pass::{download, download_part, upload};
use common::water::{self, Cas, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared};

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// Check (b)'s run of coordinates and its multipliers' seeds.
pub(crate) const RUN: Range<usize> = 2..4;
const SEEDS: [u64; 2] = [52_360, 52_361];

/// What the probe takes: C₀, the CP columns, the committed λ^C (each in
/// the operator's layout) and check (b)'s seeded multipliers.
struct Extra {
    c: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
    lambdas: Vec<Vec<f64>>,
    seeded: Vec<Vec<f64>>,
}

/// What the probe saw: the root; check (a)'s tensor and each λ^C's Ĝ
/// (`n_mo²` column-major); check (b)'s tensor and its multipliers' Z terms
/// one at a time (L_AB, I^x Z in both orders, x^xᵀ T x^y).
#[derive(Default)]
pub(crate) struct Got {
    pub root: Vec<f64>,
    pub a: Vec<f64>,
    pub hats: Vec<Vec<f64>>,
    pub b: Vec<f64>,
    pub one: Vec<[Vec<f64>; 3]>,
}

struct Spans {
    explicit: Option<hessian_explicit::Spans>,
    walk: Option<derivative::Spans>,
    op: Option<third_derivative::Spans>,
    connection: Option<exy::Spans>,
    terms: Option<sa_terms::Spans>,
}

/// gpu0's buffers: the metric and M¹, a multiplier in the operator's
/// layout, the columns and their Y, the active space's four, a coupled
/// product's column and rows, γ and the RDM's scratch.
struct Bufs {
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    v: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    coupled: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    spans: Spans,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "multiplier_z";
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
            sa_terms::least(&s.dims, &s.aux, w.n_mo),
            hessian_explicit::least(&s.dims, &s.aux, (w.n_core, w.n_act), 1),
            exy::least(&s.dims, w.n_mo),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let n_atom = w.molecule.natoms() as usize;
        let x = 3 * n_atom;
        let orbitals = (m, nc, a);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The explicit pass's tenants at the region's start, laid first.
        let explicit = hessian_explicit::Spans::new(&s.dims, n_atom, orbitals, 1).with_rotation();
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            orbitals,
            (1, 1),
        )
        .with_rotation((&mut device, &mut pinned));
        let op = third_derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            orbitals,
            1,
        )?;
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, n_atom, orbitals, 1)
            .with_rotation(&mut device);
        let terms = sa_terms::Spans::with_rotations(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, &WEIGHTS),
            (1, 1),
            Rotations::Unequal,
        )?
        .with_terms((&mut device, &mut pinned), n_atom);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let (m2, size) = (m * m, count + dim);
        let host = [3 * q * q, x * size, a * a, dim]
            .into_iter()
            .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Spans {
                explicit: Some(explicit),
                walk: Some(walk),
                op: Some(op),
                connection: Some(connection),
                terms: Some(terms),
            },
            bufs: Bufs {
                metric: dev(q * q),
                m1: dev(3 * q * q),
                z: dev(size),
                v: dev(x * size),
                y: dev(x * size),
                active: [a * a, a.pow(4), m2 * a * a, m2 * a * a].map(dev),
                coupled: [count, dim, count, dim].map(dev),
                gamma: dev(a * a),
                scratch: dev(rdm::scratch_len(a, dim)),
                host: Some(budget.pinned(0, host)),
            },
            got: Mutex::new(None),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the two checks' runs and the Ĝ, in order"
    )]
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
        let (dim, count) = (s.dim(), s.count());
        let x = 3 * w.molecule.natoms() as usize;
        let (m2, size) = (m * m, count + dim);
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
        let pairs = Pairs::new(m, nc, a)?;
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let mut seen = Got {
                root: download_part(held, &mut bufs.host, &p.roots, dim)?,
                ..Got::default()
            };
            upload(held, &mut bufs.host, &s.metric, &mut bufs.metric)?;
            upload(held, &mut bufs.host, &m1, &mut bufs.m1)?;
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));

            // Ĝ_λ at each λ^C (`nevpt2_cubic_multiplier_gcas_device`'s).
            for column in &e.lambdas {
                let host = &mut bufs.host;
                let [x_o, x_c, y_o, y_c] = &mut bufs.coupled;
                upload(held, host, &column[..count], x_o)?;
                upload(held, host, &column[count..], x_c)?;
                p.relaxed.apply_coupled(
                    held,
                    1,
                    (&part(x_o, 0, count), &part(x_c, 0, dim), &[]),
                    (
                        &mut part_mut(y_o, 0, count),
                        &mut part_mut(y_c, 0, dim),
                        &mut [],
                    ),
                )?;
                rdm::trans_rdm1(
                    held.gpu(0),
                    p.sets,
                    CiLayout::Full,
                    &part(y_c, 0, dim),
                    &part(&p.roots, 0, dim),
                    &mut part_mut(&mut bufs.gamma, 0, a * a),
                    &mut bufs.scratch,
                )?;
                let rows = download(held, host, y_o, count)?;
                let gamma = download(held, host, &bufs.gamma, a * a)?;
                let mut hat = vec![0.0; m2];
                for qq in 0..m {
                    for pp in qq + 1..m {
                        if let Some(at) = pairs.position(pp, qq) {
                            hat[pp + m * qq] = rows[at];
                            hat[qq + m * pp] = -rows[at];
                        }
                    }
                }
                for t in 0..a {
                    for u in 0..a {
                        hat[nc + t + m * (nc + u)] = 2.0 * (gamma[t * a + u] - gamma[u * a + t]);
                    }
                }
                seen.hats.push(hat);
            }

            let columns = Columns::new((&e.z_o, &e.z_c, &[]), (count, dim), x);
            let mut walk = spans.walk.take().expect("laid out once").carve(lease);
            let mut op_tenants = spans.op.take().expect("laid out once").carve(lease);
            let mut terms = spans.terms.take().expect("laid out once").carve(lease);
            let mut connection = spans.connection.take().expect("laid out once").carve(lease);
            let mut explicit = spans.explicit.take().expect("laid out once").carve(lease);
            let mut into = {
                let [h_eff, eri, ppaa, papa] = &mut bufs.active;
                ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a * a),
                    eri: part_mut(eri, 0, a.pow(4)),
                    ppaa: part_mut(ppaa, 0, m2 * a * a),
                    papa: part_mut(papa, 0, m2 * a * a),
                }
            };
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
            let bases = (&s.dims, (&s.basis, &s.aux));

            // The two runs through `multiplier_z`.
            let mut block = vec![0.0; x * x];
            for (run, tensor) in [(0..x, &mut seen.a), (RUN, &mut seen.b)] {
                *tensor = vec![0.0; x * x * x];
                let start = run.start;
                let lambdas = match start {
                    0 => &e.lambdas,
                    _ => &e.seeded,
                };
                multiplier_z(
                    run,
                    &mut block,
                    |c, block| {
                        let lambda = &lambdas[c - start];
                        upload(held, &mut bufs.host, lambda, &mut bufs.z)?;
                        let mut op = ThirdDerivative::with_rotations(
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            (p.c, p.h_ao),
                            p.sets,
                            (part(&p.roots, 0, dim), &WEIGHTS),
                            part(&bufs.z, 0, size),
                            &mut op_tenants,
                            Rotations::Unequal,
                        )?;
                        terms.z_terms(
                            manager,
                            bases,
                            held,
                            (&mut walk, &mut *p.spare, p.sets),
                            (&mut connection, &mut explicit),
                            &mut op,
                            (&s_x, &h_x, &charges),
                            fit,
                            &point,
                            (e_core, &into),
                            (&columns, lambda),
                            block,
                        )
                    },
                    tensor,
                )?;
            }

            // Check (b)'s multipliers' Z terms one at a time.
            for lambda in &e.seeded {
                let host = &mut bufs.host;
                upload(held, host, lambda, &mut bufs.z)?;
                let mut op = ThirdDerivative::with_rotations(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.c, p.h_ao),
                    p.sets,
                    (part(&p.roots, 0, dim), &WEIGHTS),
                    part(&bufs.z, 0, size),
                    &mut op_tenants,
                    Rotations::Unequal,
                )?;
                let mut lxl = vec![0.0; x * size];
                terms.lxl(
                    manager,
                    bases,
                    held,
                    (&mut walk, &mut op),
                    (&s_x, &h_x),
                    fit.1,
                    p.c,
                    None,
                    &mut lxl,
                )?;
                let mut packed = vec![0.0; x * size];
                for i in 0..x {
                    columns.pack(i, &mut packed[i * size..(i + 1) * size]);
                }
                upload(held, host, &packed, &mut bufs.v)?;
                op.apply(
                    held,
                    x,
                    &part(&bufs.v, 0, x * size),
                    &mut part_mut(&mut bufs.y, 0, x * size),
                )?;
                let y = download(held, host, &bufs.y, x * size)?;
                let (mut z_lx, mut z_third) = (vec![0.0; x * x], vec![0.0; x * x]);
                for i in 0..x {
                    for j in 0..x {
                        let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
                        z_lx[i * x + j] = columns.dot(j, lxl_i) + columns.dot(i, lxl_j);
                        z_third[i * x + j] = columns.dot(i, &y[j * size..][..size]);
                    }
                }
                let mut l_ab = vec![0.0; x * x];
                terms.lxy(
                    manager,
                    bases,
                    held,
                    (&mut walk, &mut *p.spare, p.sets),
                    (&mut connection, &mut explicit),
                    (&s_x, &h_x, &charges),
                    fit,
                    &point,
                    (e_core, &into),
                    lambda,
                    &mut l_ab,
                )?;
                seen.one.push([l_ab, z_lx, z_third]);
            }
            Ok(seen)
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

/// The probe's plan at the point `p`, at the committed (Z, z)^C `zx`
/// (`[2][3 n_atom][count + dim]`, value then bar).
pub(crate) fn probe_at(p: &Point, zx: &[f64]) -> Got {
    let r = &p.responses;
    let (x, size) = (
        p.coordinates(),
        p.multipliers.z_o.len() + p.multipliers.z_c.len(),
    );
    let extra = Extra {
        c: p.water.c.clone(),
        z_o: r.z_o.clone(),
        z_c: r.z_c.clone(),
        lambdas: zx[..x * size].chunks(size).map(<[f64]>::to_vec).collect(),
        seeded: SEEDS.map(|seed| fd::direction(seed, size)).to_vec(),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}
