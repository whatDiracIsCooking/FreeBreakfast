//! `casscf_cubic_response`'s `compute`: the root's point at the CASSCF's
//! C, the host inputs and λ^x off the bus, its scratch laid out past the
//! body's ([`spans`](spans::spans)), then [`response`]; at a state average's root z^x
//! first ([`zx`]), the average's point beside the root's, then
//! [`response_averaged`], with the solve's ℍ^x and φ^x at an equal-weight
//! block holding the root, whose ℍ^xy_Is gives the block's χ. The point and the groups past the host
//! inputs are [`groups`], which `casscf_cubic_roots` calls at each root.

use std::marker::PhantomData;

use fb_basis::BasisSet;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point;
use fb_mcscf::df_cubic::{K2Average, K2Inputs, ResponseSpans, response, response_averaged};
use fb_mcscf::orbital_pairs::Pairs;

use super::{Average, CasscfCubicResponseOutput, CasscfCubicResponseStep, zx};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::gradient::response::{Focks, Integrals};
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::every_first;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::casscf::{CasscfOutput, CasscfStep};
use crate::steps::core_hamiltonian::{CoreHamiltonianOutput, CoreHamiltonianStep};
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::{MetricOutput, MetricStep};
use crate::steps::selection::Space;
use crate::steps::{GPU0, aux_basis};

mod point;
mod spans;
use point::{Reads, Stages, densities, focks};
pub(crate) use spans::{InputSpans, PointSpans, Spans, atoms, pack, past, spans};

/// The step's `compute` (its doc).
pub(super) fn compute(
    out: &mut CasscfCubicResponseOutput,
    view: &View<'_, MainBus, CasscfCubicResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<CasscfCubicResponseStep>(shared)?;
    let dims = &shared.dims;
    let (space, sets) = space_of(shared)?;
    let casscf = view.read(CasscfStep);
    let average = super::average(shared, Some(casscf.weights()))?;
    let (n, n_atom) = (dims.n_ao, dims.n_atom);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let r = average.as_ref().map_or(1, |s| s.weights.len());
    let dim = sets.0.count() * sets.1.count();
    let n3 = 3 * n_atom;
    let Spans {
        body,
        point,
        inputs,
        ..
    } = spans(shared, (&space, &sets), out.atoms, average.as_ref())?;
    // M¹, and every coordinate's S^x and h^x, on the host.
    let store = view.read(HessianShellStep);
    let mut host_m1 = scratch.pinned(GPU0, inputs.host_m1);
    let [mut s_x, mut h_x, mut v_x] = inputs.first.map(|s| scratch.pinned(GPU0, s));
    every_first(
        shared,
        aux,
        &store,
        (&mut host_m1, &mut s_x, &mut h_x, &mut v_x),
    );
    // z^x, before any tenant past the solve's is carved: its scratch is
    // the region the body's takes after it.
    let mut ends = inputs.ends.carve(scratch);
    if let Some(s) = &average {
        let first = (&host_m1[..], &s_x[..], &h_x[..], &v_x[..]);
        zx::solve(
            out,
            view,
            held,
            (s, (&space, &sets), scratch),
            (first, &mut ends),
        )?;
        let largest = max_abs(&ends.block[1]);
        out.phi = s.eliminates().then_some(largest);
    }
    // λ^x, and at a state average z and z^x, a column a coordinate.
    let response_out = view.read(CasscfHessianResponseStep);
    let count = Pairs::new(m, nc, a)?.count();
    let theta = average.as_ref().map_or(0, Average::slots);
    let (orbital, ci, theta_x) = response_out.lambda();
    let columns = (
        &orbital[..n3 * count],
        &ci[..n3 * dim * r],
        &theta_x[..n3 * theta],
    );
    let mut lambda = scratch.pinned(GPU0, inputs.lambda);
    pack(&mut lambda, columns, n3);
    let [mut z, z_o, z_c] = inputs.z.map(|s| scratch.pinned(GPU0, s));
    let mut zx = scratch.pinned(GPU0, inputs.zx);
    if let Some(s) = &average {
        out.z_norm = z_column(view, held, s, &mut z, [z_o, z_c], count, dim * r)?;
        let [o, c, t] = &out.zx;
        pack(&mut zx, (o, c, t), n3);
    }
    let stacks = view.read(DfHessian::<Casscf>(PhantomData));
    let holds_block = body.holds_block();
    let [coupling, phi, hxy] = &mut ends.block;
    let averaged = average.as_ref().map(|s| Averaged {
        weights: &s.weights,
        z: &z,
        zx: &zx,
        block: holds_block.then_some((&coupling[..], &phi[..], &mut hxy[..])),
    });
    let (core, metric, eri) = (
        view.read(CoreHamiltonianStep),
        view.read(MetricStep),
        view.read(EriStep),
    );
    let at = At {
        aux,
        casscf: &casscf,
        core: &core,
        metric: &metric,
        manager: eri.fitted()?,
        space: (&space, &sets),
        one_hot: stacks.one_hot(),
        first: (host_m1, &s_x, &h_x),
        lambda: &lambda,
        averaged,
    };
    let CasscfCubicResponseOutput { e2, e1, e0, .. } = &mut *out;
    groups(shared, held, body, point, scratch, at, [e2, e1, e0])?;
    // χ, the largest |ℍ^xy_Is| / |E_I − E_s| (`docs/casscf_cubic.md`,
    // "The pair bound"), 0 with no pair holding I.
    if let (Some(s), Some(_)) = (&average, out.phi) {
        out.chi = Some(pair_bound(hxy, casscf.energies(), s.root, n3));
    }
    Ok(())
}

/// z in the operator's layout into `z`, at a state average `s`:
/// `casscf_response`'s orbital part (`count` pairs) and CI part (`ci`
/// rows) read from gpu0 through the host `ends`, then Θ at the pairs
/// rotating at the weights; its norm.
///
/// # Errors
/// [`no_z`](super::no_z) with no `casscf_response` on the plan, and a
/// read's failure.
fn z_column(
    view: &View<'_, MainBus, CasscfCubicResponseStep>,
    held: &mut Held<'_>,
    s: &Average,
    z: &mut [f64],
    ends: [PinnedScratch<'_, f64>; 2],
    count: usize,
    ci: usize,
) -> Result<f64> {
    let [z_o, z_c] = ends;
    let multipliers = view.read_optional(super::CasscfResponseStep);
    let multipliers = multipliers
        .as_deref()
        .ok_or_else(|| super::no_z(<CasscfCubicResponseStep as Step<MainBus>>::NAME))?;
    let (device_o, device_c) = multipliers.z();
    let stream = held.gpu(GPU0).stream();
    let read = (stream.download(z_o, &part(device_o, 0, count))?)
        .join(stream.download(z_c, &part(device_c, 0, ci))?)?;
    let (z_o, z_c) = turn_read!(read)?;
    let (orbital, rest) = z.split_at_mut(count);
    let (rows, theta) = rest.split_at_mut(ci);
    orbital.copy_from_slice(&z_o);
    rows.copy_from_slice(&z_c);
    theta
        .iter_mut()
        .zip(s.rotating(multipliers.theta()))
        .for_each(|(to, t)| *to = t);
    Ok(z.iter().map(|v| v * v).sum::<f64>().sqrt())
}

/// χ over ℍ^xy's rows `hxy`, `n3²` a root: the largest |ℍ^xy_Is| /
/// |E_I − E_s| past root I = `root` itself.
fn pair_bound(hxy: &[f64], energies: &[f64], root: usize, n3: usize) -> f64 {
    (hxy.chunks_exact(n3 * n3).enumerate())
        .filter(|&(k, _)| k != root)
        .map(|(k, row)| {
            let gap = (energies[root] - energies[k]).abs();
            max_abs(row) / gap
        })
        .fold(0.0_f64, f64::max)
}

/// A state average's share of [`At`]: the weights, z and z^x a column a
/// coordinate in the operator's layout, and at an equal-weight block
/// holding the root the solve's ℍ^x and φ^x and the rows ℍ^xy_Is is
/// written into.
pub(crate) struct Averaged<'a> {
    pub(crate) weights: &'a [f64],
    pub(crate) z: &'a [f64],
    pub(crate) zx: &'a [f64],
    pub(crate) block: Option<(&'a [f64], &'a [f64], &'a mut [f64])>,
}

/// What [`groups`] reads past its spans: the aux basis; the CASSCF's,
/// the core Hamiltonian's and the metric's outputs and the manager; the
/// space and its strings; the root's weights over the CASSCF's roots; M¹ (pinned, the
/// upload's host end), S^x and h^x on the host; λ^x a column a
/// coordinate; and at a state average its share.
pub(crate) struct At<'a, 'l> {
    pub(crate) aux: &'a BasisSet,
    pub(crate) casscf: &'a CasscfOutput,
    pub(crate) core: &'a CoreHamiltonianOutput,
    pub(crate) metric: &'a MetricOutput,
    pub(crate) manager: &'a EriManager,
    pub(crate) space: (&'a Space, &'a (StringSet, StringSet)),
    pub(crate) one_hot: &'a [f64],
    pub(crate) first: (PinnedScratch<'l, f64>, &'a [f64], &'a [f64]),
    pub(crate) lambda: &'a [f64],
    pub(crate) averaged: Option<Averaged<'a>>,
}

/// The groups k = 2, 1 and 0 at the root `at.one_hot` picks: the root's
/// point at the CASSCF's C, the root's γ and Γ and (at a state average)
/// the average's, read back, the active-space integrals and the Fock at
/// both ([`fb_mcscf::fock::build`]), then [`response`], or at a state
/// average [`response_averaged`], into `groups`.
///
/// # Errors
/// An enqueue's, a copy's or a read's failure, the manager calls' and the
/// body's.
pub(crate) fn groups(
    shared: &Shared,
    held: &mut Held<'_>,
    body: ResponseSpans,
    point: PointSpans,
    scratch: &Lease<'_>,
    at: At<'_, '_>,
    [e2, e1, e0]: [&mut [f64]; 3],
) -> Status {
    let dims = &shared.dims;
    let (aux, manager) = (at.aux, at.manager);
    let (space, sets) = at.space;
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let r = at.averaged.as_ref().map_or(1, |s| s.weights.len());
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (h, c) = (part(at.core.h(), 0, n * n), part(at.casscf.c(), 0, n * m));
    let roots = part(at.casscf.vectors(), 0, dim * r);
    let charges = point_charges(&shared.molecule);
    let mut tenants = body.carve(scratch);
    let (host_m1, s_x, h_x) = at.first;
    let on = Reads {
        shared,
        manager,
        space,
        pairs: count,
        sets,
        h,
        c,
        vectors: roots,
        roots: r,
        one_hot: at.one_hot,
        weights: at.averaged.as_ref().map_or(at.one_hot, |s| s.weights),
    };
    let spans = Stages::from(point);
    let read = densities(&on, held, scratch, spans.densities, host_m1)?;
    let [Some(root_rdms), average_rdms] = &read.host else {
        unreachable!("the root's RDMs are read first");
    };
    let mut integrals = Integrals::carve(spans.integrals, scratch);
    let mut matrices = spans.matrices.map(|m| Focks::carve(m, scratch));
    let built = focks(
        &on,
        held,
        scratch,
        spans.focks,
        &read,
        &mut integrals,
        &mut matrices,
    )?;
    let point_at = |k: usize, weights| {
        let (fock, rdms) = built.points[k].as_ref().expect("the point's Fock is built");
        Point {
            c,
            h,
            fock,
            integrals: (
                part(&built.integrals.ppaa, 0, m * m * a * a),
                part(&built.integrals.papa, 0, m * m * a * a),
            ),
            rdms: *rdms,
            roots,
            weights,
        }
    };
    let root = point_at(0, at.one_hot);
    let input = K2Inputs {
        basis: (&shared.basis, aux),
        charges: &charges,
        point: &root,
        active: (built.e_core, &built.integrals),
        rdms: (&root_rdms.0, &root_rdms.1),
        fit: (
            part(&at.metric.gpus()[GPU0], 0, q * q),
            part(&read.m1, 0, 3 * q * q),
        ),
        first: (s_x, h_x),
        lambda: at.lambda,
    };
    let mut sigma = spans.sigma.carve(scratch, GPU0);
    let ci = (&mut tenants, &mut sigma, (&read.sets.0, &read.sets.1));
    let Some(s) = at.averaged else {
        return response(manager, &dims.eri, held, ci, &input, [e2, e1, e0]);
    };
    let mean = point_at(1, s.weights);
    let mean_rdms = average_rdms.as_ref().expect("the average's RDMs are read");
    let terms = K2Average {
        point: &mean,
        rdms: (&mean_rdms.0, &mean_rdms.1),
        z: s.z,
        zx: s.zx,
    };
    response_averaged(
        manager,
        &dims.eri,
        held,
        ci,
        (&input, &terms, s.block),
        [e2, e1, e0],
    )
}
