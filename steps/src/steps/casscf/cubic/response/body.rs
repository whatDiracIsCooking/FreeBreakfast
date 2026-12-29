//! `casscf_cubic_response`'s `compute`: the root's point at the CASSCF's
//! C, the host inputs and λ^x off the bus, its scratch laid out past the
//! body's ([`spans`](spans::spans)), then [`response`]; at a state average's root z^x
//! first ([`zx`]), the average's point beside the root's, then
//! [`response_averaged`], with the solve's ℍ^x and φ^x at an equal-weight
//! block holding the root, whose ℍ^xy_Is gives the block's χ. The point and the groups past the host
//! inputs are [`groups`], which `casscf_cubic_roots` calls at each root.

use std::marker::PhantomData;

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Status;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point;
use fb_mcscf::df_cubic::{K2Average, K2Inputs, ResponseSpans, response, response_averaged};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;

use super::{Average, CasscfCubicResponseOutput, CasscfCubicResponseStep, zx};
use crate::bus::{MainBus, Shared};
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

mod spans;
pub(crate) use spans::{InputSpans, PointSpans, Spans, atoms, pack, past, spans};

/// The step's `compute` (its doc).
#[expect(
    clippy::too_many_lines,
    reason = "the step's stages over one lease, the solves done before the tenants after them are carved"
)]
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
        let multipliers = view.read_optional(super::CasscfResponseStep);
        let multipliers = multipliers
            .as_deref()
            .ok_or_else(|| super::no_z(<CasscfCubicResponseStep as Step<MainBus>>::NAME))?;
        let (device_o, device_c) = multipliers.z();
        let stream = held.gpu(GPU0).stream();
        let read = (stream.download(z_o, &part(device_o, 0, count))?)
            .join(stream.download(z_c, &part(device_c, 0, dim * r))?)?;
        let (z_o, z_c) = turn_read!(read)?;
        let (orbital, rest) = z.split_at_mut(count);
        let (ci, theta) = rest.split_at_mut(dim * r);
        orbital.copy_from_slice(&z_o);
        ci.copy_from_slice(&z_c);
        theta
            .iter_mut()
            .zip(s.rotating(multipliers.theta()))
            .for_each(|(to, t)| *to = t);
        out.z_norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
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
        reads: (&casscf, &core, &metric, eri.fitted()?),
        space: (&space, &sets),
        one_hot: stacks.one_hot(),
        first: (host_m1, &s_x, &h_x),
        lambda: &lambda,
        averaged,
    };
    let CasscfCubicResponseOutput { e2, e1, e0, .. } = &mut *out;
    groups(shared, held, (body, point, scratch), at, [e2, e1, e0])?;
    // χ, the largest |ℍ^xy_Is| / |E_I − E_s| (`docs/casscf_cubic.md`,
    // "The pair bound"), 0 with no pair holding I.
    if let (Some(s), Some(_)) = (&average, out.phi) {
        let energies = casscf.energies();
        let chi = (hxy.chunks_exact(n3 * n3).enumerate())
            .filter(|&(k, _)| k != s.root)
            .map(|(k, row)| {
                let gap = (energies[s.root] - energies[k]).abs();
                max_abs(row) / gap
            })
            .fold(0.0_f64, f64::max);
        out.chi = Some(chi);
    }
    Ok(())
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
    pub(crate) reads: (
        &'a CasscfOutput,
        &'a CoreHamiltonianOutput,
        &'a MetricOutput,
        &'a EriManager,
    ),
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
#[expect(
    clippy::too_many_lines,
    reason = "the strings, the RDMs, the active space and the Fock at two points, then the body"
)]
pub(crate) fn groups(
    shared: &Shared,
    held: &mut Held<'_>,
    (body, point, scratch): (ResponseSpans, PointSpans, &Lease<'_>),
    at: At<'_, '_>,
    [e2, e1, e0]: [&mut [f64]; 3],
) -> Status {
    let dims = &shared.dims;
    let (casscf, core, metric, manager) = at.reads;
    let aux = at.aux;
    let (space, sets) = at.space;
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let r = at.averaged.as_ref().map_or(1, |s| s.weights.len());
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (h, c) = (part(core.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let roots = part(casscf.vectors(), 0, dim * r);
    let charges = point_charges(&shared.molecule);
    let mut tenants = body.carve(scratch);
    // The strings and M¹ to gpu0, their host ends the lease's tenants
    // until the step-end sync; then the root's γ and Γ, and the average's,
    // read back.
    let gpu = held.gpu(GPU0);
    let stream = gpu.stream();
    let mut device_sets = (
        DeviceStringSet::new(scratch.device(GPU0, point.sets.0), &sets.0),
        DeviceStringSet::new(scratch.device(GPU0, point.sets.1), &sets.1),
    );
    let [alpha, beta] = point.strings.map(|s| scratch.pinned(GPU0, s));
    drop(device_sets.0.upload(stream, &sets.0, alpha)?);
    drop(device_sets.1.upload(stream, &sets.1, beta)?);
    let (host_m1, s_x, h_x) = at.first;
    let mut m1 = scratch.device(GPU0, point.m1);
    drop(stream.upload(&mut m1, host_m1)?);
    let weights = at.averaged.as_ref().map_or(at.one_hot, |s| s.weights);
    let rdms = point.rdms.map(|p| p.map(|s| scratch.device(GPU0, s)));
    let mut rdm_scratch = scratch.device(GPU0, point.rdm);
    let [[mut gamma, mut gamma2], [mut gamma_avg, mut gamma2_avg]] = rdms;
    let [[host_gamma, host_gamma2], [host_avg, host2_avg]] =
        point.host_rdms.map(|p| p.map(|s| scratch.pinned(GPU0, s)));
    let at_root = (&mut gamma, &mut gamma2, host_gamma, host_gamma2);
    let at_average = (&mut gamma_avg, &mut gamma2_avg, host_avg, host2_avg);
    let mut host = [None, None];
    let reads = [at_root, at_average].into_iter().zip([at.one_hot, weights]);
    for (((gamma, gamma2, h1, h2), w), to) in reads.zip(&mut host).take(r.min(2)) {
        rdm::rdm12(
            gpu,
            (&device_sets.0, &device_sets.1),
            CiLayout::Full,
            w,
            &roots,
            gamma,
            gamma2,
            &mut rdm_scratch,
        )?;
        let read = (stream.download(h1, gamma)?).join(stream.download(h2, gamma2)?)?;
        *to = Some(turn_read!(read)?);
    }
    let [Some(root_rdms), average_rdms] = host else {
        unreachable!("the root's RDMs are read first");
    };
    // The root's point, and the average's: its active space and Fock.
    let mut work = point.work.carve(scratch);
    let mut slab = scratch.pinned(GPU0, point.slab);
    let [h_eff, eri_aa, ppaa, papa] = point.integrals.map(|s| scratch.device(GPU0, s));
    let (mut h_eff, mut eri_aa, mut ppaa, mut papa) = (h_eff, eri_aa, ppaa, papa);
    let into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_aa, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
        papa: part_mut(&mut papa, 0, m * m * a * a),
    };
    let mut into = into;
    let e_core = manager.active_space(
        &dims.eri,
        &shared.basis,
        held,
        (h, c, m),
        (nc, a),
        shared.e_nuc,
        (&mut work, &mut slab),
        &mut into,
    )?;
    let mut matrices = point.matrices.map(|p| p.map(|s| scratch.device(GPU0, s)));
    let mut fock_scratch = scratch.device(GPU0, point.fock);
    let mut sums = scratch.pinned(GPU0, point.sums);
    // The average's γ and Γ are empty at one root, which takes the first.
    let k = usize::from(r > 1);
    let densities = [
        (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        (
            part(&gamma_avg, 0, k * a * a),
            part(&gamma2_avg, 0, k * a.pow(4)),
        ),
    ];
    let mut built = [None, None];
    for (([inactive, active, generalized, gradient], d), to) in (matrices.iter_mut())
        .zip(densities)
        .zip(&mut built)
        .take(r.min(2))
    {
        let mut at = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (_, back) = fock::build(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            d,
            (&mut fock_scratch, sums),
            &mut at,
        )?;
        sums = back;
        *to = Some((at, d));
    }
    let point_at = |k: usize, weights| {
        let (fock, rdms) = built[k].as_ref().expect("the point's Fock is built");
        Point {
            c,
            h,
            fock,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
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
        active: (e_core, &into),
        rdms: (&root_rdms.0, &root_rdms.1),
        fit: (
            part(&metric.gpus()[GPU0], 0, q * q),
            part(&m1, 0, 3 * q * q),
        ),
        first: (s_x, h_x),
        lambda: at.lambda,
    };
    let mut sigma = point.sigma.carve(scratch, GPU0);
    let ci = (&mut tenants, &mut sigma, (&device_sets.0, &device_sets.1));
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
