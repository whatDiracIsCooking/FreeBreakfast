//! `casscf_cubic_response`'s `compute`: the root's point at the CASSCF's
//! C, the host inputs and λ^x off the bus, its scratch laid out past the
//! body's ([`spans`]), then [`response`].

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span, widest};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, DEFAULT_MEM_PER_GPU, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point;
use fb_mcscf::df_cubic::{K2Inputs, ResponseSpans, response};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;

use super::{CasscfCubicResponseOutput, CasscfCubicResponseStep};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::selection::Space;
use crate::steps::{GPU0, aux_basis};

/// The root's point and the body's host inputs, laid out past
/// [`ResponseSpans`] on gpu0: the strings, the sigma's tables and the
/// active-space integrals' work, the integrals, F^I, F^A, F and g, the
/// Fock's scratch, γ, Γ and the RDMs' scratch, M¹; and pinned, the
/// strings' staging, the Fock's two sums, γ, Γ, M¹, S^x, h^x, V^x, the
/// integrals' slab and λ^x.
struct PointSpans {
    sets: (Span<u64>, Span<u64>),
    sigma: SigmaSpans,
    work: ActiveSpaceScratch<Span<f64>>,
    integrals: [Span<f64>; 4],
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    rdms: [Span<f64>; 3],
    m1: Span<f64>,
    strings: [Span<u64>; 2],
    sums: Span<f64>,
    host_rdms: [Span<f64>; 2],
    host_m1: Span<f64>,
    first: [Span<f64>; 3],
    slab: Span<f64>,
    lambda: Span<f64>,
}

/// The step's whole scratch on gpu0 at runs of `most` atoms: the body's
/// [`ResponseSpans`], the point's past it, and the `(device, pinned)`
/// layouts both are within.
pub(super) struct Spans {
    pub(super) body: ResponseSpans,
    point: PointSpans,
    pub(super) device: Layout,
    pub(super) pinned: Layout,
}

/// [`Spans`] for the space and its strings at runs of `most` atoms.
///
/// # Errors
/// [`ResponseSpans::new`]'s and [`SigmaSpans::new`]'s, and
/// [`Pairs::new`]'s for a space that does not fit.
pub(super) fn spans(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    most: usize,
) -> Result<Spans> {
    let dims = &shared.dims;
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let body = ResponseSpans::new((&dims.eri, dims.n_atom), (m, nc, a), sets, most)?;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(body.bytes().0);
    let _: Span<u8> = pinned.span(body.bytes().1);
    let (alpha, beta) = sets;
    let dim = alpha.count() * beta.count();
    let count = Pairs::new(m, nc, a)?.count();
    let n3 = 3 * dims.n_atom;
    let point = PointSpans {
        sets: (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        ),
        sigma: SigmaSpans::new(&mut device, alpha, beta)?,
        work: EriManager::active_space_scratch(&mut device, &dims.eri, (m, a)),
        integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|l| device.span(l)),
        matrices: [m * m, m * m, m * m, count].map(|l| device.span(l)),
        fock: device.span(fock::scratch_len(n, m, a)),
        rdms: [a * a, a.pow(4), rdm::scratch_len(a, dim)].map(|l| device.span(l)),
        m1: device.span(3 * q * q),
        strings: [alpha, beta].map(|set| pinned.span(DeviceStringSet::staging_len(set))),
        sums: pinned.span(2),
        host_rdms: [a * a, a.pow(4)].map(|l| pinned.span(l)),
        host_m1: pinned.span(3 * q * q),
        first: [(); 3].map(|()| pinned.span(n3 * n * n)),
        slab: pinned.span(q * a * m),
        lambda: pinned.span(n3 * (count + dim)),
    };
    Ok(Spans {
        body,
        point,
        device,
        pinned,
    })
}

/// The atoms a run of the walks takes: the widest whose [`Spans`] are
/// within `[eri] mem_per_gpu` (unset, the manager's default), device and
/// pinned; 1 when none is, the least, which the device cap then accepts or
/// refuses.
pub(super) fn atoms(shared: &Shared, (space, sets): (&Space, &(StringSet, StringSet))) -> usize {
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let admissible: Vec<usize> = (1..=shared.dims.n_atom).collect();
    widest(&admissible, (limit, limit), |most| {
        spans(shared, (space, sets), most).map_or((usize::MAX, usize::MAX), |s| {
            (s.device.bytes(), s.pinned.bytes())
        })
    })
    .unwrap_or(1)
}
/// The step's `compute` (its doc).
#[allow(
    clippy::too_many_lines,
    reason = "the point, the host inputs and λ^x off the bus, then the body"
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
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let dim = sets.0.count() * sets.1.count();
    let Spans { body, point, .. } = spans(shared, (&space, &sets), out.atoms)?;
    let mut tenants = body.carve(scratch);
    let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
    let manager = eri.fitted()?;
    let (casscf, core) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let (h, c) = (part(core.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let roots = part(casscf.vectors(), 0, dim);
    // M¹, and every coordinate's S^x and h^x, on the host.
    let store = view.read(HessianShellStep);
    let mut host_m1 = scratch.pinned(GPU0, point.host_m1);
    let [mut s_x, mut h_x, mut v_x] = point.first.map(|s| scratch.pinned(GPU0, s));
    let every = 0..n_atom;
    let built = !holds_first_derivatives(shared);
    let charges = point_charges(&shared.molecule);
    shared.host_pool().install(|| {
        metric_first_gather(aux, store.metric_first(), &mut host_m1);
        if built {
            overlap_derivative_into(&shared.basis, every.clone(), &mut s_x);
            kinetic_derivative_into(&shared.basis, every.clone(), &mut h_x);
            potential_en_derivative_into(&shared.basis, &charges, every.clone(), &mut v_x);
        } else {
            let layout = store.layout();
            layout.gather_invariant(store.overlap_first(), every.clone(), &mut s_x);
            layout.gather_invariant(store.kinetic_first(), every.clone(), &mut h_x);
            layout.gather_potential_en(store.potential_first(), every.clone(), &mut v_x);
        }
        h_x.iter_mut().zip(v_x.iter()).for_each(|(t, v)| *t += v);
    });
    // The strings and M¹ to gpu0, their host ends the lease's tenants
    // until the step-end sync; then the root's γ and Γ, read back.
    let gpu = held.gpu(GPU0);
    let stream = gpu.stream();
    let mut device_sets = (
        DeviceStringSet::new(scratch.device(GPU0, point.sets.0), &sets.0),
        DeviceStringSet::new(scratch.device(GPU0, point.sets.1), &sets.1),
    );
    let [alpha, beta] = point.strings.map(|s| scratch.pinned(GPU0, s));
    drop(device_sets.0.upload(stream, &sets.0, alpha)?);
    drop(device_sets.1.upload(stream, &sets.1, beta)?);
    let mut m1 = scratch.device(GPU0, point.m1);
    drop(stream.upload(&mut m1, host_m1)?);
    let [gamma, gamma2, rdm_scratch] = point.rdms.map(|s| scratch.device(GPU0, s));
    let (mut gamma, mut gamma2, mut rdm_scratch) = (gamma, gamma2, rdm_scratch);
    rdm::rdm12(
        gpu,
        (&device_sets.0, &device_sets.1),
        CiLayout::Full,
        &[1.0],
        &roots,
        &mut gamma,
        &mut gamma2,
        &mut rdm_scratch,
    )?;
    let [host_gamma, host_gamma2] = point.host_rdms.map(|s| scratch.pinned(GPU0, s));
    let reads =
        (stream.download(host_gamma, &gamma)?).join(stream.download(host_gamma2, &gamma2)?)?;
    let (host_gamma, host_gamma2) = turn_read!(reads)?;
    // λ^x a column a coordinate: the packed pairs, then the root's CI.
    let response_out = view.read(CasscfHessianResponseStep);
    let (orbital, ci, _) = response_out.lambda();
    let count = Pairs::new(m, nc, a)?.count();
    let mut lambda = scratch.pinned(GPU0, point.lambda);
    for (z, column) in lambda.chunks_exact_mut(count + dim).enumerate() {
        column[..count].copy_from_slice(&orbital[z * count..][..count]);
        column[count..].copy_from_slice(&ci[z * dim..][..dim]);
    }
    // The root's point: its active space and Fock.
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
    let [inactive, active, generalized, gradient] = point.matrices.map(|s| scratch.device(GPU0, s));
    let (mut inactive, mut active, mut generalized, mut gradient) =
        (inactive, active, generalized, gradient);
    let mut matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m * m),
        active: part_mut(&mut active, 0, m * m),
        generalized: part_mut(&mut generalized, 0, m * m),
        gradient: part_mut(&mut gradient, 0, count),
    };
    let mut fock_scratch = scratch.device(GPU0, point.fock);
    fock::build(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (h, c, m),
        (nc, a),
        (e_core, &into),
        (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        (&mut fock_scratch, scratch.pinned(GPU0, point.sums)),
        &mut matrices,
    )?;
    let at = Point {
        c,
        h,
        fock: &matrices,
        integrals: (
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        roots,
        weights: &[1.0],
    };
    let input = K2Inputs {
        basis: (&shared.basis, aux),
        charges: &charges,
        point: &at,
        active: (e_core, &into),
        rdms: (&host_gamma, &host_gamma2),
        fit: (
            part(&metric.gpus()[GPU0], 0, q * q),
            part(&m1, 0, 3 * q * q),
        ),
        first: (&s_x, &h_x),
        lambda: &lambda,
    };
    let mut sigma = point.sigma.carve(scratch, GPU0);
    let CasscfCubicResponseOutput { e2, e1, e0, .. } = out;
    response(
        manager,
        &dims.eri,
        held,
        (&mut tenants, &mut sigma, (&device_sets.0, &device_sets.1)),
        &input,
        [e2, e1, e0],
    )
}
