//! `nevpt2_cubic_response`'s `compute` (the step's doc), in a module of its
//! own beside the step, which would pass its length's cap with it: the
//! reads, SC's mixing refusal, the point, and the layout's body at it
//! ([`at_point`]).

mod at_point;

use at_point::at_point;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{HeapBuf, Lease};
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::hessian::mixing_step;
use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use super::super::tenants::{Tenants, layout};
use super::dynamic::Scalars;
use super::{Nevpt2CubicResponseOutput, Nevpt2CubicResponseStep};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::cubic::roots::CasscfCubicRootsStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::casscf::{CasscfOutput, CasscfStep};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::{HessianShellOutput, HessianShellStep};
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::nevpt2::response::prelude::prelude;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::response::{Nevpt2ResponseOutput, Nevpt2ResponseStep, derivative_state};
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, aux_basis};

/// What either body reads beside the point, as [`compute`] gathered it
/// off the bus.
struct Reads<'a> {
    name: &'a str,
    shared: &'a Shared,
    aux: &'a BasisSet,
    store: &'a HessianShellOutput,
    f: &'a Functional,
    manager: &'a EriManager,
    n_core: usize,
    charges: &'a [PointCharge],
    /// C on gpu0.
    c: Part<'a, f64>,
    /// h_AO on gpu0.
    h: Part<'a, f64>,
    /// The metric on gpu0.
    metric: Part<'a, f64>,
    /// The roots on gpu0.
    vectors: Part<'a, f64>,
    eps: &'a [f64],
    tolerance: f64,
    /// The Hessian's kept ḣ, Ḃ, ċ, κ and κ_nr.
    stacks: [&'a [f64]; 5],
    /// Q's rows.
    rows: &'a [f64],
    degenerate: &'a [Degenerate],
    casscf: &'a CasscfOutput,
    lagrangian: &'a Nevpt2ResponseOutput,
    /// The CP columns λ^x, orbital.
    cp_o: &'a [f64],
    /// The CP columns λ^x, CI.
    cp_c: &'a [f64],
    /// The CP columns' θ^x.
    cp_theta: &'a [f64],
    /// W^P of the derivative's state, where the eigenvectors' response
    /// ran.
    w: Option<&'a [f64]>,
    dynamic: Option<&'a Scalars<'a>>,
    /// Whether `[hessian] coordinates` names the columns.
    keyed: bool,
}

/// Where a body writes: the `Output`'s arrays and its host ends, `H` the
/// body's own.
struct Sinks<'a, H> {
    b: &'a mut [f64],
    zc: &'a mut [f64],
    z: &'a mut [f64],
    parts: &'a mut [HeapBuf<f64>; 12],
    work: &'a mut [f64],
    host: &'a mut H,
    pool: &'a HeldPool,
}

/// The step's `compute` (its doc).
pub(super) fn compute(
    out: &mut Nevpt2CubicResponseOutput,
    view: &View<'_, MainBus, Nevpt2CubicResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let name = <Nevpt2CubicResponseStep as Step<MainBus>>::NAME;
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<Nevpt2CubicResponseStep>(shared)?;
    let (space, sets) = space(shared)?;
    let f = functional(shared, &space);
    let kept = view.read(Nevpt2HessianResponseStep);
    let Some((stacks, rows)) = kept.kept() else {
        return Err(Error::config(format!(
            "{name}: nevpt2_hessian_response kept no tangents"
        )));
    };
    let (n, q, m) = (dims.n_ao, dims.eri.n_aux, dims.n_ao);
    let (x, dim) = (3 * dims.n_atom, sets.0.count() * sets.1.count());
    let k = rows.len() / x;
    let casscf = view.read(CasscfStep);
    let Tenants { spans, point, pc } = layout(
        shared,
        (&space, &sets),
        (&f, k),
        Some(casscf.weights()),
        |w| held.gpu(GPU0).syevd_lwork(w),
    )?;
    let (h, eri) = (view.read(CoreHamiltonianStep), view.read(EriStep));
    let (store, lagrangian) = (view.read(HessianShellStep), view.read(Nevpt2ResponseStep));
    let (metric, cp) = (view.read(MetricStep), view.read(CasscfHessianResponseStep));
    let manager = eri.fitted()?;
    let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let r = casscf.weights().len();
    let vectors = part(casscf.vectors(), 0, dim * r);
    let eps = casscf.orbital_energies();
    let tolerance = shared.options::<CasscfStep>().response_tolerance;
    let keyed = (shared.options::<Hessian<crate::Scf>>().coordinates).is_some();
    if pc.is_none() {
        mixing_step(stacks[3], stacks[4], eps, (space.n_core, space.n_act))?;
    }
    let charges = point_charges(&shared.molecule);
    let (cp_o, cp_c, cp_theta) = cp.lambda();
    let cubic_roots = view.read_optional(CasscfCubicRootsStep);
    let dynamic = Scalars::of(shared, &lagrangian, cubic_roots.as_deref())?;
    let eigenvector = view.read_optional(Nevpt2EigenvectorResponseStep);
    // W^P = R_P R_Pᵀ, blind to R_P's sign.
    let w = eigenvector.as_deref().map(|e| {
        let (_, vectors) = e.spectrum();
        projector(&vectors[derivative_state(&shared.config) * r..][..r])
    });
    let reads = Reads {
        name,
        shared,
        aux,
        store: &store,
        f: &f,
        manager,
        n_core: space.n_core,
        charges: &charges,
        c,
        h,
        metric: part(&metric.gpus()[GPU0], 0, q * q),
        vectors,
        eps,
        tolerance,
        stacks,
        rows,
        degenerate: kept.degenerate(),
        casscf: &casscf,
        lagrangian: &lagrangian,
        cp_o,
        cp_c,
        cp_theta,
        w: w.as_deref(),
        dynamic: dynamic.as_ref(),
        keyed,
    };

    prelude(
        (manager, (&dims.eri, &shared.basis)),
        held,
        (point.prelude, scratch),
        ((h, c, m), (space.n_core, space.n_act), shared.e_nuc),
        (
            &sets,
            (casscf.energies(), casscf.weights(), vectors),
            tolerance,
        ),
        |held, point| at_point(out, held, scratch, spans, &reads, point),
    )
}

/// p pᵀ, row-major, of a state's eigenvector `p`.
fn projector(p: &[f64]) -> Vec<f64> {
    let r = p.len();
    (0..r * r).map(|ij| p[ij / r] * p[ij % r]).collect()
}
