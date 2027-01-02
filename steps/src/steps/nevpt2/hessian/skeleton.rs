//! `nevpt2_hessian_skeleton` (`docs/nevpt2_hessian.md`, "The skeleton
//! and its gauge", "Steps"): Σ h̄ h^xy + Σ Λ B^xy at `nevpt2_response`'s
//! adjoint. The step's spec is on [`Nevpt2HessianSkeletonStep`]'s page.

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::gradient::MoAdjoint;

use super::eigenvector::{Nevpt2EigenvectorResponseStep, PairRequest};
pub use super::files::Nevpt2HessianSkeletonOutput;
use super::first_derivatives;
use crate::CouplingPairs;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::beside_qd;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubic::Cubic;
use crate::steps::densities::Scf;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `nevpt2_hessian_skeleton` step runs on gpu0 under the manager's lock
/// and every GPU's, at the CASSCF's C.
///
/// It is [`adjoint_xy::Tenants::build`] at `nevpt2_response`'s adjoint (h̄,
/// Λ, X), then the host's kinetic and potential Hessians at its D^AO, the
/// overlap's at its weight and the metric's at its W, summed with the
/// device's part; at [`CouplingPairs`] again at each pair's adjoint,
/// `nevpt2_eigenvector_response`'s. A step of its own: its explicit pass lays
/// its tenants from the region's start, as `nevpt2_hessian_response`'s L_AB
/// does.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | taken: it reads `nevpt2_response` alone of the Hessian's chain, so it may run beside the CASSCF Hessian's steps where the plan allows |
/// | Host compute beside its device work | declined: the host's four integrals read the pass's forms |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's explicit pass spans every GPU |
/// | Lower precision | declined: fp64 alone |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2HessianSkeletonStep;

/// The step's tenants: `adjoint_xy`'s from the region's start, then M¹ on
/// gpu0, and pinned past its own the host ends of the first derivatives
/// and of Φ's pieces.
struct Tenants {
    spans: adjoint_xy::Spans,
    device: Layout,
    pinned: Layout,
    m1: Span<f64>,
    /// M¹, S^x, h^x and V^x.
    first: [Span<f64>; 4],
    /// Φ's device part, D^AO, the weight and W.
    pieces: [Span<f64>; 4],
}

/// [`Tenants`] for the run's dimensions.
fn layout(shared: &Shared) -> Tenants {
    let dims = &shared.dims;
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let spans = adjoint_xy::Spans::new(&dims.eri, n_atom, n, 1);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(spans.gpu0().0);
    let _: Span<u8> = pinned.span(spans.gpu0().1);
    let m1 = device.span(3 * q * q);
    let ao = 3 * n_atom * n * n;
    let first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let pieces = [9 * n_atom * n_atom, n * n, n * n, q * q].map(|l| pinned.span(l));
    Tenants {
        spans,
        device,
        pinned,
        m1,
        first,
        pieces,
    }
}

impl Step<MainBus> for Nevpt2HessianSkeletonStep {
    const NAME: &'static str = "nevpt2_hessian_skeleton";
    type Output = Nevpt2HessianSkeletonOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        Nevpt2ResponseStep,
        Option<Nevpt2EigenvectorResponseStep>,
    );
    type Request = CouplingPairs;

    fn slot(bus: &MainBus) -> &Slot<Nevpt2HessianSkeletonOutput> {
        &bus.nevpt2_hessian_skeleton
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`adjoint_xy::least`].
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        if on.requested().0 {
            let pairs = PairRequest {
                every_pair: false,
                coupling_pairs: true,
            };
            on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
        }
        let Some(aux) = &shared.aux else {
            return;
        };
        let d = &shared.dims.eri;
        let (device, pinned) = adjoint_xy::least(d, aux, d.n_ao, gpus.max(1));
        on.bytes(EriStep, device, pinned);
    }

    /// The skeleton on the heap; `adjoint_xy`'s scratch on every GPU, M¹
    /// and the host ends on gpu0, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`,
    /// [`adjoint_xy::fits`]' and at [`CouplingPairs`] beside no QD
    /// `[nevpt2]`; `InvalidConfig` with no `[eri]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2HessianSkeletonOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let d = &shared.dims.eri;
        let limit = shared.options::<EriStep>().mem_per_gpu;
        adjoint_xy::fits(d, aux, d.n_ao, budget.gpus(), limit)?;
        let t = layout(shared);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (device, pinned) = t.spans.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        let r = shared.options::<CasscfStep>().nroots;
        let asked = budget.request::<CouplingPairs>().0;
        if asked && !beside_qd(&shared.config) {
            return Err(Error::unsupported(format!(
                "the {} step: the coupling pairs' skeletons are a QD [nevpt2] state's",
                Self::NAME
            )));
        }
        let out = Nevpt2HessianSkeletonOutput {
            skeleton: budget.heap(x * x),
            pairs: asked.then(|| budget.heap(pairs_of(r) * x * x)),
        };
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// The class doc's; its scope `skeleton`.
    ///
    /// # Errors
    /// [`adjoint_xy::Tenants::build`]'s and an upload's failure; at
    /// [`CouplingPairs`] `InvalidConfig` with no pair kept.
    fn compute(
        out: &mut Nevpt2HessianSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let _skeleton = scope!(info, "skeleton");
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        let t = layout(shared);
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let (metric, store) = (view.read(MetricStep), view.read(HessianShellStep));
        let lagrangian = view.read(Nevpt2ResponseStep);
        let [m1, mut s_x, mut h_x, mut v_x] = t.first.map(|s| scratch.pinned(GPU0, s));
        let mut m1 = m1;
        first_derivatives(shared, aux, &store, (&mut m1, &mut s_x, &mut h_x, &mut v_x));
        let mut m1_dev = scratch.device(GPU0, t.m1);
        let _ = turn_read!(held.gpu(GPU0).stream().upload(&mut m1_dev, m1)?)?;
        let [phi, density, weight, w] = t.pieces.map(|s| scratch.pinned(GPU0, s));
        let mut pieces = (phi, density, weight, w);
        // One carve, its tenants rebuilt at each adjoint.
        let mut tenants = t.spans.carve(scratch);
        let mut at = |adjoint: &MoAdjoint<'_>, into: &mut [f64], held: &mut Held<'_>| {
            let (phi, density, weight, w) = &mut pieces;
            tenants.build(
                eri.fitted()?,
                (&dims.eri, (&shared.basis, aux)),
                held,
                part(casscf.c(), 0, n * n),
                part(h.h(), 0, n * n),
                (
                    part(&metric.gpus()[GPU0], 0, q * q),
                    part(&m1_dev, 0, 3 * q * q),
                ),
                (&s_x[..], &h_x[..]),
                adjoint,
                Skeleton {
                    phi: &mut phi[..],
                    density: &mut density[..],
                    weight: &mut weight[..],
                    w: &mut w[..],
                },
            )?;
            host_terms(shared, aux, (phi, density, weight, w), into);
            Ok::<(), Error>(())
        };
        at(&lagrangian.adjoint(0), &mut out.skeleton, held)?;
        // At the request each pair's, at its kept adjoint.
        let Some(pairs) = out.pairs.as_mut() else {
            return Ok(());
        };
        let Some(ev) = view.read_optional(Nevpt2EigenvectorResponseStep) else {
            return Err(Error::config(format!(
                "the {} step: the coupling pairs' adjoints are nevpt2_eigenvector_response's, \
                 which the plan does not hold",
                Self::NAME
            )));
        };
        let x = out.skeleton.len();
        for (k, into) in pairs.chunks_exact_mut(x).enumerate() {
            let pair = ev.pair(k).ok_or_else(|| {
                Error::config(format!(
                    "the {} step: nevpt2_eigenvector_response keeps no pair {k}",
                    Self::NAME
                ))
            })?;
            let adjoint = MoAdjoint {
                h_bar: pair.h_bar,
                lambda: ([None, None], pair.lambda),
                x: pair.x,
            };
            at(&adjoint, into, held)?;
        }
        Ok(())
    }

    fn load(
        out: &mut Nevpt2HessianSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2HessianSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

impl Nevpt2HessianSkeletonOutput {
    /// At [`CouplingPairs`](crate::CouplingPairs) the skeleton at every
    /// pair's adjoint, a pair after another in row order; none without it.
    #[must_use]
    pub fn pairs(&self) -> Option<&[f64]> {
        self.pairs.as_deref()
    }
}

/// `into`, the skeleton: Φ's device part `phi` and the host's kinetic and
/// potential Hessians at `density`, the overlap's at `weight` and the
/// metric's at `w`.
fn host_terms(
    shared: &Shared,
    aux: &BasisSet,
    (phi, density, weight, w): (&[f64], &[f64], &[f64], &[f64]),
    into: &mut [f64],
) {
    let charges = point_charges(&shared.molecule);
    let terms = shared.host_pool().install(|| {
        [
            kinetic_hessian(&shared.basis, density),
            potential_en_hessian(&shared.basis, &charges, density),
            overlap_hessian(&shared.basis, weight),
            metric_hessian(aux, w),
        ]
    });
    for (at, to) in into.iter_mut().enumerate() {
        *to = phi[at] + terms.iter().map(|t| t[at]).sum::<f64>();
    }
}

/// `nevpt2_hessian_skeleton.npy` (the parent module's "Its files").
impl Entry for Nevpt2HessianSkeletonStep {
    type Options = crate::StepTable;

    /// The CASSCF beside a QD cubic, which sums the pairs with others.
    fn gauge(config: &Config) -> &'static [&'static str] {
        match beside_qd(config) && config.written::<Cubic<Scf>>() {
            true => &[CasscfStep::NAME],
            false => &[],
        }
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2HessianSkeletonOutput>> {
        skeleton_files(config, dims)
    }

    fn lines(out: &Nevpt2HessianSkeletonOutput, _: &Shared) -> Vec<String> {
        let largest = max_abs(&out.skeleton);
        Vec::from([format!("{}: max |skeleton| {largest:.6e}", Self::NAME)])
    }
}

/// `nevpt2_hessian_skeleton.npy`, `3 n_atom × 3 n_atom`, symmetric to
/// rounding, in C order.
pub(super) fn skeleton_files(
    config: &Config,
    dims: &Dims,
) -> Vec<File<Nevpt2HessianSkeletonOutput>> {
    let (x, r) = (3 * dims.n_atom, config.options::<CasscfStep>().nroots);
    let skeleton: HostArray<Nevpt2HessianSkeletonOutput> = (|o| &o.skeleton, |o| &mut o.skeleton);
    let pairs: HostArray<Nevpt2HessianSkeletonOutput> = (
        |o| o.pairs.as_deref().unwrap_or_default(),
        |o| o.pairs.as_deref_mut().unwrap_or_default(),
    );
    Vec::from([
        File::host(
            "nevpt2_hessian_skeleton.npy",
            Vec::from([x, x]),
            true,
            skeleton,
        ),
        File::host(PAIRS, Vec::from([pairs_of(r), x, x]), true, pairs).kept(|o| o.pairs.is_some()),
    ])
}

/// At [`CouplingPairs`] every pair's skeleton, `pairs × 3 n_atom × 3
/// n_atom` in C order.
const PAIRS: &str = "nevpt2_hessian_skeleton_pairs.npy";

/// The pairs P < Q of `r` QD states.
fn pairs_of(r: usize) -> usize {
    r * r.saturating_sub(1) / 2
}
