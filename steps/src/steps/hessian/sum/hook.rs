//! `Hessian<M>`'s hook, [`HessianHook`], and the SCF's impl of it (the
//! parent's module doc); MP2's is `mp2::hessian::sum`'s, CCSD's
//! `ccsd::hessian::sum`'s.

use std::marker::PhantomData;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::flow::{Step, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::{moment_derivative, sum};
use fb_integrals_host::r_moment::components;

use super::{Hessian, HessianOutput};
use crate::bus::{Dims, MainBus};
use crate::steps::GPU0;
use crate::steps::densities::{Method, Scf};
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian::response::ResponseHessianStep;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::one_electron_hessian::OneElectronHessian;
use crate::steps::scf::ScfStep;

/// Supplies the method's part of [`Hessian<M>`]'s body
/// (`docs/derivatives.md`, "The Hessian's steps").
///
/// It is three items: the term list, the moment or dipole derivatives, and
/// the record's extra fields with their budget. Each reads the method's steps
/// from the sum's `Reads`, the method's own among them optional reads the
/// step asks for ([`HessianHook::READS`]).
pub trait HessianHook: Method {
    /// The terms' names, in the order [`HessianOutput::terms`] holds them:
    /// `hessian.json`'s `terms` keys.
    const TERMS: &'static [&'static str];

    /// Whether the terms split the two passes into their Coulomb and
    /// exchange parts under `[hessian] terms`, which the sum then requests
    /// of `df_gradient` and `df_hessian`.
    const SPLITS: bool;

    /// The steps of the method its terms, derivatives and fields read,
    /// optional reads of the sum's `Reads` it asks the plan for.
    const READS: &'static [&'static str];

    /// The method's terms summed into `out`'s total, and apart into its
    /// terms under `[hessian] terms`, with the metric's terms `metric`,
    /// `Σ W d²(P|Q)` at the pass's W and, where the pass is split, at
    /// exchange's.
    ///
    /// # Errors
    /// `InvalidConfig` for a step of the method's the plan does not hold.
    fn terms(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        metric: (&[f64], Option<&[f64]>),
    ) -> Status
    where
        Hessian<Self>: Step<MainBus>;

    /// Carves the derivatives' tenants of gpu0's pinned scratch at the
    /// moments' highest order `highest` into `pinned`, past the harmonic
    /// analysis's: what `mem_budget` declares, and the same spans
    /// [`HessianHook::derivatives`] carves again. None by default.
    fn derivative_tenants(_dims: &Dims, _highest: usize, _pinned: &mut Layout) {}

    /// The derivatives by the nuclei of the moments, the dipole's first,
    /// into `out.derivatives`, and the polarizability, on the host, in the
    /// tenants carved from `pinned` as [`HessianHook::derivative_tenants`] does.
    fn derivatives(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        scratch: &Lease<'_>,
        pinned: &mut Layout,
    ) where
        Hessian<Self>: Step<MainBus>;

    /// The doubles of the record's extra fields' heap,
    /// [`HessianOutput`]'s `d_rel`; none by default.
    fn heap(_dims: &Dims) -> usize {
        0
    }

    /// The record's extra fields into `out`; none by default.
    fn fields(_out: &mut HessianOutput, _view: &View<'_, MainBus, Hessian<Self>>)
    where
        Hessian<Self>: Step<MainBus>,
    {
    }
}

/// The SCF's moments' derivatives' tenants of gpu0's pinned scratch, its
/// host work's, one order at a time: its moment integrals M_e, `n_c n_ao²`
/// at the highest order's `n_c`, 3, 6 or 10; a product T and
/// `C_pᵀ M_e C_o`, `n_ao n_occ` each; and `W_e = 2 C_o M_e,oo C_oᵀ`,
/// `n_ao²`.
struct Infrared {
    mu: Span<f64>,
    t: Span<f64>,
    mu_po: Span<f64>,
    w: Span<f64>,
}

/// [`Infrared`] carved from `pinned` through order `highest`.
fn infrared(dims: &Dims, highest: usize, pinned: &mut Layout) -> Infrared {
    let (n, o) = (dims.n_ao, dims.n_beta);
    Infrared {
        mu: pinned.span(components(highest).len() * n * n),
        t: pinned.span(n * o),
        mu_po: pinned.span(n * o),
        w: pinned.span(n * n),
    }
}

/// The SCF's hook (`docs/hessian.md`, "The equations", "Intensities"):
/// the five terms, `one_electron`, `nuclear_repulsion`, `coulomb`,
/// `exchange` and `response` (`response_hessian`'s), the passes split
/// under `[hessian] terms`; the moments' derivatives through
/// `[scf.response] moment_derivatives` from U's stationary form, with
/// `hessian_response`'s polarizability; no extra field.
impl HessianHook for Scf {
    const TERMS: &'static [&'static str] = &fb_integrals_host::df_hessian::TERMS;
    const SPLITS: bool = true;
    const READS: &'static [&'static str] = &[ResponseHessianStep::NAME];

    fn terms(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        (metric, metric_k): (&[f64], Option<&[f64]>),
    ) -> Status {
        let one = view.read(OneElectronHessian::<Self>(PhantomData));
        let explicit = view.read(DfHessian::<Self>(PhantomData));
        let Some(response) = view.read_optional(ResponseHessianStep) else {
            return Err(fb_core::error_handling::Error::config(
                "the SCF's Hessian reads response_hessian, which the plan does not hold",
            ));
        };
        let [cross_j, cross_k] = &explicit.cross;
        let exchange: Vec<&[f64]> = [explicit.exchange.as_deref(), Some(&cross_k[..]), metric_k]
            .into_iter()
            .flatten()
            .collect();
        sum(
            [
                &[one.kinetic(), one.potential(), one.overlap()],
                &[one.nuclear_repulsion()],
                &[&explicit.three_center[..], &cross_j[..], metric],
                &exchange,
                &[response.response()],
            ],
            &mut out.total,
            out.terms.as_deref_mut(),
        );
        Ok(())
    }

    fn derivative_tenants(dims: &Dims, highest: usize, pinned: &mut Layout) {
        infrared(dims, highest, pinned);
    }

    /// Each order's derivative ([`moment_derivative`]) at the SCF's D and
    /// orbitals and the response's stationary `d^x_e`
    /// ([`HessianResponseOutput::moment_response`]).
    ///
    /// [`HessianResponseOutput::moment_response`]: crate::HessianResponseOutput::moment_response
    fn derivatives(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        scratch: &Lease<'_>,
        pinned: &mut Layout,
    ) {
        let _scope = scope!("moment derivatives");
        let shared = view.shared();
        let (scf, response) = (view.read(ScfStep), view.read(HessianResponseStep));
        let highest = response.highest();
        let spans = infrared(&shared.dims, highest, pinned);
        let mut moments = scratch.pinned(GPU0, spans.mu);
        let mut t = scratch.pinned(GPU0, spans.t);
        let mut mu_po = scratch.pinned(GPU0, spans.mu_po);
        let mut w = scratch.pinned(GPU0, spans.w);
        for (order, derivative) in (1..=highest).zip(&mut out.derivatives) {
            moment_derivative(
                (&shared.basis, &shared.molecule),
                shared.host_pool(),
                (scf.c(), scf.d(), shared.dims.n_beta),
                (order, ORIGIN),
                response.moment_response(order),
                (&mut moments, &mut t, &mut mu_po, &mut w),
                derivative,
            );
        }
        out.polarizability
            .copy_from_slice(response.polarizability());
    }
}
