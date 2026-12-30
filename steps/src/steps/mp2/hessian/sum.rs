//! MP2's hook of the Hessian's sum, `Hessian<Mp2>` (`docs/mp2_hessian.md`,
//! "Steps", "The Hessian"; `docs/derivatives.md`, "The Hessian's steps"):
//! the three parts, the relaxed dipole's derivative and polarizability,
//! and the Z-vector's record. The sum, its checks, the harmonic analysis
//! and the files are `Hessian<M>`'s.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Layout, Lease};
use fb_core_gpu::flow::{Step, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian;

use super::amplitudes::Mp2HessianAmplitudesStep;
use super::response::Mp2HessianResponseStep;
use crate::bus::{Dims, MainBus};
use crate::steps::densities::Mp2;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian::sum::{Hessian, HessianHook, HessianOutput};
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::one_electron_hessian::OneElectronHessian;
use crate::steps::scf::ScfStep;

/// MP2's hook (`docs/mp2_hessian.md`, "The Hessian"):
///
/// ```text
/// H = H_explicit + H_amplitudes + H_response
/// ```
///
/// the three parts by name, `explicit`, `amplitudes` and `response`
/// (the dense script's, `steps/tests/data/mp2_hessian_terms.json`): the
/// explicit part eight pieces, the one-electron terms at D_rel and W
/// (`one_electron_hessian`'s four), the explicit pass's three-center
/// term, the metric's at `df_gradient`'s fused W_PQ and the two cross
/// terms (`df_hessian`'s), the other two `mp2_hessian_amplitudes`' and
/// `mp2_hessian_response`'s; the passes never split. The dipole
/// derivative (`docs/mp2_hessian.md`, "The dipole derivative"), at
/// `x = 3 A + k`, the mixed derivative at a field component F_c,
///
/// ```text
/// ∂μ_c/∂x = Z_A δ_kc − Σ D_rel ∂μ_c/∂x − H_response(x, F_c)
/// ```
///
/// about the xyz frame's origin, the explicit part the dipole integrals'
/// derivative at the relaxed density on the host pool, the amplitudes'
/// part zero with the field the second perturbation, and the response
/// part `mp2_hessian_response`'s ([`Mp2HessianResponseOutput::field`]);
/// the static polarizability (`docs/mp2_hessian.md`, "The
/// polarizability"), the same at two field components,
///
/// ```text
/// α_cd = ∂μ_c/∂F_d = −H_response(F_d, F_c)
/// ```
///
/// the explicit and amplitudes' parts zero, kept as each pair's mean. Its
/// extra fields are the Z-vector's record, `z_vector`'s `sweeps` and
/// `residual`, and its heap the relaxed density `D_rel = D + P_AO`,
/// `n_ao²`, the dipole's.
///
/// [`Mp2HessianResponseOutput::field`]: crate::Mp2HessianResponseOutput::field
impl HessianHook for Mp2 {
    const TERMS: &'static [&'static str] = &["explicit", "amplitudes", "response"];
    const SPLITS: bool = false;
    const READS: &'static [&'static str] = &[
        Mp2ResponseStep::NAME,
        Mp2HessianAmplitudesStep::NAME,
        Mp2HessianResponseStep::NAME,
    ];

    fn terms(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        (metric, _): (&[f64], Option<&[f64]>),
    ) -> Status {
        let one = view.read(OneElectronHessian::<Self>(PhantomData));
        let df = view.read(DfHessian::<Self>(PhantomData));
        let (Some(amplitudes), Some(response)) = (
            view.read_optional(Mp2HessianAmplitudesStep),
            view.read_optional(Mp2HessianResponseStep),
        ) else {
            return Err(Error::config(
                "MP2's Hessian reads mp2_hessian_amplitudes and mp2_hessian_response, which the \
                 plan does not hold",
            ));
        };
        let [cross_j, cross_k] = df.cross();
        let explicit = [
            one.kinetic(),
            one.potential(),
            one.overlap(),
            one.nuclear_repulsion(),
            df.three_center(),
            metric,
            cross_j,
            cross_k,
        ];
        df_hessian::sum(
            [&explicit, &[amplitudes.rows()], &[response.total()]],
            &mut out.total,
            out.terms.as_deref_mut(),
        );
        Ok(())
    }

    /// The dipole derivative and the polarizability
    /// ([`df_hessian::relaxed_dipole`]) at the SCF's D and the response's
    /// P_AO with `mp2_hessian_response`'s field part, D_rel into the heap.
    fn derivatives(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        _: &Lease<'_>,
        _: &mut Layout,
    ) {
        let (shared, _scope) = (view.shared(), scope!("dipole derivative"));
        let (Some(relaxed), Some(response)) = (
            view.read_optional(Mp2ResponseStep),
            view.read_optional(Mp2HessianResponseStep),
        ) else {
            return;
        };
        let [dipole, ..] = &mut out.derivatives;
        df_hessian::relaxed_dipole(
            (&shared.basis, &shared.molecule),
            shared.host_pool(),
            (view.read(ScfStep).d(), relaxed.p_ao(), &mut out.d_rel),
            ORIGIN,
            response.field(),
            (dipole, &mut out.polarizability),
        );
    }

    fn heap(dims: &Dims) -> usize {
        dims.n_ao * dims.n_ao
    }

    /// `mp2_response`'s sweeps and true residual.
    fn fields(out: &mut HessianOutput, view: &View<'_, MainBus, Hessian<Self>>) {
        out.z_vector = view
            .read_optional(Mp2ResponseStep)
            .map(|z| (z.sweeps(), z.residual()));
    }
}
