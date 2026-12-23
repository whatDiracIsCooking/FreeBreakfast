//! CCSD's hook of the Hessian's sum, `Hessian<Ccsd>`
//! (`docs/ccsd_hessian.md`, "The Hessian", "Steps"; `docs/derivatives.md`,
//! "The Hessian's steps"): the three parts, the dipole derivative and the
//! solves' record. The sum, its checks, the harmonic analysis and the
//! files are `Hessian<M>`'s.

use std::marker::PhantomData;

use fb_basis::molecule::nuclear_charge;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Layout, Lease};
use fb_core_gpu::flow::{Step, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian;

use super::amplitudes::CcsdHessianAmplitudesStep;
use super::response::CcsdHessianResponseStep;
use crate::bus::MainBus;
use crate::steps::densities::Ccsd;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian::sum::{Hessian, HessianHook, HessianOutput};
use crate::steps::one_electron_hessian::OneElectronHessian;

/// CCSD's hook (`docs/ccsd_hessian.md`, "The Hessian"):
///
/// ```text
/// H = H_explicit + H_amplitudes + H_response
/// ```
///
/// the three parts by name, `explicit`, `amplitudes` and `response`, each
/// symmetric alone (the dense script's,
/// `steps/tests/data/ccsd_hessian_terms.json`): the explicit part six
/// pieces, the one-electron terms at D_rel and W (`one_electron_hessian`'s
/// four), the explicit pass's three-center term at the store `−½ Γ3_rel`
/// and the metric's at `df_gradient`'s W_PQ, with no cross term; the
/// amplitudes' part `ccsd_hessian_amplitudes`' rows and the response part
/// `ccsd_hessian_response`'s total. The passes never split. The dipole
/// derivative (`docs/ccsd_hessian.md`, "The dipole derivative"), at `x =
/// 3 A + k` and the field component F_c,
///
/// ```text
/// ∂μ_c/∂x = Z_A δ_kc − Σ D_rel ∂μ_c/∂x − H_amplitudes(x, F_c) − H_response(x, F_c)
/// ```
///
/// about the xyz frame's origin, the explicit part the dipole integrals'
/// derivative at `ccsd_response`'s D_rel, which `ccsd_hessian_response`
/// forms beside its field's block (the sum's reads are at the executor's
/// widest tuple), the other two the field's blocks of
/// `ccsd_hessian_amplitudes` and `ccsd_hessian_response`; no
/// polarizability is formed. Its extra field is the solves' record,
/// `Gradient<Ccsd>`'s
/// `lambda_update` and `response_residual` and the first-order
/// amplitudes' worst last update.
impl HessianHook for Ccsd {
    const TERMS: &'static [&'static str] = &["explicit", "amplitudes", "response"];
    const SPLITS: bool = false;
    const READS: &'static [&'static str] = &[
        CcsdHessianAmplitudesStep::NAME,
        CcsdHessianResponseStep::NAME,
    ];

    fn terms(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        (metric, _): (&[f64], Option<&[f64]>),
    ) -> Status {
        let one = view.read(OneElectronHessian::<Ccsd>(PhantomData));
        let df = view.read(DfHessian::<Ccsd>(PhantomData));
        let (Some(amplitudes), Some(response)) = (
            view.read_optional(CcsdHessianAmplitudesStep),
            view.read_optional(CcsdHessianResponseStep),
        ) else {
            return Err(Error::config(
                "CCSD's Hessian reads ccsd_hessian_amplitudes and ccsd_hessian_response, which \
                 the plan does not hold",
            ));
        };
        let explicit = [
            one.kinetic(),
            one.potential(),
            one.overlap(),
            one.nuclear_repulsion(),
            df.three_center(),
            metric,
        ];
        df_hessian::sum(
            [&explicit, &[amplitudes.rows()], &[response.total()]],
            &mut out.total,
            out.terms.as_deref_mut(),
        );
        Ok(())
    }

    /// The dipole derivative of the hook's doc.
    fn derivatives(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Hessian<Self>>,
        _: &Lease<'_>,
        _: &mut Layout,
    ) {
        let (shared, _scope) = (view.shared(), scope!("dipole derivative"));
        let (Some(amplitudes), Some(response)) = (
            view.read_optional(CcsdHessianAmplitudesStep),
            view.read_optional(CcsdHessianResponseStep),
        ) else {
            return;
        };
        let atoms = shared.molecule.atoms();
        let [dipole, ..] = &mut out.derivatives;
        let parts = (response.dipole_explicit().iter())
            .zip(amplitudes.field())
            .zip(response.field());
        for (i, (derivative, ((e, a), r))) in dipole.iter_mut().zip(parts).enumerate() {
            let (coordinate, c) = (i / 3, i % 3);
            let nucleus = if coordinate % 3 == c {
                f64::from(nuclear_charge(&atoms[coordinate / 3]))
            } else {
                0.0
            };
            *derivative = nucleus - e - a - r;
        }
    }

    /// Λ's last update's largest element and `ccsd_response`'s true
    /// residual, `Gradient<Ccsd>`'s, and the first-order amplitudes'
    /// largest last update.
    fn fields(out: &mut HessianOutput, view: &View<'_, MainBus, Hessian<Self>>) {
        let gradient = view.read(Gradient::<Ccsd>(PhantomData));
        let first_order = view
            .read_optional(CcsdHessianAmplitudesStep)
            .map_or(f64::NAN, |a| a.convergence().1);
        out.ccsd = Some([
            gradient.lambda_update().unwrap_or(f64::NAN),
            gradient.response_residual().unwrap_or(f64::NAN),
            first_order,
        ]);
    }
}
