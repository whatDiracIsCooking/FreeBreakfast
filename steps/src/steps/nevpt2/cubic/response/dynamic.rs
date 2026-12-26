//! `nevpt2_cubic_response`'s scalars at a QD state at dynamic weights
//! (`docs/nevpt2_cubic.md`, "Dynamic weights"), in a module of its own
//! beside the step's body, which would pass its length's cap with it:
//! `casscf_cubic_roots`' per-root derivatives along κ_nr in the global
//! frame, unconverted, and `nevpt2_response`'s b_r = a_r + p_r = −μ_r and
//! g_r.

use fb_core::error_handling::{Error, Result};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::cubic::qd_response::Dynamic;

use super::Nevpt2CubicResponseStep;
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::corrections_off;
use crate::{CasscfCubicRootsOutput, Nevpt2ResponseOutput};

/// The run's per-root scalars.
pub(super) struct Scalars<'a> {
    weights: DynamicWeights,
    roots: &'a CasscfCubicRootsOutput,
    b: Vec<f64>,
    gradients: &'a [f64],
}

impl<'a> Scalars<'a> {
    /// The scalars off `nevpt2_response`'s and `casscf_cubic_roots`'
    /// `Output`s; none at one root or fixed weights, nor in the test
    /// builds' control with the corrections off, W′ = 0.
    ///
    /// # Errors
    /// The weights' read; `InvalidConfig` for a plan without
    /// `casscf_cubic_roots`.
    pub(super) fn of(
        shared: &Shared,
        lagrangian: &'a Nevpt2ResponseOutput,
        roots: Option<&'a CasscfCubicRootsOutput>,
    ) -> Result<Option<Self>> {
        let casscf = shared.options::<CasscfStep>();
        let weights = casscf.dynamic_weights()?.filter(|_| casscf.nroots > 1);
        let Some(weights) = weights.filter(|_| !corrections_off()) else {
            return Ok(None);
        };
        let roots = roots.ok_or_else(|| {
            Error::config(format!(
                "{}: a dynamically weighted QD state's plan without casscf_cubic_roots",
                <Nevpt2CubicResponseStep as fb_core_gpu::flow::Step<MainBus>>::NAME
            ))
        })?;
        let [p, a, _, _] = lagrangian.weight_terms();
        #[allow(clippy::disallowed_methods, reason = "a number a root")]
        let b = p.iter().zip(a).map(|(p, a)| p + a).collect();
        Ok(Some(Scalars {
            weights,
            roots,
            b,
            gradients: lagrangian.roots()[3],
        }))
    }

    /// The method crate's, over these.
    pub(super) fn library(&self) -> Dynamic<'_> {
        Dynamic {
            weights: self.weights,
            total: self.roots.de_x(),
            second: self.roots.de_xy(),
            a_second: self.roots.a_xy(),
            b: &self.b,
            gradients: self.gradients,
        }
    }
}
