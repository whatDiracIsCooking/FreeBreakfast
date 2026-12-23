//! The DF-CASSCF cubic after the Hessian (`docs/casscf_cubic.md`,
//! "Steps"), each step the wrapper of its body in
//! [`fb_mcscf::df_cubic`]: `DfCubic<Casscf>` ([`df_cubic`]), the group
//! k = 3 at the root's density, `casscf_cubic_response`
//! ([`response`]), z^x and the groups k = 2, 1 and 0 of one root, and
//! `Cubic<Casscf>` ([`sum`]), their sum, its checks and its normal-mode
//! constants. One root's, or a state average's root at weights that all
//! differ ([`Average`]).

pub mod df_cubic;
pub mod response;
pub mod sum;

use fb_core::error_handling::{Error, Result};
use fb_mcscf::zvector::rotating_pairs;

use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::root;

/// A state average's root the cubic's steps take: the weights, fixed and
/// all different, and root I.
pub(crate) struct Average {
    pub(crate) weights: Vec<f64>,
    pub(crate) root: usize,
}

/// The run's [`Average`], `None` for one root.
///
/// # Errors
/// `Unsupported` for dynamic weights and for two weights alike (the
/// eliminated pairs' terms), naming the step `step`.
pub(crate) fn average(shared: &Shared, step: &str) -> Result<Option<Average>> {
    let casscf = shared.options::<CasscfStep>();
    let r = casscf.nroots;
    if r == 1 {
        return Ok(None);
    }
    if let Some(beta) = casscf.dynamic_weights_beta {
        return Err(Error::unsupported(format!(
            "the {step} step takes one root's cubic or a state average's at fixed weights that \
             all differ, not [casscf] dynamic_weights_beta = {beta}'s"
        )));
    }
    // Equal weights, the default among them, eliminate every pair.
    let weights = &casscf.weights;
    if weights.is_empty() || !rotating_pairs(weights).all(|rotates| rotates) {
        let at = match weights.is_empty() {
            true => "equal weights".to_owned(),
            false => format!("weights = {weights:?}"),
        };
        return Err(Error::unsupported(format!(
            "the {step} step takes one root's cubic or a state average's at weights that all \
             differ, not [casscf] {at}"
        )));
    }
    let weights = weights.clone();
    let root = root(&shared.config);
    Ok(Some(Average { weights, root }))
}

/// A state average's plan with no `casscf_response`, which
/// `DfHessian<Casscf>` requests past one root: the step `step` reads its z.
pub(crate) fn no_z(step: &str) -> Error {
    Error::config(format!(
        "the {step} step at a state average reads casscf_response's z, which the plan does not \
         hold"
    ))
}
