//! The DF-CASSCF cubic after the Hessian (`docs/casscf_cubic.md`,
//! "Steps"), each step the wrapper of its body in
//! [`fb_mcscf::df_cubic`]: `DfCubic<Casscf>` ([`df_cubic`]), the group
//! k = 3 at the root's density, `casscf_cubic_response`
//! ([`response`]), z^x and the groups k = 2, 1 and 0 of one root, and
//! `Cubic<Casscf>` ([`sum`]), their sum, its checks and its normal-mode
//! constants. One root's, or a state average's root at fixed weights
//! ([`Average`]).

pub mod df_cubic;
pub mod response;
pub mod sum;

use fb_core::error_handling::{Error, Result};
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;

use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::root;

/// A state average's root the cubic's steps take: the weights, fixed, and
/// root I.
pub(crate) struct Average {
    pub(crate) weights: Vec<f64>,
    pub(crate) root: usize,
}

impl Average {
    /// Θ's rows in the operator's layout, the pairs rotating at the
    /// weights ([`rotating_pairs`]).
    pub(crate) fn slots(&self) -> usize {
        rotating_pairs(&self.weights).filter(|&p| p).count()
    }

    /// `theta`, every pair r < s in (r, s) order, at the rotating pairs
    /// alone.
    pub(crate) fn rotating<'a>(&'a self, theta: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
        (theta.iter().zip(rotating_pairs(&self.weights))).filter_map(|(t, r)| r.then_some(*t))
    }

    /// Whether a pair is eliminated, two weights alike.
    pub(crate) fn eliminates(&self) -> bool {
        self.slots() < self.weights.len() * (self.weights.len() - 1) / 2
    }
}

/// The run's [`Average`], `None` for one root; equal weights, the
/// default, `1 / nroots` each.
///
/// # Errors
/// `Unsupported` for dynamic weights, naming the step `step`; the
/// weights' own refusal ([`resolved`]).
pub(crate) fn average(shared: &Shared, step: &str) -> Result<Option<Average>> {
    let casscf = shared.options::<CasscfStep>();
    let r = casscf.nroots;
    if r == 1 {
        return Ok(None);
    }
    if let Some(beta) = casscf.dynamic_weights_beta {
        return Err(Error::unsupported(format!(
            "the {step} step takes one root's cubic or a state average's at fixed weights, not \
             [casscf] dynamic_weights_beta = {beta}'s"
        )));
    }
    let weights = resolved(&casscf.weights, r, None)?;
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
