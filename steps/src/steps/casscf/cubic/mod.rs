//! The DF-CASSCF cubic after the Hessian (`docs/casscf_cubic.md`,
//! "Steps"), each step the wrapper of its body in
//! [`fb_mcscf::df_cubic`]: `DfCubic<Casscf>` ([`df_cubic`]), the group
//! k = 3 at the root's density, `casscf_cubic_response`
//! ([`response`]), z^x and the groups k = 2, 1 and 0 of one root, and
//! `Cubic<Casscf>` ([`sum`]), their sum, its checks and its normal-mode
//! constants. One root's, or a state average's root at fixed weights or
//! at dynamic ones ([`Average`]); at dynamic weights `df_cubic` and
//! `casscf_cubic_response` give root I's term T_I = D_xyz E_I + Σ_r w_r
//! a_{r,xyz} (`docs/casscf_cubic.md`, "Dynamic weights"), at the mix's z
//! and the Woodbury step's z^x, `casscf_cubic_roots` ([`roots`]) each
//! root's D_xyz E_s and scalars, and `cubic` eq. dw's sum.

pub(crate) mod df_cubic;
pub(crate) mod response;
pub(crate) mod roots;
pub(crate) mod sum;

use fb_core::error_handling::{Error, Result};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;

use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::root;
use crate::steps::casscf::hessian::{dynamic_refused, layout_weights};
use crate::steps::hessian::df::DfHessianOutput;

/// A state average's root the cubic's steps take: the weights and root I,
/// and with `[casscf] dynamic_weights_beta` its weights' function.
#[derive(Clone)]
pub(crate) struct Average {
    pub(crate) weights: Vec<f64>,
    pub(crate) root: usize,
    pub(crate) dynamic: Option<DynamicWeights>,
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
/// default, `1 / nroots` each. With dynamic weights the `converged` ones,
/// the CASSCF's, where a step's `compute` has them, else the layout's
/// ([`layout_weights`]), at which every pair rotates as it does at the
/// converged ones.
///
/// # Errors
/// The weights' own refusal ([`resolved`]) and β's; with dynamic weights
/// the Hessian's refusals of the converged ones ([`dynamic_refused`]):
/// `Numerical` for a weight under the floor, naming the root and β, and
/// `Unsupported` for two alike, naming the pair.
pub(crate) fn average(shared: &Shared, converged: Option<&[f64]>) -> Result<Option<Average>> {
    let casscf = shared.options::<CasscfStep>();
    let r = casscf.nroots;
    if r == 1 {
        return Ok(None);
    }
    let root = root(&shared.config);
    let Some(dynamic) = casscf.dynamic_weights()? else {
        let weights = resolved(&casscf.weights, r, None)?;
        return Ok(Some(Average {
            weights,
            root,
            dynamic: None,
        }));
    };
    let weights = match converged {
        Some(weights) => {
            dynamic_refused(weights, dynamic.beta())?;
            weights.to_vec()
        }
        None => layout_weights(shared)?.0,
    };
    Ok(Some(Average {
        weights,
        root,
        dynamic: Some(dynamic),
    }))
}

/// F^\[I^(x)\] at root I's one-hot weights, `len` doubles: the Hessian's
/// own at fixed weights, at dynamic ones root I's among every root's
/// stacks, the Hessian's own being the mix v's.
///
/// # Errors
/// `Unsupported` at dynamic weights where `DfHessian<Casscf>` walked the
/// roots one at a time past the host cap, which keeps no root's own,
/// naming the step `step`.
pub(crate) fn root_fock<'a>(
    hessian: &'a DfHessianOutput,
    average: &Average,
    len: usize,
    step: &str,
) -> Result<&'a [f64]> {
    if average.dynamic.is_none() {
        return Ok(&hessian.fock()[..len]);
    }
    let every = hessian.roots()[0];
    if every.is_empty() {
        return Err(Error::unsupported(format!(
            "the {step} step at dynamic weights reads root {}'s own F^[x], which df_hessian \
             keeps for no root where it walked the roots one at a time past the host cap",
            average.root
        )));
    }
    let one = every.len() / average.weights.len();
    Ok(&every[average.root * one..][..len])
}

/// A state average's plan with no `casscf_response`, which
/// `DfHessian<Casscf>` requests past one root: the step `step` reads its z.
pub(crate) fn no_z(step: &str) -> Error {
    Error::config(format!(
        "the {step} step at a state average reads casscf_response's z, which the plan does not \
         hold"
    ))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use fb_core::error_handling::ErrorKind;
    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::Bus;

    use super::average;
    use crate::{Config, MainBus};

    /// The cubic's steps refuse the converged dynamic weights as the
    /// Hessian does, before any device work: two that agree
    /// `Unsupported`, naming the pair, and one under the floor
    /// `Numerical`, naming the root.
    #[test]
    fn the_cubics_converged_dynamic_weights_are_refused_as_the_hessians() {
        let text = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 2\nnelecas = 2\n\
                    nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n";
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
        let config = Config::parse(text, &examples).expect("the config parses");
        let bus = MainBus::setup(config, Backing::Dry).expect("setup");
        let shared = bus.shared();
        let distinct = average(shared, Some(&[0.6, 0.4])).expect("distinct weights");
        assert!(distinct.is_some_and(|a| a.dynamic.is_some()));
        let alike = average(shared, Some(&[0.5, 0.5])).err().expect("two alike");
        println!("{alike}");
        assert_eq!(alike.kind, ErrorKind::Unsupported, "{alike}");
        assert!(alike.message.contains("roots 0 and 1"), "{alike}");
        let under = average(shared, Some(&[1.0, 0.0]))
            .err()
            .expect("under the floor");
        println!("{under}");
        assert_eq!(under.kind, ErrorKind::Numerical, "{under}");
        assert!(under.message.contains("root 1's"), "{under}");
    }
}
