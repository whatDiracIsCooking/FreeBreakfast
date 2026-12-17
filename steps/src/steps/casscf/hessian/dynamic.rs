//! What dynamic weights add to `DfHessian<Casscf>` (`docs/casscf_hessian.md`,
//! "Dynamic weights", "What it holds"), the step's part: the walk's cap
//! ([`walks`]), the converged weights' refusals ([`refused`]) and the
//! weights the combination takes ([`weights`]); the fold of each root's
//! one-hot stacks into the average's and the mix v's, the combination's
//! E_s^(x) + V_nn^x and W′ term and the mix's RDMs are
//! `fb_mcscf::df_hessian`'s (`fold_run`, `combine`, `mix_rdms`, #3685).
//! Every root's stacks are held where the host cap holds them, and past it
//! one root's, the walk taking the roots one at a time.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::Step;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::zvector::rotating_pairs;

use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;

// A converged weight under it is refused (`docs/casscf_hessian.md`,
// "Dynamic weights"): A's CI rows for root r scale with w_r, so its CP
// columns' error at a residual τ grows as τ / w_r, and past it the bound
// on the response tolerance no longer holds the Hessian's bar. One floor,
// the NEVPT2 Hessian's too.
use fb_mcscf::nevpt2::hessian_tangents::WEIGHT_FLOOR;

/// Whether the dynamically weighted stacks walk a root at a time: `false`
/// where every root's, `roots` times `one`, and the `kept` per-root
/// scalars fit `cap` bytes, `true` where one root's and the scalars do
/// (`docs/casscf_hessian.md`, "What it holds"), `one` and `kept` in
/// doubles.
///
/// # Errors
/// `Unsupported` where one root's stacks and the scalars pass `cap`,
/// naming their doubles and the cap.
pub(super) fn walks((one, kept): (usize, usize), roots: usize, cap: u64) -> Result<bool> {
    let fits = |len: usize| {
        len.checked_mul(size_of::<f64>())
            .is_some_and(|bytes| bytes as u64 <= cap)
    };
    let every = one.checked_mul(roots).and_then(|all| all.checked_add(kept));
    if every.is_some_and(fits) {
        return Ok(false);
    }
    match one.checked_add(kept) {
        Some(walked) if fits(walked) => Ok(true),
        walked => Err(Error::unsupported(format!(
            "the {} step: with [casscf] dynamic_weights_beta one root's derivative stacks \
             and the roots' scalars, {} doubles, pass the host cap's {cap} bytes, walked a \
             root at a time",
            DfHessian::<Casscf>::NAME,
            walked.unwrap_or(usize::MAX)
        ))),
    }
}

/// The dynamic weights `fb_mcscf::df_hessian::combine` takes for its W′
/// term: `[casscf]`'s, or none in the control with the corrections off
/// (a test build's).
///
/// # Errors
/// The weights' read.
pub(super) fn weights(shared: &Shared) -> Result<Option<DynamicWeights>> {
    let dw = shared.options::<CasscfStep>().dynamic_weights()?;
    Ok(dw.filter(|_| !super::corrections_off()))
}

/// The converged dynamic `weights` at `beta`, before any device work: each
/// at or over [`WEIGHT_FLOOR`], and no two alike.
///
/// # Errors
/// `Numerical` naming the first root under the floor, its weight and β.
/// `Unsupported` where two weights agree, by design, naming the pair:
/// every pair rotates at dynamic weights, and the fixed weights'
/// eliminated term (#3299) is root I's at e_I, not the mix v's with the W′
/// and W″ corrections, for which no derivation exists.
pub(super) fn refused(weights: &[f64], beta: f64) -> Status {
    if let Some(r) = weights.iter().position(|&w| w < WEIGHT_FLOOR) {
        return Err(Error::numerical(format!(
            "the {} step: root {r}'s converged weight {:.3e} at [casscf] \
             dynamic_weights_beta = {beta} is under the floor {WEIGHT_FLOOR:e}: its CP \
             columns' error grows as the response tolerance over the weight",
            DfHessian::<Casscf>::NAME,
            weights[r]
        )));
    }
    if let Some(((p, q), _)) = (0..weights.len())
        .flat_map(|p| (p + 1..weights.len()).map(move |q| (p, q)))
        .zip(rotating_pairs(weights))
        .find(|(_, rotates)| !rotates)
    {
        return Err(Error::unsupported(format!(
            "the {} step: the converged dynamic weights {weights:?} weigh roots {p} and {q} \
             alike: an eliminated pair at dynamic weights has no derived Hessian term, \
             and is refused by design",
            DfHessian::<Casscf>::NAME
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{WEIGHT_FLOOR, refused, walks};

    /// A converged weight under the floor is refused `Numerical`, naming
    /// the root and β; one over it, and distinct, is not.
    #[test]
    fn a_weight_under_the_floor_is_refused_naming_the_root_and_beta() {
        refused(&[1.0 - 2.0 * WEIGHT_FLOOR, 2.0 * WEIGHT_FLOOR], 10.0).expect("over the floor");
        let error = refused(&[1.0 - WEIGHT_FLOOR / 2.0, WEIGHT_FLOOR / 2.0], 10.0)
            .expect_err("under the floor");
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
        assert!(
            error.message.contains("root 1's")
                && error.message.contains("dynamic_weights_beta = 10"),
            "{error}"
        );
    }

    /// Two converged weights that agree are refused `Unsupported`, naming
    /// the pair; three distinct ones are not.
    #[test]
    fn two_weights_alike_are_refused_naming_the_pair() {
        refused(&[0.5, 0.3, 0.2], 3.0).expect("distinct");
        let error = refused(&[0.4, 0.2, 0.4], 3.0).expect_err("alike");
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(error.message.contains("roots 0 and 2"), "{error}");
    }

    /// Every root's stacks where the cap holds them, one root's walked
    /// where it holds those alone, and past that refused `Unsupported`.
    #[test]
    fn the_stacks_walk_a_root_at_a_time_past_the_cap() {
        let (one, kept, roots) = (1000, 40, 2);
        let bytes = |len: usize| (len * size_of::<f64>()) as u64;
        assert!(!walks((one, kept), roots, bytes(roots * one + kept)).unwrap());
        assert!(walks((one, kept), roots, bytes(roots * one + kept) - 1).unwrap());
        assert!(walks((one, kept), roots, bytes(one + kept)).unwrap());
        let error = walks((one, kept), roots, bytes(one + kept) - 1).expect_err("past the cap");
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    }
}
