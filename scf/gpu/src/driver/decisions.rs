//! The loop's host decisions that are functions of numbers alone.
//!
//! A follow's largest rotation, TRAH's trust radius after an accepted
//! trial, and the failure at `[scf] max_iterations`.

use fb_core::error_handling::Error;
use fb_orbital_opt::trah::{Scaled, updated};

use crate::Options;

/// A follow's largest rotation, radians: the line search doubles a step
/// that lowered the energy while it stays at or under it. At π/2 along x
/// the occupied orbital it moves is the virtual one, and past it the
/// rotation turns back.
pub(super) const MAX_FOLLOW_ROTATION: f64 = std::f64::consts::FRAC_PI_2;

/// TRAH's trust radius after an accepted trial `step` from `radius`
/// whose energy changed by `change`: [`updated`] by the ratio to the
/// model's `4 q` (the energy's model is `E_ref + 4 q(κ)`), unless the
/// model's change is within `noise`, the pass's rounding of the energy
/// ([`rise_bar`]), where the radius stays. There the actual change is
/// that rounding and the ratio says nothing of the model: read anyway, a
/// ratio of −0.000 took water's radius in cc-pVDZ from 1 to 6.5e-9 at
/// `|e|` 5e-9, and the next step was the radius's (as the
/// CASSCF's was).
pub(super) fn radius_after(radius: f64, step: &Scaled, change: f64, noise: f64) -> f64 {
    let model = 4.0 * step.predicted;
    if model.abs() > noise {
        updated(radius, step, change / model)
    } else {
        radius
    }
}

/// The loop's failure at `[scf] max_iterations`: its last `change` in
/// the energy and residual `norm`, against the tolerances.
pub(super) fn not_converged(options: &Options, iteration: usize, change: f64, norm: f64) -> Error {
    Error::max_iterations_exceeded(format!(
        "scf: not converged in {iteration} iterations (|dE| = {:.3e} against \
         {:.1e}, |e| = {norm:.3e} against {:.1e})",
        change.abs(),
        options.energy_tolerance,
        options.commutator_tolerance
    ))
}

#[cfg(test)]
mod tests {
    use fb_orbital_opt::gdm::rise_bar;

    use super::*;

    /// The check of `docs/rules/core.md`'s TRAH row's radius: a
    /// trial whose model change is within the energy's rounding leaves
    /// the radius, whatever its actual change; past it the ratio moves
    /// the radius as [`updated`] does. Water's numbers from a traced
    /// run: at E −76 in 24 AOs the rounding is 4.1e-13.
    #[test]
    fn a_trial_within_the_energys_rounding_leaves_the_radius() {
        let noise = rise_bar(24, -76.026_751_140_543);
        let tiny = Scaled {
            t: 1.0,
            length: 9.288e-9,
            predicted: -1.914e-16 / 4.0,
        };
        for change in [0.0, 7.105e-14, -1.137e-13] {
            assert_eq!(radius_after(1.0, &tiny, change, noise), 1.0, "{change}");
        }
        let large = Scaled {
            t: 1.0,
            length: 1e-3,
            predicted: -1e-6 / 4.0,
        };
        assert_eq!(
            radius_after(0.5, &large, 1e-7, noise),
            updated(0.5, &large, -0.1)
        );
        assert_eq!(
            radius_after(0.5, &large, -1e-6, noise),
            updated(0.5, &large, 1.0)
        );
        assert!(
            radius_after(0.5, &large, 1e-7, noise) < 0.5,
            "a poor ratio shrinks it"
        );
    }
}
