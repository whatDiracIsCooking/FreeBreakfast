//! `nevpt2_cubic_response`'s SC refusal (the step's doc, stage 5), in a
//! module of its own beside the body, which would pass its length's cap
//! with it.

use fb_core::error_handling::{Error, Status};
use fb_mcscf::nevpt2::sc_hvp::{EmptyReport, POPULATED};

use super::Nevpt2CubicResponseStep;
use crate::bus::MainBus;

/// SC's refusal of every coordinate whose population of a perturber empty
/// by symmetry is past [`POPULATED`] of the coordinates' largest
/// population scale (`docs/nevpt2_cubic.md`, "Where there is no cubic"),
/// `reports` one a coordinate, each named by its index in `[hessian]
/// coordinates` where `keyed`, else by its Cartesian.
pub(super) fn refusal(reports: &[EmptyReport], keyed: bool) -> Status {
    let scale = reports.iter().fold(0.0_f64, |s, r| s.max(r.scale));
    #[allow(clippy::disallowed_methods, reason = "the refused coordinates' names")]
    let refused: Vec<String> = (reports.iter().enumerate())
        .filter(|(_, r)| scale > 0.0 && r.population > POPULATED * scale)
        .map(|(i, r)| {
            let name = match keyed {
                true => format!("coordinate {i}"),
                false => format!("atom {}'s {}", i / 3, ["x", "y", "z"][i % 3]),
            };
            format!("{name} ({:.3e} of {scale:.3e})", r.population)
        })
        .collect();
    match refused.is_empty() {
        true => Ok(()),
        false => Err(Error::numerical(format!(
            "{}: under SC, {} populate a perturber empty by symmetry, where the energy has no \
             third derivative: at a symmetric geometry use PC",
            <Nevpt2CubicResponseStep as fb_core_gpu::flow::Step<MainBus>>::NAME,
            refused.join(", ")
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A direction's report of `population` at the scale `scale`.
    fn report(population: f64, scale: f64) -> EmptyReport {
        EmptyReport {
            population,
            scale,
            ..EmptyReport::default()
        }
    }

    /// Three Cartesians that leave a symmetry plane populate the empty
    /// perturbers, the six others leave them at round-off: every refused one is
    /// named, by its Cartesian or by its index under `[hessian]
    /// coordinates`, and none in the plane is; nothing populated is no
    /// refusal.
    #[test]
    fn every_coordinate_that_populates_an_empty_perturber_is_named() {
        #[allow(clippy::disallowed_methods, reason = "a test's planted reports")]
        let reports: Vec<EmptyReport> = (0..9)
            .map(|x| match x % 3 {
                0 => report(3e-3, 0.4),
                _ => report(1e-16, 0.4),
            })
            .collect();
        let cartesian = refusal(&reports, false).unwrap_err().to_string();
        let keyed = refusal(&reports, true).unwrap_err().to_string();
        for (x, out) in [(0, true), (1, false), (2, false), (3, true), (6, true)] {
            let name = format!("atom {}'s {} (", x / 3, ["x", "y", "z"][x % 3]);
            assert_eq!(cartesian.contains(&name), out, "{name}: {cartesian}");
            assert_eq!(keyed.contains(&format!("coordinate {x} (")), out, "{keyed}");
        }
        assert!(cartesian.contains("nevpt2_cubic_response") && cartesian.contains("use PC"));
        assert!(refusal(&[report(1e-12, 0.4), report(0.0, 0.0)], false).is_ok());
    }
}
