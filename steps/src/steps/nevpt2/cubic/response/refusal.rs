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
/// `reports` a coordinate's kets each, one at one root and a QD state's
/// every root, a ket's scale its own; each coordinate named by its index
/// in `[hessian] coordinates` where `keyed`, else by its Cartesian, at the
/// ket that populates the most of its scale.
pub(super) fn refusal<'r>(
    reports: impl Iterator<Item = &'r [EmptyReport]> + Clone,
    keyed: bool,
) -> Status {
    let kets = reports.clone().map(<[_]>::len).max().unwrap_or(0);
    #[allow(clippy::disallowed_methods, reason = "a scale a root")]
    let scales: Vec<f64> = (0..kets)
        .map(|k| (reports.clone().filter_map(|r| r.get(k))).fold(0.0_f64, |s, r| s.max(r.scale)))
        .collect();
    #[allow(clippy::disallowed_methods, reason = "the refused coordinates' names")]
    let refused: Vec<String> = (reports.enumerate())
        .filter_map(|(i, r)| {
            (r.iter().zip(&scales))
                .filter(|(r, scale)| **scale > 0.0 && r.population > POPULATED * **scale)
                .max_by(|a, b| (a.0.population / a.1).total_cmp(&(b.0.population / b.1)))
                .map(|(r, scale)| (i, r.population, scale))
        })
        .map(|(i, population, scale)| {
            let name = match keyed {
                true => format!("coordinate {i}"),
                false => format!("atom {}'s {}", i / 3, ["x", "y", "z"][i % 3]),
            };
            format!("{name} ({population:.3e} of {scale:.3e})")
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
        let one = || reports.iter().map(std::slice::from_ref);
        let cartesian = refusal(one(), false).unwrap_err().to_string();
        let keyed = refusal(one(), true).unwrap_err().to_string();
        for (x, out) in [(0, true), (1, false), (2, false), (3, true), (6, true)] {
            let name = format!("atom {}'s {} (", x / 3, ["x", "y", "z"][x % 3]);
            assert_eq!(cartesian.contains(&name), out, "{name}: {cartesian}");
            assert_eq!(keyed.contains(&format!("coordinate {x} (")), out, "{keyed}");
        }
        assert!(cartesian.contains("nevpt2_cubic_response") && cartesian.contains("use PC"));
        let clean = [report(1e-12, 0.4), report(0.0, 0.0)];
        assert!(refusal(clean.iter().map(std::slice::from_ref), false).is_ok());
    }

    /// A QD state's coordinate is refused at any one root's ket, against
    /// that root's own scale.
    #[test]
    fn a_coordinate_is_refused_at_any_ket_against_its_own_scale() {
        let coordinates = [
            [report(1e-13, 0.4), report(1e-16, 1e-3)],
            [report(1e-13, 0.4), report(1e-4, 1e-3)],
        ];
        let error = refusal(coordinates.iter().map(|r| &r[..]), false).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("atom 0's y (1.000e-4 of 1.000e-3)"), "{text}");
        assert!(!text.contains("atom 0's x"), "{text}");
    }
}
