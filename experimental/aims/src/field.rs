//! A classical light pulse, `ε(t) = amplitude × envelope(t) × cos(ω (t − centre) + phase)`,
//! in atomic units: a scalar, whatever multiplies it (a dipole matrix) the caller's.

use std::f64::consts::PI;

/// The pulse's slow factor, between 0 and 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Envelope {
    /// 1 at every time.
    Constant,
    /// `sin²(π (t − centre + duration/2) / duration)` for `duration` about the
    /// pulse's centre, where it is 1, and 0 outside.
    SinSquared {
        /// The time from the pulse's first zero to its last.
        duration: f64,
    },
}

/// A pulse of one colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    /// The field strength at the envelope's top.
    pub amplitude: f64,
    /// The slow factor.
    pub envelope: Envelope,
    /// The carrier's angular frequency; 0 is a static field.
    pub omega: f64,
    /// The time the carrier's phase is counted from, and the middle of a
    /// [`Envelope::SinSquared`].
    pub centre: f64,
    /// The carrier's phase at `centre`, in radians.
    pub phase: f64,
}

impl Pulse {
    /// `ε(t)`.
    pub fn at(&self, t: f64) -> f64 {
        let t = t - self.centre;
        let envelope = match self.envelope {
            Envelope::Constant => 1.0,
            // sin²(π (t + D/2) / D) = cos²(π t / D).
            Envelope::SinSquared { duration } if t.abs() < 0.5 * duration => {
                (PI * t / duration).cos().powi(2)
            }
            Envelope::SinSquared { .. } => 0.0,
        };
        self.amplitude * envelope * (self.omega * t + self.phase).cos()
    }

    /// Refuses, saying why, a number that is not finite or a duration that is
    /// not positive.
    pub(crate) fn check(&self) -> Result<(), String> {
        let numbers = [
            ("amplitude", self.amplitude),
            ("omega", self.omega),
            ("centre", self.centre),
            ("phase", self.phase),
        ];
        if let Some((name, x)) = numbers.iter().find(|(_, x)| !x.is_finite()) {
            return Err(format!("the pulse's {name} is {x}"));
        }
        match self.envelope {
            Envelope::SinSquared { duration } if !(duration.is_finite() && duration > 0.0) => {
                Err(format!("the pulse's duration is {duration}, not positive"))
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// By hand, bar 1e-15 (rounding): the carrier `cos(π/60 (t − 100) + π/3)`
    /// is ½ at the centre, 0 at 110 and √3/2 at 90; the envelope over 40 is 1,
    /// ½ and ½ there, and 0 from 80 down and from 120 up, where the constant
    /// one still runs.
    #[test]
    fn a_pulse_is_its_formula() {
        let sin2 = Pulse {
            amplitude: 2.0,
            envelope: Envelope::SinSquared { duration: 40.0 },
            omega: PI / 60.0,
            centre: 100.0,
            phase: PI / 3.0,
        };
        let constant = Pulse {
            envelope: Envelope::Constant,
            ..sin2
        };
        let root3 = 3.0_f64.sqrt();
        for (t, s, c) in [
            (100.0, 1.0, 1.0),
            (110.0, 0.0, 0.0),
            (90.0, 0.5 * root3, root3),
            (80.0, 0.0, 2.0),
            (120.0, 0.0, -1.0),
            (160.0, 0.0, -1.0),
        ] {
            assert!((sin2.at(t) - s).abs() < 1e-15, "{t}: {}", sin2.at(t));
            assert!(
                (constant.at(t) - c).abs() < 1e-15,
                "{t}: {}",
                constant.at(t)
            );
        }
    }
}
