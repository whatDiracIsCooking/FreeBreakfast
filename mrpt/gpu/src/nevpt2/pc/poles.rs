//! Keeps a walk's denominators and refuses its poles.

use fb_core::error_handling::{Error, Status};

use super::NOISE;
use crate::class::Class;

/// A class's denominators `λ_k + Δ_t` over its walk, the C++'s
/// `PcDenominators`: the one nearest zero and the largest amplitude, each
/// `(λ + Δ, g)`, the largest `|λ + Δ|`, and in the uniform walk the
/// round-off level `100 ε √(n d)` of a numerator, relative to its tuple's
/// largest, at or below which a mode is skipped.
pub(crate) struct Poles {
    nearest: (f64, f64),
    strongest: (f64, f64),
    largest: f64,
    dead: Option<f64>,
}

impl Poles {
    /// A state's own walk's: every mode counts.
    pub(crate) fn new() -> Self {
        Self {
            nearest: (f64::INFINITY, 0.0),
            strongest: (0.0, 0.0),
            largest: 0.0,
            dead: None,
        }
    }

    /// The uniform walk's over a span of `dim` (the module's "The uniform
    /// solve"): a mode whose numerators are at round-off is skipped.
    pub(in crate::nevpt2) fn uniform(dim: usize) -> Self {
        Self {
            dead: Some(NOISE * f64::EPSILON * (dim as f64).sqrt()),
            ..Self::new()
        }
    }

    /// Whether a mode of numerator `y`, and `partner` its exchange
    /// partner's where the class pairs, counts in a tuple whose largest
    /// numerator is `scale`: always but in the uniform walk, where both at
    /// round-off of `scale` make it carry nothing.
    pub(in crate::nevpt2) fn live(&self, y: f64, partner: Option<f64>, scale: f64) -> bool {
        self.dead.is_none_or(|dead| {
            let floor = dead * scale;
            y.abs() > floor || partner.is_some_and(|p| p.abs() > floor) || y.is_nan()
        })
    }

    /// The smallest `|λ + Δ|` added, infinite with none, NaN where one
    /// was NaN.
    pub(in crate::nevpt2) fn nearest(&self) -> f64 {
        self.nearest.0.abs()
    }

    /// One mode of one tuple: its denominator and its amplitude, a NaN
    /// taken as the nearest and the strongest, so it is refused.
    pub(in crate::nevpt2) fn add(&mut self, den: f64, g: f64) {
        if den.is_nan() || den.abs() < self.nearest.0.abs() {
            self.nearest = (den, g);
        }
        if g.is_nan() || g.abs() > self.strongest.1.abs() {
            self.strongest = (den, g);
        }
        self.largest = self.largest.max(den.abs());
    }

    /// The round-off level of a numerator in the uniform walk, `None` in
    /// every other.
    pub(in crate::nevpt2) fn dead(&self) -> Option<f64> {
        self.dead
    }

    /// A batch's poles formed on the device, [`fb_ci::srsi::finish`]'s
    /// fields: its nearest and its strongest `(λ + Δ, g)` and its largest
    /// `|λ + Δ|`, taken as [`Poles::add`] takes a mode's.
    pub(in crate::nevpt2) fn merge(
        &mut self,
        nearest: (f64, f64),
        strongest: (f64, f64),
        largest: f64,
    ) {
        if nearest.0.is_nan() || nearest.0.abs() < self.nearest.0.abs() {
            self.nearest = nearest;
        }
        if strongest.1.is_nan() || strongest.1.abs() > self.strongest.1.abs() {
            self.strongest = strongest;
        }
        self.largest = self.largest.max(largest);
    }

    /// The smallest `|λ + Δ|`, the largest `|g|` and the largest `|λ + Δ|`.
    #[cfg(test)]
    pub(in crate::nevpt2) fn bounds(&self) -> (f64, f64, f64) {
        (self.nearest.0.abs(), self.strongest.1.abs(), self.largest)
    }

    /// The C++'s `pc_intruder_check` over a basis of `d`: a denominator at
    /// round-off, at most `100 ε √d` of the largest, or an amplitude past
    /// 1 in magnitude, is `Numerical` naming the class.
    pub(crate) fn check(&self, class: Class, d: usize) -> Status {
        let floor = NOISE * f64::EPSILON * (d as f64).sqrt() * self.largest;
        let (den, g) = self.nearest;
        if den.is_nan() || den.abs() <= floor {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: a denominator λ + Δ = {den:.3e} is at round-off (at most \
                 {floor:.3e}, 100 ε √d of its largest), amplitude {g:.3e}"
            )));
        }
        let (den, g) = self.strongest;
        if g.is_nan() || g.abs() > 1.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: an intruder, amplitude y / (λ + Δ) = {g:.3e} at λ + Δ = \
                 {den:.3e}, beyond 1"
            )));
        }
        Ok(())
    }
}
