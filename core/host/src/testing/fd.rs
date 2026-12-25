//! Richardson's ladder over a central difference of second order: its
//! value, its error bar and the check that its spreads shrink at the
//! stencil's order.
//!
//! A difference `D(s)` of derivative order `p` is taken at `s = h`, `2h`
//! and `4h`, each element's evaluations off by at most its rounding `σ`,
//! so `D(s)`'s rounding is `σ / sᵖ` times the stencil's weights.
//! `R(s) = (4 D(s) − D(2s)) / 3` cancels the `s²` term; its bar is
//! `|R(h) − R(2h)|`, the next term's size, plus R(h)'s rounding
//! `(4 + 2⁻ᵖ) / 3 · σ / hᵖ`. The ratio `(D(2h) − D(4h)) / (D(h) − D(2h))`
//! is 4 while the `s²` term leads; it is read only where the spread
//! `D(h) − D(2h)` is past [`RESOLVED`] times its rounding
//! `(1 + 2⁻ᵖ) σ / hᵖ`.

#![forbid(unsafe_code)]

use std::ops::Range;

use contracts::debug_requires;

use crate::{eq, le, lt};

/// How far past its rounding a spread must be for its ratio to be read.
pub const RESOLVED: f64 = 10.0;

/// `(4 fine − coarse) / 3`: the difference at `s` with the one at `2s`
/// extrapolated past its `s²` term.
#[must_use]
pub fn extrapolated(fine: f64, coarse: f64) -> f64 {
    (4.0 * fine - coarse) / 3.0
}

/// The differences `D(h)`, `D(2h)` and `D(4h)` of one length, the
/// smallest step `h`, the derivative's order `p`, and each element's
/// rounding, element `e`'s `sigma[e % sigma.len()]`.
#[derive(Clone, Copy, Debug)]
pub struct Ladder<'a> {
    /// `D(h)`, `D(2h)` and `D(4h)`.
    pub d: [&'a [f64]; 3],
    /// The smallest step.
    pub h: f64,
    /// The derivative's order `p`.
    pub derivative: i32,
    /// One evaluation's rounding bound, repeated over the elements.
    pub sigma: &'a [f64],
}

/// What [`Ladder::ratios`] read: the elements it resolved, the ratio
/// farthest from the window's centre among them, and the largest spread
/// over its rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ratios {
    /// The elements whose ratio was read.
    pub resolved: usize,
    /// The read ratio farthest from the centre, the centre if none.
    pub worst: f64,
    /// The largest `|D(h) − D(2h)|` over its rounding.
    pub visibility: f64,
}

impl Ladder<'_> {
    /// `weight σ_e / hᵖ`, in that order.
    fn rounding(&self, e: usize, weight: f64) -> f64 {
        weight * self.sigma[e % self.sigma.len()] / self.h.powi(self.derivative)
    }

    /// `2⁻ᵖ`.
    fn half(&self) -> f64 {
        0.5_f64.powi(self.derivative)
    }

    /// R(h) and its bar, each element.
    #[must_use]
    #[debug_requires(
        eq!(self.d[0].len(), self.d[1].len()) && eq!(self.d[1].len(), self.d[2].len()),
        "the rungs are one length"
    )]
    #[debug_requires(lt!(0, self.sigma.len()), "sigma is not empty")]
    pub fn richardson(&self) -> (Vec<f64>, Vec<f64>) {
        let [d1, d2, d4] = self.d;
        let weight = (4.0 + self.half()) / 3.0;
        (0..d1.len())
            .map(|e| {
                let r1 = extrapolated(d1[e], d2[e]);
                let r2 = extrapolated(d2[e], d4[e]);
                (r1, (r1 - r2).abs() + self.rounding(e, weight))
            })
            .unzip()
    }

    /// The ratios of the elements `e` with `e % sigma.len()` in
    /// `components` whose rounding is positive and spread resolved,
    /// against `window`, its centre and its tolerance.
    ///
    /// # Errors
    ///
    /// The first ratio off the centre by more than the tolerance, naming
    /// its element, or no element resolved.
    #[debug_requires(
        eq!(self.d[0].len(), self.d[1].len()) && eq!(self.d[1].len(), self.d[2].len()),
        "the rungs are one length"
    )]
    #[debug_requires(lt!(0, self.sigma.len()), "sigma is not empty")]
    #[debug_requires(le!(components.end, self.sigma.len()), "components are sigma's")]
    pub fn ratios(
        &self,
        components: Range<usize>,
        (centre, tolerance): (f64, f64),
    ) -> Result<Ratios, String> {
        let [d1, d2, d4] = self.d;
        let weight = 1.0 + self.half();
        let mut out = Ratios {
            resolved: 0,
            worst: centre,
            visibility: 0.0,
        };
        let len = self.sigma.len();
        for e in (0..d1.len()).filter(|e| components.contains(&(e % len))) {
            let (s1, s2) = (d1[e] - d2[e], d2[e] - d4[e]);
            let noise = self.rounding(e, weight);
            if noise > 0.0 {
                out.visibility = out.visibility.max(s1.abs() / noise);
            }
            if s1.abs() <= RESOLVED * noise || noise == 0.0 {
                continue;
            }
            out.resolved += 1;
            let ratio = s2 / s1;
            if (ratio - centre).abs() > (out.worst - centre).abs() {
                out.worst = ratio;
            }
            if (ratio - centre).abs() > tolerance {
                return Err(format!(
                    "element {e}: the ladder's ratio is {ratio} (spreads {s1:e}, {s2:e}, \
                     rounding {noise:e})"
                ));
            }
        }
        match out.resolved {
            0 => Err(format!(
                "no element's spread is past {RESOLVED} times its rounding"
            )),
            _ => Ok(out),
        }
    }
}

#[cfg(test)]
mod tests;
