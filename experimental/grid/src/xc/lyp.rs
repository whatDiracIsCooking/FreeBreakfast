//! Lee-Yang-Parr correlation, closed-shell and, for two spin densities
//! ("Two spin densities", below), spin-polarised: a function of `ρ` and
//! `σ = |∇ρ|²`, returning `e`, `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` in
//! closed form, zeros at `ρ <= 0` ([`crate::xc`]). `σ` is a squared
//! gradient, so never negative.
//!
//! The constants are libxc 7.0.0's (`gga_c_lyp.c`, `GGA_C_LYP`,
//! `a = 0.04918`, `b = 0.132`, `c = 0.2533`, `d = 0.349`), so its values are
//! met to rounding (`tests/xc_b3lyp.rs`, `tests/xc_spin_b3lyp.rs`).
//!
//! **The closed-shell form.** libxc's `gga_c_lyp.mpl` is Miehlich's form of
//! LYP, the Laplacian integrated away by parts, for two spin densities. In
//!
//! `r = ρ^{−1/3}`,  `h = 1/(1 + d r)`,  `E = exp(−c r)`,  `δ = c r + d r h`,
//!
//! and `C_F = (3/10) (3π²)^{2/3}`, put `ρ_α = ρ_β = ρ/2` and
//! `∇ρ_α = ∇ρ_β = ∇ρ/2` there. Its terms in `X = σ / ρ^{8/3}` are
//! `(1 + 7δ)/72`, `(45 − δ)/144`, `(δ − 11)/144` and `−15/72`, whose sum is
//! `(3 + 7δ)/72`, and its kinetic term is `−C_F`, so
//!
//! `e = −a ρ h (1 + b C_F E) + (a b / 72) σ r⁵ E h (3 + 7δ)`,
//!
//! where `ρ X = σ r⁵`: linear in `σ`, and at `σ = 0` the local
//! Colle-Salvetti part `−a ρ h (1 + b C_F E)` to the bit.
//!
//! **The partials.** `ρ ∂/∂ρ = −(1/3) r d/dr`, and with `τ = d r h`
//! (`= 1 − h`), `r h' = −τ h`, `r E' = −c r E`, so `r (E h)' = −δ E h`, and
//! `r δ' = c r + τ h = δ − τ²`. Then
//!
//! `vrho = −a h [1 + τ/3 + b C_F E (1 + δ/3)]
//!         − (a b / 216) σ r⁸ E h [(5 − δ)(3 + 7δ) + 7 (δ − τ²)]`,
//! `vsigma = (a b / 72) r⁵ E h (3 + 7δ)`.
//!
//! The two parts of `e` have opposite signs, so `e` crosses zero as `σ`
//! grows, at a reduced gradient `s` of 2.4 at `ρ = 1e3`, 1.9 at `ρ = 1` and
//! 8.4 at `ρ = 1e-4`.
//!
//! **Far from the nuclei** every value is finite at every `ρ > 0` and
//! `σ >= 0`: `r` is at most 6e107, and `E` underflows to 0 at
//! `c r ≈ 745` (`ρ ≈ 4e-11`), long before `r⁵` or `r⁸` overflows. Past it the
//! gradient terms are returned as 0, and so is `vsigma`: `r⁵ E` is there
//! below 1e-305. `vsigma`'s σ → 0 limit is its value at every `σ`.
//!
//! **The second partials.** `v2sigma2 = 0`, `e` being linear in `σ`. With
//! `r τ' = τ − τ²` as well, `r d/dr` takes `h (1 + τ/3)` to
//! `−(2/3) h τ (1 + τ)` and `E h (1 + δ/3)` to `−E h (2δ + δ² + τ²)/3`, and
//! the gradient term's bracket `S = (5 − δ)(3 + 7δ) + 7 (δ − τ²)` to
//! `S' = (δ − τ²)(39 − 14δ) − 14τ² (1 − τ)`, so
//!
//! `v2rho2 = −(a h/(9ρ)) [ 2τ (1 + τ) + b C_F E (2δ + δ² + τ²) ]
//!         + (a b/648) σ r¹¹ E h [ (8 − δ) S + S' ]`,
//! `v2rhosigma = −(a b/216) r⁸ E h S`.
//!
//! The local part is a sum of like signs. `S` and `(8 − δ) S + S'` are
//! polynomials in `δ` and `τ` that change sign as `r` grows. Past `E`'s
//! underflow the gradient terms are 0, `r¹¹ E` being there below 1e-280.
//!
//! **The third partials.** `v3rhosigma2 = v3sigma3 = 0`. `r d/dr` takes
//! `w = δ − τ²` to `w − 2p`, `p = τ² (1 − τ)`, and `p` to `p (2 − 3τ)`; so it
//! takes `S' = w (39 − 14δ) − 14p` to
//! `S'' = (w − 2p)(39 − 14δ) − 14w² − 14p (2 − 3τ)`, and with
//! `B = (8 − δ) S + S'` and `N = 2δ + δ² + τ²`,
//!
//! `v3rho3 = (2 a h/(27ρ²)) { τ (4 + 3τ − 3τ²)
//!            + b C_F E [ (3 − δ) N/2 + w (1 + δ) + p ] }
//!         − (a b/1944) σ r¹⁴ E h [ (11 − δ) B − w S + (8 − δ) S' + S'' ]`,
//! `v3rho2sigma = (a b/648) r¹¹ E h B`.
//!
//! # Two spin densities
//!
//! With `ρ = ρ_a + ρ_b`, the fractions `u = ρ_a/ρ` and `v = ρ_b/ρ`,
//! `ζ = u − v`, `r`, `h`, `E`, `τ`, `δ` those of `ρ`, and
//!
//! `P = u^{8/3} + v^{8/3}`,  `k = 2^{11/3} b C_F`,  `w = a b r⁵ E h`,
//!
//! Miehlich's form is
//!
//! `e = −a ρ h u v (4 + k E P) + w (A σ_aa + B σ_ab + C σ_bb)`,
//! `A = v² − (u v/9) [1 + 11u − (3 + u) δ]`,
//! `B = [1 + 47ζ² + 28 u v δ]/36`,  `C` = `A` with `u` and `v` exchanged,
//!
//! so `vsigma = w [A, B, C]`. `B` is Miehlich's `4/3 − (u v/9)(47 − 7δ)`,
//! which cancels to a 48th at `ζ = 0`, by `4 u v = 1 − ζ²`: a sum of like
//! signs. `A` and `C` change sign. At `u = v = 1/2`, `4 u v = 1`,
//! `k P/4 = b C_F` and `(A + B + C)/4 = (3 + 7δ)/72`: the closed-shell form.
//!
//! **The partials.** `ρ∂u/∂ρ_a = v` and `ρ∂u/∂ρ_b = −u`, `v` going the other
//! way, so on a function of `ρ`, `u` and `v`
//!
//! `ρ∂/∂ρ_a = R + v Z`,  `ρ∂/∂ρ_b = R − u Z`,
//! `R = ρ∂/∂ρ` at fixed fractions,  `Z = ∂/∂u − ∂/∂v`.
//!
//! `R` takes `h` to `τ h/3`, `E h` to `δ E h/3`, `w` to `(δ − 5) w/3` and `δ`
//! to `−(δ − τ²)/3`; and (`u + v = 1`)
//!
//! `9 Z A = 33u² − 2u − 19 + (3 − 4u − 3u²) δ`,
//! `9 Z B = ζ (47 − 7δ)`,  `Z C = −Z A` with `u` and `v` exchanged.
//!
//! The local part's terms gather into one of like signs and a bracket:
//!
//! `vrho_a = −a h v { 4 (v + u τ/3) + k E [ (v + u δ/3) P + (8/3) u v (u^{5/3} − v^{5/3}) ] }
//!         + (w/ρ) Σ_G σ_G [ (δ − 5) G/3 + R G + v Z G ]`,
//!
//! `G` over `A`, `B`, `C` with their `σ`, and `vrho_b` its exchange.
//!
//! **An empty channel** (`v = 0`) takes no care: every term is a polynomial in
//! the fractions but for the powers `u^{8/3}` and `u^{5/3}`, and is its limit
//! at 0. `e`, `vrho_a` and `vsigma_aa` vanish there, one spin having no
//! correlation in LYP; `vrho_b = −a h (4 + k E) + (w/ρ) σ_aa (4δ − 12)/9`,
//! `vsigma_ab = (4/3) w` and `vsigma_bb = w`. Past `E`'s underflow the
//! gradient terms are 0, as the closed shell's.
//!
//! **The second partials.** `v2sigma2 = 0`, `e` being linear in the `σ`. With
//! `q_a = v`, `q_b = −u` the partials' operators are `R + q_x Z`, and since
//! `Z q_x = −1` and `R` and `Z` commute, on a product `m G` of a function `m`
//! of `ρ` alone, `R m = λ m`,
//!
//! `ρ² ∂²(m G)/∂ρ_x∂ρ_y = m { [λ(λ − 1) + Rλ] G + (2λ − 1) R G + R² G
//!         + (q_x + q_y) [(λ − 1) Z G + R Z G] + q_x q_y Z² G }`.
//!
//! The local part is two such products of `G` without `δ`: `ρ h` by `u v`,
//! `λ = 1 + τ/3`, and `ρ h E` by `u v P`, `λ = 1 + δ/3`, whose first brackets
//! are the closed shell's `2τ (1 + τ)/9` and `(2δ + δ² + τ²)/9`. `u v`'s
//! `Z` is `v − u` and `Z²` is `−2`, and its sums gather into like signs,
//!
//! `aa: −2v [ v (1 − τ/3) + u τ (2 − τ)/9 ]`,
//! `ab: 2u v [ 1 + τ (1 + τ)/9 ] + (u − v)² τ/3`,
//!
//! `bb` being `aa` exchanged. With `Δ = u^{5/3} − v^{5/3}`,
//!
//! `Z (u v P) = (v − u) P + (8/3) u v Δ`,
//! `Z² (u v P) = −2P − (16/3)(u − v) Δ + (40/9) u v (u^{2/3} + v^{2/3})`.
//!
//! The gradient part has `m = w`, `λ = (δ − 5)/3`, and
//! `R² δ = (δ − 3τ² + 2τ³)/9`, which `R² A`, `R² B` and `R² C` are through
//! their terms in `δ`, as `R Z A` and `R Z B` are of `Z A` and `Z B` through
//! `R δ`;
//!
//! `9 Z² A = 66u − 2 − (4 + 6u) δ`,  `9 Z² B = 2 (47 − 7δ)`,
//!
//! and `Z² C = Z² A` exchanged. `v2rhosigma` is the first partials' own
//! bracket, `(w/ρ) [ λ G + R G + q_x Z G ]`.
//!
//! **An empty channel**: the powers left are `u^{2/3}` and up, so every second
//! partial is its limit there too, `v2rho2_aa` and `v2rhosigma_a_aa` 0.

use std::f64::consts::PI;

use super::{Xc, Xc2, Xc3, XcSpin, XcSpin2, or_zero};

// gga_c_lyp.c, lyp_values.
const LYP_A: f64 = 0.04918;
const LYP_B: f64 = 0.132;
const LYP_C: f64 = 0.2533;
const LYP_D: f64 = 0.349;

/// Lee-Yang-Parr correlation, libxc's `GGA_C_LYP`; zeros at `rho <= 0`.
pub fn correlation(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let c_f = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let r = 1.0 / rho.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    let local = LYP_B * c_f * ex;
    let mut out = Xc {
        e: -LYP_A * rho * h * (1.0 + local),
        vrho: -LYP_A * h * (1.0 + tau / 3.0 + local * (1.0 + delta / 3.0)),
        vsigma: 0.0,
    };
    // E = 0 is c r > 745, where r⁵ E is no f64 (module doc); r⁸ may overflow.
    if ex > 0.0 {
        let r3 = r * r * r;
        // (a b / 72) r⁵ E h.
        let w = LYP_A * LYP_B / 72.0 * (r3 * r * r) * ex * h;
        out.vsigma = w * (3.0 + 7.0 * delta);
        out.e += sigma * out.vsigma;
        let slope = (5.0 - delta) * (3.0 + 7.0 * delta) + 7.0 * (delta - tau * tau);
        out.vrho -= sigma * (w * r3 / 3.0 * slope);
    }
    out
}

/// [`correlation`] and its second partials; zeros at `rho <= 0`.
pub fn correlation_d2(rho: f64, sigma: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let c_f = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let r = 1.0 / rho.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    let local = 2.0 * tau * (1.0 + tau) + LYP_B * c_f * ex * (delta * (2.0 + delta) + tau * tau);
    let mut second = Xc2 {
        v2rho2: -LYP_A * h * local / 9.0 / rho,
        ..Xc2::default()
    };
    // As in `correlation`: past E's underflow r¹¹ may overflow.
    if ex > 0.0 {
        let r3 = r * r * r;
        let w = LYP_A * LYP_B / 216.0 * (r3 * r3 * r * r) * ex * h;
        let tt = delta - tau * tau;
        let slope = (5.0 - delta) * (3.0 + 7.0 * delta) + 7.0 * tt;
        let dslope = tt * (39.0 - 14.0 * delta) - 14.0 * tau * tau * (1.0 - tau);
        second.v2rhosigma = -w * slope;
        second.v2rho2 += or_zero(sigma * (w * r3 / 3.0 * ((8.0 - delta) * slope + dslope)));
    }
    (correlation(rho, sigma), second)
}

/// [`correlation_d2`] and the third partials; zeros at `rho <= 0`.
pub fn correlation_d3(rho: f64, sigma: f64) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let c_f = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let r = 1.0 / rho.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    // The module doc's w and p.
    let tt = delta - tau * tau;
    let p = tau * tau * (1.0 - tau);
    let n = delta * (2.0 + delta) + tau * tau;
    let local = tau * (4.0 + 3.0 * tau * (1.0 - tau))
        + LYP_B * c_f * ex * (0.5 * (3.0 - delta) * n + tt * (1.0 + delta) + p);
    let mut third = Xc3 {
        v3rho3: or_zero(2.0 * LYP_A * h * local / 27.0 / rho / rho),
        ..Xc3::default()
    };
    // As in `correlation`: past E's underflow r¹⁴ may overflow.
    if ex > 0.0 {
        let r3 = r * r * r;
        let w = LYP_A * LYP_B / 648.0 * (r3 * r3 * r3 * r * r) * ex * h;
        let slope = (5.0 - delta) * (3.0 + 7.0 * delta) + 7.0 * tt;
        let bend = 39.0 - 14.0 * delta;
        let dslope = tt * bend - 14.0 * p;
        let d2slope = (tt - 2.0 * p) * bend - 14.0 * (tt * tt + p * (2.0 - 3.0 * tau));
        let b = (8.0 - delta) * slope + dslope;
        let db = (8.0 - delta) * dslope - tt * slope + d2slope;
        third.v3rho2sigma = or_zero(w * b);
        third.v3rho3 =
            or_zero(third.v3rho3 - or_zero(sigma * (w * r3 / 3.0 * ((11.0 - delta) * b + db))));
    }
    let (xc, xc2) = correlation_d2(rho, sigma);
    (xc, xc2, third)
}

/// `δ` and its derivatives along the total density, `R = ρ∂/∂ρ` at fixed
/// fractions (the module doc).
#[derive(Clone, Copy)]
struct Delta {
    /// `δ`.
    value: f64,
    /// `R δ`.
    r: f64,
    /// `R² δ`.
    rr: f64,
}

impl Delta {
    fn new(value: f64, tau: f64) -> Self {
        let square = tau * tau;
        Delta {
            value,
            r: -(value - square) / 3.0,
            rr: (value - square * (3.0 - 2.0 * tau)) / 9.0,
        }
    }
}

/// The coefficient `w G` of one `σ` in `e` (the module doc), without its `w`,
/// and its derivatives along the total density and the polarisation.
#[derive(Clone, Copy)]
struct Coefficient {
    /// `G`.
    value: f64,
    /// `R G = ρ∂G/∂ρ` at fixed fractions, through `δ`.
    radial: f64,
    /// `Z G = ∂G/∂u − ∂G/∂v`.
    along: f64,
    /// `R² G`.
    radial2: f64,
    /// `R Z G`.
    mixed: f64,
    /// `Z² G`.
    along2: f64,
}

/// `A`, a channel's own `σ`'s, `own` its fraction and `other` the other's.
fn like_spin(own: f64, other: f64, delta: Delta) -> Coefficient {
    let square = own * own;
    let along = 3.0 - 4.0 * own - 3.0 * square;
    Coefficient {
        value: other * (other - own / 9.0 * (1.0 + 11.0 * own - (3.0 + own) * delta.value)),
        radial: own * other / 9.0 * (3.0 + own) * delta.r,
        along: (33.0 * square - 2.0 * own - 19.0 + along * delta.value) / 9.0,
        radial2: own * other / 9.0 * (3.0 + own) * delta.rr,
        mixed: along * delta.r / 9.0,
        along2: (66.0 * own - 2.0 - (4.0 + 6.0 * own) * delta.value) / 9.0,
    }
}

/// `B`, `σ_ab`'s.
fn opposite_spin([u, v]: [f64; 2], zeta: f64, delta: Delta) -> Coefficient {
    Coefficient {
        value: (1.0 + 47.0 * zeta * zeta + 28.0 * (u * v) * delta.value) / 36.0,
        radial: 7.0 / 9.0 * (u * v) * delta.r,
        along: zeta * (47.0 - 7.0 * delta.value) / 9.0,
        radial2: 7.0 / 9.0 * (u * v) * delta.rr,
        mixed: -7.0 / 9.0 * zeta * delta.r,
        along2: 2.0 * (47.0 - 7.0 * delta.value) / 9.0,
    }
}

/// `[A, B, C]` at the spin densities `rho` of sum `total`, fractions `[u, v]`.
fn coefficients(rho: [f64; 2], total: f64, [u, v]: [f64; 2], delta: Delta) -> [Coefficient; 3] {
    let c = like_spin(v, u, delta);
    [
        like_spin(u, v, delta),
        opposite_spin([u, v], (rho[0] - rho[1]) / total, delta),
        // Z changes sign under the exchange.
        Coefficient {
            along: -c.along,
            mixed: -c.mixed,
            ..c
        },
    ]
}

/// [`correlation`], spin-polarised, at a point [`super::Functional::eval_spin`]
/// has emptied the channels of.
pub(crate) fn correlation_spin(rho: [f64; 2], [aa, ab, bb]: [f64; 3]) -> XcSpin {
    let total = rho[0] + rho[1];
    let [u, v] = rho.map(|x| x / total);
    let r = 1.0 / total.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    // k E.
    let decay = 2f64.powf(11.0 / 3.0) * LYP_B * 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0) * ex;
    // x^{5/3} of each fraction, and P.
    let [u53, v53] = [u, v].map(|x| x * x.cbrt() * x.cbrt());
    let p = u * u53 + v * v53;
    // One channel's local slope, from its own fraction and the other's.
    let slope = |own: f64, own53: f64, other: f64, other53: f64| {
        let bracket =
            (other + own * delta / 3.0) * p + 8.0 / 3.0 * (own * other) * (own53 - other53);
        -LYP_A * h * other * (4.0 * (other + own * tau / 3.0) + decay * bracket)
    };
    let mut out = XcSpin {
        e: -LYP_A * total * h * (u * v) * (4.0 + decay * p),
        vrho: [slope(u, u53, v, v53), slope(v, v53, u, u53)],
        vsigma: [0.0; 3],
    };
    // As in `correlation`: past E's underflow r⁵ E is no f64.
    if ex > 0.0 {
        let r3 = r * r * r;
        let w = LYP_A * LYP_B * (r3 * r * r) * ex * h;
        let [a, b, c] = coefficients(rho, total, [u, v], Delta::new(delta, tau));
        out.vsigma = [w * a.value, w * b.value, w * c.value];
        let sum = |f: &dyn Fn(Coefficient) -> f64| aa * f(a) + bb * f(c) + ab * f(b);
        out.e += w * sum(&|g| g.value);
        // ρ∂/∂ρ_x of w G over w, `fraction` being ρ∂u/∂ρ_x.
        let partial =
            |fraction: f64| sum(&|g| (delta - 5.0) / 3.0 * g.value + g.radial + fraction * g.along);
        out.vrho[0] += w * r3 * partial(v);
        out.vrho[1] += w * r3 * partial(-u);
    }
    out
}

/// [`correlation_spin`] and its second partials.
pub(crate) fn correlation_spin_d2(rho: [f64; 2], sigma: [f64; 3]) -> (XcSpin, XcSpin2) {
    let total = rho[0] + rho[1];
    let [u, v] = rho.map(|x| x / total);
    let r = 1.0 / total.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    let decay = 2f64.powf(11.0 / 3.0) * LYP_B * 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0) * ex;
    // x^{2/3} and x^{5/3} of each fraction, and P.
    let [u23, v23] = [u, v].map(|x| x.cbrt() * x.cbrt());
    let [u53, v53] = [u * u23, v * v23];
    let p = u * u53 + v * v53;
    // Z and Z² of u v P.
    let uv = u * v;
    let along = (v - u) * p + 8.0 / 3.0 * uv * (u53 - v53);
    let along2 = -2.0 * p - 16.0 / 3.0 * ((u - v) * (u53 - v53)) + 40.0 / 9.0 * uv * (u23 + v23);
    let level = (delta * (2.0 + delta) + tau * tau) / 9.0 * (uv * p);
    let decaying = |x: f64, y: f64| level + (x + y) * (delta / 3.0) * along + x * y * along2;
    // u v's sum for one channel twice, from its own fraction and the other's.
    let twice = |own: f64, other: f64| {
        -2.0 * other * (other * (1.0 - tau / 3.0) + own * tau * (2.0 - tau) / 9.0)
    };
    let across = 2.0 * uv * (1.0 + tau * (1.0 + tau) / 9.0) + (u - v) * (u - v) * tau / 3.0;
    let local =
        |plain: f64, x: f64, y: f64| -LYP_A * h * (4.0 * plain + decay * decaying(x, y)) / total;
    let mut second = XcSpin2 {
        v2rho2: [
            local(twice(u, v), v, v),
            local(across, v, -u),
            local(twice(v, u), -u, -u),
        ],
        ..XcSpin2::default()
    };
    // As in `correlation_spin`: past E's underflow r⁵ E is no f64.
    if ex > 0.0 {
        let r3 = r * r * r;
        // w / ρ.
        let w = LYP_A * LYP_B * (r3 * r3 * r * r) * ex * h;
        let scale = (delta - 5.0) / 3.0;
        let d = Delta::new(delta, tau);
        let [a, b, c] = coefficients(rho, total, [u, v], d);
        let slope = |g: Coefficient, x: f64| w * (scale * g.value + g.radial + x * g.along);
        second.v2rhosigma = [
            slope(a, v),
            slope(b, v),
            slope(c, v),
            slope(a, -u),
            slope(b, -u),
            slope(c, -u),
        ];
        let level = scale * (scale - 1.0) + d.r / 3.0;
        let curve = |g: Coefficient, x: f64, y: f64| {
            level * g.value
                + (2.0 * scale - 1.0) * g.radial
                + g.radial2
                + (x + y) * ((scale - 1.0) * g.along + g.mixed)
                + x * y * g.along2
        };
        let [aa, ab, bb] = sigma;
        for (out, [x, y]) in second.v2rho2.iter_mut().zip([[v, v], [v, -u], [-u, -u]]) {
            let sum = aa * curve(a, x, y) + bb * curve(c, x, y) + ab * curve(b, x, y);
            *out += or_zero(w * r3 * sum);
        }
    }
    (correlation_spin(rho, sigma), second)
}
