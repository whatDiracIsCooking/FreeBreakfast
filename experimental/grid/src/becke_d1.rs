//! The first nuclear derivatives of the Becke partition weights
//! ([`crate::becke`]), derived by hand through its intermediates so that a
//! kernel can carry the same formulas.
//!
//! **A point rides on its parent atom.** Point i is `r = R_P + s` with
//! `P = parent` and the offset `s` fixed ([`Riding`](crate::becke_d1::Riding)), and its weight in the
//! molecular grid is its parent's, `w_P(R_P + s; R_1 … R_N)`. This is the
//! quantity a grid-response gradient differentiates: moving nucleus C moves
//! every point of C's atomic grid with it. The derivative is taken with
//! respect to every nuclear coordinate, the parent's included, which is
//! computed directly; that the columns of one point sum to zero per
//! Cartesian direction (translation invariance) is a check, not the
//! definition.
//!
//! With `x_X = r − R_X`, `d_X = |x_X|` and `u_X = x_X / d_X` (zero at
//! `d_X = 0`), and for a pair A ≠ B at distance `R_AB` along
//! `e_AB = (R_A − R_B) / R_AB = (x_B − x_A) / R_AB`, the pieces are, from
//! the inside out:
//!
//! - the confocal coordinate's partials at a fixed point r, and along r
//!   ([`mu_d1`](crate::becke_d1::mu_d1)):
//!   `∂μ_AB/∂R_A = −(u_A + μ_AB e_AB) / R_AB`,
//!   `∂μ_AB/∂R_B = (u_B + μ_AB e_AB) / R_AB`,
//!   `∂μ_AB/∂r = (u_A − u_B) / R_AB`;
//!   their sum is zero, and no other nucleus enters;
//! - the riding total, `dμ_AB/dR_C = ∂μ_AB/∂R_C + δ_CP ∂μ_AB/∂r`, so the
//!   parent's column gathers the point's own motion;
//! - the adjustment ([`nu_d1`](crate::becke_d1::nu_d1)): `dν/dμ = 1 − 2 a_AB μ_AB`;
//! - the pair factor, by the partition's
//!   [`Scheme`](crate::becke::Scheme): Becke's cell function
//!   ([`cell_d1`](crate::becke_d1::cell_d1),
//!   [`polynomial_d1`](crate::becke_d1::polynomial_d1)), with `p₁ = p(ν)`,
//!   `p₂ = p(p₁)` and `p'(x) = (3/2)(1 − x²)`,
//!   `ds/dν = −½ p'(p₂) p'(p₁) p'(ν)`, or SSF's [`crate::ssf::cell_d1`],
//!   whose module doc is its derivation; under either,
//!   `s(ν_BA) = 1 − s(ν_AB)`, so `d s(ν_BA) = −d s(ν_AB)`;
//! - the cell product, each factor's derivative times the others, never a
//!   quotient by a factor that may vanish:
//!   `dP_A = Σ_{B≠A} (Π_{C≠A,B} s(ν_AC)) d s(ν_AB)`;
//! - the weight, with `Z = Σ_B P_B`:
//!   `dw_P = (dP_P − w_P dZ) / Z`, `dZ = Σ_A dP_A`.
//!
//! Only the nuclei A, B and P enter one pair's derivative, which is what a
//! kernel's sparse accumulation (and the second and third derivatives,
//! through the same pieces) rests on. Only the pair factor and its
//! derivatives depend on the scheme; every line above and below them is
//! the same under both. Under SSF a pair at `|ν_AB| >= a` has `s` exactly
//! 0 or 1 and `ds` exactly 0 ([`crate::ssf`]), so it contributes nothing
//! to any derivative.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::becke::{Becke, Scheme, cell, mu, nu, polynomial};
use crate::ssf;

/// A grid point riding on its parent atom: it sits at
/// `R_parent + offset` (bohr), and moves with that nucleus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Riding {
    /// The index of the atom whose grid holds the point.
    pub parent: usize,
    /// The point's offset from its parent nucleus, `s = r − R_parent`.
    pub offset: [f64; 3],
}

/// `p'(x) = (3/2)(1 − x²)`, the derivative of [`polynomial`].
pub fn polynomial_d1(x: f64) -> f64 {
    1.5 * (1.0 - x * x)
}

/// `ds/dν = −½ p'(p(p(ν))) p'(p(ν)) p'(ν)`, the derivative of [`cell`].
pub fn cell_d1(nu: f64) -> f64 {
    let p1 = polynomial(nu);
    let p2 = polynomial(p1);
    -0.5 * polynomial_d1(p2) * polynomial_d1(p1) * polynomial_d1(nu)
}

/// `dν/dμ = 1 − 2 a μ`, the derivative of [`nu`] at adjustment `a`.
pub fn nu_d1(mu: f64, a: f64) -> f64 {
    1.0 - 2.0 * a * mu
}

/// The partials of `μ_AB` at a point `x_a = r − R_A`, `x_b = r − R_B`, the
/// nuclei `r_ab` apart: `[∂μ/∂R_A, ∂μ/∂R_B, ∂μ/∂r]`, each at the other
/// two held fixed (module doc). A point on a nucleus takes that nucleus's
/// unit vector as zero.
pub fn mu_d1(x_a: [f64; 3], x_b: [f64; 3], r_ab: f64) -> [[f64; 3]; 3] {
    let (d_a, d_b) = (norm(x_a), norm(x_b));
    let m = mu(d_a, d_b, r_ab);
    let (u_a, u_b) = (unit(x_a, d_a), unit(x_b, d_b));
    let mut out = [[0.0; 3]; 3];
    for k in 0..3 {
        let e = (x_b[k] - x_a[k]) / r_ab;
        out[0][k] = -(u_a[k] + m * e) / r_ab;
        out[1][k] = (u_b[k] + m * e) / r_ab;
        out[2][k] = (u_a[k] - u_b[k]) / r_ab;
    }
    out
}

/// The derivative of every riding point's weight `w_parent` with respect to
/// every nuclear coordinate of nuclei `charges` at `nuclei` (bohr), the
/// partition by `scheme` ([`Becke::new`]'s three arguments), dense
/// and point-major: point i's derivative along coordinate k of nucleus C is
/// element `i * 3 * natm + 3 * C + k`. Parallel over points on the caller's
/// rayon pool. A charge past the radii table is [`Becke::new`]'s error.
///
/// # Panics
///
/// As [`Becke::new`]; and if a point's parent is not one of the nuclei.
pub fn weight_d1(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    assert!(
        points.iter().all(|q| q.parent < natm),
        "every parent is one of the {natm} nuclei"
    );
    let n3 = 3 * natm;
    let mut out = vec![0.0; points.len() * n3];
    if natm == 0 {
        return Ok(out);
    }
    out.par_chunks_mut(n3).zip(points).for_each_init(
        || Scratch::new(natm),
        |scratch, (row, point)| point_d1(&becke, nuclei, *point, scratch, row),
    );
    Ok(out)
}

/// One point's buffers: the offsets `x_X`, the cell factors `s(ν_AB)`
/// (row-major `natm × natm`, the diagonal 1), the products, and `dZ`.
struct Scratch {
    x: Vec<[f64; 3]>,
    s: Vec<f64>,
    products: Vec<f64>,
    dz: Vec<f64>,
}

impl Scratch {
    fn new(natm: usize) -> Self {
        Self {
            x: vec![[0.0; 3]; natm],
            s: vec![1.0; natm * natm],
            products: vec![1.0; natm],
            dz: vec![0.0; 3 * natm],
        }
    }
}

/// `dw_P` of one riding point into `row` (`3 natm`), the module doc's
/// formulas in order.
fn point_d1(becke: &Becke, nuclei: &[[f64; 3]], point: Riding, t: &mut Scratch, row: &mut [f64]) {
    let natm = nuclei.len();
    let [cell, cell_d1]: [fn(f64) -> f64; 2] = match becke.scheme() {
        Scheme::OriginalBecke => [cell, cell_d1],
        Scheme::Ssf => [ssf::cell, ssf::cell_d1],
    };
    let p = point.parent;
    let r = [0, 1, 2].map(|k| nuclei[p][k] + point.offset[k]);
    for (x, nucleus) in t.x.iter_mut().zip(nuclei) {
        *x = [0, 1, 2].map(|k| r[k] - nucleus[k]);
    }
    // s(ν_AB) for every ordered pair, and P_A.
    t.products.fill(1.0);
    for a in 0..natm {
        for b in 0..a {
            let m = mu(norm(t.x[a]), norm(t.x[b]), becke.distance(a, b));
            let s = cell(nu(m, becke.adjust(a, b)));
            t.s[a * natm + b] = s;
            t.s[b * natm + a] = 1.0 - s;
            t.products[a] *= s;
            t.products[b] *= 1.0 - s;
        }
    }
    let z: f64 = t.products.iter().sum();
    let w = t.products[p] / z;
    // dZ and dP_P, pair by pair: d s(ν_AB) = s'(ν) ν'(μ) dμ_AB enters P_A
    // with the other factors of A and P_B with the other factors of B and
    // its sign flipped.
    row.fill(0.0);
    t.dz.fill(0.0);
    for a in 0..natm {
        for b in 0..a {
            let r_ab = becke.distance(a, b);
            let m = mu(norm(t.x[a]), norm(t.x[b]), r_ab);
            let a_ab = becke.adjust(a, b);
            let ds = cell_d1(nu(m, a_ab)) * nu_d1(m, a_ab);
            let others = |x: usize, y: usize| -> f64 {
                (0..natm)
                    .filter(|&c| c != x && c != y)
                    .map(|c| t.s[x * natm + c])
                    .product()
            };
            let c_a = others(a, b) * ds;
            let c_b = -others(b, a) * ds;
            let c_p = if p == a {
                c_a
            } else if p == b {
                c_b
            } else {
                0.0
            };
            let g = mu_d1(t.x[a], t.x[b], r_ab);
            for (column, grad) in [(a, g[0]), (b, g[1]), (p, g[2])] {
                for k in 0..3 {
                    t.dz[3 * column + k] += (c_a + c_b) * grad[k];
                    row[3 * column + k] += c_p * grad[k];
                }
            }
        }
    }
    for (d, dz) in row.iter_mut().zip(&t.dz) {
        *d = (*d - w * dz) / z;
    }
}

fn unit(v: [f64; 3], d: f64) -> [f64; 3] {
    if d > 0.0 { v.map(|c| c / d) } else { [0.0; 3] }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
