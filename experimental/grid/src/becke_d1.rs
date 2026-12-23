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
//!   `dP_A = Σ_{B≠A} O_AB d s(ν_AB)`, `O_AB = Π_{C≠A,B} s(ν_AC)`;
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
//!
//! **The others' product, by running products.** `O_AB` is the product of
//! A's factors before B times that of those after it (`s(ν_AA)` taken as
//! 1), so A's N suffix products, formed once, and a running prefix give
//! every B's in O(1), as [`crate::becke_d2`]'s module doc takes them for
//! its dual numbers, and no factor is divided out. One point's `dw_P` is
//! then O(N²): the pair factors, each O(1), and per atom O(N) for its
//! products.
//!
//! **Over a list of nuclei.** One per-point routine computes all of the
//! above over a list of nuclei, the parent among them, each pair's `R_AB`
//! and `a_AB` the whole molecule's [`Becke`]'s: the dense
//! [`weight_d1`](crate::becke_d1::weight_d1) gives it every nucleus, and
//! [`weight_d1_local`](crate::becke_d1::weight_d1_local) each point's
//! neighbour list ([`crate::neighbours`]), writing the list's `3n` values
//! in that module's layout. The two agree: every nucleus off a list is
//! dead and meets every live nucleus in a factor of exactly 1, and every
//! listed dead nucleus has a listed witness ([`crate::neighbours`]'s
//! module doc), so each product, each live `O_AB`, `Z` and `w_P` are the
//! same floats over the list as over every nucleus. A dead A's `O_AB` may
//! differ (its only listed killer may be B), but then `ν_AB >= a` and
//! `ds(ν_AB)` is exactly 0; every other term the dense sum adds is a
//! product with an exact 0. So the local derivative is the dense one's
//! listed blocks, and the dense one is exactly 0 at every unlisted
//! nucleus.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::becke::{Becke, Scheme, cell, mu, nu, polynomial};
use crate::neighbours::Neighbours;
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
/// rayon pool; one point is O(N²), by the running products of the module
/// doc. A charge past the radii table is [`Becke::new`]'s error.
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
    let every: Vec<usize> = (0..natm).collect();
    out.par_chunks_mut(n3).zip(points).for_each_init(
        || Scratch::new(natm),
        |scratch, (row, point)| {
            point_d1(
                &becke,
                nuclei,
                &every,
                None,
                point.parent,
                point.offset,
                scratch,
                row,
            );
        },
    );
    Ok(out)
}

/// The derivative of every riding point's weight `w_parent` with respect to
/// the coordinates of the nuclei in its list of `lists` only (built by
/// [`Neighbours::new`] over the same nuclei, scheme and points), in
/// [`crate::neighbours`]'s layout: point i's derivative along coordinate k
/// of the j-th nucleus of its list is element `3 (offsets[i] + j) + k`.
/// Each block equals [`weight_d1`]'s for that nucleus (module doc), whose
/// other blocks are exactly 0. Parallel over points on the caller's rayon
/// pool; one point is O(n²) in its list's length n. A charge past the
/// radii table is [`Becke::new`]'s error.
///
/// # Panics
///
/// As [`Becke::new`]; if `lists` is not one list per point, or a list's
/// recorded parent is not its point's parent.
pub fn weight_d1_local(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
    lists: &Neighbours,
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    assert_eq!(lists.points(), points.len(), "one list per point");
    assert!(
        points
            .iter()
            .enumerate()
            .all(|(i, q)| lists.list(i).get(lists.parent(i)) == Some(&q.parent)),
        "every list's parent is its point's"
    );
    let mut out = vec![0.0; 3 * lists.offsets().last().copied().unwrap_or(0)];
    let mut rows = Vec::with_capacity(points.len());
    let mut rest = out.as_mut_slice();
    for i in 0..points.len() {
        let (row, tail) = rest.split_at_mut(3 * lists.list(i).len());
        rows.push(row);
        rest = tail;
    }
    let n_max = lists.n_max();
    rows.into_par_iter().enumerate().for_each_init(
        || Scratch::new(n_max),
        |scratch, (i, row)| {
            let point = points[i];
            point_d1(
                &becke,
                nuclei,
                lists.list(i),
                Some(lists.dropped(i)),
                lists.parent(i),
                point.offset,
                scratch,
                row,
            );
        },
    );
    Ok(out)
}

/// One canonical pair (a > b, list positions): `s(ν_ab)`, its derivative
/// in `μ_ab`, `ds/dν ν'(μ)`, and `μ_ab`'s partials ([`mu_d1`]).
#[derive(Clone, Copy)]
struct Pair {
    s: f64,
    ds: f64,
    grad: [[f64; 3]; 3],
}

/// One point's buffers, for lists of up to `n` nuclei: the offsets `x_X`,
/// the canonical pairs (row-major `n × n`, the entry for a > b used), the
/// products and the screen's drops, `dZ`, and one atom's suffix products
/// (`n + 1`).
struct Scratch {
    x: Vec<[f64; 3]>,
    pairs: Vec<Pair>,
    products: Vec<f64>,
    dropped: Vec<bool>,
    dz: Vec<f64>,
    suffix: Vec<f64>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        let empty = Pair {
            s: 1.0,
            ds: 0.0,
            grad: [[0.0; 3]; 3],
        };
        Self {
            x: vec![[0.0; 3]; n],
            pairs: vec![empty; n * n],
            products: vec![1.0; n],
            dropped: vec![false; n],
            dz: vec![0.0; 3 * n],
            suffix: vec![1.0; n + 1],
        }
    }
}

/// `dw_P` of one riding point over the nuclei `list`, its parent at
/// position `parent` and its offset `offset`, into `row` (`3 n`, block j
/// for `list[j]`): the module doc's formulas in order, the others' products
/// by running products. The screen's drops are `dropped`, the list's flags
/// ([`Neighbours::dropped`]), or with `None` (`list` every nucleus)
/// [`Becke::screen`]'s over the products.
#[allow(clippy::too_many_arguments)]
fn point_d1(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    list: &[usize],
    dropped: Option<&[bool]>,
    parent: usize,
    offset: [f64; 3],
    t: &mut Scratch,
    row: &mut [f64],
) {
    let n = list.len();
    let [cell, cell_d1]: [fn(f64) -> f64; 2] = match becke.scheme() {
        Scheme::OriginalBecke => [cell, cell_d1],
        Scheme::Ssf { .. } => [ssf::cell, ssf::cell_d1],
    };
    let p = parent;
    let r = [0, 1, 2].map(|k| nuclei[list[p]][k] + offset[k]);
    for (x, &c) in t.x.iter_mut().zip(list) {
        *x = [0, 1, 2].map(|k| r[k] - nuclei[c][k]);
    }
    // s(ν_ab) and its derivative for every canonical pair, and P_a.
    t.products[..n].fill(1.0);
    for a in 0..n {
        for b in 0..a {
            let r_ab = becke.distance(list[a], list[b]);
            let m = mu(norm(t.x[a]), norm(t.x[b]), r_ab);
            let a_ab = becke.adjust(list[a], list[b]);
            let v = nu(m, a_ab);
            let pair = Pair {
                s: cell(v),
                ds: cell_d1(v) * nu_d1(m, a_ab),
                grad: mu_d1(t.x[a], t.x[b], r_ab),
            };
            t.products[a] *= pair.s;
            t.products[b] *= 1.0 - pair.s;
            t.pairs[a * n + b] = pair;
        }
    }
    screen(becke, dropped, &mut t.products[..n], &mut t.dropped[..n]);
    let z: f64 = t.products[..n].iter().sum();
    let w = t.products[p] / z;
    // dZ and dP_P, atom by atom: dP_a = Σ_c O_ac d s(ν_ac), with O_ac the
    // running prefix times the suffix, and d s(ν_ac) the canonical pair's,
    // its sign flipped for a < c, through dμ at its columns a, c and P.
    row.fill(0.0);
    t.dz[..3 * n].fill(0.0);
    for a in (0..n).filter(|&a| !t.dropped[a]) {
        let factor = |c: usize| -> f64 {
            match c.cmp(&a) {
                std::cmp::Ordering::Less => t.pairs[a * n + c].s,
                std::cmp::Ordering::Equal => 1.0,
                std::cmp::Ordering::Greater => 1.0 - t.pairs[c * n + a].s,
            }
        };
        t.suffix[n] = 1.0;
        for c in (0..n).rev() {
            t.suffix[c] = factor(c) * t.suffix[c + 1];
        }
        let mut prefix = 1.0;
        for c in 0..n {
            if c != a {
                let (x, y, sign) = if a > c { (a, c, 1.0) } else { (c, a, -1.0) };
                let q = &t.pairs[x * n + y];
                let coefficient = sign * q.ds * prefix * t.suffix[c + 1];
                for (column, grad) in [(x, q.grad[0]), (y, q.grad[1]), (p, q.grad[2])] {
                    for k in 0..3 {
                        t.dz[3 * column + k] += coefficient * grad[k];
                        if a == p {
                            row[3 * column + k] += coefficient * grad[k];
                        }
                    }
                }
            }
            prefix *= factor(c);
        }
    }
    for (d, dz) in row.iter_mut().zip(&t.dz) {
        *d = (*d - w * dz) / z;
    }
}

/// The screen of one point's `products` over a list into `drops`: the
/// list's own flags `dropped` applied, or with `None`, the list being every
/// nucleus, [`Becke::screen`]. Shared by the three orders' per-point
/// routines.
pub(crate) fn screen(
    becke: &Becke,
    dropped: Option<&[bool]>,
    products: &mut [f64],
    drops: &mut [bool],
) {
    match dropped {
        None => becke.screen(products, drops),
        Some(flags) => {
            drops.copy_from_slice(flags);
            for (p, &d) in products.iter_mut().zip(flags) {
                if d {
                    *p = 0.0;
                }
            }
        }
    }
}

fn unit(v: [f64; 3], d: f64) -> [f64; 3] {
    if d > 0.0 { v.map(|c| c / d) } else { [0.0; 3] }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
