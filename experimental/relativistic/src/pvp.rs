//! The nine derivative-potential matrices of a basis in the field of point
//! charges,
//!
//! ```text
//! G_ab(μ, ν) = sum_C -Z_C <∂_a μ | 1 / |r - R_C| | ∂_b ν>      a, b ∈ {x, y, z}
//! ```
//!
//! over the spherical AOs, from one pass ([`components`]), and the two
//! operators folded from them with no second integral pass: the scalar
//! `p·Vp = G_xx + G_yy + G_zz` ([`pvp`]), spin-free X2C's W, and
//! `pV×p`, `(pV×p)_x = G_yz - G_zy` and cyclic ([`pvxp`]), the spatial
//! part of the one-electron spin-orbit operator. Both are PySCF's
//! `int1e_pnucp` and `int1e_pnucxp` with no factor of i and no sign
//! (`notes/pvp.md`, "PySCF's convention").
//!
//! **The integral.** McMurchie-Davidson, as `fb_integrals_host`'s V. The
//! derivative of a primitive Cartesian Gaussian on one axis raises and
//! lowers its power by one,
//! `∂_x x_A^i exp(-a x_A²) = i x_A^(i-1) exp(-a x_A²) - 2a x_A^(i+1) exp(-a x_A²)`,
//! so the derivative of a pair's one-axis Hermite expansion is read off the
//! same expansion run one power further on each side: for `i <= la`,
//! `j <= lb`,
//!
//! ```text
//! D^(ij)_t   = i E^(i-1,j)_t - 2a E^(i+1,j)_t            (the bra's)
//! D'^(ij)_t  = j E^(i,j-1)_t - 2b E^(i,j+1)_t            (the ket's)
//! D''^(ij)_t = i j E^(i-1,j-1)_t - 2b i E^(i-1,j+1)_t
//!              - 2a j E^(i+1,j-1)_t + 4ab E^(i+1,j+1)_t  (both)
//! ```
//!
//! and component `ab` of a Cartesian pair is the V sum
//! `2 pi / p exp(-mu |A - B|²) sum_tuv X_t Y_u Z_v W_tuv` with, on each
//! axis, the table its derivatives ask (`E`, `D`, `D'` or `D''`), and
//! `W_tuv = -sum_C Z_C R_tuv(p, P - C)` the Hermite Coulomb integrals to
//! order `la + lb + 2`, every nucleus summed in once per primitive pair.
//! The Boys function is `fb_integrals_host`'s source, linked into
//! `src/pvp/` (as `experimental/one_electron_combined` links it).
//!
//! **The layout.** Each `G_ab` is a column-major `n × n` matrix,
//! `(μ, ν)` at `μ + n ν`, `n = nao_sphe`, and [`components`] returns them
//! at `3 a + b`. `G_ab` is not symmetric; `G_ab(μ, ν) = G_ba(ν, μ)` is
//! the symmetry the folds rest on (`p·Vp` symmetric, `pV×p`
//! antisymmetric), and the whole matrix is computed, every shell pair in
//! both orders, so that symmetry is a check (`tests/pvp.rs`) and not a
//! construction. One rayon task per bra shell, no pair screened.
//!
//! **One nucleus.** The charges are an argument: a slice of one point
//! charge gives that nucleus's term alone (the one-centre and own-nucleus
//! blocks of the atomic X2C and of the spin-orbit operator), and the terms
//! of the nuclei sum to the whole.

mod boys;

use std::f64::consts::PI;

use boys::{MAX_ORDER, boys};
use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics, to_spherical};
use fb_core::le;
use fb_integrals_host::v_potential_en::PointCharge;
use rayon::prelude::*;

/// The highest angular momentum [`components`] takes: a pair of shells
/// asks the Boys function for order `la + lb + 2`.
pub const MAX_MOMENTUM: usize = (MAX_ORDER - 2) / 2;

/// The index of `G_ab` in [`components`]' array, `a`, `b` in `0..3` for
/// x, y, z.
#[must_use]
pub const fn index(a: usize, b: usize) -> usize {
    3 * a + b
}

/// The nine matrices `G_ab(μ, ν) = sum_C -Z_C <∂_a μ| 1/|r - C| |∂_b ν>`
/// of `basis` in the field of `charges`, each column-major `n × n`
/// (`n = nao_sphe`), `G_ab` at [`index`]`(a, b)` (the module's "The
/// layout"). A single charge gives that nucleus's term. The coefficients
/// are used as `basis` holds them; place it `primitive_normalized()`, as
/// `fb_integrals_host`'s V.
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[must_use]
pub fn components(basis: &BasisSet, charges: &[PointCharge]) -> [Vec<f64>; 9] {
    pass(basis, charges, None, NINE)
}

/// The nine derivative pairs `(a, b)`, at [`index`]`(a, b)`.
pub(crate) const NINE: [(usize, usize); 9] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (1, 0),
    (1, 1),
    (1, 2),
    (2, 0),
    (2, 1),
    (2, 2),
];

/// The axis of a side that is not differentiated: `(UNDIFFERENTIATED,
/// UNDIFFERENTIATED)` is V itself.
pub(crate) const UNDIFFERENTIATED: usize = 3;

/// The pass behind [`components`]: for each `(a, b)` of `derivatives`
/// (an axis in `0..3`, or [`UNDIFFERENTIATED`]), the matrix
/// `sum_C -Z_C <∂_a μ| v_C |∂_b ν>`, column-major `n × n`. With `zeta`
/// `None` each `v_C` is the point charge's `1/|r - C|`; with
/// `Some(zeta)` it is the potential of charge `C`'s normalized Gaussian
/// `(ζ_C/π)^{3/2} exp(-ζ_C |r - C|²)`, `zeta[C]` its exponent: the Boys
/// argument's and the prefactor's exponent `p` becomes `p ζ / (p + ζ)`
/// (`crate::gaussian_nucleus`). Point charges take exactly the arithmetic
/// [`components`] always has.
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[debug_requires(
    zeta.is_none_or(|zeta| zeta.len() == charges.len()),
    "one exponent per charge"
)]
pub(crate) fn pass<const K: usize>(
    basis: &BasisSet,
    charges: &[PointCharge],
    zeta: Option<&[f64]>,
    derivatives: [(usize, usize); K],
) -> [Vec<f64>; K] {
    let n = basis.nao_sphe() as usize;
    let shells = basis.shells();
    let views = SolidHarmonics::through(basis);
    let rows: Vec<Vec<Vec<f64>>> = (0..shells.len())
        .into_par_iter()
        .map(|sa| bra_rows(basis, sa, &views, charges, zeta, &derivatives))
        .collect();
    let mut g: [Vec<f64>; K] = std::array::from_fn(|_| vec![0.0; n * n]);
    for (sa, block) in rows.iter().enumerate() {
        let row0 = basis.ao_offset_sphe(sa as u32) as usize;
        for (matrix, rows) in g.iter_mut().zip(block) {
            for (ia, row) in rows.chunks_exact(n).enumerate() {
                for (nu, &value) in row.iter().enumerate() {
                    matrix[row0 + ia + n * nu] = value;
                }
            }
        }
    }
    g
}

/// `p·Vp = G_xx + G_yy + G_zz`, column-major `n × n`, of [`components`]'
/// matrices: PySCF's `int1e_pnucp`, symmetric.
#[must_use]
pub fn pvp(g: &[Vec<f64>; 9]) -> Vec<f64> {
    let (xx, yy, zz) = (&g[index(0, 0)], &g[index(1, 1)], &g[index(2, 2)]);
    xx.iter()
        .zip(yy)
        .zip(zz)
        .map(|((x, y), z)| x + y + z)
        .collect()
}

/// `pV×p`, its x, y and z components `G_yz - G_zy`, `G_zx - G_xz` and
/// `G_xy - G_yx`, each column-major `n × n`, of [`components`]' matrices:
/// PySCF's `int1e_pnucxp`, antisymmetric.
#[must_use]
pub fn pvxp(g: &[Vec<f64>; 9]) -> [Vec<f64>; 3] {
    [(1, 2), (2, 0), (0, 1)].map(|(a, b)| {
        g[index(a, b)]
            .iter()
            .zip(&g[index(b, a)])
            .map(|(ab, ba)| ab - ba)
            .collect()
    })
}

/// The highest angular momentum of `basis`'s shells, 0 for none.
fn highest_momentum(basis: &BasisSet) -> usize {
    basis
        .shells()
        .iter()
        .map(|s| s.angular_momentum() as usize)
        .max()
        .unwrap_or(0)
}

/// Bra shell `sa`'s rows of [`pass`]' matrices: each `nsph_a × n`, row
/// `ia`, column `ν` at `ia n + ν`.
fn bra_rows(
    basis: &BasisSet,
    sa: usize,
    views: &[SolidHarmonics],
    charges: &[PointCharge],
    zeta: Option<&[f64]>,
    derivatives: &[(usize, usize)],
) -> Vec<Vec<f64>> {
    let n = basis.nao_sphe() as usize;
    let shells = basis.shells();
    let a = &shells[sa];
    let la = a.angular_momentum() as usize;
    let nsa = 2 * la + 1;
    let mut rows: Vec<Vec<f64>> = vec![vec![0.0; nsa * n]; derivatives.len()];
    let mut pair = PairScratch::new(highest_momentum(basis), derivatives.len());
    for (sb, b) in shells.iter().enumerate() {
        let lb = b.angular_momentum() as usize;
        let col0 = basis.ao_offset_sphe(sb as u32) as usize;
        let cartesian =
            pair.shell_pair(a, b, (&views[la], &views[lb]), (charges, zeta), derivatives);
        let size = views[la].ncart() * views[lb].ncart();
        for (rows, block) in rows.iter_mut().zip(cartesian) {
            let spherical = to_spherical(&block[..size], &views[la], &views[lb]);
            let nsb = 2 * lb + 1;
            for ia in 0..nsa {
                rows[ia * n + col0..ia * n + col0 + nsb]
                    .copy_from_slice(&spherical[ia * nsb..(ia + 1) * nsb]);
            }
        }
    }
    rows
}

/// What one shell pair is built in, sized for the basis's largest
/// momentum.
struct PairScratch {
    /// Each axis's Hermite expansion, run one power past each shell.
    e: [Vec<f64>; 3],
    /// Each axis's four tables, `E`, `D`, `D'` and `D''` (the module's
    /// "The integral"), at `kind * stride + (i (lb + 1) + j) d + t`.
    tables: [Vec<f64>; 3],
    /// `W_tuv` at `(t d + u) d + v`, `d = la + lb + 3`.
    w: Vec<f64>,
    /// One nucleus's `R^n_tuv` at `((n d + t) d + u) d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
    /// The contracted Cartesian blocks, one per derivative pair,
    /// `ncart_a × ncart_b` at `ia ncart_b + ib`.
    cartesian: Vec<Vec<f64>>,
}

impl PairScratch {
    /// Scratch for shells up to momentum `l_max` and `blocks` derivative
    /// pairs.
    fn new(l_max: usize, blocks: usize) -> PairScratch {
        let side = l_max + 2;
        let d = 2 * l_max + 3;
        let ncart = (l_max + 1) * (l_max + 2) / 2;
        PairScratch {
            e: std::array::from_fn(|_| vec![0.0; side * side * d]),
            tables: std::array::from_fn(|_| vec![0.0; 4 * side * side * d]),
            w: vec![0.0; d * d * d],
            r: vec![0.0; d * d * d * d],
            f: vec![0.0; d],
            cartesian: vec![vec![0.0; ncart * ncart]; blocks],
        }
    }

    /// The contracted Cartesian blocks of shells `a`, `b`, one per pair
    /// of `derivatives`, each `ncart_a × ncart_b` at `ia ncart_b + ib`,
    /// the first `ncart_a ncart_b` values of each vector; the charges and
    /// their exponents as [`pass`] takes them.
    fn shell_pair(
        &mut self,
        a: &Shell,
        b: &Shell,
        (va, vb): (&SolidHarmonics, &SolidHarmonics),
        (charges, zeta): (&[PointCharge], Option<&[f64]>),
        derivatives: &[(usize, usize)],
    ) -> &[Vec<f64>] {
        let (la, lb) = (va.l(), vb.l());
        let (nca, ncb) = (va.ncart(), vb.ncart());
        let at_a = point(a);
        let at_b = point(b);
        let r2 = norm2(sub(at_a, at_b));
        // The tables' strides: j by lb + 1, t by d, a kind by `stride`.
        let d = la + lb + 3;
        let db = lb + 1;
        let stride = (la + 1) * db * d;
        let order = la + lb + 2;
        for block in &mut self.cartesian {
            block[..nca * ncb].fill(0.0);
        }
        for pa in a.primitives() {
            for pb in b.primitives() {
                let (alpha, beta) = (pa.exponent, pb.exponent);
                let p = alpha + beta;
                let at = [0, 1, 2].map(|k| (alpha * at_a[k] + beta * at_b[k]) / p);
                let weight =
                    pa.coefficient * pb.coefficient * 2.0 * PI * (-alpha * beta / p * r2).exp() / p;
                for k in 0..3 {
                    let e = &mut self.e[k];
                    hermite_expansion(la + 1, lb + 1, p, at[k] - at_a[k], at[k] - at_b[k], e);
                    derivative_tables(la, lb, alpha, beta, e, &mut self.tables[k]);
                }
                self.potential(order, p, at, charges, zeta);
                let w = &self.w;
                let [tx, ty, tz] = &self.tables;
                for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                    for (ib, &[l, m, nn]) in vb.powers().iter().enumerate() {
                        let (x, y, z) = ((i * db + l) * d, (j * db + m) * d, (k * db + nn) * d);
                        for (block, &(da, dbk)) in self.cartesian.iter_mut().zip(derivatives) {
                            // Each axis's table: bit 0 the bra's derivative,
                            // bit 1 the ket's.
                            let kind = |axis: usize| {
                                usize::from(da == axis) + 2 * usize::from(dbk == axis)
                            };
                            let reach =
                                |axis: usize| usize::from(da == axis) + usize::from(dbk == axis);
                            // Each axis's table, to the highest t it holds.
                            let ex = &tx[kind(0) * stride + x..][..=i + l + reach(0)];
                            let ey = &ty[kind(1) * stride + y..][..=j + m + reach(1)];
                            let ez = &tz[kind(2) * stride + z..][..=k + nn + reach(2)];
                            let mut sum = 0.0;
                            for (t, &wx) in ex.iter().enumerate() {
                                for (u, &ey) in ey.iter().enumerate() {
                                    let wxy = wx * ey;
                                    let row = (t * d + u) * d;
                                    for (&ez, &w) in ez.iter().zip(&w[row..]) {
                                        sum = (wxy * ez).mul_add(w, sum);
                                    }
                                }
                            }
                            let to = &mut block[ia * ncb + ib];
                            *to = weight.mul_add(sum, *to);
                        }
                    }
                }
            }
        }
        &self.cartesian
    }

    /// `W_tuv = -sum_C Z_C R_tuv(p, P - C)`, `t + u + v <= order`, into
    /// `self.w` at side `order + 1`; for a Gaussian charge of exponent
    /// `ζ`, `-Z_C sqrt(q / p) R_tuv(q, P - C)` at `q = p ζ / (p + ζ)`,
    /// which the `2 pi / p` of the pair's weight makes the Gaussian's
    /// `2 pi / p sqrt(ζ / (p + ζ))`.
    fn potential(
        &mut self,
        order: usize,
        p: f64,
        at: [f64; 3],
        charges: &[PointCharge],
        zeta: Option<&[f64]>,
    ) {
        let d = order + 1;
        self.w[..d * d * d].fill(0.0);
        for (c, charge) in charges.iter().enumerate() {
            let r = sub(at, charge.position);
            let z = match zeta {
                None => {
                    self.hermite_coulomb(order, p, r);
                    -charge.charge
                }
                Some(zeta) => {
                    let q = p * zeta[c] / (p + zeta[c]);
                    self.hermite_coulomb(order, q, r);
                    -charge.charge * (q / p).sqrt()
                }
            };
            for t in 0..=order {
                for u in 0..=order - t {
                    let row = (t * d + u) * d;
                    for v in 0..=order - t - u {
                        self.w[row + v] = z.mul_add(self.r[row + v], self.w[row + v]);
                    }
                }
            }
        }
    }

    /// The Hermite Coulomb integrals `R^n_tuv`, `n + t + u + v <= l`, at
    /// exponent `p` over `r = P - C`, into `self.r` at side `l + 1`:
    /// `R^n_000 = (-2p)^n F_n(p r²)` and
    /// `R^n_(t+1)uv = t R^(n+1)_(t-1)uv + x R^(n+1)_tuv` and its twins
    /// (`fb_integrals_host`'s `HermiteCoulomb::fill`).
    fn hermite_coulomb(&mut self, l: usize, p: f64, r: [f64; 3]) {
        let d = l + 1;
        boys(p * norm2(r), &mut self.f[..=l]);
        let mut power = 1.0;
        for n in 0..=l {
            self.r[n * d * d * d] = power * self.f[n];
            power *= -2.0 * p;
        }
        let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
        let stride = d * d * d;
        for order in 1..=l {
            for t in 0..=order {
                for u in 0..=order - t {
                    let v = order - t - u;
                    let (x, count, one, two) = if t > 0 {
                        (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                    } else if u > 0 {
                        (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                    } else {
                        (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                    };
                    let here = at(0, t, u, v);
                    let factor = count as f64;
                    for n in 0..=l - order {
                        let offset = n * stride;
                        self.r[here + offset] =
                            factor.mul_add(self.r[two + offset], x * self.r[one + offset]);
                    }
                }
            }
        }
    }
}

/// A shell's center as an array.
fn point(shell: &Shell) -> [f64; 3] {
    let c = shell.center();
    [c.x, c.y, c.z]
}

/// The squared length of `r`.
fn norm2(r: [f64; 3]) -> f64 {
    r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
}

/// `a - b`.
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The two-center Hermite expansion of one axis, `E^(ij)_t`, `i <= la`,
/// `j <= lb`, `t <= i + j`, into `e` at `(i (lb + 1) + j) d + t`,
/// `d = la + lb + 1`: `fb_integrals_host`'s `hermite_expansion`.
fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// One axis's `E`, `D`, `D'` and `D''` for `i <= la`, `j <= lb` (the
/// module's "The integral"), from `e`, the expansion to `la + 1`, `lb + 1`
/// ([`hermite_expansion`]'s layout, `d = la + lb + 3`), into `tables` at
/// `kind * stride + (i (lb + 1) + j) d + t`, `stride = (la + 1)(lb + 1) d`.
fn derivative_tables(la: usize, lb: usize, a: f64, b: f64, e: &[f64], tables: &mut [f64]) {
    let d = la + lb + 3;
    let (de, db) = (lb + 2, lb + 1);
    let stride = (la + 1) * db * d;
    let at = |i: usize, j: usize| (i * de + j) * d;
    let (two_a, two_b) = (2.0 * a, 2.0 * b);
    for i in 0..=la {
        for j in 0..=lb {
            let to = (i * db + j) * d;
            let (fi, fj) = (i as f64, j as f64);
            for t in 0..d {
                // E^(i±1, j±1)_t, a lowered index past zero reading zero.
                let get = |i: Option<usize>, j: Option<usize>| match (i, j) {
                    (Some(i), Some(j)) => e[at(i, j) + t],
                    _ => 0.0,
                };
                let (down_i, down_j) = (i.checked_sub(1), j.checked_sub(1));
                let (up_i, up_j) = (Some(i + 1), Some(j + 1));
                let here = get(Some(i), Some(j));
                let bra = fi * get(down_i, Some(j)) - two_a * get(up_i, Some(j));
                let ket = fj * get(Some(i), down_j) - two_b * get(Some(i), up_j);
                let both = fi * fj * get(down_i, down_j)
                    - two_b * fi * get(down_i, up_j)
                    - two_a * fj * get(up_i, down_j)
                    + two_a * two_b * get(up_i, up_j);
                tables[to + t] = here;
                tables[stride + to + t] = bra;
                tables[2 * stride + to + t] = ket;
                tables[3 * stride + to + t] = both;
            }
        }
    }
}
