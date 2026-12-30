//! Computes the plane-wave integrals `<μ| exp(i s·r) |ν>` of the spherical
//! AO basis for a run of scattering vectors `s`, on the host.
//!
//! They are the one new integral behind electron and X-ray scattering, whose
//! contraction with a density is the form factor. No consumer yet; the
//! scattering signal's assembly (the orientation average, the MO transform,
//! the pair term) is its caller's.
//!
//! **Two real matrices.** The basis is real and the operator a function of
//! `r` alone, so `<μ| cos(s·r) |ν>` and `<μ| sin(s·r) |ν>`, the real and
//! the imaginary part, are each real and symmetric, and no complex type
//! leaves the module. `s` is in bohr⁻¹ in the lab frame, and the phase is
//! taken at the lab origin: moving the molecule by `R` turns `(cos, sin)`
//! through the angle `s·R`.
//!
//! **The integral.** It factors per axis, and a primitive pair's product
//! on one axis is `exp(-mu X²) Σ_t E^(ij)_t Λ_t(x)`, the Hermite expansion
//! about the product centre `P`, whose Hermite Gaussians transform in
//! closed form:
//!
//! ```text
//! ∫ Λ_t(x) exp(i s x) dx = (i s)^t sqrt(pi / p) exp(i s P) exp(-s² / 4p)
//! ```
//!
//! So a primitive pair's Cartesian integral is `w (pi / p)^(3/2) exp(-mu
//! R²) exp(-|s|² / 4p) exp(i s·P)` times the three axes' `Σ_t E^(ij)_t (i
//! s_k)^t`, and the shell pair's spherical block is its Cartesian block
//! carried through the harmonics' nonzero terms. The `E` tables do not
//! depend on `s`, so they are built once per primitive pair and the run of
//! `s` is the inner loop. [`plane_wave_via_cartesian`] takes Obara-Saika's
//! recurrence instead, `s_(i+1)j = (X_PA + i s / 2p) s_ij + (i s_(i-1)j +
//! j s_i(j-1)) / 2p` from `s_00 = sqrt(pi / p) exp(-mu X²) exp(-s² / 4p)
//! exp(i s P)`, and the dense transform, kept to check against.
//!
//! **Negligible pairs.** `|<a| exp(i s·r) |b>|` is at most `<|a||b|>`, a
//! polynomial of degree `la + lb` in `sqrt(mu) R` times `exp(-mu R²)`, as
//! the overlap's block is, so a primitive pair with `mu |A - B|²` at least
//! the overlap's bound, `40 + 4 (la + lb)`, is skipped by the overlap's own
//! test, the shared screen (`shells::is_negligible`) at order `la + lb` and
//! scale 1 (`negligible_pairs_are_below_1e_15` checks through i at every
//! `s`).
//!
//! **The layout and the threads.** The output is `[s][cos | sin][packed
//! triangle]`: for `s` number `i`, the cos part's lower triangle at `2 i
//! n (n + 1) / 2` and the sin part's after it, `(μ, ν)`, `ν <= μ`, at
//! [`lower_index`]`(μ, ν)` within its triangle, `n = nao_sphe`. One rayon
//! task per center writes its rows of every triangle, each value once, so
//! the result is bitwise the same on any thread count. The caller picks
//! the run's length: a whole signal's every `s` at once does not fit
//! (about 200 AOs × 1e5 points is 32 GB), so a run is a slice of them.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics};
use fb_core::eq;
use fb_core::primitives::{lower_index, split_rows};
use rayon::prelude::*;

use crate::hermite::hermite_expansion;
use crate::shells::{ShellData, centers, is_negligible, norm2, sub, via_cartesian};

/// A complex number as its real and imaginary parts.
type Complex = [f64; 2];

/// `a b`.
fn mul(a: Complex, b: Complex) -> Complex {
    [
        a[0].mul_add(b[0], -a[1] * b[1]),
        a[0].mul_add(b[1], a[1] * b[0]),
    ]
}

/// One primitive pair of a shell pair, the factors that do not depend on
/// `s`.
struct PrimitivePair {
    /// The exponent sum `p`.
    p: f64,
    /// The product centre `P`, bohr.
    centre: [f64; 3],
    /// `w_a w_b (pi / p)^(3/2) exp(-mu R²)`.
    weight: f64,
}

/// What a shell pair is built in, one per rayon job, sized for shells up
/// to momentum `l_max`.
struct Scratch {
    /// The kept primitive pairs of the shell pair.
    pairs: Vec<PrimitivePair>,
    /// Their `E^(ij)_t` per axis, pair `q`'s axis `k` at `(3 q + k) e`, `e
    /// = (la + 1)(lb + 1)(la + lb + 1)`, [`hermite_expansion`]'s layout.
    e: Vec<f64>,
    /// `Σ_t E^(ij)_t (i s_k)^t` of one pair and one `s`, axis `k`'s `(i,
    /// j)` at `k (la + 1)(lb + 1) + i (lb + 1) + j`.
    g: Vec<Complex>,
    /// `(i s_k)^t`, axis `k`'s at `k (la + lb + 1) + t`.
    powers: Vec<Complex>,
    /// The Cartesian block of one `s`, `ncart_a × ncart_b` at `ia ncart_b +
    /// ib`.
    cartesian: Vec<Complex>,
    /// The spherical block's real and imaginary parts, `nsph_a × nsph_b`
    /// at `ia nsph_b + ib`.
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Scratch {
    fn new(l_max: usize) -> Scratch {
        let (side, d, ncart, nsph) = (
            l_max + 1,
            2 * l_max + 1,
            (l_max + 1) * (l_max + 2) / 2,
            2 * l_max + 1,
        );
        Scratch {
            pairs: Vec::new(),
            e: Vec::new(),
            g: vec![[0.0; 2]; 3 * side * side],
            powers: vec![[0.0; 2]; 3 * d],
            cartesian: vec![[0.0; 2]; ncart * ncart],
            re: vec![0.0; nsph * nsph],
            im: vec![0.0; nsph * nsph],
        }
    }

    /// The kept primitive pairs of `a` and `b`, `r = A - B`, and their `E`
    /// tables.
    fn prepare(&mut self, a: &ShellData, b: &ShellData, r: [f64; 3]) {
        let (la, lb) = (a.l, b.l);
        let size = (la + 1) * (lb + 1) * (la + lb + 1);
        let r2 = norm2(r);
        self.pairs.clear();
        self.e.clear();
        for &(ax, wa) in &a.primitives {
            for &(bx, wb) in &b.primitives {
                let p = ax + bx;
                let mu = ax * bx / p;
                // The module's "Negligible pairs".
                if is_negligible(mu, r2, la + lb, 1.0) {
                    continue;
                }
                let centre: [f64; 3] =
                    std::array::from_fn(|k| (ax * a.center[k] + bx * b.center[k]) / p);
                let at = self.e.len();
                self.e.resize(at + 3 * size, 0.0);
                let tables = self.e[at..].chunks_exact_mut(size);
                for (k, (table, &pk)) in tables.zip(&centre).enumerate() {
                    hermite_expansion(la, lb, p, pk - a.center[k], pk - b.center[k], table);
                }
                self.pairs.push(PrimitivePair {
                    p,
                    centre,
                    weight: wa * wb * (PI / p) * (PI / p).sqrt() * (-mu * r2).exp(),
                });
            }
        }
    }

    /// The spherical block of the prepared pair at `s` into `re` and `im`.
    fn block(&mut self, va: &SolidHarmonics, vb: &SolidHarmonics, s: [f64; 3]) {
        let (la, lb) = (va.l(), vb.l());
        let (d, db) = (la + lb + 1, lb + 1);
        let side = (la + 1) * db;
        let size = side * d;
        let ncb = vb.ncart();
        let cartesian = &mut self.cartesian[..va.ncart() * ncb];
        cartesian.fill([0.0; 2]);
        // (i s_k)^t: s_k^t times 1, i, -1, -i in turn.
        for (k, &sk) in s.iter().enumerate() {
            let mut power = 1.0;
            for t in 0..d {
                self.powers[k * d + t] = match t % 4 {
                    0 => [power, 0.0],
                    1 => [0.0, power],
                    2 => [-power, 0.0],
                    _ => [0.0, -power],
                };
                power *= sk;
            }
        }
        let s2 = norm2(s);
        for (q, pair) in self.pairs.iter().enumerate() {
            let e = &self.e[3 * q * size..3 * (q + 1) * size];
            for k in 0..3 {
                let powers = &self.powers[k * d..(k + 1) * d];
                for ij in 0..side {
                    let table = &e[k * size + ij * d..k * size + (ij + 1) * d];
                    let mut sum = [0.0; 2];
                    for (&coefficient, power) in table.iter().zip(powers) {
                        sum[0] = coefficient.mul_add(power[0], sum[0]);
                        sum[1] = coefficient.mul_add(power[1], sum[1]);
                    }
                    self.g[k * side + ij] = sum;
                }
            }
            let angle = s[0].mul_add(
                pair.centre[0],
                s[1].mul_add(pair.centre[1], s[2] * pair.centre[2]),
            );
            let magnitude = pair.weight * (-s2 / (4.0 * pair.p)).exp();
            let (sin, cos) = angle.sin_cos();
            let front = [magnitude * cos, magnitude * sin];
            let (gx, rest) = self.g.split_at(side);
            let (gy, gz) = rest.split_at(side);
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    let z = mul(
                        mul(front, gx[pa[0] * db + pb[0]]),
                        mul(gy[pa[1] * db + pb[1]], gz[pa[2] * db + pb[2]]),
                    );
                    let to = &mut cartesian[ia * ncb + ib];
                    to[0] += z[0];
                    to[1] += z[1];
                }
            }
        }
        let nsb = vb.nsph();
        for ia in 0..va.nsph() {
            for jb in 0..nsb {
                let mut sum = [0.0; 2];
                for ta in va.column(ia) {
                    let mut inner = [0.0; 2];
                    for tb in vb.column(jb) {
                        let c = cartesian[ta.index * ncb + tb.index];
                        inner[0] = tb.c.mul_add(c[0], inner[0]);
                        inner[1] = tb.c.mul_add(c[1], inner[1]);
                    }
                    sum[0] = ta.c.mul_add(inner[0], sum[0]);
                    sum[1] = ta.c.mul_add(inner[1], sum[1]);
                }
                self.re[ia * nsb + jb] = sum[0];
                self.im[ia * nsb + jb] = sum[1];
            }
        }
    }
}

/// Returns the plane-wave integrals of `basis` at each of `s_points`
/// (bohr⁻¹, the lab frame).
///
/// They are `<μ| cos(s·r) |ν>` and `<μ| sin(s·r) |ν>`, two packed lower
/// triangles per `s` in the module's layout: `2 n_s n (n + 1) / 2` values,
/// `n = nao_sphe`. A fresh vector: [`plane_wave_into`] into a `Vec` of its
/// own, for a caller with no buffer to hand, a test or a reference.
///
/// ```
/// use fb_integrals_host::plane_wave::plane_wave;
///
/// let h = fb_io::xyz::parse_xyz("1\n\nH 0 0 0.5\n", 0, 2).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h)
///     .unwrap();
/// let z = 0.5 * fb_core::constants::BOHR_PER_ANGSTROM;
/// // One s function: at s = 0 its overlap, about 1, and no sin part; along
/// // z its phase is s z, the angle its centre puts on the plane wave.
/// let w = plane_wave(&basis, &[[0.0; 3], [0.0, 0.0, 0.8]]);
/// assert!((w[0] - 1.0).abs() < 1e-8 && w[1] == 0.0);
/// let turned = w[3].atan2(w[2]);
/// assert!((turned - 0.8 * z).abs() < 1e-14 && w[2].hypot(w[3]) < w[0]);
/// ```
#[must_use]
pub fn plane_wave(basis: &BasisSet, s_points: &[[f64; 3]]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let mut out = vec![0.0; 2 * s_points.len() * lower_index(n, 0)];
    plane_wave_into(basis, s_points, &mut out);
    out
}

/// [`plane_wave`] written into the caller's `out`, every value of it, so a
/// caller reuses one buffer across the runs a whole signal takes.
///
/// One rayon task per center. Its functions' rows are one contiguous slice
/// of each triangle, so the tasks write disjoint `&mut` slices, every
/// shell pair's `E` tables built once for the whole run of `s`.
#[debug_requires(
    eq!(
        Some(out.len()),
        lower_index(basis.nao_sphe() as usize, 0).checked_mul(2 * s_points.len())
    ),
    "out is two n (n + 1) / 2 triangles per s"
)]
pub fn plane_wave_into(basis: &BasisSet, s_points: &[[f64; 3]], out: &mut [f64]) {
    let n = basis.nao_sphe() as usize;
    let tri = lower_index(n, 0);
    if out.is_empty() {
        return;
    }
    let views = SolidHarmonics::through(basis);
    let data = ShellData::all(basis, |_, c, _| c);
    let centers = centers(&data, n);
    // Each center's rows of every triangle, the triangles in order.
    let mut rows: Vec<Vec<&mut [f64]>> = centers.iter().map(|_| Vec::new()).collect();
    for triangle in out.chunks_exact_mut(tri) {
        let split = split_rows(triangle, centers.iter().map(|c| c.rows.clone()));
        for (mine, slice) in rows.iter_mut().zip(split) {
            mine.push(slice);
        }
    }
    let l_max = views.len() - 1;
    rows.into_par_iter().enumerate().for_each_init(
        || Scratch::new(l_max),
        |scratch, (ca, mut rows)| {
            for triangle in &mut rows {
                triangle.fill(0.0);
            }
            let center_a = &centers[ca];
            let start = lower_index(center_a.rows.start, 0);
            for (cb, center_b) in centers[..=ca].iter().enumerate() {
                let r = sub(center_a.at, center_b.at);
                for sa in center_a.shells.clone() {
                    let a = &data[sa];
                    let last = if cb == ca {
                        sa + 1
                    } else {
                        center_b.shells.end
                    };
                    for (sb, b) in data[..last].iter().enumerate().skip(center_b.shells.start) {
                        scratch.prepare(a, b, r);
                        if scratch.pairs.is_empty() {
                            continue;
                        }
                        let nsb = b.nsph();
                        let (pairs, _) = rows.as_chunks_mut::<2>();
                        for (pair, s) in pairs.iter_mut().zip(s_points) {
                            scratch.block(&views[a.l], &views[b.l], *s);
                            for (triangle, values) in
                                pair.iter_mut().zip([&scratch.re, &scratch.im])
                            {
                                for ia in 0..a.nsph() {
                                    let cols = if sa == sb { ia + 1 } else { nsb };
                                    let at = lower_index(a.row0 + ia, b.row0) - start;
                                    triangle[at..at + cols]
                                        .copy_from_slice(&values[ia * nsb..ia * nsb + cols]);
                                }
                            }
                        }
                    }
                }
            }
        },
    );
}

/// Returns [`plane_wave`] by another route, kept to check it against.
///
/// The route is the shells' textbook driver, each axis's integrals by
/// Obara-Saika's recurrence with the plane wave's `i s / 2p` (the module's
/// "The integral"), each shell pair's Cartesian block then carried to the
/// solid harmonics, no pair screened. The same layout and the same values to
/// rounding.
#[must_use]
pub fn plane_wave_via_cartesian(basis: &BasisSet, s_points: &[[f64; 3]]) -> Vec<f64> {
    let views = SolidHarmonics::through(basis);
    s_points
        .iter()
        .flat_map(|&s| {
            [0, 1].map(|part| {
                via_cartesian(
                    basis,
                    &views,
                    || (),
                    |(), a, va, b, vb| cartesian_block(a, va, b, vb, s, part),
                )
            })
        })
        .flatten()
        .collect()
}

/// One axis's integrals `∫ x_A^i x_B^j exp(-a x_A² - b x_B²) exp(i s x)
/// dx`, `i <= la`, `j <= lb`, at `i (lb + 1) + j`, by Obara-Saika.
fn obara_saika_wave(
    la: usize,
    lb: usize,
    a: f64,
    b: f64,
    xa: f64,
    xb: f64,
    s: f64,
) -> Vec<Complex> {
    let p = a + b;
    let xp = (a * xa + b * xb) / p;
    let half = 0.5 / p;
    // X_PA + i s / 2p, X_PB + i s / 2p.
    let (pa, pb) = ([xp - xa, s * half], [xp - xb, s * half]);
    let d = lb + 1;
    let mut t = vec![[0.0; 2]; (la + 1) * d];
    let magnitude = (PI / p).sqrt() * (-a * b / p * (xa - xb).powi(2) - s * s / (4.0 * p)).exp();
    let (sin, cos) = (s * xp).sin_cos();
    t[0] = [magnitude * cos, magnitude * sin];
    let add = |x: Complex, y: Complex, scale: f64| [x[0] + scale * y[0], x[1] + scale * y[1]];
    for j in 0..lb {
        let below = if j > 0 { t[j - 1] } else { [0.0; 2] };
        t[j + 1] = add(mul(pb, t[j]), below, half * j as f64);
    }
    for i in 0..la {
        for j in 0..=lb {
            let down_i = if i > 0 { t[(i - 1) * d + j] } else { [0.0; 2] };
            let down_j = if j > 0 { t[i * d + j - 1] } else { [0.0; 2] };
            let up = add(mul(pa, t[i * d + j]), down_i, half * i as f64);
            t[(i + 1) * d + j] = add(up, down_j, half * j as f64);
        }
    }
    t
}

/// The contracted Cartesian block of two shells at `s`, its real part at
/// `part` 0 and its imaginary part at 1, `ncart_a × ncart_b` at `ia
/// ncart_b + ib`.
fn cartesian_block(
    a: &Shell,
    va: &SolidHarmonics,
    b: &Shell,
    vb: &SolidHarmonics,
    s: [f64; 3],
    part: usize,
) -> Vec<f64> {
    let (ca, cb) = (a.center(), b.center());
    let (ca, cb) = ([ca.x, ca.y, ca.z], [cb.x, cb.y, cb.z]);
    let d = vb.l() + 1;
    let mut block = vec![0.0; va.ncart() * vb.ncart()];
    for pa in a.primitives() {
        for pb in b.primitives() {
            let axes: [Vec<Complex>; 3] = std::array::from_fn(|k| {
                obara_saika_wave(va.l(), vb.l(), pa.exponent, pb.exponent, ca[k], cb[k], s[k])
            });
            let c = pa.coefficient * pb.coefficient;
            for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                for (ib, &[l, m, n]) in vb.powers().iter().enumerate() {
                    let z = mul(
                        axes[0][i * d + l],
                        mul(axes[1][j * d + m], axes[2][k * d + n]),
                    );
                    block[ia * vb.ncart() + ib] += c * z[part];
                }
            }
        }
    }
    block
}

#[cfg(test)]
#[expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
mod tests {
    use super::*;
    use fb_core::primitives::max_abs;

    use crate::shells::{assert_within, cross_block, tail_bound, through_i, two_shells};

    /// The scattering vectors the ladder takes, bohr⁻¹: zero, small and
    /// large, each off every axis.
    const S: [[f64; 3]; 3] = [[0.0; 3], [0.3, -0.2, 0.5], [2.0, 1.0, -1.5]];

    /// Every pair of momenta through i, contracted shells off every axis,
    /// against the Obara-Saika route: within 1e-14 of the block's largest
    /// element. Both sum the same few hundred products of magnitude at
    /// most the block's own, in another order.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: the plane wave's two routes on every pair of momenta through i"
    )]
    fn both_routes_agree_through_i() {
        let r = [0.96, -1.2, 1.28];
        for (la, lb) in through_i() {
            let basis = two_shells(
                (lb, &[1.9, 0.3], &[0.4, 0.7]),
                (la, &[0.8, 2.6], &[0.6, 0.5]),
                r,
            );
            let (got, want) = (plane_wave(&basis, &S), plane_wave_via_cartesian(&basis, &S));
            let scale = max_abs(&want).max(1e-300);
            assert_within(&got, &want, 1e-14 * scale, &format!("<{la}|{lb}>"));
        }
    }

    /// Just past `is_negligible`'s bound, where what it drops is largest,
    /// the unscreened route's whole cross block of every pair of momenta
    /// through i is under 1e-15 at every `s`, which the screened route
    /// leaves zero: diffuse exponents, and tight ones.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: the plane wave's full block of every pair of momenta through i"
    )]
    fn negligible_pairs_are_below_1e_15() {
        for (ea, eb) in [([0.8, 2.1], [1.3, 0.5]), ([800.0, 2100.0], [1300.0, 500.0])] {
            let mu = ea[0] * eb[1] / (ea[0] + eb[1]);
            for (la, lb) in through_i() {
                let distance = (tail_bound((la + lb) as usize) / mu).sqrt() * 1.0001;
                let r = [0.48, -0.6, 0.64].map(|c| c * distance);
                let basis = two_shells((lb, &eb, &[0.7, 0.4]), (la, &ea, &[0.3, 0.9]), r);
                let (got, via) = (plane_wave(&basis, &S), plane_wave_via_cartesian(&basis, &S));
                let tri = got.len() / (2 * S.len());
                for (t, (got, via)) in got.chunks_exact(tri).zip(via.chunks_exact(tri)).enumerate()
                {
                    assert!(cross_block(got, la, lb).iter().all(|&v| v == 0.0));
                    let largest = max_abs(&cross_block(via, la, lb));
                    assert!(
                        largest <= 1e-15,
                        "<{la}|{lb}>, mu {mu}, triangle {t}: {largest:e}"
                    );
                }
            }
        }
    }
}
