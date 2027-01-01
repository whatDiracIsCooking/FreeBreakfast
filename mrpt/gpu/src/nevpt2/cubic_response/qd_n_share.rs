//! Computes N's share of b^A at a QD state (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, "A QD state").
//!
//! It is D_A of N's part of L[W^P]_x, N = E^corr\[W^P\] + Φ^SA at the held
//! z^c, over a run of coordinates, from the QD product along their
//! tangents t_A at W^P.
//!
//! N's part of L_x at the moved orbitals and roots, in their own frame, is
//! the orbital source A's entries on the orbital rows and, from the raw
//! adjoint ȳ_r over the roots c_r (E^corr\[W\]'s and Φ^SA's), root r's
//! Q ȳ_r (Q = 1 − Σ_t c_t c_tᵀ) and a pair's c_s·ȳ_r − c_r·ȳ_s. The orbital
//! rows' derivatives are the product's Ȧ, as at one root
//! ([`super::n_share`]); the κ_oo rows are Ȧ's core–core and
//! virtual–virtual blocks, kept apart for z^c,A (eq. zcx at ε = diag f^SA).
//!
//! The roots move by e^𝒦 along the generator tangent
//! u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s), and with ẏ_r the raw
//! adjoint's tangent along (ḣ, Ḃ, u) and G_tr = c_t·ȳ_r the rows move by
//!
//! ```text
//! root r:  Q ẏ_r − Σ_t [u_t G_tr + c_t (u_t·ȳ_r)]
//! pair sr: c_s·ẏ_r − c_r·ẏ_s + u_s·ȳ_r − u_r·ȳ_s
//! ```
//!
//! The QD product's y is not ẏ but K*(M) in the root set's generators
//! (`hessian_product`'s "The QD product"), M = Σ_r ẏ_r c_rᵀ + M₀ with
//! M₀ = ½ Σ_t [ȳ_t u_tᵀ − (K_u ȳ_t) c_tᵀ], K* linear. Since
//! K*(Σ_r ẏ_r c_rᵀ)_r = ẏ_r − ½ Σ_t c_t (c_t·ẏ_r + c_r·ẏ_t), the
//! difference D = y − K*(M₀) has Q D_r = Q ẏ_r and
//! c_s·D_r − c_r·D_s = c_s·ẏ_r − c_r·ẏ_s, which are all the rows read of
//! ẏ: so the share takes ȳ beside the product, and K*(M₀) is formed on the
//! host from ȳ, u and the roots.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSlice, HostSliceMut, Part, part};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::adjoint::read;
use super::super::hessian_product::product_len;
use crate::functional::Functional;

/// What [`qd_n_share`] returns, each a coordinate's column after another.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct QdNShare {
    /// The (κ_nr, {ξ_r}, pairs) rows: Ȧ's entries over [`Pairs`]' packed
    /// order, every root's full layout side by side, then a row a pair
    /// r < s, s inner.
    pub rows: Vec<f64>,
    /// The κ_oo rows as Ȧ's core–core and virtual–virtual blocks, `n_mo²`
    /// column-major, antisymmetric, every other entry zero.
    pub koo: Vec<f64>,
}

/// Returns b^A's N share at a QD state over the coordinates of `product`.
///
/// `product` is a
/// [`super::super::hessian_product::qd_sc_hessian_product`]'s or
/// `qd_pc_hessian_product`'s at W^P and z^c along the tangents t_A whose
/// raw CI parts are `c_dot` (every root's, a coordinate's after another),
/// at the orthonormal `roots` and their raw adjoint `y_bar`
/// (E^corr\[W^P\]'s and Φ^SA's), each `n` roots of `n_det` side by side on
/// the host; the product read through the host end, a coordinate's Ȧ and y
/// at a time.
///
/// # Errors
/// `InvalidConfig` for a host end under one coordinate's Ȧ or y;
/// [`Pairs::new`]'s; a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(roots.len() % n_det, 0) && eq!(y_bar.len(), roots.len()),
    "ȳ is every root's"
)]
#[debug_requires(
    eq!(product.len() % product_len(f, roots.len()), 0)
        && eq!(
            c_dot.len(),
            product.len() / product_len(f, roots.len()) * roots.len()
        ),
    "the product and ċ are whole coordinates"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "b^A and the roots' small overlaps are held on the host"
)]
#[track_caller]
pub fn qd_n_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    product: Part<'_, f64>,
    ((roots, y_bar), n_det): ((&[f64], &[f64]), usize),
    c_dot: &[f64],
    host: &mut Option<H>,
) -> Result<QdNShare> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, bq, ny) = (m * m, c.aux * m * m, roots.len());
    let n = ny / n_det;
    let room = host.as_ref().map_or(0, HostSlice::len);
    if room < m2.max(ny) {
        return Err(Error::config(format!(
            "nevpt2 cubic QD N share: the host end holds {room} doubles, under the {} of one \
             coordinate's Ȧ or y",
            m2.max(ny)
        )));
    }
    let pairs = Pairs::new(m, c.core, c.act)?;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let k = product.len() / product_len(f, ny);
    let (y_at, a_at) = (k * (m2 + bq), k * (2 * m2 + bq + ny));
    let n_pairs = n * n.saturating_sub(1) / 2;
    let per = pairs.count() + ny + n_pairs;
    let at = Roots {
        c: roots.chunks(n_det).collect(),
        y_bar: y_bar.chunks(n_det).collect(),
        n_det,
    };
    // G_tr = c_t·ȳ_r.
    let g_tr: Vec<f64> = (0..n * n)
        .map(|i| dot(at.c[i % n], at.y_bar[i / n]))
        .collect();
    let (mut rows, mut koo) = (vec![0.0; k * per], vec![0.0; k * m2]);
    for x in 0..k {
        let a_dot = read(gpu, host, &part(&product, a_at + x * m2, m2))?;
        let y = read(gpu, host, &part(&product, y_at + x * ny, ny))?;
        let (column, oo) = (
            &mut rows[x * per..(x + 1) * per],
            &mut koo[x * m2..(x + 1) * m2],
        );
        orbital_rows(f, &pairs, &a_dot, column, oo);
        let raw: Vec<&[f64]> = c_dot[x * ny..(x + 1) * ny].chunks(n_det).collect();
        let moved = generator_tangents(&at, &raw);
        let y0 = k_star(&at.c, &m0_products(&at, &moved));
        let d: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                (y[r * n_det..(r + 1) * n_det].iter())
                    .zip(&y0[r])
                    .map(|(a, b)| a - b)
                    .collect()
            })
            .collect();
        root_rows(&at, &g_tr, &moved, &d, &mut column[pairs.count()..]);
    }
    Ok(QdNShare { rows, koo })
}

/// The roots c_r and their raw adjoint ȳ_r, a root a slice of `n_det`.
struct Roots<'a> {
    c: Vec<&'a [f64]>,
    y_bar: Vec<&'a [f64]>,
    n_det: usize,
}

impl Roots<'_> {
    /// Q v, Q = 1 − Σ_t c_t c_tᵀ.
    fn project(&self, v: &[f64]) -> Vec<f64> {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut out = v.to_vec();
        for c in &self.c {
            let along = dot(c, v);
            out.iter_mut().zip(*c).for_each(|(o, c)| *o -= along * c);
        }
        out
    }
}

/// A coordinate's generator tangents u_r and K_u ȳ_t, a root a vector.
struct Tangents {
    u: Vec<Vec<f64>>,
    ku: Vec<Vec<f64>>,
}

/// M₀'s products over the roots, `mc[r]` = M₀ c_r and `mtc[r]` = M₀ᵀ c_r.
struct Products {
    mc: Vec<Vec<f64>>,
    mtc: Vec<Vec<f64>>,
}

/// K*(M) over the roots `c`, M given by its products `m`.
///
/// Column r is (M − Mᵀ) c_r − ½ Σ_s c_s (c_s·M c_r − c_r·M c_s).
fn k_star(c: &[&[f64]], m: &Products) -> Vec<Vec<f64>> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (mc, mtc) = (&m.mc, &m.mtc);
    let n = c.len();
    (0..n)
        .map(|r| {
            let mut out: Vec<f64> = mc[r].iter().zip(&mtc[r]).map(|(a, b)| a - b).collect();
            for s in 0..n {
                let skew = 0.5 * (dot(c[s], &mc[r]) - dot(c[r], &mc[s]));
                out.iter_mut().zip(c[s]).for_each(|(o, x)| *o -= skew * x);
            }
            out
        })
        .collect()
}

/// A coordinate's orbital rows from its Ȧ: the pairs' entries into
/// `column`, the core–core and virtual–virtual ones into `oo`.
fn orbital_rows(f: &Functional, pairs: &Pairs, a_dot: &[f64], column: &mut [f64], oo: &mut [f64]) {
    let (m, c) = (f.n_mo(), &f.counts);
    let inactive = |p: usize| p < c.core || p >= c.core + c.act;
    let same = |p: usize, q: usize| (p < c.core) == (q < c.core);
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                column[at] = a_dot[p + m * q];
            } else if inactive(p) && inactive(q) && same(p, q) {
                oo[p + m * q] = a_dot[p + m * q];
                oo[q + m * p] = a_dot[q + m * p];
            }
        }
    }
}

/// u_r from a coordinate's raw ċ_r, `raw`, and K_u ȳ_t over the roots `at`.
#[expect(
    clippy::disallowed_macros,
    reason = "a root's vector is held on the host"
)]
fn generator_tangents(at: &Roots<'_>, raw: &[&[f64]]) -> Tangents {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (cs, gs, n_det) = (&at.c, &at.y_bar, at.n_det);
    let n = cs.len();
    // u_r, ξ_r = Q u_r and K_u ȳ_t = Σ_r [u_r (c_r·ȳ_t) − c_r (ξ_r·ȳ_t)].
    let u: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            let mut v = raw[r].to_vec();
            for s in 0..n {
                let sym = 0.5 * (dot(cs[s], raw[r]) + dot(cs[r], raw[s]));
                v.iter_mut().zip(cs[s]).for_each(|(o, c)| *o -= sym * c);
            }
            v
        })
        .collect();
    let xi: Vec<Vec<f64>> = u.iter().map(|v| at.project(v)).collect();
    let k_u = |g: &[f64]| {
        let mut out = vec![0.0; n_det];
        for r in 0..n {
            let (a, b) = (dot(cs[r], g), dot(&xi[r], g));
            for (i, o) in out.iter_mut().enumerate() {
                *o += a * u[r][i] - b * cs[r][i];
            }
        }
        out
    };
    let ku: Vec<Vec<f64>> = gs.iter().map(|g| k_u(g)).collect();
    Tangents { u, ku }
}

/// M₀'s products over the roots `at` from a coordinate's tangents `moved`.
#[expect(
    clippy::disallowed_macros,
    reason = "the roots' products are held on the host"
)]
fn m0_products(at: &Roots<'_>, moved: &Tangents) -> Products {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (cs, gs, n_det) = (&at.c, &at.y_bar, at.n_det);
    let (u, ku) = (&moved.u, &moved.ku);
    let n = cs.len();
    // M₀ c_r = ½ Σ_t ȳ_t (u_t·c_r) − ½ K_u ȳ_r and
    // M₀ᵀ c_r = ½ Σ_t [u_t (ȳ_t·c_r) − c_t ((K_u ȳ_t)·c_r)].
    let (mut mc, mut mtc) = (vec![vec![0.0; n_det]; n], vec![vec![0.0; n_det]; n]);
    for r in 0..n {
        for t in 0..n {
            let (a, b, e) = (dot(&u[t], cs[r]), dot(gs[t], cs[r]), dot(&ku[t], cs[r]));
            for i in 0..n_det {
                mc[r][i] += 0.5 * a * gs[t][i];
                mtc[r][i] += 0.5 * (b * u[t][i] - e * cs[t][i]);
            }
        }
        for (o, v) in mc[r].iter_mut().zip(&ku[r]) {
            *o -= 0.5 * v;
        }
    }
    Products { mc, mtc }
}

/// A coordinate's root and pair rows into `column`, past the orbital
/// ones, from D = y − K*(M₀), `d`, a root a vector, and G_tr, `g_tr`.
fn root_rows(at: &Roots<'_>, g_tr: &[f64], moved: &Tangents, d: &[Vec<f64>], column: &mut [f64]) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (cs, gs, n_det, u) = (&at.c, &at.y_bar, at.n_det, &moved.u);
    let n = cs.len();
    for r in 0..n {
        let mut row = at.project(&d[r]);
        for t in 0..n {
            let (g, along) = (g_tr[t + n * r], dot(&u[t], gs[r]));
            for (i, o) in row.iter_mut().enumerate() {
                *o -= g * u[t][i] + along * cs[t][i];
            }
        }
        column[r * n_det..(r + 1) * n_det].copy_from_slice(&row);
    }
    let mut pair = n * n_det;
    for r in 0..n {
        for s in r + 1..n {
            column[pair] =
                dot(cs[s], &d[r]) - dot(cs[r], &d[s]) + dot(&u[s], gs[r]) - dot(&u[r], gs[s]);
            pair += 1;
        }
    }
}
