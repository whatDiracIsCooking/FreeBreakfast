//! The grid response of a model functional, the end-to-end check that the
//! grid's nuclear derivatives are right: a functional simple enough to
//! differentiate in closed form, integrated on
//! [`MolecularGrid`](crate::molecule::MolecularGrid).
//!
//! **The model.** Each atom B carries one normalised s Gaussian,
//! `g_B(r) = (α_B/π)^{3/2} exp(−α_B |r − R_B|²)` with `α_B` fixed by its
//! element ([`EXPONENTS`](crate::response::EXPONENTS)), the density is
//! `ρ = Σ_B g_B`, and the functional is its integral on the grid,
//!
//! `F(R) = Σ_i w_i(R) f(ρ(r_i; R))`, `f(ρ) = ρ^{4/3}`,
//!
//! over every point i, which rides on its parent P: `r_i = R_P + s_i`, the
//! offset fixed ([`Riding`](crate::becke_d1::Riding)), and
//! `w_i = v_i W_P(r_i; R)`, its stamp volume `v_i` times its parent's Becke
//! weight, under the grid's [`Scheme`](crate::becke::Scheme), which every
//! function here passes to the weight derivatives. Integrated exactly, `ρ^{4/3}` of overlapping Gaussians still
//! varies with the geometry, as an exchange energy does.
//!
//! **The gradient** has the three terms of a real one. With
//! `x_B = r_i − R_B`, the density's explicit dependence on nucleus C,
//! `∂ρ/∂R_C = 2 α_C x_C g_C`, and its gradient along r,
//! `∇ρ = −Σ_B ∂ρ/∂R_B`,
//!
//! `dF/dR_C = Σ_i w_i f'(ρ_i) ∂ρ_i/∂R_C`  (explicit)
//! `       + Σ_{i on C} w_i f'(ρ_i) ∇ρ(r_i)`  (the points riding on C)
//! `       + Σ_i v_i (dW_P/dR_C)(r_i) f(ρ_i)`  (the weight derivatives,
//! [`weight_d1`](crate::becke_d1::weight_d1), riding included).
//!
//! The first two sum to zero over C point by point, and so does the third
//! (translation invariance); the explicit term alone does not, and its
//! distance from the full gradient is the error of a gradient that ignores
//! the grid.
//!
//! **The gradient, chunk by chunk.** [`gradient`](crate::response::gradient)
//! forms no `points × 3N` array. Its weight term is
//! [`weight_term`](crate::response::weight_term)'s, `Σ_i v_i e_i dW_P(r_i)`
//! over any per-point values `e_i`, here `f(ρ_i)`, an exchange-correlation
//! functional's `ρ_i ε_xc(r_i)`. Per chunk of points it builds the chunk's
//! neighbour lists ([`Neighbours`](crate::neighbours::Neighbours)) and
//! their local `dW_P` ([`weight_d1_local`](crate::becke_d1::weight_d1_local)),
//! and adds each point's `v_i e_i dW_P` at its listed nuclei alone: the
//! dense row is exactly 0 at every other ([`crate::becke_d1`]'s "Over a
//! list of nuclei"), so the sum is the dense one's, term for term. Each
//! point's list is built once per call, in its chunk, and serves that
//! chunk alone, so the lists are never held for the whole grid, and a
//! product fused the same way takes all its local derivatives over the
//! one chunk's lists. The explicit and riding terms keep their O(N) sums
//! over every Gaussian: the model's density is not screened.
//!
//! **The Hessian and the cubic** ([`hessian_times`](crate::response::hessian_times),
//! [`cubic_times`](crate::response::cubic_times)) take the same three terms
//! further, by directional derivatives along 3N-vectors `a`, `b`. A point's
//! term is `v_i W f(ρ)`, `W` its parent's Becke weight; write `X[a]` for
//! `X`'s derivative along `a`, `dX` for its gradient, and `a_B = a_P − a_B`
//! for the motion of `x_B = r_i − R_B` along `a` (zero for `B = P`). With
//! `g_B`'s derivatives in its offset, `∇g = −2α x g`,
//! `∇²g = (4α² x xᵀ − 2α) g` and
//! `∇³g[u, v] = (−8α³ (x·u)(x·v) x + 4α² ((u·v) x + (x·v) u + (x·u) v)) g`,
//! the density's are
//!
//! `ρ[a] = Σ_B ∇g_B · a_B`, `ρ[a, b] = Σ_B a_Bᵀ ∇²g_B b_B`,
//! `dρ = Σ_B J_B ∇g_B`, `dρ[a] = Σ_B J_B ∇²g_B a_B`,
//! `dρ[a, b] = Σ_B J_B ∇³g_B[a_B, b_B]`,
//!
//! `J_B u` the 3N-vector `+u` at block P and `−u` at block B: one point's
//! explicit and riding terms together. `φ = f(ρ)` takes the chain rule, and
//! the weight's `dW`, `dW[b]` and `dW[a, b]` are the rows of
//! [`weight_d1`](crate::becke_d1::weight_d1),
//! [`weight_d2_times`](crate::becke_d2::weight_d2_times) and
//! [`weight_d3_times`](crate::becke_d3::weight_d3_times). Then, per point,
//!
//! `H b = v (dW[b] φ + dW φ[b] + W[b] dφ) + v W dφ[b]`,
//!
//! `C(a, b) = v (dW[a, b] φ + W[a, b] dφ + dW[a] φ[b] + dW[b] φ[a]`
//! `        + W[a] dφ[b] + W[b] dφ[a] + dW φ[a, b]) + v W dφ[a, b]`,
//!
//! the third derivative of `F` contracted with `a` and `b`, its free index
//! last; neither forms a Hessian.
//!
//! **The Hessian and the cubic, chunk by chunk.** As the gradient, neither
//! forms a `points × 3N` array. Per chunk of points each builds the chunk's
//! neighbour lists once and, over them, the local `dW`, `dW[b]` and, for
//! the cubic, `dW[a]` and `dW[a, b]`
//! ([`weight_d1_local`](crate::becke_d1::weight_d1_local),
//! [`weight_d2_times_local`](crate::becke_d2::weight_d2_times_local),
//! [`weight_d3_times_local`](crate::becke_d3::weight_d3_times_local)),
//! each 3 values per listed nucleus. A point's vector terms, `v dW[b] φ`
//! and the like, are added at its listed nuclei alone, and its scalars
//! `W[a] = dW · a`, `W[b] = dW · b` and `W[a, b] = dW[b] · a` are the
//! local rows dotted with the listed blocks of `a` and `b`: every dense
//! row is exactly 0 off the list ([`crate::becke_d1`]'s "Over a list of
//! nuclei", [`crate::becke_d2`]'s and [`crate::becke_d3`]'s "Over a
//! neighbour list"), so both are the dense sums with exact zeros left
//! out. The density's terms, `φ[a]`, `dφ[b]` and the rest, keep their
//! O(N) sums of `J_B` vectors over every Gaussian, as in the gradient.
//!
//! Parallel over fixed chunks of points on the caller's rayon pool; each
//! chunk accumulates its own sums, and the chunks are added in point order,
//! so a result does not depend on the thread count. Each function runs
//! them a fixed group at a time, adding each group's sums in order before
//! the next, so it holds a group's partial sums, not one per chunk of the
//! grid, and no buffer grows with the points times N.

use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::becke_d1::weight_d1_local;
use crate::becke_d2::weight_d2_times_local;
use crate::becke_d3::weight_d3_times_local;
use crate::molecule::MolecularGrid;
use crate::neighbours::Neighbours;

/// Each element's Gaussian exponent `α_Z` in bohr⁻², H to Ne at
/// `EXPONENTS[Z − 1]`: about the inverse square of the Bragg radius,
/// rounded, so that neighbours' Gaussians overlap at bond lengths. A
/// model's choice, fitted to nothing.
pub const EXPONENTS: [f64; 10] = [1.0, 1.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

/// The points one parallel task takes.
const CHUNK: usize = 1024;

/// The chunks [`gradient`], [`hessian_times`] and [`cubic_times`] each
/// run in parallel before adding their sums, so that each holds at most
/// this many partial sums.
const GROUP: usize = 64;

/// `z`'s exponent, [`EXPONENTS`]'s entry.
///
/// # Errors
///
/// `Unsupported` for a charge past Ne.
pub fn exponent(z: u32) -> Result<f64> {
    match z {
        1..=10 => Ok(EXPONENTS[z as usize - 1]),
        _ => Err(Error::unsupported(format!(
            "fb_grid::response: no model exponent for Z = {z} (H to Ne, Z = 1..=10)"
        ))),
    }
}

/// `[f, f', f'', f''']` of `f(ρ) = ρ^{4/3}` at `rho`; all zero at
/// `ρ <= 0`, where every term they enter carries a power of `ρ` that
/// vanishes.
pub fn functional_d(rho: f64) -> [f64; 4] {
    if rho <= 0.0 {
        return [0.0; 4];
    }
    let c = rho.cbrt();
    [
        rho * c,
        4.0 / 3.0 * c,
        4.0 / 9.0 / (c * c),
        -8.0 / 27.0 / (rho * c * c),
    ]
}

/// The gradient of `F` (module doc) along each nuclear coordinate,
/// `3 C + k` for coordinate k of nucleus C, split by term.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// The density's explicit dependence on the nuclei: the gradient of a
    /// fixed grid.
    pub explicit: Vec<f64>,
    /// The points riding on their atoms.
    pub riding: Vec<f64>,
    /// The Becke weights' derivatives.
    pub weight: Vec<f64>,
}

impl Gradient {
    /// The full gradient, the three terms summed.
    pub fn total(&self) -> Vec<f64> {
        (0..self.explicit.len())
            .map(|c| self.explicit[c] + self.riding[c] + self.weight[c])
            .collect()
    }
}

/// `F` on `grid`.
///
/// # Errors
///
/// [`exponent`]'s for the first charge past Ne.
pub fn energy(grid: &MolecularGrid) -> Result<f64> {
    let model = Model::new(grid)?;
    let natm = grid.nuclei.len();
    let sums: Vec<f64> = chunks(grid.points.len())
        .into_par_iter()
        .map_init(
            || vec![0.0; natm],
            |g, range| {
                range
                    .map(|i| {
                        let rho = model.gaussians(grid.points[i], g);
                        grid.weights[i] * functional_d(rho)[0]
                    })
                    .sum::<f64>()
            },
        )
        .collect();
    Ok(sums.iter().sum())
}

/// `F`'s gradient on `grid`, by term: the weight term [`weight_term`]'s
/// at `e_i = f(ρ_i)`, fused over each point's neighbour list (module doc,
/// "The gradient, chunk by chunk").
///
/// # Errors
///
/// [`exponent`]'s for the first charge past Ne.
pub fn gradient(grid: &MolecularGrid) -> Result<Gradient> {
    let model = Model::new(grid)?;
    let natm = grid.nuclei.len();
    let n3 = 3 * natm;
    let (riding, _) = grid.riding_screened();
    // The per-point values the weight term takes, one f64 a point.
    let mut values = vec![0.0; grid.points.len()];
    let mut sum = Gradient {
        explicit: vec![0.0; n3],
        riding: vec![0.0; n3],
        weight: Vec::new(),
    };
    for group in chunks(grid.points.len()).chunks(GROUP) {
        // At most GROUP partial explicit and riding gradients of 6N values,
        // whatever the number of points.
        let ends = (group[0].start, group[group.len() - 1].end);
        let parts: Vec<[Vec<f64>; 2]> = group
            .par_iter()
            .zip(values[ends.0..ends.1].par_chunks_mut(CHUNK))
            .map_init(
                || vec![0.0; natm],
                |g, (range, e)| {
                    let mut part = [vec![0.0; n3], vec![0.0; n3]];
                    for (e_i, i) in e.iter_mut().zip(range.clone()) {
                        let r = grid.points[i];
                        let rho = model.gaussians(r, g);
                        let [f, f1, ..] = functional_d(rho);
                        *e_i = f;
                        let wf1 = grid.weights[i] * f1;
                        let p = riding[i].parent;
                        for (c, (nucleus, (alpha, g_c))) in grid
                            .nuclei
                            .iter()
                            .zip(model.alpha.iter().zip(g.iter()))
                            .enumerate()
                        {
                            let scale = 2.0 * alpha * g_c * wf1;
                            for (k, (r_k, n_k)) in r.iter().zip(nucleus).enumerate() {
                                // w f' ∂ρ/∂R_C, and its negative into the
                                // parent's column, w f' ∇ρ.
                                let d = scale * (r_k - n_k);
                                part[0][3 * c + k] += d;
                                part[1][3 * p + k] -= d;
                            }
                        }
                    }
                    part
                },
            )
            .collect();
        for [explicit, riding] in &parts {
            for (s, p) in [(&mut sum.explicit, explicit), (&mut sum.riding, riding)] {
                s.iter_mut().zip(p).for_each(|(s, p)| *s += p);
            }
        }
    }
    sum.weight = weight_term(grid, &values)?;
    Ok(sum)
}

/// `Σ_i v_i e_i dW_P(r_i)`, the weight term of a gradient whose point i
/// contributes `v_i W_P(r_i) e_i` (`e_i = f(ρ_i)` for the model functional,
/// `ρ_i ε_xc(r_i)` for an exchange-correlation one), along each nuclear
/// coordinate `3 C + k`, `values` holding one `e_i` per point of `grid`.
/// Fused as [`gradient`]'s weight term (module doc, "The gradient, chunk by
/// chunk"): per chunk the chunk's neighbour lists and their local `dW_P`
/// ([`weight_d1_local`]), each point's `v_i e_i dW_P` added at its listed
/// nuclei alone, so no buffer grows with the points times N, and the
/// chunks added in point order, so the result does not depend on the
/// thread count. On a screened grid ([`MolecularGrid::screened`]) the lists
/// are the screen's and `dW_P` the screened weight's, each point's kept
/// nuclei taken as fixed: the jump of `W_P` where a nucleus crosses τ is in
/// no derivative.
///
/// # Errors
///
/// [`weight_d1_local`]'s, a charge past the radii table.
///
/// # Panics
///
/// If `values` is not one value per point of `grid`.
pub fn weight_term(grid: &MolecularGrid, values: &[f64]) -> Result<Vec<f64>> {
    assert_eq!(values.len(), grid.points.len(), "one value per point");
    let n3 = 3 * grid.nuclei.len();
    let (riding, volumes) = grid.riding_screened();
    let (charges, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);
    let mut sum = vec![0.0; n3];
    for group in chunks(grid.points.len()).chunks(GROUP) {
        // At most GROUP partial sums of 3N values, whatever the number of
        // points.
        let parts: Vec<Vec<f64>> = group
            .par_iter()
            .map(|range| -> Result<Vec<f64>> {
                // The chunk's buffers, sized by CHUNK and n_max alone: its
                // lists (at most CHUNK n_max indices) and its local dW (3
                // values per listed nucleus, at most 3 CHUNK n_max).
                let points = &riding[range.clone()];
                let lists = Neighbours::screened(charges, nuclei, scheme, points, grid.screen)?;
                let dw = weight_d1_local(charges, nuclei, scheme, points, &lists)?;
                let offsets = lists.offsets();
                let mut part = vec![0.0; n3];
                for (j, i) in range.clone().enumerate() {
                    // v e dW at the listed nuclei, the only ones its
                    // derivative is not exactly 0 at.
                    let ve = volumes[i] * values[i];
                    let block = &dw[3 * offsets[j]..3 * offsets[j + 1]];
                    for (&c, dw_c) in lists.list(j).iter().zip(block.chunks_exact(3)) {
                        for (out, dw) in part[3 * c..3 * c + 3].iter_mut().zip(dw_c) {
                            *out += ve * dw;
                        }
                    }
                }
                Ok(part)
            })
            .collect::<Result<_>>()?;
        add_in_order(&mut sum, &parts);
    }
    Ok(sum)
}

/// `F`'s Hessian times `b`, `H b`, every grid-response term included
/// (module doc), along each nuclear coordinate `3 C + k`: its weight terms
/// fused over each point's neighbour list (module doc, "The Hessian and
/// the cubic, chunk by chunk").
///
/// # Errors
///
/// [`exponent`]'s for the first charge past Ne.
///
/// # Panics
///
/// If `b` is not one value per nuclear coordinate.
pub fn hessian_times(grid: &MolecularGrid, b: &[f64]) -> Result<Vec<f64>> {
    let model = Model::new(grid)?;
    let natm = grid.nuclei.len();
    let n3 = 3 * natm;
    assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
    let (riding, volumes) = grid.riding();
    let (charges, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);

    let mut sum = vec![0.0; n3];
    for group in chunks(grid.points.len()).chunks(GROUP) {
        // At most GROUP partial products of 3N values, whatever the number
        // of points.
        let parts: Vec<Vec<f64>> = group
            .par_iter()
            .map_init(
                || vec![0.0; natm],
                |g, range| -> Result<Vec<f64>> {
                    // The chunk's buffers, sized by CHUNK and n_max alone:
                    // its lists (at most CHUNK n_max indices) and its local
                    // dW and dW[b] (each 3 values per listed nucleus, at
                    // most 3 CHUNK n_max); with g's N Gaussians and the
                    // part's 3N sums, none grows with the points.
                    let points = &riding[range.clone()];
                    let lists = Neighbours::new(charges, nuclei, scheme, points)?;
                    let d1 = weight_d1_local(charges, nuclei, scheme, points, &lists)?;
                    let d2b = weight_d2_times_local(charges, nuclei, scheme, points, &lists, b)?;
                    let offsets = lists.offsets();
                    let mut out = vec![0.0; n3];
                    for (j, i) in range.clone().enumerate() {
                        let point = model.point(grid.points[i], riding[i].parent, g);
                        let [f, f1, f2, _] = functional_d(point.rho);
                        let (v, w) = (volumes[i], grid.weights[i]);
                        let (list, listed) = (lists.list(j), 3 * offsets[j]..3 * offsets[j + 1]);
                        let (dw, d2b) = (&d1[listed.clone()], &d2b[listed]);
                        let wb = listed_dot(list, dw, b);
                        let rho_b = point.sum(|x| dot3(x.d1(), x.moved(b)));
                        // v (dW[b] φ + dW φ[b]) at the listed nuclei, the
                        // only ones either is not exactly 0 at.
                        for (&c, (d2, d1)) in
                            list.iter().zip(d2b.chunks_exact(3).zip(dw.chunks_exact(3)))
                        {
                            for (k, o) in out[3 * c..3 * c + 3].iter_mut().enumerate() {
                                *o += v * (f * d2[k] + f1 * rho_b * d1[k]);
                            }
                        }
                        // v W[b] f' dρ + v W (f'' ρ[b] dρ + f' dρ[b]).
                        let (c_g, c_b) = (v * wb * f1 + w * f2 * rho_b, w * f1);
                        point.ride(&mut out, |x| {
                            let (d1, d2) = (x.d1(), x.d2(x.moved(b)));
                            [0, 1, 2].map(|k| c_g * d1[k] + c_b * d2[k])
                        });
                    }
                    Ok(out)
                },
            )
            .collect::<Result<_>>()?;
        add_in_order(&mut sum, &parts);
    }
    Ok(sum)
}

/// `F`'s third derivatives contracted with `a` and `b`, `C(a, b)`, every
/// grid-response term included (module doc), along each nuclear
/// coordinate `3 C + k`: the derivative of [`hessian_times`]`(grid, b)`
/// along `a`, its weight terms fused over each point's neighbour list
/// (module doc, "The Hessian and the cubic, chunk by chunk").
///
/// # Errors
///
/// [`exponent`]'s for the first charge past Ne.
///
/// # Panics
///
/// If `a` or `b` is not one value per nuclear coordinate.
pub fn cubic_times(grid: &MolecularGrid, a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    let model = Model::new(grid)?;
    let natm = grid.nuclei.len();
    let n3 = 3 * natm;
    assert_eq!(a.len(), n3, "a is one value per nuclear coordinate");
    assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
    let (riding, volumes) = grid.riding();
    let (charges, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);

    let mut sum = vec![0.0; n3];
    for group in chunks(grid.points.len()).chunks(GROUP) {
        // At most GROUP partial contractions of 3N values, whatever the
        // number of points.
        let parts: Vec<Vec<f64>> = group
            .par_iter()
            .map_init(
                || vec![0.0; natm],
                |g, range| -> Result<Vec<f64>> {
                    // The chunk's buffers, sized by CHUNK and n_max alone:
                    // its lists (at most CHUNK n_max indices) and its local
                    // dW, dW[a], dW[b] and dW[a, b] (each 3 values per
                    // listed nucleus, at most 3 CHUNK n_max); with g's N
                    // Gaussians and the part's 3N sums, none grows with the
                    // points.
                    let points = &riding[range.clone()];
                    let lists = Neighbours::new(charges, nuclei, scheme, points)?;
                    let d1 = weight_d1_local(charges, nuclei, scheme, points, &lists)?;
                    let d2a = weight_d2_times_local(charges, nuclei, scheme, points, &lists, a)?;
                    let d2b = weight_d2_times_local(charges, nuclei, scheme, points, &lists, b)?;
                    let d3 = weight_d3_times_local(charges, nuclei, scheme, points, &lists, a, b)?;
                    let offsets = lists.offsets();
                    let mut out = vec![0.0; n3];
                    for (j, i) in range.clone().enumerate() {
                        let point = model.point(grid.points[i], riding[i].parent, g);
                        let [f, f1, f2, f3] = functional_d(point.rho);
                        let (v, w) = (volumes[i], grid.weights[i]);
                        let (list, listed) = (lists.list(j), 3 * offsets[j]..3 * offsets[j + 1]);
                        let (dw, d2a, d2b, d3) = (
                            &d1[listed.clone()],
                            &d2a[listed.clone()],
                            &d2b[listed.clone()],
                            &d3[listed],
                        );
                        let (wa, wb, wab) = (
                            listed_dot(list, dw, a),
                            listed_dot(list, dw, b),
                            listed_dot(list, d2b, a),
                        );
                        let rho_a = point.sum(|x| dot3(x.d1(), x.moved(a)));
                        let rho_b = point.sum(|x| dot3(x.d1(), x.moved(b)));
                        let rho_ab = point.sum(|x| dot3(x.d2(x.moved(a)), x.moved(b)));
                        // v (dW[a, b] φ + dW[a] φ[b] + dW[b] φ[a] + dW φ[a, b])
                        // at the listed nuclei, the only ones any is not
                        // exactly 0 at.
                        let phi_ab = f2 * rho_a * rho_b + f1 * rho_ab;
                        for (n, &c) in list.iter().enumerate() {
                            for (k, o) in out[3 * c..3 * c + 3].iter_mut().enumerate() {
                                let l = 3 * n + k;
                                *o += v
                                    * (f * d3[l]
                                        + f1 * (rho_b * d2a[l] + rho_a * d2b[l])
                                        + phi_ab * dw[l]);
                            }
                        }
                        // v (W[a, b] dφ + W[a] dφ[b] + W[b] dφ[a]) + v W dφ[a, b],
                        // gathered by the density's derivative each multiplies.
                        let c_g = v * (wab * f1 + wa * f2 * rho_b + wb * f2 * rho_a)
                            + w * (f3 * rho_a * rho_b + f2 * rho_ab);
                        let c_a = v * wb * f1 + w * f2 * rho_b;
                        let c_b = v * wa * f1 + w * f2 * rho_a;
                        let c_ab = w * f1;
                        point.ride(&mut out, |x| {
                            let (ua, ub) = (x.moved(a), x.moved(b));
                            let (d1, d2a, d2b, d3) = (x.d1(), x.d2(ua), x.d2(ub), x.d3(ua, ub));
                            [0, 1, 2]
                                .map(|k| c_g * d1[k] + c_a * d2a[k] + c_b * d2b[k] + c_ab * d3[k])
                        });
                    }
                    Ok(out)
                },
            )
            .collect::<Result<_>>()?;
        add_in_order(&mut sum, &parts);
    }
    Ok(sum)
}

/// A group's sums added into `sum` in point order.
fn add_in_order(sum: &mut [f64], parts: &[Vec<f64>]) {
    for part in parts {
        sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
    }
}

/// `row · x` over one point's listed nuclei: `row` its local values in
/// [`Neighbours`]' layout, three per listed nucleus, `x` a 3N-vector, of
/// which the listed blocks are read; the dense dot product, the exact
/// zeros off the list left out.
pub(crate) fn listed_dot(list: &[usize], row: &[f64], x: &[f64]) -> f64 {
    list.iter()
        .zip(row.chunks_exact(3))
        .flat_map(|(&c, r)| r.iter().zip(&x[3 * c..3 * c + 3]).map(|(r, x)| r * x))
        .sum()
}

fn dot3(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

/// The points `0..n` in consecutive chunks of [`CHUNK`].
fn chunks(n: usize) -> Vec<std::ops::Range<usize>> {
    (0..n)
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(n))
        .collect()
}

/// Each nucleus's Gaussian: its position, exponent and normalisation.
struct Model<'a> {
    nuclei: &'a [[f64; 3]],
    alpha: Vec<f64>,
    norm: Vec<f64>,
}

impl<'a> Model<'a> {
    fn new(grid: &'a MolecularGrid) -> Result<Self> {
        let alpha = grid
            .charges
            .iter()
            .map(|&z| exponent(z))
            .collect::<Result<Vec<f64>>>()?;
        let norm = alpha
            .iter()
            .map(|a| (a / std::f64::consts::PI).powf(1.5))
            .collect();
        Ok(Self {
            nuclei: &grid.nuclei,
            alpha,
            norm,
        })
    }

    /// Each `g_B(r)` into `out`, and their sum `ρ(r)`.
    fn gaussians(&self, r: [f64; 3], out: &mut [f64]) -> f64 {
        let mut rho = 0.0;
        for (b, g) in out.iter_mut().enumerate() {
            let d2: f64 = (0..3).map(|k| (r[k] - self.nuclei[b][k]).powi(2)).sum();
            *g = self.norm[b] * (-self.alpha[b] * d2).exp();
            rho += *g;
        }
        rho
    }

    /// The point `r` riding on `parent`, each `g_B(r)` into `g`.
    fn point<'g>(&self, r: [f64; 3], parent: usize, g: &'g mut [f64]) -> Point<'_, 'g> {
        let rho = self.gaussians(r, g);
        Point {
            model: self,
            r,
            parent,
            g,
            rho,
        }
    }
}

/// One point's Gaussians, for the sums over B of its density's
/// derivatives (module doc).
struct Point<'m, 'g> {
    model: &'m Model<'m>,
    r: [f64; 3],
    parent: usize,
    g: &'g [f64],
    rho: f64,
}

impl Point<'_, '_> {
    /// Each Gaussian but the parent's, whose offset is fixed.
    fn others(&self) -> impl Iterator<Item = Offset> + '_ {
        (0..self.g.len()).filter(|&b| b != self.parent).map(|b| {
            let n = self.model.nuclei[b];
            Offset {
                parent: self.parent,
                b,
                x: [0, 1, 2].map(|k| self.r[k] - n[k]),
                alpha: self.model.alpha[b],
                g: self.g[b],
            }
        })
    }

    /// `Σ_B term(B)`.
    fn sum(&self, term: impl Fn(&Offset) -> f64) -> f64 {
        self.others().map(|x| term(&x)).sum()
    }

    /// `out += Σ_B J_B term(B)`.
    fn ride(&self, out: &mut [f64], term: impl Fn(&Offset) -> [f64; 3]) {
        for x in self.others() {
            let u = term(&x);
            for k in 0..3 {
                out[3 * x.parent + k] += u[k];
                out[3 * x.b + k] -= u[k];
            }
        }
    }
}

/// One Gaussian `g_B` at one point: its offset `x = r − R_B`, exponent
/// and value.
struct Offset {
    parent: usize,
    b: usize,
    x: [f64; 3],
    alpha: f64,
    g: f64,
}

impl Offset {
    /// `a_B = a_P − a_B`, the offset's motion along `a`.
    fn moved(&self, a: &[f64]) -> [f64; 3] {
        [0, 1, 2].map(|k| a[3 * self.parent + k] - a[3 * self.b + k])
    }

    /// `∇g`.
    fn d1(&self) -> [f64; 3] {
        let c = -2.0 * self.alpha * self.g;
        self.x.map(|x| c * x)
    }

    /// `∇²g u`.
    fn d2(&self, u: [f64; 3]) -> [f64; 3] {
        let (a, xu) = (self.alpha, dot3(self.x, u));
        [0, 1, 2].map(|k| self.g * (4.0 * a * a * self.x[k] * xu - 2.0 * a * u[k]))
    }

    /// `∇³g[u, v]`.
    fn d3(&self, u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
        let a = self.alpha;
        let (xu, xv, uv) = (dot3(self.x, u), dot3(self.x, v), dot3(u, v));
        [0, 1, 2].map(|k| {
            self.g
                * (-8.0 * a * a * a * xu * xv * self.x[k]
                    + 4.0 * a * a * (uv * self.x[k] + xv * u[k] + xu * v[k]))
        })
    }
}
