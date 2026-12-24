//! The nuclear gradient of an LDA's, a GGA's or a meta-GGA's
//! exchange-correlation energy at a fixed, closed-shell AO density matrix D, every
//! grid-response term included: PySCF's `grad.rks` with
//! `grid_response=True` (`get_vxc_full_response`) for the xc part alone.
//!
//! **The energy** is [`ks`](crate::ks)'s,
//!
//! ```text
//! E_xc(R) = Σ_g w_g(R) e(ρ_g, σ_g),   ρ_g = Σ_μν D_μν φ_μ(r_g) φ_ν(r_g),
//! ```
//!
//! `σ = |∇ρ|²` (an LDA's e ignores it), with D's elements held fixed (they
//! do not move with the geometry), each AO `φ_μ(r) = χ_μ(r − R_A)` riding
//! on its atom A = `a(μ)`, each point riding on its parent P, `r_g = R_P +
//! s_g` with the offset `s_g` fixed, and its weight `w_g = v_g W_P(r_g;
//! R)`, its stamp volume times its parent's partition weight, as in
//! [`crate::response`].
//!
//! **The gradient.** Along nucleus C, with `vrho = ∂e/∂ρ`, `vsigma =
//! ∂e/∂σ` and `u = 2 vsigma ∇ρ` (so `de = vrho dρ + u · d∇ρ`, from `dσ = 2
//! ∇ρ · d∇ρ`),
//!
//! ```text
//! dE_xc/dR_C = Σ_g (dw_g/dR_C) e_g + Σ_g w_g (vrho_g dρ_g/dR_C + u_g · d∇ρ_g/dR_C).
//! ```
//!
//! ρ and ∇ρ move two ways. Their AOs on C move, `∂φ_μ/∂R_C = −δ_{a(μ)C}
//! ∇φ_μ`, so (D symmetric), along axis k,
//!
//! ```text
//! ∂ρ/∂R_Ck    = −2 Σ_{μ on C} ∂_kφ_μ (φD)_μ,
//! ∂∂_jρ/∂R_Ck = −2 Σ_{μ on C} [ ∂_k∂_jφ_μ (φD)_μ + ∂_kφ_μ (∂_jφ D)_μ ],
//! ```
//!
//! `(φD)_μ = Σ_ν φ_ν D_νμ` and `(∂_jφ D)_μ = Σ_ν ∂_jφ_ν D_νμ`, from
//! `∂_jρ = 2 Σ_μν D_μν ∂_jφ_μ φ_ν` with both factors moving. And a point
//! riding on C moves with it, `dr_g/dR_C = δ_{PC}`, adding `δ_{PC} ∇ρ` to
//! dρ and `δ_{PC} ∇∇ρ` to d∇ρ, `∇ρ = 2 Σ_μ ∇φ_μ (φD)_μ` and
//! `∂_k∂_jρ = 2 Σ_μ [ ∂_k∂_jφ_μ (φD)_μ + ∂_kφ_μ (∂_jφ D)_μ ]` (the same
//! sum over every μ; [`crate::ks_density`]'s module doc). Both are one
//! per-AO quantity, at each point
//!
//! ```text
//! t_μk = vrho ∂_kφ_μ (φD)_μ + Σ_j u_j [ ∂_k∂_jφ_μ (φD)_μ + ∂_kφ_μ (∂_jφ D)_μ ]
//!      = ∂_kφ_μ [ vrho (φD)_μ + (yD)_μ ] + (φD)_μ Σ_j u_j ∂_k∂_jφ_μ,
//! ```
//!
//! `y_ν = Σ_j u_j ∂_jφ_ν`, so that `Σ_j u_j (∂_jφ D)_μ = (yD)_μ`, one
//! product with D beside φD's. So the gradient is three terms, reported
//! apart in [`Gradient`](crate::response::Gradient) as the model's are:
//!
//! ```text
//! explicit_Ck = −2 Σ_g w_g Σ_{μ on C} t_μk(r_g),
//! riding_Ck   = +Σ_{g on C} w_g 2 Σ_μ t_μk(r_g)
//!             = +Σ_{g on C} w_g [ vrho ∂_kρ + Σ_j ∂_k∂_jρ u_j ](r_g),
//! weight_C    = Σ_g v_g e_g dW_P(r_g)/dR_C,
//! ```
//!
//! the explicit term the gradient of a fixed grid, the weight term
//! [`response::weight_term`](crate::response::weight_term)'s at `e_g`, its
//! own riding (`W_P` at the moving point) included. An LDA's `u` is 0 and
//! `t_μk` its first term alone. A meta-GGA's e takes `τ = ½ Σ_μν D_μν ∇φ_μ ·
//! ∇φ_ν` too, `de` gaining `vtau dτ` with `vtau = ∂e/∂τ`; by the same two
//! motions `∂τ/∂R_Ck = −Σ_{μ on C} Σ_j ∂_k∂_jφ_μ (∂_jφ D)_μ + δ_{PC} ∂_kτ`
//! with `∂_kτ` that sum over every μ, so `t_μk` gains
//!
//! ```text
//! ½ vtau Σ_j ∂_k∂_jφ_μ (∂_jφ D)_μ,
//! ```
//!
//! and the three terms keep their form. Summed over C, the explicit term is
//! `−Σ_g w_g 2 Σ_μ t_μk` and the riding term its negative, point by point;
//! the weight term sums to zero by the partition's translation invariance,
//! so the whole gradient does (`tests/ks_gradient.rs`).
//!
//! **Chunk by chunk**, as [`ks::vxc`](crate::ks::vxc): the points in chunks
//! of [`CHUNK`](crate::ks_density::CHUNK), each its AO block through one
//! derivative past the functional's [`order`](crate::ks::order) (first
//! derivatives for an LDA, second for a GGA or a meta-GGA;
//! [`Ao::eval_chunk`](crate::ao::Ao::eval_chunk)) and
//! [`ks::chunk`](crate::ks::chunk), which gives ρ, ∇ρ, `e` and its
//! partials at each point and leaves φD, and for a meta-GGA ∇φD, beside the
//! AOs. A GGA's chunk then
//! forms `y` and `yD`, its one further `n nao²` product. Then one pass over
//! the AOs and points: `t_μk(r_g)`, weighted, adds `−2 w_g t_μk` to the
//! explicit term at `a(μ)` and `2 w_g t_μk` to the riding term at the
//! point's parent. Each chunk keeps its own sums of `6N` values and writes
//! its points' `e_g`; chunks run on the caller's rayon pool a fixed group
//! at a time and are added in point order, and the weight term takes the
//! `e_g` of every point, one value each, so the result does not depend on
//! the thread count and no buffer grows with the points times `nao` beyond
//! a chunk's. No threshold unless asked, as [`crate::ks`]: at a cutoff
//! ([`gradient_masked`](crate::ks_gradient::gradient_masked)) each chunk's
//! AO block, products and pass over the AOs run over those whose values or
//! derivatives through the block's order can exceed it there
//! ([`crate::ks_density`], "The surviving AOs"). The explicit and riding
//! terms take the same `t_μk`, so they cancel over C under any mask.

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, PAIRS};
use crate::ks::{self, order, products};
use crate::ks_density::{Blocks, CHUNK};
use crate::molecule::MolecularGrid;
use crate::response::{Gradient, weight_term};
use crate::xc::Functional;

/// The chunks [`gradient`] runs in parallel before adding their sums, so
/// that it holds at most this many partial gradients.
const GROUP: usize = 64;

/// `dE_xc/dR` of `functional` at `dm` (`nao × nao`, symmetric, either index
/// order, its elements fixed) on `grid`, along each nuclear coordinate
/// `3 C + k`, split by term (module doc): `basis` is the placed basis the
/// AOs are, on `grid`'s nuclei in their order, its atom map telling each
/// AO's atom.
///
/// # Errors
///
/// [`weight_term`]'s.
///
/// # Panics
///
/// If `basis` does not group its shells by `grid`'s atoms, or `dm` is not
/// `nao × nao`.
pub fn gradient(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
) -> Result<Gradient> {
    gradient_masked(grid, basis, dm, functional, None)
}

/// [`gradient`] with each chunk's work over the AOs whose values or
/// derivatives, through one past the density's order, can exceed `cutoff`
/// in it ([`Ao::screen`]); at `None` over every AO, [`gradient`] itself.
///
/// # Errors
///
/// As [`gradient`].
///
/// # Panics
///
/// As [`gradient`], or if `cutoff` is not positive.
pub fn gradient_masked(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    cutoff: Option<f64>,
) -> Result<Gradient> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let ao = Ao::new(basis);
    let nao = ao.nao();
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    // Each AO's atom, and each point's parent.
    let atom_of = ao.atoms();
    let mut parent = vec![0; grid.points.len()];
    for (atom, range) in grid.ranges.iter().enumerate() {
        parent[range.clone()].fill(atom);
    }

    let n3 = 3 * natm;
    // The AOs through one derivative past the density's (module doc).
    let ao_order = order(functional) + 1;
    let gga = order(functional) > 0;
    let blocks = Blocks::new(&ao, ao_order, cutoff);
    let ranges: Vec<std::ops::Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    let mut values = vec![0.0; grid.points.len()];
    let mut sum = Gradient {
        explicit: vec![0.0; n3],
        riding: vec![0.0; n3],
        weight: Vec::new(),
    };
    for group in ranges.chunks(GROUP) {
        let ends = (group[0].start, group[group.len() - 1].end);
        let parts: Vec<[Vec<f64>; 2]> = group
            .par_iter()
            .zip(values[ends.0..ends.1].par_chunks_mut(CHUNK))
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(ao_chunk, phi_d, sub): &mut (Vec<f64>, Vec<f64>, Vec<f64>), (range, e)| {
                    let points = &grid.points[range.clone()];
                    let n = points.len();
                    let kept = blocks.eval(points, ao_chunk);
                    let (nao, dm) = (kept.len(), kept.restrict(dm, sub));
                    let atom_of = kept.of(&atom_of);
                    phi_d.resize(n * nao * products(functional), 0.0);
                    let (density, xc) = ks::chunk(ao_chunk, n, nao, dm, functional, phi_d);
                    let wv: Vec<f64> = (0..n)
                        .map(|p| grid.weights[range.start + p] * xc[p].vrho)
                        .collect();
                    // w u = 2 w vsigma ∇ρ, a GGA's alone.
                    let wu: Vec<[f64; 3]> = if gga {
                        (0..n)
                            .map(|p| {
                                let s = 2.0 * grid.weights[range.start + p] * xc[p].vsigma;
                                density.grad[p].map(|g| s * g)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    for (e, x) in e.iter_mut().zip(&xc) {
                        *e = x.e;
                    }
                    let mut part = [vec![0.0; n3], vec![0.0; n3]];
                    add_chunk(
                        ao_chunk,
                        &phi_d[..n * nao],
                        dm,
                        &wv,
                        &wu,
                        &atom_of,
                        &parent[range.clone()],
                        &mut part,
                    );
                    if functional.needs_tau() {
                        let wt: Vec<f64> = (0..n)
                            .map(|p| grid.weights[range.start + p] * xc[p].vtau)
                            .collect();
                        add_tau(
                            &ao_chunk[4 * n * nao..],
                            &phi_d[n * nao..],
                            &wt,
                            &atom_of,
                            &parent[range.clone()],
                            &mut part,
                        );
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

/// Adds one chunk's explicit and riding terms (module doc) to `part`
/// (`[explicit, riding]`, each `3N`; [`crate::uks_gradient`] adds each
/// spin's): `ao_chunk` the chunk's AOs in
/// [`crate::ao`]'s layout, through first derivatives for an LDA and second
/// for a GGA, `phi_d` its φD as [`ks::chunk`] leaves it, `dm` D, `wv` each
/// point's `w vrho`, `wu` each point's `w u = 2 w vsigma ∇ρ` (empty for an
/// LDA, which adds no σ terms), `atom_of` each AO's atom and `parents` each
/// point's. The vrho part of `w t_μk` is summed apart from the σ part, so
/// that an LDA's arithmetic is the vrho part's alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_chunk(
    ao_chunk: &[f64],
    phi_d: &[f64],
    dm: &[f64],
    wv: &[f64],
    wu: &[[f64; 3]],
    atom_of: &[usize],
    parents: &[usize],
    part: &mut [Vec<f64>; 2],
) {
    let n = wv.len();
    let nao = atom_of.len();
    let gga = !wu.is_empty();
    let column = |mu: usize, c: usize| &ao_chunk[n * (mu + nao * c)..][..n];
    // A GGA's w y D, `yd[p + n μ] = Σ_ν (Σ_j w u_j ∂_jφ_ν) D_νμ`.
    let mut yd = Vec::new();
    if gga {
        let mut y = vec![0.0; n * nao];
        for (nu, out) in y.chunks_exact_mut(n.max(1)).take(nao).enumerate() {
            for j in 0..3 {
                for ((o, &d), u) in out.iter_mut().zip(column(nu, 1 + j)).zip(wu) {
                    *o += u[j] * d;
                }
            }
        }
        yd = vec![0.0; n * nao];
        for (mu, out) in yd.chunks_exact_mut(n.max(1)).take(nao).enumerate() {
            for nu in 0..nao {
                let d = dm[nu + nao * mu];
                for (o, &v) in out.iter_mut().zip(&y[n * nu..][..n]) {
                    *o += d * v;
                }
            }
        }
    }
    // Per point, Σ_μ 2 t_μk unweighted by vrho (its vrho part, times w vrho
    // at the end) and its σ part, weighted.
    let mut grad = vec![[0.0; 3]; n];
    let mut grad_sigma = vec![[0.0; 3]; n];
    for (mu, &a) in atom_of.iter().enumerate() {
        let pd = &phi_d[n * mu..][..n];
        for k in 0..3 {
            let d = column(mu, 1 + k);
            let mut explicit = 0.0;
            for p in 0..n {
                let t = d[p] * pd[p];
                explicit += wv[p] * t;
                grad[p][k] += 2.0 * t;
            }
            let mut explicit_sigma = 0.0;
            if gga {
                // ∂_k∂_jφ_μ, j = 0, 1, 2: its pair's slot in PAIRS.
                let h = [0, 1, 2].map(|j| {
                    let q = PAIRS
                        .iter()
                        .position(|&pair| pair == (k.min(j), k.max(j)))
                        .expect("every pair is stored");
                    column(mu, 4 + q)
                });
                let yd = &yd[n * mu..][..n];
                for p in 0..n {
                    let u = wu[p];
                    let t =
                        d[p] * yd[p] + pd[p] * (u[0] * h[0][p] + u[1] * h[1][p] + u[2] * h[2][p]);
                    explicit_sigma += t;
                    grad_sigma[p][k] += 2.0 * t;
                }
            }
            part[0][3 * a + k] -= 2.0 * (explicit + explicit_sigma);
        }
    }
    for (((g, s), &w), &c) in grad.iter().zip(&grad_sigma).zip(wv).zip(parents) {
        for k in 0..3 {
            part[1][3 * c + k] += w * g[k] + s[k];
        }
    }
}

/// Adds one chunk's τ part of the explicit and riding terms to `part`, as
/// [`add_chunk`] the rest: `hessians` the AOs' six second derivatives in
/// [`crate::ao`]'s layout, `grad_phi_d` ∇φD as
/// [`ks_density::chunk_with_tau`](crate::ks_density::chunk_with_tau) leaves
/// it and `wt` each point's `w vtau`.
fn add_tau(
    hessians: &[f64],
    grad_phi_d: &[f64],
    wt: &[f64],
    atom_of: &[usize],
    parents: &[usize],
    part: &mut [Vec<f64>; 2],
) {
    let n = wt.len();
    let nao = atom_of.len();
    for (q, &(i, j)) in PAIRS.iter().enumerate() {
        // ∂_i∂_jφ against ∂_jφD along i, and off the diagonal the mirror.
        let both = [(i, j), (j, i)];
        for &(k, l) in &both[..if i == j { 1 } else { 2 }] {
            for (mu, &a) in atom_of.iter().enumerate() {
                let h = &hessians[n * (mu + nao * q)..][..n];
                let gd = &grad_phi_d[n * (mu + nao * l)..][..n];
                let mut explicit = 0.0;
                for p in 0..n {
                    // 2 t_μk, its ½ taken in.
                    let t = wt[p] * h[p] * gd[p];
                    explicit += t;
                    part[1][3 * parents[p] + k] += t;
                }
                part[0][3 * a + k] -= explicit;
            }
        }
    }
}
