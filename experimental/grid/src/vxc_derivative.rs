//! The nuclear derivative of [`ks::vxc`](crate::ks::vxc)'s matrix at a
//! fixed, closed-shell AO density matrix D, every grid-response term
//! included: the exchange-correlation part of a nuclear perturbation's
//! right-hand side, and [`crate::ks_gradient`]'s gradient differentiated by
//! D.
//!
//! **The matrix** is
//!
//! ```text
//! V_μν(R) = Σ_g w_g(R) [ vrho φ_μ φ_ν + u · ∇(φ_μ φ_ν) ](r_g),   ρ_g = Σ_μν D_μν φ_μ φ_ν,
//! ```
//!
//! `u = 2 vsigma ∇ρ` (0 for an LDA; a hybrid's is its semilocal part's),
//! D's elements held fixed, each AO riding on its atom `a(μ)`,
//! each point on its parent P with its offset fixed, `r_g = R_P + s_g`, and
//! `w_g = v_g W_P(r_g; R)`, as in [`crate::ks_gradient`].
//!
//! **Three ways to move.** Along axis k of nucleus C the AOs on C move,
//! `∂φ_μ/∂R_Ck = −δ_{a(μ)C} ∂_kφ_μ`; a point riding on C moves, which
//! changes every AO at it by `+∂_kφ_μ`; and the weights change. ρ and ∇ρ
//! change through their AOs alone,
//!
//! ```text
//! dρ/dR_Ck    = −2 Σ_{μ on C} ∂_kφ_μ (φD)_μ + δ_{PC} ∂_kρ,
//! d∂_jρ/dR_Ck = −2 Σ_{μ on C} [ ∂_k∂_jφ_μ (φD)_μ + ∂_kφ_μ (∂_jφ D)_μ ] + δ_{PC} ∂_k∂_jρ,
//! ```
//!
//! ∂_kρ and `∂_k∂_jρ` the same sums over every μ, their sign turned
//! ([`crate::ks_gradient`]).
//!
//! A change `dφ` of the AOs at a point, with the `dρ` it makes, changes V by
//!
//! ```text
//! w [ dvrho φ_μ φ_ν + du · ∇(φ_μ φ_ν) ]
//!     + w [ vrho (dφ_μ φ_ν + φ_μ dφ_ν) + u · ∇(dφ_μ φ_ν + φ_μ dφ_ν) ],
//! ```
//!
//! [`crate::ks_kernel`]'s contraction, `dvrho` and `du` its at `dρ` and
//! `d∇ρ` (`v2rho2 dρ` alone for an LDA), and the AOs' own. Both of the
//! AOs' changes are one matrix per axis and per parent,
//!
//! ```text
//! M^{Pk}_μν = Σ_{g on P} w_g [ ∂_kφ_μ (vrho φ_ν + u · ∇φ_ν) + (u · ∇∂_kφ_μ) φ_ν ],
//! ```
//!
//! not symmetric, the AOs' second derivatives the highest in it. So,
//! `M_μν + M_νμ` written `sym M`, the derivative is three terms, held apart
//! in [`VxcDerivative`](crate::vxc_derivative::VxcDerivative):
//!
//! ```text
//! explicit = Σ_g w_g [ dvrho φ_μ φ_ν + du · ∇(φ_μ φ_ν) ] − sym Σ_P [M^{Pk}, its rows on C alone],
//! riding   = Σ_{g on C} w_g [ dvrho φ_μ φ_ν + du · ∇(φ_μ φ_ν) ] + sym M^{Ck},
//! weight   = Σ_g v_g (dW_P/dR_Ck)(r_g) [ vrho φ_μ φ_ν + u · ∇(φ_μ φ_ν) ],
//! ```
//!
//! the explicit term's `dvrho` and `du` at the sums over the AOs on C, the
//! riding term's at `∂_kρ` and `∂_k∇ρ`. The
//! explicit term is the derivative on a fixed grid. Summed over C it is the
//! riding term's negative, point by point, and the weight term sums to zero
//! by the partition's translation invariance ([`crate::becke_d1`]).
//!
//! **Chunk by chunk**, as [`crate::ks`]: each atom's points in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK), so that a chunk has one parent, each
//! its AO block through one derivative past the functional's
//! [`order`](crate::ks::order). Its weight term goes over its points'
//! neighbour lists, a nucleus in none of them left out
//! ([`crate::neighbours`]). Chunks run on the caller's rayon pool a fixed
//! group at a time and are added in point order, so the result does not
//! depend on the thread count; the lower triangles alone are summed and
//! mirrored, so every matrix is symmetric exactly. The result is `3 × 3N`
//! matrices, and so is what a chunk of a group holds.
//!
//! **The second derivative** along two directions `a` and `b`
//! ([`second`](crate::vxc_derivative::second)) is [`crate::ks_cubic`]'s: every factor carried with its derivatives along
//! `a`, along `b` and along both, and the `[a,b]` part of V's own formula
//! read off,
//!
//! ```text
//! V[a,b] = φᵀ B[a,b] + φ[a]ᵀ B[b] + φ[b]ᵀ B[a] + φ[a,b]ᵀ B,      B = w vrho φ,
//! ```
//!
//! one matrix, for four products of a chunk's `n × nao` arrays; a GGA's with
//! `B = ½ w vrho φ + w u · ∇φ` and the transposes added, for eight. No matrix
//! is formed for a coordinate.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, PAIRS, components};
use crate::becke_d1::{Riding, weight_d1_local};
use crate::ks::{self, add_lower, order};
use crate::ks_cubic::{self, Blocks, Chunk, First, at, columns, product, product3};
use crate::ks_density::{self, CHUNK, Density};
use crate::ks_kernel::{Gga, add_potential};
use crate::molecule::MolecularGrid;
use crate::neighbours::Neighbours;
use crate::xc::Functional;

/// The chunks [`vxc_derivative`] runs in parallel before adding their sums,
/// so that it holds at most this many partial results.
const GROUP: usize = 16;

/// `dV_xc/dR` along each nuclear coordinate `3 C + k`, one `nao × nao`
/// matrix each, symmetric exactly, split by term (module doc).
#[derive(Clone, Debug, PartialEq)]
pub struct VxcDerivative {
    /// The AOs moving with their atoms: the derivative on a fixed grid.
    pub explicit: Vec<Vec<f64>>,
    /// The points riding on their atoms.
    pub riding: Vec<Vec<f64>>,
    /// The partition weights' derivatives.
    pub weight: Vec<Vec<f64>>,
}

impl VxcDerivative {
    /// The whole derivative, the three terms summed.
    #[must_use]
    pub fn total(&self) -> Vec<Vec<f64>> {
        (self.explicit.iter().zip(&self.riding).zip(&self.weight))
            .map(|((e, r), w)| {
                e.iter()
                    .zip(r)
                    .zip(w)
                    .map(|((e, r), w)| e + r + w)
                    .collect()
            })
            .collect()
    }
}

/// `dV_xc/dR` of `functional` at `dm` (`nao × nao`, symmetric, either index
/// order, its elements fixed) on `grid`, `basis` the placed basis the AOs
/// are, on `grid`'s nuclei in their order.
///
/// # Errors
///
/// [`weight_d1_local`]'s.
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, or `dm` is not
/// `nao × nao`.
pub fn vxc_derivative(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
) -> Result<VxcDerivative> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let ao = Ao::new(basis);
    let nao = ao.nao();
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    let (riding, volumes) = grid.riding();
    let walk = Walk {
        grid,
        riding: &riding,
        volumes: &volumes,
        atom_of: ao.atoms(),
        ao,
        dm,
        functional,
    };
    let ranges: Vec<(usize, Range<usize>)> = (grid.ranges.iter().enumerate())
        .flat_map(|(atom, points)| {
            let end = points.end;
            (points.clone().step_by(CHUNK)).map(move |s| (atom, s..(s + CHUNK).min(end)))
        })
        .collect();
    let mut sum = Terms::new(natm, nao);
    for group in ranges.chunks(GROUP) {
        let parts: Vec<Terms> = (group.par_iter())
            .map_init(
                || (Vec::new(), Vec::new()),
                |buffers, (parent, range)| walk.chunk(*parent, range.clone(), buffers),
            )
            .collect::<Result<_>>()?;
        for part in &parts {
            for (sum, part) in sum.0.iter_mut().zip(&part.0) {
                sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            }
        }
    }
    let [explicit, riding, weight] = sum.0.map(|term| {
        (term.chunks_exact(nao * nao))
            .map(|lower| {
                let mut v = lower.to_vec();
                ks::mirror(&mut v, nao);
                v
            })
            .collect()
    });
    Ok(VxcDerivative {
        explicit,
        riding,
        weight,
    })
}

/// The second derivative of `functional`'s V_xc at `dm` (`nao × nao`,
/// symmetric, either index order, its elements fixed) along the nuclear
/// displacements `a` and `b`, every grid-response term included: the
/// derivative along `a` of [`vxc_derivative`]'s total contracted with `b`,
/// `nao × nao`, symmetric exactly (module doc).
///
/// # Errors
///
/// [`Neighbours::new`]'s.
///
/// # Panics
///
/// As [`vxc_derivative`] and [`Functional::eval3`], or if `a` or `b` is not
/// one value per nuclear coordinate.
pub fn second(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    let gga = order(functional) > 0;
    let walk = ks_cubic::Walk::new(grid, basis, dm, functional, gga, 0, First::Nuclei(a), b);
    second_of(&walk, dm.len())
}

/// [`second`] over `walk`, `size` the matrix's length.
fn second_of(walk: &ks_cubic::Walk<'_>, size: usize) -> Result<Vec<f64>> {
    let mut sum = vec![0.0; size];
    walk.each_chunk(
        GROUP,
        |chunk| {
            let mut v = vec![0.0; size];
            add_second(chunk, &mut v);
            Ok(v)
        },
        |part| sum.iter_mut().zip(part).for_each(|(s, p)| *s += p),
    )?;
    ks::mirror(&mut sum, size.isqrt());
    Ok(sum)
}

/// `chunk`'s `V[a,b]` (module doc) into `v`'s lower triangle.
fn add_second(chunk: &Chunk<'_>, v: &mut [f64]) {
    let (n, nao) = (chunk.n, v.len().isqrt());
    let gga = !chunk.wu.is_empty();
    let mut b: Blocks = [0; 4].map(|_| vec![0.0; n * nao]);
    for nu in 0..nao {
        let phi = columns(&chunk.ao, n, nu);
        for (p, &wv) in chunk.wv.iter().enumerate() {
            let mut value = product(wv, at(phi, p));
            if gga {
                let slope = [1, 2, 3].map(|k| at(columns(&chunk.ao, n, nu + nao * k), p));
                let slope = product3(chunk.wu[p], slope);
                value = [0, 1, 2, 3].map(|i| 0.5 * value[i] + slope[i]);
            }
            for (b, x) in b.iter_mut().zip(value) {
                b[p + n * nu] = x;
            }
        }
    }
    // The four pairs whose derivatives make [a,b].
    for (phi, b) in chunk.ao.iter().zip(b.iter().rev()) {
        let phi = &phi[..n * nao];
        add_lower(phi, b, n, nao, v);
        if gga {
            add_lower(b, phi, n, nao, v);
        }
    }
}

/// The explicit, riding and weight terms' lower triangles, each `3N`
/// matrices `nao × nao` one after another.
struct Terms([Vec<f64>; 3]);

impl Terms {
    fn new(natm: usize, nao: usize) -> Self {
        Self([(); 3].map(|()| vec![0.0; 3 * natm * nao * nao]))
    }
}

/// What every chunk reads.
pub(crate) struct Walk<'a> {
    pub(crate) grid: &'a MolecularGrid,
    pub(crate) riding: &'a [Riding],
    pub(crate) volumes: &'a [f64],
    pub(crate) atom_of: Vec<usize>,
    pub(crate) ao: Ao<'a>,
    pub(crate) dm: &'a [f64],
    pub(crate) functional: Functional,
}

/// The change of the density at a chunk's points.
pub(crate) struct Change {
    pub(crate) rho: Vec<f64>,
    /// Of ∇ρ; empty for an LDA.
    pub(crate) grad: Vec<[f64; 3]>,
}

impl Change {
    fn zero(n: usize, gga: bool) -> Self {
        Self {
            rho: vec![0.0; n],
            grad: vec![[0.0; 3]; if gga { n } else { 0 }],
        }
    }
}

/// The functional at a chunk's points.
struct Potential {
    vrho: Vec<f64>,
    v2rho2: Vec<f64>,
    /// What a GGA has beside them; empty for an LDA.
    gga: Vec<Gga>,
}

impl Potential {
    /// `x vrho` and `x u` (empty for an LDA) with the factors `x`, a value a
    /// point.
    fn scaled(&self, x: &[f64]) -> (Vec<f64>, Vec<[f64; 3]>) {
        let wv = x.iter().zip(&self.vrho).map(|(x, v)| x * v).collect();
        let wu = (x.iter().zip(&self.gga))
            .map(|(x, q)| q.grad.map(|g| x * (2.0 * q.vsigma * g)))
            .collect();
        (wv, wu)
    }

    /// The changes of `w vrho` and of `w u` (empty for an LDA) that `change`
    /// makes at fixed weights.
    fn change(&self, weights: &[f64], change: &Change) -> (Vec<f64>, Vec<[f64; 3]>) {
        if self.gga.is_empty() {
            let wv = (weights.iter().zip(&self.v2rho2).zip(&change.rho))
                .map(|((w, f), d)| w * (f * d))
                .collect();
            return (wv, Vec::new());
        }
        (0..weights.len())
            .map(|p| {
                let (d_vrho, d_u) =
                    self.gga[p].change(self.v2rho2[p], change.rho[p], change.grad[p]);
                (weights[p] * d_vrho, d_u.map(|u| weights[p] * u))
            })
            .unzip()
    }
}

/// The component of an AO block that holds `∂_k∂_jφ`.
fn pair(k: usize, j: usize) -> usize {
    let axes = (k.min(j), k.max(j));
    4 + PAIRS
        .iter()
        .position(|&p| p == axes)
        .expect("every pair is stored")
}

impl Walk<'_> {
    /// The terms of the points `range`, all of them riding on `parent`;
    /// `buffers` the worker's, resized here.
    fn chunk(
        &self,
        parent: usize,
        range: Range<usize>,
        buffers: &mut (Vec<f64>, Vec<f64>),
    ) -> Result<Terms> {
        let (n, nao, order) = (range.len(), self.ao.nao(), order(self.functional));
        let gga = order > 0;
        let (values, phi_d) = buffers;
        values.resize(n * nao * components(order + 1), 0.0);
        phi_d.resize(n * nao, 0.0);
        self.ao
            .eval_chunk(&self.grid.points[range.clone()], order + 1, values);
        let density = ks_density::chunk(values, n, nao, order, self.dm, phi_d);
        let at = self.potential(&density);
        let weights = &self.grid.weights[range.clone()];

        let size = nao * nao;
        let mut out = Terms::new(self.grid.nuclei.len(), nao);
        let [explicit, riding, weight] = &mut out.0;

        // The density's changes, and the kernel's contraction at each.
        let moved = self.density_changes(values, phi_d, n);
        // φD's buffer is free from here on.
        let b = phi_d;
        let mut add_change = |change: &Change, v: &mut [f64]| {
            let (wv, wu) = at.change(weights, change);
            add_potential(values, n, nao, &wv, &wu, b, v);
        };
        for (change, v) in moved.iter().zip(explicit.chunks_exact_mut(size)) {
            add_change(change, v);
        }
        for k in 0..3 {
            // Every AO at a point moves against the atoms.
            let mut change = Change::zero(n, gga);
            for part in moved.iter().skip(k).step_by(3) {
                change
                    .rho
                    .iter_mut()
                    .zip(&part.rho)
                    .for_each(|(s, p)| *s -= p);
                for (s, p) in change.grad.iter_mut().zip(&part.grad) {
                    s.iter_mut().zip(p).for_each(|(s, p)| *s -= p);
                }
            }
            add_change(&change, &mut riding[size * (3 * parent + k)..][..size]);
        }

        // The AOs' own changes, M^{Pk}.
        let (wv, wu) = at.scaled(weights);
        for k in 0..3 {
            let m = self.ao_change(values, k, &wv, &wu);
            for nu in 0..nao {
                for mu in 0..nao {
                    // sym M's lower triangle takes each entry of M once, and
                    // the diagonal's twice.
                    let at = mu.max(nu) + nao * mu.min(nu);
                    let x = if mu == nu { 2.0 } else { 1.0 } * m[mu + nao * nu];
                    explicit[size * (3 * self.atom_of[mu] + k) + at] -= x;
                    riding[size * (3 * parent + k) + at] += x;
                }
            }
        }

        // The weights', at the nuclei some point of the chunk lists.
        let grid = self.grid;
        let points = &self.riding[range.clone()];
        let lists = Neighbours::new(&grid.charges, &grid.nuclei, grid.scheme, points)?;
        let dw = weight_d1_local(&grid.charges, &grid.nuclei, grid.scheme, points, &lists)?;
        for c in 0..grid.nuclei.len() {
            // Where each point that lists C has its block.
            let listed: Vec<(usize, usize)> = (0..n)
                .filter_map(|p| {
                    Some((
                        p,
                        lists.offsets()[p] + lists.list(p).binary_search(&c).ok()?,
                    ))
                })
                .collect();
            if listed.is_empty() {
                continue;
            }
            for k in 0..3 {
                let mut dw_k = vec![0.0; n];
                for &(p, block) in &listed {
                    dw_k[p] = self.volumes[range.start + p] * dw[3 * block + k];
                }
                let (wv, wu) = at.scaled(&dw_k);
                let v = &mut weight[size * (3 * c + k)..][..size];
                add_potential(values, n, nao, &wv, &wu, b, v);
            }
        }
        Ok(out)
    }

    /// The functional at `density`'s points.
    fn potential(&self, density: &Density) -> Potential {
        let mut out = Potential {
            vrho: Vec::new(),
            v2rho2: Vec::new(),
            gga: Vec::new(),
        };
        for (p, &rho) in density.rho.iter().enumerate() {
            // An LDA's density has no σ and no ∇ρ.
            let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
            let (xc, second) = self.functional.eval2(rho, sigma);
            out.vrho.push(xc.vrho);
            out.v2rho2.push(second.v2rho2);
            out.gga.extend(density.grad.get(p).map(|&grad| Gga {
                vsigma: xc.vsigma,
                v2rhosigma: second.v2rhosigma,
                v2sigma2: second.v2sigma2,
                grad,
            }));
        }
        out
    }

    /// The density's change at a chunk's `n` points along each nuclear
    /// coordinate, through the AOs on that nucleus alone.
    pub(crate) fn density_changes(&self, values: &[f64], phi_d: &[f64], n: usize) -> Vec<Change> {
        let (nao, gga) = (self.ao.nao(), order(self.functional) > 0);
        let column = |mu: usize, c: usize| &values[n * (mu + nao * c)..][..n];
        let mut out: Vec<Change> = (0..3 * self.grid.nuclei.len())
            .map(|_| Change::zero(n, gga))
            .collect();
        let mut slope_d = vec![0.0; n];
        for (mu, &a) in self.atom_of.iter().enumerate() {
            let pd = &phi_d[n * mu..][..n];
            for k in 0..3 {
                let d = column(mu, 1 + k);
                for ((out, d), pd) in out[3 * a + k].rho.iter_mut().zip(d).zip(pd) {
                    *out -= 2.0 * d * pd;
                }
            }
            for j in 0..if gga { 3 } else { 0 } {
                // (∂_jφ D)_μ.
                slope_d.fill(0.0);
                for nu in 0..nao {
                    let x = self.dm[nu + nao * mu];
                    for (s, d) in slope_d.iter_mut().zip(column(nu, 1 + j)) {
                        *s += x * d;
                    }
                }
                for k in 0..3 {
                    let (d, h) = (column(mu, 1 + k), column(mu, pair(k, j)));
                    for (p, out) in out[3 * a + k].grad.iter_mut().enumerate() {
                        out[j] -= 2.0 * (h[p] * pd[p] + d[p] * slope_d[p]);
                    }
                }
            }
        }
        out
    }

    /// `M^k`, column-major `nao × nao`, of a chunk's points, `wv` their
    /// `w vrho` and `wu` their `w u` (empty for an LDA).
    pub(crate) fn ao_change(
        &self,
        values: &[f64],
        k: usize,
        wv: &[f64],
        wu: &[[f64; 3]],
    ) -> Vec<f64> {
        let (n, nao) = (wv.len(), self.ao.nao());
        let column = |mu: usize, c: usize| &values[n * (mu + nao * c)..][..n];
        let gga = !wu.is_empty();
        // u · ∇∂_kφ_μ.
        let mut along = vec![0.0; if gga { n * nao } else { 0 }];
        for (mu, along) in along.chunks_exact_mut(n).enumerate() {
            for j in 0..3 {
                for ((a, h), wu) in along.iter_mut().zip(column(mu, pair(k, j))).zip(wu) {
                    *a += wu[j] * h;
                }
            }
        }
        let mut m = vec![0.0; nao * nao];
        let mut e = vec![0.0; n];
        for (nu, m) in m.chunks_exact_mut(nao).enumerate() {
            // w vrho φ_ν + w u · ∇φ_ν.
            let phi = column(nu, 0);
            for ((e, wv), phi) in e.iter_mut().zip(wv).zip(phi) {
                *e = wv * phi;
            }
            for j in 0..if gga { 3 } else { 0 } {
                for ((e, d), wu) in e.iter_mut().zip(column(nu, 1 + j)).zip(wu) {
                    *e += wu[j] * d;
                }
            }
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
            for (mu, m) in m.iter_mut().enumerate() {
                *m = dot(column(mu, 1 + k), &e);
                if gga {
                    *m += dot(&along[n * mu..][..n], phi);
                }
            }
        }
        m
    }
}

#[cfg(test)]
mod tests;
