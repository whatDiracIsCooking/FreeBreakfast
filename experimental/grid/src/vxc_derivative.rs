//! The nuclear derivative of [`ks::vxc`](crate::ks::vxc)'s matrix at a
//! fixed, closed-shell AO density matrix D, every grid-response term
//! included: the exchange-correlation part of a nuclear perturbation's
//! right-hand side, and [`crate::ks_gradient`]'s gradient differentiated by
//! D.
//!
//! **The matrix** is
//!
//! ```text
//! V_μν(R) = Σ_g w_g(R) vrho(ρ_g) φ_μ(r_g) φ_ν(r_g),   ρ_g = Σ_μν D_μν φ_μ φ_ν
//! ```
//!
//! for an LDA, D's elements held fixed, each AO riding on its atom `a(μ)`,
//! each point on its parent P with its offset fixed, `r_g = R_P + s_g`, and
//! `w_g = v_g W_P(r_g; R)`, as in [`crate::ks_gradient`].
//!
//! **Three ways to move.** Along axis k of nucleus C the AOs on C move,
//! `∂φ_μ/∂R_Ck = −δ_{a(μ)C} ∂_kφ_μ`; a point riding on C moves, which
//! changes every AO at it by `+∂_kφ_μ`; and the weights change. ρ changes
//! through its AOs alone,
//!
//! ```text
//! dρ/dR_Ck = −2 Σ_{μ on C} ∂_kφ_μ (φD)_μ + δ_{PC} ∂_kρ.
//! ```
//!
//! A change `dφ` of the AOs at a point, with the `dρ` it makes, changes V by
//!
//! ```text
//! w [ dvrho φ_μ φ_ν + vrho (dφ_μ φ_ν + φ_μ dφ_ν) ],   dvrho = v2rho2 dρ,
//! ```
//!
//! [`crate::ks_kernel`]'s contraction at `dρ`, and the AOs' own. Both of the
//! AOs' changes are one matrix per axis and per parent,
//!
//! ```text
//! M^{Pk}_μν = Σ_{g on P} w_g vrho ∂_kφ_μ φ_ν,
//! ```
//!
//! not symmetric. So, `M_μν + M_νμ` written `sym M`, the derivative is three
//! terms, held apart in [`VxcDerivative`](crate::vxc_derivative::VxcDerivative):
//!
//! ```text
//! explicit = Σ_g w_g dvrho^{Ck} φ_μ φ_ν − sym Σ_P [M^{Pk}, its rows on C alone],
//! riding   = Σ_{g on C} w_g dvrho^k φ_μ φ_ν + sym M^{Ck},
//! weight   = Σ_g v_g (dW_P/dR_Ck)(r_g) vrho φ_μ φ_ν,
//! ```
//!
//! `dvrho^{Ck}` at the first part of `dρ/dR_Ck` and `dvrho^k` at `∂_kρ`. The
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

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::becke_d1::{Riding, weight_d1_local};
use crate::ks::{self, order};
use crate::ks_density::{self, CHUNK};
use crate::ks_kernel::add_potential;
use crate::molecule::MolecularGrid;
use crate::neighbours::Neighbours;
use crate::xc::{Functional, Xc, Xc2};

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
/// A GGA's or a hybrid's `functional` is unsupported, by name; and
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
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::vxc_derivative: {functional:?} is a GGA, and only an LDA's is written"
        )));
    }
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
        atom_of: atoms_of_aos(basis, nao),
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

/// Each AO's atom.
fn atoms_of_aos(basis: &BasisSet, nao: usize) -> Vec<usize> {
    let mut atom_of = vec![0; nao];
    for atom in 0..basis.natoms() {
        let first = basis.atom_shell_offset(atom);
        for s in first..first + basis.atom_shell_count(atom) {
            let start = basis.ao_offset_sphe(s) as usize;
            let width = basis.shells()[s as usize].function_count_sphe() as usize;
            atom_of[start..start + width].fill(atom as usize);
        }
    }
    atom_of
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
struct Walk<'a> {
    grid: &'a MolecularGrid,
    riding: &'a [Riding],
    volumes: &'a [f64],
    atom_of: Vec<usize>,
    ao: Ao<'a>,
    dm: &'a [f64],
    functional: Functional,
}

/// The change of the density at a chunk's points.
struct Change {
    rho: Vec<f64>,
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
        let (values, phi_d) = buffers;
        values.resize(n * nao * components(order + 1), 0.0);
        phi_d.resize(n * nao, 0.0);
        self.ao
            .eval_chunk(&self.grid.points[range.clone()], order + 1, values);
        let density = ks_density::chunk(values, n, nao, order, self.dm, phi_d);
        let xc: Vec<(Xc, Xc2)> = (density.rho.iter())
            .map(|&rho| self.functional.eval2(rho, 0.0))
            .collect();
        let weights = &self.grid.weights[range.clone()];

        let size = nao * nao;
        let mut out = Terms::new(self.grid.nuclei.len(), nao);
        let [explicit, riding, weight] = &mut out.0;

        // The density's changes, and the kernel's contraction at each.
        let moved = self.density_changes(values, phi_d, n);
        // φD's buffer is free from here on.
        let b = phi_d;
        let mut add_change = |change: &Change, v: &mut [f64]| {
            let wv = self.potential_change(&xc, weights, change);
            add_potential(values, n, nao, &wv, &[], b, v);
        };
        for (change, v) in moved.iter().zip(explicit.chunks_exact_mut(size)) {
            add_change(change, v);
        }
        for k in 0..3 {
            // Every AO at a point moves against the atoms.
            let mut change = Change { rho: vec![0.0; n] };
            for part in moved.iter().skip(k).step_by(3) {
                change
                    .rho
                    .iter_mut()
                    .zip(&part.rho)
                    .for_each(|(s, p)| *s -= p);
            }
            add_change(&change, &mut riding[size * (3 * parent + k)..][..size]);
        }

        // The AOs' own changes, M^{Pk}.
        let wv: Vec<f64> = (weights.iter().zip(&xc))
            .map(|(w, (x, _))| w * x.vrho)
            .collect();
        for k in 0..3 {
            let m = self.ao_change(values, k, &wv);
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
                let mut wv = vec![0.0; n];
                for &(p, at) in &listed {
                    wv[p] = self.volumes[range.start + p] * dw[3 * at + k] * xc[p].0.vrho;
                }
                let v = &mut weight[size * (3 * c + k)..][..size];
                add_potential(values, n, nao, &wv, &[], b, v);
            }
        }
        Ok(out)
    }

    /// The density's change at a chunk's `n` points along each nuclear
    /// coordinate, through the AOs on that nucleus alone.
    fn density_changes(&self, values: &[f64], phi_d: &[f64], n: usize) -> Vec<Change> {
        let nao = self.ao.nao();
        let mut out: Vec<Change> = (0..3 * self.grid.nuclei.len())
            .map(|_| Change { rho: vec![0.0; n] })
            .collect();
        for (mu, &a) in self.atom_of.iter().enumerate() {
            let pd = &phi_d[n * mu..][..n];
            for k in 0..3 {
                let d = &values[n * (mu + nao * (1 + k))..][..n];
                for ((out, d), pd) in out[3 * a + k].rho.iter_mut().zip(d).zip(pd) {
                    *out -= 2.0 * d * pd;
                }
            }
        }
        out
    }

    /// The change of `w vrho` that `change` makes at fixed weights.
    fn potential_change(&self, xc: &[(Xc, Xc2)], weights: &[f64], change: &Change) -> Vec<f64> {
        (weights.iter().zip(xc).zip(&change.rho))
            .map(|((w, (_, second)), d)| w * (second.v2rho2 * d))
            .collect()
    }

    /// `M^k`, column-major `nao × nao`, of a chunk's points, `wv` their
    /// `w vrho`.
    fn ao_change(&self, values: &[f64], k: usize, wv: &[f64]) -> Vec<f64> {
        let (n, nao) = (wv.len(), self.ao.nao());
        let block = n * nao;
        let mut m = vec![0.0; nao * nao];
        let mut e = vec![0.0; n];
        for (nu, m) in m.chunks_exact_mut(nao).enumerate() {
            for ((e, wv), phi) in e.iter_mut().zip(wv).zip(&values[n * nu..]) {
                *e = wv * phi;
            }
            let moved = values[block * (1 + k)..][..block].chunks_exact(n);
            for (m, d) in m.iter_mut().zip(moved) {
                *m += d.iter().zip(&e).map(|(x, y)| x * y).sum::<f64>();
            }
        }
        m
    }
}
