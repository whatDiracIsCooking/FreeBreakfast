//! The nuclear derivative of [`uks::vxc`](crate::uks::vxc)'s two matrices at
//! fixed AO spin-density matrices `D_a`, `D_b`, every grid-response term
//! included: [`crate::vxc_derivative`] for two spins, and its value at
//! `D_a + D_b` when they are equal.
//!
//! **The matrices** are, `u_s = ∂e/∂∇ρ_s` ([`crate::uks`]),
//!
//! ```text
//! V_s,μν(R) = Σ_g w_g(R) [ vrho_s φ_μ φ_ν + u_s · ∇(φ_μ φ_ν) ](r_g),   u_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s',
//! ```
//!
//! both D's elements held fixed. The AOs, the points and the weights move as
//! in [`crate::vxc_derivative`], whose `dρ/dR` and `d∇ρ/dR` hold for each
//! spin at its own `D_s`, and whose AOs' own change `M^{Pk}` holds for each
//! spin at its own `vrho_s` and `u_s`. **The spins meet in the functional
//! alone**: changes `dρ_a`, `d∇ρ_a`, `dρ_b`, `d∇ρ_b` at a point make
//!
//! ```text
//! dσ_ss     = 2 ∇ρ_s · d∇ρ_s,      dσ_ab = ∇ρ_a · d∇ρ_b + ∇ρ_b · d∇ρ_a,
//! dvrho_s   = Σ_s' v2rho2_s,s' dρ_s' + Σ_σ v2rhosigma_s,σ dσ,
//! dvsigma_σ = Σ_s' v2rhosigma_s',σ dρ_s' + Σ_σ' v2sigma2_σ,σ' dσ',
//! du_s      = 2 dvsigma_ss ∇ρ_s + dvsigma_ab ∇ρ_s' + 2 vsigma_ss d∇ρ_s + vsigma_ab d∇ρ_s',
//! ```
//!
//! σ and σ' over aa, ab and bb, so a nucleus moves `V_a` through the beta
//! density too. An LDA has the first sum of `dvrho_s` alone.
//!
//! **The sum is what a caller needs**
//! ([`vxc_derivative`](crate::uks_vxc_derivative::vxc_derivative)), so it is formed
//! at the points: along a coordinate the explicit, the riding and the weight
//! terms' factors of `φ_μ φ_ν` and of `∇(φ_μ φ_ν)` are added before the one
//! contraction, and a chunk holds `3N` matrices a spin and not three times
//! that. [`vxc_derivative_terms`](crate::uks_vxc_derivative::vxc_derivative_terms)
//! contracts the three apart. Either way the
//! riding term's factors are the explicit ones' negative sum over the
//! nuclei, point by point.
//!
//! The chunks, their AO blocks and neighbour lists, the order of the sums,
//! the independence of the thread count and the exact symmetry are
//! [`crate::vxc_derivative`]'s.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::becke_d1::weight_d1_local;
use crate::ks::{mirror, order};
use crate::ks_density::CHUNK;
use crate::ks_kernel::add_potential;
use crate::molecule::MolecularGrid;
use crate::neighbours::Neighbours;
use crate::uks::{densities, potential};
use crate::uks_kernel::Partials;
use crate::vxc_derivative::{VxcDerivative, Walk};
use crate::xc::Functional;

/// The chunks run in parallel before adding their sums, so that at most this
/// many partial results are held.
const GROUP: usize = 16;

/// `[dV_a/dR, dV_b/dR]` of `functional` at `dms = [D_a, D_b]` (each
/// `nao × nao`, symmetric, either index order, its elements fixed) on `grid`,
/// every term summed: along each nuclear coordinate `3 C + k` one
/// `nao × nao` matrix a spin, symmetric exactly. `basis` is the placed basis
/// the AOs are, on `grid`'s nuclei in their order.
///
/// # Errors
///
/// [`weight_d1_local`]'s.
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, or either of `dms` is
/// not `nao × nao`.
pub fn vxc_derivative(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dms: [&[f64]; 2],
    functional: Functional,
) -> Result<[Vec<Vec<f64>>; 2]> {
    let spins = derivative::<1>(grid, basis, dms, functional)?;
    Ok(spins.map(|[sum]| sum))
}

/// [`vxc_derivative`] split by term, alpha's and beta's.
///
/// # Errors
///
/// [`vxc_derivative`]'s.
///
/// # Panics
///
/// As [`vxc_derivative`].
pub fn vxc_derivative_terms(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dms: [&[f64]; 2],
    functional: Functional,
) -> Result<[VxcDerivative; 2]> {
    let spins = derivative::<3>(grid, basis, dms, functional)?;
    Ok(spins.map(|[explicit, riding, weight]| VxcDerivative {
        explicit,
        riding,
        weight,
    }))
}

/// Each spin's derivative in `T` parts: 3, the explicit, riding and weight
/// terms, or 1, their sum.
fn derivative<const T: usize>(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dms: [&[f64]; 2],
    functional: Functional,
) -> Result<[[Vec<Vec<f64>>; T]; 2]> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let (riding, volumes) = grid.riding();
    let spins = dms.map(|dm| {
        let ao = Ao::new(basis);
        assert_eq!(dm.len(), ao.nao() * ao.nao(), "each dm is nao × nao");
        Walk {
            grid,
            riding: &riding,
            volumes: &volumes,
            atom_of: ao.atoms(),
            ao,
            dm,
            functional,
        }
    });
    let nao = spins[0].ao.nao();
    let ranges: Vec<(usize, Range<usize>)> = (grid.ranges.iter().enumerate())
        .flat_map(|(atom, points)| {
            let end = points.end;
            (points.clone().step_by(CHUNK)).map(move |s| (atom, s..(s + CHUNK).min(end)))
        })
        .collect();
    let mut sum: Lower<T> = lower(natm, nao);
    for group in ranges.chunks(GROUP) {
        let parts: Vec<Lower<T>> = (group.par_iter())
            .map_init(
                || (Vec::new(), [Vec::new(), Vec::new()]),
                |buffers, (parent, range)| chunk(&spins, *parent, range.clone(), buffers),
            )
            .collect::<Result<_>>()?;
        for part in &parts {
            for (sum, part) in sum.iter_mut().flatten().zip(part.iter().flatten()) {
                sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            }
        }
    }
    Ok(sum.map(|spin| {
        spin.map(|part| {
            (part.chunks_exact(nao * nao))
                .map(|lower| {
                    let mut v = lower.to_vec();
                    mirror(&mut v, nao);
                    v
                })
                .collect()
        })
    }))
}

/// Per spin and part, the lower triangles of `3N` matrices `nao × nao` one
/// after another.
type Lower<const T: usize> = [[Vec<f64>; T]; 2];

fn lower<const T: usize>(natm: usize, nao: usize) -> Lower<T> {
    [(); 2].map(|()| [(); T].map(|()| vec![0.0; 3 * natm * nao * nao]))
}

/// What [`add_potential`] contracts at a chunk's points, one spin's factors
/// of `φ_μ φ_ν` and of `∇(φ_μ φ_ν)`, the latter empty for an LDA; both empty
/// where no term has added any.
#[derive(Clone, Default)]
struct Factors {
    v: Vec<f64>,
    u: Vec<[f64; 3]>,
}

impl Factors {
    /// Adds `x` times `v` and `u`.
    fn add(&mut self, x: f64, v: &[f64], u: &[[f64; 3]]) {
        self.v.resize(v.len(), 0.0);
        self.u.resize(u.len(), [0.0; 3]);
        self.v.iter_mut().zip(v).for_each(|(s, v)| *s += x * v);
        for (s, u) in self.u.iter_mut().zip(u) {
            s.iter_mut().zip(u).for_each(|(s, u)| *s += x * u);
        }
    }
}

/// The parts of the points `range`, all of them riding on `parent`; `spins`
/// the same walk at each spin's D, `buffers` the worker's, resized here.
fn chunk<const T: usize>(
    spins: &[Walk<'_>; 2],
    parent: usize,
    range: Range<usize>,
    buffers: &mut (Vec<f64>, [Vec<f64>; 2]),
) -> Result<Lower<T>> {
    let Walk {
        grid,
        ao,
        functional,
        ..
    } = &spins[0];
    let (n, nao, natm) = (range.len(), ao.nao(), grid.nuclei.len());
    let order = order(*functional);
    let (values, phi_d) = buffers;
    values.resize(n * nao * components(order + 1), 0.0);
    ao.eval_chunk(&grid.points[range.clone()], order + 1, values);
    let dms = [spins[0].dm, spins[1].dm];
    let density = densities(values, n, nao, order, dms, phi_d);
    let (xc, partials) = Partials::new(&density, *functional);
    let weights = &grid.weights[range.clone()];

    // The part each of the explicit, riding and weight terms is added to.
    let [explicit, riding, weight] = [0, 1, 2].map(|term| term.min(T - 1));
    // Per spin and part, each coordinate's factors.
    let mut factors = [(); 2].map(|()| [(); T].map(|()| vec![Factors::default(); 3 * natm]));

    // The densities' changes. Every AO at a point moves against the atoms as
    // the point rides.
    let moved = [0, 1].map(|s| spins[s].density_changes(values, &phi_d[s], n));
    for x in 0..3 * natm {
        let moved = moved.each_ref().map(|m| &m[x]);
        let change = partials.change(
            weights,
            moved.map(|m| &m.rho[..]),
            moved.map(|m| &m.grad[..]),
        );
        for (factors, (v, u)) in factors.iter_mut().zip(&change) {
            factors[explicit][x].add(1.0, v, u);
            factors[riding][3 * parent + x % 3].add(-1.0, v, u);
        }
    }

    // The weights', at the nuclei some point of the chunk lists.
    let points = &spins[0].riding[range.clone()];
    let lists = Neighbours::new(&grid.charges, &grid.nuclei, grid.scheme, points)?;
    let dw = weight_d1_local(&grid.charges, &grid.nuclei, grid.scheme, points, &lists)?;
    let volumes = &spins[0].volumes[range];
    for c in 0..natm {
        // Where each point that lists C has its block.
        let listed: Vec<(usize, usize)> = (0..n)
            .filter_map(|p| {
                let at = lists.list(p).binary_search(&c).ok()?;
                Some((p, lists.offsets()[p] + at))
            })
            .collect();
        if listed.is_empty() {
            continue;
        }
        for k in 0..3 {
            let mut dw_k = vec![0.0; n];
            for &(p, block) in &listed {
                dw_k[p] = volumes[p] * dw[3 * block + k];
            }
            let of_weight = potential(&dw_k, &density, &xc);
            for (factors, (v, u)) in factors.iter_mut().zip(&of_weight) {
                factors[weight][3 * c + k].add(1.0, v, u);
            }
        }
    }

    let size = nao * nao;
    let mut out: Lower<T> = lower(natm, nao);
    let fixed = potential(weights, &density, &xc);
    for (s, out) in out.iter_mut().enumerate() {
        for (out, factors) in out.iter_mut().zip(&factors[s]) {
            for (v, f) in out.chunks_exact_mut(size).zip(factors) {
                if !f.v.is_empty() {
                    // φD_s's buffer, free by now, takes B.
                    add_potential(values, n, nao, &f.v, &f.u, &mut phi_d[s], v);
                }
            }
        }
        // The AOs' own changes, M^{Pk}.
        let (wv, wu) = &fixed[s];
        for k in 0..3 {
            let m = spins[s].ao_change(values, k, wv, wu);
            for nu in 0..nao {
                for mu in 0..nao {
                    // sym M's lower triangle takes each entry of M once, and
                    // the diagonal's twice.
                    let at = mu.max(nu) + nao * mu.min(nu);
                    let x = if mu == nu { 2.0 } else { 1.0 } * m[mu + nao * nu];
                    out[explicit][size * (3 * spins[s].atom_of[mu] + k) + at] -= x;
                    out[riding][size * (3 * parent + k) + at] += x;
                }
            }
        }
    }
    Ok(out)
}
