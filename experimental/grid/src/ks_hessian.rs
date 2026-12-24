//! The nuclear Hessian of an LDA's exchange-correlation energy times a
//! direction, at a fixed, closed-shell AO density matrix D, every
//! grid-response term included: the derivative of
//! [`ks_gradient::gradient`](crate::ks_gradient::gradient)'s total along a
//! nuclear displacement `b`, D's elements held fixed (what they add is the
//! response's, [`crate::ks_kernel`]).
//!
//! **The notation** is [`crate::ks_gradient`]'s: AO μ rides on its atom
//! `a(μ)`, point g on its parent P, and its weight is `w = v W_P`. The two
//! motions meet in an AO's value at a point, which depends on `r_g −
//! R_a(μ)` alone and moves along `b` by
//!
//! ```text
//! b_μ = b_P − b_a(μ),      φ_μ[b] = ∇φ_μ · b_μ,      ∇φ_μ[b] = ∇∇φ_μ b_μ.
//! ```
//!
//! `x[b]` is x's derivative along `b` throughout, and `J_μ x` the 3N-vector
//! with `+x` at the point's parent and `−x` at `a(μ)`, so that `b · J_μ x =
//! b_μ · x`.
//!
//! **The gradient, again.** At each point, with `(φD)_μ = Σ_ν φ_ν D_νμ`,
//!
//! ```text
//! dρ = Σ_μ J_μ 2 ∇φ_μ (φD)_μ,      dE = Σ_g v e dW + w de,      de = vrho dρ = Σ_μ J_μ 2 t_μ,
//! t_μ = vrho ∇φ_μ (φD)_μ.
//! ```
//!
//! **Its derivative along b**, the product rule on every factor that moves:
//!
//! ```text
//! H b = Σ_g v ( dW[b] e + dW e[b] )                            the weight term's,
//!     + Σ_g Σ_μ J_μ 2 ( v W[b] t_μ + w t_μ[b] )                the explicit and riding terms',
//!
//! W[b] = dW · b,      e[b] = vrho ρ[b],      vrho[b] = v2rho2 ρ[b],
//! ρ[b] = 2 Σ_μ φ_μ[b] (φD)_μ,
//! t_μ[b] = vrho[b] ∇φ_μ (φD)_μ + vrho ( ∇φ_μ[b] (φD)_μ + ∇φ_μ (φ[b] D)_μ ),
//! ```
//!
//! `(φ[b] D)_μ = Σ_ν φ_ν[b] D_νμ` the direction's one product with D. No AO
//! derivative past the second is needed. `W` and its derivatives are
//! [`crate::becke_d2`]'s, over the point's neighbour list, the only nuclei
//! they are not exactly zero at.
//!
//! **By term.** The product comes back as a
//! [`Gradient`](crate::response::Gradient), each field the derivative along
//! `b` of the gradient's field of that name: the `−x` half of `J_μ` is the
//! explicit term's, the `+x` half the riding term's. Each carries every way
//! `b` moves it (the explicit term's has the weights' motion and the
//! points'), so no field alone is the Hessian of anything; their sum is.
//!
//! **A fixed grid.** [`GridResponse::Fixed`](crate::ks_hessian::GridResponse)
//! holds the points and their weights: `b_P` and `W[b]` are zero, and the
//! riding and weight terms with them. That is the Hessian PySCF takes
//! unless asked for its grid response, the derivative of the gradient's
//! explicit term with only the basis moving, and symmetric in its own
//! right; it is not translation invariant.
//!
//! **Chunk by chunk, many directions at once.** The points go in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK) as [`crate::ks_gradient`]'s do.
//! [`hessian_products`](crate::ks_hessian::hessian_products) evaluates a
//! chunk's AOs, φD, functional, neighbour lists and dW once for all its
//! directions; a direction alone costs `φ[b] D` and `dW[b]`. An AO that
//! `b` does not move against the chunk's points, `b_μ = 0`, is left out of
//! its product with D: along one atom's coordinate that is every AO of the
//! other atoms at a point not on it, and at every point under a fixed grid.
//! Chunks run on the caller's rayon pool a fixed group at a time and are
//! added in point order, so the result does not depend on the thread count.
//! No threshold: every AO at every point, as [`crate::ks`].

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::becke_d1::{Riding, weight_d1_local};
use crate::becke_d2::weight_d2_times_local;
use crate::ks::order;
use crate::ks_density::{self, CHUNK};
use crate::molecule::MolecularGrid;
use crate::neighbours::Neighbours;
use crate::response::Gradient;
use crate::xc::{Functional, Xc, Xc2};

/// The chunks [`hessian_products`] runs in parallel before adding their
/// sums, so that it holds at most this many partial products per direction.
const GROUP: usize = 64;

/// The slot of `∂_i ∂_j φ` among the six second derivatives in
/// [`PAIRS`](crate::ao::PAIRS)' order.
const PAIR: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// Whether a product carries the grid's own motion (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridResponse {
    /// The points ride on their atoms and the weights move with them.
    Full,
    /// The points and their weights are held; the AOs alone move.
    Fixed,
}

/// `functional`'s Hessian at `dm` times `b`, every grid-response term
/// included, along each nuclear coordinate `3 C + k`: the one-direction,
/// summed [`hessian_products`] at [`GridResponse::Full`].
///
/// # Errors
///
/// [`hessian_products`]'.
///
/// # Panics
///
/// As [`hessian_products`].
pub fn hessian_times(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    b: &[f64],
) -> Result<Vec<f64>> {
    let products = hessian_products(grid, basis, dm, functional, GridResponse::Full, &[b])?;
    Ok(products[0].total())
}

/// `H b` for each direction `b` of `directions`, split by term (module
/// doc): `H` the second derivative of `functional`'s E_xc at `dm` (`nao ×
/// nao`, symmetric, either index order, its elements fixed) on `grid`,
/// `basis` the placed basis the AOs are, on `grid`'s nuclei in their order.
/// Under [`GridResponse::Fixed`] the riding and weight terms are zeros. The
/// partial sums held are at most a fixed count times `3N` per direction.
///
/// # Errors
///
/// A GGA's or a hybrid's `functional` is unsupported, by name; and
/// [`Neighbours::new`]'s.
///
/// # Panics
///
/// If `basis` does not group its shells by `grid`'s atoms, `dm` is not `nao
/// × nao`, or a direction is not one value per nuclear coordinate.
pub fn hessian_products<B: AsRef<[f64]> + Sync>(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    response: GridResponse,
    directions: &[B],
) -> Result<Vec<Gradient>> {
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks_hessian: {functional:?} is a GGA, and only an LDA's Hessian is written"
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
    for b in directions {
        assert_eq!(
            b.as_ref().len(),
            3 * natm,
            "a direction is one value per nuclear coordinate"
        );
    }
    let atom_of = atoms_of_aos(basis, nao);
    let (riding, volumes) = grid.riding();

    let zero = || Gradient {
        explicit: vec![0.0; 3 * natm],
        riding: vec![0.0; 3 * natm],
        weight: vec![0.0; 3 * natm],
    };
    let mut sums: Vec<Gradient> = directions.iter().map(|_| zero()).collect();
    let ranges: Vec<Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    for group in ranges.chunks(GROUP) {
        let parts: Vec<Vec<Gradient>> = group
            .par_iter()
            .map_init(Buffers::default, |buffers, range| {
                let riding = &riding[range.clone()];
                let weights = match response {
                    GridResponse::Full => {
                        Some(Weights::new(grid, riding, &volumes[range.clone()])?)
                    }
                    GridResponse::Fixed => None,
                };
                let chunk = Chunk::new(grid, &ao, dm, functional, &atom_of, range, buffers);
                directions
                    .iter()
                    .map(|b| {
                        let mut out = zero();
                        chunk.add(b.as_ref(), weights.as_ref(), &mut out)?;
                        Ok(out)
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        for part in &parts {
            for (sum, part) in sums.iter_mut().zip(part) {
                for (s, p) in [
                    (&mut sum.explicit, &part.explicit),
                    (&mut sum.riding, &part.riding),
                    (&mut sum.weight, &part.weight),
                ] {
                    s.iter_mut().zip(p).for_each(|(s, p)| *s += p);
                }
            }
        }
    }
    Ok(sums)
}

/// Each AO's atom in `basis`.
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

/// `out[p + n μ] = Σ_ν x[p + n ν] D_νμ` over the columns `ν` that `moves`
/// flags, the others of `x` being zero.
fn times_density(x: &[f64], moves: &[bool], dm: &[f64], n: usize, nao: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * nao];
    for (mu, out) in out.chunks_exact_mut(n.max(1)).take(nao).enumerate() {
        for nu in (0..nao).filter(|&nu| moves[nu]) {
            let d = dm[nu + nao * mu];
            for (o, &v) in out.iter_mut().zip(&x[n * nu..][..n]) {
                *o += d * v;
            }
        }
    }
    out
}

fn dot3(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

/// The buffers a thread reuses from chunk to chunk.
#[derive(Default)]
struct Buffers {
    ao: Vec<f64>,
    phi_d: Vec<f64>,
}

/// A chunk's partition weights: what their derivative along any direction
/// takes.
struct Weights<'a> {
    grid: &'a MolecularGrid,
    riding: &'a [Riding],
    volumes: &'a [f64],
    lists: Neighbours,
    /// dW over each point's list, [`weight_d1_local`]'s.
    d1: Vec<f64>,
}

impl<'a> Weights<'a> {
    fn new(grid: &'a MolecularGrid, riding: &'a [Riding], volumes: &'a [f64]) -> Result<Self> {
        let (charges, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);
        let lists = Neighbours::new(charges, nuclei, scheme, riding)?;
        let d1 = weight_d1_local(charges, nuclei, scheme, riding, &lists)?;
        Ok(Self {
            grid,
            riding,
            volumes,
            lists,
            d1,
        })
    }

    /// `v W[b]` at each point.
    fn along(&self, b: &[f64]) -> Vec<f64> {
        let offsets = self.lists.offsets();
        (0..self.volumes.len())
            .map(|p| {
                let row = &self.d1[3 * offsets[p]..3 * offsets[p + 1]];
                let dot: f64 = (self.lists.list(p).iter().zip(row.chunks_exact(3)))
                    .flat_map(|(&c, r)| r.iter().zip(&b[3 * c..3 * c + 3]).map(|(r, b)| r * b))
                    .sum();
                self.volumes[p] * dot
            })
            .collect()
    }

    /// `Σ_p v ( dW[b] e + dW e[b] )` into `out`, `xc` holding e and `e_b`
    /// e[b].
    fn add(&self, b: &[f64], xc: &[(Xc, Xc2)], e_b: &[f64], out: &mut [f64]) -> Result<()> {
        let (charges, nuclei, scheme) = (&self.grid.charges, &self.grid.nuclei, self.grid.scheme);
        let d2b = weight_d2_times_local(charges, nuclei, scheme, self.riding, &self.lists, b)?;
        let offsets = self.lists.offsets();
        for (p, &v) in self.volumes.iter().enumerate() {
            let listed = 3 * offsets[p]..3 * offsets[p + 1];
            let (d1, d2b) = (&self.d1[listed.clone()], &d2b[listed]);
            let (ve, ve_b) = (v * xc[p].0.e, v * e_b[p]);
            for (&c, (d1, d2b)) in
                (self.lists.list(p).iter()).zip(d1.chunks_exact(3).zip(d2b.chunks_exact(3)))
            {
                for (k, o) in out[3 * c..3 * c + 3].iter_mut().enumerate() {
                    *o += ve * d2b[k] + ve_b * d1[k];
                }
            }
        }
        Ok(())
    }
}

/// One chunk's values at its points, which every direction shares.
struct Chunk<'a> {
    n: usize,
    nao: usize,
    dm: &'a [f64],
    atom_of: &'a [usize],
    /// Each point's parent and weight.
    parents: Vec<usize>,
    weights: &'a [f64],
    /// The AOs through second derivatives, in [`crate::ao`]'s layout.
    ao: &'a [f64],
    phi_d: &'a [f64],
    xc: Vec<(Xc, Xc2)>,
}

impl<'a> Chunk<'a> {
    fn new(
        grid: &'a MolecularGrid,
        ao: &Ao<'_>,
        dm: &'a [f64],
        functional: Functional,
        atom_of: &'a [usize],
        range: &Range<usize>,
        buffers: &'a mut Buffers,
    ) -> Self {
        let (n, nao) = (range.len(), ao.nao());
        // Two derivatives past the density's order (module doc).
        let ao_order = order(functional) + 2;
        buffers.ao.resize(n * nao * components(ao_order), 0.0);
        buffers.phi_d.resize(n * nao, 0.0);
        ao.eval_chunk(&grid.points[range.clone()], ao_order, &mut buffers.ao);
        let density = ks_density::chunk(
            &buffers.ao,
            n,
            nao,
            order(functional),
            dm,
            &mut buffers.phi_d,
        );
        let xc = (density.rho.iter())
            .map(|&rho| functional.eval2(rho, 0.0))
            .collect();
        let parent_of = |p: usize| grid.ranges.partition_point(|r| r.end <= p);
        Self {
            n,
            nao,
            dm,
            atom_of,
            parents: range.clone().map(parent_of).collect(),
            weights: &grid.weights[range.clone()],
            ao: &buffers.ao,
            phi_d: &buffers.phi_d,
            xc,
        }
    }

    /// Component `c` of AO `mu` at each point.
    fn column(&self, mu: usize, c: usize) -> &[f64] {
        &self.ao[self.n * (mu + self.nao * c)..][..self.n]
    }

    /// The chunk's `H b` into `out` (module doc), the grid held if there
    /// are no `weights`.
    fn add(&self, b: &[f64], weights: Option<&Weights<'_>>, out: &mut Gradient) -> Result<()> {
        let (n, nao) = (self.n, self.nao);
        let block = |a: usize| [b[3 * a], b[3 * a + 1], b[3 * a + 2]];
        // b_P at each point, 0 on a held grid; b_μ is this less b_a(μ).
        let b_p: Vec<[f64; 3]> = match weights {
            Some(_) => self.parents.iter().map(|&a| block(a)).collect(),
            None => vec![[0.0; 3]; n],
        };
        let motion = |mu: usize, p: usize| {
            let b_a = block(self.atom_of[mu]);
            [0, 1, 2].map(|k| b_p[p][k] - b_a[k])
        };

        // φ[b], which AOs move at all, and ρ[b].
        let mut phi_b = vec![0.0; n * nao];
        let mut moves = vec![false; nao];
        let mut rho_b = vec![0.0; n];
        for mu in 0..nao {
            moves[mu] = (0..n).any(|p| motion(mu, p) != [0.0; 3]);
            if !moves[mu] {
                continue;
            }
            let d = [1, 2, 3].map(|c| self.column(mu, c));
            let phi_d = &self.phi_d[n * mu..][..n];
            for (p, o) in phi_b[n * mu..][..n].iter_mut().enumerate() {
                *o = dot3([d[0][p], d[1][p], d[2][p]], motion(mu, p));
                rho_b[p] += 2.0 * *o * phi_d[p];
            }
        }
        let phi_b_d = times_density(&phi_b, &moves, self.dm, n, nao);

        // v W[b], and 2 ( v W[b] t_μ + w t_μ[b] ) = ∇φ_μ [ c0 (φD)_μ + c1
        // (φ[b] D)_μ ] + c1 ∇φ_μ[b] (φD)_μ.
        let vw_b = weights.map_or_else(|| vec![0.0; n], |weights| weights.along(b));
        let coefficient: Vec<[f64; 2]> = (0..n)
            .map(|p| {
                let (x, x2) = &self.xc[p];
                let w = self.weights[p];
                [
                    2.0 * (vw_b[p] * x.vrho + w * x2.v2rho2 * rho_b[p]),
                    2.0 * w * x.vrho,
                ]
            })
            .collect();
        let mut ride = vec![[0.0; 3]; n];
        for mu in 0..nao {
            let phi_d = &self.phi_d[n * mu..][..n];
            let phi_b_d = &phi_b_d[n * mu..][..n];
            for k in 0..3 {
                let d = self.column(mu, 1 + k);
                let h = PAIR[k].map(|q| self.column(mu, 4 + q));
                let mut explicit = 0.0;
                for p in 0..n {
                    let [c0, c1] = coefficient[p];
                    let d_b = dot3([h[0][p], h[1][p], h[2][p]], motion(mu, p));
                    let t = d[p] * (c0 * phi_d[p] + c1 * phi_b_d[p]) + c1 * d_b * phi_d[p];
                    explicit += t;
                    ride[p][k] += t;
                }
                out.explicit[3 * self.atom_of[mu] + k] -= explicit;
            }
        }

        if let Some(weights) = weights {
            for (&a, t) in self.parents.iter().zip(&ride) {
                for (o, t) in out.riding[3 * a..3 * a + 3].iter_mut().zip(t) {
                    *o += t;
                }
            }
            let e_b: Vec<f64> = (0..n).map(|p| self.xc[p].0.vrho * rho_b[p]).collect();
            weights.add(b, &self.xc, &e_b, &mut out.weight)?;
        }
        Ok(())
    }
}
