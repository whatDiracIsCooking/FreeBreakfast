//! The nuclear Hessian of an LDA's or a GGA's exchange-correlation energy
//! (of a hybrid, its semilocal part) times a direction, at a fixed,
//! closed-shell AO density matrix D, every grid-response term included: the
//! derivative of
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
//! `u = 2 vsigma ∇ρ` and `y_ν = u · ∇φ_ν` (both 0 for an LDA),
//!
//! ```text
//! dE = Σ_g v e dW + w de,      de = vrho dρ + u · d∇ρ = Σ_μ J_μ 2 t_μ,
//! t_μ = ∇φ_μ [ vrho (φD)_μ + (yD)_μ ] + (φD)_μ ∇∇φ_μ u.
//! ```
//!
//! **Its derivative along b**, the product rule on every factor that moves:
//!
//! ```text
//! H b = Σ_g v ( dW[b] e + dW e[b] )                            the weight term's,
//!     + Σ_g Σ_μ J_μ 2 ( v W[b] t_μ + w t_μ[b] )                the explicit and riding terms',
//!
//! W[b]      = dW · b,
//! ρ[b]      = 2 Σ_μ φ_μ[b] (φD)_μ,
//! ∇ρ[b]     = 2 Σ_μ ( ∇φ_μ[b] (φD)_μ + ∇φ_μ (φ[b] D)_μ ),      σ[b] = 2 ∇ρ · ∇ρ[b],
//! e[b]      = vrho ρ[b] + vsigma σ[b],
//! vrho[b]   = v2rho2 ρ[b] + v2rhosigma σ[b],
//! vsigma[b] = v2rhosigma ρ[b] + v2sigma2 σ[b],
//! u[b]      = 2 vsigma[b] ∇ρ + 2 vsigma ∇ρ[b],
//! y_ν[b]    = u[b] · ∇φ_ν + u · ∇φ_ν[b],
//! t_μ[b]    = ∇φ_μ[b] [ vrho (φD)_μ + (yD)_μ ]
//!           + ∇φ_μ [ vrho[b] (φD)_μ + vrho (φ[b] D)_μ + (y[b] D)_μ ]
//!           + (φ[b] D)_μ ∇∇φ_μ u + (φD)_μ ( ∇∇φ_μ u[b] + ∇∇∇φ_μ[u, b_μ] ),
//! ```
//!
//! `(φ[b] D)_μ = Σ_ν φ_ν[b] D_νμ`, and `(yD)_μ` and `(y[b] D)_μ` alike: a
//! direction's one product with D for an LDA, two for a GGA. An LDA takes
//! the AOs' derivatives through the second, a GGA through the third. `W`
//! and its derivatives are [`crate::becke_d2`]'s, over the point's
//! neighbour list, the only nuclei they are not exactly zero at.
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
//! **By the density.** The product's derivative along a trial density X, D's
//! own change, is `d/dR d/db tr(X V_xc)`
//! ([`hessian_times_density`](crate::ks_hessian::hessian_times_density)),
//! an LDA's: [`crate::ks_cubic`]'s sums with X in its first direction's
//! place.
//!
//! **Chunk by chunk, many directions at once.** The points go in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK) as [`crate::ks_gradient`]'s do.
//! [`hessian_products`](crate::ks_hessian::hessian_products) evaluates a
//! chunk's AOs, φD, functional, neighbour lists and dW once for all its
//! directions (a GGA's `yD` too); a direction alone costs its products with
//! D and `dW[b]`. An AO that `b` does not move against the chunk's points,
//! `b_μ = 0`, is left out of `φ[b] D`: along one atom's coordinate that is
//! every AO of the other atoms at a point not on it, and at every point
//! under a fixed grid.
//! Chunks run on the caller's rayon pool a fixed group at a time and are
//! added in point order, so the result does not depend on the thread count.
//! No threshold: every AO at every point, as [`crate::ks`].

use std::array::from_fn;
use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, TRIPLES, components};
use crate::becke_d1::{Riding, weight_d1_local};
use crate::becke_d2::weight_d2_times_local;
use crate::ks::order;
use crate::ks_cubic::{self, First};
use crate::ks_density::{self, CHUNK, Density};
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

/// The slot of `∂_i ∂_j ∂_k φ` among the ten third derivatives in
/// [`TRIPLES`]' order.
fn triple(i: usize, j: usize, k: usize) -> usize {
    let mut axes = [i, j, k];
    axes.sort_unstable();
    TRIPLES
        .iter()
        .position(|&(i, j, k)| [i, j, k] == axes)
        .expect("every triple is stored")
}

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

/// The derivative of [`hessian_times`]`(.., b)` along the density `x` (`nao ×
/// nao`, symmetric, either index order), its value at `dm + t x`
/// differentiated in t at 0: along each nuclear coordinate c, `d/dR_c d/db
/// tr(x V_xc)`, x's elements fixed, every grid-response term included.
///
/// # Errors
///
/// `Unsupported` for a GGA; [`Neighbours::new`]'s.
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, `dm` or `x` is not
/// `nao × nao`, or `b` is not one value per nuclear coordinate.
pub fn hessian_times_density(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    x: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks_hessian::hessian_times_density: {functional:?} is a GGA; an LDA's alone \
             is written"
        )));
    }
    let walk = ks_cubic::Walk::new(grid, basis, dm, functional, false, 1, First::Density(x), b);
    ks_cubic::contraction(&walk)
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
    products::<1, ClosedShell, B>(grid, basis, [dm], functional, response, directions)
}

/// [`hessian_products`] of an energy of `N` densities, `dms` their matrices
/// and `F` the functional of them: the closed shell's one, or
/// [`crate::uks_hessian`]'s two.
///
/// # Errors
///
/// [`Neighbours::new`]'s.
///
/// # Panics
///
/// As [`hessian_products`], for each of `dms`.
pub(crate) fn products<const N: usize, F: Channels<N>, B: AsRef<[f64]> + Sync>(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dms: [&[f64]; N],
    functional: Functional,
    response: GridResponse,
    directions: &[B],
) -> Result<Vec<Gradient>> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let ao = Ao::new(basis);
    let nao = ao.nao();
    for dm in dms {
        assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    }
    for b in directions {
        assert_eq!(
            b.as_ref().len(),
            3 * natm,
            "a direction is one value per nuclear coordinate"
        );
    }
    let atom_of = ao.atoms();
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
            .map_init(Buffers::new, |buffers, range| {
                let riding = &riding[range.clone()];
                let weights = match response {
                    GridResponse::Full => {
                        Some(Weights::new(grid, riding, &volumes[range.clone()])?)
                    }
                    GridResponse::Fixed => None,
                };
                let chunk =
                    Chunk::<N, F>::new(grid, &ao, dms, functional, &atom_of, range, buffers);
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

/// `out[p + n μ] = Σ_ν x[p + n ν] D_νμ` over the columns `ν` that `moves`
/// flags, the others of `x` being zero.
pub(crate) fn times_density(
    x: &[f64],
    moves: &[bool],
    dm: &[f64],
    n: usize,
    nao: usize,
) -> Vec<f64> {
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

/// Per point, `vrho` and `u = ∂e/∂∇ρ` of one density, or their derivatives
/// along a direction; `u` empty for an LDA.
pub(crate) type Potential = (Vec<f64>, Vec<[f64; 3]>);

/// A functional of `N` densities at a chunk's points: all [`products`] takes
/// of it, unweighted. Each density enters de alike, through its own `vrho`
/// and `u` (module doc); how one's motion moves another's is here alone.
pub(crate) trait Channels<const N: usize>: Sized {
    /// The functional at `density`, through [`order`]`(functional)`.
    fn new(density: [Density; N], functional: Functional) -> Self;

    /// e at each point.
    fn energy(&self) -> Vec<f64>;

    /// Each density's `(vrho, u)`.
    fn potential(&self) -> &[Potential; N];

    /// e[b] at each point and each density's `(vrho[b], u[b])`, from its
    /// ρ[b] and ∇ρ[b] (empty for an LDA) at each point.
    fn along(
        &self,
        rho_b: &[Vec<f64>; N],
        grad_b: &[Vec<[f64; 3]>; N],
    ) -> (Vec<f64>, [Potential; N]);
}

/// The closed shell's one density (module doc).
struct ClosedShell {
    xc: Vec<(Xc, Xc2)>,
    /// ∇ρ at each point; empty for an LDA.
    grad: Vec<[f64; 3]>,
    potential: [Potential; 1],
}

impl Channels<1> for ClosedShell {
    fn new([density]: [Density; 1], functional: Functional) -> Self {
        let xc: Vec<(Xc, Xc2)> = (density.rho.iter().enumerate())
            .map(|(p, &rho)| {
                let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
                functional.eval2(rho, sigma)
            })
            .collect();
        let vrho = xc.iter().map(|(x, _)| x.vrho).collect();
        let u = (xc.iter().zip(&density.grad))
            .map(|((x, _), g)| g.map(|g| 2.0 * x.vsigma * g))
            .collect();
        Self {
            xc,
            grad: density.grad,
            potential: [(vrho, u)],
        }
    }

    fn energy(&self) -> Vec<f64> {
        self.xc.iter().map(|(x, _)| x.e).collect()
    }

    fn potential(&self) -> &[Potential; 1] {
        &self.potential
    }

    fn along(
        &self,
        [rho_b]: &[Vec<f64>; 1],
        [grad_b]: &[Vec<[f64; 3]>; 1],
    ) -> (Vec<f64>, [Potential; 1]) {
        let mut e_b = Vec::with_capacity(rho_b.len());
        let mut vrho_b = Vec::with_capacity(rho_b.len());
        let mut u_b = Vec::with_capacity(grad_b.len());
        for (p, ((x, x2), &rho_b)) in self.xc.iter().zip(rho_b).enumerate() {
            let sigma_b = match grad_b.get(p) {
                Some(&g_b) => 2.0 * dot3(self.grad[p], g_b),
                None => 0.0,
            };
            e_b.push(x.vrho * rho_b + x.vsigma * sigma_b);
            vrho_b.push(x2.v2rho2 * rho_b + x2.v2rhosigma * sigma_b);
            if let Some(g_b) = grad_b.get(p) {
                let vsigma_b = x2.v2rhosigma * rho_b + x2.v2sigma2 * sigma_b;
                u_b.push([0, 1, 2].map(|k| 2.0 * (vsigma_b * self.grad[p][k] + x.vsigma * g_b[k])));
            }
        }
        (e_b, [(vrho_b, u_b)])
    }
}

/// The buffers a thread reuses from chunk to chunk: the AOs, and each
/// density's φD.
struct Buffers<const N: usize> {
    ao: Vec<f64>,
    phi_d: [Vec<f64>; N],
}

impl<const N: usize> Buffers<N> {
    fn new() -> Self {
        Self {
            ao: Vec::new(),
            phi_d: from_fn(|_| Vec::new()),
        }
    }
}

/// A chunk's partition weights: what their derivative along any direction
/// takes.
pub(crate) struct Weights<'a> {
    grid: &'a MolecularGrid,
    riding: &'a [Riding],
    volumes: &'a [f64],
    lists: Neighbours,
    /// dW over each point's list, [`weight_d1_local`]'s.
    d1: Vec<f64>,
}

impl<'a> Weights<'a> {
    pub(crate) fn new(
        grid: &'a MolecularGrid,
        riding: &'a [Riding],
        volumes: &'a [f64],
    ) -> Result<Self> {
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
    pub(crate) fn along(&self, b: &[f64]) -> Vec<f64> {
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

    /// `Σ_p v ( dW[b] e + dW e[b] )` into `out`, at each point's `e` and
    /// e[b].
    fn add(&self, b: &[f64], e: &[f64], e_b: &[f64], out: &mut [f64]) -> Result<()> {
        let (charges, nuclei, scheme) = (&self.grid.charges, &self.grid.nuclei, self.grid.scheme);
        let d2b = weight_d2_times_local(charges, nuclei, scheme, self.riding, &self.lists, b)?;
        let offsets = self.lists.offsets();
        for (p, &v) in self.volumes.iter().enumerate() {
            let listed = 3 * offsets[p]..3 * offsets[p + 1];
            let (d1, d2b) = (&self.d1[listed.clone()], &d2b[listed]);
            let (ve, ve_b) = (v * e[p], v * e_b[p]);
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
struct Chunk<'a, const N: usize, F> {
    n: usize,
    nao: usize,
    dms: [&'a [f64]; N],
    atom_of: &'a [usize],
    /// Each point's parent and weight.
    parents: Vec<usize>,
    weights: &'a [f64],
    /// The AOs through two derivatives past the density's order, in [`crate::ao`]'s layout.
    ao: &'a [f64],
    /// Each density's φD, `n × nao`.
    phi_d: &'a [Vec<f64>; N],
    functional: F,
    /// Each density's yD, `n × nao`; None for an LDA.
    y_d: Option<[Vec<f64>; N]>,
}

impl<'a, const N: usize, F: Channels<N>> Chunk<'a, N, F> {
    fn new(
        grid: &'a MolecularGrid,
        ao: &Ao<'_>,
        dms: [&'a [f64]; N],
        functional: Functional,
        atom_of: &'a [usize],
        range: &Range<usize>,
        buffers: &'a mut Buffers<N>,
    ) -> Self {
        let (n, nao) = (range.len(), ao.nao());
        // Two derivatives past the density's order (module doc).
        let ao_order = order(functional) + 2;
        buffers.ao.resize(n * nao * components(ao_order), 0.0);
        ao.eval_chunk(&grid.points[range.clone()], ao_order, &mut buffers.ao);
        let density = from_fn(|s| {
            let phi_d = &mut buffers.phi_d[s];
            phi_d.resize(n * nao, 0.0);
            ks_density::chunk(&buffers.ao, n, nao, order(functional), dms[s], phi_d)
        });
        let parent_of = |p: usize| grid.ranges.partition_point(|r| r.end <= p);
        let mut chunk = Self {
            n,
            nao,
            dms,
            atom_of,
            parents: range.clone().map(parent_of).collect(),
            weights: &grid.weights[range.clone()],
            ao: &buffers.ao,
            phi_d: &buffers.phi_d,
            functional: F::new(density, functional),
            y_d: None,
        };
        if order(functional) > 0 {
            chunk.y_d = Some(from_fn(|s| {
                let u = &chunk.functional.potential()[s].1;
                let mut y = vec![0.0; n * nao];
                for nu in 0..nao {
                    let d = chunk.columns(nu, [1, 2, 3]);
                    for (p, y) in y[n * nu..][..n].iter_mut().enumerate() {
                        *y = dot3(u[p], d.map(|d| d[p]));
                    }
                }
                times_density(&y, &vec![true; nao], dms[s], n, nao)
            }));
        }
        chunk
    }

    /// Component `c` of AO `mu` at each point.
    fn column(&self, mu: usize, c: usize) -> &[f64] {
        &self.ao[self.n * (mu + self.nao * c)..][..self.n]
    }

    /// Three components of AO `mu`.
    fn columns(&self, mu: usize, c: [usize; 3]) -> [&[f64]; 3] {
        c.map(|c| self.column(mu, c))
    }

    /// The nine second derivatives of AO `mu`, `[i][j]`.
    fn second(&self, mu: usize) -> [[&[f64]; 3]; 3] {
        PAIR.map(|row| self.columns(mu, row.map(|q| 4 + q)))
    }

    /// The 27 third derivatives of AO `mu`, `[i][j][k]`.
    fn third(&self, mu: usize, slots: &[[[usize; 3]; 3]; 3]) -> [[[&[f64]; 3]; 3]; 3] {
        slots.map(|plane| plane.map(|row| self.columns(mu, row.map(|q| 10 + q))))
    }

    /// Density `s`'s ∇ρ[b] at each point (module doc): `motion(μ, p)` is b_μ
    /// at point p, `phi_b_d` its φ[b] D.
    fn gradient_along(
        &self,
        s: usize,
        motion: &impl Fn(usize, usize) -> [f64; 3],
        phi_b_d: &[f64],
    ) -> Vec<[f64; 3]> {
        let (n, nao) = (self.n, self.nao);
        let mut grad_b = vec![[0.0; 3]; n];
        for mu in 0..nao {
            let (d, h) = (self.columns(mu, [1, 2, 3]), self.second(mu));
            let (phi_d, phi_b_d) = (&self.phi_d[s][n * mu..][..n], &phi_b_d[n * mu..][..n]);
            for (p, out) in grad_b.iter_mut().enumerate() {
                let m = motion(mu, p);
                for (j, o) in out.iter_mut().enumerate() {
                    let d_b = dot3(h[j].map(|h| h[p]), m);
                    *o += 2.0 * (d_b * phi_d[p] + d[j][p] * phi_b_d[p]);
                }
            }
        }
        grad_b
    }

    /// Density `s`'s `y[b] D`, `n × nao`, at its `u[b]`.
    fn y_along(
        &self,
        s: usize,
        motion: &impl Fn(usize, usize) -> [f64; 3],
        u_b: &[[f64; 3]],
    ) -> Vec<f64> {
        let (n, nao) = (self.n, self.nao);
        let u = &self.functional.potential()[s].1;
        let mut y = vec![0.0; n * nao];
        for nu in 0..nao {
            let (d, h) = (self.columns(nu, [1, 2, 3]), self.second(nu));
            for (p, y) in y[n * nu..][..n].iter_mut().enumerate() {
                let m = motion(nu, p);
                let d_b = h.map(|h| dot3(h.map(|h| h[p]), m));
                *y = dot3(u_b[p], d.map(|d| d[p])) + dot3(u[p], d_b);
            }
        }
        times_density(&y, &vec![true; nao], self.dms[s], n, nao)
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

        // φ[b], which AOs move at all, and each ρ[b].
        let mut phi_b = vec![0.0; n * nao];
        let mut moves = vec![false; nao];
        let mut rho_b: [Vec<f64>; N] = from_fn(|_| vec![0.0; n]);
        for mu in 0..nao {
            moves[mu] = (0..n).any(|p| motion(mu, p) != [0.0; 3]);
            if !moves[mu] {
                continue;
            }
            let d = self.columns(mu, [1, 2, 3]);
            for (p, o) in phi_b[n * mu..][..n].iter_mut().enumerate() {
                *o = dot3([d[0][p], d[1][p], d[2][p]], motion(mu, p));
                for (rho_b, phi_d) in rho_b.iter_mut().zip(self.phi_d) {
                    rho_b[p] += 2.0 * *o * phi_d[p + n * mu];
                }
            }
        }
        let phi_b_d = self.dms.map(|dm| times_density(&phi_b, &moves, dm, n, nao));
        let grad_b = from_fn(|s| match self.y_d {
            Some(_) => self.gradient_along(s, &motion, &phi_b_d[s]),
            None => Vec::new(),
        });
        let (e_b, along) = self.functional.along(&rho_b, &grad_b);

        // v W[b]; then each density's terms.
        let vw_b = weights.map_or_else(|| vec![0.0; n], |weights| weights.along(b));
        let mut ride = vec![[0.0; 3]; n];
        for s in 0..N {
            self.add_terms(
                s,
                &motion,
                &vw_b,
                &phi_b_d[s],
                &along[s],
                &mut out.explicit,
                &mut ride,
            );
        }

        if let Some(weights) = weights {
            for (&a, t) in self.parents.iter().zip(&ride) {
                for (o, t) in out.riding[3 * a..3 * a + 3].iter_mut().zip(t) {
                    *o += t;
                }
            }
            weights.add(b, &self.functional.energy(), &e_b, &mut out.weight)?;
        }
        Ok(())
    }

    /// Density `s`'s `2 ( v W[b] t_μ + w t_μ[b] )` (module doc): less each
    /// AO's sum over the points into `explicit` at its atom, and each point's
    /// over the AOs into `ride`. `vw_b` is `v W[b]` at each point, `phi_b_d`
    /// its φ[b] D and `along` its `(vrho[b], u[b])`.
    #[allow(clippy::too_many_arguments)]
    fn add_terms(
        &self,
        s: usize,
        motion: &impl Fn(usize, usize) -> [f64; 3],
        vw_b: &[f64],
        phi_b_d: &[f64],
        (vrho_b, u_b): &Potential,
        explicit: &mut [f64],
        ride: &mut [[f64; 3]],
    ) {
        let (n, nao) = (self.n, self.nao);
        let (vrho, u) = &self.functional.potential()[s];
        // yD and y[b] D, a GGA's.
        let sigma = (self.y_d.as_ref()).map(|y_d| (&y_d[s], self.y_along(s, motion, u_b)));
        // The vrho terms as ∇φ_μ [ c0 (φD)_μ + c1 (φ[b] D)_μ ] + c1 ∇φ_μ[b]
        // (φD)_μ.
        let coefficient: Vec<[f64; 2]> = (0..n)
            .map(|p| {
                let w = self.weights[p];
                [2.0 * (vw_b[p] * vrho[p] + w * vrho_b[p]), 2.0 * w * vrho[p]]
            })
            .collect();
        let slots = [0, 1, 2].map(|i| [0, 1, 2].map(|j| [0, 1, 2].map(|k| triple(i, j, k))));
        for mu in 0..nao {
            let third = sigma.is_some().then(|| self.third(mu, &slots));
            let phi_d = &self.phi_d[s][n * mu..][..n];
            let phi_b_d = &phi_b_d[n * mu..][..n];
            for k in 0..3 {
                let d = self.column(mu, 1 + k);
                let h = PAIR[k].map(|q| self.column(mu, 4 + q));
                let mut sum = 0.0;
                for p in 0..n {
                    let [c0, c1] = coefficient[p];
                    let d_b = dot3([h[0][p], h[1][p], h[2][p]], motion(mu, p));
                    let t = d[p] * (c0 * phi_d[p] + c1 * phi_b_d[p]) + c1 * d_b * phi_d[p];
                    sum += t;
                    ride[p][k] += t;
                }
                // Their σ terms.
                if let (Some((y_d, y_b_d)), Some(third)) = (&sigma, &third) {
                    let (y_d, y_b_d) = (&y_d[n * mu..][..n], &y_b_d[n * mu..][..n]);
                    for p in 0..n {
                        let (m, u, h) = (motion(mu, p), u[p], h.map(|h| h[p]));
                        let h_u = dot3(h, u);
                        let third = dot3(u, third[k].map(|row| dot3(row.map(|x| x[p]), m)));
                        let t = vw_b[p] * (d[p] * y_d[p] + phi_d[p] * h_u)
                            + self.weights[p]
                                * (dot3(h, m) * y_d[p]
                                    + d[p] * y_b_d[p]
                                    + phi_b_d[p] * h_u
                                    + phi_d[p] * (dot3(h, u_b[p]) + third));
                        sum += 2.0 * t;
                        ride[p][k] += 2.0 * t;
                    }
                }
                explicit[3 * self.atom_of[mu] + k] -= sum;
            }
        }
    }
}
