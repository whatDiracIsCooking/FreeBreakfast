//! The third nuclear derivative of an LDA's or a GGA's exchange-correlation
//! energy (of a hybrid, its semilocal part) at a fixed, closed-shell AO
//! density matrix D, contracted with two nuclear displacements `a` and `b`,
//! every grid-response term included: the derivative of
//! [`ks_hessian::hessian_times`](crate::ks_hessian::hessian_times)
//! along `a`, D's elements held fixed.
//!
//! **The notation** is [`crate::ks_hessian`]'s: AO μ rides on its atom
//! `a(μ)`, point g on its parent P with the weight `w = v W_P`, an AO's value
//! at a point moves along `b` by `b_μ = b_P − b_a(μ)`, `x[b]` is x's
//! derivative along `b`, and `J_μ x` the 3N-vector with `+x` at the point's
//! parent and `−x` at `a(μ)`. With `u = 2 vsigma ∇ρ` and `y_ν = u · ∇φ_ν`
//! (both 0 for an LDA) the gradient is
//!
//! ```text
//! dE = Σ_g v e dW + w Σ_μ J_μ 2 t_μ,
//! t_μ = ∇φ_μ [ vrho (φD)_μ + (yD)_μ ] + (φD)_μ ∇∇φ_μ u.
//! ```
//!
//! **Jets.** Each factor is carried as its value and its derivatives along
//! `a`, along `b` and along both, `x + x[a] ε_a + x[b] ε_b + x[a,b] ε_a ε_b`,
//! `ε_a² = ε_b² = 0`, four numbers whose product is the product rule,
//!
//! ```text
//! (xy)[a,b] = x[a,b] y + x[a] y[b] + x[b] y[a] + x y[a,b].
//! ```
//!
//! So the cubic is the gradient's own formula in jets, its `ε_a ε_b` part
//! read off, of factors whose jets are
//!
//! ```text
//! φ_μ:     φ_μ[a] = ∇φ_μ · a_μ,   φ_μ[b] = ∇φ_μ · b_μ,   φ_μ[a,b] = a_μ ∇∇φ_μ b_μ,
//! ∇φ_μ:    the same of each component, one derivative up; ∇∇φ_μ two up,
//! φD, yD:  (φD)[·] = φ[·] D,   (yD)[·] = y[·] D,
//! ρ, ∇ρ:   Σ_μ φ_μ (φD)_μ and 2 Σ_μ ∇φ_μ (φD)_μ, in jets,
//! σ:       ∇ρ · ∇ρ, in jets,
//! e(ρ, σ): e[a] = vrho ρ[a] + vsigma σ[a],
//!          e[a,b] = v2rho2 ρ[a] ρ[b] + v2rhosigma (ρ[a] σ[b] + σ[a] ρ[b])
//!                 + v2sigma2 σ[a] σ[b] + vrho ρ[a,b] + vsigma σ[a,b],
//! vrho, vsigma: the same, through the second and third partials,
//! v W:     W[a] = dW · a,   W[b] = dW · b,   W[a,b] = dW[b] · a,
//! v dW:    dW[a], dW[b] and dW[a,b],
//! ```
//!
//! dW's three [`crate::becke_d2`]'s and [`crate::becke_d3`]'s over the
//! point's neighbour list, the only nuclei they are not exactly zero at. The
//! AOs' derivatives run through the third, a GGA's through the fourth. No factor is formed for a
//! coordinate of the free index: `J_μ` places each AO's three numbers.
//!
//! **A trial density in `a`'s place.** The same formula with `a` a symmetric
//! X, the density matrix `D + ε_a X` and nothing else moving along it, is
//! [`ks_hessian::hessian_times_density`](crate::ks_hessian::hessian_times_density):
//! `φ[a]`, `φ[a,b]`, `W[a]` and `W[a,b]` are 0, and `(φD)[a] = φX` and
//! `(φD)[a,b] = φ[b] X`.
//!
//! **Chunk by chunk.** Each atom's points in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK), so that a chunk has one parent and
//! `a_μ` and `b_μ` are one vector an AO. A chunk's cost is its AOs, four
//! products with D (an AO that moves along neither left out of the moved
//! ones), a GGA's four more, and the weights' derivatives. Chunks run on the caller's rayon pool
//! a fixed group at a time and are added in point order, so the result does
//! not depend on the thread count. No threshold: every AO at every point, as
//! [`crate::ks`].

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, PAIRS, QUADRUPLES, TRIPLES, components};
use crate::becke_d1::{Riding, weight_d1_local};
use crate::becke_d2::weight_d2_times_local;
use crate::becke_d3::weight_d3_times_local;
use crate::ks::order;
use crate::ks_density::CHUNK;
use crate::ks_hessian::times_density;
use crate::molecule::MolecularGrid;
use crate::neighbours::Neighbours;
use crate::response::listed_dot;
use crate::xc::{Functional, Xc, Xc2, Xc3};

/// The chunks [`cubic_times`] runs in parallel before adding their sums, so
/// that it holds at most this many partial contractions.
const GROUP: usize = 64;

/// The third nuclear derivatives of `functional`'s E_xc at `dm` (`nao ×
/// nao`, symmetric, either index order, its elements fixed) contracted with
/// `a` and `b`, every grid-response term included, along each nuclear
/// coordinate `3 C + k`: the derivative of
/// [`ks_hessian::hessian_times`](crate::ks_hessian::hessian_times)`(.., b)`
/// along `a`. `basis` is the placed basis the AOs are, on `grid`'s nuclei in
/// their order.
///
/// # Errors
///
/// [`Neighbours::new`]'s.
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, `dm` is not `nao ×
/// nao`, or `a` or `b` is not one value per nuclear coordinate; and as
/// [`Functional::eval3`].
pub fn cubic_times(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    let gga = order(functional) > 0;
    contraction(&Walk::new(
        grid,
        basis,
        dm,
        functional,
        gga,
        1,
        First::Nuclei(a),
        b,
    ))
}

/// The `ε_a ε_b` part of `walk`'s gradient, summed over the grid.
pub(crate) fn contraction(walk: &Walk<'_>) -> Result<Vec<f64>> {
    let n3 = 3 * walk.grid.nuclei.len();
    let mut sum = vec![0.0; n3];
    walk.each_chunk(
        GROUP,
        |chunk| {
            let mut out = vec![0.0; n3];
            chunk.add_gradient(&mut out)?;
            Ok(out)
        },
        |part| sum.iter_mut().zip(part).for_each(|(s, p)| *s += p),
    )?;
    Ok(sum)
}

/// A number with its derivatives along `a`, along `b` and along both (module
/// doc): `[x, x[a], x[b], x[a,b]]`.
pub(crate) type Jet = [f64; 4];

/// `(xy)[a,b]`.
fn product_ab(x: Jet, y: Jet) -> f64 {
    x[3] * y[0] + x[1] * y[2] + x[2] * y[1] + x[0] * y[3]
}

pub(crate) fn product(x: Jet, y: Jet) -> Jet {
    [
        x[0] * y[0],
        x[1] * y[0] + x[0] * y[1],
        x[2] * y[0] + x[0] * y[2],
        product_ab(x, y),
    ]
}

/// `f(ρ, σ)`'s jet from f, its partials by ρ and by σ, and the second by ρρ,
/// ρσ and σσ.
fn compose(f: f64, [r, s]: [f64; 2], [rr, rs, ss]: [f64; 3], rho: Jet, sigma: Jet) -> Jet {
    let along = |i: usize| r * rho[i] + s * sigma[i];
    let both = rr * rho[1] * rho[2]
        + rs * (rho[1] * sigma[2] + sigma[1] * rho[2])
        + ss * sigma[1] * sigma[2];
    [f, along(1), along(2), both + along(3)]
}

/// The jets of e, vrho and vsigma at ρ's and σ's.
fn functional_jets((x, x2, x3): (Xc, Xc2, Xc3), rho: Jet, sigma: Jet) -> [Jet; 3] {
    let second = [x2.v2rho2, x2.v2rhosigma, x2.v2sigma2];
    [
        compose(x.e, [x.vrho, x.vsigma], second, rho, sigma),
        compose(
            x.vrho,
            [x2.v2rho2, x2.v2rhosigma],
            [x3.v3rho3, x3.v3rho2sigma, x3.v3rhosigma2],
            rho,
            sigma,
        ),
        compose(
            x.vsigma,
            [x2.v2rhosigma, x2.v2sigma2],
            [x3.v3rho2sigma, x3.v3rhosigma2, x3.v3sigma3],
            rho,
            sigma,
        ),
    ]
}

/// `Σ_j x_j y_j`.
pub(crate) fn product3(x: [Jet; 3], y: [Jet; 3]) -> Jet {
    let [x, y, z] = [0, 1, 2].map(|j| product(x[j], y[j]));
    [0, 1, 2, 3].map(|i| x[i] + y[i] + z[i])
}

/// A value of each AO at each of a chunk's points, components as
/// [`crate::ao`] lays them out, and its derivatives: a [`Jet`] of arrays.
pub(crate) type Blocks = [Vec<f64>; 4];

/// What the first derivative is along.
#[derive(Clone, Copy)]
pub(crate) enum First<'a> {
    /// A nuclear displacement.
    Nuclei(&'a [f64]),
    /// A symmetric trial density, `nao × nao`, D's own change.
    Density(&'a [f64]),
}

/// What every chunk reads.
pub(crate) struct Walk<'a> {
    grid: &'a MolecularGrid,
    riding: Vec<Riding>,
    volumes: Vec<f64>,
    ao: Ao<'a>,
    atom_of: Vec<usize>,
    dm: &'a [f64],
    functional: Functional,
    /// Whether the σ terms are taken.
    gga: bool,
    a: First<'a>,
    b: &'a [f64],
    /// The AOs' derivative order whose jets a chunk holds.
    through: usize,
    /// The component of an AO block that holds `∂_k` of component c, `[c][k]`.
    raised: Vec<[usize; 3]>,
}

impl<'a> Walk<'a> {
    /// The walk at `dm` along `a` and `b`, `gga` whether `functional` has σ
    /// terms, the AOs' jets held through the density's derivative order and
    /// `past` it: 1 for the gradient's formula, 0 for the matrix's.
    ///
    /// # Panics
    ///
    /// As [`cubic_times`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        grid: &'a MolecularGrid,
        basis: &'a BasisSet,
        dm: &'a [f64],
        functional: Functional,
        gga: bool,
        past: usize,
        a: First<'a>,
        b: &'a [f64],
    ) -> Self {
        let n3 = 3 * grid.nuclei.len();
        assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
        assert_eq!(
            basis.natoms() as usize,
            grid.nuclei.len(),
            "basis is placed on the grid's atoms"
        );
        let ao = Ao::new(basis);
        assert_eq!(dm.len(), ao.nao() * ao.nao(), "dm is nao × nao");
        match a {
            First::Nuclei(a) => {
                assert_eq!(a.len(), n3, "a is one value per nuclear coordinate");
            }
            First::Density(x) => assert_eq!(x.len(), dm.len(), "x is nao × nao"),
        }
        let (riding, volumes) = grid.riding();
        Self {
            grid,
            riding,
            volumes,
            atom_of: ao.atoms(),
            ao,
            dm,
            functional,
            gga,
            a,
            b,
            through: past + usize::from(gga),
            raised: raised(),
        }
    }

    /// `take` of each chunk of the grid's points on the caller's rayon pool,
    /// at most `group` results at a time, each given to `add` in point order.
    pub(crate) fn each_chunk<T: Send>(
        &self,
        group: usize,
        take: impl Fn(&Chunk<'_>) -> Result<T> + Sync,
        mut add: impl FnMut(&T),
    ) -> Result<()> {
        let ranges: Vec<(usize, Range<usize>)> = (self.grid.ranges.iter().enumerate())
            .flat_map(|(atom, points)| {
                let end = points.end;
                (points.clone().step_by(CHUNK)).map(move |s| (atom, s..(s + CHUNK).min(end)))
            })
            .collect();
        for group in ranges.chunks(group) {
            let parts: Vec<T> = (group.par_iter())
                .map_init(Vec::new, |values, (parent, range)| {
                    take(&Chunk::new(self, *parent, range.clone(), values)?)
                })
                .collect::<Result<_>>()?;
            parts.iter().for_each(&mut add);
        }
        Ok(())
    }

    /// `x`'s motion of each AO against a point on `parent`, `x_P − x_a(μ)`.
    fn motions(&self, x: &[f64], parent: usize) -> Vec<[f64; 3]> {
        (self.atom_of.iter())
            .map(|&c| [0, 1, 2].map(|k| x[3 * parent + k] - x[3 * c + k]))
            .collect()
    }

    /// `x D` in jets, from `moves`, the AOs each of `x`'s derivatives is not
    /// zero at.
    fn times_density(&self, x: &Blocks, moves: &[Vec<bool>; 4], n: usize) -> Blocks {
        let nao = self.ao.nao();
        let mut out = [0, 1, 2, 3].map(|i| times_density(&x[i], &moves[i], self.dm, n, nao));
        if let First::Density(trial) = self.a {
            for (from, to) in [(0, 1), (2, 3)] {
                let more = times_density(&x[from], &moves[from], trial, n, nao);
                out[to].iter_mut().zip(more).for_each(|(o, x)| *o += x);
            }
        }
        out
    }
}

/// [`Walk::raised`] through the third derivatives.
fn raised() -> Vec<[usize; 3]> {
    let axes: Vec<Vec<usize>> = std::iter::once(vec![])
        .chain((0..3).map(|i| vec![i]))
        .chain(PAIRS.iter().map(|&(i, j)| vec![i, j]))
        .chain(TRIPLES.iter().map(|&(i, j, k)| vec![i, j, k]))
        .chain(QUADRUPLES.iter().map(|&(i, j, k, l)| vec![i, j, k, l]))
        .collect();
    axes[..components(3)]
        .iter()
        .map(|c| {
            [0, 1, 2].map(|k| {
                let mut up = c.clone();
                up.push(k);
                up.sort_unstable();
                axes.iter().position(|x| *x == up).expect("stored")
            })
        })
        .collect()
}

/// A chunk's partition weights: its points' lists, and `dW` and `dW[b]` over
/// them.
struct Weights<'w> {
    walk: &'w Walk<'w>,
    points: &'w [Riding],
    volumes: &'w [f64],
    lists: Neighbours,
    d1: Vec<f64>,
    d2b: Vec<f64>,
}

/// One chunk's jets at its points, all of them on one parent.
pub(crate) struct Chunk<'w> {
    walk: &'w Walk<'w>,
    parent: usize,
    pub(crate) n: usize,
    weights: Weights<'w>,
    /// The AOs through [`Walk::through`].
    pub(crate) ao: Blocks,
    phi_d: Blocks,
    /// e at each point.
    e: Vec<Jet>,
    /// `w vrho` at each point.
    pub(crate) wv: Vec<Jet>,
    /// `w u` at each point; empty for an LDA.
    pub(crate) wu: Vec<[Jet; 3]>,
}

impl<'w> Chunk<'w> {
    /// The points `range`, riding on `parent`; `values` the worker's buffer.
    fn new(
        walk: &'w Walk<'w>,
        parent: usize,
        range: Range<usize>,
        values: &mut Vec<f64>,
    ) -> Result<Self> {
        let (n, nao) = (range.len(), walk.ao.nao());
        let (ao, moves) = moved(walk, parent, &walk.grid.points[range.clone()], values);
        let phi_d = walk.times_density(&ao, &moves, n);
        // Σ_μ (component c of φ_μ) (φD)_μ.
        let contract = |c: usize| -> Vec<Jet> {
            let mut sum = vec![[0.0; 4]; n];
            for mu in 0..nao {
                let (x, y) = (columns(&ao, n, mu + nao * c), columns(&phi_d, n, mu));
                for (p, sum) in sum.iter_mut().enumerate() {
                    let term = product(at(x, p), at(y, p));
                    sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
                }
            }
            sum
        };
        let rho = contract(0);
        let grad = walk.gga.then(|| {
            let [x, y, z] = [1, 2, 3].map(contract);
            (0..n)
                .map(|p| [x[p], y[p], z[p]].map(|x| x.map(|x| 2.0 * x)))
                .collect::<Vec<[Jet; 3]>>()
        });

        let weights = Weights::new(walk, range.clone())?;
        let w = weights.along(&walk.grid.weights[range]);
        let (mut e, mut wv, mut wu) = (Vec::new(), Vec::new(), Vec::new());
        for (p, (&rho, w)) in rho.iter().zip(w).enumerate() {
            let grad = grad.as_ref().map(|grad| grad[p]);
            let sigma = grad.map_or([0.0; 4], |g| product3(g, g));
            let at = walk.functional.eval3(rho[0], sigma[0]);
            let [value, vrho, vsigma] = functional_jets(at, rho, sigma);
            e.push(value);
            wv.push(product(w, vrho));
            if let Some(grad) = grad {
                let c = product(w, vsigma).map(|x| 2.0 * x);
                wu.push(grad.map(|g| product(c, g)));
            }
        }
        Ok(Self {
            walk,
            parent,
            n,
            weights,
            ao,
            phi_d,
            e,
            wv,
            wu,
        })
    }

    /// `w yD`, a GGA's.
    fn slope_density(&self) -> Blocks {
        let (n, nao) = (self.n, self.walk.ao.nao());
        let mut y: Blocks = [0; 4].map(|_| vec![0.0; n * nao]);
        for nu in 0..nao {
            let d = [1, 2, 3].map(|k| columns(&self.ao, n, nu + nao * k));
            for (p, &u) in self.wu.iter().enumerate() {
                let term = product3(u, d.map(|d| at(d, p)));
                for (y, t) in y.iter_mut().zip(term) {
                    y[p + n * nu] = t;
                }
            }
        }
        let all = [0; 4].map(|_| vec![true; nao]);
        self.walk.times_density(&y, &all, n)
    }

    /// The `ε_a ε_b` part of the chunk's gradient into `out` (module doc),
    /// its AOs held one order past the density's.
    pub(crate) fn add_gradient(&self, out: &mut [f64]) -> Result<()> {
        let (n, nao) = (self.n, self.walk.ao.nao());
        let y_d = self.walk.gga.then(|| self.slope_density());
        for (mu, &c) in self.walk.atom_of.iter().enumerate() {
            let phi_d = columns(&self.phi_d, n, mu);
            let d = [1, 2, 3].map(|k| columns(&self.ao, n, mu + nao * k));
            let mut t = [0.0; 3];
            for (p, &wv) in self.wv.iter().enumerate() {
                let c = product(wv, at(phi_d, p));
                for (t, d) in t.iter_mut().zip(d) {
                    *t += product_ab(at(d, p), c);
                }
            }
            if let Some(y_d) = &y_d {
                let y_d = columns(y_d, n, mu);
                // ∂_k∂_jφ_μ, [k][j].
                let h = [1, 2, 3]
                    .map(|k| self.walk.raised[k].map(|kj| columns(&self.ao, n, mu + nao * kj)));
                for (p, &u) in self.wu.iter().enumerate() {
                    let (phi_d, y_d) = (at(phi_d, p), at(y_d, p));
                    for (t, (d, h)) in t.iter_mut().zip(d.iter().zip(h)) {
                        *t += product_ab(at(*d, p), y_d)
                            + product_ab(phi_d, product3(u, h.map(|h| at(h, p))));
                    }
                }
            }
            for (k, t) in t.into_iter().enumerate() {
                out[3 * self.parent + k] += 2.0 * t;
                out[3 * c + k] -= 2.0 * t;
            }
        }
        self.weights.add(&self.e, out)
    }
}

impl<'w> Weights<'w> {
    /// Of the points `range`.
    fn new(walk: &'w Walk<'w>, range: Range<usize>) -> Result<Self> {
        let grid = walk.grid;
        let (z, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);
        let points = &walk.riding[range.clone()];
        let lists = Neighbours::new(z, nuclei, scheme, points)?;
        Ok(Self {
            walk,
            points,
            volumes: &walk.volumes[range],
            d1: weight_d1_local(z, nuclei, scheme, points, &lists)?,
            d2b: weight_d2_times_local(z, nuclei, scheme, points, &lists, walk.b)?,
            lists,
        })
    }

    /// `v W` at each point, `weights` its value.
    fn along(&self, weights: &[f64]) -> Vec<Jet> {
        let b = self.walk.b;
        (weights.iter().zip(self.volumes).enumerate())
            .map(|(p, (&w, &v))| {
                let list = self.lists.list(p);
                let [d1, d2b] = [&self.d1, &self.d2b].map(|x| self.listed(x, p));
                let [w_a, w_ab] = match self.walk.a {
                    First::Nuclei(a) => [d1, d2b].map(|row| v * listed_dot(list, row, a)),
                    First::Density(_) => [0.0; 2],
                };
                [w, w_a, v * listed_dot(list, d1, b), w_ab]
            })
            .collect()
    }

    /// `Σ_p (v dW e)[a,b]` into `out`.
    fn add(&self, e: &[Jet], out: &mut [f64]) -> Result<()> {
        let (b, grid) = (self.walk.b, self.walk.grid);
        let (z, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);
        let (points, lists) = (self.points, &self.lists);
        let [d2a, d3] = match self.walk.a {
            First::Nuclei(a) => [
                weight_d2_times_local(z, nuclei, scheme, points, lists, a)?,
                weight_d3_times_local(z, nuclei, scheme, points, lists, a, b)?,
            ],
            First::Density(_) => [0; 2].map(|_| vec![0.0; self.d1.len()]),
        };
        for (p, (&v, &e)) in self.volumes.iter().zip(e).enumerate() {
            let rows = [&self.d1, &d2a, &self.d2b, &d3].map(|x| self.listed(x, p));
            for (l, &c) in lists.list(p).iter().enumerate() {
                for (k, o) in out[3 * c..3 * c + 3].iter_mut().enumerate() {
                    *o += v * product_ab(rows.map(|row| row[3 * l + k]), e);
                }
            }
        }
        Ok(())
    }

    /// `x`'s values at point `p`'s listed nuclei.
    fn listed<'x>(&self, x: &'x [f64], p: usize) -> &'x [f64] {
        let offsets = self.lists.offsets();
        &x[3 * offsets[p]..3 * offsets[p + 1]]
    }
}

/// The AOs' jets at `points`, all on `parent`, through [`Walk::through`], and
/// which AOs each of the four is not zero at.
fn moved(
    walk: &Walk<'_>,
    parent: usize,
    points: &[[f64; 3]],
    values: &mut Vec<f64>,
) -> (Blocks, [Vec<bool>; 4]) {
    let (n, nao) = (points.len(), walk.ao.nao());
    let block = n * nao;
    let above = walk.through + if let First::Nuclei(_) = walk.a { 2 } else { 1 };
    values.resize(block * components(above), 0.0);
    walk.ao.eval_chunk(points, above, values);
    let kept = components(walk.through);
    let mut ao: Blocks = [0; 4].map(|_| vec![0.0; block * kept]);
    ao[0].copy_from_slice(&values[..block * kept]);
    let a = match walk.a {
        First::Nuclei(a) => Some(walk.motions(a, parent)),
        First::Density(_) => None,
    };
    let b = walk.motions(walk.b, parent);
    // out += s (component c of AO μ).
    let add = |out: &mut [f64], s: f64, c: usize, mu: usize| {
        for (o, x) in out.iter_mut().zip(&values[n * (mu + nao * c)..][..n]) {
            *o += s * x;
        }
    };
    for c in 0..kept {
        for mu in 0..nao {
            let slot = n * (mu + nao * c)..n * (mu + nao * c + 1);
            for (k, &up) in walk.raised[c].iter().enumerate() {
                let b = b[mu];
                add(&mut ao[2][slot.clone()], b[k], up, mu);
                let Some(a) = a.as_ref().map(|a| a[mu][k]) else {
                    continue;
                };
                add(&mut ao[1][slot.clone()], a, up, mu);
                for (l, &up) in walk.raised[up].iter().enumerate() {
                    add(&mut ao[3][slot.clone()], a * b[l], up, mu);
                }
            }
        }
    }
    let moves = |x: &[[f64; 3]]| -> Vec<bool> { x.iter().map(|x| *x != [0.0; 3]).collect() };
    let (a, b) = (a.map_or(vec![false; nao], |a| moves(&a)), moves(&b));
    let both = a.iter().zip(&b).map(|(a, b)| *a && *b).collect();
    (ao, [vec![true; nao], a, b, both])
}

/// Column `column` of each of `x`'s four, `n` values.
pub(crate) fn columns(x: &Blocks, n: usize, column: usize) -> [&[f64]; 4] {
    [0, 1, 2, 3].map(|i| &x[i][n * column..][..n])
}

pub(crate) fn at(x: [&[f64]; 4], p: usize) -> Jet {
    x.map(|x| x[p])
}

#[cfg(test)]
mod tests {
    use fb_basis::molecule::Molecule;
    use fb_basis::molecule::atom::{Atom, Element};
    use fb_core::types::Double3;

    use super::*;
    use crate::becke::Scheme;

    /// The deterministic values the check runs at, in [−1, 1).
    fn values(seed: u64, count: usize) -> Vec<f64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    /// The σ terms at `lda,vwn`, whose partials by σ are all zero, add
    /// nothing: the contraction with them is the LDA's to 1e-13 of its
    /// largest component, on a seeded `D = C Cᵀ` of water's shape.
    #[test]
    fn the_sigma_terms_vanish_with_the_partials_by_sigma() {
        let charges = [8, 1, 1];
        let nuclei = [[0.1, -0.2, 0.0], [1.6, 0.9, 0.1], [-1.4, 1.1, 0.3]];
        let atoms = (charges.iter().zip(nuclei))
            .map(|(&z, [x, y, z_])| Atom {
                position: Double3 { x, y, z: z_ },
                element: Element::from_z(z).expect("an element"),
            })
            .collect();
        let basis = fb_io::basis::resolve_basis("cc-pVDZ")
            .expect("cc-pVDZ is compiled in")
            .primitive_normalized()
            .place(&Molecule::new(atoms, 0, 1))
            .expect("the basis places");
        let grid =
            MolecularGrid::new(&charges.map(u32::from), &nuclei, 0, Scheme::Ssf).expect("the grid");
        let nao = Ao::new(&basis).nao();
        let c = values(6557, nao * nao);
        let mut dm = vec![0.0; nao * nao];
        for mu in 0..nao {
            for nu in 0..nao {
                dm[mu + nao * nu] = (0..nao)
                    .map(|i| c[mu + nao * i] * c[nu + nao * i] / nao as f64)
                    .sum();
            }
        }
        let (a, b) = (values(1, 9), values(2, 9));
        let [lda, with_sigma] = [false, true].map(|gga| {
            let functional = Functional::SlaterVwn5;
            contraction(&Walk::new(
                &grid,
                &basis,
                &dm,
                functional,
                gga,
                1,
                First::Nuclei(&a),
                &b,
            ))
            .expect("C(a, b)")
        });
        let largest = lda.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (x, y) in lda.iter().zip(&with_sigma) {
            assert!((x - y).abs() <= 1e-13 * largest, "{x:e} and {y:e}");
        }
    }
}
