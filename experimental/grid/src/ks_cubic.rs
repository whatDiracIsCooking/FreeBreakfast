//! The third nuclear derivative of an LDA's exchange-correlation energy at a
//! fixed, closed-shell AO density matrix D, contracted with two nuclear
//! displacements `a` and `b`, every grid-response term included: the
//! derivative of [`ks_hessian::hessian_times`](crate::ks_hessian::hessian_times)
//! along `a`, D's elements held fixed.
//!
//! **The notation** is [`crate::ks_hessian`]'s: AO μ rides on its atom
//! `a(μ)`, point g on its parent P with the weight `w = v W_P`, an AO's value
//! at a point moves along `b` by `b_μ = b_P − b_a(μ)`, `x[b]` is x's
//! derivative along `b`, and `J_μ x` the 3N-vector with `+x` at the point's
//! parent and `−x` at `a(μ)`. The gradient at a point is
//!
//! ```text
//! dE = Σ_g v e dW + w Σ_μ J_μ 2 t_μ,      t_μ = vrho ∇φ_μ (φD)_μ.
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
//! ∇φ_μ:    the same of each component, one derivative up,
//! φD:      (φD)[·] = φ[·] D,
//! ρ:       Σ_μ φ_μ (φD)_μ, in jets,
//! e(ρ):    e[a] = vrho ρ[a],   e[a,b] = v2rho2 ρ[a] ρ[b] + vrho ρ[a,b],
//! vrho(ρ): the same through v2rho2 and v3rho3,
//! v W:     W[a] = dW · a,   W[b] = dW · b,   W[a,b] = dW[b] · a,
//! v dW:    dW[a], dW[b] and dW[a,b],
//! ```
//!
//! dW's three [`crate::becke_d2`]'s and [`crate::becke_d3`]'s over the
//! point's neighbour list, the only nuclei they are not exactly zero at. The
//! AOs' derivatives run through the third. No factor is formed for a
//! coordinate of the free index: `J_μ` places each AO's three numbers.
//!
//! **Chunk by chunk.** Each atom's points in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK), so that a chunk has one parent and
//! `a_μ` and `b_μ` are one vector an AO. A chunk's cost is its AOs, four
//! products with D (an AO that moves along neither left out of the moved
//! ones) and the weights' derivatives. Chunks run on the caller's rayon pool
//! a fixed group at a time and are added in point order, so the result does
//! not depend on the thread count. No threshold: every AO at every point, as
//! [`crate::ks`].
//!
//! **A GGA** is refused by name: its σ terms are not written yet.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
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
use crate::xc::Functional;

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
/// `Unsupported` for a GGA; [`Neighbours::new`]'s.
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, `dm` is not `nao ×
/// nao`, or `a` or `b` is not one value per nuclear coordinate.
pub fn cubic_times(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks_cubic: {functional:?} is a GGA; an LDA's cubic alone is written"
        )));
    }
    let n3 = 3 * grid.nuclei.len();
    assert_eq!(a.len(), n3, "a is one value per nuclear coordinate");
    assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
    let walk = Walk::new(grid, basis, dm, functional, a, b, 1);
    let mut sum = vec![0.0; n3];
    walk.each_chunk(
        GROUP,
        |chunk| {
            let mut out = vec![0.0; n3];
            chunk.add_gradient(&mut out);
            Ok(out)
        },
        |part| sum.iter_mut().zip(part).for_each(|(s, p)| *s += p),
    )?;
    Ok(sum)
}

/// A number with its derivatives along `a`, along `b` and along both (module
/// doc): `[x, x[a], x[b], x[a,b]]`.
type Jet = [f64; 4];

/// `(xy)[a,b]`.
fn product_ab(x: Jet, y: Jet) -> f64 {
    x[3] * y[0] + x[1] * y[2] + x[2] * y[1] + x[0] * y[3]
}

fn product(x: Jet, y: Jet) -> Jet {
    [
        x[0] * y[0],
        x[1] * y[0] + x[0] * y[1],
        x[2] * y[0] + x[0] * y[2],
        product_ab(x, y),
    ]
}

/// `f(ρ)`'s jet from f, f' and f'' at ρ.
fn compose([f, f1, f2]: [f64; 3], rho: Jet) -> Jet {
    [
        f,
        f1 * rho[1],
        f1 * rho[2],
        f2 * rho[1] * rho[2] + f1 * rho[3],
    ]
}

/// A value of each AO at each of a chunk's points, components as
/// [`crate::ao`] lays them out, and its derivatives: a [`Jet`] of arrays.
type Blocks = [Vec<f64>; 4];

/// What every chunk reads.
pub(crate) struct Walk<'a> {
    grid: &'a MolecularGrid,
    riding: Vec<Riding>,
    volumes: Vec<f64>,
    ao: Ao<'a>,
    atom_of: Vec<usize>,
    dm: &'a [f64],
    functional: Functional,
    a: &'a [f64],
    b: &'a [f64],
    /// The AOs' derivative order whose jets a chunk holds.
    through: usize,
    /// The component of an AO block that holds `∂_k` of component c, `[c][k]`.
    raised: Vec<[usize; 3]>,
}

impl<'a> Walk<'a> {
    /// The walk at `dm` along `a` and `b`, the AOs' jets held through
    /// derivative order `through`.
    ///
    /// # Panics
    ///
    /// If `basis` is not placed on as many atoms as `grid`, or `dm` is not
    /// `nao × nao`.
    pub(crate) fn new(
        grid: &'a MolecularGrid,
        basis: &'a BasisSet,
        dm: &'a [f64],
        functional: Functional,
        a: &'a [f64],
        b: &'a [f64],
        through: usize,
    ) -> Self {
        assert_eq!(
            basis.natoms() as usize,
            grid.nuclei.len(),
            "basis is placed on the grid's atoms"
        );
        let ao = Ao::new(basis);
        assert_eq!(dm.len(), ao.nao() * ao.nao(), "dm is nao × nao");
        let (riding, volumes) = grid.riding();
        Self {
            grid,
            riding,
            volumes,
            atom_of: ao.atoms(),
            ao,
            dm,
            functional,
            a,
            b,
            through,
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
        [0, 1, 2, 3].map(|i| times_density(&x[i], &moves[i], self.dm, n, self.ao.nao()))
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

/// A chunk's partition weights: their lists, and `dW`, `dW[a]`, `dW[b]` and
/// `dW[a,b]` over them.
struct Weights {
    lists: Neighbours,
    rows: [Vec<f64>; 4],
}

/// One chunk's jets at its points, all of them on one parent.
pub(crate) struct Chunk<'w> {
    walk: &'w Walk<'w>,
    parent: usize,
    n: usize,
    volumes: &'w [f64],
    weights: Weights,
    /// The AOs through [`Walk::through`].
    ao: Blocks,
    phi_d: Blocks,
    /// e at each point.
    e: Vec<Jet>,
    /// `w vrho` at each point.
    wv: Vec<Jet>,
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
        let mut rho = vec![[0.0; 4]; n];
        for mu in 0..nao {
            let (phi, phi_d) = (columns(&ao, n, mu), columns(&phi_d, n, mu));
            for (p, rho) in rho.iter_mut().enumerate() {
                let term = product(at(phi, p), at(phi_d, p));
                rho.iter_mut().zip(term).for_each(|(s, t)| *s += t);
            }
        }

        let volumes = &walk.volumes[range.clone()];
        let points = &walk.riding[range.clone()];
        let weights = Weights::new(walk, points)?;
        let w = weights.scalars(walk, &walk.grid.weights[range], volumes);
        let (e, wv) = (rho.iter().zip(w))
            .map(|(&rho, w)| {
                let (x, x2, x3) = walk.functional.eval3(rho[0], 0.0);
                let vrho = compose([x.vrho, x2.v2rho2, x3.v3rho3], rho);
                (compose([x.e, x.vrho, x2.v2rho2], rho), product(w, vrho))
            })
            .unzip();
        Ok(Self {
            walk,
            parent,
            n,
            volumes,
            weights,
            ao,
            phi_d,
            e,
            wv,
        })
    }

    /// The `ε_a ε_b` part of the chunk's gradient into `out` (module doc);
    /// the AOs' jets through the first derivatives.
    pub(crate) fn add_gradient(&self, out: &mut [f64]) {
        let (n, nao) = (self.n, self.walk.ao.nao());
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
            for (k, t) in t.into_iter().enumerate() {
                out[3 * self.parent + k] += 2.0 * t;
                out[3 * c + k] -= 2.0 * t;
            }
        }
        self.weights.add(self.volumes, &self.e, out);
    }
}

impl Weights {
    fn new(walk: &Walk<'_>, points: &[Riding]) -> Result<Self> {
        let grid = walk.grid;
        let (z, nuclei, scheme) = (&grid.charges, &grid.nuclei, grid.scheme);
        let lists = Neighbours::new(z, nuclei, scheme, points)?;
        let rows = [
            weight_d1_local(z, nuclei, scheme, points, &lists)?,
            weight_d2_times_local(z, nuclei, scheme, points, &lists, walk.a)?,
            weight_d2_times_local(z, nuclei, scheme, points, &lists, walk.b)?,
            weight_d3_times_local(z, nuclei, scheme, points, &lists, walk.a, walk.b)?,
        ];
        Ok(Self { lists, rows })
    }

    /// Each row's values at point `p`'s listed nuclei.
    fn at(&self, p: usize) -> [&[f64]; 4] {
        let offsets = self.lists.offsets();
        [0, 1, 2, 3].map(|i| &self.rows[i][3 * offsets[p]..3 * offsets[p + 1]])
    }

    /// `v W` at each point, `weights` its value.
    fn scalars(&self, walk: &Walk<'_>, weights: &[f64], volumes: &[f64]) -> Vec<Jet> {
        (weights.iter().zip(volumes).enumerate())
            .map(|(p, (&w, &v))| {
                let (list, [d1, _, d2b, _]) = (self.lists.list(p), self.at(p));
                [
                    w,
                    v * listed_dot(list, d1, walk.a),
                    v * listed_dot(list, d1, walk.b),
                    v * listed_dot(list, d2b, walk.a),
                ]
            })
            .collect()
    }

    /// `Σ_p (v dW e)[a,b]` into `out`.
    fn add(&self, volumes: &[f64], e: &[Jet], out: &mut [f64]) {
        for (p, (&v, &e)) in volumes.iter().zip(e).enumerate() {
            let rows = self.at(p);
            for (l, &c) in self.lists.list(p).iter().enumerate() {
                for (k, o) in out[3 * c..3 * c + 3].iter_mut().enumerate() {
                    *o += v * product_ab(rows.map(|row| row[3 * l + k]), e);
                }
            }
        }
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
    let above = walk.through + 2;
    values.resize(block * components(above), 0.0);
    walk.ao.eval_chunk(points, above, values);
    let kept = components(walk.through);
    let mut ao: Blocks = [0; 4].map(|_| vec![0.0; block * kept]);
    ao[0].copy_from_slice(&values[..block * kept]);
    let (a, b) = (walk.motions(walk.a, parent), walk.motions(walk.b, parent));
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
                let (a, b) = (a[mu][k], b[mu]);
                add(&mut ao[1][slot.clone()], a, up, mu);
                add(&mut ao[2][slot.clone()], b[k], up, mu);
                for (l, &up) in walk.raised[up].iter().enumerate() {
                    add(&mut ao[3][slot.clone()], a * b[l], up, mu);
                }
            }
        }
    }
    let moves = |x: &[[f64; 3]]| -> Vec<bool> { x.iter().map(|x| *x != [0.0; 3]).collect() };
    let (a, b) = (moves(&a), moves(&b));
    let both = a.iter().zip(&b).map(|(a, b)| *a && *b).collect();
    (ao, [vec![true; nao], a, b, both])
}

/// Column `column` of each of `x`'s four, `n` values.
fn columns(x: &Blocks, n: usize, column: usize) -> [&[f64]; 4] {
    [0, 1, 2, 3].map(|i| &x[i][n * column..][..n])
}

fn at(x: [&[f64]; 4], p: usize) -> Jet {
    x.map(|x| x[p])
}
