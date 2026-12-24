//! Each riding point's neighbour list under the Stratmann-Scuseria-Frisch
//! partition ([`crate::ssf`]): the nuclei its weight depends on near the
//! geometry, and the compressed-row storage every local derivative of the
//! weights uses.
//!
//! **Which pairs a weight depends on.** At a point riding on its parent P
//! ([`Riding`](crate::becke_d1::Riding)), with the cell products `P_A = Π_{B≠A} s(ν_AB)`
//! ([`crate::becke`]), the weight is `w_P = P_P / Σ_A P_A`. Under SSF a
//! pair at `|ν_AB| >= a` ([`crate::ssf::A`]) has the factor exactly 0 or
//! exactly 1 and no derivative ([`crate::ssf`]'s "Outside"), and the
//! condition holds in a neighbourhood of the geometry wherever the
//! inequality is strict (and to third order at `|ν_AB| = a` itself, where
//! `s` is C³). So:
//!
//! - a nucleus A is *live* when `P_A ≠ 0`, that is when no B has
//!   `ν_AB >= a` (`s(ν_AB) = 0`); a dead nucleus's product is 0 and stays
//!   0, and contributes nothing to `w_P` or its derivatives;
//! - a live A's product depends only on the B with `|ν_AB| < a`: every
//!   other factor is exactly 1 (`ν_AB <= −a`, since `ν_AB >= a` would kill
//!   A);
//!
//! and `w_P` with all its derivatives depends, near the geometry, on the
//! pairs (A, B) with A live and `|ν_AB| < a` alone.
//!
//! **The list.** A point's list is the parent P (the point rides on it, so
//! it enters every derivative), every live nucleus, and every B with
//! `|ν_AB| < a` for some live A, in ascending nucleus order, with the
//! parent's position in it recorded. A point whose weight is exactly 1
//! (P the only live nucleus, every pair of P flat) has the list `[P]` and
//! zero derivatives. Every nucleus off the list is dead and meets every
//! live nucleus in a flat pair. Under the original Becke scheme no factor
//! is flat, and every list is `0..N`.
//!
//! **A dead nucleus's witness.** A listed nucleus may be dead (the parent,
//! or a live nucleus's partner), its product 0 by a factor with a nucleus
//! C, `ν_BC >= a`, that the rule above may leave off; a product taken over
//! the list alone would then not vanish. So each listed dead nucleus keeps
//! a listed *witness*: if none of its killers is listed, the least one is
//! added, and so on until every listed dead nucleus has one. A witness is
//! dead or meets the live nuclei in flat pairs only, so the weight does not
//! depend on it near the geometry (its derivative block is zero), and with
//! it a `Becke` over the listed nuclei alone gives every live product as
//! the same floats, every dead one as 0, and the point's weight to the bit.
//!
//! **The length.** A live nucleus far from the point, its product tiny but
//! not 0, meets in a switch every B with `|μ_AB| ≲ a` (`μ_AB` the
//! difference of two comparable distances over `R_AB`), which reaches some
//! 10 bohr: a list is bounded by the geometry's density only for molecules
//! wider than that, and is most of a smaller one (`tests/neighbours.rs`).
//!
//! **The search.** Every decision above is a pair's `ν_AB` against `±a`,
//! evaluated for `A > B` as [`Becke::cell_products`](crate::becke::Becke::cell_products)
//! evaluates it, `s(ν_BA) = 1 − s(ν_AB)`: A is dead at `ν_AB >= a`, where
//! `s = 0`, and B at `ν_AB <= −a`, where `1 − s = 0`. Which pairs can decide
//! anything follows from the distances. With `α` the largest `|a_AB|` of
//! the molecule (at most ½), `ν` rises with `μ` and
//!
//! ```text
//! |ν_AB| < a  ⇒  |μ_AB| < m,   α m² + m = a + α   (m = a at α = 0, 0.811 at ½),
//! ```
//!
//! and as `R_AB <= d_A + d_B`, a pair with `d_A >= κ d_B`,
//! `κ = (1 + m) / (1 − m)` (at most 9.6), has `μ_AB >= m`, `ν_AB >= a`: B
//! kills A. So, with `d_0` the distance of the nearest nucleus:
//!
//! - every live nucleus is within `κ d_0` of the point;
//! - a killer is nearer the point than its victim (`ν <= α < a` at
//!   `μ <= 0`), so a nucleus's killers are within its own distance, and the
//!   nearest nucleus is live;
//! - a live A's partners in a switch are within `κ d_A`, so the whole list,
//!   witnesses included, is within `κ` times the farthest live nucleus's
//!   distance.
//!
//! The nuclei of those balls come from a uniform cell list over the nuclei,
//! of edge κ bohr: the reach of a live nucleus 1 bohr from the point. The
//! radii are taken 1e-9 long, far past any rounding of `ν`, so the
//! lists are the ones testing every pair gives (`tests/neighbours.rs`). A
//! point costs its nearest ball's nuclei times its live ones, not N².
//!
//! **Under the density screen.** At a threshold τ > 0
//! ([`Neighbours::screened`](crate::neighbours::Neighbours::screened),
//! [`crate::becke`]'s module doc) only the *kept* nuclei, live with
//! `P_A >= τ Σ_B P_B`, enter `w_P`, and away from a nucleus crossing τ the
//! weight depends on the pairs (A, B) with A kept and `|ν_AB| < a` alone.
//! The list is the parent, the kept nuclei and those partners. Every listed
//! nucleus that is not kept is marked
//! ([`Neighbours::dropped`](crate::neighbours::Neighbours::dropped)): a
//! product over the list is not its product (it needs no witness), and a
//! consumer takes it as 0. At τ = 0 no nucleus is marked and the lists are
//! the exact ones.
//!
//! **The layout.** Compressed rows: [`Neighbours::offsets`](crate::neighbours::Neighbours::offsets) is `points + 1`
//! offsets into one flat array of nucleus indices, point i's list
//! ([`Neighbours::list`](crate::neighbours::Neighbours::list)) at `offsets[i]..offsets[i + 1]`. A derivative
//! over the lists is a flat `Vec<f64>` of 3 values per listed nucleus, in
//! list order, point i's block at `3 offsets[i]..3 offsets[i + 1]`, never a
//! `points × 3N` array.
//!
//! The lists are built in parallel over points on the caller's rayon pool,
//! each point alone, so they do not depend on the thread count.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::becke::{Becke, Scheme, cell_sum, check_screen, mu, norm, nu, sub};
use crate::becke_d1::Riding;
use crate::ssf::{self, A};

/// Every riding point's neighbour list (module doc), in compressed rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Neighbours {
    /// `points + 1` offsets into `nuclei`.
    offsets: Vec<usize>,
    /// The lists, point after point, each ascending.
    nuclei: Vec<usize>,
    /// The parent's position in each point's list.
    parent: Vec<usize>,
    /// Whether each of `nuclei` is dropped by the screen.
    dropped: Vec<bool>,
}

impl Neighbours {
    /// The neighbour lists of `points` riding on nuclei `charges` at
    /// `nuclei` (bohr) under `scheme`: under [`Scheme::Ssf`] the module
    /// doc's, under [`Scheme::OriginalBecke`] every nucleus. Parallel over
    /// points on the caller's rayon pool. A charge past the radii table is
    /// [`Becke::new`]'s error.
    ///
    /// # Panics
    ///
    /// As [`Becke::new`]; and if a point's parent is not one of the nuclei.
    pub fn new(
        charges: &[u32],
        nuclei: &[[f64; 3]],
        scheme: Scheme,
        points: &[Riding],
    ) -> Result<Self> {
        Self::screened(charges, nuclei, scheme, points, 0.0)
    }

    /// [`new`](Self::new) under the density screen at `tau` (module doc),
    /// the partition of [`MolecularGrid::screened`](crate::molecule::MolecularGrid::screened)
    /// at the same `tau`; at 0 [`new`](Self::new)'s own lists. Under
    /// [`Scheme::OriginalBecke`] every nucleus is still listed, the dropped
    /// ones marked.
    ///
    /// Of the weights' local derivatives, [`crate::becke_d1`]'s reads the
    /// marks; the second and third do not, and refuse a list with one
    /// ([`any_dropped`](Self::any_dropped)).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and [`check_screen`]'s.
    pub fn screened(
        charges: &[u32],
        nuclei: &[[f64; 3]],
        scheme: Scheme,
        points: &[Riding],
        tau: f64,
    ) -> Result<Self> {
        let becke = Becke::new(charges, nuclei, scheme)?;
        let natm = nuclei.len();
        check_screen(tau, natm);
        assert!(
            points.iter().all(|q| q.parent < natm),
            "every parent is one of the {natm} nuclei"
        );
        let lists: Vec<Vec<(usize, bool)>> = match scheme {
            Scheme::OriginalBecke => points
                .par_iter()
                .map(|point| every_nucleus(&becke, nuclei, *point, tau))
                .collect(),
            Scheme::Ssf => {
                let cells = Cells::new(&becke, nuclei);
                points
                    .par_iter()
                    .map_init(
                        || Scratch::new(natm),
                        |scratch, point| point_list(&becke, &cells, *point, tau, scratch),
                    )
                    .collect()
            }
        };
        let mut offsets = Vec::with_capacity(points.len() + 1);
        offsets.push(0);
        let mut flat = Vec::with_capacity(lists.iter().map(Vec::len).sum());
        let mut dropped = Vec::with_capacity(flat.capacity());
        let mut parent = Vec::with_capacity(points.len());
        for (list, point) in lists.iter().zip(points) {
            parent.push(list.partition_point(|&(c, _)| c < point.parent));
            flat.extend(list.iter().map(|&(c, _)| c));
            dropped.extend(list.iter().map(|&(_, d)| d));
            offsets.push(flat.len());
        }
        Ok(Self {
            offsets,
            nuclei: flat,
            parent,
            dropped,
        })
    }

    /// The number of points.
    pub fn points(&self) -> usize {
        self.parent.len()
    }

    /// Point `i`'s list: its nuclei, ascending.
    pub fn list(&self, i: usize) -> &[usize] {
        &self.nuclei[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Which nuclei of point `i`'s list the density screen drops, in list
    /// order: their products count as 0 (module doc). None at τ = 0.
    pub fn dropped(&self, i: usize) -> &[bool] {
        &self.dropped[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Whether the density screen drops any listed nucleus of any point.
    pub fn any_dropped(&self) -> bool {
        self.dropped.contains(&true)
    }

    /// The `points + 1` offsets: point i's list is at
    /// `offsets[i]..offsets[i + 1]` of the flat lists, its derivative block
    /// at three times that; the last is the total listed.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// The parent's position in point `i`'s list.
    pub fn parent(&self, i: usize) -> usize {
        self.parent[i]
    }

    /// `n_max`, the largest list's length (0 for no points).
    pub fn n_max(&self) -> usize {
        self.offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0)
    }
}

/// The nuclei in a uniform cell list (module doc, "The search").
struct Cells<'a> {
    nuclei: &'a [[f64; 3]],
    /// κ, 1e-9 long.
    reach: f64,
    /// The cells' edge, κ bohr.
    edge: f64,
    /// The first cell's low corner.
    origin: [f64; 3],
    /// The cells along each axis.
    shape: [usize; 3],
    /// Cell c's nuclei are `members[starts[c]..starts[c + 1]]`.
    starts: Vec<usize>,
    members: Vec<usize>,
}

impl<'a> Cells<'a> {
    fn new(becke: &Becke, nuclei: &'a [[f64; 3]]) -> Self {
        let natm = nuclei.len();
        let alpha = (0..natm)
            .flat_map(|a| (0..a).map(move |b| (a, b)))
            .fold(0.0f64, |m, (a, b)| m.max(becke.adjust(a, b).abs()));
        // The positive root of α m² + m = a + α, written to hold at α = 0.
        let c = A + alpha;
        let m = 2.0 * c / (1.0 + (1.0 + 4.0 * alpha * c).sqrt());
        let edge = (1.0 + m) / (1.0 - m);
        let bound = |k: usize, pick: fn(f64, f64) -> f64, from: f64| {
            nuclei.iter().fold(from, |x, r| pick(x, r[k]))
        };
        let (mut origin, mut shape) = ([0.0; 3], [1; 3]);
        if natm > 0 {
            for k in 0..3 {
                origin[k] = bound(k, f64::min, f64::INFINITY);
                let high = bound(k, f64::max, f64::NEG_INFINITY);
                // Molecules far apart share cells rather than have more
                // cells than nuclei along an axis.
                shape[k] = (((high - origin[k]) / edge) as usize + 1).min(natm);
            }
        }
        let mut cells = Self {
            nuclei,
            reach: edge * (1.0 + 1e-9),
            edge,
            origin,
            shape,
            starts: vec![0; shape.iter().product::<usize>() + 1],
            members: vec![0; natm],
        };
        let of: Vec<usize> = nuclei
            .iter()
            .map(|&r| cells.index([0, 1, 2].map(|k| cells.along(k, r[k]))))
            .collect();
        for &c in &of {
            cells.starts[c + 1] += 1;
        }
        for c in 1..cells.starts.len() {
            cells.starts[c] += cells.starts[c - 1];
        }
        let mut next = cells.starts.clone();
        for (a, &c) in of.iter().enumerate() {
            cells.members[next[c]] = a;
            next[c] += 1;
        }
        cells
    }

    /// The cell along axis `k` of coordinate `x`, the end cells holding
    /// everything past them.
    fn along(&self, k: usize, x: f64) -> usize {
        // A negative quotient casts to 0.
        (((x - self.origin[k]) / self.edge) as usize).min(self.shape[k] - 1)
    }

    fn index(&self, [x, y, z]: [usize; 3]) -> usize {
        (x * self.shape[1] + y) * self.shape[2] + z
    }

    /// The nuclei within `radius` of `r` into `near`, in no order, and
    /// their distances, [`Becke::distances`]' floats, into `distances`.
    fn ball(&self, r: [f64; 3], radius: f64, near: &mut Vec<usize>, distances: &mut [f64]) {
        near.clear();
        let low = [0, 1, 2].map(|k| self.along(k, r[k] - radius));
        let high = [0, 1, 2].map(|k| self.along(k, r[k] + radius));
        for x in low[0]..=high[0] {
            for y in low[1]..=high[1] {
                let first = self.starts[self.index([x, y, low[2]])];
                let last = self.starts[self.index([x, y, high[2]]) + 1];
                for &a in &self.members[first..last] {
                    let d = norm(sub(r, self.nuclei[a]));
                    if d <= radius {
                        distances[a] = d;
                        near.push(a);
                    }
                }
            }
        }
    }
}

/// One point's buffers: the nuclei of the ball searched, and for those the
/// distances `d_X`, each one's liveness and whether it is listed.
struct Scratch {
    near: Vec<usize>,
    distances: Vec<f64>,
    live: Vec<bool>,
    listed: Vec<bool>,
}

impl Scratch {
    fn new(natm: usize) -> Self {
        Self {
            near: Vec::with_capacity(natm),
            distances: vec![0.0; natm],
            live: vec![false; natm],
            listed: vec![false; natm],
        }
    }
}

/// One riding point's list under the original scheme, every nucleus, and
/// whether the screen at `tau` drops it.
fn every_nucleus(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    tau: f64,
) -> Vec<(usize, bool)> {
    let natm = nuclei.len();
    let mut floor = 0.0;
    let mut products = vec![0.0; natm];
    if tau > 0.0 {
        let mut distances = vec![0.0; natm];
        let r = [0, 1, 2].map(|k| nuclei[point.parent][k] + point.offset[k]);
        becke.distances(r, &mut distances);
        becke.cell_products(&distances, &mut products);
        floor = tau * cell_sum(&products);
    }
    products
        .iter()
        .enumerate()
        .map(|(c, &p)| (c, p < floor))
        .collect()
}

/// One riding point's list under SSF, the module doc's test in order over
/// the balls of its "The search": the live nuclei, then the parent and the
/// live ones' partners in a switch, then the dead ones' witnesses; under a
/// screen the kept nuclei in place of the live ones and no witness. With
/// each listed nucleus, whether the screen drops it.
fn point_list(
    becke: &Becke,
    cells: &Cells<'_>,
    point: Riding,
    tau: f64,
    t: &mut Scratch,
) -> Vec<(usize, bool)> {
    let p = point.parent;
    let r = [0, 1, 2].map(|k| cells.nuclei[p][k] + point.offset[k]);
    let mut live = live(becke, cells, r, norm(sub(r, cells.nuclei[p])), t);
    let far = live.iter().fold(0.0f64, |d, &a| d.max(t.distances[a]));
    // The parent's distance too: a dead parent is listed from outside.
    let far = (cells.reach * far).max(t.distances[p]);
    cells.ball(r, far, &mut t.near, &mut t.distances);
    t.near.sort_unstable();
    if tau > 0.0 {
        keep(becke, &t.near, &t.distances, tau, &mut live);
    }
    for &a in &t.near {
        (t.live[a], t.listed[a]) = (false, false);
    }
    for &a in &live {
        (t.live[a], t.listed[a]) = (true, true);
    }
    t.listed[p] = true;
    for &a in &live {
        for &b in &t.near {
            if a != b && !t.listed[b] && nu_ab(becke, &t.distances, a, b).abs() < A {
                t.listed[b] = true;
            }
        }
    }
    if tau > 0.0 {
        let listed = t.near.iter().filter(|&&c| t.listed[c]);
        return listed.map(|&c| (c, !t.live[c])).collect();
    }
    // Each listed dead nucleus keeps a listed witness of its death, the
    // least C with `ν_BC >= a`, until every one has one.
    loop {
        let mut added = false;
        for &b in &t.near {
            if !t.listed[b] || t.live[b] {
                continue;
            }
            let kills = |&c: &usize| c != b && nu_ab(becke, &t.distances, b, c) >= A;
            if !t.near.iter().any(|c| t.listed[*c] && kills(c)) {
                let c = *t
                    .near
                    .iter()
                    .find(|c| kills(c))
                    .expect("a dead nucleus has a killer");
                t.listed[c] = true;
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    let listed = t.near.iter().filter(|&&c| t.listed[c]);
    listed.map(|&c| (c, false)).collect()
}

/// Cuts `live` to the nuclei the screen at `tau` keeps, ascending. `near`,
/// ascending, holds every partner of a live nucleus, so each product is
/// [`Becke::cell_products`]' float (every factor left out is exactly 1), and
/// so is the sum (every product left out is 0): the nuclei kept are the
/// grid's.
fn keep(becke: &Becke, near: &[usize], d: &[f64], tau: f64, live: &mut Vec<usize>) {
    live.sort_unstable();
    let product = |&a: &usize| -> f64 {
        near.iter()
            .filter(|&&b| b != a)
            .map(|&b| {
                if a > b {
                    ssf::cell(nu_ab(becke, d, a, b))
                } else {
                    1.0 - ssf::cell(nu_ab(becke, d, b, a))
                }
            })
            .product()
    };
    let products: Vec<f64> = live.iter().map(product).collect();
    let floor = tau * cell_sum(&products);
    let mut kept = products.iter().map(|&p| p >= floor);
    live.retain(|_| kept.next() == Some(true));
}

/// The live nuclei at `r`, some nucleus of which is at the distance
/// `within`: those of the ball `κ d_0` no nearer one kills.
fn live(becke: &Becke, cells: &Cells<'_>, r: [f64; 3], within: f64, t: &mut Scratch) -> Vec<usize> {
    cells.ball(r, within, &mut t.near, &mut t.distances);
    let d = &t.distances;
    let nearest = *t
        .near
        .iter()
        .min_by(|&&a, &&b| d[a].total_cmp(&d[b]))
        .expect("the ball holds the nucleus at `within`");
    cells.ball(r, cells.reach * d[nearest], &mut t.near, &mut t.distances);
    let d = &t.distances;
    let killed = |a: usize, b: usize| d[b] < d[a] && nu_ab(becke, d, a, b) >= A;
    t.near
        .iter()
        .copied()
        .filter(|&a| !killed(a, nearest) && !t.near.iter().any(|&b| killed(a, b)))
        .collect()
}

/// `ν_AB` at the distances `d`, evaluated for the larger index first and
/// `ν_BA = −ν_AB`, exact in floating point too.
fn nu_ab(becke: &Becke, d: &[f64], a: usize, b: usize) -> f64 {
    let ordered = |a, b| nu(mu(d[a], d[b], becke.distance(a, b)), becke.adjust(a, b));
    if a > b { ordered(a, b) } else { -ordered(b, a) }
}
