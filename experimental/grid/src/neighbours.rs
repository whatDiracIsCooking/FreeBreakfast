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
//! The test is the one [`Becke::cell_products`](crate::becke::Becke::cell_products) makes: each pair's `ν_AB`
//! evaluated once, for `A > B`, and `s(ν_BA) = 1 − s(ν_AB)`; A is dead at
//! `ν_AB >= a`, where `s = 0`, and B at `ν_AB <= −a`, where `1 − s = 0`.
//! Every pair of a point is tested, so the search is `O(N²)` flops per
//! point over `O(N)` distances; a cell list is not this module's.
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

use crate::becke::{Becke, Scheme, mu, nu};
use crate::becke_d1::Riding;
use crate::ssf::A;

/// Every riding point's neighbour list (module doc), in compressed rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Neighbours {
    /// `points + 1` offsets into `nuclei`.
    offsets: Vec<usize>,
    /// The lists, point after point, each ascending.
    nuclei: Vec<usize>,
    /// The parent's position in each point's list.
    parent: Vec<usize>,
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
        let becke = Becke::new(charges, nuclei, scheme)?;
        let natm = nuclei.len();
        assert!(
            points.iter().all(|q| q.parent < natm),
            "every parent is one of the {natm} nuclei"
        );
        let lists: Vec<Vec<usize>> = match scheme {
            Scheme::OriginalBecke => points.iter().map(|_| (0..natm).collect()).collect(),
            Scheme::Ssf => points
                .par_iter()
                .map_init(
                    || Scratch::new(natm),
                    |scratch, point| point_list(&becke, nuclei, *point, scratch),
                )
                .collect(),
        };
        let mut offsets = Vec::with_capacity(points.len() + 1);
        offsets.push(0);
        let mut flat = Vec::with_capacity(lists.iter().map(Vec::len).sum());
        let mut parent = Vec::with_capacity(points.len());
        for (list, point) in lists.iter().zip(points) {
            parent.push(list.partition_point(|&c| c < point.parent));
            flat.extend_from_slice(list);
            offsets.push(flat.len());
        }
        Ok(Self {
            offsets,
            nuclei: flat,
            parent,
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

/// One point's buffers: the distances `d_X`, and each nucleus's liveness
/// and whether it is listed.
struct Scratch {
    distances: Vec<f64>,
    live: Vec<bool>,
    listed: Vec<bool>,
}

impl Scratch {
    fn new(natm: usize) -> Self {
        Self {
            distances: vec![0.0; natm],
            live: vec![true; natm],
            listed: vec![false; natm],
        }
    }
}

/// One riding point's list under SSF, the module doc's test in order:
/// liveness from every pair, then the parent, the live nuclei and their
/// partners in a switch, then the dead ones' witnesses.
fn point_list(becke: &Becke, nuclei: &[[f64; 3]], point: Riding, t: &mut Scratch) -> Vec<usize> {
    let natm = nuclei.len();
    let p = point.parent;
    let r = [0, 1, 2].map(|k| nuclei[p][k] + point.offset[k]);
    becke.distances(r, &mut t.distances);
    let nu_ab = |a: usize, b: usize| {
        nu(
            mu(t.distances[a], t.distances[b], becke.distance(a, b)),
            becke.adjust(a, b),
        )
    };
    t.live.fill(true);
    for a in 0..natm {
        for b in 0..a {
            let v = nu_ab(a, b);
            if v >= A {
                t.live[a] = false;
            } else if v <= -A {
                t.live[b] = false;
            }
        }
    }
    t.listed.copy_from_slice(&t.live);
    t.listed[p] = true;
    for a in 0..natm {
        for b in 0..a {
            if (t.live[a] || t.live[b]) && nu_ab(a, b).abs() < A {
                t.listed[a] = true;
                t.listed[b] = true;
            }
        }
    }
    // Each listed dead nucleus keeps a listed witness of its death, the
    // least C with `ν_BC >= a`, until every one has one.
    loop {
        let mut added = false;
        for b in 0..natm {
            if !t.listed[b] || t.live[b] {
                continue;
            }
            let kills = |c: usize| c != b && nu_ab(b, c) >= A;
            if !(0..natm).any(|c| t.listed[c] && kills(c)) {
                let c = (0..natm)
                    .find(|&c| kills(c))
                    .expect("a dead nucleus has a killer");
                t.listed[c] = true;
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    (0..natm).filter(|&c| t.listed[c]).collect()
}
