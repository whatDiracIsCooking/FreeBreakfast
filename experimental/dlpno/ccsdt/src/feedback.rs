//! What the triples add to the singles and doubles residuals (#6253): the
//! oracle's `feedback`, a triple at a time (`notes/equations.md`, "The
//! triples in the singles and doubles residuals").
//!
//! [`parts`] forms one triple's contributions in its own TNOs, where its T3
//! and all three virtuals of each integral are, and carries what is left open
//! into the singles spaces and the strong pairs' PNOs. [`Parts::add_to`] adds
//! them to the residuals. `notes/feedback.md` is the account.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};

use crate::blocks::TripleBlocks;
use crate::dense::{fully_spin_summed, spin_summed};
use crate::overlaps::{Overlaps, Target, carried};

/// One triple's contributions to the residuals.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Parts {
    /// To `R_i^a` of each of its orbitals, `(i, over i's singles space)`.
    pub singles: Vec<(usize, Vec<f64>)>,
    /// To `R_ij^ab` of each strong pair with an end among its orbitals and
    /// the other in its list, `(the pair, a + n b in its space)`.
    pub doubles: Vec<(usize, Vec<f64>)>,
}

impl Parts {
    /// Adds the parts to the residuals `r`. Call it in the triples' order,
    /// after the parallel loop that made them, and the sum has the same bits
    /// at any number of threads.
    #[debug_requires(self.singles.iter().all(|(i, x)| eq!(x.len(), r.t1[*i].len())), "r has the singles spaces")]
    #[debug_requires(self.doubles.iter().all(|(p, x)| eq!(x.len(), r.t2[*p].len())), "r has the strong pairs' spaces")]
    pub fn add_to(&self, r: &mut Amplitudes) {
        for (i, x) in &self.singles {
            add(&mut r.t1[*i], 1.0, x);
        }
        for (p, x) in &self.doubles {
            add(&mut r.t2[*p], 1.0, x);
        }
    }
}

/// The orders of a triple's ends that give different orbitals: six, or three
/// when two of `lmos` are equal.
fn orders(lmos: [usize; 3]) -> Vec<[usize; 3]> {
    let mut out: Vec<[usize; 3]> = Vec::with_capacity(6);
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let of = |order: [usize; 3]| order.map(|e| lmos[e]);
        if out.iter().all(|&other| of(other) != of(order)) {
            out.push(order);
        }
    }
    out
}

/// `t_pqr` of the ends `order = [p, q, r]`, the virtual on p the fastest and
/// the one on r the slowest, from the stored `t3`.
fn ordered(t3: &[f64], n: usize, order: [usize; 3]) -> Vec<f64> {
    let [p, q, r] = order.map(|e| [1, n, n * n][e]);
    let mut out = Vec::with_capacity(t3.len());
    for c in 0..n {
        for b in 0..n {
            out.extend((0..n).map(|a| t3[p * a + q * b + r * c]));
        }
    }
    out
}

/// Triple `t`'s contributions, from its **dressed** `blocks` and `fock` and
/// its amplitudes `t3`, at `a + n (b + n c)`, i ≤ j ≤ k. `to` is
/// [`Overlaps::target`]`(t)`, `strong` says which kept pairs are strong: a
/// weak pair's doubles are constants, so it gets no part.
///
/// Every order of ijk is counted, and so is the exchange of (a, i) and (b, j)
/// in the doubles.
#[debug_requires(lt!(t, overlaps.occ.len()), "t is a triple")]
#[debug_requires(eq!(blocks.pair, overlaps.triples.triples[t].lmos), "the blocks are t's")]
#[debug_requires(eq!([to.len(), t3.len()], [blocks.n, blocks.n.pow(3)]), "to and t3 are over the blocks' space")]
#[debug_requires(eq!(strong.len(), overlaps.bases.pairs.len()), "each pair is strong or not")]
#[must_use]
pub fn parts(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    blocks: &TripleBlocks,
    fock: &FockBlocks,
    t3: &[f64],
    strong: &[bool],
) -> Parts {
    let (n, no, naux) = (blocks.n, blocks.occ.len(), blocks.naux());
    if n == 0 {
        return Parts::default();
    }
    let (square, bases) = (n * n, overlaps.bases);
    let ov = |e: usize| blocks.ov_of(blocks.ends[e]);
    // (kd|bc)~ at d + n (b + n c), k an end.
    let ladder =
        [0, 1, 2].map(|k| matmul(ov(k), (naux, n), true, &blocks.vv, (naux, square), false));
    // r_i^a at a + n i, and Q_ij^ab at a + n (b + n (j + n_occ i)): i an end,
    // j of the list.
    let mut r = vec![0.0; 3 * n];
    let mut q = vec![0.0; 3 * no * square];
    for order in orders(blocks.pair) {
        let x = ordered(t3, n, order);
        let hat = fully_spin_summed(&x, n);
        let tilde = spin_summed(&x, n);
        let [first, i, last] = order;

        // ½ Σ_bc (jb|kc) t̂_ijk^abc, i the first end.
        let exchange = matmul(ov(i), (naux, n), true, ov(last), (naux, n), false);
        let single = matmul(&hat, (n, square), false, &exchange, (square, 1), false);
        add(&mut r[n * first..][..n], 0.5, &single);

        let q_i = &mut q[no * square * i..][..no * square];
        let q_ij = &mut q_i[square * blocks.ends[last]..][..square];
        // ½ Σ_c F̃_kc t̃_kij^cab.
        let l = blocks.ends[first];
        let f_k: Vec<f64> = (0..n).map(|c| fock.ov[l + no * c]).collect();
        add(
            q_ij,
            0.5,
            &matmul(&tilde, (n, square), true, &f_k, (n, 1), false),
        );
        // Σ_cd (bc|kd)~ t̃_kij^dac, a c at a time.
        for (tilde, ladder) in tilde
            .chunks_exact(square)
            .zip(ladder[first].chunks_exact(square))
        {
            add(
                q_ij,
                1.0,
                &matmul(tilde, (n, n), true, ladder, (n, n), false),
            );
        }
        // −Σ_c (kj|lc)~ t̃_lik^cab, l the first end, k the last, every j.
        let eo = &blocks.eo[naux * no * last..][..naux * no];
        let hole = matmul(ov(first), (naux, n), true, eo, (naux, no), false);
        add(
            q_i,
            -1.0,
            &matmul(&tilde, (n, square), true, &hole, (n, no), false),
        );
    }

    // R_ij = Q_ij + Q_jiᵀ, i ≤ j, in the triple's space.
    let mut open: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (end, &i) in blocks.pair.iter().enumerate() {
        for (at, &j) in blocks.occ.iter().enumerate() {
            let Some((p, _)) = bases.find(i, j).filter(|&(p, _)| strong[p]) else {
                continue;
            };
            let q_ij = &q[square * (at + no * end)..][..square];
            let r_p = open.entry(p).or_insert_with(|| vec![0.0; square]);
            if i <= j {
                add(r_p, 1.0, q_ij);
            }
            if i >= j {
                add(r_p, 1.0, &transposed(q_ij, (n, n)));
            }
        }
    }
    let doubles = open.into_iter().map(|(p, x)| {
        let space = &bases.pair[p];
        let out = transposed(&to.overlap(space), (n, space.len()));
        let map = Some((out.as_slice(), space.len()));
        (p, carried(&x, [n; 2], [map; 2]))
    });
    let singles = blocks.pair.iter().zip(r.chunks_exact(n)).map(|(&i, x)| {
        let space = &bases.single[i];
        let s = to.overlap(space);
        (i, matmul(&s, (n, space.len()), true, x, (n, 1), false))
    });
    Parts {
        singles: singles.collect(),
        doubles: doubles.collect(),
    }
}
