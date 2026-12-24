//! Everything the residual reads of one pair (#5736): its fitted three-index
//! blocks in its PNOs, each LMO's singles space, and the overlaps between
//! the spaces.
//!
//! - [`Space`]: orthonormal virtual orbitals in a list of redundant PAOs,
//!   with their Fock block: a pair's PNOs, or an LMO's singles space
//!   ([`singles_space`]);
//! - [`PairBlocks`]: `B = L⁻¹ (K|pq)` over a pair's fitting domain, so that
//!   `(pq|rs) = Σ_K B^K_pq B^K_rs`, built by [`Source::blocks`] and returned
//!   again with the singles folded in by `dress`;
//! - [`Bases`]: the pairs, their interacting occupied lists, every space and
//!   the overlaps between them.
//!
//! `notes/pno_integrals.md` is the account.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::energy::{Orbitals, PairState};
use fb_dlpno_mp2::local_fit::metric_block;
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2::pno;
use fb_dlpno_mp2::transform::Slab;
use rayon::prelude::*;

use crate::linalg::{cholesky, matmul, solve_lower, transposed};
use crate::transform_vv::PairIntegrals;

/// Orthonormal virtual orbitals over a list of redundant PAOs.
#[derive(Clone, Debug, PartialEq)]
pub struct Space {
    /// The redundant PAOs, sorted global indices.
    pub paos: Vec<usize>,
    /// The orbitals in them, `paos.len() × len()`, column-major.
    pub q: Vec<f64>,
    /// The SCF Fock block over the orbitals, `len() × len()`, hartree.
    pub fock: Vec<f64>,
}

impl Space {
    /// The space of the columns of `q` over `pao_list`, its Fock block
    /// `qᵀ F̃ q`.
    #[debug_requires(pao_list.is_empty() || q.len().is_multiple_of(pao_list.len()), "q has a row per PAO")]
    #[must_use]
    pub fn new(paos: &Paos, pao_list: Vec<usize>, q: Vec<f64>) -> Space {
        let np = pao_list.len();
        let n = q.len() / np.max(1);
        let half = matmul(
            &gathered(&paos.fock, paos.nao, &pao_list, &pao_list),
            (np, np),
            false,
            &q,
            (np, n),
            false,
        );
        let fock = matmul(&q, (np, n), true, &half, (np, n), false);
        Space {
            paos: pao_list,
            q,
            fock,
        }
    }

    /// The number of orbitals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.q.len() / self.paos.len().max(1)
    }

    /// The space holds no orbital.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.q.is_empty()
    }

    /// `aᵀ S̃ b`, `self.len() × other.len()`: the overlap of this space's
    /// orbitals with `other`'s.
    #[must_use]
    pub fn overlap(&self, other: &Space, paos: &Paos) -> Vec<f64> {
        let (np, nq) = (self.paos.len(), other.paos.len());
        let (n, m) = (self.len(), other.len());
        let s = gathered(&paos.overlap, paos.nao, &self.paos, &other.paos);
        let half = matmul(&s, (np, nq), false, &other.q, (nq, m), false);
        matmul(&self.q, (np, n), true, &half, (np, m), false)
    }
}

/// The rows `rows` and columns `columns` of the column-major `x` of `ld`
/// rows: a space's `S̃` and `F̃` out of the molecule's.
#[must_use]
pub fn gathered(x: &[f64], ld: usize, rows: &[usize], columns: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * columns.len());
    for &c in columns {
        out.extend(rows.iter().map(|&r| x[r + ld * c]));
    }
    out
}

/// LMO i's singles space: the PNOs of the diagonal pair ii (`state`) cut at
/// `t_cut_pno`, which a caller sets below the pairs' own
/// (`CcsdThresholds::singles_pno_scale`), recanonicalized, so its Fock
/// block is diagonal.
///
/// # Errors
///
/// An eigendecomposition not converging.
#[debug_requires(eq!(state.pair[0], state.pair[1]), "the pair is diagonal")]
pub fn singles_space(orbitals: &Orbitals, state: &PairState, t_cut_pno: f64) -> Result<Space> {
    let f = orbitals.fock_diagonal[state.pair[0]];
    let domain = &state.domain;
    let pnos = pno::pair(&state.exchange, &domain.energies, f, f, true, t_cut_pno)?.pnos;
    let q = matmul(
        &domain.transform,
        (domain.paos.len(), domain.len()),
        false,
        &pnos.transform,
        (domain.len(), pnos.len()),
        false,
    );
    Ok(Space::new(&orbitals.paos, domain.paos.clone(), q))
}

/// The blocks of one pair ij.
pub type PairBlocks = Blocks<2>;

/// The three-index blocks of `E` LMOs, a pair's two or a triple's three, over
/// their fitting domain, K fastest, `B = L⁻¹ (K|pq)` with `L` the Cholesky
/// factor of the domain's metric block.
///
/// `e` is one of the **ends**: 0 for a pair's i, 1 for its j (a diagonal pair
/// has the same orbital twice). `k` is a position in `occ`, a and c
/// orbitals of the space. The first orbital index is the creation
/// operator's, as in `notes/equations.md`, which only a dressed set tells
/// apart; undressed, `eo` is `oo` and `vo` is `ov`'s ends.
#[derive(Clone, Debug, PartialEq)]
pub struct Blocks<const E: usize> {
    /// The ends' LMOs: a pair's `[i, j]`, `i ≤ j`.
    pub pair: [usize; E],
    /// The ends' positions in `occ`.
    pub ends: [usize; E],
    /// The interacting occupied orbitals, sorted.
    pub occ: Vec<usize>,
    /// The fitting domain, sorted.
    pub aux: Vec<usize>,
    /// The orbitals of the space.
    pub n: usize,
    /// `L`, `aux.len()²`.
    pub metric: Vec<f64>,
    /// `B_kc` at `K + naux (c + n k)`.
    pub ov: Vec<f64>,
    /// `B_ke` at `K + naux (k + n_occ e)`.
    pub oo: Vec<f64>,
    /// `B_ek` at `K + naux (k + n_occ e)`.
    pub eo: Vec<f64>,
    /// `B_ac` at `K + naux (a + n c)`.
    pub vv: Vec<f64>,
    /// `B_ae` at `K + naux (a + n e)`.
    pub vo: Vec<f64>,
}

impl<const E: usize> Blocks<E> {
    /// The elements stored, the metric's factor apart: `[blocks, metric]`.
    #[must_use]
    pub fn stored(&self) -> [usize; 2] {
        let blocks = [&self.ov, &self.oo, &self.eo, &self.vv, &self.vo];
        [blocks.iter().map(|b| b.len()).sum(), self.metric.len()]
    }

    /// The fitting functions.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.aux.len()
    }

    /// `B_kc` of the occupied orbital at position `k`, `naux × n`.
    #[debug_requires(k < self.occ.len(), "k is a position in occ")]
    #[must_use]
    pub fn ov_of(&self, k: usize) -> &[f64] {
        let size = self.naux() * self.n;
        &self.ov[size * k..][..size]
    }

    /// The numbers stored.
    #[must_use]
    pub fn len(&self) -> usize {
        let blocks = [&self.metric, &self.ov, &self.oo, &self.eo, &self.vv];
        blocks.iter().map(|b| b.len()).sum::<usize>() + self.vo.len()
    }

    /// Nothing is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl PairBlocks {
    /// The exchange integrals `(ia|jb)`, a fastest, `n × n`. No dressing
    /// changes them.
    #[must_use]
    pub fn exchange(&self) -> Vec<f64> {
        let d = (self.naux(), self.n);
        let [i, j] = self.ends;
        matmul(self.ov_of(i), d, true, self.ov_of(j), d, false)
    }
}

/// The integrals [`Blocks`] are cut from.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// The Coulomb metric `(K|L)`, packed lower triangle.
    pub metric: &'a [f64],
    /// `(i μ̃|K)`, one slab per LMO.
    pub slabs: &'a [Slab],
    /// `(μ̃ ν̃|K)` and `(i j|K)`.
    pub like: &'a PairIntegrals,
}

impl Source<'_> {
    /// LMO i's `(i c|K)` in `space`, over the slab's own aux functions:
    /// `(aux, values)`, `values` at `c + space.len() K`. A PAO outside the
    /// slab counts as zero.
    #[debug_requires(i < self.slabs.len(), "i is an LMO")]
    #[must_use]
    pub fn slab(&self, i: usize, space: &Space) -> (&[usize], Vec<f64>) {
        let slab = &self.slabs[i];
        let (np, n) = (space.paos.len(), space.len());
        let at: Vec<_> = space
            .paos
            .iter()
            .map(|p| slab.paos.binary_search(p).ok())
            .collect();
        let mut rows = Vec::with_capacity(np * slab.aux.len());
        for column in slab.values.chunks_exact(slab.paos.len().max(1)) {
            rows.extend(at.iter().map(|p| p.map_or(0.0, |p| column[p])));
        }
        let d = (np, slab.aux.len());
        let values = matmul(&space.q, (np, n), true, &rows, d, false);
        (&slab.aux, values)
    }

    /// The blocks of the ends `pair` in `space`, over the occupied orbitals
    /// `occ` (sorted, every end in it) and the fitting domain `aux` (sorted).
    /// An integral outside the sparse maps is zero.
    ///
    /// # Errors
    ///
    /// A metric block that is not positive definite.
    #[debug_requires(pair.iter().all(|i| occ.binary_search(i).is_ok()), "every end is in occ")]
    pub fn blocks<const E: usize>(
        &self,
        pair: [usize; E],
        space: &Space,
        occ: &[usize],
        aux: &[usize],
    ) -> Result<Blocks<E>> {
        let (nk, n, no) = (aux.len(), space.len(), occ.len());
        let np = space.paos.len();
        let metric = cholesky(&metric_block(self.metric, aux), nk).map_err(|e| {
            let of = if E == 2 { "pair" } else { "LMOs" };
            e.with_context(format!("{of} ({})", pair.map(|i| i.to_string()).join(", ")))
        })?;
        let fitted = |mut b: Vec<f64>| {
            solve_lower(&metric, nk, false, &mut b);
            b
        };

        let paos = self.like.pao.block(&space.paos, aux);
        let mut vv = Vec::with_capacity(n * n * nk);
        for block in paos.chunks_exact((np * np).max(1)) {
            let half = matmul(block, (np, np), false, &space.q, (np, n), false);
            vv.extend(matmul(&space.q, (np, n), true, &half, (np, n), false));
        }
        let vv = fitted(transposed(&vv, (n * n, nk)));

        let mut ov = Vec::with_capacity(nk * n * no);
        for &k in occ {
            let (slab_aux, values) = self.slab(k, space);
            let at: Vec<_> = aux.iter().map(|x| slab_aux.binary_search(x).ok()).collect();
            for c in 0..n {
                ov.extend(at.iter().map(|x| x.map_or(0.0, |x| values[c + n * x])));
            }
        }
        let ov = fitted(ov);

        let ends = pair.map(|i| occ.partition_point(|&k| k < i));
        let lmos = self.like.lmo.block(occ, aux);
        let mut oo = Vec::with_capacity(nk * no * E);
        for e in ends {
            for k in 0..no {
                oo.extend((0..nk).map(|x| lmos[(k + no * e) + no * no * x]));
            }
        }
        let oo = fitted(oo);

        let vo = ends
            .iter()
            .flat_map(|&e| &ov[nk * n * e..][..nk * n])
            .copied()
            .collect();
        Ok(Blocks {
            pair,
            ends,
            occ: occ.to_vec(),
            aux: aux.to_vec(),
            n,
            metric,
            ov,
            eo: oo.clone(),
            oo,
            vv,
            vo,
        })
    }
}

/// The spaces the amplitudes live in and what connects them.
#[derive(Clone, Debug)]
pub struct Bases {
    /// The LMOs.
    pub n_lmo: usize,
    /// The kept pairs `[i, j]`, `i ≤ j`, sorted, strong and weak.
    pub pairs: Vec<[usize; 2]>,
    /// Per pair, every LMO with a kept pair to i or to j, sorted.
    pub occ: Vec<Vec<usize>>,
    /// Per pair, its PNOs.
    pub pair: Vec<Space>,
    /// Per LMO, its singles space.
    pub single: Vec<Space>,
    /// Pair p's [`Bases::neighbours`].
    pub neighbours: Vec<Vec<usize>>,
    /// `S^{p,q}`, `n_p × n_q`, for p < q neighbours in either sense.
    pub pair_pair: BTreeMap<(usize, usize), Vec<f64>>,
    /// `S^{i,p}`, LMO i's singles space against pair p's, for i in p's list.
    /// `n_i × n_p`.
    pub single_pair: BTreeMap<(usize, usize), Vec<f64>>,
}

impl Bases {
    /// The elements of every overlap stored.
    #[must_use]
    pub fn stored(&self) -> usize {
        let of = |m: &BTreeMap<_, Vec<f64>>| m.values().map(Vec::len).sum::<usize>();
        of(&self.pair_pair) + of(&self.single_pair)
    }

    /// The lists and overlaps of `pairs` (sorted, `i ≤ j`, every diagonal
    /// pair in) with their spaces `pair` and the LMOs' singles spaces
    /// `single`.
    #[debug_requires(pairs.is_sorted(), "the pairs are sorted")]
    #[debug_requires(eq!(pairs.len(), pair.len()), "each pair has a space")]
    #[must_use]
    pub fn new(paos: &Paos, pairs: Vec<[usize; 2]>, pair: Vec<Space>, single: Vec<Space>) -> Bases {
        let n_lmo = single.len();
        let partners = |i: usize| {
            pairs.iter().filter_map(move |&[k, l]| match i {
                _ if i == k => Some(l),
                _ if i == l => Some(k),
                _ => None,
            })
        };
        let occ: Vec<Vec<usize>> = pairs
            .iter()
            .map(|&[i, j]| {
                let mut list: Vec<usize> = partners(i).chain(partners(j)).collect();
                list.sort_unstable();
                list.dedup();
                list
            })
            .collect();
        let neighbours: Vec<Vec<usize>> = occ
            .iter()
            .map(|list| {
                let within = |&q: &usize| pairs[q].iter().all(|k| list.binary_search(k).is_ok());
                (0..pairs.len()).filter(within).collect()
            })
            .collect();
        let mut wanted: Vec<(usize, usize)> = neighbours
            .iter()
            .enumerate()
            .flat_map(|(p, list)| list.iter().map(move |&q| (p.min(q), p.max(q))))
            .filter(|(p, q)| p != q)
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let pair_pair = wanted
            .into_par_iter()
            .map(|(p, q)| ((p, q), pair[p].overlap(&pair[q], paos)))
            .collect();
        let single_pair = (0..pairs.len())
            .into_par_iter()
            .flat_map_iter(|p| occ[p].iter().map(move |&i| (i, p)))
            .map(|(i, p)| ((i, p), single[i].overlap(&pair[p], paos)))
            .collect();
        Bases {
            n_lmo,
            pairs,
            occ,
            pair,
            single,
            neighbours,
            pair_pair,
            single_pair,
        }
    }

    /// The pair of LMOs i and j in either order, and whether its first
    /// orbital is j: whether a block over it is `X_ji`, not `X_ij`.
    #[must_use]
    pub fn find(&self, i: usize, j: usize) -> Option<(usize, bool)> {
        let p = self.pairs.binary_search(&[i.min(j), i.max(j)]).ok()?;
        Some((p, i > j))
    }

    /// The pairs kl with both k and l in pair p's occupied list, sorted:
    /// every pair sharing an orbital with p is one, and p itself.
    #[debug_requires(p < self.pairs.len(), "p is a pair")]
    #[must_use]
    pub fn neighbours(&self, p: usize) -> &[usize] {
        &self.neighbours[p]
    }

    /// `S^{p,q}`, pair p's orbitals by pair q's, for q in p's neighbours or
    /// p in q's.
    ///
    /// # Panics
    ///
    /// When neither is the other's neighbour.
    #[must_use]
    pub fn overlap(&self, p: usize, q: usize) -> Vec<f64> {
        let (n, m) = (self.pair[p].len(), self.pair[q].len());
        if p == q {
            let mut one = vec![0.0; n * n];
            one.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
            return one;
        }
        let s = &self.pair_pair[&(p.min(q), p.max(q))];
        if p < q {
            s.clone()
        } else {
            transposed(s, (m, n))
        }
    }

    /// `S^{p,q} x`, `x` of pair q's orbitals by `columns`: x carried into
    /// pair p's space.
    ///
    /// # Panics
    ///
    /// As [`Bases::overlap`].
    #[debug_requires(eq!(x.len(), self.pair[q].len() * columns), "x has a row per orbital of q")]
    #[must_use]
    pub fn carried(&self, p: usize, q: usize, x: &[f64], columns: usize) -> Vec<f64> {
        let (n, m) = (self.pair[p].len(), self.pair[q].len());
        if p == q {
            return x.to_vec();
        }
        let s = &self.pair_pair[&(p.min(q), p.max(q))];
        let d = if p < q { (n, m) } else { (m, n) };
        matmul(s, d, p > q, x, (m, columns), false)
    }

    /// `S^{p,q} x S^{q,p}`, `x` square over pair q's orbitals.
    ///
    /// # Panics
    ///
    /// As [`Bases::overlap`].
    #[debug_requires(eq!(x.len(), self.pair[q].len().pow(2)), "x is square over q")]
    #[must_use]
    pub fn sandwiched(&self, p: usize, q: usize, x: &[f64]) -> Vec<f64> {
        let (n, m) = (self.pair[p].len(), self.pair[q].len());
        if p == q {
            return x.to_vec();
        }
        // (S (S x)ᵀ)ᵀ.
        let half = transposed(&self.carried(p, q, x, m), (n, m));
        transposed(&self.carried(p, q, &half, n), (n, n))
    }

    /// `S^{i,p}`, LMO i's singles orbitals by pair p's, for i in p's list.
    ///
    /// # Panics
    ///
    /// When i is not in p's list.
    #[must_use]
    pub fn single_overlap(&self, i: usize, p: usize) -> &[f64] {
        &self.single_pair[&(i, p)]
    }

    /// The singles `t1` (per LMO, in its own singles space) of pair p's
    /// occupied list, each carried into p's space: `t_k^a` at `a + n k`, k
    /// the position in the list.
    #[debug_requires(eq!(t1.len(), self.n_lmo), "each LMO has its singles")]
    #[must_use]
    pub fn singles_in_pair(&self, p: usize, t1: &[Vec<f64>]) -> Vec<f64> {
        let n = self.pair[p].len();
        let carried = |&k: &usize| {
            let m = self.single[k].len();
            matmul(
                self.single_overlap(k, p),
                (m, n),
                true,
                &t1[k],
                (m, 1),
                false,
            )
        };
        self.occ[p].iter().flat_map(carried).collect()
    }
}
