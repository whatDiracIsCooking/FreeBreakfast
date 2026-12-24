//! The overlaps between the triples', the pairs' and the singles' spaces,
//! and amplitudes carried between them (#6239).
//!
//! - [`Overlaps`]: every space of one set of triples, each triple's occupied
//!   list, and which triples share orbitals with which;
//! - [`Target`]: one space that others are carried into. [`Target::overlap`]
//!   is `S = Q_targetᵀ S̃ Q_other`, made when asked for;
//! - [`carried`]: any array with a matrix `S` on each index that is given
//!   one;
//! - [`Overlaps::carried3`], [`Overlaps::doubles_in`] and
//!   [`Overlaps::singles_in`]: the triples, doubles and singles amplitudes
//!   by their orbitals, in a target's space.
//!
//! An amplitude that is not kept reads as absent (`None`) or as zero.
//! `notes/overlaps.md` is the account, with what each reader calls.

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::linalg::{matmul, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, Space};
use fb_dlpno_mp2::pao::Paos;

use crate::triples::Triples;

/// The spaces of one set of triples and of the pairs and singles they read.
#[derive(Clone, Debug)]
pub struct Overlaps<'a> {
    /// The PAOs, whose overlap `S̃` connects the spaces.
    pub paos: &'a Paos,
    /// The pairs' and the singles' spaces.
    pub bases: &'a Bases,
    /// The triples.
    pub triples: &'a Triples,
    /// Per triple, its space.
    pub spaces: &'a [Space],
    /// Per triple ijk, every LMO with a kept pair to i, j or k, sorted.
    pub occ: Vec<Vec<usize>>,
    /// Per triple ijk, the positions of i, j and k in its `occ`.
    pub ends: Vec<[usize; 3]>,
    /// Per kept pair, `Bases::pairs`' order, the triples it is a pair of,
    /// sorted.
    pub of_pair: Vec<Vec<usize>>,
}

/// A space `Q` to carry amplitudes into.
#[derive(Clone, Debug)]
pub struct Target {
    /// `S̃ Q`, every redundant PAO by `n`.
    half: Vec<f64>,
    n_paos: usize,
    n: usize,
    /// The triple whose space it is.
    triple: Option<usize>,
}

/// Every `t_lm^ab` with l and m in a list of `no` LMOs, in one space of `n`
/// orbitals.
#[derive(Clone, Debug, PartialEq)]
pub struct Doubles {
    /// The orbitals of the space.
    pub n: usize,
    /// The LMOs of the list.
    pub no: usize,
    /// `t_lm^ab` at `a + n (b + n (m + no l))`, a on l and b on m, which are
    /// positions in the list. Zero where the pair is not kept.
    pub values: Vec<f64>,
}

/// `x` with `maps[d]` on its index `d`: `y_a.. = Σ_p.. S_ap .. x_p..`.
/// `dims` are x's extents, the first index the fastest. A map is
/// `(S, rows)`, `S` of `rows × dims[d]`; an index without one stays as it
/// is. Each map is one matrix product, so n⁴ for a triple's amplitude.
///
/// To carry out of a target, give the transpose of its overlap.
#[debug_requires(eq!(x.len(), dims.iter().product::<usize>()), "x holds dims")]
#[debug_requires(
    maps.iter().zip(&dims).all(|(m, &d)| m.is_none_or(|(s, rows)| eq!(s.len(), rows * d))),
    "each map has a column per orbital of its index"
)]
#[must_use]
pub fn carried<const N: usize>(
    x: &[f64],
    dims: [usize; N],
    maps: [Option<(&[f64], usize)>; N],
) -> Vec<f64> {
    if maps.iter().all(Option::is_none) {
        return x.to_vec();
    }
    if x.is_empty() {
        // A sum over the orbitals of an empty space.
        let rows = dims.iter().zip(&maps).map(|(&d, m)| m.map_or(d, |m| m.1));
        return vec![0.0; rows.product()];
    }
    // Each step takes the first index to the last place: N of them restore
    // the order.
    let mut y = x.to_vec();
    for (n, map) in dims.into_iter().zip(maps) {
        let d = (n, y.len() / n);
        y = match map {
            Some((s, rows)) => matmul(&y, d, true, s, (rows, n), true),
            None => transposed(&y, d),
        };
    }
    y
}

impl Target {
    /// `space` as a target.
    #[must_use]
    pub fn new(paos: &Paos, space: &Space) -> Target {
        let (np, n) = (space.paos.len(), space.len());
        let columns: Vec<f64> = space
            .paos
            .iter()
            .flat_map(|p| &paos.overlap[paos.nao * p..][..paos.nao])
            .copied()
            .collect();
        Target {
            half: matmul(&columns, (paos.nao, np), false, &space.q, (np, n), false),
            n_paos: paos.nao,
            n,
            triple: None,
        }
    }

    /// The orbitals of the space.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// The space holds no orbital.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// `S = Qᵀ S̃ Q_other`, `self.len() × other.len()`: [`Space::overlap`]
    /// for the price of one product.
    #[must_use]
    pub fn overlap(&self, other: &Space) -> Vec<f64> {
        let (np, m) = (other.paos.len(), other.len());
        let mut rows = Vec::with_capacity(np * self.n);
        for column in self.half.chunks_exact(self.n_paos.max(1)) {
            rows.extend(other.paos.iter().map(|&p| column[p]));
        }
        matmul(&rows, (np, self.n), true, &other.q, (np, m), false)
    }
}

impl Doubles {
    /// `t_lm^ab` of the LMOs at the positions l and m, at `a + n b`, a on l.
    #[debug_requires(lt!(l, self.no) && lt!(m, self.no), "l and m are positions in the list")]
    #[must_use]
    pub fn pair(&self, l: usize, m: usize) -> &[f64] {
        let size = self.n * self.n;
        &self.values[size * (m + self.no * l)..][..size]
    }

    /// Every `t_lm^ab` of the LMO at the position l, at `a + n (b + n m)`:
    /// a on l by (b, m), the order of a block `ov`'s `(c, k)`.
    #[debug_requires(lt!(l, self.no), "l is a position in the list")]
    #[must_use]
    pub fn of(&self, l: usize) -> &[f64] {
        let size = self.n * self.n * self.no;
        &self.values[size * l..][..size]
    }

    /// `u_lm^ab = 2 t_lm^ab − t_lm^ba`, laid out as the doubles.
    #[must_use]
    pub fn spin_summed(&self) -> Doubles {
        let blocks = self.values.chunks_exact((self.n * self.n).max(1));
        Doubles {
            n: self.n,
            no: self.no,
            values: blocks.flat_map(|t| spin_summed(t, self.n)).collect(),
        }
    }
}

impl<'a> Overlaps<'a> {
    /// The lists of `triples`, each in its space of `spaces`, over the kept
    /// pairs of `bases`.
    #[debug_requires(eq!(spaces.len(), triples.len()), "each triple has a space")]
    #[debug_requires(
        triples.triples.iter().all(|t| {
            let [i, j, k] = t.lmos;
            t.pairs.map(|p| bases.pairs.get(p).copied())
                == [Some([i, j]), Some([j, k]), Some([i, k])]
        }),
        "bases has the pairs the triples were listed over"
    )]
    #[must_use]
    pub fn new(
        paos: &'a Paos,
        bases: &'a Bases,
        triples: &'a Triples,
        spaces: &'a [Space],
    ) -> Overlaps<'a> {
        let mut of_pair = vec![Vec::new(); bases.pairs.len()];
        let (mut occ, mut ends) = (Vec::new(), Vec::new());
        for (t, triple) in triples.triples.iter().enumerate() {
            let [ij, jk, ik] = triple.pairs;
            let mut list = [bases.occ[ij].as_slice(), &bases.occ[jk]].concat();
            list.sort_unstable();
            list.dedup();
            ends.push(triple.lmos.map(|i| list.partition_point(|&l| l < i)));
            occ.push(list);
            // iik has the pair ik twice.
            let mut pairs = [ij, jk, ik];
            pairs.sort_unstable();
            for (at, &p) in pairs.iter().enumerate() {
                if at == 0 || pairs[at - 1] != p {
                    of_pair[p].push(t);
                }
            }
        }
        Overlaps {
            paos,
            bases,
            triples,
            spaces,
            occ,
            ends,
            of_pair,
        }
    }

    /// Triple `t`'s space as a target.
    #[debug_requires(lt!(t, self.spaces.len()), "t is a triple")]
    #[must_use]
    pub fn target(&self, t: usize) -> Target {
        Target {
            triple: Some(t),
            ..Target::new(self.paos, &self.spaces[t])
        }
    }

    /// The triples `t` becomes with its orbital `end` (0, 1 or 2) replaced
    /// by each l of its list, as `(l's position, triple)`: for `end` 0 the
    /// kept `ljk`. `t` itself is one.
    #[debug_requires(lt!(t, self.occ.len()) && lt!(end, 3), "t is a triple, end one of three")]
    #[must_use]
    pub fn one_replaced(&self, t: usize, end: usize) -> Vec<(usize, usize)> {
        let mut lmos = self.triples.triples[t].lmos;
        let list = self.occ[t].iter().enumerate();
        list.filter_map(|(at, &l)| {
            lmos[end] = l;
            self.triples.find(lmos).map(|(u, _)| (at, u))
        })
        .collect()
    }

    /// The triples `t` becomes with every orbital but `kept` (0, 1 or 2)
    /// replaced by l and m of its list, in either order, as `([l's position,
    /// m's], triple)`: for `kept` 2 the kept `lmk`.
    #[debug_requires(lt!(t, self.occ.len()) && lt!(kept, 3), "t is a triple, kept one of three")]
    #[must_use]
    pub fn two_replaced(&self, t: usize, kept: usize) -> Vec<([usize; 2], usize)> {
        let k = self.triples.triples[t].lmos[kept];
        let list = || self.occ[t].iter().enumerate();
        list()
            .flat_map(|l| list().map(move |m| (l, m)))
            .filter_map(|((at, &l), (bt, &m))| {
                let (u, _) = self.triples.find([l, m, k])?;
                Some(([at, bt], u))
            })
            .collect()
    }

    /// `t_lmn^abc` of the LMOs `lmos = [l, m, n]`, in any order, as `(u,
    /// values)`: in the space of the triple `u` that stores it, at `a + n_u
    /// (b + n_u c)`, a on l, b on m and c on n. `None` for a triple that is
    /// not kept, `l = m = n` among them.
    ///
    /// `t3` holds each triple's `t_ijk^abc`, i ≤ j ≤ k, a on i and the
    /// fastest, unchanged when two equal orbitals' virtuals are exchanged.
    #[debug_requires(eq!(t3.len(), self.triples.len()), "each triple has its amplitudes")]
    #[must_use]
    pub fn ordered(&self, t3: &[Vec<f64>], lmos: [usize; 3]) -> Option<(usize, Vec<f64>)> {
        let (u, at) = self.triples.find(lmos)?;
        let (x, n) = (&t3[u], self.spaces[u].len());
        let [sa, sb, sc] = at.map(|place| [1, n, n * n][place]);
        if at == [0, 1, 2] {
            return Some((u, x.clone()));
        }
        let mut out = Vec::with_capacity(x.len());
        for c in 0..n {
            for b in 0..n {
                out.extend((0..n).map(|a| x[sa * a + sb * b + sc * c]));
            }
        }
        Some((u, out))
    }

    /// [`Overlaps::ordered`] with all three indices carried into `to`:
    /// `t_lmn^abc` at `a + n (b + n c)`, `n = to.len()`. A triple into its
    /// own space is its amplitude to the bit.
    #[debug_requires(eq!(t3.len(), self.triples.len()), "each triple has its amplitudes")]
    #[must_use]
    pub fn carried3(&self, t3: &[Vec<f64>], lmos: [usize; 3], to: &Target) -> Option<Vec<f64>> {
        let (u, x) = self.ordered(t3, lmos)?;
        if to.triple == Some(u) {
            return Some(x);
        }
        let s = to.overlap(&self.spaces[u]);
        let map = Some((s.as_slice(), to.len()));
        Some(carried(&x, [self.spaces[u].len(); 3], [map; 3]))
    }

    /// Every `t_lm` with l and m in triple `t`'s list, in `to`'s space.
    /// `t2` holds each kept pair's `t_ij^ab` in its own space, at `a + n b`,
    /// i ≤ j.
    #[debug_requires(lt!(t, self.occ.len()), "t is a triple")]
    #[debug_requires(eq!(t2.len(), self.bases.pairs.len()), "each pair has its doubles")]
    #[must_use]
    pub fn doubles_in(&self, t: usize, to: &Target, t2: &[Vec<f64>]) -> Doubles {
        let (list, n) = (&self.occ[t], to.len());
        let (no, size) = (list.len(), n * n);
        let mut values = vec![0.0; size * no * no];
        for (at, &l) in list.iter().enumerate() {
            for (bt, &m) in list.iter().enumerate().skip(at) {
                let Some((p, _)) = self.bases.find(l, m) else {
                    continue;
                };
                let s = to.overlap(&self.bases.pair[p]);
                let x = carried(&t2[p], [self.bases.pair[p].len(); 2], [Some((&s, n)); 2]);
                values[size * (at + no * bt)..][..size].copy_from_slice(&transposed(&x, (n, n)));
                values[size * (bt + no * at)..][..size].copy_from_slice(&x);
            }
        }
        Doubles { n, no, values }
    }

    /// The singles of triple `t`'s list in `to`'s space: `t_l^a` at `a + n
    /// l`, l the position in the list. `t1` holds each LMO's in its own
    /// singles space.
    #[debug_requires(lt!(t, self.occ.len()), "t is a triple")]
    #[debug_requires(eq!(t1.len(), self.bases.n_lmo), "each LMO has its singles")]
    #[must_use]
    pub fn singles_in(&self, t: usize, to: &Target, t1: &[Vec<f64>]) -> Vec<f64> {
        let list = self.occ[t].iter();
        list.flat_map(|&l| {
            let space = &self.bases.single[l];
            let s = to.overlap(space);
            carried(&t1[l], [space.len()], [Some((&s, to.len()))])
        })
        .collect()
    }
}
