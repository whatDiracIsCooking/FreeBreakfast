//! What the milestone's modules accumulate into (#6196): the adjoints of
//! the forward pass's containers, plain data with `zeros` and `add` and no
//! equation.
//!
//! - [`BlocksAdjoint`], of [`PairBlocks`]' five blocks and of the pair's
//!   fitted Coulomb vector;
//! - [`FockAdjoint`], of [`FockBlocks`](fb_dlpno_ccsd::dress::FockBlocks);
//! - [`AmplitudesAdjoint`], of
//!   [`Amplitudes`](fb_dlpno_ccsd::energy::Amplitudes);
//! - [`SpacesAdjoint`], of the overlaps between spaces and of each space's
//!   Fock block.
//!
//! `x_bar` has x's own layout and `dE = Σ x_bar dx` over the elements
//! stored; `zeros` takes the sizes, or the [`Bases`] that fix them.
//! `../README.md`, "The CCSD gradient", is what flows through them.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks, Space};

/// The adjoint of one pair's fitted blocks, the dressed ones or the
/// undressed: `naux` fitting functions, `n` orbitals of the space, `n_occ`
/// occupied ones, K fastest, each block laid out as [`PairBlocks`]'.
///
/// Undressed, `eo` and `vo` are copies of `oo` and of `ov`'s two ends, so
/// their adjoints add into those when the blocks are unfitted.
#[derive(Clone, Debug, PartialEq)]
pub struct BlocksAdjoint {
    /// Of `B_kc`, at `K + naux (c + n k)`.
    pub ov: Vec<f64>,
    /// Of `B_ke`, at `K + naux (k + n_occ e)`.
    pub oo: Vec<f64>,
    /// Of `B_ek`, at `K + naux (k + n_occ e)`.
    pub eo: Vec<f64>,
    /// Of `B_ac`, at `K + naux (a + n c)`.
    pub vv: Vec<f64>,
    /// Of `B_ae`, at `K + naux (a + n e)`.
    pub vo: Vec<f64>,
    /// `j̄`, of the pair's fitted Coulomb vector `j = L⁻¹ 2X|_{ij}`,
    /// `naux` long: X is `fb_dlpno_ccsd::dress::coulomb`'s, and only an
    /// undressed set's is ever not zero.
    pub coulomb: Vec<f64>,
}

impl BlocksAdjoint {
    /// Zeros for blocks of these sizes.
    #[must_use]
    pub fn zeros(naux: usize, n: usize, n_occ: usize) -> BlocksAdjoint {
        BlocksAdjoint {
            ov: vec![0.0; naux * n * n_occ],
            oo: vec![0.0; naux * n_occ * 2],
            eo: vec![0.0; naux * n_occ * 2],
            vv: vec![0.0; naux * n * n],
            vo: vec![0.0; naux * n * 2],
            coulomb: vec![0.0; naux],
        }
    }

    /// Zeros for `blocks`.
    #[must_use]
    pub fn of(blocks: &PairBlocks) -> BlocksAdjoint {
        BlocksAdjoint::zeros(blocks.naux(), blocks.n, blocks.occ.len())
    }

    /// `self += other`.
    #[debug_requires(eq!(self.ov.len(), other.ov.len()), "both are one pair's")]
    #[debug_requires(eq!(self.vv.len(), other.vv.len()), "both are one space's")]
    pub fn add(&mut self, other: &BlocksAdjoint) {
        for (x, y) in [
            (&mut self.ov, &other.ov),
            (&mut self.oo, &other.oo),
            (&mut self.eo, &other.eo),
            (&mut self.vv, &other.vv),
            (&mut self.vo, &other.vo),
            (&mut self.coulomb, &other.coulomb),
        ] {
            accumulate(x, y);
        }
    }
}

/// The adjoint of one pair's Fock blocks, dressed or undressed, `n`
/// orbitals and `n_occ` occupied ones, laid out as
/// [`FockBlocks`](fb_dlpno_ccsd::dress::FockBlocks). Undressed, `ov` and
/// `vo` are of blocks that are zero at every geometry (Brillouin's theorem)
/// and nothing reads them.
#[derive(Clone, Debug, PartialEq)]
pub struct FockAdjoint {
    /// Of `F_ke`, at `k + n_occ e`.
    pub oo: Vec<f64>,
    /// Of `F_kc`, at `k + n_occ c`.
    pub ov: Vec<f64>,
    /// Of `F_ac`, at `a + n c`; not symmetric for a dressed set.
    pub vv: Vec<f64>,
    /// Of `F_ae`, at `a + n e`.
    pub vo: Vec<f64>,
}

impl FockAdjoint {
    /// Zeros for Fock blocks of these sizes.
    #[must_use]
    pub fn zeros(n: usize, n_occ: usize) -> FockAdjoint {
        FockAdjoint {
            oo: vec![0.0; n_occ * 2],
            ov: vec![0.0; n_occ * n],
            vv: vec![0.0; n * n],
            vo: vec![0.0; n * 2],
        }
    }

    /// Zeros for the Fock blocks beside `blocks`.
    #[must_use]
    pub fn of(blocks: &PairBlocks) -> FockAdjoint {
        FockAdjoint::zeros(blocks.n, blocks.occ.len())
    }

    /// `self += other`.
    #[debug_requires(eq!(self.ov.len(), other.ov.len()), "both are one pair's")]
    #[debug_requires(eq!(self.vv.len(), other.vv.len()), "both are one space's")]
    pub fn add(&mut self, other: &FockAdjoint) {
        for (x, y) in [
            (&mut self.oo, &other.oo),
            (&mut self.ov, &other.ov),
            (&mut self.vv, &other.vv),
            (&mut self.vo, &other.vo),
        ] {
            accumulate(x, y);
        }
    }
}

/// The adjoint of the amplitudes,
/// [`Amplitudes`](fb_dlpno_ccsd::energy::Amplitudes)' shape with **every**
/// kept pair's doubles: a weak pair's `t̄` is what its closed-form
/// multiplier is made from.
#[derive(Clone, Debug, PartialEq)]
pub struct AmplitudesAdjoint {
    /// Per LMO, over its singles space.
    pub t1: Vec<Vec<f64>>,
    /// Per pair of [`Bases::pairs`], `n × n`, at `a + n b`.
    pub t2: Vec<Vec<f64>>,
}

impl AmplitudesAdjoint {
    /// Zeros for amplitudes over `bases`' spaces.
    #[must_use]
    pub fn zeros(bases: &Bases) -> AmplitudesAdjoint {
        AmplitudesAdjoint {
            t1: bases.single.iter().map(|s| vec![0.0; s.len()]).collect(),
            t2: squares(&bases.pair),
        }
    }

    /// `self += other`.
    #[debug_requires(eq!(self.t1.len(), other.t1.len()), "both are over the same LMOs")]
    #[debug_requires(eq!(self.t2.len(), other.t2.len()), "both are over the same pairs")]
    pub fn add(&mut self, other: &AmplitudesAdjoint) {
        each(&mut self.t1, &other.t1);
        each(&mut self.t2, &other.t2);
    }
}

/// The adjoints of what connects the spaces and of each space's Fock
/// block, all that the residual reads of a `Q` beside its integrals.
///
/// An overlap is one array for a pair of spaces, whichever way round the
/// forward reads it: `S^{q,p}`'s adjoint is transposed into `S^{p,q}`'s.
/// The overlap of a space with itself is the identity at every geometry and
/// has no entry. The maps are ordered, so a sum over one does not change
/// from run to run.
#[derive(Clone, Debug, PartialEq)]
pub struct SpacesAdjoint {
    /// Of `S^{p,q}`, p < q pairs with either in the other's
    /// [`Bases::neighbours`], `n_p × n_q`.
    pub pair_pair: BTreeMap<(usize, usize), Vec<f64>>,
    /// Of `S^{i,p}`, LMO i's singles space against pair p's, at `(i, p)`
    /// for every i of p's occupied list, `n_i × n_p`.
    pub single_pair: BTreeMap<(usize, usize), Vec<f64>>,
    /// Of `S^{i,k}` between two singles spaces, i < k a kept pair,
    /// `n_i × n_k`.
    pub single_single: BTreeMap<(usize, usize), Vec<f64>>,
    /// Per pair, of its whole Fock block `Qᵀ F̃ Q`, `n × n`.
    pub pair_fock: Vec<Vec<f64>>,
    /// Per LMO, of its singles space's.
    pub single_fock: Vec<Vec<f64>>,
}

impl SpacesAdjoint {
    /// Zeros for `bases`: an entry for each overlap the equations store.
    #[must_use]
    pub fn zeros(bases: &Bases) -> SpacesAdjoint {
        let (pair, single) = (&bases.pair, &bases.single);
        let mut out = SpacesAdjoint {
            pair_pair: BTreeMap::new(),
            single_pair: BTreeMap::new(),
            single_single: BTreeMap::new(),
            pair_fock: squares(pair),
            single_fock: squares(single),
        };
        for (p, &[i, k]) in bases.pairs.iter().enumerate() {
            for &q in bases.neighbours(p).iter().filter(|&&q| q != p) {
                let (p, q) = (p.min(q), p.max(q));
                let size = pair[p].len() * pair[q].len();
                out.pair_pair
                    .entry((p, q))
                    .or_insert_with(|| vec![0.0; size]);
            }
            for &i in &bases.occ[p] {
                let size = single[i].len() * pair[p].len();
                out.single_pair.insert((i, p), vec![0.0; size]);
            }
            if i != k {
                let size = single[i].len() * single[k].len();
                out.single_single.insert((i, k), vec![0.0; size]);
            }
        }
        out
    }

    /// `self += other`.
    #[debug_requires(self.pair_pair.keys().eq(other.pair_pair.keys()), "both have the same overlaps")]
    #[debug_requires(eq!(self.pair_fock.len(), other.pair_fock.len()), "both are over the same pairs")]
    #[debug_requires(eq!(self.single_fock.len(), other.single_fock.len()), "both are over the same LMOs")]
    pub fn add(&mut self, other: &SpacesAdjoint) {
        for (x, y) in [
            (&mut self.pair_pair, &other.pair_pair),
            (&mut self.single_pair, &other.single_pair),
            (&mut self.single_single, &other.single_single),
        ] {
            for (x, y) in x.values_mut().zip(y.values()) {
                accumulate(x, y);
            }
        }
        each(&mut self.pair_fock, &other.pair_fock);
        each(&mut self.single_fock, &other.single_fock);
    }
}

/// A zero `n × n` block per space of n orbitals.
fn squares(spaces: &[Space]) -> Vec<Vec<f64>> {
    spaces.iter().map(|s| vec![0.0; s.len().pow(2)]).collect()
}

/// `x += y`, a block at a time.
fn each(x: &mut [Vec<f64>], y: &[Vec<f64>]) {
    x.iter_mut().zip(y).for_each(|(x, y)| accumulate(x, y));
}

/// `x += y`.
#[debug_requires(eq!(x.len(), y.len()), "x and y are one shape")]
fn accumulate(x: &mut [f64], y: &[f64]) {
    fb_dlpno_ccsd::linalg::add(x, 1.0, y);
}
