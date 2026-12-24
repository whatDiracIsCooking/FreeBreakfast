//! The ring terms to first order (#6584; `../README.md`, "The CCSD Hessian",
//! "The residual to first order, both ways"): the derivatives along v of
//! `fb_dlpno_ccsd::r2_ring`'s two steps.
//!
//! - [`parts_tangent`], of one pair's integrals `(ia|jb)` and `D⁰`;
//! - [`ring_term_tangent`], of one strong pair's term in every pair's
//!   integrals and doubles and in the overlaps between them, any of them
//!   still.
//!
//! The term's `exchange_part` is `own_terms`', and the reverse
//! `ring_adjoint`'s. `notes/ring.md` is the account, with the products
//! counted.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::{RingParts, oriented};
use fb_dlpno_ccsd_gradient::adjoint::SpacesAdjoint;
use fb_dlpno_ccsd_gradient::ring::RingPoint;

use crate::spaces::{Moving, MovingBases};

/// The derivatives along v of what `r2_ring::ring_term` reads, each laid out
/// as its argument. `None` is zero: with `t2` alone the term is that of J x.
#[derive(Clone, Copy, Debug, Default)]
pub struct RingDirection<'a> {
    /// Every pair's [`parts_tangent`].
    pub parts: Option<&'a [RingParts]>,
    /// Every pair's `t^v`, a weak one's too.
    pub t2: Option<&'a [Vec<f64>]>,
    /// The overlaps' `S^v`.
    pub spaces: Option<&'a SpacesAdjoint>,
}

/// A pair and whether its first orbital is the second one asked for, as
/// [`Bases::find`] has it.
pub(crate) type Turned = (usize, bool);

/// What `ring_term` reads, moving, a pair's matrix with the orbital asked
/// for first.
#[derive(Clone, Copy)]
pub(crate) struct Path<'a> {
    pub at: &'a RingPoint<'a>,
    pub at_v: &'a RingDirection<'a>,
}

impl Path<'_> {
    /// A pair's doubles.
    pub fn doubles(&self, (q, flip): Turned) -> Moving {
        let v = self.at_v.t2.map(|t2| t2[q].as_slice());
        Moving::new(&self.at.t2[q], v).map(|t| oriented(t, flip))
    }

    /// A pair's `(kc|ld)`.
    pub fn exchange(&self, (q, flip): Turned) -> Moving {
        let v = self.at_v.parts.map(|x| x[q].exchange.as_slice());
        Moving::new(&self.at.parts[q].exchange, v).map(|x| oriented(x, flip))
    }

    /// A pair's `D⁰` for that order.
    pub fn direct(&self, (q, flip): Turned) -> Moving {
        let of = |x: &RingParts| x.d[usize::from(flip)].clone();
        Moving {
            x: of(&self.at.parts[q]),
            v: self.at_v.parts.map(|x| of(&x[q])),
        }
    }
}

/// The derivative of `r2_ring::parts(blocks)`, `blocks_v` being that of the
/// dressed blocks: of `(ia|jb) = B_iᵀ B_j` and of `D⁰_e = 2 v_eᵀ B_k`.
#[debug_requires(eq!(blocks_v.ov.len(), blocks.ov.len()), "blocks_v is the blocks'")]
#[debug_requires(eq!(blocks_v.vo.len(), blocks.vo.len()), "blocks_v is the blocks'")]
#[must_use]
pub fn parts_tangent(blocks: &PairBlocks, blocks_v: &PairBlocks) -> RingParts {
    let (d, size) = ((blocks.naux(), blocks.n), blocks.naux() * blocks.n);
    let product = |a: &[f64], b: &[f64]| matmul(a, d, true, b, d, false);
    let [i, j] = blocks.ends;
    let mut exchange = product(blocks_v.ov_of(i), blocks.ov_of(j));
    let of_j = product(blocks.ov_of(i), blocks_v.ov_of(j));
    add(&mut exchange, 1.0, &of_j);
    let direct = |e: usize| {
        let k = blocks.ends[1 - e];
        let end = |blocks: &PairBlocks| blocks.vo[size * e..][..size].to_vec();
        let mut out = product(&end(blocks_v), blocks.ov_of(k));
        add(&mut out, 1.0, &product(&end(blocks), blocks_v.ov_of(k)));
        out.iter_mut().for_each(|x| *x *= 2.0);
        out
    };
    RingParts {
        exchange,
        d: [0, 1].map(direct),
    }
}

/// The derivative of `r2_ring::ring_term` for pair `p`, `R_ij^{ab,v}` at
/// `a + n b`, at `at` along `at_v`:
///
/// `½ P[Σ_k (S₁ D⁰ S₂ uᵀ S₃ᵀ)^v] + ½ Q^v + Q^vᵀ + ½ Σ_k (M^D_k uᵀ S₃ᵀ)^v`,
/// `Q^v = Σ_k (M^C_k t S₃ᵀ)^v`,
///
/// `M^{C,v}_k = Σ_l (S₁ t_ilᵀ S₂ E S₄ᵀ)^v` and `M^{D,v}_k` made beside `M^C_k`
/// and `M^D_k`, once a k.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(at.parts.len(), at.t2.len()), "each pair has its parts and doubles")]
#[debug_requires(at_v.parts.is_none_or(|x| eq!(x.len(), at.parts.len())), "each pair has its parts' derivative")]
#[debug_requires(at_v.t2.is_none_or(|x| eq!(x.len(), at.t2.len())), "each pair has its doubles' derivative")]
#[must_use]
pub fn ring_term_tangent(
    bases: &Bases,
    p: usize,
    at: &RingPoint<'_>,
    at_v: &RingDirection<'_>,
) -> Vec<f64> {
    let path = Path { at, at_v };
    let moving = MovingBases {
        bases,
        spaces_v: at_v.spaces,
    };
    let n = bases.pair[p].len();
    let square = (n, n);
    let [i, j] = bases.pairs[p];
    let mut out = vec![0.0; n * n];
    let mut q_ab = vec![0.0; n * n];
    for &k in &bases.occ[p] {
        let (ik, jk) = (bases.find(i, k), bases.find(j, k));
        // Σ_kc D⁰_ai,kc u_jk^bc, a on i, and its partner, a on j.
        if let (Some(ik), Some(jk)) = (ik, jk) {
            if let Some(x) = linear(&moving, p, &path, ik, jk) {
                add(&mut out, 0.5, &x);
            }
            if let Some(x) = linear(&moving, p, &path, jk, ik) {
                add(&mut out, 0.5, &transposed(&x, square));
            }
        }
        let Some(jk) = jk else { continue };

        // Everything left of t_kj summed over l first, in p's by PNO(jk)'s
        // orbitals: M^C and M^D.
        let m = bases.pair[jk.0].len();
        let mut lefts = [0, 1].map(|_| Moving::new(&vec![0.0; n * m], None));
        for &l in &bases.occ[p] {
            if let (Some(il), Some(kl)) = (bases.find(i, l), bases.find(k, l)) {
                let of_l = quadratic(&moving, p, &path, jk.0, il, kl);
                for (left, of_l) in lefts.iter_mut().zip(&of_l) {
                    left.add(1.0, of_l);
                }
            }
        }
        let t = path.doubles(jk);
        let right = [t.clone(), t.map(|t| transposed(&spin_summed(t, m), (m, m)))];
        for ((left, right), (to, scale)) in lefts
            .iter()
            .zip(&right)
            .zip([(&mut q_ab, 1.0), (&mut out, 0.5)])
        {
            let x = left.times((n, m), false, right, (m, m), false);
            let x = moving.carried(p, jk.0, &x.transposed((n, m)), n);
            if let Some(x) = &x.v {
                add(to, scale, &transposed(x, square));
            }
        }
    }
    add(&mut out, 0.5, &q_ab);
    add(&mut out, 1.0, &transposed(&q_ab, square));
    out
}

/// The derivative of `S^{p,a} D S^{a,b} uᵀ S^{b,p}`, D pair a's integrals and
/// u pair b's doubles.
fn linear(
    bases: &MovingBases<'_>,
    p: usize,
    path: &Path<'_>,
    a: Turned,
    b: Turned,
) -> Option<Vec<f64>> {
    let (na, nb) = (bases.bases.pair[a.0].len(), bases.bases.pair[b.0].len());
    let u = path.doubles(b).map(|t| spin_summed(t, nb));
    let s = bases.overlap(a.0, b.0);
    let ds = path.direct(a).times((na, na), false, &s, (na, nb), false);
    let x = ds.times((na, nb), false, &u, (nb, nb), true);
    bases.gathered(p, a.0, &x, b.0).v
}

/// One l's `S₁ t_ilᵀ S₂ E S₄ᵀ` and `S₁ u_il S₂ L[E]ᵀ S₄ᵀ`, moving, in p's by
/// pair jk's orbitals.
fn quadratic(
    bases: &MovingBases<'_>,
    p: usize,
    path: &Path<'_>,
    jk: usize,
    il: Turned,
    kl: Turned,
) -> [Moving; 2] {
    let [n, m, ni, nk] = [p, jk, il.0, kl.0].map(|p| bases.bases.pair[p].len());
    let (di, dk, ds) = ((ni, ni), (nk, nk), (ni, nk));
    let (t, e) = (path.doubles(il), path.exchange(kl));
    let s = bases.overlap(il.0, kl.0);
    let halves = [
        (t.transposed(di), e.clone()),
        (
            t.map(|t| spin_summed(t, ni)),
            e.map(|e| transposed(&spin_summed(e, nk), dk)),
        ),
    ];
    halves.map(|(a, b)| {
        let x = a.times(di, false, &s, ds, false);
        let x = x.times(ds, false, &b, dk, false);
        let x = bases.carried(p, il.0, &x, nk).transposed((n, nk));
        bases.carried(jk, kl.0, &x, n).transposed((m, n))
    })
}
