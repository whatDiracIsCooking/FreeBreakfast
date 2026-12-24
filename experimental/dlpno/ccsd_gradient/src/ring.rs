//! The ring terms backwards (#6211; `../README.md`, "The CCSD gradient",
//! "The residual backwards"), in the two steps of `fb_dlpno_ccsd::r2_ring`,
//! last first:
//!
//! - [`ring_term_adjoint`], one strong pair's term onto every pair's
//!   integrals and doubles it reads and the overlaps between them;
//! - [`parts_adjoint`], one pair's integrals onto its dressed blocks.
//!
//! The term's `exchange_part` is `own_terms`'. `notes/ring.md` is the
//! account, with the products counted.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::{RingParts, oriented};

use crate::adjoint::{BlocksAdjoint, SpacesAdjoint};
use crate::fock::exchange_adjoint;
use crate::spaces::{add_overlap, gathered_adjoint};

/// What `r2_ring::ring_term` reads beside the bases.
#[derive(Clone, Copy, Debug)]
pub struct RingPoint<'a> {
    /// Every pair's `r2_ring::parts`.
    pub parts: &'a [RingParts],
    /// Every pair's doubles.
    pub t2: &'a [Vec<f64>],
}

/// The adjoints of every pair's [`RingParts`], each field laid out as the
/// forward's.
#[derive(Clone, Debug)]
pub struct RingAdjoint {
    /// Per pair.
    pub parts: Vec<RingParts>,
}

impl RingAdjoint {
    /// Zeros for `bases`' pairs.
    #[must_use]
    pub fn zeros(bases: &Bases) -> RingAdjoint {
        let parts = |n: usize| RingParts {
            exchange: vec![0.0; n * n],
            d: [vec![0.0; n * n], vec![0.0; n * n]],
        };
        RingAdjoint {
            parts: bases.pair.iter().map(|s| parts(s.len())).collect(),
        }
    }

    /// `self += other`.
    #[debug_requires(eq!(self.parts.len(), other.parts.len()), "both are over the same pairs")]
    pub fn add(&mut self, other: &RingAdjoint) {
        for (x, y) in self.parts.iter_mut().zip(&other.parts) {
            add(&mut x.exchange, 1.0, &y.exchange);
            for (x, y) in x.d.iter_mut().zip(&y.d) {
                add(x, 1.0, y);
            }
        }
    }
}

/// The adjoint of `r2_ring::ring_term` for pair `p`, from its multiplier
/// `r_bar`: every pair's integrals into `out`, the doubles into `t2_bar`,
/// and the overlaps into `spaces_bar` if there is one.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(at.parts.len(), at.t2.len()), "each pair has its parts and doubles")]
#[debug_requires(eq!(t2_bar.len(), at.t2.len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar.len(), at.t2[p].len()), "r_bar is over p's orbitals")]
pub fn ring_term_adjoint(
    bases: &Bases,
    p: usize,
    at: &RingPoint<'_>,
    r_bar: &[f64],
    out: &mut RingAdjoint,
    t2_bar: &mut [Vec<f64>],
    mut spaces_bar: Option<&mut SpacesAdjoint>,
) {
    let n = bases.pair[p].len();
    let [i, j] = bases.pairs[p];
    let turned = transposed(r_bar, (n, n));
    // R = ½ (X + X′ᵀ), X = S D S uᵀ S of each k and X′ its partner.
    let halves = [r_bar, &turned].map(|x| x.iter().map(|x| 0.5 * x).collect::<Vec<_>>());
    // R = ½ Q + Qᵀ + ½ Σ_k M^D u S.
    let mut q_bar = halves[0].clone();
    add(&mut q_bar, 1.0, &turned);
    for &k in &bases.occ[p] {
        let (ik, jk) = (bases.find(i, k), bases.find(j, k));
        if let (Some(ik), Some(jk)) = (ik, jk) {
            for (a, b, y_bar) in [(ik, jk, &halves[0]), (jk, ik, &halves[1])] {
                let spaces = spaces_bar.as_deref_mut();
                linear(bases, p, at, [a, b], y_bar, out, t2_bar, spaces);
            }
        }
        if let Some(jk) = jk {
            let quadratic = Quadratic {
                bases,
                p,
                at,
                k,
                jk,
                bars: [&q_bar, &halves[0]],
            };
            quadratic.adjoint(out, t2_bar, spaces_bar.as_deref_mut());
        }
    }
}

/// A pair and whether its first orbital is the second one asked for.
type Turned = (usize, bool);

/// The linear part of one k, backwards: `y = S^{p,a} D S^{a,b} uᵀ S^{b,p}`,
/// D pair a's integrals and u pair b's doubles, from `y_bar`.
#[expect(clippy::too_many_arguments, reason = "the term's own, one call")]
fn linear(
    bases: &Bases,
    p: usize,
    at: &RingPoint<'_>,
    [(a, flip_a), (b, flip_b)]: [Turned; 2],
    y_bar: &[f64],
    out: &mut RingAdjoint,
    t2_bar: &mut [Vec<f64>],
    mut spaces_bar: Option<&mut SpacesAdjoint>,
) {
    let (na, nb) = (bases.pair[a].len(), bases.pair[b].len());
    let d = &at.parts[a].d[usize::from(flip_a)];
    let u = spin_summed(&oriented(&at.t2[b], flip_b), nb);
    let s = bases.overlap(a, b);
    let ds = matmul(d, (na, na), false, &s, (na, nb), false);
    // x = D S uᵀ, which its own adjoint does not read.
    let x = if spaces_bar.is_some() {
        matmul(&ds, (na, nb), false, &u, (nb, nb), true)
    } else {
        vec![0.0; na * nb]
    };
    let x_bar = gathered_adjoint(bases, p, a, &x, b, y_bar, spaces_bar.as_deref_mut());
    let xu = matmul(&x_bar, (na, nb), false, &u, (nb, nb), false);
    let d_bar = matmul(&xu, (na, nb), false, &s, (na, nb), true);
    add(&mut out.parts[a].d[usize::from(flip_a)], 1.0, &d_bar);
    let u_bar = matmul(&x_bar, (na, nb), true, &ds, (na, nb), false);
    let t_bar = oriented(&spin_summed(&u_bar, nb), flip_b);
    add(&mut t2_bar[b], 1.0, &t_bar);
    if let Some(spaces) = spaces_bar {
        let s_bar = matmul(d, (na, na), true, &xu, (na, nb), false);
        add_overlap(spaces, bases, a, b, &s_bar);
    }
}

/// The quadratic part of one k: `M^C t S₃ᵀ` and `M^D uᵀ S₃ᵀ`, t and u of the
/// pair jk with j first, `S₃ = S^{p,jk}`, and
///
/// `M^C = Σ_l S₁ t_ilᵀ S₂ E S₄ᵀ`, `M^D = Σ_l S₁ u_il S₂ L[E]ᵀ S₄ᵀ`,
///
/// t and u of il with i first, `E = (kc|ld)` in PNO(kl) with k first,
/// `S₁ = S^{p,il}`, `S₂ = S^{il,kl}`, `S₄ = S^{jk,kl}`.
struct Quadratic<'a> {
    bases: &'a Bases,
    p: usize,
    at: &'a RingPoint<'a>,
    k: usize,
    jk: Turned,
    /// The adjoints of the two products above, `n × n`.
    bars: [&'a [f64]; 2],
}

impl Quadratic<'_> {
    fn adjoint(
        &self,
        out: &mut RingAdjoint,
        t2_bar: &mut [Vec<f64>],
        mut spaces_bar: Option<&mut SpacesAdjoint>,
    ) {
        let (bases, p) = (self.bases, self.p);
        let (jk, flip_jk) = self.jk;
        let (n, m) = (bases.pair[p].len(), bases.pair[jk].len());
        let (d, inner) = ((n, m), (m, m));
        // t for M^C and uᵀ for M^D: each M meets its own once.
        let t = oriented(&self.at.t2[jk], flip_jk);
        let right = [t.clone(), transposed(&spin_summed(&t, m), inner)];
        // Ȳ S₃, then M̄ of it.
        let ys = self
            .bars
            .map(|y| transposed(&bases.carried(jk, p, &transposed(y, (n, n)), n), (m, n)));
        let m_bars = [0, 1].map(|x| matmul(&ys[x], d, false, &right[x], inner, true));

        let mut sums = [vec![0.0; n * m], vec![0.0; n * m]];
        for &l in &bases.occ[p] {
            let (il, kl) = (bases.find(bases.pairs[p][0], l), bases.find(self.k, l));
            if let (Some(il), Some(kl)) = (il, kl) {
                let spaces = spaces_bar.as_deref_mut();
                self.one(il, kl, &m_bars, &mut sums, out, t2_bar, spaces);
            }
        }

        let of_t = matmul(&sums[0], d, true, &ys[0], d, false);
        let of_u = matmul(&ys[1], d, true, &sums[1], d, false);
        let mut t_bar = spin_summed(&of_u, m);
        add(&mut t_bar, 1.0, &of_t);
        add(&mut t2_bar[jk], 1.0, &oriented(&t_bar, flip_jk));
        if let Some(spaces) = spaces_bar {
            for x in 0..2 {
                let left = matmul(&sums[x], d, false, &right[x], inner, false);
                let s_bar = matmul(self.bars[x], (n, n), true, &left, d, false);
                add_overlap(spaces, bases, p, jk, &s_bar);
            }
        }
    }

    /// One l: its share of `[M^C, M^D]` into `sums`, and from their adjoints
    /// `m_bars` everything of il and kl.
    #[expect(clippy::too_many_arguments, reason = "the nest's body, one call")]
    fn one(
        &self,
        (il, flip_il): Turned,
        (kl, flip_kl): Turned,
        m_bars: &[Vec<f64>; 2],
        sums: &mut [Vec<f64>; 2],
        out: &mut RingAdjoint,
        t2_bar: &mut [Vec<f64>],
        mut spaces_bar: Option<&mut SpacesAdjoint>,
    ) {
        let (bases, p, jk) = (self.bases, self.p, self.jk.0);
        let [n, m, ni, nk] = [p, jk, il, kl].map(|p| bases.pair[p].len());
        let (di, dk, ds) = ((ni, ni), (nk, nk), (ni, nk));
        let t = oriented(&self.at.t2[il], flip_il);
        let e = oriented(&self.at.parts[kl].exchange, flip_kl);
        // Each half is x = a S₂ b: tᵀ and E, u and L[E]ᵀ.
        let left = [transposed(&t, di), spin_summed(&t, ni)];
        let right = [e.clone(), transposed(&spin_summed(&e, nk), dk)];
        let s = bases.overlap(il, kl);
        let mut bars = Vec::with_capacity(2);
        for half in 0..2 {
            let (a, b) = (&left[half], &right[half]);
            let sb = matmul(&s, ds, false, b, dk, false);
            let x = matmul(a, di, false, &sb, ds, false);
            // M += (S₁ x) S₄ᵀ.
            let sx = bases.carried(p, il, &x, nk);
            let up = bases.carried(jk, kl, &transposed(&sx, (n, nk)), n);
            add(&mut sums[half], 1.0, &transposed(&up, (m, n)));
            // x̄ = S₁ᵀ (M̄ S₄).
            let m_bar = &m_bars[half];
            let down = bases.carried(kl, jk, &transposed(m_bar, (n, m)), n);
            let ms = transposed(&down, (nk, n));
            let x_bar = bases.carried(il, p, &ms, nk);

            let a_bar = matmul(&x_bar, ds, false, &sb, ds, true);
            let sa = matmul(a, di, false, &s, ds, false);
            let b_bar = matmul(&sa, ds, true, &x_bar, ds, false);
            if let Some(spaces) = spaces_bar.as_deref_mut() {
                let xb = matmul(&x_bar, ds, false, b, dk, true);
                let s_bar = matmul(a, di, true, &xb, ds, false);
                add_overlap(spaces, bases, il, kl, &s_bar);
                let s_bar = matmul(&ms, (n, nk), false, &x, ds, true);
                add_overlap(spaces, bases, p, il, &s_bar);
                let s_bar = matmul(m_bar, (n, m), true, &sx, (n, nk), false);
                add_overlap(spaces, bases, jk, kl, &s_bar);
            }
            bars.push((a_bar, b_bar));
        }
        let mut t_bar = transposed(&bars[0].0, di);
        add(&mut t_bar, 1.0, &spin_summed(&bars[1].0, ni));
        add(&mut t2_bar[il], 1.0, &oriented(&t_bar, flip_il));
        let mut e_bar = spin_summed(&transposed(&bars[1].1, dk), nk);
        add(&mut e_bar, 1.0, &bars[0].1);
        let to = &mut out.parts[kl].exchange;
        add(to, 1.0, &oriented(&e_bar, flip_kl));
    }
}

/// The adjoint of `r2_ring::parts`, from `bar`, the pair's in
/// [`RingAdjoint`], added to `blocks_bar`: of `D⁰_e = 2 v_eᵀ B_k` to `B̃̄_ae`
/// and `B̄_kc`, and of `(ia|jb)` to `B̄_kc`. The latter is left alone when
/// `with_ov` is false, as `fock::PairOut` has it.
#[debug_requires(eq!(bar.exchange.len(), blocks.n * blocks.n), "bar is the pair's")]
pub fn parts_adjoint(
    blocks: &PairBlocks,
    bar: &RingParts,
    blocks_bar: &mut BlocksAdjoint,
    with_ov: bool,
) {
    let (naux, n) = (blocks.naux(), blocks.n);
    let (d, square, size) = ((naux, n), (n, n), naux * n);
    for (e, d_bar) in bar.d.iter().enumerate() {
        let k = blocks.ends[1 - e];
        let of_vo = matmul(blocks.ov_of(k), d, false, d_bar, square, true);
        add(&mut blocks_bar.vo[size * e..][..size], 2.0, &of_vo);
        if with_ov {
            let v = &blocks.vo[size * e..][..size];
            let of_ov = matmul(v, d, false, d_bar, square, false);
            add(&mut blocks_bar.ov[size * k..][..size], 2.0, &of_ov);
        }
    }
    if with_ov {
        exchange_adjoint(blocks, &bar.exchange, blocks_bar);
    }
}
