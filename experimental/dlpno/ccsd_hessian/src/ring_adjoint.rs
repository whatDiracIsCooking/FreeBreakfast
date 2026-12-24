//! The tangent of the ring terms backwards (#6585; `../README.md`, "The CCSD
//! Hessian", "The residual to first order, both ways"): the derivatives
//! along v of `fb_dlpno_ccsd_gradient::ring`'s two steps.
//!
//! - [`ring_term_adjoint_tangent`], of `ring_term_adjoint`, in the
//!   multiplier, every pair's integrals and doubles and the overlaps, any
//!   of them still;
//! - [`parts_adjoint_tangent`], of `parts_adjoint`.
//!
//! Both add to the gradient's own containers, the derivatives alone.
//! `notes/ring_adjoint.md` is the account, with the products counted.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::linalg::{add, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::{RingParts, oriented};
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::ring::{RingAdjoint, RingPoint, parts_adjoint};

use crate::ring::{Path, RingDirection, Turned};
use crate::spaces::{Moving, MovingBases};

/// The derivative of what `ring_term_adjoint` adds for pair `p` at `at`
/// along `at_v`, `r_bar` being Λ with its derivative: `(D̄⁰)^v` and `Ē^v` of
/// every pair's integrals into `out_v`, `t̄^v` into `t2_bar_v`, and the
/// overlaps' `S̄^v` into `spaces_bar_v` if there is one.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[expect(clippy::too_many_arguments, reason = "the original's and a direction")]
#[debug_requires(eq!(at.parts.len(), at.t2.len()), "each pair has its parts and doubles")]
#[debug_requires(at_v.parts.is_none_or(|x| eq!(x.len(), at.parts.len())), "each pair has its parts' derivative")]
#[debug_requires(at_v.t2.is_none_or(|x| eq!(x.len(), at.t2.len())), "each pair has its doubles' derivative")]
#[debug_requires(eq!(t2_bar_v.len(), at.t2.len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar.x.len(), at.t2[p].len()), "r_bar is over p's orbitals")]
pub fn ring_term_adjoint_tangent(
    bases: &Bases,
    p: usize,
    at: &RingPoint<'_>,
    at_v: &RingDirection<'_>,
    r_bar: &Moving,
    out_v: &mut RingAdjoint,
    t2_bar_v: &mut [Vec<f64>],
    spaces_bar_v: Option<&mut SpacesAdjoint>,
) {
    let n = bases.pair[p].len();
    let [i, j] = bases.pairs[p];
    let nest = Nest {
        bases: MovingBases {
            bases,
            spaces_v: at_v.spaces,
        },
        path: Path { at, at_v },
        p,
    };
    let mut out = Sums {
        parts: out_v,
        t2: t2_bar_v,
        spaces: spaces_bar_v,
    };
    let turned = r_bar.transposed((n, n));
    // R = ½ (X + X′ᵀ), X = S D S uᵀ S of each k and X′ its partner.
    let halves = [r_bar, &turned].map(|x| x.map(|x| x.iter().map(|x| 0.5 * x).collect()));
    // R = ½ Q + Qᵀ + ½ Σ_k M^D u S.
    let mut q_bar = halves[0].clone();
    q_bar.add(1.0, &turned);
    for &k in &bases.occ[p] {
        let (ik, jk) = (bases.find(i, k), bases.find(j, k));
        if let (Some(ik), Some(jk)) = (ik, jk) {
            nest.linear(ik, jk, &halves[0], &mut out);
            nest.linear(jk, ik, &halves[1], &mut out);
        }
        if let Some(jk) = jk {
            nest.quadratic(k, jk, [&q_bar, &halves[0]], &mut out);
        }
    }
}

/// Where every step adds its derivatives.
struct Sums<'a> {
    parts: &'a mut RingAdjoint,
    t2: &'a mut [Vec<f64>],
    spaces: Option<&'a mut SpacesAdjoint>,
}

/// Pair p's nest over k and l.
struct Nest<'a> {
    bases: MovingBases<'a>,
    path: Path<'a>,
    p: usize,
}

impl Nest<'_> {
    fn size(&self, p: usize) -> usize {
        self.bases.bases.pair[p].len()
    }

    /// The linear part of one k: `y = S^{p,a} D S^{a,b} uᵀ S^{b,p}`, D pair
    /// a's integrals and u pair b's doubles, from `y_bar`.
    fn linear(&self, a: Turned, b: Turned, y_bar: &Moving, out: &mut Sums<'_>) {
        let (na, nb) = (self.size(a.0), self.size(b.0));
        let (da, db, ds) = ((na, na), (nb, nb), (na, nb));
        let d = self.path.direct(a);
        let u = self.path.doubles(b).map(|t| spin_summed(t, nb));
        let s = self.bases.overlap(a.0, b.0);
        let d_s = d.times(da, false, &s, ds, false);
        // x = D S uᵀ, which its own adjoint does not read.
        let x = if out.spaces.is_some() {
            d_s.times(ds, false, &u, db, true)
        } else {
            Moving::new(&vec![0.0; na * nb], None)
        };
        let spaces = out.spaces.as_deref_mut();
        let x_bar = self
            .bases
            .gathered_adjoint(self.p, a.0, &x, b.0, y_bar, spaces);
        let xu = x_bar.times(ds, false, &u, db, false);
        if let Some(d_bar) = xu.times_tangent(ds, false, &s, ds, true) {
            add(&mut out.parts.parts[a.0].d[usize::from(a.1)], 1.0, &d_bar);
        }
        if let Some(u_bar) = x_bar.times_tangent(ds, true, &d_s, ds, false) {
            let t_bar = oriented(&spin_summed(&u_bar, nb), b.1);
            add(&mut out.t2[b.0], 1.0, &t_bar);
        }
        if let Some(spaces) = out.spaces.as_deref_mut() {
            let s_bar = d.times_tangent(da, true, &xu, ds, false);
            self.bases.add_overlap(spaces, a.0, b.0, s_bar.as_deref());
        }
    }

    /// The quadratic part of one k: `M^C t S₃ᵀ` and `M^D uᵀ S₃ᵀ`, t and u of
    /// the pair jk with j first, `S₃ = S^{p,jk}`, from their adjoints `y_bars`.
    /// With
    ///
    /// `M^C = Σ_l S₁ t_ilᵀ S₂ E S₄ᵀ`, `M^D = Σ_l S₁ u_il S₂ L[E]ᵀ S₄ᵀ`,
    ///
    /// `M̄` is made with its derivative before the sum over l, M and its
    /// within it, and `t̄_jk` and `S̄₃` from both after.
    fn quadratic(&self, k: usize, jk: Turned, y_bars: [&Moving; 2], out: &mut Sums<'_>) {
        let (bases, p) = (self.bases.bases, self.p);
        let (n, m) = (self.size(p), self.size(jk.0));
        let (d, inner, square) = ((n, m), (m, m), (n, n));
        // t for M^C and uᵀ for M^D.
        let t = self.path.doubles(jk);
        let right = [t.clone(), t.map(|t| transposed(&spin_summed(t, m), inner))];
        // Ȳ S₃, then M̄ of it.
        let ys = y_bars.map(|y| {
            let y = self.bases.carried(jk.0, p, &y.transposed(square), n);
            y.transposed((m, n))
        });
        let m_bars = [0, 1].map(|x| ys[x].times(d, false, &right[x], inner, true));

        let mut sums = [0, 1].map(|_| Moving::new(&vec![0.0; n * m], None));
        for &l in &bases.occ[p] {
            if let (Some(il), Some(kl)) = (bases.find(bases.pairs[p][0], l), bases.find(k, l)) {
                self.one(jk.0, il, kl, &m_bars, &mut sums, out);
            }
        }

        let mut t_bar = vec![0.0; m * m];
        if let Some(of_t) = sums[0].times_tangent(d, true, &ys[0], d, false) {
            add(&mut t_bar, 1.0, &of_t);
        }
        if let Some(of_u) = ys[1].times_tangent(d, true, &sums[1], d, false) {
            add(&mut t_bar, 1.0, &spin_summed(&of_u, m));
        }
        add(&mut out.t2[jk.0], 1.0, &oriented(&t_bar, jk.1));
        if let Some(spaces) = out.spaces.as_deref_mut() {
            for x in 0..2 {
                let left = sums[x].times(d, false, &right[x], inner, false);
                let s_bar = y_bars[x].times_tangent(square, true, &left, d, false);
                self.bases.add_overlap(spaces, p, jk.0, s_bar.as_deref());
            }
        }
    }

    /// One l: its share of `[M^C, M^D]`, moving, into `sums`, and from their
    /// adjoints `m_bars` the derivatives of everything of il and kl.
    fn one(
        &self,
        jk: usize,
        il: Turned,
        kl: Turned,
        m_bars: &[Moving; 2],
        sums: &mut [Moving; 2],
        out: &mut Sums<'_>,
    ) {
        let (bases, p) = (&self.bases, self.p);
        let [n, m, ni, nk] = [p, jk, il.0, kl.0].map(|p| self.size(p));
        let (di, dk, ds) = ((ni, ni), (nk, nk), (ni, nk));
        let (t, e) = (self.path.doubles(il), self.path.exchange(kl));
        let s = bases.overlap(il.0, kl.0);
        let mut t_bar = vec![0.0; ni * ni];
        let mut e_bar = vec![0.0; nk * nk];
        for half in 0..2 {
            // Each half is x = a S₂ b: tᵀ and E, u and L[E]ᵀ.
            let (a, b) = if half == 0 {
                (t.transposed(di), e.clone())
            } else {
                (
                    t.map(|t| spin_summed(t, ni)),
                    e.map(|e| transposed(&spin_summed(e, nk), dk)),
                )
            };
            let sb = s.times(ds, false, &b, dk, false);
            let x = a.times(di, false, &sb, ds, false);
            // M += (S₁ x) S₄ᵀ.
            let sx = bases.carried(p, il.0, &x, nk);
            let up = bases.carried(jk, kl.0, &sx.transposed((n, nk)), n);
            sums[half].add(1.0, &up.transposed((m, n)));
            // x̄ = S₁ᵀ (M̄ S₄).
            let m_bar = &m_bars[half];
            let down = bases.carried(kl.0, jk, &m_bar.transposed((n, m)), n);
            let ms = down.transposed((nk, n));
            let x_bar = bases.carried(il.0, p, &ms, nk);

            if let Some(a_bar) = x_bar.times_tangent(ds, false, &sb, ds, true) {
                let of_a = if half == 0 {
                    transposed(&a_bar, di)
                } else {
                    spin_summed(&a_bar, ni)
                };
                add(&mut t_bar, 1.0, &of_a);
            }
            let sa = a.times(di, false, &s, ds, false);
            if let Some(b_bar) = sa.times_tangent(ds, true, &x_bar, ds, false) {
                let of_b = if half == 0 {
                    b_bar
                } else {
                    spin_summed(&transposed(&b_bar, dk), nk)
                };
                add(&mut e_bar, 1.0, &of_b);
            }
            if let Some(spaces) = out.spaces.as_deref_mut() {
                let xb = x_bar.times(ds, false, &b, dk, true);
                let s_bar = a.times_tangent(di, true, &xb, ds, false);
                bases.add_overlap(spaces, il.0, kl.0, s_bar.as_deref());
                let s_bar = ms.times_tangent((n, nk), false, &x, ds, true);
                bases.add_overlap(spaces, p, il.0, s_bar.as_deref());
                let s_bar = m_bar.times_tangent((n, m), true, &sx, (n, nk), false);
                bases.add_overlap(spaces, jk, kl.0, s_bar.as_deref());
            }
        }
        add(&mut out.t2[il.0], 1.0, &oriented(&t_bar, il.1));
        let to = &mut out.parts.parts[kl.0].exchange;
        add(to, 1.0, &oriented(&e_bar, kl.1));
    }
}

/// The derivative of what `parts_adjoint(blocks, bar, .., with_ov)` adds,
/// into `blocks_bar_v`: `blocks_v` is the dressed blocks' derivative and `bar`
/// is `[x̄, x̄^v]`, the pair's in [`RingAdjoint`]s. The function is linear in
/// the blocks and in x̄.
#[debug_requires(eq!(blocks_v.ov.len(), blocks.ov.len()), "blocks_v is the blocks'")]
pub fn parts_adjoint_tangent(
    blocks: &PairBlocks,
    blocks_v: &PairBlocks,
    bar: [&RingParts; 2],
    blocks_bar_v: &mut BlocksAdjoint,
    with_ov: bool,
) {
    parts_adjoint(blocks, bar[1], blocks_bar_v, with_ov);
    parts_adjoint(blocks_v, bar[0], blocks_bar_v, with_ov);
}
