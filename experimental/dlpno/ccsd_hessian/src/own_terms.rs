//! The two terms a strong pair makes from its own dressed blocks to first
//! order, both ways (#6582; `../README.md`, "The CCSD Hessian", "The residual
//! to first order, both ways"):
//!
//! - [`ladder_tangent`], of `r2_ladder::ladder_term`, and
//!   [`exchange_part_tangent`], of `r2_ring::exchange_part`;
//! - [`ladder_adjoint_tangent`] and [`exchange_part_adjoint_tangent`], of
//!   `fb_dlpno_ccsd_gradient::own_terms`' two.
//!
//! **An argument that moves is a pair, `x` and `x^v`**, here and in `fock`,
//! `singles` and `dress`: `[x, x_v]`, or `(x, x_v)` where the tangent has the
//! layout but not the type, a `PairBlocks`' being a [`BlocksAdjoint`]. The
//! [`Bases`] go with their overlaps' tangent, `None` for overlaps held still:
//! the part in the amplitudes, the solve's `J x`. The rest of a signature is
//! the differentiated function's, and what it added into, its tangent adds
//! into.
//!
//! `notes/own_terms.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::swapped;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::oriented;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::spaces::add_overlap;

/// `(a b)^v = a^v b + a b^v`, `op`s and dimensions as [`matmul`]'s.
pub(crate) fn product_v(
    a: [&[f64]; 2],
    a_dims: (usize, usize),
    transpose_a: bool,
    b: [&[f64]; 2],
    b_dims: (usize, usize),
    transpose_b: bool,
) -> Vec<f64> {
    let of = |a, b| matmul(a, a_dims, transpose_a, b, b_dims, transpose_b);
    let mut out = of(a[1], b[0]);
    add(&mut out, 1.0, &of(a[0], b[1]));
    out
}

/// `a b` and [`product_v`]: a factor of a longer product with its tangent.
pub(crate) fn product(
    a: [&[f64]; 2],
    a_dims: (usize, usize),
    transpose_a: bool,
    b: [&[f64]; 2],
    b_dims: (usize, usize),
    transpose_b: bool,
) -> [Vec<f64>; 2] {
    [
        matmul(a[0], a_dims, transpose_a, b[0], b_dims, transpose_b),
        product_v(a, a_dims, transpose_a, b, b_dims, transpose_b),
    ]
}

/// The two of a factor, borrowed.
pub(crate) fn both(x: &[Vec<f64>; 2]) -> [&[f64]; 2] {
    x.each_ref().map(Vec::as_slice)
}

/// `S^{p,q,v}`, `n_p × n_q`, from the stored overlaps' tangent; `None` for a
/// space with itself, whose overlap is the identity at every geometry.
fn overlap_tangent(bases: &Bases, s_v: &SpacesAdjoint, p: usize, q: usize) -> Option<Vec<f64>> {
    let s = (p != q).then(|| &s_v.pair_pair[&(p.min(q), p.max(q))])?;
    Some(if p < q {
        s.clone()
    } else {
        transposed(s, (bases.pair[q].len(), bases.pair[p].len()))
    })
}

/// The tangent of [`Bases::sandwiched`], `y = S x Sᵀ` with `S = S^{p,q}`:
/// `y^v = S x^v Sᵀ + S^v x Sᵀ + S x S^vᵀ`.
pub(crate) fn sandwiched_tangent(
    (bases, s_v): (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    q: usize,
    x: [&[f64]; 2],
) -> Vec<f64> {
    let (n, m) = (bases.pair[p].len(), bases.pair[q].len());
    let mut out = bases.sandwiched(p, q, x[1]);
    if let Some(s_v) = s_v.and_then(|s_v| overlap_tangent(bases, s_v, p, q)) {
        let right = bases.carried(p, q, &transposed(x[0], (m, m)), m);
        add(
            &mut out,
            1.0,
            &matmul(&s_v, (n, m), false, &right, (n, m), true),
        );
        let left = bases.carried(p, q, x[0], m);
        add(
            &mut out,
            1.0,
            &matmul(&left, (n, m), false, &s_v, (n, m), true),
        );
    }
    out
}

/// The tangent of `spaces::sandwiched_adjoint`: `x̄^v`, `x̄ = Sᵀ ȳ S`, is
/// returned, and `S̄^v = (ȳ S xᵀ + ȳᵀ S x)^v` added to `out`.
pub(crate) fn sandwiched_adjoint_tangent(
    (bases, s_v): (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    q: usize,
    x: [&[f64]; 2],
    y_bar: [&[f64]; 2],
    out: Option<&mut SpacesAdjoint>,
) -> Vec<f64> {
    if let Some(out) = out.filter(|_| p != q) {
        let (n, m) = (bases.pair[p].len(), bases.pair[q].len());
        let s_v = s_v.and_then(|s_v| overlap_tangent(bases, s_v, p, q));
        for transpose in [false, true] {
            // S xᵀ, then S x.
            let x = x.map(|x| oriented(x, !transpose));
            let mut sx = x.each_ref().map(|x| bases.carried(p, q, x, m));
            if let Some(s_v) = &s_v {
                let moved = matmul(s_v, (n, m), false, &x[0], (m, m), false);
                add(&mut sx[1], 1.0, &moved);
            }
            let s_bar_v = product_v(y_bar, (n, n), transpose, both(&sx), (n, m), false);
            add_overlap(out, bases, p, q, &s_bar_v);
        }
    }
    sandwiched_tangent((bases, s_v), q, p, y_bar)
}

/// Whether `tangent` has the shapes of `blocks`.
pub(crate) fn blocks_agree((blocks, tangent): (&PairBlocks, &BlocksAdjoint)) -> bool {
    [
        (&blocks.ov, &tangent.ov),
        (&blocks.oo, &tangent.oo),
        (&blocks.eo, &tangent.eo),
        (&blocks.vv, &tangent.vv),
        (&blocks.vo, &tangent.vo),
    ]
    .iter()
    .all(|(x, x_v)| x.len() == x_v.len())
}

/// The tangent of `r2_ladder::ladder_term`, `R = Σ_K B^K t B^Kᵀ`:
/// `R^v = Σ_K (Y^{K,v} B^Kᵀ + Y^K B^{K,v}ᵀ)`, `Y = B t`.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[must_use]
pub fn ladder_tangent(blocks: (&PairBlocks, &BlocksAdjoint), t: [&[f64]; 2]) -> Vec<f64> {
    let (naux, n) = (blocks.0.naux(), blocks.0.n);
    let d = (naux * n, n);
    let b = [&blocks.0.vv[..], &blocks.1.vv];
    let y = product(b, d, false, t, (n, n), false).map(|y| swapped(&y, naux, n));
    let b = b.map(|b| swapped(b, naux, n));
    product_v(both(&y), d, true, both(&b), d, false)
}

/// The tangent of `own_terms::ladder_adjoint`: `t̄^v`, `t̄ = Σ_K B^Kᵀ Λ B^K`,
/// is returned, and `B̄^v`, `B̄ = Λ B tᵀ + Λᵀ B t`, added to
/// `blocks_bar.vv`.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[debug_requires(eq!(r_bar[0].len(), t[0].len()), "r_bar is t's shape")]
#[debug_requires(eq!(r_bar[1].len(), t[0].len()), "r_bar_v is t's shape")]
#[must_use]
pub fn ladder_adjoint_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    t: [&[f64]; 2],
    r_bar: [&[f64]; 2],
    blocks_bar: Option<&mut BlocksAdjoint>,
) -> Vec<f64> {
    let (naux, n) = (blocks.0.naux(), blocks.0.n);
    let (d, square) = ((naux * n, n), (n, n));
    let b = [&blocks.0.vv[..], &blocks.1.vv];
    // Ȳ = Λ B at [(K, a), d].
    let turned = b.map(|b| swapped(b, naux, n));
    let y_bar = product(both(&turned), d, false, r_bar, square, true);
    let y_bar = y_bar.map(|y| swapped(&y, naux, n));
    if let Some(bar) = blocks_bar {
        let first = product_v(both(&y_bar), d, false, t, square, true);
        add(&mut bar.vv, 1.0, &first);
        let y = product(b, d, false, t, square, false).map(|y| swapped(&y, naux, n));
        let second = product_v(both(&y), d, false, r_bar, square, false);
        add(&mut bar.vv, 1.0, &swapped(&second, naux, n));
    }
    product_v(b, d, true, both(&y_bar), d, false)
}

/// Per end e of the pair, `(k e|ac)~` at `a + n (c + n k)`, and its tangent.
fn coulomb_blocks(blocks: (&PairBlocks, &BlocksAdjoint)) -> [[Vec<f64>; 2]; 2] {
    let (naux, n, no) = (blocks.0.naux(), blocks.0.n, blocks.0.occ.len());
    [0, 1].map(|e| {
        let oo = [&blocks.0.oo, &blocks.1.oo].map(|oo| &oo[naux * no * e..][..naux * no]);
        let vv = [&blocks.0.vv[..], &blocks.1.vv];
        product(vv, (naux, n * n), true, oo, (naux, no), false)
    })
}

/// Per end e, the pair ek of each k of the pair's list, if kept, and whether
/// e is its second orbital.
type Kept = [Vec<Option<(usize, bool)>>; 2];

/// Per end e, `t_ek^xy` carried into p's space, at `[(x, y), k]`, and its
/// tangent; zero for a pair that is not kept.
fn carried_doubles(
    bases: (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    kept: &Kept,
    t2: [&[Vec<f64>]; 2],
) -> [[Vec<f64>; 2]; 2] {
    let block = bases.0.pair[p].len().pow(2);
    kept.each_ref().map(|kept| {
        let mut out = [(); 2].map(|()| vec![0.0; block * kept.len()]);
        for (at, k) in kept.iter().enumerate() {
            if let &Some((q, flip)) = k {
                let t = t2.map(|t2| &t2[q][..]);
                let carried = [
                    bases.0.sandwiched(p, q, t[0]),
                    sandwiched_tangent(bases, p, q, t),
                ];
                for (out, t) in out.iter_mut().zip(&carried) {
                    out[block * at..][..block].copy_from_slice(&oriented(t, flip));
                }
            }
        }
        out
    })
}

fn kept_pairs(bases: &Bases, blocks: &PairBlocks) -> Kept {
    blocks
        .pair
        .map(|e| blocks.occ.iter().map(|&k| bases.find(e, k)).collect())
}

/// `x[(a, b), k]` with a and b exchanged at each k, `n` of each.
fn exchanged(x: &[f64], n: usize) -> Vec<f64> {
    x.chunks_exact((n * n).max(1))
        .flat_map(|x| transposed(x, (n, n)))
        .collect()
}

/// The tangent of `r2_ring::exchange_part` for pair `p`: with
/// `I^e = (k e|ac)~` and `T^e` the carried `t_ek`,
///
/// `R = h⁰ + (h¹)ᵀ`, `h^{e,v} = −(I^e T^fᵀ + I^f T^e′ᵀ)^v`,
///
/// f the other end, T′ with its two orbitals exchanged.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(t2[0].len(), bases.0.pairs.len()), "each pair has its doubles")]
#[debug_requires(eq!(t2[1].len(), t2[0].len()), "each pair has its doubles' tangent")]
#[must_use]
pub fn exchange_part_tangent(
    bases: (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    blocks: (&PairBlocks, &BlocksAdjoint),
    t2: [&[Vec<f64>]; 2],
) -> Vec<f64> {
    let (n, no) = (blocks.0.n, blocks.0.occ.len());
    let d = (n, n * no);
    let carried = carried_doubles(bases, p, &kept_pairs(bases.0, blocks.0), t2);
    let coulomb = coulomb_blocks(blocks);
    let half = |e: usize| -> Vec<f64> {
        let f = 1 - e;
        let turned = carried[e].each_ref().map(|t| exchanged(t, n));
        let mut out = product_v(both(&coulomb[e]), d, false, both(&carried[f]), d, true);
        let second = product_v(both(&coulomb[f]), d, false, both(&turned), d, true);
        add(&mut out, 1.0, &second);
        out
    };
    let mut out = transposed(&half(1), (n, n));
    add(&mut out, 1.0, &half(0));
    out.iter_mut().for_each(|x| *x = -*x);
    out
}

/// The tangent of `own_terms::exchange_part_adjoint` for pair `p`: every
/// `t̄_ek^v` added to `t2_bar`, and to `out` `B̄_oo^v` and `B̄_vv^v`, and the
/// carries' overlaps' where there is a second.
///
/// With `Λ⁰ = Λ`, `Λ¹ = Λᵀ`: `T̄^f = −Λ^eᵀ I^e` and `T̄^e′ = −Λ^eᵀ I^f`,
/// `Ī^e = −Λ^e T^f` and `Ī^f = −Λ^e T^e′`, each a product of two that move.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(t2[0].len(), bases.0.pairs.len()), "each pair has its doubles")]
#[debug_requires(eq!(t2[1].len(), t2[0].len()), "each pair has its doubles' tangent")]
#[debug_requires(eq!(t2_bar.len(), t2[0].len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar[0].len(), blocks.0.n * blocks.0.n), "r_bar is over p's orbitals")]
#[debug_requires(eq!(r_bar[1].len(), r_bar[0].len()), "r_bar_v has r_bar's shape")]
pub fn exchange_part_adjoint_tangent(
    bases: (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    blocks: (&PairBlocks, &BlocksAdjoint),
    t2: [&[Vec<f64>]; 2],
    r_bar: [&[f64]; 2],
    t2_bar: &mut [Vec<f64>],
    out: Option<(&mut BlocksAdjoint, Option<&mut SpacesAdjoint>)>,
) {
    let (naux, n, no) = (blocks.0.naux(), blocks.0.n, blocks.0.occ.len());
    let (blocks_bar, spaces_bar) = out.unzip();
    let mut spaces_bar = spaces_bar.flatten();
    let (block, square, d) = (n * n, (n, n), (n, n * no));
    let coulomb = coulomb_blocks(blocks);
    let kept = kept_pairs(bases.0, blocks.0);
    let r_bars = [false, true].map(|flip| r_bar.map(|r| oriented(r, flip)));

    // Per end, T̄ and T̄^v: the overlaps' tangent reads both.
    let mut t_bars = [(); 2].map(|()| [(); 2].map(|()| vec![0.0; block * no]));
    for (e, r_bar) in r_bars.iter().enumerate() {
        let f = 1 - e;
        let back = |i: usize| product(both(r_bar), square, true, both(&coulomb[i]), d, false);
        for (to, x) in t_bars[f].iter_mut().zip(back(e)) {
            add(to, -1.0, &x);
        }
        for (to, x) in t_bars[e].iter_mut().zip(back(f)) {
            add(to, -1.0, &exchanged(&x, n));
        }
    }
    if let Some(bar) = blocks_bar {
        let carried = carried_doubles(bases, p, &kept, t2);
        let mut i_bars = [(); 2].map(|()| [(); 2].map(|()| vec![0.0; block * no]));
        for (e, r_bar) in r_bars.iter().enumerate() {
            let f = 1 - e;
            let turned = carried[e].each_ref().map(|t| exchanged(t, n));
            for (i, t) in [(e, &carried[f]), (f, &turned)] {
                let with = product(both(r_bar), square, false, both(t), d, false);
                for (to, x) in i_bars[i].iter_mut().zip(&with) {
                    add(to, -1.0, x);
                }
            }
        }
        for (e, i_bar) in i_bars.iter().enumerate() {
            let (range, di) = (naux * no * e..naux * no * (e + 1), (block, no));
            let oo = [&blocks.0.oo, &blocks.1.oo].map(|oo| &oo[range.clone()]);
            let vv = [&blocks.0.vv[..], &blocks.1.vv];
            let of_vv = product_v(oo, (naux, no), false, both(i_bar), di, true);
            add(&mut bar.vv, 1.0, &of_vv);
            let of_oo = product_v(vv, (naux, block), false, both(i_bar), di, false);
            add(&mut bar.oo[range], 1.0, &of_oo);
        }
    }
    for (kept, t_bar) in kept.iter().zip(&t_bars) {
        for (at, k) in kept.iter().enumerate() {
            if let &Some((q, flip)) = k {
                let y_bar = t_bar
                    .each_ref()
                    .map(|t| oriented(&t[block * at..][..block], flip));
                let (t, to) = (t2.map(|t2| &t2[q][..]), spaces_bar.as_deref_mut());
                let back = sandwiched_adjoint_tangent(bases, p, q, t, both(&y_bar), to);
                add(&mut t2_bar[q], 1.0, &back);
            }
        }
    }
}
