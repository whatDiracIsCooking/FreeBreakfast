//! The two terms a strong pair makes from its own dressed blocks, backwards
//! (#6207; `../README.md`, "The CCSD gradient", "The residual backwards"):
//!
//! - [`ladder_adjoint`], of `r2_ladder::ladder_term`;
//! - [`exchange_part_adjoint`], of `r2_ring::exchange_part`.
//!
//! Each takes the term's multiplier `Λ` as `r_bar` and gives the doubles'
//! adjoint, and with somewhere to put them the dressed blocks' and, apart,
//! the overlaps'; the doubles' does not depend on it, to the bit. The Λ
//! iterations need the blocks', for `t̄_1` through the dressing, and not the
//! overlaps'.
//!
//! `notes/own_terms.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::swapped;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::oriented;

use crate::adjoint::{BlocksAdjoint, SpacesAdjoint};
use crate::spaces::sandwiched_adjoint;

/// The adjoint of `r2_ladder::ladder_term`, `R = Σ_K B^K t B^Kᵀ` with `B^K`
/// the dressed `B̃^K_ac`: `t̄ = Σ_K B^Kᵀ Λ B^K` is returned, and
/// `B̄^K = Λ B^K tᵀ + Λᵀ B^K t` added to `blocks_bar.vv`.
#[debug_requires(eq!(t.len(), blocks.n * blocks.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(r_bar.len(), t.len()), "r_bar is t's shape")]
#[must_use]
pub fn ladder_adjoint(
    blocks: &PairBlocks,
    t: &[f64],
    r_bar: &[f64],
    blocks_bar: Option<&mut BlocksAdjoint>,
) -> Vec<f64> {
    let (naux, n) = (blocks.naux(), blocks.n);
    let (d, square) = ((naux * n, n), (n, n));
    // Ȳ^K_ad = Σ_b Λ_ab B^K_bd, of the forward's Y = B t, at [(K, a), d].
    let y_bar = {
        let b = swapped(&blocks.vv, naux, n);
        swapped(&matmul(&b, d, false, r_bar, square, true), naux, n)
    };
    if let Some(bar) = blocks_bar {
        add(&mut bar.vv, 1.0, &matmul(&y_bar, d, false, t, square, true));
        // Σ_a Λ_ab Y^K_ad.
        let y = swapped(&matmul(&blocks.vv, d, false, t, square, false), naux, n);
        let second = matmul(&y, d, false, r_bar, square, false);
        add(&mut bar.vv, 1.0, &swapped(&second, naux, n));
    }
    matmul(&blocks.vv, d, true, &y_bar, d, false)
}

/// The adjoint of `r2_ring::exchange_part` for pair `p`: every `t̄_ek` it
/// carries into p's space, added to `t2_bar`, and to `out` `B̄_oo` and
/// `B̄_vv`, and the carries' overlaps' where there is a second.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(t2.len(), bases.pairs.len()), "each pair has its doubles")]
#[debug_requires(eq!(t2_bar.len(), t2.len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar.len(), blocks.n * blocks.n), "r_bar is over p's orbitals")]
pub fn exchange_part_adjoint(
    bases: &Bases,
    p: usize,
    blocks: &PairBlocks,
    t2: &[Vec<f64>],
    r_bar: &[f64],
    t2_bar: &mut [Vec<f64>],
    out: Option<(&mut BlocksAdjoint, Option<&mut SpacesAdjoint>)>,
) {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (blocks_bar, spaces_bar) = out.unzip();
    let mut spaces_bar = spaces_bar.flatten();
    let (block, square, d) = (n * n, (n, n), (n, n * no));
    let oo = |e: usize| naux * no * e..naux * no * (e + 1);
    // (k e|ac)~ at a + n (c + n k), as the forward has it.
    let coulomb = [0, 1].map(|e| {
        let oo = &blocks.oo[oo(e)];
        matmul(&blocks.vv, (naux, n * n), true, oo, (naux, no), false)
    });
    // The pair q = ek of each end e and each k, if kept, and its turn.
    let kept = blocks
        .pair
        .map(|e| -> Vec<_> { blocks.occ.iter().map(|&k| bases.find(e, k)).collect() });
    // R = h⁰ + (h¹)ᵀ, h^e = −I^e T^fᵀ − I^f (T^e)′ᵀ: T^e the t_ek^xy at
    // [x, (y, k)], and T′ with x and y exchanged.
    let r_bars = [r_bar.to_vec(), transposed(r_bar, square)];
    let mut t_bars = [vec![0.0; block * no], vec![0.0; block * no]];
    for (e, r_bar) in r_bars.iter().enumerate() {
        let f = 1 - e;
        let back = |i: usize| matmul(r_bar, square, true, &coulomb[i], d, false);
        add(&mut t_bars[f], -1.0, &back(e));
        add(&mut t_bars[e], -1.0, &exchanged(&back(f), n));
    }
    if let Some(bar) = blocks_bar {
        let carried = kept.each_ref().map(|kept| {
            let mut t = vec![0.0; block * no];
            for (at, k) in kept.iter().enumerate() {
                if let &Some((q, flip)) = k {
                    let of = oriented(&bases.sandwiched(p, q, &t2[q]), flip);
                    t[block * at..][..block].copy_from_slice(&of);
                }
            }
            t
        });
        let mut i_bars = [vec![0.0; block * no], vec![0.0; block * no]];
        for (e, r_bar) in r_bars.iter().enumerate() {
            let f = 1 - e;
            let with = |t: &[f64]| matmul(r_bar, square, false, t, d, false);
            add(&mut i_bars[e], -1.0, &with(&carried[f]));
            add(&mut i_bars[f], -1.0, &with(&exchanged(&carried[e], n)));
        }
        for (e, i_bar) in i_bars.iter().enumerate() {
            let di = (block, no);
            let vv = matmul(&blocks.oo[oo(e)], (naux, no), false, i_bar, di, true);
            add(&mut bar.vv, 1.0, &vv);
            let of_oo = matmul(&blocks.vv, (naux, block), false, i_bar, di, false);
            add(&mut bar.oo[oo(e)], 1.0, &of_oo);
        }
    }
    for (kept, t_bar) in kept.iter().zip(&t_bars) {
        for (at, k) in kept.iter().enumerate() {
            if let &Some((q, flip)) = k {
                let y_bar = oriented(&t_bar[block * at..][..block], flip);
                let back =
                    sandwiched_adjoint(bases, p, q, &t2[q], &y_bar, spaces_bar.as_deref_mut());
                add(&mut t2_bar[q], 1.0, &back);
            }
        }
    }
}

/// `x[(a, b), k]` with a and b exchanged at each k, `n` of each.
fn exchanged(x: &[f64], n: usize) -> Vec<f64> {
    x.chunks_exact((n * n).max(1))
        .flat_map(|x| transposed(x, (n, n)))
        .collect()
}
