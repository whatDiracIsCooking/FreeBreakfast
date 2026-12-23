//! The singles residual in the PNO spaces (#5741; `notes/equations.md`):
//!
//! `R_i^a = F̃_ai + Σ_kc u_ik^ac F̃_kc + Σ_kcd u_ki^cd (ad|kc)~
//!          − Σ_klc u_kl^ac (ki|lc)~`
//!
//! Each T2 contraction is made in the space of the pair whose amplitude it
//! takes ([`parts`]) and carried into LMO i's singles space by `S^{i,p}`
//! ([`singles_residual`]). `notes/r1.md` is the account.

use contracts::debug_requires;
use fb_core::eq;

use crate::dress::{FockBlocks, swapped};
use crate::linalg::{add, matmul, spin_summed};
use crate::pno_integrals::{Bases, PairBlocks};

/// Pair kl's contributions `r_i^a` to the residual of every LMO i of its
/// occupied list, at `a + n i`: a its orbitals, i a position in the list.
///
/// `blocks` and `fock` are the pair's dressed ones, `t` its amplitudes
/// `t_kl^ab` at `a + n b`.
#[debug_requires(eq!(t.len(), blocks.n * blocks.n), "t is over the pair's orbitals")]
#[must_use]
pub fn parts(blocks: &PairBlocks, fock: &FockBlocks, t: &[f64]) -> Vec<f64> {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (d, square) = ((naux, n), (n, n));
    let u = spin_summed(t, n);
    let vv = swapped(&blocks.vv, naux, n);
    let mut out = vec![0.0; n * no];
    let orders = if blocks.ends[0] == blocks.ends[1] {
        1
    } else {
        2
    };
    for e in 0..orders {
        let (i, k) = (blocks.ends[e], blocks.ends[1 - e]);
        // M^K_d = Σ_c B_kc u_ki^cd, u as stored having the first end first.
        let m = matmul(blocks.ov_of(k), d, false, &u, square, e == 0);
        // Σ_cd u_ki^cd (ad|kc)~ + Σ_c u_ik^ac F̃_kc, for the pair's own i.
        let mut own = matmul(&vv, (naux * n, n), true, &m, (naux * n, 1), false);
        let f_k: Vec<f64> = (0..n).map(|c| fock.ov[k + no * c]).collect();
        add(
            &mut own,
            1.0,
            &matmul(&u, square, e == 1, &f_k, (n, 1), false),
        );
        add(&mut out[n * i..][..n], 1.0, &own);
        // −Σ_c u_ik^ac (i m|k c)~ for every m of the list: here i is the
        // sum's k and k its l, and M^K_a = Σ_c B_kc u_ik^ac.
        let eo = &blocks.eo[naux * no * e..][..naux * no];
        add(&mut out, -1.0, &matmul(&m, d, true, eo, (naux, no), false));
    }
    out
}

/// LMO i's residual at `a` in its singles space, from every pair's
/// [`parts`] and `f_vo`, the dressed `F̃_ai` of that space.
#[debug_requires(eq!(parts.len(), bases.pairs.len()), "each pair has its parts")]
#[debug_requires(eq!(f_vo.len(), bases.single[i].len()), "F̃_ai is over i's singles space")]
#[must_use]
pub fn singles_residual(bases: &Bases, i: usize, parts: &[Vec<f64>], f_vo: &[f64]) -> Vec<f64> {
    let mut out = f_vo.to_vec();
    for (p, part) in parts.iter().enumerate() {
        let Ok(at) = bases.occ[p].binary_search(&i) else {
            continue;
        };
        let n = bases.pair[p].len();
        let s = bases.single_overlap(i, p);
        let x = &part[n * at..][..n];
        add(
            &mut out,
            1.0,
            &matmul(s, (f_vo.len(), n), false, x, (n, 1), false),
        );
    }
    out
}
