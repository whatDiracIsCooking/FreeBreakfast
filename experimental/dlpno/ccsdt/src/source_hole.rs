//! The triples residual's doubles contracted over a hole (#6247;
//! `notes/equations.md`): `−S Σ_l W^al_ij t_lk^bc`, where
//!
//! `W^al_ij = (ai|lj)~ + Σ_d F̃_ld t_ij^ad + Σ_md [(md|lj)~ u_mi^da
//! − (mj|ld)~ t_mi^da − (mi|ld)~ t_jm^da] + Σ_de (ad|le)~ t_ij^de`
//!
//! without its T3 part (#6251). `W` has two ends in order, so a triple makes
//! six, l over its occupied list and a, d, e in its TNOs.
//! `notes/source_hole.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};

use crate::blocks::TripleBlocks;
use crate::overlaps::Doubles;
use crate::source_particle::{add_term, hole_exchange, screened};

/// The term of one triple, `R_ijk^abc` at `a + n (b + n c)`, a on i and
/// i ≤ j ≤ k: summed over all six orders of the ends, equal ones too, and
/// its totally symmetric part left in (`dense::remove_symmetric`).
///
/// `blocks` and `fock` are the triple's, dressed, and `doubles` are
/// [`Overlaps::doubles_in`](crate::overlaps::Overlaps::doubles_in) of its
/// list in its space.
#[debug_requires(eq!([doubles.n, doubles.no], [blocks.n, blocks.occ.len()]), "one space and list")]
#[debug_requires(eq!(fock.ov.len(), blocks.n * blocks.occ.len()), "fock is over the blocks' list")]
#[must_use]
pub fn source_hole_term(blocks: &TripleBlocks, fock: &FockBlocks, doubles: &Doubles) -> Vec<f64> {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let mut out = vec![0.0; n * n * n];
    if n == 0 {
        return out;
    }
    // Per end e, t_le^ab at a + n (b + n l): a on l.
    let onto: [Vec<f64>; 3] = blocks
        .ends
        .map(|e| (0..no).flat_map(|l| doubles.pair(l, e)).copied().collect());
    // B_ad at (K + naux d) + naux n a.
    let electrons: Vec<f64> = (0..n * n)
        .flat_map(|at| &blocks.vv[naux * (at / n + n * (at % n))..][..naux])
        .copied()
        .collect();
    let (screened, holes) = (screened(blocks, doubles), hole_exchange(blocks));
    let (pair, list) = ((n, n * no), (n * no, no));
    for [i, j, k] in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        // Both parts of the Coulomb form (.. |lj)~, W at a + n l.
        let lj = &blocks.oo[naux * no * j..][..naux * no];
        let mut w = matmul(&screened[i], (naux, n), true, lj, (naux, no), false);
        let t = doubles.pair(blocks.ends[i], blocks.ends[j]);
        let field = matmul(t, (n, n), false, &fock.ov, (no, n), true);
        add(&mut w, 1.0, &field);
        // t_mi^da is a on i, t_jm^da a on m.
        let own = doubles.of(blocks.ends[i]);
        for (t, integrals) in [(own, &holes[j]), (&onto[j], &holes[i])] {
            add(
                &mut w,
                -1.0,
                &matmul(t, pair, false, integrals, list, false),
            );
        }
        // Σ_de (ad|le)~ t_ij^de through Σ_e B_le t_ij^de at K + naux (d + n l).
        let half: Vec<f64> = (0..no)
            .flat_map(|l| matmul(blocks.ov_of(l), (naux, n), false, t, (n, n), true))
            .collect();
        let dims = |columns| (naux * n, columns);
        let ladder = matmul(&electrons, dims(n), true, &half, dims(no), false);
        add(&mut w, 1.0, &ladder);
        // Σ_l t_lk^bc W^al_ij at b + n (c + n a).
        let w = transposed(&w, (n, no));
        let x = matmul(&onto[k], (n * n, no), false, &w, (no, n), false);
        add_term(&mut out, -1.0, &x, n, [j, k, i]);
    }
    out
}
