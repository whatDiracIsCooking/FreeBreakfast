//! The triples residual's doubles contracted over a particle (#6245;
//! `notes/equations.md`): `S Σ_d W^ab_dj t_ik^dc`, where
//!
//! `W^ab_dj = (ad|bj)~ + Σ_le [(le|ad)~ u_lj^eb − (ld|ae)~ t_lj^eb
//! − (ld|be)~ t_jl^ea] + Σ_lm (ld|mj)~ t_lm^ab`
//!
//! without its T3 part (#6251). `W` has one end, j, so a triple makes three,
//! each contracted with the doubles of the two orders of the other ends.
//! Everything, d too, is in the triple's TNOs.
//! `notes/source_particle.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::linalg::{add, matmul};

use crate::blocks::TripleBlocks;
use crate::overlaps::Doubles;

/// `out += scale x`, `out` of `dims`, the first index the fastest, and x's
/// indices in another order: `strides[d]` is the step in x of out's index d.
#[debug_requires(eq!(out.len(), dims.iter().product::<usize>()), "out holds dims")]
#[debug_requires(eq!(x.len(), out.len()), "x and out hold as many")]
fn add_permuted(out: &mut [f64], scale: f64, x: &[f64], dims: [usize; 3], strides: [usize; 3]) {
    let mut out = out.iter_mut();
    for c in 0..dims[2] {
        for b in 0..dims[1] {
            let start = strides[1] * b + strides[2] * c;
            let row = (0..dims[0]).map(|a| x[start + strides[0] * a]);
            out.by_ref().zip(row).for_each(|(out, x)| *out += scale * x);
        }
    }
}

/// Adds `scale x_xyz^abc` to a triple's block `out`: x has a on the end
/// `ends[0]`, b on `ends[1]` and c on `ends[2]`, at `a + n (b + n c)`, and
/// `out` has its first index on end 0.
#[debug_requires((0..3).all(|e| ends.contains(&e)), "ends is an order of the three")]
pub(crate) fn add_term(out: &mut [f64], scale: f64, x: &[f64], n: usize, ends: [usize; 3]) {
    let mut strides = [0; 3];
    for (e, stride) in ends.into_iter().zip([1, n, n * n]) {
        strides[e] = stride;
    }
    add_permuted(out, scale, x, [n; 3], strides);
}

/// Per end j, `B̃_bj + Σ_le B_le u_lj^eb` at `K + naux b`: what the doubles
/// make of the electron–hole pair (b, j) in a Coulomb integral.
#[debug_requires(eq!([doubles.n, doubles.no], [blocks.n, blocks.occ.len()]), "one space and list")]
#[must_use]
pub(crate) fn screened(blocks: &TripleBlocks, doubles: &Doubles) -> [Vec<f64>; 3] {
    let (naux, n, no) = (blocks.naux(), blocks.n, doubles.no);
    let u = doubles.spin_summed();
    [0, 1, 2].map(|e| {
        let (ov, u) = (&blocks.ov, u.of(blocks.ends[e]));
        let mut x = matmul(ov, (naux, n * no), false, u, (n, n * no), true);
        add(&mut x, 1.0, &blocks.vo[naux * n * e..][..naux * n]);
        x
    })
}

/// Per end j, `(ld|mj)~` at `d + n (m + no l)`.
#[must_use]
pub(crate) fn hole_exchange(blocks: &TripleBlocks) -> [Vec<f64>; 3] {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    [0, 1, 2].map(|e| {
        let oo = &blocks.oo[naux * no * e..][..naux * no];
        let x = matmul(oo, (naux, no), true, &blocks.ov, (naux, n * no), false);
        let mut out = vec![0.0; x.len()];
        add_permuted(&mut out, 1.0, &x, [n, no, no], [no, 1, no * n]);
        out
    })
}

/// Per end j, `W^ab_dj` at `d + n (a + n b)`.
fn intermediates(blocks: &TripleBlocks, doubles: &Doubles) -> [Vec<f64>; 3] {
    let (naux, n, no) = (blocks.naux(), blocks.n, doubles.no);
    let (n2, n3) = (n * n, n * n * n);
    // Σ_le (ld|xe)~ t^ey at d + n (x + n (y + n s)): s = 2j has t_lj^ey, so
    // x is a and y is b, and s = 2j + 1 has t_jl^ey, so x is b and y is a.
    // The integrals of one l are in memory at a time.
    let mut exchange = vec![0.0; 6 * n3];
    for l in 0..no {
        let (ld, vv) = (blocks.ov_of(l), &blocks.vv);
        let integrals = matmul(ld, (naux, n), true, vv, (naux, n2), false);
        let t = blocks
            .ends
            .map(|j| [doubles.pair(l, j), doubles.pair(j, l)]);
        let t = t.concat().concat();
        let x = matmul(&integrals, (n2, n), false, &t, (n, 6 * n), false);
        add(&mut exchange, 1.0, &x);
    }
    let (screened, holes) = (screened(blocks, doubles), hole_exchange(blocks));
    [0, 1, 2].map(|j| {
        let direct = &exchange[2 * n3 * j..][..n3];
        let mut w: Vec<f64> = direct.iter().map(|x| -x).collect();
        let crossed = &exchange[n3 * (2 * j + 1)..][..n3];
        add_permuted(&mut w, -1.0, crossed, [n; 3], [1, n2, n]);
        // Both parts of the Coulomb form, at a + n (d + n b).
        let coulomb = matmul(&blocks.vv, (naux, n2), true, &screened[j], (naux, n), false);
        add_permuted(&mut w, 1.0, &coulomb, [n; 3], [n, 1, n2]);
        // Σ_lm (ld|mj)~ t_lm^ab.
        let (dims, t) = ((n, no * no), &doubles.values);
        let pairs = matmul(&holes[j], dims, false, t, (n2, no * no), true);
        add(&mut w, 1.0, &pairs);
        w
    })
}

/// The term of one triple, `R_ijk^abc` at `a + n (b + n c)`, a on i and
/// i ≤ j ≤ k: summed over all six orders of the ends, equal ones too, and
/// its totally symmetric part left in (`dense::remove_symmetric`).
///
/// `blocks` are the triple's, dressed, and `doubles` are
/// [`Overlaps::doubles_in`](crate::overlaps::Overlaps::doubles_in) of its
/// list in its space.
#[debug_requires(eq!([doubles.n, doubles.no], [blocks.n, blocks.occ.len()]), "one space and list")]
#[must_use]
pub fn source_particle_term(blocks: &TripleBlocks, doubles: &Doubles) -> Vec<f64> {
    let n = blocks.n;
    let mut out = vec![0.0; n * n * n];
    if n == 0 {
        return out;
    }
    for (j, w) in intermediates(blocks, doubles).iter().enumerate() {
        let (i, k) = ((j + 1) % 3, (j + 2) % 3);
        for (i, k) in [(i, k), (k, i)] {
            let t = doubles.pair(blocks.ends[i], blocks.ends[k]);
            let x = matmul(w, (n, n * n), true, t, (n, n), false);
            add_term(&mut out, 1.0, &x, n, [i, j, k]);
        }
    }
    out
}
