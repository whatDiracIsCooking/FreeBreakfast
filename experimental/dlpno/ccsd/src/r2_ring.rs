//! The term `ring` of the doubles residual in the PNO spaces (#5740;
//! `notes/equations.md`): the exchange-like and Coulomb-like particle–hole
//! contractions
//!
//! `P[−½ Σ_kc t_kj^bc C_ai,kc − Σ_kc t_ki^bc C_aj,kc + ½ Σ_kc u_jk^bc D_ai,kc]`
//!
//! Three parts, each with its integrals in the space their orbitals belong
//! to:
//!
//! - [`exchange_part`]: `(ki|ac)~` of C, in the pair's own PNOs, where a and
//!   c both are electrons of i and j;
//! - the integrals of D, `2 (ai|kc)~ − (ac|ki)~`, in PNO(ik), made by
//!   [`parts`];
//! - what is quadratic in the doubles, through `(kc|ld)` in PNO(kl).
//!
//! [`ring_term`] is the last two. `notes/r2_ring.md` is the account.

use contracts::debug_requires;
use fb_core::eq;

use crate::linalg::{add, matmul, spin_summed, transposed};
use crate::pno_integrals::{Bases, PairBlocks};

/// Pair q's matrix `x` with the wanted orbital first: `x` itself, or its
/// transpose when `flip` (the orbital is q's second).
#[must_use]
pub fn oriented(x: &[f64], flip: bool) -> Vec<f64> {
    let n = x.len().isqrt();
    if flip {
        transposed(x, (n, n))
    } else {
        x.to_vec()
    }
}

/// `S^{p,q} x S^{r,p}`: the `x` of q's by r's orbitals carried into p's.
///
/// # Panics
///
/// As [`Bases::overlap`], for p with q or with r.
#[must_use]
pub fn gathered(bases: &Bases, p: usize, q: usize, x: &[f64], r: usize) -> Vec<f64> {
    let (n, m) = (bases.pair[p].len(), bases.pair[r].len());
    let left = transposed(&bases.carried(p, q, x, m), (n, m));
    transposed(&bases.carried(p, r, &left, n), (n, n))
}

/// Pair `p`'s part of the term from C's integrals, `R_ij^ab` at `a + n b`:
///
/// `P[−½ Σ_kc (ki|ac)~ t_kj^bc − Σ_kc (kj|ac)~ t_ki^bc]`
///
/// from its dressed `blocks` and every pair's doubles `t2`, each carried
/// into p's space.
#[debug_requires(eq!(t2.len(), bases.pairs.len()), "each pair has its doubles")]
#[must_use]
pub fn exchange_part(bases: &Bases, p: usize, blocks: &PairBlocks, t2: &[Vec<f64>]) -> Vec<f64> {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    // Per end e, t_ek^xy in p's space at [(x, y), k] and t_ke^xy.
    let carried = blocks.pair.map(|e| {
        let (mut ek, mut ke) = (vec![0.0; n * n * no], vec![0.0; n * n * no]);
        for (at, &k) in blocks.occ.iter().enumerate() {
            if let Some((q, flip)) = bases.find(e, k) {
                let t = oriented(&bases.sandwiched(p, q, &t2[q]), flip);
                let range = n * n * at..n * n * (at + 1);
                ke[range.clone()].copy_from_slice(&transposed(&t, (n, n)));
                ek[range].copy_from_slice(&t);
            }
        }
        [ek, ke]
    });
    // (k e|ac)~ at a + n (c + n k).
    let coulomb = [0, 1].map(|e| {
        let oo = &blocks.oo[naux * no * e..][..naux * no];
        matmul(&blocks.vv, (naux, n * n), true, oo, (naux, no), false)
    });
    // For i the end e and j the other: −Σ_kc (ki|ac)~ t_kj^cb
    // − Σ_kc (kj|ac)~ t_ik^cb, the amplitudes b fastest.
    let half = |e: usize| -> Vec<f64> {
        let (f, d) = (1 - e, (n, n * no));
        let mut out = vec![0.0; n * n];
        for (integrals, t) in [(&coulomb[e], &carried[f][0]), (&coulomb[f], &carried[e][1])] {
            add(&mut out, -1.0, &matmul(integrals, d, false, t, d, true));
        }
        out
    };
    let mut out = transposed(&half(1), (n, n));
    add(&mut out, 1.0, &half(0));
    out
}

/// Pair ij's particle–hole integrals in its own space, a fastest, `n × n`.
#[derive(Clone, Debug)]
pub struct RingParts {
    /// `(ia|jb)`.
    pub exchange: Vec<f64>,
    /// `2 (ai|kc)~ − (ac|ki)~` for each of the pair's two orders: entry 0
    /// has k = j, entry 1 has i and j exchanged (equal for i = j).
    pub d: [Vec<f64>; 2],
}

/// Pair ij's integrals, from its dressed `blocks`.
#[must_use]
pub fn parts(blocks: &PairBlocks) -> RingParts {
    let (naux, n) = (blocks.naux(), blocks.n);
    let d = [0, 1].map(|e| {
        let k = blocks.ends[1 - e];
        let ai = &blocks.vo[naux * n * e..][..naux * n];
        let mut d = matmul(ai, (naux, n), true, blocks.ov_of(k), (naux, n), false);
        d.iter_mut().for_each(|d| *d *= 2.0);
        d
    });
    RingParts {
        exchange: blocks.exchange(),
        d,
    }
}

/// The rest of pair `p`'s term, `R_ij^ab` at `a + n b`, from every pair's
/// [`parts`] and doubles `t2`:
///
/// `½ P[Σ_kc D⁰_ai,kc u_jk^bc] + ½ Q_ab + Q_ba + ½ Σ_klcd u_il^ad L_ldkc u_jk^bc`
///
/// with `D⁰` [`parts`]' and `Q_ab = Σ_klcd t_li^ad (kd|lc) t_kj^bc`: the
/// quadratic halves of C and D, each symmetric under P already. k and l run
/// over the pair's occupied list, where every pair named is kept.
#[debug_requires(eq!(parts.len(), t2.len()), "each pair has its parts and doubles")]
#[must_use]
pub fn ring_term(bases: &Bases, p: usize, parts: &[RingParts], t2: &[Vec<f64>]) -> Vec<f64> {
    let n = bases.pair[p].len();
    let [i, j] = bases.pairs[p];
    let mut out = vec![0.0; n * n];
    let mut q_ab = vec![0.0; n * n];
    for &k in &bases.occ[p] {
        // Σ_kc D⁰_ai,kc u_jk^bc, a on i, and its partner, a on j.
        if let (Some((ik, flip_ik)), Some((jk, flip_jk))) = (bases.find(i, k), bases.find(j, k)) {
            let direct = |a: usize, flip_a: bool, b: usize, flip_b: bool| {
                let (na, nb) = (bases.pair[a].len(), bases.pair[b].len());
                let d = &parts[a].d[usize::from(flip_a)];
                let u = spin_summed(&oriented(&t2[b], flip_b), nb);
                let s = bases.overlap(a, b);
                let ds = matmul(d, (na, na), false, &s, (na, nb), false);
                let x = matmul(&ds, (na, nb), false, &u, (nb, nb), true);
                gathered(bases, p, a, &x, b)
            };
            add(&mut out, 0.5, &direct(ik, flip_ik, jk, flip_jk));
            let partner = direct(jk, flip_jk, ik, flip_ik);
            add(&mut out, 0.5, &transposed(&partner, (n, n)));
        }
        // The quadratic part: everything left of t_kj summed over l first,
        // in p's by PNO(jk)'s orbitals.
        let Some((jk, flip_jk)) = bases.find(j, k) else {
            continue;
        };
        let m = bases.pair[jk].len();
        let (mut c_left, mut d_left) = (vec![0.0; n * m], vec![0.0; n * m]);
        for &l in &bases.occ[p] {
            let (Some((il, flip_il)), Some((kl, flip_kl))) = (bases.find(i, l), bases.find(k, l))
            else {
                continue;
            };
            let (nil, nkl) = (bases.pair[il].len(), bases.pair[kl].len());
            // i's orbital first; k's first.
            let t = oriented(&t2[il], flip_il);
            let exchange = oriented(&parts[kl].exchange, flip_kl);
            let (ds, dk) = ((nil, nkl), (nkl, nkl));
            let s = bases.overlap(il, kl);
            let left = |t: &[f64], transpose: bool, k: &[f64], into: &mut [f64]| {
                let ts = matmul(t, (nil, nil), transpose, &s, ds, false);
                let x = matmul(&ts, ds, false, k, dk, false);
                let x = transposed(&bases.carried(p, il, &x, nkl), (n, nkl));
                let x = transposed(&bases.carried(jk, kl, &x, n), (m, n));
                add(into, 1.0, &x);
            };
            // t_li^ad (kd|lc), and u_il^ad [2 (ld|kc) − (lc|kd)].
            left(&t, true, &exchange, &mut c_left);
            let l_dc = transposed(&spin_summed(&exchange, nkl), dk);
            left(&spin_summed(&t, nil), false, &l_dc, &mut d_left);
        }
        let t = oriented(&t2[jk], flip_jk);
        let finish = |left: &[f64], t: &[f64], transpose: bool| {
            let x = matmul(left, (n, m), false, t, (m, m), transpose);
            let x = bases.carried(p, jk, &transposed(&x, (n, m)), n);
            transposed(&x, (n, n))
        };
        add(&mut q_ab, 1.0, &finish(&c_left, &t, false));
        add(&mut out, 0.5, &finish(&d_left, &spin_summed(&t, m), true));
    }
    add(&mut out, 0.5, &q_ab);
    add(&mut out, 1.0, &transposed(&q_ab, (n, n)));
    out
}
