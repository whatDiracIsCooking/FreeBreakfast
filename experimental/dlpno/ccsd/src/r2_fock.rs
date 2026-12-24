//! The term `fock` of the doubles residual in the PNO spaces (#5738;
//! `notes/equations.md`):
//!
//! `(ai|bj)~ + P[Σ_c t_ij^ac A_bc − Σ_k t_ik^ab G_kj] + Σ_kl t_kl^ab W_kl,ij`
//!
//! Two steps, so that a pair's dressed blocks are read once and dropped:
//! [`parts`], from one pair's dressed blocks and its own amplitudes, and
//! [`fock_term`], one pair's term from every pair's parts, the amplitudes
//! and the overlaps, with [`hole_fock`] between them. `notes/r2_fock.md` is
//! the account.

use contracts::debug_requires;
use fb_core::eq;

use crate::dress::{FockBlocks, swapped};
use crate::linalg::{add, matmul, spin_summed, transposed};
use crate::pno_integrals::{Bases, PairBlocks};

/// What the term takes of pair ij's dressed blocks. k and l are positions
/// in its occupied list, e one of its ends, a to d its orbitals.
#[derive(Clone, Debug)]
pub struct FockParts {
    /// `(ai|bj)~` at `a + n b`.
    pub driving: Vec<f64>,
    /// `F̃_ac` at `a + n c`.
    pub f_vv: Vec<f64>,
    /// `F̃_ke` at `k + n_occ e`.
    pub f_oo: Vec<f64>,
    /// `W_kl,ij` at `k + n_occ l`.
    pub w: Vec<f64>,
    /// `Σ_d u_ij^bd (jd|ic)`, and for i ≠ j the same of ji: the pair's
    /// share of `F̃_bc − A_bc`, at `b + n c`.
    pub particle: Vec<f64>,
    /// The pair's share of `G − F̃`: at `k + n_occ`, `Σ_cd u_ij^cd (kd|ic)`,
    /// of `G_kj`; at k, `Σ_cd u_ji^cd (kd|jc)`, of `G_ki`, zero for i = j.
    pub hole: Vec<f64>,
}

/// Pair ij's parts, from its dressed `blocks` and `fock` and its amplitudes
/// `t`, `t_ij^ab` at `a + n b`.
#[debug_requires(eq!(t.len(), blocks.n * blocks.n), "t is over the pair's orbitals")]
#[must_use]
pub fn parts(blocks: &PairBlocks, fock: &FockBlocks, t: &[f64]) -> FockParts {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (d, square) = ((naux, n), (n, n));
    let [i, j] = blocks.ends;
    let diagonal = i == j;
    let u = spin_summed(t, n);

    let (vo_i, vo_j) = blocks.vo.split_at(naux * n);
    let (oo_i, oo_j) = blocks.oo.split_at(naux * no);
    // W = (ki|lj)~ + Σ_cd t_ij^cd (kc|ld).
    let mut w = matmul(oo_i, (naux, no), true, oo_j, (naux, no), false);
    let y = matmul(
        &swapped(&blocks.ov, naux, n),
        (naux * no, n),
        false,
        t,
        square,
        false,
    );
    let y = swapped(&y, naux, no);
    let rows = (naux * n, no);
    add(
        &mut w,
        1.0,
        &matmul(&y, rows, true, &blocks.ov, rows, false),
    );

    let k = blocks.exchange();
    let mut particle = matmul(&u, square, false, &k, square, true);
    let mut hole = vec![0.0; 2 * no];
    // Σ_c B_ic u_ij^cd against every B_kd.
    let share = |end: usize, transpose: bool| {
        let z = matmul(blocks.ov_of(end), d, false, &u, square, transpose);
        matmul(&blocks.ov, rows, true, &z, (naux * n, 1), false)
    };
    hole[no..].copy_from_slice(&share(i, false));
    if !diagonal {
        add(
            &mut particle,
            1.0,
            &matmul(&u, square, true, &k, square, false),
        );
        hole[..no].copy_from_slice(&share(j, true));
    }
    FockParts {
        driving: matmul(vo_i, d, true, vo_j, d, false),
        f_vv: fock.vv.clone(),
        f_oo: fock.oo.clone(),
        w,
        particle,
        hole,
    }
}

/// `Σ_cdl u_lj^cd (kd|lc)`, the T2-dependent part of `G_kj`, at `k + n_lmo
/// j`: every pair's share summed.
#[debug_requires(eq!(parts.len(), bases.pairs.len()), "each pair has its parts")]
#[must_use]
pub fn hole_fock(bases: &Bases, parts: &[FockParts]) -> Vec<f64> {
    let mut g = vec![0.0; bases.n_lmo * bases.n_lmo];
    for ((pair, occ), parts) in bases.pairs.iter().zip(&bases.occ).zip(parts) {
        for (&e, hole) in pair.iter().zip(parts.hole.chunks_exact(occ.len())) {
            for (&k, x) in occ.iter().zip(hole) {
                g[k + bases.n_lmo * e] += x;
            }
        }
    }
    g
}

/// The term of pair `p`, `R_ij^ab` at `a + n b`, from every pair's `parts`,
/// [`hole_fock`]'s `g` and the doubles `t2` of every pair in its own space.
/// An off-diagonal `G_kj` below `f_cut` is skipped.
#[debug_requires(eq!(parts.len(), t2.len()), "each pair has its parts and doubles")]
#[must_use]
pub fn fock_term(
    bases: &Bases,
    p: usize,
    parts: &[FockParts],
    g: &[f64],
    t2: &[Vec<f64>],
    f_cut: f64,
) -> Vec<f64> {
    let own = &parts[p];
    let (n, no) = (bases.pair[p].len(), bases.occ[p].len());
    let ends = bases.pairs[p];
    let at = |k: usize| bases.occ[p].partition_point(|&x| x < k);
    // G_k,e for the pair's end e.
    let coupling = |k: usize, e: usize| {
        let g = own.f_oo[at(k) + no * e] + g[k + bases.n_lmo * ends[e]];
        if k != ends[e] && g.abs() < f_cut {
            0.0
        } else {
            g
        }
    };
    let mut a = own.f_vv.clone();
    let mut out = own.driving.clone();
    for &q in bases.neighbours(p) {
        let [k, l] = bases.pairs[q];
        add(&mut a, -1.0, &bases.sandwiched(p, q, &parts[q].particle));
        // The coefficients of t_kl and of t_lk: the hole–hole ladder's,
        // −G_kj of a t_ik, and −G_ki of a t_kj.
        let mut c = [own.w[at(k) + no * at(l)], own.w[at(l) + no * at(k)]];
        if k == ends[0] {
            c[0] -= coupling(l, 1);
        }
        if l == ends[1] {
            c[0] -= coupling(k, 0);
        }
        if k == l {
            c[1] = 0.0;
        } else {
            if l == ends[0] {
                c[1] -= coupling(k, 1);
            }
            if k == ends[1] {
                c[1] -= coupling(l, 0);
            }
        }
        let m = bases.pair[q].len();
        let mut x = vec![0.0; m * m];
        add(&mut x, c[0], &t2[q]);
        add(&mut x, c[1], &transposed(&t2[q], (m, m)));
        add(&mut out, 1.0, &bases.sandwiched(p, q, &x));
    }
    // Σ_c t_ij^ac A_bc, and its partner Σ_c A_ac t_ij^cb.
    let d = (n, n);
    add(&mut out, 1.0, &matmul(&t2[p], d, false, &a, d, true));
    add(&mut out, 1.0, &matmul(&a, d, false, &t2[p], d, false));
    out
}
