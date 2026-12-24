//! The singles residual backwards (#6213; `../README.md`, "The CCSD
//! gradient", "The residual backwards"), in the two steps of
//! `fb_dlpno_ccsd::r1`, last first:
//!
//! - [`singles_residual_adjoint`], LMO i's residual onto every pair's part of
//!   it, the overlaps, and the dressed `F̃_ai` of i's singles space;
//! - [`parts_adjoint`], one pair's parts onto its dressed blocks, its Fock
//!   blocks and its own doubles.
//!
//! `notes/singles.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::{FockBlocks, swapped};
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::oriented;

use crate::adjoint::SpacesAdjoint;
use crate::fock::PairOut;

/// The adjoint of `r1::singles_residual` for LMO `i`, from its multiplier
/// `r_bar`, `λ_i`: `S^{i,p}ᵀ λ_i` into i's column of `parts_bar[p]` for every
/// pair p whose list holds i, `λ_i` itself into `f_vo_bar`, and
/// `S̄^{i,p} += λ_i r_pᵀ` into `spaces_bar` if there is one.
///
/// `f_vo_bar` is of `F̃_ai` in i's singles space: end 0 of the **second**
/// dressed set's `vo`, the diagonal pair's there, and no pair's own.
#[debug_requires(eq!(parts.len(), bases.pairs.len()), "each pair has its parts")]
#[debug_requires(eq!(parts_bar.len(), parts.len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar.len(), bases.single[i].len()), "r_bar is over i's singles space")]
#[debug_requires(eq!(f_vo_bar.len(), r_bar.len()), "F̃_ai is over i's singles space")]
pub fn singles_residual_adjoint(
    bases: &Bases,
    i: usize,
    parts: &[Vec<f64>],
    r_bar: &[f64],
    parts_bar: &mut [Vec<f64>],
    f_vo_bar: &mut [f64],
    mut spaces_bar: Option<&mut SpacesAdjoint>,
) {
    add(f_vo_bar, 1.0, r_bar);
    let m = r_bar.len();
    for (p, (part, part_bar)) in parts.iter().zip(parts_bar).enumerate() {
        let Ok(at) = bases.occ[p].binary_search(&i) else {
            continue;
        };
        let n = bases.pair[p].len();
        let s = bases.single_overlap(i, p);
        let back = matmul(s, (m, n), true, r_bar, (m, 1), false);
        add(&mut part_bar[n * at..][..n], 1.0, &back);
        if let Some(spaces) = spaces_bar.as_deref_mut() {
            let x = &part[n * at..][..n];
            let s_bar = matmul(r_bar, (m, 1), false, x, (n, 1), true);
            let stored = spaces.single_pair.get_mut(&(i, p));
            add(stored.expect("i is in p's list"), 1.0, &s_bar);
        }
    }
}

/// The adjoint of `r1::parts`, from `bar`, `r̄_i^a` at `a + n i` over the
/// pair's list: added to `out`. `blocks` and `fock` are the pair's dressed
/// ones and `t` its doubles, as the forward takes them.
///
/// It goes through the forward's `M^K_d = Σ_c B^K_kc u^e_dc` for each end
/// e = i of the pair, k the other, once for a diagonal pair.
#[debug_requires(eq!(t.len(), blocks.n * blocks.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(out.t.len(), t.len()), "out is the pair's")]
#[debug_requires(eq!(bar.len(), blocks.n * blocks.occ.len()), "bar is over the pair's list")]
pub fn parts_adjoint(
    blocks: &PairBlocks,
    fock: &FockBlocks,
    t: &[f64],
    bar: &[f64],
    out: PairOut<'_>,
) {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (d, square, size) = ((naux, n), (n, n), naux * n);
    let vv = swapped(&blocks.vv, naux, n);
    let orders = if blocks.ends[0] == blocks.ends[1] {
        1
    } else {
        2
    };
    let mut u_bar = vec![0.0; n * n];
    for e in 0..orders {
        let (i, k) = (blocks.ends[e], blocks.ends[1 - e]);
        // u^e, end e's orbital first.
        let u = oriented(&spin_summed(t, n), e == 1);
        let rho = &bar[n * i..][..n];
        let b_k = blocks.ov_of(k);
        let range = naux * no * e..naux * no * (e + 1);
        let eo = &blocks.eo[range.clone()];

        // r_i ∋ Σ_Kd B̃_ad M_d, and r_m ∋ −Σ_K M_a B̃_em for every m.
        let m = matmul(b_k, d, false, &u, square, true);
        let of_vv = matmul(&m, (size, 1), false, rho, (n, 1), true);
        add(&mut out.blocks.vv, 1.0, &swapped(&of_vv, naux, n));
        let of_eo = matmul(&m, d, false, bar, (n, no), false);
        add(&mut out.blocks.eo[range], -1.0, &of_eo);
        let mut m_bar = matmul(&vv, (size, n), false, rho, (n, 1), false);
        let second = matmul(eo, (naux, no), false, bar, (n, no), true);
        add(&mut m_bar, -1.0, &second);

        // r_i ∋ Σ_c u^e_ac F̃_kc.
        let of_f = matmul(&u, square, true, rho, (n, 1), false);
        for (c, x) in of_f.iter().enumerate() {
            out.fock.ov[k + no * c] += x;
        }
        let f_k: Vec<f64> = (0..n).map(|c| fock.ov[k + no * c]).collect();

        let mut of_u = matmul(&m_bar, d, true, b_k, d, false);
        let second = matmul(rho, (n, 1), false, &f_k, (n, 1), true);
        add(&mut of_u, 1.0, &second);
        add(&mut u_bar, 1.0, &oriented(&of_u, e == 1));
        if out.with_ov {
            let of_ov = matmul(&m_bar, d, false, &u, square, false);
            add(&mut out.blocks.ov[size * k..][..size], 1.0, &of_ov);
        }
    }
    add(out.t, 1.0, &spin_summed(&u_bar, n));
}
