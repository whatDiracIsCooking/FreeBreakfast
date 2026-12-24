//! The singles residual to first order, both ways (#6586; `../README.md`,
//! "The CCSD Hessian", "The residual to first order, both ways").
//!
//! - [`parts_tangent`] and [`singles_residual_tangent`], of
//!   `fb_dlpno_ccsd::r1`'s two steps;
//! - [`singles_residual_adjoint_tangent`] and [`parts_adjoint_tangent`], of
//!   `fb_dlpno_ccsd_gradient::singles`' two.
//!
//! An argument that moves is given with its tangent, as in `own_terms`.
//! `notes/singles.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::{FockBlocks, swapped};
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r1::singles_residual;
use fb_dlpno_ccsd::r2_ring::oriented;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::fock::PairOut;
use fb_dlpno_ccsd_gradient::singles::singles_residual_adjoint;

use crate::own_terms::{blocks_agree, both, product, product_v};

/// What both directions read of one end e of a pair, i its orbital and k the
/// other's, each with its tangent.
struct End<'a> {
    /// The positions of i and k in the pair's list.
    i: usize,
    k: usize,
    /// `u_ik^ac` at `a + n c`.
    u: [Vec<f64>; 2],
    /// `M^K_a = Σ_c B_kc u_ik^ac`.
    m: [Vec<f64>; 2],
    /// `B_kc`.
    b_k: [&'a [f64]; 2],
    /// `B̃_im` for every m.
    eo: [&'a [f64]; 2],
    /// `F̃_kc`.
    f_k: [Vec<f64>; 2],
}

/// The pair's ends, one for i = j.
fn ends<'a>(
    (blocks, blocks_v): (&'a PairBlocks, &'a BlocksAdjoint),
    (fock, fock_v): (&FockBlocks, &FockAdjoint),
    t: [&[f64]; 2],
) -> impl Iterator<Item = End<'a>> {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let u = t.map(|t| spin_summed(t, n));
    let ov = [&fock.ov, &fock_v.ov].map(Clone::clone);
    let ends = blocks.ends;
    let orders = if ends[0] == ends[1] { 1 } else { 2 };
    (0..orders).map(move |e| {
        let (i, k) = (ends[e], ends[1 - e]);
        let u = u.each_ref().map(|u| oriented(u, e == 1));
        let size = naux * n;
        let b_k = [blocks.ov_of(k), &blocks_v.ov[size * k..][..size]];
        let size = naux * no;
        End {
            i,
            k,
            m: product(b_k, (naux, n), false, both(&u), (n, n), true),
            u,
            b_k,
            eo: [&blocks.eo, &blocks_v.eo].map(|eo| &eo[size * e..][..size]),
            f_k: ov
                .each_ref()
                .map(|f| (0..n).map(|c| f[k + no * c]).collect()),
        }
    })
}

/// The tangent of `r1::parts`: for each end i of the pair, k the other, with
/// `M^K_a = Σ_c B_kc u_ik^ac`,
///
/// `r_i^v ∋ Σ_Kd (B̃_ad M_d)^v + Σ_c (u_ik^ac F̃_kc)^v`,
/// `r_m^v ∋ −Σ_K (M_a B̃_im)^v` for every m of the list.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(fock.1.ov.len(), fock.0.ov.len()), "F̃_kc^v has F̃_kc's shape")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[must_use]
pub fn parts_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    fock: (&FockBlocks, &FockAdjoint),
    t: [&[f64]; 2],
) -> Vec<f64> {
    let (naux, n, no) = (blocks.0.naux(), blocks.0.n, blocks.0.occ.len());
    let (d, square, size) = ((naux, n), (n, n), naux * n);
    let vv = [&blocks.0.vv, &blocks.1.vv].map(|vv| swapped(vv, naux, n));
    let mut out = vec![0.0; n * no];
    for end in ends(blocks, fock, t) {
        let m = both(&end.m);
        let mut own = product_v(both(&vv), (size, n), true, m, (size, 1), false);
        let of_f = product_v(both(&end.u), square, false, both(&end.f_k), (n, 1), false);
        add(&mut own, 1.0, &of_f);
        add(&mut out[n * end.i..][..n], 1.0, &own);
        let of_eo = product_v(m, d, true, end.eo, (naux, no), false);
        add(&mut out, -1.0, &of_eo);
    }
    out
}

/// The tangent of `r1::singles_residual` for LMO `i`, `R_i = F̃_ai +
/// Σ_p S^{i,p} r_p`: the function itself of the tangents, and
/// `Σ_p S^{i,p,v} r_p`. `f_vo_v` is `F̃_ai^v` in i's singles space.
#[debug_requires(eq!(parts[0].len(), bases.0.pairs.len()), "each pair has its parts")]
#[debug_requires(eq!(parts[1].len(), parts[0].len()), "each pair has its parts' tangent")]
#[debug_requires(eq!(f_vo_v.len(), bases.0.single[i].len()), "F̃_ai^v is over i's singles space")]
#[must_use]
pub fn singles_residual_tangent(
    bases: (&Bases, Option<&SpacesAdjoint>),
    i: usize,
    parts: [&[Vec<f64>]; 2],
    f_vo_v: &[f64],
) -> Vec<f64> {
    let (bases, s_v) = bases;
    let mut out = singles_residual(bases, i, parts[1], f_vo_v);
    let Some(s_v) = s_v else {
        return out;
    };
    let m = f_vo_v.len();
    for (p, part) in parts[0].iter().enumerate() {
        if let Ok(at) = bases.occ[p].binary_search(&i) {
            let (n, s_v) = (bases.pair[p].len(), &s_v.single_pair[&(i, p)]);
            let x = &part[n * at..][..n];
            add(&mut out, 1.0, &matmul(s_v, (m, n), false, x, (n, 1), false));
        }
    }
    out
}

/// The tangent of `singles::singles_residual_adjoint` for LMO `i`, from its
/// multiplier `r_bar`, `λ_i` and `λ_i^v`: the function itself at `λ_i^v`, and
/// `S^{i,p,v}ᵀ λ_i` into `parts_bar` and `λ_i r_p^vᵀ` into `spaces_bar`.
#[debug_requires(eq!(parts[0].len(), bases.0.pairs.len()), "each pair has its parts")]
#[debug_requires(eq!(parts[1].len(), parts[0].len()), "each pair has its parts' tangent")]
#[debug_requires(eq!(parts_bar.len(), parts[0].len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar[0].len(), bases.0.single[i].len()), "r_bar is over i's singles space")]
#[debug_requires(eq!(r_bar[1].len(), r_bar[0].len()), "r_bar_v has r_bar's shape")]
#[debug_requires(eq!(f_vo_bar.len(), r_bar[0].len()), "F̃_ai is over i's singles space")]
pub fn singles_residual_adjoint_tangent(
    bases: (&Bases, Option<&SpacesAdjoint>),
    i: usize,
    parts: [&[Vec<f64>]; 2],
    r_bar: [&[f64]; 2],
    parts_bar: &mut [Vec<f64>],
    f_vo_bar: &mut [f64],
    mut spaces_bar: Option<&mut SpacesAdjoint>,
) {
    let (bases, s_v) = bases;
    let to = spaces_bar.as_deref_mut();
    singles_residual_adjoint(bases, i, parts[0], r_bar[1], parts_bar, f_vo_bar, to);
    let m = r_bar[0].len();
    for (p, (part_v, part_bar)) in parts[1].iter().zip(parts_bar).enumerate() {
        let Ok(at) = bases.occ[p].binary_search(&i) else {
            continue;
        };
        let n = bases.pair[p].len();
        if let Some(s_v) = s_v {
            let s_v = &s_v.single_pair[&(i, p)];
            let back = matmul(s_v, (m, n), true, r_bar[0], (m, 1), false);
            add(&mut part_bar[n * at..][..n], 1.0, &back);
        }
        if let Some(spaces) = spaces_bar.as_deref_mut() {
            let x_v = &part_v[n * at..][..n];
            let s_bar = matmul(r_bar[0], (m, 1), false, x_v, (n, 1), true);
            let stored = spaces.single_pair.get_mut(&(i, p));
            add(stored.expect("i is in p's list"), 1.0, &s_bar);
        }
    }
}

/// The tangent of `singles::parts_adjoint`, from `bar`, `r̄_i^a` at `a + n i`
/// over the pair's list, and its tangent: added to `out`, as the adjoint adds
/// its own, `blocks.ov` left alone without `with_ov`.
///
/// Per end, with M as in [`parts_tangent`] and `ρ = r̄_i`: `M̄_d = Σ_a B̃_ad ρ_a
/// − Σ_m B̃_im r̄_m^d`, made once with its tangent.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(fock.1.ov.len(), fock.0.ov.len()), "F̃_kc^v has F̃_kc's shape")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[debug_requires(eq!(out.t.len(), t[0].len()), "out is the pair's")]
#[debug_requires(eq!(bar[0].len(), blocks.0.n * blocks.0.occ.len()), "bar is over the pair's list")]
#[debug_requires(eq!(bar[1].len(), bar[0].len()), "bar_v has bar's shape")]
pub fn parts_adjoint_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    fock: (&FockBlocks, &FockAdjoint),
    t: [&[f64]; 2],
    bar: [&[f64]; 2],
    out: PairOut<'_>,
) {
    let (naux, n, no) = (blocks.0.naux(), blocks.0.n, blocks.0.occ.len());
    let (d, square, size) = ((naux, n), (n, n), naux * n);
    let vv = [&blocks.0.vv, &blocks.1.vv].map(|vv| swapped(vv, naux, n));
    let mut u_bar = vec![0.0; n * n];
    for (e, end) in ends(blocks, fock, t).enumerate() {
        let (m, u) = (both(&end.m), both(&end.u));
        let rho = bar.map(|bar| &bar[n * end.i..][..n]);

        // r_i ∋ Σ_Kd B̃_ad M_d, and r_m ∋ −Σ_K M_a B̃_im for every m.
        let of_vv = product_v(m, (size, 1), false, rho, (n, 1), true);
        add(&mut out.blocks.vv, 1.0, &swapped(&of_vv, naux, n));
        let of_eo = product_v(m, d, false, bar, (n, no), false);
        add(
            &mut out.blocks.eo[naux * no * e..][..naux * no],
            -1.0,
            &of_eo,
        );
        let mut m_bar = product(both(&vv), (size, n), false, rho, (n, 1), false);
        let second = product(end.eo, (naux, no), false, bar, (n, no), true);
        for (x, y) in m_bar.iter_mut().zip(&second) {
            add(x, -1.0, y);
        }

        // r_i ∋ Σ_c u_ik^ac F̃_kc.
        let of_f = product_v(u, square, true, rho, (n, 1), false);
        for (c, x) in of_f.iter().enumerate() {
            out.fock.ov[end.k + no * c] += x;
        }

        let mut of_u = product_v(both(&m_bar), d, true, end.b_k, d, false);
        let second = product_v(rho, (n, 1), false, both(&end.f_k), (n, 1), true);
        add(&mut of_u, 1.0, &second);
        add(&mut u_bar, 1.0, &oriented(&of_u, e == 1));
        if out.with_ov {
            let of_ov = product_v(both(&m_bar), d, false, u, square, false);
            add(&mut out.blocks.ov[size * end.k..][..size], 1.0, &of_ov);
        }
    }
    // u = 2 t − tᵀ.
    add(out.t, 1.0, &spin_summed(&u_bar, n));
}
