//! The T1 dressing backwards (#6203; `../README.md`, "The CCSD gradient",
//! "The dressing backwards"): from the dressed blocks' and Fock blocks'
//! adjoints to the undressed ones', the singles' and the Coulomb vector's.
//!
//! - [`dress_adjoint`], of `fb_dlpno_ccsd::dress::dress`, its three steps in
//!   the opposite order;
//! - [`fitted_coulomb_adjoint`], of `fitted_coulomb`: one pair's `j̄` into
//!   `X̄` over the whole fitting set;
//! - [`coulomb_adjoint`], of `coulomb`: `X̄`, once every pair is in it, to
//!   each LMO's singles and slab.
//!
//! The forward returns its arguments when every single is zero. Nothing here
//! does: the singles' adjoint is not zero there. `notes/dress.md` is the
//! account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::{FockBlocks, SinglesSlab, fitted_coulomb, swapped};
use fb_dlpno_ccsd::linalg::{add, matmul, solve_lower};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;

use crate::adjoint::{BlocksAdjoint, FockAdjoint};

/// The adjoint of `dress(blocks, fock, t, x)`, whose result is `dressed`:
/// from the dressed quantities' `b_bar` and `f_bar`, `t̄_k^a` at `a + n k` and
/// `j̄` are returned, and the undressed quantities' adjoints added to `out`,
/// `j̄` to its `coulomb`. `None` is the Λ iterations' path, the same two to
/// the bit; `x` is read for `out` alone.
///
/// The map is linear in the undressed Fock blocks, so they are no argument.
/// The five blocks are taken as five arrays: that `eo` and `vo` are copies of
/// `oo` and `ov` is for whoever unfits them. `b_bar`'s own `coulomb` is not
/// read: a dressed set has none.
#[debug_requires(eq!(t.len(), blocks.n * blocks.occ.len()), "each occupied orbital has its singles")]
#[debug_requires(eq!(dressed.0.ov.len(), blocks.ov.len()), "dressed is of the same pair")]
#[debug_requires(eq!(b_bar.ov.len(), blocks.ov.len()), "b_bar is over the pair's lists")]
#[debug_requires(eq!(b_bar.vv.len(), blocks.vv.len()), "b_bar is over the pair's space")]
#[debug_requires(eq!(f_bar.ov.len(), dressed.1.ov.len()), "f_bar is the pair's")]
#[must_use]
pub fn dress_adjoint(
    blocks: &PairBlocks,
    dressed: &(PairBlocks, FockBlocks),
    t: &[f64],
    x: &[f64],
    mut b_bar: BlocksAdjoint,
    mut f_bar: FockAdjoint,
    out: Option<&mut (BlocksAdjoint, FockAdjoint)>,
) -> (Vec<f64>, Vec<f64>) {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (vo_size, oo_size) = (naux * n, naux * no);
    let (b, f) = dressed;
    let mut t_bar = vec![0.0; n * no];

    // 3. The creation indices, where a row a took −Σ_k t_k^a of a row k. Of
    // what they read, F̃_kc is F'_kc: no later step moves it.
    for (a_bar, k_bar, f, q) in [
        (&f_bar.vo, &mut f_bar.oo, &f.oo, 2),
        (&f_bar.vv, &mut f_bar.ov, &f.ov, n),
    ] {
        let back = matmul(a_bar, (n, q), false, f, (no, q), true);
        add(&mut t_bar, -1.0, &back);
        let back = matmul(t, (n, no), true, a_bar, (n, q), false);
        add(k_bar, -1.0, &back);
    }
    for e in 0..2 {
        let vo_bar = &b_bar.vo[vo_size * e..][..vo_size];
        let oo = &b.oo[oo_size * e..][..oo_size];
        let back = matmul(vo_bar, (naux, n), true, oo, (naux, no), false);
        add(&mut t_bar, -1.0, &back);
        let back = matmul(vo_bar, (naux, n), false, t, (n, no), false);
        add(&mut b_bar.oo[oo_size * e..][..oo_size], -1.0, &back);
    }
    // B̄_ac at [(K, c), a], beside `ov`'s [(K, c), k].
    let vv_bar = swapped(&b_bar.vv, naux, n);
    let ca = (vo_size, n);
    let back = matmul(&vv_bar, ca, true, &blocks.ov, (vo_size, no), false);
    add(&mut t_bar, -1.0, &back);
    if out.is_some() {
        let back = matmul(&vv_bar, ca, false, t, (n, no), false);
        add(&mut b_bar.ov, -1.0, &back);
    }

    // 2. The annihilation indices, where end e took t_e^c of the index c.
    // F'_ac is F̃_ac with step 3 undone.
    let mut f_vv = f.vv.clone();
    let undone = matmul(t, (n, no), false, &f.ov, (no, n), false);
    add(&mut f_vv, 1.0, &undone);
    // W̄_kl at [K, k, l] and at [K, l, k], and V̄_al at [K, a, l].
    let mut w_bar = vec![0.0; oo_size * no];
    let mut w_k_bar = vec![0.0; oo_size * no];
    let mut v_bar = vec![0.0; vo_size * no];
    for (e, &k) in blocks.ends.iter().enumerate() {
        let t_e = &t[n * k..][..n];
        for (f_bar, below, f, rows) in [
            (&f_bar.vo, &mut f_bar.vv, &f_vv, n),
            (&f_bar.oo, &mut f_bar.ov, &f.ov, no),
        ] {
            let of_e = &f_bar[rows * e..][..rows];
            let back = matmul(f, (rows, n), true, of_e, (rows, 1), false);
            add(&mut t_bar[n * k..][..n], 1.0, &back);
            let back = matmul(of_e, (rows, 1), false, t_e, (n, 1), true);
            add(below, 1.0, &back);
        }
        for (y_bar, b_bar, size) in [
            (&mut w_bar, &b_bar.oo, oo_size),
            (&mut w_k_bar, &b_bar.eo, oo_size),
            (&mut v_bar, &b_bar.vo, vo_size),
        ] {
            let of_e = &b_bar[size * e..][..size];
            add(&mut y_bar[size * k..][..size], 1.0, of_e);
        }
    }

    // 1. The mean field, F' = F + J·B − (pc|kq) t_k^c. The exchange is
    // −Σ_Kl y[(K, l), p] b[(K, l), q], y being W or V.
    let ov_k = swapped(&blocks.ov, naux, n);
    let mut j_bar = vec![0.0; naux];
    for (f_bar, b) in [
        (&f_bar.ov, &ov_k),
        (&f_bar.oo, &blocks.oo),
        (&f_bar.vv, &blocks.vv),
        (&f_bar.vo, &blocks.vo),
    ] {
        let pq = f_bar.len();
        let back = matmul(b, (naux, pq), false, f_bar, (pq, 1), false);
        add(&mut j_bar, 1.0, &back);
    }
    // ȳ[(K, l), p] of `f_bar`, p by q.
    let of_exchange = |b: &[f64], f_bar: &[f64], (p, q): (usize, usize)| {
        matmul(b, (oo_size, q), false, f_bar, (p, q), true)
    };
    add(&mut w_k_bar, -1.0, &of_exchange(&ov_k, &f_bar.ov, (no, n)));
    add(
        &mut w_k_bar,
        -1.0,
        &of_exchange(&blocks.oo, &f_bar.oo, (no, 2)),
    );
    add(&mut w_bar, 1.0, &swapped(&w_k_bar, naux, no));
    let mut v_k_bar = of_exchange(&ov_k, &f_bar.vv, (n, n));
    add(
        &mut v_k_bar,
        1.0,
        &of_exchange(&blocks.oo, &f_bar.vo, (n, 2)),
    );
    add(&mut v_bar, -1.0, &swapped(&v_k_bar, naux, no));
    for (y_bar, b, rows) in [(&w_bar, &ov_k, oo_size), (&v_bar, &blocks.vv, vo_size)] {
        let back = matmul(b, (rows, n), true, y_bar, (rows, no), false);
        add(&mut t_bar, 1.0, &back);
    }

    if let Some((b_out, f_out)) = out {
        b_bar.coulomb.clone_from(&j_bar);
        undressed_blocks(blocks, t, x, &f_bar, [&w_bar, &v_bar], &mut b_bar);
        b_out.add(&b_bar);
        f_out.add(&f_bar);
    }
    (t_bar, j_bar)
}

/// Step 1 of [`dress_adjoint`] onto the blocks: what F′ and `W = B t`, `V =
/// B t` read of them, from F̄′ and from W̄ at [K, k, l] and V̄ at [K, a, l].
fn undressed_blocks(
    blocks: &PairBlocks,
    t: &[f64],
    x: &[f64],
    f_bar: &FockAdjoint,
    [w_bar, v_bar]: [&[f64]; 2],
    b_bar: &mut BlocksAdjoint,
) {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (vo_size, oo_size) = (naux * n, naux * no);
    let j = fitted_coulomb(blocks, x);
    // W and V as the forward forms them, then with l before k or a.
    let ov_k = swapped(&blocks.ov, naux, n);
    let w = matmul(&ov_k, (oo_size, n), false, t, (n, no), false);
    let v = matmul(&blocks.vv, (vo_size, n), false, t, (n, no), false);
    let (w_k, v_k) = (swapped(&w, naux, no), swapped(&v, naux, n));

    // `ov` as [(K, k), c].
    let mut ov_k_bar = matmul(w_bar, (oo_size, no), false, t, (n, no), true);
    let back = matmul(v_bar, (vo_size, no), false, t, (n, no), true);
    add(&mut b_bar.vv, 1.0, &back);
    // The exchange's b̄[(K, l), q].
    let exchange = |y: &[f64], f_bar: &[f64], (p, q): (usize, usize), b_bar: &mut [f64]| {
        let back = matmul(y, (oo_size, p), false, f_bar, (p, q), false);
        add(b_bar, -1.0, &back);
    };
    exchange(&w_k, &f_bar.ov, (no, n), &mut ov_k_bar);
    exchange(&w_k, &f_bar.oo, (no, 2), &mut b_bar.oo);
    exchange(&v_k, &f_bar.vv, (n, n), &mut ov_k_bar);
    exchange(&v_k, &f_bar.vo, (n, 2), &mut b_bar.oo);
    for (f_bar, b_bar) in [
        (&f_bar.ov, &mut ov_k_bar),
        (&f_bar.oo, &mut b_bar.oo),
        (&f_bar.vv, &mut b_bar.vv),
        (&f_bar.vo, &mut b_bar.vo),
    ] {
        let dims = (f_bar.len(), 1);
        add(b_bar, 1.0, &matmul(&j, (naux, 1), false, f_bar, dims, true));
    }
    add(&mut b_bar.ov, 1.0, &swapped(&ov_k_bar, naux, no));
}

/// The adjoint of `fitted_coulomb(blocks, x)`, `j = L⁻¹ 2X`, at a fixed
/// metric: `X̄_K += 2 (L⁻ᵀ j̄)_K` into `x_bar`, over every fitting function.
/// The metric's share of j is in M, with the blocks' (`../README.md`, "The
/// fitted blocks").
#[debug_requires(eq!(j_bar.len(), blocks.naux()), "j_bar is over the fitting domain")]
#[debug_requires(blocks.aux.iter().all(|&k| k < x_bar.len()), "x_bar is over every fitting function")]
pub fn fitted_coulomb_adjoint(blocks: &PairBlocks, j_bar: &[f64], x_bar: &mut [f64]) {
    let mut back = j_bar.to_vec();
    solve_lower(&blocks.metric, blocks.naux(), true, &mut back);
    for (&k, x) in blocks.aux.iter().zip(&back) {
        x_bar[k] += 2.0 * x;
    }
}

/// The adjoint of `coulomb(slabs, t1, naux)`: `t̄_m^c += Σ_K (m c|K) X̄_K` into
/// `t1_bar`, and `(m c|K)‾ += t_m^c X̄_K` into `slabs_bar`, each
/// `SinglesSlab::values`' layout. `None` is the Λ iterations' path.
#[debug_requires(eq!(slabs.len(), t1.len()), "each LMO has its singles")]
#[debug_requires(eq!(t1_bar.len(), t1.len()), "each LMO has its adjoint")]
#[debug_requires(slabs_bar.as_ref().is_none_or(|s| eq!(s.len(), slabs.len())), "each slab has its adjoint")]
pub fn coulomb_adjoint(
    slabs: &[SinglesSlab],
    t1: &[Vec<f64>],
    x_bar: &[f64],
    t1_bar: &mut [Vec<f64>],
    mut slabs_bar: Option<&mut [Vec<f64>]>,
) {
    for (m, (slab, t)) in slabs.iter().zip(t1).enumerate() {
        let of_slab: Vec<f64> = slab.aux.iter().map(|&k| x_bar[k]).collect();
        let (n, nk) = (t.len(), of_slab.len());
        let back = matmul(&slab.values, (n, nk), false, &of_slab, (nk, 1), false);
        add(&mut t1_bar[m], 1.0, &back);
        if let Some(slabs_bar) = slabs_bar.as_deref_mut() {
            let back = matmul(t, (n, 1), false, &of_slab, (nk, 1), true);
            add(&mut slabs_bar[m], 1.0, &back);
        }
    }
}
