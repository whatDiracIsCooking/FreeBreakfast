//! The T1 dressing and its Coulomb vector to first order, and the reverse's
//! tangent (#6579; `../README.md`, "The CCSD Hessian", "The residual to first
//! order, both ways").
//!
//! - [`dress_tangent`], of `fb_dlpno_ccsd::dress::dress`, and
//!   [`dress_adjoint_tangent`], of `fb_dlpno_ccsd_gradient::dress`'s three
//!   steps backwards;
//! - [`coulomb_tangent`] and [`coulomb_adjoint_tangent`], of the Coulomb
//!   vector `X` and its adjoint.
//!
//! An argument that moves is given with its tangent, as in `own_terms`. A
//! set's own Coulomb vector `j = L⁻¹ 2X` moves with its blocks, in the K frame
//! they turn in, so `j^v` is theirs, [`BlocksAdjoint::coulomb`]. With the
//! metric at rest it is `fitted_coulomb` itself of `X^v`, and backwards
//! `fitted_coulomb_adjoint` itself of `j̄^v`; the metric's share is `blocks`'.
//!
//! Neither tangent has the forward's way out at zero singles: there the
//! dressing is its arguments, and its tangent is not theirs.
//! `notes/dress.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::dress::{FockBlocks, SinglesSlab, coulomb, fitted_coulomb, swapped};
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint};
use fb_dlpno_ccsd_gradient::dress::coulomb_adjoint;

use crate::own_terms::{blocks_agree, both, product, product_v};

/// What the mean field and both index turns read of an undressed set, each
/// with its tangent.
struct Turns {
    /// `B_kc` at [(K, k), c].
    ov_k: [Vec<f64>; 2],
    /// `W_kl = B_kc t_l^c` at [K, k, l], and at [K, l, k].
    w: [Vec<f64>; 2],
    w_k: [Vec<f64>; 2],
    /// `V_ak = B_ac t_k^c` at [K, a, k], and at [K, k, a].
    v: [Vec<f64>; 2],
    v_k: [Vec<f64>; 2],
    /// `j`.
    j: [Vec<f64>; 2],
}

impl Turns {
    fn new(blocks: (&PairBlocks, &BlocksAdjoint), t: [&[f64]; 2], x: &[f64]) -> Turns {
        let (at, at_v) = blocks;
        let (naux, n, no) = (at.naux(), at.n, at.occ.len());
        let ov_k = [&at.ov, &at_v.ov].map(|ov| swapped(ov, naux, n));
        let w = product(both(&ov_k), (naux * no, n), false, t, (n, no), false);
        let v = product([&at.vv, &at_v.vv], (naux * n, n), false, t, (n, no), false);
        Turns {
            w_k: w.each_ref().map(|w| swapped(w, naux, no)),
            v_k: v.each_ref().map(|v| swapped(v, naux, n)),
            ov_k,
            w,
            v,
            j: [fitted_coulomb(at, x), at_v.coulomb.clone()],
        }
    }
}

/// The tangent of `dress(blocks, fock, t, x)`, whose result is `dressed`:
/// `B̃^v` and `F̃^v`, no `coulomb` in the first. `blocks`' tangent has `j^v` in
/// its. The map is linear in the undressed Fock blocks, so `fock_v` is all it
/// takes of them.
///
/// With `F' = F + j·B − (pc|kq) t_k^c`, `W = B_kc t` and `V = B_ac t`:
///
/// `F'^v = F^v + (j·B)^v − (W B)^v`, and with V for a row a;
/// `B̃_ke^v = B_ke^v + W_ke^v`, `F̃_ke^v = F'_ke^v + (F'_kc t_e^c)^v`, and
/// the rows a the same, then less `(t_k^a B̃_k·)^v` and `(t_k^a F̃_k·)^v`.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(blocks.1.coulomb.len(), blocks.0.naux()), "j^v is over the fitting domain")]
#[debug_requires(eq!(dressed.0.ov.len(), blocks.0.ov.len()), "dressed is of the same pair")]
#[debug_requires(eq!(fock_v.ov.len(), dressed.1.ov.len()), "fock_v is the pair's")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.occ.len()), "each occupied orbital has its singles")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[must_use]
pub fn dress_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    dressed: &(PairBlocks, FockBlocks),
    fock_v: &FockAdjoint,
    t: [&[f64]; 2],
    x: &[f64],
) -> (BlocksAdjoint, FockAdjoint) {
    let (at, at_v) = blocks;
    let (naux, n, no) = (at.naux(), at.n, at.occ.len());
    let (vo_size, oo_size) = (naux * n, naux * no);
    let Turns {
        ov_k,
        w,
        w_k,
        v,
        v_k,
        j,
    } = &Turns::new(blocks, t, x);
    let mut out = at_v.clone();
    out.coulomb.fill(0.0);

    // 1. The mean field.
    let mut f = fock_v.clone();
    let oo = [&at.oo[..], &at_v.oo];
    let vv = [&at.vv[..], &at_v.vv];
    let vo = [&at.vo[..], &at_v.vo];
    // −Σ_Kl y[(K, l), p] b[(K, l), q] at (p, q) is of the direct's b[K, p, q].
    for (f, direct, y, b) in [
        (&mut f.ov, both(ov_k), w_k, both(ov_k)),
        (&mut f.oo, oo, w_k, oo),
        (&mut f.vv, vv, v_k, both(ov_k)),
        (&mut f.vo, vo, v_k, oo),
    ] {
        let of_j = product_v(direct, (naux, f.len()), true, both(j), (naux, 1), false);
        add(f, 1.0, &of_j);
        let d = |x: &[f64]| (oo_size, x.len() / oo_size);
        let exchange = product_v(both(y), d(&y[0]), true, b, d(b[0]), false);
        add(f, -1.0, &exchange);
    }

    // 2. The annihilation indices. F'_kc is F̃_kc, and F'_ac is F̃_ac with
    // step 3 undone.
    let (b_at, f_at) = dressed;
    let mut f_vv = f_at.vv.clone();
    add(
        &mut f_vv,
        1.0,
        &matmul(t[0], (n, no), false, &f_at.ov, (no, n), false),
    );
    for (e, &k) in at.ends.iter().enumerate() {
        for (b, y, size) in [
            (&mut out.oo, &w[1], oo_size),
            (&mut out.eo, &w_k[1], oo_size),
            (&mut out.vo, &v[1], vo_size),
        ] {
            add(&mut b[size * e..][..size], 1.0, &y[size * k..][..size]);
        }
        let t_e = t.map(|t| &t[n * k..][..n]);
        let of_oo = product_v([&f_at.ov, &f.ov], (no, n), false, t_e, (n, 1), false);
        add(&mut f.oo[no * e..][..no], 1.0, &of_oo);
        let of_vo = product_v([&f_vv, &f.vv], (n, n), false, t_e, (n, 1), false);
        add(&mut f.vo[n * e..][..n], 1.0, &of_vo);
    }

    // 3. The creation indices, −Σ_k t_k^a (B̃_k·, F̃_k·).
    let hole = |b: [&[f64]; 2], size: usize| product_v(b, (size, no), false, t, (n, no), true);
    let of_vv = hole([&at.ov, &at_v.ov], vo_size);
    add(&mut out.vv, -1.0, &swapped(&of_vv, naux, n));
    for e in 0..2 {
        let oo = [&b_at.oo, &out.oo].map(|oo| &oo[oo_size * e..][..oo_size]);
        let of_vo = hole(oo, naux);
        add(&mut out.vo[vo_size * e..][..vo_size], -1.0, &of_vo);
    }
    for (a, k, q) in [
        (&mut f.vv, [&f_at.ov, &f.ov], n),
        (&mut f.vo, [&f_at.oo, &f.oo], 2),
    ] {
        let of_k = product_v(t, (n, no), false, k.map(Vec::as_slice), (no, q), false);
        add(a, -1.0, &of_k);
    }
    (out, f)
}

/// One field of a quantity and of its tangent.
fn field<T>(x: &[T; 2], of: impl Fn(&T) -> &Vec<f64>) -> [&[f64]; 2] {
    x.each_ref().map(|x| of(x).as_slice())
}

/// `x += scale y` of a quantity and its tangent.
fn add_both(x: [&mut [f64]; 2], scale: f64, y: &[Vec<f64>; 2]) {
    for (x, y) in x.into_iter().zip(y) {
        add(x, scale, y);
    }
}

/// The tangent of `dress::dress_adjoint`: from the dressed quantities'
/// adjoints, `b_bar` and `f_bar` each `[x̄, x̄^v]`, `t̄_k^v` at `a + n k` and
/// `j̄^v` are returned, and the undressed quantities' adjoints' tangents added
/// to `out`, `j̄^v` to its `coulomb`. The first two are the same to the bit
/// without `out`, for which alone `x` and `blocks`' `j^v` are read.
///
/// `dressed` is `dress(blocks, fock, t, x)` and [`dress_tangent`] of it. The
/// five blocks are five arrays, as the adjoint has them, and `b_bar`'s own
/// `coulomb` is not read.
///
/// The three steps are the adjoint's, each intermediate beside its tangent.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(blocks.1.coulomb.len(), blocks.0.naux()), "j^v is over the fitting domain")]
#[debug_requires(eq!(dressed.0.0.ov.len(), blocks.0.ov.len()), "dressed is of the same pair")]
#[debug_requires(blocks_agree((&dressed.0.0, &dressed.1.0)), "the dressed set's tangent has its shapes")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.occ.len()), "each occupied orbital has its singles")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[debug_requires(b_bar.iter().all(|b_bar| blocks_agree((blocks.0, b_bar))), "b_bar is the pair's")]
#[debug_requires(f_bar.iter().all(|f| f.ov.len() == dressed.0.1.ov.len()), "f_bar is the pair's")]
#[must_use]
pub fn dress_adjoint_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    dressed: (&(PairBlocks, FockBlocks), &(BlocksAdjoint, FockAdjoint)),
    t: [&[f64]; 2],
    x: &[f64],
    mut b_bar: [BlocksAdjoint; 2],
    mut f_bar: [FockAdjoint; 2],
    out: Option<&mut (BlocksAdjoint, FockAdjoint)>,
) -> (Vec<f64>, Vec<f64>) {
    let (at, at_v) = blocks;
    let (naux, n, no) = (at.naux(), at.n, at.occ.len());
    let (vo_size, oo_size) = (naux * n, naux * no);
    let ((b, f), (b_v, f_v)) = dressed;
    let mut t_bar = vec![0.0; n * no];

    // 3. The creation indices: ā[a, q] onto the rows k it took t_k^a of.
    let d_t = (n, no);
    let row = |a_bar: [&[f64]; 2], k: [&[f64]; 2], q: usize, t_bar: &mut [f64]| {
        add(
            t_bar,
            -1.0,
            &product_v(a_bar, (n, q), false, k, (no, q), true),
        );
        product(t, d_t, true, a_bar, (n, q), false)
    };
    let back = row(field(&f_bar, |f| &f.vo), [&f.oo, &f_v.oo], 2, &mut t_bar);
    add_both(f_bar.each_mut().map(|f| &mut f.oo[..]), -1.0, &back);
    let back = row(field(&f_bar, |f| &f.vv), [&f.ov, &f_v.ov], n, &mut t_bar);
    add_both(f_bar.each_mut().map(|f| &mut f.ov[..]), -1.0, &back);
    for e in 0..2 {
        let vo_bar = field(&b_bar, |b| &b.vo).map(|b| &b[vo_size * e..][..vo_size]);
        let oo = [&b.oo, &b_v.oo].map(|oo| &oo[oo_size * e..][..oo_size]);
        let back = product_v(vo_bar, (naux, n), true, oo, (naux, no), false);
        add(&mut t_bar, -1.0, &back);
        let back = product(vo_bar, (naux, n), false, t, d_t, false);
        let to = b_bar
            .each_mut()
            .map(|b| &mut b.oo[oo_size * e..][..oo_size]);
        add_both(to, -1.0, &back);
    }
    // B̄_ac at [(K, c), a], beside `ov`'s [(K, c), k].
    let vv_bar = b_bar.each_ref().map(|b| swapped(&b.vv, naux, n));
    let (ca, ov) = ((vo_size, n), [&at.ov[..], &at_v.ov]);
    let back = product_v(both(&vv_bar), ca, true, ov, (vo_size, no), false);
    add(&mut t_bar, -1.0, &back);
    if out.is_some() {
        let back = product_v(both(&vv_bar), ca, false, t, d_t, false);
        add(&mut b_bar[1].ov, -1.0, &back);
    }

    // 2. The annihilation indices. F'_ac is F̃_ac with step 3 undone.
    let mut f_vv = [f.vv.clone(), f_v.vv.clone()];
    let f_ov = [&f.ov[..], &f_v.ov];
    let undone = product(t, d_t, false, f_ov, (no, n), false);
    add_both(f_vv.each_mut().map(Vec::as_mut_slice), 1.0, &undone);
    // W̄_kl at [K, k, l] and at [K, l, k], and V̄_al at [K, a, l].
    let zeros = |size: usize| [(); 2].map(|()| vec![0.0; size * no]);
    let (mut w_bar, mut w_k_bar, mut v_bar) = (zeros(oo_size), zeros(oo_size), zeros(vo_size));
    for (e, &k) in at.ends.iter().enumerate() {
        let t_e = t.map(|t| &t[n * k..][..n]);
        let row = |of_e: [&[f64]; 2], f: [&[f64]; 2], rows: usize, t_bar: &mut [f64]| {
            let back = product_v(f, (rows, n), true, of_e, (rows, 1), false);
            add(&mut t_bar[n * k..][..n], 1.0, &back);
            product(of_e, (rows, 1), false, t_e, (n, 1), true)
        };
        let of_e = field(&f_bar, |f| &f.vo).map(|f| &f[n * e..][..n]);
        let back = row(of_e, both(&f_vv), n, &mut t_bar);
        add_both(f_bar.each_mut().map(|f| &mut f.vv[..]), 1.0, &back);
        let of_e = field(&f_bar, |f| &f.oo).map(|f| &f[no * e..][..no]);
        let back = row(of_e, f_ov, no, &mut t_bar);
        add_both(f_bar.each_mut().map(|f| &mut f.ov[..]), 1.0, &back);
        for (y_bar, b_bar, size) in [
            (&mut w_bar, field(&b_bar, |b| &b.oo), oo_size),
            (&mut w_k_bar, field(&b_bar, |b| &b.eo), oo_size),
            (&mut v_bar, field(&b_bar, |b| &b.vo), vo_size),
        ] {
            for (y, b) in y_bar.iter_mut().zip(b_bar) {
                add(&mut y[size * k..][..size], 1.0, &b[size * e..][..size]);
            }
        }
    }

    // 1. The mean field, and its exchange, −Σ_Kl y[(K, l), p] b[(K, l), q].
    let ov_k = ov.map(|ov| swapped(ov, naux, n));
    let ov_k = both(&ov_k);
    let oo = [&at.oo[..], &at_v.oo];
    let vv = [&at.vv[..], &at_v.vv];
    let mut j_bar = vec![0.0; naux];
    for (f_bar, b) in [
        (field(&f_bar, |f| &f.ov), ov_k),
        (field(&f_bar, |f| &f.oo), oo),
        (field(&f_bar, |f| &f.vv), vv),
        (field(&f_bar, |f| &f.vo), [&at.vo[..], &at_v.vo]),
    ] {
        let pq = f_bar[0].len();
        let back = product_v(b, (naux, pq), false, f_bar, (pq, 1), false);
        add(&mut j_bar, 1.0, &back);
    }
    // ȳ[(K, l), p] of an f̄, p by q.
    let of_exchange = |b: [&[f64]; 2], f_bar: [&[f64]; 2], (p, q): (usize, usize)| {
        product(b, (oo_size, q), false, f_bar, (p, q), true)
    };
    let mut v_k_bar = of_exchange(ov_k, field(&f_bar, |f| &f.vv), (n, n));
    let more = of_exchange(oo, field(&f_bar, |f| &f.vo), (n, 2));
    add_both(v_k_bar.each_mut().map(Vec::as_mut_slice), 1.0, &more);
    for more in [
        of_exchange(ov_k, field(&f_bar, |f| &f.ov), (no, n)),
        of_exchange(oo, field(&f_bar, |f| &f.oo), (no, 2)),
    ] {
        add_both(w_k_bar.each_mut().map(Vec::as_mut_slice), -1.0, &more);
    }
    let turned = w_k_bar.map(|w| swapped(&w, naux, no));
    add_both(w_bar.each_mut().map(Vec::as_mut_slice), 1.0, &turned);
    let turned = v_k_bar.map(|v| swapped(&v, naux, no));
    add_both(v_bar.each_mut().map(Vec::as_mut_slice), -1.0, &turned);
    for (y_bar, b, rows) in [(&w_bar, ov_k, oo_size), (&v_bar, vv, vo_size)] {
        let back = product_v(b, (rows, n), true, both(y_bar), (rows, no), false);
        add(&mut t_bar, 1.0, &back);
    }

    if let Some((b_out, f_out)) = out {
        let [_, mut b_bar] = b_bar;
        b_bar.coulomb.clone_from(&j_bar);
        undressed_blocks(
            blocks,
            t,
            x,
            &f_bar,
            [both(&w_bar), both(&v_bar)],
            &mut b_bar,
        );
        b_out.add(&b_bar);
        f_out.add(&f_bar[1]);
    }
    (t_bar, j_bar)
}

/// Step 1 of [`dress_adjoint_tangent`] onto the blocks: what F′, W and V read
/// of them, from `F̄′`, W̄ at [K, k, l] and V̄ at [K, a, l], into `b_bar`, a
/// tangent.
fn undressed_blocks(
    blocks: (&PairBlocks, &BlocksAdjoint),
    t: [&[f64]; 2],
    x: &[f64],
    f_bar: &[FockAdjoint; 2],
    [w_bar, v_bar]: [[&[f64]; 2]; 2],
    b_bar: &mut BlocksAdjoint,
) {
    let (naux, n, no) = (blocks.0.naux(), blocks.0.n, blocks.0.occ.len());
    let (vo_size, oo_size) = (naux * n, naux * no);
    let at = Turns::new(blocks, t, x);

    // `ov` as [(K, k), c].
    let mut ov_k_bar = product_v(w_bar, (oo_size, no), false, t, (n, no), true);
    let back = product_v(v_bar, (vo_size, no), false, t, (n, no), true);
    add(&mut b_bar.vv, 1.0, &back);
    let [ov, oo, vv, vo] = [
        field(f_bar, |f| &f.ov),
        field(f_bar, |f| &f.oo),
        field(f_bar, |f| &f.vv),
        field(f_bar, |f| &f.vo),
    ];
    // The exchange's b̄[(K, l), q].
    let exchange = |y: &[Vec<f64>; 2], f_bar, (p, q): (usize, usize), b_bar: &mut [f64]| {
        let back = product_v(both(y), (oo_size, p), false, f_bar, (p, q), false);
        add(b_bar, -1.0, &back);
    };
    exchange(&at.w_k, ov, (no, n), &mut ov_k_bar);
    exchange(&at.w_k, oo, (no, 2), &mut b_bar.oo);
    exchange(&at.v_k, vv, (n, n), &mut ov_k_bar);
    exchange(&at.v_k, vo, (n, 2), &mut b_bar.oo);
    for (f_bar, b_bar) in [
        (ov, &mut ov_k_bar),
        (oo, &mut b_bar.oo),
        (vv, &mut b_bar.vv),
        (vo, &mut b_bar.vo),
    ] {
        let dims = (f_bar[0].len(), 1);
        let back = product_v(both(&at.j), (naux, 1), false, f_bar, dims, true);
        add(b_bar, 1.0, &back);
    }
    add(&mut b_bar.ov, 1.0, &swapped(&ov_k_bar, naux, no));
}

/// `slabs` with the values `values`.
fn with_values(slabs: &[SinglesSlab], values: &[Vec<f64>]) -> Vec<SinglesSlab> {
    let of = |(slab, values): (&SinglesSlab, &Vec<f64>)| SinglesSlab {
        aux: slab.aux.clone(),
        values: values.clone(),
    };
    slabs.iter().zip(values).map(of).collect()
}

/// The tangent of `coulomb(slabs, t1, naux)`, `X_K = Σ_mc (m c|K) t_m^c`:
/// `X^v = X[t^v] + X[(m c|K)^v]`, the function itself with one argument
/// replaced. `slabs` go with their values' tangent, `None` for slabs held
/// still.
#[debug_requires(eq!(slabs.0.len(), t1[0].len()), "each LMO has its singles")]
#[debug_requires(eq!(t1[1].len(), t1[0].len()), "each LMO has its singles' tangent")]
#[debug_requires(slabs.1.is_none_or(|s| eq!(s.len(), slabs.0.len())), "each slab has its tangent")]
#[must_use]
pub fn coulomb_tangent(
    slabs: (&[SinglesSlab], Option<&[Vec<f64>]>),
    t1: [&[Vec<f64>]; 2],
    naux: usize,
) -> Vec<f64> {
    let mut out = coulomb(slabs.0, t1[1], naux);
    if let Some(values_v) = slabs.1 {
        let of_slabs = coulomb(&with_values(slabs.0, values_v), t1[0], naux);
        add(&mut out, 1.0, &of_slabs);
    }
    out
}

/// The tangent of `dress::coulomb_adjoint`: `t̄_m^v = (m c|K) X̄^v +
/// (m c|K)^v X̄` into `t1_bar`, and `(t_m X̄ᵀ)^v` into `slabs_bar` if there
/// is one, each by the adjoint itself.
#[debug_requires(eq!(slabs.0.len(), t1[0].len()), "each LMO has its singles")]
#[debug_requires(eq!(t1[1].len(), t1[0].len()), "each LMO has its singles' tangent")]
#[debug_requires(slabs.1.is_none_or(|s| eq!(s.len(), slabs.0.len())), "each slab has its tangent")]
#[debug_requires(eq!(x_bar[1].len(), x_bar[0].len()), "X̄^v has X̄'s shape")]
#[debug_requires(eq!(t1_bar.len(), t1[0].len()), "each LMO has its adjoint")]
#[debug_requires(slabs_bar.as_ref().is_none_or(|s| eq!(s.len(), slabs.0.len())), "each slab has its adjoint")]
pub fn coulomb_adjoint_tangent(
    slabs: (&[SinglesSlab], Option<&[Vec<f64>]>),
    t1: [&[Vec<f64>]; 2],
    x_bar: [&[f64]; 2],
    t1_bar: &mut [Vec<f64>],
    mut slabs_bar: Option<&mut [Vec<f64>]>,
) {
    let to = slabs_bar.as_deref_mut();
    coulomb_adjoint(slabs.0, t1[0], x_bar[1], t1_bar, to);
    if let Some(values_v) = slabs.1 {
        let moved = with_values(slabs.0, values_v);
        coulomb_adjoint(&moved, t1[0], x_bar[0], t1_bar, None);
    }
    if slabs_bar.is_some() {
        // t̄ does not read the singles.
        let mut unread: Vec<Vec<f64>> = t1_bar.iter().map(|t| vec![0.0; t.len()]).collect();
        coulomb_adjoint(slabs.0, t1[1], x_bar[0], &mut unread, slabs_bar);
    }
}
