//! The one-index terms, the hole–hole ladder and `hole_fock` to first order,
//! both ways (#6583; `../README.md`, "The CCSD Hessian", "The residual to
//! first order, both ways").
//!
//! Forwards, `fb_dlpno_ccsd::r2_fock`'s steps: [`parts_tangent`], then
//! `r2_fock::hole_fock` itself of those tangents, being linear, then
//! [`fock_term_tangent`]. Backwards, `fb_dlpno_ccsd_gradient::fock`'s:
//! [`fock_term_adjoint_tangent`], `hole_fock_adjoint` itself on the
//! [`CouplingsAdjoint`] of tangents, then [`parts_adjoint_tangent`], whose
//! last step, [`exchange_adjoint_tangent`], is apart as there.
//!
//! An argument that moves is given with its tangent, as in `own_terms`.
//! `notes/fock.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::dress::swapped;
use fb_dlpno_ccsd::linalg::{add, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_fock::FockParts;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::fock::{Couplings, CouplingsAdjoint, PairOut};

use crate::own_terms::{
    blocks_agree, both, product, product_v, sandwiched_adjoint_tangent, sandwiched_tangent,
};

/// The tangents of what [`Couplings`] holds.
#[derive(Clone, Copy, Debug)]
pub struct CouplingsTangent<'a> {
    /// Every pair's [`parts_tangent`].
    pub parts: &'a [FockParts],
    /// `r2_fock::hole_fock` of them, `n_lmo × n_lmo`.
    pub hole_fock: &'a [f64],
    /// Every pair's doubles', a weak pair's too.
    pub t2: &'a [Vec<f64>],
}

/// `B_kc` and its tangent of the occupied orbital at position `k`.
fn ov_of<'a>((blocks, blocks_v): (&'a PairBlocks, &'a BlocksAdjoint), k: usize) -> [&'a [f64]; 2] {
    let size = blocks.naux() * blocks.n;
    [blocks.ov_of(k), &blocks_v.ov[size * k..][..size]]
}

/// `K = (ia|jb)` and its tangent.
fn exchange(blocks: (&PairBlocks, &BlocksAdjoint)) -> [Vec<f64>; 2] {
    let d = (blocks.0.naux(), blocks.0.n);
    let [i, j] = blocks.0.ends;
    product(ov_of(blocks, i), d, true, ov_of(blocks, j), d, false)
}

/// The two ends' halves of `x`, `vo` or `oo`, and of its tangent.
fn ends_of(x: [&[f64]; 2], size: usize) -> [[&[f64]; 2]; 2] {
    [0, 1].map(|e| x.map(|x| &x[size * e..][..size]))
}

/// The tangent of `r2_fock::parts`, pair ij's: its `f_vv` and `f_oo` are
/// `fock_v`'s, the rest the product rule over the blocks and `t`,
///
/// `W^v = (o_iᵀ o_j)^v + Σ_Kcd (B_kc t_cd B_ld)^v`,
/// `particle^v = (u Kᵀ)^v`, and `+ (uᵀ K)^v` for i ≠ j,
/// `hole^v = Σ_Kd (B_kd z_d)^v`, `z^v = (B_i u)^v`, or `(B_j uᵀ)^v`.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(fock_v.vv.len(), blocks.0.n * blocks.0.n), "fock_v is the pair's")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[must_use]
pub fn parts_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    fock_v: &FockAdjoint,
    t: [&[f64]; 2],
) -> FockParts {
    let (at, at_v) = blocks;
    let (naux, n, no) = (at.naux(), at.n, at.occ.len());
    let (d, d_oo, square, rows) = ((naux, n), (naux, no), (n, n), (naux * n, no));
    let [i, j] = at.ends;
    let diagonal = i == j;
    let u = t.map(|t| spin_summed(t, n));
    let ov = [&at.ov[..], &at_v.ov];

    let [oo_i, oo_j] = ends_of([&at.oo, &at_v.oo], naux * no);
    let mut w = product_v(oo_i, d_oo, true, oo_j, d_oo, false);
    let ov_k = ov.map(|ov| swapped(ov, naux, n));
    let y = product(both(&ov_k), (naux * no, n), false, t, square, false);
    let y = y.map(|y| swapped(&y, naux, no));
    add(
        &mut w,
        1.0,
        &product_v(both(&y), rows, true, ov, rows, false),
    );

    let k = exchange(blocks);
    let mut particle = product_v(both(&u), square, false, both(&k), square, true);
    let mut hole = vec![0.0; 2 * no];
    let share = |end: usize, transpose: bool| {
        let z = product(ov_of(blocks, end), d, false, both(&u), square, transpose);
        product_v(ov, rows, true, both(&z), (naux * n, 1), false)
    };
    hole[no..].copy_from_slice(&share(i, false));
    if !diagonal {
        let second = product_v(both(&u), square, true, both(&k), square, false);
        add(&mut particle, 1.0, &second);
        hole[..no].copy_from_slice(&share(j, true));
    }
    let [vo_i, vo_j] = ends_of([&at.vo, &at_v.vo], naux * n);
    FockParts {
        driving: product_v(vo_i, d, true, vo_j, d, false),
        f_vv: fock_v.vv.clone(),
        f_oo: fock_v.oo.clone(),
        w,
        particle,
        hole,
    }
}

/// Which `G_ke` the coefficients of `t_kl` and of `t_lk` take, each with a
/// minus, for the pair of the LMOs `ends`: `(k, e)`, e an end. For k = l
/// there is no second.
fn brackets(ends: [usize; 2], [k, l]: [usize; 2]) -> [Vec<(usize, usize)>; 2] {
    let of = |k: usize, l: usize| {
        let left = (k == ends[0]).then_some((l, 1));
        let right = (l == ends[1]).then_some((k, 0));
        left.into_iter().chain(right).collect()
    };
    [of(k, l), if k == l { Vec::new() } else { of(l, k) }]
}

/// The error of a cut that skips couplings.
fn no_cut(f_cut: f64) -> Result<()> {
    if f_cut == 0.0 {
        return Ok(());
    }
    Err(Error::unsupported(format!(
        "the residual's tangent at f_cut = {f_cut:e}: it is of every coupling, f_cut = 0"
    )))
}

/// One neighbour q of the pair, as both directions meet it.
struct Neighbour {
    /// `t_q` and `t_qᵀ`, each with its tangent.
    t: [[Vec<f64>; 2]; 2],
    /// Their coefficients `c₀` and `c₁` with their tangents, zero where
    /// k = l has no second.
    c: [[f64; 2]; 2],
    /// Where in W each is read.
    of_w: [usize; 2],
    /// Which `G_ke` each reads.
    of_g: [Vec<(usize, usize)>; 2],
}

impl Neighbour {
    fn new(
        bases: &Bases,
        p: usize,
        q: usize,
        (at, at_v): (&Couplings<'_>, &CouplingsTangent<'_>),
    ) -> Neighbour {
        let (m, no, n_lmo) = (bases.pair[q].len(), bases.occ[p].len(), bases.n_lmo);
        let ([k, l], ends) = (bases.pairs[q], bases.pairs[p]);
        let place = |k: usize| bases.occ[p].partition_point(|&x| x < k);
        let of_w = [place(k) + no * place(l), place(l) + no * place(k)];
        let of_g = brackets(ends, [k, l]);
        let from = [
            (&at.parts[p], at.hole_fock),
            (&at_v.parts[p], at_v.hole_fock),
        ];
        let coefficient = |order: usize| {
            from.map(|(own, g)| {
                if order == 1 && k == l {
                    return 0.0;
                }
                let of =
                    |&(k, e): &(usize, usize)| own.f_oo[place(k) + no * e] + g[k + n_lmo * ends[e]];
                own.w[of_w[order]] - of_g[order].iter().map(of).sum::<f64>()
            })
        };
        let t = [&at.t2[q], &at_v.t2[q]];
        Neighbour {
            t: [t.map(Clone::clone), t.map(|t| transposed(t, (m, m)))],
            c: [coefficient(0), coefficient(1)],
            of_w,
            of_g,
        }
    }

    /// `c₀ t_q + c₁ t_qᵀ` and its tangent.
    fn summed(&self) -> [Vec<f64>; 2] {
        let mut out = [(); 2].map(|()| vec![0.0; self.t[0][0].len()]);
        for ([t, t_v], [c, c_v]) in self.t.iter().zip(self.c) {
            add(&mut out[0], c, t);
            add(&mut out[1], c, t_v);
            add(&mut out[1], c_v, t);
        }
        out
    }
}

/// `A = F̃_vv − Σ_q S particle_q Sᵀ` of pair `p` and its tangent.
fn particle_fock(
    bases: (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    (at, at_v): (&Couplings<'_>, &CouplingsTangent<'_>),
) -> [Vec<f64>; 2] {
    let mut a = [at.parts[p].f_vv.clone(), at_v.parts[p].f_vv.clone()];
    for &q in bases.0.neighbours(p) {
        let x = [&at.parts[q].particle[..], &at_v.parts[q].particle];
        add(&mut a[0], -1.0, &bases.0.sandwiched(p, q, x[0]));
        add(&mut a[1], -1.0, &sandwiched_tangent(bases, p, q, x));
    }
    a
}

/// The tangent of `r2_fock::fock_term` for pair `p`:
///
/// `R^v = driving^v + (t Aᵀ + A t)^v + Σ_q (S (c₀ t_q + c₁ t_qᵀ) Sᵀ)^v`,
///
/// A, `c₀` and `c₁` made once with their tangents.
///
/// # Errors
///
/// [`Error::unsupported`] for an `f_cut` other than zero: which couplings the
/// forward skips depends on the doubles, and the term then steps.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(at.0.parts.len(), at.0.t2.len()), "each pair has its parts and doubles")]
#[debug_requires(eq!(at.1.parts.len(), at.0.parts.len()), "each pair has its parts' tangent")]
#[debug_requires(eq!(at.1.t2.len(), at.0.t2.len()), "each pair has its doubles' tangent")]
#[debug_requires(eq!(at.1.hole_fock.len(), at.0.hole_fock.len()), "G^v has G's shape")]
pub fn fock_term_tangent(
    bases: (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    at: (&Couplings<'_>, &CouplingsTangent<'_>),
) -> Result<Vec<f64>> {
    no_cut(at.0.f_cut)?;
    let n = bases.0.pair[p].len();
    let square = (n, n);
    let mut out = at.1.parts[p].driving.clone();
    for &q in bases.0.neighbours(p) {
        let x = Neighbour::new(bases.0, p, q, at).summed();
        add(&mut out, 1.0, &sandwiched_tangent(bases, p, q, both(&x)));
    }
    let a = particle_fock(bases, p, at);
    let t = [&at.0.t2[p][..], &at.1.t2[p]];
    add(
        &mut out,
        1.0,
        &product_v(t, square, false, both(&a), square, true),
    );
    add(
        &mut out,
        1.0,
        &product_v(both(&a), square, false, t, square, false),
    );
    Ok(out)
}

/// The tangent of `fock::fock_term_adjoint` for pair `p`, from its multiplier
/// `r_bar`, `Λ` and `Λ^v`: added to `out`, to `t2_bar`, and to `spaces_bar`
/// if there is one, as the adjoint adds its own.
///
/// # Errors
///
/// As [`fock_term_tangent`].
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(at.0.parts.len(), at.0.t2.len()), "each pair has its parts and doubles")]
#[debug_requires(eq!(at.1.parts.len(), at.0.parts.len()), "each pair has its parts' tangent")]
#[debug_requires(eq!(at.1.t2.len(), at.0.t2.len()), "each pair has its doubles' tangent")]
#[debug_requires(eq!(at.1.hole_fock.len(), at.0.hole_fock.len()), "G^v has G's shape")]
#[debug_requires(eq!(t2_bar.len(), at.0.t2.len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar[0].len(), at.0.t2[p].len()), "r_bar is over p's orbitals")]
#[debug_requires(eq!(r_bar[1].len(), r_bar[0].len()), "r_bar_v has r_bar's shape")]
pub fn fock_term_adjoint_tangent(
    bases: (&Bases, Option<&SpacesAdjoint>),
    p: usize,
    at: (&Couplings<'_>, &CouplingsTangent<'_>),
    r_bar: [&[f64]; 2],
    out: &mut CouplingsAdjoint,
    t2_bar: &mut [Vec<f64>],
    mut spaces_bar: Option<&mut SpacesAdjoint>,
) -> Result<()> {
    no_cut(at.0.f_cut)?;
    let (n, no, n_lmo) = (bases.0.pair[p].len(), bases.0.occ[p].len(), bases.0.n_lmo);
    let (square, ends) = ((n, n), bases.0.pairs[p]);
    let place = |k: usize| bases.0.occ[p].partition_point(|&x| x < k);

    // t̄_p = Λ A + Aᵀ Λ, and Ā = Λᵀ t + Λ tᵀ.
    let a = particle_fock(bases, p, at);
    let t = [&at.0.t2[p][..], &at.1.t2[p]];
    let of_t = [
        product_v(r_bar, square, false, both(&a), square, false),
        product_v(both(&a), square, true, r_bar, square, false),
    ];
    of_t.iter().for_each(|x| add(&mut t2_bar[p], 1.0, x));
    let mut a_bar = product(r_bar, square, true, t, square, false);
    let second = product(r_bar, square, false, t, square, true);
    for (x, y) in a_bar.iter_mut().zip(&second) {
        add(x, 1.0, y);
    }
    add(&mut out.parts[p].driving, 1.0, r_bar[1]);
    add(&mut out.parts[p].f_vv, 1.0, &a_bar[1]);
    a_bar.iter_mut().flatten().for_each(|x| *x = -*x);

    for &q in bases.0.neighbours(p) {
        let m = bases.0.pair[q].len();
        let x = [&at.0.parts[q].particle[..], &at.1.parts[q].particle];
        let to = spaces_bar.as_deref_mut();
        let back = sandwiched_adjoint_tangent(bases, p, q, x, both(&a_bar), to);
        add(&mut out.parts[q].particle, 1.0, &back);

        // Z = Sᵀ Λ S and Z^v: t̄_q and both coefficients' adjoints.
        let of_q = Neighbour::new(bases.0, p, q, at);
        let (x, to) = (of_q.summed(), spaces_bar.as_deref_mut());
        let z_v = sandwiched_adjoint_tangent(bases, p, q, both(&x), r_bar, to);
        let z = [bases.0.sandwiched(q, p, r_bar[0]), z_v];
        let turned = z.each_ref().map(|z| transposed(z, (m, m)));
        for (z, [c, c_v]) in [&z, &turned].into_iter().zip(of_q.c) {
            add(&mut t2_bar[q], c, &z[1]);
            add(&mut t2_bar[q], c_v, &z[0]);
        }
        let [k, l] = bases.0.pairs[q];
        for order in 0..if k == l { 1 } else { 2 } {
            let t = &of_q.t[order];
            let c_bar_v = product_v(both(&z), (m * m, 1), true, both(t), (m * m, 1), false)[0];
            out.parts[p].w[of_q.of_w[order]] += c_bar_v;
            for &(k, e) in &of_q.of_g[order] {
                out.parts[p].f_oo[place(k) + no * e] -= c_bar_v;
                out.hole_fock[k + n_lmo * ends[e]] -= c_bar_v;
            }
        }
    }
    Ok(())
}

/// The tangent of `fock::parts_adjoint`, from `bar`, a pair's in
/// [`CouplingsAdjoint`] after `hole_fock_adjoint`, and its tangent: added to
/// `out`, as the adjoint adds its own, `blocks.ov` left alone without
/// `with_ov`.
#[debug_requires(blocks_agree(blocks), "the blocks' tangent has their shapes")]
#[debug_requires(eq!(t[0].len(), blocks.0.n * blocks.0.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(t[1].len(), t[0].len()), "t_v has t's shape")]
#[debug_requires(eq!(out.t.len(), t[0].len()), "out is the pair's")]
#[debug_requires(eq!(bar[0].driving.len(), t[0].len()), "bar is the pair's")]
#[debug_requires(eq!(bar[1].driving.len(), t[0].len()), "bar_v is the pair's")]
pub fn parts_adjoint_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    t: [&[f64]; 2],
    bar: [&FockParts; 2],
    out: PairOut<'_>,
) {
    let (at, at_v) = blocks;
    let (naux, n, no) = (at.naux(), at.n, at.occ.len());
    let (d, square, rows) = ((naux, n), (n, n), (naux * n, no));
    let [i, j] = at.ends;
    let diagonal = i == j;
    let u = t.map(|t| spin_summed(t, n));
    let ov = [&at.ov[..], &at_v.ov];

    add(&mut out.fock.vv, 1.0, &bar[1].f_vv);
    add(&mut out.fock.oo, 1.0, &bar[1].f_oo);

    // driving = v_iᵀ v_j, and W ∋ o_iᵀ o_j.
    let ends = |x: [&[f64]; 2], q: usize, bar: [&[f64]; 2], out: &mut [f64]| {
        let (d, inner, size) = ((naux, q), (q, q), naux * q);
        let [x_i, x_j] = ends_of(x, size);
        let (out_i, out_j) = out.split_at_mut(size);
        add(out_i, 1.0, &product_v(x_j, d, false, bar, inner, true));
        add(out_j, 1.0, &product_v(x_i, d, false, bar, inner, false));
    };
    let driving = bar.map(|bar| &bar.driving[..]);
    ends([&at.vo, &at_v.vo], n, driving, &mut out.blocks.vo);
    let w_bar = bar.map(|bar| &bar.w[..]);
    ends([&at.oo, &at_v.oo], no, w_bar, &mut out.blocks.oo);

    // W ∋ Σ_Kcd t_cd B_kc B_ld, by Σ_k B_kc W̄_kl at [(K, l), c].
    let ov_k = ov.map(|ov| swapped(ov, naux, n));
    let left = product(ov, rows, false, w_bar, (no, no), false);
    let left = left.map(|x| swapped(&x, naux, n));
    let long = (naux * no, n);
    let of_t = product_v(both(&left), long, true, both(&ov_k), long, false);
    add(out.t, 1.0, &of_t);
    if out.with_ov {
        for transpose in [false, true] {
            // Σ_c B_kc t_cd W̄_kl on B_ld, and Σ_d B_ld t_cd W̄_kl on B_kc.
            let y = product(both(&ov_k), long, false, t, square, transpose);
            let y = y.map(|y| swapped(&y, naux, no));
            let of_ov = product_v(both(&y), rows, false, w_bar, (no, no), transpose);
            add(&mut out.blocks.ov, 1.0, &of_ov);
        }
    }

    // particle = u Kᵀ, and + uᵀ K for i ≠ j.
    let k = exchange(blocks);
    let particle = bar.map(|bar| &bar.particle[..]);
    let mut u_bar = product_v(particle, square, false, both(&k), square, false);
    if !diagonal {
        let second = product_v(both(&k), square, false, particle, square, true);
        add(&mut u_bar, 1.0, &second);
    }
    if out.with_ov {
        let mut k_bar = product(particle, square, true, both(&u), square, false);
        if !diagonal {
            let second = product(both(&u), square, false, particle, square, false);
            for (x, y) in k_bar.iter_mut().zip(&second) {
                add(x, 1.0, y);
            }
        }
        exchange_adjoint_tangent(blocks, both(&k_bar), out.blocks);
    }

    // hole = Σ_Kd B_kd z_d: z = B_i u at the second end, B_j uᵀ at the first.
    let ends = [(i, false, no), (j, true, 0)];
    for (end, transpose, place) in ends.into_iter().take(if diagonal { 1 } else { 2 }) {
        let h_bar = bar.map(|bar| &bar.hole[place..][..no]);
        let b = ov_of(blocks, end);
        // z̄ = Σ_k h̄_k B_kd.
        let z_bar = product(ov, rows, false, h_bar, (no, 1), false);
        let of_u = if transpose {
            product_v(both(&z_bar), d, true, b, d, false)
        } else {
            product_v(b, d, true, both(&z_bar), d, false)
        };
        add(&mut u_bar, 1.0, &of_u);
        if out.with_ov {
            let z = product(b, d, false, both(&u), square, transpose);
            let of_k = product_v(both(&z), (naux * n, 1), false, h_bar, (no, 1), true);
            add(&mut out.blocks.ov, 1.0, &of_k);
            let of_end = product_v(both(&z_bar), d, false, both(&u), square, !transpose);
            let size = naux * n;
            add(&mut out.blocks.ov[size * end..][..size], 1.0, &of_end);
        }
    }
    // u = 2 t − tᵀ.
    add(out.t, 1.0, &spin_summed(&u_bar, n));
}

/// The tangent of `fock::exchange_adjoint`, `K = B_iᵀ B_j` backwards:
/// `B̄_i^v += (B_j K̄ᵀ)^v` and `B̄_j^v += (B_i K̄)^v`, both into
/// `blocks_bar.ov`.
#[debug_requires(eq!(blocks.1.ov.len(), blocks.0.ov.len()), "ov_v has ov's shape")]
#[debug_requires(eq!(k_bar[0].len(), blocks.0.n * blocks.0.n), "k_bar is over the pair's orbitals")]
#[debug_requires(eq!(k_bar[1].len(), k_bar[0].len()), "k_bar_v has k_bar's shape")]
pub fn exchange_adjoint_tangent(
    blocks: (&PairBlocks, &BlocksAdjoint),
    k_bar: [&[f64]; 2],
    blocks_bar: &mut BlocksAdjoint,
) {
    let (naux, n) = (blocks.0.naux(), blocks.0.n);
    let [i, j] = blocks.0.ends;
    for (to, from, transpose) in [(i, j, true), (j, i, false)] {
        let of = product_v(
            ov_of(blocks, from),
            (naux, n),
            false,
            k_bar,
            (n, n),
            transpose,
        );
        add(&mut blocks_bar.ov[naux * n * to..][..naux * n], 1.0, &of);
    }
}
