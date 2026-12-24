//! The one-index terms and the hole–hole ladder backwards (#6209;
//! `../README.md`, "The CCSD gradient", "The residual backwards"), in the
//! three steps of `fb_dlpno_ccsd::r2_fock`, last first:
//!
//! - [`fock_term_adjoint`], one strong pair's term onto every neighbour's
//!   parts and doubles, `hole_fock`'s matrix and the overlaps;
//! - [`hole_fock_adjoint`], that matrix, once every pair's term is in it,
//!   onto each pair's `hole`;
//! - [`parts_adjoint`], one pair's parts onto its dressed blocks and its own
//!   doubles. [`exchange_adjoint`] is its last step, for `(ia|jb)` alone.
//!
//! [`CouplingsAdjoint`] is what the first two write and the third reads.
//! `notes/fock.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::dress::swapped;
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks, Space};
use fb_dlpno_ccsd::r2_fock::FockParts;

use crate::adjoint::{BlocksAdjoint, FockAdjoint, SpacesAdjoint};
use crate::spaces::sandwiched_adjoint;

/// What `r2_fock::fock_term` reads beside the bases, as it takes it.
#[derive(Clone, Copy, Debug)]
pub struct Couplings<'a> {
    /// Every pair's `r2_fock::parts`.
    pub parts: &'a [FockParts],
    /// `r2_fock::hole_fock` of them, `n_lmo × n_lmo`.
    pub hole_fock: &'a [f64],
    /// Every pair's doubles.
    pub t2: &'a [Vec<f64>],
    /// The coupling below which the forward skips one: zero here.
    pub f_cut: f64,
}

/// The adjoints of [`Couplings`]' first two.
#[derive(Clone, Debug)]
pub struct CouplingsAdjoint {
    /// Per pair, each field laid out as the forward's.
    pub parts: Vec<FockParts>,
    /// At `k + n_lmo e`.
    pub hole_fock: Vec<f64>,
}

impl CouplingsAdjoint {
    /// Zeros for `bases`' pairs.
    #[must_use]
    pub fn zeros(bases: &Bases) -> CouplingsAdjoint {
        let parts = |(space, occ): (&Space, &Vec<usize>)| {
            let (square, no) = (vec![0.0; space.len().pow(2)], occ.len());
            FockParts {
                driving: square.clone(),
                f_vv: square.clone(),
                f_oo: vec![0.0; 2 * no],
                w: vec![0.0; no * no],
                particle: square,
                hole: vec![0.0; 2 * no],
            }
        };
        CouplingsAdjoint {
            parts: bases.pair.iter().zip(&bases.occ).map(parts).collect(),
            hole_fock: vec![0.0; bases.n_lmo * bases.n_lmo],
        }
    }

    /// `self += other`.
    #[debug_requires(eq!(self.parts.len(), other.parts.len()), "both are over the same pairs")]
    pub fn add(&mut self, other: &CouplingsAdjoint) {
        for (x, y) in self.parts.iter_mut().zip(&other.parts) {
            for (x, y) in [
                (&mut x.driving, &y.driving),
                (&mut x.f_vv, &y.f_vv),
                (&mut x.f_oo, &y.f_oo),
                (&mut x.w, &y.w),
                (&mut x.particle, &y.particle),
                (&mut x.hole, &y.hole),
            ] {
                add(x, 1.0, y);
            }
        }
        add(&mut self.hole_fock, 1.0, &other.hole_fock);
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

/// The adjoint of `r2_fock::fock_term` for pair `p`, from its multiplier
/// `r_bar`: every neighbour's `particle` and the pair's own parts and `G`
/// into `out`, the doubles into `t2_bar`, and the overlaps into `spaces_bar`
/// if there is one.
///
/// # Errors
///
/// [`Error::unsupported`] for an `f_cut` other than zero: which couplings
/// the forward skips depends on the doubles, and the term then steps.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(at.parts.len(), at.t2.len()), "each pair has its parts and doubles")]
#[debug_requires(eq!(t2_bar.len(), at.t2.len()), "each pair has its adjoint")]
#[debug_requires(eq!(r_bar.len(), at.t2[p].len()), "r_bar is over p's orbitals")]
pub fn fock_term_adjoint(
    bases: &Bases,
    p: usize,
    at: &Couplings<'_>,
    r_bar: &[f64],
    out: &mut CouplingsAdjoint,
    t2_bar: &mut [Vec<f64>],
    mut spaces_bar: Option<&mut SpacesAdjoint>,
) -> Result<()> {
    if at.f_cut != 0.0 {
        return Err(Error::unsupported(format!(
            "the residual's adjoint at f_cut = {:e}: it is of every coupling, f_cut = 0",
            at.f_cut
        )));
    }
    let own = &at.parts[p];
    let (n, no, n_lmo) = (bases.pair[p].len(), bases.occ[p].len(), bases.n_lmo);
    let (square, ends) = ((n, n), bases.pairs[p]);
    let place = |k: usize| bases.occ[p].partition_point(|&x| x < k);
    let neighbours = bases.neighbours(p);

    // R ∋ t Aᵀ + A t, A = F̃_vv − Σ_q S particle_q Sᵀ.
    let mut a = own.f_vv.clone();
    for &q in neighbours {
        let carried = bases.sandwiched(p, q, &at.parts[q].particle);
        add(&mut a, -1.0, &carried);
    }
    let of_t = [
        matmul(r_bar, square, false, &a, square, false),
        matmul(&a, square, true, r_bar, square, false),
    ];
    of_t.iter().for_each(|x| add(&mut t2_bar[p], 1.0, x));
    let mut a_bar = matmul(r_bar, square, true, &at.t2[p], square, false);
    let second = matmul(r_bar, square, false, &at.t2[p], square, true);
    add(&mut a_bar, 1.0, &second);
    add(&mut out.parts[p].driving, 1.0, r_bar);
    add(&mut out.parts[p].f_vv, 1.0, &a_bar);
    a_bar.iter_mut().for_each(|x| *x = -*x);

    for &q in neighbours {
        let m = bases.pair[q].len();
        let [k, l] = bases.pairs[q];
        let (spaces, x) = (spaces_bar.as_deref_mut(), &at.parts[q].particle);
        let back = sandwiched_adjoint(bases, p, q, x, &a_bar, spaces);
        add(&mut out.parts[q].particle, 1.0, &back);

        // R ∋ S (c₀ t_q + c₁ t_qᵀ) Sᵀ, no c₁ for k = l.
        let of_w = [place(k) + no * place(l), place(l) + no * place(k)];
        let of_g = brackets(ends, [k, l]);
        let orders = if k == l { 1 } else { 2 };
        let t = [at.t2[q].clone(), transposed(&at.t2[q], (m, m))];
        let mut x = vec![0.0; m * m];
        let mut c = [0.0; 2];
        for order in 0..orders {
            c[order] = own.w[of_w[order]];
            for &(k, e) in &of_g[order] {
                c[order] -= own.f_oo[place(k) + no * e] + at.hole_fock[k + n_lmo * ends[e]];
            }
            add(&mut x, c[order], &t[order]);
        }
        let z = sandwiched_adjoint(bases, p, q, &x, r_bar, spaces_bar.as_deref_mut());
        add(&mut t2_bar[q], c[0], &z);
        add(&mut t2_bar[q], c[1], &transposed(&z, (m, m)));
        for order in 0..orders {
            let c_bar: f64 = z.iter().zip(&t[order]).map(|(z, t)| z * t).sum();
            out.parts[p].w[of_w[order]] += c_bar;
            for &(k, e) in &of_g[order] {
                out.parts[p].f_oo[place(k) + no * e] -= c_bar;
                out.hole_fock[k + n_lmo * ends[e]] -= c_bar;
            }
        }
    }
    Ok(())
}

/// The adjoint of `r2_fock::hole_fock`: `out.hole_fock`, whole, read into
/// every pair's `hole`. Called once, after every strong pair's
/// [`fock_term_adjoint`].
#[debug_requires(eq!(out.parts.len(), bases.pairs.len()), "each pair has its parts")]
pub fn hole_fock_adjoint(bases: &Bases, out: &mut CouplingsAdjoint) {
    for ((pair, occ), parts) in bases.pairs.iter().zip(&bases.occ).zip(&mut out.parts) {
        for (&e, hole) in pair.iter().zip(parts.hole.chunks_exact_mut(occ.len())) {
            for (&k, x) in occ.iter().zip(hole) {
                *x += out.hole_fock[k + bases.n_lmo * e];
            }
        }
    }
}

/// What a `parts` adjoint of a pair writes on: its dressed blocks' and Fock
/// blocks' adjoints and its doubles'.
#[derive(Debug)]
pub struct PairOut<'a> {
    /// `B̃̄`. `ov` is left alone when `with_ov` is false.
    pub blocks: &'a mut BlocksAdjoint,
    /// `F̃̄`.
    pub fock: &'a mut FockAdjoint,
    /// `t̄` of the pair's doubles.
    pub t: &'a mut [f64],
    /// Whether `B̄_kc` is wanted. The dressing's adjoint does not read it for
    /// `t̄_1`, so the Λ iterations go without; the rest is the same to the
    /// bit.
    pub with_ov: bool,
}

/// The adjoint of `r2_fock::parts`, from `bar`, a pair's in
/// [`CouplingsAdjoint`] after [`hole_fock_adjoint`]: added to `out`. `blocks`
/// are the pair's dressed ones and `t` its doubles, as the forward takes
/// them.
#[debug_requires(eq!(t.len(), blocks.n * blocks.n), "t is over the pair's orbitals")]
#[debug_requires(eq!(out.t.len(), t.len()), "out is the pair's")]
#[debug_requires(eq!(bar.driving.len(), t.len()), "bar is the pair's")]
pub fn parts_adjoint(blocks: &PairBlocks, t: &[f64], bar: &FockParts, out: PairOut<'_>) {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (d, d_oo, square) = ((naux, n), (naux, no), (n, n));
    let rows = (naux * n, no);
    let [i, j] = blocks.ends;
    let diagonal = i == j;
    let u = spin_summed(t, n);

    add(&mut out.fock.vv, 1.0, &bar.f_vv);
    add(&mut out.fock.oo, 1.0, &bar.f_oo);

    // driving = v_iᵀ v_j, and W ∋ o_iᵀ o_j.
    let both = |x: &[f64], d: (usize, usize), bar: &[f64], out: &mut [f64]| {
        let (x_i, x_j) = x.split_at(d.0 * d.1);
        let (out_i, out_j) = out.split_at_mut(d.0 * d.1);
        let inner = (d.1, d.1);
        add(out_i, 1.0, &matmul(x_j, d, false, bar, inner, true));
        add(out_j, 1.0, &matmul(x_i, d, false, bar, inner, false));
    };
    both(&blocks.vo, d, &bar.driving, &mut out.blocks.vo);
    both(&blocks.oo, d_oo, &bar.w, &mut out.blocks.oo);

    // W ∋ Σ_Kcd t_cd B_kc B_ld, by Σ_k B_kc W̄_kl at [(K, c), l].
    let ov_k = swapped(&blocks.ov, naux, n);
    let left = matmul(&blocks.ov, rows, false, &bar.w, (no, no), false);
    let left = swapped(&left, naux, n);
    let of_t = matmul(&left, (naux * no, n), true, &ov_k, (naux * no, n), false);
    add(out.t, 1.0, &of_t);
    if out.with_ov {
        for transpose in [false, true] {
            // Σ_c B_kc t_cd W̄_kl on B_ld, and Σ_d B_ld t_cd W̄_kl on B_kc.
            let y = matmul(&ov_k, (naux * no, n), false, t, square, transpose);
            let y = swapped(&y, naux, no);
            let of_ov = matmul(&y, rows, false, &bar.w, (no, no), transpose);
            add(&mut out.blocks.ov, 1.0, &of_ov);
        }
    }

    // particle = u Kᵀ, and + uᵀ K for i ≠ j.
    let k = blocks.exchange();
    let mut u_bar = matmul(&bar.particle, square, false, &k, square, false);
    if !diagonal {
        let second = matmul(&k, square, false, &bar.particle, square, true);
        add(&mut u_bar, 1.0, &second);
    }
    if out.with_ov {
        let mut k_bar = matmul(&bar.particle, square, true, &u, square, false);
        if !diagonal {
            let second = matmul(&u, square, false, &bar.particle, square, false);
            add(&mut k_bar, 1.0, &second);
        }
        exchange_adjoint(blocks, &k_bar, out.blocks);
    }

    // hole = Σ_Kd B_kd z_d: z = B_i u at the second end, B_j uᵀ at the first.
    let ends = if diagonal {
        vec![(i, false, no)]
    } else {
        vec![(i, false, no), (j, true, 0)]
    };
    for (end, transpose, at) in ends {
        let h_bar = &bar.hole[at..][..no];
        let b = blocks.ov_of(end);
        // z̄ = Σ_k h̄_k B_kd.
        let z_bar = matmul(&blocks.ov, rows, false, h_bar, (no, 1), false);
        let of_u = if transpose {
            matmul(&z_bar, d, true, b, d, false)
        } else {
            matmul(b, d, true, &z_bar, d, false)
        };
        add(&mut u_bar, 1.0, &of_u);
        if out.with_ov {
            let z = matmul(b, d, false, &u, square, transpose);
            let of_k = matmul(&z, (naux * n, 1), false, h_bar, (no, 1), true);
            add(&mut out.blocks.ov, 1.0, &of_k);
            let of_end = matmul(&z_bar, d, false, &u, square, !transpose);
            add(
                &mut out.blocks.ov[naux * n * end..][..naux * n],
                1.0,
                &of_end,
            );
        }
    }
    // u = 2 t − tᵀ.
    add(out.t, 1.0, &spin_summed(&u_bar, n));
}

/// The adjoint of `PairBlocks::exchange`, `K = B_iᵀ B_j`: `B̄_i += B_j K̄ᵀ`
/// and `B̄_j += B_i K̄`, both into `blocks_bar.ov`.
#[debug_requires(eq!(k_bar.len(), blocks.n * blocks.n), "k_bar is over the pair's orbitals")]
pub fn exchange_adjoint(blocks: &PairBlocks, k_bar: &[f64], blocks_bar: &mut BlocksAdjoint) {
    let (naux, n) = (blocks.naux(), blocks.n);
    let [i, j] = blocks.ends;
    for (to, from, transpose) in [(i, j, true), (j, i, false)] {
        let b = blocks.ov_of(from);
        let of = matmul(b, (naux, n), false, k_bar, (n, n), transpose);
        add(&mut blocks_bar.ov[naux * n * to..][..naux * n], 1.0, &of);
    }
}
