//! Every place where one pair's or LMO's space meets another's, backwards
//! (#6201; `../README.md`, "The CCSD gradient", "The carries" and "The
//! spaces' adjoints").
//!
//! - [`carried_adjoint`], [`sandwiched_adjoint`] and
//!   [`singles_in_pair_adjoint`], of `Bases`' methods; [`gathered_adjoint`],
//!   of `r2_ring::gathered`; [`singles_in_single_adjoint`], of `Equations`':
//!   from the result's adjoint to the argument's and to the overlaps';
//! - [`add_overlap`], the one door into a stored overlap's adjoint;
//! - [`orbitals_adjoint`]: from every overlap's and Fock block's adjoint to
//!   each space's `Q̄` and to `S̃̄` and `F̃̄`.
//!
//! The first five take the overlaps' adjoint as an `Option`: `None` is the Λ
//! iterations' path, the argument's adjoint alone, the same to the bit.
//!
//! `notes/spaces.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::energy::Equations;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, Space, gathered};
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use rayon::prelude::*;

use crate::adjoint::SpacesAdjoint;

/// `S̄^{p,q} += s_bar`, `n_p × n_q`: transposed into `S^{q,p}`'s for p > q,
/// where that is what is stored, and dropped for p = q, whose overlap is the
/// identity at every geometry.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(
    eq!(s_bar.len(), bases.pair[p].len() * bases.pair[q].len()),
    "s_bar is n_p × n_q"
)]
pub fn add_overlap(out: &mut SpacesAdjoint, bases: &Bases, p: usize, q: usize, s_bar: &[f64]) {
    if p == q {
        return;
    }
    let stored = out
        .pair_pair
        .get_mut(&(p.min(q), p.max(q)))
        .expect("p and q are neighbours");
    if p < q {
        add(stored, 1.0, s_bar);
    } else {
        let dims = (bases.pair[p].len(), bases.pair[q].len());
        add(stored, 1.0, &transposed(s_bar, dims));
    }
}

/// The adjoint of [`Bases::carried`], `y = S^{p,q} x`: `x̄ = S^{q,p} ȳ` is
/// returned, and `S̄^{p,q} = ȳ xᵀ` added to `out`.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(x.len(), bases.pair[q].len() * columns), "x has a row per orbital of q")]
#[debug_requires(eq!(y_bar.len(), bases.pair[p].len() * columns), "y_bar has a row per orbital of p")]
#[must_use]
pub fn carried_adjoint(
    bases: &Bases,
    p: usize,
    q: usize,
    x: &[f64],
    columns: usize,
    y_bar: &[f64],
    out: Option<&mut SpacesAdjoint>,
) -> Vec<f64> {
    if let Some(out) = out.filter(|_| p != q) {
        let (n, m) = (bases.pair[p].len(), bases.pair[q].len());
        let s_bar = matmul(y_bar, (n, columns), false, x, (m, columns), true);
        add_overlap(out, bases, p, q, &s_bar);
    }
    bases.carried(q, p, y_bar, columns)
}

/// The adjoint of [`Bases::sandwiched`], `y = S x Sᵀ` with `S = S^{p,q}`:
/// `x̄ = Sᵀ ȳ S` is returned, and `S̄ = ȳ S xᵀ + ȳᵀ S x` added to `out`.
///
/// # Panics
///
/// As [`Bases::overlap`].
#[debug_requires(eq!(x.len(), bases.pair[q].len().pow(2)), "x is square over q")]
#[debug_requires(eq!(y_bar.len(), bases.pair[p].len().pow(2)), "y_bar is square over p")]
#[must_use]
pub fn sandwiched_adjoint(
    bases: &Bases,
    p: usize,
    q: usize,
    x: &[f64],
    y_bar: &[f64],
    out: Option<&mut SpacesAdjoint>,
) -> Vec<f64> {
    if let Some(out) = out.filter(|_| p != q) {
        let (n, m) = (bases.pair[p].len(), bases.pair[q].len());
        for transpose in [false, true] {
            // S xᵀ, then S x.
            let x = if transpose {
                x.to_vec()
            } else {
                transposed(x, (m, m))
            };
            let sx = bases.carried(p, q, &x, m);
            let s_bar = matmul(y_bar, (n, n), transpose, &sx, (n, m), false);
            add_overlap(out, bases, p, q, &s_bar);
        }
    }
    bases.sandwiched(q, p, y_bar)
}

/// The adjoint of `fb_dlpno_ccsd::r2_ring::gathered`, `y = S^{p,q} x
/// S^{r,p}`: `x̄ = S^{q,p} ȳ S^{p,r}`, `n_q × n_r`, is returned, and
/// `S̄^{p,q} = ȳ S^{p,r} xᵀ` and `S̄^{p,r} = ȳᵀ S^{p,q} x` added to `out`.
///
/// # Panics
///
/// As [`Bases::overlap`], for p with q or with r.
#[debug_requires(eq!(x.len(), bases.pair[q].len() * bases.pair[r].len()), "x is n_q × n_r")]
#[debug_requires(eq!(y_bar.len(), bases.pair[p].len().pow(2)), "y_bar is square over p")]
#[must_use]
pub fn gathered_adjoint(
    bases: &Bases,
    p: usize,
    q: usize,
    x: &[f64],
    r: usize,
    y_bar: &[f64],
    out: Option<&mut SpacesAdjoint>,
) -> Vec<f64> {
    let [n, n_q, n_r] = [p, q, r].map(|p| bases.pair[p].len());
    if let Some(out) = out {
        if p != q {
            let sx = bases.carried(p, r, &transposed(x, (n_q, n_r)), n_q);
            let s_bar = matmul(y_bar, (n, n), false, &sx, (n, n_q), false);
            add_overlap(out, bases, p, q, &s_bar);
        }
        if p != r {
            let sx = bases.carried(p, q, x, n_r);
            let s_bar = matmul(y_bar, (n, n), true, &sx, (n, n_r), false);
            add_overlap(out, bases, p, r, &s_bar);
        }
    }
    let left = transposed(&bases.carried(q, p, y_bar, n), (n_q, n));
    transposed(&bases.carried(r, p, &left, n_q), (n_r, n_q))
}

/// The adjoint of [`Bases::singles_in_pair`], from `y_bar`, of `t_k^a` in
/// pair p at `a + n k`: `t̄_k += S^{k,p} ȳ_k` into `t1_bar`, and
/// `S̄^{k,p} += t_k ȳ_kᵀ` into `out`.
#[debug_requires(
    eq!(y_bar.len(), bases.pair[p].len() * bases.occ[p].len()),
    "y_bar is over p's orbitals and list"
)]
#[debug_requires(eq!(t1.len(), bases.n_lmo), "each LMO has its singles")]
#[debug_requires(eq!(t1_bar.len(), bases.n_lmo), "each LMO has its adjoint")]
pub fn singles_in_pair_adjoint(
    bases: &Bases,
    p: usize,
    t1: &[Vec<f64>],
    y_bar: &[f64],
    t1_bar: &mut [Vec<f64>],
    mut out: Option<&mut SpacesAdjoint>,
) {
    let n = bases.pair[p].len();
    for (at, &k) in bases.occ[p].iter().enumerate() {
        let (y, m) = (&y_bar[n * at..][..n], t1[k].len());
        let s = bases.single_overlap(k, p);
        let back = matmul(s, (m, n), false, y, (n, 1), false);
        add(&mut t1_bar[k], 1.0, &back);
        if let Some(out) = out.as_deref_mut() {
            let s_bar = matmul(&t1[k], (m, 1), false, y, (n, 1), true);
            let stored = out.single_pair.get_mut(&(k, p));
            add(stored.expect("k is in p's list"), 1.0, &s_bar);
        }
    }
}

/// The adjoint of [`Equations::singles_in_single`], from `y_bar`, of `t_k^a`
/// in LMO i's singles space at `a + n k`: `t̄_k += S^{i,k}ᵀ ȳ_k` into
/// `t1_bar`, and `S̄^{i,k} += ȳ_k t_kᵀ` into `out`, transposed for i > k and
/// none for i = k.
#[debug_requires(
    eq!(y_bar.len(), equations.singles[i].0.n * equations.singles[i].0.occ.len()),
    "y_bar is over i's singles space and list"
)]
#[debug_requires(eq!(t1.len(), equations.bases.n_lmo), "each LMO has its singles")]
#[debug_requires(eq!(t1_bar.len(), equations.bases.n_lmo), "each LMO has its adjoint")]
pub fn singles_in_single_adjoint(
    equations: &Equations,
    i: usize,
    t1: &[Vec<f64>],
    y_bar: &[f64],
    t1_bar: &mut [Vec<f64>],
    mut out: Option<&mut SpacesAdjoint>,
) {
    let (blocks, _) = &equations.singles[i];
    let n = blocks.n;
    for (at, (&k, s)) in blocks
        .occ
        .iter()
        .zip(&equations.between_singles[i])
        .enumerate()
    {
        let (y, m) = (&y_bar[n * at..][..n], t1[k].len());
        let back = matmul(s, (n, m), true, y, (n, 1), false);
        add(&mut t1_bar[k], 1.0, &back);
        if let Some(out) = out.as_deref_mut().filter(|_| i != k) {
            let s_bar = if i < k {
                matmul(y, (n, 1), false, &t1[k], (m, 1), true)
            } else {
                matmul(&t1[k], (m, 1), false, y, (n, 1), true)
            };
            let stored = out.single_single.get_mut(&(i.min(k), i.max(k)));
            add(stored.expect("ik is a kept pair"), 1.0, &s_bar);
        }
    }
}

/// `Q̄` of every space, each `paos.len() × len()` as its `Space::q`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitalsAdjoint {
    /// Per pair.
    pub pair: Vec<Vec<f64>>,
    /// Per LMO, its singles space's.
    pub single: Vec<Vec<f64>>,
}

impl OrbitalsAdjoint {
    /// Zeros for `bases`' spaces.
    #[must_use]
    pub fn zeros(bases: &Bases) -> OrbitalsAdjoint {
        let of = |spaces: &[Space]| spaces.iter().map(|s| vec![0.0; s.q.len()]).collect();
        OrbitalsAdjoint {
            pair: of(&bases.pair),
            single: of(&bases.single),
        }
    }
}

/// One overlap seen from one of its two spaces: the other's index, and its
/// adjoint, which has the other's orbitals first when `flipped`.
struct Coupling<'a> {
    other: usize,
    s_bar: &'a [f64],
    flipped: bool,
}

/// What one space gives: `Q̄`, `½ Q Yᵀ` (its PAOs by every PAO), and
/// `Q sym(f̄) Qᵀ` over its PAOs.
struct Share {
    q_bar: Vec<f64>,
    overlap: Vec<f64>,
    fock: Vec<f64>,
}

/// The adjoints of `S^{x,y} = Q_xᵀ S̃ Q_y` and `f = Qᵀ F̃ Q`, every one in
/// `bar`: to each space's `Q̄` in `out`, and to `S̃̄` and `F̃̄` in `paos_bar`,
/// symmetric.
///
/// `f̄` is met as `sym(f̄)`, f being symmetric. With `Y_x = Σ_y Q_y S̄^{x,y}ᵀ`
/// over every space y that x meets, `Q̄_x = S̃ Y_x`: one product with S̃ a
/// space, whatever the number it meets.
///
/// The spaces run on the caller's rayon pool and are summed in order, so the
/// result does not depend on the number of threads.
#[debug_requires(eq!(paos_bar.overlap.len(), paos.nao.pow(2)), "paos_bar is over the PAOs")]
#[debug_requires(eq!(bar.pair_fock.len(), bases.pairs.len()), "bar is over the pairs")]
pub fn orbitals_adjoint(
    bases: &Bases,
    paos: &Paos,
    bar: &SpacesAdjoint,
    out: &mut OrbitalsAdjoint,
    paos_bar: &mut PaosAdjoint,
) {
    // The pairs' spaces, then the LMOs'.
    let n_pairs = bases.pairs.len();
    let spaces: Vec<&Space> = bases.pair.iter().chain(&bases.single).collect();
    let focks: Vec<&Vec<f64>> = bar.pair_fock.iter().chain(&bar.single_fock).collect();
    let mut couplings: Vec<Vec<Coupling<'_>>> = spaces.iter().map(|_| Vec::new()).collect();
    let mut couple = |x: usize, y: usize, s_bar| {
        for (space, other, flipped) in [(x, y, false), (y, x, true)] {
            couplings[space].push(Coupling {
                other,
                s_bar,
                flipped,
            });
        }
    };
    for (&(p, q), s_bar) in &bar.pair_pair {
        couple(p, q, s_bar);
    }
    for (&(i, p), s_bar) in &bar.single_pair {
        couple(n_pairs + i, p, s_bar);
    }
    for (&(i, k), s_bar) in &bar.single_single {
        couple(n_pairs + i, n_pairs + k, s_bar);
    }

    let nao = paos.nao;
    let q_bars: Vec<&mut Vec<f64>> = out.pair.iter_mut().chain(&mut out.single).collect();
    let work: Vec<_> = (0..spaces.len()).zip(q_bars).collect();
    let mut work = work.into_iter();
    // A few spaces' shares are held at a time, not all.
    let width = 4 * rayon::current_num_threads().max(1);
    loop {
        let mut some: Vec<_> = work.by_ref().take(width).collect();
        if some.is_empty() {
            return;
        }
        let shares: Vec<Share> = some
            .par_iter()
            .map(|&(x, _)| share(paos, &spaces, x, &couplings[x], focks[x]))
            .collect();
        for ((x, q_bar), share) in some.iter_mut().zip(shares) {
            add(q_bar, 1.0, &share.q_bar);
            let list = &spaces[*x].paos;
            for (r, &mu) in list.iter().enumerate() {
                let column = &mut paos_bar.overlap[nao * mu..][..nao];
                add(column, 1.0, &share.overlap[nao * r..][..nao]);
                for (s, &nu) in list.iter().enumerate() {
                    paos_bar.fock[nu + nao * mu] += share.fock[s + list.len() * r];
                }
            }
        }
    }
}

/// Space `x`'s [`Share`].
fn share(
    paos: &Paos,
    spaces: &[&Space],
    x: usize,
    couplings: &[Coupling<'_>],
    f_bar: &[f64],
) -> Share {
    let (nao, space) = (paos.nao, spaces[x]);
    let (d, n) = (space.paos.len(), space.len());
    let mut y = vec![0.0; nao * n];
    for c in couplings {
        let other = spaces[c.other];
        let (d_y, m) = (other.paos.len(), other.len());
        let dims = if c.flipped { (m, n) } else { (n, m) };
        let part = matmul(&other.q, (d_y, m), false, c.s_bar, dims, !c.flipped);
        for a in 0..n {
            for (r, &mu) in other.paos.iter().enumerate() {
                y[mu + nao * a] += part[r + d_y * a];
            }
        }
    }
    let all: Vec<usize> = (0..nao).collect();
    let s = gathered(&paos.overlap, nao, &space.paos, &all);
    let mut q_bar = matmul(&s, (d, nao), false, &y, (nao, n), false);
    let mut overlap = matmul(&y, (nao, n), false, &space.q, (d, n), true);
    overlap.iter_mut().for_each(|x| *x *= 0.5);

    // Q sym(f̄), then F̃ of it and it with Qᵀ.
    let mut symmetric = transposed(f_bar, (n, n));
    add(&mut symmetric, 1.0, f_bar);
    symmetric.iter_mut().for_each(|x| *x *= 0.5);
    let qf = matmul(&space.q, (d, n), false, &symmetric, (n, n), false);
    let f = gathered(&paos.fock, nao, &space.paos, &space.paos);
    let half = matmul(&f, (d, d), false, &qf, (d, n), false);
    add(&mut q_bar, 2.0, &half);
    Share {
        q_bar,
        overlap,
        fock: matmul(&qf, (d, n), false, &space.q, (d, n), true),
    }
}
