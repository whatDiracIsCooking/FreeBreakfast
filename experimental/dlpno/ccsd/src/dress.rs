//! The singles folded into one pair's blocks and Fock matrix (#5737):
//! `notes/equations.md`'s dressing, in the pair's own space and over its own
//! interacting occupied list.
//!
//! [`dress`] is the whole of it. Its one input that is not the pair's is
//! [`coulomb`]'s vector `X_K = Σ_mc (m c|K) t_m^c` over every LMO m, each in
//! its own singles space: the mean field of the singles is long-ranged and
//! no pair's list covers it. `notes/dress.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use rayon::prelude::*;

use crate::linalg::{add, matmul, solve_lower};
use crate::pno_integrals::{Bases, Blocks, Source, Space};

/// The Fock blocks of a pair, or of any [`Blocks`]' ends, hartree, the
/// creation operator's index first. k is a position in the occupied list, e
/// one of the ends, a and c orbitals of the space.
#[derive(Clone, Debug, PartialEq)]
pub struct FockBlocks {
    /// `F_ke` at `k + n_occ e`.
    pub oo: Vec<f64>,
    /// `F_kc` at `k + n_occ c`.
    pub ov: Vec<f64>,
    /// `F_ac` at `a + n c`.
    pub vv: Vec<f64>,
    /// `F_ae` at `a + n e`.
    pub vo: Vec<f64>,
}

impl FockBlocks {
    /// The SCF's blocks over `blocks`' ends: `lmo_fock` (`n_lmo × n_lmo`)
    /// and `space`'s, with no occupied–virtual element (Brillouin's
    /// theorem).
    #[debug_requires(eq!(space.len(), blocks.n), "the space is the blocks'")]
    #[must_use]
    pub fn scf<const E: usize>(blocks: &Blocks<E>, space: &Space, lmo_fock: &[f64]) -> FockBlocks {
        let n_lmo = lmo_fock.len().isqrt();
        let column = |e: usize| blocks.occ.iter().map(move |&k| lmo_fock[k + n_lmo * e]);
        FockBlocks {
            oo: blocks.pair.iter().flat_map(|&e| column(e)).collect(),
            ov: vec![0.0; blocks.occ.len() * blocks.n],
            vv: space.fock.clone(),
            vo: vec![0.0; E * blocks.n],
        }
    }
}

/// LMO m's integrals `(m c|K)` in its singles space, over its slab's aux
/// functions: what [`coulomb`] contracts, kept over the iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct SinglesSlab {
    /// The aux functions, sorted.
    pub aux: Vec<usize>,
    /// `(m c|K)` at `c + n K`, K a position in `aux`.
    pub values: Vec<f64>,
}

/// Every LMO's slab in `bases`' singles spaces.
#[must_use]
pub fn singles_slabs(source: &Source<'_>, bases: &Bases) -> Vec<SinglesSlab> {
    bases
        .single
        .par_iter()
        .enumerate()
        .map(|(m, space)| {
            let (aux, values) = source.slab(m, space);
            let aux = aux.to_vec();
            SinglesSlab { aux, values }
        })
        .collect()
}

/// `X_K = Σ_mc (m c|K) t_m^c` over all `naux` fitting functions, from the
/// singles `t1`, each LMO's in its own space.
#[debug_requires(eq!(slabs.len(), t1.len()), "each LMO has its singles")]
#[must_use]
pub fn coulomb(slabs: &[SinglesSlab], t1: &[Vec<f64>], naux: usize) -> Vec<f64> {
    let mut x = vec![0.0; naux];
    for (slab, t) in slabs.iter().zip(t1) {
        for (&k, column) in slab
            .aux
            .iter()
            .zip(slab.values.chunks_exact(t.len().max(1)))
        {
            x[k] += column.iter().zip(t).map(|(b, t)| b * t).sum::<f64>();
        }
    }
    x
}

/// `j = L⁻¹ 2X` over `blocks`' fitting domain, `x` being [`coulomb`]'s
/// vector: the singles' mean field `Σ_K j_K B^K_pq` as the dressing reads it.
#[must_use]
pub fn fitted_coulomb<const E: usize>(blocks: &Blocks<E>, x: &[f64]) -> Vec<f64> {
    let mut j: Vec<f64> = blocks.aux.iter().map(|&k| 2.0 * x[k]).collect();
    solve_lower(&blocks.metric, blocks.naux(), false, &mut j);
    j
}

/// `[K, q, p]` of `x[K, p, q]`, `p` of the middle index.
#[must_use]
pub fn swapped(x: &[f64], naux: usize, p: usize) -> Vec<f64> {
    let column = (naux * p).max(1);
    let mut out = Vec::with_capacity(x.len());
    for a in 0..p {
        for x in x.chunks_exact(column) {
            out.extend_from_slice(&x[naux * a..][..naux]);
        }
    }
    out
}

/// `blocks` and `fock` with the singles folded in.
///
/// `t` is `t_k^a` at `a + n k` over the occupied list, a pair's
/// `Bases::singles_in_pair`; `x` is [`coulomb`]'s vector over every fitting
/// function.
/// Zero singles return both unchanged, to the bit.
#[debug_requires(eq!(t.len(), blocks.n * blocks.occ.len()), "each occupied orbital has its singles")]
#[must_use]
pub fn dress<const E: usize>(
    blocks: &Blocks<E>,
    fock: &FockBlocks,
    t: &[f64],
    x: &[f64],
) -> (Blocks<E>, FockBlocks) {
    if t.iter().chain(x).all(|&t| t == 0.0) {
        return (blocks.clone(), fock.clone());
    }
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let t_of = |k: usize| &t[n * k..][..n];
    // B^K_kc as [(K, k), c] beside `ov`'s [(K, c), k].
    let ov_k = swapped(&blocks.ov, naux, n);

    // The mean field of the singles: F' = F + J·B − (pc|kq) t_k^c.
    let j = fitted_coulomb(blocks, x);
    let direct = |b: &[f64]| matmul(b, (naux, b.len() / naux), true, &j, (naux, 1), false);
    // Σ_Kk w[(K, k), p] b[(K, k), q].
    let exchange = |w: &[f64], b: &[f64]| {
        let rows = naux * no;
        let d = |x: &[f64]| (rows, x.len() / rows);
        matmul(w, d(w), true, b, d(b), false)
    };
    // W^K_kl = B^K_kc t_l^c at [K, k, l], and V^K_ak = B^K_ac t_k^c.
    let w = matmul(&ov_k, (naux * no, n), false, t, (n, no), false);
    let v = matmul(&blocks.vv, (naux * n, n), false, t, (n, no), false);
    let (w_k, v_k) = (swapped(&w, naux, no), swapped(&v, naux, n));

    let mut f = fock.clone();
    for (f, w, b) in [(&mut f.ov, &w_k, &ov_k), (&mut f.oo, &w_k, &blocks.oo)] {
        add(f, 1.0, &direct(b));
        add(f, -1.0, &exchange(w, b));
    }
    add(&mut f.vv, 1.0, &direct(&blocks.vv));
    add(&mut f.vv, -1.0, &exchange(&v_k, &ov_k));
    add(&mut f.vo, 1.0, &direct(&blocks.vo));
    add(&mut f.vo, -1.0, &exchange(&v_k, &blocks.oo));

    // Then F̃ = X F' Yᵀ and B̃ = X B Yᵀ, the annihilation index first.
    let mut out = blocks.clone();
    for (e, &k) in blocks.ends.iter().enumerate() {
        // Orbital k's slice of the last index, onto end e's.
        for (b, y, size) in [
            (&mut out.oo, &w, naux * no),
            (&mut out.eo, &w_k, naux * no),
            (&mut out.vo, &v, naux * n),
        ] {
            add(&mut b[size * e..][..size], 1.0, &y[size * k..][..size]);
        }
        let oo = matmul(&f.ov, (no, n), false, t_of(k), (n, 1), false);
        add(&mut f.oo[no * e..][..no], 1.0, &oo);
        let vo = matmul(&f.vv, (n, n), false, t_of(k), (n, 1), false);
        add(&mut f.vo[n * e..][..n], 1.0, &vo);
    }
    // −Σ_k t_k^a (B̃^K_k·, F̃_k·).
    let hole = |b: &[f64]| matmul(b, (b.len() / no, no), false, t, (n, no), true);
    add(&mut out.vv, -1.0, &swapped(&hole(&blocks.ov), naux, n));
    for e in 0..E {
        let oo = &out.oo[naux * no * e..][..naux * no];
        add(&mut out.vo[naux * n * e..][..naux * n], -1.0, &hole(oo));
    }
    add(
        &mut f.vv,
        -1.0,
        &matmul(t, (n, no), false, &f.ov, (no, n), false),
    );
    add(
        &mut f.vo,
        -1.0,
        &matmul(t, (n, no), false, &f.oo, (no, E), false),
    );
    (out, f)
}
