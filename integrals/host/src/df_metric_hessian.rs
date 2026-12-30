//! Computes the derivatives of the density-fitting Coulomb metric that the
//! Hessian reads, on the host.
//!
//! They are its second derivative contracted with a matrix, `Σ_PQ W_PQ
//! ∂²(P|Q)/∂R_Ak ∂R_Bl` ([`metric_hessian`]), or with each of a run of
//! matrices in one walk over the pairs ([`metric_second_into`]), and its
//! first derivative uncontracted, `M¹[k][P][Q] = ∂(P|Q)/∂A_k` with `A` the
//! center of `P` ([`metric_derivative_into`]), from which the Hessian's
//! cross terms form every `M^x c` and `M^x d`; and that store contracted
//! with a matrix, the gradient's `Σ W d(P|Q)/dR`
//! ([`metric_first_contract`]).
//!
//! **The integral** is [`metric_gradient`]'s, one order up: McMurchie-
//! Davidson with one function per electron, directly in the solid
//! harmonics. By Hobson's theorem a spherical Gaussian is the Hermite
//! Gaussians of its top order alone, over `(2a)^l`, and a Hermite
//! Gaussian's derivative by its center is the next one up. So a contracted
//! shell pair sums its primitives' `R_tuv` once, to order `la + lb + 1`
//! for the first derivative and `la + lb + 2` for the second, and each
//! derivative along `k` reads that sum one order higher in `k`: the
//! exponents stay in a scalar.
//!
//! **Translational invariance.** `(P|Q)` depends on `A - B` alone, so the
//! ket's derivative is the bra's negated: the second derivative's bra-bra
//! block of a shell pair is also its ket-ket block and minus both mixed
//! ones, and a shell pair on one atom adds nothing (`docs/hessian.md`,
//! "What the gradient's rules become"). Each pair of atoms `A > B` gathers
//! its bra-bra block `X_AB`, six values, and the Hessian is `-X_AB` on the
//! `(A, B)` and `(B, A)` blocks and `Σ_B X_AB` on the diagonal ones. In
//! `M¹`, the derivative by `P`'s center alone, a pair on one atom does not
//! vanish, but `M¹[k]` is antisymmetric: only the shell pairs `a >= b` are
//! computed, and the rest is the negated mirror.
//!
//! **Bitwise on any thread count.** As the gradients': one rayon task per
//! atom for the second derivative, each writing its own atom's `X_AB`, and
//! one per shell for `M¹`, each writing that shell's columns; the
//! Hessian's diagonal blocks are summed in the atoms' order once every
//! task is done.
//!
//! The Boys tables reach order 20 and the second derivative reads two
//! orders past the integral's, so shells through `l = 9`; the carried sets
//! reach i.
//!
//! [`metric_gradient`]: crate::df_metric_gradient::metric_gradient

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};
use rayon::prelude::*;

use crate::boys::MAX_ORDER;
use crate::df_metric_gradient::primitive_sum;
use crate::gradients::{GradientShell, cartesian_block, gradient_shells, per_atom};
use crate::hermite::HermiteCoulomb;
use crate::hessian_store::dot_block;
use crate::shells::{harmonic_sum, l_max};

/// Returns the second derivative of the Coulomb metric of `aux` by every
/// pair of atoms' positions, contracted with the symmetric part of `w`.
///
/// It is `Σ_PQ W_PQ ∂²(P|Q)/∂R_Ak ∂R_Bl` over the placed aux basis `aux`, `3
/// n_atom × 3 n_atom` at `(3 A + k) 3 n_atom + 3 B + l`, for the spherical
/// `w`, `naux_sphe × naux_sphe` column-major, contracted with `(W + Wᵀ) /
/// 2`. Each shell pair reads its own two blocks of `w`, so no symmetrized
/// copy of a matrix this size is made. The result is symmetric, and each row
/// sums to zero, to rounding. The coefficients are used as `aux` holds them;
/// place it `primitive_normalized()`, as
/// [`metric`](crate::df_metric::metric)'s.
///
/// ```
/// use fb_integrals_host::df_metric_hessian::metric_hessian;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let h = metric_hessian(&aux, &vec![1.0; n * n]);
/// // Translationally invariant: each row sums to zero, and symmetric.
/// assert_eq!(h.len(), 36);
/// for r in 0..6 {
///     assert!(h[6 * r..6 * r + 6].iter().sum::<f64>().abs() <= 1e-12);
///     for c in 0..6 {
///         assert_eq!(h[6 * r + c], h[6 * c + r]);
///     }
/// }
/// ```
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 2, MAX_ORDER),
    "no shell is past the Boys tables' l, two orders up"
)]
#[debug_requires(
    eq!(Some(w.len()), (aux.nao_sphe() as usize).checked_mul(aux.nao_sphe() as usize)),
    "w is naux_sphe × naux_sphe"
)]
#[must_use]
pub fn metric_hessian(aux: &BasisSet, w: &[f64]) -> Vec<f64> {
    let n3 = 3 * aux.natoms() as usize;
    let mut h = vec![0.0; n3 * n3];
    metric_second_into(aux, w, &mut h);
    h
}

/// Writes [`metric_hessian`] for each of a run of weights into `out`.
///
/// Every value of `out` is written: `w` is the run's `W^z` one after
/// another, each `naux_sphe × naux_sphe` column-major, and `out` their
/// Hessians in the same order, each `3 n_atom × 3 n_atom` at `(3 A + k) 3
/// n_atom + 3 B + l`. One walk over the shell pairs serves the whole run: a
/// pair sums its primitives' Hermite integrals once and meets each `W^z` in
/// turn. Each Hessian is bitwise [`metric_hessian`] at its own weight, which
/// calls this with a run of one.
///
/// ```
/// use fb_integrals_host::df_metric_hessian::{metric_hessian, metric_second_into};
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let w: Vec<f64> = (0..2 * n * n).map(|i| (i % 7) as f64 - 3.0).collect();
/// let mut out = vec![0.0; 2 * 36];
/// metric_second_into(&aux, &w, &mut out);
/// for z in 0..2 {
///     let one = metric_hessian(&aux, &w[z * n * n..(z + 1) * n * n]);
///     assert!(one.iter().zip(&out[36 * z..]).all(|(a, b)| a.to_bits() == b.to_bits()));
/// }
/// ```
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 2, MAX_ORDER),
    "no shell is past the Boys tables' l, two orders up"
)]
#[debug_requires(
    eq!(
        Some(0),
        (aux.nao_sphe() as usize)
            .checked_mul(aux.nao_sphe() as usize)
            .and_then(|nn| w.len().checked_rem(nn))
    ),
    "w is a run of naux_sphe × naux_sphe matrices"
)]
#[debug_requires(
    eq!(Some(out.len()), second_len(aux, w.len())),
    "out is a (3 n_atom)² Hessian a weight"
)]
pub fn metric_second_into(aux: &BasisSet, w: &[f64], out: &mut [f64]) {
    let n = aux.nao_sphe() as usize;
    let runs = w.len() / (n * n);
    let views = SolidHarmonics::through(aux);
    let (shells, atoms) = gradient_shells(aux);
    let l = views.len() - 1;
    let side = 2 * l + 3;
    let natom = atoms.len();
    // X_AB of every pair of atoms B < A, six values (xx, xy, xz, yy, yz,
    // zz), for each weight z at 6 ((A runs + z) n_atom + B): one task's
    // rows each.
    let mut blocks = vec![0.0; 6 * natom * natom * runs];
    blocks
        .par_chunks_mut((6 * natom * runs).max(1))
        .enumerate()
        .for_each_init(
            || {
                let ncart = views[l].ncart();
                let block = vec![0.0; ncart * ncart];
                let sum = vec![0.0; side * side * side];
                (block, sum, HermiteCoulomb::new(2 * l + 2))
            },
            |(block, sum, table), (ca, x)| {
                // The shells are in the atoms' order: every shell before
                // this atom's first is on an atom below it.
                for sa in atoms[ca].clone() {
                    for sb in 0..atoms[ca].start {
                        let (a, b) = (&shells[sa], &shells[sb]);
                        let (va, vb) = (&views[a.l], &views[b.l]);
                        let ncb = vb.ncart();
                        let d = a.l + b.l + 3;
                        primitive_sum(a, b, 2, table, sum);
                        // Two orders up: xx, xy, xz, yy, yz, zz.
                        let up = [2 * d * d, d * d + d, d * d + 1, 2 * d, d + 1, 2];
                        // The ket's Hermite sign, and both orders of the
                        // pair: its two atoms differ.
                        let sign: f64 = if b.l.is_multiple_of(2) { 2.0 } else { -2.0 };
                        for (wz, xz) in w.chunks_exact(n * n).zip(x.chunks_exact_mut(6 * natom)) {
                            cartesian_block(wz, n, (a, va), (b, vb), block);
                            let mut f = [0.0; 6];
                            for (ma, pa) in va.powers().iter().enumerate() {
                                for (mb, pb) in vb.powers().iter().enumerate() {
                                    let mv = block[ma * ncb + mb];
                                    if mv == 0.0 {
                                        continue;
                                    }
                                    let at =
                                        ((pa[0] + pb[0]) * d + pa[1] + pb[1]) * d + pa[2] + pb[2];
                                    for (o, step) in f.iter_mut().zip(up) {
                                        *o = mv.mul_add(sum[at + step], *o);
                                    }
                                }
                            }
                            for (to, fk) in xz[6 * b.atom..6 * b.atom + 6].iter_mut().zip(f) {
                                *to = sign.mul_add(fk, *to);
                            }
                        }
                    }
                }
            },
        );
    let n3 = 3 * natom;
    out.fill(0.0);
    for (z, h) in out.chunks_exact_mut(n3 * n3).enumerate() {
        for a in 0..natom {
            for b in 0..a {
                let at = 6 * ((a * runs + z) * natom + b);
                let x = &blocks[at..at + 6];
                let full = [[x[0], x[1], x[2]], [x[1], x[3], x[4]], [x[2], x[4], x[5]]];
                for (k, row) in full.iter().enumerate() {
                    for (l, &v) in row.iter().enumerate() {
                        h[(3 * a + k) * n3 + 3 * a + l] += v;
                        h[(3 * b + k) * n3 + 3 * b + l] += v;
                        h[(3 * a + k) * n3 + 3 * b + l] = -v;
                        h[(3 * b + k) * n3 + 3 * a + l] = -v;
                    }
                }
            }
        }
    }
}

/// The length of [`metric_second_into`]'s `out` for a `w` of `w_len`:
/// a `(3 n_atom)²` Hessian a weight, `None` on an overflow or an empty
/// aux basis.
fn second_len(aux: &BasisSet, w_len: usize) -> Option<usize> {
    let nn = (aux.nao_sphe() as usize).checked_mul(aux.nao_sphe() as usize)?;
    let n3 = 3 * aux.natoms() as usize;
    w_len.checked_div(nn)?.checked_mul(n3.checked_mul(n3)?)
}

/// Writes the first derivative of the metric, uncontracted, into `out`:
/// three matrices, one per Cartesian direction.
///
/// It is `M¹`, every value of `out` written: `∂(P|Q)/∂A_k` with `A` the
/// center of `P` and `Q`'s held still, at `k n² + P + n Q` for `n =
/// naux_sphe`, three `n × n` column-major matrices, x, y and z, over the aux
/// basis's solid harmonics. A pair on one atom is the bra's derivative
/// alone, not zero. Each `M¹[k]` is antisymmetric, since the metric depends
/// on the difference of the centers alone. So a step writes it into its
/// pinned staging and allocates nothing of its size.
///
/// The derivative by atom `X` of `(P|Q)` is `[P on X] M¹[k][P][Q] +
/// [Q on X] M¹[k][Q][P]`, which is how [`metric_gradient`] contracts it.
/// One rayon task per shell, writing that shell's columns. The
/// coefficients are used as `aux` holds them; place it
/// `primitive_normalized()`, as [`metric`](crate::df_metric::metric)'s.
///
/// ```
/// use fb_integrals_host::df_metric_hessian::metric_derivative_into;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let mut m1 = vec![0.0; 3 * n * n];
/// metric_derivative_into(&aux, &mut m1);
/// // Antisymmetric in P and Q: the ket's derivative is the bra's negated.
/// for k in 0..3 {
///     for p in 0..n {
///         for q in 0..n {
///             let (pq, qp) = (m1[k * n * n + p + n * q], m1[k * n * n + q + n * p]);
///             assert!((pq + qp).abs() <= 1e-12 * pq.abs().max(1.0));
///         }
///     }
/// }
/// ```
///
/// [`metric_gradient`]: crate::df_metric_gradient::metric_gradient
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 1, MAX_ORDER),
    "no shell is past the Boys tables' l, one order up"
)]
#[debug_requires(
    eq!(
        Some(out.len()),
        (aux.nao_sphe() as usize)
            .checked_mul(aux.nao_sphe() as usize)
            .and_then(|nn| nn.checked_mul(3))
    ),
    "out is 3 naux_sphe²"
)]
pub fn metric_derivative_into(aux: &BasisSet, out: &mut [f64]) {
    let n = aux.nao_sphe() as usize;
    let views = SolidHarmonics::through(aux);
    let (shells, _) = gradient_shells(aux);
    // Each shell's columns of the three matrices.
    let mut rest: Vec<&mut [f64]> = out.chunks_exact_mut(n * n).collect();
    let mut columns: Vec<Vec<&mut [f64]>> = Vec::with_capacity(shells.len());
    for shell in &shells {
        let width = n * views[shell.l].nsph();
        columns.push(
            rest.iter_mut()
                .map(|r| {
                    let (head, tail) = std::mem::take(r).split_at_mut(width);
                    *r = tail;
                    head
                })
                .collect(),
        );
    }
    columns.into_par_iter().enumerate().for_each_init(
        || PairScratch::new(&views),
        |scratch, (sb, mut columns)| {
            let b = &shells[sb];
            let nsb = views[b.l].nsph();
            for a in &shells[sb..] {
                let va = &views[a.l];
                metric_pair(a, b, &views, scratch, |k, block| {
                    for (ia, row) in block[..va.nsph() * nsb].chunks_exact(nsb).enumerate() {
                        for (ib, &v) in row.iter().enumerate() {
                            columns[k][a.row0 + ia + n * ib] = v;
                        }
                    }
                });
            }
        },
    );
    // The shell pairs a < b, the negated mirror of b > a.
    out.par_chunks_exact_mut(n * n).for_each(|m| {
        for shell in &shells {
            for q in shell.row0..shell.row0 + views[shell.l].nsph() {
                for p in 0..shell.row0 {
                    m[p + n * q] = -m[q + n * p];
                }
            }
        }
    });
}

/// What one shell pair of `M¹` is summed in, one per rayon job.
struct PairScratch {
    block: Vec<f64>,
    sum: Vec<f64>,
    table: HermiteCoulomb,
}

impl PairScratch {
    /// The scratch of the shells `views` reach.
    fn new(views: &[SolidHarmonics]) -> PairScratch {
        let l = views.len() - 1;
        let (nsph, side) = (views[l].nsph(), 2 * l + 2);
        PairScratch {
            block: vec![0.0; nsph * nsph],
            sum: vec![0.0; side * side * side],
            table: HermiteCoulomb::new(2 * l + 1),
        }
    }
}

/// The shell pair `a`, `b`'s `M¹[k]` block for each `k` in turn, handed
/// to `emit(k, block)` as `nsph_a × nsph_b` at `ia nsph_b + ib`.
fn metric_pair(
    a: &GradientShell,
    b: &GradientShell,
    views: &[SolidHarmonics],
    scratch: &mut PairScratch,
    mut emit: impl FnMut(usize, &[f64]),
) {
    let (va, vb) = (&views[a.l], &views[b.l]);
    // The ket's Hermite sign.
    let sign = if b.l.is_multiple_of(2) { 1.0 } else { -1.0 };
    let order = a.l + b.l;
    let d = order + 2;
    let PairScratch { block, sum, table } = scratch;
    primitive_sum(a, b, 1, table, sum);
    for k in 0..3 {
        let up = [d * d, d, 1][k];
        harmonic_sum(
            va,
            vb,
            sign,
            |t, u| sum[(t * d + u) * d + order - t - u + up],
            block,
        );
        emit(k, &block[..va.nsph() * vb.nsph()]);
    }
}

/// `M¹` by shell pair, the length of [`metric_first_into`]'s store:
/// three `nsph_a × nsph_b` blocks for each shell pair `a >= b` of `aux`,
/// `Σ_b 3 nsph_b (naux_sphe − row0_b)`.
#[must_use]
pub fn metric_first_len(aux: &BasisSet) -> usize {
    let n = aux.nao_sphe() as usize;
    let (shells, _) = gradient_shells(aux);
    shells
        .iter()
        .map(|b| 3 * (2 * b.l + 1) * (n - b.row0))
        .sum()
}

/// Writes the first derivative of the metric by shell pair into `out`, the
/// store `hessian_shell` builds beside the SCF (`docs/hessian.md`, "The
/// one-electron store").
///
/// It is [`metric_derivative_into`]'s `M¹` **by shell pair**, every value of
/// `out` written, [`metric_first_len`] long: for each shell `b` in order,
/// each shell `a >= b`, `M¹[k]`'s `(a, b)` block for x, y, z, `nsph_a ×
/// nsph_b` at `ia nsph_b + ib`. The rest of `M¹` is the negated mirror, so
/// the store is about half the matrices; [`metric_first_gather`] lays it out
/// as them, bitwise [`metric_derivative_into`]'s, each block being the same
/// arithmetic. One rayon task per shell `b`.
///
/// ```
/// use fb_integrals_host::df_metric_hessian::{
///     metric_derivative_into, metric_first_gather, metric_first_into, metric_first_len,
/// };
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let mut store = vec![0.0; metric_first_len(&aux)];
/// metric_first_into(&aux, &mut store);
/// let (mut gathered, mut direct) = (vec![0.0; 3 * n * n], vec![0.0; 3 * n * n]);
/// metric_first_gather(&aux, &store, &mut gathered);
/// metric_derivative_into(&aux, &mut direct);
/// assert!(gathered.iter().zip(&direct).all(|(a, b)| a.to_bits() == b.to_bits()));
/// ```
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 1, MAX_ORDER),
    "no shell is past the Boys tables' l, one order up"
)]
#[debug_requires(eq!(out.len(), metric_first_len(aux)), "out is metric_first_len long")]
pub fn metric_first_into(aux: &BasisSet, out: &mut [f64]) {
    let n = aux.nao_sphe() as usize;
    let views = SolidHarmonics::through(aux);
    let (shells, _) = gradient_shells(aux);
    let mut rest = out;
    let mut chunks = Vec::with_capacity(shells.len());
    for b in &shells {
        let (chunk, tail) =
            std::mem::take(&mut rest).split_at_mut(3 * views[b.l].nsph() * (n - b.row0));
        rest = tail;
        chunks.push(chunk);
    }
    chunks.into_par_iter().enumerate().for_each_init(
        || PairScratch::new(&views),
        |scratch, (sb, chunk)| {
            let b = &shells[sb];
            let mut at = 0;
            for a in &shells[sb..] {
                metric_pair(a, b, &views, scratch, |_, block| {
                    chunk[at..at + block.len()].copy_from_slice(block);
                    at += block.len();
                });
            }
        },
    );
}

/// Lays the store that [`metric_first_into`] wrote, `store`, out as the
/// three matrices of [`metric_derivative_into`] in `out`.
///
/// Every value of `out` is written, `3 naux_sphe²`: each block where that
/// function writes it, the rows above each shell's the negated mirror.
/// Bitwise that function's result.
#[debug_requires(eq!(store.len(), metric_first_len(aux)), "store is metric_first_into's")]
#[debug_requires(
    eq!(
        Some(out.len()),
        (aux.nao_sphe() as usize)
            .checked_mul(aux.nao_sphe() as usize)
            .and_then(|nn| nn.checked_mul(3))
    ),
    "out is 3 naux_sphe²"
)]
pub fn metric_first_gather(aux: &BasisSet, store: &[f64], out: &mut [f64]) {
    let n = aux.nao_sphe() as usize;
    let views = SolidHarmonics::through(aux);
    let (shells, _) = gradient_shells(aux);
    let mut at = 0;
    for b in &shells {
        let nsb = views[b.l].nsph();
        for a in &shells[b.index..] {
            let nsa = views[a.l].nsph();
            for k in 0..3 {
                let m = &mut out[k * n * n..(k + 1) * n * n];
                let block = &store[at..at + nsa * nsb];
                at += nsa * nsb;
                for (ia, row) in block.chunks_exact(nsb).enumerate() {
                    for (ib, &v) in row.iter().enumerate() {
                        m[a.row0 + ia + n * (b.row0 + ib)] = v;
                    }
                }
            }
        }
    }
    // The shell pairs a < b, the negated mirror of b > a.
    out.par_chunks_exact_mut(n * n).for_each(|m| {
        for shell in &shells {
            for q in shell.row0..shell.row0 + views[shell.l].nsph() {
                for p in 0..shell.row0 {
                    m[p + n * q] = -m[q + n * p];
                }
            }
        }
    });
}

/// Returns [`metric_gradient`] at `w` from the store that
/// [`metric_first_into`] wrote, to the rounding of sums taken in another
/// order.
///
/// It is `Σ_PQ W_PQ ∂(P|Q)/∂R_Ak` from the store [`metric_first_into`]
/// wrote, `store`, `n_atom × 3` at `3 A + k`, for the spherical `w`,
/// `naux_sphe × naux_sphe` column-major, `(W + Wᵀ) / 2` alone reaching it.
/// Each pair of shells on two atoms `a > b` dots its blocks with the same
/// block of W, twice for both orders, onto `a`'s atom and, negated, onto
/// `b`'s; a pair on one atom adds nothing. Its driver, one task per atom
/// folded in the atoms' order, is the contracted form's: bitwise the same on
/// any thread count.
///
/// ```
/// use fb_integrals_host::df_metric_gradient::metric_gradient;
/// use fb_integrals_host::df_metric_hessian::{
///     metric_first_contract, metric_first_into, metric_first_len,
/// };
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let mut store = vec![0.0; metric_first_len(&aux)];
/// metric_first_into(&aux, &mut store);
/// let w = vec![1.0; n * n];
/// let stored = metric_first_contract(&aux, &store, &w);
/// for (a, b) in stored.iter().zip(&metric_gradient(&aux, &w)) {
///     assert!((a - b).abs() <= 1e-12);
/// }
/// ```
///
/// [`metric_gradient`]: crate::df_metric_gradient::metric_gradient
#[debug_requires(eq!(store.len(), metric_first_len(aux)), "store is metric_first_into's")]
#[debug_requires(
    eq!(Some(w.len()), (aux.nao_sphe() as usize).checked_mul(aux.nao_sphe() as usize)),
    "w is naux_sphe × naux_sphe"
)]
#[must_use]
pub fn metric_first_contract(aux: &BasisSet, store: &[f64], w: &[f64]) -> Vec<f64> {
    let n = aux.nao_sphe() as usize;
    let (shells, atoms) = gradient_shells(aux);
    // Each shell b's first value in the store: its blocks against every
    // a >= b, three each, one after another.
    let mut first = Vec::with_capacity(shells.len());
    let mut at = 0;
    for b in &shells {
        first.push(at);
        at += 3 * (2 * b.l + 1) * (n - b.row0);
    }
    let mut g = vec![0.0; 3 * atoms.len()];
    per_atom(
        &shells,
        &atoms,
        false,
        g.len(),
        || (),
        |(), x, a, b| {
            let (nsa, nsb) = (2 * a.l + 1, 2 * b.l + 1);
            // The shells b..a cover the rows from b's first to a's.
            let at = first[b.index] + 3 * nsb * (a.row0 - b.row0);
            for (k, block) in store[at..][..3 * nsa * nsb]
                .chunks_exact(nsa * nsb)
                .enumerate()
            {
                let v = 2.0 * dot_block(block, w, n, (a.row0, nsa), (b.row0, nsb));
                x[3 * a.atom + k] += v;
                x[3 * b.atom + k] -= v;
            }
        },
        |_, x| {
            for (to, from) in g.iter_mut().zip(x) {
                *to += from;
            }
        },
    );
    g
}
