//! The overlap's nuclear derivative contracted with a matrix,
//! `Σ_μν M_μν ∂S_μν/∂R_Ak`, computed on the host: plain Rust on rayon's
//! threads, no device and no kernel library.
//!
//! **The integral.** A Cartesian primitive pair's overlap factors over the
//! axes, `S = s_x s_y s_z`, each `s_ij` the one-axis Obara-Saika overlap of
//! `x_A^i x_B^j exp(-a x_A² - b x_B²)` (as [`overlap_via_cartesian`]
//! builds it). The derivative by the bra's center along `k` touches its
//! own axis alone,
//!
//! ```text
//! ∂s_ij/∂A_x = 2a s_(i+1)j - i s_(i-1)j
//! ```
//!
//! so the bra's overlaps are taken one power up. `S` depends on `A - B`
//! alone, so the ket's derivative is the bra's negated, and a shell pair on
//! one atom adds nothing: it is skipped.
//!
//! **The matrix.** `M` is over the solid harmonics of the basis, `n × n`
//! column-major for `n = nao_sphe`. Only `(M + Mᵀ) / 2` reaches the
//! result, since `S` is symmetric, so `M` need not be. Each shell pair
//! carries its block of it to its Cartesian functions and sums its
//! primitives against that; no basis-wide transform is formed. The rayon
//! tasks are one per atom, and the result is bitwise the same on any
//! thread count (the pool it is called in sets the count: a step's
//! [`HostPool`](crate::pool::HostPool), or rayon's global one).
//!
//! **The half derivative.** [`overlap_half_gradient`] keeps the bra's
//! derivative alone, `Σ_{m on A} Σ_n a_mn ⟨∂m/∂A_k | n⟩`, for a matrix
//! that is not symmetric: the CASSCF coupling's CSF term
//! (`docs/casscf_gradient.md`, "The coupling"). It is the same pair sum
//! over the same bra derivative, each pair's block of `a` and of `aᵀ`
//! carried apart, and it takes a pair on one atom too, since there the
//! bra's half is not zero though the whole is.
//!
//! [`overlap_via_cartesian`]: crate::s_overlap::overlap_via_cartesian

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{
    GradientShell, by_center, carried_block, cartesian_block, gradient_shells, per_atom,
};
use crate::shells::obara_saika;

/// Returns the derivative of the overlap by every atom's position,
/// contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂S_μν/∂R_Ak` over `basis`, `n_atom × 3` at `3 A + k`,
/// for the spherical `m`, `nao_sphe × nao_sphe` column-major, contracted
/// with `(M + Mᵀ) / 2`. The coefficients are used as `basis` holds them;
/// place it `primitive_normalized()`, as
/// [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::s_overlap_gradient::overlap_gradient;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let g = overlap_gradient(&basis, &vec![1.0; n * n]);
/// // S is translationally invariant: the atoms' rows sum to zero.
/// assert_eq!(g.len(), 9);
/// for k in 0..3 {
///     assert!((g[k] + g[3 + k] + g[6 + k]).abs() <= 1e-14);
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn overlap_gradient(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    overlap_gradients(basis, &[m]).swap_remove(0)
}

/// [`overlap_gradient`] at each of `ms` in one sweep of the shell pairs: a
/// primitive pair's overlaps are built once and met by every matrix's
/// block, each matrix's sum taken in the order its own sweep takes it.
pub(crate) fn overlap_gradients(basis: &BasisSet, ms: &[&[f64]]) -> Vec<Vec<f64>> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    let len = 3 * atoms.len();
    let mut out = vec![vec![0.0; len]; ms.len()];
    per_atom(
        &shells,
        &atoms,
        false,
        len * ms.len(),
        || {
            (
                vec![0.0; ncart * ncart * ms.len()],
                vec![[0.0; 3]; ms.len()],
            )
        },
        |(blocks, ds), g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            for (m, block) in ms.iter().zip(blocks.chunks_exact_mut(ncart * ncart)) {
                cartesian_block(m, n, (a, va), (b, vb), block);
            }
            // Both orders of the pair: its two atoms differ.
            bra_derivative((blocks, ncart * ncart), 2.0, (a, va), (b, vb), ds);
            for (ds, g) in ds.iter().zip(g.chunks_exact_mut(len)) {
                for (k, dsk) in ds.iter().enumerate() {
                    g[3 * a.atom + k] += dsk;
                    g[3 * b.atom + k] -= dsk;
                }
            }
        },
        |_, g| {
            for (out, g) in out.iter_mut().zip(g.chunks_exact(len)) {
                for (to, from) in out.iter_mut().zip(g) {
                    *to += from;
                }
            }
        },
    );
    out
}

/// Returns the derivative of the overlap taken on the centre of the bra
/// function alone, contracted with `a`, where the bra is the row index.
///
/// It is `G[a][A, k] = Σ_{m on A} Σ_n a_mn ⟨∂m/∂A_k | n⟩` over `basis`,
/// `n_atom × 3` at `3 A + k`, for the spherical `a`, `nao_sphe × nao_sphe`
/// column-major (`a_mn` at `m + n · nao_sphe`), not symmetric in general. It
/// is PySCF's `-int1e_ipovlp` (`mf_grad.get_ovlp`) contracted over its first
/// AO index with `a`'s rows, `Σ_{m on A} Σ_n s1[k, m, n] a[m, n]`. The ket's
/// half is `G[aᵀ]`, and `G[a] + G[aᵀ]` is [`overlap_gradient`] at `a`; the
/// coupling's CSF term is `½ G[Dᵀ − D]`, so the transpose flips its sign.
/// `G[a]` is not translationally invariant: its atoms' rows need not sum to
/// zero. The coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as [`overlap_gradient`]'s.
///
/// ```
/// use fb_integrals_host::s_overlap_gradient::{overlap_gradient, overlap_half_gradient};
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let a: Vec<f64> = (0..n * n).map(|i| ((7 * i) % 11) as f64 - 5.0).collect();
/// let at: Vec<f64> = (0..n * n).map(|i| a[(i % n) * n + i / n]).collect();
/// // The bra's half and the ket's are the whole derivative.
/// let (bra, ket) = (overlap_half_gradient(&basis, &a), overlap_half_gradient(&basis, &at));
/// for (g, whole) in overlap_gradient(&basis, &a).iter().enumerate() {
///     assert!((bra[g] + ket[g] - whole).abs() <= 1e-12);
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(a.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "a is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn overlap_half_gradient(basis: &BasisSet, a: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    let mut out = vec![0.0; 3 * atoms.len()];
    per_atom(
        &shells,
        &atoms,
        true,
        out.len(),
        || (vec![0.0; 2 * ncart * ncart], [[0.0; 3]; 2]),
        |(blocks, ds), g, sa, sb| {
            let (va, vb) = (&views[sa.l], &views[sb.l]);
            let (ab, ba) = blocks.split_at_mut(ncart * ncart);
            // a's block with sa's functions the bra, and aᵀ's: sb's the bra.
            carried_block(|p, q| a[p + n * q], (sa, va), (sb, vb), ab);
            if sa.index == sb.index {
                bra_derivative((ab, ncart * ncart), 1.0, (sa, va), (sb, vb), &mut ds[..1]);
                for (k, dsk) in ds[0].iter().enumerate() {
                    g[3 * sa.atom + k] += dsk;
                }
                return;
            }
            carried_block(|p, q| a[q + n * p], (sa, va), (sb, vb), ba);
            // ⟨∂sb/∂B | sa⟩ is −⟨∂sa/∂A | sb⟩, the pair's overlap a
            // function of A − B, on one atom as on two.
            bra_derivative((blocks, ncart * ncart), 1.0, (sa, va), (sb, vb), ds);
            let [d_ab, d_ba] = *ds;
            for k in 0..3 {
                g[3 * sa.atom + k] += d_ab[k];
                g[3 * sb.atom + k] -= d_ba[k];
            }
        },
        |_, g| {
            for (to, from) in out.iter_mut().zip(g) {
                *to += from;
            }
        },
    );
    out
}

/// `scale Σ_ij block_ij ∂⟨i|j⟩/∂A_k` into `ds`, one row a block of
/// `blocks`, `stride` apart, `i` over `a`'s Cartesian functions and `j`
/// over `b`'s, the derivative by `a`'s centre alone: each block in
/// [`cartesian_block`]'s layout, summed over the pair's primitives.
fn bra_derivative(
    (blocks, stride): (&[f64], usize),
    scale: f64,
    (a, va): (&GradientShell, &SolidHarmonics),
    (b, vb): (&GradientShell, &SolidHarmonics),
    ds: &mut [[f64; 3]],
) {
    let ncb = vb.ncart();
    let d = b.l + 1;
    ds.fill([0.0; 3]);
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            // The bra one power up, for its derivative.
            let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                obara_saika(a.l + 1, b.l, ea, eb, a.center[k], b.center[k])
            });
            let at = |k: usize, i: usize, j: usize| s[k][i * d + j];
            let c = scale * ca * cb;
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    let mv = |row: usize| blocks[row * stride + ia * ncb + ib];
                    if (0..ds.len()).all(|row| mv(row) == 0.0) {
                        continue;
                    }
                    let sv = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                    for k in 0..3 {
                        let dk = by_center(ea, pa[k], |i| at(k, i, pb[k]));
                        for (row, dsb) in ds.iter_mut().enumerate() {
                            dsb[k] += c * mv(row) * dk * sv[(k + 1) % 3] * sv[(k + 2) % 3];
                        }
                    }
                }
            }
        }
    }
}
