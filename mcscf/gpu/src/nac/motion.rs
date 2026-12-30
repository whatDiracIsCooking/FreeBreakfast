//! Holds a combination's pieces on gpu0: the pair coefficients P, D^X's orbital response and
//! the basis-motion matrix.

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};

use super::ANTISYMMETRY;
use super::numerator::{add_pair, scratch_len};
use crate::root_rotation::GAP_FLOOR as ROOT_GAP_FLOOR;
use crate::{OP_N, OP_T, as_i32};

/// Writes the combination's pair coefficients P into `into` from `t`, T over
/// the roots.
///
/// `t` is `n_roots × n_roots` column-major (T_MN at `M + n_roots N`, M the
/// bra), at the roots' `energies`: `P_MN = P_NM = T_MN / (E_N − E_M)` off
/// the diagonal, 0 on it, in P's layout, so that
/// [`crate::gradient::Tenants`]' fold `Σ_rs P_rs (γ^(rs), Γ^(rs))` is
/// `Σ_{M<N} 2 T_MN / (E_N − E_M) (γ^(MN), Γ^(MN))`, the pairs' numerators
/// over their gaps as one functional (the module's "A combination of
/// couplings"). Each element is T's antisymmetric part, `½ (T_MN − T_NM)`,
/// over the gap.
///
/// ```
/// use fb_mcscf::nac::pair_coefficients;
///
/// // One pair, T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ), 0.25 hartree apart: γ^(01) / 0.25.
/// let mut p = [f64::NAN; 4];
/// pair_coefficients(&[0.0, -0.5, 0.5, 0.0], &[-1.0, -0.75], &mut p).unwrap();
/// assert_eq!(p, [0.0, 2.0, 2.0, 0.0]);
/// let symmetric = [0.0, 0.5, 0.5, 0.0];
/// assert!(pair_coefficients(&symmetric, &[-1.0, -0.75], &mut p).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` for a T of another size than the energies' square, not
/// finite, or not antisymmetric within 1e-12 of its largest element;
/// `Numerical` naming both roots for a pair T couples whose roots are under
/// 1e-8 hartree apart (`docs/nevpt2_gradient.md`, "The coupling"), or
/// whose gap is not finite; `into` is then unspecified.
#[debug_requires(eq!(into.len(), t.len()), "P is T's size")]
pub fn pair_coefficients(t: &[f64], energies: &[f64], into: &mut [f64]) -> Status {
    let n = energies.len();
    if t.len() != n * n || t.iter().any(|x| !x.is_finite()) {
        return Err(Error::config(format!(
            "mcscf nac: a combination's T is {} finite numbers, a matrix over the {n} roots",
            t.len()
        )));
    }
    let largest = fb_core::primitives::max_abs(t);
    let p = into;
    p.fill(0.0);
    for m in 0..n {
        for k in m..n {
            let (upper, lower) = (t[m + n * k], t[k + n * m]);
            if (upper + lower).abs() > ANTISYMMETRY * largest {
                return Err(Error::config(format!(
                    "mcscf nac: a combination's T is not antisymmetric: T_{m}{k} = {upper:e} and \
                     T_{k}{m} = {lower:e}, beyond {ANTISYMMETRY:.0e} of its largest {largest:e}"
                )));
            }
            let coupled = 0.5 * (upper - lower);
            if k == m || coupled == 0.0 {
                continue;
            }
            let gap = energies[k] - energies[m];
            if !gap.is_finite() || gap.abs() < ROOT_GAP_FLOOR {
                return Err(Error::numerical(format!(
                    "mcscf nac: roots {m} and {k}, which T couples, are {:.3e} hartree apart, \
                     under {ROOT_GAP_FLOOR:.0e}: their numerator divides by the gap",
                    gap.abs()
                )));
            }
            p[m + n * k] = coupled / gap;
            p[k + n * m] = coupled / gap;
        }
    }
    Ok(())
}

/// Writes D^X's orbital right-hand side into `into` over the packed pairs
/// ([`crate::orbital_pairs`]).
///
/// It is `gradient` plus `D^X_pq − D^X_qp` at each pair p > q, the gradient
/// of `Σ_xy D^X_xy κ_xy` along the packed x_pq, in A's place
/// (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"). `d_x` is
/// D^X, `n_mo × n_mo` column-major (D^X_xy at `x + n_mo y`, x the bra's
/// orbital, as γ^MN_xy = ⟨M|E_xy|N⟩), any block; only its two non-redundant
/// blocks and their transposes are read. `gradient` is the rest of the
/// right-hand side (the combination's Σ P_rs g^(rs), or zeros for D^X
/// alone). Two `geam`s a block on `gpu`'s stream, the difference through
/// `scratch`, at least the pairs' count.
///
/// # Errors
/// The failure of a `geam`.
#[debug_requires(le!(n_core + n_act, n_mo), "the core and the active space within the orbitals")]
#[debug_requires(
    fits_i32!(n_mo.checked_mul(n_mo)) && eq!(d_x.len(), n_mo * n_mo),
    "D^X is n_mo × n_mo, n_mo² a 32-bit extent"
)]
#[debug_requires(
    eq!(gradient.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act))
        && eq!(into.len(), gradient.len())
        && le!(gradient.len(), scratch.len()),
    "the right-hand sides are over the packed pairs, the scratch at least as long"
)]
pub fn density_gradient(
    gpu: &GpuResources,
    (n_mo, n_core, n_act): (usize, usize, usize),
    d_x: &impl DeviceSlice<f64>,
    gradient: &impl DeviceSlice<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let o = n_core + n_act;
    // The packed blocks (first row, first column, rows, columns, offset):
    // rows [n_core, n_mo) of the core columns, then rows [n_occ, n_mo) of
    // the active ones.
    let blocks = [
        (n_core, 0, n_mo - n_core, n_core, 0),
        (o, n_core, n_mo - o, n_act, n_core * (n_mo - n_core)),
    ];
    // In range: every extent is within n_mo, whose square is an i32 by the
    // contract.
    let mi = as_i32(n_mo)?;
    for (row, col, rows, cols, at) in blocks.into_iter().filter(|b| b.2 * b.3 > 0) {
        let (ri, ci, len) = (as_i32(rows)?, as_i32(cols)?, rows * cols);
        let lower = row + n_mo * col;
        let upper = col + n_mo * row;
        let mut diff = part_mut(scratch, 0, len);
        gpu.geam(
            OP_N,
            OP_T,
            ri,
            ci,
            1.0,
            &part(d_x, lower, d_x.len() - lower),
            mi,
            -1.0,
            &part(d_x, upper, d_x.len() - upper),
            mi,
            &mut diff,
            ri,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ri,
            ci,
            1.0,
            &part(gradient, at, len),
            ri,
            1.0,
            &diff,
            ri,
            &mut part_mut(into, at, len),
            ri,
        )?;
    }
    Ok(())
}

/// Returns the device scratch [`motion_matrix`] takes, in doubles, at `n_ao`
/// AOs, `n_mo` orbitals, `n_act` active ones and CI vectors of `dim` in the
/// full layout.
///
/// It is a pair's ([`scratch_len`]) or `C (D^Xᵀ − D^X)` (`n_ao × n_mo`),
/// whichever is longer, the two in turn.
#[must_use]
pub fn motion_scratch_len(n_ao: usize, n_mo: usize, n_act: usize, dim: usize) -> usize {
    scratch_len(n_ao, n_act, dim).max(n_ao * n_mo)
}

/// Writes a combination's basis-motion matrix `C (Mᵀ − M) Cᵀ` into `into`,
/// `n_ao × n_ao` column-major on `gpu`'s stream.
///
/// Here M = D^X plus γ^T in the active block, γ^T = Σ_MN T_MN γ^MN at γ^MN =
/// `trans_rdm1(M, N)`: the host's `½ G[·]` of it (`fb_integrals_host`'s
/// `overlap_half_gradient`) is the combination's CSF term and D^X's basis
/// motion together, d^CSF_IJ at T = `½ (e_I e_Jᵀ − e_J e_Iᵀ)` (the module's
/// "A combination of couplings"; [`csf_matrix`]'s at that pair). `roots` are
/// the `t.len().isqrt()` roots in the full layout, side by side, over
/// `sets`; `t` is T as [`pair_coefficients`] takes it; `d_x` D^X as
/// [`density_gradient`] takes it, or none; `c` the orbitals, `n_ao × n_mo`,
/// columns `[n_core, n_core + n_act)` the active ones. D^X's part is two
/// gemms into `C (D^Xᵀ − D^X)` and one against Cᵀ; then each pair M < N of
/// T's antisymmetric part, `(T_MN − T_NM) C_a (γ^MNᵀ − γ^MN) C_aᵀ`, one
/// `trans_rdm1` and [`csf_matrix`]'s products, added.
///
/// # Errors
/// The failure of an enqueue, a launch, a gemv, a `geam` or a gemm.
#[debug_requires(
    le!(1, n_act) && le!(n_core + n_act, c.len() / n_ao.max(1)),
    "n_act at least 1, the core and the active space within C's columns"
)]
#[debug_requires(
    fits_i32!(n_ao.checked_mul(n_ao)) && le!(c.len() / n_ao.max(1), n_ao) && eq!(c.len() % n_ao.max(1), 0),
    "C is n_ao × n_mo, n_mo ≤ n_ao, n_ao² a 32-bit extent"
)]
#[debug_requires(
    le!(1, t.len()) && eq!(t.len().isqrt().pow(2), t.len()) && eq!(roots.len() % t.len().isqrt(), 0),
    "T is a matrix over the roots, which are whole vectors"
)]
#[debug_requires(
    d_x.as_ref().is_none_or(|d| d.len() == (c.len() / n_ao.max(1)).pow(2)),
    "D^X is n_mo × n_mo"
)]
#[debug_requires(
    le!(motion_scratch_len(n_ao, c.len() / n_ao.max(1), n_act, roots.len() / t.len().isqrt()), scratch.len()),
    "the scratch holds a pair's products and C (D^Xᵀ − D^X)"
)]
#[debug_requires(eq!(into.len(), n_ao * n_ao), "the matrix is n_ao × n_ao")]
pub fn motion_matrix(
    gpu: &GpuResources,
    sets: (&DeviceStringSet, &DeviceStringSet),
    (roots, t): (&impl DeviceSlice<f64>, &[f64]),
    d_x: Option<Part<'_, f64>>,
    (c, n_ao, (n_core, n_act)): (&impl DeviceSlice<f64>, usize, (usize, usize)),
    scratch: &mut impl DeviceSliceMut<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, m) = (n_ao, c.len() / n_ao);
    let n_roots = t.len().isqrt();
    let dim = roots.len() / n_roots;
    // In range: n_mo ≤ n_ao, whose square is an i32 by the contract.
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    let mut beta = 0.0;
    if let Some(d) = d_x {
        let mut half = part_mut(scratch, 0, n * m);
        gpu.gemm(
            OP_N, OP_T, ni, mi, mi, 1.0, c, ni, &d, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, -1.0, c, ni, &d, mi, 1.0, &mut half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, c, ni, 0.0, into, ni)?;
        beta = 1.0;
    }
    let c_act = part(c, n * n_core, n * n_act);
    for low in 0..n_roots {
        for high in low + 1..n_roots {
            let coefficient = t[low + n_roots * high] - t[high + n_roots * low];
            if coefficient == 0.0 {
                continue;
            }
            add_pair(
                gpu,
                sets,
                (&part(roots, low * dim, dim), &part(roots, high * dim, dim)),
                coefficient,
                (&c_act, n, n_act),
                scratch,
                (beta, into),
            )?;
            beta = 1.0;
        }
    }
    if beta == 0.0 {
        gpu.stream().zero(into)?;
    }
    Ok(())
}
