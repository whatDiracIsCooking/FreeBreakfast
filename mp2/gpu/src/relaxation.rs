//! The DF-MP2 gradient's two densities after the Z-vector
//! (`docs/mp2_gradient.md`, "The Z-vector", "The energy-weighted
//! density"): [`x_without_z`], X's part that holds no z on the host, and
//! [`relaxed_densities`], the relaxed density's correction P_AO and the
//! energy-weighted density W on gpu0 from z's left factor and its block's
//! J/K sum, and [`relaxed_mo`], the relaxed density in the MO basis from
//! P⁰'s two blocks and z on the host. The solve and z's block's J/K pass
//! between them are the caller's. Written from the safe wrappers alone.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, wwr_blas_operation};

use crate::lagrangian::dim;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// X's part that holds no z, in the MO basis, into `x_mo`, `n × n`, and
/// `C_occ diag(ε_occ)` into `c_eps`, `n × o`, at `n` AOs and `o` occupied
/// orbitals of which the first `frozen` are frozen, `v = n − o` virtual:
///
/// ```text
/// X_oo′ = Y^oo_oo′ + Y^oo_o′o + ½ (ε_o + ε_o′) P_oo′ + 2 δ_oo′ ε_o
/// X_ab  = Y^vv_ab + Y^vv_ba + ½ (ε_a + ε_b) P_ab
/// X_ai  = X_ia = 2 Y^ov_ia
/// ```
///
/// the SCF's `2 diag(ε_occ)` on the occupied diagonal; Y^oo's frozen
/// columns are zero. `c` is the SCF's C on the host, `n × n_mo`
/// column-major, and `eps` its orbital energies; `p_occupied` P⁰'s
/// occupied block (`o × o`) and `p_ab` its virtual one (`v × v`); `y_oo`
/// (`o × (o − frozen)`), `y_ov` (`o × v`) and `y_vv` (`v × v`) the
/// Lagrangian's Y, each column-major.
#[debug_requires(le!(o, n), "no more occupied orbitals than AOs")]
#[debug_requires(le!(frozen, o), "no more frozen orbitals than occupied ones")]
pub fn x_without_z(
    (n, o, frozen): (usize, usize, usize),
    (c, eps): (&[f64], &[f64]),
    (p_occupied, p_ab): (&[f64], &[f64]),
    (y_oo, y_ov, y_vv): (&[f64], &[f64], &[f64]),
    x_mo: &mut [f64],
    c_eps: &mut [f64],
) {
    let v = n - o;
    x_mo.fill(0.0);
    let y = |row: usize, column: usize| {
        if column < frozen {
            0.0
        } else {
            y_oo[row + o * (column - frozen)]
        }
    };
    for p in 0..o {
        for r in 0..o {
            x_mo[r + n * p] = y(r, p) + y(p, r) + 0.5 * (eps[r] + eps[p]) * p_occupied[r + o * p];
        }
        x_mo[p + n * p] += 2.0 * eps[p];
        for b in 0..v {
            let element = 2.0 * y_ov[p + o * b];
            x_mo[o + b + n * p] = element;
            x_mo[p + n * (o + b)] = element;
        }
    }
    for b in 0..v {
        for d in 0..v {
            x_mo[o + d + n * (o + b)] = y_vv[d + v * b]
                + y_vv[b + v * d]
                + 0.5 * (eps[o + d] + eps[o + b]) * p_ab[d + v * b];
        }
    }
    for (i, column) in c_eps.chunks_exact_mut(n).enumerate() {
        for (scaled, value) in column.iter_mut().zip(&c[n * i..n * (i + 1)]) {
            *scaled = eps[i] * value;
        }
    }
}

/// The relaxed density P in the MO basis into `into`, `n × n` column-major
/// at `n` AOs and `o` occupied orbitals, frozen and active, `v = n − o`
/// virtual: P⁰'s occupied block `p_occupied` (`o × o`), its virtual one
/// `p_ab` (`v × v`), and `z` (`v × o`) in the two occupied-virtual blocks
/// between them, symmetric.
#[debug_requires(le!(o, n), "no more occupied orbitals than AOs")]
pub fn relaxed_mo(
    (n, o): (usize, usize),
    (p_occupied, p_ab): (&[f64], &[f64]),
    z: &[f64],
    into: &mut [f64],
) {
    let v = n - o;
    into.fill(0.0);
    for p in 0..o {
        into[n * p..n * p + o].copy_from_slice(&p_occupied[o * p..o * (p + 1)]);
        for b in 0..v {
            let element = z[b + v * p];
            into[o + b + n * p] = element;
            into[p + n * (o + b)] = element;
        }
    }
    for b in 0..v {
        into[n * (o + b) + o..n * (o + b + 1)].copy_from_slice(&p_ab[v * b..v * (b + 1)]);
    }
}

/// P_AO and W on `gpu`, enqueued with no read, at `n` AOs and `o`
/// occupied orbitals, frozen and active:
///
/// ```text
/// P_AO = P⁰_AO + (C_vir z) C_occᵀ + C_occ (C_vir z)ᵀ
/// W    = C X⁰ Cᵀ + (C_vir z) (C_occ diag ε)ᵀ + (C_occ diag ε) (C_vir z)ᵀ
///        + 2 C_occ [C_occᵀ (G(P⁰_AO) + G_z) C_occ] C_occᵀ
/// ```
///
/// X⁰ X's part that holds no z ([`x_without_z`]), the middle two terms
/// `ε_i z_ai`'s, and `G_z` z's block's J/K sum. `c` is C on the device,
/// `n × n_mo` column-major; `left` z's left factor `C_vir z` and `g_z`
/// its `G_z`, both the caller's; `x_mo` X⁰, `c_eps` `C_occ diag(ε_occ)`
/// and `g_ao` `G(P⁰_AO)`, as [`x_without_z`] and the Lagrangian left
/// them; `p_ao` P⁰_AO on entry and P_AO on return, `w_ao` W on return.
/// `work` is the caller's: `C X⁰` (`n × n`), then `G C_occ` (`n × o`),
/// `C_occᵀ G C_occ` (`o × o`) and `C_occ` times it (`n × o`), each
/// column-major.
///
/// # Errors
/// `Unsupported`, naming `step`, for a dimension past a gemm's; a gemm's
/// failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the guard, the step, the dimensions, C, z's two, X⁰'s three, the outputs and the work"
)]
pub fn relaxed_densities<C: DeviceSlice<f64>>(
    gpu: &GpuResources,
    step: &str,
    (n, o): (usize, usize),
    c: &C,
    (left, g_z): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (x_mo, c_eps, g_ao): (
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
    ),
    (p_ao, w_ao): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (half, g_half, g_oo, c_g): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
) -> Status {
    let (dn, d_occ) = (dim(step, n)?, dim(step, o)?);
    let c_o = part(c, 0, n * o);
    // P_AO = P⁰_AO + (C_vir z) C_occᵀ + C_occ (C_vir z)ᵀ.
    gpu.gemm(
        OP_N, OP_T, dn, dn, d_occ, 1.0, left, dn, &c_o, dn, 1.0, p_ao, dn,
    )?;
    gpu.gemm(
        OP_N, OP_T, dn, dn, d_occ, 1.0, &c_o, dn, left, dn, 1.0, p_ao, dn,
    )?;
    // W: (C X) Cᵀ of the part that holds no z, then ε_i z_ai's.
    gpu.gemm(OP_N, OP_N, dn, dn, dn, 1.0, c, dn, x_mo, dn, 0.0, half, dn)?;
    gpu.gemm(OP_N, OP_T, dn, dn, dn, 1.0, half, dn, c, dn, 0.0, w_ao, dn)?;
    gpu.gemm(
        OP_N, OP_T, dn, dn, d_occ, 1.0, left, dn, c_eps, dn, 1.0, w_ao, dn,
    )?;
    gpu.gemm(
        OP_N, OP_T, dn, dn, d_occ, 1.0, c_eps, dn, left, dn, 1.0, w_ao, dn,
    )?;
    // 2 C_occ [C_occᵀ G(P_AO) C_occ] C_occᵀ, G the Lagrangian's plus
    // z's block's.
    gpu.gemm(
        OP_N, OP_N, dn, d_occ, dn, 1.0, g_ao, dn, &c_o, dn, 0.0, g_half, dn,
    )?;
    gpu.gemm(
        OP_N, OP_N, dn, d_occ, dn, 1.0, g_z, dn, &c_o, dn, 1.0, g_half, dn,
    )?;
    gpu.gemm(
        OP_T, OP_N, d_occ, d_occ, dn, 1.0, &c_o, dn, g_half, dn, 0.0, g_oo, d_occ,
    )?;
    gpu.gemm(
        OP_N, OP_N, dn, d_occ, d_occ, 1.0, &c_o, dn, g_oo, d_occ, 0.0, c_g, dn,
    )?;
    gpu.gemm(
        OP_N, OP_T, dn, dn, d_occ, 2.0, c_g, dn, &c_o, dn, 1.0, w_ao, dn,
    )
}
