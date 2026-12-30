//! Forms `F + F_L` on gpu0 from its uploaded operands: the average's
//! F̄^A and F̄, the adjoint's own terms, and the response's potentials in
//! the MO basis.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};

use super::Sizes;
#[cfg(doc)]
use crate::gradient::spans::fock_len;
use crate::{OP_N, OP_T, as_i32};

/// `F + F_L`'s operands on gpu0, the upload's pieces ([`fock_len`]'s
/// layout), F^I and the active-space integrals, each a matrix the BLAS
/// takes, with their extents: ppaa and papa `n_mo² × n_act²` for F^A, and
/// `n_mo × n_mo n_act²` for their contractions with Γ.
pub(super) struct FockOperands<'f> {
    pub(super) kappa: Part<'f, f64>,
    pub(super) kappa_act: Part<'f, f64>,
    pub(super) k_ext: Part<'f, f64>,
    pub(super) e_act: Part<'f, f64>,
    pub(super) gamma1: Part<'f, f64>,
    pub(super) gamma23: Part<'f, f64>,
    pub(super) gamma_bar: Part<'f, f64>,
    pub(super) gamma_l: Part<'f, f64>,
    pub(super) fi: Part<'f, f64>,
    pub(super) fi_act: Part<'f, f64>,
    pub(super) ppaa: Part<'f, f64>,
    pub(super) papa: Part<'f, f64>,
    pub(super) mm: i32,
    pub(super) aa: i32,
    pub(super) ma2: i32,
    pub(super) a3: i32,
}

/// What `F + F_L`'s stages write: the work's F^A(γ̄), F^A(γ_L), F̄,
/// `F^I κ_act + V_cL` and the Γ contractions' factor, `F + F_L` itself
/// and the `n_ao × n_mo` product, beside the response's J/K sums they
/// read.
pub(super) struct FockState<'f, 's> {
    pub(super) fa_bar: PartMut<'f, f64>,
    pub(super) fa_l: PartMut<'f, f64>,
    pub(super) fbar: PartMut<'f, f64>,
    pub(super) z_act: PartMut<'f, f64>,
    pub(super) g: PartMut<'f, f64>,
    pub(super) fock: &'f mut PartMut<'s, f64>,
    pub(super) half: &'f mut PartMut<'s, f64>,
    pub(super) jk_core: &'f PartMut<'s, f64>,
    pub(super) jk_act: &'f PartMut<'s, f64>,
}

/// F^A(γ) = (ppaa − ½ papa) γ into `into`.
fn fock_active(
    gpu: &GpuResources,
    operands: &FockOperands<'_>,
    gamma: &Part<'_, f64>,
    into: &mut PartMut<'_, f64>,
) -> Status {
    let (mm, aa) = (operands.mm, operands.aa);
    let (ppaa, papa) = (&operands.ppaa, &operands.papa);
    gpu.gemm(
        OP_N, OP_N, mm, 1, aa, 1.0, ppaa, mm, gamma, aa, 0.0, into, mm,
    )?;
    gpu.gemm(
        OP_N, OP_N, mm, 1, aa, -0.5, papa, mm, gamma, aa, 1.0, into, mm,
    )
}

/// The generalized Fock but its Γ term into `into`: 2 (ω F^I + F^A) in
/// the core columns, F^I_act γ in the active ones.
fn generalized(
    gpu: &GpuResources,
    x: &Sizes,
    operands: &FockOperands<'_>,
    fa: &PartMut<'_, f64>,
    gamma: &Part<'_, f64>,
    omega: f64,
    into: &mut PartMut<'_, f64>,
) -> Status {
    let Sizes {
        m,
        a,
        nc,
        mi,
        ai,
        ci,
        ..
    } = *x;
    gpu.stream().zero(into)?;
    if nc > 0 {
        let mut core = part_mut(into, 0, m * nc);
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            ci,
            2.0 * omega,
            &operands.fi,
            mi,
            2.0,
            fa,
            mi,
            &mut core,
            mi,
        )?;
    }
    let mut act = part_mut(into, m * nc, m * a);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        ai,
        ai,
        1.0,
        &operands.fi_act,
        mi,
        gamma,
        ai,
        1.0,
        &mut act,
        mi,
    )
}

/// The average's F̄^A and F̄ = F(γ̄, Γ̄; 1), the same for every adjoint at
/// these weights: F̄_pt += Σ_uvw (pu|vw) Γ̄_tuvw, ppaa against E_act Γ̄.
pub(super) fn average_fock(
    gpu: &GpuResources,
    x: &Sizes,
    operands: &FockOperands<'_>,
    state: &mut FockState<'_, '_>,
) -> Status {
    let Sizes {
        m, a, nc, mi, ai, ..
    } = *x;
    let (a3, ma2) = (operands.a3, operands.ma2);
    let FockState {
        fa_bar, fbar, g, ..
    } = state;
    fock_active(gpu, operands, &operands.gamma_bar, fa_bar)?;
    generalized(gpu, x, operands, fa_bar, &operands.gamma_bar, 1.0, fbar)?;
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        a3,
        ai,
        1.0,
        &operands.e_act,
        mi,
        &operands.gamma1,
        as_i32(2 * a)?,
        0.0,
        g,
        mi,
    )?;
    let mut fbar_act = part_mut(fbar, m * nc, m * a);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        ai,
        ma2,
        1.0,
        &operands.ppaa,
        mi,
        &*g,
        ma2,
        1.0,
        &mut fbar_act,
        mi,
    )
}

/// The adjoint's F(γ_L, Γ_L; ω) and F_L's terms over κ. Its Γ terms are
/// two products: ppaa against κ_act Γ̄ + E_act Γ_L, F's and R's first
/// term of Y_puvw, and papa against κ_act (Γ̄_tαyβ + Γ̄_tαβy), R's other
/// two; then F̄ κᵀ, and (F^I + F̄^A) κ_core twice into the core columns,
/// F^I + F̄^A in F^A(γ_L)'s place, which F(γ_L) has read.
pub(super) fn adjoint_fock(
    gpu: &GpuResources,
    x: &Sizes,
    operands: &FockOperands<'_>,
    state: &mut FockState<'_, '_>,
) -> Status {
    let Sizes {
        m,
        a,
        nc,
        omega,
        mi,
        ai,
        ci,
        ..
    } = *x;
    let (a3, ma2) = (operands.a3, operands.ma2);
    let FockState {
        fa_bar,
        fa_l,
        fbar,
        g,
        fock,
        ..
    } = state;
    let fock = &mut **fock;
    fock_active(gpu, operands, &operands.gamma_l, fa_l)?;
    generalized(gpu, x, operands, fa_l, &operands.gamma_l, omega, fock)?;
    for (left, k, right, integrals) in [
        (
            &operands.k_ext,
            as_i32(2 * a)?,
            &operands.gamma1,
            &operands.ppaa,
        ),
        (&operands.kappa_act, ai, &operands.gamma23, &operands.papa),
    ] {
        gpu.gemm(OP_N, OP_N, mi, a3, k, 1.0, left, mi, right, k, 0.0, g, mi)?;
        let mut fock_act = part_mut(fock, m * nc, m * a);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ma2,
            1.0,
            integrals,
            mi,
            &*g,
            ma2,
            1.0,
            &mut fock_act,
            mi,
        )?;
    }
    gpu.gemm(
        OP_N,
        OP_T,
        mi,
        mi,
        mi,
        1.0,
        &*fbar,
        mi,
        &operands.kappa,
        mi,
        1.0,
        fock,
        mi,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        mi,
        mi,
        1.0,
        &operands.fi,
        mi,
        1.0,
        &*fa_bar,
        mi,
        fa_l,
        mi,
    )?;
    if nc > 0 {
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ci,
            mi,
            2.0,
            &*fa_l,
            mi,
            &operands.kappa,
            mi,
            1.0,
            fock,
            mi,
        )?;
    }
    Ok(())
}

/// V_cL and V_aL into the MO basis: 2 (V_cL + V_aL) onto the core
/// columns, and V_cL's active ones into F^I κ_act + V_cL, which then
/// takes γ̄ into the active columns.
pub(super) fn response_potentials(
    gpu: &GpuResources,
    x: &Sizes,
    c: &Part<'_, f64>,
    operands: &FockOperands<'_>,
    state: &mut FockState<'_, '_>,
) -> Status {
    let Sizes {
        n,
        m,
        a,
        nc,
        ni,
        mi,
        ai,
        ci,
        ..
    } = *x;
    let FockState {
        z_act,
        fock,
        half,
        jk_core,
        jk_act,
        ..
    } = state;
    let (fock, half) = (&mut **fock, &mut **half);
    for (from, core) in [(*jk_core, true), (*jk_act, false)] {
        gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, from, ni, c, ni, 0.0, half, ni)?;
        if nc > 0 {
            gpu.gemm(
                OP_T, OP_N, mi, ci, ni, 2.0, c, ni, &*half, ni, 1.0, fock, mi,
            )?;
        }
        if core {
            let half_act = part(&*half, n * nc, n * a);
            gpu.gemm(
                OP_T, OP_N, mi, ai, ni, 1.0, c, ni, &half_act, ni, 0.0, z_act, mi,
            )?;
        }
    }
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        ai,
        mi,
        1.0,
        &operands.fi,
        mi,
        &operands.kappa_act,
        mi,
        1.0,
        z_act,
        mi,
    )?;
    let mut fock_act = part_mut(fock, m * nc, m * a);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        ai,
        ai,
        1.0,
        &*z_act,
        mi,
        &operands.gamma_bar,
        ai,
        1.0,
        &mut fock_act,
        mi,
    )
}
