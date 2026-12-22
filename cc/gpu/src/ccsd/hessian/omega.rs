//! ξ, the amplitudes' residual Ω's tangent in its integrals at fixed t
//! (`docs/ccsd_hessian.md`, "The first-order quantities"): the right-hand
//! side of the first-order amplitudes' equation `A t^x = −ξ^x`, one GPU's
//! share of every term but the ladder's ([`run_share`]).
//!
//! ξ is the right sigma's R1 family (`docs/eom_ccsd.md`, "The right
//! sigma") at the caller's first-order blocks, R2 absent, with the
//! undressed ov block first order too, so a share is
//! [`RightPhase`]'s, cut, dealt and gathered as its own. The rest of ξ
//! is the right sigma's: the ladder's term is the mixed walk with t2
//! ([`LadderPhase::run_mixed_share`]), Φˣ `Σ u (ia|jb)ˣ` is
//! [`RightPhase::phi`] at `(ia|jb)ˣ` and t2, and the sum on gpu0 is
//! [`RightPhase::gather_rest`] and [`RightPhase::sum`], ξ2 exactly
//! symmetric. Written from the safe wrappers alone.
//!
//! [`LadderPhase::run_mixed_share`]: crate::ccsd::ladder::LadderPhase::run_mixed_share

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, part};

use crate::ccsd::Vv;
use crate::eom::right::{Along, RightPhase};

/// Enqueue one GPU's share of ξ on `gpu`'s stream, `phase` cut and dealt
/// as for [`RightPhase::run_share`], whose `share`, `ring`, `staging`,
/// `scratch` and `out` these are: each task writes its rows I of `out`,
/// `Ŝˣ`'s then ξ1's, and the caller downloads, [`RightPhase::gather`]s or
/// places them on gpu0 by [`RightPhase::gather_rest`], as for σ.
///
/// Every term is the right sigma's arithmetic with one integral first
/// order at a time:
///
/// ```text
/// ξ_i^a    = A1ˣ + B1ˣ + C1ˣ + D1ˣ            Zˣ_Q,id = Σ_kc u_ki^cd Bˣ_Q,kc
/// (ki|lc)ˣ = Σ_Q (B̃ˣ_Q,ki B_Q,lc + B̃_Q,ki Bˣ_Q,lc)
/// (ai|kc)ˣ = Σ_Q (B̃ˣ_Q,ai B_Q,kc + B̃_Q,ai Bˣ_Q,kc)
/// Wˣ = (ki|lj)ˣ + Σ_cd t_ij^cd (kc|ld)ˣ      Xˣ = (ki|ac)ˣ − ½ Σ_ld t_li^ad (kd|lc)ˣ
/// Yˣ = 2 (ai|kc)ˣ − (ki|ac)ˣ + ½ Σ_ld u_il^ad Lˣ_ldkc
/// Ŝˣ = ½ ((ai|bj)ˣ + B2ˣ) + C2ˣ + D2ˣ + E2ˣ, each term's t2 or u at t
/// ```
///
/// The operands, each on this GPU, in [`RightPhase::run_share`]'s
/// layouts:
///
/// - `amplitudes`: t2 and `u = 2 t2 − t2ᵀ`.
/// - `integrals`: the undressed `(ia|jb)`, then `B̃_oo`, `B_ov` and `B̃_vo`
///   at t1.
/// - `first_order`: `(ia|jb)ˣ = Σ_Q (Bˣ_Q,ia B_Q,jb + B_Q,ia Bˣ_Q,jb)`,
///   then the first-order blocks `B̃ˣ_oo`, `Bˣ_ov` and `B̃ˣ_vo`.
/// - `fock_x`: `F̃ˣ_ov`, `F̃ˣ_vo`, `F′ˣ_oo = F̃ˣ_oo + Φˣ_oo` and
///   `F′ˣ_vv = F̃ˣ_vv − Φˣ_vv`, F̃ˣ the first-order dressed Fock matrix
///   and Φˣ [`RightPhase::phi`]'s at `(ia|jb)ˣ` and t2.
///
/// `vv` is `[B̃_vv, B̃ˣ_vv]`, as [`RightPhase::run_share`] takes it.
///
/// # Errors
/// [`RightPhase::run_share`]'s.
#[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
#[debug_requires(
    vv.iter().all(|s| {
        let (q, _, v) = phase.dims();
        s.len() == v * v * q && s.on_device() == (phase.vir_width() == 0)
    }),
    "both virtual slabs are n_vir × n_vir × n_aux, on the device for a phase cut in place"
)]
#[debug_requires(
    eq!(first_order.0.len(), phase.out_len() - phase.dims().1 * phase.dims().2)
        && eq!(first_order.2.len(), phase.dims().0 * phase.dims().1 * phase.dims().2),
    "(ia|jb)ˣ is n_act² n_vir², Bˣ_ov n_aux n_act n_vir"
)]
#[debug_requires(
    le!(phase.device_len(), scratch.len())
        && le!(phase.staging_len(), HostSlice::len(&staging))
        && le!(phase.out_len(), out.len()),
    "the scratch, the staging and the result hold what the phase declared"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the phase's operands and buffers"
)]
#[allow(
    clippy::type_complexity,
    reason = "the operands grouped as the page groups them"
)]
pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
    phase: &RightPhase,
    share: (usize, usize),
    gpu: &GpuResources,
    ring: &ForkStream,
    staging: H,
    vv: [Vv<'_>; 2],
    amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    integrals: (
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
    ),
    first_order: (
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
    ),
    fock_x: (
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
    ),
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<H> {
    let (g_x, oo_x, ov_x, vo_x) = first_order;
    let along = Along::Ov {
        ov_x: part(ov_x, 0, ov_x.len()),
        g_x: part(g_x, 0, g_x.len()),
    };
    phase.run(
        (share, gpu, ring),
        staging,
        vv,
        amplitudes,
        integrals,
        (oo_x, vo_x),
        along,
        fock_x,
        scratch,
        out,
    )
}
