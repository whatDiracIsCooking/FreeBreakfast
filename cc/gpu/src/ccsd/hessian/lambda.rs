//! Holds the tangents of the Λ residual (`docs/ccsd_hessian.md`, "The
//! first-order quantities").
//!
//! The tangent in its integrals at fixed t and λ is the whole g's: g2's, one
//! GPU's share of every term but the ladder's ([`run_share`]), and g1's, the
//! density phase's Λ1 over the first-order dressed rows beside B̃'s
//! ([`DensityPhase::run_lambda_x_share`], gathered by
//! [`DensityPhase::gather_lambda`] as g1's). And g2's tangent in t2 at fixed
//! integrals and λ ([`run_t2_share`]), the same walk with `t2ˣ` in each t2
//! slot.
//!
//! **ζˣ = L_tt tˣ**, the Λ residual's tangent in t at fixed λ, the
//! quadratic term's vector, is g's tangent along `[t1ˣ, t2ˣ]`
//! summed as g is: g2's rows are [`run_zeta_share`]'s, the tangent in
//! the integrals at the blocks `[B̃, x(t1ˣ)]` and their F̃ˣ plus the
//! tangent in t2; Λ2's ladder holds no t2, so its term is the mixed walk
//! over the exchanged `[B̃, x(t1ˣ)]_vv` and `B̃_vv`; and g1 is
//! [`DensityPhase::run_lambda_t_share`]'s, at the ladder's part
//! ([`DensityPhase::run_ladder_share`]) and its tangent
//! ([`DensityPhase::run_ladder_x_share`] at `[B̃, x(t1ˣ)]_vv` with
//! `(B̃_vv, t2ˣ)`), gathered on the host before it runs.
//!
//! g2's tangent is the Λ phase's rows ([`LambdaPhase`]) at the caller's
//! first-order blocks, so a share is cut, dealt and gathered as the Λ
//! phase's own, by [`LambdaPhase::tangent`]'s phase. The rest of it is
//! the residual's: the ladder's term is the mixed walk over the two
//! exchanged slabs with λ2 in t2's place
//! ([`LadderPhase::run_mixed_share`] over [`LambdaPhase::exchange`]'s
//! copies), and the sum on gpu0 is [`LambdaPhase::gather_rest`] and
//! [`ResidualPhase::sum`]'s, as g's. Written from the safe wrappers alone.
//!
//! [`LadderPhase::run_mixed_share`]: crate::ccsd::ladder::LadderPhase::run_mixed_share
//! [`ResidualPhase::sum`]: crate::ccsd::residual::ResidualPhase::sum
//! [`DensityPhase::run_lambda_x_share`]: crate::ccsd::density::DensityPhase::run_lambda_x_share
//! [`DensityPhase::run_lambda_t_share`]: crate::ccsd::density::DensityPhase::run_lambda_t_share
//! [`DensityPhase::run_ladder_share`]: crate::ccsd::density::DensityPhase::run_ladder_share
//! [`DensityPhase::run_ladder_x_share`]: crate::ccsd::density::DensityPhase::run_ladder_x_share
//! [`DensityPhase::gather_lambda`]: crate::ccsd::density::DensityPhase::gather_lambda

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSlice, Part};
use fb_recipes::einsum::{Block, permute};

use crate::ccsd::lambda::{Along, LambdaPhase, Operands, Partners};
use crate::ccsd::{Share, Vector};

/// The doubles as a phase reads them, on its GPU: the amplitudes' or their
/// first-order pair.
#[derive(Clone, Copy)]
pub struct Doubles<'a> {
    /// `t2`, or `t2ˣ`.
    pub t2: Part<'a, f64>,
    /// `u = 2 t2 − t2ᵀ`, or `uˣ = 2 t2ˣ − t2ˣᵀ`.
    pub u: Part<'a, f64>,
}

/// A store's blocks a tangent reads, on its GPU: the zeroth-order ones at
/// t1, or their first-order partners.
#[derive(Clone, Copy)]
pub struct Blocks<'a> {
    /// `B̃_oo`, or `B̃ˣ_oo`.
    pub oo: Part<'a, f64>,
    /// The undressed `B_ov`, or `Bˣ_ov`.
    pub ov: Part<'a, f64>,
    /// `B̃_vo`, or `B̃ˣ_vo`.
    pub vo: Part<'a, f64>,
}

/// What a share of g2's tangent in the integrals reads, each device operand
/// on the share's GPU in [`LambdaPhase::run_share`]'s layouts.
#[derive(Clone, Copy)]
pub struct AlongIntegrals<'a> {
    /// The host slabs `[B̃_vv, B̃ˣ_vv]` in `B̃_vv`'s layout.
    pub vv: [&'a [f64]; 2],
    /// t2 and u.
    pub t: Doubles<'a>,
    /// λ1 and λ2.
    pub l: Vector<Part<'a, f64>>,
    /// The blocks at t1.
    pub blocks: Blocks<'a>,
    /// `(ia|jb)ˣ = Σ_Q (Bˣ_Q,ia B_Q,jb + B_Q,ia Bˣ_Q,jb)`.
    pub g_x: Part<'a, f64>,
    /// The first-order blocks.
    pub blocks_x: Blocks<'a>,
    /// `F̃ˣ_ov`, F̃ˣ the first-order dressed Fock matrix.
    pub f_ov: Part<'a, f64>,
    /// `F′ˣ_oo = F̃ˣ_oo + Φˣ_oo`, Φˣ Φ's at `(ia|jb)ˣ` and t2.
    pub fp_oo: Part<'a, f64>,
    /// `F′ˣ_vv = F̃ˣ_vv − Φˣ_vv`.
    pub fp_vv: Part<'a, f64>,
}

/// What a share of g2's tangent in t2 reads, each on the share's GPU in
/// [`LambdaPhase::run_share`]'s layouts.
#[derive(Clone, Copy)]
pub struct AlongT2<'a> {
    /// `t2ˣ` and `uˣ`.
    pub t_x: Doubles<'a>,
    /// λ1 and λ2.
    pub l: Vector<Part<'a, f64>>,
    /// The undressed `(ia|jb)`.
    pub g: Part<'a, f64>,
    /// `F′ˣ_oo = Φˣ_oo`, Φ's at `t2ˣ`.
    pub phi_oo: Part<'a, f64>,
    /// `F′ˣ_vv = −Φˣ_vv`.
    pub phi_vv: Part<'a, f64>,
}

/// What a share of ζˣ's g2 rows reads: both tangents' operands, λ once.
#[derive(Clone, Copy)]
pub struct Zeta<'a> {
    /// [`run_share`]'s operands, at the first-order blocks along `t1ˣ`.
    pub integrals: AlongIntegrals<'a>,
    /// `t2ˣ` and `uˣ`, as [`run_t2_share`] takes them.
    pub t_x: Doubles<'a>,
    /// The undressed `(ia|jb)`.
    pub g: Part<'a, f64>,
    /// `F′ˣ_oo = Φˣ_oo`, as [`run_t2_share`] takes it.
    pub phi_oo: Part<'a, f64>,
    /// `F′ˣ_vv = −Φˣ_vv`.
    pub phi_vv: Part<'a, f64>,
}

/// Enqueues one GPU's share of g2's tangent on the share's stream.
///
/// `phase` is dealt as for [`LambdaPhase::run_share`], whose `share`,
/// `staging`, `scratch` and `out` these are: each task writes its rows K of
/// `out`'s `Ŝ^Λˣ`, and the caller downloads and
/// [`gather`](LambdaPhase::gather)s them, or places them on gpu0 by
/// [`gather_rest`](LambdaPhase::gather_rest), as for g.
///
/// Every term is the Λ phase's arithmetic (`docs/ccsd_gradient.md`, "Λ")
/// with one integral first order at a time, at fixed t2, u, λ1 and λ2:
///
/// ```text
/// V̄ˣ_Q,ka = Σ_i B̃ˣ_Q,ki λ_ia             Z̄ˣ_Q,id = Σ_a λ_ia B̃ˣ_Q,ad
/// (ki|ac)ˣ = Σ_Q (B̃ˣ_Q,ki B̃_Q,ac + B̃_Q,ki B̃ˣ_Q,ac)
/// (ai|kc)ˣ = Σ_Q (B̃ˣ_Q,ai B_Q,kc + B̃_Q,ai Bˣ_Q,kc)
/// Wˣ = (ki|lj)ˣ + Σ_cd t_ij^cd (kc|ld)ˣ      Xˣ = (ki|ac)ˣ − ½ Σ_ld t_li^ad (kd|lc)ˣ
/// Yˣ = 2 (ai|kc)ˣ − (ki|ac)ˣ + ½ Σ_ld u_il^ad Lˣ_ldkc
/// ūˣ_kicd ∋ Σ_Q (Bˣ_Q,kc Z̄_Q,id + B_Q,kc Z̄ˣ_Q,id)
/// ūˣ_klac ∋ −Σ_Q (V̄ˣ_Q,ka B_Q,lc + V̄_Q,ka Bˣ_Q,lc)
/// ```
///
/// and each term linear in `(ia|jb)`, F̃_ov or F′ with its first-order
/// partner in its place, E's `(ia|jb)ˣ` off in the
/// [`homogeneous`](LambdaPhase::homogeneous) phase.
///
/// The operands are `from`'s; its slabs `vv` are uploaded through `staging`
/// on the share's ring a slab after the other.
///
/// # Errors
/// [`LambdaPhase::run_share`]'s.
#[debug_requires(phase.takes_tangent(), "the phase is cut for the tangent")]
#[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
#[debug_requires(
    from.vv.iter().all(|s| {
        let dims = phase.dims();
        s.len() == dims.n_vir * dims.n_vir * dims.n_aux
    }),
    "both virtual slabs are n_vir × n_vir × n_aux"
)]
#[debug_requires(
    eq!(from.g_x.len(), phase.out_len() - phase.dims().n_act * phase.dims().n_vir)
        && eq!(from.blocks_x.oo.len(), from.blocks.oo.len())
        && eq!(from.blocks_x.ov.len(), from.blocks.ov.len())
        && eq!(from.blocks_x.vo.len(), from.blocks.vo.len()),
    "(ia|jb)ˣ is n_act² n_vir², each first-order block its block's shape"
)]
#[debug_requires(
    le!(phase.device_len(), scratch.len())
        && le!(phase.staging_len(), HostSlice::len(&staging))
        && le!(phase.out_len(), out.len()),
    "the scratch, the staging and the result hold what the phase declared"
)]
pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
    phase: &LambdaPhase,
    share: Share<'_>,
    staging: H,
    from: &AlongIntegrals<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<H> {
    let partners = Partners {
        oo_x: from.blocks_x.oo,
        ov_x: from.blocks_x.ov,
        vo_x: from.blocks_x.vo,
        vv_x: from.vv[1],
    };
    let operands = Operands {
        t2: from.t.t2,
        u: from.t.u,
        l1: from.l.singles,
        l2: from.l.doubles,
        g: from.g_x,
        oo: from.blocks.oo,
        ov: from.blocks.ov,
        vo: from.blocks.vo,
        f_ov: from.f_ov,
        fp_oo: from.fp_oo,
        fp_vv: from.fp_vv,
        vv: from.vv[0],
    };
    let along = Along::Integrals(partners);
    phase.run(&share, staging, &operands, along, scratch, out)
}

/// Enqueues one GPU's share of g2's tangent in t2 at fixed integrals, t1 and
/// λ on the share's stream.
///
/// `phase` is the plain one dealt as for [`LambdaPhase::run_share`], whose
/// `share`, `staging`, `scratch` and `out` these are: each task
/// writes its rows K of `out`'s `Ŝ^Λˣ`, gathered as g's. The rows are affine
/// in t2, so their tangent is every term holding t2 or u at `t2ˣ` and `uˣ = 2
/// t2ˣ − t2ˣᵀ`, the adjoints F̄, X̄, Ȳ and W̄ among them:
///
/// ```text
/// Xˣ = −½ Σ_ld t^x_li^ad (kd|lc)       Yˣ = ½ Σ_ld u^x_il^ad L_ldkc       Wˣ = Σ_cd t^x_ij^cd (kc|ld)
/// ```
///
/// and F′'s through Φˣ, Φ's at `t2ˣ`. Λ2's ladder holds no t2, so g2's
/// tangent is these rows' sum alone ([`ResidualPhase::sum`] onto zeros in
/// the ladder's place). No slab is read and nothing is uploaded: the staging
/// comes back as it went. The operands are `from`'s.
///
/// # Errors
/// [`LambdaPhase::run_share`]'s.
///
/// [`ResidualPhase::sum`]: crate::ccsd::residual::ResidualPhase::sum
#[debug_requires(!phase.takes_tangent(), "the phase is the plain one")]
#[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
#[debug_requires(
    eq!(from.t_x.t2.len(), from.g.len())
        && eq!(from.t_x.u.len(), from.g.len())
        && eq!(from.l.doubles.len(), from.g.len())
        && eq!(from.g.len(), phase.out_len() - phase.dims().n_act * phase.dims().n_vir),
    "t2ˣ, uˣ, λ2 and (ia|jb) are n_act² n_vir²"
)]
#[debug_requires(
    le!(phase.device_len(), scratch.len())
        && le!(phase.staging_len(), HostSlice::len(&staging))
        && le!(phase.out_len(), out.len()),
    "the scratch, the staging and the result hold what the phase declared"
)]
pub fn run_t2_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
    phase: &LambdaPhase,
    share: Share<'_>,
    staging: H,
    from: &AlongT2<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<H> {
    // Along t2 neither the blocks, F̃_ov nor the slab is read.
    let whole = from.g;
    let operands = Operands {
        t2: from.t_x.t2,
        u: from.t_x.u,
        l1: from.l.singles,
        l2: from.l.doubles,
        g: whole,
        oo: whole,
        ov: whole,
        vo: whole,
        f_ov: whole,
        fp_oo: from.phi_oo,
        fp_vv: from.phi_vv,
        vv: &[],
    };
    phase.run(&share, staging, &operands, Along::Amplitudes, scratch, out)
}

/// Enqueues one GPU's share of ζˣ's g2 rows on the share's stream, g2's tangent
/// along `[t1ˣ, t2ˣ]` at fixed λ.
///
/// `phase` is the [`tangent`](LambdaPhase::tangent)'s dealt as for
/// [`LambdaPhase::run_share`]: [`run_share`]'s rows at the first-order blocks
/// into `out`, [`run_t2_share`]'s on the same phase and scratch into `rows`,
/// then each task's rows K of `rows` added into `out`'s. Every row of `out`'s
/// `Ŝ^Λˣ` this share writes is the sum's, gathered as g's; nothing else of
/// `out` is written.
///
/// Along t1ˣ the first-order blocks are `[B̃, x(t1ˣ)]` on `B̃_oo`, `B̃_vo`
/// and `B̃_vv` with `F̃ˣ` the commutator's, and the undressed `(ia|jb)ˣ`
/// and `Bˣ_ov` zero, as [`FirstOrderDress`] leaves them along `t1ˣ`
/// alone; `from.integrals` is then [`run_share`]'s, and `from`'s `t_x`, `g`,
/// `phi_oo` and `phi_vv` [`run_t2_share`]'s, at `from.integrals`' λ.
///
/// [`FirstOrderDress`]: crate::ccsd::hessian::dress::FirstOrderDress
///
/// # Errors
/// [`LambdaPhase::run_share`]'s.
#[debug_requires(phase.takes_tangent(), "the phase is cut for the tangent")]
#[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
#[debug_requires(
    from.integrals.vv.iter().all(|s| {
        let dims = phase.dims();
        s.len() == dims.n_vir * dims.n_vir * dims.n_aux
    }),
    "both virtual slabs are n_vir × n_vir × n_aux"
)]
#[debug_requires(
    eq!(from.integrals.g_x.len(), from.g.len())
        && eq!(from.integrals.blocks_x.oo.len(), from.integrals.blocks.oo.len())
        && eq!(from.integrals.blocks_x.ov.len(), from.integrals.blocks.ov.len())
        && eq!(from.integrals.blocks_x.vo.len(), from.integrals.blocks.vo.len())
        && eq!(from.g.len(), phase.out_len() - phase.dims().n_act * phase.dims().n_vir),
    "(ia|jb) and (ia|jb)ˣ are n_act² n_vir², each first-order block its block's shape"
)]
#[debug_requires(
    eq!(from.t_x.t2.len(), from.g.len()) && eq!(from.t_x.u.len(), from.g.len()),
    "t2ˣ and uˣ are n_act² n_vir²"
)]
#[debug_requires(
    le!(phase.device_len(), scratch.len())
        && le!(phase.staging_len(), HostSlice::len(&staging))
        && le!(phase.out_len(), rows.len())
        && le!(phase.out_len(), out.len()),
    "the scratch, the staging and both results hold what the phase declared"
)]
pub fn run_zeta_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
    phase: &LambdaPhase,
    share: Share<'_>,
    staging: H,
    from: &Zeta<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
    rows: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<H> {
    let staging = run_share(phase, share, staging, &from.integrals, scratch, out)?;
    // The tangent phase's scratch holds the plain walk's parts, so the
    // t2 half runs on it, reading neither the blocks, F̃_ov nor a slab.
    let whole = from.g;
    let operands = Operands {
        t2: from.t_x.t2,
        u: from.t_x.u,
        l1: from.integrals.l.singles,
        l2: from.integrals.l.doubles,
        g: whole,
        oo: whole,
        ov: whole,
        vo: whole,
        f_ov: whole,
        fp_oo: from.phi_oo,
        fp_vv: from.phi_vv,
        vv: &[],
    };
    let staging = phase.run(&share, staging, &operands, Along::Amplitudes, scratch, rows)?;
    let (o, v) = (phase.dims().n_act, phase.dims().n_vir);
    let (k, n) = (share.k, share.n_gpus);
    let t4 = [o, o, v, v];
    let mine = (0..o).step_by(phase.width()).enumerate();
    for (_, k0) in mine.filter(|&(p, _)| p % n == k) {
        let block = Block::of(&t4, &[k0, 0, 0, 0], &[phase.width().min(o - k0), o, v, v]);
        permute(share.gpu, 1.0, (&*rows, &block), 1.0, (&mut *out, &block))?;
    }
    Ok(staging)
}
