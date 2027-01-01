//! Rotates the kept span: the bar Y on S where the cut drops a mode.
//!
//! **The kept span's rotation** (the C++'s `pc_span_bar`; its gradient
//! README's "The kept span's rotation"), Y, where the cut drops a
//! mode. U lies in S's kept span, which moves with S: `S = V σ Vᵀ`, V's
//! first `n_d` columns `V_n` dropped and the rest `V_k` kept, moves `V_k`
//! by `V_n Θ`, `Θ_nl = (V_nᵀ dS V_k)_nl / (σ_l − σ_n)`, and so U by
//! `V_n Θ V_kᵀ U`. With `Ū = ∂E/∂U` at fixed S, K and S₁,
//!
//! ```text
//! Ū = S T̄ + S₁ t̄1 + K U (M + Mᵀ)        Y = V_n [(V_nᵀ Ū Uᵀ V_k) ⊘ (σ_l − σ_n)] V_kᵀ
//! ```
//!
//! (`S U (M_Δ + M_Δᵀ)` has no dropped part.) A null mode, which K
//! annihilates and which no row reaches, gives Y at round-off; a real mode
//! a raised conditioning floor drops gives a Y of the order of the energy's
//! own derivative, since K's part along it is of order √σ_n. The division
//! is on the host; a pair within σ's round-off of each other, `ε √d` of
//! S's largest, is undetermined and rotates nothing. S, K and S₁ are built
//! again and S diagonalized again after the walk: the walk has spent the
//! solve's scratch, and the same matrices give the same eigenbasis.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, OP_T, Part, part, part_mut, split_at_mut,
};

use super::held::{Held, HeldField};
use super::matrices::{Rebuilt, rebuilt};
use crate::class::{Class, n1, sizes};
use crate::class_solve::{Walk, dispatch};
use crate::integrals::Counts;
use crate::intermediates::Intermediate;

/// What [`span_at`] reads of a fixed walk.
///
/// The class and its intermediates `get`, [`span_bar`]'s `U` of `m` kept
/// modes, `T̄`, `t̄1`, M and the bras' share `extra`, and the held set
/// with the held S, K and S₁ `mats`, when given.
pub(super) struct HeldSpan<'a, B, G> {
    pub(super) class: Class,
    pub(super) get: &'a G,
    pub(super) u: Part<'a, f64>,
    pub(super) m: usize,
    pub(super) t_bar: Part<'a, f64>,
    pub(super) t1_bar: Part<'a, f64>,
    pub(super) mgg: Part<'a, f64>,
    pub(super) extra: Option<Part<'a, f64>>,
    pub(super) held: &'a Held<B>,
    pub(super) mats: Option<&'a Part<'a, f64>>,
}

/// The fixed walk's span bar Y (the module's "The fixed walk"): the kept
/// span's rotation at the held V and σ, `span_bar`'s with no eigensolve,
/// over `of`'s held S, K and S₁ or the class's own, into `y` (`d²`),
/// `z` and `kb` two `d²` temporaries, `region` the rest.
#[track_caller]
pub(super) fn span_at<'m, B, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: HeldSpan<'_, B, impl Fn(Intermediate) -> Part<'m, f64>>,
    y: &mut impl DeviceSliceMut<f64>,
    z: &mut impl DeviceSliceMut<f64>,
    kb: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let HeldSpan {
        class,
        get,
        u,
        m,
        t_bar,
        t1_bar,
        mgg,
        extra,
        held: h,
        mats,
    } = of;
    let gpu = walk.gpu;
    let n1 = n1(class, walk.counts.act);
    let d = sizes(class, walk.counts).0;
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let d2 = d * d;
    let (mut s_own, mut rest) = split_at_mut(region, d2);
    let (mut k_own, mut rest) = split_at_mut(&mut rest, d2);
    let (mut s1_own, mut rest) = split_at_mut(&mut rest, d * n1);
    let (mut v, mut work) = split_at_mut(&mut rest, d2);
    let (s, k, s1) = if let Some(x) = mats {
        (part(x, 0, d2), part(x, d2, d2), part(x, 2 * d2, d * n1))
    } else {
        let into = Rebuilt {
            s: &mut s_own,
            k: &mut k_own,
            s1: &mut s1_own,
        };
        rebuilt(walk, class, get, into, &mut *z, &mut *kb, &mut work)?;
        (
            part(&s_own, 0, d2),
            part(&k_own, 0, d2),
            part(&s1_own, 0, d * n1),
        )
    };
    h.v.onto(gpu, walk.host, &mut v)?;
    let v_n = part(&v, 0, d * nd);
    let v_k = part(&v, d * nd, d * m);

    // Ū = S T̄ + S₁ t̄1 + K U (M + Mᵀ) and the bras' share, d × m, into
    // z; K U into kb.
    let beta = match extra {
        Some(x) => {
            let mut to = part_mut(z, 0, d * m);
            gpu.stream().copy_device(&mut to, &x)?;
            1.0
        }
        None => 0.0,
    };
    gpu.gemm(OP_N, OP_T, di, mi, di, 1.0, &s, di, &t_bar, mi, beta, z, di)?;
    if n1 > 0 {
        let n1i = dispatch(class, n1)?;
        gpu.gemm(
            OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, z, di,
        )?;
    }
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &k, di, &u, di, 0.0, kb, di)?;
    gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &*kb, di, &mgg, mi, 1.0, z, di)?;
    gpu.gemm(OP_N, OP_T, di, mi, mi, 1.0, &*kb, di, &mgg, mi, 1.0, z, di)?;
    // G = (V_nᵀ Ū) (Uᵀ V_k), n_d × m: V_nᵀ Ū into y, Uᵀ V_k into kb, G
    // into z.
    gpu.gemm(OP_T, OP_N, ndi, mi, di, 1.0, &v_n, di, &*z, di, 0.0, y, ndi)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, kb, mi)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, 1.0, &*y, ndi, &*kb, mi, 0.0, z, ndi,
    )?;
    // Ψ = G ⊘ (σ_l − σ_n), a pair within σ's round-off zero.
    let sigma = &h.sigma;
    let floor = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
    let mut psi = part_mut(z, 0, nd * m);
    let divided = walk.read(&psi, |g| {
        let mut out = g.to_vec();
        for l in 0..m {
            for k in 0..nd {
                let gap = sigma[nd + l] - sigma[k];
                let e = &mut out[k + nd * l];
                *e = if gap > floor { *e / gap } else { 0.0 };
            }
        }
        out
    })?;
    walk.put(&mut psi, divided.into_iter())?;
    // Y = V_n Ψ V_kᵀ: V_n Ψ into kb.
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &psi, ndi, 0.0, kb, di,
    )?;
    gpu.gemm(OP_N, OP_T, di, di, mi, 1.0, &*kb, di, &v_k, di, 0.0, y, di)
}

/// The doubles of the kept span's basis [`span_basis`] holds for `class`:
/// S, K and V, `d²` each, and S₁, `d n1`.
pub(super) fn span_len(class: Class, counts: &Counts) -> usize {
    let d = sizes(class, counts).0;
    3 * d * d + d * n1(class, counts.act)
}

/// The kept span's basis (the module's "The kept span's rotation"), once
/// for every seed: S, K and S₁ built again as the solve built them, S and
/// K symmetrized, and S = V diag(σ) Vᵀ, σ ascending, into `basis`
/// ([`span_len`] doubles: S, K, V, then S₁), `region` the regrouping's
/// and the eigensolve's scratch. It returns σ.
///
/// # Errors
/// The regrouping's, the eigensolve's (`Numerical` for a failed one), a
/// geam's or a copy's failure.
#[track_caller]
pub(super) fn span_basis<'m, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    basis: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let d = sizes(class, walk.counts).0;
    // A d past i32 refused as a value, before symmetrize's contract.
    dispatch(class, d)?;
    let d2 = d * d;
    let (mut s, mut rest) = split_at_mut(basis, d2);
    let (mut k, mut rest) = split_at_mut(&mut rest, d2);
    let (mut v, mut s1) = split_at_mut(&mut rest, d2);
    let (mut raw_s, mut rest) = split_at_mut(region, d2);
    let (mut raw_k, mut rest) = split_at_mut(&mut rest, d2);
    let (mut sigma, mut work) = split_at_mut(&mut rest, d);
    walk.regroup(
        class,
        get,
        true,
        (&mut raw_s, &mut raw_k, &mut s1),
        &mut v,
        &mut work,
    )?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &raw_s, &mut s)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &raw_k, &mut k)?;
    gpu.stream().copy_device(&mut v, &s)?;
    walk.eigensolve(class, d, &mut v, &mut sigma, &mut work, info)?;
    walk.eigen(class, "metric", &sigma, info)
}

/// What [`span_bar`] reads of a walk.
///
/// The `basis` and σ [`span_basis`] gave, the class's `U` (`d × m`
/// column-major, `m` kept), `T̄` (row-major `d × m`), `t̄1` (row-major
/// `n1 × m`) and M (`m × m`), and `extra`, the bras' share of Ū (`d × m`
/// column-major, the module's "PC-QD"), when given.
#[derive(Clone, Copy)]
pub(super) struct BasisSpan<'a> {
    pub(super) u: Part<'a, f64>,
    pub(super) m: usize,
    pub(super) t_bar: Part<'a, f64>,
    pub(super) t1_bar: Part<'a, f64>,
    pub(super) mgg: Part<'a, f64>,
    pub(super) extra: Option<Part<'a, f64>>,
    pub(super) basis: Part<'a, f64>,
    pub(super) sigma: &'a [f64],
}

/// The kept span's rotation (the module's "The kept span's rotation"): Y
/// of `class`'s span `of`, added onto `s_bar`, the bar on the symmetrized
/// S, column-major `d × d`; `region` holds three `d²`. It reads the
/// coefficients back and puts Ψ up.
///
/// # Errors
/// A gemm's or a copy's failure.
#[track_caller]
pub(super) fn span_bar<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    of: BasisSpan<'_>,
    s_bar: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let BasisSpan {
        u,
        m,
        t_bar,
        t1_bar,
        mgg,
        extra,
        basis,
        sigma,
    } = of;
    let gpu = walk.gpu;
    let n1 = n1(class, walk.counts.act);
    let d = sizes(class, walk.counts).0;
    let (di, mi) = (dispatch(class, d)?, dispatch(class, m)?);
    let d2 = d * d;
    let (s, k, v, s1) = (
        part(&basis, 0, d2),
        part(&basis, d2, d2),
        part(&basis, 2 * d2, d2),
        part(&basis, 3 * d2, d * n1),
    );
    let (mut a, mut rest) = split_at_mut(region, d2);
    let (mut b, mut rest) = split_at_mut(&mut rest, d2);
    let mut c = part_mut(&mut rest, 0, d2);

    // Ū = S T̄ + S₁ t̄1 + K U (M + Mᵀ) and the bras' share, d × m, into
    // b; K U into c.
    let beta = match extra {
        Some(x) => {
            let mut to = part_mut(&mut b, 0, d * m);
            gpu.stream().copy_device(&mut to, &x)?;
            1.0
        }
        None => 0.0,
    };
    gpu.gemm(
        OP_N, OP_T, di, mi, di, 1.0, &s, di, &t_bar, mi, beta, &mut b, di,
    )?;
    if n1 > 0 {
        let n1i = dispatch(class, n1)?;
        gpu.gemm(
            OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, &mut b, di,
        )?;
    }
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &k, di, &u, di, 0.0, &mut c, di)?;
    let of = Rotation { u, mgg, v, sigma };
    span_rotation(walk, class, of, &mut a, &mut b, &mut c, s_bar)
}

/// The basis [`span_rotation`] rotates.
///
/// `S = V diag(σ) Vᵀ` (`v` `d × d` column-major, σ ascending), its `U`
/// (`d × m` column-major) and M (`m × m`).
#[derive(Clone, Copy)]
pub(super) struct Rotation<'a> {
    pub(super) u: Part<'a, f64>,
    pub(super) mgg: Part<'a, f64>,
    pub(super) v: Part<'a, f64>,
    pub(super) sigma: &'a [f64],
}

/// The kept span's rotation (the module's "The kept span's rotation") of
/// the basis `of`, `d = σ.len()`: `b`
/// holds Ū's part at fixed M (`d × m`) and `c` K U (`d × m`) on entry,
/// and Ū's `K U (M + Mᵀ)` joins them; Y is added onto `s_bar`
/// (column-major `d × d`). `a`, `b` and `c` hold `d²` each and are spent.
/// It reads the coefficients back and puts Ψ up.
///
/// # Errors
/// A gemm's or a copy's failure.
#[track_caller]
pub(super) fn span_rotation<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    of: Rotation<'_>,
    a: &mut impl DeviceSliceMut<f64>,
    b: &mut impl DeviceSliceMut<f64>,
    c: &mut impl DeviceSliceMut<f64>,
    s_bar: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Rotation { u, mgg, v, sigma } = of;
    let gpu = walk.gpu;
    let d = sigma.len();
    let m = mgg.len().isqrt();
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let v_n = part(&v, 0, d * nd);
    let v_k = part(&v, d * nd, d * m);
    gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &*c, di, &mgg, mi, 1.0, b, di)?;
    gpu.gemm(OP_N, OP_T, di, mi, mi, 1.0, &*c, di, &mgg, mi, 1.0, b, di)?;
    // G = (V_nᵀ Ū) (Uᵀ V_k), n_d × m: V_nᵀ Ū into a, Uᵀ V_k into c.
    gpu.gemm(OP_T, OP_N, ndi, mi, di, 1.0, &v_n, di, &*b, di, 0.0, a, ndi)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, c, mi)?;
    gpu.gemm(OP_N, OP_N, ndi, mi, mi, 1.0, &*a, ndi, &*c, mi, 0.0, b, ndi)?;
    // Ψ = G ⊘ (σ_l − σ_n), a pair within σ's round-off zero.
    let floor = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
    let mut psi = part_mut(b, 0, nd * m);
    let divided = walk.read(&psi, |g| {
        let mut out = g.to_vec();
        for l in 0..m {
            for k in 0..nd {
                let gap = sigma[nd + l] - sigma[k];
                let e = &mut out[k + nd * l];
                *e = if gap > floor { *e / gap } else { 0.0 };
            }
        }
        out
    })?;
    walk.put(&mut psi, divided.into_iter())?;
    // Y = V_n Ψ V_kᵀ onto S's bar.
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &psi, ndi, 0.0, a, di,
    )?;
    gpu.gemm(
        OP_N, OP_T, di, di, mi, 1.0, &*a, di, &v_k, di, 1.0, s_bar, di,
    )
}
