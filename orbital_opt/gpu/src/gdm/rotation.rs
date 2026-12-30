//! The rotation `C = C_ref exp(K)` and what moves with it: the
//! pseudo-canonical frame, the history's transport into it, and the
//! preconditioner of its orbital energies.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, blas_extent, part, part_mut};

use super::ORDER;
use crate::{DENOMINATOR_FLOOR, LEFT, OP_N, OP_T, RIGHT};

/// GDM's constants on the host: `n` ones, the series' broadcast and the
/// preconditioner's rank-one terms, then the rotation's series, `(ORDER + 1) × 3` column-major: `cos √λ`'s
/// `(−1)^k / (2k)!`, `sin √λ / √λ`'s `(−1)^k / (2k + 1)!` and
/// `(cos √λ − 1) / λ`'s `(−1)^(k+1) / (2k + 2)!`.
pub(super) fn constants(n: usize, into: &mut [f64]) {
    let (ones, series) = into.split_at_mut(n);
    ones.fill(1.0);
    // 1/m! for m = 0..=2·ORDER + 2.
    let mut inverse = [0.0; 2 * ORDER + 3];
    inverse[0] = 1.0;
    for m in 1..inverse.len() {
        inverse[m] = inverse[m - 1] / m as f64;
    }
    for k in 0..=ORDER {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        series[k] = sign * inverse[2 * k];
        series[ORDER + 1 + k] = sign * inverse[2 * k + 1];
        series[2 * (ORDER + 1) + k] = -sign * inverse[2 * k + 2];
    }
}

/// The rotation's scratch: κᵀκ and then its eigenvectors V (`n_occ²`),
/// its eigenvalues λ, the constants ([`constants`]), the series' two
/// `n_occ × 3` turns, the three `n_occ²` matrix functions and one
/// `n_occ²` product, κ times the sine's (`n_vir × n_occ`), two `n × n_occ`
/// products, syevd's work buffer and flag.
pub(crate) struct Rotation<'a, B, I> {
    pub(crate) gram: &'a mut B,
    pub(crate) lambda: &'a mut B,
    pub(crate) constants: &'a B,
    pub(crate) values: [&'a mut B; 2],
    pub(crate) functions: [&'a mut B; 3],
    pub(crate) scaled: &'a mut B,
    pub(crate) kb: &'a mut B,
    pub(crate) w: [&'a mut B; 2],
    pub(crate) work: &'a mut B,
    pub(crate) info: &'a mut I,
}

/// `C = C_ref exp(K)`, `K = [[0, −κᵀ], [κ, 0]]`, `c_ref` and `c` `n × n`
/// column-major, their first `o` columns occupied, κ `(n − o) × o`, on
/// the GPU's stream. With `κᵀκ = V Λ Vᵀ` (one `o` syevd) and the three
/// matrix functions `cos √(κᵀκ)`, `sin √(κᵀκ) / √(κᵀκ)` and
/// `(cos √(κᵀκ) − 1) / κᵀκ`, each `V f(Λ) Vᵀ` by [`ORDER`]'s series in λ
/// (entire, so Σ → 0 needs no case):
/// `C_o = C_ref,o cos + C_ref,v κ sinc` and
/// `C_v = C_ref,v + (C_ref,v κ (cos − 1)/κᵀκ − C_ref,o sinc) κᵀ`.
pub(crate) fn rotate<B, I>(
    gpu: &GpuResources,
    n: usize,
    o: usize,
    c_ref: &impl DeviceSlice<f64>,
    kappa: &impl DeviceSlice<f64>,
    r: Rotation<'_, B, I>,
    c: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    B: DeviceSliceMut<f64>,
    I: DeviceSliceMut<i32>,
{
    let v = n - o;
    // In range: the layout refused an n² past i32.
    let (_, oi, vi) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );
    let Rotation {
        gram,
        lambda,
        constants,
        values,
        mut functions,
        scaled,
        kb,
        w: [w1, w2],
        work,
        info,
    } = r;
    gpu.gemm(
        OP_T, OP_N, oi, oi, vi, 1.0, kappa, vi, kappa, vi, 0.0, gram, oi,
    )?;
    gpu.syevd(o, gram, lambda, work, info)?;
    let f = series(gpu, n, o, constants, &*lambda, values)?;
    // Each function V f(Λ) Vᵀ.
    for (j, into) in functions.iter_mut().enumerate() {
        gpu.dgmm(RIGHT, oi, oi, &*gram, oi, &part(&*f, j * o, o), scaled, oi)?;
        gpu.gemm(
            OP_N, OP_T, oi, oi, oi, 1.0, &*scaled, oi, &*gram, oi, 0.0, *into, oi,
        )?;
    }
    let [cos, sinc, rest] = functions;
    let mut products = Products {
        cos: &*cos,
        sinc: &*sinc,
        rest: &*rest,
        kb,
        w1,
        w2,
    };
    occupied_columns(gpu, n, o, c_ref, kappa, &mut products, c)?;
    virtual_columns(gpu, n, o, c_ref, kappa, &mut products, c)
}

/// The three series of κᵀκ's eigenvalues `lambda` at once by Horner, over
/// the `o × 3` turns `values`: `f ← diag(λ) f + 1 c_kᵀ`, from `c_ORDER`
/// down; the turn that holds the sums.
fn series<'v, B: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n: usize,
    o: usize,
    constants: &B,
    lambda: &B,
    values: [&'v mut B; 2],
) -> Result<&'v mut B> {
    let oi = blas_extent("o", o)?;
    let terms = blas_extent("ORDER + 1", ORDER + 1)?;
    let ones = part(constants, 0, o);
    let row = |k: usize| part(constants, n + k, 2 * (ORDER + 1) + 1);
    let [mut f, mut next] = values;
    gpu.gemm(
        OP_N,
        OP_N,
        oi,
        3,
        1,
        1.0,
        &ones,
        oi,
        &row(ORDER),
        terms,
        0.0,
        f,
        oi,
    )?;
    for k in (0..ORDER).rev() {
        gpu.dgmm(LEFT, oi, 3, &*f, oi, lambda, next, oi)?;
        gpu.gemm(
            OP_N,
            OP_N,
            oi,
            3,
            1,
            1.0,
            &ones,
            oi,
            &row(k),
            terms,
            1.0,
            next,
            oi,
        )?;
        std::mem::swap(&mut f, &mut next);
    }
    Ok(f)
}

/// The rotated columns' operands: the three matrix functions of κᵀκ, κ
/// times the sine's (`n_vir × n_occ`) and the two `n × n_occ` products.
struct Products<'a, B> {
    cos: &'a B,
    sinc: &'a B,
    rest: &'a B,
    kb: &'a mut B,
    w1: &'a mut B,
    w2: &'a mut B,
}

/// `C_o = C_ref,o cos + C_ref,v (κ sinc)` into `c`'s first `o` columns.
fn occupied_columns<B: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n: usize,
    o: usize,
    c_ref: &impl DeviceSlice<f64>,
    kappa: &impl DeviceSlice<f64>,
    p: &mut Products<'_, B>,
    c: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let v = n - o;
    let (ni, oi, vi) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );
    let (no, nv) = (n * o, n * v);
    let (c_o, c_v) = (part(c_ref, 0, no), part(c_ref, no, nv));
    gpu.gemm(
        OP_N, OP_N, vi, oi, oi, 1.0, kappa, vi, p.sinc, oi, 0.0, p.kb, vi,
    )?;
    let mut occupied = part_mut(c, 0, no);
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        oi,
        oi,
        1.0,
        &c_o,
        ni,
        p.cos,
        oi,
        0.0,
        &mut occupied,
        ni,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        oi,
        vi,
        1.0,
        &c_v,
        ni,
        &*p.kb,
        vi,
        1.0,
        &mut occupied,
        ni,
    )
}

/// `C_v = C_ref,v + ((C_ref,v κ) rest − C_ref,o sinc) κᵀ` into `c`'s last
/// `n − o` columns.
fn virtual_columns<B: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n: usize,
    o: usize,
    c_ref: &impl DeviceSlice<f64>,
    kappa: &impl DeviceSlice<f64>,
    p: &mut Products<'_, B>,
    c: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let v = n - o;
    let (ni, oi, vi) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );
    let (no, nv) = (n * o, n * v);
    let (c_o, c_v) = (part(c_ref, 0, no), part(c_ref, no, nv));
    gpu.gemm(
        OP_N, OP_N, ni, oi, vi, 1.0, &c_v, ni, kappa, vi, 0.0, p.w1, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, 1.0, &*p.w1, ni, p.rest, oi, 0.0, p.w2, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, -1.0, &c_o, ni, p.sinc, oi, 1.0, p.w2, ni,
    )?;
    let mut virtual_ = part_mut(c, no, nv);
    gpu.stream().copy_device(&mut virtual_, &c_v)?;
    gpu.gemm(
        OP_N,
        OP_T,
        ni,
        vi,
        oi,
        1.0,
        &*p.w2,
        ni,
        kappa,
        vi,
        1.0,
        &mut virtual_,
        ni,
    )
}

/// The pseudo-canonical scratch: `F C` (`n²`), `U_o` (`n_occ²`), `U_v`
/// (`n_vir²`), the orbital energies (`n`, occupied then virtual), the
/// gradient's `F_ai` (`n_vir × n_occ`) and one product of its shape, the
/// rotated orbitals (`n²`), syevd's work buffer and its two flags, `o`'s
/// and `v`'s.
pub(crate) struct Canonical<'a, B, I> {
    pub(crate) fc: &'a mut B,
    pub(crate) u_o: &'a mut B,
    pub(crate) u_v: &'a mut B,
    pub(crate) epsilon: &'a mut B,
    pub(crate) gradient: &'a mut B,
    pub(crate) product: &'a mut B,
    pub(crate) c_pc: &'a mut B,
    pub(crate) work: &'a mut B,
    pub(crate) info: &'a mut I,
}

/// The orbitals `c` (`n × n`, `o` occupied) at the Fock matrix `f`, made
/// pseudo-canonical on the GPU's stream: `F_oo = C_oᵀ F C_o = U_o ε_o
/// U_oᵀ` and `F_vv` likewise, the orbitals `[C_o U_o, C_v U_v]` into
/// `c_pc` and the gradient's `U_vᵀ (C_vᵀ F C_o) U_o` into `gradient`, the
/// energy's derivative in κ at κ = 0 over 4.
pub(crate) fn pseudo_canonical<B, I>(
    gpu: &GpuResources,
    n: usize,
    o: usize,
    f: &impl DeviceSlice<f64>,
    c: &impl DeviceSlice<f64>,
    p: Canonical<'_, B, I>,
) -> Status
where
    B: DeviceSliceMut<f64>,
    I: DeviceSliceMut<i32>,
{
    let v = n - o;
    // In range: the layout refused an n² past i32.
    let (ni, oi, vi) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );
    let (no, nv) = (n * o, n * v);
    let Canonical {
        fc,
        u_o,
        u_v,
        epsilon,
        gradient,
        product,
        c_pc,
        work,
        info,
    } = p;
    let (c_o, c_v) = (part(c, 0, no), part(c, no, nv));
    gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, f, ni, c, ni, 0.0, fc, ni)?;
    let (fc_o, fc_v) = (part(&*fc, 0, no), part(&*fc, no, nv));
    gpu.gemm(
        OP_T, OP_N, oi, oi, ni, 1.0, &c_o, ni, &fc_o, ni, 0.0, u_o, oi,
    )?;
    gpu.gemm(
        OP_T, OP_N, vi, vi, ni, 1.0, &c_v, ni, &fc_v, ni, 0.0, u_v, vi,
    )?;
    gpu.gemm(
        OP_T, OP_N, vi, oi, ni, 1.0, &c_v, ni, &fc_o, ni, 0.0, product, vi,
    )?;
    gpu.syevd(
        o,
        u_o,
        &mut part_mut(epsilon, 0, o),
        work,
        &mut part_mut(info, 0, 1),
    )?;
    gpu.syevd(
        v,
        u_v,
        &mut part_mut(epsilon, o, v),
        work,
        &mut part_mut(info, 1, 1),
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        oi,
        oi,
        1.0,
        &c_o,
        ni,
        &*u_o,
        oi,
        0.0,
        &mut part_mut(c_pc, 0, no),
        ni,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        vi,
        vi,
        1.0,
        &c_v,
        ni,
        &*u_v,
        vi,
        0.0,
        &mut part_mut(c_pc, no, nv),
        ni,
    )?;
    // U_vᵀ F_ai U_o, through F C's head.
    let mut half = part_mut(fc, 0, v * o);
    gpu.gemm(
        OP_T, OP_N, vi, oi, vi, 1.0, &*u_v, vi, &*product, vi, 0.0, &mut half, vi,
    )?;
    gpu.gemm(
        OP_N, OP_N, vi, oi, oi, 1.0, &half, vi, &*u_o, oi, 0.0, gradient, vi,
    )
}

/// [`transport`]'s operands: the pseudo-canonical rotations, the matrices
/// carried and where they land, and a product as long.
pub(crate) struct Transported<'a, UV, UO, F, I, P> {
    pub(crate) u_v: &'a UV,
    pub(crate) u_o: &'a UO,
    pub(crate) from: &'a F,
    pub(crate) into: &'a mut I,
    pub(crate) product: &'a mut P,
}

/// Each of the `b` `v × o` matrices `X_j` of `from`, side by side, to
/// `U_vᵀ X_j U_o` into `into`, through `product`, as long, on the GPU's
/// stream: the history carried into the pseudo-canonical frame (the
/// module doc's "The history is moved with the frame").
pub(crate) fn transport(
    gpu: &GpuResources,
    v: usize,
    o: usize,
    b: usize,
    moved: Transported<
        '_,
        impl DeviceSlice<f64>,
        impl DeviceSlice<f64>,
        impl DeviceSlice<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
    >,
) -> Status {
    let Transported {
        u_v,
        u_o,
        from,
        into,
        product,
    } = moved;
    let (vi, oi, bi) = (
        blas_extent("v", v)?,
        blas_extent("o", o)?,
        blas_extent("b", b)?,
    );
    let columns = blas_extent("o * b", o * b)?;
    let vo = i64::try_from(v * o)
        .map_err(|_| Error::unsupported(format!("{v} × {o} rotations are past an i64")))?;
    // Not `fb_recipes::congruence_strided`, which takes `X_j U_o` first.
    gpu.gemm(
        OP_T, OP_N, vi, columns, vi, 1.0, u_v, vi, from, vi, 0.0, product, vi,
    )?;
    gpu.gemm_strided_batched(
        OP_N, OP_N, vi, oi, oi, 1.0, &*product, vi, vo, u_o, oi, 0, 0.0, into, vi, vo, bi,
    )
}

/// The L-BFGS initial inverse Hessian's diagonal into `into`, `v × o`, from
/// the orbital energies `epsilon` (occupied, then virtual) on the GPU's stream.
///
/// `ε_a − ε_i` by two rank-one gemms against the ones of `constants`' head, then `1 / 4(ε_a − ε_i)`
/// as the square of the recipes' inverse square root, 0 at a pair at or under
/// [`DENOMINATOR_FLOOR`], through `product`, as long.
///
/// # Errors
/// `Unsupported` for `v × o` past the BLAS's i32, and an enqueue's failure.
pub fn preconditioner(
    gpu: &GpuResources,
    (v, o): (usize, usize),
    (epsilon, constants): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    into: &mut impl DeviceSliceMut<f64>,
    product: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: the layout refused a ring past i32.
    let (vi, oi, voi) = (
        blas_extent("v", v)?,
        blas_extent("o", o)?,
        blas_extent("v * o", v * o)?,
    );
    let (e_o, e_v) = (part(epsilon, 0, o), part(epsilon, o, v));
    let (ones_o, ones_v) = (part(constants, 0, o), part(constants, 0, v));
    gpu.gemm(
        OP_N, OP_T, vi, oi, 1, 1.0, &e_v, vi, &ones_o, oi, 0.0, into, vi,
    )?;
    gpu.gemm(
        OP_N, OP_T, vi, oi, 1, -1.0, &ones_v, vi, &e_o, oi, 1.0, into, vi,
    )?;
    fb_recipes::inverse_sqrt(gpu, into, DENOMINATOR_FLOOR)?;
    gpu.dgmm(LEFT, voi, 1, &*into, voi, &*into, product, voi)?;
    gpu.geam(
        OP_N, OP_N, voi, 1, 0.25, &*product, voi, 0.0, &*product, voi, into, voi,
    )
}
