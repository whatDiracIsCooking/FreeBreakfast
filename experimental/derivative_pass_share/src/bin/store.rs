//! The derivative pass's widened Γ store assembled on the device (#5746,
//! milestone 100), beside today's host assembly, in one process on GPU 0.
//!
//! The store is one adjoint's `n_aux × n_mo × n_mo` at `(Q, x, p)` `Q +
//! n_aux (x + n_mo p)`, the Lagrangian's unfitted store with the extra
//! adjoint's −½Λ (`docs/casscf_gradient.md`, "The state-averaged
//! Lagrangian"), from its partner T^w in the same layout. Three adjoints
//! (two states' gradients at ω = 1 and their coupling at ω = 0) share T^w
//! and the average's γ̄ and Γ̄; each has its own κ, γ_L, Γ_L and Λ. Every
//! input is seeded uniform in [-1, 1), at L-RSB's dimensions by default
//! (`n_aux` 2578, `n_core` 87, `n_act` 12, `n_mo` 530), or at the four
//! given as arguments.
//!
//! - **Before**: [`host`], a verbatim copy of the `store assembly` scope of
//!   `fb-mcscf`'s `Tenants::lagrangian` at adfed1fba
//!   (`mcscf/gpu/src/gradient.rs`): the store zeroed, κ's occupied columns
//!   up, `widened_on_device` (its `add_store`, `symmetrized`, `down` and
//!   `up` beside it, verbatim) and the −½Λ loop, all on the host but for
//!   U's and V's batched gemms.
//! - **After**: [`device`], every term on the device from T^w and Λ there,
//!   by gemm and geam, writing the store in place.
//!
//! Each adjoint's device store is held to the end, all three at once, as
//! the sizing in the README says they fit; each is downloaded and compared
//! with the host's, element by element, to 1e-12 of the largest.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/derivative_pass_share/target/release/store [n_aux n_core n_act n_mo]'
//! ```
//!
//! `store product <GB>` is instead the fit's product cut along k against
//! the one gemm, in that much device memory (`fb_derivative_pass_share::product`,
//! `product_cut.md`).

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its buffers on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, HeapBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part, part_mut, wwr_blas_operation,
};
use fb_core_gpu::turn_read;
use std::time::Instant;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The issue's bar: the longest sum is `n_mo` terms (U's), 530 · 1.1e-16
/// ≈ 6e-14 of the largest element, with more than 10× margin for the
/// reordered sums.
const BAR: f64 = 1e-12;
/// The adjoints, and their ω: two states' gradients, then their coupling.
const OMEGA: [f64; 3] = [1.0, 1.0, 0.0];
/// `fb-mcscf`'s `CHUNK_BYTES`, for [`chunk_len`].
const CHUNK_BYTES: usize = 1 << 26;

/// Uniform in [-1, 1): splitmix64.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `to` filled uniform in [-1, 1) from `seed`.
fn seeded(to: &mut [f64], seed: u64) {
    let mut state = seed;
    for v in to {
        *v = uniform(&mut state);
    }
}

/// A device buffer of `len`, refused when the ledger handed out less.
fn device_buf<T: Plain>(b: &Budget<'_>, len: usize) -> Result<DeviceBuf<T>> {
    let buf = b.device::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!(
            "no room for {len} elements on GPU 0"
        )));
    }
    Ok(buf)
}

/// A pinned buffer of `len`, refused likewise.
fn pinned_buf<T: Plain>(b: &Budget<'_>, len: usize) -> Result<PinnedBuf<T>> {
    let buf = b.pinned::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!("no room for {len} pinned elements")));
    }
    Ok(buf)
}

/// `fb-mcscf`'s `chunk_len`, verbatim: the doubles of one chunk of the
/// widened store's rows at `(n_mo, n_aux, n_occ)`.
fn chunk_len((m, q, o): (usize, usize, usize)) -> usize {
    let row = q * o;
    row * (CHUNK_BYTES / (row * size_of::<f64>()).max(1)).clamp(1, m.max(1))
}

// ---------------------------------------------------------------------------
// Before: verbatim from mcscf/gpu/src/gradient.rs at adfed1fba, but for
// `PinnedScratch<'e, f64>` read as the harness's `PinnedBuf<f64>`.
// ---------------------------------------------------------------------------

/// The `store assembly` scope of `Tenants::lagrangian` (gradient.rs, lines
/// 2468 to 2494 at adfed1fba) with the extra adjoint: `rows` is `n_mo`.
#[allow(
    clippy::type_complexity,
    clippy::too_many_arguments,
    reason = "the scope's own"
)]
fn host(
    gpu: &GpuResources,
    (partner, store, rows): (&[f64], &mut [f64], usize),
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa: &[f64],
    rdms: ((&[f64], &[f64], f64), (&[f64], &[f64])),
    lambda: &[f64],
    (l_core, wide, chunk): (
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
    ),
    (mut io, ends): (PinnedBuf<f64>, PinnedBuf<f64>),
) -> Result<(PinnedBuf<f64>, PinnedBuf<f64>)> {
    let o = nc + a;
    store.fill(0.0);
    // κ's occupied columns, n_mo × n_occ, in l_core, which the
    // densities above were the last to read.
    io[..m * o].copy_from_slice(&kappa[..m * o]);
    let mut kappa_occ = part_mut(l_core, 0, m * o);
    io = turn_read!(gpu.stream().upload(&mut kappa_occ, io)?)?;
    let square = q * o * o;
    let ends = widened_on_device(
        gpu,
        (partner, store, rows),
        tmp,
        (q, nc, a, m),
        &kappa_occ,
        rdms,
        (
            &mut part_mut(wide, 0, square),
            &mut part_mut(chunk, 0, chunk_len((m, q, o))),
            ends,
        ),
    )?;
    for (s, l) in store.iter_mut().zip(lambda) {
        *s -= 0.5 * l;
    }
    Ok((io, ends))
}

/// `widened_on_device`, verbatim.
#[allow(
    clippy::type_complexity,
    reason = "the functional's RDMs and ω, and the average's"
)]
#[allow(clippy::too_many_arguments, reason = "widened_rows' and the tenants")]
fn widened_on_device(
    gpu: &GpuResources,
    (t, store, rows): (&[f64], &mut [f64], usize),
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa_occ: &PartMut<'_, f64>,
    (functional, (gamma, gamma2)): ((&[f64], &[f64], f64), (&[f64], &[f64])),
    (wide, chunk, mut end): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, PinnedBuf<f64>),
) -> Result<PinnedBuf<f64>> {
    let o = nc + a;
    let (row, square) = (q * o, q * o * o);
    let cols = (chunk.len() / row.max(1)).clamp(1, m.max(1));
    let (qi, oi, mi) = (q as i32, o as i32, m as i32);
    let (row_i, row_l) = (row as i32, row as i64);
    let stream = gpu.stream();
    add_store((t, rows), (store, rows), (q, nc, a), functional);
    // U_y over every orbital, a chunk at a time, into `wide` laid (Q, x, y).
    stream.zero(&mut part_mut(wide, 0, square))?;
    for p0 in (0..m).step_by(cols) {
        let np = cols.min(m - p0);
        for p in 0..np {
            let from = q * rows * (p0 + p);
            end[p * row..(p + 1) * row].copy_from_slice(&t[from..from + row]);
        }
        let mut up = part_mut(chunk, 0, np * row);
        end = turn_read!(stream.upload(&mut up, end)?)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            np as i32,
            1.0,
            &up,
            row_i,
            q as i64,
            &part(kappa_occ, p0, kappa_occ.len() - p0),
            mi,
            0,
            1.0,
            &mut part_mut(wide, 0, square),
            qi,
            row_l,
            oi,
        )?;
    }
    end = down(gpu, &part(wide, 0, square), &mut tmp[..square], end)?;
    symmetrized(&mut tmp[..square], q, o);
    add_store((tmp, o), (store, rows), (q, nc, a), (gamma, gamma2, 1.0));
    // S̄ = S̄⁰ + S̄⁰ᵀ up, then each chunk's V_x down onto the store's rows.
    tmp[..square].fill(0.0);
    add_store((t, rows), (tmp, o), (q, nc, a), (gamma, gamma2, 1.0));
    symmetrized(&mut tmp[..square], q, o);
    end = up(gpu, &tmp[..square], &mut part_mut(wide, 0, square), end)?;
    for p0 in (0..m).step_by(cols) {
        let np = cols.min(m - p0);
        // V laid (Q, p, x): each x's q × np apart from the next.
        let mut v = part_mut(chunk, 0, np * row);
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            np as i32,
            oi,
            1.0,
            &part(wide, 0, square),
            row_i,
            q as i64,
            &part(kappa_occ, p0, kappa_occ.len() - p0),
            mi,
            0,
            0.0,
            &mut v,
            qi,
            (q * np) as i64,
            oi,
        )?;
        end = turn_read!(stream.download(end, &v)?)?;
        for x in 0..o {
            for p in 0..np {
                let (into, from) = (q * (x + rows * (p0 + p)), q * (p + np * x));
                for (s, v) in store[into..into + q].iter_mut().zip(&end[from..from + q]) {
                    *s += v;
                }
            }
        }
    }
    Ok(end)
}

/// `symmetrized`, verbatim.
fn symmetrized(of: &mut [f64], q: usize, n: usize) {
    for y in 0..n {
        for x in 0..=y {
            let (xy, yx) = (q * (x + n * y), q * (y + n * x));
            for k in 0..q {
                let sum = of[xy + k] + of[yx + k];
                of[xy + k] = sum;
                of[yx + k] = sum;
            }
        }
    }
}

/// `down`, verbatim.
fn down(
    gpu: &GpuResources,
    from: &Part<'_, f64>,
    to: &mut [f64],
    mut end: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    for at in (0..to.len()).step_by(end.len().max(1)) {
        let len = end.len().min(to.len() - at);
        end = turn_read!(gpu.stream().download(end, &part(from, at, len))?)?;
        to[at..at + len].copy_from_slice(&end[..len]);
    }
    Ok(end)
}

/// `up`, verbatim.
fn up(
    gpu: &GpuResources,
    from: &[f64],
    to: &mut PartMut<'_, f64>,
    mut end: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    for at in (0..from.len()).step_by(end.len().max(1)) {
        let len = end.len().min(from.len() - at);
        end[..len].copy_from_slice(&from[at..at + len]);
        end = turn_read!(gpu.stream().upload(&mut part_mut(to, at, len), end)?)?;
    }
    Ok(end)
}

/// `add_store`, verbatim.
fn add_store(
    (t, t_rows): (&[f64], usize),
    (store, rows): (&mut [f64], usize),
    (q, n_core, a): (usize, usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
) {
    let mut axpy = |(x, y): (usize, usize), scale: f64, (from_x, from_y): (usize, usize)| {
        if scale != 0.0 {
            let (into, from) = (q * (x + rows * y), q * (from_x + t_rows * from_y));
            for k in 0..q {
                store[into + k] += scale * t[from + k];
            }
        }
    };
    for x in 0..n_core {
        // Core row i: ω T_Q,ij against core j, Σ_u T_Q,iu γ_ut against
        // active t.
        for y in 0..n_core {
            axpy((x, y), omega, (x, y));
        }
        for t_ in 0..a {
            for u in 0..a {
                axpy((x, n_core + t_), gamma[u + a * t_], (x, n_core + u));
            }
        }
    }
    // Active row t against active u: −½ Σ_vw Γ_tuvw T_Q,vw.
    for u in 0..a {
        for t_ in 0..a {
            for w in 0..a {
                for v in 0..a {
                    let g = gamma2[t_ + a * (u + a * (v + a * w))];
                    axpy(
                        (n_core + t_, n_core + u),
                        -0.5 * g,
                        (n_core + v, n_core + w),
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// After: the store on the device.
// ---------------------------------------------------------------------------

/// One adjoint's inputs on the device: κ's occupied columns (`n_mo ×
/// n_occ`), γ_L and Γ_L, and the average's γ̄ and Γ̄.
struct Inputs {
    kappa_occ: DeviceBuf<f64>,
    gamma_l: DeviceBuf<f64>,
    gamma2_l: DeviceBuf<f64>,
    gamma_bar: DeviceBuf<f64>,
    gamma2_bar: DeviceBuf<f64>,
}

/// The device assembly's scratch: three `n_aux × n_occ²` (U then S̄, T_L,
/// the occupied block) and S̄⁰ in a fourth, and three `n_aux × n_act²`
/// (T's and T_L's active–active blocks, copied, and a product).
struct Work {
    wide: DeviceBuf<f64>,
    t_l: DeviceBuf<f64>,
    occ: DeviceBuf<f64>,
    s_bar: DeviceBuf<f64>,
    x_t: DeviceBuf<f64>,
    x_l: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
}

/// All of `s`.
fn whole(s: &DeviceBuf<f64>) -> Part<'_, f64> {
    part(s, 0, s.len())
}

/// `C = alpha A + beta B`, both plain, out of place, C a fresh slice of
/// its own.
#[allow(clippy::too_many_arguments, reason = "geam's")]
fn geam(
    gpu: &GpuResources,
    (m, n): (usize, usize),
    (alpha, a, lda): (f64, &impl DeviceSlice<f64>, usize),
    (beta, b, ldb): (f64, &impl DeviceSlice<f64>, usize),
    (c, ldc): (&mut PartMut<'_, f64>, usize),
) -> Status {
    gpu.geam(
        OP_N, OP_N, m as i32, n as i32, alpha, a, lda as i32, beta, b, ldb as i32, c, ldc as i32,
    )
}

/// `S⁰(X; ω, γ, Γ)`'s core–core, core–active and active–active blocks of
/// a source whose T term is `t` (rows `n_mo`) and, if any, whose second
/// is `t_l` (rows `n_occ`), into the zeroed `into` (rows `n_occ`): the
/// core–core block one geam, ω T + T_L (or T alone); the core–active one
/// gemm a source, `(q n_core × a) · γ`; the active–active one `a² × a²`
/// gemm a source over its copied `q × a²` block into `r`, then one geam
/// into place. The active–core block is the zero it was.
#[allow(clippy::type_complexity, reason = "the two sources and their RDMs")]
fn s0(
    gpu: &GpuResources,
    (q, nc, a, m): (usize, usize, usize, usize),
    (t, x_t, (omega, gamma, gamma2)): (
        &DeviceBuf<f64>,
        &DeviceBuf<f64>,
        (f64, &DeviceBuf<f64>, &DeviceBuf<f64>),
    ),
    t_l: Option<(
        &DeviceBuf<f64>,
        &DeviceBuf<f64>,
        (&DeviceBuf<f64>, &DeviceBuf<f64>),
    )>,
    r: &mut DeviceBuf<f64>,
    into: &mut DeviceBuf<f64>,
) -> Status {
    let o = nc + a;
    let (qm, qo, a2) = (q * m, q * o, a * a);
    let (ni, ai, a2i, qi) = ((q * nc) as i32, a as i32, a2 as i32, q as i32);
    // Core–core.
    let mut c = part_mut(into, 0, into.len());
    match t_l {
        Some((tl, _, _)) => geam(
            gpu,
            (q * nc, nc),
            (omega, &whole(t), qm),
            (1.0, &whole(tl), qo),
            (&mut c, qo),
        )?,
        None => geam(
            gpu,
            (q * nc, nc),
            (omega, &whole(t), qm),
            (0.0, &whole(t), qm),
            (&mut c, qo),
        )?,
    }
    // Core–active, a gemm a source.
    let ca = q * o * nc;
    let mut c = part_mut(into, ca, into.len() - ca);
    let t_ca = part(t, q * m * nc, t.len() - q * m * nc);
    gpu.gemm(
        OP_N, OP_N, ni, ai, ai, 1.0, &t_ca, qm as i32, gamma, ai, 0.0, &mut c, qo as i32,
    )?;
    if let Some((tl, _, (gamma_b, _))) = t_l {
        let tl_ca = part(tl, ca, tl.len() - ca);
        gpu.gemm(
            OP_N, OP_N, ni, ai, ai, 1.0, &tl_ca, qo as i32, gamma_b, ai, 1.0, &mut c, qo as i32,
        )?;
    }
    // Active–active: −½ X Γᵀ over each copied block, Γ an a² × a² matrix
    // at `(tu, vw)`.
    gpu.gemm(
        OP_N, OP_T, qi, a2i, a2i, -0.5, x_t, qi, gamma2, a2i, 0.0, r, qi,
    )?;
    if let Some((_, x_l, (_, gamma2_b))) = t_l {
        gpu.gemm(
            OP_N, OP_T, qi, a2i, a2i, -0.5, x_l, qi, gamma2_b, a2i, 1.0, r, qi,
        )?;
    }
    let aa = q * (nc + o * nc);
    let rr = part(r, 0, r.len());
    geam(
        gpu,
        (q * a, a),
        (1.0, &rr, q * a),
        (0.0, &rr, q * a),
        (&mut part_mut(into, aa, into.len() - aa), qo),
    )
}

/// `of + ofᵀ` over `(Q, x, y)`, `n_aux × n × n`, into `into`: one geam a
/// column y, `into[:, :, y] = of[:, :, y] + of[:, y, :]`.
fn symmetrized_device(
    gpu: &GpuResources,
    (q, n): (usize, usize),
    of: &DeviceBuf<f64>,
    into: &mut DeviceBuf<f64>,
) -> Status {
    for y in 0..n {
        let (col, row) = (q * n * y, q * y);
        geam(
            gpu,
            (q, n),
            (1.0, &part(of, col, of.len() - col), q),
            (1.0, &part(of, row, of.len() - row), q * n),
            (&mut part_mut(into, col, into.len() - col), q),
        )?;
    }
    Ok(())
}

/// One adjoint's store, `n_aux × n_mo × n_mo`, written whole on the
/// device from T^w (`t`) and Λ there:
///
/// ```text
/// U       = T[:, :occ, :] κ_occ                  one gemm, (q o × m) · (m × o)
/// T_L     = U + Uᵀ                               o geams
/// occ     = S⁰(T; ω, γ_L, Γ_L) + S⁰(T_L; 1, γ̄, Γ̄)
/// S̄       = S̄⁰ + S̄⁰ᵀ,  S̄⁰ = S⁰(T; 1, γ̄, Γ̄)        o geams
/// store   = occ − ½Λ in the occupied block, −½Λ elsewhere   three geams
/// store[:, :occ, :] += S̄ κ_occᵀ                  one gemm, (q o × o) · (o × m)
/// ```
#[allow(clippy::too_many_arguments, reason = "the store's inputs")]
fn device(
    gpu: &GpuResources,
    (q, nc, a, m): (usize, usize, usize, usize),
    t: &DeviceBuf<f64>,
    lambda: &DeviceBuf<f64>,
    omega: f64,
    inputs: &Inputs,
    w: &mut Work,
    store: &mut DeviceBuf<f64>,
) -> Status {
    let o = nc + a;
    let (qm, qo) = (q * m, q * o);
    // U, laid (Q, x, y), x occupied: T's occupied rows are one q o × m
    // matrix at q m.
    gpu.gemm(
        OP_N,
        OP_N,
        qo as i32,
        o as i32,
        m as i32,
        1.0,
        t,
        qm as i32,
        &inputs.kappa_occ,
        m as i32,
        0.0,
        &mut w.wide,
        qo as i32,
    )?;
    symmetrized_device(gpu, (q, o), &w.wide, &mut w.t_l)?;
    // The two active–active blocks copied, q a × a each.
    let aa_t = q * (nc + m * nc);
    let aa_l = q * (nc + o * nc);
    let src = part(t, aa_t, t.len() - aa_t);
    geam(
        gpu,
        (q * a, a),
        (1.0, &src, qm),
        (0.0, &src, qm),
        (&mut part_mut(&mut w.x_t, 0, q * a * a), q * a),
    )?;
    let src = part(&w.t_l, aa_l, w.t_l.len() - aa_l);
    geam(
        gpu,
        (q * a, a),
        (1.0, &src, qo),
        (0.0, &src, qo),
        (&mut part_mut(&mut w.x_l, 0, q * a * a), q * a),
    )?;
    // The occupied block, and S̄⁰.
    gpu.stream().zero(&mut w.occ)?;
    s0(
        gpu,
        (q, nc, a, m),
        (t, &w.x_t, (omega, &inputs.gamma_l, &inputs.gamma2_l)),
        Some((&w.t_l, &w.x_l, (&inputs.gamma_bar, &inputs.gamma2_bar))),
        &mut w.r,
        &mut w.occ,
    )?;
    gpu.stream().zero(&mut w.s_bar)?;
    s0(
        gpu,
        (q, nc, a, m),
        (t, &w.x_t, (1.0, &inputs.gamma_bar, &inputs.gamma2_bar)),
        None,
        &mut w.r,
        &mut w.s_bar,
    )?;
    // S̄ into `wide`, U's no longer read.
    symmetrized_device(gpu, (q, o), &w.s_bar, &mut w.wide)?;
    // The store written whole: the occupied block, the rows past it in the
    // occupied columns, and the columns past them.
    let lam = whole(lambda);
    geam(
        gpu,
        (qo, o),
        (1.0, &whole(&w.occ), qo),
        (-0.5, &lam, qm),
        (&mut part_mut(store, 0, store.len()), qm),
    )?;
    let below = part(lambda, qo, lambda.len() - qo);
    geam(
        gpu,
        (q * (m - o), o),
        (-0.5, &below, qm),
        (0.0, &below, qm),
        (&mut part_mut(store, qo, store.len() - qo), qm),
    )?;
    let right = part(lambda, qm * o, lambda.len() - qm * o);
    geam(
        gpu,
        (qm, m - o),
        (-0.5, &right, qm),
        (0.0, &right, qm),
        (&mut part_mut(store, qm * o, store.len() - qm * o), qm),
    )?;
    // V into the store's occupied rows of every column.
    gpu.gemm(
        OP_N,
        OP_T,
        qo as i32,
        m as i32,
        o as i32,
        1.0,
        &w.wide,
        qo as i32,
        &inputs.kappa_occ,
        m as i32,
        1.0,
        store,
        qm as i32,
    )
}

/// `max |got − want| / max |want|`, printed with its bar; true within it.
fn compare(name: &str, got: &[f64], want: &[f64]) -> bool {
    let top = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let off = (got.iter().zip(want)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let err = off / top.max(f64::MIN_POSITIVE);
    let ok = err <= BAR && got.len() == want.len();
    println!(
        "compare {name}: max |Δ| {off:.3e}, {err:.3e} of max |store| {top:.3e} (bar {BAR:.0e}) {}",
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

/// A device buffer of `from`'s length, uploaded from it, the seconds the
/// upload took; `from` handed back.
fn uploaded(
    gpu: &GpuResources,
    b: &Budget<'_>,
    from: HeapBuf<f64>,
) -> Result<(DeviceBuf<f64>, HeapBuf<f64>, f64)> {
    let mut dev = device_buf::<f64>(b, from.len())?;
    let start = Instant::now();
    let from = gpu.stream().upload(&mut dev, from)?.sync()?;
    Ok((dev, from, start.elapsed().as_secs_f64()))
}

fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let words: Vec<String> = std::env::args().skip(1).collect();
    if let [mode, gb] = &words[..]
        && mode == "product"
    {
        let gb = (gb.parse()).map_err(|_| Error::config(format!("{gb}: not a size in GB")))?;
        return fb_derivative_pass_share::product::run(gb);
    }
    let args: Vec<usize> = (words.iter())
        .map(|s| {
            s.parse()
                .map_err(|_| Error::config(format!("{s}: not a dimension")))
        })
        .collect::<Result<_>>()?;
    let (q, nc, a, m) = match args[..] {
        [] => (2578, 87, 12, 530),
        [q, nc, a, m] => (q, nc, a, m),
        _ => return Err(Error::config("give n_aux n_core n_act n_mo, or nothing")),
    };
    let o = nc + a;
    if m <= o || a == 0 || nc == 0 {
        return Err(Error::config(
            "n_mo must pass n_occ, and both spaces be filled",
        ));
    }
    let len = q * m * m;
    println!(
        "n_aux {q}, n_core {nc}, n_act {a}, n_occ {o}, n_mo {m}: a store {len} doubles, {:.2} GB",
        (len * 8) as f64 / 1e9
    );

    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let b = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let s = gpu.stream();

    // T^w, the average's RDMs, and each adjoint's own, seeded.
    let mut t_host = b.heap::<f64>(len);
    seeded(&mut t_host, 0x5746_0001);
    let mut gamma_bar = vec![0.0; a * a];
    let mut gamma2_bar = vec![0.0; a.pow(4)];
    seeded(&mut gamma_bar, 0x5746_0002);
    seeded(&mut gamma2_bar, 0x5746_0003);
    let (t, t_host, t_up) = uploaded(&gpu, &b, t_host)?;
    println!("T^w up (pageable, one copy, not the assembly's): {t_up:.3} s");

    let small = |v: &[f64]| -> Result<DeviceBuf<f64>> {
        let mut h = pinned_buf::<f64>(&b, v.len())?;
        h.copy_from_slice(v);
        let mut d = device_buf::<f64>(&b, v.len())?;
        drop(s.upload(&mut d, h)?.sync()?);
        Ok(d)
    };
    let square = q * o * o;
    let mut w = Work {
        wide: device_buf(&b, square)?,
        t_l: device_buf(&b, square)?,
        occ: device_buf(&b, square)?,
        s_bar: device_buf(&b, square)?,
        x_t: device_buf(&b, q * a * a)?,
        x_l: device_buf(&b, q * a * a)?,
        r: device_buf(&b, q * a * a)?,
    };
    // The host path's own: κ's device home, `wide` and the chunk on the
    // device, the pinned io and end, and the host's store and scratch.
    let mut l_core = device_buf::<f64>(&b, m * o)?;
    let mut h_wide = device_buf::<f64>(&b, square)?;
    let chunk = chunk_len((m, q, o));
    let mut h_chunk = device_buf::<f64>(&b, chunk)?;
    let mut io = pinned_buf::<f64>(&b, m * o)?;
    let mut ends = pinned_buf::<f64>(&b, chunk)?;
    let mut host_store = b.heap::<f64>(len);
    let mut tmp = vec![0.0; square];
    let mut got = b.heap::<f64>(len);
    let mut lambda_host = b.heap::<f64>(len);
    let mut lambda = device_buf::<f64>(&b, len)?;

    let mut stores = Vec::new();
    let (mut before, mut after, mut lam_up) = (0.0, 0.0, 0.0);
    let mut ok = true;
    for (j, &omega) in OMEGA.iter().enumerate() {
        let seed = 0x5746_1000 + 16 * j as u64;
        let mut kappa = vec![0.0; m * o];
        let mut gamma_l = vec![0.0; a * a];
        let mut gamma2_l = vec![0.0; a.pow(4)];
        seeded(&mut kappa, seed);
        seeded(&mut gamma_l, seed + 1);
        seeded(&mut gamma2_l, seed + 2);
        seeded(&mut lambda_host, seed + 3);
        let inputs = Inputs {
            kappa_occ: small(&kappa)?,
            gamma_l: small(&gamma_l)?,
            gamma2_l: small(&gamma2_l)?,
            gamma_bar: small(&gamma_bar)?,
            gamma2_bar: small(&gamma2_bar)?,
        };
        let mut store = device_buf::<f64>(&b, len)?;
        s.sync()?;

        // After: Λ up, its own row, then the store on the device.
        let start = Instant::now();
        lambda_host = s.upload(&mut lambda, lambda_host)?.sync()?;
        let up_s = start.elapsed().as_secs_f64();
        if j == 0 {
            // One untimed call first, so the BLAS library's first loads of
            // its gemm and geam kernels, which a step pays long before its
            // pass, are not the assembly's. It rewrites the store whole.
            device(
                &gpu,
                (q, nc, a, m),
                &t,
                &lambda,
                omega,
                &inputs,
                &mut w,
                &mut store,
            )?;
            s.sync()?;
        }
        let start = Instant::now();
        device(
            &gpu,
            (q, nc, a, m),
            &t,
            &lambda,
            omega,
            &inputs,
            &mut w,
            &mut store,
        )?;
        s.sync()?;
        let after_s = start.elapsed().as_secs_f64();

        // Before: today's host assembly.
        s.sync()?;
        let start = Instant::now();
        (io, ends) = host(
            &gpu,
            (&t_host, &mut host_store, m),
            &mut tmp,
            (q, nc, a, m),
            &kappa,
            ((&gamma_l, &gamma2_l, omega), (&gamma_bar, &gamma2_bar)),
            &lambda_host,
            (&mut l_core, &mut h_wide, &mut h_chunk),
            (io, ends),
        )?;
        s.sync()?;
        let before_s = start.elapsed().as_secs_f64();
        println!(
            "adjoint {j} (ω {omega}): store's assembly before {before_s:.3} s, after {after_s:.3} s; Λ up {up_s:.3} s"
        );
        (before, after, lam_up) = (before + before_s, after + after_s, lam_up + up_s);

        got = s.download(got, &store)?.sync()?;
        ok &= compare(&format!("adjoint {j}"), &got, &host_store);
        stores.push(store);
    }
    println!(
        "the store's assembly, 3 calls: before {before:.3} s, after {after:.3} s; Λ's upload, 3 calls: {lam_up:.3} s"
    );
    println!(
        "the device held {} stores at once beside T^w and Λ: {:.2} GB of them",
        stores.len(),
        ((stores.len() + 2) * len * 8) as f64 / 1e9
    );
    if !ok {
        return Err(Error::config(
            "a store differs from the host's past the bar",
        ));
    }
    Ok(())
}
