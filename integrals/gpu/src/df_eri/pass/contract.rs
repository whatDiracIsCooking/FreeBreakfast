//! Contracts one aux batch's squares with each density into the sums.
//!
//! The fp64 contraction, [`contract`], and the fp32 one, [`contract32`],
//! which folds each batch's J and K into the fp64 sums; both on the GPU's
//! stream, a density at a time.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::DeviceTenant;
use fb_core_gpu::device::{DeviceSlice, GpuResources, LOWER, OP_N, OP_T, Part, blas_extent, part};
use fb_core_gpu::scope;

use super::{Batch, Cast32, Scratch, folds, symmetric};
use crate::df_eri::Density;

/// One aux batch's contraction, on the GPU's stream: its `rows` squares
/// `sq`, each `n × n`, with each density of `dms` into each sum of `sums`
/// that weighs its J or K, at the weights `(j, k)` of `weights`; `bd`, `x`
/// and `gamma` its scratch, the batch's `B_Q D` (or `B_Q C`, or `B_Q L`)
/// blocks, its `B_Q R` blocks and its `γ_Q`.
pub(super) fn contract(
    gpu: &GpuResources,
    batch: &Batch<'_, f64>,
    sums: &mut [DeviceTenant<f64>],
    scratch: &mut Scratch<f64>,
) -> Status {
    let &Batch {
        n,
        sq,
        rows,
        dms,
        weights,
    } = batch;
    let e = Extents {
        ni: blas_extent("n", n)?,
        n2i: blas_extent("n * n", n * n)?,
        r: blas_extent("rows", rows)?,
        nr: blas_extent("n * rows", n * rows)?,
    };
    let Extents { ni, n2i, r, nr } = e;
    let lower = LOWER;
    let folded = folds(dms);
    // With a shared right factor R: X_Q = B_Q R once for every density.
    if let Some((r_m, k)) = dms.iter().find_map(|m| m.right().zip(m.cols())) {
        let stage = scope!(trace, "shared half-transform");
        half64(gpu, batch, &e, &r_m, k, &mut scratch.x)?;
        stage.end([gpu.stream()])?;
    }
    for (i, &dm) in dms.iter().enumerate() {
        let on_j = || weights.iter().map(|(j, _)| j[i]);
        let on_k = || weights.iter().map(|(_, k)| k[i]);
        let wants_k = on_k().any(|w| w != 0.0);
        gamma64(gpu, batch, &e, dm, wants_k, scratch)?;
        let Scratch { bd, x, gamma } = &mut *scratch;
        for (s, (wj, wk)) in sums.iter_mut().zip(on_j().zip(on_k())) {
            if wj != 0.0 {
                // J += Σ_Q γ_Q B_Q.
                let stage = scope!(trace, "J");
                let wj = symmetric(folded, wj);
                gpu.gemv(OP_N, n2i, r, wj, sq, n2i, gamma, 1.0, s)?;
                stage.end([gpu.stream()])?;
            }
            if wk == 0.0 {
                continue;
            }
            let stage = scope!(trace, "K");
            match dm {
                Density::Dense(_) => {
                    let wk = symmetric(folded, wk);
                    gpu.gemm(OP_N, OP_T, ni, ni, nr, wk, bd, ni, sq, ni, 1.0, s, ni)?;
                }
                Density::Occupied(_, k) => {
                    let kr = blas_extent("k * rows", k * rows)?;
                    // A syrk into the lower triangle, at half the gemm's
                    // flops, is faster on both backends: gly10 cc-pVDZ's
                    // SCF iteration −13% against the gemm on the RTX 3080,
                    // and −13% on the gfx1200 with rocBLAS's
                    // hipBLASLt routing off (`docs/gpu_layer.md`,
                    // "The runtime").
                    gpu.syrk(lower, OP_N, ni, kr, 2.0 * wk, bd, ni, 1.0, s, ni)?;
                }
                Density::Shared(_, _, k) => {
                    // Folded: Y Xᵀ alone, its transpose added once the
                    // pass's batches are done.
                    let kr = blas_extent("k * rows", k * rows)?;
                    gpu.gemm(OP_N, OP_T, ni, ni, kr, wk, bd, ni, x, ni, 1.0, s, ni)?;
                }
            }
            stage.end([gpu.stream()])?;
        }
    }
    Ok(())
}

/// Every `B_Q` of a batch times a factor of `k` columns, `m`, into `out`:
/// the blocks side by side, one n × (k rows) matrix.
fn half64(
    gpu: &GpuResources,
    batch: &Batch<'_, f64>,
    e: &Extents,
    m: &Part<'_, f64>,
    k: usize,
    out: &mut DeviceTenant<f64>,
) -> Status {
    let (n, ni) = (batch.n, e.ni);
    let (ki, nk) = (
        blas_extent("k", k)?,
        i64::from(blas_extent("n * k", n * k)?),
    );
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        ki,
        ni,
        1.0,
        batch.sq,
        ni,
        i64::from(e.n2i),
        m,
        ni,
        0,
        0.0,
        out,
        ni,
        nk,
        e.r,
    )
}

/// One density's `γ_Q` of a batch, and its half-transform into
/// `scratch.bd` where its K, or its J from C, reads one.
fn gamma64(
    gpu: &GpuResources,
    batch: &Batch<'_, f64>,
    e: &Extents,
    dm: Density<'_>,
    wants_k: bool,
    scratch: &mut Scratch<f64>,
) -> Status {
    let (n, sq) = (batch.n, batch.sq);
    let (n2i, r) = (e.n2i, e.r);
    let Scratch { bd, x, gamma } = scratch;
    match dm {
        Density::Dense(m) => {
            // γ_Q = B_Q · D; K += Σ_Q (B_Q D) B_Qᵀ, the blocks side by
            // side as one n × (n rows) matrix times B's.
            let stage = scope!(trace, "J");
            gpu.gemv(OP_T, n2i, r, 1.0, sq, n2i, &m, 0.0, gamma)?;
            stage.end([gpu.stream()])?;
            if wants_k {
                let stage = scope!(trace, "half-transform");
                half64(gpu, batch, e, &m, n, bd)?;
                stage.end([gpu.stream()])?;
            }
        }
        Density::Occupied(c, k) => {
            // With D = 2 C Cᵀ: M_Q = B_Q C, γ_Q = 2 M_Q · C, K += 2 M Mᵀ.
            let stage = scope!(trace, "half-transform");
            half64(gpu, batch, e, &c, k, bd)?;
            stage.end([gpu.stream()])?;
            let no = blas_extent("n * k", n * k)?;
            let stage = scope!(trace, "J");
            gpu.gemv(OP_T, no, r, 2.0, bd, no, &c, 0.0, gamma)?;
            stage.end([gpu.stream()])?;
        }
        Density::Shared(l, _, k) => {
            // With D = L Rᵀ + R Lᵀ: γ_Q = 2 L · X_Q, Y_Q = B_Q L,
            // K += Y Xᵀ + X Yᵀ.
            let no = blas_extent("n * k", n * k)?;
            let stage = scope!(trace, "J");
            gpu.gemv(OP_T, no, r, 2.0, x, no, &l, 0.0, gamma)?;
            stage.end([gpu.stream()])?;
            if wants_k {
                let stage = scope!(trace, "half-transform");
                half64(gpu, batch, e, &l, k, bd)?;
                stage.end([gpu.stream()])?;
            }
        }
    }
    Ok(())
}

/// One aux batch's contraction in fp32, on the GPU's stream: as
/// [`contract`], over the batch's `f32` squares `sq` and the densities
/// cast to `f32` (`cast`), each density's J and K of the batch formed
/// once at unit weight into `cast`'s J or K and folded from there into
/// each sum that weighs it by the mixed-precision axpy
/// ([`fb_recipes::axpy`]), so a sum is fp64 and an fp32 sum spans one
/// batch at most. `dms` gives each density's kind and columns.
pub(super) fn contract32(
    gpu: &GpuResources,
    batch: &Batch<'_, f32>,
    sums: &mut [DeviceTenant<f64>],
    scratch: &mut Scratch<f32>,
    cast: &mut Cast32,
) -> Status {
    let &Batch {
        n,
        sq,
        rows,
        dms,
        weights,
    } = batch;
    let e = Extents {
        ni: blas_extent("n", n)?,
        n2i: blas_extent("n * n", n * n)?,
        r: blas_extent("rows", rows)?,
        nr: blas_extent("n * rows", n * rows)?,
    };
    let (n2i, r) = (e.n2i, e.r);
    let folded = folds(dms);
    let Cast32 { d: mats, right, jk } = cast;
    // With a shared right factor R: X_Q = B_Q R once for every density.
    if let (Some(r_m), Some(k)) = (
        right.as_ref(),
        dms.iter().find_map(|m| m.right().and(m.cols())),
    ) {
        let stage = scope!(trace, "shared half-transform");
        half32(gpu, batch, &e, &part(r_m, 0, r_m.len()), k, &mut scratch.x)?;
        stage.end([gpu.stream()])?;
    }
    for (i, (&dm, m)) in dms.iter().zip(mats.iter()).enumerate() {
        let m = part(m, 0, m.len());
        let on_j = || weights.iter().map(|(j, _)| j[i]);
        let on_k = || weights.iter().map(|(_, k)| k[i]);
        let wants_k = on_k().any(|w| w != 0.0);
        gamma32(gpu, batch, &e, dm, &m, wants_k, scratch)?;
        // The batch's J = Σ_Q γ_Q B_Q, once, then into each sum.
        if on_j().any(|w| w != 0.0) {
            let stage = scope!(trace, "J");
            gpu.gemv(OP_N, n2i, r, 1.0, sq, n2i, &scratch.gamma, 0.0, jk)?;
            for (s, wj) in sums.iter_mut().zip(on_j()) {
                if wj != 0.0 {
                    fb_recipes::axpy(gpu, symmetric(folded, wj), jk, s)?;
                }
            }
            stage.end([gpu.stream()])?;
        }
        if !wants_k {
            continue;
        }
        let stage = scope!(trace, "K");
        batch_k32(gpu, batch, &e, dm, scratch, jk)?;
        // K from D is symmetric, so halved in a folded pass; Y Xᵀ is not.
        let dense = matches!(dm, Density::Dense(_));
        for (s, wk) in sums.iter_mut().zip(on_k()) {
            if wk != 0.0 {
                let wk = if dense { symmetric(folded, wk) } else { wk };
                fb_recipes::axpy(gpu, wk, jk, s)?;
            }
        }
        stage.end([gpu.stream()])?;
    }
    Ok(())
}

/// The BLAS forms of a batch's extents: `n`, `n²`, its rows `r` and
/// `n · rows`.
struct Extents {
    ni: i32,
    n2i: i32,
    r: i32,
    nr: i32,
}

/// Every `B_Q` of an fp32 batch times a factor of `k` columns, `m`, into
/// `out`, as [`contract`]'s: the blocks side by side, one n × (k rows)
/// matrix.
fn half32(
    gpu: &GpuResources,
    batch: &Batch<'_, f32>,
    e: &Extents,
    m: &Part<'_, f32>,
    k: usize,
    out: &mut DeviceTenant<f32>,
) -> Status {
    let (n, ni) = (batch.n, e.ni);
    let (ki, nk) = (
        blas_extent("k", k)?,
        i64::from(blas_extent("n * k", n * k)?),
    );
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        ki,
        ni,
        1.0,
        batch.sq,
        ni,
        i64::from(e.n2i),
        m,
        ni,
        0,
        0.0,
        out,
        ni,
        nk,
        e.r,
    )
}

/// One density's `γ_Q` of an fp32 batch, and its half-transform into
/// `scratch.bd` where its K, or its J from C, reads one: `m` the density
/// cast to `f32`, `dm` its kind and columns.
fn gamma32(
    gpu: &GpuResources,
    batch: &Batch<'_, f32>,
    e: &Extents,
    dm: Density<'_>,
    m: &Part<'_, f32>,
    wants_k: bool,
    scratch: &mut Scratch<f32>,
) -> Status {
    let (n, sq) = (batch.n, batch.sq);
    let (n2i, r) = (e.n2i, e.r);
    match dm {
        Density::Dense(_) => {
            let stage = scope!(trace, "J");
            gpu.gemv(OP_T, n2i, r, 1.0, sq, n2i, m, 0.0, &mut scratch.gamma)?;
            stage.end([gpu.stream()])?;
            if wants_k {
                let stage = scope!(trace, "half-transform");
                half32(gpu, batch, e, m, n, &mut scratch.bd)?;
                stage.end([gpu.stream()])?;
            }
        }
        Density::Occupied(_, k) => {
            let stage = scope!(trace, "half-transform");
            half32(gpu, batch, e, m, k, &mut scratch.bd)?;
            stage.end([gpu.stream()])?;
            let no = blas_extent("n * k", n * k)?;
            let stage = scope!(trace, "J");
            gpu.gemv(
                OP_T,
                no,
                r,
                2.0,
                &scratch.bd,
                no,
                m,
                0.0,
                &mut scratch.gamma,
            )?;
            stage.end([gpu.stream()])?;
        }
        Density::Shared(_, _, k) => {
            let no = blas_extent("n * k", n * k)?;
            let stage = scope!(trace, "J");
            gpu.gemv(OP_T, no, r, 2.0, &scratch.x, no, m, 0.0, &mut scratch.gamma)?;
            stage.end([gpu.stream()])?;
            if wants_k {
                let stage = scope!(trace, "half-transform");
                half32(gpu, batch, e, m, k, &mut scratch.bd)?;
                stage.end([gpu.stream()])?;
            }
        }
    }
    Ok(())
}

/// One density's K of an fp32 batch, once, into `jk`, for each sum to
/// take: from C by a syrk its lower triangle alone, the upper mirrored in
/// each sum once the pass's batches are done, as [`contract`]'s.
fn batch_k32(
    gpu: &GpuResources,
    batch: &Batch<'_, f32>,
    e: &Extents,
    dm: Density<'_>,
    scratch: &Scratch<f32>,
    jk: &mut DeviceTenant<f32>,
) -> Status {
    let (rows, sq, ni) = (batch.rows, batch.sq, e.ni);
    let (bd, x) = (&scratch.bd, &scratch.x);
    match dm {
        Density::Dense(_) => gpu.gemm(OP_N, OP_T, ni, ni, e.nr, 1.0, bd, ni, sq, ni, 0.0, jk, ni),
        Density::Occupied(_, k) => {
            let kr = blas_extent("k * rows", k * rows)?;
            gpu.syrk(LOWER, OP_N, ni, kr, 2.0, bd, ni, 0.0, jk, ni)
        }
        Density::Shared(_, _, k) => {
            // Folded, as `contract`'s: Y Xᵀ alone.
            let kr = blas_extent("k * rows", k * rows)?;
            gpu.gemm(OP_N, OP_T, ni, ni, kr, 1.0, bd, ni, x, ni, 0.0, jk, ni)
        }
    }
}
