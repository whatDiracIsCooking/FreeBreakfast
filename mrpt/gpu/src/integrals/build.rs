//! Builds the MO blocks of B, the active `h2e` and a slab of an external
//! block.
//!
//! # How a slab is built
//!
//! X's batch, `x` in `[b0, b1)` for every `y`, is one contiguous run of
//! `(b1 − b0) n_y` rows of `n_aux` in the `[x][y][Q]` layout, so **one
//! gemm**, `C = X_b Yᵀ` over the aux index, writes `C` row-major
//! `[x][y][z][w]`; the C++, whose aux index was not beside `y`, took a
//! strided-batched gemm over `y` for the same product. Then one
//! `fb_recipes::einsum::permute` of `C` into the slab, from the caller's
//! scratch the slab's own size ([`ExtBlock::scratch`]); Sijrs needs none,
//! its gemm writes the slab. `h2e` is the same build over B_aa × B_aa,
//! axes 0 2 1 3 ([`h2e_scratch`]).
//!
//! **The footprints are the counts'** ([`Counts`]), never the blocks', so
//! a step sizes them in its `mem_budget` before any block exists.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::{Batch, BlockSource, Counts, ExtBlock, IDENTITY, Mo, MoBlocks, from, tiles};
#[cfg(doc)]
use super::{HostBlock, Streamed};

/// gpu0, where every block lives.
const GPU0: usize = 0;

/// The doubles of scratch [`h2e`] takes: its gemm's product, `n_act⁴`.
#[must_use]
pub fn h2e_scratch(n_act: usize) -> usize {
    n_act.pow(4)
}

/// Returns the `(device, host)` doubles of scratch [`mo_blocks`] takes
/// beside the blocks.
///
/// On gpu0 the active orbitals' transform against every orbital, `n_aux
/// n_act (n_core + n_act + n_virt)`, which the active blocks are permuted
/// out of; pinned, the larger of its and the core × virtual transform's
/// slab, which `EriManager::transform` leaves on the host.
#[must_use]
pub fn mo_blocks_scratch(counts: &Counts) -> (usize, usize) {
    let all = counts.aux * counts.act * (counts.core + counts.act + counts.virt);
    (all, all.max(counts.lens().cv))
}

/// Returns the `(device, pinned)` bytes of the ERI buffer [`mo_blocks`]'s
/// two transforms take at aux batches of one row.
///
/// They are the larger of each of `EriManager::transform_least`'s, what
/// the caller's plan hands `EriManager::new` as its `least`.
#[must_use]
pub fn mo_blocks_least(dims: &EriDims, counts: &Counts) -> (usize, usize) {
    let all = counts.core + counts.act + counts.virt;
    let a = EriManager::transform_least(dims, (counts.act, all));
    let b = EriManager::transform_least(dims, (counts.core.max(1), counts.virt.max(1)));
    (a.0.max(b.0), a.1.max(b.1))
}

/// Builds the five MO blocks of the manager's B over the orbitals `c` into
/// `out`, on gpu0.
///
/// It runs two `EriManager::transform`s, the active orbitals against every
/// orbital and the core against the virtuals, each left in the host end
/// `host` and uploaded, the first into `scratch`, out of which B_aa, B_ca
/// and B_va are permuted, the second into B_cv, which is permuted into
/// B_vc.
///
/// **B_cv and B_vc empty in `out`** leave B_cv on the host end alone,
/// its first [`Counts::lens`]' `cv` doubles, `[i][a][Q]`, for a
/// [`Streamed`] source to read; B_vc is the same doubles read with its
/// pair swapped ([`HostBlock`]).
///
/// `c` is `n_ao × (n_core + n_act + n_virt)`, column-major on gpu0: the
/// correlated orbitals alone, a frozen core's columns left out by the
/// caller, then the core, the active and the virtual ones in order. It
/// takes no lock: the manager's and the GPUs' come in `held`, as for
/// `EriManager::transform`, and waits on each upload before the host end
/// is reused. `host` and `scratch` are laid out by [`mo_blocks_scratch`].
///
/// # Errors
/// `EriManager::transform`'s: a launch's, a copy's or the library's
/// failure, and `Unsupported` when the ERI buffer holds no batch of one
/// row (the manager was not made at [`mo_blocks_least`]); and a permute's
/// failure.
///
/// # Panics
/// `EriManager::transform`'s: the manager's state held elsewhere. If
/// `host` is not home: an earlier upload failed and took it.
#[debug_requires(le!(1, counts.act), "an active orbital")]
#[debug_requires(eq!(counts.aux, dims.n_aux), "the counts are the manager's")]
#[debug_requires(
    eq!(c.len(), dims.n_ao * (counts.core + counts.act + counts.virt)),
    "C is n_ao × (n_core + n_act + n_virt)"
)]
#[debug_requires(
    le!(mo_blocks_scratch(counts).0, scratch.len())
        && host.as_ref().is_none_or(|h| mo_blocks_scratch(counts).1 <= h.len()),
    "the scratch and the host end hold mo_blocks_scratch's doubles"
)]
#[debug_requires(
    out.aa.len() == counts.lens().aa
        && out.ca.len() == counts.lens().ca
        && out.va.len() == counts.lens().va
        && ((out.cv.len() == counts.lens().cv && out.vc.len() == counts.lens().vc)
            || (out.cv.is_empty() && out.vc.is_empty())),
    "the blocks are Counts::lens' lengths, B_cv's and B_vc's or empty"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's call and the module's three tenants"
)]
#[track_caller]
pub fn mo_blocks(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    c: Part<'_, f64>,
    counts: &Counts,
    host: &mut Option<PinnedScratch<'_, f64>>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut MoBlocks<impl DeviceSliceMut<f64>>,
) -> Status {
    let (n, q) = (dims.n_ao, counts.aux);
    let (nc, na, nv) = (counts.core, counts.act, counts.virt);
    let m = nc + na + nv;

    // The active orbitals against every one: T[t][p][Q].
    let len = q * na * m;
    let eri = Eri {
        manager,
        dims,
        basis,
    };
    let orbitals = |at: usize, count: usize| Orbitals {
        c: part(&c, n * at, n * count),
        count,
    };
    transform_up(
        eri,
        held,
        orbitals(nc, na),
        orbitals(0, m),
        host,
        &mut part_mut(scratch, 0, len),
    )?;
    let gpu = held.gpu(GPU0);
    let t = part(scratch, 0, len);
    let whole = [na, m, q];
    // B_aa[t][u] = T[t][n_c + u]; B_ca[i][t] = T[t][i]; B_va[r][t] =
    // T[t][n_c + n_a + r].
    for (at, cols, axes, to) in [
        (0, nc, [1, 0, 2], &mut out.ca),
        (nc, na, [0, 1, 2], &mut out.aa),
        (nc + na, nv, [1, 0, 2], &mut out.va),
    ] {
        let from = Block::of(&whole, &[0, at, 0], &[na, cols, q]).permuted(&axes);
        let target = Block::whole(from.dims());
        permute(gpu, 1.0, (&t, &from), 0.0, (to, &target))?;
    }

    // The core against the virtuals, B_cv itself, and B_vc its pair
    // swapped; or B_cv left on the host end.
    if nc > 0 && nv > 0 && out.cv.is_empty() {
        let mut end = fb_mcscf::home(host, "transform's");
        let left = (part(&c, 0, n * nc), nc);
        let right = (part(&c, n * (nc + na), n * nv), nv);
        let len = counts.lens().cv;
        let done = manager.transform(dims, basis, held, left, right, (None, &mut end[..len]));
        *host = Some(end);
        return done.map(|_| ());
    }
    if nc > 0 && nv > 0 {
        let (left, right) = (orbitals(0, nc), orbitals(nc + na, nv));
        transform_up(eri, held, left, right, host, &mut out.cv)?;
        let gpu = held.gpu(GPU0);
        let from = Block::whole(&[nc, nv, q]).permuted(&[1, 0, 2]);
        permute(
            gpu,
            1.0,
            (&out.cv, &from),
            0.0,
            (&mut out.vc, &Block::whole(&[nv, nc, q])),
        )?;
    }
    Ok(())
}

/// The manager's B and what its transform reads beside the orbitals.
#[derive(Clone, Copy)]
struct Eri<'a> {
    /// The manager.
    manager: &'a EriManager,
    /// Its dimensions.
    dims: &'a EriDims,
    /// The orbital basis.
    basis: &'a BasisSet,
}

/// One side of a transform: a run of C's columns on gpu0 and their count.
struct Orbitals<'a> {
    /// The columns, `n_ao` doubles each.
    c: Part<'a, f64>,
    /// How many.
    count: usize,
}

/// `EriManager::transform` of `left` against `right` into the host end,
/// then up into `to`, its whole length, waited on so the host end comes
/// home.
#[track_caller]
fn transform_up(
    eri: Eri<'_>,
    held: &mut Held<'_>,
    left: Orbitals<'_>,
    right: Orbitals<'_>,
    host: &mut Option<PinnedScratch<'_, f64>>,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Eri {
        manager,
        dims,
        basis,
    } = eri;
    let (left, right) = ((left.c, left.count), (right.c, right.count));
    let mut end = fb_mcscf::home(host, "transform's");
    let len = to.len();
    manager.transform(dims, basis, held, left, right, (None, &mut end[..len]))?;
    let gpu = held.gpu(GPU0);
    *host = Some(turn_read!(gpu.stream().upload(to, end)?)?);
    Ok(())
}

/// Builds the active integrals `h2e[t, u, v, w] = (tv|uw)`, physicist,
/// `n_act⁴` doubles row-major, into the head of `out` on `gpu`'s stream.
///
/// It is one gemm over B_aa × B_aa into `scratch`, [`h2e_scratch`]'s
/// doubles, and a permute. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; the gemm's or the permute's
/// failure.
#[debug_requires(blocks.fits(counts, Mo::Aa), "B_aa is n_act² n_aux")]
#[debug_requires(le!(h2e_scratch(counts.act), out.len()), "out holds n_act⁴")]
#[debug_requires(
    le!(h2e_scratch(counts.act), scratch.len()),
    "the scratch holds h2e_scratch's doubles"
)]
#[track_caller]
pub fn h2e(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let batch = Batch {
        x: Mo::Aa,
        y: Mo::Aa,
        axes: [0, 2, 1, 3],
        range: 0..counts.act,
    };
    build(gpu, counts, blocks, batch, out, scratch)
}

/// Builds the slab of `block` over `range` of its [`ExtBlock::batch_axis`]
/// into the head of `out`, on `gpu`'s stream.
///
/// The slab is `C[x, y, z, w] = Σ_Q X_Q,xy Y_Q,zw` over `x` in `range`,
/// one gemm into `scratch` ([`ExtBlock::scratch`]'s doubles at
/// `range.len()`), then a permute into the slab, its [`ExtBlock::shape`]
/// with the batch axis `range.len()` long, row-major (none for Sijrs,
/// which the gemm writes). An empty slab enqueues nothing. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; the gemm's or the permute's
/// failure.
#[debug_requires(
    le!(range.start, range.end) && le!(range.end, block.shape(counts)[block.batch_axis()]),
    "the batch lies in the block's batch axis"
)]
#[debug_requires(
    le!(block.scratch(counts, range.len()), scratch.len()),
    "the scratch holds ExtBlock::scratch's doubles"
)]
#[debug_requires(
    le!(
        block.c_dims(counts, Some(range.len())).iter().product::<usize>(),
        out.len()
    ),
    "out holds the slab"
)]
#[debug_requires(
    block.pair().iter().all(|&m| blocks.fits(counts, m)),
    "X and Y are laid out over the counts"
)]
#[track_caller]
pub fn slab(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    block: ExtBlock,
    range: Range<usize>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // A row a build, so a walk's rows count the slabs it formed.
    let _slab = scope!(trace, "slab");
    let [x, y] = block.pair();
    let batch = Batch {
        x,
        y,
        axes: block.axes(),
        range,
    };
    build(gpu, counts, blocks, batch, out, scratch)
}

/// The one gemm and the permute of [`slab`] and [`h2e`], over `batch`'s X
/// and Y and its axes, `x` in its range.
#[track_caller]
fn build(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    batch: Batch,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Batch { x, y, axes, range } = batch;
    let q = counts.aux;
    let [_, ny] = x.extents(counts);
    let [nz, nw] = y.extents(counts);
    let nb = range.len();
    let (rows, cols) = (nb * ny, nz * nw);
    let len = rows * cols;
    if len == 0 {
        return Ok(());
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    let dispatch = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 slab: its gemm's {what} {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (m, k) = (dispatch("n_z n_w", cols)?, dispatch("aux count", q)?);
    dispatch("n_b n_y", rows)?;
    let identity = axes == IDENTITY;
    if q == 0 {
        // No fitting function: the slab is zero, which a gemm of inner
        // extent 0 is not promised to write on both backends.
        return gpu.stream().zero(&mut part_mut(out, 0, len));
    }
    {
        // Row-major C[(x, y)][(z, w)] is column-major Cᵀ = Yᵀ X_b, each
        // operand's aux column as it lies; a run of X's rows and a tile of
        // Y's is the block of Cᵀ's rows and columns they span, at C's
        // leading dimension.
        let mut product = if identity {
            part_mut(out, 0, len)
        } else {
            part_mut(scratch, 0, len)
        };
        let ld = k.max(1);
        let tiles = tiles(blocks, counts, x, y, &range, nz);
        for (t, pair) in tiles.iter().enumerate() {
            let [xr, zr] = pair.each_ref().map(|run| &run.rows);
            let tm = dispatch("n_z n_w", zr.len() * nw)?;
            let tn = dispatch("n_b n_y", xr.len() * ny)?;
            let at = (xr.start - range.start) * ny * cols + zr.start * nw;
            blocks.operands(gpu, counts, pair.clone(), tiles.get(t + 1), |x_b, y_t| {
                gpu.gemm(
                    OP_T,
                    OP_N,
                    tm,
                    tn,
                    k,
                    1.0,
                    &y_t,
                    ld,
                    &x_b,
                    ld,
                    0.0,
                    &mut from(&mut product, at),
                    m.max(1),
                )
            })?;
        }
    }
    if identity {
        return Ok(());
    }
    let c_dims = [nb, ny, nz, nw];
    let from = Block::whole(&c_dims).permuted(&axes);
    let to = Block::whole(from.dims());
    permute(gpu, 1.0, (&part(scratch, 0, len), &from), 0.0, (out, &to))
}
