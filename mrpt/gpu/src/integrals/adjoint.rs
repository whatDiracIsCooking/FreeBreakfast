//! Adds the adjoints of `h2e`, a slab and the MO blocks' maps onto Λ or its
//! bars.

use std::ops::Range;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, part, part_mut,
    wwr_blas_operation,
};
use fb_recipes::einsum::{Block, permute};

use super::{
    Batch, BlockSource, Counts, ExtBlock, IDENTITY, LambdaTarget, Mo, MoBlocks, Run, h2e_scratch,
    lambda_len, tiles,
};
#[cfg(doc)]
use super::{h2e, slab};

/// Adds onto Λ the adjoint of [`h2e`] at `blocks`' B_aa for the bar `bar`
/// on `h2e`, `n_act⁴` row-major, on `gpu`'s stream.
///
/// It is the bar permuted back into `scratch` ([`h2e_scratch`]'s doubles),
/// and two gemms onto B_aa's corner of Λ (the module's "The adjoints"), or
/// onto B_aa's bar: `lambda` is the [`LambdaTarget`], the whole Λ and the
/// frozen orbitals before the correlated frame `counts` counts, so the
/// frame's Λ lands at the whole one's corner, or the block bars.
/// Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; a gemm's or the permute's
/// failure.
#[debug_requires(blocks.fits(counts, Mo::Aa), "B_aa is n_act² n_aux")]
#[debug_requires(le!(h2e_scratch(counts.act), bar.len()), "the bar holds n_act⁴")]
#[debug_requires(
    le!(h2e_scratch(counts.act), scratch.len()),
    "the scratch holds h2e_scratch's doubles"
)]
#[debug_requires(
    lambda.fits(counts),
    "Λ is n_aux n_mo² over every orbital, or each bar Counts::lens' length"
)]
#[track_caller]
pub fn h2e_adjoint(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    bar: &impl DeviceSlice<f64>,
    lambda: impl LambdaTarget,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let batch = Batch {
        x: Mo::Aa,
        y: Mo::Aa,
        axes: [0, 2, 1, 3],
        range: 0..counts.act,
    };
    reverse(gpu, counts, blocks, batch, bar, lambda, scratch)
}

/// Adds onto Λ the adjoint of [`slab`] at `blocks`' B for the bar `bar` on
/// `block` over `range` of its batch axis, on `gpu`'s stream.
///
/// The bar is in the slab's layout. It is the bar permuted back into
/// `scratch` ([`ExtBlock::scratch`]'s doubles at `range.len()`; none for
/// Sijrs), and two gemms onto X's and Y's corners of Λ, both terms of the
/// quadratic slab (the module's "The adjoints"), or onto their bars:
/// `lambda` is the [`LambdaTarget`], the whole Λ and the frozen orbitals
/// before the correlated frame `counts` counts, or the block bars. An
/// empty slab or `n_aux = 0` adds nothing. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; a gemm's or the permute's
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
        bar.len()
    ),
    "the bar holds the slab"
)]
#[debug_requires(
    block
        .pair()
        .iter()
        .chain(&[Mo::Cv])
        .all(|&m| blocks.fits(counts, m)),
    "X, Y and B_cv are laid out over the counts"
)]
#[debug_requires(
    lambda.fits(counts),
    "Λ is n_aux n_mo² over every orbital, or each bar Counts::lens' length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "slab's, and the bar and Λ in place of its output"
)]
#[track_caller]
pub fn slab_adjoint(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    block: ExtBlock,
    range: Range<usize>,
    bar: &impl DeviceSlice<f64>,
    lambda: impl LambdaTarget,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let [x, y] = block.pair();
    let batch = Batch {
        x,
        y,
        axes: block.axes(),
        range,
    };
    reverse(gpu, counts, blocks, batch, bar, lambda, scratch)
}

/// The two gemms of [`slab_adjoint`] and [`h2e_adjoint`], over `batch`'s X
/// and Y and its axes, `x` in its range.
#[track_caller]
fn reverse(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    batch: Batch,
    bar: &impl DeviceSlice<f64>,
    mut lambda: impl LambdaTarget,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // Y = B_vc is B_cv with C's last two axes swapped: slab axis k is then
    // the swapped C's axis SWAP[axes[k]].
    const SWAP: [usize; 4] = [0, 1, 3, 2];
    let Batch { x, y, axes, range } = batch;
    let (y, axes) = if y == Mo::Vc {
        (Mo::Cv, axes.map(|a| SWAP[a]))
    } else {
        (y, axes)
    };
    let q = counts.aux;
    let [_, ny] = x.extents(counts);
    let [nz, nw] = y.extents(counts);
    let nb = range.len();
    let (rows, cols) = (nb * ny, nz * nw);
    if rows * cols == 0 || q == 0 {
        return Ok(());
    }
    let c_dims = [nb, ny, nz, nw];
    let gemms = Gemms::new(gpu, counts, c_dims)?;
    let run = ny * cols;
    let c_bar = permuted_back(gpu, bar, scratch, axes, c_dims)?;

    // Over each run of X's rows and tile of Y's (Y's whole where it is
    // resident): C̄'s block there, at C̄'s leading dimension, from `at`.
    let tiles = tiles(blocks, counts, x, y, &range, nz);
    for (t, pair) in tiles.iter().enumerate() {
        let [x_run, y_run] = pair;
        let (xr, zr) = (&x_run.rows, &y_run.rows);
        let at = (xr.start - range.start) * run + zr.start * nw;
        let tile = Tile {
            x: gemm_extent("n_b", xr.len())?,
            xy: gemm_extent("n_b n_y", xr.len() * ny)?,
            k: gemm_extent("n_z n_w", zr.len() * nw)?,
            z: gemm_extent("n_z", zr.len())?,
        };
        let c_t = part(&c_bar, at, c_bar.len() - at);
        blocks.operands(gpu, counts, pair.clone(), tiles.get(t + 1), |x_b, y_t| {
            gemms.x_bar(&mut lambda, x_run, &tile, &y_t, &c_t)?;
            gemms.y_bar(&mut lambda, y_run, &tile, &x_b, &c_t)
        })?;
    }
    Ok(())
}

/// A gemm extent of [`reverse`] in the BLAS's 32-bit dispatch.
///
/// Not `blas_extent`, whose refusal is `Unsupported`.
fn gemm_extent(what: &str, extent: usize) -> Result<i32> {
    i32::try_from(extent).map_err(|_| {
        Error::config(format!(
            "nevpt2 slab adjoint: its gemms' {what} {extent} is past the BLAS's 32-bit \
             dispatch"
        ))
    })
}

/// The doubles between a target's rows as a batch stride.
fn stride(line: usize) -> Result<i64> {
    let past = |_| Error::config("nevpt2 slab adjoint: Λ's row stride is past the gemms' i64");
    i64::try_from(line).map_err(past)
}

/// C̄ in C's layout `[n_b][n_y][n_z][n_w]`: the bar, or the bar permuted
/// back into `scratch`.
fn permuted_back<'a>(
    gpu: &GpuResources,
    bar: &'a impl DeviceSlice<f64>,
    scratch: &'a mut impl DeviceSliceMut<f64>,
    axes: [usize; 4],
    c_dims: [usize; 4],
) -> Result<Part<'a, f64>> {
    let len = c_dims.iter().product();
    if axes != IDENTITY {
        let mut inverse = [0; 4];
        for (k, &a) in axes.iter().enumerate() {
            inverse[a] = k;
        }
        let from = Block::whole(&axes.map(|a| c_dims[a])).permuted(&inverse);
        let to = Block::whole(&c_dims);
        permute(gpu, 1.0, (bar, &from), 0.0, (&mut *scratch, &to))?;
    }
    Ok(if axes == IDENTITY {
        part(bar, 0, len)
    } else {
        part(&*scratch, 0, len)
    })
}

/// One tile's gemm extents: a run of X's rows against a tile of Y's.
struct Tile {
    /// The run's rows of x.
    x: i32,
    /// The run's `(x, y)` rows.
    xy: i32,
    /// The tile's `(z, w)` columns.
    k: i32,
    /// The tile's rows of z.
    z: i32,
}

/// What both gemms of one [`reverse`] call read beside their operands: the
/// stream, the counts, and every whole extent and leading dimension.
struct Gemms<'a> {
    /// The GPU whose stream the gemms run on.
    gpu: &'a GpuResources,
    /// The counts.
    counts: &'a Counts,
    /// The aux count.
    q: i32,
    /// `n_z n_w`.
    cols: i32,
    /// `n_y`.
    ny: i32,
    /// `n_w`.
    nw: i32,
    /// `n_y n_z n_w`.
    run: i32,
}

impl<'a> Gemms<'a> {
    /// Every gemm extent and leading dimension of C `[nb][ny][nz][nw]`,
    /// checked; the batch strides are i64.
    fn new(
        gpu: &'a GpuResources,
        counts: &'a Counts,
        [nb, ny, nz, nw]: [usize; 4],
    ) -> Result<Self> {
        let (rows, cols) = (nb * ny, nz * nw);
        let (q32, cols32) = (
            gemm_extent("aux count", counts.aux)?,
            gemm_extent("n_z n_w", cols)?,
        );
        gemm_extent("n_b n_y", rows)?;
        gemm_extent("n_b", nb)?;
        gemm_extent("n_z", nz)?;
        let (ny32, nw32) = (gemm_extent("n_y", ny)?, gemm_extent("n_w", nw)?);
        let run = ny * cols;
        let run32 = gemm_extent("n_y n_z n_w", run)?;
        Ok(Gemms {
            gpu,
            counts,
            q: q32,
            cols: cols32,
            ny: ny32,
            nw: nw32,
            run: run32,
        })
    }

    /// X̄_b += C̄ Y: each (x, y) row of C̄ against Y's rows.
    ///
    /// A stride between the target's rows is under its length, a slice's.
    fn x_bar(
        &self,
        lambda: &mut impl LambdaTarget,
        x: &Run,
        tile: &Tile,
        y_t: &Part<'_, f64>,
        c_t: &Part<'_, f64>,
    ) -> Status {
        let counts = self.counts;
        lambda.open(self.gpu, counts, x.block, x.rows.clone())?;
        let (mut onto, line, swapped) = lambda.seat(counts, x.block, [x.rows.start, 0]);
        let line = stride(line)?;
        if swapped {
            // B_vc's (r, i) lies at B_cv's (i, r): over i, the run's
            // r a run of rows n_aux apart.
            let members = Members {
                op: OP_N,
                n: tile.x,
                k: tile.k,
                batch: self.ny,
                ldc: self.run,
                apart: i64::from(self.cols),
            };
            self.shared(&members, y_t, c_t, &mut onto, line)
        } else {
            // Over x, its y a run of rows n_aux apart.
            let members = Members {
                op: OP_N,
                n: self.ny,
                k: tile.k,
                batch: tile.x,
                ldc: self.cols,
                apart: i64::from(self.run),
            };
            self.shared(&members, y_t, c_t, &mut onto, line)
        }
    }

    /// Ȳ += C̄ᵀ X_b, over z, its w a run of rows n_aux apart.
    ///
    /// Y is never B_vc here, so never swapped.
    fn y_bar(
        &self,
        lambda: &mut impl LambdaTarget,
        y: &Run,
        tile: &Tile,
        x_b: &Part<'_, f64>,
        c_t: &Part<'_, f64>,
    ) -> Status {
        let counts = self.counts;
        lambda.open(self.gpu, counts, y.block, y.rows.clone())?;
        let (mut onto, line, _) = lambda.seat(counts, y.block, [y.rows.start, 0]);
        let line = stride(line)?;
        let members = Members {
            op: OP_T,
            n: self.nw,
            k: tile.xy,
            batch: tile.z,
            ldc: self.cols,
            apart: i64::from(self.nw),
        };
        self.shared(&members, x_b, c_t, &mut onto, line)
    }

    /// `onto_b += a op(C̄_b)` over `members`, which share `a`, `n_aux × k`:
    /// each one's target, `n_aux × n`, starts `line` doubles after the
    /// last's. One gemm where they are one ([`Members::one_gemm`]), else
    /// the batch.
    fn shared(
        &self,
        members: &Members,
        a: &Part<'_, f64>,
        c: &Part<'_, f64>,
        onto: &mut PartMut<'_, f64>,
        line: i64,
    ) -> Status {
        let (gpu, q) = (self.gpu, self.q);
        let &Members {
            op,
            n,
            k,
            batch,
            ldc,
            apart,
        } = members;
        if let Some(columns) = members.one_gemm(q, line) {
            return gpu.gemm(OP_N, op, q, columns, k, 1.0, a, q, c, ldc, 1.0, onto, q);
        }
        gpu.gemm_strided_batched(
            OP_N, op, q, n, k, 1.0, a, q, 0, c, ldc, apart, 1.0, onto, q, line, batch,
        )
    }
}

/// The members of a batch of gemms that share their left factor, as they
/// lie in C̄.
struct Members {
    /// C̄'s operation: a member is `op(C̄_b)`, `k × n`.
    op: wwr_blas_operation,
    /// The columns a member.
    n: i32,
    /// The rows a member, the extent summed over.
    k: i32,
    /// How many.
    batch: i32,
    /// C̄'s leading dimension.
    ldc: i32,
    /// The doubles from one member's start to the next's.
    apart: i64,
}

impl Members {
    /// The columns, `n · batch`, of the one gemm the batch is onto targets
    /// of `q` rows `line` doubles apart.
    ///
    /// It is one where each member starts where the last one's `n` columns
    /// end, in the target and in `op(C̄)`. `None` where it is not, or past
    /// the BLAS's 32-bit dispatch.
    fn one_gemm(&self, q: i32, line: i64) -> Option<i32> {
        // op(C̄)'s columns are C̄'s, or its rows, a double apart.
        let column = if self.op == OP_N { self.ldc } else { 1 };
        let run = |column: i32| i64::from(column) * i64::from(self.n);
        if line == run(q) && self.apart == run(column) {
            self.n.checked_mul(self.batch)
        } else {
            None
        }
    }
}

/// Adds onto Λ the adjoint of the blocks' maps from B (the module's "The
/// adjoints"), on `gpu`'s stream.
///
/// `bars` is the five blocks' bars, each its block's layout or empty,
/// B_vc's onto B_cv's corner with its pair swapped back; `cc` B_cc's bar
/// `[i][j][Q]` over the whole core, the frozen one's first, onto Λ's
/// core–core corner; and `vv_diagonal` the bar on B_vv's diagonal,
/// `[a][Q]`, onto Λ's. `lambda` is Λ and the frozen orbitals before the
/// correlated frame `counts` counts, so the five blocks land at the
/// frame's corners. An empty bar adds nothing. Enqueue-only. It is
/// [`mo_blocks_adjoint_rows`] over every row.
///
/// # Errors
/// A permute's failure.
#[debug_requires(
    [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc]
        .iter()
        .all(|&m| [0, *counts.lens().get(m)].contains(&bars.get(m).len())),
    "each block's bar is Counts::lens' length or empty"
)]
#[debug_requires(
    [0, counts.aux * (frozen + counts.core).pow(2)].contains(&cc.len()),
    "B_cc's bar is n_aux (n_f + n_core)² or empty"
)]
#[debug_requires(
    [0, counts.aux * counts.virt].contains(&vv_diagonal.len()),
    "B_vv's diagonal's bar is n_aux n_virt or empty"
)]
#[debug_requires(
    eq!(lambda.len(), lambda_len(counts, frozen)),
    "Λ is n_aux n_mo² over every orbital"
)]
#[track_caller]
pub fn mo_blocks_adjoint(
    gpu: &GpuResources,
    counts: &Counts,
    bars: &MoBlocks<impl DeviceSlice<f64>>,
    cc: &impl DeviceSlice<f64>,
    vv_diagonal: &impl DeviceSlice<f64>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
) -> Status {
    let n_mo = frozen + counts.core + counts.act + counts.virt;
    mo_blocks_adjoint_rows(
        gpu,
        counts,
        bars,
        cc,
        vv_diagonal,
        (lambda, frozen),
        0..n_mo,
    )
}

/// Runs [`mo_blocks_adjoint`] over the run `run` of Λ's rows alone.
///
/// It is what of the bars falls in Λ's rows `p` in `run`, absolute over
/// every orbital, added onto `rows`, those rows of Λ, `[p −
/// run.start][q][Q]` over every `q`. So Λ is formed a run of rows at a
/// time, from the block bars a walk added onto ([`LambdaTarget`]), and
/// runs that tile every row add each element what the whole call adds. An
/// empty run adds nothing. Enqueue-only.
///
/// # Errors
/// A permute's failure.
#[debug_requires(
    [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc]
        .iter()
        .all(|&m| [0, *counts.lens().get(m)].contains(&bars.get(m).len())),
    "each block's bar is Counts::lens' length or empty"
)]
#[debug_requires(
    [0, counts.aux * (frozen + counts.core).pow(2)].contains(&cc.len()),
    "B_cc's bar is n_aux (n_f + n_core)² or empty"
)]
#[debug_requires(
    [0, counts.aux * counts.virt].contains(&vv_diagonal.len()),
    "B_vv's diagonal's bar is n_aux n_virt or empty"
)]
#[debug_requires(
    le!(run.start, run.end) && le!(run.end, frozen + counts.core + counts.act + counts.virt),
    "the run lies in Λ's rows"
)]
#[debug_requires(
    eq!(rows.len(), run.len() * (frozen + counts.core + counts.act + counts.virt) * counts.aux),
    "the rows are n_mo n_aux each"
)]
#[track_caller]
pub fn mo_blocks_adjoint_rows(
    gpu: &GpuResources,
    counts: &Counts,
    bars: &MoBlocks<impl DeviceSlice<f64>>,
    cc: &impl DeviceSlice<f64>,
    vv_diagonal: &impl DeviceSlice<f64>,
    (rows, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    run: Range<usize>,
) -> Status {
    let q = counts.aux;
    let n_mo = frozen + counts.core + counts.act + counts.virt;
    let whole = [run.len(), n_mo, q];
    // The rows [x0, x0 + nx) of a bar at Λ's rows x0 on, as they meet the
    // run: the bar's first row and Λ's, and how many.
    let meet = |x0: usize, nx: usize| {
        let (a, b) = (x0.max(run.start), (x0 + nx).min(run.end));
        (a < b).then(|| (a - x0, a - run.start, b - a))
    };
    for m in [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc] {
        let bar = bars.get(m);
        if bar.is_empty() {
            continue;
        }
        let [nx, ny] = m.extents(counts);
        let ([x0, y0], swapped) = m.corner(counts, frozen);
        // B_vc's rows of Λ are its second orbital's.
        let (along, across) = if swapped { (ny, nx) } else { (nx, ny) };
        let Some((first, at, n)) = meet(x0, along) else {
            continue;
        };
        let from = if swapped {
            Block::of(&[nx, ny, q], &[0, first, 0], &[nx, n, q]).permuted(&[1, 0, 2])
        } else {
            Block::of(&[nx, ny, q], &[first, 0, 0], &[n, ny, q])
        };
        let to = Block::of(&whole, &[at, y0, 0], &[n, across, q]);
        permute(gpu, 1.0, (bar, &from), 1.0, (&mut *rows, &to))?;
    }
    let n = frozen + counts.core;
    if !cc.is_empty()
        && let Some((first, at, len)) = meet(0, n)
    {
        let from = Block::of(&[n, n, q], &[first, 0, 0], &[len, n, q]);
        let to = Block::of(&whole, &[at, 0, 0], &[len, n, q]);
        permute(gpu, 1.0, (cc, &from), 1.0, (&mut *rows, &to))?;
    }
    let nv = counts.virt;
    if !vv_diagonal.is_empty()
        && let Some((first, at, len)) = meet(n_mo - nv, nv)
    {
        // B_Q,aa at Q + n_aux (n_mo (a − p0) + a) of the rows: a row of
        // n_aux every n_mo + 1 of theirs, from n_aux p0 on.
        let shift = run.start * q;
        let span = rows.len() - shift;
        let to = Block::of(&[run.len(), (n_mo + 1) * q], &[at, 0], &[len, q]);
        permute(
            gpu,
            1.0,
            (vv_diagonal, &Block::of(&[nv, q], &[first, 0], &[len, q])),
            1.0,
            (&mut part_mut(rows, shift, span), &to),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Members, OP_N, OP_T};

    /// The batch is one gemm exactly where every member's every column, the
    /// target's and `op(C̄)`'s, lies where the one gemm reads it, and never
    /// past 32 bits.
    #[test]
    fn a_batch_is_one_gemm_where_every_column_lies_in_its_run() {
        let (q, ldc) = (7, 6);
        for (n, batch) in [(1, 2), (3, 2), (2, 5)] {
            for (op, column) in [(OP_N, ldc), (OP_T, 1)] {
                let lies = |column: i32, member: i64| {
                    (0..batch).all(|b| {
                        (0..n).all(|j| {
                            i64::from(b) * member + i64::from(j * column)
                                == i64::from((b * n + j) * column)
                        })
                    })
                };
                for line in 1..=i64::from(2 * n * q) {
                    for apart in 1..=i64::from(2 * n * ldc) {
                        let members = Members {
                            op,
                            n,
                            k: 4,
                            batch,
                            ldc,
                            apart,
                        };
                        let want = (lies(q, line) && lies(column, apart)).then_some(n * batch);
                        assert_eq!(members.one_gemm(q, line), want);
                    }
                }
            }
        }
        let past = Members {
            op: OP_T,
            n: 1 << 16,
            k: 4,
            batch: 1 << 15,
            ldc,
            apart: 1 << 16,
        };
        assert_eq!(past.one_gemm(1, 1 << 16), None);
    }
}
