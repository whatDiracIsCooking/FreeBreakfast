//! The two-electron term of the RHF gradient on one GPU, by either
//! layout: [`two_electron`], the tile loop, its lines and its fold.
//!
//! Each tile of [`tiles`] of the layout at the byte budget, row range by
//! row range, goes round as: its rectangles, `values()` of them, zeroed in
//! one device buffer; for each of `G_PASSES`, each class pair's tasks of
//! the tile ([`tile_tasks`]), largest momentum first and screened
//! ([`crate::screen`]), launched into it ([`xsxeri_pass`] in layout A,
//! [`rxsxeri_pass`] in B); then its lines, with `x = Dp` on the device,
//! one `gemv` a slot and direction. In layout A,
//!
//! ```text
//! v^m[rows] += T^m x[cols]        v^m[cols] += (T^l)ᵀ x[rows]
//! v^n[rows] += T^n x[cols]        v^n[cols] += (T^s)ᵀ x[rows]
//! ```
//!
//! the first column alone on a diagonal tile, whose m and n slots hold
//! `M^m` and `M^n` whole; in layout B, whose tiles cover the whole square,
//! the first column alone on every tile, its slots `M^m` and `M^n`.
//! Everything is on the GPU's one stream. A tile's tables are staged in
//! one of two pinned buffers, taken in turn, so the host stages a tile
//! while the device runs the one before; a buffer is refilled once its
//! uploads have landed. Nothing is downloaded but the six vectors, folded
//! on the host ([`fold`]).

use std::cmp::Reverse;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, DeviceTenant, Layout as Bytes, PinnedBuf, PinnedTenant,
};
use fb_core_gpu::device::{GpuResources, Pending, Stream, part, part_mut, wwr_blas_operation};
use fb_integrals_sys::{
    G_PASSES, RECORD_F64_FIELDS, RECORD_I32_FIELDS, centre_at, mmd_records, shells_len,
};

use crate::cuts::{Layout, Tile, shell_rows, tiles, tri};
use crate::fold::{fold, packed};
use crate::launch::{pair_index, rxsxeri_pass, xsxeri_pass};
use crate::records::{PAIR_FIELDS, PairTables};
use crate::screen::pair_bounds;
use crate::tasks::{ROLE_FIELDS, TASK_FIELDS, Task, tile_tasks};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// What [`two_electron`] computed, and how.
#[derive(Clone, Debug)]
pub struct TwoElectron {
    /// The two-electron term, `dE/dR` in hartree/bohr, an atom a row.
    pub gradient: Vec<[f64; 3]>,
    /// The tiles.
    pub tiles: usize,
    /// The kernel launches.
    pub launches: usize,
    /// The tasks the screen dropped, of every pass.
    pub dropped: usize,
}

/// A staging buffer's pair, host and device, and the uploads of the tile
/// last staged in it with their device tables, held until they land.
type Staging<'s> = (
    PinnedBuf<u8>,
    DeviceBuf<u8>,
    Vec<(Pending<'s, PinnedTenant<i32>>, DeviceTenant<i32>)>,
);

/// The two-electron term of the closed-shell RHF gradient of `basis` at
/// `density` (`n_ao × n_ao`, row-major, the tree's AO order and
/// normalization), built a `layout` tile of at most `tile_bytes` at a
/// time on `gpu` (a lone shell row block whatever its size), its memory
/// from `budget`, each task screened at `threshold` (0 keeps every task).
///
/// # Errors
/// A copy's, a launch's, a BLAS call's or a wait's failure.
#[debug_requires(
    density.len() == (basis.nao_sphe() as usize).pow(2),
    "the density is n_ao × n_ao"
)]
#[debug_requires(threshold >= 0.0, "the threshold is at least 0")]
pub fn two_electron(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    basis: &BasisSet,
    density: &[f64],
    layout: Layout,
    tile_bytes: usize,
    threshold: f64,
) -> Result<TwoElectron> {
    let stream = gpu.stream();
    let n_ao = basis.nao_sphe() as usize;
    let n_pp = tri(n_ao);
    let tables = PairTables::new(basis);
    let records = device_records(budget, stream, basis, &tables)?;
    let bounds = if threshold > 0.0 {
        pair_bounds(stream, budget, &tables, &records)?
    } else {
        Vec::new()
    };
    let (pidx, up) = pair_index(
        stream,
        n_ao,
        budget.pinned::<i32>(0, n_ao * n_ao),
        budget.device::<i32>(0, n_ao * n_ao),
    )?;
    let dp = packed(density, n_ao);
    let x = upload(budget, stream, &dp)?;
    let mut v = budget.device::<f64>(0, 6 * n_pp);
    stream.zero(&mut v)?;
    let tiles = tiles(&shell_rows(basis), tile_bytes, layout);
    let most = tiles.iter().map(|t| t.elements()).max().unwrap_or(0);
    let mut out = budget.device::<f64>(0, layout.values() * most);
    let l = |c: usize| tables.classes[c].la + tables.classes[c].lb;
    // A task is kept when its two pairs' bounds' product is at least the
    // threshold, or NaN.
    let kept = |(x, y): (usize, usize), t: &Task| {
        let product = bounds[x][t.bra] * bounds[y][t.ket];
        product.is_nan() || product >= threshold
    };
    let mut ring: [Option<Staging<'_>>; 2] = [None, None];
    let (mut launches, mut dropped) = (0, 0);
    for (i, tile) in tiles.iter().enumerate() {
        // Every pass's launches of the tile, laid out in one staging.
        let mut planned = Vec::new();
        let mut bytes = Bytes::new();
        for pass in G_PASSES {
            let mut pairs = tile_tasks(&tables, pass.term, layout, tile);
            pairs.sort_by_key(|c| Reverse((l(c.x) + l(c.y), l(c.y))));
            for mut c in pairs {
                if threshold > 0.0 {
                    let n = c.tasks.len();
                    let xy = (c.x, c.y);
                    c.tasks.retain(|t| kept(xy, t));
                    dropped += n - c.tasks.len();
                }
                if c.tasks.is_empty() {
                    continue;
                }
                let (nb, nk) = (
                    tables.pairs[c.x].len() / PAIR_FIELDS,
                    tables.pairs[c.y].len() / PAIR_FIELDS,
                );
                let span = bytes.span::<i32>(
                    PAIR_FIELDS * (nb + nk) + (TASK_FIELDS + ROLE_FIELDS) * c.tasks.len(),
                );
                planned.push((pass, c, (nb, nk), span));
            }
        }
        // The staging this tile takes, its last tile's uploads landed.
        let slot = &mut ring[i % 2];
        if let Some((_, _, flight)) = slot.as_mut() {
            for (up, held) in flight.drain(..) {
                #[allow(
                    clippy::disallowed_methods,
                    reason = "the prototype is no step: a staging is refilled once its uploads land"
                )]
                drop(up.sync()?);
                drop(held);
            }
        }
        if slot.as_ref().is_none_or(|s| s.0.len() < bytes.bytes()) {
            let len = bytes
                .bytes()
                .max(slot.as_ref().map_or(0, |s| 2 * s.0.len()));
            *slot = Some((budget.pinned(0, len), budget.device(0, len), Vec::new()));
        }
        let (host, dev, flight) = slot.as_mut().expect("the staging was made");
        let len = layout.values() * tile.elements();
        let mut rect = part_mut(&mut out, 0, len);
        stream.zero(&mut rect)?;
        for (pass, c, (nb, nk), span) in planned {
            let mut h = host.tenant(&span);
            let (bra, ket) = (&tables.pairs[c.x], &tables.pairs[c.y]);
            h[..bra.len()].copy_from_slice(bra);
            h[bra.len()..bra.len() + ket.len()].copy_from_slice(ket);
            h[bra.len() + ket.len()..].copy_from_slice(&c.fields());
            let mut d = dev.tenant(&span);
            let (x_c, y_c) = (&tables.classes[c.x], &tables.classes[c.y]);
            let up = match layout {
                Layout::Triangle => xsxeri_pass,
                Layout::Square => rxsxeri_pass,
            }(
                &pidx,
                pass,
                (x_c.la, x_c.lb, y_c.la, y_c.lb),
                (x_c.n_rec, &records[c.x]),
                (y_c.n_rec, &records[c.y]),
                (nb, nk, c.tasks.len()),
                h,
                &mut d,
                tile,
                &mut rect,
            )?;
            flight.push((up, d));
            launches += 1;
        }
        lines(gpu, layout, (&out, tile), &x, &mut v, n_pp)?;
    }
    for (_, _, flight) in ring.iter_mut().flatten() {
        for (up, held) in flight.drain(..) {
            #[allow(
                clippy::disallowed_methods,
                reason = "the prototype is no step: the last tiles' uploads land before their staging is freed"
            )]
            drop(up.sync()?);
            drop(held);
        }
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "the prototype is no step: the six vectors are read back once, at the end"
    )]
    let v_host = stream
        .download(budget.pinned::<f64>(0, 6 * n_pp), &v)?
        .sync()?;
    #[allow(
        clippy::disallowed_methods,
        reason = "the prototype is no step: the pair index's staging is freed after the loop"
    )]
    drop(up.sync()?);
    Ok(TwoElectron {
        gradient: fold(basis, &dp, &v_host),
        tiles: tiles.len(),
        launches,
        dropped,
    })
}

/// A tile's lines in `layout` onto `v` (the module's), `out` holding its
/// rectangles slot-major then direction, each `rows × cols` row-major:
/// column-major `cols × rows` at `cols`, so a line from the rows is a
/// transposed `gemv` and one from the columns a plain one.
fn lines(
    gpu: &GpuResources,
    layout: Layout,
    (out, tile): (&DeviceBuf<f64>, &Tile),
    x: &DeviceBuf<f64>,
    v: &mut DeviceBuf<f64>,
    n_pp: usize,
) -> Result<()> {
    let (r, c) = (tile.rows.len(), tile.cols.len());
    let rect = |j: usize| part(out, j * r * c, r * c);
    let (ri, ci) = (r as i32, c as i32);
    // The first column: slots m and n, onto v^m and v^n at the rows.
    for j in 0..6 {
        let mut y = part_mut(v, j * n_pp + tile.rows.start, r);
        let xc = part(x, tile.cols.start, c);
        gpu.gemv(OP_T, ci, ri, 1.0, &rect(j), ci, &xc, 1.0, &mut y)?;
    }
    if layout == Layout::Square || tile.diagonal() {
        return Ok(());
    }
    // The second: slots l and s, transposed, onto v^m and v^n at the
    // columns.
    for j in 0..6 {
        let mut y = part_mut(v, j * n_pp + tile.cols.start, c);
        let xr = part(x, tile.rows.start, r);
        gpu.gemv(OP_N, ci, ri, 1.0, &rect(6 + j), ci, &xr, 1.0, &mut y)?;
    }
    Ok(())
}

/// `data` in a device buffer, uploaded on `stream`.
fn upload(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> Result<DeviceBuf<f64>> {
    let mut h = budget.pinned::<f64>(0, data.len());
    h.copy_from_slice(data);
    let mut d = budget.device::<f64>(0, data.len());
    #[allow(
        clippy::disallowed_methods,
        reason = "the prototype is no step: an input lands before the loop"
    )]
    drop(stream.upload(&mut d, h)?.sync()?);
    Ok(d)
}

/// Each class's records on the device, formed by `mmd_records` from the
/// tables' host half.
fn device_records(
    budget: &Budget<'_>,
    stream: &Stream,
    basis: &BasisSet,
    tables: &PairTables,
) -> Result<Vec<DeviceBuf<f64>>> {
    let shells = basis.shells();
    let n_shell = shells.len();
    let n_prim: usize = shells.iter().map(|s| s.nprimitives() as usize).sum();
    let mut doubles = vec![0.0; shells_len(n_shell, n_prim)];
    let mut prim = 0;
    for (s, shell) in shells.iter().enumerate() {
        for p in shell.primitives() {
            doubles[prim] = p.exponent;
            doubles[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        let c = shell.center();
        for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
            doubles[centre_at(n_shell, n_prim, axis) + s] = x;
        }
    }
    let d_shells = upload(budget, stream, &doubles)?;
    let mut out = Vec::new();
    for (c, t) in tables.classes.iter().zip(&tables.records.tables) {
        let mut f64s = budget.device::<f64>(0, RECORD_F64_FIELDS * c.n_rec);
        let mut i32s = budget.device::<i32>(0, RECORD_I32_FIELDS * c.n_rec);
        let mut t_dev = budget.device::<i32>(0, t.len());
        let mut h = budget.pinned::<i32>(0, t.len());
        h.copy_from_slice(t);
        #[allow(
            clippy::disallowed_methods,
            reason = "the prototype is no step: the records land before the loop"
        )]
        drop(
            mmd_records(
                stream,
                (n_shell, n_prim),
                &d_shells,
                (c.n_pair, c.n_rec),
                h,
                &mut t_dev,
                &mut f64s,
                &mut i32s,
            )?
            .sync()?,
        );
        out.push(f64s);
    }
    Ok(out)
}
