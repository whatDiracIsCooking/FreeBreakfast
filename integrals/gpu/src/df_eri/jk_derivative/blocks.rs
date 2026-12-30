//! Launches the derivative three-centre blocks a derivative J/K walks.
//!
//! One aux atom's block of `ssxeri3` ([`derivative_block`]), the kept pairs
//! and launches that size it, and a run's walk over the aux atoms' blocks.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSliceMut, ForkStream, GpuResources, blas_extent, part_mut};
use fb_integrals_sys::{
    FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS, FB_THREE_CENTER_DERIVATIVE_CELL_TARGET,
    three_center_derivative_class, three_center_derivative_stack,
};

use crate::df_eri::gradient::{Carved, GpuRecords, ResidentScratch, aux_funcs, launches, records};
use crate::df_eri::layout::{Regions, scratch_layout_past};
use crate::df_eri::split::Split;
use crate::df_eri::{EriDims, for_each_pair};
use crate::records::{BraRecords, class_of};

/// The fields of one cell of `ssxeri3`.
pub(in crate::df_eri) const CELL_FIELDS: usize = FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS as usize;

/// The sub-cells one `ssxeri3` launch is cut toward, its launcher's.
const CELL_TARGET: usize = FB_THREE_CENTER_DERIVATIVE_CELL_TARGET as usize;

/// The launches' cells of one block as pinned spans, one per launch, each
/// at the next 64-byte boundary from region `at`'s start.
fn cell_spans(p: &Regions, at: usize, launches: &[(usize, i32, usize)]) -> Vec<Span<i32>> {
    let mut l = Layout::new();
    for &b in &p.0[..at] {
        let _ = l.span::<u8>(b);
    }
    launches
        .iter()
        .map(|&(_, _, n)| l.span(CELL_FIELDS * n))
        .collect()
}

/// A block's cells' pinned bytes, laid out as [`cell_spans`] lays them.
pub(in crate::df_eri) fn cell_bytes(launches: &[(usize, i32, usize)]) -> usize {
    let mut l = Layout::new();
    for &(_, _, n) in launches {
        let _ = l.span::<i32>(CELL_FIELDS * n);
    }
    l.bytes()
}

/// Each atom's shells and spherical functions in `basis`.
pub(in crate::df_eri) fn atom_blocks(basis: &BasisSet) -> Vec<(Range<usize>, Range<usize>)> {
    (0..basis.natoms())
        .map(|a| {
            let first = basis.atom_shell_offset(a) as usize;
            let shells = first..first + basis.atom_shell_count(a) as usize;
            let funcs = aux_funcs(basis, &shells);
            (shells, funcs)
        })
        .collect()
}

/// The aux records of `shells`' shells of momentum `lp`, one a primitive
/// (`upload_aux`'s records).
fn aux_work(aux: &BasisSet, shells: &Range<usize>, lp: i32) -> usize {
    (shells.clone().map(|s| &aux.shells()[s]))
        .filter(|sh| sh.angular_momentum() == lp)
        .map(|sh| sh.nprimitives() as usize)
        .sum()
}

/// Each class's bra records over its kept pairs, the work a launch's
/// [`Split`] is made over.
pub(in crate::df_eri) fn bra_work(kept: &[Vec<[i32; 4]>]) -> Vec<usize> {
    (kept.iter())
        .map(|ps| {
            ps.iter()
                .map(|p| usize::try_from(p[1] - p[0]).unwrap_or(0))
                .sum()
        })
        .collect()
}

/// What sizes a block's launches.
pub(in crate::df_eri) enum Sizing<'k> {
    /// A plan's, which has each class's pairs and records and not each
    /// pair's: a launch of `n_cell` cells at the most sub-cells it can be
    /// cut into, `n_cell + 4 T` and at most one a record product.
    Plan(&'k EriDims),
    /// A call's: the kept pairs, and each class's bra records over every
    /// kept pair ([`bra_work`]), which a launch over a subset of them is
    /// split by too, so that it is never more sub-cells than the whole.
    Kept(&'k [Vec<[i32; 4]>], &'k [usize]),
}

/// The launches of one aux atom's block `shells`, `(class, lp,
/// sub-cells)`, as [`derivative_block`] makes them at `sizing`.
fn sub_launches(
    aux: &BasisSet,
    sizing: &Sizing<'_>,
    shells: &Range<usize>,
) -> Vec<(usize, i32, usize)> {
    match *sizing {
        Sizing::Plan(d) => {
            let pairs: Vec<usize> = d.classes.iter().map(|c| c.n_pair).collect();
            (launches(aux, &pairs, shells).into_iter())
                .map(|(c, lp, n)| {
                    let work = d.classes[c].n_rec * aux_work(aux, shells, lp);
                    (c, lp, (n + 4 * CELL_TARGET).min(work))
                })
                .collect()
        }
        Sizing::Kept(kept, work) => {
            let pairs: Vec<usize> = kept.iter().map(Vec::len).collect();
            (launches(aux, &pairs, shells).into_iter())
                .map(|(c, lp, _)| {
                    let split = Split::over(work[c] * aux_work(aux, shells, lp), CELL_TARGET);
                    let n = (shells.clone())
                        .map(|s| &aux.shells()[s])
                        .filter(|sh| sh.angular_momentum() == lp)
                        .map(|sh| {
                            let na = sh.nprimitives() as usize;
                            (kept[c].iter())
                                .map(|p| split.count(usize::try_from(p[1] - p[0]).unwrap_or(0), na))
                                .sum::<usize>()
                        })
                        .sum();
                    (c, lp, n)
                })
                .collect()
        }
    }
}

/// The transform's records in `scratch`, which every call of the walk
/// reads.
///
/// The scratch's first call forms them on `gpu`'s stream, the screen at
/// `threshold` with them; `call` names the caller where another kind of
/// call carved the scratch.
pub(super) fn walk_records<'c, 's>(
    call: &str,
    d: &EriDims,
    basis: &BasisSet,
    aux: &BasisSet,
    threshold: f64,
    gpu: &GpuResources,
    scratch: &'c mut ResidentScratch<'s>,
) -> Result<&'c GpuRecords<'s>> {
    let (lease, past, carved) = scratch.parts(call, |c| matches!(c, Carved::Transform(_)));
    if matches!(carved, Carved::Nothing) {
        let at = scratch_layout_past(d, past);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, (basis, aux), threshold, gpu, lease, at)?;
        *carved = Carved::Transform(Box::new(GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        }));
    }
    let Carved::Transform(recs) = carved else {
        unreachable!("the scratch holds the records")
    };
    Ok(&**recs)
}

/// Each class's kept shell pairs as `ssxeri3`'s cells read them: the
/// pair's record range and its two shells' first spherical functions.
pub(in crate::df_eri) fn kept_pairs(
    d: &EriDims,
    basis: &BasisSet,
    bra: &BraRecords<'_>,
) -> Vec<Vec<[i32; 4]>> {
    let mut kept: Vec<Vec<[i32; 4]>> = d.classes.iter().map(|_| Vec::new()).collect();
    let mut seen: Vec<usize> = d.classes.iter().map(|_| 0).collect();
    for_each_pair(basis, |la, lb, bra_s, ket_s| {
        let cl = class_of(&d.classes, la, lb);
        let (k, first) = (seen[cl], bra.first_pair[cl]);
        seen[cl] += 1;
        if bra.kept[first + k] {
            #[expect(
                clippy::cast_possible_wrap,
                reason = "BraRecords::form's check: an AO's offset is below the basis's functions, an i32"
            )]
            let (off_a, off_b) = (
                basis.ao_offset_sphe(bra_s) as i32,
                basis.ao_offset_sphe(ket_s) as i32,
            );
            kept[cl].push([
                bra.prefix[first + cl + k],
                bra.prefix[first + cl + k + 1],
                off_a,
                off_b,
            ]);
        }
    });
    kept
}

/// The pairs of `kept` with a shell whose first function is among `rows`,
/// a run's orbital functions: all an aux atom outside the run reads of
/// its block ([`derivative_block`] at those rows).
pub(in crate::df_eri) fn kept_on(
    kept: &[Vec<[i32; 4]>],
    rows: &Range<usize>,
) -> Vec<Vec<[i32; 4]>> {
    let on = |f: i32| usize::try_from(f).is_ok_and(|f| rows.contains(&f));
    (kept.iter())
        .map(|k| k.iter().copied().filter(|p| on(p[2]) || on(p[3])).collect())
        .collect()
}

/// One aux atom's block of `ssxeri3`, `X = (∇_k m n|P)` for its `shells`
/// and functions `funcs` (`nb` of them), `3 n_ao² nb` at
/// `P + nb (n + n_ao (m + n_ao k))`, the derivative on m's centre, into
/// the head of `x`, held on orbital `rows` m: on `ring`'s stream behind
/// the GPU's work so far, those rows zeroed first so a dropped pair is
/// zero, one launch per class and aux momentum over `kept`'s pairs, the
/// largest kernel stack first, each
/// deep cell cut into sub-cells at its launch's [`Split`] over `work`
/// ([`Sizing::Kept`]), each launch's cells staged in `pinned` from
/// region `at` of `p` on ([`cell_spans`]) and through `cells_dev`; then
/// joined into the GPU's stream, every cell's host end free. `kept` holds
/// every pair with a shell on `rows`, and a cell adds into its `(m, n)` and
/// `(n, m)` slots alone, so `rows` of X, zeroed first, are whole; the rest
/// are not zeroed, hold what the cells added onto what the last block
/// left, and are never read. Every row, `0..n_ao`, with every kept pair,
/// is the whole block. `windowed` holds the rows alone instead: X is `3
/// rows.len() n_ao nb` at `P + nb (n + n_ao (m − rows.start + rows.len()
/// k))`, the kernel's row window, so a block over many more aux functions
/// fits the same room; `rows` must then cut no shell.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub(in crate::df_eri) fn derivative_block(
    gpu: &GpuResources,
    ring: &ForkStream,
    (d, aux, kept, work): (&EriDims, &BasisSet, &[Vec<[i32; 4]>], &[usize]),
    (bra, aux_dev, aux_rec, aux_sph): (&BraRecords<'_>, &DeviceScratch<'_, f64>, &[i32], &[i32]),
    (shells, funcs, rows, windowed): (&Range<usize>, &Range<usize>, Range<usize>, bool),
    (pinned, p, at): (&mut PinnedBuf<u8>, &Regions, usize),
    cells_dev: &mut impl DeviceSliceMut<i32>,
    x: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, nb, p0) = (d.n_ao, funcs.len(), funcs.start);
    let ls = sub_launches(aux, &Sizing::Kept(kept, work), shells);
    ring.fork_from(gpu.stream())?;
    let up = ring.stream();
    let (window, n_row) = if windowed {
        (rows.clone(), rows.len())
    } else {
        (0..n, n)
    };
    let mut xb = part_mut(x, 0, 3 * n_row * n * nb);
    if windowed || rows == (0..n) {
        up.zero(&mut xb)?;
    } else {
        for k in 0..3 {
            let at = nb * n * (rows.start + n * k);
            up.zero(&mut part_mut(&mut xb, at, nb * n * rows.len()))?;
        }
    }
    let spans = cell_spans(p, at, &ls);
    let mut order = (ls.iter().zip(spans))
        .map(|(&(cl, lp, n_cell), span)| {
            let class = &d.classes[cl];
            let stack = three_center_derivative_stack(up.physical(), (class.la, class.lb, lp))?;
            Ok((stack, (cl, lp, n_cell), span))
        })
        .collect::<Result<Vec<_>>>()?;
    order.sort_by_key(|&(stack, ..)| std::cmp::Reverse(stack));
    let mut flights = Vec::new();
    for (_, (cl, lp, n_cell), span) in order {
        let class = &d.classes[cl];
        let mut h = pinned.tenant(&span);
        let of_l: Vec<usize> = shells
            .clone()
            .filter(|&sh| aux.shells()[sh].angular_momentum() == lp)
            .collect();
        let split = Split::over(work[cl] * aux_work(aux, shells, lp), CELL_TARGET);
        let mut at = 0;
        for pair in &kept[cl] {
            for &sh in &of_l {
                for (b, a) in split.cut(pair[0]..pair[1], aux_rec[sh]..aux_rec[sh + 1]) {
                    let fields = [
                        b.start,
                        b.end,
                        a.start,
                        a.end,
                        pair[2],
                        pair[3],
                        aux_sph[sh] - blas_extent("p0", p0)?,
                    ];
                    for (f, v) in fields.into_iter().enumerate() {
                        h[f * n_cell + at] = v;
                    }
                    at += 1;
                }
            }
        }
        // INVARIANT: `sub_launches` counts each cell's `Split::cut` from
        // the same records (an aux shell's records are its primitives).
        debug_assert_eq!(at, n_cell, "the launch's sub-cells are its count");
        flights.push(three_center_derivative_class(
            up,
            (class.la, class.lb, lp),
            class.n_rec,
            &bra.rec_f[cl],
            d.n_aux_prim,
            aux_dev,
            n_cell,
            h,
            cells_dev,
            (n, nb, window.clone()),
            &mut xb,
        )?);
    }
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    // The cells' host ends are free once their uploads ran.
    for flight in flights {
        drop(ring_wait!(flight)?);
    }
    Ok(())
}

/// What sizes a derivative J/K besides its widths, [`block_sizes`]' three
/// by name.
#[derive(Clone, Copy)]
pub(super) struct BlockSizes {
    /// The largest aux atom's functions.
    pub(super) nb: usize,
    /// The largest launch's sub-cells.
    pub(super) cells: usize,
    /// The largest block's cell bytes.
    pub(super) h_cells: usize,
}

impl From<(usize, usize, usize)> for BlockSizes {
    fn from((nb, cells, h_cells): (usize, usize, usize)) -> Self {
        Self { nb, cells, h_cells }
    }
}

/// One block of a run's walk over the aux atoms.
pub(super) struct WalkBlock {
    /// The block's atom when it is in the run, which reads the block
    /// whole; `None` for atoms outside the run, joined.
    pub(super) own: Option<usize>,
    /// The block's aux shells.
    pub(super) shells: Range<usize>,
    /// The block's aux functions.
    pub(super) funcs: Range<usize>,
}

/// One run's walk over the aux atoms' blocks.
///
/// Each run atom's block whole, with its atom; and the atoms outside the
/// run in order, consecutive ones joined into one block (no atom) while it
/// holds at most `room.nb` functions and its launches over `kept`, the
/// run's pairs, split over `work` ([`Sizing::Kept`]), fit `room.cells`
/// sub-cells a launch and `room.h_cells` bytes a block: the room the call
/// sized for the largest atom's block, its X held on the run's rows alone
/// (the caller's `nb`, `n_ao / rows` times the largest atom's functions).
/// A block outside the run is read only on the run's rows, which are
/// linear in its aux functions, so a joined block is its atoms' blocks
/// side by side, launched once a class and aux momentum over the row
/// window.
pub(super) fn walk_blocks(
    aux: &BasisSet,
    blocks: &[(Range<usize>, Range<usize>)],
    run: &Range<usize>,
    kept: &[Vec<[i32; 4]>],
    work: &[usize],
    room: BlockSizes,
) -> Vec<WalkBlock> {
    let fits = |shells: &Range<usize>, funcs: usize| {
        let ls = sub_launches(aux, &Sizing::Kept(kept, work), shells);
        funcs <= room.nb && ls.iter().all(|l| l.2 <= room.cells) && cell_bytes(&ls) <= room.h_cells
    };
    let mut out: Vec<WalkBlock> = Vec::new();
    for (a, (shells, funcs)) in blocks.iter().enumerate() {
        if funcs.is_empty() {
            continue;
        }
        let own = run.contains(&a).then_some(a);
        if own.is_none()
            && let Some(last) = out.last_mut()
            && last.own.is_none()
        {
            let joined = last.shells.start..shells.end;
            if last.shells.end == shells.start
                && last.funcs.end == funcs.start
                && fits(&joined, last.funcs.len() + funcs.len())
            {
                last.shells = joined;
                last.funcs.end = funcs.end;
                continue;
            }
        }
        out.push(WalkBlock {
            own,
            shells: shells.clone(),
            funcs: funcs.clone(),
        });
    }
    out
}

/// What sizes a derivative J/K besides its widths: the largest aux atom's
/// functions, and the largest launch's sub-cells and block's cell bytes at
/// `sizing`.
pub(in crate::df_eri) fn block_sizes(aux: &BasisSet, sizing: &Sizing<'_>) -> (usize, usize, usize) {
    let (mut nb, mut cells, mut h_cells) = (0, 0, 0);
    for (shells, funcs) in atom_blocks(aux) {
        nb = nb.max(funcs.len());
        let ls = sub_launches(aux, sizing, &shells);
        cells = ls.iter().map(|l| l.2).fold(cells, usize::max);
        h_cells = h_cells.max(cell_bytes(&ls));
    }
    (nb, cells, h_cells)
}

#[cfg(test)]
mod tests {
    //! A run's walk over the aux atoms' blocks (host arithmetic, no
    //! device).
    #![expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "test sizes are literals"
    )]

    use super::*;

    /// Water in cc-pVDZ with cc-pVDZ-JKFIT, O then two H (70 and 23 aux
    /// functions): a run of O walks O's block whole and the two H joined
    /// (46 functions, within O's 70); a run of the first H walks O alone,
    /// the run atom, then the second H, nothing joined across the run
    /// atom; with room for 40 functions, or for no joined launch's cells
    /// on the device or in pinned memory, the two H stay apart. Every walk covers each aux function
    /// once, in order.
    #[test]
    fn a_runs_walk_joins_consecutive_atoms_outside_it_within_the_room() {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let place =
            |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
        let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
        let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
        let d = EriDims::count(&basis, Some(&aux));
        // Every pair kept, two records each, as `kept_pairs` lays them.
        let mut kept: Vec<Vec<[i32; 4]>> = d.classes.iter().map(|_| Vec::new()).collect();
        for_each_pair(&basis, |la, lb, bra_s, ket_s| {
            let k = &mut kept[class_of(&d.classes, la, lb)];
            let at = 2 * k.len() as i32;
            k.push([
                at,
                at + 2,
                basis.ao_offset_sphe(bra_s) as i32,
                basis.ao_offset_sphe(ket_s) as i32,
            ]);
        });
        let blocks = atom_blocks(&aux);
        let orbital: Vec<Range<usize>> = atom_blocks(&basis).into_iter().map(|b| b.1).collect();
        let walk = |run: Range<usize>, room: BlockSizes| {
            let rows = orbital[run.start].start..orbital[run.end - 1].end;
            let run_kept = kept_on(&kept, &rows);
            let w = walk_blocks(&aux, &blocks, &run, &run_kept, &bra_work(&kept), room);
            let funcs: Vec<usize> = w.iter().flat_map(|b| b.funcs.clone()).collect();
            assert_eq!(
                funcs,
                (0..d.n_aux).collect::<Vec<_>>(),
                "each function once"
            );
            w.into_iter()
                .map(|b| (b.own, b.funcs.len()))
                .collect::<Vec<_>>()
        };
        let sizes = BlockSizes::from(block_sizes(&aux, &Sizing::Kept(&kept, &bra_work(&kept))));
        assert_eq!(sizes.nb, 70, "O's block is the largest");
        assert_eq!(walk(0..1, sizes), [(Some(0), 70), (None, 46)]);
        assert_eq!(walk(1..2, sizes), [(None, 70), (Some(1), 23), (None, 23)]);
        let apart = [(Some(0), 70), (None, 23), (None, 23)];
        assert_eq!(walk(0..1, BlockSizes { nb: 40, ..sizes }), apart);
        assert_eq!(walk(0..1, BlockSizes { cells: 0, ..sizes }), apart);
        assert_eq!(
            walk(
                0..1,
                BlockSizes {
                    h_cells: 0,
                    ..sizes
                }
            ),
            apart
        );
    }
}
