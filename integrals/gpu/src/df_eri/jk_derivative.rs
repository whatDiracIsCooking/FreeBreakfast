//! The derivative J/K across a run of atoms: [`EriManager::jk_derivative`]
//! (and [`EriManager::jk_derivative_densities`], several densities over one
//! walk),
//! J^(x) and K^(x) at a fixed density given as factors over the fit, and its
//! plan's question, [`EriManager::jk_derivative_fits`]
//! (`docs/hessian.md`, "The passes", item 3).

use std::ops::Range;
use std::sync::PoisonError;

use contracts::{debug_requires, requires};
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Layout, LockId, ManagerId, PinnedBuf, PinnedTenant,
    Span, widest_in,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part,
    PartMut, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_integrals_sys::{
    FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS, FB_THREE_CENTER_DERIVATIVE_CELL_TARGET, gather_tables,
    packed_gather, three_center_derivative_class, three_center_derivative_stack,
};
use fb_recipes::Parity;

use super::fragments::broadcast;
use super::gradient::{Carved, GpuRecords, ResidentScratch, aux_funcs, launches, records};
use super::layout::{Regions, scratch_layout_past};
use super::manager::GpuState;
use super::pass::pair_columns;
use super::split::Split;
use super::transform_derivative::{Rider, metric, solve, w_block};
use super::{DEFAULT_MEM_PER_GPU, EriDims, EriManager, GPU0, for_each_pair};
use crate::records::{BraRecords, class_of};
use crate::stride;

/// The fields of one cell of `ssxeri3`.
pub(super) const CELL_FIELDS: usize = FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS as usize;
/// The sub-cells one `ssxeri3` launch is cut toward, its launcher's.
const CELL_TARGET: usize = FB_THREE_CENTER_DERIVATIVE_CELL_TARGET as usize;

/// The ERI buffer and its staging during a derivative J/K, at aux batches
/// of `rows` rows of B and runs of `atoms` atoms: the gather weights (the
/// J/K call's first region, written by the build), the gather tables, a
/// batch's packed rows and squares, its half-transformed rows `Rᵀ B_Q`
/// (then `Lᵀ B_Q`); D, d, the fitted half-transformed pairs, `c` over R
/// then, with two factors, over L (`n_aux × n_ao cols` in all), the
/// run's `u^x − M^x d` (`n_aux × 3 s`); the run's four AO stacks (J's and
/// K's halves, K, and `Σ_Q B_Q (L⁻¹ g)_Q`); one aux atom's X and its
/// per-function transpose (then a run atom's rows of it), its rows of Z in
/// two orders and the one over a run atom's rows of L, its packed rows of c
/// and of `M¹ c` (then of a run atom's rows of X times L); and
/// the cells of the largest launch; and on a GPU past gpu0 its copy of the
/// factors. Pinned: the tables, the packed rows, a block's cells, and the
/// host end of what crosses between the GPUs (`max(n_ao², n_ao cols,
/// n_aux, 3 s n_aux)`: D, a factor, G, and a GPU's partial sums a piece at
/// a time). `cols` is a block's columns of the factors in all, `b` or
/// `2 b`, which sizes every region a factor's columns do. With `lefts`
/// left factors a block ([`EriManager::jk_derivative_first_order`]), R
/// folded into K's right side, `cols` is R's `k`: Z's three regions are
/// `n_ao × k` a function where the derivative J/K's are `n_ao²`, K's half
/// is empty, and the output region (K's) holds `K R`, then V, one
/// `n_ao × k` matrix a coordinate and left factor.
struct DerivativeLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    half: usize,
    dm: Vec<usize>,
    dv: Vec<usize>,
    cf: Vec<usize>,
    g: usize,
    jh: usize,
    kh: usize,
    ko: usize,
    jp: usize,
    x: usize,
    e: usize,
    zb: usize,
    zv: usize,
    za: usize,
    cfb: usize,
    fm: usize,
    cells: usize,
    cc: usize,
    h_tables: usize,
    h_packed: usize,
    h_cells: usize,
    h_x: usize,
}

/// The layout at `rows` rows of B a batch and `atoms` atoms a run, with
/// factors of `cols` columns in all and, for the first-order call,
/// `lefts` left factors a block (`None` for the derivative J/K), `dens`
/// densities a group ([`EriManager::jk_derivative_densities`], 1 for every
/// other call), the largest aux atom `nb` functions, the largest launch
/// `cells` cells and a block's cells `h_cells` bytes. Each density of a
/// group has its own D, d and c, a region each, in turn; G and the four
/// AO stacks hold the group's side by side, a density's `3 s` columns or
/// slabs after the last's.
fn derivative_layout(
    d: &EriDims,
    (rows, atoms, cols, nb, lefts): (usize, usize, usize, usize, Option<usize>),
    dens: usize,
    (cells, h_cells): (usize, usize),
) -> DerivativeLayout {
    let (n, n2, n_col, q) = (d.n_ao, d.n_ao * d.n_ao, d.n_col, d.n_aux);
    let (no, stack) = (n * cols, 3 * atoms * n2 * dens);
    // K's right side's width, K's half and its output: n_ao and a stack
    // each, or R's k folded in, no half and a run's K R a left factor.
    let (nr, kh, ko) = lefts.map_or((n, stack, stack), |m| (cols, 0, m * 3 * atoms * no));
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let weights = r.add::<f64>(n_col);
    let tables = r.add::<i32>(2 * n_col);
    let staging = r.add::<f64>(rows * n_col);
    let squares = r.add::<f64>(rows * n2);
    let half = r.add::<f64>(rows * no);
    let (mut dm, mut dv, mut cf) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..dens {
        dm.push(r.add::<f64>(n2));
        dv.push(r.add::<f64>(q));
        cf.push(r.add::<f64>(q * no));
    }
    DerivativeLayout {
        weights,
        tables,
        staging,
        squares,
        half,
        dm,
        dv,
        cf,
        g: r.add::<f64>(q * 3 * atoms * dens),
        jh: r.add::<f64>(stack),
        kh: r.add::<f64>(kh),
        ko: r.add::<f64>(ko),
        jp: r.add::<f64>(stack),
        x: r.add::<f64>(3 * n2 * nb),
        e: r.add::<f64>(n2 * nb),
        zb: r.add::<f64>(nb * n * nr),
        zv: r.add::<f64>(nb * n * nr),
        za: r.add::<f64>(nb * n * nr),
        cfb: r.add::<f64>(nb * no),
        fm: r.add::<f64>(nb * no),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        cc: r.add::<f64>(no),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>(crossing(d, (atoms, cols, dens))),
        r,
        p,
    }
}

/// The elements of the host end of what crosses between the GPUs at runs
/// of `atoms` atoms, factors of `cols` columns and groups of `dens`
/// densities: D, a factor or a run's G whole, and every partial sum a
/// piece of it at a time, so at least `n_aux` (one column of c).
fn crossing(d: &EriDims, (atoms, cols, dens): (usize, usize, usize)) -> usize {
    let (n, q) = (d.n_ao, d.n_aux);
    (n * n).max(n * cols).max(q).max(3 * atoms * q * dens)
}

/// The regions of the fitted derivative transform's c between blocks of
/// `(n_left, n_right)` orbitals when it rides a derivative J/K
/// ([`EriManager::jk_derivative_and_transform`]): `l`'s regions through c,
/// the run's D, d and c, then the transform's c, over what the run's own
/// tenants past c are carved from once its metric term is done.
fn rider_regions(
    l: &DerivativeLayout,
    d: &EriDims,
    (n_left, n_right): (usize, usize),
) -> (Regions, usize) {
    let mut r = Regions(l.r.0[..=l.cf[l.cf.len() - 1]].to_vec());
    let at = r.add::<f64>(d.n_aux * n_left * n_right);
    (r, at)
}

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
pub(super) fn cell_bytes(launches: &[(usize, i32, usize)]) -> usize {
    let mut l = Layout::new();
    for &(_, _, n) in launches {
        let _ = l.span::<i32>(CELL_FIELDS * n);
    }
    l.bytes()
}

/// Each atom's shells and spherical functions in `basis`.
pub(super) fn atom_blocks(basis: &BasisSet) -> Vec<(Range<usize>, Range<usize>)> {
    (0..basis.natoms())
        .map(|a| {
            let first = basis.atom_shell_offset(a) as usize;
            let shells = first..first + basis.atom_shell_count(a) as usize;
            let funcs = aux_funcs(basis, &shells);
            (shells, funcs)
        })
        .collect()
}

/// One pass over a GPU's `share` of B's rows, `rows` a batch: each batch's
/// squares `B_Q`, its rows among the share's first `on_card` (the GPU's
/// resident ones) gathered where they lie in `resident` and the rest
/// uploaded from `b`, the host copy, first, on `ring`'s stream through the
/// J/K call's gather; then `f(gpu, first row, rows, squares)` on the GPU's
/// stream, the ring stream joined into it behind the gather and forked
/// from it behind `f`. The pass stages in regions of the caller's layout,
/// `r` of the ERI buffer and `p` of its pinned staging: the gather weights
/// (the J/K call's first region, written by the build), the gather tables,
/// a batch's packed rows and its squares; the tables' and the packed rows'
/// host ends.
#[expect(
    clippy::too_many_arguments,
    reason = "the pass's inputs and its regions spelled out"
)]
pub(super) fn walk_b(
    (d, basis, b, rows): (&EriDims, &BasisSet, &[f64], usize),
    (share, on_card): (Range<usize>, usize),
    gpu: &GpuResources,
    ring: &ForkStream,
    (buf, pinned, resident): (&mut DeviceBuf<u8>, &mut PinnedBuf<u8>, &DeviceBuf<f64>),
    (r, [weights, tables, staging, squares]): (&Regions, [usize; 4]),
    (p, [h_tables, h_packed]): (&Regions, [usize; 2]),
    mut f: impl FnMut(&GpuResources, usize, usize, Part<'_, f64>) -> Status,
) -> Status {
    let (n, n_col) = (d.n_ao, d.n_col);
    let n2 = n * n;
    let up = ring.stream();
    let weights = buf.tenant(&r.span::<f64>(weights, n_col));
    let mut staging = buf.tenant(&r.span::<f64>(staging, rows * n_col));
    let mut squares = buf.tenant(&r.span::<f64>(squares, rows * n2));
    let t_dev = buf.tenant(&r.span::<i32>(tables, 2 * n_col));
    // The gather tables, checked and uploaded on the ring stream behind
    // the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let mut h_t = pinned.tenant(&p.span::<i32>(h_tables, 2 * n_col));
    pair_columns(d, basis, |col, m, nn, _| {
        h_t[col] = m;
        h_t[n_col + col] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut h_packed = Some(pinned.tenant(&p.span::<f64>(h_packed, rows * n_col)));
    for cut in chunk_ranges(share.start..share.end, rows) {
        let (p0, r) = (cut.start, cut.len());
        let here = (share.start + on_card).saturating_sub(p0).min(r);
        if here > 0 {
            packed_gather(
                &gather,
                here,
                &weights,
                &part(resident, n_col * (p0 - share.start), n_col * here),
                &mut part_mut(&mut squares, 0, here * n2),
            )?;
        }
        let (from, len) = (p0 + here, (r - here) * n_col);
        let packed_up = if len > 0 {
            let mut packed = h_packed.take().expect("the packed rows' host end is home");
            packed[..len].copy_from_slice(&b[n_col * from..][..len]);
            let packed_up = up.upload(&mut part_mut(&mut staging, 0, len), packed)?;
            packed_gather(
                &gather,
                r - here,
                &weights,
                &part(&staging, 0, len),
                &mut part_mut(&mut squares, here * n2, (r - here) * n2),
            )?;
            Some(packed_up)
        } else {
            None
        };
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        f(gpu, p0, r, part(&squares, 0, r * n2))?;
        // The next batch's upload and gather behind the compute.
        ring.fork_from(gpu.stream())?;
        if let Some(packed_up) = packed_up {
            h_packed = Some(ring_wait!(packed_up)?);
        }
    }
    drop(gather);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// `len` elements at `at` of region `region` of every GPU's ERI buffer
/// summed onto gpu0's, on the host in GPU order: each GPU's piece down on
/// its first ring stream, forked from its stream behind the work that
/// wrote it, into its host end of what crosses, region `h_x` of `p`; each
/// added into gpu0's, and the sum up into gpu0's piece, every copy waited
/// for. `gpu0s` is gpu0's tenant of the region, which the caller holds;
/// every other GPU's is carved here, at region `region` of `r`.
pub(super) fn sum_onto_gpu0(
    gpus: &[&mut GpuResources],
    state: &mut [GpuState],
    (r, p, h_x): (&Regions, &Regions, usize),
    (region, at, len): (usize, usize, usize),
    gpu0s: &mut DeviceTenant<f64>,
) -> Status {
    let mut sum: Option<PinnedTenant<f64>> = None;
    for (gpu, st) in gpus.iter().zip(state.iter_mut()) {
        let ring = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let theirs = (gpu.gpu() != GPU0).then(|| st.buf.tenant(&r.span::<f64>(region, at + len)));
        let piece = part(theirs.as_ref().unwrap_or(gpu0s), at, len);
        let h = st.pinned.tenant(&p.span::<f64>(h_x, len));
        let h = ring_wait!(ring.stream().download(h, &piece)?)?;
        match &mut sum {
            None => sum = Some(h),
            Some(sum) => sum.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x),
        }
    }
    let sum = sum.expect("at least one GPU");
    drop(ring_wait!(
        state[GPU0].ring[0]
            .stream()
            .upload(&mut part_mut(gpu0s, at, len), sum)?
    )?);
    Ok(())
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
pub(super) fn bra_work(kept: &[Vec<[i32; 4]>]) -> Vec<usize> {
    (kept.iter())
        .map(|ps| {
            ps.iter()
                .map(|p| usize::try_from(p[1] - p[0]).unwrap_or(0))
                .sum()
        })
        .collect()
}

/// What sizes a block's launches.
pub(super) enum Sizing<'k> {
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

/// Each class's kept shell pairs as `ssxeri3`'s cells read them: the
/// pair's record range and its two shells' first spherical functions.
pub(super) fn kept_pairs(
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
pub(super) fn kept_on(kept: &[Vec<[i32; 4]>], rows: &Range<usize>) -> Vec<Vec<[i32; 4]>> {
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
#[expect(clippy::too_many_arguments, reason = "the block's inputs spelled out")]
pub(super) fn derivative_block(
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
        .collect::<fb_core::error_handling::Result<Vec<_>>>()?;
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

/// One run's walk over the aux atoms' blocks, `(atom, shells, funcs)`:
/// each run atom's block whole, with its atom; and the atoms outside the
/// run in order, consecutive ones joined into one block (no atom) while it
/// holds at most `nb` functions and its launches over `kept`, the run's
/// pairs, split over `work` ([`Sizing::Kept`]), fit `cells` sub-cells a
/// launch and `h_cells` bytes a block: the room the call sized for the
/// largest atom's block, its X held on the run's rows alone (the caller's
/// `nb`, `n_ao / rows` times the largest atom's functions). A block outside
/// the run is read only on the run's rows, which are linear in its aux
/// functions, so a joined block is its atoms' blocks side by side, launched
/// once a class and aux momentum over the row window.
fn walk_blocks(
    aux: &BasisSet,
    blocks: &[(Range<usize>, Range<usize>)],
    run: &Range<usize>,
    (kept, work): (&[Vec<[i32; 4]>], &[usize]),
    (nb, cells, h_cells): (usize, usize, usize),
) -> Vec<(Option<usize>, Range<usize>, Range<usize>)> {
    let fits = |shells: &Range<usize>, funcs: usize| {
        let ls = sub_launches(aux, &Sizing::Kept(kept, work), shells);
        funcs <= nb && ls.iter().all(|l| l.2 <= cells) && cell_bytes(&ls) <= h_cells
    };
    let mut out: Vec<(Option<usize>, Range<usize>, Range<usize>)> = Vec::new();
    for (a, (shells, funcs)) in blocks.iter().enumerate() {
        if funcs.is_empty() {
            continue;
        }
        if run.contains(&a) {
            out.push((Some(a), shells.clone(), funcs.clone()));
            continue;
        }
        if let Some((None, s, f)) = out.last_mut() {
            let joined = s.start..shells.end;
            if s.end == shells.start && f.end == funcs.start && fits(&joined, f.len() + funcs.len())
            {
                *s = joined;
                f.end = funcs.end;
                continue;
            }
        }
        out.push((None, shells.clone(), funcs.clone()));
    }
    out
}

/// What sizes a derivative J/K besides its widths: the largest aux atom's
/// functions, and the largest launch's sub-cells and block's cell bytes at
/// `sizing`.
pub(super) fn block_sizes(aux: &BasisSet, sizing: &Sizing<'_>) -> (usize, usize, usize) {
    let (mut nb, mut cells, mut h_cells) = (0, 0, 0);
    for (shells, funcs) in atom_blocks(aux) {
        nb = nb.max(funcs.len());
        let ls = sub_launches(aux, sizing, &shells);
        cells = ls.iter().map(|l| l.2).fold(cells, usize::max);
        h_cells = h_cells.max(cell_bytes(&ls));
    }
    (nb, cells, h_cells)
}

/// Whether a derivative J/K at `rows` rows a batch, `atoms` atoms a run
/// and `dens` densities a group, factors of `cols` columns and `lefts`
/// left factors a block (as [`derivative_layout`] takes them), fits an ERI
/// buffer of `buf` bytes and a pinned staging of `pinned`, and every BLAS
/// and kernel extent is an i32.
fn run_fits(
    d: &EriDims,
    (cols, lefts, sizes): (usize, Option<usize>, (usize, usize, usize)),
    (buf, pinned): (usize, usize),
    (rows, atoms, dens): (usize, usize, usize),
) -> bool {
    let (nb, cells, h_cells) = sizes;
    let (n2, max) = (d.n_ao * d.n_ao, i32::MAX as usize);
    let l = derivative_layout(d, (rows, atoms, cols, nb, lefts), dens, (cells, h_cells));
    // K's output: a group's stacks, or a run's K R a left factor.
    let ko = lefts.map_or(3 * atoms * n2 * dens, |m| 3 * atoms * d.n_ao * cols * m);
    let extents = [
        3 * n2 * nb,
        d.n_aux * d.n_ao * cols,
        ko,
        3 * atoms * d.n_aux * dens,
        rows * n2,
        rows * d.n_col,
    ];
    extents.iter().all(|&e| e <= max) && l.r.bytes() <= buf && l.p.bytes() <= pinned
}

/// The call's fit of one block of the factors' columns, `L` and `R` on
/// gpu0 at `kb` columns each: on several GPUs the block's factors to the
/// others through the host, R alone or R then L side by side, gathered
/// first into gpu0's own region of the copies; then every GPU's pass over
/// its share of B's rows, `Rᵀ B_Q` and with two factors `Lᵀ B_Q`
/// transposed into its rows of c, and with `gamma` `γ_Q = B_Q · D` into
/// its rows of d, the rest zero; summed onto gpu0 on the host in GPU
/// order, c a run of whole columns at a time; then on gpu0 `c = L⁻ᵀ c`
/// and with `gamma` `d = L⁻ᵀ γ` (L here the metric's factor, `l_fac`).
/// `dm`, `dv` and `cf` are gpu0's tenants of D, d and c, density `i`'s
/// of its group, whose regions every other GPU carves its own at, and
/// `per_run` the call's run, which sizes the host end of what crosses.
#[expect(clippy::type_complexity, reason = "the pass's reads and the shares")]
#[expect(
    clippy::too_many_lines,
    reason = "one block's fit across the GPUs: every stage waits on the streams the last one forked"
)]
fn fit_block(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    (l, reads, shares): (
        &DerivativeLayout,
        (&EriDims, &BasisSet, &[f64], usize),
        &[(Range<usize>, usize)],
    ),
    l_fac: &DeviceBuf<f64>,
    (left, right, kb): (Part<'_, f64>, Option<Part<'_, f64>>, usize),
    (gamma, per_run, i): (bool, usize, usize),
    [dm, dv, cf]: [&mut DeviceTenant<f64>; 3],
) -> Status {
    let (d, rows) = (reads.0, reads.3);
    let (n, q) = (d.n_ao, d.n_aux);
    let two = right.is_some();
    let (no, n2) = (n * kb, n * n);
    let nc = if two { 2 * no } else { no };
    let (ni, qi, oi, noi, n2i) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("kb", kb)?,
        blas_extent("no", no)?,
        blas_extent("n2", n2)?,
    );
    let several = gpus.len() > 1;
    let rf = right.unwrap_or(left);
    // Every ring stream forked behind its GPU's work so far, which may
    // still read the last block's copies.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    if several {
        let to_c = l.r.span(l.cc, nc);
        if two {
            let mut both = state[GPU0].buf.tenant(&l.r.span::<f64>(l.cc, nc));
            let up = gpus[GPU0].stream();
            up.copy_device(&mut part_mut(&mut both, 0, no), &rf)?;
            up.copy_device(&mut part_mut(&mut both, no, no), &left)?;
            state[GPU0].ring[0].fork_from(up)?;
            broadcast(state, &part(&both, 0, nc), &to_c, &l.p.span(l.h_x, nc))?;
        } else {
            broadcast(state, &left, &to_c, &l.p.span(l.h_x, no))?;
        }
    }
    let mut theirs: Vec<[DeviceTenant<f64>; 3]> = (state.iter_mut().skip(1))
        .map(|st| {
            let mut tenant = |at: usize, len: usize| st.buf.tenant(&l.r.span::<f64>(at, len));
            [
                tenant(l.dm[i], n2),
                tenant(l.dv[i], q),
                tenant(l.cf[i], q * nc),
            ]
        })
        .collect();
    let ins = std::iter::once([&mut *dm, &mut *dv, &mut *cf])
        .chain(theirs.iter_mut().map(|[a, b, c]| [a, b, c]));
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(shares)
        .zip(ins)
        .collect();
    fan_out(work, |(((gpu, st), share), [dm, dv, cf])| {
        let ring = &st.ring[0];
        let buf = &mut st.buf;
        let mut tenant = |at: usize, len: usize| buf.tenant(&l.r.span::<f64>(at, len));
        let (mut half, cc) = (tenant(l.half, rows * no), tenant(l.cc, nc));
        let dm: &DeviceTenant<f64> = dm;
        // Each factor whose pairs are fitted, and where its pairs lie
        // in c: R's at the head, L's past them.
        let (r_f, l_f) = if gpu.gpu() == GPU0 {
            (rf, left)
        } else {
            (part(&cc, 0, no), part(&cc, if two { no } else { 0 }, no))
        };
        let both = [(r_f, 0), (l_f, q * no)];
        let fitted = &both[..if two { 2 } else { 1 }];
        if gamma {
            gpu.stream().zero(dv)?;
        }
        gpu.stream().zero(cf)?;
        walk_b(
            reads,
            share.clone(),
            gpu,
            ring,
            (&mut st.buf, &mut st.pinned, &st.resident),
            (&l.r, [l.weights, l.tables, l.staging, l.squares]),
            (&l.p, [l.h_tables, l.h_packed]),
            |gpu, p0, r, sq| {
                let ri = blas_extent("r", r)?;
                if gamma {
                    gpu.gemv(
                        OP_T,
                        n2i,
                        ri,
                        1.0,
                        &sq,
                        n2i,
                        dm,
                        0.0,
                        &mut part_mut(&mut *dv, p0, r),
                    )?;
                }
                // Fᵀ B_Q for each fitted factor F, o × n at
                // (i + o s) + n o Q, then into its c's rows at
                // P + n_aux (i + o s).
                for &(f, at) in fitted {
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        oi,
                        ni,
                        ni,
                        1.0,
                        &f,
                        ni,
                        0,
                        &sq,
                        ni,
                        i64::from(n2i),
                        0.0,
                        &mut part_mut(&mut half, 0, r * no),
                        oi,
                        i64::from(noi),
                        ri,
                    )?;
                    let hb = part(&half, 0, r * no);
                    gpu.geam(
                        OP_T,
                        OP_T,
                        ri,
                        noi,
                        1.0,
                        &hb,
                        noi,
                        0.0,
                        &hb,
                        noi,
                        &mut part_mut(&mut *cf, at + p0, q * no - p0),
                        qi,
                    )?;
                }
                Ok(())
            },
        )
    })?;
    drop(theirs);
    let (side, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    if several {
        if gamma {
            sum_onto_gpu0(gpus, state, (&l.r, &l.p, l.h_x), (l.dv[i], 0, q), dv)?;
        }
        let step = crossing(d, (per_run, nc / n, 1)) / q;
        for c0 in (0..nc).step_by(step) {
            let len = q * step.min(nc - c0);
            sum_onto_gpu0(gpus, state, (&l.r, &l.p, l.h_x), (l.cf[i], q * c0, len), cf)?;
        }
    }
    if gamma {
        fb_recipes::trsm(
            gpus[GPU0], side, lower, OP_T, non_unit, qi, 1, 1.0, l_fac, qi, dv, qi,
        )?;
    }
    fb_recipes::trsm(
        gpus[GPU0],
        side,
        lower,
        OP_T,
        non_unit,
        qi,
        blas_extent("nc", nc)?,
        1.0,
        l_fac,
        qi,
        cf,
        qi,
    )
}

/// What one aux block's X adds to a run's terms at one left factor `c`
/// (`n_ao × o`) against R's fitted pairs `cf` (`c_R`, `n_aux × o n_ao` at
/// `P + n_aux (j + o n)`), through `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on
/// A] X_nm + [P on A] (X_mn + X_nm)`: K's `Σ_j T^x_Lj c_Rjᵀ` into `kh`,
/// every run coordinate's `n_ao²` slab; with `coulomb`, `(d, jh)`, the
/// half `Σ_P d_P ([P on A] X − [m on A] X)` of `T^x d` into `jh`; with
/// `fit`, `(D, g)`, `u^x`'s rows into `g` (`n_aux` a coordinate). `own`
/// is the block's atom when it is in the run, which reads the block
/// whole, and X's rows are `(r0, n_row)` (every row of a run atom's
/// block, the run's alone of a block outside it, [`walk_blocks`]). `e`,
/// `zb`, `zv`, `za`, `cfb` and `fm` are the layout's regions of those
/// names, the block's scratch.
///
/// `nr` is K's right side's width: `n_ao` for K's own `n_ao²` slabs, or
/// R's `k` with R folded in ([`EriManager::jk_derivative_first_order`]):
/// `cf` then holds `c_R R` (`n_aux × o k` at `P + n_aux (i + o j)`), every
/// term is the same gemm with `k` columns where it had `n_ao`, and `kh`'s
/// slabs are `n_ao × k`, `K R`, coordinate `xl` at `n_ao k xl`. J's half
/// stays `n_ao²` a coordinate.
#[expect(
    clippy::too_many_arguments,
    reason = "the block's inputs and its regions spelled out"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the block's three kinds of term, step for step"
)]
fn contract_block(
    gpu: &GpuResources,
    (d, orbital, run, nb_max): (&EriDims, &[Range<usize>], &Range<usize>, usize),
    (own, funcs, (r0, n_row)): (Option<usize>, &Range<usize>, (usize, usize)),
    (x, cf, c, (o, nr)): (
        &DeviceTenant<f64>,
        &DeviceTenant<f64>,
        Part<'_, f64>,
        (usize, usize),
    ),
    [e, zb, zv, za, cfb, fm]: [&mut DeviceTenant<f64>; 6],
    kh: &mut impl DeviceSliceMut<f64>,
    mut coulomb: Option<(Part<'_, f64>, PartMut<'_, f64>)>,
    mut fit: Option<(Part<'_, f64>, PartMut<'_, f64>)>,
) -> Status {
    let (n, q) = (d.n_ao, d.n_aux);
    let (n2, no, nnr, onr) = (n * n, n * o, n * nr, o * nr);
    let (ni, qi, n2i, oi, nri) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("n2", n2)?,
        blas_extent("o", o)?,
        blas_extent("nr", nr)?,
    );
    let (p0, nb) = (funcs.start, funcs.len());
    let nbi = blas_extent("nb", nb)?;
    let cb = part(cf, p0, q * onr - p0);
    if let Some(block_atom) = own {
        // Zb_P,ln = Σ_i c_P,in C_li at p + nb (l + n n'), and Zv
        // the same at l + n (p + nb n').
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            nbi,
            ni,
            oi,
            1.0,
            &cb,
            qi,
            i64::from(qi) * i64::from(oi),
            &c,
            ni,
            0,
            0.0,
            &mut *zb,
            nbi,
            i64::from(nbi) * i64::from(ni),
            nri,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            ni,
            nbi,
            oi,
            1.0,
            &c,
            ni,
            0,
            &cb,
            qi,
            i64::from(qi) * i64::from(oi),
            0.0,
            &mut *zv,
            ni,
            i64::from(ni) * i64::from(nbi),
            nri,
        )?;
        for k in 0..3 {
            let xk = part(x, k * n2 * nb, n2 * nb);
            // E, X[k] transposed: at r + n c + n² p it is
            // X[k][c][r][p], the derivative on the column's centre.
            fb_recipes::transpose(gpu, (nb, n2, 1), &xk, &mut part_mut(&mut *e, 0, n2 * nb))?;
            let ek = part(e, 0, n2 * nb);
            // [P on A]: the block's own atom, in the run.
            {
                let xl = 3 * (block_atom - run.start) + k;
                let (at, atk) = (xl * n2, xl * nnr);
                if let Some((dv, jh)) = coulomb.as_mut() {
                    gpu.gemv(
                        OP_T,
                        nbi,
                        n2i,
                        1.0,
                        &xk,
                        nbi,
                        &part(&*dv, p0, nb),
                        1.0,
                        &mut part_mut(&mut *jh, at, n2),
                    )?;
                }
                if let Some((dm, g)) = fit.as_mut() {
                    gpu.gemv(
                        OP_N,
                        nbi,
                        n2i,
                        2.0,
                        &xk,
                        nbi,
                        &*dm,
                        1.0,
                        &mut part_mut(&mut *g, p0 + q * xl, nb),
                    )?;
                }
                let nbi_ni = blas_extent("nb * n", nb * n)?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    nri,
                    nbi_ni,
                    1.0,
                    &xk,
                    nbi_ni,
                    &*zb,
                    nbi_ni,
                    1.0,
                    &mut part_mut(&mut *kh, atk, nnr),
                    ni,
                )?;
                let ni_nbi = blas_extent("n * nb", n * nb)?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    nri,
                    ni_nbi,
                    1.0,
                    &ek,
                    ni,
                    &*zv,
                    ni_nbi,
                    1.0,
                    &mut part_mut(&mut *kh, atk, nnr),
                    ni,
                )?;
            }
        }
    }
    // [m on A]: every run atom's orbital rows of X; K's
    // through Y_m,(P,i) = Σ_l X_ml,P C_li at
    // p + nc (i + o (m − m0)), then −Σ_(P,i) Y c_P,in
    // against B's rows of c packed, at p + nc (i + o n'),
    // the block's functions `nc` at a time, at most the
    // largest atom's, which the packed rows' room holds.
    for cut in chunk_ranges(0..nb, nb_max) {
        let (c0, nc) = (cut.start, cut.len());
        let nci = blas_extent("nc", nc)?;
        let cc = part(cf, p0 + c0, q * onr - p0 - c0);
        let onri = blas_extent("onr", onr)?;
        gpu.stream().copy_2d(&mut *cfb, nci, &cc, qi, nci, onri)?;
        for k in 0..3 {
            for a in run.clone() {
                let ma = &orbital[a];
                let w = ma.len();
                if w == 0 {
                    continue;
                }
                let (m0, wi) = (ma.start, blas_extent("w", w)?);
                let xl = 3 * (a - run.start) + k;
                let (at, atk) = (xl * n2, xl * nnr);
                let at_x = nb * (k * n_row * n + n * (m0 - r0)) + c0;
                let xa = part(x, at_x, nb * n * w - c0);
                if let Some((dv, jh)) = coulomb.as_mut() {
                    let ni_wi = blas_extent("n * w", n * w)?;
                    gpu.gemv(
                        OP_T,
                        nci,
                        ni_wi,
                        -1.0,
                        &xa,
                        nbi,
                        &part(&*dv, p0 + c0, nc),
                        1.0,
                        &mut part_mut(&mut *jh, at + n * m0, n * w),
                    )?;
                }
                if let Some((dm, g)) = fit.as_mut() {
                    gpu.gemv(
                        OP_N,
                        nci,
                        blas_extent("n * w", n * w)?,
                        -2.0,
                        &xa,
                        nbi,
                        &part(&*dm, n * m0, n * w),
                        1.0,
                        &mut part_mut(&mut *g, p0 + c0 + q * xl, nc),
                    )?;
                }
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    nci,
                    oi,
                    ni,
                    1.0,
                    &xa,
                    nbi,
                    i64::from(nbi) * i64::from(ni),
                    &c,
                    ni,
                    0,
                    0.0,
                    &mut *fm,
                    nci,
                    i64::from(nci) * i64::from(oi),
                    wi,
                )?;
                let nci_oi = blas_extent("nc * o", nc * o)?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wi,
                    nri,
                    nci_oi,
                    -1.0,
                    &part(fm, 0, nc * o * w),
                    nci_oi,
                    &*cfb,
                    nci_oi,
                    1.0,
                    &mut part_mut(&mut *kh, atk + m0, nnr - m0),
                    ni,
                )?;
            }
        }
    }
    // [l on A]: every run atom's K term over l on A alone,
    // `−Σ_(l on A, P) X_lm,P Z_P,ln`, by one gemm of
    // contraction `w nb`: Za_(l,P),n = Σ_i C_li c_P,in over
    // A's rows l, at (l − m0) + w (p + nb n'), once for the
    // three k, and X[k]'s rows on A transposed into E, at
    // m + n ((l − m0) + w p).
    for a in run.clone() {
        let ma = &orbital[a];
        let w = ma.len();
        if w == 0 {
            continue;
        }
        let (m0, wi) = (ma.start, blas_extent("w", w)?);
        let wb = blas_extent("w * nb", w * nb)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            wi,
            nbi,
            oi,
            1.0,
            &part(&c, m0, no - m0),
            ni,
            0,
            &cb,
            qi,
            i64::from(qi) * i64::from(oi),
            0.0,
            &mut *za,
            wi,
            i64::from(wb),
            nri,
        )?;
        for k in 0..3 {
            let atk = (3 * (a - run.start) + k) * nnr;
            let xa = part(x, nb * (k * n_row * n + n * (m0 - r0)), nb * n * w);
            fb_recipes::transpose(
                gpu,
                (nb, n * w, 1),
                &xa,
                &mut part_mut(&mut *e, 0, n * w * nb),
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                nri,
                wb,
                -1.0,
                &part(e, 0, n * w * nb),
                ni,
                &part(za, 0, w * nb * nr),
                wb,
                1.0,
                &mut part_mut(&mut *kh, atk, nnr),
                ni,
            )?;
        }
    }
    Ok(())
}

/// The ERI buffer and its staging during [`EriManager::three_center_walk`]
/// at blocks of `lefts` left factors and `stores` stores and chunks of
/// `chunk` aux functions, factors of `k` columns, the largest aux atom `nb`
/// functions: the gather weights' region (the J/K call's first, written by
/// the build and left as it is); one aux atom's X and the cells of its
/// largest launch; the block's left factors transposed, `k lefts × n_ao`;
/// ones, `n_ao`, then the `k × k` identity; U, `X_k R` an orbital row at a
/// time on the chunk; V, `X_k L` each left factor on the chunk; the
/// block's stores transposed on the chunk's aux rows and Y, `S Rᵀ`; Z,
/// `S U`; and the rows h, `lefts × stores` an orbital row, a coordinate's
/// axis each. Pinned: a block's cells and the constants' host end.
struct WalkLayout {
    r: Regions,
    p: Regions,
    x: usize,
    cells: usize,
    lr: usize,
    consts: usize,
    u: usize,
    v: usize,
    st: usize,
    y: usize,
    z: usize,
    h: usize,
    h_cells: usize,
    h_consts: usize,
}

/// The layout at blocks of `lefts` left factors and `stores` stores and
/// chunks of `chunk` aux functions, factors of `k` columns, the largest aux
/// atom `nb` functions, the largest launch `cells` cells and a block's
/// cells `h_cells` bytes.
fn walk_layout(
    d: &EriDims,
    (k, lefts, stores, chunk): (usize, usize, usize, usize),
    (nb, cells, h_cells): (usize, usize, usize),
) -> WalkLayout {
    let (n, kk) = (d.n_ao, k * k);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    // The gather weights: the build wrote them, and they stay.
    let _ = r.add::<f64>(d.n_col);
    WalkLayout {
        x: r.add::<f64>(3 * n * n * nb),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        lr: r.add::<f64>(k * lefts * n),
        consts: r.add::<f64>(n + kk),
        u: r.add::<f64>(k * chunk * n),
        v: r.add::<f64>(k * chunk * lefts * n),
        st: r.add::<f64>(kk * chunk * stores),
        y: r.add::<f64>(k * chunk * stores * n),
        z: r.add::<f64>(k * n * stores),
        h: r.add::<f64>(3 * lefts * stores * n),
        h_cells: p.add::<u8>(h_cells),
        h_consts: p.add::<f64>(n + kk),
        r,
        p,
    }
}

/// One store's elements, `k² n_aux`, at a right factor of `len` elements
/// (`k` columns of `n_ao`); 1 for no column.
fn walk_store(d: &EriDims, len: usize) -> usize {
    let k = len / d.n_ao.max(1);
    (k * k * d.n_aux).max(1)
}

/// Whether [`EriManager::three_center_walk`] at blocks of `lefts` left
/// factors and `stores` stores and chunks of `chunk` aux functions, factors
/// of `k` columns, fits an ERI buffer of `buf` bytes and a pinned staging
/// of `pinned`, and every BLAS and kernel extent is an i32.
fn walk_fits(
    d: &EriDims,
    (k, sizes): (usize, (usize, usize, usize)),
    (buf, pinned): (usize, usize),
    (lefts, stores, chunk): (usize, usize, usize),
) -> bool {
    let (n, nb) = (d.n_ao, sizes.0);
    let l = walk_layout(d, (k, lefts, stores, chunk), sizes);
    let extents = [
        3 * n * n * nb,
        k * chunk * lefts * n,
        k * chunk * stores * n,
        k * n * stores,
        3 * lefts * stores * n,
    ];
    extents.iter().all(|&e| e <= i32::MAX as usize) && l.r.bytes() <= buf && l.p.bytes() <= pinned
}

impl EriManager {
    /// The `(device, pinned)` bytes of a [`Self::jk_derivative`] run of
    /// `atoms` atoms at aux batches of one row, at blocks of `cols` of the
    /// factors' columns in all (`b` for one factor taken `b` columns a
    /// block, `2 b` for two; `k` or `2 k` for factors of `k` columns
    /// whole) and every shell pair of `dims` kept: what a plan that calls
    /// it hands [`Self::new`] as its `least`, so the ERI buffer and its
    /// staging hold such a run. One atom at one column a factor, `cols` 1
    /// or 2, is the least a call can run; a plan that must not pay a walk
    /// a block (the SCF's, `n_occ` whole) asks for its columns whole. It
    /// holds the run on any number of GPUs: with room for a copy of the
    /// block's factors and for the host end of what crosses between them.
    #[must_use]
    pub fn jk_derivative_least(
        dims: &EriDims,
        aux: &BasisSet,
        cols: usize,
        atoms: usize,
    ) -> (usize, usize) {
        Self::jk_derivative_densities_least(dims, aux, cols, atoms, 1)
    }

    /// [`Self::jk_derivative_least`] at a group of `densities` densities
    /// ([`Self::jk_derivative_densities`]): the bytes of a run of `atoms`
    /// atoms at blocks of `cols` columns for each of them, whose plan hands
    /// it [`Self::new`] as its `least` so the call walks them in one group.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let one = EriManager::jk_derivative_least(&dims, &aux, 2, 1);
    /// let three = EriManager::jk_derivative_densities_least(&dims, &aux, 2, 1, 3);
    /// assert_eq!(EriManager::jk_derivative_densities_least(&dims, &aux, 2, 1, 1), one);
    /// assert!(three.0 > one.0);
    /// ```
    #[must_use]
    pub fn jk_derivative_densities_least(
        dims: &EriDims,
        aux: &BasisSet,
        cols: usize,
        atoms: usize,
        densities: usize,
    ) -> (usize, usize) {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        let l = derivative_layout(
            dims,
            (1, atoms, cols, nb, None),
            densities,
            (cells, h_cells),
        );
        (l.r.bytes(), l.p.bytes())
    }

    /// Whether [`Self::jk_derivative`] holds a run of one atom within
    /// `mem_per_gpu` (unset, [`DEFAULT_MEM_PER_GPU`]) at blocks of `cols`
    /// of the factors' columns in all, as [`Self::jk_derivative_least`]
    /// counts them,
    /// with [`Self::jk_derivative_least`] at one atom or more
    /// handed to [`Self::new`]: the plan's question, the same on any
    /// number of GPUs (`_n_gpus`). It is `false` where an extent of the
    /// run passes the kernels' or the BLAS calls' 32-bit indices. A caller's
    /// `mem_budget` that is given `false` refuses the plan, as the call
    /// would after everything before it had run.
    #[must_use]
    pub fn jk_derivative_fits(
        dims: &EriDims,
        aux: &BasisSet,
        mem_per_gpu: Option<u64>,
        cols: usize,
        _n_gpus: usize,
    ) -> bool {
        let (device, pinned) = Self::jk_derivative_least(dims, aux, cols, 1);
        device as u64 <= mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU)
            && run_fits(
                dims,
                (cols, None, block_sizes(aux, &Sizing::Plan(dims))),
                (device, pinned),
                (1, 1, 1),
            )
    }

    /// The two-electron half of the skeleton Fock derivative over the fit,
    /// at a fixed symmetric density given as two factors, `D = 2 L Rᵀ`,
    /// for each nuclear coordinate `x = 3 A + k` of the atoms `atoms`, a
    /// run of them at a time: the derivatives of `J_mn = Σ (mn|ls) D_ls`
    /// and `K_mn = Σ (ml|ns) D_ls` over the fit
    /// `(mn|ls) = Σ (mn|P) M⁻¹_PQ (Q|ls)`, the integrals' and the metric's
    /// (the notes' section rhf-df, `docs/hessian.md`, "The passes"):
    ///
    /// ```text
    /// J^(x) = T^x d + T M⁻¹ (u^x − M^x d)
    /// K^(x) = 2 Σ_j (T^x_Lj c_Rjᵀ + c_Lj T^x_Rjᵀ − c_Lj M^x c_Rjᵀ)
    /// ```
    ///
    /// with `T = (mn|P)`, `M = (P|Q) = L Lᵀ`, `u = Tᵀ vec D`, `d = M⁻¹ u`,
    /// `(T_Lj)_mP = Σ_l (ml|P) L_lj` and the fitted pairs `c_Lj = T_Lj M⁻¹`,
    /// R's alike. `factors` is `(L, R, k)`, each `n_ao × k` column-major on
    /// gpu0, R `None` for `R = L`: the SCF's `D = 2 C Cᵀ` is `(C, None,
    /// n_occ)`, and a symmetric P in the MO basis is `L = C`, `R = ½ C P`
    /// over every orbital.
    ///
    /// **`L Rᵀ` must be symmetric.** The second and third sums are taken as
    /// the first's and the metric term's transposes, only R's pairs meet
    /// the walk's derivative integrals, and the fit reads D's packed pairs,
    /// so a pair whose `L Rᵀ` is not symmetric gives neither J^(x) nor
    /// K^(x) of `D` nor of its symmetric part (off by about their own size
    /// on a skew water). Nothing checks it: it is a property of the
    /// factors on the device. A non-symmetric pair `(X, X̃)`, a rotation's
    /// `(C, C K)` among them, is passed as its symmetric part `D = X X̃ᵀ +
    /// X̃ Xᵀ` at `2 k` columns, `L = ½ [X₊ X₋]` and `R = ½ [X₊ −X₋]` with
    /// `X± = X ± X̃`, which is one call's walk where the polarization
    /// `¼ (G[2 X₊ X₊ᵀ] − G[2 X₋ X₋ᵀ])` of one-factor calls is two.
    /// L's fitted pairs are formed for the metric term alone, so two
    /// factors hold twice the pairs one does (`n_aux n_ao k` each). `m1`
    /// is `M¹`
    /// on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of P at
    /// `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`). `scratch` holds the call's records on
    /// gpu0, the same as [`Self::transform_derivative`]'s
    /// ([`Self::transform_derivative_scratch`] gives their bytes), formed
    /// by the first call made with it and read by every later one, of
    /// either kind: the other GPUs read their ERI buffers alone. It
    /// takes no lock: the GPU guards and the manager's come in `held`, as
    /// for [`Self::build_jk`]; `dims` and `bases` are the ones the manager
    /// was made and built for.
    ///
    /// **A run at a time.** The atoms of `atoms` are taken in runs of at
    /// most `most` from its first, and of as many as the ERI buffer holds;
    /// a step that walks the molecule a batch of atoms at a time calls it
    /// once a batch, with the batch's atoms. Each run's two stacks,
    /// `3 s` spherical `n_ao²` matrices each of J^(x) and K^(x), coordinate
    /// `3 (A − first) + k` the `n_ao²` slab at that index, live in the ERI
    /// buffer, and `carry` is handed them on gpu0 with the run's atoms:
    /// whatever it keeps of them it carries out before it returns, for the
    /// next run writes them again. Nothing is held for every coordinate.
    /// The ERI buffer holds a run of `s` atoms when the manager was made
    /// with [`Self::jk_derivative_least`] at `s` and the factors' columns
    /// as its `least`.
    ///
    /// **A block of columns at a time.** `D = 2 Σ_j L_j R_jᵀ` and K's sums
    /// run over the factors' columns j, so a run takes them in blocks of
    /// `b` columns of each factor, its K terms added block by block and
    /// its J terms and G in the first; c holds a block's fitted pairs,
    /// `n_aux n_ao b` a factor, not every column's. The widths are the
    /// widest block the buffer holds at a run of one atom, at most `k`,
    /// then the widest run beside it, at most `most`, then the widest aux
    /// batch beside both, so a buffer that holds the factors whole takes
    /// them in one block, fitted once a call, as it did before blocks.
    ///
    /// **Every GPU.** The fit's `γ` and `Rᵀ B_Q` (and `Lᵀ B_Q`), and
    /// `T M⁻¹ (u^x − M^x d)`, are sums over B's rows, so every GPU
    /// contracts its share of them, the J/K call's, its resident rows where
    /// they lie (a GPU's are its own once the host copy is given back) and
    /// the rest from the host copy, and the partial sums are summed onto
    /// gpu0 on the host in GPU order. D and the factors, and each run's G,
    /// cross from gpu0 through the host. The walk over the aux atoms, the
    /// solves and `carry` run on
    /// gpu0, whose scratch holds the records. A run on one GPU is the same
    /// arithmetic, but for the order of the sums over the GPUs.
    ///
    /// **Its stages** are scopes of the caller's step
    /// (`docs/diagnostics.md`, "Scopes"), each ended as a stage: `fit`,
    /// step 1 over every GPU's stream; `walk`, gpu0's alone, a block's
    /// metric terms and its walk over the aux atoms, and each run's trsm;
    /// `sums`, each run's `Σ_Q B_Q G_Q` over every GPU's stream and its sum
    /// onto gpu0. What is left of the call is the slabs' symmetrization and
    /// `carry`.
    ///
    /// # The steps
    ///
    /// 1. **The fit, once a block.** The records formed on gpu0 by the
    ///    scratch's first call (the gradient pass's), `D = 2 L Rᵀ`; then
    ///    every GPU's pass over its share of B's rows, its resident rows
    ///    where they lie (made whole there first on several GPUs if no J/K
    ///    call has: "The host copy", on [`EriManager`]) and the rest from
    ///    the host copy, through the J/K call's gather: `γ_Q = B_Q · D`,
    ///    and `Rᵀ B_Q` and with two factors `Lᵀ B_Q`, transposed into c's
    ///    rows; summed onto gpu0, then `d = L⁻ᵀ γ` and `c = L⁻ᵀ c` (L
    ///    here the metric's factor). γ is fitted in the call's first fit
    ///    alone, and c once a call when the columns are one block, else
    ///    once a block of each run, before that block's walk.
    /// 2. **Each run** walks every aux atom B: `ssxeri3`'s block
    ///    `X = (∇_k m n|P)` for B's functions, and from it, by
    ///    `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on A] X_nm + [P on A] (X_mn +
    ///    X_nm)`, each run atom's terms of `T^x d`, `u^x` and K's
    ///    `T^x_Lj c_Rjᵀ`: `[P on A]` by gemms against B's rows of
    ///    `Z_P,ln = Σ_j L_lj c_RP,jn`, `[m on A]` through A's rows of X times
    ///    L, then against B's rows of R's c, and `[l on A]` against Z over
    ///    A's rows of L. Then `−M^x d` and K's metric term from `M¹` and
    ///    both factors' c,
    ///    `G = L⁻¹ (u^x − M^x d)` by one trsm, and
    ///    `T M⁻¹ (u^x − M^x d) = Σ_Q B_Q G_Q` by every GPU's second pass over
    ///    its rows, summed onto gpu0; each slab is symmetrized.
    ///
    /// **The cost.** A run builds and contracts only what it reads, so the
    /// walk's work summed over the runs is fixed however the atoms are
    /// split. B's whole block, Z in two orders and X transposed are formed
    /// once, in the run that holds B's atom (`[P on A]`, about
    /// `12 n_ao³ n_aux + 4 n_ao² k n_aux` flops in all). Each other run
    /// launches B's cells only over the shell pairs with a shell on one of
    /// its atoms, and zeroes only its atoms' rows of X: summed over the
    /// runs that is each pair's cells twice, once for each shell's atom,
    /// and each block's whole once, about three walks' cells at one atom a
    /// run against one at a run of every atom. A launch of a few cells
    /// takes about as long as a full one (one thread a cell, and a heavy
    /// class's thread is the launch's time), so a run's cost is its
    /// launches: the aux atoms outside the run are walked as consecutive
    /// ones joined, as many as one block's room holds (the largest aux
    /// atom's functions, and its launches' cells), each joined block
    /// launched once a class and aux momentum. A run atom A's
    /// `[m on A]` and `[l on A]` K terms contract over A's own rows of X
    /// (`12 n_ao² k n_aux` and about `6 n_ao³ n_aux` flops over every
    /// coordinate). A run also repeats the pass over B's rows for
    /// `Σ_Q B_Q G_Q`, B's rows of c packed for each aux atom, and the
    /// trsm (`docs/measured/hessian.md`, "The atom batch's width"). Columns in `m`
    /// blocks repeat a run's walk, its `ssxeri3` launches and X's
    /// transposes, and the fit over B's rows, `m` times; the K terms'
    /// flops are the same in all.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped, as
    /// the gradient pass's do, and the rows of X a run reads are zeroed
    /// before its launches, so a dropped pair is zero in T^x as it is in B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when
    /// no run of one atom fits the ERI buffer:
    /// raise `[eri] mem_per_gpu`. [`Self::jk_derivative_fits`] asks the
    /// same of a plan. Whatever `carry` returns.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(
        le!(1, factors.2)
            && le!(factors.2, dims.n_ao)
            && eq!(factors.0.len(), dims.n_ao * factors.2)
            && eq!(
                factors.1.map_or(factors.0.len(), |r| r.len()),
                dims.n_ao * factors.2
            ),
        "L and R are n_ao × k, k at least 1 and at most n_ao"
    )]
    #[debug_requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[debug_requires(le!(1, most), "a run holds an atom at the least")]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.1.is_some()), 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.1.is_some()), 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn jk_derivative(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (Part<'_, f64>, Option<Part<'_, f64>>, usize),
        m1: Part<'_, f64>,
        most: usize,
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>, Part<'_, f64>) -> Status,
    ) -> Status {
        #[expect(clippy::type_complexity, reason = "no rider: its carry's type")]
        let alone: Option<
            &mut Rider<'_, fn(&GpuResources, Range<usize>, Part<'_, f64>) -> Status>,
        > = None;
        self.jk_walk(
            (dims, bases),
            held,
            scratch,
            atoms,
            (&[(factors.0, factors.1)], factors.2, m1, most),
            |gpu, run, _, j, k| carry(gpu, run, j, k),
            alone,
        )
    }

    /// [`Self::jk_derivative`] at several densities over one walk: J^(x)
    /// and K^(x) of each `D_i = 2 L_i R_iᵀ`, each with its own fit and its
    /// fit's response, where one call a density walks the derivative
    /// integrals once each. `densities` are the factors `(L_i, R_i)` on
    /// gpu0, each as that call takes them, and `k` their columns: every
    /// density at the same `k`, and every R given or none. Everything else
    /// is that call's.
    ///
    /// **A group at a time.** The densities are taken in groups of as many
    /// as the ERI buffer holds beside a run of one atom at the call's block
    /// of columns, the widths chosen block, group, run, then batch. Each
    /// group is fitted (D, d and c a density, each density's own) and its
    /// runs walked as that call walks them, and `carry` is handed on gpu0 a
    /// run's atoms, the group's densities (indices into `densities`) and
    /// their two stacks side by side: density `i`'s `3 s` slabs after
    /// density `i − 1`'s, coordinate `3 (A − first) + k` of density `i` at
    /// `n_ao² (3 s (i − group start) + 3 (A − first) + k)`. Whatever it
    /// keeps it carries out before it returns, for the next run writes
    /// them again.
    ///
    /// **The cost.** A run builds each aux block's `ssxeri3` X once a block
    /// of columns and contracts it with every density of the group, so the
    /// walk's launches are one density's at a group of any size; the
    /// contractions, the fits and the metric terms are each density's own.
    /// The run's trsm and its pass over B's rows for `Σ_Q B_Q G_Q` take the
    /// group's G side by side, one solve and one gemm a batch over all its
    /// columns. Each density's stacks are one call's but for the order of
    /// the sums where the widths differ (a narrower run or batch beside the
    /// group's room) and the length of the gemm over B's rows.
    ///
    /// The ERI buffer holds a group of one when the manager was made with
    /// [`Self::jk_derivative_least`] at the densities' columns, and a group
    /// of every density with [`Self::jk_derivative_densities_least`] at
    /// their count.
    ///
    /// # Errors
    /// [`Self::jk_derivative`]'s.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::type_complexity, reason = "the densities' factors")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(lt!(0, factors.0.len()), "at least one density")]
    #[debug_requires(
        le!(1, factors.1)
            && le!(factors.1, dims.n_ao)
            && factors.0.iter().all(|(l, r)| {
                l.len() == dims.n_ao * factors.1
                    && r.map_or(l.len(), |r| r.len()) == l.len()
                    && r.is_some() == factors.0[0].1.is_some()
            }),
        "each L and R is n_ao × k, k at least 1 and at most n_ao, and every R given or none"
    )]
    #[debug_requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[debug_requires(le!(1, most), "a run holds an atom at the least")]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.0[0].1.is_some()), 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.0[0].1.is_some()), 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn jk_derivative_densities(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (&[(Part<'_, f64>, Option<Part<'_, f64>>)], usize),
        m1: Part<'_, f64>,
        most: usize,
        carry: impl FnMut(
            &GpuResources,
            Range<usize>,
            Range<usize>,
            Part<'_, f64>,
            Part<'_, f64>,
        ) -> Status,
    ) -> Status {
        #[expect(clippy::type_complexity, reason = "no rider: its carry's type")]
        let alone: Option<
            &mut Rider<'_, fn(&GpuResources, Range<usize>, Part<'_, f64>) -> Status>,
        > = None;
        self.jk_walk(
            (dims, bases),
            held,
            scratch,
            atoms,
            (factors.0, factors.1, m1, most),
            carry,
            alone,
        )
    }

    /// [`Self::jk_derivative`] and [`Self::transform_derivative`] over one
    /// walk: the derivative J/K at `factors` and the fitted derivative of
    /// B's block between `left` and `right` for the same atoms, each aux
    /// atom's `ssxeri3` block X built once a run and read by both, where
    /// the two calls build it twice. `b` is the caller's B over the two
    /// blocks on gpu0, laid out as [`Self::transform`]'s slab: the
    /// transform's `c = L⁻ᵀ B` is fitted from it, where
    /// [`Self::transform_derivative`] passes over B's rows for it. What
    /// each writes and hands its carry, `carry` the run's two stacks and
    /// `carry_b` the run's blocks of `slab` (`3 most` blocks of
    /// `n_aux n_left n_right`), is the call's
    /// alone, but for the order of the sums in the transform's walk (X's
    /// blocks are the derivative J/K's, the aux atoms outside a run joined),
    /// and the runs are the derivative J/K's, at most `most` atoms. The
    /// ERI buffer holds a run when the manager was made with
    /// [`Self::jk_derivative_and_transform_least`] as its `least`.
    ///
    /// **Its stages** are the derivative J/K's, and the transform's: each
    /// run's `b fit` (c from `b`, on gpu0, once a run) and `b metric`
    /// first, then in the walk's first block of columns each aux
    /// block's `X` and `W`, and the run's `b solve` and `b carry` after its
    /// `carry`.
    ///
    /// **Memory.** The transform's c and its metric term take the region
    /// past the derivative J/K's D, d and c before the run's own tenants
    /// are carved there, and its W reads X where it lies and takes Z's
    /// region as its scratch: no aux block is held for a second reader,
    /// and the ERI buffer takes the larger of the derivative J/K's run and
    /// the regions through that c.
    ///
    /// # Errors
    /// Either call's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::type_complexity, reason = "the factors, M¹ and the run")]
    #[requires(
        le!(1, n_left) && le!(n_left, dims.n_ao) && eq!(left.len(), dims.n_ao * n_left),
        "the left block is n_ao × n_left, n_left at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_right) && le!(n_right, dims.n_ao) && eq!(right.len(), dims.n_ao * n_right),
        "the right block is n_ao × n_right, n_right at least 1 and at most n_ao"
    )]
    #[requires(
        eq!(Some(b.len()), dims.n_aux.checked_mul(n_left * n_right)),
        "B over the blocks is n_aux × n_left × n_right"
    )]
    #[requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[requires(
        le!(1, most) && le!(most, bases.0.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[requires(
        fits_i32!((3 * most).checked_mul(n_left * n_right)),
        "a run's columns, 3 most n_left n_right, are a 32-bit extent"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            (3 * most * dims.n_aux).checked_mul(n_left * n_right)
        ),
        "the slab is 3 most blocks of n_aux × n_left × n_right"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(
        le!(1, factors.2)
            && le!(factors.2, dims.n_ao)
            && eq!(factors.0.len(), dims.n_ao * factors.2)
            && eq!(
                factors.1.map_or(factors.0.len(), |r| r.len()),
                dims.n_ao * factors.2
            ),
        "L and R are n_ao × k, k at least 1 and at most n_ao"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::jk_derivative_and_transform_least(
                dims,
                bases.1,
                1 + usize::from(factors.1.is_some()),
                (n_left, n_right),
            )
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::jk_derivative_and_transform_least(
                dims,
                bases.1,
                1 + usize::from(factors.1.is_some()),
                (n_left, n_right),
            )
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn jk_derivative_and_transform(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (factors, m1, most): (
            (Part<'_, f64>, Option<Part<'_, f64>>, usize),
            Part<'_, f64>,
            usize,
        ),
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>, Part<'_, f64>) -> Status,
        ((left, n_left), (right, n_right)): ((Part<'_, f64>, usize), (Part<'_, f64>, usize)),
        b: Part<'_, f64>,
        slab: &mut impl DeviceSliceMut<f64>,
        carry_b: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let len = slab.len();
        let mut rider = Rider {
            left: (left, n_left),
            right: (right, n_right),
            b,
            slab: part_mut(slab, 0, len),
            carry: carry_b,
        };
        self.jk_walk(
            (dims, bases),
            held,
            scratch,
            atoms,
            (&[(factors.0, factors.1)], factors.2, m1, most),
            |gpu, run, _, j, k| carry(gpu, run, j, k),
            Some(&mut rider),
        )
    }

    /// The `(device, pinned)` bytes of a
    /// [`Self::jk_derivative_and_transform`] run of one atom at aux batches
    /// of one row, one column a factor (`cols` 1 or 2, as
    /// [`Self::jk_derivative_least`] counts them), between blocks of
    /// `(n_left, n_right)` orbitals, every shell pair of `dims` kept: what
    /// a plan that calls it hands [`Self::new`] as its `least`. It is the
    /// derivative J/K's least, or the transform's c past that run's D, d
    /// and c where that is the more.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // The active density's two factors; oxygen's fourteen orbitals
    /// // against four active ones.
    /// let both = EriManager::jk_derivative_and_transform_least(&dims, &aux, 2, (14, 4));
    /// let jk = EriManager::jk_derivative_least(&dims, &aux, 2, 1);
    /// assert!(both.0 >= jk.0 && both.1 == jk.1);
    /// ```
    #[must_use]
    pub fn jk_derivative_and_transform_least(
        dims: &EriDims,
        aux: &BasisSet,
        cols: usize,
        blocks: (usize, usize),
    ) -> (usize, usize) {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        let l = derivative_layout(dims, (1, 1, cols, nb, None), 1, (cells, h_cells));
        let (r, _) = rider_regions(&l, dims, blocks);
        (l.r.bytes().max(r.bytes()), l.p.bytes())
    }

    /// [`Self::jk_derivative_densities`], [`Self::jk_derivative`] at one
    /// density, and with `rider` (one density alone) the fitted derivative
    /// transform on its walk ([`Self::jk_derivative_and_transform`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, step for step")]
    #[expect(clippy::type_complexity, reason = "the densities, M¹ and the run")]
    #[track_caller]
    pub(super) fn jk_walk<F>(
        &self,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (densities, k, m1, most): (
            &[(Part<'_, f64>, Option<Part<'_, f64>>)],
            usize,
            Part<'_, f64>,
            usize,
        ),
        mut carry: impl FnMut(
            &GpuResources,
            Range<usize>,
            Range<usize>,
            Part<'_, f64>,
            Part<'_, f64>,
        ) -> Status,
        mut rider: Option<&mut Rider<'_, F>>,
    ) -> Status
    where
        F: FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let m = densities.len();
        // INVARIANT: the rider is jk_derivative_and_transform's, which hands
        // one density.
        debug_assert!(rider.is_none() || m == 1, "the rider rides one density");
        // A block's columns in all: R's pairs, then with two factors L's.
        let two = densities[0].1.is_some();
        let in_all = |kb: usize| if two { 2 * kb } else { kb };
        let (n, q) = (d.n_ao, d.n_aux);
        let n2 = n * n;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let several = n_gpus > 1;
        self.b.fill(&mut state)?;
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let b: &[f64] = &host;
        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones, whole on it once filled; the rest are in
        // the host copy.
        let shares: Vec<(Range<usize>, usize)> = (0..n_gpus)
            .map(|g| (self.b.share(g, n_gpus), self.b.resident[g]))
            .collect();
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read: every ring stream forked
        // behind that work before it writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        // The records, formed on gpu0's stream in the caller's scratch by
        // the first call, the screen with them: the transform's records,
        // which either call's scratch holds.
        let (lease, past, carved) =
            scratch.parts("jk_derivative", |c| matches!(c, Carved::Transform(_)));
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(d, past);
            let (bra, (aux_dev, aux_rec, aux_sph)) =
                records(d, bases, self.threshold, gpus[GPU0], lease, at)?;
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
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = &**recs;
        let kept = kept_pairs(d, basis, bra);
        let bra_recs = bra_work(&kept);

        // The widths: the widest block of columns at a run of one atom and
        // one density a group, the widest group beside it, the widest run
        // beside both, then the widest batch beside all three.
        let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        // With the rider, its c too, past the run's D, d and c.
        let ride = rider.as_ref().map(|t| (t.left.1, t.right.1));
        let fits = |rows: usize, s: usize, kb: usize, gn: usize| {
            run_fits(d, (in_all(kb), None, sizes), room, (rows, s, gn))
                && ride.is_none_or(|blocks| {
                    let l = derivative_layout(d, (rows, s, in_all(kb), sizes.0, None), gn, (0, 0));
                    rider_regions(&l, d, blocks).0.bytes() <= room.0
                })
        };
        if !fits(1, 1, 1, 1) {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no derivative J/K run of one atom at one column a factor fits \
                 the ERI buffer; raise it, and make the manager with \
                 EriManager::jk_derivative_least (EriManager::jk_derivative_fits asks the same of \
                 a plan)",
            ));
        }
        let kb = widest_in(1, k, |kb| fits(1, 1, kb, 1)).unwrap_or(1);
        let group = widest_in(1, m, |gn| fits(1, 1, kb, gn)).unwrap_or(1);
        let per_run = widest_in(1, most.min(atoms.len()), |s| fits(1, s, kb, group)).unwrap_or(1);
        let rows = widest_in(1, self.jk_width.max(1), |r| fits(r, per_run, kb, group)).unwrap_or(1);
        let cols = in_all(kb);
        let l = derivative_layout(
            d,
            (rows, per_run, cols, sizes.0, None),
            group,
            (sizes.1, sizes.2),
        );
        let ride = ride.map(|blocks| (rider_regions(&l, d, blocks), blocks));
        let reads = (d, basis, b, rows);
        let (side, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
        let (ni, qi, n2i) = (
            blas_extent("n", n)?,
            blas_extent("q", q)?,
            blas_extent("n2", n2)?,
        );
        let l_fac = &self.l[GPU0];
        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();

        for slice in chunk_ranges(0..m, group) {
            let (g0, gn) = (slice.start, slice.len());
            let dens = &densities[g0..g0 + gn];
            // gpu0's tenants of each density's D, d and c, the group's; a
            // run carves the rest, past the rider's fit. Every other GPU
            // carves its own of the passes over B's rows, at the same
            // spans, for the pass alone.
            let buf0 = &mut state[GPU0].buf;
            let mut fitting: Vec<[DeviceTenant<f64>; 3]> = (0..gn)
                .map(|i| {
                    let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
                    [
                        tenant(l.dm[i], n2),
                        tenant(l.dv[i], q),
                        tenant(l.cf[i], q * n * cols),
                    ]
                })
                .collect();

            // 1. Each D = 2 L Rᵀ on gpu0 over every column, and on several
            //    GPUs to the others through the host.
            for (i, ((left, right), [dm, ..])) in dens.iter().zip(&mut fitting).enumerate() {
                gpus[GPU0].gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    blas_extent("k", k)?,
                    2.0,
                    left,
                    ni,
                    &right.unwrap_or(*left),
                    ni,
                    0.0,
                    dm,
                    ni,
                )?;
                if several {
                    state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
                    let to_dm = l.r.span(l.dm[i], n2);
                    broadcast(&mut state, &part(dm, 0, n2), &to_dm, &l.p.span(l.h_x, n2))?;
                }
            }

            // The block whose pairs c holds: one block is fitted once a
            // group.
            let mut fitted: Option<usize> = None;
            let mut first = atoms.start;
            while first < atoms.end {
                let run = first..(first + per_run).min(atoms.end);
                let s = run.len();
                // A density's stacks and G's columns in the group's.
                let (slab, gs) = (3 * s * n2, 3 * s * q);
                let gsi = blas_extent("gn * 3 * s", gn * 3 * s)?;
                // The run's orbital rows, and the kept pairs with a shell
                // on them: all an aux atom outside the run reads of X.
                let rows = orbital[run.start].start..orbital[run.end - 1].end;
                let run_kept = kept_on(&kept, &rows);
                // The rider's c = L⁻ᵀ B from the caller's B, and its metric
                // term, first in the run: c's region is the run's own past
                // the call's c, carved below once they are done.
                if let (Some(t), Some(((tr, cf_t), widths))) = (rider.as_deref_mut(), &ride) {
                    let lr = widths.0 * widths.1;
                    let mut c = state[GPU0].buf.tenant(&tr.span::<f64>(*cf_t, q * lr));
                    let stage = scope!("b fit");
                    let gpu = &*gpus[GPU0];
                    gpu.stream().copy_device(&mut c, &t.b)?;
                    fb_recipes::trsm(
                        gpu,
                        side,
                        lower,
                        OP_T,
                        non_unit,
                        qi,
                        blas_extent("lr", lr)?,
                        1.0,
                        l_fac,
                        qi,
                        &mut c,
                        qi,
                    )?;
                    stage.end([gpu.stream()])?;
                    let stage = scope!("b metric");
                    let slab = &mut part_mut(&mut t.slab, 0, 3 * s * q * lr);
                    metric(gpus[GPU0], (q, -0.5), &blocks, &run, (&m1, &c), slab)?;
                    stage.end([gpus[GPU0].stream()])?;
                }
                let buf0 = &mut state[GPU0].buf;
                let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
                let mut g = tenant(l.g, gn * gs);
                let mut jh = tenant(l.jh, gn * slab);
                let mut kh = tenant(l.kh, gn * slab);
                let mut ko = tenant(l.ko, gn * slab);
                let mut jp = tenant(l.jp, gn * slab);
                let mut x = tenant(l.x, 3 * n2 * sizes.0);
                let mut e = tenant(l.e, n2 * sizes.0);
                let mut zb = tenant(l.zb, sizes.0 * n2);
                let mut zv = tenant(l.zv, sizes.0 * n2);
                let mut za = tenant(l.za, sizes.0 * n2);
                let mut cfb = tenant(l.cfb, sizes.0 * n * kb);
                let mut fm = tenant(l.fm, sizes.0 * n * kb);
                let mut cells_dev = buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
                for t in [&mut jh, &mut kh, &mut jp, &mut g] {
                    gpus[GPU0].stream().zero(t)?;
                }
                // 2. The run's terms on gpu0 a block of the factors' columns
                //    at a time, J's and G's in the first, through
                //    G = L⁻¹ (u^x − M^x d).
                for cut in chunk_ranges(0..k, kb) {
                    let (j0, o) = (cut.start, cut.len());
                    let no = n * o;
                    let noi = blas_extent("no", no)?;
                    if fitted != Some(j0) {
                        let stage = scope!("fit");
                        for (i, ((left, right), [dm, dv, cf])) in
                            dens.iter().zip(&mut fitting).enumerate()
                        {
                            let c = part(left, n * j0, no);
                            let rb = right.as_ref().map(|r| part(r, n * j0, no));
                            fit_block(
                                &mut gpus,
                                &mut state,
                                (&l, reads, &shares),
                                l_fac,
                                (c, rb, o),
                                (fitted.is_none(), per_run, i),
                                [dm, dv, cf],
                            )?;
                        }
                        stage.end(gpus.iter().map(|g| g.stream()))?;
                        fitted = Some(j0);
                    }
                    let stage = scope!("walk");
                    // L's fitted pairs, which the metric term alone reads:
                    // R's with one factor.
                    let lc = if two { q * no } else { 0 };
                    let first_block = j0 == 0;
                    let gpu: &GpuResources = &*gpus[GPU0];
                    let st = &mut state[GPU0];
                    let (ring, pinned) = (&st.ring[0], &mut st.pinned);
                    // −M^x d into g, and K's metric term −c_iᵀ M^x c_i's
                    // half, for each run atom A's aux functions and each
                    // density.
                    for (i, [_, dv, cf]) in fitting.iter().enumerate() {
                        for a in run.clone() {
                            let pa = &blocks[a].1;
                            let qa = pa.len();
                            if qa == 0 {
                                continue;
                            }
                            let qai = blas_extent("qa", qa)?;
                            // L's c's rows on A, packed at p + qa (i + o s).
                            let cs = part(cf, lc + pa.start, q * no - pa.start);
                            gpu.stream().copy_2d(&mut cfb, qai, &cs, qi, qai, noi)?;
                            for k in 0..3 {
                                let xl = 3 * (a - run.start) + k;
                                let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                                if first_block {
                                    gpu.gemv(
                                        OP_N,
                                        qai,
                                        qi,
                                        -1.0,
                                        &m1k,
                                        qi,
                                        dv,
                                        1.0,
                                        &mut part_mut(&mut g, gs * i + pa.start + q * xl, qa),
                                    )?;
                                    gpu.gemv(
                                        OP_T,
                                        qai,
                                        qi,
                                        -1.0,
                                        &m1k,
                                        qi,
                                        &part(dv, pa.start, qa),
                                        1.0,
                                        &mut part_mut(&mut g, gs * i + q * xl, q),
                                    )?;
                                }
                                // F = M¹[k]'s rows on A times c, at
                                // p + qa (i + o s); then −Σ_(p i) c_p,im F_p,in.
                                gpu.gemm(
                                    OP_N, OP_N, qai, noi, qi, 1.0, &m1k, qi, cf, qi, 0.0, &mut fm,
                                    qai,
                                )?;
                                let qai_oi = blas_extent("qa * o", qa * o)?;
                                gpu.gemm(
                                    OP_T,
                                    OP_N,
                                    ni,
                                    ni,
                                    qai_oi,
                                    -1.0,
                                    &cfb,
                                    qai_oi,
                                    &fm,
                                    qai_oi,
                                    1.0,
                                    &mut part_mut(&mut kh, slab * i + xl * n2, n2),
                                    ni,
                                )?;
                            }
                        }
                    }

                    // The walk over the aux atoms, each block's X built once
                    // and contracted with every density of the group.
                    // A block outside the run holds the run's rows alone, so
                    // X's room holds `n_ao / rows` times the largest atom's
                    // functions of it.
                    let (nb_max, cells_max, h_max) = sizes;
                    let outside = (nb_max * n / rows.len().max(1), cells_max, h_max);
                    let walk = walk_blocks(aux, &blocks, &run, (&run_kept, &bra_recs), outside);
                    for (own, shells, funcs) in &walk {
                        // [P on A] reads B's whole block, when B's atom is in
                        // the run; otherwise only the run's rows are read, of
                        // consecutive atoms' blocks joined.
                        let whole = own.is_some();
                        let (bk, br) = if whole {
                            (&kept, 0..n)
                        } else {
                            (&run_kept, rows.clone())
                        };
                        // With the rider, X and its W are stages of their own.
                        let riding = first_block && rider.is_some();
                        let stage = riding.then(|| scope!("X"));
                        derivative_block(
                            gpu,
                            ring,
                            (d, aux, bk, &bra_recs),
                            (bra, aux_dev, aux_rec, aux_sph),
                            (shells, funcs, br, !whole),
                            (pinned, &l.p, l.h_cells),
                            &mut cells_dev,
                            &mut x,
                        )?;
                        if let Some(stage) = stage {
                            stage.end([gpu.stream(), ring.stream()])?;
                        }
                        // X's rows: every row of a run atom's block, the run's
                        // alone of a block outside it (the row window).
                        let (r0, n_row) = if whole {
                            (0, n)
                        } else {
                            (rows.start, rows.len())
                        };
                        for (i, ((left, _), [dm, dv, cf])) in dens.iter().zip(&fitting).enumerate()
                        {
                            contract_block(
                                gpu,
                                (d, &orbital, &run, nb_max),
                                (*own, funcs, (r0, n_row)),
                                (&x, cf, part(left, n * j0, no), (o, n)),
                                [&mut e, &mut zb, &mut zv, &mut za, &mut cfb, &mut fm],
                                &mut part_mut(&mut kh, slab * i, slab),
                                first_block
                                    .then(|| (part(dv, 0, q), part_mut(&mut jh, slab * i, slab))),
                                first_block
                                    .then(|| (part(dm, 0, n2), part_mut(&mut g, gs * i, gs))),
                            )?;
                        }
                        // The rider's W from the same X, in the first block of
                        // columns alone, through Z's region.
                        if let (true, Some(t)) = (riding, rider.as_deref_mut()) {
                            let stage = scope!("W");
                            let blk = q * t.left.1 * t.right.1;
                            w_block(
                                gpu,
                                (d, &orbital, &run),
                                (*own, funcs, (r0, n_row)),
                                &x,
                                ((&t.left.0, t.left.1), (&t.right.0, t.right.1)),
                                &mut zb,
                                &mut part_mut(&mut t.slab, 0, 3 * s * blk),
                            )?;
                            stage.end([gpu.stream()])?;
                        }
                    }
                    stage.end([gpus[GPU0].stream(), ring.stream()])?;
                }
                let stage = scope!("walk");
                fb_recipes::trsm(
                    gpus[GPU0],
                    side,
                    lower,
                    OP_N,
                    non_unit,
                    qi,
                    gsi,
                    1.0,
                    l_fac,
                    qi,
                    &mut part_mut(&mut g, 0, gn * gs),
                    qi,
                )?;
                stage.end([gpus[GPU0].stream()])?;
                // Σ_Q B_Q G_Q for the group's densities at once, every GPU
                // over its share of B's rows, G crossing from gpu0 through
                // the host, then summed onto gpu0 on the host in GPU order,
                // a run of whole slabs at a time.
                let stage = scope!("sums");
                if several {
                    state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
                    let to_g = l.r.span(l.g, gn * gs);
                    broadcast(
                        &mut state,
                        &part(&g, 0, gn * gs),
                        &to_g,
                        &l.p.span(l.h_x, gn * gs),
                    )?;
                }
                let mut theirs: Vec<[DeviceTenant<f64>; 2]> = (state.iter_mut().skip(1))
                    .map(|st| {
                        [
                            st.buf.tenant(&l.r.span::<f64>(l.g, gn * gs)),
                            st.buf.tenant(&l.r.span::<f64>(l.jp, gn * slab)),
                        ]
                    })
                    .collect();
                let ins = std::iter::once([&mut g, &mut jp])
                    .chain(theirs.iter_mut().map(|[a, b]| [a, b]));
                let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                    .zip(&shares)
                    .zip(ins)
                    .collect();
                fan_out(work, |(((gpu, st), share), [g, jp])| {
                    let ring = &st.ring[0];
                    let g: &DeviceTenant<f64> = g;
                    if gpu.gpu() != GPU0 {
                        gpu.stream().zero(jp)?;
                    }
                    walk_b(
                        reads,
                        share.clone(),
                        gpu,
                        ring,
                        (&mut st.buf, &mut st.pinned, &st.resident),
                        (&l.r, [l.weights, l.tables, l.staging, l.squares]),
                        (&l.p, [l.h_tables, l.h_packed]),
                        |gpu, p0, r, sq| {
                            gpu.gemm(
                                OP_N,
                                OP_N,
                                n2i,
                                gsi,
                                blas_extent("r", r)?,
                                1.0,
                                &sq,
                                n2i,
                                &part(g, p0, gn * gs - p0),
                                qi,
                                1.0,
                                &mut part_mut(&mut *jp, 0, gn * slab),
                                n2i,
                            )
                        },
                    )
                })?;
                drop(theirs);
                if several {
                    let slabs = crossing(d, (per_run, cols, group)) / n2;
                    for x0 in (0..3 * s * gn).step_by(slabs) {
                        let len = n2 * slabs.min(3 * s * gn - x0);
                        sum_onto_gpu0(
                            &gpus,
                            &mut state,
                            (&l.r, &l.p, l.h_x),
                            (l.jp, n2 * x0, len),
                            &mut jp,
                        )?;
                    }
                }
                stage.end(gpus.iter().map(|g| g.stream()))?;
                let gpu: &GpuResources = &*gpus[GPU0];
                // K = 2 (S + Sᵀ); J = S + Sᵀ + Σ_Q B_Q G_Q, its symmetric
                // part halved into S first, in K's half once K is formed.
                for xl in 0..3 * s * gn {
                    let at = xl * n2;
                    let khx = part(&kh, at, n2);
                    fb_recipes::symmetrize(
                        gpu,
                        n,
                        (2.0, Parity::Symmetric),
                        &khx,
                        &mut part_mut(&mut ko, at, n2),
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        1.0,
                        &part(&jh, at, n2),
                        ni,
                        0.5,
                        &part(&jp, at, n2),
                        ni,
                        &mut part_mut(&mut kh, at, n2),
                        ni,
                    )?;
                    let khx = part(&kh, at, n2);
                    fb_recipes::symmetrize(
                        gpu,
                        n,
                        (1.0, Parity::Symmetric),
                        &khx,
                        &mut part_mut(&mut jh, at, n2),
                    )?;
                }
                carry(
                    gpu,
                    run.clone(),
                    g0..g0 + gn,
                    part(&jh, 0, gn * slab),
                    part(&ko, 0, gn * slab),
                )?;
                // The rider's L⁻¹ over the run's blocks, then its carry.
                if let Some(t) = rider.as_deref_mut() {
                    let cols = 3 * s * q * t.left.1 * t.right.1;
                    let stage = scope!("b solve");
                    solve(gpu, q, l_fac, &mut part_mut(&mut t.slab, 0, cols))?;
                    stage.end([gpu.stream()])?;
                    let stage = scope!("b carry");
                    (t.carry)(gpu, run.clone(), part(&t.slab, 0, cols))?;
                    stage.end([gpu.stream()])?;
                }
                first = run.end;
            }
        }
        drop(host);
        Ok(())
    }

    /// The derivative integrals' half-transforms at several first-order
    /// left factors against one right factor, with the fit held fixed: for
    /// each nuclear coordinate `x = 3 A + k` of the atoms `atoms` and each
    /// left factor `L_y` (`n_ao × k`),
    ///
    /// ```text
    /// V^x_y = Σ_P T^x_P L_y (d_P I − c_P)
    /// d = M⁻¹ u(2 R Rᵀ),   (c_P)_ji = Σ_Q M⁻¹_PQ (R_j R_i|Q)
    /// ```
    ///
    /// an `n_ao × k` matrix, `T^x_P = ∂(mn|P)/∂x` over all three centres
    /// and `T`, `M = (P|Q)`, `u` as for [`Self::jk_derivative`]. It is that
    /// call's `T^x d` and K's `T^x_Lj c_Rjᵀ` at `L = L_y` contracted with
    /// R, with none of the fit's response (no `M¹`, no `u^x`): the cubic's
    /// fit is stationary, so its E1 terms are these at the left factors
    /// `C U^y_o` and `R = C_o`, `4 ⟨L_x, V^z_y⟩` the two of `⟨D_2^xy,
    /// J_d^(z)⟩` and `(C U^x_o | T^z | C U^y_o) · c` for every other left
    /// factor `L_x` (`docs/cubic.md`, "The passes", item 4). `factors` is
    /// `(lefts, R, k)` on gpu0, column-major: the left factors side by side,
    /// `n_ao × k m` for m of them, and R `n_ao × k`. `scratch`, `held`,
    /// `dims` and `bases` are as for [`Self::jk_derivative`], whose records
    /// either call's scratch holds.
    ///
    /// **Runs and blocks.** The atoms are taken in runs, as
    /// [`Self::jk_derivative`] takes them, and each run's left factors in
    /// blocks of `b`; `carry` is handed on gpu0 a run's atoms, a block's
    /// left factors (indices into the m) and their V, `3 s b` matrices of
    /// `n_ao × k`, coordinate `xl = 3 (A − first) + k` and left factor `y −
    /// block start` at `n_ao k (xl + 3 s y)`, which it carries out before it
    /// returns, for the next block writes them again. The widths are the
    /// widest block of left factors the ERI buffer holds at a run of one
    /// atom, at most m, then the widest run beside it, at most `most`, then
    /// the widest aux batch beside both, as [`Self::jk_derivative`] chooses
    /// its block of columns. A run of one atom at one left factor holds
    /// within [`Self::jk_derivative`]'s at one block of R's k columns, its
    /// K terms `n_ao × k` where that call's are `n_ao²`: a plan asks
    /// [`Self::jk_derivative_least`] and [`Self::jk_derivative_fits`] at
    /// `cols = k`.
    ///
    /// **The steps.** The fit once a call, every GPU over its share of B's
    /// rows, summed onto gpu0 (that call's step 1 at R alone): `d` and R's
    /// fitted pairs `c_R`, then R folded into them, `c_R R` (`n_aux k²`),
    /// over c's own room. Then each run, a block of left factors at a
    /// time, walks every aux atom B on gpu0: `ssxeri3`'s block X once a
    /// block of left factors, and from it each left factor's K terms as
    /// that call forms them at `L = L_y` (its `Z`, `[m on A]` and `[l on
    /// A]` terms) but against `c_R R` in place of `c_R`, so `K_y R`
    /// whole and never `K_y`, and the run's `T^x d` in its first block;
    /// then `V_y = (T^x d) L_y − K_y R` by one gemm a coordinate and left
    /// factor. A block of left factors repeats the walk's `ssxeri3`
    /// launches and X's transposes; the K terms' flops are each left
    /// factor's own, about `24 n_ao² k n_aux + 12 n_ao k² n_aux` a left
    /// factor over a molecule's coordinates, where `K_y` whole, as that
    /// call forms it, is about `18 n_ao³ n_aux + 18 n_ao² k n_aux`. No sum
    /// depends on the number of GPUs but the fit's over B's rows.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when
    /// no run of one atom at one left factor fits the ERI buffer: raise
    /// `[eri] mem_per_gpu`. Whatever `carry` returns. `Unsupported`,
    /// before anything is launched, for an orbital shell past g or an aux
    /// shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, step for step")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(
        le!(1, factors.2)
            && le!(factors.2, dims.n_ao)
            && eq!(factors.1.len(), dims.n_ao * factors.2)
            && le!(dims.n_ao * factors.2, factors.0.len())
            && eq!(factors.0.len() % (dims.n_ao * factors.2), 0),
        "R is n_ao × k, k at least 1 and at most n_ao, and the left factors one or more n_ao × k"
    )]
    #[debug_requires(le!(1, most), "a run holds an atom at the least")]
    #[track_caller]
    pub fn jk_derivative_first_order(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (Part<'_, f64>, Part<'_, f64>, usize),
        most: usize,
        mut carry: impl FnMut(&GpuResources, Range<usize>, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let (lefts, right, k) = factors;
        let (n, q) = (d.n_ao, d.n_aux);
        let (n2, nk) = (n * n, n * k);
        let m = lefts.len() / nk;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        self.b.fill(&mut state)?;
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let b: &[f64] = &host;
        let shares: Vec<(Range<usize>, usize)> = (0..n_gpus)
            .map(|g| (self.b.share(g, n_gpus), self.b.resident[g]))
            .collect();
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        // The records, as the derivative J/K forms them.
        let (lease, past, carved) = scratch.parts("jk_derivative_first_order", |c| {
            matches!(c, Carved::Transform(_))
        });
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(d, past);
            let (bra, (aux_dev, aux_rec, aux_sph)) =
                records(d, bases, self.threshold, gpus[GPU0], lease, at)?;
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
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = &**recs;
        let kept = kept_pairs(d, basis, bra);
        let bra_recs = bra_work(&kept);

        // The widths: the widest block of left factors at a run of one
        // atom, the widest run beside it, then the widest batch beside both.
        let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let fits = |rows: usize, s: usize, mb: usize| {
            run_fits(d, (k, Some(mb), sizes), room, (rows, s, 1))
        };
        if !fits(1, 1, 1) {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no first-order derivative J/K run of one atom at one left \
                 factor fits the ERI buffer; raise it, and make the manager with \
                 EriManager::jk_derivative_least at R's columns (EriManager::jk_derivative_fits \
                 asks the same of a plan)",
            ));
        }
        let mb = widest_in(1, m, |mb| fits(1, 1, mb)).unwrap_or(1);
        let per_run = widest_in(1, most.min(atoms.len()), |s| fits(1, s, mb)).unwrap_or(1);
        let rows = widest_in(1, self.jk_width.max(1), |r| fits(r, per_run, mb)).unwrap_or(1);
        let l = derivative_layout(
            d,
            (rows, per_run, k, sizes.0, Some(mb)),
            1,
            (sizes.1, sizes.2),
        );
        let stack = 3 * per_run * n2;

        let buf0 = &mut state[GPU0].buf;
        let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
        let mut dm = tenant(l.dm[0], n2);
        let mut dv = tenant(l.dv[0], q);
        let mut cf = tenant(l.cf[0], q * nk);
        let mut jh = tenant(l.jh, stack);
        let mut v = tenant(l.ko, mb * 3 * per_run * nk);
        let mut jp = tenant(l.jp, stack);
        let mut x = tenant(l.x, 3 * n2 * sizes.0);
        let mut e = tenant(l.e, n2 * sizes.0);
        let mut zb = tenant(l.zb, sizes.0 * nk);
        let mut zv = tenant(l.zv, sizes.0 * nk);
        let mut za = tenant(l.za, sizes.0 * nk);
        let mut cfb = tenant(l.cfb, sizes.0 * nk);
        let mut fm = tenant(l.fm, sizes.0 * nk);
        let mut cells_dev = buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
        let (ni, ki) = (blas_extent("n", n)?, blas_extent("k", k)?);

        // The fit: D = 2 R Rᵀ on gpu0, to the others through the host; d and
        // R's fitted pairs over every GPU's share of B's rows.
        gpus[GPU0].gemm(
            OP_N, OP_T, ni, ni, ki, 2.0, &right, ni, &right, ni, 0.0, &mut dm, ni,
        )?;
        if n_gpus > 1 {
            state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
            let to_dm = l.r.span(l.dm[0], n2);
            broadcast(&mut state, &part(&dm, 0, n2), &to_dm, &l.p.span(l.h_x, n2))?;
        }
        fit_block(
            &mut gpus,
            &mut state,
            (&l, (d, basis, b, rows), &shares),
            &self.l[GPU0],
            (right, None, k),
            (true, per_run, 0),
            [&mut dm, &mut dv, &mut cf],
        )?;

        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        let (nb_max, cells_max, h_max) = sizes;
        let gpu: &GpuResources = &*gpus[GPU0];
        // R folded into the fitted pairs, `c_R R`: `n_aux × k k` at
        // `P + n_aux (i + k j)`, c's first `n_aux k²` elements, as c over
        // `(P, i)` rows is `n_aux k × n_ao` and its product with R the
        // first k columns at the same leading dimension. A block of rows at
        // a time through E's room, each block's product written over its
        // own rows once it is formed: no later block reads them.
        let qk = q * k;
        let qki = blas_extent("qk", qk)?;
        for r0 in (0..qk).step_by(n * sizes.0) {
            let r = (n * sizes.0).min(qk - r0);
            let ri = blas_extent("r", r)?;
            gpu.gemm(
                OP_N,
                OP_N,
                ri,
                ki,
                ni,
                1.0,
                &part(&cf, r0, q * nk - r0),
                qki,
                &right,
                ni,
                0.0,
                &mut e,
                ri,
            )?;
            gpu.stream()
                .copy_2d(&mut part_mut(&mut cf, r0, q * nk - r0), qki, &e, ri, ri, ki)?;
        }
        let st = &mut state[GPU0];
        let (ring, pinned) = (&st.ring[0], &mut st.pinned);
        let mut first = atoms.start;
        while first < atoms.end {
            let run = first..(first + per_run).min(atoms.end);
            let s = run.len();
            // A left factor's K R, then its V: a run's coordinates' n_ao × k.
            let slab = 3 * s * nk;
            let rows = orbital[run.start].start..orbital[run.end - 1].end;
            let run_kept = kept_on(&kept, &rows);
            let outside = (nb_max * n / rows.len().max(1), cells_max, h_max);
            let walk = walk_blocks(aux, &blocks, &run, (&run_kept, &bra_recs), outside);
            gpu.stream().zero(&mut jh)?;
            for cut in chunk_ranges(0..m, mb) {
                let (y0, yb) = (cut.start, cut.len());
                gpu.stream().zero(&mut part_mut(&mut v, 0, yb * slab))?;
                for (own, shells, funcs) in &walk {
                    let whole = own.is_some();
                    let (bk, br, r0, n_row) = if whole {
                        (&kept, 0..n, 0, n)
                    } else {
                        (&run_kept, rows.clone(), rows.start, rows.len())
                    };
                    derivative_block(
                        gpu,
                        ring,
                        (d, aux, bk, &bra_recs),
                        (bra, aux_dev, aux_rec, aux_sph),
                        (shells, funcs, br, !whole),
                        (pinned, &l.p, l.h_cells),
                        &mut cells_dev,
                        &mut x,
                    )?;

                    for y in 0..yb {
                        // T^x d with the first left factor of the run.
                        let coulomb = y0 == 0 && y == 0;
                        contract_block(
                            gpu,
                            (d, &orbital, &run, nb_max),
                            (*own, funcs, (r0, n_row)),
                            (&x, &cf, part(&lefts, nk * (y0 + y), nk), (k, k)),
                            [&mut e, &mut zb, &mut zv, &mut za, &mut cfb, &mut fm],
                            &mut part_mut(&mut v, y * slab, slab),
                            coulomb.then(|| (part(&dv, 0, q), part_mut(&mut jh, 0, stack))),
                            None,
                        )?;
                    }
                }
                // T^x d = jh + jhᵀ, once a run, into J's room.
                if y0 == 0 {
                    for xl in 0..3 * s {
                        let jx = part(&jh, xl * n2, n2);
                        fb_recipes::symmetrize(
                            gpu,
                            n,
                            (1.0, Parity::Symmetric),
                            &jx,
                            &mut part_mut(&mut jp, xl * n2, n2),
                        )?;
                    }
                }
                // V_y = (T^x d) L_y − K_y R, over K_y R where it lies.
                for y in 0..yb {
                    let ly = part(&lefts, nk * (y0 + y), nk);
                    for xl in 0..3 * s {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ki,
                            ni,
                            1.0,
                            &part(&jp, xl * n2, n2),
                            ni,
                            &ly,
                            ni,
                            -1.0,
                            &mut part_mut(&mut v, nk * (xl + 3 * s * y), nk),
                            ni,
                        )?;
                    }
                }
                carry(gpu, run.clone(), y0..y0 + yb, part(&v, 0, 3 * s * yb * nk))?;
            }
            first = run.end;
        }
        drop(host);
        Ok(())
    }

    /// The `(device, pinned)` bytes of [`Self::three_center_walk`] at
    /// factors of `k` columns, one left factor and one store a block and the
    /// largest aux atom's functions a chunk, every shell pair of `dims`
    /// kept: what a plan that calls it hands [`Self::new`] as its `least`,
    /// so the ERI buffer and its staging hold a walk. Wider blocks take
    /// what the buffer holds past it.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let least = |k| EriManager::three_center_walk_least(&dims, &aux, k);
    /// // X, `3 n_ao² n_aux` at oxygen's one aux atom, holds most of it.
    /// let x = 8 * 3 * dims.n_ao * dims.n_ao * dims.n_aux;
    /// assert!(x < least(5).0 && least(5).0 < least(6).0);
    /// ```
    #[must_use]
    pub fn three_center_walk_least(dims: &EriDims, aux: &BasisSet, k: usize) -> (usize, usize) {
        let sizes = block_sizes(aux, &Sizing::Plan(dims));
        let l = walk_layout(dims, (k, 1, 1, sizes.0), sizes);
        (l.r.bytes(), l.p.bytes())
    }

    /// The gradient's three-center term at every pair of a left factor and
    /// a store against one right factor, by the derivative J/K's walk:
    /// for each left factor `L_c` and store `S_s`,
    ///
    /// ```text
    /// A[c][x][s] = Σ_P Σ_mn ∂(mn|P)/∂x Γ^cs_P,mn,   Γ^cs_P,mn = Σ_ij S_s,P,ij L_c,mi R_nj
    /// ```
    ///
    /// for every nuclear coordinate `x = 3 A + k` of the molecule, into
    /// `into` on gpu0 at `c + n_c (s + n_s x)`, hartree/bohr:
    /// [`Self::three_center`]'s term at the store `S_s` between `L_c` and
    /// R at `s = ½` and no Coulomb pair, for every c and s at once.
    /// `factors` is `(lefts, R)` on gpu0, column-major, the left factors
    /// side by side, `n_ao × k n_c`, and R `n_ao × k`; `stores` are on gpu0,
    /// each `k² n_aux` with a pair of the factors' columns fastest, element
    /// `(P, i, j)` at `i + k (j + k P)`, i L's column and j R's. `scratch`,
    /// `held`, `dims` and `bases` are as for [`Self::jk_derivative`],
    /// whose records either call's scratch holds.
    ///
    /// **The walk.** `ssxeri3`'s block `X = (∇_k m n|P)` once an aux atom B
    /// (`docs/hessian.md`, "The passes"), whole on every orbital row, and
    /// from it, through `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on A] X_nm +
    /// [P on A] (X_mn + X_nm)`, each orbital row's
    ///
    /// ```text
    /// h_k[m] = Σ_(n, P ∈ B) X_k,mnP (Γ_P,mn + Γ_P,nm)
    ///        = Σ_i L_mi Σ_jP S_P,ij (X_k R)_m,jP + Σ_iP (X_k L)_m,iP Σ_j S_P,ij R_mj
    /// ```
    ///
    /// by gemms on gpu0 for every pair (c, s) of a block at once, then
    /// `−Σ_(m on A) h_k[m]` added into each atom A's coordinate k and
    /// `Σ_m h_k[m]` into B's. The aux atom is outermost, so X is formed
    /// once a walk; inside it, the widest square blocks of left factors and
    /// stores the ERI buffer holds at one aux function a chunk, then the
    /// widest chunk of the atom's aux functions beside them, h summed over
    /// the chunks. A chunk costs no flop, every gemm being linear in the
    /// aux functions; at `N_c × N_s` blocks the gemms' flops are about
    /// `2 k n_ao n_aux (3 n_ao N_s (N_c + n_c) + 3 n_c n_s + 4 k n_s N_c)` a
    /// walk, the U, V and the store side formed again a block. The
    /// sums are the gradient pass's up to the order of the adds.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// block of one left factor and one store fits the ERI buffer: raise
    /// `[eri] mem_per_gpu`, and make the manager with
    /// [`Self::three_center_walk_least`]. `Unsupported`, before anything is
    /// launched, for an orbital shell past g or an aux shell past l = 8
    /// ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the walk, step for step")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(dims.n_ao, factors.1.len())
            && eq!(factors.1.len() % dims.n_ao, 0)
            && le!(factors.1.len(), dims.n_ao * dims.n_ao),
        "R is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        lt!(0, factors.0.len()) && eq!(factors.0.len() % factors.1.len().max(1), 0),
        "the left factors are one or more of R's shape"
    )]
    #[debug_requires(
        lt!(0, stores.len()) && eq!(stores.len() % walk_store(dims, factors.1.len()), 0),
        "the stores are one or more of k² n_aux"
    )]
    #[debug_requires(
        eq!(
            into.len() * factors.1.len() * walk_store(dims, factors.1.len()),
            3 * bases.0.natoms() as usize * factors.0.len() * stores.len()
        ),
        "the term is n_c × n_s a coordinate"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::three_center_walk_least(dims, bases.1, factors.1.len() / dims.n_ao)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::three_center_walk_least(dims, bases.1, factors.1.len() / dims.n_ao)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn three_center_walk(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        factors: (Part<'_, f64>, Part<'_, f64>),
        stores: Part<'_, f64>,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let (lefts, right) = factors;
        let (n, q) = (d.n_ao, d.n_aux);
        let k = right.len() / n;
        let (nk, kk) = (n * k, k * k);
        let blk = kk * q;
        let (nc, ns) = (lefts.len() / nk, stores.len() / blk);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let gpus = held.all_gpus();

        // The records, as the derivative J/K forms them.
        let (lease, past, carved) =
            scratch.parts("three_center_walk", |c| matches!(c, Carved::Transform(_)));
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(d, past);
            let (bra, (aux_dev, aux_rec, aux_sph)) =
                records(d, bases, self.threshold, gpus[GPU0], lease, at)?;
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
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = &**recs;
        let kept = kept_pairs(d, basis, bra);
        let bra_recs = bra_work(&kept);

        // The widest square block of left factors and stores at a chunk of
        // one aux function, then the widest chunk beside it.
        let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let fits = |lefts: usize, stores: usize, chunk: usize| {
            walk_fits(d, (k, sizes), room, (lefts, stores, chunk))
        };
        if !fits(1, 1, 1) {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no three-center walk of one left factor and one store fits \
                 the ERI buffer; raise it, and make the manager with \
                 EriManager::three_center_walk_least",
            ));
        }
        let side = widest_in(1, nc.max(ns), |b| fits(b.min(nc), b.min(ns), 1)).unwrap_or(1);
        let (cb, sb) = (side.min(nc), side.min(ns));
        let pb = widest_in(1, sizes.0, |p| fits(cb, sb, p)).unwrap_or(1);
        let l = walk_layout(d, (k, cb, sb, pb), sizes);

        let buf0 = &mut state[GPU0].buf;
        let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
        let mut x = tenant(l.x, 3 * n * n * sizes.0);
        let mut lr = tenant(l.lr, k * cb * n);
        let mut consts = tenant(l.consts, n + kk);
        let mut u = tenant(l.u, k * pb * n);
        let mut v = tenant(l.v, k * pb * cb * n);
        let mut st = tenant(l.st, kk * pb * sb);
        let mut y = tenant(l.y, k * pb * sb * n);
        let mut z = tenant(l.z, k * n * sb);
        let mut h = tenant(l.h, 3 * cb * sb * n);
        let mut cells_dev = buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
        let gpu: &GpuResources = &*gpus[GPU0];
        let gs = &mut state[GPU0];
        let (ring, pinned) = (&gs.ring[0], &mut gs.pinned);
        // In range: `walk_fits` held every extent to an i32.
        let (ni, ki) = (blas_extent("n", n)?, blas_extent("k", k)?);

        // Ones, then the k × k identity, up behind the caller's work.
        {
            let mut c = pinned.tenant(&l.p.span::<f64>(l.h_consts, n + kk));
            c.fill(0.0);
            c[..n].fill(1.0);
            for i in 0..k {
                c[n + i + k * i] = 1.0;
            }
            ring.fork_from(gpu.stream())?;
            drop(ring_wait!(ring.stream().upload(&mut consts, c)?)?);
            ring.record_join()?;
            ring.join_into(gpu.stream())?;
        }
        let ones = part(&consts, 0, n);
        let eye = part(&consts, n, kk);
        // Each block's sums land in the caller's term, a coordinate at a
        // time, over every aux atom.
        gpu.stream().zero(into)?;

        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        for (b, (shells, funcs)) in blocks.iter().enumerate() {
            if funcs.is_empty() {
                continue;
            }
            let (p0, nb) = (funcs.start, funcs.len());
            let nbi = blas_extent("nb", nb)?;
            // X, once an aux atom.
            derivative_block(
                gpu,
                ring,
                (d, aux, &kept, &bra_recs),
                (bra, aux_dev, aux_rec, aux_sph),
                (shells, funcs, 0..n, false),
                (pinned, &l.p, l.h_cells),
                &mut cells_dev,
                &mut x,
            )?;
            for columns in chunk_ranges(0..nc, cb) {
                let (c0, kc) = (columns.start, columns.len());
                let kci = blas_extent("kc", kc)?;
                // Lr, the block's left factors transposed: L_c,mi at
                // i + k (c + kc m).
                let lb = part(&lefts, nk * c0, nk * kc);
                fb_recipes::transpose(gpu, (n, k * kc, 1), &lb, &mut lr)?;
                for slice in chunk_ranges(0..ns, sb) {
                    let (s0, ks) = (slice.start, slice.len());
                    let (ksi, cs) = (blas_extent("ks", ks)?, kc * ks);
                    // The atom's aux functions a chunk at a time, h summed
                    // over the chunks: every gemm below is linear in them.
                    for cut in chunk_ranges(0..nb, pb) {
                        let (q0, pq) = (cut.start, cut.len());
                        let (kpq, kpqi) = (k * pq, blas_extent("k * pq", k * pq)?);
                        let pqi = blas_extent("pq", pq)?;
                        let at = p0 + q0;
                        let beta = if q0 == 0 { 0.0 } else { 1.0 };
                        // Each store's chunk transposed, S_P,ij at j + k (i +
                        // k P), then Y_s = S Rᵀ, Σ_j S_P,ij R_mj at (i + k P)
                        // + k pq (s + ks m).
                        for sl in 0..ks {
                            let from = part(&stores, blk * (s0 + sl) + kk * at, kk * pq);
                            let kk_64 = stride("kk", kk)?;
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_N,
                                ki,
                                ki,
                                ki,
                                1.0,
                                &from,
                                ki,
                                kk_64,
                                &eye,
                                ki,
                                0,
                                0.0,
                                &mut part_mut(&mut st, kk * pq * sl, kk * pq),
                                ki,
                                kk_64,
                                pqi,
                            )?;
                            gpu.gemm(
                                OP_T,
                                OP_T,
                                kpqi,
                                ni,
                                ki,
                                1.0,
                                &part(&st, kk * pq * sl, kk * pq),
                                ki,
                                &right,
                                ni,
                                0.0,
                                &mut part_mut(&mut y, kpq * sl, kpq * (ks * n - sl)),
                                blas_extent("k * pq * ks", k * pq * ks)?,
                            )?;
                        }
                        for axis in 0..3 {
                            // X_k on the chunk's aux rows: P + nb (n + n_ao m).
                            let xk = part(&x, axis * n * n * nb + q0, n * n * nb - q0);
                            let mut ha = part_mut(&mut h, axis * cs * n, cs * n);
                            // U = X_k R: Σ_n X_k,mnP R_nj at (j + k P) + k pq m.
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_T,
                                ki,
                                pqi,
                                ni,
                                1.0,
                                &right,
                                ni,
                                0,
                                &xk,
                                nbi,
                                stride("nb * n", nb * n)?,
                                0.0,
                                &mut u,
                                ki,
                                stride("kpq", kpq)?,
                                ni,
                            )?;
                            // Z_s = S_s U: Σ_jP S_P,ij U_m,jP at i + k (m + n s).
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                ki,
                                ni,
                                kpqi,
                                1.0,
                                &part(&stores, blk * s0 + kk * at, blk * (ks - 1) + kk * pq),
                                ki,
                                stride("blk", blk)?,
                                &u,
                                kpqi,
                                0,
                                0.0,
                                &mut z,
                                ki,
                                stride("k * n", k * n)?,
                                ksi,
                            )?;
                            // h_m (+)= Lrᵀ Z_m: the first half, (c, s) at
                            // c + kc (s + ks m).
                            let cs_64 = stride("cs", cs)?;
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_N,
                                kci,
                                ksi,
                                ki,
                                1.0,
                                &lr,
                                ki,
                                stride("k * kc", k * kc)?,
                                &z,
                                blas_extent("k * n", k * n)?,
                                stride("k", k)?,
                                beta,
                                &mut ha,
                                kci,
                                cs_64,
                                ni,
                            )?;
                            // V = X_k L_c, Σ_n X_k,mnP L_c,ni at (i + k P) +
                            // k pq (c + kc m), then h_m += V_mᵀ Y_m.
                            for cl in 0..kc {
                                gpu.gemm_strided_batched(
                                    OP_T,
                                    OP_T,
                                    ki,
                                    pqi,
                                    ni,
                                    1.0,
                                    &part(&lefts, nk * (c0 + cl), nk),
                                    ni,
                                    0,
                                    &xk,
                                    nbi,
                                    stride("nb * n", nb * n)?,
                                    0.0,
                                    &mut part_mut(&mut v, kpq * cl, kpq * (kc * n - cl)),
                                    ki,
                                    stride("kpq * kc", kpq * kc)?,
                                    ni,
                                )?;
                            }
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_N,
                                kci,
                                ksi,
                                kpqi,
                                1.0,
                                &v,
                                kpqi,
                                stride("kpq * kc", kpq * kc)?,
                                &y,
                                kpqi,
                                stride("kpq * ks", kpq * ks)?,
                                1.0,
                                &mut ha,
                                kci,
                                cs_64,
                                ni,
                            )?;
                        }
                    }
                    // [P on B]: Σ_m h into B's coordinate; [m on A]:
                    // −Σ_(m on A) h into each A's; each store's column of
                    // the block, (c, s) at c + n_c (s + n_s x).
                    let rows = std::iter::once((b, 1.0, 0..n)).chain(
                        orbital
                            .iter()
                            .cloned()
                            .enumerate()
                            .map(|(a, r)| (a, -1.0, r)),
                    );
                    for (atom, sign, rows) in rows {
                        if rows.is_empty() {
                            continue;
                        }
                        let ri = blas_extent("rows.len()", rows.len())?;
                        for axis in 0..3 {
                            let at = c0 + nc * (s0 + ns * (3 * atom + axis));
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                kci,
                                1,
                                ri,
                                sign,
                                &part(&h, cs * (axis * n + rows.start), cs * rows.len()),
                                blas_extent("cs", cs)?,
                                stride("kc", kc)?,
                                &part(&ones, 0, rows.len()),
                                ri,
                                0,
                                1.0,
                                &mut part_mut(into, at, nc * (ks - 1) + kc),
                                blas_extent("nc", nc)?,
                                stride("nc", nc)?,
                                ksi,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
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
        let walk = |run: Range<usize>, room: (usize, usize, usize)| {
            let rows = orbital[run.start].start..orbital[run.end - 1].end;
            let run_kept = kept_on(&kept, &rows);
            let w = walk_blocks(&aux, &blocks, &run, (&run_kept, &bra_work(&kept)), room);
            let funcs: Vec<usize> = w.iter().flat_map(|b| b.2.clone()).collect();
            assert_eq!(
                funcs,
                (0..d.n_aux).collect::<Vec<_>>(),
                "each function once"
            );
            w.into_iter()
                .map(|(a, _, f)| (a, f.len()))
                .collect::<Vec<_>>()
        };
        let sizes = block_sizes(&aux, &Sizing::Kept(&kept, &bra_work(&kept)));
        assert_eq!(sizes.0, 70, "O's block is the largest");
        assert_eq!(walk(0..1, sizes), [(Some(0), 70), (None, 46)]);
        assert_eq!(walk(1..2, sizes), [(None, 70), (Some(1), 23), (None, 23)]);
        let apart = [(Some(0), 70), (None, 23), (None, 23)];
        assert_eq!(walk(0..1, (40, sizes.1, sizes.2)), apart);
        assert_eq!(walk(0..1, (sizes.0, 0, sizes.2)), apart);
        assert_eq!(walk(0..1, (sizes.0, sizes.1, 0)), apart);
    }
}
