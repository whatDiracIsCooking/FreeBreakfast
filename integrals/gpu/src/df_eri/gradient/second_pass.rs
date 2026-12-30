//! Runs a three-center pass's second pass on one GPU: a batch's Γ by
//! gemms, then the [`Kernel`]'s launches over the batch's cells.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, DeviceTenant, PinnedBuf, PinnedTenant};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Part, PartMut, Pending, blas_extent, part,
    part_mut,
};
use fb_core_gpu::scope;
use fb_integrals_sys::{
    FB_THREE_CENTER_GRADIENT_CELL_TARGET, FB_THREE_CENTER_HESSIAN_CELL_TARGET,
    three_center_cubic_class, three_center_cubic_stack, three_center_gradient_class,
    three_center_gradient_stack, three_center_hessian_class, three_center_hessian_stack,
};

use super::plan::{GradientLayout, Plan, aux_funcs};
use super::{GRADIENT_CELL_FIELDS, Store};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::manager::GpuState;
use crate::df_eri::split::Split;
use crate::df_eri::{EriDims, GPU0};
use crate::records::BraRecords;

/// The kernel a three-center pass launches over its cells: the gradient's
/// `ssgeri3`, `Σ Γ d(mn|P)/dR` into `n_atom × 3`, the Hessian's
/// `ssd2eri3`, `Σ Γ d²(mn|P)/dR_x dR_y` into `3 n_atom × 3 n_atom`, or the
/// cubic's `ssd3eri3`, `Σ Γ d³(mn|P)/dR_x dR_y dR_z` into `(3 n_atom)³`.
/// All three read the same cells and the same Γ.
#[derive(Clone, Copy)]
pub(in crate::df_eri) enum Kernel {
    Gradient,
    Hessian,
    Cubic,
}

impl Kernel {
    /// The sub-cells one launch is cut toward, the launcher header's
    /// (`FB_THREE_CENTER_GRADIENT_CELL_TARGET`,
    /// `FB_THREE_CENTER_HESSIAN_CELL_TARGET`): the cubic's cells are the
    /// Hessian's, one warp a cell, cut toward its target.
    pub(super) fn target(self) -> usize {
        match self {
            Self::Gradient => FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize,
            Self::Hessian | Self::Cubic => FB_THREE_CENTER_HESSIAN_CELL_TARGET as usize,
        }
    }

    /// The per-lane stack of the kernel this launches for `class` at
    /// `n_dens` densities on device `physical`, which [`launch_batch`]
    /// orders a batch's launches by.
    fn stack(self, physical: i32, class: (i32, i32, i32), n_dens: usize) -> Result<usize> {
        match self {
            Self::Gradient => three_center_gradient_stack(physical, class, n_dens),
            Self::Hessian => three_center_hessian_stack(physical, class, n_dens),
            Self::Cubic => three_center_cubic_stack(physical, class),
        }
    }

    /// The length of one term's accumulator at `n_atom` atoms.
    pub(in crate::df_eri) fn len(self, n_atom: usize) -> usize {
        match self {
            Self::Gradient => 3 * n_atom,
            Self::Hessian => 9 * n_atom * n_atom,
            Self::Cubic => 27 * n_atom * n_atom * n_atom,
        }
    }
}

/// A three-center pass's second pass on one GPU, over its `run` of the aux
/// batches: a batch's rows of each store up from `pairs`, then per store
/// `Y = S Rᵀ` and `Γᴷ += 2 s Y L`, its right and left factors, and per
/// Coulomb pair `Γᴶ += d ⊗ vec D` at d's rows of the batch, by gemms,
/// spherical as built; then `kernel`, one launch per class and
/// aux momentum on the ring stream, the batch's row count its `n_aux`,
/// adding into `acc`: its first term over Γᴶ + Γᴷ, or with `p.split` Γᴶ's
/// into its first term and Γᴷ's into its second, each
/// [`Kernel::len`] long; with no pair, Γᴶ is zero and its launch is not
/// made. With `p.dens > 1` each store is a density of its own, its Γᴷ
/// plus every pair's Γᴶ (or, with `p.pairs_a_density`, its own run of
/// that many pairs) in a slab of the squares, and one launch takes them
/// all, each density's term at its own [`Kernel::len`] of `acc`; with
/// `p.split` too, the densities' Γᴶ terms first, `n_dens` of them, then
/// their Γᴷ terms. The bra and aux records are `records`.
///
/// A store's slab is `(device, host)`, its leading rows p on gpu0 and the
/// rest on the host ([`EriManager::three_center_run`]): on gpu0 a batch's
/// rows of the device columns come by one 2-D copy into its slot behind the
/// host columns' upload; on another GPU, which `from0` is then, gpu0
/// copies them by the same 2-D copy into its own slot, down through its
/// pinned end, and they go up with the host columns, gpu0 idle.
#[expect(clippy::too_many_lines, reason = "the pass, step for step")]
#[expect(clippy::type_complexity, reason = "a private pass's inputs, grouped")]
pub(in crate::df_eri) fn three_center(
    p: &Plan<'_>,
    (run, from0): (Range<usize>, Option<(&GpuResources, &mut GpuState)>),
    gpu: &GpuResources,
    st: &mut GpuState,
    (bra, (aux_dev, aux_rec, aux_sph)): (
        &BraRecords<'_>,
        (&DeviceScratch<'_, f64>, &[i32], &[i32]),
    ),
    (coulomb, stores): (
        &[(Part<'_, f64>, Part<'_, f64>)],
        &[Store<'_, (Option<Part<'_, f64>>, &[f64])>],
    ),
    (kernel, acc): (Kernel, &mut DeviceScratch<'_, f64>),
) -> Status {
    let (d, gl, rows_max, all_pairs) = (p.d, &p.gl, p.rows_wide, p.all_pairs);
    let (n, q) = (d.n_ao, d.n_aux);
    let n2 = n * n;
    let len = kernel.len(p.bases.0.natoms() as usize);
    // The densities a launch takes: each store's own Γ, or one over all.
    let n_dens = if p.dens > 1 { stores.len() } else { 1 };
    // Density i's stores and Coulomb pairs.
    let stores_of = |i: usize| {
        if n_dens > 1 {
            i..i + 1
        } else {
            0..stores.len()
        }
    };
    let pairs_of = |i: usize| match p.pairs_a_density {
        m if n_dens > 1 && m > 0 => i * m..(i + 1) * m,
        _ => 0..coulomb.len(),
    };
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned) = (&mut st.buf, &mut st.pinned);
    let mut squares = buf.tenant(
        &gl.r
            .span::<f64>(gl.squares, (rows_max * n2 * p.dens).max(q)),
    );
    let mut xy = buf.tenant(&gl.r.span::<f64>(gl.xy, rows_max * n * p.kmax));
    let mut ab = buf.tenant(&gl.r.span::<f64>(gl.ab, rows_max * all_pairs));
    let mut cells_dev = buf.tenant(&gl.r.span::<i32>(gl.cells, GRADIENT_CELL_FIELDS * p.slot));
    let mut h_ab = Some(pinned.tenant(&gl.p.span::<f64>(gl.h_ab, rows_max * all_pairs)));
    // Each store's device columns, `n_aux` doubles each, whole rows p of
    // `l` columns.
    let dev_cols: Vec<usize> = (stores.iter())
        .map(|store| store.slab.0.as_ref().map_or(0, DeviceSlice::len) / q)
        .collect();
    // On another GPU, gpu0's slot and pinned end the device columns cross
    // through: both idle once gpu0's share is done.
    let mut via0 = from0.map(|(gpu0, st0)| {
        let ab0 = st0
            .buf
            .tenant(&gl.r.span::<f64>(gl.ab, rows_max * all_pairs));
        let h0 = st0
            .pinned
            .tenant(&gl.p.span::<f64>(gl.h_ab, rows_max * all_pairs));
        (gpu0, ab0, Some(h0))
    });
    // INVARIANT: `EriManager::three_center_run` runs a GPU past gpu0 with
    // `from0` whenever a store has a device part, which lies on gpu0.
    debug_assert!(
        via0.is_some() || gpu.gpu() == GPU0 || dev_cols.iter().all(|&m| m == 0),
        "a device part is read on gpu0 alone"
    );
    // The device columns' rows of a batch from its stores' device parts
    // into `to`, at each store's slot, by one 2-D copy a store, on `on`.
    let device_rows =
        |on: &GpuResources, to: &mut DeviceTenant<f64>, (p0, rows): (usize, usize)| -> Status {
            for ((store, &at), &m) in stores.iter().zip(&p.at_pair).zip(&dev_cols) {
                let Some(dev) = store.slab.0.as_ref().filter(|_| m > 0) else {
                    continue;
                };
                let src = part(dev, p0, q * (m - 1) + rows);
                let rows_i = blas_extent("rows", rows)?;
                on.stream().copy_2d(
                    &mut part_mut(to, rows * at, rows * m),
                    rows_i,
                    &src,
                    blas_extent("q", q)?,
                    rows_i,
                    blas_extent("m", m)?,
                )?;
            }
            Ok(())
        };
    let records = (
        d,
        p.bases,
        bra,
        (aux_dev, aux_rec, aux_sph, &p.aux_atom[..]),
    );
    for (s, ls) in p.batches[run.clone()].iter().zip(&p.launches[run]) {
        let rows_of = aux_funcs(p.bases.1, s);
        let (p0, rows) = (rows_of.start, rows_of.len());
        let r = blas_extent("rows", rows)?;
        let (ni, n2i) = (blas_extent("n", n)?, blas_extent("n2", n2)?);
        let stage = scope!(trace, "rows");
        let mut c_host = h_ab.take().expect("the occupied pairs' host end is home");
        for (((&(l, k), &at), store), &m) in
            (p.shapes.iter().zip(&p.at_pair).zip(stores)).zip(&dev_cols)
        {
            let host = store.slab.1;
            for col in m..l * k {
                c_host[rows * (at + col)..][..rows]
                    .copy_from_slice(&host[q * (col - m) + p0..][..rows]);
            }
        }
        // On another GPU, the device columns' rows by gpu0, down through its
        // pinned end into their places among the host columns.
        if let Some((gpu0, ab0, h0)) = via0.as_mut() {
            device_rows(gpu0, ab0, (p0, rows))?;
            let home = h0.take().expect("gpu0's pinned end is home");
            let home = ring_wait!(
                gpu0.stream()
                    .download(home, &part(&*ab0, 0, rows * all_pairs))?
            )?;
            for (&at, &m) in p.at_pair.iter().zip(&dev_cols) {
                c_host[rows * at..][..rows * m].copy_from_slice(&home[rows * at..][..rows * m]);
            }
            *h0 = Some(home);
        }
        ring.fork_from(gpu.stream())?;
        let c_up = up.upload(&mut part_mut(&mut ab, 0, rows * all_pairs), c_host)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // On gpu0, the device columns' rows over their slots, behind the
        // upload.
        if via0.is_none() {
            device_rows(gpu, &mut ab, (p0, rows))?;
        }
        stage.end([gpu.stream(), up])?;
        let mut gamma = part_mut(&mut squares, 0, rows * n2);
        // Γᴷ: per store of `which` Y_(Q i),n = Σ_p S_Q,ip R_np, then for
        // each n the rows × n_ao block 2 s Σ_i Y_(Q i),n L_mi, at Q + rows
        // (m + n_ao n).
        let mut exchange_terms = |gpu: &GpuResources,
                                  gamma: &mut PartMut<'_, f64>,
                                  beta: f64,
                                  which: Range<usize>|
         -> Status {
            let first = which.start;
            for (i, (store, &at)) in (stores.iter().zip(&p.at_pair).enumerate())
                .skip(first)
                .take(which.len())
            {
                let (l, k) = (store.left.len() / n, store.right.len() / n);
                let (li, ki) = (blas_extent("l", l)?, blas_extent("k", k)?);
                let rl = blas_extent("rows * l", rows * l)?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    rl,
                    ni,
                    ki,
                    1.0,
                    &part(&ab, rows * at, rows * l * k),
                    rl,
                    &store.right,
                    ni,
                    0.0,
                    &mut part_mut(&mut xy, 0, rows * n * l),
                    rl,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_T,
                    r,
                    ni,
                    li,
                    2.0 * store.scale,
                    &part(&xy, 0, rows * n * l),
                    r,
                    i64::from(rl),
                    &store.left,
                    ni,
                    0,
                    if i == first { beta } else { 1.0 },
                    gamma,
                    r,
                    i64::from(r) * i64::from(ni),
                    ni,
                )?;
            }
            Ok(())
        };
        // Γᴶ = Σ d ⊗ vec D over the batch's rows, each of `which` pairs'
        // d and D, added at `beta`.
        let coulomb_term = |gpu: &GpuResources,
                            gamma: &mut PartMut<'_, f64>,
                            beta: f64,
                            which: Range<usize>|
         -> Status {
            for (i, (fitted, density)) in coulomb[which].iter().enumerate() {
                let d_rows = part(fitted, p0, rows);
                let beta = if i == 0 { beta } else { 1.0 };
                gpu.gemm(
                    OP_N, OP_N, r, n2i, 1, 1.0, &d_rows, r, density, 1, beta, gamma, r,
                )?;
            }
            Ok(())
        };
        let mut uploads = Vec::new();
        let stage = scope!(trace, "gamma");
        let stage = if p.split {
            // With no pair Γᴶ is zero and its term adds nothing: no gemm
            // and no launch.
            let stage = if coulomb.is_empty() {
                stage
            } else {
                for i in 0..n_dens {
                    let mut gamma = part_mut(&mut squares, i * rows * n2, rows * n2);
                    coulomb_term(gpu, &mut gamma, 0.0, pairs_of(i))?;
                }
                stage.end([gpu.stream()])?;
                // The launches read Γ: the ring stream forked behind it.
                let stage = scope!(trace, "launches");
                ring.fork_from(gpu.stream())?;
                uploads.extend(launch_batch(
                    kernel,
                    records,
                    (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                    (
                        &mut cells_dev,
                        &part(&squares, 0, n_dens * rows * n2),
                        (rows, n_dens),
                        &mut part_mut(acc, 0, n_dens * len),
                    ),
                )?);
                // Γᴷ overwrites the squares the launches read: the GPU's
                // stream joined behind them first.
                for flight in uploads.drain(..) {
                    drop(ring_wait!(flight)?);
                }
                ring.record_join()?;
                ring.join_into(gpu.stream())?;
                stage.end([gpu.stream(), up])?;
                scope!(trace, "gamma")
            };
            for i in 0..n_dens {
                let mut gamma = part_mut(&mut squares, i * rows * n2, rows * n2);
                exchange_terms(gpu, &mut gamma, 0.0, stores_of(i))?;
            }
            stage.end([gpu.stream()])?;
            // The launches read Γ: the ring stream forked behind it.
            let stage = scope!(trace, "launches");
            ring.fork_from(gpu.stream())?;
            uploads.extend(launch_batch(
                kernel,
                records,
                (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                (
                    &mut cells_dev,
                    &part(&squares, 0, n_dens * rows * n2),
                    (rows, n_dens),
                    &mut part_mut(acc, n_dens * len, n_dens * len),
                ),
            )?);
            stage
        } else if n_dens > 1 {
            // Each store its own density: its Γᴷ, then its pairs' Γᴶ.
            for i in 0..n_dens {
                let mut gamma = part_mut(&mut squares, i * rows * n2, rows * n2);
                exchange_terms(gpu, &mut gamma, 0.0, stores_of(i))?;
                coulomb_term(gpu, &mut gamma, 1.0, pairs_of(i))?;
            }
            stage.end([gpu.stream()])?;
            // The launches read Γ: the ring stream forked behind it.
            let stage = scope!(trace, "launches");
            ring.fork_from(gpu.stream())?;
            uploads.extend(launch_batch(
                kernel,
                records,
                (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                (
                    &mut cells_dev,
                    &part(&squares, 0, n_dens * rows * n2),
                    (rows, n_dens),
                    &mut part_mut(acc, 0, n_dens * len),
                ),
            )?);
            stage
        } else {
            // Both kernels are linear in Γ: one pass over Γᴶ + Γᴷ.
            exchange_terms(gpu, &mut gamma, 0.0, 0..stores.len())?;
            let beta = if stores.is_empty() { 0.0 } else { 1.0 };
            coulomb_term(gpu, &mut gamma, beta, pairs_of(0))?;
            stage.end([gpu.stream()])?;
            // The launches read Γ: the ring stream forked behind it.
            let stage = scope!(trace, "launches");
            ring.fork_from(gpu.stream())?;
            uploads.extend(launch_batch(
                kernel,
                records,
                (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                (
                    &mut cells_dev,
                    &part(&squares, 0, rows * n2),
                    (rows, 1),
                    &mut part_mut(acc, 0, len),
                ),
            )?);
            stage
        };
        // The batch's cells and rows of c home: every copy into the room
        // has run, so the next batch may write it.
        let c_host = ring_wait!(c_up)?;
        for flight in uploads {
            drop(ring_wait!(flight)?);
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        h_ab = Some(c_host);
        stage.end([gpu.stream(), up])?;
    }
    Ok(())
}

/// What every batch's launches read: the dimensions, the orbital and aux
/// bases, the bra records, and the aux records with each aux shell's
/// record prefix, first function and atom.
type Records<'r, 'a> = (
    &'r EriDims,
    (&'r BasisSet, &'r BasisSet),
    &'r BraRecords<'a>,
    (&'r DeviceScratch<'a, f64>, &'r [i32], &'r [i32], &'r [i32]),
);

/// One batch's launches of `kernel` on `ring`'s stream: each launch of
/// `ls`, largest kernel stack first, a class's kept pairs against the
/// batch's aux shells `shells` of one momentum, adding its sum over the batch's `rows` of `gamma` into
/// `acc`, for each of `n_dens` densities (the gradient's and the
/// Hessian's past one):
/// `gamma`'s slabs of `rows × n_ao²` into `acc`'s of [`Kernel::len`]. Each launch's cells are cut into sub-cells at the kernel's
/// target ([`Split`], `docs/gpu_layer.md`, "Deep contractions"), and made
/// as kernel launches of at most `slot` sub-cells each, one after the
/// other on the stream: each written into the pinned staging (`gl`'s
/// `h_cells`) once the one before it has gone up, and uploaded by the
/// binding into `cells`. The kernels add, so a cell's sub-cells, in any
/// launches, sum to it. Returns the upload still in flight.
#[expect(clippy::type_complexity, reason = "a private helper's inputs, grouped")]
fn launch_batch<'s>(
    kernel: Kernel,
    (d, (basis, aux), bra, (aux_dev, aux_rec, aux_sph, aux_atom)): Records<'_, '_>,
    (ring, pinned, (gl, slot), ls, shells, kept): (
        &'s ForkStream,
        &mut PinnedBuf<u8>,
        (&GradientLayout, usize),
        &[(usize, i32, usize)],
        &Range<usize>,
        &[Vec<[i32; 6]>],
    ),
    (cells, gamma, (rows, n_dens), acc): (
        &mut DeviceTenant<i32>,
        &Part<'_, f64>,
        (usize, usize),
        &mut PartMut<'_, f64>,
    ),
) -> Result<Option<Pending<'s, PinnedTenant<i32>>>> {
    let p0 = blas_extent("aux_funcs(aux, shells).start", aux_funcs(aux, shells).start)?;
    let n_atom = basis.natoms() as usize;
    let mut flight: Option<Pending<'s, PinnedTenant<i32>>> = None;
    let physical = ring.stream().physical();
    let mut order = (ls.iter())
        .map(|&(c, lp, _)| {
            let class = &d.classes[c];
            let stack = kernel.stack(physical, (class.la, class.lb, lp), n_dens)?;
            Ok((stack, c, lp))
        })
        .collect::<Result<Vec<_>>>()?;
    order.sort_by_key(|&(stack, ..)| std::cmp::Reverse(stack));
    for (_, c, lp) in order {
        let class = &d.classes[c];
        let of_l: Vec<usize> = shells
            .clone()
            .filter(|&s| aux.shells()[s].angular_momentum() == lp)
            .collect();
        let n_bra = |p: &[i32; 6]| usize::try_from(p[1] - p[0]).unwrap_or(0);
        let n_aux = |s: usize| usize::try_from(aux_rec[s + 1] - aux_rec[s]).unwrap_or(0);
        let work = kept[c].iter().map(n_bra).sum::<usize>()
            * of_l.iter().map(|&s| n_aux(s)).sum::<usize>();
        let split = Split::over(work, kernel.target());
        let mut left: usize = (kept[c].iter())
            .map(|p| {
                of_l.iter()
                    .map(|&s| split.count(n_bra(p), n_aux(s)))
                    .sum::<usize>()
            })
            .sum();
        let mut sub = CellRun::new(&kept[c], &of_l, (aux_rec, aux_sph, aux_atom, p0), split);
        while left > 0 {
            let n_cell = left.min(slot);
            left -= n_cell;
            // The staging is written once its last upload has run.
            if let Some(up) = flight.take() {
                drop(ring_wait!(up)?);
            }
            let cells_scope = scope!(trace, "cells");
            let mut h = pinned.tenant(&gl.p.span::<i32>(gl.h_cells, GRADIENT_CELL_FIELDS * n_cell));
            sub.write(&mut h, n_cell);
            drop(cells_scope);
            let class_l = (class.la, class.lb, lp);
            let dims = (d.n_ao, rows, n_atom);
            let (n_rec, rec, n_aux_rec) = (class.n_rec, &bra.rec_f[c], d.n_aux_prim);
            let stream = ring.stream();
            flight = Some(match kernel {
                Kernel::Gradient => three_center_gradient_class(
                    stream,
                    class_l,
                    n_rec,
                    rec,
                    n_aux_rec,
                    aux_dev,
                    n_cell,
                    h,
                    cells,
                    (dims.0, dims.1, dims.2, n_dens),
                    gamma,
                    acc,
                )?,
                Kernel::Hessian => three_center_hessian_class(
                    stream,
                    class_l,
                    n_rec,
                    rec,
                    n_aux_rec,
                    aux_dev,
                    n_cell,
                    h,
                    cells,
                    (dims.0, dims.1, dims.2, n_dens),
                    gamma,
                    acc,
                )?,
                Kernel::Cubic => three_center_cubic_class(
                    stream, class_l, n_rec, rec, n_aux_rec, aux_dev, n_cell, h, cells, dims, gamma,
                    acc,
                )?,
            });
        }
    }
    Ok(flight)
}

/// One launch's sub-cells in order, pair by pair, shell by shell, each
/// cell's sub-cells by [`Split::cut`], written a kernel launch's worth at
/// a time into the staging's ten field columns. A pair none of whose
/// cells is cut is one run over the launch's aux shells, written a field
/// at a time as fills of the pair's fields and copies of the shells': the
/// host's write was most of an A100's pass two (`docs/gradient.md`, "What
/// the landed pass measures").
struct CellRun<'a> {
    /// The class's kept pairs: record range, spherical offsets, atoms.
    pairs: &'a [[i32; 6]],
    /// The launch's aux shells' fields, a column each: first and last
    /// record, spherical offset in the batch, atom.
    shells: [Vec<i32>; 4],
    /// The most aux records of any of the launch's shells.
    most_aux: usize,
    split: Split,
    /// The next sub-cell: its pair and its place in the pair's run.
    pair: usize,
    at: usize,
    /// The current pair's sub-cells, when its cells are cut.
    cut: Vec<[i32; GRADIENT_CELL_FIELDS]>,
}

impl<'a> CellRun<'a> {
    /// The sub-cells of `pairs` against the aux shells `of_l`, each
    /// shell's fields read from the aux records' prefix, spherical offset
    /// (less the batch's first function `p0`) and atom.
    fn new(
        pairs: &'a [[i32; 6]],
        of_l: &[usize],
        (aux_rec, aux_sph, aux_atom, p0): (&[i32], &[i32], &[i32], i32),
        split: Split,
    ) -> Self {
        let shells = [
            of_l.iter().map(|&s| aux_rec[s]).collect(),
            of_l.iter().map(|&s| aux_rec[s + 1]).collect(),
            of_l.iter().map(|&s| aux_sph[s] - p0).collect(),
            of_l.iter().map(|&s| aux_atom[s]).collect(),
        ];
        let most_aux = (of_l.iter())
            .map(|&s| usize::try_from(aux_rec[s + 1] - aux_rec[s]).unwrap_or(0))
            .max()
            .unwrap_or(0);
        CellRun {
            pairs,
            shells,
            most_aux,
            split,
            pair: 0,
            at: 0,
            cut: Vec::new(),
        }
    }

    /// The next `n_cell` sub-cells into `h`, field `f` of the `k`-th at
    /// `f n_cell + k`.
    ///
    /// # Panics
    ///
    /// If `h` is shorter than ten fields of `n_cell`, or fewer than
    /// `n_cell` sub-cells are left.
    fn write(&mut self, h: &mut [i32], n_cell: usize) {
        let n_s = self.shells[0].len();
        let mut k = 0;
        while k < n_cell {
            let pair = self.pairs[self.pair];
            let n_bra = usize::try_from(pair[1] - pair[0]).unwrap_or(0);
            // A cell is whole when its record products are at most the
            // split's, so a pair is when its widest aux shell's is.
            let len = if self.split.count(n_bra, self.most_aux) == 1 {
                let len = (n_s - self.at).min(n_cell - k);
                let run = self.at..self.at + len;
                let [first, last, sph, atom] = &self.shells;
                for (f, fill) in [(0, pair[0]), (1, pair[1]), (4, pair[2]), (5, pair[3])]
                    .into_iter()
                    .chain([(7, pair[4]), (8, pair[5])])
                {
                    h[f * n_cell + k..][..len].fill(fill);
                }
                for (f, column) in [(2, first), (3, last), (6, sph), (9, atom)] {
                    h[f * n_cell + k..][..len].copy_from_slice(&column[run.clone()]);
                }
                if self.at + len == n_s {
                    (self.pair, self.at) = (self.pair + 1, 0);
                } else {
                    self.at += len;
                }
                len
            } else {
                if self.at == 0 {
                    self.cut_pair(pair);
                }
                let len = (self.cut.len() - self.at).min(n_cell - k);
                for (i, fields) in self.cut[self.at..][..len].iter().enumerate() {
                    for (f, &v) in fields.iter().enumerate() {
                        h[f * n_cell + k + i] = v;
                    }
                }
                if self.at + len == self.cut.len() {
                    (self.pair, self.at) = (self.pair + 1, 0);
                } else {
                    self.at += len;
                }
                len
            };
            k += len;
        }
    }

    /// Every sub-cell of `pair`, shell by shell, into `self.cut`.
    fn cut_pair(&mut self, pair: [i32; 6]) {
        let [first, last, sph, atom] = &self.shells;
        self.cut.clear();
        for j in 0..first.len() {
            for (b, a) in self.split.cut(pair[0]..pair[1], first[j]..last[j]) {
                self.cut.push([
                    b.start, b.end, a.start, a.end, pair[2], pair[3], sph[j], pair[4], pair[5],
                    atom[j],
                ]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! A launch's cells against [`Split::cut`] (host arithmetic, no device).
    #![expect(clippy::cast_sign_loss, reason = "test sizes are literals")]

    use super::*;

    /// A launch's sub-cells as [`CellRun`] writes them, a kernel launch of
    /// `slot` at a time, are the cells pair by pair and shell by shell,
    /// each cut by [`Split::cut`]: the order, the ten fields and the
    /// columns of the staging, with pairs whole and cut and runs ended
    /// inside a pair.
    #[test]
    fn a_launchs_cells_are_written_in_order_a_slot_at_a_time() {
        // Bra records [lo, hi), offsets, atoms; aux shells of 2 to 40 records.
        let pairs: Vec<[i32; 6]> = (0..9)
            .map(|i| [10 * i, 10 * i + 1 + 7 * (i % 4), 3 * i, 5 * i, i % 3, i % 2])
            .collect();
        let aux_rec = [0, 2, 5, 45, 49, 60, 61, 63];
        let aux_sph = [7, 9, 12, 20, 29, 40, 41];
        let aux_atom = [0, 0, 1, 1, 2, 2, 3];
        let of_l = [1usize, 2, 4, 6];
        let p0 = 7;
        let work = pairs.iter().map(|p| (p[1] - p[0]) as usize).sum::<usize>()
            * of_l
                .iter()
                .map(|&s| (aux_rec[s + 1] - aux_rec[s]) as usize)
                .sum::<usize>();
        for target in [1, 3, 40, 100_000] {
            let split = Split::over(work, target);
            let want: Vec<[i32; GRADIENT_CELL_FIELDS]> = (pairs.iter())
                .flat_map(|pair| {
                    of_l.iter().flat_map(move |&s| {
                        (split.cut(pair[0]..pair[1], aux_rec[s]..aux_rec[s + 1])).map(
                            move |(b, a)| {
                                [
                                    b.start,
                                    b.end,
                                    a.start,
                                    a.end,
                                    pair[2],
                                    pair[3],
                                    aux_sph[s] - p0,
                                    pair[4],
                                    pair[5],
                                    aux_atom[s],
                                ]
                            },
                        )
                    })
                })
                .collect();
            for slot in [1, 3, 4, 7, want.len()] {
                let mut run =
                    CellRun::new(&pairs, &of_l, (&aux_rec, &aux_sph, &aux_atom, p0), split);
                let mut got = Vec::new();
                let mut left = want.len();
                while left > 0 {
                    let n_cell = left.min(slot);
                    left -= n_cell;
                    let mut h: Vec<i32> =
                        std::iter::repeat_n(-1, GRADIENT_CELL_FIELDS * n_cell).collect();
                    run.write(&mut h, n_cell);
                    got.extend((0..n_cell).map(|k| std::array::from_fn(|f| h[f * n_cell + k])));
                }
                assert_eq!(got, want, "target {target}, slot {slot}");
            }
        }
    }
}
