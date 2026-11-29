//! One GPU's part of a J/K pass: its share of B's rows, resident or
//! through the pass's ring, contracted with each density.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::PinnedTenant;
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, Pending, part, part_mut, wwr_blas_fill_mode,
    wwr_blas_operation,
};
use fb_integrals_sys::packed_gather;

use super::layout::{JkLayout, class_of};
use super::manager::GpuState;
use super::{Density, EriDims, K_BY_SYRK, for_each_pair};

/// Every pair column of B in order: `f(column, row m, column n, weight)`,
/// `(m, n)` its spherical AOs, the weight 1 on a diagonal pair and 2 on any
/// other. What a pass's gather tables and weights are written from.
pub(crate) fn pair_columns(d: &EriDims, basis: &BasisSet, mut f: impl FnMut(usize, i32, i32, f64)) {
    let first_col: Vec<usize> = d
        .classes
        .iter()
        .scan(0, |at, c| {
            let first = *at;
            *at += c.n_pair * c.sph();
            Some(first)
        })
        .collect();
    let mut filled: Vec<usize> = d.classes.iter().map(|_| 0).collect();
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = class_of(d, la, lb);
        let (na, nb) = (2 * la + 1, 2 * lb + 1);
        let (off_a, off_b) = (
            basis.ao_offset_sphe(bra) as i32,
            basis.ao_offset_sphe(ket) as i32,
        );
        let mut col = first_col[c] + filled[c] * d.classes[c].sph();
        for ia in 0..na {
            for ib in 0..nb {
                f(
                    col,
                    off_a + ia,
                    off_b + ib,
                    if bra == ket { 1.0 } else { 2.0 },
                );
                col += 1;
            }
        }
        filled[c] += 1;
    });
}

/// One GPU's J/K pass: its share of B's rows contracted with each density
/// of `d`, D or the `n_occ` occupied orbitals of `D = 2 C Cᵀ`, into its
/// fragments of J and K, each density's in turn on one aux batch's
/// squares: the batch is uploaded and gathered once for all of them. The
/// share's first `resident.0` rows are the GPU's resident ones, batched
/// apart from the rest: gathered where they lie, and uploaded there first when
/// `resident.1`, the first pass since B was built. gpu0
/// reads the caller's matrices (`here`), every other GPU its copies. The
/// uploads and gathers go on the manager's streams, one per
/// ring buffer, the contractions on the GPU's stream, each ring buffer joined into
/// it behind its gather and forked from it behind its contraction; everything on the manager's streams has run when it returns.
#[allow(clippy::too_many_arguments, reason = "a manager's inner task")]
pub(crate) fn gpu_pass(
    d: &EriDims,
    basis: &BasisSet,
    b: &[f64],
    share: Range<usize>,
    resident: (usize, bool),
    width: usize,
    gpu: &mut GpuResources,
    st: &mut GpuState,
    l: &JkLayout,
    here: Option<&[Density<'_>]>,
    densities: &[Density<'_>],
) -> Status {
    let (n, n_col) = (d.n_ao, d.n_col);
    let n2 = n * n;
    let depth = l.staging.len();
    let weights = st.buf.tenant(&l.r.span::<f64>(l.weights, n_col));
    let staged: Vec<_> = densities
        .iter()
        .zip(&l.d)
        .map(|(m, &at)| st.buf.tenant(&l.r.span::<f64>(at, m.matrix().len())))
        .collect();
    let mut jk: Vec<_> =
        l.j.iter()
            .zip(&l.k)
            .take(densities.len())
            .map(|(&j, &k)| {
                (
                    st.buf.tenant(&l.r.span::<f64>(j, n2)),
                    st.buf.tenant(&l.r.span::<f64>(k, n2)),
                )
            })
            .collect();
    let mut bd = st.buf.tenant(&l.r.span::<f64>(l.bd, width * n2));
    let mut gamma = st.buf.tenant(&l.r.span::<f64>(l.gamma, width));
    let dms: Vec<(Part<'_, f64>, Option<usize>)> = densities
        .iter()
        .zip(&staged)
        .enumerate()
        .map(|(i, (m, staged))| {
            let dm = here.map_or_else(|| part(staged, 0, m.matrix().len()), |h| h[i].matrix());
            (dm, m.n_occ())
        })
        .collect();
    for (jj, kk) in &mut jk {
        gpu.stream().zero(jj)?;
        gpu.stream().zero(kk)?;
    }
    let mut buffers: Vec<_> = (0..depth)
        .map(|s| {
            (
                st.buf.tenant(&l.r.span::<i32>(l.tables[s], 2 * n_col)),
                st.buf.tenant(&l.r.span::<f64>(l.staging[s], width * n_col)),
                st.buf.tenant(&l.r.span::<f64>(l.squares[s], width * n2)),
            )
        })
        .collect();
    // Each buffer's pinned ends: the gather tables, written once a pass,
    // and the rows of B.
    type Home = (Option<PinnedTenant<i32>>, Option<PinnedTenant<f64>>);
    let mut homes: Vec<Home> = (0..depth)
        .map(|s| {
            let mut t = st.pinned.tenant(&l.p.span::<i32>(l.h_tables[s], 2 * n_col));
            pair_columns(d, basis, |c, m, nn, _| {
                t[c] = m;
                t[n_col + c] = nn;
            });
            let p = st
                .pinned
                .tenant(&l.p.span::<f64>(l.h_packed[s], width * n_col));
            (Some(t), Some(p))
        })
        .collect();
    // A resident batch's rows make no upload: its tables' alone is in
    // flight.
    type Flight<'s> = (
        Option<Pending<'s, PinnedTenant<f64>>>,
        Pending<'s, PinnedTenant<i32>>,
    );
    let mut in_flight: Vec<Option<Flight<'_>>> = (0..depth).map(|_| None).collect();
    let (resident_rows, fill) = resident;
    let (ni, n2i) = (n as i32, n2 as i32);
    let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
    let op_t = wwr_blas_operation::WWR_BLAS_OP_T;
    let lower = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
    // The resident rows' batches, then the rest's.
    let cut = share.start + resident_rows;
    let batches = (share.start..cut)
        .step_by(width.max(1))
        .map(|first| (first, cut))
        .chain(
            (cut..share.end)
                .step_by(width.max(1))
                .map(|first| (first, share.end)),
        );
    for (turn, (first, end)) in batches.enumerate() {
        let s = turn % depth;
        let fork = &st.ring[s];
        let up = fork.stream();
        let rows = width.min(end - first);
        let len = n_col * rows;
        // The buffer's last upload and gather have run: its pinned ends
        // come home. Its device end waits for the contraction, which the
        // ring buffer was forked from when it was enqueued.
        match in_flight[s].take() {
            Some((Some(packed), tables)) => {
                let (t, p) = ring_wait!(tables.join(packed)?)?;
                homes[s] = (Some(t), Some(p));
            }
            Some((None, tables)) => homes[s].0 = Some(ring_wait!(tables)?),
            None => {}
        }
        let tables = homes[s].0.take().expect("the buffer's tables are home");
        // The share's first rows are the resident ones: this batch's place
        // among them.
        let at = n_col * (first - share.start);
        let is_resident = first < cut;
        let (t_dev, staging, squares) = &mut buffers[s];
        let packed = if is_resident && !fill {
            None
        } else {
            let mut packed = homes[s].1.take().expect("the buffer's rows are home");
            packed[..len].copy_from_slice(&b[n_col * first..][..len]);
            Some(if is_resident {
                up.upload(&mut part_mut(&mut st.resident, at, len), packed)?
            } else {
                up.upload(&mut part_mut(staging, 0, len), packed)?
            })
        };
        let rows_of_b = if is_resident {
            part(&st.resident, at, len)
        } else {
            part(staging, 0, len)
        };
        let mut sq = part_mut(squares, 0, rows * n2);
        let tables = packed_gather(
            up,
            (n, n_col, rows),
            tables,
            t_dev,
            &weights,
            &rows_of_b,
            &mut sq,
        )?;
        // The contraction after the gather: the ring buffer joined into the
        // GPU's stream.
        fork.record_join()?;
        fork.join_into(gpu.stream())?;
        let sq = part(squares, 0, rows * n2);
        let r = rows as i32;
        for (&(dm, n_occ), (jj, kk)) in dms.iter().zip(&mut jk) {
            if let Some(n_occ) = n_occ {
                // With D = 2 C Cᵀ: every B_Q C in one batched gemm, the blocks
                // side by side as one n × (n_occ rows) matrix M; gamma_Q =
                // B_Q · D = 2 (B_Q C) · C, J += Σ_Q gamma_Q B_Q, K += 2 M Mᵀ:
                // a syrk on CUDA, a gemm on HIP ([`K_BY_SYRK`]).
                let (oi, no) = (n_occ as i32, (n * n_occ) as i32);
                gpu.gemm_strided_batched(
                    op_n,
                    op_n,
                    ni,
                    oi,
                    ni,
                    1.0,
                    &sq,
                    ni,
                    i64::from(n2i),
                    &dm,
                    ni,
                    0,
                    0.0,
                    &mut bd,
                    ni,
                    i64::from(no),
                    r,
                )?;
                gpu.gemv(op_t, no, r, 2.0, &bd, no, &dm, 0.0, &mut gamma)?;
                gpu.gemv(op_n, n2i, r, 1.0, &sq, n2i, &gamma, 1.0, jj)?;
                if K_BY_SYRK {
                    gpu.syrk(lower, op_n, ni, oi * r, 2.0, &bd, ni, 1.0, kk, ni)?;
                } else {
                    gpu.gemm(
                        op_n,
                        op_t,
                        ni,
                        ni,
                        oi * r,
                        2.0,
                        &bd,
                        ni,
                        &bd,
                        ni,
                        1.0,
                        kk,
                        ni,
                    )?;
                }
            } else {
                // gamma_Q = B_Q · D, J += Σ_Q gamma_Q B_Q; K += Σ_Q (B_Q D)
                // B_Qᵀ, every B_Q D in one batched gemm, then the blocks side by
                // side as one n × (n rows) matrix times B's.
                gpu.gemv(op_t, n2i, r, 1.0, &sq, n2i, &dm, 0.0, &mut gamma)?;
                gpu.gemv(op_n, n2i, r, 1.0, &sq, n2i, &gamma, 1.0, jj)?;
                gpu.gemm_strided_batched(
                    op_n,
                    op_n,
                    ni,
                    ni,
                    ni,
                    1.0,
                    &sq,
                    ni,
                    i64::from(n2i),
                    &dm,
                    ni,
                    0,
                    0.0,
                    &mut bd,
                    ni,
                    i64::from(n2i),
                    r,
                )?;
                gpu.gemm(
                    op_n,
                    op_t,
                    ni,
                    ni,
                    ni * r,
                    1.0,
                    &bd,
                    ni,
                    &sq,
                    ni,
                    1.0,
                    kk,
                    ni,
                )?;
            }
        }
        // The ring buffer's next upload and gather after this contraction, which
        // reads its squares: the ring buffer forked from the GPU's stream now,
        // behind the contraction and nothing later.
        fork.fork_from(gpu.stream())?;
        in_flight[s] = Some((packed, tables));
    }
    // Whoever fans out, joins: the manager's streams have run, and the
    // pinned ends are home for the next pass.
    for (packed, tables) in in_flight.into_iter().flatten() {
        match packed {
            Some(packed) => drop(ring_wait!(tables.join(packed)?)?),
            None => drop(ring_wait!(tables)?),
        }
    }
    drop((homes, buffers));
    for ((_, n_occ), (_, kk)) in dms.iter().zip(&mut jk) {
        if K_BY_SYRK && n_occ.is_some() {
            // K from C holds its lower triangle alone: the upper from it,
            // on the GPU's stream after the last syrk, so the fragment is
            // read in full.
            gpu.mirror_triangle(lower, ni, kk, ni)?;
        }
    }
    // The fragments are read on the manager's first stream: it is forked
    // from the GPU's behind the contractions.
    st.ring[0].fork_from(gpu.stream())?;
    Ok(())
}
