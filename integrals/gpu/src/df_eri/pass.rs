//! One GPU's part of a J/K pass: its share of B's rows, resident or
//! through the pass's ring, contracted with each density.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceTenant, PinnedTenant};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, part, part_mut, wwr_blas_fill_mode, wwr_blas_operation,
};
use fb_integrals_sys::{GatherTables, gather_tables, packed_gather};

use super::layout::{JkLayout, class_of};
use super::manager::GpuState;
use super::rotation::rotate;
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
/// of `d` (D, the occupied orbitals of `D = 2 C Cᵀ`, or a left factor
/// against the shared right one) into its fragment of each sum, weighed
/// by `weights`, each sum's `(j, k)`: each density in turn on one aux
/// batch's squares, which are uploaded and gathered once for all of them.
/// The share's first `resident.0` rows are the GPU's resident ones,
/// batched apart from the rest: gathered where they lie, and uploaded
/// there first when `resident.1`, the first pass since B was built, with
/// B's fp32 copy's rows beside them from `b`'s second when it is given
/// (`[eri] fp32_copy`). gpu0
/// reads the caller's matrices (`here`), every other GPU its copies. The
/// uploads and gathers go on the manager's streams, one per
/// ring buffer, the contractions on the GPU's stream, each ring buffer joined into
/// it behind its gather and forked from it behind its contraction; every
/// copy on the manager's streams has run when it returns. Each ring
/// buffer's gather tables are checked and uploaded once, at its first
/// batch, on its stream, and every gather on it reads them
/// ([`GatherTables`]).
#[allow(clippy::too_many_arguments, reason = "a manager's inner task")]
pub(crate) fn gpu_pass(
    d: &EriDims,
    basis: &BasisSet,
    (b, b32): (&[f64], Option<&[f32]>),
    share: Range<usize>,
    resident: (usize, bool),
    width: usize,
    gpu: &mut GpuResources,
    st: &mut GpuState,
    l: &JkLayout,
    here: Option<&[Density<'_>]>,
    densities: &[Density<'_>],
    weights: &[(&[f64], &[f64])],
) -> Status {
    let (n, n_col) = (d.n_ao, d.n_col);
    let n2 = n * n;
    let depth = l.staging.len();
    let gather_weights = st.buf.tenant(&l.r.span::<f64>(l.weights, n_col));
    let staged: Vec<_> = densities
        .iter()
        .zip(&l.d)
        .map(|(m, &at)| st.buf.tenant(&l.r.span::<f64>(at, m.matrix().len())))
        .collect();
    let right = densities.iter().find_map(|m| m.right());
    let staged_right = right.map(|r| st.buf.tenant(&l.r.span::<f64>(l.right, r.len())));
    let mut sums: Vec<_> = (l.sums.iter().take(weights.len()))
        .map(|&at| st.buf.tenant(&l.r.span::<f64>(at, n2)))
        .collect();
    let cols = densities
        .iter()
        .map(|m| m.cols().unwrap_or(n))
        .max()
        .unwrap_or(0);
    let shared = right.map_or(0, |r| r.len() / n.max(1));
    let mut bd = st.buf.tenant(&l.r.span::<f64>(l.bd, width * n * cols));
    let mut x = st.buf.tenant(&l.r.span::<f64>(l.x, width * n * shared));
    let mut gamma = st.buf.tenant(&l.r.span::<f64>(l.gamma, width));
    // Each density as this GPU reads it: the caller's on gpu0, its copies
    // on every other.
    let dms: Vec<Density<'_>> = match here {
        Some(h) => h.to_vec(),
        None => (densities.iter().zip(&staged))
            .map(|(m, c)| {
                let c = part(c, 0, m.matrix().len());
                match *m {
                    Density::Dense(_) => Density::Dense(c),
                    Density::Occupied(_, k) => Density::Occupied(c, k),
                    Density::Shared(_, r, k) => Density::Shared(
                        c,
                        part(
                            staged_right
                                .as_ref()
                                .expect("a factor's right factor is copied"),
                            0,
                            r.len(),
                        ),
                        k,
                    ),
                }
            })
            .collect(),
    };
    for s in &mut sums {
        gpu.stream().zero(s)?;
    }
    let mut buffers: Vec<_> = (0..depth)
        .map(|s| {
            (
                st.buf.tenant(&l.r.span::<f64>(l.staging[s], width * n_col)),
                st.buf.tenant(&l.r.span::<f64>(l.squares[s], width * n2)),
            )
        })
        .collect();
    // Each buffer's gather tables on the device, until its first batch
    // hands them to its `GatherTables`.
    let mut t_devs: Vec<Option<DeviceTenant<i32>>> = (0..depth)
        .map(|s| Some(st.buf.tenant(&l.r.span::<i32>(l.tables[s], 2 * n_col))))
        .collect();
    let mut gathers: Vec<Option<GatherTables<'_, DeviceTenant<i32>>>> =
        (0..depth).map(|_| None).collect();
    // Each buffer's pinned ends: the gather tables, written at its first
    // batch, and the rows of B.
    type Home = (Option<PinnedTenant<i32>>, Option<PinnedTenant<f64>>);
    let mut homes: Vec<Home> = (0..depth)
        .map(|s| {
            let t = st.pinned.tenant(&l.p.span::<i32>(l.h_tables[s], 2 * n_col));
            let p = st
                .pinned
                .tenant(&l.p.span::<f64>(l.h_packed[s], width * n_col));
            (Some(t), Some(p))
        })
        .collect();
    let (resident_rows, fill) = resident;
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
    let ring = &st.ring;
    let on_device = &mut st.resident;
    let on_device32 = &mut st.resident32;
    let pinned = &mut st.pinned;
    rotate(
        depth,
        batches,
        &mut homes,
        |homes, s, (first, end)| {
            let fork = &ring[s];
            let up = fork.stream();
            let rows = width.min(end - first);
            let len = n_col * rows;
            // The buffer's first batch of the pass: its gather tables,
            // checked and uploaded on its stream ahead of every gather
            // through them, their copy in flight with the batch's.
            let tables = match gathers[s] {
                Some(_) => None,
                None => {
                    let mut t = homes[s].0.take().expect("the buffer's tables are home");
                    pair_columns(d, basis, |c, m, nn, _| {
                        t[c] = m;
                        t[n_col + c] = nn;
                    });
                    let dev = t_devs[s]
                        .take()
                        .expect("the buffer's device tables are unused");
                    let (g, uploaded) = gather_tables(up, (n, n_col), t, dev)?;
                    gathers[s] = Some(g);
                    Some(uploaded)
                }
            };
            // The share's first rows are the resident ones: this batch's
            // place among them.
            let at = n_col * (first - share.start);
            let is_resident = first < cut;
            let (staging, squares) = &mut buffers[s];
            // A resident batch's rows make no upload.
            let packed = if is_resident && !fill {
                None
            } else {
                let mut packed = homes[s].1.take().expect("the buffer's rows are home");
                packed[..len].copy_from_slice(&b[n_col * first..][..len]);
                match (is_resident, b32) {
                    // Filling the fp32 copy's resident rows too: the
                    // buffer's pinned rows carry the f64 rows up, then,
                    // that upload run, the f32 ones, and come home.
                    (true, Some(b32)) => {
                        let up64 = up.upload(&mut part_mut(on_device, at, len), packed)?;
                        drop(ring_wait!(up64)?);
                        let rows = l.p.span::<f32>(l.h_packed[s], len);
                        let mut narrow = pinned.tenant(&rows);
                        narrow.copy_from_slice(&b32[n_col * first..][..len]);
                        let up32 = up.upload(&mut part_mut(on_device32, at, len), narrow)?;
                        drop(ring_wait!(up32)?);
                        let home = l.p.span::<f64>(l.h_packed[s], width * n_col);
                        homes[s].1 = Some(pinned.tenant(&home));
                        None
                    }
                    (true, None) => Some(up.upload(&mut part_mut(on_device, at, len), packed)?),
                    (false, _) => Some(up.upload(&mut part_mut(staging, 0, len), packed)?),
                }
            };
            let rows_of_b = if is_resident {
                part(on_device, at, len)
            } else {
                part(staging, 0, len)
            };
            // No zero of the squares before the gather (#1998): `pair_columns`
            // walks every shell pair i <= j, screened or not (a dropped pair's
            // columns are zeros in B), so the gather stores every element of
            // each of the batch's `rows` squares, and everything below reads
            // those `rows` alone (`sq`, `contract`); what a short batch leaves
            // in the buffer past them is never read
            // (`tests::the_gather_writes_every_element_of_a_full_and_a_short_batch`).
            let mut sq = part_mut(squares, 0, rows * n2);
            let gather = gathers[s]
                .as_ref()
                .expect("made at the buffer's first batch");
            packed_gather(gather, rows, &gather_weights, &rows_of_b, &mut sq)?;
            // The contraction after the gather: the ring buffer joined into
            // the GPU's stream.
            fork.record_join()?;
            fork.join_into(gpu.stream())?;
            let sq = part(squares, 0, rows * n2);
            contract(
                gpu,
                n,
                (&sq, rows),
                &dms,
                weights,
                &mut sums,
                (&mut bd, &mut x, &mut gamma),
            )?;
            // The ring buffer's next upload and gather after this
            // contraction, which reads its squares: the ring buffer forked
            // from the GPU's stream now, behind the contraction and nothing
            // later.
            fork.fork_from(gpu.stream())?;
            Ok((packed, tables))
        },
        // The buffer's last copies have run: its pinned ends come home (a
        // resident batch past the buffer's first made none, so there is
        // nothing to wait for). Its device end waits for the contraction,
        // which the ring buffer was forked from when it was enqueued. After the last
        // batch, whoever fans out, joins: the manager's streams have run,
        // and the pinned ends are home for the next pass.
        |homes, s, (packed, tables)| {
            match (tables, packed) {
                (Some(tables), Some(packed)) => {
                    let (t, p) = ring_wait!(tables.join(packed)?)?;
                    homes[s] = (Some(t), Some(p));
                }
                (Some(tables), None) => homes[s].0 = Some(ring_wait!(tables)?),
                (None, Some(packed)) => homes[s].1 = Some(ring_wait!(packed)?),
                (None, None) => {}
            }
            Ok(())
        },
    )?;
    drop((homes, gathers, t_devs, buffers));
    for (s, (_, k)) in sums.iter_mut().zip(weights) {
        let by_syrk = (dms.iter().zip(k.iter()))
            .any(|(m, &w)| matches!(m, Density::Occupied(..)) && w != 0.0);
        if K_BY_SYRK && by_syrk {
            // K from C holds its lower triangle alone, and every other
            // term of the sum is symmetric: the upper from the lower, on
            // the GPU's stream after the last syrk, so the sum is read in
            // full.
            let ni = n as i32;
            gpu.mirror_triangle(wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER, ni, s, ni)?;
        }
    }
    // The fragments are read on the manager's first stream: it is forked
    // from the GPU's behind the contractions.
    st.ring[0].fork_from(gpu.stream())?;
    Ok(())
}

/// One aux batch's contraction, on the GPU's stream: its `rows` squares
/// `sq`, each `n × n`, with each density of `dms` into each sum of `sums`
/// that weighs its J or K, at the weights `(j, k)` of `weights`; `bd`, `x`
/// and `gamma` its scratch, the batch's `B_Q D` (or `B_Q C`, or `B_Q L`)
/// blocks, its `B_Q R` blocks and its `γ_Q`.
fn contract(
    gpu: &mut GpuResources,
    n: usize,
    (sq, rows): (&Part<'_, f64>, usize),
    dms: &[Density<'_>],
    weights: &[(&[f64], &[f64])],
    sums: &mut [DeviceTenant<f64>],
    (bd, x, gamma): (
        &mut DeviceTenant<f64>,
        &mut DeviceTenant<f64>,
        &mut DeviceTenant<f64>,
    ),
) -> Status {
    let (ni, n2i) = (n as i32, (n * n) as i32);
    let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
    let op_t = wwr_blas_operation::WWR_BLAS_OP_T;
    let lower = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
    let r = rows as i32;
    // Every B_Q times a factor of `k` columns, `m`, into `out`: the blocks
    // side by side, one n × (k rows) matrix.
    let half =
        |gpu: &mut GpuResources, m: &Part<'_, f64>, k: usize, out: &mut DeviceTenant<f64>| {
            let (ki, nk) = (k as i32, i64::from((n * k) as i32));
            gpu.gemm_strided_batched(
                op_n,
                op_n,
                ni,
                ki,
                ni,
                1.0,
                sq,
                ni,
                i64::from(n2i),
                m,
                ni,
                0,
                0.0,
                out,
                ni,
                nk,
                r,
            )
        };
    // With a shared right factor R: X_Q = B_Q R once for every density.
    if let Some((r_m, k)) = dms.iter().find_map(|m| m.right().zip(m.cols())) {
        half(gpu, &r_m, k, x)?;
    }
    for (i, &dm) in dms.iter().enumerate() {
        let on_j = || weights.iter().map(|(j, _)| j[i]);
        let on_k = || weights.iter().map(|(_, k)| k[i]);
        let wants_k = on_k().any(|w| w != 0.0);
        match dm {
            Density::Dense(m) => {
                // γ_Q = B_Q · D; K += Σ_Q (B_Q D) B_Qᵀ, the blocks side by
                // side as one n × (n rows) matrix times B's.
                gpu.gemv(op_t, n2i, r, 1.0, sq, n2i, &m, 0.0, gamma)?;
                if wants_k {
                    half(gpu, &m, n, bd)?;
                }
            }
            Density::Occupied(c, k) => {
                // With D = 2 C Cᵀ: M_Q = B_Q C, γ_Q = 2 M_Q · C, K += 2 M Mᵀ.
                half(gpu, &c, k, bd)?;
                let no = (n * k) as i32;
                gpu.gemv(op_t, no, r, 2.0, bd, no, &c, 0.0, gamma)?;
            }
            Density::Shared(l, _, k) => {
                // With D = L Rᵀ + R Lᵀ: γ_Q = 2 L · X_Q, Y_Q = B_Q L,
                // K += Y Xᵀ + X Yᵀ.
                let no = (n * k) as i32;
                gpu.gemv(op_t, no, r, 2.0, x, no, &l, 0.0, gamma)?;
                if wants_k {
                    half(gpu, &l, k, bd)?;
                }
            }
        }
        for (s, (wj, wk)) in sums.iter_mut().zip(on_j().zip(on_k())) {
            if wj != 0.0 {
                // J += Σ_Q γ_Q B_Q.
                gpu.gemv(op_n, n2i, r, wj, sq, n2i, gamma, 1.0, s)?;
            }
            if wk == 0.0 {
                continue;
            }
            match dm {
                Density::Dense(_) => {
                    gpu.gemm(op_n, op_t, ni, ni, ni * r, wk, bd, ni, sq, ni, 1.0, s, ni)?;
                }
                Density::Occupied(_, k) => {
                    let kr = k as i32 * r;
                    if K_BY_SYRK {
                        gpu.syrk(lower, op_n, ni, kr, 2.0 * wk, bd, ni, 1.0, s, ni)?;
                    } else {
                        gpu.gemm(op_n, op_t, ni, ni, kr, 2.0 * wk, bd, ni, bd, ni, 1.0, s, ni)?;
                    }
                }
                Density::Shared(_, _, k) => {
                    let kr = k as i32 * r;
                    gpu.gemm(op_n, op_t, ni, ni, kr, wk, bd, ni, x, ni, 1.0, s, ni)?;
                    gpu.gemm(op_n, op_t, ni, ni, kr, wk, x, ni, bd, ni, 1.0, s, ni)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! A pass's gather over squares full of NaN (tier 4): its tables stand
    //! on every element, so no zero goes before it.

    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its result back on the host: the harness waits, not a task"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's small host tables, outside any step's run"
    )]

    use fb_core_gpu::budget::{Backing, Caps, Ledger};
    use fb_core_gpu::device::Stream;

    use super::*;

    /// The squares of a full batch and of a short last one, gathered into
    /// a buffer every byte of which is `0xFF` (a NaN in every double), are
    /// the host's unpack of the same rows on every element, both triangles
    /// and the diagonal, with no NaN left: water in cc-pVDZ, s, p and d
    /// shells, so diagonal and off-diagonal pairs of every class.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_gather_writes_every_element_of_a_full_and_a_short_batch() {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let d = EriDims::count(&basis, None);
        let (n, n_col) = (d.n_ao, d.n_col);
        let n2 = n * n;
        // The ring buffer's width, and the two batches of five rows.
        let width = 3;

        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
        let budget = ledger.budget("test");
        let stream = Stream::new(0);

        let mut h_tables = vec![0; 2 * n_col];
        let mut h_weights = budget.pinned::<f64>(0, n_col);
        pair_columns(&d, &basis, |c, m, nn, w| {
            h_tables[c] = m;
            h_tables[n_col + c] = nn;
            h_weights[c] = w;
        });
        let mut weights = budget.device::<f64>(0, n_col);
        let h_weights = stream.upload(&mut weights, h_weights).unwrap();
        let h_weights = h_weights.sync().unwrap();
        let mut tables = budget.pinned::<i32>(0, 2 * n_col);
        tables.copy_from_slice(&h_tables);
        let t_dev = budget.device::<i32>(0, 2 * n_col);
        let (gather, tables) = gather_tables(&stream, (n, n_col), tables, t_dev).unwrap();
        drop(tables.sync().unwrap());
        let mut staging = budget.device::<f64>(0, width * n_col);
        let mut squares = budget.device::<f64>(0, width * n2);

        for (first, rows) in [(0, width), (width, width - 1)] {
            // Every column its own value, a diagonal block's upper twin
            // too: one the gather must not read.
            let mut packed = budget.pinned::<f64>(0, rows * n_col);
            for (i, v) in packed.iter_mut().enumerate() {
                *v = 1.0 + (n_col * first + i) as f64;
            }
            // The host's unpack, over NaN: the same rule as the kernel's.
            let mut want = vec![f64::NAN; rows * n2];
            for (q, square) in want.chunks_mut(n2).enumerate() {
                for c in 0..n_col {
                    let (m, nn) = (h_tables[c] as usize, h_tables[n_col + c] as usize);
                    if h_weights[c] == 2.0 || m >= nn {
                        square[nn + n * m] = packed[c + n_col * q];
                        square[m + n * nn] = packed[c + n_col * q];
                    }
                }
            }
            assert!(
                want.iter().all(|v| v.is_finite()),
                "the tables stand on every element"
            );

            // The whole buffer is NaN, the short batch's too: nothing of
            // the batch before is left to pass for a store.
            stream.fill(&mut squares, 0xFF).unwrap();
            let up = stream
                .upload(&mut part_mut(&mut staging, 0, rows * n_col), packed)
                .unwrap();
            packed_gather(
                &gather,
                rows,
                &weights,
                &part(&staging, 0, rows * n_col),
                &mut part_mut(&mut squares, 0, rows * n2),
            )
            .unwrap();
            let host = budget.pinned::<f64>(0, width * n2);
            let got = stream.download(host, &squares).unwrap().sync().unwrap();
            drop(up.sync().unwrap());

            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "rows {first}..{}: element {} of square {} is {g}, not {w}",
                    first + rows,
                    i % n2,
                    i / n2
                );
            }
            // Past a short batch's rows the gather stores nothing: a
            // consumer reads the batch's rows alone.
            assert!(
                got[rows * n2..].iter().all(|v| v.is_nan()),
                "nothing is stored past the batch's rows"
            );
        }
    }
}
