//! One GPU's part of a J/K call: its share of B's rows, resident or
//! through the pass's ring, contracted with each density.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedTenant, Plain};
use fb_core_gpu::device::{
    Blas, DeviceSlice, GpuResources, LOWER, OP_N, OP_T, Part, Pending, Stream, blas_extent, part,
    part_mut,
};
use fb_core_gpu::scope;
use fb_integrals_sys::{GatherTables, Gathered, gather_tables, packed_gather};

use super::layout::{JkLayout, bd_cols, class_of};
use super::manager::GpuState;
use super::rotation::rotate;
use super::{Density, EriDims, for_each_pair};

/// Calls `f(column, row m, column n, weight)` for every pair column of B in
/// order.
///
/// `(m, n)` are its spherical AOs, the weight 1 on a diagonal pair and 2 on
/// any other. What a pass's gather tables and weights are written from, and
/// what reads B's columns as the AO pairs they hold
/// ([`EriManager::b`](super::EriManager::b)): `γ_Q = Σ w B_{Q,col} D_mn`.
/// `d` and `basis` are the ones the manager was built for.
pub fn pair_columns(d: &EriDims, basis: &BasisSet, mut f: impl FnMut(usize, i32, i32, f64)) {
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
        #[expect(
            clippy::cast_possible_wrap,
            reason = "the manager's records are formed first, and BraRecords::form's check holds an AO's offset to an i32"
        )]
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

/// A pass's precision, its batch tenants' element: `f64`, the fp64 pass,
/// or `f32`, the fp32 pass, which reads B's fp32 copy and folds each
/// batch's J and K into the fp64 sums ("The fp32 pass", on
/// [`EriManager`](super::EriManager)).
pub(crate) trait Element: Blas + Gathered + Plain {
    /// The rows of B in this precision: `b`, or its fp32 copy `b32`.
    fn host<'a>(b: &'a [f64], b32: Option<&'a [f32]>) -> &'a [Self];
    /// A GPU's resident rows in this precision.
    fn resident<'a>(
        r: &'a mut DeviceBuf<f64>,
        r32: &'a mut DeviceBuf<f32>,
    ) -> &'a mut DeviceBuf<Self>;
    /// One aux batch's contraction into the sums ([`contract`] or
    /// [`contract32`]); `cast` the densities cast to `f32` and the batch's
    /// J or K, for the fp32 pass alone.
    #[expect(clippy::too_many_arguments, reason = "a pass's inner task")]
    fn contract(
        gpu: &GpuResources,
        n: usize,
        sq: (&Part<'_, Self>, usize),
        dms: &[Density<'_>],
        weights: &[(&[f64], &[f64])],
        sums: &mut [DeviceTenant<f64>],
        scratch: (
            &mut DeviceTenant<Self>,
            &mut DeviceTenant<Self>,
            &mut DeviceTenant<Self>,
        ),
        cast: Option<&mut Cast32>,
    ) -> Status;
}

/// An fp32 pass's densities on one GPU, each cast to `f32` once a pass,
/// the shared right factor's cast, and the batch's J or K in `f32`.
pub(crate) struct Cast32 {
    d: Vec<DeviceTenant<f32>>,
    right: Option<DeviceTenant<f32>>,
    jk: DeviceTenant<f32>,
}

impl Element for f64 {
    fn host<'a>(b: &'a [f64], _: Option<&'a [f32]>) -> &'a [Self] {
        b
    }

    fn resident<'a>(
        r: &'a mut DeviceBuf<f64>,
        _: &'a mut DeviceBuf<f32>,
    ) -> &'a mut DeviceBuf<Self> {
        r
    }

    fn contract(
        gpu: &GpuResources,
        n: usize,
        sq: (&Part<'_, Self>, usize),
        dms: &[Density<'_>],
        weights: &[(&[f64], &[f64])],
        sums: &mut [DeviceTenant<f64>],
        scratch: (
            &mut DeviceTenant<Self>,
            &mut DeviceTenant<Self>,
            &mut DeviceTenant<Self>,
        ),
        _: Option<&mut Cast32>,
    ) -> Status {
        contract(gpu, n, sq, dms, weights, sums, scratch)
    }
}

impl Element for f32 {
    fn host<'a>(_: &'a [f64], b32: Option<&'a [f32]>) -> &'a [Self] {
        // INVARIANT: `build_jk` refuses an fp32 pass without the copy.
        b32.expect("an fp32 pass reads B's fp32 copy")
    }

    fn resident<'a>(
        _: &'a mut DeviceBuf<f64>,
        r32: &'a mut DeviceBuf<f32>,
    ) -> &'a mut DeviceBuf<Self> {
        r32
    }

    fn contract(
        gpu: &GpuResources,
        n: usize,
        sq: (&Part<'_, Self>, usize),
        dms: &[Density<'_>],
        weights: &[(&[f64], &[f64])],
        sums: &mut [DeviceTenant<f64>],
        scratch: (
            &mut DeviceTenant<Self>,
            &mut DeviceTenant<Self>,
            &mut DeviceTenant<Self>,
        ),
        cast: Option<&mut Cast32>,
    ) -> Status {
        // INVARIANT: an fp32 pass's layout has its cast regions, carved
        // by `gpu_pass` at its start.
        let cast = cast.expect("an fp32 pass casts its densities");
        contract32(gpu, n, sq, dms, weights, sums, scratch, cast)
    }
}

/// One GPU's J/K call in precision `T`: its share of B's rows contracted
/// with each density
/// of `d` (D, the occupied orbitals of `D = 2 C Cᵀ`, or a left factor
/// against the shared right one) into its fragment of each sum, weighed
/// by `weights`, each sum's `(j, k)`: each density in turn on one aux
/// batch's squares, which are uploaded and gathered once for all of them.
/// The share's first `resident` rows are the GPU's resident ones, whole
/// on it (the build placed them, or the fill, `Slab::fill`),
/// batched apart from the rest and gathered where they lie. The streamed
/// rows are `T`'s: B's, or its fp32 copy's (`[eri] fp32_copy`). gpu0
/// reads the caller's matrices (`here`), every other GPU its copies; an
/// fp32 pass casts them to `f32` on the GPU's stream first. The
/// uploads and gathers go on the manager's streams, one per
/// ring buffer, the contractions on the GPU's stream, each ring buffer joined into
/// it behind its gather and forked from it behind its contraction; every
/// copy on the manager's streams has run when it returns. Each ring
/// buffer's gather tables are checked and uploaded once, at its first
/// batch, on its stream, and every gather on it reads them
/// ([`GatherTables`]).
#[expect(clippy::too_many_arguments, reason = "a manager's inner task")]
#[expect(
    clippy::too_many_lines,
    reason = "one ring's life: its tables, its turns and its halved sums share the buffers and streams"
)]
pub(crate) fn gpu_pass<T: Element>(
    d: &EriDims,
    basis: &BasisSet,
    (b, b32): (&[f64], Option<&[f32]>),
    share: Range<usize>,
    resident: usize,
    width: usize,
    gpu: &GpuResources,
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
    // The copies a GPU past gpu0 reads; gpu0 reads the caller's, and on
    // one GPU the layout holds none.
    let staged: Vec<_> = match here {
        Some(_) => Vec::new(),
        None => (densities.iter().zip(&l.d))
            .map(|(m, &at)| st.buf.tenant(&l.r.span::<f64>(at, m.matrix().len())))
            .collect(),
    };
    let right = densities.iter().find_map(|m| m.right());
    let staged_right = right.map(|r| st.buf.tenant(&l.r.span::<f64>(l.right, r.len())));
    let mut sums: Vec<_> = (l.sums.iter().take(weights.len()))
        .map(|&at| st.buf.tenant(&l.r.span::<f64>(at, n2)))
        .collect();
    let cols = bd_cols(n, densities, weights);
    let shared = right.map_or(0, |r| r.len() / n.max(1));
    let mut bd = st.buf.tenant(&l.r.span::<T>(l.bd, width * n * cols));
    let mut x = st.buf.tenant(&l.r.span::<T>(l.x, width * n * shared));
    let mut gamma = st.buf.tenant(&l.r.span::<T>(l.gamma, width));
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
    // An fp32 pass's densities, each cast once a pass on the GPU's stream,
    // behind the caller's work or the copy's.
    let mut cast = match &l.cast {
        Some((d32, right32, jk32)) => {
            let mut c = Cast32 {
                d: Vec::new(),
                right: None,
                jk: st.buf.tenant(&l.r.span::<f32>(*jk32, n2)),
            };
            for (m, &at) in dms.iter().zip(d32) {
                let src = m.matrix();
                let mut dst = st.buf.tenant(&l.r.span::<f32>(at, src.len()));
                fb_recipes::cast(gpu, &src, &mut dst)?;
                c.d.push(dst);
            }
            if let Some(r) = dms.iter().find_map(|m| m.right()) {
                let mut dst = st.buf.tenant(&l.r.span::<f32>(*right32, r.len()));
                fb_recipes::cast(gpu, &r, &mut dst)?;
                c.right = Some(dst);
            }
            Some(c)
        }
        None => None,
    };
    for s in &mut sums {
        gpu.stream().zero(s)?;
    }
    let mut buffers: Vec<_> = (0..depth)
        .map(|s| {
            (
                st.buf.tenant(&l.r.span::<T>(l.staging[s], width * n_col)),
                st.buf.tenant(&l.r.span::<T>(l.squares[s], width * n2)),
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
    type Home<T> = (Option<PinnedTenant<i32>>, Option<PinnedTenant<T>>);
    let mut homes: Vec<Home<T>> = (0..depth)
        .map(|s| {
            let t = st.pinned.tenant(&l.p.span::<i32>(l.h_tables[s], 2 * n_col));
            let p = st
                .pinned
                .tenant(&l.p.span::<T>(l.h_packed[s], width * n_col));
            (Some(t), Some(p))
        })
        .collect();
    let batches = row_batches(&share, resident, width);
    let ring = &st.ring;
    let on_device = &mut st.resident;
    let on_device32 = &mut st.resident32;
    let mine = T::host(b, b32);
    rotate(
        depth,
        batches,
        &mut homes,
        |homes, s, (first, end)| {
            let fork = &ring[s];
            let up = fork.stream();
            let rows = width.min(end - first);
            let stage = scope!(trace, "rows of B");
            // The buffer's first batch of the pass: its gather tables,
            // checked and uploaded on its stream ahead of every gather
            // through them, their copy in flight with the batch's.
            let tables = if gathers[s].is_some() {
                None
            } else {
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
            };
            let (staging, squares) = &mut buffers[s];
            let (rows_of_b, packed) = stage_rows(
                up,
                (mine, T::resident(on_device, on_device32)),
                (&mut homes[s].1, staging),
                (first, first - share.start, rows),
                (resident, n_col),
            )?;
            // No zero of the squares before the gather: `pair_columns`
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
            stage.end([up])?;
            // The contraction after the gather: the ring buffer joined into
            // the GPU's stream.
            fork.record_join()?;
            fork.join_into(gpu.stream())?;
            let sq = part(squares, 0, rows * n2);
            T::contract(
                gpu,
                n,
                (&sq, rows),
                &dms,
                weights,
                &mut sums,
                (&mut bd, &mut x, &mut gamma),
                cast.as_mut(),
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
    drop((homes, gathers, t_devs, buffers, cast));
    if folds(&dms) {
        // Each sum holds half its symmetric terms and `Y Xᵀ` alone: the
        // sum is that plus its transpose. The first ring buffer's squares,
        // which no batch reads any more, are its scratch.
        let bytes = width * n2 * size_of::<T>();
        let mut scratch = st
            .buf
            .tenant(&l.r.span::<f64>(l.squares[0], bytes / size_of::<f64>()));
        for s in &mut sums {
            fold(gpu, n, s, &mut scratch)?;
        }
    }
    for (s, (_, k)) in sums.iter_mut().zip(weights) {
        let by_syrk = (dms.iter().zip(k.iter()))
            .any(|(m, &w)| matches!(m, Density::Occupied(..)) && w != 0.0);
        if by_syrk {
            // K from C holds its lower triangle alone, and every other
            // term of the sum is symmetric: the upper from the lower, on
            // the GPU's stream after the last syrk, so the sum is read in
            // full.
            let ni = blas_extent("n", n)?;
            fb_recipes::mirror_triangle(gpu, LOWER, ni, s, ni)?;
        }
    }
    // The fragments are read on the manager's first stream: it is forked
    // from the GPU's behind the contractions.
    st.ring[0].fork_from(gpu.stream())?;
    Ok(())
}

/// Whether a pass over `dms` folds K from its left factors: it has one
/// ([`Density::Shared`]) and no [`Density::Occupied`], whose syrk leaves a
/// triangle. A folded pass adds `Y Xᵀ` alone, one gemm where `Y Xᵀ + X Yᵀ`
/// took two, and every symmetric term (J, and K from D) at half its
/// weight, into each sum, which [`fold`] then adds to its transpose.
fn folds(dms: &[Density<'_>]) -> bool {
    dms.iter().any(|m| matches!(m, Density::Shared(..)))
        && !dms.iter().any(|m| matches!(m, Density::Occupied(..)))
}

/// A folded pass's weight on a symmetric term ([`folds`]): half of `w`.
fn symmetric(folded: bool, w: f64) -> f64 {
    if folded { 0.5 * w } else { w }
}

/// `s = s + sᵀ`, `s` n × n, in place on the GPU's stream: its lower
/// triangle by blocks of the columns `scratch` holds, each `s[j.., J] +
/// s[J, j..]ᵀ` into `scratch` and back, which reads no column a block
/// before it wrote, then the upper triangle mirrored from the lower.
///
/// # Errors
/// The library's or the launch's failure; `Unsupported` if `scratch`
/// holds no column of `s`, which only a one-function basis's fp32 pass of
/// one row leaves.
fn fold(
    gpu: &GpuResources,
    n: usize,
    s: &mut DeviceTenant<f64>,
    scratch: &mut DeviceTenant<f64>,
) -> Status {
    let width = (scratch.len() / n.max(1)).min(n);
    if width == 0 {
        return Err(Error::unsupported(
            "a folded J/K call's scratch holds no column of its sum",
        ));
    }
    let ni = blas_extent("n", n)?;
    for j in (0..n).step_by(width) {
        let (rows, cols) = (n - j, width.min(n - j));
        let at = j + n * j;
        let (ri, ci) = (blas_extent("rows", rows)?, blas_extent("cols", cols)?);
        // The block's elements from `at`: its last at `rows − 1 + n (cols − 1)`,
        // and the transposed block's at `cols − 1 + n (rows − 1)`.
        let block = part(&*s, at, rows + n * (cols - 1));
        let across = part(&*s, at, cols + n * (rows - 1));
        let mut tmp = part_mut(scratch, 0, rows * cols);
        gpu.geam(
            OP_N, OP_T, ri, ci, 1.0, &block, ni, 1.0, &across, ni, &mut tmp, ri,
        )?;
        let tmp = part(scratch, 0, rows * cols);
        gpu.stream().copy_2d(
            &mut part_mut(s, at, rows + n * (cols - 1)),
            ni,
            &tmp,
            ri,
            ri,
            ci,
        )?;
    }
    fb_recipes::mirror_triangle(gpu, LOWER, ni, s, ni)
}

/// A GPU's batches of its `share` of a slab's rows, at most `width` rows
/// each: its first `resident` rows', the resident ones, then the rest's,
/// so no batch holds both; each `(first, end)`, its first row and the end
/// of the run it is cut from.
pub(crate) fn row_batches(
    share: &Range<usize>,
    resident: usize,
    width: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let (cut, end) = (share.start + resident, share.end);
    (share.start..cut)
        .step_by(width.max(1))
        .map(move |first| (first, cut))
        .chain(
            (cut..end)
                .step_by(width.max(1))
                .map(move |first| (first, end)),
        )
}

/// One batch of `rows` rows of a slab of `n_col` columns on the device,
/// from row `first`, `at` rows into the GPU's share: a batch of the
/// share's first `resident` rows, the GPU's resident ones, is read where
/// it lies in `on_device`, and makes no copy; any other is copied from
/// `host`, the slab, into the ring buffer's pinned end `home`, taken from
/// it, and uploaded on `up` into `staging`, the upload's `Pending`
/// returned, to bring the pinned end home once it has run.
///
/// # Errors
/// The upload's failure.
#[expect(clippy::type_complexity, reason = "a batch's rows and its copy")]
fn stage_rows<'a, 's, T: Plain>(
    up: &'s Stream,
    (host, on_device): (&[T], &'a DeviceBuf<T>),
    (home, staging): (&mut Option<PinnedTenant<T>>, &'a mut DeviceTenant<T>),
    (first, at, rows): (usize, usize, usize),
    (resident, n_col): (usize, usize),
) -> Result<(Part<'a, T>, Option<Pending<'s, PinnedTenant<T>>>)> {
    let len = n_col * rows;
    if at < resident {
        return Ok((part(on_device, n_col * at, len), None));
    }
    // INVARIANT: the ring lands a buffer's last copy, bringing its pinned
    // end home, before the buffer's next batch.
    let mut packed = home.take().expect("the buffer's rows are home");
    packed[..len].copy_from_slice(&host[n_col * first..][..len]);
    let copy = up.upload(&mut part_mut(staging, 0, len), packed)?;
    Ok((part(staging, 0, len), Some(copy)))
}

/// One aux batch's contraction, on the GPU's stream: its `rows` squares
/// `sq`, each `n × n`, with each density of `dms` into each sum of `sums`
/// that weighs its J or K, at the weights `(j, k)` of `weights`; `bd`, `x`
/// and `gamma` its scratch, the batch's `B_Q D` (or `B_Q C`, or `B_Q L`)
/// blocks, its `B_Q R` blocks and its `γ_Q`.
fn contract(
    gpu: &GpuResources,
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
    let (ni, n2i) = (blas_extent("n", n)?, blas_extent("n * n", n * n)?);
    let lower = LOWER;
    let r = blas_extent("rows", rows)?;
    let nr = blas_extent("n * rows", n * rows)?;
    let folded = folds(dms);
    // Every B_Q times a factor of `k` columns, `m`, into `out`: the blocks
    // side by side, one n × (k rows) matrix.
    let half = |gpu: &GpuResources, m: &Part<'_, f64>, k: usize, out: &mut DeviceTenant<f64>| {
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
        let stage = scope!(trace, "shared half-transform");
        half(gpu, &r_m, k, x)?;
        stage.end([gpu.stream()])?;
    }
    for (i, &dm) in dms.iter().enumerate() {
        let on_j = || weights.iter().map(|(j, _)| j[i]);
        let on_k = || weights.iter().map(|(_, k)| k[i]);
        let wants_k = on_k().any(|w| w != 0.0);
        match dm {
            Density::Dense(m) => {
                // γ_Q = B_Q · D; K += Σ_Q (B_Q D) B_Qᵀ, the blocks side by
                // side as one n × (n rows) matrix times B's.
                let stage = scope!(trace, "J");
                gpu.gemv(OP_T, n2i, r, 1.0, sq, n2i, &m, 0.0, gamma)?;
                stage.end([gpu.stream()])?;
                if wants_k {
                    let stage = scope!(trace, "half-transform");
                    half(gpu, &m, n, bd)?;
                    stage.end([gpu.stream()])?;
                }
            }
            Density::Occupied(c, k) => {
                // With D = 2 C Cᵀ: M_Q = B_Q C, γ_Q = 2 M_Q · C, K += 2 M Mᵀ.
                let stage = scope!(trace, "half-transform");
                half(gpu, &c, k, bd)?;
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
                    half(gpu, &l, k, bd)?;
                    stage.end([gpu.stream()])?;
                }
            }
        }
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

/// One aux batch's contraction in fp32, on the GPU's stream: as
/// [`contract`], over the batch's `f32` squares `sq` and the densities
/// cast to `f32` (`cast`), each density's J and K of the batch formed
/// once at unit weight into `cast`'s J or K and folded from there into
/// each sum that weighs it by the mixed-precision axpy
/// ([`fb_recipes::axpy`]), so a sum is fp64 and an fp32 sum spans one
/// batch at most. `dms` gives each density's kind and columns.
#[expect(clippy::too_many_arguments, reason = "a pass's inner task")]
#[expect(
    clippy::too_many_lines,
    reason = "the shared and the separate factors' arms of one contraction, over the same batch's slots"
)]
fn contract32(
    gpu: &GpuResources,
    n: usize,
    (sq, rows): (&Part<'_, f32>, usize),
    dms: &[Density<'_>],
    weights: &[(&[f64], &[f64])],
    sums: &mut [DeviceTenant<f64>],
    (bd, x, gamma): (
        &mut DeviceTenant<f32>,
        &mut DeviceTenant<f32>,
        &mut DeviceTenant<f32>,
    ),
    cast: &mut Cast32,
) -> Status {
    let (ni, n2i) = (blas_extent("n", n)?, blas_extent("n * n", n * n)?);
    let lower = LOWER;
    let r = blas_extent("rows", rows)?;
    let nr = blas_extent("n * rows", n * rows)?;
    let folded = folds(dms);
    let Cast32 { d: mats, right, jk } = cast;
    // Every B_Q times a factor of `k` columns, `m`, into `out`, as
    // `contract`'s.
    let half = |gpu: &GpuResources, m: &Part<'_, f32>, k: usize, out: &mut DeviceTenant<f32>| {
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
    if let (Some(r_m), Some(k)) = (
        right.as_ref(),
        dms.iter().find_map(|m| m.right().and(m.cols())),
    ) {
        let stage = scope!(trace, "shared half-transform");
        half(gpu, &part(r_m, 0, r_m.len()), k, x)?;
        stage.end([gpu.stream()])?;
    }
    for (i, (&dm, m)) in dms.iter().zip(mats.iter()).enumerate() {
        let m = part(m, 0, m.len());
        let on_j = || weights.iter().map(|(j, _)| j[i]);
        let on_k = || weights.iter().map(|(_, k)| k[i]);
        let wants_k = on_k().any(|w| w != 0.0);
        match dm {
            Density::Dense(_) => {
                let stage = scope!(trace, "J");
                gpu.gemv(OP_T, n2i, r, 1.0, sq, n2i, &m, 0.0, gamma)?;
                stage.end([gpu.stream()])?;
                if wants_k {
                    let stage = scope!(trace, "half-transform");
                    half(gpu, &m, n, bd)?;
                    stage.end([gpu.stream()])?;
                }
            }
            Density::Occupied(_, k) => {
                let stage = scope!(trace, "half-transform");
                half(gpu, &m, k, bd)?;
                stage.end([gpu.stream()])?;
                let no = blas_extent("n * k", n * k)?;
                let stage = scope!(trace, "J");
                gpu.gemv(OP_T, no, r, 2.0, bd, no, &m, 0.0, gamma)?;
                stage.end([gpu.stream()])?;
            }
            Density::Shared(_, _, k) => {
                let no = blas_extent("n * k", n * k)?;
                let stage = scope!(trace, "J");
                gpu.gemv(OP_T, no, r, 2.0, x, no, &m, 0.0, gamma)?;
                stage.end([gpu.stream()])?;
                if wants_k {
                    let stage = scope!(trace, "half-transform");
                    half(gpu, &m, k, bd)?;
                    stage.end([gpu.stream()])?;
                }
            }
        }
        // The batch's J = Σ_Q γ_Q B_Q, once, then into each sum.
        if on_j().any(|w| w != 0.0) {
            let stage = scope!(trace, "J");
            gpu.gemv(OP_N, n2i, r, 1.0, sq, n2i, gamma, 0.0, jk)?;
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
        // The batch's K, once, then into each sum. From C by a syrk its
        // lower triangle alone: the upper is mirrored in each sum once
        // the pass's batches are done, as `contract`'s.
        match dm {
            Density::Dense(_) => {
                gpu.gemm(OP_N, OP_T, ni, ni, nr, 1.0, bd, ni, sq, ni, 0.0, jk, ni)?;
            }
            Density::Occupied(_, k) => {
                let kr = blas_extent("k * rows", k * rows)?;
                gpu.syrk(lower, OP_N, ni, kr, 2.0, bd, ni, 0.0, jk, ni)?;
            }
            Density::Shared(_, _, k) => {
                // Folded, as `contract`'s: Y Xᵀ alone.
                let kr = blas_extent("k * rows", k * rows)?;
                gpu.gemm(OP_N, OP_T, ni, ni, kr, 1.0, bd, ni, x, ni, 0.0, jk, ni)?;
            }
        }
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

#[cfg(test)]
mod tests {
    //! A pass's gather over squares full of NaN (tier 4): its tables stand
    //! on every element, so no zero goes before it.
    #![expect(clippy::float_cmp, reason = "a test module")]
    #![expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
    #![expect(
        clippy::disallowed_methods,
        reason = "a test reads its result back on the host: the harness waits, not a task"
    )]
    #![expect(
        clippy::disallowed_macros,
        reason = "a test's small host tables, outside any step's body"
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
