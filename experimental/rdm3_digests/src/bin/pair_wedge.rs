//! Lever 2 (#4206): `rdm3` and `trans_rdm3` digesting only the wedge
//! `(pq) ≥ (rs)` of L2's composite pair rows, the rest rebuilt once from
//! the commutator `[E_pq, E_rs] = δ_qr E_ps − δ_ps E_rq`; and, as an
//! option, dm3's digest over the three-pair sort `(pq) ≥ (rs) ≥ (tu)`.
//!
//! Per tile, `fb_ci_rdm3_gather` writes R and the whole L2 as today (the
//! consume reads every row of it), `pair_wedge_pack` copies its
//! `n² (n² + 1) / 2` wedge rows into a packed tile, and every digest, dm3's
//! and the two f3's, runs over the packed rows alone. After the last tile,
//! `pair_wedge_dm2` takes dm2 from the packed dm3 (its middle pair traced),
//! `pair_wedge_rebuild` unpacks dm3 with dm2, `fb_ci_rdm3_fdm2` takes each
//! order's fdm2 from the whole dm3, and the rebuild unpacks each f3 with
//! its fdm2, which also stands in for `fb_ci_rdm3_wedge` (the commutator
//! holds for the rows that wedge rebuilds from the first index's order).
//! `trans_rdm3` runs no gemv: its dm2 and dm1 are traced from the packed dm3.
//!
//! ```text
//! pair_wedge [--size 10|12]... [--real PATH]... [--profile]
//! ```
//!
//! Each case is one reference call and one wedge call at the reference's
//! tile width, every output compared at 1e-10 relative to its max norm,
//! and for `rdm3` one call of the three-pair sort's dm3 digest, its
//! entries compared with the reference's dm3 where it has them. `--real`
//! takes a run's `casscf_ci.npy`: `rdm3` of each root, and `trans_rdm3`
//! from root 0 to root 1, or to the random even ket for one root.
//! `--profile` makes one call of each build and nothing else, for `nsys`.
//! The exit status is 1 when any check fails.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a prototype allocates on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_ci::rdm::{Parity, rdm3_counts, rdm3_scratch_len, trans_rdm3_counts};
use fb_ci::strings::StringSet;
use fb_ci::{
    fb_ci_rdm3_consume_eri, fb_ci_rdm3_fdm2, fb_ci_rdm3_gather, fb_launch_status, wwr_stream,
};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, launch_status, part, part_mut, write_address,
    wwr_blas_operation,
};
use fb_rdm3_digests::reference::{self, Run};
use fb_rdm3_digests::{
    Card, RDM3_TILE_BYTES, compare, random_inputs, read_roots, tiled, with_card,
};
use std::path::{Path, PathBuf};

/// The milestone's bar, relative to the tensor's max norm.
const BAR: f64 = 1e-10;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

unsafe extern "C" {
    /// pair_wedge.cu: the tile's wedge rows of L2 into `packed`, pq-major,
    /// or rs-major with `rs_major`.
    fn pair_wedge_pack(
        stream: wwr_stream,
        n: i32,
        width: i32,
        rs_major: bool,
        l2: *const f64,
        packed: *mut f64,
    ) -> fb_launch_status;
    /// pair_wedge.cu: dm2 (n⁴) from the packed dm3.
    fn pair_wedge_dm2(
        stream: wwr_stream,
        n: i32,
        electrons: i32,
        dm3: *const f64,
        dm2: *mut f64,
    ) -> fb_launch_status;
    /// pair_wedge.cu: dm1 (n²) from the whole dm2.
    fn pair_wedge_dm1(
        stream: wwr_stream,
        n: i32,
        electrons: i32,
        dm2: *const f64,
        dm1: *mut f64,
    ) -> fb_launch_status;
    /// pair_wedge.cu: the n⁶ tensor from its packed wedge and Y (n⁴).
    fn pair_wedge_rebuild(
        stream: wwr_stream,
        n: i32,
        packed: *const f64,
        y: *const f64,
        full: *mut f64,
    ) -> fb_launch_status;
}

/// The wedge's rows over `n` orbitals, `n² (n² + 1) / 2`.
fn wedge_rows(n: usize) -> usize {
    let nn = n * n;
    nn * (nn + 1) / 2
}

/// The three-pair sort's blocks over `n` orbitals: block r holds the
/// rs-major packed rows of first pair index `rs ∈ [r n, (r + 1) n)`,
/// `(rows from, rows, columns)`, its columns `tu < (r + 1) n`.
fn sort_blocks(n: usize) -> Vec<(usize, usize, usize)> {
    let nn = n * n;
    let offset = |rs: usize| rs * nn - rs * rs.saturating_sub(1) / 2;
    (0..n)
        .map(|r| {
            let (lo, hi) = (offset(r * n), offset((r + 1) * n));
            (lo, hi - lo, (r + 1) * n)
        })
        .collect()
}

/// The tile width the reference takes at [`RDM3_TILE_BYTES`].
fn rdm3_width(card: &Card<'_>) -> usize {
    let n = card.set.n_orbitals();
    let len = tiled(card.n_det(), RDM3_TILE_BYTES, |w| {
        rdm3_scratch_len(n, card.n_det(), w, Parity::None)
    });
    ((len - rdm3_scratch_len(n, card.n_det(), 0, Parity::None)) / (2 * n * n + n.pow(4)))
        .min(card.n_det())
}

/// `trans_rdm3`'s tile width in the same scratch.
fn trans_width(card: &Card<'_>) -> usize {
    let n = card.set.n_orbitals();
    let len = tiled(card.n_det(), RDM3_TILE_BYTES, |w| {
        rdm3_scratch_len(n, card.n_det(), w, Parity::None)
    });
    (len / (n * n + n.pow(4))).min(card.n_det())
}

/// `fb_ci_rdm3_gather` of determinants `[begin, begin + count)`: R over
/// `ket`, L2 over `bra`, both overwritten.
fn gather(
    card: &Card<'_>,
    (begin, count): (usize, usize),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    r: &mut impl DeviceSliceMut<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    let m = card.set.count();
    let links = card.strings.replacements();
    let per = links.len() / m;
    assert!(
        begin + count <= m * m
            && bra.len() == m * m
            && ket.len() == m * m
            && r.len() >= count * n * n
            && l2.len() >= count * n.pow(4),
        "gather: the tile is inside the determinants and the buffers hold it"
    );
    let (r, l2) = (
        write_address(r, card.gpu.stream()),
        write_address(l2, card.gpu.stream()),
    );
    // SAFETY: the vectors hold m² doubles, r and l2 the tile (the assert),
    // and the one table m lists of per words for both spins.
    let launch = || unsafe {
        fb_ci_rdm3_gather(
            card.gpu.stream().raw(),
            false,
            false,
            n as i32,
            m as i32,
            m as i32,
            links.as_ptr().on(card.gpu.stream()),
            per as i32,
            links.as_ptr().on(card.gpu.stream()),
            per as i32,
            begin as i32,
            count as i32,
            bra.as_ptr().on(card.gpu.stream()),
            ket.as_ptr().on(card.gpu.stream()),
            r,
            l2,
        )
    };
    launch_status("fb_ci_rdm3_gather", launch)
}

/// The tile `l2` of `count` columns packed into `packed`.
fn pack(
    card: &Card<'_>,
    count: usize,
    rs_major: bool,
    l2: &impl DeviceSlice<f64>,
    packed: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    assert!(
        l2.len() >= n.pow(4) * count && packed.len() >= wedge_rows(n) * count,
        "pack: the tile and its packed copy"
    );
    let out = write_address(packed, card.gpu.stream());
    // SAFETY: l2 holds n⁴ count doubles and packed the wedge's (the assert).
    let launch = || unsafe {
        pair_wedge_pack(
            card.gpu.stream().raw(),
            n as i32,
            count as i32,
            rs_major,
            l2.as_ptr().on(card.gpu.stream()),
            out,
        )
    };
    launch_status("pair_wedge_pack", launch)
}

/// The rebuilds after the last tile: dm2 from the packed dm3, then each
/// n⁶ tensor from its packed wedge and Y.
fn dm2_from(
    card: &Card<'_>,
    dm3p: &impl DeviceSlice<f64>,
    dm2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    let electrons = 2 * card.set.n_electrons();
    assert!(
        dm3p.len() >= wedge_rows(n) * n * n && dm2.len() >= n.pow(4),
        "dm2_from: the packed dm3 and dm2"
    );
    let out = write_address(dm2, card.gpu.stream());
    // SAFETY: the lengths are the assert's.
    let launch = || unsafe {
        pair_wedge_dm2(
            card.gpu.stream().raw(),
            n as i32,
            electrons as i32,
            dm3p.as_ptr().on(card.gpu.stream()),
            out,
        )
    };
    launch_status("pair_wedge_dm2", launch)
}

/// dm1 from the whole dm2.
fn dm1_from(
    card: &Card<'_>,
    dm2: &impl DeviceSlice<f64>,
    dm1: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    let electrons = 2 * card.set.n_electrons();
    assert!(
        dm2.len() >= n.pow(4) && dm1.len() >= n * n,
        "dm1_from: dm2 and dm1"
    );
    let out = write_address(dm1, card.gpu.stream());
    // SAFETY: the lengths are the assert's.
    let launch = || unsafe {
        pair_wedge_dm1(
            card.gpu.stream().raw(),
            n as i32,
            electrons as i32,
            dm2.as_ptr().on(card.gpu.stream()),
            out,
        )
    };
    launch_status("pair_wedge_dm1", launch)
}

/// The n⁶ `full` from its packed wedge and Y.
fn rebuild(
    card: &Card<'_>,
    packed: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    full: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    assert!(
        packed.len() >= wedge_rows(n) * n * n && y.len() >= n.pow(4) && full.len() >= n.pow(6),
        "rebuild: the packed wedge, Y and the tensor"
    );
    let out = write_address(full, card.gpu.stream());
    // SAFETY: the lengths are the assert's.
    let launch = || unsafe {
        pair_wedge_rebuild(
            card.gpu.stream().raw(),
            n as i32,
            packed.as_ptr().on(card.gpu.stream()),
            y.as_ptr().on(card.gpu.stream()),
            out,
        )
    };
    launch_status("pair_wedge_rebuild", launch)
}

/// `fb_ci_rdm3_fdm2` of one order from the whole dm3 into `out`.
fn fdm2(
    card: &Card<'_>,
    ac: bool,
    eri: &impl DeviceSlice<f64>,
    dm3: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    assert!(
        eri.len() >= n.pow(4) && dm3.len() >= n.pow(6) && out.len() >= n.pow(4),
        "fdm2: the integrals, dm3 and fdm2"
    );
    let to = write_address(out, card.gpu.stream());
    // SAFETY: eri and out hold n⁴ doubles and dm3 n⁶ (the assert), out apart.
    let launch = || unsafe {
        fb_ci_rdm3_fdm2(
            card.gpu.stream().raw(),
            ac,
            false,
            n as i32,
            eri.as_ptr().on(card.gpu.stream()),
            dm3.as_ptr().on(card.gpu.stream()),
            to,
        )
    };
    launch_status("fb_ci_rdm3_fdm2", launch)
}

/// `fb_ci::rdm`'s private `consume_w`, as `spin_fold.rs` copies it: W of
/// one order over a tile of `count` columns of the whole L2.
fn consume_w(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    ca: bool,
    consume: &impl DeviceSlice<f64>,
    l2: &impl DeviceSlice<f64>,
    w: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let nn = n * n;
    let nw = n * count;
    let (x_stride, f_stride) = if ca { (nw, count) } else { (count, nw) };
    let (a_stride, w_stride) = if ca { (count, nw) } else { (nw, count) };
    let (c32, n32, nn32) = (count as i32, n as i32, nn as i32);
    if ca {
        for x in 0..n {
            let at = x * x_stride;
            let a = part(l2, at, l2.len() - at);
            let b = part(consume, x * nn * n, nn * n);
            let beta = if x == 0 { 0.0 } else { 1.0 };
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                c32,
                n32,
                nn32,
                1.0,
                &a,
                nn32 * c32,
                f_stride as i64,
                &b,
                nn32,
                0,
                beta,
                w,
                a_stride as i32,
                w_stride as i64,
                n32,
            )?;
        }
        return Ok(());
    }
    for f in 0..n {
        let mut wf = part_mut(w, f * w_stride, w.len() - f * w_stride);
        for x in 0..n {
            let at = x * x_stride + f * f_stride;
            let a = part(l2, at, l2.len() - at);
            let b = part(consume, x * nn * n, nn * n);
            let beta = if x == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_N,
                OP_N,
                c32,
                n32,
                nn32,
                1.0,
                &a,
                nn32 * c32,
                &b,
                nn32,
                beta,
                &mut wf,
                a_stride as i32,
            )?;
        }
    }
    Ok(())
}

/// `out[w, tu] += Σ_K packed[w, K] x[tu, K]`: one digest over the packed
/// rows, column-major `n² × rows` as `fb_ci::rdm`'s are `n² × n⁴`.
fn digest(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    x: &impl DeviceSlice<f64>,
    packed: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // count is the reference's width and the wedge's rows under n⁴: every
    // dimension fits the BLAS's i32.
    let (nn32, p32, c32) = ((n * n) as i32, wedge_rows(n) as i32, count as i32);
    gpu.gemm(
        OP_T, OP_N, nn32, p32, c32, 1.0, x, c32, packed, c32, 1.0, out, nn32,
    )
}

/// Every buffer a wedge `rdm3` call takes besides its outputs.
struct Rdm3Work {
    consume: fb_core_gpu::budget::DeviceBuf<f64>,
    fdm2: fb_core_gpu::budget::DeviceBuf<f64>,
    dm2: fb_core_gpu::budget::DeviceBuf<f64>,
    r: fb_core_gpu::budget::DeviceBuf<f64>,
    l2: fb_core_gpu::budget::DeviceBuf<f64>,
    w: fb_core_gpu::budget::DeviceBuf<f64>,
    packed: fb_core_gpu::budget::DeviceBuf<f64>,
    /// The packed dm3, f3ca and f3ac, `rows × n²` each.
    outs: [fb_core_gpu::budget::DeviceBuf<f64>; 3],
    width: usize,
}

impl Rdm3Work {
    fn new(card: &Card<'_>) -> Self {
        let n = card.set.n_orbitals();
        let (nn, n4) = (n * n, n.pow(4));
        // trans_rdm3's tile, without W, is a little wider than rdm3's.
        let (width, wide) = (rdm3_width(card), rdm3_width(card).max(trans_width(card)));
        Self {
            consume: card.zeros(n4),
            fdm2: card.zeros(n4),
            dm2: card.zeros(n4),
            r: card.zeros(nn * wide),
            l2: card.zeros(n4 * wide),
            w: card.zeros(nn * width),
            packed: card.zeros(wedge_rows(n) * wide),
            outs: [0; 3].map(|_| card.zeros(wedge_rows(n) * nn)),
            width,
        }
    }

    /// Doubles held beyond the reference's scratch.
    fn extra(&self, n: usize) -> usize {
        n.pow(4) + self.packed.len() + 3 * self.outs[0].len()
    }
}

/// dm3, f3ca and f3ac of `c` over the wedge. Returns the tiles.
fn rdm3_wedge(
    card: &Card<'_>,
    c: &impl DeviceSlice<f64>,
    eri: &impl DeviceSlice<f64>,
    (dm3, f3ca, f3ac): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    work: &mut Rdm3Work,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let (n_det, width) = (card.n_det(), work.width);
    let stream = gpu.stream();
    let [dm3p, f3cap, f3acp] = &mut work.outs;
    stream.zero(dm3p)?;
    stream.zero(f3cap)?;
    stream.zero(f3acp)?;
    let out = write_address(&mut work.consume, stream);
    // SAFETY: eri and consume hold n⁴ doubles, apart.
    launch_status("fb_ci_rdm3_consume_eri", || unsafe {
        fb_ci_rdm3_consume_eri(stream.raw(), n as i32, eri.as_ptr().on(stream), out)
    })?;
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut work.r, 0, count * nn);
        let mut l2t = part_mut(&mut work.l2, 0, count * n4);
        let mut pt = part_mut(&mut work.packed, 0, count * wedge_rows(n));
        gather(card, (begin, count), (c, c), &mut rt, &mut l2t)?;
        pack(card, count, false, &l2t, &mut pt)?;
        digest(gpu, n, count, &rt, &pt, dm3p)?;
        let mut wt = part_mut(&mut work.w, 0, count * nn);
        consume_w(gpu, n, count, true, &work.consume, &l2t, &mut wt)?;
        digest(gpu, n, count, &wt, &pt, f3cap)?;
        consume_w(gpu, n, count, false, &work.consume, &l2t, &mut wt)?;
        digest(gpu, n, count, &wt, &pt, f3acp)?;
        tiles += 1;
    }
    dm2_from(card, &*dm3p, &mut work.dm2)?;
    rebuild(card, &*dm3p, &work.dm2, dm3)?;
    fdm2(card, false, eri, &*dm3, &mut work.fdm2)?;
    rebuild(card, &*f3cap, &work.fdm2, f3ca)?;
    fdm2(card, true, eri, &*dm3, &mut work.fdm2)?;
    rebuild(card, &*f3acp, &work.fdm2, f3ac)?;
    Ok(tiles)
}

/// dm1, dm2, dm3 between `bra` and `ket` over the wedge, dm2 and dm1 traced
/// from the packed dm3. Returns the tiles.
fn trans_wedge(
    card: &Card<'_>,
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (dm1, dm2, dm3): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    work: &mut Rdm3Work,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let (n_det, width) = (card.n_det(), trans_width(card));
    let dm3p = &mut work.outs[0];
    gpu.stream().zero(dm3p)?;
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut work.r, 0, count * nn);
        let mut l2t = part_mut(&mut work.l2, 0, count * n4);
        let mut pt = part_mut(&mut work.packed, 0, count * wedge_rows(n));
        gather(card, (begin, count), (bra, ket), &mut rt, &mut l2t)?;
        pack(card, count, false, &l2t, &mut pt)?;
        digest(gpu, n, count, &rt, &pt, dm3p)?;
        tiles += 1;
    }
    dm2_from(card, &*dm3p, dm2)?;
    dm1_from(card, &*dm2, dm1)?;
    rebuild(card, &*dm3p, &*dm2, dm3)?;
    Ok(tiles)
}

/// The three-pair sort's dm3 digest of `c`: per tile the rs-major pack and
/// one gemm a block of [`sort_blocks`], into `out`, block after block,
/// each column-major `columns × rows`. Returns the tiles.
fn dm3_sorted(
    card: &Card<'_>,
    c: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
    work: &mut Rdm3Work,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let (n_det, width) = (card.n_det(), work.width);
    let blocks = sort_blocks(n);
    gpu.stream().zero(out)?;
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut work.r, 0, count * nn);
        let mut l2t = part_mut(&mut work.l2, 0, count * n4);
        let mut pt = part_mut(&mut work.packed, 0, count * wedge_rows(n));
        gather(card, (begin, count), (c, c), &mut rt, &mut l2t)?;
        pack(card, count, true, &l2t, &mut pt)?;
        let mut at = 0;
        for &(from, rows, cols) in &blocks {
            let a = part(&rt, 0, cols * count);
            let b = part(&pt, from * count, rows * count);
            let mut o = part_mut(out, at, cols * rows);
            let (cols32, rows32, c32) = (cols as i32, rows as i32, count as i32);
            gpu.gemm(
                OP_T, OP_N, cols32, rows32, c32, 1.0, &a, c32, &b, c32, 1.0, &mut o, cols32,
            )?;
            at += cols * rows;
        }
        tiles += 1;
    }
    Ok(tiles)
}

/// The sort's entries against the reference's dm3 at the same indices.
fn sorted_against(n: usize, got: &[f64], dm3: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let nn = n * n;
    let mut want = Vec::with_capacity(got.len());
    for r in 0..n {
        let cols = (r + 1) * n;
        for rs in r * n..(r + 1) * n {
            for pq in rs..nn {
                for tu in 0..cols {
                    want.push(dm3[(pq * nn + rs) * nn + tu]);
                }
            }
        }
    }
    (got.to_vec(), want)
}

/// One wedge `rdm3` call of `v`.
fn run_rdm3(card: &Card<'_>, v: &[f64], eri: &[f64]) -> Result<Run> {
    let n = card.set.n_orbitals();
    let (c, e) = (card.upload(v), card.upload(eri));
    let mut out = [0; 3].map(|_| card.zeros(n.pow(6)));
    let mut work = Rdm3Work::new(card);
    let [dm3, f3ca, f3ac] = &mut out;
    let (tiles, seconds) = card.timed(|| rdm3_wedge(card, &c, &e, (dm3, f3ca, f3ac), &mut work))?;
    let [dm3, f3ca, f3ac] = out.map(|o| card.download(&o));
    Ok(Run {
        outputs: vec![("dm3", dm3), ("f3ca", f3ca), ("f3ac", f3ac)],
        tiles,
        scratch: work.extra(n),
        seconds,
    })
}

/// One wedge `trans_rdm3` call between `bra` and `ket`.
fn run_trans(card: &Card<'_>, bra: &[f64], ket: &[f64]) -> Result<Run> {
    let n = card.set.n_orbitals();
    let (b, k) = (card.upload(bra), card.upload(ket));
    let mut out = [2, 4, 6].map(|p| card.zeros(n.pow(p)));
    let mut work = Rdm3Work::new(card);
    let [dm1, dm2, dm3] = &mut out;
    let (tiles, seconds) =
        card.timed(|| trans_wedge(card, (&b, &k), (dm1, dm2, dm3), &mut work))?;
    let [dm1, dm2, dm3] = out.map(|o| card.download(&o));
    Ok(Run {
        outputs: vec![("dm1", dm1), ("dm2", dm2), ("dm3", dm3)],
        tiles,
        scratch: 0,
        seconds,
    })
}

/// One call of the sort's dm3 digest of `v`: its blocks on the host.
fn run_sorted(card: &Card<'_>, v: &[f64]) -> Result<(Vec<f64>, usize, f64)> {
    let n = card.set.n_orbitals();
    let c = card.upload(v);
    let len = sort_blocks(n).iter().map(|&(_, r, c)| r * c).sum();
    let mut out = card.zeros(len);
    let mut work = Rdm3Work::new(card);
    let (tiles, seconds) = card.timed(|| dm3_sorted(card, &c, &mut out, &mut work))?;
    Ok((card.download(&out), tiles, seconds))
}

/// The wedge's outputs against the reference's at [`BAR`], with both times.
fn against(what: &str, got: &Run, want: &Run) -> bool {
    println!(
        "{what}: reference {:.1} ms ({} tiles), wedge {:.1} ms ({} tiles), {:.2}x",
        want.seconds * 1e3,
        want.tiles,
        got.seconds * 1e3,
        got.tiles,
        want.seconds / got.seconds
    );
    got.outputs
        .iter()
        .zip(&want.outputs)
        .map(|((name, g), (_, w))| compare(&format!("{what} {name}"), g, w, BAR))
        .fold(true, |all, ok| all & ok)
}

/// `rdm3` of `v` three ways: the reference, the wedge, the sort's dm3.
fn rdm3_case(card: &Card<'_>, what: &str, v: &[f64], eri: &[f64]) -> Result<bool> {
    let n = card.set.n_orbitals();
    let want = reference::rdm3(card, v, eri, RDM3_TILE_BYTES)?;
    let got = run_rdm3(card, v, eri)?;
    let mut ok = against(&format!("rdm3 {what}"), &got, &want);
    let (sorted, tiles, seconds) = run_sorted(card, v)?;
    println!(
        "rdm3 {what}: three-pair sort's dm3 digest {:.1} ms ({tiles} tiles)",
        seconds * 1e3
    );
    let (g, w) = sorted_against(n, &sorted, &want.outputs[0].1);
    ok &= compare(&format!("rdm3 {what} dm3, sorted entries"), &g, &w, BAR);
    Ok(ok)
}

/// `trans_rdm3` between `bra` and `ket` both ways, compared.
fn trans_case(card: &Card<'_>, what: &str, bra: &[f64], ket: &[f64]) -> Result<bool> {
    let want = reference::trans_rdm3(card, bra, ket)?;
    let got = run_trans(card, bra, ket)?;
    Ok(against(&format!("trans_rdm3 {what}"), &got, &want))
}

/// The unique dm3 entries under the three-pair sort, and under it and the
/// real-vector reversal `(A, B, C) → (C̄, B̄, Ā)`, Ā the pair transposed:
/// orbits of multisets of three pairs, counted by Burnside.
fn sort_counts(n: usize) -> (usize, usize) {
    let nn = n * n;
    let bar = |x: usize| (x % n) * n + x / n;
    let mut sorted = 0;
    let mut fixed = 0;
    for a in 0..nn {
        for b in 0..=a {
            for c in 0..=b {
                sorted += 1;
                let mut img = [bar(a), bar(b), bar(c)];
                img.sort_unstable_by(|x, y| y.cmp(x));
                fixed += usize::from(img == [a, b, c]);
            }
        }
    }
    (sorted, (sorted + fixed) / 2)
}

/// The counts at CAS(n,n) beside the reference's.
fn counts(card: &Card<'_>) {
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let n_det = card.n_det();
    let full = tiled(n_det, RDM3_TILE_BYTES, |w| {
        rdm3_scratch_len(n, n_det, w, Parity::None)
    });
    let rc = rdm3_counts(n, n_det, full, Parity::None);
    let tc = trans_rdm3_counts(n, n_det, full, (Parity::None, Parity::None));
    let p = wedge_rows(n);
    let sort_entries: usize = sort_blocks(n).iter().map(|&(_, r, c)| r * c).sum();
    let (unique, reversed) = sort_counts(n);
    let tf = |rows: usize, cols: usize| 2.0 * (rows * cols * n_det) as f64 / 1e12;
    println!("  rdm3 reference {rc:?}");
    println!("  trans reference {tc:?}");
    println!(
        "  wedge: {p} of {n4} rows, width {} (rdm3) and {} (trans), {} doubles beyond the \
         reference's scratch",
        rdm3_width(card),
        trans_width(card),
        n4 + p * rdm3_width(card) + 3 * p * nn
    );
    println!(
        "  digest TFLOP: reference dm3 {:.3}, f3s {:.3}; wedge dm3 {:.3}, f3s {:.3}; sort dm3 \
         {:.3} ({sort_entries} entries in {n} blocks a tile)",
        tf(n4, nn),
        2.0 * tf(n4, nn),
        tf(p, nn),
        2.0 * tf(p, nn),
        sort_entries as f64 * 2.0 * n_det as f64 / 1e12
    );
    println!(
        "  dm3 entries: {} whole, {} the wedge's, {unique} sorted, {reversed} sorted and reversed",
        n.pow(6),
        p * nn
    );
}

/// The random cases at CAS(n,n); false when a check failed.
fn random(n: usize, profile: bool) -> Result<bool> {
    let inputs = random_inputs(n);
    with_card(n, |card: &Card<'_>| -> Result<bool> {
        println!(
            "== CAS({n},{n}), {} determinants, random inputs",
            card.n_det()
        );
        if profile {
            let r = run_rdm3(card, &inputs.even, &inputs.eri)?;
            let t = run_trans(card, &inputs.even, &inputs.ket)?;
            let s = run_sorted(card, &inputs.even)?;
            println!(
                "wedge rdm3 {:.1} ms, trans_rdm3 {:.1} ms, sort's dm3 {:.1} ms",
                r.seconds * 1e3,
                t.seconds * 1e3,
                s.2 * 1e3
            );
            return Ok(true);
        }
        counts(card);
        // cuBLAS's first-use cost lands on an untimed call, not the reference's.
        reference::rdm3(card, &inputs.even, &inputs.eri, RDM3_TILE_BYTES)?;
        let mut ok = true;
        ok &= rdm3_case(card, "even", &inputs.even, &inputs.eri)?;
        ok &= trans_case(card, "even, ket", &inputs.even, &inputs.ket)?;
        Ok(ok)
    })
}

/// Each root of `path` both ways, and its transition.
fn real(path: &Path) -> Result<bool> {
    let dim = fb_io::npy::read_npy_shape(path)?[0];
    let n = [10, 12, 14]
        .into_iter()
        .find(|&n| StringSet::new(n, n / 2).is_ok_and(|s| s.count().pow(2) == dim))
        .unwrap_or(0);
    let roots = read_roots(path, n)?;
    let inputs = random_inputs(n);
    with_card(n, |card: &Card<'_>| -> Result<bool> {
        println!(
            "== CAS({n},{n}), {} roots of {}",
            roots.len(),
            path.display()
        );
        let mut ok = true;
        for (r, c) in roots.iter().enumerate() {
            ok &= rdm3_case(card, &format!("root {r}"), c, &inputs.eri)?;
        }
        let (what, ket) = match roots.get(1) {
            Some(c) => ("root 0, root 1", c),
            None => ("root 0, random even ket", &inputs.ket),
        };
        ok &= trans_case(card, what, &roots[0], ket)?;
        Ok(ok)
    })
}

fn main() {
    let mut sizes = Vec::new();
    let mut reals = Vec::new();
    let mut profile = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            "--profile" => profile = true,
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    let mut ok = true;
    for n in sizes {
        ok &= random(n, profile).unwrap_or_else(|e| panic!("CAS({n},{n}): {e}"));
    }
    for path in &reals {
        ok &= real(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    println!("pair_wedge: {}", if ok { "all checks ok" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
