//! `rdm3_adjoint` and `trans_rdm3_adjoint` with the acceleration page's
//! levers carried to the adjoints (#4240 and its chain #4408 – #4411), on
//! top of #4208's transposed gather. This piece holds lever 1, the spin
//! fold, behind a switch; `adjoint_combined.md` comes with the last piece.
//!
//! **Lever 1 on an adjoint.** Over one string set for both spins and a
//! vector of swap parity σ, the forward build's sum over every determinant
//! is the triangle's with each off-diagonal column scaled by √2
//! (`spin_fold.cu`'s gather, ported to `fb_ci_rdm3_gather`'s `folded` by
//! #4234 and called here as it stands). Each
//! adjoint tile runs over those folded columns: every digest and consume
//! transposes as `fb-ci`'s does, since each multiplies two folded columns.
//! `kernels/adjoint_combined.cu`'s `fb_adjoint_combined_fold_gather`, the
//! transposed gather over the same columns at the same √2, gives g, the
//! gradient of the triangle's sum, in the full layout; the mirror
//! `fb_adjoint_combined_mirror` then writes `(g + σ S g) / 2`, S the swap
//! of the two strings: an off-diagonal column stands for itself and its
//! mirror, whose gradient is σ S of its own, and the diagonal counts once.
//! The f3 bars, `dm3_bar` and `(tu|vw)` are spin-summed, so the swap leaves
//! them alone, and `eri_bar` is the folded tiles' sum as it stands.
//!
//! **Switched off**, each adjoint is `adjoint_gather.rs`'s: `fb-ci`'s, launch
//! for launch, with `fb_adjoint_gather` (`adjoint_gather.cu`) as its
//! transposed gather, over every determinant.
//!
//! ```text
//! adjoint_combined [--size 10|12]... [--real PATH]... [--first] [--dot]
//! ```
//!
//! Each case (the harness's even random vector at each `--size`, its odd
//! one for `rdm3_adjoint` at CAS(10,10), and each `--real` file's roots with
//! the size's random `(tu|vw)` and bars) times one call of the reference
//! (`fb_ci::rdm`'s, today's), one of the transposed gather and one of the
//! fold in one process, on the adjoints' 512 MiB tile, and compares the
//! fold's and the gather's bars with the reference's at 1e-10 relative to
//! the tensor's max norm. The transition is the even vector with the
//! harness's ket, or a file's roots 0 and 1 (root 0 and the random ket for
//! a file of one root). `--first` times one reference `rdm3_adjoint` call
//! at the first case and stops. `--dot` adds the dot-product test of each
//! folded adjoint at each `--size`: E is quadratic in the vector and linear
//! in `(tu|vw)`, so a central difference of `reference::rdm3` /
//! `reference::trans_rdm3` at a step of one along a parity-keeping
//! direction is the directional derivative exactly, roundoff aside. The
//! exit status is 1 when a check fails.

#![allow(
    clippy::too_many_arguments,
    reason = "the copies of fb-ci's helpers keep their signatures"
)]

use fb_ci::rdm::rdm3_adjoint_scratch_len;
use fb_ci::strings::DeviceStringSet;
use fb_ci::{
    fb_ci_rdm3_consume_eri, fb_ci_rdm3_eri_adjoint, fb_ci_rdm3_fdm2_adjoint, fb_ci_rdm3_gather,
    fb_ci_rdm3_wedge_adjoint, fb_launch_status, wwr_stream,
};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, launch_status, part, part_mut, split_at_mut,
    write_address, wwr_blas_operation,
};
use fb_rdm3_digests::{ADJOINT_TILE_BYTES, Card, Inputs, compare, random_inputs, read_roots};
use fb_rdm3_digests::{reference, tiled, with_card};
use std::path::PathBuf;

unsafe extern "C" {
    /// adjoint_gather.cu: the transposed gather over every determinant.
    fn fb_adjoint_gather(
        stream: wwr_stream,
        n: i32,
        n_alpha: i32,
        n_beta: i32,
        alpha_links: *const u64,
        alpha_per: i32,
        beta_links: *const u64,
        beta_per: i32,
        begin: i32,
        width: i32,
        r_bar: *const f64,
        l2_bar: *const f64,
        r_y: *mut f64,
        l2_y: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of the folded `fb_ci_rdm3_gather`.
    fn fb_adjoint_combined_fold_gather(
        stream: wwr_stream,
        n: i32,
        m: i32,
        links: *const u64,
        per: i32,
        begin: i32,
        width: i32,
        r_bar: *const f64,
        l2_bar: *const f64,
        r_y: *mut f64,
        l2_y: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: `y ← (y + σ yᵀ) / 2` over `m × m`.
    fn fb_adjoint_combined_mirror(
        stream: wwr_stream,
        m: i32,
        sigma: f64,
        y: *mut f64,
    ) -> fb_launch_status;
}

/// The milestone's bar: a reordered fp64 sum, relative to the max norm.
const BAR: f64 = 1e-10;

/// How far a vector may sit from its parity, `max |c − σ cᵀ| / max |c|`
/// (`spin_fold.rs`'s): the fold's error is of that order.
const PARITY_BAR: f64 = 1e-12;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The links a string's list holds.
fn per(set: &DeviceStringSet) -> i32 {
    (set.replacements().len() / set.strings().len().max(1)) as i32
}

/// `c`'s swap parity σ, ±1, over `m` strings, or None when neither sign is
/// within [`PARITY_BAR`].
fn parity(c: &[f64], m: usize) -> Option<f64> {
    let top = c
        .iter()
        .fold(0.0_f64, |t, x| t.max(x.abs()))
        .max(f64::MIN_POSITIVE);
    let off = |sign: f64| {
        (0..m * m).fold(0.0_f64, |t, k| {
            t.max((c[k] - sign * c[(k % m) * m + k / m]).abs())
        }) / top
    };
    [1.0, -1.0].into_iter().find(|&s| off(s) <= PARITY_BAR)
}

/// The columns a call walks: every determinant, or the triangle's.
fn columns(card: &Card<'_>, fold: Option<f64>) -> usize {
    let m = card.set.count();
    if fold.is_some() {
        m * (m + 1) / 2
    } else {
        m * m
    }
}

/// The forward gather of columns `[begin, begin + count)`: R over `ket` and
/// L2 over `bra`, overwritten; folded columns with `fold`.
fn gather(
    card: &Card<'_>,
    fold: bool,
    (begin, count): (usize, usize),
    (bra, ket): (*const f64, *const f64),
    r: *mut f64,
    l2: *mut f64,
) -> Result<()> {
    let set = card.strings;
    let (links, p, m) = (
        set.replacements().as_ptr(),
        per(set),
        set.strings().len() as i32,
    );
    let n = set.n_orbitals() as i32;
    let raw = card.gpu.stream().raw();
    let (b, c) = (begin as i32, count as i32);
    // SAFETY: R holds n² count and L2 n⁴ count doubles (the caller's
    // parts), the vectors m² each; the columns end within the vectors' or,
    // folded, the triangle's.
    launch_status("fb_ci_rdm3_gather", || unsafe {
        fb_ci_rdm3_gather(
            raw, fold, n, m, m, links, p, links, p, b, c, bra, ket, r, l2,
        )
    })
}

/// The transposed gather of columns `[begin, begin + count)`: R̄ onto
/// `r_y` and L2̄ onto `l2_y`; folded columns with `fold`.
fn gather_adjoint(
    card: &Card<'_>,
    fold: bool,
    (begin, count): (usize, usize),
    (r_bar, l2_bar): (*const f64, *const f64),
    (r_y, l2_y): (*mut f64, *mut f64),
) -> Result<()> {
    let set = card.strings;
    let (links, p, m) = (
        set.replacements().as_ptr(),
        per(set),
        set.strings().len() as i32,
    );
    let n = set.n_orbitals() as i32;
    let raw = card.gpu.stream().raw();
    let (b, c) = (begin as i32, count as i32);
    if fold {
        // SAFETY: the bars hold the tile's n² count and n⁴ count doubles,
        // the targets m² each; the kernel adds to them by atomics alone.
        return launch_status("fb_adjoint_combined_fold_gather", || unsafe {
            fb_adjoint_combined_fold_gather(raw, n, m, links, p, b, c, r_bar, l2_bar, r_y, l2_y)
        });
    }
    // SAFETY: as above, over every determinant.
    launch_status("fb_adjoint_gather", || unsafe {
        fb_adjoint_gather(
            raw, n, m, m, links, p, links, p, b, c, r_bar, l2_bar, r_y, l2_y,
        )
    })
}

/// The full bar from the triangle's gradient `y`, in place, for parity σ.
fn mirror(card: &Card<'_>, sigma: f64, y: &mut DeviceBuf<f64>) -> Result<()> {
    let m = card.set.count();
    let p = write_address(y);
    // SAFETY: y holds m² doubles, the vector's bar.
    launch_status("fb_adjoint_combined_mirror", || unsafe {
        fb_adjoint_combined_mirror(card.gpu.stream().raw(), m as i32, sigma, p)
    })
}

/// `fb_ci::rdm::rdm3_adjoint` with the f3 bars and the transposed gather
/// (`adjoint_gather.rs`'s), over the triangle with `fold`'s parity σ:
/// `vector_bar` and `eri_bar` overwritten; the tiles. It does not
/// synchronize.
fn rdm3_adjoint(
    card: &Card<'_>,
    fold: Option<f64>,
    vector: &DeviceBuf<f64>,
    eri: &DeviceBuf<f64>,
    bars: &[DeviceBuf<f64>; 3],
    vector_bar: &mut DeviceBuf<f64>,
    eri_bar: &mut DeviceBuf<f64>,
    scratch: &mut DeviceBuf<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4, n6) = (n * n, n.pow(4), n.pow(6));
    let cols = columns(card, fold);
    let n32 = n as i32;
    let per_det = rdm3_adjoint_scratch_len(n, 1, true) - rdm3_adjoint_scratch_len(n, 0, true);
    let width = ((scratch.len() - rdm3_adjoint_scratch_len(n, 0, true)) / per_det)
        .min(cols)
        .min(i32::MAX as usize / nn);
    let (mut consume, mut rest) = split_at_mut(scratch, n4);
    let (mut consume_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut raw_ca_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut raw_ac_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut dm3_whole_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut dm3, mut rest) = split_at_mut(&mut rest, n6);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut w, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut r_bar, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2_bar, mut w_bar) = split_at_mut(&mut rest, n4 * width);

    let stream = gpu.stream();
    let raw = stream.raw();
    stream.zero(vector_bar)?;
    stream.zero(&mut consume_bar)?;
    stream.zero(&mut dm3)?;
    let consume_p = write_address(&mut consume);
    // SAFETY: eri and the consume are n⁴ each, apart.
    launch_status("fb_ci_rdm3_consume_eri", || unsafe {
        fb_ci_rdm3_consume_eri(raw, n32, eri.as_ptr(), consume_p)
    })?;
    for (f3_bar, raw_bar, fdm2_bar) in [
        (&bars[1], &mut raw_ca_bar, &mut fdm2_ca_bar),
        (&bars[2], &mut raw_ac_bar, &mut fdm2_ac_bar),
    ] {
        let (raw_p, fdm2_p) = (write_address(raw_bar), write_address(fdm2_bar));
        // SAFETY: f3_bar and raw_bar n⁶, fdm2_bar n⁴, all apart.
        launch_status("fb_ci_rdm3_wedge_adjoint", || unsafe {
            fb_ci_rdm3_wedge_adjoint(raw, n32, f3_bar.as_ptr(), raw_p, fdm2_p)
        })?;
    }
    let whole_p = write_address(&mut dm3_whole_bar);
    // SAFETY: eri and the fdm2 bars n⁴, dm3_bar and the whole bar n⁶, apart.
    launch_status("fb_ci_rdm3_fdm2_adjoint", || unsafe {
        fb_ci_rdm3_fdm2_adjoint(
            raw,
            n32,
            eri.as_ptr(),
            fdm2_ca_bar.as_ptr(),
            fdm2_ac_bar.as_ptr(),
            bars[0].as_ptr(),
            whole_p,
        )
    })?;
    let y = write_address(vector_bar);
    let mut tiles = 0;
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        let c = vector.as_ptr();
        gather(
            card,
            fold.is_some(),
            (begin, count),
            (c, c),
            write_address(&mut rt),
            write_address(&mut l2t),
        )?;
        let (nn32, n4_32, c32) = (nn as i32, n4 as i32, count as i32);
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &rt, c32, &l2t, c32, 1.0, &mut dm3, nn32,
        )?;
        stream.zero(&mut l2_bar_t)?;
        digest_adjoint(
            gpu,
            n,
            count,
            &dm3_whole_bar,
            (&l2t, &rt),
            &mut l2_bar_t,
            &mut r_bar_t,
        )?;
        let mut wt = part_mut(&mut w, 0, count * nn);
        let mut w_bar_t = part_mut(&mut w_bar, 0, count * nn);
        for (ca, raw_bar) in [(true, &raw_ca_bar), (false, &raw_ac_bar)] {
            consume_w(gpu, n, count, ca, &consume, &l2t, &mut wt)?;
            digest_adjoint(
                gpu,
                n,
                count,
                raw_bar,
                (&l2t, &wt),
                &mut l2_bar_t,
                &mut w_bar_t,
            )?;
            consume_adjoint(
                gpu,
                n,
                count,
                ca,
                (&consume, &l2t),
                &w_bar_t,
                &mut l2_bar_t,
                &mut consume_bar,
            )?;
        }
        gather_adjoint(
            card,
            fold.is_some(),
            (begin, count),
            (r_bar_t.as_ptr(), l2_bar_t.as_ptr()),
            (y, y),
        )?;
        tiles += 1;
    }
    if let Some(sigma) = fold {
        mirror(card, sigma, vector_bar)?;
    }
    let eri_bar_p = write_address(eri_bar);
    // SAFETY: dm3 n⁶, the fdm2 and consume bars n⁴, eri_bar n⁴, apart.
    launch_status("fb_ci_rdm3_eri_adjoint", || unsafe {
        fb_ci_rdm3_eri_adjoint(
            raw,
            n32,
            dm3.as_ptr(),
            fdm2_ca_bar.as_ptr(),
            fdm2_ac_bar.as_ptr(),
            consume_bar.as_ptr(),
            eri_bar_p,
        )
    })?;
    Ok(tiles)
}

/// `fb_ci::rdm::trans_rdm3_adjoint` with one transposed gather a tile for
/// both bars (`adjoint_gather.rs`'s), over the triangle with `fold`'s
/// parity σ, the bra's and the ket's alike: `bra_bar` and `ket_bar`
/// overwritten; the tiles. It does not synchronize.
fn trans_rdm3_adjoint(
    card: &Card<'_>,
    fold: Option<f64>,
    (bra, ket): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    dm3_bar: &DeviceBuf<f64>,
    (bra_bar, ket_bar): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    scratch: &mut DeviceBuf<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let cols = columns(card, fold);
    let width = (scratch.len() / rdm3_adjoint_scratch_len(n, 1, false))
        .min(cols)
        .min(i32::MAX as usize / nn);
    let (mut r, mut rest) = split_at_mut(scratch, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut r_bar, mut l2_bar) = split_at_mut(&mut rest, nn * width);
    let stream = gpu.stream();
    stream.zero(bra_bar)?;
    stream.zero(ket_bar)?;
    let (bra_y, ket_y) = (write_address(bra_bar), write_address(ket_bar));
    let mut tiles = 0;
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        gather(
            card,
            fold.is_some(),
            (begin, count),
            (bra.as_ptr(), ket.as_ptr()),
            write_address(&mut rt),
            write_address(&mut l2t),
        )?;
        stream.zero(&mut l2_bar_t)?;
        digest_adjoint(
            gpu,
            n,
            count,
            dm3_bar,
            (&l2t, &rt),
            &mut l2_bar_t,
            &mut r_bar_t,
        )?;
        gather_adjoint(
            card,
            fold.is_some(),
            (begin, count),
            (r_bar_t.as_ptr(), l2_bar_t.as_ptr()),
            (ket_y, bra_y),
        )?;
        tiles += 1;
    }
    if let Some(sigma) = fold {
        mirror(card, sigma, bra_bar)?;
        mirror(card, sigma, ket_bar)?;
    }
    Ok(tiles)
}

/// `fb-ci`'s private `digest_adjoint` (`ci/gpu/src/rdm/rdm3.rs`), copied:
/// `L2̄ += acc̄ B` into `l2_bar` and `B̄ = acc̄ᵀ L2` into `b_bar`.
fn digest_adjoint(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    acc_bar: &impl DeviceSlice<f64>,
    (l2, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    l2_bar: &mut impl DeviceSliceMut<f64>,
    b_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (nn32, n4_32, c32) = ((n * n) as i32, n.pow(4) as i32, count as i32);
    gpu.gemm(
        OP_N, OP_N, c32, n4_32, nn32, 1.0, b, c32, acc_bar, nn32, 1.0, l2_bar, c32,
    )?;
    gpu.gemm(
        OP_N, OP_T, c32, nn32, n4_32, 1.0, l2, c32, acc_bar, nn32, 0.0, b_bar, c32,
    )
}

/// `fb-ci`'s private `consume_adjoint`, copied: one order's consume
/// transposed onto `l2_bar` and `consume_bar`.
fn consume_adjoint(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    ca: bool,
    (consume, l2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    w_bar: &impl DeviceSlice<f64>,
    l2_bar: &mut impl DeviceSliceMut<f64>,
    consume_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let nn = n * n;
    let nw = n * count;
    let (x_stride, f_stride) = if ca { (nw, count) } else { (count, nw) };
    let (a_stride, w_stride) = if ca { (count, nw) } else { (nw, count) };
    let (c32, n32, nn32) = (count as i32, n as i32, nn as i32);
    for f in 0..n {
        let wf = part(w_bar, f * w_stride, w_bar.len() - f * w_stride);
        for x in 0..n {
            let at = x * x_stride + f * f_stride;
            let b = part(consume, x * nn * n, nn * n);
            let mut l2_xf = part_mut(l2_bar, at, l2_bar.len() - at);
            gpu.gemm(
                OP_N,
                OP_T,
                c32,
                nn32,
                n32,
                1.0,
                &wf,
                a_stride as i32,
                &b,
                nn32,
                1.0,
                &mut l2_xf,
                nn32 * c32,
            )?;
            let a = part(l2, at, l2.len() - at);
            let mut bar_x = part_mut(consume_bar, x * nn * n, nn * n);
            gpu.gemm(
                OP_T,
                OP_N,
                nn32,
                n32,
                c32,
                1.0,
                &a,
                nn32 * c32,
                &wf,
                a_stride as i32,
                1.0,
                &mut bar_x,
                nn32,
            )?;
        }
    }
    Ok(())
}

/// `fb-ci`'s private `consume_w`, copied: one order's W of the tile.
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

/// A call's counts, from its shape: the columns walked, the BLAS launches
/// (`rdm3_adjoint`: a tile's dm3 resum and digest pair, and per order the
/// consume, `n` strided batches (ca) or `n²` gemms (ac), its digest pair and
/// its `2 n²` transposes; `trans_rdm3_adjoint`: the digest pair), and the
/// transposed gather's link words read: `columns (links + links²)` for the
/// gather over the tile's own links, and with `today` `fb-ci`'s, every
/// determinant's lists every tile (`adjoint_gather.rs`'s `visits`, one pass
/// for the one-vector adjoint and two for the transition).
fn counts(card: &Card<'_>, fold: Option<f64>, tiles: usize, f3: bool, today: bool) -> String {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    let blas = if f3 {
        tiles * (3 + 2 * 2 + n + n * n + 2 * 2 * n * n)
    } else {
        tiles * 2
    };
    let links = 2.0 * f64::from(per(card.strings));
    let passes = if f3 { 1.0 } else { 2.0 };
    let words = if today {
        tiles as f64 * card.n_det() as f64 * (passes * links + links * links)
    } else {
        cols as f64 * (links + links * links)
    };
    format!("{cols} columns, {tiles} tiles, {blas} BLAS launches, {words:.3e} link words")
}

/// `Σ a b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A random tensor with the eightfold symmetry of `(tu|vw)`, the harness's
/// `eri`'s construction over a fresh stream.
fn symmetric_direction(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut uniform = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
    let mut eri = vec![0.0; n.pow(4)];
    for t in 0..n {
        for u in 0..=t {
            for v in 0..n {
                for w in 0..=v {
                    if t * n + u < v * n + w {
                        continue;
                    }
                    let x = uniform();
                    for (a, b) in [((t, u), (v, w)), ((v, w), (t, u))] {
                        for (p, q) in [a, (a.1, a.0)] {
                            for (r, s) in [b, (b.1, b.0)] {
                                eri[at(p, q, r, s)] = x;
                            }
                        }
                    }
                }
            }
        }
    }
    eri
}

/// One dot-product line: the adjoint's `⟨x̄, δ⟩` against the central
/// difference `(E₊ − E₋) / 2`, relative to `max |E±|`, the scale each E's
/// roundoff is of.
fn dot_check(what: &str, adjoint: f64, (plus, minus): (f64, f64)) -> bool {
    let fd = 0.5 * (plus - minus);
    let err = (adjoint - fd).abs() / plus.abs().max(minus.abs()).max(f64::MIN_POSITIVE);
    let ok = err <= BAR;
    println!(
        "dot {what}: adjoint {adjoint:.12e}, difference {fd:.12e}, {err:.3e} of max |E±| (bar \
         {BAR:.0e}) {}",
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

/// The dot-product test of both folded adjoints at `inputs`' size, at the
/// even random vector: its direction δ is the harness's even ket, which
/// keeps its parity (the transition's bra moves along the ket and its ket
/// along the bra), and `(tu|vw)`'s ε a symmetric random tensor. E is quadratic in the vector and bilinear in (bra, ket), so a
/// step of one is exact.
fn dot_test(card: &Card<'_>, inputs: &Inputs) -> Result<bool> {
    let n = inputs.n;
    let c = &inputs.even;
    let delta = &inputs.ket;
    let epsilon = symmetric_direction(n, 0x4240 + n as u64);
    let bars = [&inputs.dm3_bar, &inputs.f3ca_bar, &inputs.f3ac_bar];
    let energy = |run: &reference::Run| -> f64 {
        run.outputs
            .iter()
            .zip(bars)
            .map(|((_, t), b)| dot(t, b))
            .sum()
    };
    let shifted = |x: &[f64], d: &[f64], s: f64| -> Vec<f64> {
        x.iter().zip(d).map(|(a, b)| a + s * b).collect()
    };
    let tile = ADJOINT_TILE_BYTES;
    let e_c = [1.0, -1.0].map(|s| {
        reference::rdm3(card, &shifted(c, delta, s), &inputs.eri, tile).map(|r| energy(&r))
    });
    let e_eri = [1.0, -1.0].map(|s| {
        reference::rdm3(card, c, &shifted(&inputs.eri, &epsilon, s), tile).map(|r| energy(&r))
    });
    let trans_energy = |bra: &[f64], ket: &[f64]| -> Result<f64> {
        let run = reference::trans_rdm3(card, bra, ket)?;
        Ok(dot(&run.outputs[2].1, &inputs.dm3_bar))
    };
    let (bra, ket) = (c, &inputs.ket);
    // The bra's direction is the ket and the ket's the bra: both even.
    let e_bra = [1.0, -1.0].map(|s| trans_energy(&shifted(bra, ket, s), ket));
    let e_ket = [1.0, -1.0].map(|s| trans_energy(bra, &shifted(ket, bra, s)));

    let len = tiled(card.n_det(), tile, |w| rdm3_adjoint_scratch_len(n, w, true));
    let (cd, ed) = (card.upload(c), card.upload(&inputs.eri));
    let bars_d = bars.map(|b| card.upload(b));
    let (mut c_bar, mut e_bar) = (card.zeros(c.len()), card.zeros(n.pow(4)));
    let mut scratch = card.zeros(len);
    let fold = Some(1.0);
    rdm3_adjoint(
        card,
        fold,
        &cd,
        &ed,
        &bars_d,
        &mut c_bar,
        &mut e_bar,
        &mut scratch,
    )?;
    let (c_bar, e_bar) = (card.download(&c_bar), card.download(&e_bar));
    drop(scratch);
    let len = tiled(card.n_det(), tile, |w| {
        rdm3_adjoint_scratch_len(n, w, false)
    });
    let (bd, kd, bar) = (
        card.upload(bra),
        card.upload(ket),
        card.upload(&inputs.dm3_bar),
    );
    let (mut b_bar, mut k_bar) = (card.zeros(bra.len()), card.zeros(ket.len()));
    let mut scratch = card.zeros(len);
    trans_rdm3_adjoint(
        card,
        fold,
        (&bd, &kd),
        &bar,
        (&mut b_bar, &mut k_bar),
        &mut scratch,
    )?;
    let (b_bar, k_bar) = (card.download(&b_bar), card.download(&k_bar));
    let pair = |e: [Result<f64>; 2]| -> Result<(f64, f64)> {
        let [p, m] = e;
        Ok((p?, m?))
    };
    let mut ok = dot_check(
        &format!("CAS({n},{n}) rdm3_adjoint vector_bar"),
        dot(&c_bar, delta),
        pair(e_c)?,
    );
    ok &= dot_check(
        &format!("CAS({n},{n}) rdm3_adjoint eri_bar"),
        dot(&e_bar, &epsilon),
        pair(e_eri)?,
    );
    ok &= dot_check(
        &format!("CAS({n},{n}) trans_rdm3_adjoint bra_bar"),
        dot(&b_bar, ket),
        pair(e_bra)?,
    );
    ok &= dot_check(
        &format!("CAS({n},{n}) trans_rdm3_adjoint ket_bar"),
        dot(&k_bar, bra),
        pair(e_ket)?,
    );
    Ok(ok)
}

/// One case of `rdm3_adjoint`: the reference, the transposed gather and
/// the fold, one call each; false when a compare failed.
fn run_adjoint(card: &Card<'_>, what: &str, vector: &[f64], inputs: &Inputs) -> Result<bool> {
    let n = card.set.n_orbitals();
    let n_det = card.n_det();
    let m = card.set.count();
    println!("== {what} rdm3_adjoint, CAS({n},{n}), {n_det} determinants");
    let host_bars = [&inputs.dm3_bar, &inputs.f3ca_bar, &inputs.f3ac_bar];
    let mut ok = true;
    let sigma = parity(vector, m).expect("a vector of one swap parity");
    let want = reference::rdm3_adjoint(
        card,
        vector,
        &inputs.eri,
        (host_bars[0], host_bars[1], host_bars[2]),
    )?;
    println!(
        "reference rdm3_adjoint: {:.1} ms; {}",
        want.seconds * 1e3,
        counts(card, None, want.tiles, true, true)
    );
    let len = tiled(n_det, ADJOINT_TILE_BYTES, |w| {
        rdm3_adjoint_scratch_len(n, w, true)
    });
    let (c, e) = (card.upload(vector), card.upload(&inputs.eri));
    let bars = host_bars.map(|b| card.upload(b));
    let (mut c_bar, mut e_bar) = (card.zeros(n_det), card.zeros(n.pow(4)));
    let mut scratch = card.zeros(len);
    for (row, fold) in [("gather", None), ("fold", Some(sigma))] {
        let (tiles, seconds) = card.timed(|| {
            rdm3_adjoint(
                card,
                fold,
                &c,
                &e,
                &bars,
                &mut c_bar,
                &mut e_bar,
                &mut scratch,
            )
        })?;
        println!(
            "{row} rdm3_adjoint: {:.1} ms; {}",
            seconds * 1e3,
            counts(card, fold, tiles, true, false)
        );
        for (got, (name, w)) in [&c_bar, &e_bar].into_iter().zip(&want.outputs) {
            let tag = format!("{what} {row} rdm3_adjoint {name}");
            ok &= compare(&tag, &card.download(got), w, BAR);
        }
    }
    Ok(ok)
}

/// One case of `trans_rdm3_adjoint` between `bra` and `ket`: the
/// reference, the transposed gather and the fold, one call each; false
/// when a compare failed.
fn run_trans(
    card: &Card<'_>,
    what: &str,
    (bra, ket): (&[f64], &[f64]),
    inputs: &Inputs,
) -> Result<bool> {
    let n = card.set.n_orbitals();
    let n_det = card.n_det();
    let m = card.set.count();
    println!("== {what} trans_rdm3_adjoint, CAS({n},{n}), {n_det} determinants");
    let mut ok = true;
    let sigma = parity(bra, m).filter(|&s| parity(ket, m) == Some(s));
    let sigma = sigma.expect("a bra and a ket of one swap parity");
    let want = reference::trans_rdm3_adjoint(card, bra, ket, &inputs.dm3_bar)?;
    println!(
        "reference trans_rdm3_adjoint: {:.1} ms; {}",
        want.seconds * 1e3,
        counts(card, None, want.tiles, false, true)
    );
    let len = tiled(n_det, ADJOINT_TILE_BYTES, |w| {
        rdm3_adjoint_scratch_len(n, w, false)
    });
    let (b, k, bar) = (
        card.upload(bra),
        card.upload(ket),
        card.upload(&inputs.dm3_bar),
    );
    let (mut b_bar, mut k_bar) = (card.zeros(n_det), card.zeros(n_det));
    let mut scratch = card.zeros(len);
    for (row, fold) in [("gather", None), ("fold", Some(sigma))] {
        let (tiles, seconds) = card.timed(|| {
            trans_rdm3_adjoint(
                card,
                fold,
                (&b, &k),
                &bar,
                (&mut b_bar, &mut k_bar),
                &mut scratch,
            )
        })?;
        println!(
            "{row} trans_rdm3_adjoint: {:.1} ms; {}",
            seconds * 1e3,
            counts(card, fold, tiles, false, false)
        );
        for (got, (name, w)) in [&b_bar, &k_bar].into_iter().zip(&want.outputs) {
            let tag = format!("{what} {row} trans_rdm3_adjoint {name}");
            ok &= compare(&tag, &card.download(got), w, BAR);
        }
    }
    Ok(ok)
}

fn main() {
    let (mut sizes, mut reals) = (Vec::new(), Vec::new());
    let (mut first, mut dot) = (false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            "--first" => first = true,
            "--dot" => dot = true,
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    if first {
        let n = sizes.first().copied().unwrap_or(12);
        let inputs = random_inputs(n);
        with_card(n, |card| -> Result<()> {
            let bars = (
                &inputs.dm3_bar[..],
                &inputs.f3ca_bar[..],
                &inputs.f3ac_bar[..],
            );
            let run = reference::rdm3_adjoint(card, &inputs.even, &inputs.eri, bars)?;
            println!(
                "first: reference rdm3_adjoint CAS({n},{n}): {:.1} s, {} tiles",
                run.seconds, run.tiles
            );
            Ok(())
        })
        .unwrap_or_else(|e| panic!("CAS({n},{n}): {e}"));
        return;
    }
    // Each call gets a card of its own: the harness's ledger counts a
    // freed buffer's bytes against its cap, which the 3080's 10 GB reaches.
    let on_card = |n: usize, what: &str, f: &dyn Fn(&Card<'_>) -> Result<bool>| -> bool {
        with_card(n, |card| f(card)).unwrap_or_else(|e| panic!("{what}: {e}"))
    };
    let mut ok = true;
    for &n in &sizes {
        let inputs = random_inputs(n);
        if dot {
            ok &= on_card(n, "the dot test", &|card| dot_test(card, &inputs));
        }
        let pair = (inputs.even.as_slice(), inputs.ket.as_slice());
        ok &= on_card(n, "random even", &|card| {
            run_adjoint(card, "random even", &inputs.even, &inputs)
        });
        ok &= on_card(n, "random even", &|card| {
            run_trans(card, "random even", pair, &inputs)
        });
        if n == 10 {
            ok &= on_card(n, "random odd", &|card| {
                run_adjoint(card, "random odd", &inputs.odd, &inputs)
            });
        }
    }
    for path in &reals {
        let dim = fb_io::npy::read_npy_shape(path).expect("the npy's shape")[0];
        let n = [10, 12, 14]
            .into_iter()
            .find(|&n| {
                fb_ci::strings::StringSet::new(n, n / 2).is_ok_and(|s| s.count().pow(2) == dim)
            })
            .unwrap_or_else(|| panic!("{}: no CAS(n,n) of {dim} determinants", path.display()));
        let roots = read_roots(path, n).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let inputs = random_inputs(n);
        for (r, c) in roots.iter().enumerate() {
            let what = format!("{} root {r}", path.display());
            ok &= on_card(n, &what, &|card| run_adjoint(card, &what, c, &inputs));
        }
        // The transition once a file: roots 0 and 1, or root 0 and the
        // random ket.
        let ket = roots.get(1).unwrap_or(&inputs.ket);
        let what = if roots.len() > 1 {
            format!("{} roots 0 → 1", path.display())
        } else {
            format!("{} root 0 → the random ket", path.display())
        };
        ok &= on_card(n, &what, &|card| {
            run_trans(card, &what, (&roots[0], ket), &inputs)
        });
    }
    println!(
        "adjoint_combined: {}",
        if ok { "all checks ok" } else { "FAIL" }
    );
    std::process::exit(i32::from(!ok));
}
