//! `rdm3_adjoint` and `trans_rdm3_adjoint` with the acceleration page's
//! levers carried to the adjoints (#4240 and its chain #4408 – #4411), on
//! top of #4208's transposed gather: lever 1, the spin fold (#4240), and
//! lever 2, the pair wedge (#4408), each behind a switch;
//! `adjoint_combined.md` comes with the last piece.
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
//! **Lever 2 on an adjoint.** The forward digests run over L2's wedge rows
//! `(pq) ≥ (rs)` alone, 10 440 of 20 736 at n = 12 (`pair_wedge.md`), and
//! each n⁶ tensor is `pair_wedge_rebuild` of its packed wedge and the
//! commutator's Y: an f3's Y its fdm2, dm3's its dm2, itself the packed
//! dm3's trace (`pair_wedge_dm2`). The adjoint takes each bar back through
//! that rebuild once, first, onto a packed bar and a Y bar
//! (`fb_adjoint_combined_rebuild_adjoint`), the f3s' Y bars through
//! `fb_ci_rdm3_fdm2_adjoint` onto dm3's bar and dm3's Y bar through the
//! trace (`fb_adjoint_combined_dm2_adjoint`) onto its packed bar; then
//! every digest's transposes run over the packed rows, and the packed
//! tile's bar goes onto its rows of L2̄ (`fb_adjoint_combined_unpack_add`).
//! The packed tile takes `n² (n² + 1) / 2` doubles a column inside the same
//! 512 MiB, so the tile is narrower.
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
//! (`fb_ci::rdm`'s, today's) and one of each row in one process, on the
//! adjoints' 512 MiB tile, and compares each row's bars with the
//! reference's at 1e-10 relative to the tensor's max norm. The rows are the
//! transposed gather, the fold, the wedge and both at CAS(10,10), for the
//! marginal shares, and the transposed gather and both above it. The
//! transition is the even vector with the harness's ket, or a file's roots
//! 0 and 1 (root 0 and the random ket for a file of one root). `--first` times one reference `rdm3_adjoint` call
//! at the first case and stops. `--dot` adds, at each `--size`, the
//! wedge's three transposes checked against their forwards on random x and
//! y (`⟨A x, y⟩ = ⟨x, Aᵀ y⟩`), and the dot-product test of each folded
//! adjoint, with and without the wedge: E is quadratic in the vector and
//! linear in `(tu|vw)`, so a central difference of `reference::rdm3` /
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
    /// pair_wedge.cu: the tile's wedge rows of L2 into `packed`, pq-major
    /// (`rs_major` false).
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
    /// pair_wedge.cu: the n⁶ tensor from its packed wedge and Y (n⁴).
    fn pair_wedge_rebuild(
        stream: wwr_stream,
        n: i32,
        packed: *const f64,
        y: *const f64,
        full: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `pair_wedge_rebuild`, onto the
    /// packed wedge's bar and Y's, both overwritten.
    fn fb_adjoint_combined_rebuild_adjoint(
        stream: wwr_stream,
        n: i32,
        full_bar: *const f64,
        packed_bar: *mut f64,
        y_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `pair_wedge_dm2`, added onto
    /// the packed dm3's bar.
    fn fb_adjoint_combined_dm2_adjoint(
        stream: wwr_stream,
        n: i32,
        electrons: i32,
        dm2_bar: *const f64,
        packed_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `pair_wedge_pack`, the packed
    /// tile's bar added onto its rows of L2's.
    fn fb_adjoint_combined_unpack_add(
        stream: wwr_stream,
        n: i32,
        width: i32,
        packed_bar: *const f64,
        l2_bar: *mut f64,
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

/// The wedge's rows over `n` orbitals, `(pq) ≥ (rs)`: `n² (n² + 1) / 2`.
fn wedge_rows(n: usize) -> usize {
    let nn = n * n;
    nn * (nn + 1) / 2
}

/// The doubles of scratch the wedge's `rdm3_adjoint` takes at a tile of
/// `width` columns: the consume's `(tu|vw)` and its bar, the two fdm2 bars,
/// dm2 and dm3's Y bar, `n⁴` each; dm3's whole bar and the resummed dm3,
/// `n⁶` each; the resummed packed dm3 and the three packed bars, `n² P`
/// each (P the wedge's rows); and a column's R, L2, W_ca, W_ac, their bars
/// and its packed L2, `6 n² + 2 n⁴ + P`. With `f3` false, the transition's:
/// the packed dm3 bar and the Y bar, and a column's R, L2, their bars and
/// its packed L2.
fn wedge_scratch_len(n: usize, width: usize, f3: bool) -> usize {
    let (nn, n4, rows) = (n * n, n.pow(4), wedge_rows(n));
    if f3 {
        6 * n4 + 2 * n4 * nn + 4 * nn * rows + width * (6 * nn + 2 * n4 + rows)
    } else {
        nn * rows + n4 + width * (2 * nn + 2 * n4 + rows)
    }
}

/// `pair_wedge_pack`, pq-major, of the tile `l2` (`n⁴ × count`) into
/// `packed` (`P × count`).
fn pack(
    card: &Card<'_>,
    count: usize,
    l2: &impl DeviceSlice<f64>,
    packed: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n = card.set.n_orbitals();
    let out = write_address(packed);
    // SAFETY: l2 holds n⁴ count and packed P count doubles (the callers'
    // parts), apart.
    launch_status("pair_wedge_pack", || unsafe {
        pair_wedge_pack(
            card.gpu.stream().raw(),
            n as i32,
            count as i32,
            false,
            l2.as_ptr(),
            out,
        )
    })
}

/// `fb_adjoint_combined_unpack_add`: the packed tile's bar onto `l2_bar`.
fn unpack_add(
    card: &Card<'_>,
    count: usize,
    packed_bar: &impl DeviceSlice<f64>,
    l2_bar: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n = card.set.n_orbitals();
    let out = write_address(l2_bar);
    // SAFETY: packed_bar holds P count and l2_bar n⁴ count doubles, apart.
    launch_status("fb_adjoint_combined_unpack_add", || unsafe {
        fb_adjoint_combined_unpack_add(
            card.gpu.stream().raw(),
            n as i32,
            count as i32,
            packed_bar.as_ptr(),
            out,
        )
    })
}

/// `fb_adjoint_combined_rebuild_adjoint`: from the n⁶ bar `full_bar`, the
/// packed wedge's bar (`n² P`) and Y's (`n⁴`), both overwritten.
fn rebuild_adjoint(
    card: &Card<'_>,
    full_bar: &impl DeviceSlice<f64>,
    packed_bar: &mut impl DeviceSliceMut<f64>,
    y_bar: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n = card.set.n_orbitals();
    let (p, y) = (write_address(packed_bar), write_address(y_bar));
    // SAFETY: full_bar n⁶, packed_bar n² P, y_bar n⁴, all apart.
    launch_status("fb_adjoint_combined_rebuild_adjoint", || unsafe {
        fb_adjoint_combined_rebuild_adjoint(
            card.gpu.stream().raw(),
            n as i32,
            full_bar.as_ptr(),
            p,
            y,
        )
    })
}

/// `fb_adjoint_combined_dm2_adjoint`: `dm2_bar` (`n⁴`) onto the packed
/// dm3's bar.
fn dm2_adjoint(
    card: &Card<'_>,
    dm2_bar: &impl DeviceSlice<f64>,
    packed_bar: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n = card.set.n_orbitals();
    let electrons = 2 * card.set.n_electrons();
    let p = write_address(packed_bar);
    // SAFETY: dm2_bar n⁴ and packed_bar n² P, apart.
    launch_status("fb_adjoint_combined_dm2_adjoint", || unsafe {
        fb_adjoint_combined_dm2_adjoint(
            card.gpu.stream().raw(),
            n as i32,
            electrons as i32,
            dm2_bar.as_ptr(),
            p,
        )
    })
}

/// dm2 from the packed dm3 (`pair_wedge_dm2`), then the whole dm3 from
/// both (`pair_wedge_rebuild`).
fn unpack_dm3(
    card: &Card<'_>,
    packed: &impl DeviceSlice<f64>,
    dm2: &mut impl DeviceSliceMut<f64>,
    dm3: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n = card.set.n_orbitals();
    let electrons = 2 * card.set.n_electrons();
    let raw = card.gpu.stream().raw();
    let d2 = write_address(dm2);
    // SAFETY: packed n² P and dm2 n⁴, apart.
    launch_status("pair_wedge_dm2", || unsafe {
        pair_wedge_dm2(raw, n as i32, electrons as i32, packed.as_ptr(), d2)
    })?;
    let d3 = write_address(dm3);
    // SAFETY: packed n² P, dm2 n⁴ and dm3 n⁶, apart.
    launch_status("pair_wedge_rebuild", || unsafe {
        pair_wedge_rebuild(raw, n as i32, packed.as_ptr(), dm2.as_ptr(), d3)
    })
}

/// A wedge digest's transpose onto its other operand, over a tile of
/// `count` columns: the forward is `P += L2_P Xᵀ` (`pair_wedge.rs`'s
/// digest), so `X̄ = P̄ᵀ L2_P` into `x_bar` (`n² × count`), overwritten, from
/// the packed bar `acc_bar` (`P × n²` row-major) and the packed tile `lp`
/// (`P × count`).
fn wedge_x_bar(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    acc_bar: &impl DeviceSlice<f64>,
    lp: &impl DeviceSlice<f64>,
    x_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // The wedge's rows, n² and count are within n⁴ count, which the tile's
    // width keeps within the BLAS's i32.
    let (nn32, p32, c32) = ((n * n) as i32, wedge_rows(n) as i32, count as i32);
    // Column-major, L2_P is count × P, X̄ count × n² and P̄ n² × P.
    gpu.gemm(
        OP_N, OP_T, c32, nn32, p32, 1.0, lp, c32, acc_bar, nn32, 0.0, x_bar, c32,
    )
}

/// The same digest's transpose onto the packed tile: `L2̄_P = β L2̄_P + P̄ X`
/// into `lp_bar` (`P × count`), with `beta` 0 or 1.
fn wedge_lp_bar(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    acc_bar: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    beta: f64,
    lp_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (nn32, p32, c32) = ((n * n) as i32, wedge_rows(n) as i32, count as i32);
    gpu.gemm(
        OP_N, OP_N, c32, p32, nn32, 1.0, x, c32, acc_bar, nn32, beta, lp_bar, c32,
    )
}

/// The wedge's forward digest, `P += L2_P Xᵀ`, `P` being `P × n²`
/// row-major: the resummed dm3's.
fn wedge_digest(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    x: &impl DeviceSlice<f64>,
    lp: &impl DeviceSlice<f64>,
    acc: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (nn32, p32, c32) = ((n * n) as i32, wedge_rows(n) as i32, count as i32);
    gpu.gemm(
        OP_T, OP_N, nn32, p32, c32, 1.0, x, c32, lp, c32, 1.0, acc, nn32,
    )
}

/// [`rdm3_adjoint`] with lever 2, the pair wedge, over every determinant
/// or, with `fold`, the triangle (lever 1 as there). Once, first, each n⁶
/// bar is taken back through the rebuild that made its tensor: the f3s'
/// onto their packed bars and their fdm2 bars
/// (`fb_adjoint_combined_rebuild_adjoint`), `fb_ci_rdm3_fdm2_adjoint` adds
/// the fdm2 bars to dm3's, and dm3's whole bar goes onto its packed bar and
/// its Y bar, whose dm2 trace (`fb_adjoint_combined_dm2_adjoint`) adds onto
/// the packed bar too. Per tile: R and L2 gathered, L2's wedge rows packed
/// (`pair_wedge_pack`), the packed dm3 resummed for the integrals' bar,
/// each order's W by the consume, then `R̄`, `W̄_ca` and `W̄_ac` from the
/// packed bars and the packed tile, the packed tile overwritten with its
/// bar `P̄_dm3 R + P̄_ca W_ca + P̄_ac W_ac`, added onto L2̄'s rows
/// (`fb_adjoint_combined_unpack_add`), each consume transposed onto L2̄ and
/// its own bar as `fb-ci`'s, and the transposed gather. After the last
/// tile, dm3 is unpacked from the resummed packed dm3 for
/// `fb_ci_rdm3_eri_adjoint`.
fn rdm3_adjoint_wedge(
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
    let (nn, n4, n6, rows) = (n * n, n.pow(4), n.pow(6), wedge_rows(n));
    let cols = columns(card, fold);
    let n32 = n as i32;
    let per_det = wedge_scratch_len(n, 1, true) - wedge_scratch_len(n, 0, true);
    let width = ((scratch.len() - wedge_scratch_len(n, 0, true)) / per_det)
        .min(cols)
        .min(i32::MAX as usize / n4);
    let (mut consume, mut rest) = split_at_mut(scratch, n4);
    let (mut consume_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm2, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm3_whole_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut dm3, mut rest) = split_at_mut(&mut rest, n6);
    let (mut packed_dm3, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut p_dm3_bar, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut p_ca_bar, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut p_ac_bar, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut w_ca, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut w_ac, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut r_bar, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2_bar, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut w_ca_bar, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut w_ac_bar, mut lp) = split_at_mut(&mut rest, nn * width);

    let stream = gpu.stream();
    let raw = stream.raw();
    stream.zero(vector_bar)?;
    stream.zero(&mut consume_bar)?;
    stream.zero(&mut packed_dm3)?;
    let consume_p = write_address(&mut consume);
    // SAFETY: eri and the consume are n⁴ each, apart.
    launch_status("fb_ci_rdm3_consume_eri", || unsafe {
        fb_ci_rdm3_consume_eri(raw, n32, eri.as_ptr(), consume_p)
    })?;
    rebuild_adjoint(card, &bars[1], &mut p_ca_bar, &mut fdm2_ca_bar)?;
    rebuild_adjoint(card, &bars[2], &mut p_ac_bar, &mut fdm2_ac_bar)?;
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
    rebuild_adjoint(card, &dm3_whole_bar, &mut p_dm3_bar, &mut dm2_bar)?;
    dm2_adjoint(card, &dm2_bar, &mut p_dm3_bar)?;
    let y = write_address(vector_bar);
    let mut tiles = 0;
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut w_ca_t = part_mut(&mut w_ca, 0, count * nn);
        let mut w_ac_t = part_mut(&mut w_ac, 0, count * nn);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        let mut w_ca_bar_t = part_mut(&mut w_ca_bar, 0, count * nn);
        let mut w_ac_bar_t = part_mut(&mut w_ac_bar, 0, count * nn);
        let mut lpt = part_mut(&mut lp, 0, count * rows);
        let c = vector.as_ptr();
        gather(
            card,
            fold.is_some(),
            (begin, count),
            (c, c),
            write_address(&mut rt),
            write_address(&mut l2t),
        )?;
        pack(card, count, &l2t, &mut lpt)?;
        wedge_digest(gpu, n, count, &rt, &lpt, &mut packed_dm3)?;
        consume_w(gpu, n, count, true, &consume, &l2t, &mut w_ca_t)?;
        consume_w(gpu, n, count, false, &consume, &l2t, &mut w_ac_t)?;
        wedge_x_bar(gpu, n, count, &p_dm3_bar, &lpt, &mut r_bar_t)?;
        wedge_x_bar(gpu, n, count, &p_ca_bar, &lpt, &mut w_ca_bar_t)?;
        wedge_x_bar(gpu, n, count, &p_ac_bar, &lpt, &mut w_ac_bar_t)?;
        // The packed tile is read for the last time: its bar takes its place.
        wedge_lp_bar(gpu, n, count, &p_dm3_bar, &rt, 0.0, &mut lpt)?;
        wedge_lp_bar(gpu, n, count, &p_ca_bar, &w_ca_t, 1.0, &mut lpt)?;
        wedge_lp_bar(gpu, n, count, &p_ac_bar, &w_ac_t, 1.0, &mut lpt)?;
        stream.zero(&mut l2_bar_t)?;
        unpack_add(card, count, &lpt, &mut l2_bar_t)?;
        for (ca, w_bar_t) in [(true, &w_ca_bar_t), (false, &w_ac_bar_t)] {
            consume_adjoint(
                gpu,
                n,
                count,
                ca,
                (&consume, &l2t),
                w_bar_t,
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
    unpack_dm3(card, &packed_dm3, &mut dm2, &mut dm3)?;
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

/// [`trans_rdm3_adjoint`] with lever 2, the pair wedge: dm3 is the rebuild
/// of its packed wedge and of dm2, itself the packed dm3's trace, so
/// `dm3_bar` goes back onto the packed bar and the Y bar once, first, and
/// the Y bar onto the packed bar by the trace's transpose: the remainder
/// the wedge leaves onto dm2's bar. Per tile: R and L2 gathered, L2's wedge
/// rows packed, `R̄ = P̄ᵀ L2_P`, the packed tile overwritten with its bar
/// `P̄ R` and added onto L2̄'s rows, and the one transposed gather for both
/// bars. With `fold`, the triangle and the mirror as there.
fn trans_rdm3_adjoint_wedge(
    card: &Card<'_>,
    fold: Option<f64>,
    (bra, ket): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    dm3_bar: &DeviceBuf<f64>,
    (bra_bar, ket_bar): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    scratch: &mut DeviceBuf<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4, rows) = (n * n, n.pow(4), wedge_rows(n));
    let cols = columns(card, fold);
    let per_det = wedge_scratch_len(n, 1, false) - wedge_scratch_len(n, 0, false);
    let width = ((scratch.len() - wedge_scratch_len(n, 0, false)) / per_det)
        .min(cols)
        .min(i32::MAX as usize / n4);
    let (mut p_bar, mut rest) = split_at_mut(scratch, nn * rows);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut r_bar, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2_bar, mut lp) = split_at_mut(&mut rest, n4 * width);
    let stream = gpu.stream();
    stream.zero(bra_bar)?;
    stream.zero(ket_bar)?;
    rebuild_adjoint(card, dm3_bar, &mut p_bar, &mut dm2_bar)?;
    dm2_adjoint(card, &dm2_bar, &mut p_bar)?;
    let (bra_y, ket_y) = (write_address(bra_bar), write_address(ket_bar));
    let mut tiles = 0;
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        let mut lpt = part_mut(&mut lp, 0, count * rows);
        gather(
            card,
            fold.is_some(),
            (begin, count),
            (bra.as_ptr(), ket.as_ptr()),
            write_address(&mut rt),
            write_address(&mut l2t),
        )?;
        pack(card, count, &l2t, &mut lpt)?;
        wedge_x_bar(gpu, n, count, &p_bar, &lpt, &mut r_bar_t)?;
        wedge_lp_bar(gpu, n, count, &p_bar, &rt, 0.0, &mut lpt)?;
        stream.zero(&mut l2_bar_t)?;
        unpack_add(card, count, &lpt, &mut l2_bar_t)?;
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
/// (`rdm3_adjoint`: a tile's dm3 resum, per order the consume, `n` strided
/// batches (ca) or `n²` gemms (ac), and its `2 n²` transposes, and the three
/// digests' six transposes, with or without the wedge;
/// `trans_rdm3_adjoint`: the digest's two), the gemms' flops (a column's
/// seven `n² × rows` products for `rdm3_adjoint` and the consumes'
/// `12 n⁵`, or two for the transition, rows being `n⁴` or the wedge's
/// `n² (n² + 1) / 2`), and the transposed gather's link words read over
/// the tile's own links, `columns (links + links²)` (`fb-ci`'s own since
/// #4233, as this one's).
fn counts(card: &Card<'_>, (fold, wedge): (Option<f64>, bool), tiles: usize, f3: bool) -> String {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    let nn = n * n;
    let rows = if wedge { wedge_rows(n) } else { nn * nn } as f64;
    let (blas, flops) = if f3 {
        let per_col = 7.0 * 2.0 * nn as f64 * rows + 12.0 * (n as f64).powi(5);
        (
            tiles * (3 + 2 * 2 + n + nn + 2 * 2 * nn),
            cols as f64 * per_col,
        )
    } else {
        (tiles * 2, cols as f64 * 2.0 * 2.0 * nn as f64 * rows)
    };
    let links = 2.0 * f64::from(per(card.strings));
    let words = cols as f64 * (links + links * links);
    format!(
        "{cols} columns, {tiles} tiles, {blas} BLAS launches, {:.3} TFLOP, {words:.3e} link words",
        flops * 1e-12
    )
}

/// `Σ a b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `len` uniform draws in [-1, 1) from `seed`, splitmix64 as the
/// harness's.
fn draws(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// A random tensor with the eightfold symmetry of `(tu|vw)`, the harness's
/// `eri`'s construction over [`draws`] from `seed`.
fn symmetric_direction(n: usize, seed: u64) -> Vec<f64> {
    let mut values = draws(n.pow(4), seed).into_iter();
    let mut uniform = || values.next().expect("n⁴ draws cover the unique elements");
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
/// along the bra), and `(tu|vw)`'s ε a symmetric random tensor. E is
/// quadratic in the vector and bilinear in (bra, ket), so a step of one is
/// exact. Every call runs on a card of its own, as `main`'s cases do.
fn dot_test(inputs: &Inputs) -> Result<bool> {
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
    let pm = |f: &dyn Fn(f64) -> Result<f64>| -> Result<(f64, f64)> { Ok((f(1.0)?, f(-1.0)?)) };
    let e_c = pm(&|s| {
        with_card(n, |card| {
            reference::rdm3(card, &shifted(c, delta, s), &inputs.eri, tile).map(|r| energy(&r))
        })
    })?;
    let e_eri = pm(&|s| {
        with_card(n, |card| {
            reference::rdm3(card, c, &shifted(&inputs.eri, &epsilon, s), tile).map(|r| energy(&r))
        })
    })?;
    let trans_energy = |bra: &[f64], ket: &[f64]| -> Result<f64> {
        with_card(n, |card| {
            let run = reference::trans_rdm3(card, bra, ket)?;
            Ok(dot(&run.outputs[2].1, &inputs.dm3_bar))
        })
    };
    let (bra, ket) = (c, &inputs.ket);
    // The bra's direction is the ket and the ket's the bra: both even.
    let e_bra = pm(&|s| trans_energy(&shifted(bra, ket, s), ket))?;
    let e_ket = pm(&|s| trans_energy(bra, &shifted(ket, bra, s)))?;

    let mut ok = true;
    for (row, wedge) in [("fold", false), ("fold+wedge", true)] {
        let fold = Some(1.0);
        let (c_bar, e_bar) = with_card(n, |card| -> Result<(Vec<f64>, Vec<f64>)> {
            let (cd, ed) = (card.upload(c), card.upload(&inputs.eri));
            let bars_d = bars.map(|b| card.upload(b));
            let (mut c_bar, mut e_bar) = (card.zeros(c.len()), card.zeros(n.pow(4)));
            call_adjoint(
                card,
                (fold, wedge),
                (&cd, &ed, &bars_d),
                &mut c_bar,
                &mut e_bar,
            )?;
            Ok((card.download(&c_bar), card.download(&e_bar)))
        })?;
        let (b_bar, k_bar) = with_card(n, |card| -> Result<(Vec<f64>, Vec<f64>)> {
            let (bd, kd, bar) = (
                card.upload(bra),
                card.upload(ket),
                card.upload(&inputs.dm3_bar),
            );
            let (mut b_bar, mut k_bar) = (card.zeros(bra.len()), card.zeros(ket.len()));
            call_trans(
                card,
                (fold, wedge),
                (&bd, &kd, &bar),
                &mut b_bar,
                &mut k_bar,
            )?;
            Ok((card.download(&b_bar), card.download(&k_bar)))
        })?;
        ok &= dot_check(
            &format!("CAS({n},{n}) {row} rdm3_adjoint vector_bar"),
            dot(&c_bar, delta),
            e_c,
        );
        ok &= dot_check(
            &format!("CAS({n},{n}) {row} rdm3_adjoint eri_bar"),
            dot(&e_bar, &epsilon),
            e_eri,
        );
        ok &= dot_check(
            &format!("CAS({n},{n}) {row} trans_rdm3_adjoint bra_bar"),
            dot(&b_bar, ket),
            e_bra,
        );
        ok &= dot_check(
            &format!("CAS({n},{n}) {row} trans_rdm3_adjoint ket_bar"),
            dot(&k_bar, bra),
            e_ket,
        );
    }
    Ok(ok)
}

/// The bar of a transpose check, `|⟨A x, y⟩ − ⟨x, Aᵀ y⟩| / (‖A x‖ ‖y‖)`:
/// two fp64 sums of the same up to ~10⁷ products in other orders, the
/// Cauchy–Schwarz scale of either.
const TRANSPOSE_BAR: f64 = 1e-12;

/// One transpose line, against [`TRANSPOSE_BAR`].
fn transpose_check(what: &str, (ax_y, x_aty): (f64, f64), scale: f64) -> bool {
    let err = (ax_y - x_aty).abs() / scale.max(f64::MIN_POSITIVE);
    let ok = err <= TRANSPOSE_BAR;
    println!(
        "transpose {what}: ⟨A x, y⟩ {ax_y:.15e}, ⟨x, Aᵀ y⟩ {x_aty:.15e}, {err:.3e} (bar \
         {TRANSPOSE_BAR:.0e}) {}",
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

/// Check (b) of the wedge's three transposes on random x and y at the
/// card's size: `fb_adjoint_combined_rebuild_adjoint` against
/// `pair_wedge_rebuild` (x the packed wedge and Y), the dm2 trace's
/// against `pair_wedge_dm2`, and `fb_adjoint_combined_unpack_add` against
/// `pair_wedge_pack` at a tile of 7 columns.
fn wedge_transpose_test(card: &Card<'_>) -> Result<bool> {
    let n = card.set.n_orbitals();
    let (nn, n4, n6, rows) = (n * n, n.pow(4), n.pow(6), wedge_rows(n));
    let norm = |v: &[f64]| dot(v, v).sqrt();
    let seed = 0x4408_0000 + n as u64;
    let mut ok = true;

    // The rebuild: x = (P, Y), y the n⁶ bar.
    let (p, yv, t_bar) = (
        draws(nn * rows, seed),
        draws(n4, seed + 1),
        draws(n6, seed + 2),
    );
    let (pd, yd, td) = (card.upload(&p), card.upload(&yv), card.upload(&t_bar));
    let mut full = card.zeros(n6);
    let out = write_address(&mut full);
    // SAFETY: P n² P, Y n⁴, full n⁶, apart.
    launch_status("pair_wedge_rebuild", || unsafe {
        pair_wedge_rebuild(
            card.gpu.stream().raw(),
            n as i32,
            pd.as_ptr(),
            yd.as_ptr(),
            out,
        )
    })?;
    let full = card.download(&full);
    let (mut p_bar, mut y_bar) = (card.zeros(nn * rows), card.zeros(n4));
    rebuild_adjoint(card, &td, &mut p_bar, &mut y_bar)?;
    let (p_bar, y_bar) = (card.download(&p_bar), card.download(&y_bar));
    ok &= transpose_check(
        &format!("CAS({n},{n}) rebuild"),
        (dot(&full, &t_bar), dot(&p, &p_bar) + dot(&yv, &y_bar)),
        norm(&full) * norm(&t_bar),
    );

    // The dm2 trace: x = P, y the dm2 bar.
    let d2_bar = draws(n4, seed + 3);
    let d2d = card.upload(&d2_bar);
    let mut d2 = card.zeros(n4);
    let electrons = 2 * card.set.n_electrons();
    let out = write_address(&mut d2);
    // SAFETY: P n² P and dm2 n⁴, apart.
    launch_status("pair_wedge_dm2", || unsafe {
        pair_wedge_dm2(
            card.gpu.stream().raw(),
            n as i32,
            electrons as i32,
            pd.as_ptr(),
            out,
        )
    })?;
    let d2 = card.download(&d2);
    let mut p_bar = card.zeros(nn * rows);
    dm2_adjoint(card, &d2d, &mut p_bar)?;
    let p_bar = card.download(&p_bar);
    ok &= transpose_check(
        &format!("CAS({n},{n}) dm2 trace"),
        (dot(&d2, &d2_bar), dot(&p, &p_bar)),
        norm(&d2) * norm(&d2_bar),
    );

    // The pack: x = an L2 tile, y the packed tile's bar.
    let count = 7;
    let (l2, lp_bar) = (draws(n4 * count, seed + 4), draws(rows * count, seed + 5));
    let (l2d, lpd) = (card.upload(&l2), card.upload(&lp_bar));
    let mut lp = card.zeros(rows * count);
    pack(card, count, &l2d, &mut lp)?;
    let lp = card.download(&lp);
    let mut l2_bar = card.zeros(n4 * count);
    unpack_add(card, count, &lpd, &mut l2_bar)?;
    let l2_bar = card.download(&l2_bar);
    ok &= transpose_check(
        &format!("CAS({n},{n}) pack"),
        (dot(&lp, &lp_bar), dot(&l2, &l2_bar)),
        norm(&lp) * norm(&lp_bar),
    );
    Ok(ok)
}

/// One timed `rdm3_adjoint` call with the levers `(fold, wedge)`, at the
/// adjoints' 512 MiB tile of its own scratch: its tiles and seconds.
fn call_adjoint(
    card: &Card<'_>,
    (fold, wedge): (Option<f64>, bool),
    (c, e, bars): (&DeviceBuf<f64>, &DeviceBuf<f64>, &[DeviceBuf<f64>; 3]),
    c_bar: &mut DeviceBuf<f64>,
    e_bar: &mut DeviceBuf<f64>,
) -> Result<(usize, f64)> {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    let len = if wedge {
        tiled(cols, ADJOINT_TILE_BYTES, |w| wedge_scratch_len(n, w, true))
    } else {
        tiled(cols, ADJOINT_TILE_BYTES, |w| {
            rdm3_adjoint_scratch_len(n, w, true)
        })
    };
    let mut scratch = card.zeros(len);
    card.timed(|| {
        if wedge {
            rdm3_adjoint_wedge(card, fold, c, e, bars, c_bar, e_bar, &mut scratch)
        } else {
            rdm3_adjoint(card, fold, c, e, bars, c_bar, e_bar, &mut scratch)
        }
    })
}

/// One timed `trans_rdm3_adjoint` call with the levers `(fold, wedge)`, as
/// [`call_adjoint`].
fn call_trans(
    card: &Card<'_>,
    (fold, wedge): (Option<f64>, bool),
    (b, k, bar): (&DeviceBuf<f64>, &DeviceBuf<f64>, &DeviceBuf<f64>),
    b_bar: &mut DeviceBuf<f64>,
    k_bar: &mut DeviceBuf<f64>,
) -> Result<(usize, f64)> {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    let len = if wedge {
        tiled(cols, ADJOINT_TILE_BYTES, |w| wedge_scratch_len(n, w, false))
    } else {
        tiled(cols, ADJOINT_TILE_BYTES, |w| {
            rdm3_adjoint_scratch_len(n, w, false)
        })
    };
    let mut scratch = card.zeros(len);
    card.timed(|| {
        if wedge {
            trans_rdm3_adjoint_wedge(card, fold, (b, k), bar, (b_bar, k_bar), &mut scratch)
        } else {
            trans_rdm3_adjoint(card, fold, (b, k), bar, (b_bar, k_bar), &mut scratch)
        }
    })
}

/// The rows a case runs past the reference, `(name, fold, wedge)` with σ
/// the vector's parity: at CAS(10,10) every lever on and off, for the
/// marginal shares; above it the transposed gather and the headline.
fn rows(n: usize, sigma: f64) -> Vec<(&'static str, Option<f64>, bool)> {
    let all = vec![
        ("gather", None, false),
        ("fold", Some(sigma), false),
        ("wedge", None, true),
        ("fold+wedge", Some(sigma), true),
    ];
    if n <= 10 { all } else { vec![all[0], all[3]] }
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
        counts(card, (None, false), want.tiles, true)
    );
    let (c, e) = (card.upload(vector), card.upload(&inputs.eri));
    let bars = host_bars.map(|b| card.upload(b));
    let (mut c_bar, mut e_bar) = (card.zeros(n_det), card.zeros(n.pow(4)));
    for (row, fold, wedge) in rows(n, sigma) {
        let (tiles, seconds) =
            call_adjoint(card, (fold, wedge), (&c, &e, &bars), &mut c_bar, &mut e_bar)?;
        println!(
            "{row} rdm3_adjoint: {:.1} ms; {}",
            seconds * 1e3,
            counts(card, (fold, wedge), tiles, true)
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
        counts(card, (None, false), want.tiles, false)
    );
    let (b, k, bar) = (
        card.upload(bra),
        card.upload(ket),
        card.upload(&inputs.dm3_bar),
    );
    let (mut b_bar, mut k_bar) = (card.zeros(n_det), card.zeros(n_det));
    for (row, fold, wedge) in rows(n, sigma) {
        let (tiles, seconds) =
            call_trans(card, (fold, wedge), (&b, &k, &bar), &mut b_bar, &mut k_bar)?;
        println!(
            "{row} trans_rdm3_adjoint: {:.1} ms; {}",
            seconds * 1e3,
            counts(card, (fold, wedge), tiles, false)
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
            ok &= on_card(n, "the wedge's transposes", &wedge_transpose_test);
            ok &= dot_test(&inputs).unwrap_or_else(|e| panic!("the dot test: {e}"));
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
