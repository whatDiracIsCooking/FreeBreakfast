//! `rdm3_adjoint` and `trans_rdm3_adjoint` with the transposed gather over
//! the tile's own links (#4208, section 7.2 of the acceleration page):
//! `kernels/adjoint_gather.cu`'s `fb_adjoint_gather` in place of
//! `fb_ci_rdm3_gather_adjoint`, one thread a (link, tile determinant) adding
//! by fp64 atomics, where today's walks every determinant every tile. The
//! rest of each tile is `fb_ci::rdm`'s, the same launches in the same
//! order at the same tile: its gather, wedge, fdm2 and integral adjoints by
//! their C ABI names, and the tile's gemms, copies of `fb-ci`'s private
//! `digest_adjoint`, `consume_w` and `consume_adjoint`. `adjoint_gather.md`
//! has the results.
//!
//! ```text
//! adjoint_gather [--size 10|12]... [--real PATH]... [--build adjoint|trans] [--profile]
//! ```
//!
//! Each case (the harness's even random vector at each `--size`, and each
//! `--real` file's roots, with the size's random `(tu|vw)` and bars) runs
//! `fb_ci::rdm`'s adjoint as the reference, then this one twice, each bar
//! compared at 1e-10 relative to its max norm. The transition is the even
//! vector with the harness's ket, or a file's roots 0 and 1 (root 0 and the
//! random ket for a file of one root). `--build` picks one adjoint (both by
//! default); `--profile` makes one call of each and no reference, for
//! `nsys`. The exit status is 1 when a compare fails.

#![allow(
    clippy::too_many_arguments,
    reason = "the copies of fb-ci's helpers keep their signatures"
)]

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
}

/// The milestone's bar: a reordered fp64 sum, relative to the max norm.
const BAR: f64 = 1e-10;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The links a string's list holds.
fn per(set: &DeviceStringSet) -> i32 {
    (set.replacements().len() / set.strings().len().max(1)) as i32
}

/// `launch_status` of one of this crate's or fb-ci's wrappers.
fn launched(what: &str, launch: impl FnOnce() -> fb_launch_status) -> Result<()> {
    launch_status(what, launch)
}

/// `fb_ci_rdm3_gather` of the tile `[begin, begin + count)`: R over `ket`
/// and L2 over `bra`, overwritten.
fn gather(
    card: &Card<'_>,
    (begin, count): (usize, usize),
    (bra, ket): (*const f64, *const f64),
    r: *mut f64,
    l2: *mut f64,
) -> Result<()> {
    let set = card.strings;
    let (links, p, m) = (
        set.replacements().as_ptr().on(card.gpu.stream()),
        per(set),
        set.strings().len() as i32,
    );
    let n = set.n_orbitals() as i32;
    // SAFETY: R holds n² count and L2 n⁴ count doubles (the caller's
    // parts), the vectors m² each; the tile ends at or before m².
    launched("fb_ci_rdm3_gather", || unsafe {
        fb_ci_rdm3_gather(
            card.gpu.stream().raw(),
            false,
            false,
            n,
            m,
            m,
            links,
            p,
            links,
            p,
            begin as i32,
            count as i32,
            bra,
            ket,
            r,
            l2,
        )
    })
}

/// `fb_adjoint_gather` of the tile `[begin, begin + count)`: R̄ onto `r_y`
/// and L2̄ onto `l2_y`, a null pair skipped.
fn gather_adjoint(
    card: &Card<'_>,
    (begin, count): (usize, usize),
    (r_bar, l2_bar): (*const f64, *const f64),
    (r_y, l2_y): (*mut f64, *mut f64),
) -> Result<()> {
    let set = card.strings;
    let (links, p, m) = (
        set.replacements().as_ptr().on(card.gpu.stream()),
        per(set),
        set.strings().len() as i32,
    );
    let n = set.n_orbitals() as i32;
    // SAFETY: the bars hold the tile's n² count and n⁴ count doubles, the
    // targets m² each; the kernel skips a link outside its set, and adds to
    // the targets by atomics alone.
    launched("fb_adjoint_gather", || unsafe {
        fb_adjoint_gather(
            card.gpu.stream().raw(),
            n,
            m,
            m,
            links,
            p,
            links,
            p,
            begin as i32,
            count as i32,
            r_bar,
            l2_bar,
            r_y,
            l2_y,
        )
    })
}

/// `fb_ci::rdm::rdm3_adjoint` with the f3 bars, launch for launch, but the
/// transposed gather: `vector_bar` and `eri_bar` overwritten; the tiles.
/// It does not synchronize.
fn rdm3_adjoint(
    card: &Card<'_>,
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
    let n_det = card.n_det();
    let n32 = n as i32;
    let per_det = rdm3_adjoint_scratch_len(n, 1, true) - rdm3_adjoint_scratch_len(n, 0, true);
    let width = ((scratch.len() - rdm3_adjoint_scratch_len(n, 0, true)) / per_det)
        .min(n_det)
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
    let consume_p = write_address(&mut consume, stream);
    // SAFETY: eri and the consume are n⁴ each, apart.
    launched("fb_ci_rdm3_consume_eri", || unsafe {
        fb_ci_rdm3_consume_eri(raw, n32, eri.as_ptr().on(stream), consume_p)
    })?;
    for (f3_bar, raw_bar, fdm2_bar) in [
        (&bars[1], &mut raw_ca_bar, &mut fdm2_ca_bar),
        (&bars[2], &mut raw_ac_bar, &mut fdm2_ac_bar),
    ] {
        let (raw_p, fdm2_p) = (
            write_address(raw_bar, stream),
            write_address(fdm2_bar, stream),
        );
        // SAFETY: f3_bar and raw_bar n⁶, fdm2_bar n⁴, all apart.
        launched("fb_ci_rdm3_wedge_adjoint", || unsafe {
            fb_ci_rdm3_wedge_adjoint(raw, n32, f3_bar.as_ptr().on(stream), raw_p, fdm2_p)
        })?;
    }
    let whole_p = write_address(&mut dm3_whole_bar, stream);
    // SAFETY: eri and the fdm2 bars n⁴, dm3_bar and the whole bar n⁶, apart.
    launched("fb_ci_rdm3_fdm2_adjoint", || unsafe {
        fb_ci_rdm3_fdm2_adjoint(
            raw,
            n32,
            eri.as_ptr().on(stream),
            fdm2_ca_bar.as_ptr().on(stream),
            fdm2_ac_bar.as_ptr().on(stream),
            bars[0].as_ptr().on(stream),
            whole_p,
        )
    })?;
    let y = write_address(vector_bar, stream);
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        let c = vector.as_ptr().on(stream);
        gather(
            card,
            (begin, count),
            (c, c),
            write_address(&mut rt, stream),
            write_address(&mut l2t, stream),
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
            (begin, count),
            (r_bar_t.as_ptr().on(stream), l2_bar_t.as_ptr().on(stream)),
            (y, y),
        )?;
        tiles += 1;
    }
    let eri_bar_p = write_address(eri_bar, stream);
    // SAFETY: dm3 n⁶, the fdm2 and consume bars n⁴, eri_bar n⁴, apart.
    launched("fb_ci_rdm3_eri_adjoint", || unsafe {
        fb_ci_rdm3_eri_adjoint(
            raw,
            n32,
            dm3.as_ptr().on(stream),
            fdm2_ca_bar.as_ptr().on(stream),
            fdm2_ac_bar.as_ptr().on(stream),
            consume_bar.as_ptr().on(stream),
            eri_bar_p,
        )
    })?;
    Ok(tiles)
}

/// `fb_ci::rdm::trans_rdm3_adjoint`, launch for launch, but one transposed
/// gather a tile for both bars: `bra_bar` and `ket_bar` overwritten; the
/// tiles. It does not synchronize.
fn trans_rdm3_adjoint(
    card: &Card<'_>,
    (bra, ket): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    dm3_bar: &DeviceBuf<f64>,
    (bra_bar, ket_bar): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    scratch: &mut DeviceBuf<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let n_det = card.n_det();
    let width = (scratch.len() / rdm3_adjoint_scratch_len(n, 1, false))
        .min(n_det)
        .min(i32::MAX as usize / nn);
    let (mut r, mut rest) = split_at_mut(scratch, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut r_bar, mut l2_bar) = split_at_mut(&mut rest, nn * width);
    let stream = gpu.stream();
    stream.zero(bra_bar)?;
    stream.zero(ket_bar)?;
    let (bra_y, ket_y) = (
        write_address(bra_bar, stream),
        write_address(ket_bar, stream),
    );
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        gather(
            card,
            (begin, count),
            (bra.as_ptr().on(stream), ket.as_ptr().on(stream)),
            write_address(&mut rt, stream),
            write_address(&mut l2t, stream),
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
            (begin, count),
            (r_bar_t.as_ptr().on(stream), l2_bar_t.as_ptr().on(stream)),
            (ket_y, bra_y),
        )?;
        tiles += 1;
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

/// The link words a transposed gather reads in one call at `tiles` tiles:
/// today's, every determinant's lists every tile, its L2 part a list a
/// first link (`passes` launches: one, or the transition's two); and this
/// one's, the tile's own first links and each one's second lists, once.
fn visits(card: &Card<'_>, tiles: usize, passes: usize) -> (f64, f64) {
    let links = 2.0 * f64::from(per(card.strings));
    let n_det = card.n_det() as f64;
    let today = tiles as f64 * n_det * (passes as f64 * links + links * links);
    (today, n_det * (links + links * links))
}

/// Which adjoints a run makes.
#[derive(Clone, Copy, PartialEq)]
enum Build {
    Both,
    Adjoint,
    Trans,
}

/// One case: `vector`'s adjoint and the `(bra, ket)` transition's, against
/// the reference unless profiling; false when a compare failed.
fn run(
    card: &Card<'_>,
    what: &str,
    vector: &[f64],
    (bra, ket): (&[f64], &[f64]),
    inputs: &Inputs,
    build: Build,
    profile: bool,
) -> Result<bool> {
    let n = card.set.n_orbitals();
    let n_det = card.n_det();
    println!("== {what}, CAS({n},{n}), {n_det} determinants");
    let calls = if profile { 1 } else { 2 };
    let host_bars = [&inputs.dm3_bar, &inputs.f3ca_bar, &inputs.f3ac_bar];
    let mut ok = true;
    if build != Build::Trans {
        let want = if profile {
            None
        } else {
            let run = reference::rdm3_adjoint(
                card,
                vector,
                &inputs.eri,
                (host_bars[0], host_bars[1], host_bars[2]),
            )?;
            println!(
                "reference rdm3_adjoint ({} tiles): {:.1} ms",
                run.tiles,
                run.seconds * 1e3
            );
            Some(run)
        };
        let len = tiled(n_det, ADJOINT_TILE_BYTES, |w| {
            rdm3_adjoint_scratch_len(n, w, true)
        });
        let (c, e) = (card.upload(vector), card.upload(&inputs.eri));
        let bars = host_bars.map(|b| card.upload(b));
        let (mut c_bar, mut e_bar) = (card.zeros(n_det), card.zeros(n.pow(4)));
        let mut scratch = card.zeros(len);
        for call in 0..calls {
            let (tiles, seconds) = card.timed(|| {
                rdm3_adjoint(card, &c, &e, &bars, &mut c_bar, &mut e_bar, &mut scratch)
            })?;
            let (today, here) = visits(card, tiles, 1);
            println!(
                "adjoint_gather rdm3_adjoint call {}: {:.1} ms, {tiles} tiles; link words read \
                 {here:.3e} (today's {today:.3e})",
                call + 1,
                seconds * 1e3
            );
        }
        if let Some(want) = want {
            for (got, (name, w)) in [&c_bar, &e_bar].into_iter().zip(&want.outputs) {
                let tag = format!("{what} rdm3_adjoint {name}");
                ok &= compare(&tag, &card.download(got), w, BAR);
            }
        }
    }
    if build != Build::Adjoint {
        let want = if profile {
            None
        } else {
            let run = reference::trans_rdm3_adjoint(card, bra, ket, &inputs.dm3_bar)?;
            println!(
                "reference trans_rdm3_adjoint ({} tiles): {:.1} ms",
                run.tiles,
                run.seconds * 1e3
            );
            Some(run)
        };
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
        for call in 0..calls {
            let (tiles, seconds) = card.timed(|| {
                trans_rdm3_adjoint(card, (&b, &k), &bar, (&mut b_bar, &mut k_bar), &mut scratch)
            })?;
            let (today, here) = visits(card, tiles, 2);
            println!(
                "adjoint_gather trans_rdm3_adjoint call {}: {:.1} ms, {tiles} tiles; link words \
                 read {here:.3e} (today's {today:.3e})",
                call + 1,
                seconds * 1e3
            );
        }
        if let Some(want) = want {
            for (got, (name, w)) in [&b_bar, &k_bar].into_iter().zip(&want.outputs) {
                let tag = format!("{what} trans_rdm3_adjoint {name}");
                ok &= compare(&tag, &card.download(got), w, BAR);
            }
        }
    }
    Ok(ok)
}

fn main() {
    let (mut sizes, mut reals) = (Vec::new(), Vec::new());
    let (mut build, mut profile) = (Build::Both, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            "--build" => {
                build = match args.next().as_deref() {
                    Some("adjoint") => Build::Adjoint,
                    Some("trans") => Build::Trans,
                    other => panic!("--build adjoint|trans, not {other:?}"),
                }
            }
            "--profile" => profile = true,
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    let mut ok = true;
    for n in sizes {
        let inputs = random_inputs(n);
        let pair = (inputs.even.as_slice(), inputs.ket.as_slice());
        ok &= with_card(n, |card| {
            run(
                card,
                "random even",
                &inputs.even,
                pair,
                &inputs,
                build,
                profile,
            )
        })
        .unwrap_or_else(|e| panic!("CAS({n},{n}): {e}"));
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
        ok &= with_card(n, |card| -> Result<bool> {
            let ket = roots.get(1).unwrap_or(&inputs.ket);
            let mut ok = true;
            for (r, c) in roots.iter().enumerate() {
                let what = format!("{} root {r}", path.display());
                // The transition once a file, at its first root.
                let b = if r == 0 { build } else { Build::Adjoint };
                if b == Build::Adjoint && build == Build::Trans {
                    continue;
                }
                ok &= run(card, &what, c, (&roots[0], ket), &inputs, b, profile)?;
            }
            Ok(ok)
        })
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    println!(
        "adjoint_gather: {}",
        if ok { "all compares ok" } else { "FAIL" }
    );
    std::process::exit(i32::from(!ok));
}

/// The doubles of scratch this file's replica of `fb_ci::rdm`'s adjoint
/// lays out at a tile of `width`, `fb_ci`'s `rdm3_adjoint_scratch_len` as
/// it stood when the replica was written (before #4667): with the f3 bars
/// the consume, its bar and the two fdm2 bars, the two raw f3 bars, dm3's
/// whole bar and the resum, and a column's R, L2, their bars and the
/// consumes'; without them a column's R, L2 and their bars.
fn rdm3_adjoint_scratch_len(n: usize, width: usize, f3: bool) -> usize {
    let (nn, n4) = (n * n, n.pow(4));
    if f3 {
        4 * n4 + 4 * n4 * nn + width * (4 * nn + 2 * n4)
    } else {
        width * (2 * nn + 2 * n4)
    }
}
