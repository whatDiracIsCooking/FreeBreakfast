//! `rdm3` through Φ̃ with column compaction (#4209, lever 5): `fused.rs`'s
//! build, and per tile, between its two gathers, the determinants K whose
//! row of `B = [R | W_ca | W_ac]` has `max |B[K, :]| < tol` dropped
//! (`fb_compact_columns`), L2 gathered for the kept ones alone
//! (`fb_compact_gather_l2`) and the one gemm run over the kept width.
//! `kernels/compact.cu` has the kernels; `compact.md` the results.
//!
//! ```text
//! compact [--size 10|12]... [--real PATH]... [--tile MIB]... [--tol T]... [--profile]
//! ```
//!
//! Each vector (as `fused`'s) is built by `fb_ci::rdm::rdm3` at the steps'
//! 64 MiB tile as the reference, then here at each `--tile` (1024 MiB, the
//! widest `fused.md` found best, by default) and each `--tol` (0, which
//! keeps every determinant and is `fused`'s build, then 1e-13), two calls
//! each. Every output is compared with the reference at 1e-10 relative to
//! its max norm, and each nonzero tolerance's with the tolerance 0 one
//! against the threshold's bound: a dropped K changes an element of Out by
//! at most `tol · max |L2|`, and `|L2| ≤ 2 max |Φ|` (two links a pair), so
//! dm3 moves by at most `dropped · tol · 2 max |Φ|`; fdm2 sums `n³` of dm3
//! against `(lc|ba)`, and the wedge adds at most two fdm2s to a copied f3,
//! so f3ca and f3ac move by at most `(1 + 2 S)` times that, S the largest
//! `Σ_{cba} |(lc|ba)|`. The bound is checked with the path's own rounding,
//! 1e-13 relative, beside it. `--profile` makes one call a tile and
//! tolerance and no reference, for `nsys`. The exit status is 1 when a
//! check fails.

use fb_ci::strings::DeviceStringSet;
use fb_ci::{fb_ci_rdm_gather_d, fb_ci_rdm3_fdm2, fb_ci_rdm3_wedge, fb_launch_status, wwr_stream};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, launch_status, part, part_mut, write_address, wwr_blas_operation,
};
use fb_rdm3_digests::{
    Card, RDM3_TILE_BYTES, compare, random_inputs, read_roots, reference, tiled, with_card,
};
use std::path::PathBuf;

unsafe extern "C" {
    // fused.cu's, by their own names.
    fn fb_fused_phi(
        stream: wwr_stream,
        n: i32,
        n_det: i32,
        d: *const f64,
        phi: *mut f64,
        phi_plus: *mut f64,
    ) -> fb_launch_status;
    fn fb_fused_eri_pairs(
        stream: wwr_stream,
        n: i32,
        eri: *const f64,
        pairs: *mut f64,
    ) -> fb_launch_status;
    fn fb_fused_pair_index(
        stream: wwr_stream,
        n: i32,
        count: i32,
        links: *const u64,
        per: i32,
        index: *mut i32,
    ) -> fb_launch_status;
    fn fb_fused_gather_b(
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
        c: *const f64,
        phi_tilde: *const f64,
        b: *mut f64,
    ) -> fb_launch_status;
    fn fb_fused_scatter(
        stream: wwr_stream,
        n: i32,
        out: *const f64,
        dm3: *mut f64,
        f3ca: *mut f64,
        f3ac: *mut f64,
    ) -> fb_launch_status;
    // compact.cu's.
    fn fb_compact_columns(
        stream: wwr_stream,
        n: i32,
        width: i32,
        tol: f64,
        b: *const f64,
        keep: *mut i32,
        index: *mut i32,
        kept: *mut i32,
        packed: *mut f64,
    ) -> fb_launch_status;
    fn fb_compact_gather_l2(
        stream: wwr_stream,
        n: i32,
        n_alpha: i32,
        n_beta: i32,
        alpha_links: *const u64,
        alpha_per: i32,
        alpha_index: *const i32,
        beta_links: *const u64,
        beta_per: i32,
        beta_index: *const i32,
        begin: i32,
        kept: i32,
        index: *const i32,
        phi: *const f64,
        l2: *mut f64,
    ) -> fb_launch_status;
    fn fb_compact_max_abs(
        stream: wwr_stream,
        len: i64,
        x: *const f64,
        blocks: i32,
        partial: *mut f64,
    ) -> fb_launch_status;
}

/// The milestone's bar: a reordered fp64 sum, relative to the max norm.
const BAR: f64 = 1e-10;

/// The path's rounding, relative, allowed beside the threshold's bound.
const ROUNDING: f64 = 1e-13;

/// The per-block partials of Φ's max norm.
const MAX_BLOCKS: usize = 1024;

/// The pairs w ≥ u of `n` orbitals.
fn pairs(n: usize) -> usize {
    n * (n + 1) / 2
}

/// A tile's doubles a determinant, `fused`'s: B's `3 n²` and L2's `n⁴`,
/// so the width is `fused`'s; the packed B's `3 n²` is on top.
fn per_det(n: usize) -> usize {
    3 * n * n + n.pow(4)
}

/// The links a string's list holds.
fn per(set: &DeviceStringSet) -> i32 {
    (set.replacements().len() / set.strings().len().max(1)) as i32
}

/// Everything one call writes but its outputs, allocated before the clock
/// starts: `fused`'s, the packed B, and the kept list with its host copy.
struct Scratch {
    width: usize,
    d: DeviceBuf<f64>,
    phi: DeviceBuf<f64>,
    phi_plus: DeviceBuf<f64>,
    phi_tilde: DeviceBuf<f64>,
    eri_pairs: DeviceBuf<f64>,
    index: DeviceBuf<i32>,
    acc: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    packed: DeviceBuf<f64>,
    l2: DeviceBuf<f64>,
    fdm2: DeviceBuf<f64>,
    keep: DeviceBuf<i32>,
    kept_index: DeviceBuf<i32>,
    kept: DeviceBuf<i32>,
    kept_host: Option<PinnedBuf<i32>>,
}

impl Scratch {
    /// The scratch at the widest tile under `tile_bytes`.
    fn new(card: &Card<'_>, tile_bytes: usize) -> Scratch {
        let n = card.set.n_orbitals();
        let (nn, n4, t, n_det) = (n * n, n.pow(4), pairs(n), card.n_det());
        let width = tiled(n_det, tile_bytes, |w| w * per_det(n)) / per_det(n);
        let dev = |len: usize| card.budget.device::<f64>(0, len);
        let int = |len: usize| card.budget.device::<i32>(0, len);
        Scratch {
            width,
            d: dev(n_det * nn),
            phi: dev(n_det * nn),
            phi_plus: dev(n_det * t),
            phi_tilde: dev(n_det * t),
            eri_pairs: dev(t * t),
            index: int(card.set.count() * nn),
            acc: dev(3 * nn * n4),
            b: dev(width * 3 * nn),
            packed: dev(width * 3 * nn),
            l2: dev(width * n4),
            fdm2: dev(n4),
            keep: int(width),
            kept_index: int(width),
            kept: int(1),
            kept_host: Some(card.budget.pinned::<i32>(0, 1)),
        }
    }

    /// The bytes it holds: the fixed part and the tile's.
    fn bytes(&self) -> (usize, usize) {
        let fixed = 8
            * (self.d.len()
                + self.phi.len()
                + self.phi_plus.len()
                + self.phi_tilde.len()
                + self.eri_pairs.len()
                + self.acc.len()
                + self.fdm2.len())
            + 4 * (self.index.len() + self.keep.len() + self.kept_index.len() + 1);
        (
            fixed,
            8 * (self.b.len() + self.packed.len() + self.l2.len()),
        )
    }

    /// The count `fb_compact_columns` left on the device, after the stream
    /// drains to it.
    fn kept(&mut self, card: &Card<'_>) -> Result<usize> {
        let host = self.kept_host.take().expect("the kept count's host copy");
        let host = card.gpu.stream().download(host, &self.kept)?.sync()?;
        let kept = host[0] as usize;
        self.kept_host = Some(host);
        Ok(kept)
    }
}

/// `launch_status` of one of this crate's or fb-ci's wrappers.
fn launched(what: &str, launch: impl FnOnce() -> fb_launch_status) -> Result<()> {
    launch_status(what, launch)
}

/// dm3, f3ca and f3ac of `c` with `eri` into `out`, on the card's stream,
/// in `s`, dropping each tile's determinants under `tol`; each tile's kept
/// count. Each tile syncs once, on its kept count.
fn build(
    card: &Card<'_>,
    s: &mut Scratch,
    tol: f64,
    c: &DeviceBuf<f64>,
    eri: &DeviceBuf<f64>,
    out: &mut [DeviceBuf<f64>; 3],
) -> Result<Vec<usize>> {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let gpu: &GpuResources = card.gpu;
    let stream = gpu.stream();
    let raw = stream.raw();
    let set = card.strings;
    let n = set.n_orbitals();
    let (nn, n4, t) = (n * n, n.pow(4), pairs(n));
    let count = set.strings().len();
    let n_det = count * count;
    let links = set.replacements();
    let (links, per) = (links.as_ptr().on(stream), per(set));
    let (n32, n_det32, count32) = (n as i32, n_det as i32, count as i32);

    // Once a vector, as fused.rs: D, then Φ and Φ⁺, the integrals' pairs, Φ̃.
    stream.zero(&mut s.d)?;
    let d = write_address(&mut s.d, stream);
    // SAFETY: d holds n_det n² doubles, c the vector over the one set
    // (α = β); the kernel skips a link outside its set.
    launched("fb_ci_rdm_gather_d", || unsafe {
        fb_ci_rdm_gather_d(
            raw,
            false,
            n32,
            count32,
            count32,
            links,
            per,
            links,
            per,
            std::ptr::null(),
            0,
            n_det32,
            c.as_ptr().on(stream),
            d,
        )
    })?;
    let (phi, phi_plus) = (
        write_address(&mut s.phi, stream),
        write_address(&mut s.phi_plus, stream),
    );
    // SAFETY: D is n_det n², Φ n_det n² and Φ⁺ n_det T, all apart.
    launched("fb_fused_phi", || unsafe {
        fb_fused_phi(raw, n32, n_det32, s.d.as_ptr().on(stream), phi, phi_plus)
    })?;
    let pairs_ptr = write_address(&mut s.eri_pairs, stream);
    // SAFETY: eri is n⁴, the pairs T².
    launched("fb_fused_eri_pairs", || unsafe {
        fb_fused_eri_pairs(raw, n32, eri.as_ptr().on(stream), pairs_ptr)
    })?;
    let index = write_address(&mut s.index, stream);
    // SAFETY: the index is count n² int32, the links count per words.
    launched("fb_fused_pair_index", || unsafe {
        fb_fused_pair_index(raw, n32, count32, links, per, index)
    })?;
    let (t32, n4_32, nn3) = (t as i32, n4 as i32, 3 * nn as i32);
    gpu.gemm(
        OP_N,
        OP_T,
        t32,
        n_det32,
        t32,
        1.0,
        &s.eri_pairs,
        t32,
        &s.phi_plus,
        n_det32,
        0.0,
        &mut s.phi_tilde,
        t32,
    )?;

    stream.zero(&mut s.acc)?;
    let mut kept_per_tile = Vec::new();
    for begin in (0..n_det).step_by(s.width) {
        let width = s.width.min(n_det - begin);
        let (begin32, w32) = (begin as i32, width as i32);
        let mut bt = part_mut(&mut s.b, 0, width * 3 * nn);
        let b = write_address(&mut bt, stream);
        // SAFETY: B holds width 3 n², Φ̃ n_det T, c n_det; the tile ends
        // at or before n_det.
        launched("fb_fused_gather_b", || unsafe {
            fb_fused_gather_b(
                raw,
                n32,
                count32,
                count32,
                links,
                per,
                links,
                per,
                begin32,
                w32,
                c.as_ptr().on(stream),
                s.phi_tilde.as_ptr().on(stream),
                b,
            )
        })?;
        let (keep, kept_index) = (
            write_address(&mut s.keep, stream),
            write_address(&mut s.kept_index, stream),
        );
        let (kept_ptr, packed) = (
            write_address(&mut s.kept, stream),
            write_address(&mut s.packed, stream),
        );
        // SAFETY: B and the packed B hold width 3 n² doubles, keep and the
        // list width int32, kept one; all apart.
        launched("fb_compact_columns", || unsafe {
            fb_compact_columns(
                raw,
                n32,
                w32,
                tol,
                s.b.as_ptr().on(stream),
                keep,
                kept_index,
                kept_ptr,
                packed,
            )
        })?;
        let kept = s.kept(card)?;
        kept_per_tile.push(kept);
        if kept == 0 {
            continue;
        }
        let k32 = kept as i32;
        let mut lt = part_mut(&mut s.l2, 0, kept * n4);
        let l2 = write_address(&mut lt, stream);
        // SAFETY: L2 holds width ≥ kept n⁴, Φ n_det n², the index count
        // n², the list kept entries under width.
        launched("fb_compact_gather_l2", || unsafe {
            fb_compact_gather_l2(
                raw,
                n32,
                count32,
                count32,
                links,
                per,
                s.index.as_ptr().on(stream),
                links,
                per,
                s.index.as_ptr().on(stream),
                begin32,
                k32,
                s.kept_index.as_ptr().on(stream),
                s.phi.as_ptr().on(stream),
                l2,
            )
        })?;
        // Out (3 n² × n⁴) += packed B (3 n² × kept, column-major) · L2ᵀ.
        let (bt, lt) = (part(&s.packed, 0, kept * 3 * nn), part(&s.l2, 0, kept * n4));
        gpu.gemm(
            OP_N, OP_T, nn3, n4_32, k32, 1.0, &bt, nn3, &lt, n4_32, 1.0, &mut s.acc, nn3,
        )?;
    }

    let [dm3, f3ca, f3ac] = out;
    let (dm3_p, ca_p, ac_p) = (
        write_address(dm3, stream),
        write_address(f3ca, stream),
        write_address(f3ac, stream),
    );
    // SAFETY: Out is 3 n⁶, each output n⁶, all apart.
    launched("fb_fused_scatter", || unsafe {
        fb_fused_scatter(raw, n32, s.acc.as_ptr().on(stream), dm3_p, ca_p, ac_p)
    })?;
    let fdm2 = write_address(&mut s.fdm2, stream);
    for (ac, f3) in [(false, ca_p), (true, ac_p)] {
        // SAFETY: eri n⁴, dm3 n⁶, fdm2 n⁴, f3 n⁶, apart.
        launched("fb_ci_rdm3_fdm2", || unsafe {
            fb_ci_rdm3_fdm2(raw, ac, false, n32, eri.as_ptr().on(stream), dm3_p, fdm2)
        })?;
        // SAFETY: fdm2 n⁴, f3 n⁶, apart.
        launched("fb_ci_rdm3_wedge", || unsafe {
            fb_ci_rdm3_wedge(raw, n32, fdm2, f3)
        })?;
    }
    Ok(kept_per_tile)
}

/// max |Φ| of the last build, by per-block partials maxed on the host.
fn max_phi(card: &Card<'_>, s: &Scratch) -> Result<f64> {
    let mut partial = card.zeros(MAX_BLOCKS);
    let p = write_address(&mut partial, card.gpu.stream());
    let raw = card.gpu.stream().raw();
    // SAFETY: Φ holds its len doubles, the partials MAX_BLOCKS.
    launched("fb_compact_max_abs", || unsafe {
        fb_compact_max_abs(
            raw,
            s.phi.len() as i64,
            s.phi.as_ptr().on(card.gpu.stream()),
            MAX_BLOCKS as i32,
            p,
        )
    })?;
    Ok(card.download(&partial).into_iter().fold(0.0, f64::max))
}

/// S, the largest `Σ_{cba} |(lc|ba)|` over l.
fn eri_row_sum(n: usize, eri: &[f64]) -> f64 {
    eri.chunks(n.pow(3))
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// What one call does, from its shape; and its memory.
fn counts(n_det: usize, s: &Scratch) -> String {
    let tiles = n_det.div_ceil(s.width);
    // Once: 7 as fused's; per tile the B gather, the three compaction
    // kernels, the L2 gather and the gemm, and one sync; after, 5.
    let launches = 7 + 6 * tiles + 5;
    let (fixed, tile) = s.bytes();
    format!(
        "width {}, {tiles} tiles, {launches} launches at most, {tiles} syncs; memory fixed {:.0} \
         MiB + tile {:.0} MiB",
        s.width,
        fixed as f64 / (1 << 20) as f64,
        tile as f64 / (1 << 20) as f64,
    )
}

/// The kept fraction overall and its range over the tiles.
fn kept_line(kept: &[usize], width: usize, n_det: usize) -> String {
    let fraction = |k: usize, w: usize| k as f64 / w as f64;
    let widths = (0..kept.len()).map(|i| width.min(n_det - i * width));
    let per_tile: Vec<f64> = kept
        .iter()
        .zip(widths)
        .map(|(&k, w)| fraction(k, w))
        .collect();
    let total: usize = kept.iter().sum();
    let lo = per_tile.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = per_tile.iter().copied().fold(0.0, f64::max);
    let full = per_tile.iter().filter(|&&f| f == 1.0).count();
    format!(
        "kept {total} of {n_det} ({:.4} %), per tile {:.4}–{:.4} %, {full} of {} tiles whole",
        100.0 * fraction(total, n_det),
        100.0 * lo,
        100.0 * hi,
        kept.len(),
    )
}

/// `max |a − b| / max |want|`.
fn relative(a: &[f64], b: &[f64], want: &[f64]) -> f64 {
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    diff / want.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

/// One vector at each tile and tolerance: the reference first unless
/// profiling; false when a check failed.
fn run(
    card: &Card<'_>,
    what: &str,
    vector: &[f64],
    eri: &[f64],
    tiles_mib: &[usize],
    tols: &[f64],
    profile: bool,
) -> Result<bool> {
    let n = card.set.n_orbitals();
    let (n6, n_det) = (n.pow(6), card.n_det());
    println!("== {what}, CAS({n},{n}), {n_det} determinants");
    let want = if profile {
        None
    } else {
        let run = reference::rdm3(card, vector, eri, RDM3_TILE_BYTES)?;
        println!(
            "reference rdm3 (64 MiB, {} tiles): {:.1} ms",
            run.tiles,
            run.seconds * 1e3
        );
        Some(run)
    };
    let s_eri = eri_row_sum(n, eri);
    let (c, e) = (card.upload(vector), card.upload(eri));
    let mut ok = true;
    for &mib in tiles_mib {
        let mut s = Scratch::new(card, mib << 20);
        println!("compact {mib} MiB: {}", counts(n_det, &s));
        // The tolerance 0 build's outputs, the bound's control.
        let mut control: Option<Vec<Vec<f64>>> = None;
        for &tol in tols {
            let mut out = [0; 3].map(|_| card.zeros(n6));
            let calls = if profile { 1 } else { 2 };
            let mut kept = Vec::new();
            for call in 0..calls {
                let seconds;
                (kept, seconds) = card.timed(|| build(card, &mut s, tol, &c, &e, &mut out))?;
                println!(
                    "compact {mib} MiB tol {tol:e} call {}: {:.1} ms, {} tiles",
                    call + 1,
                    seconds * 1e3,
                    kept.len()
                );
            }
            println!(
                "compact {mib} MiB tol {tol:e}: {}",
                kept_line(&kept, s.width, n_det)
            );
            let Some(want) = &want else { continue };
            let got: Vec<Vec<f64>> = out.iter().map(|o| card.download(o)).collect();
            for (g, (name, w)) in got.iter().zip(&want.outputs) {
                ok &= compare(&format!("{what} {mib} MiB tol {tol:e} {name}"), g, w, BAR);
            }
            if tol == 0.0 {
                control = Some(got);
                continue;
            }
            let Some(control) = &control else { continue };
            let dropped = n_det - kept.iter().sum::<usize>();
            let phi = max_phi(card, &s)?;
            let dm3_bound = dropped as f64 * tol * 2.0 * phi;
            println!(
                "bound tol {tol:e}: {dropped} dropped, max |Φ| {phi:.3e}, S {s_eri:.3e}; dm3 \
                 {dm3_bound:.3e}, f3 {:.3e} absolute",
                dm3_bound * (1.0 + 2.0 * s_eri)
            );
            for (i, (name, w)) in want.outputs.iter().enumerate() {
                let scale = w.iter().map(|v| v.abs()).fold(0.0, f64::max);
                let bound = if i == 0 { 1.0 } else { 1.0 + 2.0 * s_eri } * dm3_bound / scale;
                let moved = relative(&got[i], &control[i], w);
                let within = moved <= bound + ROUNDING;
                println!(
                    "{what} {mib} MiB tol {tol:e} {name} against tol 0: {moved:.3e} relative, \
                     bound {bound:.3e} + rounding {ROUNDING:e}: {}",
                    if within { "ok" } else { "FAIL" }
                );
                ok &= within;
            }
        }
    }
    Ok(ok)
}

fn main() {
    let (mut sizes, mut reals, mut tiles, mut tols) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut profile = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            "--tile" => tiles.push(
                args.next()
                    .and_then(|s| s.parse().ok())
                    .expect("--tile MIB"),
            ),
            "--tol" => tols.push(args.next().and_then(|s| s.parse().ok()).expect("--tol T")),
            "--profile" => profile = true,
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    if tiles.is_empty() {
        tiles = vec![1024];
    }
    if tols.is_empty() {
        tols = vec![0.0, 1e-13];
    }
    let mut ok = true;
    for n in sizes {
        let inputs = random_inputs(n);
        ok &= with_card(n, |card| {
            run(
                card,
                "random even",
                &inputs.even,
                &inputs.eri,
                &tiles,
                &tols,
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
        let eri = random_inputs(n).eri;
        ok &= with_card(n, |card| -> Result<bool> {
            let mut ok = true;
            for (r, c) in roots.iter().enumerate() {
                let what = format!("{} root {r}", path.display());
                ok &= run(card, &what, c, &eri, &tiles, &tols, profile)?;
            }
            Ok(ok)
        })
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    println!("compact: {}", if ok { "all checks ok" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
