//! `rdm3` through Φ̃ (#4207, levers 3 and 4): once a vector, Φ[J, pq] =
//! ⟨c|E_pq|J⟩ (`fb_ci_rdm_gather_d`, transposed to rows), Φ⁺ its
//! pair-symmetric half and Φ̃ = Φ⁺ (wu|xy) over w ≥ u and x ≥ y in one gemm;
//! per tile `B = [R | W_ca | W_ac]` by a one-hop gather from c and Φ̃, L2
//! by one-hop reads of Φ's rows, and one gemm `Out += B L2ᵀ` into a
//! `3 n² × n⁴` accumulator; after the last tile one scatter into dm3, f3ca
//! and f3ac, then `fb-ci`'s fdm2 and wedge. `kernels/fused.cu` has the
//! algebra; `fused.md` the results.
//!
//! ```text
//! fused [--size 10|12]... [--real PATH]... [--tile MIB]... [--profile]
//! ```
//!
//! Each vector (the harness's even random one at each `--size`, each root
//! of each `--real` file, with the size's random `(tu|vw)`) is built by
//! `fb_ci::rdm::rdm3` at the steps' 64 MiB tile as the reference, then
//! here at each `--tile` (64, 256 and 1024 MiB by default), each output
//! compared at 1e-10 relative to its max norm. `--profile` makes one call
//! a tile width and no reference, for `nsys`. The exit status is 1 when a
//! compare fails.

use fb_ci::strings::DeviceStringSet;
use fb_ci::{fb_ci_rdm_gather_d, fb_ci_rdm3_fdm2, fb_ci_rdm3_wedge, fb_launch_status, wwr_stream};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, launch_status, part, part_mut, write_address, wwr_blas_operation,
};
use fb_rdm3_digests::{
    Card, RDM3_TILE_BYTES, compare, random_inputs, read_roots, reference, tiled, with_card,
};
use std::path::PathBuf;

unsafe extern "C" {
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
    fn fb_fused_gather_l2(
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
        width: i32,
        phi: *const f64,
        l2: *mut f64,
    ) -> fb_launch_status;
    fn fb_fused_scatter(
        stream: wwr_stream,
        n: i32,
        out: *const f64,
        dm3: *mut f64,
        f3ca: *mut f64,
        f3ac: *mut f64,
    ) -> fb_launch_status;
}

/// The milestone's bar: a reordered fp64 sum, relative to the max norm.
const BAR: f64 = 1e-10;

/// The pairs w ≥ u of `n` orbitals.
fn pairs(n: usize) -> usize {
    n * (n + 1) / 2
}

/// A tile's doubles a determinant: B's `3 n²` and L2's `n⁴`.
fn per_det(n: usize) -> usize {
    3 * n * n + n.pow(4)
}

/// The links a string's list holds.
fn per(set: &DeviceStringSet) -> i32 {
    (set.replacements().len() / set.strings().len().max(1)) as i32
}

/// Everything one call writes but its outputs, allocated before the clock
/// starts: the per-vector Φ family and the integrals' pairs, the sets' pair
/// indices, the accumulator and one tile's B and L2.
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
    l2: DeviceBuf<f64>,
    fdm2: DeviceBuf<f64>,
}

impl Scratch {
    /// The scratch at the widest tile under `tile_bytes`.
    fn new(card: &Card<'_>, tile_bytes: usize) -> Scratch {
        let n = card.set.n_orbitals();
        let (nn, n4, t, n_det) = (n * n, n.pow(4), pairs(n), card.n_det());
        let width = tiled(n_det, tile_bytes, |w| w * per_det(n)) / per_det(n);
        let dev = |len: usize| card.budget.device::<f64>(0, len);
        Scratch {
            width,
            d: dev(n_det * nn),
            phi: dev(n_det * nn),
            phi_plus: dev(n_det * t),
            phi_tilde: dev(n_det * t),
            eri_pairs: dev(t * t),
            index: card.budget.device::<i32>(0, card.set.count() * nn),
            acc: dev(3 * nn * n4),
            b: dev(width * 3 * nn),
            l2: dev(width * n4),
            fdm2: dev(n4),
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
            + 4 * self.index.len();
        (fixed, 8 * (self.b.len() + self.l2.len()))
    }
}

/// `launch_status` of one of this crate's or fb-ci's wrappers.
fn launched(what: &str, launch: impl FnOnce() -> fb_launch_status) -> Result<()> {
    launch_status(what, launch)
}

/// dm3, f3ca and f3ac of `c` with `eri` into `out`, on the card's stream,
/// in `s`; the tiles. It does not synchronize.
fn build(
    card: &Card<'_>,
    s: &mut Scratch,
    c: &DeviceBuf<f64>,
    eri: &DeviceBuf<f64>,
    out: &mut [DeviceBuf<f64>; 3],
) -> Result<usize> {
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

    // Once a vector: D, then Φ and Φ⁺, the integrals' pairs, Φ̃.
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
    // Φ̃ (row-major n_det × T, column-major T × n_det) = pairs · Φ⁺ᵀ.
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
    let mut tiles = 0;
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
        let mut lt = part_mut(&mut s.l2, 0, width * n4);
        let l2 = write_address(&mut lt, stream);
        // SAFETY: L2 holds width n⁴, Φ n_det n², the index count n².
        launched("fb_fused_gather_l2", || unsafe {
            fb_fused_gather_l2(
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
                w32,
                s.phi.as_ptr().on(stream),
                l2,
            )
        })?;
        // Out (3 n² × n⁴) += B (3 n² × width, column-major) · L2ᵀ, L2
        // column-major n⁴ × width; Out's column rs n² + pq.
        let (bt, lt) = (part(&s.b, 0, width * 3 * nn), part(&s.l2, 0, width * n4));
        gpu.gemm(
            OP_N, OP_T, nn3, n4_32, w32, 1.0, &bt, nn3, &lt, n4_32, 1.0, &mut s.acc, nn3,
        )?;
        tiles += 1;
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
    // fb-ci's fdm2 and wedge, per order, as rdm3 runs them.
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
    Ok(tiles)
}

/// What one call does, from its shape: launches, the tile's bytes written
/// and read back, flops; and its memory.
fn counts(n: usize, n_det: usize, s: &Scratch) -> String {
    let (nn, n4, t) = (n * n, n.pow(4), pairs(n));
    let tiles = n_det.div_ceil(s.width);
    // Once: D's zero and gather, Φ, the pairs, the index, Φ̃'s gemm, the
    // accumulator's zero; per tile two gathers and a gemm; after, the
    // scatter and two fdm2s and wedges.
    let launches = 7 + 3 * tiles + 5;
    let gb = |doubles: usize| (doubles * 8) as f64 / 1e9;
    let tile_written = gb(n_det * per_det(n));
    let flops = 2.0 * (3 * nn) as f64 * n4 as f64 * n_det as f64;
    let phi_flops = 2.0 * (t * t) as f64 * n_det as f64;
    let (fixed, tile) = s.bytes();
    format!(
        "width {}, {tiles} tiles, {launches} launches; tile written {tile_written:.1} GB, read \
         back {tile_written:.1} GB; gemm {:.2} TFLOP, Φ̃ {:.1} GFLOP; memory fixed {:.0} MiB + tile \
         {:.0} MiB",
        s.width,
        flops / 1e12,
        phi_flops / 1e9,
        fixed as f64 / (1 << 20) as f64,
        tile as f64 / (1 << 20) as f64,
    )
}

/// One vector at each tile: the reference first unless profiling; false
/// when a compare failed.
fn run(
    card: &Card<'_>,
    what: &str,
    vector: &[f64],
    eri: &[f64],
    tiles_mib: &[usize],
    profile: bool,
) -> Result<bool> {
    let n = card.set.n_orbitals();
    let n6 = n.pow(6);
    println!("== {what}, CAS({n},{n}), {} determinants", card.n_det());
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
    let (c, e) = (card.upload(vector), card.upload(eri));
    let mut ok = true;
    for &mib in tiles_mib {
        let mut s = Scratch::new(card, mib << 20);
        println!("fused {mib} MiB: {}", counts(n, card.n_det(), &s));
        let mut out = [0; 3].map(|_| card.zeros(n6));
        let calls = if profile { 1 } else { 2 };
        for call in 0..calls {
            let (tiles, seconds) = card.timed(|| build(card, &mut s, &c, &e, &mut out))?;
            println!(
                "fused {mib} MiB call {}: {:.1} ms, {tiles} tiles",
                call + 1,
                seconds * 1e3
            );
        }
        if let Some(want) = &want {
            for (o, (name, w)) in out.iter().zip(&want.outputs) {
                ok &= compare(
                    &format!("{what} {mib} MiB {name}"),
                    &card.download(o),
                    w,
                    BAR,
                );
            }
        }
    }
    Ok(ok)
}

fn main() {
    let (mut sizes, mut reals, mut tiles) = (Vec::new(), Vec::new(), Vec::new());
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
            "--profile" => profile = true,
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    if tiles.is_empty() {
        tiles = vec![64, 256, 1024];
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
                ok &= run(card, &what, c, &eri, &tiles, profile)?;
            }
            Ok(ok)
        })
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    println!("fused: {}", if ok { "all compares ok" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
