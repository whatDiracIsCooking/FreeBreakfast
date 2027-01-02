//! The combined forward pipeline (#4210): levers 1 to 5 of the acceleration
//! page in one `rdm3` and one `trans_rdm3`, each lever a switch.
//!
//! Once a vector, D, Φ and Φ⁺ (`fb_ci_rdm_gather_d`, `fb_fused_phi`), and for
//! `rdm3` Φ̃ = Φ⁺ (wu|xy) in one gemm. Per tile of the spin-swap triangle
//! (lever 1, else of the determinants), at the 1 GiB tile (lever 4, else
//! 64 MiB): B = [R | W_ca | W_ac] by a one-hop gather (lever 3; R alone for
//! `trans_rdm3`, from the ket), its columns under 1e-13 dropped (lever 5),
//! L2 by one-hop reads of Φ's rows, only its rows (pq) ≥ (rs) (lever 2), and
//! one gemm `Out += B L2ᵀ`. After the last tile, one scatter and the
//! commutator's rebuild (`pair_wedge_dm2`, `fb_ci_rdm3_fdm2`,
//! `pair_wedge_rebuild`; `trans_rdm3`'s dm2 and dm1 traced, no gemv).
//! Lever 3 off is the two-hop build: `fb_rdm3_fold_gather`, `fb-ci`'s
//! consume, `pair_wedge_pack` and one digest per output. `kernels/combined.cu`
//! holds the glue; `combined.md` the results.
//!
//! ```text
//! combined [--size 10|12]... [--real PATH]... [--config KEY]... [--build rdm3|trans_rdm3]
//!          [--profile]
//! ```
//!
//! Each vector (the harness's even random one and its even ket at each
//! `--size`, each root of each `--real` file with the size's random
//! `(tu|vw)`) is built by `fb_ci::rdm::rdm3` and `trans_rdm3` at the steps'
//! 64 MiB tile as the reference, then here in each configuration (`all`,
//! `no-compact`, `no-fold`, `no-wedge`, `no-fused`, `narrow`; every one by
//! default), two calls each, every output compared at 1e-10 relative to its
//! max norm. `trans_rdm3` runs from root 0 to root 1, or to the random even
//! ket for a file of one root. `--profile` makes one call of each build and
//! configuration and no reference, for `nsys`; `--build` runs one of the two
//! builds alone. The exit status is 1 when a
//! compare fails.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a prototype allocates on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_ci::{
    fb_ci_rdm_gather_d, fb_ci_rdm3_consume_eri, fb_ci_rdm3_fdm2, fb_ci_rdm3_wedge,
    fb_launch_status, wwr_stream,
};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, launch_status, part, part_mut, write_address,
    wwr_blas_operation,
};
use fb_rdm3_digests::{Card, RDM3_TILE_BYTES, compare, random_inputs, read_roots, reference};
use fb_rdm3_digests::{reference::Run, with_card};
use std::path::PathBuf;

unsafe extern "C" {
    // combined.cu's.
    fn combined_gather_b(
        stream: wwr_stream,
        n: i32,
        m: i32,
        links: *const u64,
        per: i32,
        begin: i32,
        width: i32,
        fold: bool,
        with_w: bool,
        c: *const f64,
        phi_tilde: *const f64,
        b: *mut f64,
    ) -> fb_launch_status;
    fn combined_gather_l2(
        stream: wwr_stream,
        n: i32,
        m: i32,
        links: *const u64,
        per: i32,
        index: *const i32,
        begin: i32,
        count: i32,
        list: *const i32,
        fold: bool,
        wedge: bool,
        phi: *const f64,
        l2: *mut f64,
    ) -> fb_launch_status;
    fn combined_scatter(
        stream: wwr_stream,
        n: i32,
        blocks: i32,
        wedge: bool,
        out: *const f64,
        x0: *mut f64,
        x1: *mut f64,
        x2: *mut f64,
    ) -> fb_launch_status;
    fn combined_compact_columns(
        stream: wwr_stream,
        row: i64,
        width: i32,
        tol: f64,
        b: *const f64,
        keep: *mut i32,
        index: *mut i32,
        kept: *mut i32,
        packed: *mut f64,
    ) -> fb_launch_status;
    // fused.cu's (#4207).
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
    // compact.cu's (#4209).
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
    // spin_fold.cu's (#4205).
    fn fb_rdm3_fold_gather(
        stream: wwr_stream,
        n: i32,
        m: i32,
        links: *const u64,
        per: i32,
        begin: i32,
        width: i32,
        bra: *const f64,
        ket: *const f64,
        r: *mut f64,
        l2: *mut f64,
    ) -> fb_launch_status;
    // pair_wedge.cu's (#4206).
    fn pair_wedge_pack(
        stream: wwr_stream,
        n: i32,
        width: i32,
        rs_major: bool,
        l2: *const f64,
        packed: *mut f64,
    ) -> fb_launch_status;
    fn pair_wedge_dm2(
        stream: wwr_stream,
        n: i32,
        electrons: i32,
        dm3: *const f64,
        dm2: *mut f64,
    ) -> fb_launch_status;
    fn pair_wedge_dm1(
        stream: wwr_stream,
        n: i32,
        electrons: i32,
        dm2: *const f64,
        dm1: *mut f64,
    ) -> fb_launch_status;
    fn pair_wedge_rebuild(
        stream: wwr_stream,
        n: i32,
        packed: *const f64,
        y: *const f64,
        full: *mut f64,
    ) -> fb_launch_status;
}

/// `--build`'s one build, if given.
static ONLY: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The milestone's bar: a reordered fp64 sum, relative to the max norm.
const BAR: f64 = 1e-10;

/// How far a vector may sit from its swap parity for the fold,
/// `max |c − σ cᵀ| / max |c|`, as `spin_fold.rs` takes it.
const PARITY_BAR: f64 = 1e-12;

/// The compaction's threshold on `max |B[K, :]|`, the page's.
const TOL: f64 = 1e-13;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The five switches.
#[derive(Clone, Copy)]
struct Levers {
    /// 1: the spin-swap triangle.
    fold: bool,
    /// 2: L2's rows (pq) ≥ (rs) alone, the rest from the commutator.
    wedge: bool,
    /// 3: Φ̃, the one-hop gathers and one fused gemm; off, the two-hop
    /// gather, the consume and a digest per output.
    fused: bool,
    /// 5: columns under [`TOL`] dropped (needs lever 3's B).
    compact: bool,
    /// 4: the tile's MiB, 1024 on, 64 (the steps') off.
    tile_mib: usize,
}

/// The configurations: every lever on, then each switched off alone.
const CONFIGS: [(&str, Levers); 6] = {
    const ALL: Levers = Levers {
        fold: true,
        wedge: true,
        fused: true,
        compact: true,
        tile_mib: 1024,
    };
    [
        ("all", ALL),
        (
            "no-compact",
            Levers {
                compact: false,
                ..ALL
            },
        ),
        ("no-fold", Levers { fold: false, ..ALL }),
        (
            "no-wedge",
            Levers {
                wedge: false,
                ..ALL
            },
        ),
        (
            "no-fused",
            Levers {
                fused: false,
                compact: false,
                ..ALL
            },
        ),
        (
            "narrow",
            Levers {
                tile_mib: 64,
                ..ALL
            },
        ),
    ]
};

/// The pairs w ≥ u of `n` orbitals.
fn pairs(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The wedge's rows, `n² (n² + 1) / 2`.
fn wedge_rows(n: usize) -> usize {
    pairs(n * n)
}

/// Everything one call writes but its outputs, allocated before the clock
/// starts. A buffer a configuration does not use holds one double.
struct Scratch {
    lv: Levers,
    rdm3: bool,
    width: usize,
    columns: usize,
    // Once a vector.
    d: DeviceBuf<f64>,
    phi: DeviceBuf<f64>,
    phi_plus: DeviceBuf<f64>,
    phi_tilde: DeviceBuf<f64>,
    eri_pairs: DeviceBuf<f64>,
    index: DeviceBuf<i32>,
    consume: DeviceBuf<f64>,
    acc: DeviceBuf<f64>,
    // The tile.
    b: DeviceBuf<f64>,
    packed_b: DeviceBuf<f64>,
    l2: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    packed: DeviceBuf<f64>,
    keep: DeviceBuf<i32>,
    list: DeviceBuf<i32>,
    kept: DeviceBuf<i32>,
    kept_host: Option<PinnedBuf<i32>>,
    // After the tiles: the packed outputs, dm2 and fdm2.
    outs: [DeviceBuf<f64>; 3],
    dm2: DeviceBuf<f64>,
    fdm2: DeviceBuf<f64>,
}

impl Scratch {
    fn new(card: &Card<'_>, lv: Levers, rdm3: bool) -> Scratch {
        let n = card.set.n_orbitals();
        let (nn, n4, t, m, n_det, wr) = (
            n * n,
            n.pow(4),
            pairs(n),
            card.set.count(),
            card.n_det(),
            wedge_rows(n),
        );
        let columns = if lv.fold { pairs(m) } else { n_det };
        let nb = if rdm3 { 3 } else { 1 };
        let l2_rows = if lv.wedge { wr } else { n4 };
        let per_det = if lv.fused {
            nb * nn + l2_rows
        } else {
            nn * if rdm3 { 2 } else { 1 } + n4 + wr
        };
        let width = ((lv.tile_mib << 20) / 8 / per_det).clamp(1, columns);
        let dev = |on: bool, len: usize| card.budget.device::<f64>(0, if on { len } else { 1 });
        let int = |on: bool, len: usize| card.budget.device::<i32>(0, if on { len } else { 1 });
        let (fused, two_hop) = (lv.fused, !lv.fused);
        let compact = lv.fused && lv.compact;
        let packed_outs = lv.wedge || !rdm3;
        Scratch {
            lv,
            rdm3,
            width,
            columns,
            d: dev(fused, n_det * nn),
            phi: dev(fused, n_det * nn),
            phi_plus: dev(fused, n_det * t),
            phi_tilde: dev(fused && rdm3, n_det * t),
            eri_pairs: dev(fused && rdm3, t * t),
            index: int(fused, m * nn),
            consume: dev(two_hop && rdm3, n4),
            acc: dev(fused, nb * nn * l2_rows),
            b: dev(fused, width * nb * nn),
            packed_b: dev(compact, width * nb * nn),
            l2: dev(true, width * if fused { l2_rows } else { n4 }),
            r: dev(two_hop, width * nn),
            w: dev(two_hop && rdm3, width * nn),
            packed: dev(two_hop, width * wr),
            keep: int(compact, width),
            list: int(compact, width),
            kept: int(compact, 1),
            kept_host: compact.then(|| card.budget.pinned::<i32>(0, 1)),
            outs: [0, 1, 2].map(|i| dev(packed_outs && (i == 0 || rdm3), wr * nn)),
            dm2: dev(rdm3 && lv.wedge, n4),
            fdm2: dev(rdm3, n4),
        }
    }

    /// The bytes it holds outside the tile, and the tile's.
    fn bytes(&self) -> (usize, usize) {
        let tile = 8
            * (self.b.len()
                + self.packed_b.len()
                + self.l2.len()
                + self.r.len()
                + self.w.len()
                + self.packed.len());
        let fixed = 8
            * (self.d.len()
                + self.phi.len()
                + self.phi_plus.len()
                + self.phi_tilde.len()
                + self.eri_pairs.len()
                + self.consume.len()
                + self.acc.len()
                + self.outs.iter().map(DeviceBuf::len).sum::<usize>()
                + self.dm2.len()
                + self.fdm2.len())
            + 4 * (self.index.len() + self.keep.len() + self.list.len() + 1);
        (fixed, tile)
    }

    /// The count the compaction left on the device, after the stream drains.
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

/// `fb_ci::rdm`'s private `consume_w`, as `pair_wedge.rs` copies it: W of
/// one order over a tile of `count` columns of the whole L2.
fn consume_w(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    ca: bool,
    consume: &impl DeviceSlice<f64>,
    l2: &impl DeviceSlice<f64>,
    w: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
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

/// `pair_wedge.rs`'s digest: `out[w, tu] += Σ_K packed[w, K] x[tu, K]`, the
/// tile `n² × count` and `rows × count` row-major.
fn digest(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    x: &impl DeviceSlice<f64>,
    packed: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (nn32, p32, c32) = ((n * n) as i32, wedge_rows(n) as i32, count as i32);
    gpu.gemm(
        OP_T, OP_N, nn32, p32, c32, 1.0, x, c32, packed, c32, 1.0, out, nn32,
    )
}

/// One call: `rdm3` of `bra` = `ket` with `eri` into `[dm3, f3ca, f3ac]`,
/// or with no `eri` `trans_rdm3` into `[dm1, dm2, dm3]`, on the card's
/// stream, in `s`. Returns the tiles and the determinants (or triangle
/// elements) kept. It does not synchronize but on a compaction's count.
fn build(
    card: &Card<'_>,
    s: &mut Scratch,
    (bra, ket): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    eri: Option<&DeviceBuf<f64>>,
    outs: &mut [DeviceBuf<f64>; 3],
) -> Result<(usize, usize)> {
    let gpu: &GpuResources = card.gpu;
    let stream = gpu.stream();
    let raw = stream.raw();
    let set = card.strings;
    let n = set.n_orbitals();
    let (nn, n4, t, wr) = (n * n, n.pow(4), pairs(n), wedge_rows(n));
    let m = set.strings().len();
    let n_det = m * m;
    let links = set.replacements();
    let per = (links.len() / m.max(1)) as i32;
    let links = links.as_ptr().on(stream);
    let (n32, m32, n_det32) = (n as i32, m as i32, n_det as i32);
    let lv = s.lv;
    let rdm3 = s.rdm3;
    let nb = if rdm3 { 3 } else { 1 };
    let l2_rows = if lv.wedge { wr } else { n4 };
    let mut tiles = 0;
    let mut kept_total = 0;

    for o in s.outs.iter_mut() {
        stream.zero(o)?;
    }
    if lv.fused {
        // Once a vector: D of the bra, Φ and Φ⁺; for rdm3, the pairs and Φ̃.
        stream.zero(&mut s.d)?;
        let d = write_address(&mut s.d, stream);
        // SAFETY: d holds n_det n² doubles, the bra the vector over the one
        // set (α = β); the kernel skips a link outside its set.
        launched("fb_ci_rdm_gather_d", || unsafe {
            fb_ci_rdm_gather_d(
                raw,
                false,
                n32,
                m32,
                m32,
                links,
                per,
                links,
                per,
                std::ptr::null(),
                0,
                n_det32,
                bra.as_ptr().on(stream),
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
        let index = write_address(&mut s.index, stream);
        // SAFETY: the index is m n² int32, the links m per words.
        launched("fb_fused_pair_index", || unsafe {
            fb_fused_pair_index(raw, n32, m32, links, per, index)
        })?;
        if let Some(eri) = eri {
            let pairs_ptr = write_address(&mut s.eri_pairs, stream);
            // SAFETY: eri is n⁴, the pairs T².
            launched("fb_fused_eri_pairs", || unsafe {
                fb_fused_eri_pairs(raw, n32, eri.as_ptr().on(stream), pairs_ptr)
            })?;
            let t32 = t as i32;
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
        }
        stream.zero(&mut s.acc)?;
        let (rows_b, cols) = ((nb * nn) as i32, l2_rows as i32);
        for begin in (0..s.columns).step_by(s.width) {
            let width = s.width.min(s.columns - begin);
            let (begin32, w32) = (begin as i32, width as i32);
            let mut bt = part_mut(&mut s.b, 0, width * nb * nn);
            let b = write_address(&mut bt, stream);
            if rdm3 && !lv.fold {
                // SAFETY: B holds width 3 n², Φ̃ n_det T, the ket n_det.
                launched("fb_fused_gather_b", || unsafe {
                    fb_fused_gather_b(
                        raw,
                        n32,
                        m32,
                        m32,
                        links,
                        per,
                        links,
                        per,
                        begin32,
                        w32,
                        ket.as_ptr().on(stream),
                        s.phi_tilde.as_ptr().on(stream),
                        b,
                    )
                })?;
            } else {
                // SAFETY: B holds width rows, Φ̃ n_det T (read for rdm3
                // alone), the ket n_det; the tile ends inside the columns.
                launched("combined_gather_b", || unsafe {
                    combined_gather_b(
                        raw,
                        n32,
                        m32,
                        links,
                        per,
                        begin32,
                        w32,
                        lv.fold,
                        rdm3,
                        ket.as_ptr().on(stream),
                        s.phi_tilde.as_ptr().on(stream),
                        b,
                    )
                })?;
            }
            // The kept list (or None, every column) and its width.
            let (list, kw) = if lv.compact {
                let (keep, list) = (
                    write_address(&mut s.keep, stream),
                    write_address(&mut s.list, stream),
                );
                let (kept, packed) = (
                    write_address(&mut s.kept, stream),
                    write_address(&mut s.packed_b, stream),
                );
                let b = s.b.as_ptr().on(stream);
                if rdm3 {
                    // SAFETY: B width 3 n², keep and list width int32, kept
                    // one, the packed B width 3 n²; all apart.
                    launched("fb_compact_columns", || unsafe {
                        fb_compact_columns(raw, n32, w32, TOL, b, keep, list, kept, packed)
                    })?;
                } else {
                    // SAFETY: as above with rows of n².
                    launched("combined_compact_columns", || unsafe {
                        combined_compact_columns(
                            raw, nn as i64, w32, TOL, b, keep, list, kept, packed,
                        )
                    })?;
                }
                let kept = s.kept(card)?;
                (Some(s.list.as_ptr().on(stream)), kept)
            } else {
                (None, width)
            };
            kept_total += kw;
            tiles += 1;
            if kw == 0 {
                continue;
            }
            let k32 = kw as i32;
            let mut lt = part_mut(&mut s.l2, 0, kw * l2_rows);
            let l2 = write_address(&mut lt, stream);
            let (index, phi) = (s.index.as_ptr().on(stream), s.phi.as_ptr().on(stream));
            if lv.fold || lv.wedge {
                let list = list.unwrap_or(std::ptr::null());
                // SAFETY: L2 holds kw rows of l2_rows, Φ n_det n², the index
                // m n², the list kw entries under width (or none).
                launched("combined_gather_l2", || unsafe {
                    combined_gather_l2(
                        raw, n32, m32, links, per, index, begin32, k32, list, lv.fold, lv.wedge,
                        phi, l2,
                    )
                })?;
            } else if let Some(list) = list {
                // SAFETY: as above, n⁴ rows, the determinants.
                launched("fb_compact_gather_l2", || unsafe {
                    fb_compact_gather_l2(
                        raw, n32, m32, m32, links, per, index, links, per, index, begin32, k32,
                        list, phi, l2,
                    )
                })?;
            } else {
                // SAFETY: as above, n⁴ rows, the determinants.
                launched("fb_fused_gather_l2", || unsafe {
                    fb_fused_gather_l2(
                        raw, n32, m32, m32, links, per, index, links, per, index, begin32, k32,
                        phi, l2,
                    )
                })?;
            }
            // Out (nb n² × cols) += B (nb n² × kw, column-major) · L2ᵀ.
            let bsrc = if lv.compact { &s.packed_b } else { &s.b };
            let bt = part(bsrc, 0, kw * nb * nn);
            let lt = part(&s.l2, 0, kw * l2_rows);
            gpu.gemm(
                OP_N, OP_T, rows_b, cols, k32, 1.0, &bt, rows_b, &lt, cols, 1.0, &mut s.acc, rows_b,
            )?;
        }
    } else {
        // The two-hop build over the triangle, its L2 packed onto the wedge.
        if let Some(eri) = eri {
            let out = write_address(&mut s.consume, stream);
            // SAFETY: eri and consume hold n⁴ doubles, apart.
            launched("fb_ci_rdm3_consume_eri", || unsafe {
                fb_ci_rdm3_consume_eri(raw, n32, eri.as_ptr().on(stream), out)
            })?;
        }
        for begin in (0..s.columns).step_by(s.width) {
            let count = s.width.min(s.columns - begin);
            let mut rt = part_mut(&mut s.r, 0, count * nn);
            let mut l2t = part_mut(&mut s.l2, 0, count * n4);
            let (r, l2) = (
                write_address(&mut rt, stream),
                write_address(&mut l2t, stream),
            );
            // SAFETY: the vectors hold m² doubles, R and L2 the tile; the
            // tile ends inside the triangle.
            launched("fb_rdm3_fold_gather", || unsafe {
                fb_rdm3_fold_gather(
                    raw,
                    n32,
                    m32,
                    links,
                    per,
                    begin as i32,
                    count as i32,
                    bra.as_ptr().on(stream),
                    ket.as_ptr().on(stream),
                    r,
                    l2,
                )
            })?;
            let mut pt = part_mut(&mut s.packed, 0, count * wr);
            let p = write_address(&mut pt, stream);
            // SAFETY: L2 holds n⁴ count doubles, the packed tile the wedge's.
            launched("pair_wedge_pack", || unsafe {
                pair_wedge_pack(raw, n32, count as i32, false, s.l2.as_ptr().on(stream), p)
            })?;
            let (rt, l2t) = (part(&s.r, 0, count * nn), part(&s.l2, 0, count * n4));
            let pt = part(&s.packed, 0, count * wr);
            let [p0, p1, p2] = &mut s.outs;
            digest(gpu, n, count, &rt, &pt, p0)?;
            if rdm3 {
                let mut wt = part_mut(&mut s.w, 0, count * nn);
                consume_w(gpu, n, count, true, &s.consume, &l2t, &mut wt)?;
                digest(gpu, n, count, &wt, &pt, p1)?;
                consume_w(gpu, n, count, false, &s.consume, &l2t, &mut wt)?;
                digest(gpu, n, count, &wt, &pt, p2)?;
            }
            tiles += 1;
            kept_total += count;
        }
    }

    // After the tiles: the scatter (lever 3's Out) and the rebuild.
    let electrons = (2 * card.set.n_electrons()) as i32;
    let [x0, x1, x2] = outs;
    let (x0, x1, x2) = (
        write_address(x0, stream),
        write_address(x1, stream),
        write_address(x2, stream),
    );
    let [p0, p1, p2] = &mut s.outs;
    let (p0, p1, p2) = (
        write_address(p0, stream),
        write_address(p1, stream),
        write_address(p2, stream),
    );
    let fdm2 = write_address(&mut s.fdm2, stream);
    if let Some(eri) = eri {
        let eri = eri.as_ptr().on(stream);
        if lv.wedge {
            if lv.fused {
                // SAFETY: Out is 3 n² × T(n²), each packed output T(n²) n².
                launched("combined_scatter", || unsafe {
                    combined_scatter(raw, n32, 3, true, s.acc.as_ptr().on(stream), p0, p1, p2)
                })?;
            }
            let dm2 = write_address(&mut s.dm2, stream);
            // SAFETY: the packed dm3 T(n²) n², dm2 n⁴, dm3 n⁶, fdm2 n⁴; apart.
            launched("pair_wedge_dm2", || unsafe {
                pair_wedge_dm2(raw, n32, electrons, p0, dm2)
            })?;
            // SAFETY: as above.
            launched("pair_wedge_rebuild", || unsafe {
                pair_wedge_rebuild(raw, n32, p0, dm2, x0)
            })?;
            for (ac, packed, f3) in [(false, p1, x1), (true, p2, x2)] {
                // SAFETY: eri n⁴, dm3 n⁶, fdm2 n⁴, apart.
                launched("fb_ci_rdm3_fdm2", || unsafe {
                    fb_ci_rdm3_fdm2(raw, ac, false, n32, eri, x0, fdm2)
                })?;
                // SAFETY: the packed f3 T(n²) n², fdm2 n⁴, f3 n⁶.
                launched("pair_wedge_rebuild", || unsafe {
                    pair_wedge_rebuild(raw, n32, packed, fdm2, f3)
                })?;
            }
        } else {
            // SAFETY: Out is 3 n⁶, each output n⁶, all apart.
            launched("fb_fused_scatter", || unsafe {
                fb_fused_scatter(raw, n32, s.acc.as_ptr().on(stream), x0, x1, x2)
            })?;
            for (ac, f3) in [(false, x1), (true, x2)] {
                // SAFETY: eri n⁴, dm3 n⁶, fdm2 n⁴, f3 n⁶, apart.
                launched("fb_ci_rdm3_fdm2", || unsafe {
                    fb_ci_rdm3_fdm2(raw, ac, false, n32, eri, x0, fdm2)
                })?;
                // SAFETY: fdm2 n⁴, f3 n⁶, apart.
                launched("fb_ci_rdm3_wedge", || unsafe {
                    fb_ci_rdm3_wedge(raw, n32, fdm2, f3)
                })?;
            }
        }
    } else {
        // trans_rdm3: [dm1, dm2, dm3] = [x0, x1, x2]; dm2 and dm1 traced
        // from the packed dm3.
        if lv.fused {
            let to = if lv.wedge { p0 } else { x2 };
            // SAFETY: Out is n² × cols, the packed dm3 T(n²) n² or dm3 n⁶.
            launched("combined_scatter", || unsafe {
                combined_scatter(raw, n32, 1, lv.wedge, s.acc.as_ptr().on(stream), to, to, to)
            })?;
        }
        if !lv.wedge {
            // SAFETY: dm3 is n⁴ rows of n², the packed copy T(n²) of them.
            launched("pair_wedge_pack", || unsafe {
                pair_wedge_pack(raw, n32, nn as i32, false, x2, p0)
            })?;
        }
        // SAFETY: the packed dm3 T(n²) n², dm2 n⁴, dm1 n², dm3 n⁶; apart.
        launched("pair_wedge_dm2", || unsafe {
            pair_wedge_dm2(raw, n32, electrons, p0, x1)
        })?;
        // SAFETY: as above.
        launched("pair_wedge_dm1", || unsafe {
            pair_wedge_dm1(raw, n32, electrons, x1, x0)
        })?;
        if lv.wedge {
            // SAFETY: as above.
            launched("pair_wedge_rebuild", || unsafe {
                pair_wedge_rebuild(raw, n32, p0, x1, x2)
            })?;
        }
    }
    Ok((tiles, kept_total))
}

/// `c`'s swap parity, ±1, within [`PARITY_BAR`], or none.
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

/// One build of one case in every configuration in `keys`: the reference
/// (unless profiling), then two calls each, compared; false when a compare
/// failed.
fn case(
    card: &Card<'_>,
    what: &str,
    (bra, ket): (&[f64], &[f64]),
    eri: Option<&[f64]>,
    keys: &[&str],
    profile: bool,
) -> Result<bool> {
    let n = card.set.n_orbitals();
    let m = card.set.count();
    let rdm3 = eri.is_some();
    let build_name = if rdm3 { "rdm3" } else { "trans_rdm3" };
    if ONLY.get().is_some_and(|only| only != build_name) {
        return Ok(true);
    }
    println!(
        "== {build_name} {what}, CAS({n},{n}), {} determinants",
        card.n_det()
    );
    let folds = match (parity(bra, m), parity(ket, m)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    let want: Option<Run> = if profile {
        None
    } else {
        let run = match eri {
            Some(e) => reference::rdm3(card, bra, e, RDM3_TILE_BYTES)?,
            None => reference::trans_rdm3(card, bra, ket)?,
        };
        println!(
            "reference {build_name} (64 MiB, {} tiles): {:.1} ms",
            run.tiles,
            run.seconds * 1e3
        );
        Some(run)
    };
    let (b, k) = (card.upload(bra), card.upload(ket));
    let e = eri.map(|e| card.upload(e));
    let mut ok = true;
    for (key, lv) in CONFIGS.iter().filter(|(key, _)| keys.contains(key)) {
        if lv.fold && !folds {
            return Err(Error::config(format!(
                "combined: {what} has no definite α↔β swap parity (or bra and ket differ): the \
                 fold refuses it"
            )));
        }
        let mut s = Scratch::new(card, *lv, rdm3);
        let (fixed, tile) = s.bytes();
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        println!(
            "{build_name} {key}: width {}, {} tiles over {} columns; memory outside the tile {:.0} \
             MiB + tile {:.0} MiB",
            s.width,
            s.columns.div_ceil(s.width),
            s.columns,
            mib(fixed),
            mib(tile)
        );
        let sizes = if rdm3 { [6, 6, 6] } else { [2, 4, 6] };
        let mut out = sizes.map(|p| card.zeros(n.pow(p)));
        let calls = if profile { 1 } else { 2 };
        for call in 0..calls {
            let ((tiles, kept), seconds) =
                card.timed(|| build(card, &mut s, (&b, &k), e.as_ref(), &mut out))?;
            println!(
                "{build_name} {key} call {}: {:.1} ms, {tiles} tiles, {kept} of {} columns kept",
                call + 1,
                seconds * 1e3,
                s.columns
            );
        }
        if let Some(want) = &want {
            for (o, (name, w)) in out.iter().zip(&want.outputs) {
                ok &= compare(
                    &format!("{build_name} {what} {key} {name}"),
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
    let (mut sizes, mut reals, mut keys) = (Vec::new(), Vec::new(), Vec::<String>::new());
    let mut profile = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            "--config" => keys.push(args.next().expect("--config KEY")),
            "--profile" => profile = true,
            "--build" => ONLY
                .set(args.next().expect("--build rdm3|trans_rdm3"))
                .expect("one --build"),
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    let keys: Vec<&str> = if keys.is_empty() {
        CONFIGS.iter().map(|(k, _)| *k).collect()
    } else {
        for k in &keys {
            assert!(
                CONFIGS.iter().any(|(c, _)| c == k),
                "unknown configuration {k}"
            );
        }
        keys.iter().map(String::as_str).collect()
    };
    let mut ok = true;
    for n in sizes {
        let inputs = random_inputs(n);
        ok &= with_card(n, |card| -> Result<bool> {
            let v = (&inputs.even[..], &inputs.even[..]);
            let mut ok = case(card, "random even", v, Some(&inputs.eri), &keys, profile)?;
            let t = (&inputs.even[..], &inputs.ket[..]);
            ok &= case(card, "random even, ket", t, None, &keys, profile)?;
            Ok(ok)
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
            let mut ok = true;
            for (r, c) in roots.iter().enumerate() {
                let what = format!("{} root {r}", path.display());
                ok &= case(card, &what, (c, c), Some(&inputs.eri), &keys, profile)?;
            }
            let (what, ket) = match roots.get(1) {
                Some(k) => (format!("{} root 0 → 1", path.display()), &k[..]),
                None => (
                    format!("{} root 0 → random even ket", path.display()),
                    &inputs.ket[..],
                ),
            };
            ok &= case(card, &what, (&roots[0], ket), None, &keys, profile)?;
            Ok(ok)
        })
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    println!("combined: {}", if ok { "all compares ok" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
