//! Lever 1 (#4205): `rdm3` and `trans_rdm3` over the spin-swap triangle
//! `K_α ≥ K_β` alone, against `fb_ci::rdm`'s builds over every determinant.
//!
//! Over one string set for both spins (N_α = N_β), every spin-summed
//! `E_pq` commutes with the α↔β swap, so for vectors of one definite swap
//! parity a determinant's mirror gives its R and L2 up to that parity, which
//! every product of the two squares away: a sum over every K is the
//! triangle's with weight 2 off the diagonal, as `fb_ci::rdm`'s
//! `Layout::Symmetric` sums `rdm12`. `kernels/spin_fold.cu`'s gather writes
//! the triangle's R and L2, each off-diagonal column times √2; the digests,
//! the consume, fdm2 and the wedge are `fb_ci::rdm::rdm3`'s launches over that
//! folded tile, and `trans_rdm3`'s gemvs read the other vector packed onto the
//! triangle with its own √2. A vector with no definite parity, a transition
//! between vectors of opposite parity (whose dm1, dm2 and dm3 are zero), or
//! N_α ≠ N_β is refused by name before anything is enqueued.
//!
//! ```text
//! spin_fold [--size 10|12]... [--real PATH]... [--profile]
//! ```
//!
//! Each case is one call of the reference and one of the fold, the fold's
//! outputs compared with the reference's at 1e-10 relative to the tensor's
//! max norm. `--real` takes a run's `casscf_ci.npy` (its size read off its
//! determinants): `rdm3` of each root, and `trans_rdm3` from root 0 to root
//! 1, or to the random even ket for a single root. `--profile` makes one
//! folded call of each build and nothing else, for `nsys`. The exit status
//! is 1 when any check fails.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a prototype allocates on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_ci::rdm::{Parity, rdm3_counts, rdm3_scratch_len, trans_rdm3_counts};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_ci::{
    fb_ci_rdm3_consume_eri, fb_ci_rdm3_fdm2, fb_ci_rdm3_wedge, fb_launch_status, wwr_stream,
};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, launch_status, part, part_mut, split_at_mut,
    write_address, wwr_blas_operation,
};
use fb_rdm3_digests::reference::{self, Run};
use fb_rdm3_digests::{
    Card, RDM3_TILE_BYTES, compare, random_inputs, read_roots, tiled, with_card,
};
use std::path::{Path, PathBuf};

/// The milestone's bar, relative to the tensor's max norm.
const BAR: f64 = 1e-10;

/// How far a vector may sit from its parity, `max |c − σ cᵀ| / max |c|`:
/// the fold's error is of that order, so a hundredth of [`BAR`].
const PARITY_BAR: f64 = 1e-12;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

unsafe extern "C" {
    /// spin_fold.cu: R and L2 of triangle elements `[begin, begin + width)`
    /// between the full-layout `bra` and `ket` over one set of `m` strings,
    /// each off-diagonal column times √2, both overwritten.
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
    /// spin_fold.cu: the full-layout `m × m` vector `c` onto its triangle,
    /// each off-diagonal element times √2.
    fn fb_rdm3_fold_pack(
        stream: wwr_stream,
        m: i32,
        c: *const f64,
        packed: *mut f64,
    ) -> fb_launch_status;
}

/// The triangle's elements over `m` strings.
fn triangle(m: usize) -> usize {
    m * (m + 1) / 2
}

/// `c`'s swap parity σ, ±1, over `m` strings, and its defect
/// `max |c − σ cᵀ| / max |c|`, within [`PARITY_BAR`].
///
/// # Errors
/// `InvalidConfig` naming `what` when neither sign is.
fn parity(what: &str, c: &[f64], m: usize) -> Result<(f64, f64)> {
    let top = c
        .iter()
        .fold(0.0_f64, |t, x| t.max(x.abs()))
        .max(f64::MIN_POSITIVE);
    let off = |sign: f64| {
        (0..m * m).fold(0.0_f64, |t, k| {
            t.max((c[k] - sign * c[(k % m) * m + k / m]).abs())
        }) / top
    };
    let (even, odd) = (off(1.0), off(-1.0));
    if even <= PARITY_BAR {
        Ok((1.0, even))
    } else if odd <= PARITY_BAR {
        Ok((-1.0, odd))
    } else {
        Err(Error::config(format!(
            "spin_fold: the {what} has no definite α↔β swap parity: max |c ∓ cᵀ| / max |c| is \
             {even:.1e} even and {odd:.1e} odd, over the bar {PARITY_BAR:.0e}"
        )))
    }
}

/// The fold's refusals, before anything is enqueued: two sets of different
/// electron counts (N_α ≠ N_β, whose swap maps no set onto the other), a
/// vector with no definite parity, or a bra and a ket of opposite parity.
///
/// # Errors
/// `InvalidConfig`, naming which.
fn fold_check(alpha: &StringSet, beta: &StringSet, bra: &[f64], ket: &[f64]) -> Result<()> {
    if alpha.n_electrons() != beta.n_electrons() || alpha.n_orbitals() != beta.n_orbitals() {
        return Err(Error::config(format!(
            "spin_fold: N_α = {} and N_β = {}: the fold needs one string set for both spins",
            alpha.n_electrons(),
            beta.n_electrons()
        )));
    }
    let m = alpha.count();
    let (b, k) = (parity("bra", bra, m)?.0, parity("ket", ket, m)?.0);
    if b != k {
        return Err(Error::config(format!(
            "spin_fold: the bra's swap parity is {b:+} and the ket's {k:+}: their transition RDMs \
             are zero, and the fold refuses them"
        )));
    }
    Ok(())
}

/// The fold's gather of the triangle's R and L2 into `r` and `l2`.
fn fold_gather(
    card: &Card<'_>,
    (begin, width): (usize, usize),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    r: &mut impl DeviceSliceMut<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = card.set.n_orbitals();
    let m = card.set.count();
    let strings: &DeviceStringSet<'_> = card.strings;
    let links = strings.replacements();
    let per = links.len() / m;
    assert!(
        triangle(m) >= begin + width
            && bra.len() == m * m
            && ket.len() == m * m
            && r.len() >= width * n * n
            && l2.len() >= width * n.pow(4),
        "fold_gather: the tile is inside the triangle and the buffers hold it"
    );
    let (r, l2) = (
        write_address(r, card.gpu.stream()),
        write_address(l2, card.gpu.stream()),
    );
    // SAFETY: the vectors hold m² doubles, r and l2 the tile's R and L2 (the
    // assert), the table m lists of per words; the kernel skips a link
    // outside the set or the orbitals.
    let launch = || unsafe {
        fb_rdm3_fold_gather(
            card.gpu.stream().raw(),
            n as i32,
            m as i32,
            links.as_ptr().on(card.gpu.stream()),
            per as i32,
            begin as i32,
            width as i32,
            bra.as_ptr().on(card.gpu.stream()),
            ket.as_ptr().on(card.gpu.stream()),
            r,
            l2,
        )
    };
    launch_status("fb_rdm3_fold_gather", launch)
}

/// `c` packed onto the triangle, each off-diagonal element times √2.
fn fold_pack(
    card: &Card<'_>,
    c: &impl DeviceSlice<f64>,
    packed: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = card.set.count();
    assert!(
        c.len() == m * m && packed.len() >= triangle(m),
        "fold_pack: m² in, the triangle out"
    );
    let out = write_address(packed, card.gpu.stream());
    // SAFETY: c holds m² doubles and packed the triangle (the assert).
    let launch = || unsafe {
        fb_rdm3_fold_pack(
            card.gpu.stream().raw(),
            m as i32,
            c.as_ptr().on(card.gpu.stream()),
            out,
        )
    };
    launch_status("fb_rdm3_fold_pack", launch)
}

/// `fb_ci::rdm`'s private `consume_w`, as it stands: W of one order over a
/// tile of `count` columns, the ca order batched over the free index.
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

/// `fb_ci`'s raw launch of `what`, as a status.
fn raw(what: &str, launch: impl FnOnce() -> fb_launch_status) -> Status {
    launch_status(what, launch)
}

/// `fb_ci::rdm::rdm3` over the triangle: dm3, f3ca, f3ac of `c`, full
/// layout, of one definite parity, at the widest tile `scratch` holds
/// (`rdm3_scratch_len`'s regions). Returns the tiles.
fn rdm3_folded(
    card: &Card<'_>,
    c: &impl DeviceSlice<f64>,
    eri: &impl DeviceSlice<f64>,
    (dm3, f3ca, f3ac): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let n_tri = triangle(card.set.count());
    let width = ((scratch.len() - rdm3_scratch_len(n, card.n_det(), 0, Parity::None))
        / (2 * nn + n4))
        .min(n_tri);
    let (mut consume, mut rest) = split_at_mut(scratch, n4);
    let (mut fdm2, mut rest) = split_at_mut(&mut rest, n4);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut w) = split_at_mut(&mut rest, n4 * width);
    let stream = gpu.stream();
    stream.zero(dm3)?;
    stream.zero(f3ca)?;
    stream.zero(f3ac)?;
    let out = write_address(&mut consume, stream);
    // SAFETY: eri and consume hold n⁴ doubles, apart.
    raw("fb_ci_rdm3_consume_eri", || unsafe {
        fb_ci_rdm3_consume_eri(stream.raw(), n as i32, eri.as_ptr().on(stream), out)
    })?;
    let mut tiles = 0;
    for begin in (0..n_tri).step_by(width) {
        let count = width.min(n_tri - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        fold_gather(card, (begin, count), (c, c), &mut rt, &mut l2t)?;
        let (nn32, n4_32, c32) = (nn as i32, n4 as i32, count as i32);
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &rt, c32, &l2t, c32, 1.0, dm3, nn32,
        )?;
        let mut wt = part_mut(&mut w, 0, count * nn);
        consume_w(gpu, n, count, true, &consume, &l2t, &mut wt)?;
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &wt, c32, &l2t, c32, 1.0, f3ca, nn32,
        )?;
        consume_w(gpu, n, count, false, &consume, &l2t, &mut wt)?;
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &wt, c32, &l2t, c32, 1.0, f3ac, nn32,
        )?;
        tiles += 1;
    }
    // fdm2 and the wedge need the fully summed dm3 and f3: ca, then ac.
    for (ac, f3) in [
        (false, write_address(f3ca, stream)),
        (true, write_address(f3ac, stream)),
    ] {
        let out = write_address(&mut fdm2, stream);
        // SAFETY: eri and fdm2 hold n⁴ doubles and dm3 n⁶, fdm2 apart.
        raw("fb_ci_rdm3_fdm2", || unsafe {
            fb_ci_rdm3_fdm2(
                stream.raw(),
                ac,
                false,
                n as i32,
                eri.as_ptr().on(stream),
                dm3.as_ptr().on(stream),
                out,
            )
        })?;
        // SAFETY: fdm2 holds n⁴ doubles and f3 n⁶, apart.
        raw("fb_ci_rdm3_wedge", || unsafe {
            fb_ci_rdm3_wedge(stream.raw(), n as i32, fdm2.as_ptr().on(stream), f3)
        })?;
    }
    Ok(tiles)
}

/// `fb_ci::rdm::trans_rdm3` over the triangle: dm1, dm2, dm3 between `bra`
/// and `ket`, full layout, of one parity, their gemvs against the other
/// vector packed into `packed` (two triangles). Returns the tiles.
fn trans_rdm3_folded(
    card: &Card<'_>,
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (dm1, dm2, dm3): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    packed: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let n = card.set.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let n_tri = triangle(card.set.count());
    let width = (scratch.len() / (nn + n4)).min(n_tri);
    let (mut r, mut l2) = split_at_mut(scratch, nn * width);
    let (mut bra_p, mut ket_p) = split_at_mut(packed, n_tri);
    let stream = gpu.stream();
    stream.zero(dm1)?;
    stream.zero(dm2)?;
    stream.zero(dm3)?;
    fold_pack(card, bra, &mut bra_p)?;
    fold_pack(card, ket, &mut ket_p)?;
    let mut tiles = 0;
    for begin in (0..n_tri).step_by(width) {
        let count = width.min(n_tri - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        fold_gather(card, (begin, count), (bra, ket), &mut rt, &mut l2t)?;
        let (nn32, n4_32, c32) = (nn as i32, n4 as i32, count as i32);
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &rt, c32, &l2t, c32, 1.0, dm3, nn32,
        )?;
        let (bra_t, ket_t) = (part(&bra_p, begin, count), part(&ket_p, begin, count));
        gpu.gemv(OP_T, c32, nn32, 1.0, &rt, c32, &bra_t, 1.0, dm1)?;
        gpu.gemv(OP_T, c32, n4_32, 1.0, &l2t, c32, &ket_t, 1.0, dm2)?;
        tiles += 1;
    }
    Ok(tiles)
}

/// The fold's scratch at the energy's tile over the triangle, in doubles:
/// `reference`'s own length rule over its determinants.
fn fold_scratch(card: &Card<'_>) -> usize {
    let n = card.set.n_orbitals();
    tiled(triangle(card.set.count()), RDM3_TILE_BYTES, |w| {
        rdm3_scratch_len(n, card.n_det(), w, Parity::None)
    })
}

/// One folded `rdm3` call of `v`: its outputs on the host, tiles and seconds.
fn run_rdm3(card: &Card<'_>, v: &[f64], eri: &[f64]) -> Result<Run> {
    fold_check(card.set, card.set, v, v)?;
    let n = card.set.n_orbitals();
    let len = fold_scratch(card);
    let (c, e) = (card.upload(v), card.upload(eri));
    let mut out = [0; 3].map(|_| card.zeros(n.pow(6)));
    let mut scratch = card.zeros(len);
    let [dm3, f3ca, f3ac] = &mut out;
    let (tiles, seconds) =
        card.timed(|| rdm3_folded(card, &c, &e, (dm3, f3ca, f3ac), &mut scratch))?;
    let [dm3, f3ca, f3ac] = out.map(|o| card.download(&o));
    Ok(Run {
        outputs: vec![("dm3", dm3), ("f3ca", f3ca), ("f3ac", f3ac)],
        tiles,
        scratch: len,
        seconds,
    })
}

/// One folded `trans_rdm3` call between `bra` and `ket`.
fn run_trans(card: &Card<'_>, bra: &[f64], ket: &[f64]) -> Result<Run> {
    fold_check(card.set, card.set, bra, ket)?;
    let n = card.set.n_orbitals();
    let len = fold_scratch(card);
    let (b, k) = (card.upload(bra), card.upload(ket));
    let mut out = [2, 4, 6].map(|p| card.zeros(n.pow(p)));
    let mut packed = card.zeros(2 * triangle(card.set.count()));
    let mut scratch = card.zeros(len);
    let [dm1, dm2, dm3] = &mut out;
    let (tiles, seconds) = card
        .timed(|| trans_rdm3_folded(card, (&b, &k), (dm1, dm2, dm3), &mut packed, &mut scratch))?;
    let [dm1, dm2, dm3] = out.map(|o| card.download(&o));
    Ok(Run {
        outputs: vec![("dm1", dm1), ("dm2", dm2), ("dm3", dm3)],
        tiles,
        scratch: len,
        seconds,
    })
}

/// The fold's outputs against the reference's at [`BAR`], with both times.
fn against(what: &str, fold: &Run, want: &Run) -> bool {
    println!(
        "{what}: reference {:.1} ms ({} tiles), fold {:.1} ms ({} tiles), {:.2}x",
        want.seconds * 1e3,
        want.tiles,
        fold.seconds * 1e3,
        fold.tiles,
        want.seconds / fold.seconds
    );
    fold.outputs
        .iter()
        .zip(&want.outputs)
        .map(|((name, got), (_, w))| compare(&format!("{what} {name}"), got, w, BAR))
        .fold(true, |all, ok| all & ok)
}

/// `rdm3` of `v` both ways, compared.
fn rdm3_case(card: &Card<'_>, what: &str, v: &[f64], eri: &[f64]) -> Result<bool> {
    let want = reference::rdm3(card, v, eri, RDM3_TILE_BYTES)?;
    let fold = run_rdm3(card, v, eri)?;
    Ok(against(&format!("rdm3 {what}"), &fold, &want))
}

/// `trans_rdm3` between `bra` and `ket` both ways, compared.
fn trans_case(card: &Card<'_>, what: &str, bra: &[f64], ket: &[f64]) -> Result<bool> {
    let want = reference::trans_rdm3(card, bra, ket)?;
    let fold = run_trans(card, bra, ket)?;
    Ok(against(&format!("trans_rdm3 {what}"), &fold, &want))
}

/// The fold's counts at CAS(n,n) beside the reference's.
fn counts(card: &Card<'_>) {
    let n = card.set.n_orbitals();
    let (n_det, n_tri) = (card.n_det(), triangle(card.set.count()));
    let full = tiled(n_det, RDM3_TILE_BYTES, |w| {
        rdm3_scratch_len(n, n_det, w, Parity::None)
    });
    let fold = fold_scratch(card);
    println!(
        "  rdm3 reference {:?}",
        rdm3_counts(n, n_det, full, Parity::None)
    );
    println!(
        "  rdm3 fold      {:?}",
        rdm3_counts(n, n_tri, fold, Parity::None)
    );
    println!(
        "  trans reference {:?}",
        trans_rdm3_counts(n, n_det, full, (Parity::None, Parity::None))
    );
    println!(
        "  trans fold      {:?}",
        trans_rdm3_counts(n, n_tri, fold, (Parity::None, Parity::None))
    );
}

/// The random cases at CAS(n,n); false when a check failed.
fn random(n: usize, profile: bool) -> Result<bool> {
    let inputs = random_inputs(n);
    with_card(n, |card: &Card<'_>| -> Result<bool> {
        println!(
            "== CAS({n},{n}), {} determinants, {} in the triangle, random inputs",
            card.n_det(),
            triangle(card.set.count())
        );
        if profile {
            let r = run_rdm3(card, &inputs.even, &inputs.eri)?;
            let t = run_trans(card, &inputs.even, &inputs.ket)?;
            println!(
                "fold rdm3 {:.1} ms, trans_rdm3 {:.1} ms",
                r.seconds * 1e3,
                t.seconds * 1e3
            );
            return Ok(true);
        }
        counts(card);
        let mut ok = true;
        ok &= rdm3_case(card, "even", &inputs.even, &inputs.eri)?;
        ok &= rdm3_case(card, "odd", &inputs.odd, &inputs.eri)?;
        ok &= trans_case(card, "even, ket", &inputs.even, &inputs.ket)?;
        ok &= trans_case(card, "odd, odd", &inputs.odd, &inputs.odd)?;
        // The refusals: opposite parities, and a vector of neither.
        let mixed: Vec<f64> = inputs
            .even
            .iter()
            .zip(&inputs.odd)
            .map(|(a, b)| a + b)
            .collect();
        for (what, bra, ket) in [
            ("even, odd", &inputs.even, &inputs.odd),
            ("even + odd", &mixed, &mixed),
        ] {
            match run_trans(card, bra, ket) {
                Err(e) => println!("refusal {what}: ok: {e}"),
                Ok(_) => {
                    println!("refusal {what}: FAIL, the fold ran");
                    ok = false;
                }
            }
        }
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
            let (sign, defect) = parity(&format!("root {r}"), c, card.set.count())?;
            println!("root {r}: swap parity {sign:+}, max |c − σ cᵀ| / max |c| = {defect:.1e}");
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
    println!("spin_fold: {}", if ok { "all checks ok" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
