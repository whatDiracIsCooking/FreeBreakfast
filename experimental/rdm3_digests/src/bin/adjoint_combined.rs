//! `rdm3_adjoint` and `trans_rdm3_adjoint` with levers 1 to 3 of the
//! acceleration page carried to the adjoints, on top of #4208's transposed
//! gather (#4240 and its chain #4408 – #4411): the spin fold, the pair
//! wedge, and Φ̃ with the one-hop gathers and two gemms a tile, each behind
//! a switch. `adjoint_combined.md` has the results.
//!
//! **Lever 1 on an adjoint.** Over one string set for both spins and a
//! vector of swap parity σ, the forward build's sum over every determinant
//! is the triangle's with each off-diagonal column scaled by √2
//! (`spin_fold.cu`'s gather, ported to `fb_ci_rdm3_gather`'s `folded` by
//! #4234). Each adjoint tile runs over those folded columns: every digest
//! and consume transposes as `fb-ci`'s does, since each multiplies two
//! folded columns. The transposed gathers over the same columns at the
//! same √2 give g, the gradient of the triangle's sum, in the full layout;
//! the mirror `fb_adjoint_combined_mirror` then writes `(g + σ S g) / 2`,
//! S the swap of the two strings: an off-diagonal column stands for itself
//! and its mirror, whose gradient is σ S of its own, and the diagonal
//! counts once. The f3 bars, `dm3_bar` and `(tu|vw)` are spin-summed, so
//! the swap leaves them alone.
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
//! every digest's transposes run over the packed rows.
//!
//! **Lever 3 on an adjoint.** The forward (`combined.cu`) builds Φ, Φ⁺ and
//! Φ̃ = Φ⁺ (wu|xy) once a vector, B = [R | W_ca | W_ac] and L2 by one hop
//! a tile, and one gemm `Out += B L2ᵀ`; the transition has R alone and no
//! Φ̃. Backwards: Out̄ from the bars once (the scatter's transpose), two
//! gemms a tile (`B̄ = Out̄ L2`, `L2̄ = Out̄ᵀ B`), the one-hop gathers'
//! transposes onto the vector's bar, Φ̃̄ and Φ̄ by atomics, and after the
//! last tile back through Φ̃, Φ and D onto the vector's bar
//! (`rdm3_adjoint_phi`, `trans_rdm3_adjoint_phi`). Lever 3 reads `(tu|vw)`
//! through its stored pairs alone (`w ≥ u`, `x ≥ y`), so its `eri_bar` is
//! compared folded onto the eightfold symmetry ([`fold_eightfold`]).
//!
//! **Switched off**, each adjoint is `adjoint_gather.rs`'s: `fb-ci`'s, launch
//! for launch, with `fb_adjoint_gather` (`adjoint_gather.cu`) as its
//! transposed gather, over every determinant.
//!
//! ```text
//! adjoint_combined [--size 10|12]... [--real PATH]... [--first] [--dot]
//!                  [--lever3 | --lever3-only] [--adjoint-only]
//! ```
//!
//! Each case (the harness's even random vector at each `--size`, its odd
//! one for `rdm3_adjoint` at CAS(10,10), and each `--real` file's roots with
//! the size's random `(tu|vw)` and bars) times one call of the reference
//! (`fb_ci::rdm`'s, today's) and one of each row, each on a card of its own
//! in one process, on the adjoints' 512 MiB tile, and compares each row's
//! bars with the reference's at 1e-10 relative to the tensor's max norm.
//! The rows ([`adjoint_rows`]) are the transposed gather and every lever on
//! at every size, and at CAS(10,10) each lever switched off alone, for the
//! marginal shares. The transition is the even vector with the harness's
//! ket, or a file's roots 0 and 1 (root 0 and the random ket for a file of
//! one root); `--adjoint-only` skips it.
//!
//! `--first` times one reference `rdm3_adjoint` call at the first size and
//! stops (with `--lever3`, one call of each adjoint with every lever on
//! instead, the profile of `adjoint_combined.md`'s phases). `--dot`
//! adds, at each `--size`, the wedge's three transposes against their
//! forwards on random x and y (`⟨A x, y⟩ = ⟨x, Aᵀ y⟩`), and at CAS(10,10)
//! the dot-product test of each folded adjoint with the wedge and lever 3
//! added in turn: E is quadratic in the vector and linear in `(tu|vw)`, so a
//! central difference of `reference::rdm3` / `reference::trans_rdm3` at a
//! step of one along a parity-keeping direction is the directional
//! derivative exactly, roundoff aside. `--lever3` adds, at each `--size`
//! and the 512 MiB tile's width, lever 3's transposes against their
//! forwards in `fused.cu`, `fb-ci` and `combined.cu`, with its memory;
//! `--lever3-only` runs those alone and stops. The exit status is 1 when a
//! check fails.

#![allow(
    clippy::too_many_arguments,
    reason = "the copies of fb-ci's helpers keep their signatures"
)]

use fb_ci::strings::DeviceStringSet;
use fb_ci::{
    fb_ci_rdm_gather_d, fb_ci_rdm3_consume_eri, fb_ci_rdm3_eri_adjoint, fb_ci_rdm3_fdm2_adjoint,
    fb_ci_rdm3_gather, fb_ci_rdm3_wedge_adjoint, fb_launch_status, wwr_stream,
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
    /// fused.cu: Φ (rows) and Φ⁺ (column-major n_det × T) from D.
    fn fb_fused_phi(
        stream: wwr_stream,
        n: i32,
        n_det: i32,
        d: *const f64,
        phi: *mut f64,
        phi_plus: *mut f64,
    ) -> fb_launch_status;
    /// fused.cu: `(wu|xy)` over w ≥ u and x ≥ y, T × T.
    fn fb_fused_eri_pairs(
        stream: wwr_stream,
        n: i32,
        eri: *const f64,
        pairs: *mut f64,
    ) -> fb_launch_status;
    /// fused.cu: a set's pair index, count × n² int32.
    fn fb_fused_pair_index(
        stream: wwr_stream,
        n: i32,
        count: i32,
        links: *const u64,
        per: i32,
        index: *mut i32,
    ) -> fb_launch_status;
    /// fused.cu: `B = [R | W_ca | W_ac]` of a tile, width × 3 n².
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
    /// fused.cu: L2 of a tile, width × n⁴ (k, rs, pq).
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
    /// adjoint_combined.cu: the transpose of `fb_ci_rdm_gather_d`.
    fn fb_adjoint_combined_gather_d_adjoint(
        stream: wwr_stream,
        n: i32,
        n_alpha: i32,
        n_beta: i32,
        alpha_links: *const u64,
        alpha_per: i32,
        beta_links: *const u64,
        beta_per: i32,
        d_bar: *const f64,
        c_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `fb_fused_phi`.
    fn fb_adjoint_combined_phi_adjoint(
        stream: wwr_stream,
        n: i32,
        n_det: i32,
        phi_bar: *const f64,
        phi_plus_bar: *const f64,
        d_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `fb_fused_eri_pairs`.
    fn fb_adjoint_combined_eri_pairs_adjoint(
        stream: wwr_stream,
        n: i32,
        pairs_bar: *const f64,
        eri_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `fb_fused_gather_b`.
    fn fb_adjoint_combined_gather_b_adjoint(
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
        fold: bool,
        with_w: bool,
        b_bar: *const f64,
        c_bar: *mut f64,
        phi_tilde_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `fb_fused_gather_l2`.
    fn fb_adjoint_combined_gather_l2_adjoint(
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
        fold: bool,
        wedge: bool,
        l2_bar: *const f64,
        phi_bar: *mut f64,
    ) -> fb_launch_status;
    /// adjoint_combined.cu: the transpose of `combined_scatter`'s three
    /// blocks, Out̄ from the tensors' bars.
    fn fb_adjoint_combined_scatter_adjoint(
        stream: wwr_stream,
        n: i32,
        blocks: i32,
        wedge: bool,
        x0: *const f64,
        x1: *const f64,
        x2: *const f64,
        out_bar: *mut f64,
    ) -> fb_launch_status;
    /// combined.cu: B of a tile's columns, the fold's triangle or the
    /// determinants, `width × 3 n²` with W.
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
    /// combined.cu: L2 of a tile's columns, under the wedge its rs-major
    /// wedge rows alone.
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
    /// combined.cu: Out's blocks into n⁶ tensors, or the wedge's packed ones.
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
        set.replacements().as_ptr().on(card.gpu.stream()),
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
            raw, fold, false, n, m, m, links, p, links, p, b, c, bra, ket, r, l2,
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
        set.replacements().as_ptr().on(card.gpu.stream()),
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
    let p = write_address(y, card.gpu.stream());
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
    let consume_p = write_address(&mut consume, stream);
    // SAFETY: eri and the consume are n⁴ each, apart.
    launch_status("fb_ci_rdm3_consume_eri", || unsafe {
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
        launch_status("fb_ci_rdm3_wedge_adjoint", || unsafe {
            fb_ci_rdm3_wedge_adjoint(raw, n32, f3_bar.as_ptr().on(stream), raw_p, fdm2_p)
        })?;
    }
    let whole_p = write_address(&mut dm3_whole_bar, stream);
    // SAFETY: eri and the fdm2 bars n⁴, dm3_bar and the whole bar n⁶, apart.
    launch_status("fb_ci_rdm3_fdm2_adjoint", || unsafe {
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
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        let c = vector.as_ptr().on(stream);
        gather(
            card,
            fold.is_some(),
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
            fold.is_some(),
            (begin, count),
            (r_bar_t.as_ptr().on(stream), l2_bar_t.as_ptr().on(stream)),
            (y, y),
        )?;
        tiles += 1;
    }
    if let Some(sigma) = fold {
        mirror(card, sigma, vector_bar)?;
    }
    let eri_bar_p = write_address(eri_bar, stream);
    // SAFETY: dm3 n⁶, the fdm2 and consume bars n⁴, eri_bar n⁴, apart.
    launch_status("fb_ci_rdm3_eri_adjoint", || unsafe {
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
    let (bra_y, ket_y) = (
        write_address(bra_bar, stream),
        write_address(ket_bar, stream),
    );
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
            fold.is_some(),
            (begin, count),
            (r_bar_t.as_ptr().on(stream), l2_bar_t.as_ptr().on(stream)),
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
    let out = write_address(packed, card.gpu.stream());
    // SAFETY: l2 holds n⁴ count and packed P count doubles (the callers'
    // parts), apart.
    launch_status("pair_wedge_pack", || unsafe {
        pair_wedge_pack(
            card.gpu.stream().raw(),
            n as i32,
            count as i32,
            false,
            l2.as_ptr().on(card.gpu.stream()),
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
    let out = write_address(l2_bar, card.gpu.stream());
    // SAFETY: packed_bar holds P count and l2_bar n⁴ count doubles, apart.
    launch_status("fb_adjoint_combined_unpack_add", || unsafe {
        fb_adjoint_combined_unpack_add(
            card.gpu.stream().raw(),
            n as i32,
            count as i32,
            packed_bar.as_ptr().on(card.gpu.stream()),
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
    let (p, y) = (
        write_address(packed_bar, card.gpu.stream()),
        write_address(y_bar, card.gpu.stream()),
    );
    // SAFETY: full_bar n⁶, packed_bar n² P, y_bar n⁴, all apart.
    launch_status("fb_adjoint_combined_rebuild_adjoint", || unsafe {
        fb_adjoint_combined_rebuild_adjoint(
            card.gpu.stream().raw(),
            n as i32,
            full_bar.as_ptr().on(card.gpu.stream()),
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
    let p = write_address(packed_bar, card.gpu.stream());
    // SAFETY: dm2_bar n⁴ and packed_bar n² P, apart.
    launch_status("fb_adjoint_combined_dm2_adjoint", || unsafe {
        fb_adjoint_combined_dm2_adjoint(
            card.gpu.stream().raw(),
            n as i32,
            electrons as i32,
            dm2_bar.as_ptr().on(card.gpu.stream()),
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
    let d2 = write_address(dm2, card.gpu.stream());
    // SAFETY: packed n² P and dm2 n⁴, apart.
    launch_status("pair_wedge_dm2", || unsafe {
        pair_wedge_dm2(
            raw,
            n as i32,
            electrons as i32,
            packed.as_ptr().on(card.gpu.stream()),
            d2,
        )
    })?;
    let d3 = write_address(dm3, card.gpu.stream());
    // SAFETY: packed n² P, dm2 n⁴ and dm3 n⁶, apart.
    launch_status("pair_wedge_rebuild", || unsafe {
        pair_wedge_rebuild(
            raw,
            n as i32,
            packed.as_ptr().on(card.gpu.stream()),
            dm2.as_ptr().on(card.gpu.stream()),
            d3,
        )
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
    let consume_p = write_address(&mut consume, stream);
    // SAFETY: eri and the consume are n⁴ each, apart.
    launch_status("fb_ci_rdm3_consume_eri", || unsafe {
        fb_ci_rdm3_consume_eri(raw, n32, eri.as_ptr().on(stream), consume_p)
    })?;
    rebuild_adjoint(card, &bars[1], &mut p_ca_bar, &mut fdm2_ca_bar)?;
    rebuild_adjoint(card, &bars[2], &mut p_ac_bar, &mut fdm2_ac_bar)?;
    let whole_p = write_address(&mut dm3_whole_bar, stream);
    // SAFETY: eri and the fdm2 bars n⁴, dm3_bar and the whole bar n⁶, apart.
    launch_status("fb_ci_rdm3_fdm2_adjoint", || unsafe {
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
    rebuild_adjoint(card, &dm3_whole_bar, &mut p_dm3_bar, &mut dm2_bar)?;
    dm2_adjoint(card, &dm2_bar, &mut p_dm3_bar)?;
    let y = write_address(vector_bar, stream);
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
        let c = vector.as_ptr().on(stream);
        gather(
            card,
            fold.is_some(),
            (begin, count),
            (c, c),
            write_address(&mut rt, stream),
            write_address(&mut l2t, stream),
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
            (r_bar_t.as_ptr().on(stream), l2_bar_t.as_ptr().on(stream)),
            (y, y),
        )?;
        tiles += 1;
    }
    if let Some(sigma) = fold {
        mirror(card, sigma, vector_bar)?;
    }
    unpack_dm3(card, &packed_dm3, &mut dm2, &mut dm3)?;
    let eri_bar_p = write_address(eri_bar, stream);
    // SAFETY: dm3 n⁶, the fdm2 and consume bars n⁴, eri_bar n⁴, apart.
    launch_status("fb_ci_rdm3_eri_adjoint", || unsafe {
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
    let (bra_y, ket_y) = (
        write_address(bra_bar, stream),
        write_address(ket_bar, stream),
    );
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
            (bra.as_ptr().on(stream), ket.as_ptr().on(stream)),
            write_address(&mut rt, stream),
            write_address(&mut l2t, stream),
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
            (r_bar_t.as_ptr().on(stream), l2_bar_t.as_ptr().on(stream)),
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
/// (`rdm3_adjoint` with lever 3: its three gemms a tile and Φ̃'s three once;
/// without: a tile's dm3 resum, per order the consume, `n` strided
/// batches (ca) or `n²` gemms (ac), and its `2 n²` transposes, and the three
/// digests' six transposes, with or without the wedge;
/// `trans_rdm3_adjoint`: the digest's two), the gemms' flops (a column's
/// seven `n² × rows` products for `rdm3_adjoint` and the consumes'
/// `12 n⁵`, or two for the transition, rows being `n⁴` or the wedge's
/// `n² (n² + 1) / 2`), and the transposed gather's link words read over
/// the tile's own links, `columns (links + links²)` (`fb-ci`'s own since
/// #4233, as this one's).
fn counts(
    card: &Card<'_>,
    (fold, wedge, phi): (Option<f64>, bool, bool),
    tiles: usize,
    f3: bool,
) -> String {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    let nn = n * n;
    let rows = if wedge { wedge_rows(n) } else { nn * nn } as f64;
    let (blas, flops) = if f3 && phi {
        // A tile's three gemms over 3 n² × rows (dm3's resum a third of
        // one); Φ̃'s gemm and its two transposes once, 2 T² n_det each.
        let t = pairs(n) as f64;
        let once = 3.0 * 2.0 * t * t * card.n_det() as f64;
        (
            3 + tiles * 3,
            cols as f64 * 7.0 * 2.0 * nn as f64 * rows + once,
        )
    } else if f3 {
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
    for (row, wedge, phi) in [
        ("fold", false, false),
        ("fold+wedge", true, false),
        ("fold+wedge+phi", true, true),
    ] {
        let fold = Some(1.0);
        let (c_bar, e_bar) = with_card(n, |card| -> Result<(Vec<f64>, Vec<f64>)> {
            let (cd, ed) = (card.upload(c), card.upload(&inputs.eri));
            let bars_d = bars.map(|b| card.upload(b));
            let (mut c_bar, mut e_bar) = (card.zeros(c.len()), card.zeros(n.pow(4)));
            call_adjoint(
                card,
                (fold, wedge, phi),
                (&cd, &ed, &bars_d),
                &mut c_bar,
                &mut e_bar,
            )?;
            Ok((card.download(&c_bar), card.download(&e_bar)))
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
        let (b_bar, k_bar) = with_card(n, |card| -> Result<(Vec<f64>, Vec<f64>)> {
            let (bd, kd, bar) = (
                card.upload(bra),
                card.upload(ket),
                card.upload(&inputs.dm3_bar),
            );
            let (mut b_bar, mut k_bar) = (card.zeros(bra.len()), card.zeros(ket.len()));
            call_trans(
                card,
                (fold, wedge, phi),
                (&bd, &kd, &bar),
                &mut b_bar,
                &mut k_bar,
            )?;
            Ok((card.download(&b_bar), card.download(&k_bar)))
        })?;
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
    let out = write_address(&mut full, card.gpu.stream());
    // SAFETY: P n² P, Y n⁴, full n⁶, apart.
    launch_status("pair_wedge_rebuild", || unsafe {
        pair_wedge_rebuild(
            card.gpu.stream().raw(),
            n as i32,
            pd.as_ptr().on(card.gpu.stream()),
            yd.as_ptr().on(card.gpu.stream()),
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
    let out = write_address(&mut d2, card.gpu.stream());
    // SAFETY: P n² P and dm2 n⁴, apart.
    launch_status("pair_wedge_dm2", || unsafe {
        pair_wedge_dm2(
            card.gpu.stream().raw(),
            n as i32,
            electrons as i32,
            pd.as_ptr().on(card.gpu.stream()),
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

/// The pairs w ≥ u of `n` orbitals, T.
fn pairs(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The columns of lever 3's adjoint tile at the adjoints' 512 MiB: a
/// column's B and L2 and their bars, `2 (3 n² + n⁴)` doubles.
fn lever3_width(n: usize, n_det: usize) -> usize {
    let per_col = 2 * (3 * n * n + n.pow(4));
    (ADJOINT_TILE_BYTES / size_of::<f64>() / per_col).clamp(1, n_det)
}

/// Lever 3's memory at the card's size, in MiB: the once-a-vector arrays
/// (D, Φ, Φ⁺, Φ̃, their bars, the pairs and their bar), at their peak with
/// none aliased and with the aliases a call can take (D's buffer holds Φ̄
/// once Φ is built, Φ's holds D̄ after the last tile, Φ̃'s holds Φ⁺̄), and
/// the 512 MiB tile's share.
fn lever3_memory(card: &Card<'_>) -> String {
    let n = card.set.n_orbitals();
    let (nn, t, n_det) = (n * n, pairs(n), card.n_det());
    let mib = |doubles: usize| (doubles * size_of::<f64>()) as f64 / f64::from(1 << 20);
    let (rows, packed) = (n_det * nn, n_det * t);
    // D, Φ, Φ⁺, Φ̃ and the four bars.
    let whole = mib(4 * rows + 4 * packed + 2 * t * t);
    // Φ, Φ⁺, Φ̃, Φ̄ (in D's), Φ̃̄; then D̄ in Φ's and Φ⁺̄ in Φ̃'s.
    let aliased = mib(2 * rows + 3 * packed + 2 * t * t);
    let width = lever3_width(n, n_det);
    let tile = mib(width * 2 * (3 * nn + n.pow(4)));
    format!(
        "CAS({n},{n}): Φ / D {:.0} MiB each, Φ⁺ / Φ̃ {:.0} MiB each; with their bars {whole:.0} MiB \
         unaliased, {aliased:.0} MiB aliased; the 512 MiB tile {width} columns ({tile:.0} MiB); \
         aliased + tile {:.0} MiB",
        mib(rows),
        mib(packed),
        aliased + tile
    )
}

/// Check (b) of lever 3's transpose `which` (0 to 5, in the order below,
/// Φ's forward at 1 and its transpose at 2)
/// on random x and y at the card's size and the 512 MiB tile's width (its columns from a third of the way
/// in): `fb_adjoint_combined_gather_d_adjoint` against `fb_ci_rdm_gather_d`,
/// `…_phi_adjoint` against `fb_fused_phi`, the Φ̃ gemm's two transposes and
/// `…_eri_pairs_adjoint` against `fb_fused_eri_pairs` and the gemm (once
/// along Φ⁺, once along the integrals), `…_gather_b_adjoint` against
/// `fb_fused_gather_b` and `…_gather_l2_adjoint` against
/// `fb_fused_gather_l2`. Each line is `⟨F x, y⟩` against `⟨x, Fᵀ y⟩`,
/// relative to `‖F x‖ ‖y‖`.
fn lever3_transpose_test(
    card: &Card<'_>,
    which: usize,
    phi: &std::cell::Cell<(f64, f64)>,
) -> Result<bool> {
    let gpu = card.gpu;
    let raw = gpu.stream().raw();
    let set = card.strings;
    let n = set.n_orbitals();
    let (nn, n4, t, n_det, m) = (n * n, n.pow(4), pairs(n), card.n_det(), set.strings().len());
    let (links, per_set) = (set.replacements().as_ptr().on(gpu.stream()), per(set));
    let (n32, m32, n_det32, t32) = (n as i32, m as i32, n_det as i32, t as i32);
    let norm = |v: &[f64]| dot(v, v).sqrt();
    let seed = 0x4409_0000 + n as u64;
    let width = lever3_width(n, n_det);
    let begin = (n_det / 3).min(n_det - width);
    let (b32, w32) = (begin as i32, width as i32);
    if which == 0 {
        println!("lever 3 {}", lever3_memory(card));
    }
    let mut ok = true;

    if which == 0 {
        // D: x = c, y = D̄.
        let (c, d_bar) = (draws(n_det, seed), draws(n_det * nn, seed + 1));
        let (cd, d_bar_d) = (card.upload(&c), card.upload(&d_bar));
        let mut d = card.zeros(n_det * nn);
        let d_p = write_address(&mut d, gpu.stream());
        // SAFETY: c is n_det, D n_det n², over the one set for both spins.
        launch_status("fb_ci_rdm_gather_d", || unsafe {
            fb_ci_rdm_gather_d(
                raw,
                false,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                std::ptr::null(),
                0,
                n_det32,
                cd.as_ptr().on(gpu.stream()),
                d_p,
            )
        })?;
        let mut c_bar = card.zeros(n_det);
        let c_bar_p = write_address(&mut c_bar, gpu.stream());
        // SAFETY: D̄ n_det n², c̄ n_det, apart.
        launch_status("fb_adjoint_combined_gather_d_adjoint", || unsafe {
            fb_adjoint_combined_gather_d_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                d_bar_d.as_ptr().on(gpu.stream()),
                c_bar_p,
            )
        })?;
        let (dv, c_bar) = (card.download(&d), card.download(&c_bar));
        ok &= transpose_check(
            &format!("CAS({n},{n}) gather_d"),
            (dot(&dv, &d_bar), dot(&c, &c_bar)),
            norm(&dv) * norm(&d_bar),
        );
        drop((cd, d_bar_d, d));
    }
    if which == 1 {
        // Φ and Φ⁺: x = D, y = (Φ̄, Φ⁺̄), drawn on the host. The forward
        // here, its transpose on the next card: at CAS(12,12) the two
        // together pass the ledger's cap. `phi` carries ⟨F x, y⟩ and the
        // scale between them.
        let dx = draws(n_det * nn, seed + 2);
        let dxd = card.upload(&dx);
        let (mut phi_m, mut plus) = (card.zeros(n_det * nn), card.zeros(n_det * t));
        let (phi_p, plus_p) = (
            write_address(&mut phi_m, gpu.stream()),
            write_address(&mut plus, gpu.stream()),
        );
        // SAFETY: D and Φ n_det n², Φ⁺ n_det T, apart.
        launch_status("fb_fused_phi", || unsafe {
            fb_fused_phi(
                raw,
                n32,
                n_det32,
                dxd.as_ptr().on(gpu.stream()),
                phi_p,
                plus_p,
            )
        })?;
        let (phi_v, plus_v) = (card.download(&phi_m), card.download(&plus));
        let (phi_bar, plus_bar) = (draws(n_det * nn, seed + 3), draws(n_det * t, seed + 4));
        let fx = (dot(&phi_v, &phi_v) + dot(&plus_v, &plus_v)).sqrt();
        let fy = (dot(&phi_bar, &phi_bar) + dot(&plus_bar, &plus_bar)).sqrt();
        phi.set((dot(&phi_v, &phi_bar) + dot(&plus_v, &plus_bar), fx * fy));
    }
    if which == 2 {
        let (dx, phi_bar, plus_bar) = (
            draws(n_det * nn, seed + 2),
            draws(n_det * nn, seed + 3),
            draws(n_det * t, seed + 4),
        );
        let (phi_bar_d, plus_bar_d) = (card.upload(&phi_bar), card.upload(&plus_bar));
        let mut d_bar2 = card.zeros(n_det * nn);
        let d_bar_p = write_address(&mut d_bar2, gpu.stream());
        // SAFETY: Φ̄ and D̄ n_det n², Φ⁺̄ n_det T, apart.
        launch_status("fb_adjoint_combined_phi_adjoint", || unsafe {
            fb_adjoint_combined_phi_adjoint(
                raw,
                n32,
                n_det32,
                phi_bar_d.as_ptr().on(gpu.stream()),
                plus_bar_d.as_ptr().on(gpu.stream()),
                d_bar_p,
            )
        })?;
        let d_bar2 = card.download(&d_bar2);
        let (lhs, scale) = phi.get();
        ok &= transpose_check(
            &format!("CAS({n},{n}) phi"),
            (lhs, dot(&dx, &d_bar2)),
            scale,
        );
    }
    if which == 3 {
        // Φ̃ = pairs(eri) Φ⁺ᵀ: along Φ⁺ (x = Φ⁺) and along the integrals (x =
        // eri), y = Φ̃̄ (column-major T × n_det).
        let (plus_x, eri_x, tilde_bar) = (
            draws(n_det * t, seed + 5),
            symmetric_direction(n, seed + 6),
            draws(n_det * t, seed + 7),
        );
        let (plus_d, eri_d, tilde_bar_d) = (
            card.upload(&plus_x),
            card.upload(&eri_x),
            card.upload(&tilde_bar),
        );
        let mut pair_m = card.zeros(t * t);
        let pair_p = write_address(&mut pair_m, gpu.stream());
        // SAFETY: eri n⁴, the pairs T².
        launch_status("fb_fused_eri_pairs", || unsafe {
            fb_fused_eri_pairs(raw, n32, eri_d.as_ptr().on(gpu.stream()), pair_p)
        })?;
        let mut tilde = card.zeros(n_det * t);
        gpu.gemm(
            OP_N, OP_T, t32, n_det32, t32, 1.0, &pair_m, t32, &plus_d, n_det32, 0.0, &mut tilde,
            t32,
        )?;
        // Φ⁺̄ (n_det × T) = Φ̃̄ᵀ pairs; pairs̄ (T × T) = Φ̃̄ Φ⁺; eri̅ from pairs̄.
        let mut plus_bar2 = card.zeros(n_det * t);
        gpu.gemm(
            OP_T,
            OP_N,
            n_det32,
            t32,
            t32,
            1.0,
            &tilde_bar_d,
            t32,
            &pair_m,
            t32,
            0.0,
            &mut plus_bar2,
            n_det32,
        )?;
        let mut pairs_bar = card.zeros(t * t);
        gpu.gemm(
            OP_N,
            OP_N,
            t32,
            t32,
            n_det32,
            1.0,
            &tilde_bar_d,
            t32,
            &plus_d,
            n_det32,
            0.0,
            &mut pairs_bar,
            t32,
        )?;
        let mut eri_bar = card.zeros(n4);
        let eri_bar_p = write_address(&mut eri_bar, gpu.stream());
        // SAFETY: pairs̄ T², eri̅ n⁴, apart.
        launch_status("fb_adjoint_combined_eri_pairs_adjoint", || unsafe {
            fb_adjoint_combined_eri_pairs_adjoint(
                raw,
                n32,
                pairs_bar.as_ptr().on(gpu.stream()),
                eri_bar_p,
            )
        })?;
        let (tilde_v, plus_bar2, eri_bar) = (
            card.download(&tilde),
            card.download(&plus_bar2),
            card.download(&eri_bar),
        );
        let lhs = dot(&tilde_v, &tilde_bar);
        let scale = norm(&tilde_v) * norm(&tilde_bar);
        ok &= transpose_check(
            &format!("CAS({n},{n}) phi_tilde along Φ⁺"),
            (lhs, dot(&plus_x, &plus_bar2)),
            scale,
        );
        ok &= transpose_check(
            &format!("CAS({n},{n}) phi_tilde along (wu|xy)"),
            (lhs, dot(&eri_x, &eri_bar)),
            scale,
        );
        drop((plus_d, eri_d, tilde_bar_d, pair_m, tilde, pairs_bar));
        drop((tilde_v, plus_bar2, plus_x, tilde_bar));
    }
    if which == 4 {
        // B: x = (c, Φ̃ rows n_det × T), y = B̄ (width × 3 n²).
        let (cx, tilde_x, b_bar) = (
            draws(n_det, seed + 8),
            draws(n_det * t, seed + 9),
            draws(width * 3 * nn, seed + 10),
        );
        let (cxd, tilde_xd, b_bar_d) =
            (card.upload(&cx), card.upload(&tilde_x), card.upload(&b_bar));
        let mut b = card.zeros(width * 3 * nn);
        let b_p = write_address(&mut b, gpu.stream());
        // SAFETY: B width 3 n², Φ̃ n_det T, c n_det; the tile ends within n_det.
        launch_status("fb_fused_gather_b", || unsafe {
            fb_fused_gather_b(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                b32,
                w32,
                cxd.as_ptr().on(gpu.stream()),
                tilde_xd.as_ptr().on(gpu.stream()),
                b_p,
            )
        })?;
        let (mut c_bar, mut tilde_bar) = (card.zeros(n_det), card.zeros(n_det * t));
        let (c_bar_p, tilde_bar_p) = (
            write_address(&mut c_bar, gpu.stream()),
            write_address(&mut tilde_bar, gpu.stream()),
        );
        // SAFETY: B̄ width 3 n², c̄ n_det, Φ̃̄ n_det T, apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_b_adjoint", || unsafe {
            fb_adjoint_combined_gather_b_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                b32,
                w32,
                false,
                true,
                b_bar_d.as_ptr().on(gpu.stream()),
                c_bar_p,
                tilde_bar_p,
            )
        })?;
        let (bv, c_bar, tilde_bar) = (
            card.download(&b),
            card.download(&c_bar),
            card.download(&tilde_bar),
        );
        ok &= transpose_check(
            &format!("CAS({n},{n}) gather_b, {width} columns"),
            (
                dot(&bv, &b_bar),
                dot(&cx, &c_bar) + dot(&tilde_x, &tilde_bar),
            ),
            norm(&bv) * norm(&b_bar),
        );
        drop((cxd, tilde_xd, b_bar_d, b, c_bar, tilde_bar, tilde_x));
    }
    if which == 5 {
        // L2: x = Φ (n_det × n²), y = L2̄ (width × n⁴).
        let (phi_x, l2_bar) = (draws(n_det * nn, seed + 11), draws(width * n4, seed + 12));
        let (phi_xd, l2_bar_d) = (card.upload(&phi_x), card.upload(&l2_bar));
        let mut index = card.budget.device::<i32>(0, m * nn);
        let index_p = write_address(&mut index, gpu.stream());
        // SAFETY: the index m n² int32, the links m per words.
        launch_status("fb_fused_pair_index", || unsafe {
            fb_fused_pair_index(raw, n32, m32, links, per_set, index_p)
        })?;
        let mut l2 = card.zeros(width * n4);
        let l2_p = write_address(&mut l2, gpu.stream());
        // SAFETY: L2 width n⁴, Φ n_det n², the index m n²; the tile ends within.
        launch_status("fb_fused_gather_l2", || unsafe {
            fb_fused_gather_l2(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                index.as_ptr().on(gpu.stream()),
                links,
                per_set,
                index.as_ptr().on(gpu.stream()),
                b32,
                w32,
                phi_xd.as_ptr().on(gpu.stream()),
                l2_p,
            )
        })?;
        let mut phi_bar = card.zeros(n_det * nn);
        let phi_bar_p = write_address(&mut phi_bar, gpu.stream());
        // SAFETY: L2̄ width n⁴, Φ̄ n_det n², apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_l2_adjoint", || unsafe {
            fb_adjoint_combined_gather_l2_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                b32,
                w32,
                false,
                false,
                l2_bar_d.as_ptr().on(gpu.stream()),
                phi_bar_p,
            )
        })?;
        let (l2v, phi_bar) = (card.download(&l2), card.download(&phi_bar));
        ok &= transpose_check(
            &format!("CAS({n},{n}) gather_l2, {width} columns"),
            (dot(&l2v, &l2_bar), dot(&phi_x, &phi_bar)),
            norm(&l2v) * norm(&l2_bar),
        );
    }
    Ok(ok)
}

/// The rows of lever 3's Out: the wedge's `n² (n² + 1) / 2`, or `n⁴`.
fn out_rows(n: usize, wedge: bool) -> usize {
    if wedge { wedge_rows(n) } else { n.pow(4) }
}

/// The doubles of scratch lever 3's `rdm3_adjoint` takes at a tile of
/// `width` columns over `n_det` determinants: once a vector Φ, D (then
/// Φ̄), Φ⁺, Φ̃ (then Φ⁺̄) and Φ̃̄, `n_det n²` and `n_det T` each, the pairs
/// and their bar (`T²`), Out̄ (`3 n² × rows`) and the resummed dm3's Out
/// (`n² × rows`), dm3's whole bar and dm3 (`n⁶`), five `n⁴` (dm2, its bar,
/// the two fdm2 bars and a zero consume bar), and either the wedge's
/// packed dm3 and three packed bars (`n² P` each) or the two raw f3 bars
/// (`n⁶` each); and a column's B, L2 and their bars, `2 (3 n² + rows)`.
fn phi_scratch_len(n: usize, n_det: usize, width: usize, wedge: bool) -> usize {
    let (nn, n4, n6, t) = (n * n, n.pow(4), n.pow(6), pairs(n));
    let rows = out_rows(n, wedge);
    let bars = if wedge {
        4 * nn * wedge_rows(n)
    } else {
        2 * n6
    };
    2 * n_det * nn
        + 3 * n_det * t
        + 2 * t * t
        + 4 * nn * rows
        + 2 * n6
        + 5 * n4
        + bars
        + width * 2 * (3 * nn + rows)
}

/// `rdm3_adjoint` with lever 3: Φ, Φ⁺ and Φ̃ once a vector, B and L2 by one
/// hop, and the forward's one gemm a tile `Out += B L2ᵀ` run backwards as
/// two, `B̄ = Out̄ L2` and `L2̄ = Out̄ᵀ B`, the triangle's columns with
/// `fold` (lever 1) and L2's wedge rows alone with `wedge` (lever 2).
///
/// Once, first, the forward's vector-wide part: D (`fb_ci_rdm_gather_d`),
/// Φ and Φ⁺ (`fb_fused_phi`), the pairs (`fb_fused_eri_pairs`), the pair
/// index and `Φ̃ = Φ⁺ pairs`; and Out̄ from the bars, as `combined_scatter`
/// placed Out: with the wedge, each bar back through its rebuild as
/// [`rdm3_adjoint_wedge`] takes it, onto the three packed bars; without,
/// `fb_ci_rdm3_wedge_adjoint` and `fb_ci_rdm3_fdm2_adjoint` as
/// [`rdm3_adjoint`]; then `fb_adjoint_combined_scatter_adjoint`. Per tile:
/// B and L2 by `combined_gather_b` and `combined_gather_l2`, dm3's block of
/// Out resummed for the integrals' bar, the two gemms, and the one-hop
/// gathers' transposes, B̄ onto `vector_bar` and Φ̃̄ and L2̄ onto Φ̄. After
/// the last tile: the pairs' bar `Φ̃̄ Φ⁺` and Φ⁺̄ `= Φ̃̄ᵀ pairs`, D̄ from Φ̄
/// and Φ⁺̄, D̄ onto `vector_bar`, the fold's mirror, then `eri_bar` from
/// `fb_ci_rdm3_eri_adjoint` over the resummed dm3 and the fdm2 bars (the
/// consume's bar zero: lever 3 has no consume) plus the pairs' bar on the
/// stored elements (`fb_adjoint_combined_eri_pairs_adjoint`).
fn rdm3_adjoint_phi(
    card: &Card<'_>,
    (fold, wedge): (Option<f64>, bool),
    vector: &DeviceBuf<f64>,
    eri: &DeviceBuf<f64>,
    bars: &[DeviceBuf<f64>; 3],
    (vector_bar, eri_bar): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    index: &mut DeviceBuf<i32>,
    scratch: &mut DeviceBuf<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let set = card.strings;
    let n = set.n_orbitals();
    let (nn, n4, n6, t) = (n * n, n.pow(4), n.pow(6), pairs(n));
    let (n_det, m) = (card.n_det(), set.strings().len());
    let rows = out_rows(n, wedge);
    let cols = columns(card, fold);
    let (links, per_set) = (set.replacements().as_ptr().on(card.gpu.stream()), per(set));
    let (n32, m32, n_det32, t32) = (n as i32, m as i32, n_det as i32, t as i32);
    let (nn32, nn3, rows32) = (nn as i32, 3 * nn as i32, rows as i32);
    let fixed = phi_scratch_len(n, n_det, 0, wedge);
    let width = ((scratch.len() - fixed) / (phi_scratch_len(n, n_det, 1, wedge) - fixed))
        .min(cols)
        .min(i32::MAX as usize / rows);
    let (mut phi, mut rest) = split_at_mut(scratch, n_det * nn);
    let (mut d, mut rest) = split_at_mut(&mut rest, n_det * nn);
    let (mut plus, mut rest) = split_at_mut(&mut rest, n_det * t);
    let (mut tilde, mut rest) = split_at_mut(&mut rest, n_det * t);
    let (mut tilde_bar, mut rest) = split_at_mut(&mut rest, n_det * t);
    let (mut pairs_m, mut rest) = split_at_mut(&mut rest, t * t);
    let (mut pairs_bar, mut rest) = split_at_mut(&mut rest, t * t);
    let (mut out_bar, mut rest) = split_at_mut(&mut rest, 3 * nn * rows);
    let (mut out_dm3, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut dm3_whole_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut dm3, mut rest) = split_at_mut(&mut rest, n6);
    let (mut dm2, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut no_consume, mut rest) = split_at_mut(&mut rest, n4);
    let bar_len = if wedge { nn * wedge_rows(n) } else { n6 };
    let (mut x0, mut rest) = split_at_mut(&mut rest, if wedge { bar_len } else { 0 });
    let (mut x1, mut rest) = split_at_mut(&mut rest, bar_len);
    let (mut x2, mut rest) = split_at_mut(&mut rest, bar_len);
    let (mut packed_dm3, mut rest) = split_at_mut(&mut rest, if wedge { bar_len } else { 0 });
    let (mut b, mut rest) = split_at_mut(&mut rest, 3 * nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, rows * width);
    let (mut b_bar, mut l2_bar) = split_at_mut(&mut rest, 3 * nn * width);

    let stream = gpu.stream();
    let raw = stream.raw();
    stream.zero(vector_bar)?;
    stream.zero(&mut d)?;
    stream.zero(&mut tilde_bar)?;
    stream.zero(&mut out_dm3)?;
    stream.zero(&mut no_consume)?;

    // The forward's once-a-vector part.
    let d_p = write_address(&mut d, stream);
    // SAFETY: the vector is n_det, D n_det n², over the one set for both
    // spins.
    launch_status("fb_ci_rdm_gather_d", || unsafe {
        fb_ci_rdm_gather_d(
            raw,
            false,
            n32,
            m32,
            m32,
            links,
            per_set,
            links,
            per_set,
            std::ptr::null(),
            0,
            n_det32,
            vector.as_ptr().on(stream),
            d_p,
        )
    })?;
    let (phi_p, plus_p) = (
        write_address(&mut phi, stream),
        write_address(&mut plus, stream),
    );
    // SAFETY: D and Φ n_det n², Φ⁺ n_det T, apart.
    launch_status("fb_fused_phi", || unsafe {
        fb_fused_phi(raw, n32, n_det32, d.as_ptr().on(stream), phi_p, plus_p)
    })?;
    let pairs_p = write_address(&mut pairs_m, stream);
    // SAFETY: eri n⁴, the pairs T².
    launch_status("fb_fused_eri_pairs", || unsafe {
        fb_fused_eri_pairs(raw, n32, eri.as_ptr().on(stream), pairs_p)
    })?;
    let index_p = write_address(index, stream);
    // SAFETY: the index m n² int32, the links m per words.
    launch_status("fb_fused_pair_index", || unsafe {
        fb_fused_pair_index(raw, n32, m32, links, per_set, index_p)
    })?;
    gpu.gemm(
        OP_N, OP_T, t32, n_det32, t32, 1.0, &pairs_m, t32, &plus, n_det32, 0.0, &mut tilde, t32,
    )?;
    // D's buffer holds Φ̄ from here.
    stream.zero(&mut d)?;

    // Out̄ from the bars.
    if wedge {
        rebuild_adjoint(card, &bars[1], &mut x1, &mut fdm2_ca_bar)?;
        rebuild_adjoint(card, &bars[2], &mut x2, &mut fdm2_ac_bar)?;
    } else {
        for (f3_bar, raw_bar, fdm2_bar) in [
            (&bars[1], &mut x1, &mut fdm2_ca_bar),
            (&bars[2], &mut x2, &mut fdm2_ac_bar),
        ] {
            let (raw_p, fdm2_p) = (
                write_address(raw_bar, stream),
                write_address(fdm2_bar, stream),
            );
            // SAFETY: f3_bar and raw_bar n⁶, fdm2_bar n⁴, all apart.
            launch_status("fb_ci_rdm3_wedge_adjoint", || unsafe {
                fb_ci_rdm3_wedge_adjoint(raw, n32, f3_bar.as_ptr().on(stream), raw_p, fdm2_p)
            })?;
        }
    }
    let whole_p = write_address(&mut dm3_whole_bar, stream);
    // SAFETY: eri and the fdm2 bars n⁴, dm3_bar and the whole bar n⁶, apart.
    launch_status("fb_ci_rdm3_fdm2_adjoint", || unsafe {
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
    let first = if wedge {
        rebuild_adjoint(card, &dm3_whole_bar, &mut x0, &mut dm2_bar)?;
        dm2_adjoint(card, &dm2_bar, &mut x0)?;
        x0.as_ptr().on(stream)
    } else {
        dm3_whole_bar.as_ptr().on(stream)
    };
    let out_bar_p = write_address(&mut out_bar, stream);
    // SAFETY: the three bars n⁶ or n² P each, Out̄ 3 n² rows, apart.
    launch_status("fb_adjoint_combined_scatter_adjoint", || unsafe {
        fb_adjoint_combined_scatter_adjoint(
            raw,
            n32,
            3,
            wedge,
            first,
            x1.as_ptr().on(stream),
            x2.as_ptr().on(stream),
            out_bar_p,
        )
    })?;

    let (y, tilde_bar_p, phi_bar_p) = (
        write_address(vector_bar, stream),
        write_address(&mut tilde_bar, stream),
        write_address(&mut d, stream),
    );
    let mut tiles = 0;
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let (begin32, c32) = (begin as i32, count as i32);
        let mut bt = part_mut(&mut b, 0, count * 3 * nn);
        let mut lt = part_mut(&mut l2, 0, count * rows);
        let mut b_bar_t = part_mut(&mut b_bar, 0, count * 3 * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * rows);
        let b_p = write_address(&mut bt, stream);
        // SAFETY: B count 3 n², Φ̃ n_det T, the vector n_det; the columns
        // end within the vector's or the triangle's.
        launch_status("combined_gather_b", || unsafe {
            combined_gather_b(
                raw,
                n32,
                m32,
                links,
                per_set,
                begin32,
                c32,
                fold.is_some(),
                true,
                vector.as_ptr().on(stream),
                tilde.as_ptr().on(stream),
                b_p,
            )
        })?;
        let l2_p = write_address(&mut lt, stream);
        // SAFETY: L2 count rows, Φ n_det n², the index m n².
        launch_status("combined_gather_l2", || unsafe {
            combined_gather_l2(
                raw,
                n32,
                m32,
                links,
                per_set,
                index.as_ptr().on(stream),
                begin32,
                c32,
                std::ptr::null(),
                fold.is_some(),
                wedge,
                phi.as_ptr().on(stream),
                l2_p,
            )
        })?;
        // Column-major: B is 3 n² × count, L2 rows × count, Out 3 n² × rows.
        // dm3's block of Out, resummed: its first n² rows of B.
        gpu.gemm(
            OP_N,
            OP_T,
            nn32,
            rows32,
            c32,
            1.0,
            &bt,
            nn3,
            &lt,
            rows32,
            1.0,
            &mut out_dm3,
            nn32,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            nn3,
            c32,
            rows32,
            1.0,
            &out_bar,
            nn3,
            &lt,
            rows32,
            0.0,
            &mut b_bar_t,
            nn3,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            rows32,
            c32,
            nn3,
            1.0,
            &out_bar,
            nn3,
            &bt,
            nn3,
            0.0,
            &mut l2_bar_t,
            rows32,
        )?;
        // SAFETY: B̄ count 3 n², the vector's bar n_det, Φ̃̄ n_det T, apart;
        // atomics alone.
        launch_status("fb_adjoint_combined_gather_b_adjoint", || unsafe {
            fb_adjoint_combined_gather_b_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                begin32,
                c32,
                fold.is_some(),
                true,
                b_bar_t.as_ptr().on(stream),
                y,
                tilde_bar_p,
            )
        })?;
        // SAFETY: L2̄ count rows, Φ̄ n_det n², apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_l2_adjoint", || unsafe {
            fb_adjoint_combined_gather_l2_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                begin32,
                c32,
                fold.is_some(),
                wedge,
                l2_bar_t.as_ptr().on(stream),
                phi_bar_p,
            )
        })?;
        tiles += 1;
    }

    // Back through Φ̃, Φ and D: the pairs' bar, then Φ⁺̄ in Φ̃'s buffer and
    // D̄ in Φ's.
    gpu.gemm(
        OP_N,
        OP_N,
        t32,
        t32,
        n_det32,
        1.0,
        &tilde_bar,
        t32,
        &plus,
        n_det32,
        0.0,
        &mut pairs_bar,
        t32,
    )?;
    gpu.gemm(
        OP_T, OP_N, n_det32, t32, t32, 1.0, &tilde_bar, t32, &pairs_m, t32, 0.0, &mut tilde,
        n_det32,
    )?;
    let d_bar_p = write_address(&mut phi, stream);
    // SAFETY: Φ̄ (D's buffer) and D̄ (Φ's) n_det n², Φ⁺̄ n_det T, apart.
    launch_status("fb_adjoint_combined_phi_adjoint", || unsafe {
        fb_adjoint_combined_phi_adjoint(
            raw,
            n32,
            n_det32,
            d.as_ptr().on(stream),
            tilde.as_ptr().on(stream),
            d_bar_p,
        )
    })?;
    // SAFETY: D̄ n_det n², the vector's bar n_det, apart.
    launch_status("fb_adjoint_combined_gather_d_adjoint", || unsafe {
        fb_adjoint_combined_gather_d_adjoint(
            raw,
            n32,
            m32,
            m32,
            links,
            per_set,
            links,
            per_set,
            phi.as_ptr().on(stream),
            y,
        )
    })?;
    if let Some(sigma) = fold {
        mirror(card, sigma, vector_bar)?;
    }

    // dm3 from the resummed block, then the integrals' bar.
    let into = if wedge {
        write_address(&mut packed_dm3, stream)
    } else {
        write_address(&mut dm3, stream)
    };
    // SAFETY: Out's dm3 block n² × rows, the target n⁶ or n² P, apart.
    launch_status("combined_scatter", || unsafe {
        combined_scatter(
            raw,
            n32,
            1,
            wedge,
            out_dm3.as_ptr().on(stream),
            into,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    })?;
    if wedge {
        unpack_dm3(card, &packed_dm3, &mut dm2, &mut dm3)?;
    }
    let eri_bar_p = write_address(eri_bar, stream);
    // SAFETY: dm3 n⁶, the fdm2 and the zero consume bars n⁴, eri_bar n⁴.
    launch_status("fb_ci_rdm3_eri_adjoint", || unsafe {
        fb_ci_rdm3_eri_adjoint(
            raw,
            n32,
            dm3.as_ptr().on(stream),
            fdm2_ca_bar.as_ptr().on(stream),
            fdm2_ac_bar.as_ptr().on(stream),
            no_consume.as_ptr().on(stream),
            eri_bar_p,
        )
    })?;
    // SAFETY: the pairs' bar T², eri_bar n⁴, apart.
    launch_status("fb_adjoint_combined_eri_pairs_adjoint", || unsafe {
        fb_adjoint_combined_eri_pairs_adjoint(raw, n32, pairs_bar.as_ptr().on(stream), eri_bar_p)
    })?;
    Ok(tiles)
}

/// Check (b) of the transposes lever 3 adds over `combined.cu`'s forwards
/// (#4410, #4411), `which` 0 to 4, on random x and y at the card's size,
/// the fold's triangle and the 512 MiB tile's width: the one-hop B's with
/// W (`rdm3_adjoint`'s) and without (`trans_rdm3_adjoint`'s R) against
/// `combined_gather_b`, L2's over the wedge's rows against
/// `combined_gather_l2`, and Out̄'s against `combined_scatter` with three
/// blocks and with one, under the wedge.
fn combined_transpose_test(card: &Card<'_>, which: usize) -> Result<bool> {
    let raw = card.gpu.stream().raw();
    let set = card.strings;
    let n = set.n_orbitals();
    let (nn, t, n_det, m) = (n * n, pairs(n), card.n_det(), set.strings().len());
    let rows = wedge_rows(n);
    let (links, per_set) = (set.replacements().as_ptr().on(card.gpu.stream()), per(set));
    let (n32, m32) = (n as i32, m as i32);
    let norm = |v: &[f64]| dot(v, v).sqrt();
    let seed = 0x4411_0000 + 16 * n as u64 + which as u64;
    let cols = columns(card, Some(1.0));
    let width = lever3_width(n, cols);
    let begin = (cols / 3).min(cols - width);
    let (b32, w32) = (begin as i32, width as i32);
    if which <= 1 {
        let with_w = which == 0;
        let row = if with_w { 3 * nn } else { nn };
        let (cx, tilde_x, b_bar) = (
            draws(n_det, seed),
            draws(if with_w { n_det * t } else { 1 }, seed + 1),
            draws(width * row, seed + 2),
        );
        let (cxd, tilde_xd, b_bar_d) =
            (card.upload(&cx), card.upload(&tilde_x), card.upload(&b_bar));
        let mut b = card.zeros(width * row);
        let b_p = write_address(&mut b, card.gpu.stream());
        // SAFETY: B width rows, Φ̃ n_det T (read with W alone), c n_det; the
        // columns end within the triangle.
        launch_status("combined_gather_b", || unsafe {
            combined_gather_b(
                raw,
                n32,
                m32,
                links,
                per_set,
                b32,
                w32,
                true,
                with_w,
                cxd.as_ptr().on(card.gpu.stream()),
                tilde_xd.as_ptr().on(card.gpu.stream()),
                b_p,
            )
        })?;
        let (mut c_bar, mut tilde_bar) = (card.zeros(n_det), card.zeros(tilde_x.len()));
        let (c_bar_p, tilde_bar_p) = (
            write_address(&mut c_bar, card.gpu.stream()),
            write_address(&mut tilde_bar, card.gpu.stream()),
        );
        // SAFETY: B̄ width rows, c̄ n_det, Φ̃̄ n_det T, apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_b_adjoint", || unsafe {
            fb_adjoint_combined_gather_b_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                b32,
                w32,
                true,
                with_w,
                b_bar_d.as_ptr().on(card.gpu.stream()),
                c_bar_p,
                tilde_bar_p,
            )
        })?;
        let (bv, c_bar, tilde_bar) = (
            card.download(&b),
            card.download(&c_bar),
            card.download(&tilde_bar),
        );
        let rhs = dot(&cx, &c_bar)
            + if with_w {
                dot(&tilde_x, &tilde_bar)
            } else {
                0.0
            };
        return Ok(transpose_check(
            &format!(
                "CAS({n},{n}) combined gather_b, folded, {}, {width} columns",
                if with_w { "with W" } else { "R alone" }
            ),
            (dot(&bv, &b_bar), rhs),
            norm(&bv) * norm(&b_bar),
        ));
    }
    if which == 2 {
        let (phi_x, l2_bar) = (draws(n_det * nn, seed), draws(width * rows, seed + 1));
        let (phi_xd, l2_bar_d) = (card.upload(&phi_x), card.upload(&l2_bar));
        let mut index = card.budget.device::<i32>(0, m * nn);
        let index_p = write_address(&mut index, card.gpu.stream());
        // SAFETY: the index m n² int32, the links m per words.
        launch_status("fb_fused_pair_index", || unsafe {
            fb_fused_pair_index(raw, n32, m32, links, per_set, index_p)
        })?;
        let mut l2 = card.zeros(width * rows);
        let l2_p = write_address(&mut l2, card.gpu.stream());
        // SAFETY: L2 width P, Φ n_det n², the index m n².
        launch_status("combined_gather_l2", || unsafe {
            combined_gather_l2(
                raw,
                n32,
                m32,
                links,
                per_set,
                index.as_ptr().on(card.gpu.stream()),
                b32,
                w32,
                std::ptr::null(),
                true,
                true,
                phi_xd.as_ptr().on(card.gpu.stream()),
                l2_p,
            )
        })?;
        let mut phi_bar = card.zeros(n_det * nn);
        let phi_bar_p = write_address(&mut phi_bar, card.gpu.stream());
        // SAFETY: L2̄ width P, Φ̄ n_det n², apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_l2_adjoint", || unsafe {
            fb_adjoint_combined_gather_l2_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                b32,
                w32,
                true,
                true,
                l2_bar_d.as_ptr().on(card.gpu.stream()),
                phi_bar_p,
            )
        })?;
        let (l2v, phi_bar) = (card.download(&l2), card.download(&phi_bar));
        return Ok(transpose_check(
            &format!("CAS({n},{n}) combined gather_l2, folded, the wedge's rows, {width} columns"),
            (dot(&l2v, &l2_bar), dot(&phi_x, &phi_bar)),
            norm(&l2v) * norm(&l2_bar),
        ));
    }
    // The scatter: x = Out (blocks n² × P), y = the packed bars.
    let blocks: usize = if which == 3 { 3 } else { 1 };
    let packed = nn * rows;
    let (out_x, bars) = (
        draws(blocks * nn * rows, seed),
        (0..blocks)
            .map(|i| draws(packed, seed + 1 + i as u64))
            .collect::<Vec<_>>(),
    );
    let out_d = card.upload(&out_x);
    let bars_d: Vec<_> = bars.iter().map(|b| card.upload(b)).collect();
    let mut xs: Vec<_> = (0..blocks).map(|_| card.zeros(packed)).collect();
    let ptrs: Vec<*mut f64> = xs
        .iter_mut()
        .map(|x| write_address(x, card.gpu.stream()))
        .collect();
    let at = |i: usize| ptrs.get(i).copied().unwrap_or(std::ptr::null_mut());
    // SAFETY: Out blocks n² P, each target n² P, apart.
    launch_status("combined_scatter", || unsafe {
        combined_scatter(
            raw,
            n32,
            blocks as i32,
            true,
            out_d.as_ptr().on(card.gpu.stream()),
            at(0),
            at(1),
            at(2),
        )
    })?;
    let mut out_bar = card.zeros(blocks * nn * rows);
    let out_bar_p = write_address(&mut out_bar, card.gpu.stream());
    let bar_at = |i: usize| {
        bars_d
            .get(i)
            .map_or(std::ptr::null(), |b| b.as_ptr().on(card.gpu.stream()))
    };
    // SAFETY: the bars n² P each, Out̄ blocks n² P, apart.
    launch_status("fb_adjoint_combined_scatter_adjoint", || unsafe {
        fb_adjoint_combined_scatter_adjoint(
            raw,
            n32,
            blocks as i32,
            true,
            bar_at(0),
            bar_at(1),
            bar_at(2),
            out_bar_p,
        )
    })?;
    let xv: Vec<Vec<f64>> = xs.iter().map(|x| card.download(x)).collect();
    let out_bar = card.download(&out_bar);
    let lhs: f64 = xv.iter().zip(&bars).map(|(x, b)| dot(x, b)).sum();
    let fx = xv.iter().map(|x| dot(x, x)).sum::<f64>().sqrt();
    let fy = bars.iter().map(|b| dot(b, b)).sum::<f64>().sqrt();
    Ok(transpose_check(
        &format!("CAS({n},{n}) combined scatter, {blocks} block(s), the wedge's rows"),
        (lhs, dot(&out_x, &out_bar)),
        fx * fy,
    ))
}

/// One timed `rdm3_adjoint` call with the levers `(fold, wedge, phi)`, at
/// the adjoints' 512 MiB tile of its own scratch: its tiles and seconds.
fn call_adjoint(
    card: &Card<'_>,
    (fold, wedge, phi): (Option<f64>, bool, bool),
    (c, e, bars): (&DeviceBuf<f64>, &DeviceBuf<f64>, &[DeviceBuf<f64>; 3]),
    c_bar: &mut DeviceBuf<f64>,
    e_bar: &mut DeviceBuf<f64>,
) -> Result<(usize, f64)> {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    if phi {
        let n_det = card.n_det();
        let len = tiled(cols, ADJOINT_TILE_BYTES, |w| {
            phi_scratch_len(n, n_det, w, wedge)
        });
        let mut scratch = card.zeros(len);
        let mut index = card.budget.device::<i32>(0, card.set.count() * n * n);
        return card.timed(|| {
            rdm3_adjoint_phi(
                card,
                (fold, wedge),
                c,
                e,
                bars,
                (c_bar, e_bar),
                &mut index,
                &mut scratch,
            )
        });
    }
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

/// The doubles of scratch lever 3's `trans_rdm3_adjoint` takes at a tile
/// of `width` columns over `n_det` determinants: the bra's Φ, D (then Φ̄)
/// and Φ⁺ (`fb_fused_phi` writes it; nothing reads it), Out̄ (`n² × rows`),
/// dm3's Y bar (`n⁴`) and with the wedge its packed bar (`n² P`); a
/// column's R, L2 and their bars, `2 (n² + rows)`.
fn trans_phi_scratch_len(n: usize, n_det: usize, width: usize, wedge: bool) -> usize {
    let (nn, n4, t) = (n * n, n.pow(4), pairs(n));
    let rows = out_rows(n, wedge);
    let packed = if wedge { nn * wedge_rows(n) } else { 0 };
    2 * n_det * nn + n_det * t + nn * rows + n4 + packed + width * 2 * (nn + rows)
}

/// `trans_rdm3_adjoint` with lever 3's one-hop gathers: R by one hop from
/// the ket (`combined_gather_b` without W) and L2 by one hop from the
/// bra's Φ (`combined_gather_l2`), the forward's one gemm a tile
/// `Out += R L2ᵀ` backwards as two, `R̄ = Out̄ L2` and `L2̄ = Out̄ᵀ R`; no
/// Φ̃, since the transition has no W. The triangle's columns with `fold`
/// and L2's wedge rows alone with `wedge`. Once, first: the bra's D, Φ and
/// the pair index, and Out̄ from `dm3_bar` (with the wedge, back through
/// the rebuild and the dm2 trace onto the packed bar first). Per tile: R̄
/// onto `ket_bar` (`fb_adjoint_combined_gather_b_adjoint` without W) and
/// L2̄ onto Φ̄. After the last tile, D̄ from Φ̄ alone (Φ⁺̄ is zero) onto
/// `bra_bar`, and the fold's mirror on both bars.
fn trans_rdm3_adjoint_phi(
    card: &Card<'_>,
    (fold, wedge): (Option<f64>, bool),
    (bra, ket): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    dm3_bar: &DeviceBuf<f64>,
    (bra_bar, ket_bar): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    index: &mut DeviceBuf<i32>,
    scratch: &mut DeviceBuf<f64>,
) -> Result<usize> {
    let gpu = card.gpu;
    let set = card.strings;
    let n = set.n_orbitals();
    let (nn, n4, t) = (n * n, n.pow(4), pairs(n));
    let (n_det, m) = (card.n_det(), set.strings().len());
    let rows = out_rows(n, wedge);
    let cols = columns(card, fold);
    let (links, per_set) = (set.replacements().as_ptr().on(card.gpu.stream()), per(set));
    let (n32, m32, n_det32) = (n as i32, m as i32, n_det as i32);
    let (nn32, rows32) = (nn as i32, rows as i32);
    let fixed = trans_phi_scratch_len(n, n_det, 0, wedge);
    let width = ((scratch.len() - fixed) / (trans_phi_scratch_len(n, n_det, 1, wedge) - fixed))
        .min(cols)
        .min(i32::MAX as usize / rows);
    let (mut phi, mut rest) = split_at_mut(scratch, n_det * nn);
    let (mut d, mut rest) = split_at_mut(&mut rest, n_det * nn);
    let (mut plus, mut rest) = split_at_mut(&mut rest, n_det * t);
    let (mut out_bar, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut packed_bar, mut rest) =
        split_at_mut(&mut rest, if wedge { nn * wedge_rows(n) } else { 0 });
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, rows * width);
    let (mut r_bar, mut l2_bar) = split_at_mut(&mut rest, nn * width);

    let stream = gpu.stream();
    let raw = stream.raw();
    stream.zero(bra_bar)?;
    stream.zero(ket_bar)?;
    stream.zero(&mut d)?;
    let d_p = write_address(&mut d, stream);
    // SAFETY: the bra is n_det, D n_det n², over the one set for both spins.
    launch_status("fb_ci_rdm_gather_d", || unsafe {
        fb_ci_rdm_gather_d(
            raw,
            false,
            n32,
            m32,
            m32,
            links,
            per_set,
            links,
            per_set,
            std::ptr::null(),
            0,
            n_det32,
            bra.as_ptr().on(stream),
            d_p,
        )
    })?;
    let (phi_p, plus_p) = (
        write_address(&mut phi, stream),
        write_address(&mut plus, stream),
    );
    // SAFETY: D and Φ n_det n², Φ⁺ n_det T, apart.
    launch_status("fb_fused_phi", || unsafe {
        fb_fused_phi(raw, n32, n_det32, d.as_ptr().on(stream), phi_p, plus_p)
    })?;
    let index_p = write_address(index, stream);
    // SAFETY: the index m n² int32, the links m per words.
    launch_status("fb_fused_pair_index", || unsafe {
        fb_fused_pair_index(raw, n32, m32, links, per_set, index_p)
    })?;
    // D's buffer holds Φ̄ from here.
    stream.zero(&mut d)?;
    let first = if wedge {
        rebuild_adjoint(card, dm3_bar, &mut packed_bar, &mut dm2_bar)?;
        dm2_adjoint(card, &dm2_bar, &mut packed_bar)?;
        packed_bar.as_ptr().on(stream)
    } else {
        dm3_bar.as_ptr().on(stream)
    };
    let out_bar_p = write_address(&mut out_bar, stream);
    // SAFETY: the bar n⁶ or n² P, Out̄ n² rows, apart; one block.
    launch_status("fb_adjoint_combined_scatter_adjoint", || unsafe {
        fb_adjoint_combined_scatter_adjoint(
            raw,
            n32,
            1,
            wedge,
            first,
            std::ptr::null(),
            std::ptr::null(),
            out_bar_p,
        )
    })?;

    let (bra_y, ket_y, phi_bar_p) = (
        write_address(bra_bar, stream),
        write_address(ket_bar, stream),
        write_address(&mut d, stream),
    );
    let mut tiles = 0;
    for begin in (0..cols).step_by(width) {
        let count = width.min(cols - begin);
        let (begin32, c32) = (begin as i32, count as i32);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut lt = part_mut(&mut l2, 0, count * rows);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * rows);
        let r_p = write_address(&mut rt, stream);
        // SAFETY: R count n², the ket n_det; no W, so no Φ̃ is read.
        launch_status("combined_gather_b", || unsafe {
            combined_gather_b(
                raw,
                n32,
                m32,
                links,
                per_set,
                begin32,
                c32,
                fold.is_some(),
                false,
                ket.as_ptr().on(stream),
                std::ptr::null(),
                r_p,
            )
        })?;
        let l2_p = write_address(&mut lt, stream);
        // SAFETY: L2 count rows, the bra's Φ n_det n², the index m n².
        launch_status("combined_gather_l2", || unsafe {
            combined_gather_l2(
                raw,
                n32,
                m32,
                links,
                per_set,
                index.as_ptr().on(stream),
                begin32,
                c32,
                std::ptr::null(),
                fold.is_some(),
                wedge,
                phi.as_ptr().on(stream),
                l2_p,
            )
        })?;
        // Column-major: R n² × count, L2 rows × count, Out n² × rows.
        gpu.gemm(
            OP_N,
            OP_N,
            nn32,
            c32,
            rows32,
            1.0,
            &out_bar,
            nn32,
            &lt,
            rows32,
            0.0,
            &mut r_bar_t,
            nn32,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            rows32,
            c32,
            nn32,
            1.0,
            &out_bar,
            nn32,
            &rt,
            nn32,
            0.0,
            &mut l2_bar_t,
            rows32,
        )?;
        // SAFETY: R̄ count n², the ket's bar n_det, apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_b_adjoint", || unsafe {
            fb_adjoint_combined_gather_b_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                begin32,
                c32,
                fold.is_some(),
                false,
                r_bar_t.as_ptr().on(stream),
                ket_y,
                std::ptr::null_mut(),
            )
        })?;
        // SAFETY: L2̄ count rows, Φ̄ n_det n², apart; atomics alone.
        launch_status("fb_adjoint_combined_gather_l2_adjoint", || unsafe {
            fb_adjoint_combined_gather_l2_adjoint(
                raw,
                n32,
                m32,
                m32,
                links,
                per_set,
                links,
                per_set,
                begin32,
                c32,
                fold.is_some(),
                wedge,
                l2_bar_t.as_ptr().on(stream),
                phi_bar_p,
            )
        })?;
        tiles += 1;
    }
    let d_bar_p = write_address(&mut phi, stream);
    // SAFETY: Φ̄ (D's buffer) and D̄ (Φ's) n_det n², apart; no Φ⁺̄.
    launch_status("fb_adjoint_combined_phi_adjoint", || unsafe {
        fb_adjoint_combined_phi_adjoint(
            raw,
            n32,
            n_det32,
            d.as_ptr().on(stream),
            std::ptr::null(),
            d_bar_p,
        )
    })?;
    // SAFETY: D̄ n_det n², the bra's bar n_det, apart.
    launch_status("fb_adjoint_combined_gather_d_adjoint", || unsafe {
        fb_adjoint_combined_gather_d_adjoint(
            raw,
            n32,
            m32,
            m32,
            links,
            per_set,
            links,
            per_set,
            phi.as_ptr().on(stream),
            bra_y,
        )
    })?;
    if let Some(sigma) = fold {
        mirror(card, sigma, bra_bar)?;
        mirror(card, sigma, ket_bar)?;
    }
    Ok(tiles)
}

/// One timed `trans_rdm3_adjoint` call with the levers `(fold, wedge,
/// phi)`, as [`call_adjoint`].
fn call_trans(
    card: &Card<'_>,
    (fold, wedge, phi): (Option<f64>, bool, bool),
    (b, k, bar): (&DeviceBuf<f64>, &DeviceBuf<f64>, &DeviceBuf<f64>),
    b_bar: &mut DeviceBuf<f64>,
    k_bar: &mut DeviceBuf<f64>,
) -> Result<(usize, f64)> {
    let n = card.set.n_orbitals();
    let cols = columns(card, fold);
    if phi {
        let n_det = card.n_det();
        let len = tiled(cols, ADJOINT_TILE_BYTES, |w| {
            trans_phi_scratch_len(n, n_det, w, wedge)
        });
        let mut scratch = card.zeros(len);
        let mut index = card.budget.device::<i32>(0, card.set.count() * n * n);
        return card.timed(|| {
            trans_rdm3_adjoint_phi(
                card,
                (fold, wedge),
                (b, k),
                bar,
                (b_bar, k_bar),
                &mut index,
                &mut scratch,
            )
        });
    }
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

/// The rows `rdm3_adjoint` runs past the reference, `(name, fold, wedge,
/// phi)` with σ the vector's parity: at CAS(10,10) every lever on and each
/// switched off alone, for the marginal shares; above it the transposed
/// gather and the headline, every lever on.
fn adjoint_rows(n: usize, sigma: f64) -> Vec<(&'static str, Option<f64>, bool, bool)> {
    let s = Some(sigma);
    let mut rows = vec![("gather", None, false, false)];
    if n <= 10 {
        rows.extend([
            ("fold+wedge (lever 3 off)", s, true, false),
            ("wedge+phi (fold off)", None, true, true),
            ("fold+phi (wedge off)", s, false, true),
        ]);
    }
    rows.push(("fold+wedge+phi", s, true, true));
    rows
}

/// `bar` folded onto the eightfold symmetry of `(tu|vw)`: each element the
/// sum of its class's, the gradient along the class's one stored value.
fn fold_eightfold(n: usize, bar: &[f64]) -> Vec<f64> {
    let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
    let mut out = vec![0.0; bar.len()];
    for t in 0..n {
        for u in 0..n {
            for v in 0..n {
                for w in 0..n {
                    let mut class = [
                        at(t, u, v, w),
                        at(u, t, v, w),
                        at(t, u, w, v),
                        at(u, t, w, v),
                        at(v, w, t, u),
                        at(w, v, t, u),
                        at(v, w, u, t),
                        at(w, v, u, t),
                    ];
                    class.sort_unstable();
                    let mut sum = 0.0;
                    let mut last = usize::MAX;
                    for &k in &class {
                        if k != last {
                            sum += bar[k];
                            last = k;
                        }
                    }
                    out[at(t, u, v, w)] = sum;
                }
            }
        }
    }
    out
}

/// One case of `rdm3_adjoint` at CAS(n,n): the reference and each row, one
/// call each, each on a card of its own (at CAS(12,12) lever 3's Φ family
/// beside the reference's scratch would pass the harness ledger's cap);
/// false when a compare failed. Lever 3 reads `(tu|vw)` through its stored
/// pairs alone (`fb_fused_eri_pairs`), where `fb-ci`'s consume reads every
/// element, so its `eri_bar` is compared folded onto the eightfold
/// symmetry, both sides, as a caller with symmetric integrals reads it.
fn run_adjoint(n: usize, what: &str, vector: &[f64], inputs: &Inputs) -> Result<bool> {
    let host_bars = [&inputs.dm3_bar, &inputs.f3ca_bar, &inputs.f3ac_bar];
    let mut ok = true;
    let want = with_card(n, |card| -> Result<reference::Run> {
        let m = card.set.count();
        let n_det = card.n_det();
        println!("== {what} rdm3_adjoint, CAS({n},{n}), {n_det} determinants");
        let want = reference::rdm3_adjoint(
            card,
            vector,
            &inputs.eri,
            (host_bars[0], host_bars[1], host_bars[2]),
        )?;
        println!(
            "reference rdm3_adjoint: {:.1} ms; {}",
            want.seconds * 1e3,
            counts(card, (None, false, false), want.tiles, true)
        );
        assert!(parity(vector, m).is_some(), "a vector of one swap parity");
        Ok(want)
    })?;
    let m = fb_ci::strings::StringSet::new(n, n / 2)?.count();
    let sigma = parity(vector, m).expect("a vector of one swap parity");
    let eri_want = fold_eightfold(n, &want.outputs[1].1);
    for (row, fold, wedge, phi) in adjoint_rows(n, sigma) {
        let (c_bar, e_bar) = with_card(n, |card| -> Result<(Vec<f64>, Vec<f64>)> {
            let (c, e) = (card.upload(vector), card.upload(&inputs.eri));
            let bars = host_bars.map(|b| card.upload(b));
            let (mut c_bar, mut e_bar) = (card.zeros(card.n_det()), card.zeros(n.pow(4)));
            let (tiles, seconds) = call_adjoint(
                card,
                (fold, wedge, phi),
                (&c, &e, &bars),
                &mut c_bar,
                &mut e_bar,
            )?;
            println!(
                "{row} rdm3_adjoint: {:.1} ms; {}",
                seconds * 1e3,
                counts(card, (fold, wedge, phi), tiles, true)
            );
            Ok((card.download(&c_bar), card.download(&e_bar)))
        })?;
        ok &= compare(
            &format!("{what} {row} rdm3_adjoint vector_bar"),
            &c_bar,
            &want.outputs[0].1,
            BAR,
        );
        ok &= if phi {
            compare(
                &format!("{what} {row} rdm3_adjoint eri_bar (eightfold)"),
                &fold_eightfold(n, &e_bar),
                &eri_want,
                BAR,
            )
        } else {
            compare(
                &format!("{what} {row} rdm3_adjoint eri_bar"),
                &e_bar,
                &want.outputs[1].1,
                BAR,
            )
        };
    }
    Ok(ok)
}

/// One case of `trans_rdm3_adjoint` between `bra` and `ket` at CAS(n,n):
/// the reference and each row ([`adjoint_rows`]), one call each, each on a
/// card of its own; false when a compare failed.
fn run_trans(n: usize, what: &str, (bra, ket): (&[f64], &[f64]), inputs: &Inputs) -> Result<bool> {
    let want = with_card(n, |card| -> Result<reference::Run> {
        println!(
            "== {what} trans_rdm3_adjoint, CAS({n},{n}), {} determinants",
            card.n_det()
        );
        let want = reference::trans_rdm3_adjoint(card, bra, ket, &inputs.dm3_bar)?;
        println!(
            "reference trans_rdm3_adjoint: {:.1} ms; {}",
            want.seconds * 1e3,
            counts(card, (None, false, false), want.tiles, false)
        );
        Ok(want)
    })?;
    let m = fb_ci::strings::StringSet::new(n, n / 2)?.count();
    let sigma = parity(bra, m).filter(|&s| parity(ket, m) == Some(s));
    let sigma = sigma.expect("a bra and a ket of one swap parity");
    let mut ok = true;
    for (row, fold, wedge, phi) in adjoint_rows(n, sigma) {
        let (b_bar, k_bar) = with_card(n, |card| -> Result<(Vec<f64>, Vec<f64>)> {
            let (b, k, bar) = (
                card.upload(bra),
                card.upload(ket),
                card.upload(&inputs.dm3_bar),
            );
            let (mut b_bar, mut k_bar) = (card.zeros(card.n_det()), card.zeros(card.n_det()));
            let (tiles, seconds) = call_trans(
                card,
                (fold, wedge, phi),
                (&b, &k, &bar),
                &mut b_bar,
                &mut k_bar,
            )?;
            println!(
                "{row} trans_rdm3_adjoint: {:.1} ms; {}",
                seconds * 1e3,
                counts(card, (fold, wedge, phi), tiles, false)
            );
            Ok((card.download(&b_bar), card.download(&k_bar)))
        })?;
        for (got, (name, w)) in [&b_bar, &k_bar].into_iter().zip(&want.outputs) {
            let tag = format!("{what} {row} trans_rdm3_adjoint {name}");
            ok &= compare(&tag, got, w, BAR);
        }
    }
    Ok(ok)
}

fn main() {
    let (mut sizes, mut reals) = (Vec::new(), Vec::new());
    let (mut first, mut dot, mut lever3, mut adjoint_only) = (false, false, false, false);
    let mut lever3_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            "--first" => first = true,
            "--dot" => dot = true,
            "--lever3" => lever3 = true,
            "--lever3-only" => {
                lever3 = true;
                lever3_only = true;
            }
            "--adjoint-only" => adjoint_only = true,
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
            if !lever3 {
                let run = reference::rdm3_adjoint(card, &inputs.even, &inputs.eri, bars)?;
                println!(
                    "first: reference rdm3_adjoint CAS({n},{n}): {:.1} s, {} tiles",
                    run.seconds, run.tiles
                );
                return Ok(());
            }
            // With --lever3, one call of every lever on instead.
            let (c, e) = (card.upload(&inputs.even), card.upload(&inputs.eri));
            let bars_d = [bars.0, bars.1, bars.2].map(|b| card.upload(b));
            let (mut c_bar, mut e_bar) = (card.zeros(card.n_det()), card.zeros(n.pow(4)));
            let (tiles, seconds) = call_adjoint(
                card,
                (Some(1.0), true, true),
                (&c, &e, &bars_d),
                &mut c_bar,
                &mut e_bar,
            )?;
            println!(
                "first: fold+wedge+phi rdm3_adjoint CAS({n},{n}): {seconds:.1} s, {tiles} tiles"
            );
            Ok(())
        })
        .unwrap_or_else(|e| panic!("CAS({n},{n}): {e}"));
        if !lever3 {
            return;
        }
        // The transition on a card of its own: beside the first call's Φ
        // family it would pass the harness ledger's cap.
        with_card(n, |card| -> Result<()> {
            let (b, k, bar) = (
                card.upload(&inputs.even),
                card.upload(&inputs.ket),
                card.upload(&inputs.dm3_bar),
            );
            let (mut b_bar, mut k_bar) = (card.zeros(card.n_det()), card.zeros(card.n_det()));
            let (tiles, seconds) = call_trans(
                card,
                (Some(1.0), true, true),
                (&b, &k, &bar),
                &mut b_bar,
                &mut k_bar,
            )?;
            println!(
                "first: fold+wedge+phi trans_rdm3_adjoint CAS({n},{n}): {seconds:.1} s, {tiles} tiles"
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
    if lever3 {
        for &n in &sizes {
            // One card a transpose: at CAS(12,12) each moves ~1 GB through
            // the ledger, which counts freed bytes against its cap.
            let phi = std::cell::Cell::new((0.0, 0.0));
            for which in 0..6 {
                ok &= on_card(n, "lever 3's transposes", &|card| {
                    lever3_transpose_test(card, which, &phi)
                });
            }
            for which in 0..5 {
                ok &= on_card(n, "lever 3's combined transposes", &|card| {
                    combined_transpose_test(card, which)
                });
            }
        }
        if lever3_only {
            println!(
                "adjoint_combined: {}",
                if ok { "all checks ok" } else { "FAIL" }
            );
            std::process::exit(i32::from(!ok));
        }
    }
    for &n in &sizes {
        let inputs = random_inputs(n);
        if dot {
            ok &= on_card(n, "the wedge's transposes", &wedge_transpose_test);
        }
        // The end-to-end dot test at CAS(10,10) alone: at CAS(12,12) its
        // eight forward builds hold the shared card ~10 minutes, and #4240
        // and #4408 ran it there.
        if dot && n <= 10 {
            ok &= dot_test(&inputs).unwrap_or_else(|e| panic!("the dot test: {e}"));
        }
        let pair = (inputs.even.as_slice(), inputs.ket.as_slice());
        ok &= run_adjoint(n, "random even", &inputs.even, &inputs)
            .unwrap_or_else(|e| panic!("random even: {e}"));
        if !adjoint_only {
            ok &= run_trans(n, "random even", pair, &inputs)
                .unwrap_or_else(|e| panic!("random even: {e}"));
        }
        if n == 10 {
            ok &= run_adjoint(n, "random odd", &inputs.odd, &inputs)
                .unwrap_or_else(|e| panic!("random odd: {e}"));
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
            ok &= run_adjoint(n, &what, c, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
        }
        // The transition once a file: roots 0 and 1, or root 0 and the
        // random ket.
        let ket = roots.get(1).unwrap_or(&inputs.ket);
        let what = if roots.len() > 1 {
            format!("{} roots 0 → 1", path.display())
        } else {
            format!("{} root 0 → the random ket", path.display())
        };
        if !adjoint_only {
            ok &= run_trans(n, &what, (&roots[0], ket), &inputs)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
        }
    }
    println!(
        "adjoint_combined: {}",
        if ok { "all checks ok" } else { "FAIL" }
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
