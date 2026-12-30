//! The one-hop adjoint's body, which [`rdm3_adjoint`](super::rdm3_adjoint)
//! and [`trans_rdm3_f3_adjoint`](super::trans_rdm3_f3_adjoint) share: its
//! driver, which carves the scratch, and its stages in the order they run.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::transpose;

use super::walk::{Bars, Pair, VectorBars, Walk};
use super::{Parity, index_len, rdm3_adjoint_scratch_len};
use crate::launch::rdm as launch;
use crate::launch::rdm::wedge_rows;

/// The scratch's regions, in its layout's order
/// ([`rdm3_adjoint_scratch_len`]); several change owner through the adjoint,
/// as each stage says.
struct Regions<'s> {
    /// The consume's copy of `(tu|vw)`; a transition's integrals transposed
    /// before that, and its integrals' bar's first term after.
    consume: PartMut<'s, f64>,
    /// The consume's bar; a transition's zero ca bar before it is written.
    consume_bar: PartMut<'s, f64>,
    /// The ca order's fdm2's bar.
    fdm2_ca_bar: PartMut<'s, f64>,
    /// The ac order's fdm2's bar.
    fdm2_ac_bar: PartMut<'s, f64>,
    /// dm2's bar; then the resummed dm2, and a transition's zero ca bar and
    /// its gemm's product.
    dm2_bar: PartMut<'s, f64>,
    /// dm1's bar; then the resummed dm1.
    dm1_bar: PartMut<'s, f64>,
    /// dm3's whole bar; then, in its front, dm3 summed again over the wedge.
    dm3_whole_bar: PartMut<'s, f64>,
    /// Out's bar; then the resummed dm3 rebuilt.
    out_bar: PartMut<'s, f64>,
    /// Φ, the bra's.
    phi: PartMut<'s, f64>,
    /// Φ̃, the ket's; then a transition's ket's Φ.
    tilde: PartMut<'s, f64>,
    /// Φ's bar.
    phi_bar: PartMut<'s, f64>,
    /// Φ̃'s bar.
    tilde_bar: PartMut<'s, f64>,
    /// The α set's pair index.
    alpha_index: PartMut<'s, f64>,
    /// The β set's pair index, unwritten over a fold.
    beta_index: PartMut<'s, f64>,
    /// The tile's B.
    b: PartMut<'s, f64>,
    /// The tile's L2.
    l2: PartMut<'s, f64>,
    /// The tile's B's bar.
    b_bar: PartMut<'s, f64>,
    /// The tile's L2's bar.
    l2_bar: PartMut<'s, f64>,
}

/// What the stages share beside the regions: the walk, the adjoint's two
/// switches and its BLAS dimensions.
#[derive(Clone, Copy)]
struct Stage<'a> {
    /// The walk over the columns.
    walk: Walk<'a>,
    /// Whether the bra has a bar of its own: the transition's adjoint, whose
    /// ca order's fdm2 reads dm3 as it stands.
    transition: bool,
    /// Whether dm3 is summed again over the tiles, the caller holding none.
    resum: bool,
    /// The widest tile, in columns.
    width: usize,
    /// n.
    n32: i32,
    /// n².
    nn32: i32,
    /// n³.
    n3_32: i32,
    /// The pair wedge's rows, P.
    rows32: i32,
    /// The columns walked.
    d32: i32,
}

impl<'a> Stage<'a> {
    /// The stages' share of an adjoint over `walk` at tiles of `width`.
    fn new(walk: &Walk<'a>, transition: bool, resum: bool, width: usize) -> Self {
        let (n, columns) = (walk.all.n, walk.all.count);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "rebuild_adjoint's and dm1_adjoint's contracts, before the first use: n is at most 16, so n³ is 4 096 and the wedge 32 896 rows, and the determinants fit an i32"
        )]
        let (n32, nn32, n3_32, rows32, d32) = (
            n as i32,
            (n * n) as i32,
            n.pow(3) as i32,
            wedge_rows(n) as i32,
            columns as i32,
        );
        Self {
            walk: *walk,
            transition,
            resum,
            width,
            n32,
            nn32,
            n3_32,
            rows32,
            d32,
        }
    }
}

/// The one-hop build run backwards, [`rdm3_adjoint`]'s with the f3 bars and
/// [`trans_rdm3_f3_adjoint`]'s whole: the ket's Φ̃, R and W and the bra's Φ
/// and L2, B̄ onto the ket's bar and L2̄ onto the bra's Φ's bar, which goes
/// onto the bra's bar or, when `onto` has none, onto the ket's with the
/// ket's own; each bar zeroed first and, over a fold, mirrored after the
/// last tile. With a bra's bar the ca order's fdm2 is the transition's,
/// which reads dm3 as it stands.
///
/// [`rdm3_adjoint`]: super::rdm3_adjoint
/// [`trans_rdm3_f3_adjoint`]: super::trans_rdm3_f3_adjoint
pub(super) fn one_hop_adjoint(
    walk: &Walk<'_>,
    pair: &Pair<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    eri: &impl DeviceSlice<f64>,
    bars: &Bars<'_, impl DeviceSlice<f64>>,
    mut onto: VectorBars<'_, '_>,
    eri_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let Walk {
        gpu, all, folded, ..
    } = *walk;
    let (n, columns) = (all.n, all.count);
    let (nn, n4, n6, rows) = (n * n, n.pow(4), n.pow(6), wedge_rows(n));
    let n_alpha = all.alpha.strings().len();
    let n_det = n_alpha * all.beta.strings().len();
    let walks = if folded { Parity::Even } else { Parity::None };
    let fixed = rdm3_adjoint_scratch_len(n, n_det, 0, walks, true);
    let per_det = rdm3_adjoint_scratch_len(n, n_det, 1, walks, true) - fixed;
    // The widest tile the scratch holds, at most every column, and narrow
    // enough that n² · width fits the BLAS's i32.
    let width = ((scratch.len() - fixed) / per_det)
        .min(columns)
        .min(i32::MAX as usize / nn);
    let (consume, mut rest) = split_at_mut(scratch, n4);
    let (consume_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (dm1_bar, mut rest) = split_at_mut(&mut rest, nn);
    let (dm3_whole_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (out_bar, mut rest) = split_at_mut(&mut rest, 3 * nn * rows);
    let (phi, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (tilde, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (phi_bar, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (tilde_bar, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut index, mut rest) = split_at_mut(&mut rest, index_len(n));
    let (b, mut rest) = split_at_mut(&mut rest, 3 * nn * width);
    let (l2, mut rest) = split_at_mut(&mut rest, rows * width);
    let (b_bar, l2_bar) = split_at_mut(&mut rest, 3 * nn * width);
    let (alpha_index, beta_index) = split_at_mut(&mut index, nn * n_alpha);
    let mut at = Regions {
        consume,
        consume_bar,
        fdm2_ca_bar,
        fdm2_ac_bar,
        dm2_bar,
        dm1_bar,
        dm3_whole_bar,
        out_bar,
        phi,
        tilde,
        phi_bar,
        tilde_bar,
        alpha_index,
        beta_index,
        b,
        l2,
        b_bar,
        l2_bar,
    };
    let stage = Stage::new(walk, onto.bra.is_some(), bars.built.is_none(), width);

    walk.zeroed(&mut onto)?;
    last_steps_adjoint(&stage, eri, bars, &mut at)?;
    walk.dm1_adjoint(pair, &at.dm1_bar, &mut onto)?;
    // dm3 summed again over the wedge, where the caller holds none, in
    // dm3's whole bar's region, which dm3's rebuild has read.
    if stage.resum {
        gpu.stream()
            .zero(&mut part_mut(&mut at.dm3_whole_bar, 0, nn * rows))?;
    }
    intermediates(&stage, pair, eri, &mut at)?;
    let tiles = tiles_adjoint(&stage, pair.ket, &mut at, &mut *onto.ket)?;
    phi_adjoint(&stage, pair.ket, &mut at, &mut onto)?;
    if stage.resum {
        resummed(&stage, pair.ket, &mut at)?;
    }
    integrals_bar(&stage, bars.built, &mut at, eri_bar)?;
    Ok(tiles)
}

/// The build's last steps, transposed first: each f3's rebuild onto its
/// rows of Out's bar and its fdm2's bar, the fdm2s onto dm3's whole bar,
/// dm3's rebuild onto Out's and dm2's, and dm2's trace onto Out's and
/// dm1's.
fn last_steps_adjoint(
    stage: &Stage<'_>,
    eri: &impl DeviceSlice<f64>,
    bars: &Bars<'_, impl DeviceSlice<f64>>,
    at: &mut Regions<'_>,
) -> Status {
    let Stage {
        walk, n32, n3_32, ..
    } = *stage;
    let (gpu, n) = (walk.gpu, walk.all.n);
    let nn = n * n;
    let electrons = walk.all.alpha.n_electrons() + walk.all.beta.n_electrons();
    launch::rebuild_adjoint(
        gpu,
        n,
        3,
        1,
        &bars.f3ca,
        &mut at.out_bar,
        &mut at.fdm2_ca_bar,
    )?;
    launch::rebuild_adjoint(
        gpu,
        n,
        3,
        2,
        &bars.f3ac,
        &mut at.out_bar,
        &mut at.fdm2_ac_bar,
    )?;
    if stage.transition {
        // The kernel takes the ac order beside a zero ca bar, the consume's
        // bar's region, which Φ̃'s transpose overwrites. The transition's ca
        // fdm2[ijk, l] = Σ_abc (ba|lc) dm3[ijk, cba] transposes to
        // dm3̄[ijk, cba] += Σ_l fdm2_cā[ijk, l] E[l, cba], E[lc, ba] = (ba|lc)
        // the integrals transposed as an n² × n² matrix, in the consume's
        // region until its copy: column-major, dm3̄ is n³ × n³, E n³ × n and
        // the bar n × n³.
        gpu.stream().zero(&mut at.consume_bar)?;
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            &at.consume_bar,
            &at.fdm2_ac_bar,
            bars.dm3,
            &mut at.dm3_whole_bar,
        )?;
        transpose(gpu, (nn, nn, 1), eri, &mut at.consume)?;
        gpu.gemm(
            OP_N,
            OP_N,
            n3_32,
            n3_32,
            n32,
            1.0,
            &at.consume,
            n3_32,
            &at.fdm2_ca_bar,
            n32,
            1.0,
            &mut at.dm3_whole_bar,
            n3_32,
        )?;
    } else {
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            &at.fdm2_ca_bar,
            &at.fdm2_ac_bar,
            bars.dm3,
            &mut at.dm3_whole_bar,
        )?;
    }
    launch::rebuild_adjoint(
        gpu,
        n,
        3,
        0,
        &at.dm3_whole_bar,
        &mut at.out_bar,
        &mut at.dm2_bar,
    )?;
    launch::traced_dm2_adjoint(
        gpu,
        n,
        electrons,
        3,
        &at.dm2_bar,
        &mut at.out_bar,
        &mut at.dm1_bar,
    )
}

/// Φ̃ = Φ consumeᵀ of the ket, then a transition's bra's Φ over the ket's,
/// and the pair indices, as the build makes them; Φ's and Φ̃'s bars zeroed.
fn intermediates(
    stage: &Stage<'_>,
    pair: &Pair<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    eri: &impl DeviceSlice<f64>,
    at: &mut Regions<'_>,
) -> Status {
    let Stage {
        walk, nn32, d32, ..
    } = *stage;
    let Walk {
        gpu, all, folded, ..
    } = walk;
    let (n, sets) = (all.n, (all.alpha, all.beta));
    launch::gather_phi(gpu, folded, n, sets, None, pair.ket, &mut at.phi)?;
    launch::consume_eri(gpu, n, eri, &mut at.consume)?;
    gpu.gemm(
        OP_T,
        OP_N,
        nn32,
        d32,
        nn32,
        1.0,
        &at.consume,
        nn32,
        &at.phi,
        nn32,
        0.0,
        &mut at.tilde,
        nn32,
    )?;
    if stage.transition {
        launch::gather_phi(gpu, folded, n, sets, None, pair.bra, &mut at.phi)?;
    }
    walk.pair_indices(&mut at.alpha_index, &mut at.beta_index)?;
    gpu.stream().zero(&mut at.phi_bar)?;
    gpu.stream().zero(&mut at.tilde_bar)
}

/// The β set's pair index, which over a fold is the α set's.
fn beta_index<'r>(
    walk: &Walk<'_>,
    alpha_index: &'r PartMut<'_, f64>,
    beta_index: &'r PartMut<'_, f64>,
) -> Part<'r, f64> {
    let len = walk.all.n * walk.all.n * walk.all.beta.strings().len();
    if walk.folded {
        part(alpha_index, 0, len)
    } else {
        part(beta_index, 0, len)
    }
}

/// Per tile, B and L2 by one hop, the digest's two transposed gemms,
/// `B̄ = Out̄ L2` and `L2̄ = Out̄ᵀ B`, and the gathers run backwards, B̄ onto
/// `ket_bar` and Φ̃'s bar and L2̄ onto Φ's; with the resum, dm3's own digest
/// first. Returns the number of tiles.
fn tiles_adjoint(
    stage: &Stage<'_>,
    ket: &impl DeviceSlice<f64>,
    at: &mut Regions<'_>,
    ket_bar: &mut PartMut<'_, f64>,
) -> Result<usize> {
    let Stage {
        walk,
        resum,
        width,
        nn32,
        rows32,
        ..
    } = *stage;
    let Walk {
        gpu, all, sigma, ..
    } = walk;
    let (n, columns) = (all.n, all.count);
    let (nn, rows) = (n * n, wedge_rows(n));
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let tile = launch::Span {
            begin,
            count,
            ..all
        };
        let index = launch::PairIndex {
            alpha: &at.alpha_index,
            beta: &beta_index(&walk, &at.alpha_index, &at.beta_index),
        };
        let mut bt = part_mut(&mut at.b, 0, count * 3 * nn);
        let mut l2t = part_mut(&mut at.l2, 0, count * rows);
        launch::gather_b(gpu, sigma, true, &tile, ket, &at.tilde, &mut bt)?;
        launch::gather_l2(gpu, sigma, true, &tile, &index, &at.phi, &mut l2t)?;
        let mut b_bar_t = part_mut(&mut at.b_bar, 0, count * 3 * nn);
        let mut l2_bar_t = part_mut(&mut at.l2_bar, 0, count * rows);
        // count is at most i32::MAX / n², and 3 n² and P at most 768 and
        // 32 896. Column-major, Out̄ is 3 n² × P, B 3 n² × count and L2
        // P × count, and the forward's digest Out += B L2ᵀ.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_l2's contract on the columns' end"
        )]
        let c32 = count as i32;
        if resum {
            // dm3[tu, w] += Σ_K R[tu, K] L2[w, K], R B's first n² rows.
            let mut packed = part_mut(&mut at.dm3_whole_bar, 0, nn * rows);
            gpu.gemm(
                OP_N,
                OP_T,
                nn32,
                rows32,
                c32,
                1.0,
                &bt,
                3 * nn32,
                &l2t,
                rows32,
                1.0,
                &mut packed,
                nn32,
            )?;
        }
        gpu.gemm(
            OP_N,
            OP_N,
            3 * nn32,
            c32,
            rows32,
            1.0,
            &at.out_bar,
            3 * nn32,
            &l2t,
            rows32,
            0.0,
            &mut b_bar_t,
            3 * nn32,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            rows32,
            c32,
            3 * nn32,
            1.0,
            &at.out_bar,
            3 * nn32,
            &bt,
            3 * nn32,
            0.0,
            &mut l2_bar_t,
            rows32,
        )?;
        launch::gather_b_adjoint(
            gpu,
            sigma,
            true,
            &tile,
            &b_bar_t,
            ket_bar,
            &mut at.tilde_bar,
        )?;
        launch::gather_l2_adjoint(gpu, sigma, true, &tile, &index, &l2_bar_t, &mut at.phi_bar)?;
        tiles += 1;
    }
    Ok(tiles)
}

/// Φ̃ = consumeᵀ Φ of the ket, column-major, backwards: Φ̄ += consume Φ̃̄ and
/// consumē = Φ Φ̃̄ᵀ, then Φ's gather backwards onto the ket, and the mirrors
/// over a fold. Between two vectors Φ's bar so far is the bra's, which goes
/// onto the bra first, and the ket's Φ is gathered again in Φ̃'s region,
/// which the last tile has read.
fn phi_adjoint(
    stage: &Stage<'_>,
    ket: &impl DeviceSlice<f64>,
    at: &mut Regions<'_>,
    onto: &mut VectorBars<'_, '_>,
) -> Status {
    let Stage {
        walk,
        transition,
        nn32,
        d32,
        ..
    } = *stage;
    let Walk {
        gpu, all, folded, ..
    } = walk;
    let (n, alpha, beta) = (all.n, all.alpha, all.beta);
    let ket_phi = match onto.bra.as_mut() {
        Some(bra_bar) => {
            launch::gather_phi_adjoint(gpu, folded, n, alpha, beta, &at.phi_bar, &mut **bra_bar)?;
            launch::gather_phi(gpu, folded, n, (alpha, beta), None, ket, &mut at.tilde)?;
            &at.tilde
        }
        None => &at.phi,
    };
    gpu.gemm(
        OP_N,
        OP_N,
        nn32,
        d32,
        nn32,
        1.0,
        &at.consume,
        nn32,
        &at.tilde_bar,
        nn32,
        if transition { 0.0 } else { 1.0 },
        &mut at.phi_bar,
        nn32,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        nn32,
        nn32,
        d32,
        1.0,
        ket_phi,
        nn32,
        &at.tilde_bar,
        nn32,
        0.0,
        &mut at.consume_bar,
        nn32,
    )?;
    launch::gather_phi_adjoint(gpu, folded, n, alpha, beta, &at.phi_bar, &mut *onto.ket)?;
    walk.mirrored(onto)
}

/// The resummed dm3 rebuilt as the build rebuilds it, in Out's bar's
/// region, which the last tile has read: dm1 over the bra's Φ against the
/// ket, dm2 traced, dm3 rebuilt.
fn resummed(stage: &Stage<'_>, ket: &impl DeviceSlice<f64>, at: &mut Regions<'_>) -> Status {
    let walk = stage.walk;
    let (gpu, n) = (walk.gpu, walk.all.n);
    let electrons = walk.all.alpha.n_electrons() + walk.all.beta.n_electrons();
    walk.dm1(&at.phi, ket, &mut at.dm1_bar)?;
    let packed = part(&at.dm3_whole_bar, 0, n * n * wedge_rows(n));
    launch::traced_dm2(gpu, n, electrons, 1, &packed, &at.dm1_bar, &mut at.dm2_bar)?;
    launch::rebuild(gpu, n, 1, 0, &packed, &at.dm2_bar, &mut at.out_bar)
}

/// The bar on `(tu|vw)` into `eri_bar`, from the fdm2 bars and the
/// consume's over the vectors' dm3: `built`, or the resummed one in Out's
/// bar's region.
fn integrals_bar(
    stage: &Stage<'_>,
    built: Option<Part<'_, f64>>,
    at: &mut Regions<'_>,
    eri_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Stage {
        walk,
        n32,
        nn32,
        n3_32,
        ..
    } = *stage;
    let (gpu, n) = (walk.gpu, walk.all.n);
    let n6 = n.pow(6);
    let dm3 = built
        .as_ref()
        .map_or_else(|| part(&at.out_bar, 0, n6), |d| part(d, 0, n6));
    if !stage.transition {
        return launch::eri_adjoint(
            gpu,
            n,
            &dm3,
            &at.fdm2_ca_bar,
            &at.fdm2_ac_bar,
            &at.consume_bar,
            eri_bar,
        );
    }
    // The kernel takes the ac order and the consume's bar beside a zero ca
    // bar, dm2's bar's region, which the resummed rebuild has read, into
    // the consume's region, which Φ̃'s transpose has read. The ca order's
    // bar on (ba|lc) is Σ_ijk fdm2_cā[ijk, l] dm3[ijk, cba]:
    // G[v, wtu] = Σ_ijk fdm2_cā[ijk, v] dm3[ijk, wtu] by a gemm in dm2's
    // bar's region, column-major n³ × n, and (tu|vw)'s bar takes
    // G[vw, tu], Gᵀ as an n² × n² matrix.
    gpu.stream().zero(&mut at.dm2_bar)?;
    launch::eri_adjoint(
        gpu,
        n,
        &dm3,
        &at.dm2_bar,
        &at.fdm2_ac_bar,
        &at.consume_bar,
        &mut at.consume,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        n3_32,
        n32,
        n3_32,
        1.0,
        &dm3,
        n3_32,
        &at.fdm2_ca_bar,
        n32,
        0.0,
        &mut at.dm2_bar,
        n3_32,
    )?;
    gpu.geam(
        OP_N,
        OP_T,
        nn32,
        nn32,
        1.0,
        &at.consume,
        nn32,
        1.0,
        &at.dm2_bar,
        nn32,
        eri_bar,
        nn32,
    )
}
