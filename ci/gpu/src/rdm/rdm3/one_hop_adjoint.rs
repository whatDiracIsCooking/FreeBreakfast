//! The one-hop adjoint's body, which [`rdm3_adjoint`](super::rdm3_adjoint)
//! and [`trans_rdm3_f3_adjoint`](super::trans_rdm3_f3_adjoint) share.

use fb_core::error_handling::Result;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::transpose;

use super::{Parity, folded_dm1, index_len, rdm3_adjoint_scratch_len, walked};
use crate::launch::rdm as launch;
use crate::launch::rdm::wedge_rows;
use crate::strings::DeviceStringSet;

/// The one-hop build run backwards, [`rdm3_adjoint`]'s with the f3 bars and
/// [`trans_rdm3_f3_adjoint`]'s whole: the ket's Φ̃, R and W and the bra's Φ
/// and L2, B̄ onto `ket_bar` and L2̄ onto the bra's Φ's bar, which goes onto
/// `bra_bar` or, when there is none, onto `ket_bar` with the ket's own;
/// each bar zeroed first and, with `folded`, mirrored at swap parity
/// `sigma` after the last tile. With `bra_bar` the ca order's fdm2 is the
/// transition's, which reads dm3 as it stands.
#[expect(
    clippy::too_many_arguments,
    reason = "the two sets, the vectors with their fold, the integrals, the bars, the vectors' \
              bars, the integrals' and the scratch"
)]
#[expect(
    clippy::type_complexity,
    reason = "the vectors with their fold, the bars with the built dm3, and the ket's bar with \
              the bra's"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the build backwards, region by region, in the order it ran"
)]
pub(super) fn one_hop_adjoint<'y>(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    ((bra, ket), (folded, sigma)): (
        (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (bool, i32),
    ),
    eri: &impl DeviceSlice<f64>,
    (dm3_bar, (ca_bar, ac_bar, built)): (
        &impl DeviceSlice<f64>,
        (Part<'_, f64>, Part<'_, f64>, Option<Part<'_, f64>>),
    ),
    (ket_bar, mut bra_bar): (&mut PartMut<'y, f64>, Option<&mut PartMut<'y, f64>>),
    eri_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let n = alpha.n_orbitals();
    let (nn, n4, n6, rows) = (n * n, n.pow(4), n.pow(6), wedge_rows(n));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    let transition = bra_bar.is_some();
    let walks = if folded { Parity::Even } else { Parity::None };
    let fixed = rdm3_adjoint_scratch_len(n, n_det, 0, walks, true);
    let per_det = rdm3_adjoint_scratch_len(n, n_det, 1, walks, true) - fixed;
    let columns = walked(n_det, folded);
    // The widest tile the scratch holds, at most every column, and narrow
    // enough that n² · width fits the BLAS's i32.
    let width = ((scratch.len() - fixed) / per_det)
        .min(columns)
        .min(i32::MAX as usize / nn);
    let (mut consume, mut rest) = split_at_mut(scratch, n4);
    let (mut consume_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm1_bar, mut rest) = split_at_mut(&mut rest, nn);
    let (mut dm3_whole_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut out_bar, mut rest) = split_at_mut(&mut rest, 3 * nn * rows);
    let (mut phi, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut tilde, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut phi_bar, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut tilde_bar, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut index, mut rest) = split_at_mut(&mut rest, index_len(n));
    let (mut b, mut rest) = split_at_mut(&mut rest, 3 * nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, rows * width);
    let (mut b_bar, mut l2_bar) = split_at_mut(&mut rest, 3 * nn * width);
    let (mut alpha_index, mut beta_index) = split_at_mut(&mut index, nn * n_alpha);
    let electrons = alpha.n_electrons() + beta.n_electrons();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "rebuild_adjoint's and dm1_adjoint's contracts, before the first use: n is at most 16, so n³ is 4 096 and the wedge 32 896 rows, and the determinants fit an i32"
    )]
    let (n32, nn32, n3_32, rows32, d32) = (
        n as i32,
        nn as i32,
        n.pow(3) as i32,
        rows as i32,
        columns as i32,
    );

    let stream = gpu.stream();
    stream.zero(ket_bar)?;
    if let Some(bra_bar) = bra_bar.as_mut() {
        stream.zero(&mut **bra_bar)?;
    }
    // The build's last steps, transposed first: each f3's rebuild onto its
    // rows of Out's bar and its fdm2's bar, the fdm2s onto dm3's whole bar,
    // dm3's rebuild onto Out's and dm2's, and dm2's trace onto Out's and
    // dm1's, which goes onto the vectors through dm1 = ⟨bra|E_pq|ket⟩.
    launch::rebuild_adjoint(gpu, n, (3, 1), &ca_bar, &mut out_bar, &mut fdm2_ca_bar)?;
    launch::rebuild_adjoint(gpu, n, (3, 2), &ac_bar, &mut out_bar, &mut fdm2_ac_bar)?;
    if transition {
        // The kernel takes the ac order beside a zero ca bar, the consume's
        // bar's region, which Φ̃'s transpose overwrites. The transition's ca
        // fdm2[ijk, l] = Σ_abc (ba|lc) dm3[ijk, cba] transposes to
        // dm3̄[ijk, cba] += Σ_l fdm2_cā[ijk, l] E[l, cba], E[lc, ba] = (ba|lc)
        // the integrals transposed as an n² × n² matrix, in the consume's
        // region until its copy: column-major, dm3̄ is n³ × n³, E n³ × n and
        // the bar n × n³.
        stream.zero(&mut consume_bar)?;
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            (&consume_bar, &fdm2_ac_bar),
            dm3_bar,
            &mut dm3_whole_bar,
        )?;
        transpose(gpu, (nn, nn, 1), eri, &mut consume)?;
        gpu.gemm(
            OP_N,
            OP_N,
            n3_32,
            n3_32,
            n32,
            1.0,
            &consume,
            n3_32,
            &fdm2_ca_bar,
            n32,
            1.0,
            &mut dm3_whole_bar,
            n3_32,
        )?;
    } else {
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            (&fdm2_ca_bar, &fdm2_ac_bar),
            dm3_bar,
            &mut dm3_whole_bar,
        )?;
    }
    launch::rebuild_adjoint(gpu, n, (3, 0), &dm3_whole_bar, &mut out_bar, &mut dm2_bar)?;
    launch::traced_dm2_adjoint(gpu, n, (electrons, 3), &dm2_bar, &mut out_bar, &mut dm1_bar)?;
    // dm1's bar is Σ dm1̄[pq] E_pq ket on the bra and, transposed,
    // Σ dm1̄[pq] E_qp bra on the ket.
    match bra_bar.as_mut() {
        Some(bra_bar) => {
            launch::dm1_adjoint(gpu, false, n, (alpha, beta), &dm1_bar, ket, &mut **bra_bar)?;
        }
        None => launch::dm1_adjoint(gpu, false, n, (alpha, beta), &dm1_bar, ket, ket_bar)?,
    }
    launch::dm1_adjoint(gpu, true, n, (alpha, beta), &dm1_bar, bra, ket_bar)?;
    // dm3 summed again over the wedge, where the caller holds none, in
    // dm3's whole bar's region, which dm3's rebuild has read.
    let resum = built.is_none();
    let mut packed = part_mut(&mut dm3_whole_bar, 0, nn * rows);
    if resum {
        stream.zero(&mut packed)?;
    }
    // Φ̃ = Φ consumeᵀ of the ket, then the bra's Φ over the ket's, and the
    // pair indices, as the build makes them.
    launch::gather_phi(gpu, folded, n, (alpha, beta), None, ket, &mut phi)?;
    launch::consume_eri(gpu, n, eri, &mut consume)?;
    gpu.gemm(
        OP_T, OP_N, nn32, d32, nn32, 1.0, &consume, nn32, &phi, nn32, 0.0, &mut tilde, nn32,
    )?;
    if transition {
        launch::gather_phi(gpu, folded, n, (alpha, beta), None, bra, &mut phi)?;
    }
    launch::pair_index(gpu, n, alpha, &mut alpha_index)?;
    if !folded {
        launch::pair_index(gpu, n, beta, &mut beta_index)?;
    }
    let beta_index = if folded {
        part(&alpha_index, 0, nn * n_beta)
    } else {
        part(&beta_index, 0, nn * n_beta)
    };
    stream.zero(&mut phi_bar)?;
    stream.zero(&mut tilde_bar)?;
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut bt = part_mut(&mut b, 0, count * 3 * nn);
        let mut l2t = part_mut(&mut l2, 0, count * rows);
        let mut b_bar_t = part_mut(&mut b_bar, 0, count * 3 * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * rows);
        let tile = (begin, count);
        launch::gather_b(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            None,
            tile,
            (ket, &tilde),
            &mut bt,
        )?;
        launch::gather_l2(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            None,
            tile,
            (&alpha_index, &beta_index),
            &phi,
            &mut l2t,
        )?;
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
            &out_bar,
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
            &out_bar,
            3 * nn32,
            &bt,
            3 * nn32,
            0.0,
            &mut l2_bar_t,
            rows32,
        )?;
        launch::gather_b_adjoint(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            tile,
            &b_bar_t,
            ket_bar,
            &mut tilde_bar,
        )?;
        launch::gather_l2_adjoint(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            tile,
            (&alpha_index, &beta_index),
            &l2_bar_t,
            &mut phi_bar,
        )?;
        tiles += 1;
    }
    // Φ̃ = consumeᵀ Φ of the ket, column-major, backwards: Φ̄ += consume Φ̃̄
    // and consumē = Φ Φ̃̄ᵀ, then Φ's gather backwards onto the ket. Between
    // two vectors Φ's bar so far is the bra's, which goes onto the bra
    // first, and the ket's Φ is gathered again in Φ̃'s region, which the
    // last tile has read.
    let ket_phi = match bra_bar.as_mut() {
        Some(bra_bar) => {
            launch::gather_phi_adjoint(gpu, folded, n, (alpha, beta), &phi_bar, &mut **bra_bar)?;
            launch::gather_phi(gpu, folded, n, (alpha, beta), None, ket, &mut tilde)?;
            &tilde
        }
        None => &phi,
    };
    gpu.gemm(
        OP_N,
        OP_N,
        nn32,
        d32,
        nn32,
        1.0,
        &consume,
        nn32,
        &tilde_bar,
        nn32,
        if transition { 0.0 } else { 1.0 },
        &mut phi_bar,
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
        &tilde_bar,
        nn32,
        0.0,
        &mut consume_bar,
        nn32,
    )?;
    launch::gather_phi_adjoint(gpu, folded, n, (alpha, beta), &phi_bar, ket_bar)?;
    if folded {
        launch::mirror(gpu, sigma, n_alpha, ket_bar)?;
        if let Some(bra_bar) = bra_bar.as_mut() {
            launch::mirror(gpu, sigma, n_alpha, &mut **bra_bar)?;
        }
    }
    // The resummed dm3 rebuilt as the build rebuilds it, in Out's bar's
    // region, which the last tile has read: dm1 over the bra's Φ against
    // the ket, dm2 traced, dm3 rebuilt.
    if resum {
        if folded {
            folded_dm1(gpu, (n, n_alpha, sigma), &phi, ket, &mut dm1_bar)?;
        } else {
            gpu.gemv(OP_N, nn32, d32, 1.0, &phi, nn32, ket, 0.0, &mut dm1_bar)?;
        }
        launch::traced_dm2(gpu, n, (electrons, 1), &packed, &dm1_bar, &mut dm2_bar)?;
        launch::rebuild(gpu, n, (1, 0), &packed, &dm2_bar, &mut out_bar)?;
    }
    let dm3 = built
        .as_ref()
        .map_or_else(|| part(&out_bar, 0, n6), |d| part(d, 0, n6));
    if transition {
        // The kernel takes the ac order and the consume's bar beside a zero
        // ca bar, dm2's bar's region, which the resummed rebuild has read,
        // into the consume's region, which Φ̃'s transpose has read. The ca
        // order's bar on (ba|lc) is Σ_ijk fdm2_cā[ijk, l] dm3[ijk, cba]:
        // G[v, wtu] = Σ_ijk fdm2_cā[ijk, v] dm3[ijk, wtu] by a gemm in dm2's
        // bar's region, column-major n³ × n, and (tu|vw)'s bar takes
        // G[vw, tu], Gᵀ as an n² × n² matrix.
        stream.zero(&mut dm2_bar)?;
        launch::eri_adjoint(
            gpu,
            n,
            &dm3,
            (&dm2_bar, &fdm2_ac_bar),
            &consume_bar,
            &mut consume,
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
            &fdm2_ca_bar,
            n32,
            0.0,
            &mut dm2_bar,
            n3_32,
        )?;
        gpu.geam(
            OP_N, OP_T, nn32, nn32, 1.0, &consume, nn32, 1.0, &dm2_bar, nn32, eri_bar, nn32,
        )?;
    } else {
        launch::eri_adjoint(
            gpu,
            n,
            &dm3,
            (&fdm2_ca_bar, &fdm2_ac_bar),
            &consume_bar,
            eri_bar,
        )?;
    }
    Ok(tiles)
}
