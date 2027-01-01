//! `nevpt2_hessian_response`'s uniform PC-QD product (the step's doc,
//! stage 4; `docs/nevpt2_hessian.md`, "The QD Hessian", "PC"), in a module
//! of its own beside the state-specific one's: every coordinate's
//! [`qd_pc_uniform_hessian_product`] at the run's floor, paired with the
//! stacks as [`super::pc_qd`] pairs its own, and the Schur lift's refusal
//! of a coordinate on the stacked metric ([`lift_refusal`]). The uniform
//! lifts carry no bra overlap, so nothing is partnered and no chunk is
//! taken again. Both PC-QD products' pairing with the stacks
//! ([`pairing`]) and their terms ([`terms`]) are here too.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, OP_N, OP_T, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mrpt::class_solve::ClassEnergies;
use fb_mrpt::nevpt2::hessian_product::{product_len, qd_pc_uniform_hessian_product};
use fb_mrpt::nevpt2::pc_lift::Lift;

use super::pc_qd::lift_refusal;
use super::product::{At, Pc, Run, Wz};
use super::qd_pairs::QdCarve;
use super::qd_product::QdTerms;
use super::tenants::{BATCH, down};
use crate::steps::GPU0;

/// Σ ⟨t_i, product(t_j)⟩ of a uniform PC-QD state, `pc.state`.
///
/// Every coordinate's [`qd_pc_uniform_hessian_product`] at `pc`'s floor,
/// `at`'s point and roots, and `wz`, along `at`'s stacks, into `carve`'s
/// products and paired with the stacks ([`pairing`]); then every
/// coordinate and class whose t\* on the stacked metric is under
/// `LIFT_BOUND` refused in one error. `run`'s slabs are
/// `qd_pc_uniform_hessian_product_pool`'s. Each ket's kept is read at its
/// diagonal element; the lift step reported is the stack's, one entry.
///
/// # Errors
/// [`qd_pc_uniform_hessian_product`]'s, [`pairing`]'s, and
/// [`lift_refusal`]'s `Numerical`, naming the QD state.
pub(super) fn qd_pc_uniform_product<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    pc: Pc,
    wz: Wz<'_>,
    carve: &mut QdCarve<'_>,
    run: Run<'_, '_, '_, D>,
) -> Result<QdTerms> {
    let QdCarve {
        products,
        paired,
        info,
        h_info: host_info,
        h_hvp,
        ..
    } = carve;
    let (f, vectors) = (at.f, at.vectors);
    let (h_dot, b_dot, c_dot) = at.stacks;
    let (m2, rd) = (f.n_mo() * f.n_mo(), vectors.len());
    let k = h_dot.len() / m2;
    let got = qd_pc_uniform_hessian_product(
        held.gpu(GPU0),
        f,
        at.point_mo,
        (run.sigma, at.strings),
        (at.weights, vectors),
        (wz.w, wz.z),
        (BATCH, pc.floor, pc.lwork),
        (h_dot, b_dot, c_dot, wz.w_dot),
        &mut part_mut(&mut *products, 0, k * product_len(f, rd)),
        (run.end, host_info, run.h_work, run.pool),
        run.work,
        &mut *info,
    )?;
    let stacked: Vec<[_; 1]> = got.lifts.iter().map(|l| [*l]).collect();
    lift_refusal(&stacked, pc.keyed, false).map_err(|e| {
        Error::numerical(format!(
            "{} (QD state {}, the uniform perturber space's stacked metric)",
            e.message, pc.state
        ))
    })?;
    let hvp = pairing(held, at, rd, &*products, &mut *paired, h_hvp)?;
    let lift_step = Vec::from([least_steps(got.lifts.iter())]);
    Ok(terms(&got.adjoint.walked, wz.w, hvp, lift_step, got.p_dot).0)
}

/// The pairing Σ ⟨t_i, product(t_j)⟩ (the step's doc, stage 4).
///
/// `at`'s stacks (ḣ, Ḃ and every root's ċ, `rd` doubles a coordinate's)
/// against their `products`' fields by three gemms into `paired`, read
/// into `h_hvp`'s `k²`.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch; a gemm's
/// or a read's failure.
pub(super) fn pairing(
    held: &mut Held<'_>,
    at: &At<'_>,
    rd: usize,
    products: &impl DeviceSlice<f64>,
    paired: &mut impl DeviceSliceMut<f64>,
    h_hvp: &mut Option<PinnedScratch<'_, f64>>,
) -> Result<Vec<f64>> {
    let (f, stacks) = (at.f, at.stacks);
    let m2 = f.n_mo() * f.n_mo();
    let bq = f.counts.aux * m2;
    let k = stacks.0.len() / m2;
    let blas = |what: &str, extent: usize| {
        blas_extent(what, extent).map_err(|e| e.with_context("nevpt2_hessian_response"))
    };
    let ki = blas("k", k)?;
    // The product's fields over every direction: ḣ̄, then Λ̇, then ẏ.
    let fields = [
        (&stacks.0, 0, m2, blas("n_mo²", m2)?),
        (&stacks.1, k * m2, bq, blas("n_aux n_mo²", bq)?),
        (&stacks.2, k * (m2 + bq), rd, blas("n n_det", rd)?),
    ];
    let gpu = held.gpu(GPU0);
    let pairing = &mut part_mut(paired, 0, k * k);
    for (i, (stack, at, l, rows)) in fields.into_iter().enumerate() {
        let field = part(products, at, k * l);
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_T, OP_N, ki, ki, rows, 1.0, stack, rows, &field, rows, beta, pairing, ki,
        )?;
    }
    let end = h_hvp.take().expect("the pairing's host end is home");
    let end = down(held, end, &*paired, k * k)?;
    let hvp = end[..k * k].to_vec();
    *h_hvp = Some(end);
    Ok(hvp)
}

/// Each class's least t\* over `lifts`, none where nothing lifts.
pub(super) fn least_steps<'l>(
    lifts: impl Iterator<Item = &'l [Lift; 8]> + Clone,
) -> [Option<f64>; 8] {
    std::array::from_fn(|c| {
        let least = (lifts.clone()).fold(f64::INFINITY, |l, d| l.min(d[c].step));
        least.is_finite().then_some(least)
    })
}

/// A PC-QD state's terms from its product's `walked` elements at `w`.
///
/// Each ket's kept is read at its diagonal element; `hvp` is the pairing,
/// `lift_step` the one reported and `p_dot` ṗ. Beside the terms,
/// E_corr\[W\] = Σ W_rs H_eff,rs.
pub(super) fn terms(
    walked: &[ClassEnergies],
    w: &[f64],
    hvp: Vec<f64>,
    lift_step: Vec<[Option<f64>; 8]>,
    p_dot: Vec<f64>,
) -> (QdTerms, f64) {
    let n = w.len().isqrt();
    let kept: Vec<[f64; 8]> = (0..n)
        .map(|ket| std::array::from_fn(|c| walked[ket * n + ket].classes[c].kept))
        .collect();
    let energy = (w.iter().zip(walked)).map(|(w, e)| w * e.total).sum();
    let k = hvp.len().isqrt();
    #[expect(clippy::disallowed_macros, reason = "the pairs' part, k² on the host")]
    let degenerate = vec![0.0; k * k];
    let terms = QdTerms {
        hvp,
        pairs: Vec::new(),
        defect: 0.0,
        kept: Some(kept),
        lift_step: Some(lift_step),
        rounding: None,
        p_dot,
        pair_p_dot: Vec::new(),
        degenerate_pairs: Some(Vec::new()),
        degenerate,
        rotation_shift: 0.0,
    };
    (terms, energy)
}
