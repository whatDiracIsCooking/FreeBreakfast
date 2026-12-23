//! `nevpt2_hessian_response`'s uniform PC-QD product (the step's doc,
//! stage 4; `docs/nevpt2_hessian.md`, "The QD Hessian", "PC"), in a module
//! of its own beside the state-specific one's: every coordinate's
//! [`qd_pc_uniform_hessian_product`] at the run's floor, paired with the
//! stacks as [`super::pc_qd`] pairs its own, and the Schur lift's refusal
//! of a coordinate on the stacked metric ([`lift_refusal`]). The uniform
//! lifts carry no bra overlap, so nothing is partnered and no chunk is
//! taken again. Both PC-QD products' pairing with the stacks
//! ([`pairing`]) and their terms ([`terms`]) are here too.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian_product::{product_len, qd_pc_uniform_hessian_product};
use fb_mcscf::nevpt2::pc::ClassEnergies;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::pc_lift::Lift;

use super::pc_qd::lift_refusal;
use super::product::Pc;
use super::qd_product::QdTerms;
use super::tenants::{BATCH, PcTenants, down};
use crate::steps::{GPU0, OP_N, OP_T};

/// Σ ⟨t_i, product(t_j)⟩ of a uniform PC-QD state, `pc.state`: every
/// coordinate's [`qd_pc_uniform_hessian_product`] at `pc`'s floor, the
/// point `(h_mo, b_mo)`, the roots `vectors` at `weights`, W and z^c `z`,
/// along the `stacks` (ḣ, Ḃ, every root's ċ and, at dynamic weights, the
/// weight slot ẇ), into `tenants`' products and paired with the stacks
/// ([`pairing`]); then every coordinate and class whose t\* on the stacked
/// metric is under `LIFT_BOUND` refused in one error. `end`, `h_work`,
/// `pool` (`qd_pc_uniform_hessian_product_pool`'s slabs) and `work` its host end, host work,
/// the walks' slabs and device scratch. Each ket's kept is read at its
/// diagonal element; the lift step reported is the stack's, one entry.
///
/// # Errors
/// [`qd_pc_uniform_hessian_product`]'s, [`pairing`]'s, and
/// [`lift_refusal`]'s `Numerical`, naming the QD state.
#[allow(
    clippy::too_many_arguments,
    reason = "the product's, the stacks in place of the directions, and the pairing's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
pub(super) fn qd_pc_uniform_product<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    (f, pc): (&Functional, Pc),
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (h_dot, b_dot, c_dot, w_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (tenants, lease, pool): (PcTenants, &Lease<'_>, &HeldPool),
    (end, h_work): (&mut Option<PinnedScratch<'h, f64>>, &mut [f64]),
    work: &mut D,
) -> Result<QdTerms> {
    let [products, paired]: [Span<f64>; 2] = tenants.products;
    let (mut products, mut paired) = (lease.device(GPU0, products), lease.device(GPU0, paired));
    let mut info = lease.device(GPU0, tenants.info);
    let mut host_info = Some(lease.pinned(GPU0, tenants.h_info));
    let (m2, rd) = (f.n_mo() * f.n_mo(), vectors.len());
    let k = h_dot.len() / m2;
    let got = qd_pc_uniform_hessian_product(
        held.gpu(GPU0),
        f,
        point_mo,
        (sigma, strings),
        (weights, vectors),
        (w, z),
        (BATCH, pc.floor, pc.lwork),
        (h_dot, b_dot, c_dot, w_dot),
        &mut part_mut(&mut products, 0, k * product_len(f, rd)),
        (end, &mut host_info, h_work, pool),
        work,
        &mut info,
    )?;
    let stacked: Vec<[_; 1]> = got.lifts.iter().map(|l| [*l]).collect();
    lift_refusal(&stacked, pc.keyed, false).map_err(|e| {
        Error::numerical(format!(
            "{} (QD state {}, the uniform perturber space's stacked metric)",
            e.message, pc.state
        ))
    })?;
    let stacks = (h_dot, b_dot, c_dot);
    let hvp = pairing(
        held,
        (&products, &mut paired),
        stacks,
        (f, rd),
        (lease, tenants.h_hvp),
    )?;
    let lift_step = Vec::from([least_steps(got.lifts.iter())]);
    Ok(terms(&got.adjoint.walked, w, (hvp, lift_step, got.p_dot)).0)
}

/// The pairing Σ ⟨t_i, product(t_j)⟩ (the step's doc, stage 4): the
/// coordinates' `stacks` (ḣ, Ḃ and every root's ċ, `rd` doubles a
/// coordinate's) against their `products`' fields by three gemms into
/// `paired`, read into `h_hvp`'s `k²`.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch; a gemm's
/// or a read's failure.
#[allow(
    clippy::type_complexity,
    reason = "the stacks and the two tenants, as the product left them"
)]
pub(super) fn pairing(
    held: &mut Held<'_>,
    (products, paired): (&impl DeviceSlice<f64>, &mut impl DeviceSliceMut<f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (f, rd): (&Functional, usize),
    (lease, h_hvp): (&Lease<'_>, Span<f64>),
) -> Result<Vec<f64>> {
    let m2 = f.n_mo() * f.n_mo();
    let bq = f.counts.aux * m2;
    let k = stacks.0.len() / m2;
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::unsupported(format!(
                "nevpt2_hessian_response: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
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
    let h_hvp = down(held, lease.pinned(GPU0, h_hvp), &*paired, k * k)?;
    Ok(h_hvp[..k * k].to_vec())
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

/// A PC-QD state's terms from its product's `walked` elements at `w`
/// (each ket's kept, read at its diagonal element), the pairing `hvp`, the
/// `lift_step` reported and ṗ; beside them E_corr\[W\] = Σ W_rs H_eff,rs.
pub(super) fn terms(
    walked: &[ClassEnergies],
    w: &[f64],
    (hvp, lift_step, p_dot): (Vec<f64>, Vec<[Option<f64>; 8]>, Vec<f64>),
) -> (QdTerms, f64) {
    let n = w.len().isqrt();
    let kept: Vec<[f64; 8]> = (0..n)
        .map(|ket| std::array::from_fn(|c| walked[ket * n + ket].classes[c].kept))
        .collect();
    let energy = (w.iter().zip(walked)).map(|(w, e)| w * e.total).sum();
    let k = hvp.len().isqrt();
    #[allow(clippy::disallowed_macros, reason = "the pairs' part, k² on the host")]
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
