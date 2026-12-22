//! `nevpt2_hessian_response`'s PC-QD product (the step's doc, stage 4;
//! `docs/nevpt2_hessian.md`, "PC"), in a module of its own beside the QD
//! and one-root products, which would pass their length's cap with it:
//! every coordinate's [`qd_pc_hessian_product`] paired with the stacks,
//! a refused chunk taken again a direction at a time and the refused
//! coordinates in pairs as each other's partners, the Schur lift's
//! refusal of a coordinate on every model state ([`lift_refusal`], the
//! one-root product's too), and the terms of the degenerate inactive
//! pairs PC's rule recorded at f^SA, read over the QD product at W
//! ([`degenerate`], `docs/nevpt2_hessian.md`, "A degenerate inactive
//! pair").

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::Coordinates;
use fb_mcscf::nevpt2::hessian_product::{product_len, qd_pc_hessian_product};
use fb_mcscf::nevpt2::hessian_tangents::Degenerate;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::pc_lift::Lift;
use fb_mcscf::nevpt2::sc::Class;

use super::LIFT_BOUND;
use super::degenerate::degenerate;
use super::product::Pc;
use super::qd_product::{QdTerms, qd_product};
use super::tenants::{BATCH, PcTenants, down};
use crate::steps::{GPU0, OP_N, OP_T};

/// The mark of [`qd_pc_hessian_product`]'s refusal of a direction's
/// blocks, Eq. `qd-pcfail`'s, which a refused chunk is taken again for.
const BLOCKS: &str = "Eq. qd-pcfail";

/// A QD state's product (the step's doc, stage 4): SC's [`qd_product`]
/// where `pc` is none, else [`qd_pc_product`] and then the terms of the
/// degenerate pairs PC's rule recorded, `records` along the Cartesians,
/// in the coordinates `q` ([`degenerate`] at W, every root's vector and
/// ċ, and the weight slot), over `tenants`' spans and the pair's, `lease`'s, and `pool`'s
/// slabs, its arguments the two's; the stacks' fourth entry the
/// coordinates' weight slot ẇ, `None` at fixed weights.
///
/// # Errors
/// [`qd_product`]'s, [`qd_pc_product`]'s or [`degenerate`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "qd_product's, with PC's floor and its spans"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
pub(super) fn qd_state<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    (f, pc, (records, q)): (&Functional, Option<Pc>, (&[Degenerate], &Coordinates)),
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    sigma: (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    roots: (&[f64], Part<'_, f64>),
    wz: (&[f64], Part<'_, f64>),
    (h_dot, b_dot, c_dot, w_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (tenants, pair, (lease, pool)): (PcTenants, [Span<f64>; 2], (&Lease<'_>, &HeldPool)),
    ends: (&mut Option<PinnedScratch<'h, f64>>, &mut [f64]),
    work: &mut D,
) -> Result<QdTerms> {
    let Some(pc) = pc else {
        let spans = (tenants.products, pair, tenants.h_hvp, (lease, pool));
        let stacks = (h_dot, b_dot, c_dot, w_dot);
        return qd_product(
            held, f, point_mo, sigma, roots, wz, stacks, spans, ends, work,
        );
    };
    let stacks = (h_dot, b_dot, c_dot);
    let mut info = lease.device(GPU0, tenants.info);
    let mut host_info = Some(lease.pinned(GPU0, tenants.h_info));
    let spans = (
        tenants.products,
        (&mut info, &mut host_info),
        tenants.h_hvp,
        (lease, pool),
    );
    let (sigma, strings) = sigma;
    let (end, h_work) = ends;
    let (mut terms, energy) = qd_pc_product(
        held,
        (f, pc),
        point_mo,
        (&mut *sigma, strings),
        roots,
        wz,
        (stacks.0, stacks.1, stacks.2, w_dot),
        spans,
        (&mut *end, &mut *h_work),
        &mut *work,
    )?;
    if let Some(got) = degenerate(
        held,
        (f, pc),
        point_mo,
        (sigma, strings),
        (roots.1, Some((roots.0, wz.0, w_dot)), energy),
        (stacks, (records, q)),
        (&mut lease.device(GPU0, tenants.degenerate), &mut info),
        (end, &mut host_info, h_work, pool),
        work,
    )? {
        (
            terms.degenerate_pairs,
            terms.degenerate,
            terms.rotation_shift,
        ) = (Some(got.0), got.1, got.2);
    }
    Ok(terms)
}

/// Σ ⟨t_i, product(t_j)⟩ of a PC-QD state (the step's doc, stage 4):
/// every coordinate's [`qd_pc_hessian_product`] at `pc`'s floor, the
/// point `(h_mo, b_mo)`, the roots `vectors` at `weights`, W and z^c `z`,
/// into `products`, paired with the coordinates' `stacks` (ḣ, Ḃ and
/// every root's ċ) by three gemms into `paired`, read into `h_hvp`; each
/// ket's kept and smallest t* over the coordinates beside it. The
/// stacks' fourth entry is the coordinates' weight slot ẇ (`k × n` at
/// `j n + r`, `None` at fixed weights), each direction's its
/// coordinate's, answered by ṗ; a partner is the Schur lift's alone and
/// takes none. A chunk the
/// product refuses for a block (`docs/nevpt2_hessian.md`, "PC") is taken
/// again a direction at a time, then each pair of the coordinates refused
/// alone with one as the other's partner, every refused block named in
/// one error. The spans are the layout's, carved from `lease` here;
/// `end`, `h_work`, `pool` and `work` its host end, host work, the base
/// walks' slabs and device scratch. Beside the terms, E_corr\[W\] = Σ
/// W_rs H_eff,rs at the point, the degenerate pairs' canonical energy.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch;
/// [`qd_pc_hessian_product`]'s, but a direction's refused blocks, which
/// are collected: `Numerical` naming every refused pair of coordinates
/// with its blocks; [`lift_refusal`]'s; a gemm's or a read's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "qd_pc_hessian_product's, the stacks in place of the directions, and the pairing's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the products, the refused chunk taken again, their pairing and the report"
)]
fn qd_pc_product<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    (f, pc): (&Functional, Pc),
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (h_dot, b_dot, c_dot, w_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    ([products, paired], (info, host_info), h_hvp, (lease, pool)): (
        [Span<f64>; 2],
        (
            &mut impl DeviceSliceMut<i32>,
            &mut Option<PinnedScratch<'_, i32>>,
        ),
        Span<f64>,
        (&Lease<'_>, &HeldPool),
    ),
    (end, h_work): (&mut Option<PinnedScratch<'h, f64>>, &mut [f64]),
    work: &mut D,
) -> Result<(QdTerms, f64)> {
    let (mut products, mut paired) = (lease.device(GPU0, products), lease.device(GPU0, paired));
    let stacks = (h_dot, b_dot, c_dot);
    let (m2, rd, n) = (f.n_mo() * f.n_mo(), vectors.len(), weights.len());
    let bq = f.counts.aux * m2;
    let k = stacks.0.len() / m2;
    let len = product_len(f, rd);
    let one = |i: usize| {
        (
            part(&stacks.0, i * m2, m2),
            part(&stacks.1, i * bq, bq),
            part(&stacks.2, i * rd, rd),
        )
    };
    // Direction i's weight slot, or every direction's.
    let slot = |i: Option<usize>| w_dot.map(|w| i.map_or(w, |i| &w[i * n..(i + 1) * n]));
    let none = part(&stacks.0, 0, 0);
    // The product along `d` with the partners `p` into the products from
    // `at`, `count` directions.
    let mut call = |(d, d_w): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        Option<&[f64]>,
    ),
                    p: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                    (at, count): (usize, usize)| {
        qd_pc_hessian_product(
            held.gpu(GPU0),
            f,
            point_mo,
            (&mut *sigma, strings),
            (weights, vectors),
            (w, z),
            (BATCH, pc.floor, pc.lwork),
            (d.0, d.1, d.2, d_w),
            p,
            &mut part_mut(&mut products, at, count * len),
            (&mut *end, &mut *host_info, &mut *h_work, pool),
            &mut *work,
            &mut *info,
        )
    };
    let got = match call((stacks, slot(None)), (none, none, none), (0, k)) {
        Ok(got) => got,
        Err(e) if e.kind == ErrorKind::Numerical && e.message.contains(BLOCKS) => {
            // Each direction alone, then each pair of the refused as each
            // other's partners.
            let mut refused = Vec::new();
            let mut named = Vec::new();
            for i in 0..k {
                match call((one(i), slot(Some(i))), (none, none, none), (k, 1)) {
                    Ok(_) => {}
                    Err(e) if e.kind == ErrorKind::Numerical && e.message.contains(BLOCKS) => {
                        refused.push(i);
                        named.push(((i, i), e.message));
                    }
                    Err(e) => return Err(e),
                }
            }
            for (a, &i) in refused.iter().enumerate() {
                for &j in &refused[a + 1..] {
                    match call((one(i), slot(Some(i))), one(j), (k, 1)) {
                        Ok(_) => {}
                        Err(e) if e.kind == ErrorKind::Numerical && e.message.contains(BLOCKS) => {
                            named.push(((i, j), e.message));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            let pairs: Vec<String> = (named.iter())
                .map(|((i, j), _)| format!("({i}, {j})"))
                .collect();
            let reasons: Vec<String> = (named.iter())
                .map(|((i, j), m)| format!("({i}, {j}): {m}"))
                .collect();
            return Err(Error::numerical(format!(
                "nevpt2_hessian_response: PC-QD-NEVPT2 has no Hessian on the coordinate pairs \
                 {}: a ket's null modes lift along both coordinates with a first-order overlap \
                 to another state; {}",
                pairs.join(", "),
                reasons.join("; ")
            )));
        }
        Err(e) => return Err(e),
    };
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
    let pairing = &mut part_mut(&mut paired, 0, k * k);
    for (i, (stack, at, l, rows)) in fields.into_iter().enumerate() {
        let field = part(&products, at, k * l);
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_T, OP_N, ki, ki, rows, 1.0, stack, rows, &field, rows, beta, pairing, ki,
        )?;
    }
    let per_ket: Vec<Vec<[Lift; 8]>> = (got.lifts.iter()).map(|l| l.lifts.clone()).collect();
    lift_refusal(&per_ket, pc.keyed, true)?;
    let h_hvp = down(held, lease.pinned(GPU0, h_hvp), &paired, k * k)?;
    let kept: Vec<[f64; 8]> = (0..n)
        .map(|ket| {
            let walked = &got.adjoint.walked[ket * n + ket];
            std::array::from_fn(|c| walked.classes[c].kept)
        })
        .collect();
    let lift_step: Vec<[Option<f64>; 8]> = (0..n)
        .map(|ket| {
            std::array::from_fn(|c| {
                let least = (per_ket.iter()).fold(f64::INFINITY, |l, d| l.min(d[ket][c].step));
                least.is_finite().then_some(least)
            })
        })
        .collect();
    let energy = (w.iter().zip(&got.adjoint.walked))
        .map(|(w, e)| w * e.total)
        .sum();
    #[allow(clippy::disallowed_macros, reason = "the pairs' part, k² on the host")]
    let degenerate = vec![0.0; k * k];
    let terms = QdTerms {
        hvp: h_hvp[..k * k].to_vec(),
        pairs: Vec::new(),
        defect: 0.0,
        kept: Some(kept),
        lift_step: Some(lift_step),
        rounding: None,
        p_dot: got.p_dot,
        pair_p_dot: Vec::new(),
        degenerate_pairs: Some(Vec::new()),
        degenerate,
        rotation_shift: 0.0,
    };
    Ok((terms, energy))
}

/// The PC Hessian's refusal of a Schur lift within [`LIFT_BOUND`]
/// (`docs/nevpt2_hessian.md`, "PC") over each coordinate's `lifts` along
/// its own t, per ket (one at one root), its CI part the CP response, so
/// t\* is in bohr: every coordinate, state where `qd` and class under the
/// bound named in one `Numerical` with its t\*, the coordinate by its
/// index in `[hessian] coordinates` where `keyed`, else by its atom and
/// axis.
///
/// # Errors
/// `Numerical` as above.
pub(super) fn lift_refusal<L: AsRef<[[Lift; 8]]>>(lifts: &[L], keyed: bool, qd: bool) -> Status {
    let mut refused = Vec::new();
    for (i, kets) in lifts.iter().enumerate() {
        let name = match keyed {
            true => format!("coordinate {i}"),
            false => format!("atom {}'s {}", i / 3, ["x", "y", "z"][i % 3]),
        };
        for (ket, classes) in kets.as_ref().iter().enumerate() {
            let state = if qd {
                format!(", state {ket}")
            } else {
                String::new()
            };
            for (class, lift) in Class::ALL.iter().zip(classes) {
                if lift.step < LIFT_BOUND {
                    refused.push(format!(
                        "{name}{state}, class {class:?}, t* {:.3e} bohr",
                        lift.step
                    ));
                }
            }
        }
    }
    match refused.is_empty() {
        true => Ok(()),
        false => Err(Error::numerical(format!(
            "nevpt2_hessian_response: the PC-NEVPT2 Hessian has no analytic form along these \
             coordinates: a null mode of a class's metric, lifted along each, reaches the cut \
             within {LIFT_BOUND:e} bohr, where the PC surface switches branch inside a \
             vibrational or finite-difference step; {}",
            refused.join("; ")
        ))),
    }
}
