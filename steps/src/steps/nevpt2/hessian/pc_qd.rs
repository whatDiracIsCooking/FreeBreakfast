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

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mrpt::class::Class;
use fb_mrpt::nevpt2::hessian_product::{product_len, qd_pc_hessian_product};
use fb_mrpt::nevpt2::pc_lift::Lift;

use super::LIFT_BOUND;
use super::degenerate::degenerate;
use super::pc_uniform::{least_steps, pairing, qd_pc_uniform_product, terms};
use super::product::{At, DegenerateTenants, Pc, Run, Wz};
use super::qd_pairs::QdCarve;
use super::qd_product::{QdTerms, qd_product};
use super::tenants::BATCH;
use crate::steps::GPU0;

/// The mark of [`qd_pc_hessian_product`]'s refusal of a direction's
/// blocks, Eq. `qd-pcfail`'s, which a refused chunk is taken again for.
const BLOCKS: &str = "Eq. qd-pcfail";

/// A QD state's product (the step's doc, stage 4) at `at` and `wz`, W^P
/// or a pair's W^PQ with its z^c and the weight slot.
///
/// SC's [`qd_product`] where `at.pc` is none, else [`qd_pc_product`] and
/// then the terms of the degenerate pairs PC's rule recorded
/// ([`degenerate`] at W, every root's vector and ċ, and the weight slot),
/// over `carve`'s tenants, carved once and run again at each W, and
/// `run`'s slabs.
///
/// # Errors
/// [`qd_product`]'s, [`qd_pc_product`]'s or [`degenerate`]'s.
pub(super) fn qd_state<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    wz: Wz<'_>,
    carve: &mut QdCarve<'_>,
    run: Run<'_, '_, '_, D>,
) -> Result<QdTerms> {
    let mut run = run;
    let Some(pc) = at.pc else {
        let (h_dot, b_dot, c_dot) = at.stacks;
        return qd_product(
            held,
            at.f,
            at.point_mo,
            (run.sigma, at.strings),
            (at.weights, at.vectors),
            (wz.w, wz.z),
            (h_dot, b_dot, c_dot, wz.w_dot),
            (carve, run.pool),
            (run.end, run.h_work),
            run.work,
        );
    };
    if pc.uniform {
        if let Some((p, q)) = at.records.first().map(|r| (r.p, r.q)) {
            return Err(Error::unsupported(format!(
                "nevpt2_hessian_response: the uniform PC-QD Hessian at a degenerate inactive pair \
                 ({p}, {q}) is not built (implemented by: [nevpt2] perturbers = \
                 \"state_specific\")"
            )));
        }
        return qd_pc_uniform_product(held, at, pc, wz, carve, run);
    }
    let (mut terms, energy) = qd_pc_product(held, at, pc, wz, &mut *carve, run.again())?;
    let tenants = DegenerateTenants {
        scratch: &mut carve.degenerate,
        info: &mut carve.info,
        host_info: &mut carve.h_info,
    };
    if let Some(got) = degenerate(held, at, pc, Some(wz), energy, tenants, run)? {
        (
            terms.degenerate_pairs,
            terms.degenerate,
            terms.rotation_shift,
        ) = (Some(got.pairs), got.part, got.rotation_shift);
    }
    Ok(terms)
}

/// Σ ⟨t_i, product(t_j)⟩ of a PC-QD state (the step's doc, stage 4).
///
/// Every coordinate's [`qd_pc_hessian_product`] at `pc`'s floor, `at`'s
/// point and roots, and `wz`'s W and z^c, into `carve`'s products, paired
/// with `at`'s stacks (ḣ, Ḃ and every root's ċ) by three gemms and read
/// ([`pairing`]); each ket's kept and smallest t* over the coordinates
/// beside it. Each direction's weight slot is its coordinate's, answered
/// by ṗ; a partner is the Schur lift's alone and takes none. A chunk the
/// product refuses for a block (`docs/nevpt2_hessian.md`, "PC") is taken
/// again a direction at a time, then each pair of the coordinates refused
/// alone with one as the other's partner, every refused block named in
/// one error. Each of `carve`'s host ends is home again after. Beside the
/// terms, E_corr\[W\] = Σ W_rs H_eff,rs at the point, the degenerate
/// pairs' canonical energy.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch;
/// [`qd_pc_hessian_product`]'s, but a direction's refused blocks, which
/// are collected: `Numerical` naming every refused pair of coordinates
/// with its blocks; [`lift_refusal`]'s; a gemm's or a read's failure.
fn qd_pc_product<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    pc: Pc,
    wz: Wz<'_>,
    carve: &mut QdCarve<'_>,
    run: Run<'_, '_, '_, D>,
) -> Result<(QdTerms, f64)> {
    let QdCarve {
        products,
        paired,
        info,
        h_info: host_info,
        h_hvp,
        ..
    } = carve;
    let (f, stacks) = (at.f, at.stacks);
    let (weights, vectors) = (at.weights, at.vectors);
    let (w, w_dot) = (wz.w, wz.w_dot);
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
    // `from`, `count` directions.
    let mut call = |d: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                    d_w: Option<&[f64]>,
                    p: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                    (from, count): (usize, usize)| {
        qd_pc_hessian_product(
            held.gpu(GPU0),
            f,
            at.point_mo,
            (&mut *run.sigma, at.strings),
            (weights, vectors),
            (w, wz.z),
            (BATCH, pc.floor, pc.lwork),
            (d.0, d.1, d.2, d_w),
            p,
            &mut part_mut(&mut *products, from, count * len),
            (&mut *run.end, &mut *host_info, &mut *run.h_work, run.pool),
            &mut *run.work,
            &mut *info,
        )
    };
    let got = match call(stacks, slot(None), (none, none, none), (0, k)) {
        Ok(got) => got,
        Err(e) if e.kind == ErrorKind::Numerical && e.message.contains(BLOCKS) => {
            // Each direction alone, then each pair of the refused as each
            // other's partners.
            let mut refused = Vec::new();
            let mut named = Vec::new();
            for i in 0..k {
                match call(one(i), slot(Some(i)), (none, none, none), (k, 1)) {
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
                    match call(one(i), slot(Some(i)), one(j), (k, 1)) {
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
    let per_ket: Vec<Vec<[Lift; 8]>> = (got.lifts.iter()).map(|l| l.lifts.clone()).collect();
    lift_refusal(&per_ket, pc.keyed, true)?;
    let hvp = pairing(held, at, rd, &*products, &mut *paired, h_hvp)?;
    let lift_step: Vec<[Option<f64>; 8]> = (0..n)
        .map(|ket| least_steps(per_ket.iter().map(|d| &d[ket])))
        .collect();
    Ok(terms(&got.adjoint.walked, w, hvp, lift_step, got.p_dot))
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
