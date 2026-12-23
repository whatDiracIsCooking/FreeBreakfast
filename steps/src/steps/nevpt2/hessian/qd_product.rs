//! `nevpt2_hessian_response`'s QD product (the step's doc, stage 4), in a
//! module of its own beside the step's body and the one-root product,
//! which would pass their length's cap with it: every coordinate's
//! [`qd_sc_hessian_product`] paired with the stacks, the pairs of
//! coordinates breaking a ket's symmetry taken again as each other's
//! partners, and the report the body hands out.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::{breaking_pairs, clusters};
use fb_mcscf::nevpt2::hessian_product::{product_len, qd_sc_hessian_product};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;

use super::coordinates::Found;
use super::eigenvector::Nevpt2EigenvectorResponseOutput;
use super::files::Report;
use super::product::Product;
use super::refusals::{Rounding, rounding};
use super::tenants::{BATCH, down};
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;
use crate::steps::{GPU0, OP_N, OP_T};

/// What a QD state's product hands the step: Σ ⟨t_i, product(t_j)⟩, `k ×
/// k` column-major, (i, j) at `i + k j`, not symmetrized; under SC the
/// pairs taken again as each other's partners and the largest accepted
/// defect over every ket's and every coupling's, 0 when none; under PC,
/// none and 0, and per ket each class's smallest kept metric eigenvalue
/// over its largest and smallest t* over the coordinates, bohr, `None`
/// where nothing lifts, in `Class::ALL`'s order; under SC each root W weighs its largest
/// rounding bound ([`rounding`]), none under PC; and ṗ, the tangent of
/// the weights' explicit derivative p along each coordinate's t_j
/// (`p_dot`, `k × n` at `j n + r`, empty at fixed weights), each pair's
/// partnered one beside it (`pair_p_dot`, ṗ(t_j) with t_i its partner for
/// the element (i, j)); under PC the degenerate pairs, their part (`k ×
/// k` column-major, zero where there are none) and the largest shift of
/// E_corr\[W\] in a turned basis, none, empty and 0 under SC.
pub(super) struct QdTerms {
    pub(super) hvp: Vec<f64>,
    pub(super) pairs: Vec<(usize, usize)>,
    pub(super) defect: f64,
    pub(super) kept: Option<Vec<[f64; 8]>>,
    pub(super) lift_step: Option<Vec<[Option<f64>; 8]>>,
    pub(super) rounding: Option<Vec<Rounding>>,
    pub(super) p_dot: Vec<f64>,
    pub(super) pair_p_dot: Vec<((usize, usize), Vec<f64>)>,
    pub(super) degenerate_pairs: Option<Vec<[usize; 2]>>,
    pub(super) degenerate: Vec<f64>,
    pub(super) rotation_shift: f64,
}

/// Σ ⟨t_i, product(t_j)⟩ of a QD state (the step's doc, stage 4): every
/// coordinate's [`qd_sc_hessian_product`] at the point `(h_mo, b_mo)`, the
/// roots `vectors` at `weights`, W and z^c `z`, into `products`, paired
/// with the coordinates' `stacks` (ḣ, Ḃ and every root's ċ) by three
/// gemms into `paired`; then, per ket, every pair of coordinates both
/// breaking its symmetry ([`breaking_pairs`] over that ket's reports),
/// taken again as each other's partners through `pair`'s two sets, each
/// pair's two elements replaced. `stacks`' fourth entry is the
/// coordinates' weight slot ẇ (`k × n` at `j n + r`), each direction's
/// its coordinate's, `None` at fixed weights; a partner takes none. The spans are the layout's, carved from
/// `lease` here: `products` and `paired`, `pair` and the pairing's read
/// `h_hvp`; `pool` is the step's, the pair walks' rows' slabs; `end`,
/// `h_work` and `work` are its host end, host work and device scratch.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch;
/// [`qd_sc_hessian_product`]'s, but a pair's `Numerical`, which is
/// collected: `Numerical` naming every refused pair with its message;
/// SC's conditioning refusal after the whole product, before the pairs,
/// [`rounding`]'s; a gemm's, a copy's or a read's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "qd_sc_hessian_product's, the stacks in place of the directions, and the pairing's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the products, their pairing, and the pairs, in order"
)]
pub(super) fn qd_product<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    f: &Functional,
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (h_dot, b_dot, c_dot, w_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    ([products, paired], pair, h_hvp, (lease, pool)): (
        [Span<f64>; 2],
        [Span<f64>; 2],
        Span<f64>,
        (&Lease<'_>, &HeldPool),
    ),
    (end, h_work): (&mut Option<PinnedScratch<'h, f64>>, &mut [f64]),
    work: &mut D,
) -> Result<QdTerms> {
    let (mut products, mut paired) = (lease.device(GPU0, products), lease.device(GPU0, paired));
    let [mut two, mut swap] = pair.map(|span| lease.device(GPU0, span));
    let (products, paired, two, swap) = (&mut products, &mut paired, &mut two, &mut swap);
    let stacks = (h_dot, b_dot, c_dot);
    let roots = weights.len();
    let h_hvp = lease.pinned(GPU0, h_hvp);
    let (m2, rd) = (f.n_mo() * f.n_mo(), vectors.len());
    let bq = f.counts.aux * m2;
    let k = stacks.0.len() / m2;
    let len = product_len(f, rd);
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::unsupported(format!(
                "nevpt2_hessian_response: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (ki, rows) = (
        blas("k", k)?,
        [
            blas("n_mo²", m2)?,
            blas("n_aux n_mo²", bq)?,
            blas("n n_det", rd)?,
        ],
    );
    let none = part(&stacks.0, 0, 0);
    let got = qd_sc_hessian_product(
        held.gpu(GPU0),
        f,
        point_mo,
        (&mut *sigma, strings),
        (weights, vectors),
        (w, z),
        BATCH,
        (stacks.0, stacks.1, stacks.2, w_dot),
        (none, none, none),
        &mut part_mut(products, 0, k * len),
        (&mut *end, &mut *h_work, pool),
        &mut *work,
    )?;
    let rounding = rounding(got.reports.iter().map(|r| &r.kets[..]))?;
    let p_dot = got.p_dot.clone();
    let mut pair_p_dot = Vec::new();
    // ⟨t_i, P_j⟩ over the first `count` directions of a product laid out
    // field by field (ḣ̄, then Λ̇, then ẏ), `k × count` column-major.
    let pair_with = |gpu: &GpuResources,
                     (product, count): (&Part<'_, f64>, usize),
                     into: &mut DeviceScratch<'_, f64>|
     -> Result<()> {
        let n = i32::try_from(count).unwrap_or_default();
        let lens = [m2, bq, rd];
        let mut at = 0;
        for (i, (stack, len)) in [&stacks.0, &stacks.1, &stacks.2]
            .into_iter()
            .zip(lens)
            .enumerate()
        {
            let field = part(product, at, count * len);
            let beta = if i == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_T,
                OP_N,
                ki,
                n,
                rows[i],
                1.0,
                stack,
                rows[i],
                &field,
                rows[i],
                beta,
                &mut part_mut(into, 0, k * count),
                ki,
            )?;
            at += count * len;
        }
        Ok(())
    };
    pair_with(held.gpu(GPU0), (&part(products, 0, k * len), k), paired)?;
    let h_hvp = down(held, h_hvp, paired, k * k)?;
    let mut hvp = h_hvp[..k * k].to_vec();
    let mut h_hvp = Some(h_hvp);

    // The pairs, per ket, as each other's partners: directions (t_j, t_i),
    // partners (t_i, t_j).
    let kets = got.reports.first().map_or(0, |r| r.kets.len());
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for ket in 0..kets {
        let reports: Vec<_> = (got.reports.iter()).map(|r| r.kets[ket].clone()).collect();
        for pair in breaking_pairs(&reports) {
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    let (mut defect, mut refused) = (0.0_f64, String::new());
    for &(i, j) in &pairs {
        {
            let stream = held.gpu(GPU0).stream();
            let mut at = 0;
            for (stack, l) in [(&stacks.0, m2), (&stacks.1, bq), (&stacks.2, rd)] {
                for (to, (first, second)) in [(&mut *two, (j, i)), (&mut *swap, (i, j))] {
                    stream.copy_device(&mut part_mut(to, at, l), &part(stack, first * l, l))?;
                    stream
                        .copy_device(&mut part_mut(to, at + l, l), &part(stack, second * l, l))?;
                }
                at += 2 * l;
            }
        }
        let d = (
            part(&*two, 0, 2 * m2),
            part(&*two, 2 * m2, 2 * bq),
            part(&*two, 2 * (m2 + bq), 2 * rd),
        );
        // Each direction's weight slot is its coordinate's, none at fixed
        // weights; a partner takes none (its ẇ reaches no table the walk
        // reads: `fb_mcscf::nevpt2::hessian_product`'s "The QD product").
        let d_w = w_dot.map(|w| {
            let one = |c: usize| w[c * roots..(c + 1) * roots].iter().copied();
            one(j).chain(one(i)).collect::<Vec<f64>>()
        });
        let p = (
            part(&*swap, 0, 2 * m2),
            part(&*swap, 2 * m2, 2 * bq),
            part(&*swap, 2 * (m2 + bq), 2 * rd),
        );
        let into = &mut part_mut(products, k * len, 2 * len);
        let got = qd_sc_hessian_product(
            held.gpu(GPU0),
            f,
            point_mo,
            (&mut *sigma, strings),
            (weights, vectors),
            (w, z),
            BATCH,
            (d.0, d.1, d.2, d_w.as_deref()),
            p,
            into,
            (&mut *end, &mut *h_work, pool),
            &mut *work,
        );
        let got = match got {
            Ok(got) => got,
            Err(e) if e.kind == ErrorKind::Numerical => {
                refused.push_str(&format!("; ({i}, {j}): {}", e.message));
                continue;
            }
            Err(e) => return Err(e),
        };
        for report in &got.reports {
            let kets = report.kets.iter().flat_map(|r| r.defects.iter());
            defect = (kets.chain(&report.coupling_defects)).fold(defect, |d, &x| d.max(x));
        }
        pair_with(
            held.gpu(GPU0),
            (&part(products, k * len, 2 * len), 2),
            paired,
        )?;
        let read = down(
            held,
            h_hvp.take().expect("the pairing's host end is home"),
            paired,
            2 * k,
        )?;
        hvp[i + k * j] = read[i];
        hvp[j + k * i] = read[k + j];
        if w_dot.is_some() {
            pair_p_dot.push(((i, j), got.p_dot[..roots].to_vec()));
            pair_p_dot.push(((j, i), got.p_dot[roots..2 * roots].to_vec()));
        }
        h_hvp = Some(read);
    }
    if !refused.is_empty() {
        return Err(Error::numerical(format!(
            "nevpt2_hessian_response: SC-QD-NEVPT2 has no Hessian on these coordinate pairs: \
             their empty perturbers' energy is not a quadratic form on the pair{refused}"
        )));
    }
    Ok(QdTerms {
        hvp,
        pairs,
        defect,
        kept: None,
        lift_step: None,
        rounding: Some(rounding),
        p_dot,
        pair_p_dot,
        degenerate_pairs: None,
        degenerate: Vec::new(),
        rotation_shift: 0.0,
    })
}

/// The step's report (`nevpt2_hessian_response.json`) from its parts'
/// findings: the product's, SC's or a QD state's partnered pairs and
/// defect and rounding bounds, PC's kept eigenvalues and lift steps (a
/// PC-QD state's least over its kets, and each ket's), degenerate pairs, their
/// clusters and rotation shift; the mixing step `mix`, infinite where nothing mixes;
/// the tangents' `found`, and max |θ| and ζ's `zeta_shares` a QD state's.
pub(super) fn report(
    product: &Product<'_>,
    mix: f64,
    found: &Found,
    zeta_shares: Option<f64>,
) -> Report {
    let (pairs, defect, rounding) = match product {
        Product::Sc(sc) => {
            let one = sc.reports.iter().map(std::slice::from_ref);
            (sc.pairs.len(), sc.defect, rounding(one).ok())
        }
        Product::Qd(qd) => (qd.pairs.len(), qd.defect, qd.rounding.clone()),
        Product::Pc(_) => (0, 0.0, None),
    };
    let pc = match product {
        Product::Pc(pc) => Some(pc),
        _ => None,
    };
    // A PC-QD state's degenerate pairs and rotation shift.
    let pc_qd = match product {
        Product::Qd(qd) => (qd.degenerate_pairs.as_ref()).map(|p| (p, qd.rotation_shift)),
        _ => None,
    };
    // A PC-QD state's per ket, and each class's least over its kets.
    let kets = match product {
        Product::Qd(qd) => qd.kept.as_ref().zip(qd.lift_step.as_ref()),
        _ => None,
    };
    let least = kets.map(|(kept, steps)| {
        let kept: [f64; 8] =
            std::array::from_fn(|c| (kept.iter()).fold(f64::INFINITY, |l, k| l.min(k[c])));
        let steps: [Option<f64>; 8] =
            std::array::from_fn(|c| (steps.iter()).filter_map(|s| s[c]).reduce(f64::min));
        (kept, steps)
    });
    Report {
        defect,
        pairs,
        mix_step: mix.is_finite().then_some(mix),
        max_kappa_oo: found.max_kappa_oo,
        rounding,
        kept: pc.map(|pc| pc.kept).or(least.map(|l| l.0)),
        lift_step: pc.map(|pc| pc.lift_step).or(least.map(|l| l.1)),
        ket_kept: kets.map(|k| k.0.clone()),
        ket_lift_step: kets.map(|k| k.1.clone()),
        degenerate_pairs: pc
            .map(|pc| pc.pairs.clone())
            .or(pc_qd.map(|qd| qd.0.clone())),
        degenerate_clusters: pc
            .map(|pc| clusters(&pc.pairs))
            .or(pc_qd.map(|qd| clusters(qd.0))),
        rotation_shift: pc.map(|pc| pc.rotation_shift).or(pc_qd.map(|qd| qd.1)),
        max_theta: matches!(product, Product::Qd(_)).then_some(found.max_theta),
        zeta_shares,
    }
}

/// W = R_P R_Pᵀ, `n × n` row-major (symmetric), of the QD state P
/// `lagrangian` was taken at, R_P the column P of `eigenvector`'s H_eff
/// eigenvectors: the weights term (i) and its product are at, the sign of
/// R_P cancelling.
///
/// # Errors
/// `InvalidConfig` at one root (no QD state), with no
/// `nevpt2_eigenvector_response` in the plan, or where its state is not
/// the Lagrangian's.
pub(super) fn w_of(
    lagrangian: &Nevpt2ResponseOutput,
    eigenvector: Option<&Nevpt2EigenvectorResponseOutput>,
) -> Result<Vec<f64>> {
    let (Some((state, _, _)), Some(eigenvector)) = (lagrangian.state(0), eigenvector) else {
        return Err(Error::config(
            "nevpt2_hessian_response: a QD state's product takes W = R_P R_Pᵀ from \
             nevpt2_eigenvector_response's H_eff and nevpt2_response's state; one is missing",
        ));
    };
    let (of, _, _, _) = eigenvector.report();
    if of != state {
        return Err(Error::config(format!(
            "nevpt2_hessian_response: nevpt2_response is QD state {state}'s and \
             nevpt2_eigenvector_response state {of}'s: set [gradient] root beside \
             [hessian] root"
        )));
    }
    let (values, vectors) = eigenvector.spectrum();
    let n = values.len();
    let r = &vectors[state * n..(state + 1) * n];
    Ok((0..n * n).map(|ij| r[ij / n] * r[ij % n]).collect())
}
