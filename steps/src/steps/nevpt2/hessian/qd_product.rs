//! `nevpt2_hessian_response`'s QD product (the step's doc, stage 4), in a
//! module of its own beside the step's body and the one-root product,
//! which would pass their length's cap with it: every coordinate's
//! [`qd_sc_hessian_product`] paired with the stacks, the pairs of
//! coordinates breaking a ket's symmetry taken again as each other's
//! partners ([`stages`]), and the report the body hands out.

mod stages;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::device::{DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::hessian::clusters;
use fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product;
use stages::{Lens, breaking, pair_with, partnered};

use super::coordinates::Found;
use super::eigenvector::Nevpt2EigenvectorResponseOutput;
use super::files::Report;
use super::product::{At, Product, Run, Wz};
use super::qd_pairs::QdCarve;
use super::refusals::{Rounding, rounding};
use super::tenants::{BATCH, down};
use crate::steps::GPU0;
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;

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

/// Σ ⟨t_i, product(t_j)⟩ of a QD state (the step's doc, stage 4).
///
/// Every coordinate's [`qd_sc_hessian_product`] at `at`'s point and
/// roots and `wz`'s W and z^c, into `carve`'s products, paired with `at`'s
/// stacks (ḣ, Ḃ and every root's ċ) by three gemms ([`pair_with`]); then,
/// per ket, every pair of coordinates both breaking its symmetry
/// ([`breaking`]), taken again as each other's partners ([`partnered`]),
/// each pair's two elements replaced. Each direction's weight slot is its
/// coordinate's, `None` at fixed weights; a partner takes none. Each of
/// `carve`'s host ends is home again after; `run`'s slabs are the pair
/// walks' rows'.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch;
/// [`qd_sc_hessian_product`]'s, but a pair's `Numerical`, which is
/// collected: `Numerical` naming every refused pair with its message;
/// SC's conditioning refusal after the whole product, before the pairs,
/// [`rounding`]'s; a gemm's, a copy's or a read's failure.
pub(super) fn qd_product<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    wz: Wz<'_>,
    carve: &mut QdCarve<'_>,
    run: Run<'_, '_, '_, D>,
) -> Result<QdTerms> {
    let mut run = run;
    let (stacks, roots) = (at.stacks, at.weights.len());
    let h_hvp = (carve.h_hvp.take()).expect("the pairing's host end is home");
    let l = Lens::of(at)?;
    let (k, len) = (l.k, l.len);
    let none = part(&stacks.0, 0, 0);
    let got = qd_sc_hessian_product(
        held.gpu(GPU0),
        at.f,
        at.point_mo,
        (&mut *run.sigma, at.strings),
        (at.weights, at.vectors),
        (wz.w, wz.z),
        BATCH,
        (stacks.0, stacks.1, stacks.2, wz.w_dot),
        (none, none, none),
        &mut part_mut(&mut carve.products, 0, k * len),
        (&mut *run.end, &mut *run.h_work, run.pool),
        &mut *run.work,
    )?;
    let rounding = rounding(got.reports.iter().map(|r| &r.kets[..]))?;
    let p_dot = got.p_dot.clone();
    let mut pair_p_dot = Vec::new();
    let all = part(&carve.products, 0, k * len);
    pair_with(held.gpu(GPU0), at, &l, &all, k, &mut carve.paired)?;
    let h_hvp = down(held, h_hvp, &carve.paired, k * k)?;
    let mut hvp = h_hvp[..k * k].to_vec();
    let mut h_hvp = Some(h_hvp);

    // The pairs, per ket, as each other's partners: directions (t_j, t_i),
    // partners (t_i, t_j).
    let pairs = breaking(&got.reports);
    let (mut defect, mut refused) = (0.0_f64, String::new());
    for &(i, j) in &pairs {
        let got = match partnered(held, at, wz, &l, [i, j], carve, run.again()) {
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
        let two = part(&carve.products, k * len, 2 * len);
        pair_with(held.gpu(GPU0), at, &l, &two, 2, &mut carve.paired)?;
        let read = down(
            held,
            h_hvp.take().expect("the pairing's host end is home"),
            &carve.paired,
            2 * k,
        )?;
        hvp[i + k * j] = read[i];
        hvp[j + k * i] = read[k + j];
        if wz.w_dot.is_some() {
            pair_p_dot.push(((i, j), got.p_dot[..roots].to_vec()));
            pair_p_dot.push(((j, i), got.p_dot[roots..2 * roots].to_vec()));
        }
        h_hvp = Some(read);
    }
    carve.h_hvp = h_hvp;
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
        coupling_asymmetry: None,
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
