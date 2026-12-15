//! `nevpt2_response`'s QD state (`docs/nevpt2_gradient.md`, "The QD
//! functional and its Lagrangian"): [`solve`], the QD walks forward
//! ([`forward`]) and backwards at W ([`backwards`](super::walks::backwards)), SC's or PC's at the
//! energy's floor, 0, H_eff's eigenpairs from the forward's elements
//! (`fb_mcscf::nevpt2::qd::heff`), the state's part of the `Output` ([`set`]) and of its record.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::BMo;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants, state};
use fb_mcscf::nevpt2::qd::heff;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

use fb_core::error_handling::Error;
use fb_core_gpu::budget::{Budget, HeapSlab};
use serde::{Deserialize, Serialize};

use super::Nevpt2ResponseStep;
use super::dynamic::Weighted;
use super::files::{Nevpt2ResponseOutput, RECORD, Report};
use super::walks::{Elements, forward, qd_forward};
use crate::bus::Shared;
use crate::registry::Entry;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::Hessian;

/// A QD coupling's scratch and lease, its point's space and active-space
/// integrals, and `[nac] mult_ediff`, which [`solve`] hands to
/// `nac::solve`.
pub(super) type Coupling<'s, 'i> = (
    (super::nac::Spans, &'s Lease<'s>),
    ((usize, usize), (f64, &'i ActiveSpaceInto<'i>)),
    bool,
);

/// QD state `k`'s Lagrangian into `out`; of a QD coupling, `nac::solve`'s
/// three Z-vectors in its place, the weights its (`docs/nevpt2_gradient.md`,
/// "Steps"): E\[W\]'s elements [`forward`] on the Lagrangian's tenants,
/// H_eff's eigenpairs (`fb_mcscf::nevpt2::qd::heff`) and W = u_k u_kᵀ ([`state`]), then
/// [`Tenants::qd_lagrangian`] at W over the walk backwards (with
/// dynamic weights the `dynamic` roots' G and Z-vectors first,
/// [`Roots::solve`](super::dynamic::Roots::solve), their residuals into the state's, and
/// [`Tenants::qd_lagrangian_dynamic`] over them), its
/// multipliers into the host ends `z_o` and `z_c` and z^c, the sums'
/// h̄ and X into `adjoint` and Λ into `out`'s, on the host, and the rest
/// by [`set`].
///
/// # Errors
/// The walks', [`state`]'s (`Numerical` for a state within 1e-8 of
/// another), [`Roots::solve`](super::dynamic::Roots::solve)'s and [`Tenants::qd_lagrangian`]'s or
/// [`Tenants::qd_lagrangian_dynamic`]'s; of a coupling `nac::solve`'s.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, the walk and its ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
pub(super) fn solve<'a>(
    out: &mut Nevpt2ResponseOutput,
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), integrals, (strings, vectors), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, BMo<'_>),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (pc, counts, k, coupling, dynamic): (
        bool,
        &Counts,
        usize,
        Option<Coupling<'_, '_>>,
        Option<Weighted<'_, '_>>,
    ),
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    adjoint: (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (z_o, z_c): (&mut [f64], &mut [f64]),
    (host_info, info): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
    ),
) -> Result<()> {
    if let Some((spans, space, mult_ediff)) = coupling {
        return super::nac::solve(
            out,
            (lagrange, spans),
            (manager, at),
            held,
            ((c, h), integrals, (strings, vectors), (weights, energies)),
            space,
            (pc, counts, mult_ediff, dynamic),
            (relaxed, diagonal, tolerance),
            adjoint,
            (z_o, z_c),
            (host_info, info),
        );
    }
    let mut dynamic = dynamic;
    if let Some((roots, space)) = dynamic.as_mut() {
        roots.solve(
            (manager, at),
            held,
            ((c, h), (strings, &vectors), *space),
            relaxed,
            (diagonal, tolerance),
            &mut out.residuals,
        )?;
    }
    let dynamic = dynamic.as_ref().map(|(roots, _)| roots.dynamic(energies));
    let elements = qd_forward!(
        lagrange,
        held.gpu(GPU0),
        integrals,
        (strings, vectors),
        weights,
        |gpu, built, blocks, host, scratch| {
            forward(
                pc,
                (gpu, counts, built, blocks),
                (host, scratch),
                (&mut *host_info, &mut *info),
            )
        }
    )?;
    let (eigenvalues, eigenvectors) = heff(energies, &elements.totals);
    let (w, heff_gap) = state(&eigenvalues, &eigenvectors, k)?;
    let n = weights.len();
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let got = super::dynamic::lagrangian(
        lagrange,
        (manager, at),
        held,
        (c, h, integrals.0, integrals.1),
        (strings, vectors),
        (weights, energies, &w),
        (pc, counts, host_info, info),
        (relaxed, diagonal, tolerance),
        (adjoint.0, (&mut out.lambda[..]).into(), adjoint.1),
        (&mut out.zc[..], z_o, z_c, &mut theta[..], &mut zeta[..]),
        dynamic.as_ref(),
    )?;
    let spectrum = (&eigenvalues[..], heff_gap);
    set(
        out,
        &got,
        (&w, weights, energies),
        (&zeta, &theta),
        spectrum,
        &elements,
    );
    Ok(())
}

/// The state's part of `out` and its report from the Lagrangian's answer
/// `got` at `w`: ρ, ζ's pair matrix from every pair's `zeta`, Θ every
/// pair from the rotating ones' `theta` over `weights`, the CASSCF roots'
/// `energies` (their smallest gap), H_eff's `eigenvalues`, its gap
/// `heff_gap`, the `elements` (the state's classes Σ_MN W_MN C^k_MN,
/// each class's most dropped modes over the elements and their smallest
/// perturber denominator), Σ_M ρ_M E_M as
/// `e_casscf` and the classes' sum as `e_corr`.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's answer, the multipliers and the spectrum"
)]
pub(super) fn set<T>(
    out: &mut Nevpt2ResponseOutput,
    got: &QdLagrangian<T>,
    (w, weights, energies): (&[f64], &[f64], &[f64]),
    (zeta, theta): (&[f64], &[f64]),
    (eigenvalues, heff_gap): (&[f64], f64),
    elements: &Elements,
) {
    let n = weights.len();
    let mut classes = [0.0; 8];
    let mut dropped = [0u64; 8];
    for (at, (element, cut)) in elements.classes.iter().zip(&elements.dropped).enumerate() {
        let weight = w[at % n + n * (at / n)];
        for k in 0..8 {
            classes[k] += weight * element[k];
            dropped[k] = dropped[k].max(cut[k]);
        }
    }
    out.classes.copy_from_slice(&classes);
    out.dropped.copy_from_slice(&dropped);
    // ρ = diag W, not the mix: with dynamic weights q and u join the mix
    // and leave the energy.
    let e_casscf = (0..n).map(|r| w[r + n * r] * energies[r]).sum();
    let mut root_gap = f64::INFINITY;
    for r in 0..n {
        for s in r + 1..n {
            root_gap = root_gap.min((energies[s] - energies[r]).abs());
        }
    }
    out.report = Report {
        e_casscf,
        e_corr: classes.iter().sum(),
        phi: got.phi,
        max_zc: got.multipliers.max_z,
        min_inactive_gap: got.multipliers.min_gap,
        residual: got.residual,
        products: got.products,
        asymmetry: got.asymmetry,
    };
    let Some(q) = out.qd.as_mut() else {
        return;
    };
    q.eigenvalues.copy_from_slice(eigenvalues);
    q.mix.copy_from_slice(&got.mix);
    multipliers(weights, zeta, theta, (&mut q.pairs, &mut q.theta));
    q.report = QdReport {
        max_zeta: zeta.iter().fold(0.0, |m, z| m.max(z.abs())),
        root_gap,
        heff_gap,
        min_denominator: elements.min_denominator,
    };
}

/// The Lagrangian's ζ (every pair r < s) and Θ (the rotating pairs'
/// over `weights`) as the derivative pass takes them
/// (`fb_mcscf::gradient::Tenants::with_adjoint`): ζ's pair matrix into
/// `pairs`, `n²`, ζ_sr at `r + n s` for r < s and 0 elsewhere, and Θ every
/// pair r < s into `theta_into`, 0 at a pair of equal weights.
pub(in crate::steps::nevpt2) fn multipliers(
    weights: &[f64],
    zeta: &[f64],
    theta: &[f64],
    (pairs, theta_into): (&mut [f64], &mut [f64]),
) {
    let n = weights.len();
    pairs.fill(0.0);
    theta_into.fill(0.0);
    let (mut at, mut rotated) = (0, 0);
    for r in 0..n {
        for s in r + 1..n {
            pairs[r + n * s] = zeta[at];
            at += 1;
        }
    }
    for (at, rotates) in rotating_pairs(weights).enumerate() {
        if rotates {
            theta_into[at] = theta[rotated];
            rotated += 1;
        }
    }
}

/// A QD state's part of the answer (`docs/nevpt2_gradient.md`, "The QD
/// functional and its Lagrangian"), over the n roots.
pub(crate) struct Qd {
    /// The state K, H_eff's eigenvalues ascending.
    pub(super) state: usize,
    /// H_eff's eigenvalues, ascending, hartree.
    pub(super) eigenvalues: HeapSlab<f64>,
    /// The mix ρ = diag W, the derivative pass's.
    pub(super) mix: HeapSlab<f64>,
    /// ζ's pair matrix, `n²`, ζ_sr at `r + n s` for r < s, 0 elsewhere
    /// (`fb_mcscf::gradient::Tenants::with_adjoint`'s `pairs`).
    pub(super) pairs: HeapSlab<f64>,
    /// Θ every pair r < s in lexicographic order, 0 at a pair of equal
    /// weights.
    pub(super) theta: HeapSlab<f64>,
    pub(super) report: QdReport,
}

/// A QD state's scalars.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct QdReport {
    /// The largest |ζ_sr|.
    pub(super) max_zeta: f64,
    /// The smallest gap between two CASSCF roots, hartree: ζ and t divide
    /// by it.
    pub(super) root_gap: f64,
    /// H_eff's smallest gap, hartree: u_K's derivative divides by it.
    pub(super) heff_gap: f64,
    /// The smallest perturber denominator over every state's kept
    /// perturbers, hartree, SC's `|Δ_t + H_t / N_t|` and PC's
    /// `|λ_k + Δ_t|` (`docs/nevpt2_hessian.md`, "The QD Hessian", its "What
    /// divides, and each one's refusal": reported, never refused).
    pub(super) min_denominator: f64,
}

/// A QD state's part of the record.
#[derive(Serialize, Deserialize)]
pub(super) struct QdRecord {
    state: usize,
    eigenvalues: Vec<f64>,
    mix: Vec<f64>,
    pairs: Vec<f64>,
    theta: Vec<f64>,
    #[serde(flatten)]
    report: QdReport,
}

/// `[casscf] nroots`, and past one root the QD state's part of the
/// `Output` on the heap, the state `[nac] states`' bra, else `[gradient]
/// root`, else `[hessian] root` (the eigenvector step's state), else 0:
/// H_eff's eigenvalues, the mix and Θ a root or pair each, ζ's pair matrix
/// `nroots²`.
pub(super) fn budget(shared: &Shared, budget: &Budget<'_>) -> (usize, Option<Qd>) {
    let r = shared.options::<CasscfStep>().nroots;
    let root = (shared.options::<Gradient<Scf>>().root)
        .or(shared.options::<Hessian<Scf>>().root)
        .unwrap_or(0);
    let qd = (r > 1).then(|| Qd {
        state: super::nac::states(&shared.config).map_or(root, |s| s.0),
        eigenvalues: budget.heap(r),
        mix: budget.heap(r),
        pairs: budget.heap(r * r),
        theta: budget.heap(r * (r - 1) / 2),
        report: QdReport::default(),
    });
    (r, qd)
}

/// `q`'s part of `nevpt2_response.json`.
pub(super) fn record(q: &Qd) -> QdRecord {
    QdRecord {
        state: q.state,
        eigenvalues: q.eigenvalues.to_vec(),
        mix: q.mix.to_vec(),
        pairs: q.pairs.to_vec(),
        theta: q.theta.to_vec(),
        report: q.report,
    }
}

/// The record's QD part `got` read back into `into`, the config's.
///
/// # Errors
/// `InvalidConfig` naming the step's table and the file where it is
/// another QD state, over another count of roots, or none where the config
/// has one, or the other way round.
pub(super) fn read_back(got: Option<QdRecord>, into: Option<&mut Qd>) -> Result<()> {
    let of = |state: Option<(usize, usize)>| {
        state.map_or("no QD state".to_owned(), |(k, n)| {
            format!("QD state {k} over {n} roots")
        })
    };
    let shape = |g: &QdRecord| (g.state, g.mix.len(), g.pairs.len(), g.theta.len());
    let want = into
        .as_ref()
        .map(|q| (q.state, q.mix.len(), q.pairs.len(), q.theta.len()));
    if got.as_ref().map(shape) != want
        || got
            .as_ref()
            .is_some_and(|g| g.eigenvalues.len() != g.mix.len())
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {}, not the config's {}",
            Nevpt2ResponseStep::TABLE,
            of(got.as_ref().map(|g| (g.state, g.mix.len()))),
            of(want.map(|w| (w.0, w.1)))
        )));
    }
    if let (Some(g), Some(q)) = (got, into) {
        q.eigenvalues.copy_from_slice(&g.eigenvalues);
        q.mix.copy_from_slice(&g.mix);
        q.pairs.copy_from_slice(&g.pairs);
        q.theta.copy_from_slice(&g.theta);
        q.report = g.report;
    }
    Ok(())
}

/// The QD state's line of the step's report.
pub(super) fn line(q: &Qd) -> String {
    format!(
        "nevpt2_response: QD state {} of H_eff's {:?}, mix {:?}; max |ζ| {:.3e}, root gap {:.3e}, \
         H_eff gap {:.3e}, smallest denominator {:.3e}",
        q.state,
        &q.eigenvalues[..],
        &q.mix[..],
        q.report.max_zeta,
        q.report.root_gap,
        q.report.heff_gap,
        q.report.min_denominator
    )
}
