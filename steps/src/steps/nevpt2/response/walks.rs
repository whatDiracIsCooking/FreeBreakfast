//! `nevpt2_response`'s class walks, each the contraction's, SC's or PC's,
//! its widest batch the scratch holds: one root's backwards
//! ([`walk_back`]), and a QD state's forward ([`forward`]), backwards at
//! W ([`backwards`]) and its coupling's D^PT2 ([`density`]), PC's each at
//! the run's floor ([`HessianTable::floor`](crate::HessianTable::floor)).

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{GpuResources, HostSliceMut, PartMut};
use fb_mcscf::nevpt2::adjoint::Built;
use fb_mcscf::nevpt2::integrals::{BlockSource, Counts, LambdaTarget};
use fb_mcscf::nevpt2::pc_lift::KEPT;
use fb_mcscf::nevpt2::qd_adjoint::{QdBuilt, SeedHandoff};
use fb_mcscf::nevpt2::sc::{Batch, Class, ClassEnergies, ClassEnergy};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::nevpt2::{pc, pc_adjoint, qd, sc_adjoint};

/// The class walk backwards over `built`'s inputs and the blocks `blocks`
/// (`built`'s own, or the streamed source over B's host end), SC's or
/// PC's (`pc`) at `floor`
/// ([`HessianTable::floor`](crate::HessianTable::floor): `[hessian]
/// pc_floor` in a Hessian's or a cubic's run, else the energy's 0), its
/// widest batch the scratch holds; PC's dropped counts into `dropped`, its
/// energies handed back as SC's, the norms and amplitudes empty, which is
/// all the Lagrangian reads of them. In a Hessian's or a cubic's run
/// (`hessian`) PC's classes kept below [`KEPT`] of their metrics' largest
/// eigenvalues are refused here, before the Lagrangian is solved
/// (`docs/nevpt2_hessian.md`, "PC").
///
/// # Errors
/// The walk's; in a Hessian's or a cubic's run under PC, `Numerical` naming every
/// class kept below [`KEPT`], its kept, and the `[hessian] pc_floor` of
/// [`KEPT`] that cuts it.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn walk_back<'a>(
    (pc, floor, hessian): (bool, f64, bool),
    (gpu, counts, (built, blocks), bars): (
        &fb_core_gpu::device::GpuResources,
        &fb_mcscf::nevpt2::integrals::Counts,
        (&Built<'_>, &impl BlockSource),
        &mut EnergyBars<'_>,
    ),
    (lambda, host, scratch): (
        impl LambdaTarget,
        &mut Option<fb_core_gpu::budget::PinnedScratch<'a, f64>>,
        &mut PartMut<'_, f64>,
    ),
    (host_info, info): (
        &mut Option<fb_core_gpu::budget::PinnedScratch<'_, i32>>,
        &mut fb_core_gpu::budget::DeviceScratch<'_, i32>,
    ),
    dropped: &mut [u64; 8],
) -> Result<ClassEnergies> {
    let inputs = built.inputs();
    if !pc {
        return sc_adjoint::class_energies_adjoint(
            gpu,
            counts,
            blocks,
            &inputs,
            Batch::Budget,
            bars,
            lambda,
            host,
            scratch,
        );
    }
    let e = pc_adjoint::class_energies_adjoint(
        gpu,
        counts,
        blocks,
        &inputs,
        Batch::Budget,
        floor,
        bars,
        lambda,
        host,
        host_info,
        scratch,
        info,
    )?;
    for (to, class) in dropped.iter_mut().zip(&e.classes) {
        *to = class.dropped as u64;
    }
    if hessian {
        thin_kept(&e.classes)?;
    }
    Ok(ClassEnergies {
        classes: e.classes.map(|c| ClassEnergy {
            norm: 0.0,
            energy: c.energy,
            amplitudes: Vec::new(),
        }),
        total: e.total,
    })
}

/// The one-root PC Hessian's refusal of a thin kept class
/// (`docs/nevpt2_hessian.md`, "PC"): every class whose smallest kept
/// metric eigenvalue is positive and under [`KEPT`] of its largest, named
/// in one `Numerical` with its kept; a class with no kept mode is the
/// walk's to refuse, and Sijrs has no metric.
///
/// # Errors
/// `Numerical` as above.
fn thin_kept(classes: &[pc::ClassEnergy; 8]) -> Status {
    let thin: Vec<String> = (Class::ALL.iter().zip(classes))
        .filter(|(_, c)| c.kept > 0.0 && c.kept < KEPT)
        .map(|(class, c)| format!("{class:?} keeps {:.3e}", c.kept))
        .collect();
    match thin.is_empty() {
        true => Ok(()),
        false => Err(Error::numerical(format!(
            "nevpt2_response: the PC-NEVPT2 Hessian is not attainable where a class keeps a \
             metric eigenvalue under {KEPT:e} of its largest: {}; a [hessian] pc_floor of \
             {KEPT:e} cuts it",
            thin.join(", ")
        ))),
    }
}

/// E\[W\]'s builders and a forward QD walk over the Lagrangian's tenants
/// `lagrange`: `Tenants::qd_forward` with B lent (the resident layout,
/// `layout_past`'s), the walk handed the builders' own blocks, or
/// `Tenants::qd_forward_rows` with B's pinned host end, by value (the
/// streamed layout, `layout`'s), handed the streamed source; the walk is spelled once,
/// `|gpu, built, blocks, host, scratch| body`, `blocks` either.
macro_rules! qd_forward {
    (
        $lagrange:expr, $gpu:expr, $integrals:expr, $roots:expr, $weights:expr,
        |$g:ident, $built:ident, $blocks:ident, $host:ident, $scratch:ident| $body:expr
    ) => {{
        use fb_mcscf::nevpt2::adjoint::BRead;
        let (h_mo, b) = $integrals;
        match Into::<BRead<'_, '_, _>>::into(b) {
            BRead::Owned(b) => $lagrange.qd_forward_rows(
                $gpu,
                (h_mo, b),
                $roots,
                $weights,
                |$g, $built, $blocks, $host, $scratch| $body,
            ),
            BRead::Lent(b_mo) => $lagrange.qd_forward(
                $gpu,
                (h_mo, b_mo),
                $roots,
                $weights,
                |$g, $built, $host, $scratch| {
                    let $blocks = &$built.blocks();
                    $body
                },
            ),
        }
    }};
}
pub(in crate::steps::nevpt2) use qd_forward;

/// E\[W\]'s n² elements forward, `M n + N` as the walk's pair inputs: each
/// element's total C_MN, its eight classes' energies and PC's dropped
/// counts (0 under SC); and the smallest perturber denominator over every
/// state's kept perturbers, SC's `|Δ_t + H_t / N_t|`, PC's `|λ_k + Δ_t|`
/// (`fb_mcscf::nevpt2::qd::sc_effective_hamiltonian_with_denominator`,
/// `pc_effective_hamiltonian_with_denominator_into`); none under the uniform space.
pub(in crate::steps::nevpt2) struct Elements {
    pub(super) totals: Vec<f64>,
    pub(super) classes: Vec<[f64; 8]>,
    pub(super) dropped: Vec<[u64; 8]>,
    pub(super) min_denominator: Option<f64>,
}

/// The QD walk forward over `built`'s pairs and the blocks `blocks`
/// (`built`'s own, or the streamed source over B's host end), SC's
/// (`pc` `None`), its kets and norms in the span `perturbers`
/// ([`Tenants::h_perturbers`](super::tenants::Tenants::h_perturbers)), or
/// PC's at the floor `pc` holds, each class's U in `perturbers` (the
/// step's PC span), its widest batch the scratch holds.
///
/// # Errors
/// The walk's: a PC refusal naming the class and the state among them.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn forward<H, I>(
    pc: Option<f64>,
    (gpu, counts, built, blocks): (&GpuResources, &Counts, &QdBuilt<'_>, &impl BlockSource),
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info, perturbers): (&mut Option<I>, &mut DeviceScratch<'_, i32>, &mut [f64]),
) -> Result<Elements>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let pairs: Vec<_> = built.pairs().into_iter().map(Some).collect();
    let energies = |e: &[f64; 8]| *e;
    let Some(floor) = pc else {
        let (got, min_denominator) = qd::sc_effective_hamiltonian_with_denominator_into(
            gpu,
            counts,
            blocks,
            &pairs,
            Batch::Budget,
            perturbers,
            host,
            scratch,
        )?;
        let got: Vec<_> = got.into_iter().flatten().collect();
        return Ok(Elements {
            totals: got.iter().map(|e| e.total).collect(),
            classes: (got.iter())
                .map(|e| energies(&e.classes.each_ref().map(|c| c.energy)))
                .collect(),
            dropped: got.iter().map(|_| [0; 8]).collect(),
            min_denominator: Some(min_denominator),
        });
    };
    let (got, min_denominator) = qd::pc_effective_hamiltonian_with_denominator_into(
        gpu,
        counts,
        blocks,
        &pairs,
        Batch::Budget,
        floor,
        perturbers,
        host,
        host_info,
        scratch,
        info,
    )?;
    let got: Vec<_> = got.into_iter().flatten().collect();
    Ok(Elements {
        totals: got.iter().map(|e| e.total).collect(),
        classes: (got.iter())
            .map(|e| energies(&e.classes.each_ref().map(|c| c.energy)))
            .collect(),
        dropped: (got.iter())
            .map(|e| e.classes.each_ref().map(|c| c.dropped as u64))
            .collect(),
        min_denominator: Some(min_denominator),
    })
}

/// The QD walk backwards at each seed's H̄ = `ws[s]`, one walk over
/// `built`'s pairs and the blocks `blocks` (`built`'s own, or the streamed
/// source), SC's (`pc` `None`) or PC's at the floor `pc` holds, onto each
/// seed's bars and Λ target and the seeded hand-off the Lagrangian gives
/// it (`sc_effective_hamiltonian_adjoint_seeds`, its kets, their bars and
/// the pairs' norms in the span `perturbers`;
/// `pc_effective_hamiltonian_adjoint_seeds`).
///
/// # Errors
/// The walk's.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn backwards<'a, L: LambdaTarget>(
    pc: Option<f64>,
    ws: &[&[f64]],
    (gpu, counts, (built, blocks), bars): (
        &GpuResources,
        &Counts,
        (&QdBuilt<'_>, &impl BlockSource),
        &mut [&mut [EnergyBars<'_>]],
    ),
    (lambdas, handoff, host, scratch): (
        &mut [L],
        &mut SeedHandoff<'_>,
        &mut Option<PinnedScratch<'a, f64>>,
        &mut PartMut<'_, f64>,
    ),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
) -> Result<()> {
    let pairs = built.pairs();
    if let Some(floor) = pc {
        pc_adjoint::pc_effective_hamiltonian_adjoint_seeds(
            gpu,
            counts,
            blocks,
            &pairs,
            ws,
            Batch::Budget,
            floor,
            bars,
            lambdas,
            &mut *handoff,
            (host, host_info),
            scratch,
            info,
        )?;
    } else {
        sc_adjoint::sc_effective_hamiltonian_adjoint_seeds(
            gpu,
            counts,
            blocks,
            &pairs,
            ws,
            Batch::Budget,
            bars,
            lambdas,
            &mut *handoff,
            perturbers,
            host,
            scratch,
        )?;
    }
    Ok(())
}

/// D^PT2 at T `t` into `d_pt2`, `n_mo²` (`docs/nevpt2_gradient.md`, "The
/// coupling") over the blocks `blocks` (`built`'s own, or the streamed
/// source): SC's (`pc` `None`), the QD walk forward over the diagonal
/// pairs alone, its kets and norms in the span `perturbers` as
/// [`forward`]'s, whose first-order kets
/// [`fb_mcscf::nevpt2::nac::sc_pt2_transition_density`] then takes over
/// every pair; PC's at the floor `pc` holds,
/// [`fb_mcscf::nevpt2::nac::pc_pt2_transition_density_into`] over every
/// pair, which walks each state's own Sr, Si and Sir, each class's U in
/// `perturbers`, and holds no amplitude past its batch.
///
/// # Errors
/// The walks'.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn density<H, I>(
    pc: Option<f64>,
    (gpu, counts, (built, blocks), t): (
        &GpuResources,
        &Counts,
        (&QdBuilt<'_>, &impl BlockSource),
        &[f64],
    ),
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info, perturbers): (&mut Option<I>, &mut DeviceScratch<'_, i32>, &mut [f64]),
    d_pt2: &mut DeviceScratch<'_, f64>,
) -> fb_core::error_handling::Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    use fb_mcscf::nevpt2::nac::{pc_pt2_transition_density_into, sc_pt2_transition_density};
    let all = built.pairs();
    let n = t.len().isqrt();
    let every: Vec<_> = all.iter().copied().map(Some).collect();
    let diagonal: Vec<_> = (0..n * n)
        .map(|at| (at / n == at % n).then_some(all[at]))
        .collect();
    let Some(floor) = pc else {
        qd::sc_effective_hamiltonian_with_denominator_into(
            gpu,
            counts,
            blocks,
            &diagonal,
            Batch::Budget,
            perturbers,
            host,
            scratch,
        )?;
        let per = |&c| fb_mcscf::nevpt2::sc::perturbers(c, counts);
        let total: usize = Class::ALL.iter().map(per).sum();
        return sc_pt2_transition_density(
            gpu,
            counts,
            blocks,
            &every,
            &perturbers[..n * total],
            t,
            Batch::Budget,
            host,
            scratch,
            d_pt2,
        );
    };
    pc_pt2_transition_density_into(
        gpu,
        counts,
        blocks,
        &every,
        t,
        Batch::Budget,
        floor,
        perturbers,
        host,
        host_info,
        scratch,
        info,
        d_pt2,
    )
}
