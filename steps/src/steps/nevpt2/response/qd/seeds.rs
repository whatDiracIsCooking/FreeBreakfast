//! `nevpt2_response`'s QD Lagrangian calls (`docs/nevpt2_gradient.md`,
//! "The QD functional and its Lagrangian", "Steps"): [`lagrangian`], one
//! W's, or the rest of one seed of [`backwards`], which walks E\[W\]
//! backwards once over QD state K's W and h_PQ's W^PQ beside a coupling;
//! and where Λ goes ([`LambdaEnd`]).

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::{BMo, BRead};
use fb_mcscf::nevpt2::integrals::{Counts, LambdaRows};
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mcscf::nevpt2::nac::pair;
use fb_mcscf::nevpt2::qd_adjoint::{QdAdjoint, SeedHandoff};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::Dynamic;

use super::super::output::Nevpt2ResponseOutput;
use super::super::walks::backwards as backwards_walk;

/// Where the Lagrangian writes Λ: on gpu0, another step's pair loop's; on
/// the host, a host Λ's; or by its rows, the step's `Output`'s seed's
/// (`Tenants::qd_lagrangian_rows`).
pub(in crate::steps::nevpt2) enum LambdaEnd<'x, 'y> {
    Device(&'x mut DeviceScratch<'y, f64>),
    Host(&'x mut [f64]),
    Rows(LambdaRows<'x>),
}

impl<'x, 'y> LambdaEnd<'x, 'y> {
    /// Λ by its rows, a host Λ's every row on the host; or the device Λ.
    pub(in crate::steps::nevpt2) fn by_rows(
        self,
    ) -> std::result::Result<LambdaRows<'x>, &'x mut DeviceScratch<'y, f64>> {
        match self {
            LambdaEnd::Host(lambda) => Ok(lambda.into()),
            LambdaEnd::Rows(lambda) => Ok(lambda),
            LambdaEnd::Device(lambda) => Err(lambda),
        }
    }
}

impl<'x, 'y> From<&'x mut DeviceScratch<'y, f64>> for LambdaEnd<'x, 'y> {
    fn from(lambda: &'x mut DeviceScratch<'y, f64>) -> Self {
        LambdaEnd::Device(lambda)
    }
}

impl<'x> From<&'x mut [f64]> for LambdaEnd<'x, '_> {
    fn from(lambda: &'x mut [f64]) -> Self {
        LambdaEnd::Host(lambda)
    }
}

impl<'x> From<LambdaRows<'x>> for LambdaEnd<'x, '_> {
    fn from(lambda: LambdaRows<'x>) -> Self {
        LambdaEnd::Rows(lambda)
    }
}

/// The QD Lagrangian at W = `w` over the walk [`backwards_walk`]:
/// [`Tenants::qd_lagrangian`], or with `dynamic` the weights' term
/// [`Tenants::qd_lagrangian_dynamic`], each with Λ on gpu0, or
/// [`Tenants::qd_lagrangian_rows`] with Λ by its rows ([`LambdaEnd`]), the steps' tests' control
/// (`DYNAMIC_CORRECTIONS_OFF`) taking W′ = 0 there; `qd::solve`'s call,
/// its arguments as those take them. With `walked`, a seed's place and
/// answer of a [`Tenants::qd_backwards_rows`] at `w` that left its h̄ in
/// `h_bar` and its Λ in `lambda` (by its rows), its rest alone,
/// [`Tenants::qd_rest_rows`]. With `extra`, (e, s), e over the packed
/// pairs, the one solve is the folded one, s e joined to its orbital
/// right-hand side ([`Tenants::qd_rest_rows`]' `extra`). From `start`, the
/// column's (Z, z, Θ) as the entries take it, the solve starts there.
///
/// # Errors
/// The calls', and `InvalidConfig` for a `walked` with Λ on gpu0.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "the Lagrangian's call, the point, W, the walk, the solve and the outputs, as it takes them"
)]
pub(in crate::steps::nevpt2) fn lagrangian<'a>(
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    (c, h_ao, h_mo, b): (
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        BRead<'_, '_, PinnedScratch<'a, f64>>,
    ),
    roots: (
        (&DeviceStringSet, &DeviceStringSet),
        (Part<'_, f64>, Parity),
    ),
    (weights, energies, w): (&[f64], &[f64], &[f64]),
    (pc, counts, host_info, info, perturbers): (
        Option<f64>,
        &Counts,
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
    solve: (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    (h_bar, lambda, x): (
        &mut DeviceScratch<'_, f64>,
        LambdaEnd<'_, '_>,
        &mut DeviceScratch<'_, f64>,
    ),
    into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64]),
    dynamic: Option<&Dynamic<'_>>,
    (walked, extra, start): (
        Option<(usize, QdAdjoint<()>)>,
        Option<(&[f64], f64)>,
        Option<(&[f64], &[f64], &[f64])>,
    ),
) -> Result<QdLagrangian<()>> {
    // The walk, spelled at each call so that its closure takes the
    // Lagrangian's higher-ranked signature.
    // `walk!(source)`, the rows form's, reads the streamed source; else the builders' own blocks.
    macro_rules! walk {
        ($($source:ident)?) => {
            |gpu, built, $($source,)? bars, mut lambda, handoff, host, scratch| {
                let blocks = walk!(@blocks built $($source)?);
                let mut one =
                    |_: usize, bra: usize, ket: usize, got: [Part<'_, f64>; 3]| handoff(bra, ket, got);
                let lambdas = std::slice::from_mut(&mut lambda);
                let handoff: &mut SeedHandoff<'_> = &mut one;
                let (at, ends) = ((lambdas, handoff, host, scratch), (&mut *host_info, &mut *info, &mut *perturbers));
                backwards_walk(pc, &[w], (gpu, counts, (built, blocks), &mut [bars]), at, ends)
            }
        };
        (@blocks $built:ident) => { &$built.blocks() };
        (@blocks $built:ident $source:ident) => { $source };
    }
    let (at_w, lambda) = ((weights, energies, w), lambda.by_rows());
    if let Some(seed) = walked {
        let Ok(lambda) = lambda else {
            return Err(Error::config(
                "nevpt2_response: a seed's rest after E[W] backwards takes Λ by its rows",
            ));
        };
        let BMo::Host(b_mo) = b.lent(counts.aux * h_mo.len())? else {
            return Err(Error::config(
                "nevpt2_response: a seed's rest after E[W] backwards takes B on the host",
            ));
        };
        lagrange.without_q_and_u =
            dynamic.is_some() && crate::steps::casscf::hessian::corrections_off();
        return lagrange.qd_rest_rows(
            manager,
            at,
            held,
            (c, h_ao, h_mo, b_mo),
            (roots.0, roots.1.0),
            at_w,
            seed,
            solve,
            (h_bar, lambda, x),
            into,
            dynamic,
            extra,
            start,
        );
    }
    let lambda = match lambda {
        Ok(lambda) => {
            let BRead::Owned(b) = b else {
                return Err(Error::config(
                    "nevpt2_response: the streamed Lagrangian takes B's host end",
                ));
            };
            lagrange.without_q_and_u =
                dynamic.is_some() && crate::steps::casscf::hessian::corrections_off();
            return lagrange.qd_lagrangian_rows(
                manager,
                at,
                held,
                (c, h_ao, h_mo, b),
                roots,
                at_w,
                walk!(source),
                solve,
                (h_bar, lambda, x),
                into,
                dynamic,
                extra,
                start,
            );
        }
        Err(lambda) => lambda,
    };
    let BRead::Lent(b_mo) = b else {
        return Err(Error::config(
            "nevpt2_response: the resident Lagrangian takes B lent",
        ));
    };
    let (point, adjoint) = ((c, h_ao, h_mo, b_mo), (h_bar, lambda, x));
    match dynamic {
        Some(d) => {
            lagrange.without_q_and_u = crate::steps::casscf::hessian::corrections_off();
            lagrange.qd_lagrangian_dynamic(
                manager,
                at,
                held,
                point,
                roots,
                at_w,
                walk!(),
                solve,
                adjoint,
                into,
                d,
                extra,
                start,
            )
        }
        None => lagrange.qd_lagrangian(
            manager,
            at,
            held,
            point,
            roots,
            at_w,
            walk!(),
            solve,
            adjoint,
            into,
            extra,
            start,
        ),
    }
}

/// E\[W\] backwards once over two seeds (`docs/nevpt2_gradient.md`,
/// "Steps"), QD state K's `w` and h_PQ's W^PQ at `out`'s coupling's
/// states ([`pair`] over H_eff's `spectrum`, `[nac] mult_ediff`
/// `mult_ediff`), by [`Tenants::qd_backwards_rows`] over the walk
/// [`backwards_walk`] at both on the tenants
/// [`Spans::streamed`](fb_mcscf::nevpt2::lagrangian::Spans::streamed)
/// lays at two seeds: the state's h̄ into `h_bar` and Λ into `out`'s
/// `at`-th state's,
/// h_PQ's h̄ into the tenants and Λ into the coupling's; each seed's
/// answer back, the state's first.
///
/// # Errors
/// `InvalidConfig` for an `out` without the coupling's part or B on gpu0;
/// [`pair`]'s and [`Tenants::qd_backwards_rows`]'.
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
pub(super) fn backwards<'a>(
    (out, at): (&mut Nevpt2ResponseOutput, usize),
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    (integrals, roots, weights): (
        (Part<'_, f64>, BRead<'_, '_, PinnedScratch<'a, f64>>),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        &[f64],
    ),
    (w, (eigenvalues, eigenvectors), mult_ediff): (&[f64], (&[f64], &[f64]), bool),
    (pc, counts, host_info, info, perturbers): (
        Option<f64>,
        &Counts,
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
    h_bar: &mut DeviceScratch<'_, f64>,
) -> Result<[QdAdjoint<()>; 2]> {
    let Nevpt2ResponseOutput {
        lambda,
        coupling: Some(coupling),
        ..
    } = out
    else {
        return Err(Error::config(
            "nevpt2_response: both seeds' backwards without the coupling's part",
        ));
    };
    let (h_mo, BRead::Owned(b)) = integrals else {
        return Err(Error::config(
            "nevpt2_response: both seeds' backwards takes B on its host end",
        ));
    };
    let pq = pair(eigenvalues, eigenvectors, coupling.states, mult_ediff)?;
    let ws = [w, &pq.w[..]];
    let mut lambdas = [lambda[at].rows(), coupling.h_pq.lambda.rows()];
    let got = lagrange.qd_backwards_rows(
        held,
        (h_mo, b),
        roots,
        (weights, &ws),
        |gpu, built, source, sets, targets, handoff, host, scratch| {
            backwards_walk(
                pc,
                &ws,
                (gpu, counts, (built, source), sets),
                (targets, handoff, host, scratch),
                (&mut *host_info, &mut *info, &mut *perturbers),
            )
        },
        (h_bar, &mut lambdas),
    )?;
    <[QdAdjoint<()>; 2]>::try_from(got).map_err(|got| {
        Error::config(format!(
            "nevpt2_response: both seeds' backwards answered {} seeds",
            got.len()
        ))
    })
}
