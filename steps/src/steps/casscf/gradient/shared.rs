//! `DfGradient<Casscf>`'s with-adjoint passes beside `nevpt2_response`
//! (`docs/nevpt2_gradient.md`, "The derivative pass", "Steps"): every QD
//! state's and h_PQ's in one [`gradient::Tenants::with_adjoints`] call
//! ([`adjoint_passes`]), in a module of its own beside the step and its
//! passes, which would pass their length's cap with it.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto};
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::steps::nevpt2::response::Nevpt2ResponseOutput;

use super::passes::{download, pieces};

/// The k with-adjoint passes beside `nevpt2_response` (`response`, k
/// [`adjoints`]), in one [`gradient::Tenants::with_adjoints`] call: of
/// the `states` of `[gradient] roots` each one's in order at its multipliers, mix,
/// pairs, Θ and adjoint, then beside a coupling h_PQ's (of a coupling
/// alone h_PQ's alone), adjoint j's D and W the j-th `n_ao²` of `d` and `w`
/// and its terms the j-th blocks of `three_center`, `w_pq` and
/// `densities`; then the [`pieces`] into the blocks after them. `store`
/// holds k stores, `partner` one. Every other argument is the step's
/// first pass's.
///
/// # Errors
/// The pass's, [`download`]'s.
#[allow(
    clippy::type_complexity,
    reason = "the solution and the Fock's, as the step's first pass takes them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the adjoints, the pass, then the pieces"
)]
pub(super) fn adjoint_passes<'s>(
    (body, manager, at, held): (
        &mut gradient::Tenants<'_>,
        &EriManager,
        (&EriDims, (&BasisSet, &BasisSet)),
        &mut Held<'_>,
    ),
    (((c, m), (nc, a)), solution, fock, (response, states)): (
        ((Part<'_, f64>, usize), (usize, usize)),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&Nevpt2ResponseOutput, usize),
    ),
    ((store, partner), (d, w)): (
        (&mut [f64], &mut [f64]),
        (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    ),
    (mut ends, (three_center, w_pq, densities)): (
        (PinnedScratch<'s, f64>, PinnedScratch<'s, f64>),
        (&mut [f64], &mut [f64], &mut [f64]),
    ),
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    let (count, full) = (Pairs::new(m, nc, a)?.count(), solution.1.len());
    let (z_o, z_c) = response.multipliers();
    let coupling = response.coupling();
    let blocks = densities.len() / (2 * m * m);
    let size = (three_center.len() / blocks, w_pq.len() / blocks, 2 * m * m);
    let (n2, big) = (m * m, partner.len());
    // Each state's MO adjoint, then h_PQ's, held for the call's borrows.
    let extras: Vec<_> = (0..states)
        .map(|j| response.adjoint(j))
        .chain(coupling.map(|q| q.h_pq.adjoint()))
        .collect();
    let adjoints: Vec<_> = (extras.iter().enumerate())
        .map(|(j, extra)| match coupling.filter(|_| j == states) {
            Some(q) => {
                let h = &q.h_pq;
                let z = (part(&h.z_o, 0, count), part(&h.z_c, 0, full), &h.theta[..]);
                ((&h.mix[..], Some(&h.pairs[..])), z, extra)
            }
            None => {
                let z = (part(z_o, j * count, count), part(z_c, j * full, full));
                let mix = (response.mix(j), response.pairs(j));
                (mix, (z.0, z.1, response.theta(j)), extra)
            }
        })
        .collect();
    let k = adjoints.len();
    let (t_ones, t_pieces) = three_center.split_at_mut(k * size.0);
    let (w_ones, w_pieces) = w_pq.split_at_mut(k * size.1);
    let (d_ones, d_pieces) = densities.split_at_mut(k * size.2);
    if pass_an_adjoint() {
        let each = (adjoints.iter().enumerate())
            .zip(t_ones.chunks_exact_mut(size.0))
            .zip(w_ones.chunks_exact_mut(size.1));
        for (((j, (mix, z, extra)), three_center), w_pq) in each {
            body.with_adjoint(
                manager,
                at,
                held,
                (c, m),
                (nc, a),
                solution,
                *mix,
                *z,
                fock,
                extra,
                (&mut store[..big], &mut *partner),
                (&mut part_mut(d, j * n2, n2), &mut part_mut(w, j * n2, n2)),
                GradientInto {
                    three_center,
                    w: w_pq,
                    exchange: None,
                },
            )?;
        }
    } else {
        body.with_adjoints(
            manager,
            at,
            held,
            (c, m),
            (nc, a),
            solution,
            &adjoints,
            fock,
            ((None, &mut store[..k * big]), (None, &mut *partner)),
            (&mut part_mut(d, 0, k * n2), &mut part_mut(w, 0, k * n2)),
            GradientInto {
                three_center: t_ones,
                w: w_ones,
                exchange: None,
            },
        )?;
    }
    for (j, densities) in d_ones.chunks_exact_mut(size.2).enumerate() {
        let (d, w) = (part(&*d, j * n2, n2), part(&*w, j * n2, n2));
        ends = download(held, (&d, &w), ends, densities)?;
    }
    match coupling.filter(|q| q.pieces) {
        Some(q) => pieces(
            (body, manager, at, held),
            (((c, m), (nc, a)), solution, fock, q),
            (
                (store, partner),
                (&mut part_mut(d, 0, n2), &mut part_mut(w, 0, n2)),
            ),
            (ends, (t_pieces, w_pieces, d_pieces)),
        ),
        None => Ok(ends),
    }
}

/// Whether a test build runs [`adjoint_passes`]' adjoints a
/// [`gradient::Tenants::with_adjoint`] call each, its comparison's other
/// side ([`crate::PASS_AN_ADJOINT`]); false in every build without the
/// feature.
fn pass_an_adjoint() -> bool {
    #[cfg(feature = "test-support")]
    return super::PASS_AN_ADJOINT.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "test-support"))]
    false
}
