//! `DfGradient<Casscf>`'s with-adjoint passes beside `nevpt2_response`
//! (`docs/nevpt2_gradient.md`, "The derivative pass", "Steps"): every QD
//! state's and h_PQ's in one [`gradient::Tenants::with_adjoints`] call
//! ([`adjoint_passes`]), the stores' and partner's leading orbital rows on
//! gpu0 under the step's claim ([`claim`], `docs/memory.md`, "Batched
//! only"), in a module of its own beside the step and its passes, which
//! would pass their length's cap with it.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, Claim, DeviceBuf, DeviceScratch, PinnedScratch, Rank};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto};
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;
use crate::steps::nevpt2::response::lambda::on_host;

use super::passes::{download, pieces};
use super::tenants::extra;

/// The claim on gpu0 of the `k` stores' and their partner's leading
/// orbital rows over `(q, m)`, [`Rank::GammaStores`]: a unit an orbital
/// row p, one row of each store and of the partner, `(k + 1) q m`
/// doubles, `m` units. None where the pass is not the shared one beside
/// `nevpt2_response` ([`extra`]) or where Λ's claims ask for none
/// ([`on_host`]). No unit makes an element of the step's heap buffers
/// resident: the stores and the partner stay whole on the heap, the
/// rows past the grant the pass's host part.
#[allow(clippy::disallowed_macros, reason = "a unit a row, in mem_budget")]
pub(super) fn claim(
    shared: &Shared,
    budget: &Budget<'_>,
    k: usize,
    (q, m): (usize, usize),
) -> Option<Claim> {
    if !extra(shared) || on_host(shared, k) {
        return None;
    }
    let unit = ((k + 1) * q * m * size_of::<f64>(), 0);
    Some(budget.claim(GPU0, Rank::GammaStores, 0, vec![unit; store_rows(m)]))
}

/// The rows the claim asks for, `m`; a test build's `STORE_ROWS` where
/// set.
fn store_rows(m: usize) -> usize {
    #[cfg(feature = "test-support")]
    {
        let cap = super::STORE_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        if cap != usize::MAX {
            return cap.min(m);
        }
    }
    m
}

/// The step's rows on gpu0 (its `Output`'s `resident`), the claim's
/// granted memory made doubles once, the first compute: each store's
/// granted rows one after the other, then the partner's.
pub(super) fn rows(
    (claim, rows): &mut (Option<Claim>, Option<DeviceBuf<f64>>),
) -> Option<&mut DeviceBuf<f64>> {
    if let Some(mut claim) = claim.take() {
        *rows = claim.take().map(|buf| {
            let bytes = buf.len();
            buf.split_at::<f64, u8>(bytes).0
        });
    }
    rows.as_mut()
}

/// The k with-adjoint passes beside `nevpt2_response` (`response`, k
/// [`adjoints`]), in one [`gradient::Tenants::with_adjoints`] call: of
/// the `states` of `[gradient] roots` each one's in order at its multipliers, mix,
/// pairs, Θ and adjoint, then beside a coupling h_PQ's (of a coupling
/// alone h_PQ's alone), adjoint j's D and W the j-th `n_ao²` of `d` and `w`
/// and its terms the j-th blocks of `three_center`, `w_pq` and
/// `densities`; then the [`pieces`] into the blocks after them. `store`
/// holds k stores, `partner` one, on the host; `rows` the leading
/// orbital rows on gpu0 the shared call reads there in their place
/// ([`rows`]), the k stores' then the partner's. Every other argument is
/// the step's first pass's.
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
    ((store, partner), rows, (d, w)): (
        (&mut [f64], &mut [f64]),
        Option<&mut DeviceBuf<f64>>,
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
        // The granted rows r: the device part of each store and of the
        // partner, the host part their rows past r.
        let row = at.0.n_aux * m;
        let on = rows.map(|d| (d.len() / ((k + 1) * row).max(1), d));
        let r = on.as_ref().map_or(0, |o| o.0);
        let parts = on.map(|(_, d)| split_at_mut(d, k * r * row));
        let (store_dev, partner_dev) = parts.unzip();
        let host = (m - r) * row;
        body.with_adjoints(
            manager,
            at,
            held,
            (c, m),
            (nc, a),
            solution,
            &adjoints,
            fock,
            (
                (store_dev, &mut store[..k * host]),
                (partner_dev, &mut partner[..host]),
            ),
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
