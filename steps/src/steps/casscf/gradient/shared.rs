//! `DfGradient<Casscf>`'s with-adjoint passes beside `nevpt2_response` or
//! `caspt2_response` (`docs/nevpt2_gradient.md`, "The derivative pass",
//! "Steps"): every state's, h_PQ's and d^XMS's ([`PassAdjoint`]) in one
//! [`gradient::Tenants::with_adjoints`] call ([`adjoint_passes`]), the stores' and partner's leading orbital rows on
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
use fb_mcscf::gradient::{self, MoAdjoint};

use super::combined::Combined;
use super::passes::{download, pieces};
use super::tenants::extra;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::nevpt2::response::lambda::on_host;

/// The claim on gpu0 of the `k` stores' and their partner's leading
/// orbital rows over `q` aux functions and `m` orbitals, [`Rank::GammaStores`]: a unit an orbital
/// row p, one row of each store and of the partner, `(k + 1) q m`
/// doubles, `m` units. None where the pass is not the shared one
/// ([`extra`]) or where Λ's claims ask for none
/// ([`on_host`]). No unit makes an element of the step's heap buffers
/// resident: the stores and the partner stay whole on the heap, the
/// rows past the grant the pass's host part.
#[expect(clippy::disallowed_macros, reason = "a unit a row, in mem_budget")]
pub(super) fn claim(
    shared: &Shared,
    budget: &Budget<'_>,
    k: usize,
    q: usize,
    m: usize,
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

/// The step's rows on gpu0 (its `Output`'s `resident`, the `claim` and
/// the `rows`), the claim's granted memory made doubles once, the first
/// compute: each store's granted rows one after the other, then the
/// partner's.
pub(super) fn rows<'a>(
    claim: &mut Option<Claim>,
    rows: &'a mut Option<DeviceBuf<f64>>,
) -> Option<&'a mut DeviceBuf<f64>> {
    if let Some(mut claim) = claim.take() {
        *rows = claim.take().map(|buf| {
            let bytes = buf.len();
            buf.split_at::<f64, u8>(bytes).0
        });
    }
    rows.as_mut()
}

/// The solution a pass of `DfGradient<Casscf>` is at: the manager and
/// the bases, C over `m` orbitals of `nc` core and `a` active, the CI
/// vectors over their strings with the weights, and the Fock's F^I, ppaa
/// and papa.
pub(super) struct Solution<'a> {
    pub(super) manager: &'a EriManager,
    pub(super) dims: &'a EriDims,
    pub(super) basis: &'a BasisSet,
    pub(super) aux: &'a BasisSet,
    pub(super) c: Part<'a, f64>,
    pub(super) m: usize,
    pub(super) nc: usize,
    pub(super) a: usize,
    pub(super) alpha: &'a DeviceStringSet<'a>,
    pub(super) beta: &'a DeviceStringSet<'a>,
    pub(super) vectors: Part<'a, f64>,
    pub(super) weights: &'a [f64],
    pub(super) inactive: Part<'a, f64>,
    pub(super) ppaa: Part<'a, f64>,
    pub(super) papa: Part<'a, f64>,
}

/// The dimensions and the two bases, as the manager's passes take them.
type At<'a> = (&'a EriDims, (&'a BasisSet, &'a BasisSet));

/// The strings, the CI vectors and the weights, as the passes take them.
type Roots<'a> = (
    (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    Part<'a, f64>,
    &'a [f64],
);

impl<'a> Solution<'a> {
    /// The dimensions and the bases.
    pub(super) fn at(&self) -> At<'a> {
        (self.dims, (self.basis, self.aux))
    }

    /// The strings, the CI vectors and the weights.
    pub(super) fn roots(&self) -> Roots<'a> {
        ((self.alpha, self.beta), self.vectors, self.weights)
    }

    /// The Fock's F^I, ppaa and papa.
    pub(super) fn fock(&self) -> [Part<'a, f64>; 3] {
        [self.inactive, self.ppaa, self.papa]
    }
}

/// One functional's multipliers and extra MO adjoint as the shared pass
/// takes them, a response step's `Output`'s: a state's, a coupling's h_PQ's
/// or its d^XMS's.
pub(in crate::steps) struct PassAdjoint<'a> {
    /// The mix over the roots.
    pub(in crate::steps) mix: &'a [f64],
    /// ζ's pair matrix; none at one root.
    pub(in crate::steps) pairs: Option<&'a [f64]>,
    /// Z over the packed pairs and z every root's, on gpu0.
    pub(in crate::steps) z: (Part<'a, f64>, Part<'a, f64>),
    /// Θ every pair of roots; empty at one root.
    pub(in crate::steps) theta: &'a [f64],
    pub(in crate::steps) extra: MoAdjoint<'a>,
}

/// Where the with-adjoint passes write and what they overwrite: the k
/// stores and the partner on the host, their leading orbital rows on
/// gpu0, D and W on gpu0 and their pinned ends, and the `Output`'s
/// terms, W_PQ and densities.
pub(super) struct Stores<'a, 'l, 's> {
    pub(super) store: &'a mut [f64],
    pub(super) partner: &'a mut [f64],
    pub(super) rows: Option<&'a mut DeviceBuf<f64>>,
    pub(super) d: &'a mut DeviceScratch<'l, f64>,
    pub(super) w: &'a mut DeviceScratch<'l, f64>,
    pub(super) h_d: PinnedScratch<'s, f64>,
    pub(super) h_w: PinnedScratch<'s, f64>,
    pub(super) three_center: &'a mut [f64],
    pub(super) w_pq: &'a mut [f64],
    pub(super) densities: &'a mut [f64],
}

/// The k with-adjoint passes at a response's `given`, in one
/// [`gradient::Tenants::with_adjoints`] call.
///
/// Adjoint j's D and W are the j-th `n_ao²` of `into`'s `d` and `w` and its
/// terms the j-th blocks of its `three_center`, `w_pq` and `densities`; then
/// where `combined` is, of a coupling with `[nac] pieces`, the [`pieces`]
/// into the blocks after them. `into`'s `store` holds k stores, `partner` one, on
/// the host; `rows` the leading orbital rows on gpu0 the shared call
/// reads there in their place ([`rows`]), the k stores' then the
/// partner's. `on` is the step's first pass's.
///
/// # Errors
/// The pass's, [`download`]'s.
pub(super) fn adjoint_passes<'s>(
    on: &Solution<'_>,
    body: &mut gradient::Tenants<'_>,
    held: &mut Held<'_>,
    given: &[PassAdjoint<'_>],
    combined: Option<&Combined>,
    into: Stores<'_, '_, 's>,
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    let (manager, c, m, nc, a) = (on.manager, on.c, on.m, on.nc, on.a);
    let (at, solution, fock) = (on.at(), on.roots(), on.fock().into());
    let (store, partner, d, w) = (into.store, into.partner, into.d, into.w);
    let (three_center, w_pq, densities) = (into.three_center, into.w_pq, into.densities);
    let mut ends = (into.h_d, into.h_w);
    let blocks = densities.len() / (2 * m * m);
    let size = (three_center.len() / blocks, w_pq.len() / blocks, 2 * m * m);
    let (n2, big) = (m * m, partner.len());
    let adjoints: Vec<_> = (given.iter())
        .map(|g| ((g.mix, g.pairs), (g.z.0, g.z.1, g.theta), &g.extra))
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
        let on = into.rows.map(|d| (d.len() / ((k + 1) * row).max(1), d));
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
    ends = read_adjoints(held, d, w, ends.0, ends.1, d_ones.chunks_exact_mut(size.2))?;
    match combined {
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

/// Adjoint j's D and W, the j-th `n_ao²` of `d` and `w`, read into
/// `blocks`' j-th over the pinned ends `h_d` and `h_w`, which come back.
///
/// # Errors
/// [`download`]'s.
fn read_adjoints<'s>(
    held: &mut Held<'_>,
    d: &DeviceScratch<'_, f64>,
    w: &DeviceScratch<'_, f64>,
    mut h_d: PinnedScratch<'s, f64>,
    mut h_w: PinnedScratch<'s, f64>,
    blocks: std::slice::ChunksExactMut<'_, f64>,
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    for (j, densities) in blocks.enumerate() {
        let n2 = densities.len() / 2;
        let (d, w) = (part(d, j * n2, n2), part(w, j * n2, n2));
        (h_d, h_w) = download(held, (&d, &w), (h_d, h_w), densities)?;
    }
    Ok((h_d, h_w))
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
