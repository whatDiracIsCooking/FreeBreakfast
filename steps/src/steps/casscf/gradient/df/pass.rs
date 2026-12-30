//! `DfGradient<Casscf>`'s `compute` in its stages: the functional's mix,
//! where its passes write, and the state's pass with its densities' read.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::GradientInto;
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use super::super::files::CasscfResponseOutput;
use super::super::passes;
use super::super::shared::{Solution, Stores, rows};
use crate::steps::GPU0;
use crate::steps::gradient::df::DfGradientOutput;
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;

/// The functional's mix into `mix`: root I's one-hot, a coupling's u
/// (zero at fixed weights), `response`'s v, or `nevpt2`'s ρ, of a NEVPT2
/// coupling alone (`state` false) h_PQ's, else the state's.
pub(super) fn functional_mix(
    mix: &mut [f64],
    response: Option<&CasscfResponseOutput>,
    nevpt2: Option<&Nevpt2ResponseOutput>,
    state: bool,
    pair: Option<(usize, usize)>,
    root: usize,
) {
    mix.fill(0.0);
    let rho = nevpt2.map(|o| match o.coupling().filter(|_| !state) {
        Some(k) => &k.h_pq.mix[..],
        None => o.mix(0),
    });
    match (response
        .map(CasscfResponseOutput::mix)
        .filter(|v| !v.is_empty()))
    .or(rho)
    {
        Some(v) => mix.copy_from_slice(v),
        None if pair.is_none() => mix[root] = 1.0,
        None => (),
    }
}

/// One root's γ and Γ read to the host ends `ends` of `scratch`, for
/// [`gradient::build`].
///
/// # Errors
/// A read's failure.
pub(super) fn host_rdms<'l>(
    held: &mut Held<'_>,
    scratch: &'l Lease<'_>,
    ends: [Span<f64>; 2],
    gamma: &DeviceScratch<'_, f64>,
    gamma2: &DeviceScratch<'_, f64>,
) -> Result<(PinnedScratch<'l, f64>, PinnedScratch<'l, f64>)> {
    let [h_gamma, h_gamma2] = ends;
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(scratch.pinned(GPU0, h_gamma), gamma)?
        .join(on.download(scratch.pinned(GPU0, h_gamma2), gamma2)?)?;
    turn_read!(reads)
}

/// Where the step's passes write in `out`, over D and W on gpu0 (`d`,
/// `w`) and their pinned ends, the stores' rows on gpu0 where
/// `resident`; and the functional's mix beside them.
pub(super) fn stores<'a, 'l, 's>(
    out: &'a mut DfGradientOutput,
    d: &'a mut DeviceScratch<'l, f64>,
    w: &'a mut DeviceScratch<'l, f64>,
    ends: [PinnedScratch<'s, f64>; 2],
    resident: bool,
) -> (Stores<'a, 'l, 's>, &'a [f64]) {
    let [h_d, h_w] = ends;
    let on_gpu0 = match resident {
        true => rows(&mut out.resident.0, &mut out.resident.1),
        false => None,
    };
    let into = Stores {
        store: &mut out.store[..],
        partner: &mut out.partner[..],
        rows: on_gpu0,
        d,
        w,
        h_d,
        h_w,
        three_center: &mut out.three_center[..],
        w_pq: &mut out.w[..],
        densities: &mut out.densities[..],
    };
    (into, &out.mix[..])
}

/// What the state's pass is by: `casscf_response`'s multipliers, of the
/// functional or of a coupling's `pair`; one root's γ and Γ on the host
/// with its generalized Fock; or neither.
pub(super) enum By<'a, 'l> {
    Multipliers {
        response: &'a CasscfResponseOutput,
        pair: Option<(usize, usize)>,
    },
    Rdms {
        gamma: PinnedScratch<'l, f64>,
        gamma2: PinnedScratch<'l, f64>,
        generalized: Part<'a, f64>,
    },
    Neither,
}

impl<'a, 'l> By<'a, 'l> {
    /// By `response`'s multipliers where the plan holds them, at a
    /// coupling's `pair`; else by the root's `rdms` on the host, where
    /// read, with the generalized Fock `generalized`.
    pub(super) fn new(
        response: Option<&'a CasscfResponseOutput>,
        pair: Option<(usize, usize)>,
        rdms: Option<(PinnedScratch<'l, f64>, PinnedScratch<'l, f64>)>,
        generalized: Part<'a, f64>,
    ) -> Self {
        match (response, rdms) {
            (Some(response), _) => By::Multipliers { response, pair },
            (None, Some((gamma, gamma2))) => By::Rdms {
                gamma,
                gamma2,
                generalized,
            },
            (None, None) => By::Neither,
        }
    }
}

/// The state's pass at `at` into `into`'s first blocks, by `by` at the
/// mix `mix`: [`gradient::Tenants::lagrangian`] or, of a coupling,
/// [`gradient::Tenants::coupling`] over `body` carved from `scratch`, or
/// [`gradient::build`] at ω = 1 of one root; then D and W read into the
/// densities' first block; the pinned ends back.
///
/// # Errors
/// The pass's, [`passes::download`]'s.
pub(super) fn state_pass<'s>(
    at: &Solution<'_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    body: gradient::Spans,
    by: By<'_, '_>,
    mix: &[f64],
    into: Stores<'_, '_, 's>,
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    let (manager, c, m, nc, a) = (at.manager, at.c, at.m, at.nc, at.a);
    let (solution, fock) = (at.roots(), at.fock().into());
    let blocks = into.densities.len() / (2 * m * m);
    let (atoms, q) = (into.three_center.len() / blocks, at.dims.n_aux);
    let into_pass = GradientInto {
        three_center: &mut into.three_center[..atoms],
        w: &mut into.w_pq[..q * q],
        exchange: None,
    };
    let densities = &mut into.densities[..2 * m * m];
    let (d, w) = (into.d, into.w);
    match by {
        By::Multipliers { response, pair } => {
            let count = Pairs::new(m, nc, a)?.count();
            let ((z_o, z_c), mut body) = (response.z(), body.carve(scratch)?);
            let block = at.vectors.len();
            let z = (part(z_o, 0, count), part(z_c, 0, block), response.theta());
            match pair {
                None => body.lagrangian(
                    manager,
                    at.at(),
                    held,
                    (c, m),
                    (nc, a),
                    solution,
                    mix,
                    z,
                    fock,
                    (into.store, into.partner),
                    (&mut *d, &mut *w),
                    into_pass,
                ),
                Some(pair) => body.coupling(
                    manager,
                    at.at(),
                    held,
                    (c, m),
                    (nc, a),
                    solution,
                    (pair, mix),
                    z,
                    fock,
                    (into.store, into.partner),
                    (&mut *d, &mut *w),
                    into_pass,
                ),
            }?;
        }
        By::Rdms {
            gamma,
            gamma2,
            generalized,
        } => gradient::build(
            manager,
            at.at(),
            held,
            (scratch, body),
            (c, m),
            (nc, a),
            (&gamma, &gamma2, 1.0),
            generalized,
            (into.store, into.partner),
            (&mut *d, &mut *w),
            into_pass,
        )?,
        By::Neither => (),
    }
    passes::download(held, (&*d, &*w), (into.h_d, into.h_w), densities)
}
