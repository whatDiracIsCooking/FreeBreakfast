//! `DfCubic<Casscf>`'s `compute` at a state average's root, in its stages:
//! z's column on the host, z's share, the density's γ and Γ, and the group
//! at the relaxed density.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::df_cubic::{
    K3Average, K3AverageInputs, K3AverageInto, K3AverageSpans, K3Inputs, K3Spans, k3_average,
    k3_averaged,
};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::{Average, no_z, root_fock};
use super::tenants::{FromStore, mixed};
use crate::bus::{MainBus, Shared};
use crate::steps::GPU0;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::densities::Casscf;
use crate::steps::df_cubic::DfCubic;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::selection::Space;

/// What the stages at a state average's root read.
pub(super) struct Reads<'a, 's> {
    pub(super) shared: &'a Shared,
    pub(super) aux: &'a BasisSet,
    pub(super) manager: &'a EriManager,
    pub(super) space: &'a Space,
    pub(super) average: &'a Average,
    /// h and C on gpu0, and the metric there.
    pub(super) h_c: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    pub(super) metric: Part<'a, f64>,
    /// The strings' tables and every root's CI vector, `dim` each.
    pub(super) sets: (&'a DeviceStringSet<'s>, &'a DeviceStringSet<'s>),
    pub(super) vectors: &'a DeviceBuf<f64>,
    pub(super) dim: usize,
    pub(super) first: &'a FromStore<'a>,
    pub(super) hessian: &'a DfHessianOutput,
}

/// The step's tenants the stages at a state average's root carve.
pub(super) struct Spans {
    pub(super) k3: K3Spans,
    pub(super) former: K3AverageSpans,
    /// z in the operator's layout, and its orbital and CI parts' ends.
    pub(super) z: [Span<f64>; 3],
    /// γ's and Γ's host ends, z's share's, and K on gpu0.
    pub(super) host: [Span<f64>; 2],
    pub(super) share: [Span<f64>; 7],
    pub(super) kappa: Span<f64>,
    /// γ, Γ and the RDMs' work on gpu0.
    pub(super) rdms: [Span<f64>; 3],
}

/// The multipliers z's share is formed from: z_o and z_c on gpu0, and Θ
/// every pair.
struct Z<'a> {
    orbital: &'a DeviceBuf<f64>,
    ci: &'a DeviceBuf<f64>,
    theta: &'a [f64],
}

/// z's share's ends: the density's γ and Γ, the transition's, the
/// average's, F\[I^(x)\] at the transition, at the average and along K, on
/// the host, and K on gpu0.
struct Share<'s> {
    gamma: PinnedScratch<'s, f64>,
    gamma2: PinnedScratch<'s, f64>,
    g_t: PinnedScratch<'s, f64>,
    g2_t: PinnedScratch<'s, f64>,
    g_avg: PinnedScratch<'s, f64>,
    g2_avg: PinnedScratch<'s, f64>,
    f_t: PinnedScratch<'s, f64>,
    f_avg: PinnedScratch<'s, f64>,
    f_along: PinnedScratch<'s, f64>,
    kappa: DeviceScratch<'s, f64>,
}

impl<'s> Share<'s> {
    /// The ends carved from `scratch`: γ's and Γ's at `host`, z's share's
    /// at `share`, K at `kappa`.
    fn carve(
        host: [Span<f64>; 2],
        share: [Span<f64>; 7],
        kappa: Span<f64>,
        scratch: &'s Lease<'_>,
    ) -> Self {
        let [gamma, gamma2] = host.map(|sp| scratch.pinned(GPU0, sp));
        let [g_t, g2_t, g_avg, g2_avg, f_t, f_avg, f_along] =
            share.map(|span| scratch.pinned(GPU0, span));
        Share {
            gamma,
            gamma2,
            g_t,
            g2_t,
            g_avg,
            g2_avg,
            f_t,
            f_avg,
            f_along,
            kappa: scratch.device(GPU0, kappa),
        }
    }
}

/// The group at a state average's root, into `into`: z's share by
/// [`k3_average`] (the scope `z's share`), at a QD state the mix's γ and Γ
/// in root I's place, then [`k3_averaged`] (the scope `k3`).
///
/// # Errors
/// [`root_fock`]'s, [`no_z`] with neither response on the plan,
/// [`Pairs::new`]'s, a read's failure, [`k3_average`]'s, `mixed`'s and
/// [`k3_averaged`]'s.
pub(super) fn averaged(
    at: &Reads<'_, '_>,
    view: &View<'_, MainBus, DfCubic<Casscf>>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spans: Spans,
    into: &mut [f64],
) -> Status {
    const NAME: &str = <DfCubic<Casscf> as Step<MainBus>>::NAME;
    let dims = &at.shared.dims;
    let (m, n3) = (dims.n_ao, 3 * dims.n_atom);
    let share = scope!(info, "z's share");
    let (lagrangian, response) = (
        view.read_optional(Nevpt2ResponseStep),
        view.read_optional(CasscfResponseStep),
    );
    // The Lagrangian's F^[x] is its mix's, the Hessian's own.
    let fock_x = match &lagrangian {
        Some(_) => &at.hessian.fock()[..n3 * m * m],
        None => root_fock(at.hessian, at.average, n3 * m * m, NAME)?,
    };
    let z = match (lagrangian.as_deref(), response.as_deref()) {
        (Some(l), _) => Z {
            orbital: l.multipliers().0,
            ci: l.multipliers().1,
            theta: l.theta(0),
        },
        (None, Some(z)) => Z {
            orbital: z.z().0,
            ci: z.z().1,
            theta: z.theta(),
        },
        (None, None) => return Err(no_z(NAME)),
    };
    let r = at.average.weights.len();
    let column = column(at, held, scratch, spans.z, &z)?;
    let zeta = lagrangian.as_deref().map(|l| l.zeta(0)).unwrap_or_default();
    let mut ends = Share::carve(spans.host, spans.share, spans.kappa, scratch);
    z_share(at, held, scratch, spans.former, &column, &zeta, &mut ends)?;
    drop(share);
    // A QD state's density is its mix's, in root I's place.
    if let Some(l) = lagrangian.as_deref().filter(|_| r > 1) {
        (ends.gamma, ends.gamma2) = mixed(
            held.gpu(GPU0),
            (at.sets, l.mix(0), part(at.vectors, 0, at.dim * r)),
            spans.rdms.map(|span| scratch.device(GPU0, span)),
            (ends.gamma, ends.gamma2),
        )?;
    }
    let _k3 = scope!(info, "k3");
    relaxed_group(at, held, scratch, spans.k3, fock_x, &ends, into)
}

/// z in the operator's layout on the host end `spans[0]`: its orbital
/// and CI parts read from gpu0 through `spans[1]` and `spans[2]`, then Θ
/// at the pairs rotating at the weights.
///
/// # Errors
/// [`Pairs::new`]'s and a read's failure.
fn column<'l>(
    at: &Reads<'_, '_>,
    held: &mut Held<'_>,
    scratch: &'l Lease<'_>,
    spans: [Span<f64>; 3],
    z: &Z<'_>,
) -> Result<PinnedScratch<'l, f64>> {
    let (s, dim) = (at.average, at.dim);
    let r = s.weights.len();
    let count = Pairs::new(at.shared.dims.n_ao, at.space.n_core, at.space.n_act)?.count();
    let [mut column, h_o, h_ci] = spans.map(|span| scratch.pinned(GPU0, span));
    let stream = held.gpu(GPU0).stream();
    let read = (stream.download(h_o, &part(z.orbital, 0, count))?)
        .join(stream.download(h_ci, &part(z.ci, 0, dim * r))?)?;
    let (h_o, h_ci) = turn_read!(read)?;
    let (orbital, rest) = column.split_at_mut(count);
    let (ci, theta) = rest.split_at_mut(dim * r);
    orbital.copy_from_slice(&h_o);
    ci.copy_from_slice(&h_ci);
    for (to, t) in theta.iter_mut().zip(s.rotating(z.theta)) {
        *to = t;
    }
    Ok(column)
}

/// z's share from the column `z` and ζ, [`k3_average`] into `ends`.
///
/// # Errors
/// [`k3_average`]'s.
fn z_share(
    at: &Reads<'_, '_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    former: K3AverageSpans,
    z: &[f64],
    zeta: &[f64],
    ends: &mut Share<'_>,
) -> Status {
    let (shared, s) = (at.shared, at.average);
    let m = shared.dims.n_ao;
    let input = K3AverageInputs {
        basis: (&shared.basis, at.aux),
        h_c: (at.h_c, at.c),
        e_nuc: shared.e_nuc,
        sets: at.sets,
        roots: part(at.vectors, 0, at.dim * s.weights.len()),
        weights: &s.weights,
        root: s.root,
        z,
        zeta,
    };
    let into = K3AverageInto {
        root: (&mut ends.gamma, &mut ends.gamma2),
        transition: (&mut ends.g_t, &mut ends.g2_t),
        fock_x_transition: &mut ends.f_t,
        average: (&mut ends.g_avg, &mut ends.g2_avg),
        fock_x: (&mut ends.f_avg, &mut ends.f_along),
        kappa: part_mut(&mut ends.kappa, 0, m * m),
    };
    k3_average(
        at.manager,
        &shared.dims.eri,
        held,
        (former, scratch),
        (shared.host_pool(), at.first),
        &input,
        into,
    )
}

/// The group at the relaxed density, [`k3_averaged`] at the density's γ
/// and Γ and z's share in `ends`, into `into`.
///
/// # Errors
/// [`k3_averaged`]'s.
fn relaxed_group(
    at: &Reads<'_, '_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spans: K3Spans,
    fock_x: &[f64],
    ends: &Share<'_>,
    into: &mut [f64],
) -> Status {
    let shared = at.shared;
    let (m, n3) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let input = K3Inputs {
        basis: (&shared.basis, at.aux),
        molecule: &shared.molecule,
        h_c: (at.h_c, at.c),
        metric: at.metric,
        rdms: (&ends.gamma, &ends.gamma2, 1.0),
        store: (&[], &[]),
        w_pq: &[],
        densities: &[],
        fock_x,
    };
    let relaxed = K3Average {
        transition: (&ends.g_t, &ends.g2_t),
        fock_x_transition: &ends.f_t,
        rdms: (&ends.g_avg, &ends.g2_avg),
        kappa: part(&ends.kappa, 0, m * m),
        fock_x: (&ends.f_avg, &ends.f_along),
    };
    k3_averaged(
        at.manager,
        &shared.dims.eri,
        held,
        (spans, scratch),
        (shared.host_pool(), at.first),
        &input,
        &relaxed,
        0..n3,
        into,
    )
}
