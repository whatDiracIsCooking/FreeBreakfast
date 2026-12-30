//! [`groups`](super::groups)' point in its stages: the strings, M¹ and the
//! RDMs at the root and at the average, then the active space and the Fock
//! at both.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriManager};
use fb_mcscf::fock::{self, Matrices};

use super::PointSpans;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::gradient::response::{Focks, Integrals};
use crate::steps::selection::Space;

/// What the point's stages read: the manager; the space, its `pairs`
/// rotations and its strings; h, C and the CASSCF's `roots` CI vectors on
/// gpu0; and the root's one-hot weights beside the average's, the same at
/// one root.
pub(super) struct Reads<'a> {
    pub(super) shared: &'a Shared,
    pub(super) manager: &'a EriManager,
    pub(super) space: &'a Space,
    pub(super) pairs: usize,
    pub(super) sets: &'a (StringSet, StringSet),
    pub(super) h: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    pub(super) vectors: Part<'a, f64>,
    pub(super) roots: usize,
    pub(super) one_hot: &'a [f64],
    pub(super) weights: &'a [f64],
}

/// The tenants [`densities`] carves: the strings' tables and their
/// staging, M¹, γ and Γ at the root and at the average, the RDMs' work,
/// and γ's and Γ's host ends at both.
pub(super) struct DensitySpans {
    pub(super) sets: (Span<u64>, Span<u64>),
    pub(super) strings: [Span<u64>; 2],
    pub(super) m1: Span<f64>,
    pub(super) rdms: [[Span<f64>; 2]; 2],
    pub(super) rdm: Span<f64>,
    pub(super) host_rdms: [[Span<f64>; 2]; 2],
}

/// [`densities`]' tenants on gpu0, the strings' tables, M¹, and γ and Γ
/// at the root and at the average, and γ's and Γ's host ends as read:
/// the root's, then the average's, none at one root.
pub(super) struct Densities<'l> {
    pub(super) sets: (DeviceStringSet<'l>, DeviceStringSet<'l>),
    pub(super) m1: DeviceScratch<'l, f64>,
    pub(super) root: [DeviceScratch<'l, f64>; 2],
    pub(super) average: [DeviceScratch<'l, f64>; 2],
    pub(super) host: [Option<(PinnedScratch<'l, f64>, PinnedScratch<'l, f64>)>; 2],
}

/// The strings and M¹ (`host_m1`) to gpu0, their host ends the lease's
/// tenants until the step-end sync; then the root's γ and Γ, and the
/// average's, read back.
///
/// # Errors
/// An upload's, [`rdm12`](rdm::rdm12)'s or a read's failure.
pub(super) fn densities<'l>(
    on: &Reads<'_>,
    held: &mut Held<'_>,
    scratch: &'l Lease<'_>,
    spans: DensitySpans,
    host_m1: PinnedScratch<'l, f64>,
) -> Result<Densities<'l>> {
    let gpu = held.gpu(GPU0);
    let stream = gpu.stream();
    let mut sets = (
        DeviceStringSet::new(scratch.device(GPU0, spans.sets.0), &on.sets.0),
        DeviceStringSet::new(scratch.device(GPU0, spans.sets.1), &on.sets.1),
    );
    let [alpha, beta] = spans.strings.map(|s| scratch.pinned(GPU0, s));
    drop(sets.0.upload(stream, &on.sets.0, alpha)?);
    drop(sets.1.upload(stream, &on.sets.1, beta)?);
    let mut m1 = scratch.device(GPU0, spans.m1);
    drop(stream.upload(&mut m1, host_m1)?);
    let rdms = spans.rdms.map(|p| p.map(|s| scratch.device(GPU0, s)));
    let mut rdm_scratch = scratch.device(GPU0, spans.rdm);
    let [[mut gamma, mut gamma2], [mut gamma_avg, mut gamma2_avg]] = rdms;
    let [[host_gamma, host_gamma2], [host_avg, host2_avg]] =
        (spans.host_rdms).map(|p| p.map(|s| scratch.pinned(GPU0, s)));
    let at_root = (&mut gamma, &mut gamma2, host_gamma, host_gamma2);
    let at_average = (&mut gamma_avg, &mut gamma2_avg, host_avg, host2_avg);
    let mut host = [None, None];
    let reads = [at_root, at_average]
        .into_iter()
        .zip([on.one_hot, on.weights]);
    for (((gamma, gamma2, h1, h2), w), to) in reads.zip(&mut host).take(on.roots.min(2)) {
        rdm::rdm12(
            gpu,
            (&sets.0, &sets.1),
            CiLayout::Full,
            w,
            &on.vectors,
            gamma,
            gamma2,
            &mut rdm_scratch,
        )?;
        let read = (stream.download(h1, gamma)?).join(stream.download(h2, gamma2)?)?;
        *to = Some(turn_read!(read)?);
    }
    Ok(Densities {
        sets,
        m1,
        root: [gamma, gamma2],
        average: [gamma_avg, gamma2_avg],
        host,
    })
}

/// The tenants [`focks`] carves past the integrals' and the matrices':
/// the active-space integrals' work and slab, the Fock's scratch and its
/// two sums.
pub(super) struct FockSpans {
    pub(super) work: ActiveSpaceScratch<Span<f64>>,
    pub(super) slab: Span<f64>,
    pub(super) fock: Span<f64>,
    pub(super) sums: Span<f64>,
}

/// [`PointSpans`] by the stage that carves each: [`densities`]',
/// [`focks`]', the integrals and the matrices [`focks`] fills, and the
/// sigma's tables.
pub(super) struct Stages {
    pub(super) densities: DensitySpans,
    pub(super) focks: FockSpans,
    pub(super) integrals: [Span<f64>; 4],
    pub(super) matrices: [[Span<f64>; 4]; 2],
    pub(super) sigma: SigmaSpans,
}

impl From<PointSpans> for Stages {
    fn from(point: PointSpans) -> Self {
        Self {
            densities: DensitySpans {
                sets: point.sets,
                strings: point.strings,
                m1: point.m1,
                rdms: point.rdms,
                rdm: point.rdm,
                host_rdms: point.host_rdms,
            },
            focks: FockSpans {
                work: point.work,
                slab: point.slab,
                fock: point.fock,
                sums: point.sums,
            },
            integrals: point.integrals,
            matrices: point.matrices,
            sigma: point.sigma,
        }
    }
}

/// One point's Fock matrices and the γ and Γ they are at.
pub(super) type FockAt<'a> = (Matrices<'a>, (Part<'a, f64>, Part<'a, f64>));

/// What [`focks`] built: the core energy, the active-space integrals,
/// and the root's point and the average's, none at one root.
pub(super) struct Built<'a> {
    pub(super) e_core: f64,
    pub(super) integrals: ActiveSpaceInto<'a>,
    pub(super) points: [Option<FockAt<'a>>; 2],
}

/// The root's point, and the average's: the active-space integrals into
/// `integrals`, then the Fock at each one's γ and Γ of `densities`
/// ([`fock::build`]) into `matrices`.
///
/// # Errors
/// The manager calls' failure.
pub(super) fn focks<'a>(
    on: &Reads<'_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spans: FockSpans,
    densities: &'a Densities<'_>,
    integrals: &'a mut Integrals<'_>,
    matrices: &'a mut [Focks<'_>; 2],
) -> Result<Built<'a>> {
    let shared = on.shared;
    let dims = &shared.dims;
    let (m, nc, a) = (dims.n_ao, on.space.n_core, on.space.n_act);
    let mut work = spans.work.carve(scratch);
    let mut slab = scratch.pinned(GPU0, spans.slab);
    let mut into = integrals.parts(m, a);
    let e_core = on.manager.active_space(
        &dims.eri,
        &shared.basis,
        held,
        (on.h, on.c, m),
        (nc, a),
        shared.e_nuc,
        (&mut work, &mut slab),
        &mut into,
    )?;
    let mut fock_scratch = scratch.device(GPU0, spans.fock);
    let mut sums = scratch.pinned(GPU0, spans.sums);
    // The average's γ and Γ are empty at one root, which takes the first.
    let k = usize::from(on.roots > 1);
    let [gamma, gamma2] = &densities.root;
    let [gamma_avg, gamma2_avg] = &densities.average;
    let rdms = [
        (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
        (
            part(gamma_avg, 0, k * a * a),
            part(gamma2_avg, 0, k * a.pow(4)),
        ),
    ];
    let mut points = [None, None];
    for ((tenants, d), to) in (matrices.iter_mut())
        .zip(rdms)
        .zip(&mut points)
        .take(on.roots.min(2))
    {
        let mut at = tenants.parts(m, on.pairs);
        let (_, back) = fock::build(
            on.manager,
            (&dims.eri, &shared.basis),
            held,
            (on.h, on.c, m),
            (nc, a),
            (e_core, &into),
            d,
            (&mut fock_scratch, sums),
            &mut at,
        )?;
        sums = back;
        *to = Some((at, d));
    }
    Ok(Built {
        e_core,
        integrals: into,
        points,
    })
}
