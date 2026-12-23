//! The step's scratch on gpu0, the run of atoms it fits, and λ^x's
//! columns in the operator's layout.

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span, widest};
use fb_integrals::df_eri::{ActiveSpaceScratch, DEFAULT_MEM_PER_GPU, EriManager};
use fb_mcscf::df_cubic::ResponseSpans;
use fb_mcscf::fock;
use fb_mcscf::orbital_pairs::Pairs;

use super::super::{Average, zx};
use crate::bus::Shared;
use crate::steps::eri::EriStep;
use crate::steps::selection::Space;

/// The root's point laid out past [`ResponseSpans`] (at a state
/// average's root itself past z^x's solve) on gpu0, what [`groups`](super::groups)
/// carves: the strings, the sigma's tables and the active-space
/// integrals' work, the integrals, F^I, F^A, F and g at the root and at
/// the average, the Fock's scratch, γ and Γ at both and the RDMs'
/// scratch, M¹; and pinned, the strings' staging, the Fock's two sums, γ
/// and Γ at both and the integrals' slab.
pub(crate) struct PointSpans {
    pub(super) sets: (Span<u64>, Span<u64>),
    pub(super) sigma: SigmaSpans,
    pub(super) work: ActiveSpaceScratch<Span<f64>>,
    pub(super) integrals: [Span<f64>; 4],
    pub(super) matrices: [[Span<f64>; 4]; 2],
    pub(super) fock: Span<f64>,
    pub(super) rdms: [[Span<f64>; 2]; 2],
    pub(super) rdm: Span<f64>,
    pub(super) m1: Span<f64>,
    pub(super) strings: [Span<u64>; 2],
    pub(super) sums: Span<f64>,
    pub(super) host_rdms: [[Span<f64>; 2]; 2],
    pub(super) slab: Span<f64>,
}

/// The body's host inputs past [`PointSpans`], pinned, which its caller
/// carves: M¹, S^x, h^x, V^x, λ^x, and at a state average z (and its
/// parts' reads) and z^x, a column a coordinate in the operator's layout,
/// then the solve's own host ends ([`zx::Ends`]).
pub(crate) struct InputSpans {
    pub(crate) host_m1: Span<f64>,
    pub(crate) first: [Span<f64>; 3],
    pub(crate) lambda: Span<f64>,
    pub(crate) z: [Span<f64>; 3],
    pub(crate) zx: Span<f64>,
    pub(super) ends: zx::Ends,
}

/// The step's whole scratch on gpu0 at runs of `most` atoms: the body's
/// [`ResponseSpans`], the point's and the host inputs past it, and the
/// `(device, pinned)` layouts all are within.
pub(crate) struct Spans {
    pub(crate) body: ResponseSpans,
    pub(crate) point: PointSpans,
    pub(crate) inputs: InputSpans,
    pub(crate) device: Layout,
    pub(crate) pinned: Layout,
}

/// [`Spans`] for the space and its strings at runs of `most` atoms, at a
/// state average's root `average`'s, from the region's start.
///
/// # Errors
/// [`ResponseSpans::new`]'s or [`ResponseSpans::averaged`]'s,
/// [`zx::layout`]'s, [`SigmaSpans::new`]'s, and [`Pairs::new`]'s for a
/// space that does not fit.
pub(crate) fn spans(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    most: usize,
    average: Option<&Average>,
) -> Result<Spans> {
    let dims = &shared.dims;
    let (m, nc, a) = (dims.n_ao, space.n_core, space.n_act);
    let at = (&dims.eri, dims.n_atom);
    // At a state average's root the body lays past z^x's solve, carved
    // first from the same lease.
    let (body, mut device, mut pinned) = match average {
        None => {
            let body = ResponseSpans::new(at, (m, nc, a), sets, most)?;
            let (mut device, mut pinned) = (Layout::new(), Layout::new());
            let _: Span<u8> = device.span(body.bytes().0);
            let _: Span<u8> = pinned.span(body.bytes().1);
            (body, device, pinned)
        }
        Some(s) => {
            let mut solve = zx::layout(shared, (space, sets), s)?;
            let layouts = (&mut solve.device, &mut solve.pinned);
            let body =
                ResponseSpans::averaged(layouts, at, (m, nc, a), sets, (&s.weights, s.root), most)?;
            (body, solve.device, solve.pinned)
        }
    };
    let block = body.holds_block();
    let (point, inputs) = point(
        shared,
        (space, sets),
        (average, block),
        (&mut device, &mut pinned),
    )?;
    Ok(Spans {
        body,
        point,
        inputs,
        device,
        pinned,
    })
}

/// [`spans`]' body, point and host inputs at a state average's root
/// `average`'s, at z = z^x = 0 with no solve: the next tenants of
/// `layouts` on gpu0, which the step lays before them and declares after
/// (`casscf_cubic_roots`, a root's response past the roots before it).
///
/// # Errors
/// As [`spans`]'.
pub(crate) fn past(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    most: usize,
    average: &Average,
    (device, pinned): (&mut Layout, &mut Layout),
) -> Result<(ResponseSpans, PointSpans, InputSpans)> {
    let dims = &shared.dims;
    let (m, nc, a) = (dims.n_ao, space.n_core, space.n_act);
    let at = (&dims.eri, dims.n_atom);
    let weights = (&average.weights[..], average.root);
    let layouts = (&mut *device, &mut *pinned);
    let body = ResponseSpans::averaged(layouts, at, (m, nc, a), sets, weights, most)?;
    let block = body.holds_block();
    let (point, inputs) = point(
        shared,
        (space, sets),
        (Some(average), block),
        (device, pinned),
    )?;
    Ok((body, point, inputs))
}

/// The point's and the host inputs' spans past what `layouts` hold, ℍ^xy's
/// rows among the latter at an equal-weight block holding the root
/// (`block`).
fn point(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    (average, block): (Option<&Average>, bool),
    (device, pinned): (&mut Layout, &mut Layout),
) -> Result<(PointSpans, InputSpans)> {
    let dims = &shared.dims;
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let (alpha, beta) = sets;
    let r = average.map_or(1, |s| s.weights.len());
    let dim = alpha.count() * beta.count();
    let count = Pairs::new(m, nc, a)?.count();
    let theta = average.map_or(0, Average::slots);
    let size = count + dim * r + theta;
    let n3 = 3 * dims.n_atom;
    // The average's point, z and z^x past one root alone.
    let twice = usize::from(average.is_some());
    let point = PointSpans {
        sets: (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        ),
        sigma: SigmaSpans::new(device, alpha, beta)?,
        work: EriManager::active_space_scratch(device, &dims.eri, (m, a)),
        integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|l| device.span(l)),
        matrices: [1, twice].map(|k| [m * m, m * m, m * m, count].map(|l| device.span(k * l))),
        fock: device.span(fock::scratch_len(n, m, a)),
        rdms: [1, twice].map(|k| [a * a, a.pow(4)].map(|l| device.span(k * l))),
        rdm: device.span(rdm::scratch_len(a, dim)),
        m1: device.span(3 * q * q),
        strings: [alpha, beta].map(|set| pinned.span(DeviceStringSet::staging_len(set))),
        sums: pinned.span(2),
        host_rdms: [1, twice].map(|k| [a * a, a.pow(4)].map(|l| pinned.span(k * l))),
        slab: pinned.span(q * a * m),
    };
    let inputs = InputSpans {
        host_m1: pinned.span(3 * q * q),
        first: [(); 3].map(|()| pinned.span(n3 * n * n)),
        lambda: pinned.span(n3 * size),
        z: [twice * size, twice * count, twice * dim * r].map(|l| pinned.span(l)),
        zx: pinned.span(twice * n3 * size),
        ends: zx::Ends::new(
            pinned,
            (n3, (count, dim, theta), r),
            (average.is_some(), block),
        ),
    };
    Ok((point, inputs))
}

/// The atoms a run of the walks takes: the widest whose [`Spans`] are
/// within `[eri] mem_per_gpu` (unset, the manager's default), device and
/// pinned; 1 when none is, the least, which the device cap then accepts or
/// refuses.
pub(crate) fn atoms(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    average: Option<&Average>,
) -> usize {
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let admissible: Vec<usize> = (1..=shared.dims.n_atom).collect();
    widest(&admissible, (limit, limit), |most| {
        spans(shared, (space, sets), most, average).map_or((usize::MAX, usize::MAX), |s| {
            (s.device.bytes(), s.pinned.bytes())
        })
    })
    .unwrap_or(1)
}

/// λ^x's columns `(orbital, ci, theta)` of `n3` coordinates into `into`,
/// a column a coordinate in the operator's layout: the packed pairs, every
/// root's CI rows, then Θ.
pub(crate) fn pack(into: &mut [f64], (orbital, ci, theta): (&[f64], &[f64], &[f64]), n3: usize) {
    let (o, c) = (orbital.len() / n3, ci.len() / n3);
    let t = theta.len() / n3;
    for (z, column) in into.chunks_exact_mut(o + c + t).enumerate() {
        column[..o].copy_from_slice(&orbital[z * o..][..o]);
        column[o..o + c].copy_from_slice(&ci[z * c..][..c]);
        column[o + c..].copy_from_slice(&theta[z * t..][..t]);
    }
}
