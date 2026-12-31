//! Holds the body's tenants carved from the lease, and what every stage
//! reads.

use fb_ci::strings::DeviceStringSet;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_integrals::df_eri::ActiveSpaceScratch;

use super::{GPU0, QdSpans, Reference, Shape, Spans};
#[cfg(doc)]
use crate::integrals::mo_blocks;
use crate::integrals::{BHost, Counts, HostBlock, Streamed};

/// What every stage reads: the lease, the shape, the walks' counts and
/// contraction, the reference and its string sets.
pub(super) struct Ctx<'a, 'l> {
    /// The step's scratch.
    pub(super) scratch: &'l Lease<'l>,
    /// What the roots are over.
    pub(super) shape: Shape,
    /// The class walks' counts, `aux` the functions kept once the blocks
    /// are projected.
    pub(super) counts: Counts,
    /// Whether the walks are PC's, else SC's.
    pub(super) pc: bool,
    /// What the roots read.
    pub(super) reference: &'a Reference<'a>,
    /// The alpha and the beta strings on gpu0.
    pub(super) sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
}

/// The two host ends the once-only stage gives away.
pub(super) struct Once<'l> {
    /// F's energy sums' host end.
    pub(super) energy: PinnedScratch<'l, f64>,
    /// δ's host end.
    pub(super) delta: PinnedScratch<'l, f64>,
}

/// The body's tenants on gpu0, carved once ([`Body::carve`]), in the
/// module's order.
pub(super) struct Body<'l> {
    pub(super) h_eff: DeviceScratch<'l, f64>,
    pub(super) eri: DeviceScratch<'l, f64>,
    pub(super) ppaa: DeviceScratch<'l, f64>,
    pub(super) papa: DeviceScratch<'l, f64>,
    pub(super) active_space: ActiveSpaceScratch<DeviceScratch<'l, f64>>,
    pub(super) gamma: DeviceScratch<'l, f64>,
    pub(super) gamma2: DeviceScratch<'l, f64>,
    pub(super) rdm: DeviceScratch<'l, f64>,
    /// F^I.
    pub(super) inactive: DeviceScratch<'l, f64>,
    /// F^A.
    pub(super) active: DeviceScratch<'l, f64>,
    /// F.
    pub(super) generalized: DeviceScratch<'l, f64>,
    /// g, packed.
    pub(super) g_packed: DeviceScratch<'l, f64>,
    /// `fock::build`'s scratch.
    pub(super) fock: DeviceScratch<'l, f64>,
    pub(super) f: DeviceScratch<'l, f64>,
    /// R.
    pub(super) rot: DeviceScratch<'l, f64>,
    pub(super) c_r: DeviceScratch<'l, f64>,
    pub(super) canonical: DeviceScratch<'l, f64>,
    pub(super) info: DeviceScratch<'l, i32>,
    pub(super) t: DeviceScratch<'l, f64>,
    /// Rᵀ F^I R.
    pub(super) fi: DeviceScratch<'l, f64>,
    /// B_aa, B_ca and B_va, whole.
    pub(super) resident: [DeviceScratch<'l, f64>; 3],
    /// The streamed source's two slots.
    pub(super) slots: [DeviceScratch<'l, f64>; 2],
    pub(super) mo: DeviceScratch<'l, f64>,
    pub(super) h2e: DeviceScratch<'l, f64>,
    pub(super) h2e_scratch: DeviceScratch<'l, f64>,
    pub(super) h1e: DeviceScratch<'l, f64>,
    /// `h1e_v_sr`.
    pub(super) sr: DeviceScratch<'l, f64>,
    /// `h1e_v_si`.
    pub(super) si: DeviceScratch<'l, f64>,
    /// `h1e_v_sir`.
    pub(super) sir: DeviceScratch<'l, f64>,
    pub(super) contraction: DeviceScratch<'l, f64>,
    pub(super) dm2: DeviceScratch<'l, f64>,
    pub(super) dm3: DeviceScratch<'l, f64>,
    pub(super) f3ca: DeviceScratch<'l, f64>,
    pub(super) f3ac: DeviceScratch<'l, f64>,
    pub(super) delta: DeviceScratch<'l, f64>,
    /// The class walk's scratch, `rdm3`'s tiles in its front first.
    pub(super) walk: DeviceScratch<'l, f64>,
    pub(super) walk_info: DeviceScratch<'l, i32>,
    /// The half-transform's slab.
    pub(super) h_slab: PinnedScratch<'l, f64>,
    pub(super) h_canonical: Option<PinnedScratch<'l, f64>>,
    pub(super) h_info: Option<PinnedScratch<'l, i32>>,
    /// The orbital energies.
    pub(super) epsilon: PinnedScratch<'l, f64>,
    /// The transforms' host end, B_cv's own through the walks.
    pub(super) h_mo: Option<PinnedScratch<'l, f64>>,
    /// The streamed source's host end.
    pub(super) h_stage: Option<PinnedScratch<'l, f64>>,
    pub(super) h_walk: Option<PinnedScratch<'l, f64>>,
    pub(super) h_walk_info: Option<PinnedScratch<'l, i32>>,
}

impl<'l> Body<'l> {
    /// Carves `me`'s tenants from `scratch`, and hands back the once-only
    /// host ends and QD's spans, still to carve.
    pub(super) fn carve(scratch: &'l Lease<'l>, me: Spans) -> (Self, Once<'l>, Option<QdSpans>) {
        let dev = |span| scratch.device(GPU0, span);
        let [inactive, active, generalized, g_packed] = me.matrices;
        let [h1e, sr, si, sir] = me.one;
        let [dm3, f3ca, f3ac] = me.dm3;
        let body = Self {
            h_eff: dev(me.h_eff),
            eri: dev(me.eri),
            ppaa: dev(me.ppaa),
            papa: dev(me.papa),
            active_space: me.active_space.carve(scratch),
            gamma: dev(me.gamma),
            gamma2: dev(me.gamma2),
            rdm: dev(me.rdm),
            inactive: dev(inactive),
            active: dev(active),
            generalized: dev(generalized),
            g_packed: dev(g_packed),
            fock: dev(me.fock),
            f: dev(me.f),
            rot: dev(me.r),
            c_r: dev(me.c_r),
            canonical: dev(me.canonical),
            info: scratch.device(GPU0, me.info),
            t: dev(me.t),
            fi: dev(me.fi),
            resident: me.blocks.map(dev),
            slots: me.slots.map(dev),
            mo: dev(me.mo),
            h2e: dev(me.h2e),
            h2e_scratch: dev(me.h2e_scratch),
            h1e: dev(h1e),
            sr: dev(sr),
            si: dev(si),
            sir: dev(sir),
            contraction: dev(me.contraction),
            dm2: dev(me.dm2),
            dm3: dev(dm3),
            f3ca: dev(f3ca),
            f3ac: dev(f3ac),
            delta: dev(me.delta),
            walk: dev(me.walk),
            walk_info: scratch.device(GPU0, me.walk_info),
            h_slab: scratch.pinned(GPU0, me.h_slab),
            h_canonical: Some(scratch.pinned(GPU0, me.h_canonical)),
            h_info: Some(scratch.pinned(GPU0, me.h_info)),
            epsilon: scratch.pinned(GPU0, me.h_epsilon),
            h_mo: Some(scratch.pinned(GPU0, me.h_mo)),
            h_stage: Some(scratch.pinned(GPU0, me.h_stage)),
            h_walk: Some(scratch.pinned(GPU0, me.h_walk)),
            h_walk_info: Some(scratch.pinned(GPU0, me.h_walk_info)),
        };
        let once = Once {
            energy: scratch.pinned(GPU0, me.h_energy),
            delta: scratch.pinned(GPU0, me.h_delta),
        };
        (body, once, me.qd)
    }
}

/// The walks' source over the shared blocks ([`Streamed`]), each the head
/// of its tenant at `counts`: B_aa, B_ca and B_va whole on gpu0, B_cv on the transforms' host end `h_mo`, where
/// [`mo_blocks`] left it, and B_vc the same doubles with its pair
/// swapped, streamed through `slots` and `h_stage`.
pub(super) fn source<'s, 'l>(
    counts: &Counts,
    resident: &'s [DeviceScratch<'_, f64>; 3],
    h_mo: &'s Option<PinnedScratch<'_, f64>>,
    slots: &'s mut [DeviceScratch<'_, f64>; 2],
    h_stage: &'s mut Option<PinnedScratch<'l, f64>>,
) -> Streamed<'s, PinnedScratch<'l, f64>> {
    let (q, nv, lens) = (counts.aux, counts.virt, counts.lens());
    let data = h_mo.as_deref().expect("the transforms' host end is home");
    let data = &data[..lens.cv];
    let [aa, ca, va] = resident;
    let [s0, s1] = slots;
    let (l0, l1) = (s0.len(), s1.len());
    Streamed::new(
        [
            part(aa, 0, lens.aa),
            part(ca, 0, lens.ca),
            part(va, 0, lens.va),
        ],
        (
            BHost::Lent(data),
            [
                HostBlock {
                    at: 0,
                    strides: [nv * q, q],
                },
                HostBlock {
                    at: 0,
                    strides: [q, nv * q],
                },
            ],
        ),
        [part_mut(s0, 0, l0), part_mut(s1, 0, l1)],
        h_stage,
    )
}

/// All of `x`, as a [`Part`].
pub(super) fn whole<'a>(x: &'a DeviceScratch<'_, f64>) -> Part<'a, f64> {
    part(x, 0, x.len())
}
