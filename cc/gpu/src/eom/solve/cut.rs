//! The right sigma's cut and layout (`docs/eom_ccsd.md`, "The phases",
//! "What it holds"), moved from `fb-steps`' `eom/right.rs` (#3676).
//!
//! **Its cut** ([`Phases`]): the three phases from the grant beside the
//! resident set, the amplitudes' t2, u and `(ia|jb)`, R2, the blocks that
//! go up at t and along R1, and the right phase's result. `B̃_vv` and
//! `B̃ˣ_vv` go up from their host slabs as each phase's regime takes
//! them, whole in its scratch where they fit and otherwise streamed. A
//! grant the amplitudes take but a sigma does not is an `InvalidConfig`
//! naming `[ccsd] mem_per_gpu` and the bytes.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Layout, Lease, PinnedScratch, Span};

use super::GPU0;
use crate::ccsd::dress::DressPhase;
use crate::ccsd::iteration::Cut;
use crate::ccsd::ladder::LadderPhase;
use crate::eom::right::RightPhase;

/// A sigma's three phases, cut from one grant, the same on every GPU: the
/// dress phase, which the first-order dress shares; the ladder, cut for
/// the rows of `B̃ˣ_vv` and `B̃_vv` together; and the right phase.
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// The dress phase, at t1 and along R1.
    pub dress: DressPhase,
    /// The ladder, over `B̃ˣ_vv` and `B̃_vv`'s rows together.
    pub ladder: LadderPhase,
    /// The right phase.
    pub right: RightPhase,
}

impl Phases {
    /// The phases within `limit` bytes of each GPU, each cut from what
    /// the resident set leaves of it.
    ///
    /// # Errors
    /// `InvalidConfig` for a limit under [`least`](Phases::least), naming `[ccsd]
    /// mem_per_gpu`, the limit and the least.
    pub fn new(cut: &Cut, limit: u64) -> Result<Phases> {
        let grant = limit.saturating_sub(Self::resident_bytes(cut));
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let phases = DressPhase::new(q, (f, o, v), grant).and_then(|dress| {
            Ok(Phases {
                dress,
                ladder: LadderPhase::new(2 * q, o, v, grant)?,
                right: RightPhase::new(q, o, v, grant)?,
            })
        });
        phases.map_err(|_| {
            Error::config(format!(
                "[ccsd] mem_per_gpu = {limit}: the EOM-CCSD right sigma takes at least {} bytes \
                 of each GPU, its resident tensors and the largest of its phases' leasts",
                Self::least(cut)
            ))
        })
    }

    /// The fewest bytes of each GPU a sigma runs at: the resident set beside
    /// the largest of its phases' leasts.
    pub fn least(cut: &Cut) -> u64 {
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let phases = (DressPhase::least_bytes(q, (f, o, v)))
            .max(LadderPhase::least_bytes(2 * q, o, v))
            .max(RightPhase::bytes(q, o, v, 1, 1));
        Self::resident_bytes(cut).saturating_add(phases as u64)
    }

    /// The resident set's bytes on each GPU, at the 64-byte boundary the
    /// phases' scratch begins at.
    fn resident_bytes(cut: &Cut) -> u64 {
        let mut l = Layout::new();
        let _ = resident(cut, &mut l);
        l.bytes().next_multiple_of(64) as u64
    }

    /// The doubles of the one scratch the three share: the largest's.
    fn scratch_len(&self) -> usize {
        (self.dress.device_len())
            .max(self.ladder.device_len())
            .max(self.right.device_len())
    }
}

/// The resident spans, in [`Tenants`]' order, into `l`: t2, u, `(ia|jb)`,
/// R2, what goes up at t ([`Cut::up_lens`]' whole), what goes up along
/// R1 (its turn's head) and the right phase's result.
fn resident(cut: &Cut, l: &mut Layout) -> [Span<f64>; 7] {
    let (l2, (along, at)) = (cut.l2(), cut.up_lens());
    [
        l.span(l2),
        l.span(l2),
        l.span(l2),
        l.span(l2),
        l.span(at),
        l.span(along),
        l.span(cut.column()),
    ]
}

/// A sigma's scratch, one layout for a caller's budget and its lease's
/// carving ([`Tenants::carve`], [`Tenants::carve_gpu0`]): on every GPU the resident set then the phases' one scratch,
/// `device_common` and `pinned_common` bytes; then on gpu0 alone the
/// other GPUs' results on their way to their places and Φᴿ.
pub struct Tenants {
    /// Every tenant of gpu0's device scratch.
    pub device: Layout,
    /// Every tenant of gpu0's pinned scratch.
    pub pinned: Layout,
    /// The device bytes every GPU holds, the head of `device`.
    pub device_common: usize,
    /// The pinned bytes every GPU holds, the head of `pinned`.
    pub pinned_common: usize,
    t2: Span<f64>,
    u: Span<f64>,
    g: Span<f64>,
    r2: Span<f64>,
    /// F̃'s blocks with Φ, `B̃_oo`, `B̃_vo`, the energies (unread) and
    /// `B_ov`, laid out by `up_at`.
    up: Span<f64>,
    /// F̃ˣ's blocks with Φᴿ, `B̃ˣ_oo` and `B̃ˣ_vo`, as `up`'s head.
    up_x: Span<f64>,
    out: Span<f64>,
    phases: Span<f64>,
    star: Span<f64>,
    phi: Span<f64>,
    /// Pinned on every GPU: the two uploads' host ends, the amplitudes'
    /// (t2 up, R down on gpu0 and R2 up elsewhere), the result's, and the
    /// phases' staging and landing; on gpu0 Φ's and Φᴿ's.
    h_up: Span<f64>,
    h_up_x: Span<f64>,
    h_amps: Span<f64>,
    h_out: Span<f64>,
    h_dress: Span<f64>,
    h_ladder: Span<f64>,
    h_landing: Span<f64>,
    h_right: Span<f64>,
    h_phi: Span<f64>,
}

/// The layout at `cut` and the phases `p`.
pub fn tenants(cut: &Cut, p: &Phases) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let [t2, u, g, r2, up, up_x, out] = resident(cut, &mut device);
    let phases = device.span(p.scratch_len());
    let device_common = device.bytes();
    let (column, (along, at)) = (cut.column(), cut.up_lens());
    let h_up = pinned.span(at);
    let h_up_x = pinned.span(along);
    let h_amps = pinned.span(column);
    let h_out = pinned.span(column);
    let h_dress = pinned.span(p.dress.staging_len());
    let h_ladder = pinned.span(p.ladder.staging_len());
    let h_landing = pinned.span(p.ladder.landing_len());
    let h_right = pinned.span(p.right.staging_len());
    let pinned_common = pinned.bytes();
    let phi = cut.v * cut.v + cut.o * cut.o;
    Tenants {
        t2,
        u,
        g,
        r2,
        up,
        up_x,
        out,
        phases,
        star: device.span(column),
        phi: device.span(phi),
        h_up,
        h_up_x,
        h_amps,
        h_out,
        h_dress,
        h_ladder,
        h_landing,
        h_right,
        h_phi: pinned.span(phi),
        device_common,
        pinned_common,
        device,
        pinned,
    }
}

/// A sigma's host buffers, on the heap, charged by a caller's budget:
/// the dress phase's slabs and shares at t and F̃, their first-order
/// counterparts along R1 (`B_ov` has none) and F̃ˣ, and the ladder's
/// slices of every GPU but gpu0 on their way to gpu0.
pub struct Work {
    pub(super) oo: HeapSlab<f64>,
    pub(super) vo: HeapSlab<f64>,
    pub(super) ov: HeapSlab<f64>,
    pub(super) vv: HeapSlab<f64>,
    pub(super) shares: HeapSlab<f64>,
    pub(super) fock: HeapSlab<f64>,
    pub(super) oo_x: HeapSlab<f64>,
    pub(super) vo_x: HeapSlab<f64>,
    pub(super) vv_x: HeapSlab<f64>,
    pub(super) shares_x: HeapSlab<f64>,
    pub(super) fock_x: HeapSlab<f64>,
    pub(super) slices: HeapSlab<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p`, in its fields' order.
    pub fn lens(cut: &Cut, p: &Phases) -> [usize; 12] {
        let [oo, vo, ov, vv, shares] = p.dress.host_lens();
        let n = cut.f + cut.o + cut.v;
        let slices = p.ladder.slices_len();
        [
            oo,
            vo,
            ov,
            vv,
            shares,
            n * n,
            oo,
            vo,
            vv,
            shares,
            n * n,
            slices,
        ]
    }

    /// The buffers charged on `budget`'s heap at `lens`.
    pub fn budget(lens: [usize; 12], budget: &Budget<'_>) -> Work {
        let [
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            oo_x,
            vo_x,
            vv_x,
            shares_x,
            fock_x,
            slices,
        ] = lens.map(|l| budget.heap(l));
        Work {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            oo_x,
            vo_x,
            vv_x,
            shares_x,
            fock_x,
            slices,
        }
    }
}

/// One GPU's tenants, carved once ([`Tenants::carve`]).
pub struct OnGpu<'l> {
    pub(super) t2: DeviceScratch<'l, f64>,
    pub(super) u: DeviceScratch<'l, f64>,
    pub(super) g: DeviceScratch<'l, f64>,
    pub(super) r2: DeviceScratch<'l, f64>,
    pub(super) up: DeviceScratch<'l, f64>,
    pub(super) up_x: DeviceScratch<'l, f64>,
    pub(super) out: DeviceScratch<'l, f64>,
    pub(super) phases: DeviceScratch<'l, f64>,
    pub(super) h_up: Option<PinnedScratch<'l, f64>>,
    pub(super) h_up_x: Option<PinnedScratch<'l, f64>>,
    pub(super) h_amps: Option<PinnedScratch<'l, f64>>,
    pub(super) h_out: Option<PinnedScratch<'l, f64>>,
    pub(super) h_dress: Option<PinnedScratch<'l, f64>>,
    pub(super) h_ladder: Option<PinnedScratch<'l, f64>>,
    pub(super) h_landing: Option<PinnedScratch<'l, f64>>,
    pub(super) h_right: Option<PinnedScratch<'l, f64>>,
}

/// gpu0's own tenants, carved once ([`Tenants::carve_gpu0`]).
pub struct Gpu0<'l> {
    pub(super) star: DeviceScratch<'l, f64>,
    pub(super) phi: DeviceScratch<'l, f64>,
    pub(super) h_phi: Option<PinnedScratch<'l, f64>>,
}

impl Tenants {
    /// GPU `k`'s tenants of this layout, carved from `scratch`: every
    /// GPU's, gpu0's among them.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>, k: usize) -> OnGpu<'l> {
        OnGpu {
            t2: scratch.device(k, self.t2),
            u: scratch.device(k, self.u),
            g: scratch.device(k, self.g),
            r2: scratch.device(k, self.r2),
            up: scratch.device(k, self.up),
            up_x: scratch.device(k, self.up_x),
            out: scratch.device(k, self.out),
            phases: scratch.device(k, self.phases),
            h_up: Some(scratch.pinned(k, self.h_up)),
            h_up_x: Some(scratch.pinned(k, self.h_up_x)),
            h_amps: Some(scratch.pinned(k, self.h_amps)),
            h_out: Some(scratch.pinned(k, self.h_out)),
            h_dress: Some(scratch.pinned(k, self.h_dress)),
            h_ladder: Some(scratch.pinned(k, self.h_ladder)),
            h_landing: Some(scratch.pinned(k, self.h_landing)),
            h_right: Some(scratch.pinned(k, self.h_right)),
        }
    }

    /// gpu0's own tenants of this layout, carved from `scratch`: Φᴿ's and
    /// the other GPUs' results on their way to their places.
    #[must_use]
    pub fn carve_gpu0<'l>(self, scratch: &'l Lease<'_>) -> Gpu0<'l> {
        Gpu0 {
            star: scratch.device(GPU0, self.star),
            phi: scratch.device(GPU0, self.phi),
            h_phi: Some(scratch.pinned(GPU0, self.h_phi)),
        }
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// A grant a byte under a sigma's least is refused, naming `[ccsd]
    /// mem_per_gpu` and the least; the least itself is taken.
    #[test]
    fn a_grant_under_a_sigmas_least_is_refused_naming_the_bytes() {
        let cut = Cut::extents(116, (1, 4, 19)).unwrap();
        let least = Phases::least(&cut);
        assert!(Phases::new(&cut, least).is_ok());
        let refused = Phases::new(&cut, least - 1).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::InvalidConfig);
        let message = refused.to_string();
        assert!(message.contains("[ccsd] mem_per_gpu"), "{message}");
        assert!(message.contains(&least.to_string()), "{message}");
    }
}
