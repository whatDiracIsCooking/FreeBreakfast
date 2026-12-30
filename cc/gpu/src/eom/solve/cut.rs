//! The right sigma's cut and layout (`docs/eom_ccsd.md`, "The phases",
//! "What it holds").
//!
//! **Its cut** ([`Phases`]): the three phases from the grant beside the
//! resident set, the amplitudes' t2, u and `(ia|jb)`, R2, the blocks that
//! go up at t and along R1, and the right phase's result. **Held**
//! ([`Phases::held`]), where the grant holds `B̃_vv` and `B̃ˣ_vv` whole
//! beside the resident set and every phase's least: both stay on each
//! GPU, `B̃_vv` from the start and `B̃ˣ_vv` from each sigma's
//! first-order dress, and the ladder and right phases read them in place.
//! Otherwise both go up from their host slabs as each phase's regime
//! takes them, whole in its scratch where they fit and otherwise
//! streamed. A grant the amplitudes take but a sigma does not is an
//! `InvalidConfig` naming `[ccsd] mem_per_gpu` and the bytes. ξ's
//! first-order dress ([`Phases::xi`]) is cut within the dress phase's own
//! scratch, a narrower batch for its third stack, so it adds no device
//! bytes but at the least.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span};

use super::GPU0;
use crate::ccsd::OrbitalCounts;
use crate::ccsd::dress::DressPhase;
use crate::ccsd::hessian::dress::FirstOrderDress;
use crate::ccsd::iteration::Cut;
use crate::ccsd::ladder::LadderPhase;
use crate::eom::right::RightPhase;

/// Holds a sigma's three phases, cut from one grant, the same on every GPU.
///
/// They are the dress phase, which the first-order dress shares; the ladder,
/// cut for the rows of `B̃ˣ_vv` and `B̃_vv` together; and the right phase;
/// both read the two slabs in place when they are [`held`](Phases::held).
///
/// ```
/// use fb_cc::ccsd::iteration::Cut;
/// use fb_cc::eom::solve::Phases;
///
/// let cut = Cut::extents(116, (1, 4, 19)).unwrap();
/// // Everything fits: both slabs held, the phases cut in place.
/// let p = Phases::new(&cut, u64::MAX).unwrap();
/// assert!(p.held && p.right.vir_width() == 0);
/// // The least holds neither: both slabs go up from the host.
/// let p = Phases::new(&cut, Phases::least(&cut)).unwrap();
/// assert!(!p.held && p.right.vir_width() == 1);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// The dress phase, at t1 and along R1.
    pub dress: DressPhase,
    /// The ladder, over `B̃ˣ_vv` and `B̃_vv`'s rows together.
    pub ladder: LadderPhase,
    /// The right phase.
    pub right: RightPhase,
    /// ξ's first-order dress at a first-order store
    /// ([`Sigma::xi`](super::Sigma::xi)), cut within the dress phase's
    /// scratch.
    pub xi: FirstOrderDress,
    /// Whether `B̃_vv` and `B̃ˣ_vv` are held on each GPU through the solve,
    /// the ladder and right phases cut in place.
    pub held: bool,
}

impl Phases {
    /// The phases within `limit` bytes of each GPU, beside the resident
    /// set: `B̃_vv` and `B̃ˣ_vv` held beside it and the ladder and right
    /// phases cut in place where the rest of the grant holds every
    /// phase's least, as the amplitudes' turn holds `B̃_vv`; and otherwise
    /// each phase cut from the whole grant, both slabs up from the host.
    ///
    /// # Errors
    /// `InvalidConfig` for a limit under [`least`](Phases::least), naming `[ccsd]
    /// mem_per_gpu`, the limit and the least.
    pub fn new(cut: &Cut, limit: u64) -> Result<Self> {
        let grant = limit.saturating_sub(Self::resident_bytes(cut));
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        // ξ's dress within the dress phase's scratch, or its least where
        // that is more, inside the grant.
        let xi = |dress: &DressPhase, grant: usize| {
            let least = FirstOrderDress::least_bytes(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
            );
            let bytes = (size_of::<f64>() * dress.device_len()).max(least);
            if bytes > grant {
                return Err(Error::config("ξ's first-order dress is past the grant"));
            }
            FirstOrderDress::new(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
                bytes,
            )
        };
        let held = grant.checked_sub(Self::held_bytes(cut)).and_then(|rest| {
            let dress = DressPhase::new(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
                rest,
            )
            .ok()?;
            Some(Self {
                dress,
                ladder: LadderPhase::in_place(2 * q, o, v, rest).ok()?,
                right: RightPhase::in_place(q, o, v, rest).ok()?,
                xi: xi(&dress, rest).ok()?,
                held: true,
            })
        });
        if let Some(held) = held {
            return Ok(held);
        }
        let phases = DressPhase::new(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
            grant,
        )
        .and_then(|dress| {
            Ok(Self {
                dress,
                ladder: LadderPhase::new(2 * q, o, v, grant)?,
                right: RightPhase::new(q, o, v, grant)?,
                xi: xi(&dress, grant)?,
                held: false,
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
    /// the largest of its phases' leasts, ξ's dress's for the dress's.
    pub fn least(cut: &Cut) -> u64 {
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let phases = (FirstOrderDress::least_bytes(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
        ))
        .max(LadderPhase::least_bytes(2 * q, o, v))
        .max(RightPhase::bytes(q, o, v, 1, 1));
        Self::resident_bytes(cut).saturating_add(phases as u64)
    }

    /// The bytes of `B̃_vv` and `B̃ˣ_vv` held, each at the 64-byte
    /// boundary the next tenant begins at.
    fn held_bytes(cut: &Cut) -> usize {
        2 * (size_of::<f64>() * cut.vv_len()).next_multiple_of(64)
    }

    /// The resident set's bytes on each GPU, at the 64-byte boundary the
    /// phases' scratch begins at.
    fn resident_bytes(cut: &Cut) -> u64 {
        let mut l = Layout::new();
        let _ = resident(cut, &mut l);
        l.bytes().next_multiple_of(64) as u64
    }

    /// The doubles of the one scratch the four share: the largest's.
    fn scratch_len(&self) -> usize {
        (self.dress.device_len())
            .max(self.ladder.device_len())
            .max(self.right.device_len())
            .max(self.xi.phase().device_len())
    }
}

/// The resident spans, in [`Tenants`]' order, into `l`: t2, u, `(ia|jb)`,
/// R2 (ξ's `(ia|jb)ˣ`), what goes up at t and what goes up along R1 or
/// at a first-order store, each [`Cut::up_lens`]' whole, and the right
/// phase's result.
fn resident(cut: &Cut, l: &mut Layout) -> [Span<f64>; 7] {
    let (l2, (_, at)) = (cut.l2(), cut.up_lens());
    [
        l.span(l2),
        l.span(l2),
        l.span(l2),
        l.span(l2),
        l.span(at),
        l.span(at),
        l.span(cut.column()),
    ]
}

/// Holds the layout of a sigma's scratch, one for a caller's budget and its
/// lease's carving ([`Tenants::carve`], [`Tenants::carve_gpu0`]).
///
/// It covers on every GPU the resident set, `B̃_vv` and `B̃ˣ_vv` where
/// [held](Phases::held), then the phases' one scratch, `device_common` and
/// `pinned_common` bytes; then on gpu0 alone the other GPUs' results on their
/// way to their places, then σ2's transpose in the sum, and Φᴿ (or Φˣ).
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
    /// F̃ˣ's blocks with Φᴿ, `B̃ˣ_oo` and `B̃ˣ_vo`, as `up`'s head; for
    /// ξ, with Φˣ, and `Bˣ_ov` at `up`'s.
    up_x: Span<f64>,
    out: Span<f64>,
    /// `B̃_vv` and `B̃ˣ_vv` held through the solve ([`Phases::held`]);
    /// empty otherwise.
    vv: Span<f64>,
    vv_x: Span<f64>,
    phases: Span<f64>,
    star: Span<f64>,
    phi: Span<f64>,
    /// Pinned on every GPU: the two uploads' host ends, the amplitudes'
    /// (t2 up, R down on gpu0 and R2 up elsewhere), the result's, and the
    /// phases' staging and landing, ξ's dress's last; on gpu0 Φ's and
    /// Φᴿ's.
    h_up: Span<f64>,
    h_up_x: Span<f64>,
    h_amps: Span<f64>,
    h_out: Span<f64>,
    h_dress: Span<f64>,
    h_ladder: Span<f64>,
    h_landing: Span<f64>,
    h_right: Span<f64>,
    h_xi: Span<f64>,
    h_phi: Span<f64>,
}

/// The layout at `cut` and the phases `p`.
pub fn tenants(cut: &Cut, p: &Phases) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let [t2, u, g, r2, up, up_x, out] = resident(cut, &mut device);
    let held = if p.held { cut.vv_len() } else { 0 };
    let (vv, vv_x) = (device.span(held), device.span(held));
    let phases = device.span(p.scratch_len());
    let device_common = device.bytes();
    let (column, (_, at)) = (cut.column(), cut.up_lens());
    let h_up = pinned.span(at);
    let h_up_x = pinned.span(at);
    let h_amps = pinned.span(column);
    let h_out = pinned.span(column);
    let h_dress = pinned.span(p.dress.staging_len());
    let h_ladder = pinned.span(p.ladder.staging_len());
    let h_landing = pinned.span(p.ladder.landing_len());
    let h_right = pinned.span(p.right.staging_len());
    let h_xi = pinned.span(p.xi.phase().staging_len());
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
        vv,
        vv_x,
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
        h_xi,
        h_phi: pinned.span(phi),
        device_common,
        pinned_common,
        device,
        pinned,
    }
}

/// Holds a sigma's host buffers, on the heap and charged by a caller's
/// budget.
///
/// They are the dress phase's slabs and shares at t and F̃, their first-order
/// counterparts along R1 or at a first-order store (the shares either
/// dress's; `B_ov`'s none, its slab taking ξ's undressed `Bˣ_ov` once the
/// start has sent it up) and F̃ˣ, and the ladder's slices of every GPU but
/// gpu0 on their way to gpu0, every GPU's for ξ.
pub struct Work {
    pub(super) oo: HeapBuf<f64>,
    pub(super) vo: HeapBuf<f64>,
    pub(super) ov: HeapBuf<f64>,
    pub(super) vv: HeapBuf<f64>,
    pub(super) shares: HeapBuf<f64>,
    pub(super) fock: HeapBuf<f64>,
    pub(super) oo_x: HeapBuf<f64>,
    pub(super) vo_x: HeapBuf<f64>,
    pub(super) vv_x: HeapBuf<f64>,
    pub(super) shares_x: HeapBuf<f64>,
    pub(super) fock_x: HeapBuf<f64>,
    pub(super) slices: HeapBuf<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p`, in its fields' order.
    pub fn lens(cut: &Cut, p: &Phases) -> [usize; 12] {
        let [oo, vo, ov, vv, shares] = p.dress.host_lens();
        let shares_x = shares.max(p.xi.phase().host_lens()[4]);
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
            shares_x,
            n * n,
            slices,
        ]
    }

    /// The buffers charged on `budget`'s heap at `lens`.
    pub fn budget(lens: [usize; 12], budget: &Budget<'_>) -> Self {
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
        Self {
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
    pub(super) vv: DeviceScratch<'l, f64>,
    pub(super) vv_x: DeviceScratch<'l, f64>,
    pub(super) phases: DeviceScratch<'l, f64>,
    pub(super) h_up: Option<PinnedScratch<'l, f64>>,
    pub(super) h_up_x: Option<PinnedScratch<'l, f64>>,
    pub(super) h_amps: Option<PinnedScratch<'l, f64>>,
    pub(super) h_out: Option<PinnedScratch<'l, f64>>,
    pub(super) h_dress: Option<PinnedScratch<'l, f64>>,
    pub(super) h_ladder: Option<PinnedScratch<'l, f64>>,
    pub(super) h_landing: Option<PinnedScratch<'l, f64>>,
    pub(super) h_right: Option<PinnedScratch<'l, f64>>,
    pub(super) h_xi: Option<PinnedScratch<'l, f64>>,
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
            vv: scratch.device(k, self.vv),
            vv_x: scratch.device(k, self.vv_x),
            phases: scratch.device(k, self.phases),
            h_up: Some(scratch.pinned(k, self.h_up)),
            h_up_x: Some(scratch.pinned(k, self.h_up_x)),
            h_amps: Some(scratch.pinned(k, self.h_amps)),
            h_out: Some(scratch.pinned(k, self.h_out)),
            h_dress: Some(scratch.pinned(k, self.h_dress)),
            h_ladder: Some(scratch.pinned(k, self.h_ladder)),
            h_landing: Some(scratch.pinned(k, self.h_landing)),
            h_right: Some(scratch.pinned(k, self.h_right)),
            h_xi: Some(scratch.pinned(k, self.h_xi)),
        }
    }

    /// gpu0's own tenants of this layout, carved from `scratch`: Φᴿ's and
    /// the other GPUs' results on their way to their places, then σ2's
    /// transpose in the sum.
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

    /// The held regime is chosen from the first limit that holds the
    /// resident set, `B̃_vv` and `B̃ˣ_vv` and the largest of ξ's dress's
    /// least and the in-place ladder's and right phase's, and not
    /// a byte under it, where the phases go back to their host slabs;
    /// either way the sigma's tenants on each GPU are within the limit.
    #[test]
    fn the_held_regime_is_chosen_where_the_grant_holds_both_slabs() {
        let cut = Cut::extents(116, (1, 4, 19)).unwrap();
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        // The in-place ladder's least, a width of one: the tile and the
        // slice and its mirror (`LadderPhase::in_place`).
        let ladder = size_of::<f64>() * (v * v + 2 * o * o);
        let phases = (FirstOrderDress::least_bytes(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
        ))
        .max(ladder)
        .max(RightPhase::bytes(q, o, v, 1, 0));
        let first = Phases::resident_bytes(&cut) + (Phases::held_bytes(&cut) + phases) as u64;
        assert!(Phases::least(&cut) < first);
        for (limit, held) in [(u64::MAX, true), (first, true), (first - 1, false)] {
            let p = Phases::new(&cut, limit).unwrap();
            assert_eq!(p.held, held, "at {limit} bytes");
            assert_eq!(p.right.vir_width() == 0, held, "at {limit} bytes");
            let common = tenants(&cut, &p).device_common as u64;
            assert!(common <= limit, "{common} bytes of tenants at {limit}");
        }
        let p = Phases::new(&cut, first).unwrap();
        // The resident set, the two slabs and the phases' one scratch.
        let held = Phases::held_bytes(&cut) + size_of::<f64>() * p.scratch_len();
        let want = Phases::resident_bytes(&cut) + held as u64;
        assert_eq!(tenants(&cut, &p).device_common as u64, want);
    }
}
