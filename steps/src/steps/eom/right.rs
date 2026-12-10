//! The right sigma's turn (`docs/eom_ccsd.md`, "The right sigma", "The
//! phases"): one application `σ = A R` over every GPU at the amplitudes
//! the `ccsd` step converged, laid out as its residual turn is
//! (`ccsd/turn.rs`): task `p` of a fixed order GPU `p mod n`'s, every GPU
//! under every GPU's lock, within `[ccsd] mem_per_gpu`. A turn
//! ([`Sigma::apply`]) is
//!
//! 1. on gpu0 Φᴿ from `(ia|jb)` and R2, and R and Φᴿ down;
//! 2. the first-order dress at t1 and R1 on every GPU, its batches dealt,
//!    `B̃ˣ_oo`, `B̃ˣ_vo` and `B̃ˣ_vv` into the host slabs, then F̃ˣ on the
//!    host;
//! 3. on every GPU, F̃ˣ's blocks with Φᴿ (`F′ˣ = F̃ˣ ∓ Φᴿ`), `B̃ˣ_oo` and
//!    `B̃ˣ_vo` up, and R2 on every other GPU than gpu0; the ladder's term,
//!    each task's tile of `B̃_vv` at R2 and then the mixed tile of `B̃ˣ_vv`
//!    and `B̃_vv` at t2 into one slice; the right phase by occupied block;
//!    gpu0's ladder share straight into σ and its rows kept, every other
//!    GPU's slices and rows down;
//! 4. on gpu0 the other GPUs' slices and rows up and placed by task, and
//!    `σ2 = σ^lad + Ŝˣ + P Ŝˣ` and σ1 by the permute-add.
//!
//! Its interface is the nonsymmetric Davidson's product: R on gpu0 as one
//! `o² v² + o v` vector, `[R2, R1]` in the amplitudes' `[t2, t1]` order,
//! in, and σ on gpu0 in the same layout out. What every sigma reads at
//! the amplitudes is set up once ([`Sigma::start`]): the dress at t1 into
//! the host slabs and F̃, and on every GPU t2, u, `(ia|jb)`, the slabs at
//! t and F′, Φ formed on gpu0.
//!
//! **The host waits** are the residual turn's: R and Φᴿ down from gpu0
//! once a sigma, read before the dress, which takes R1, and before the
//! other GPUs' R2 goes up; each other GPU's slices and rows down and
//! every GPU's uploads, read after its last enqueue; and on gpu0 the other
//! GPUs' slices and rows up, read before their pinned ends are reused.
//! The phases' rings wait on their own copies inside them.
//!
//! **Its cut** ([`Phases`]): the three phases from the grant beside the
//! resident set, the amplitudes' t2, u and `(ia|jb)`, R2, the blocks that
//! go up at t and along R1, and the right phase's result. `B̃_vv` and
//! `B̃ˣ_vv` go up from their host slabs as each phase's regime takes
//! them, whole in its scratch where they fit and otherwise streamed. A
//! grant the amplitudes take but a sigma does not is an `InvalidConfig`
//! naming `[ccsd] mem_per_gpu` and the bytes.

use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::eom::right::RightPhase;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Layout, Lease, PinnedScratch, Span};

use crate::steps::GPU0;
use crate::steps::ccsd::cut::Cut;

mod sigma;
#[cfg(test)]
mod tests;

/// A sigma's three phases, cut from one grant, the same on every GPU: the
/// dress phase, which the first-order dress shares; the ladder, cut for
/// the rows of `B̃ˣ_vv` and `B̃_vv` together; and the right phase.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Phases {
    pub(crate) dress: DressPhase,
    pub(crate) ladder: LadderPhase,
    pub(crate) right: RightPhase,
}

impl Phases {
    /// The phases within `limit` bytes of each GPU, each cut from what
    /// the resident set leaves of it.
    ///
    /// # Errors
    /// `InvalidConfig` for a limit under [`least`](Phases::least), naming `[ccsd]
    /// mem_per_gpu`, the limit and the least.
    pub(crate) fn new(cut: &Cut, limit: u64) -> Result<Phases> {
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
    pub(crate) fn least(cut: &Cut) -> u64 {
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

/// A sigma's scratch, one layout for a step's `mem_budget` and the body's
/// carving: on every GPU the resident set then the phases' one scratch,
/// `device_common` and `pinned_common` bytes; then on gpu0 alone the
/// other GPUs' results on their way to their places and Φᴿ.
pub(crate) struct Tenants {
    pub(crate) device: Layout,
    pub(crate) pinned: Layout,
    pub(crate) device_common: usize,
    pub(crate) pinned_common: usize,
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
pub(crate) fn tenants(cut: &Cut, p: &Phases) -> Tenants {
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

/// A sigma's host buffers, on the heap, charged by a step's `mem_budget`:
/// the dress phase's slabs and shares at t and F̃, their first-order
/// counterparts along R1 (`B_ov` has none) and F̃ˣ, and the ladder's
/// slices of every GPU but gpu0 on their way to gpu0.
pub(crate) struct Work {
    oo: HeapSlab<f64>,
    vo: HeapSlab<f64>,
    ov: HeapSlab<f64>,
    vv: HeapSlab<f64>,
    shares: HeapSlab<f64>,
    fock: HeapSlab<f64>,
    oo_x: HeapSlab<f64>,
    vo_x: HeapSlab<f64>,
    vv_x: HeapSlab<f64>,
    shares_x: HeapSlab<f64>,
    fock_x: HeapSlab<f64>,
    slices: HeapSlab<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p`, in its fields' order.
    pub(crate) fn lens(cut: &Cut, p: &Phases) -> [usize; 12] {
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
    pub(crate) fn budget(lens: [usize; 12], budget: &Budget<'_>) -> Work {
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

/// One GPU's tenants, carved once.
struct OnGpu<'l> {
    t2: DeviceScratch<'l, f64>,
    u: DeviceScratch<'l, f64>,
    g: DeviceScratch<'l, f64>,
    r2: DeviceScratch<'l, f64>,
    up: DeviceScratch<'l, f64>,
    up_x: DeviceScratch<'l, f64>,
    out: DeviceScratch<'l, f64>,
    phases: DeviceScratch<'l, f64>,
    h_up: Option<PinnedScratch<'l, f64>>,
    h_up_x: Option<PinnedScratch<'l, f64>>,
    h_amps: Option<PinnedScratch<'l, f64>>,
    h_out: Option<PinnedScratch<'l, f64>>,
    h_dress: Option<PinnedScratch<'l, f64>>,
    h_ladder: Option<PinnedScratch<'l, f64>>,
    h_landing: Option<PinnedScratch<'l, f64>>,
    h_right: Option<PinnedScratch<'l, f64>>,
}

/// gpu0's own tenants, carved once.
struct Gpu0<'l> {
    star: DeviceScratch<'l, f64>,
    phi: DeviceScratch<'l, f64>,
    h_phi: Option<PinnedScratch<'l, f64>>,
}

/// A sigma over every GPU of a step's streams at the amplitudes: the cut
/// and its phases, what the dress reads, the host buffers and each GPU's
/// tenants carved from the step's lease.
pub(crate) struct Sigma<'a, 'l> {
    cut: Cut,
    p: Phases,
    n: usize,
    /// Every orbital's energy, the MO store's three blocks and t1.
    eps: &'a [f64],
    store: [&'a [f64]; 3],
    t1: &'a [f64],
    work: &'a mut Work,
    gpus: Vec<OnGpu<'l>>,
    zero: Gpu0<'l>,
}

impl<'a, 'l> Sigma<'a, 'l> {
    /// The sigma over `n` GPUs at `cut` and `p`, each GPU's tenants carved
    /// from `scratch` by [`tenants`]' layout; `eps`, `store` and `t1` as
    /// the `ccsd` step's dress reads them.
    pub(crate) fn new(
        (cut, p): (Cut, Phases),
        n: usize,
        scratch: &'l Lease<'_>,
        (eps, store, t1): (&'a [f64], [&'a [f64]; 3], &'a [f64]),
        work: &'a mut Work,
    ) -> Sigma<'a, 'l> {
        let gpus = (0..n)
            .map(|k| {
                let t = tenants(&cut, &p);
                OnGpu {
                    t2: scratch.device(k, t.t2),
                    u: scratch.device(k, t.u),
                    g: scratch.device(k, t.g),
                    r2: scratch.device(k, t.r2),
                    up: scratch.device(k, t.up),
                    up_x: scratch.device(k, t.up_x),
                    out: scratch.device(k, t.out),
                    phases: scratch.device(k, t.phases),
                    h_up: Some(scratch.pinned(k, t.h_up)),
                    h_up_x: Some(scratch.pinned(k, t.h_up_x)),
                    h_amps: Some(scratch.pinned(k, t.h_amps)),
                    h_out: Some(scratch.pinned(k, t.h_out)),
                    h_dress: Some(scratch.pinned(k, t.h_dress)),
                    h_ladder: Some(scratch.pinned(k, t.h_ladder)),
                    h_landing: Some(scratch.pinned(k, t.h_landing)),
                    h_right: Some(scratch.pinned(k, t.h_right)),
                }
            })
            .collect();
        let t = tenants(&cut, &p);
        let zero = Gpu0 {
            star: scratch.device(GPU0, t.star),
            phi: scratch.device(GPU0, t.phi),
            h_phi: Some(scratch.pinned(GPU0, t.h_phi)),
        };
        Sigma {
            cut,
            p,
            n,
            eps,
            store,
            t1,
            work,
            gpus,
            zero,
        }
    }
}
