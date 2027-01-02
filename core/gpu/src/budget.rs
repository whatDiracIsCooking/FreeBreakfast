//! `core::budget`: the step layer's memory budget (`docs/memory.md`,
//! "The budget").
//!
//! The ledger of caps and counters, the [`Budget`] handle a
//! step's `mem_budget` allocates through, the buffers it hands back, and
//! step scratch: declared per step, packed by finish
//! ([`Ledger::finish`]), lent to its body as a [`Lease`].
//!
//! The C++ tree's counterpart is pre-flight and the footprints,
//! which this replaces by counting the allocations themselves.
//!
//! Each [`Budget`] call for memory a step's `Output` owns, in order: adds
//! the bytes to the column's atomic counter and to the step's line of the
//! table; checks the counter against the cap, and sets the ledger's `over`
//! flag past it; allocates, unless the flag is set. [`Budget::scratch`] and
//! [`Budget::locks`] only record a line.
//!
//! [`Ledger::finish`] is the budget DAG's last node. It packs each gpu and
//! kind's scratch into one scratch pool by the DAG's closure
//! ([`fb_core::pack`]). It adds each packed peak and the fixed handle
//! workspace (`device::HANDLE_WORKSPACE_BYTES`) to its counter and checks
//! again. It grants a gpu's claims ([`Budget::claim`]) what the cap then
//! leaves, in their [`Rank`] order, and charges a [`Resident::Direct`] heap buffer
//! ([`Budget::heap_resident`]) its streamed elements. Then it either
//! refuses the whole plan with the table, or allocates the scratch pools,
//! the workspaces, the claims' device buffers and the resident heap
//! buffers.
//!
//! ```
//! use fb_core_gpu::budget::{Backing, Cap, Caps, Kind, Layout, Ledger};
//!
//! let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
//! let caps = Caps { device: vec![cap(1 << 30)], host: cap(1 << 30) };
//! let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
//!
//! // Two steps, `b` reading `a`: their scratch may overlap.
//! let mut layout = Layout::new();
//! let span = layout.span::<f64>(1024);
//! for step in ["a", "b"] {
//!     ledger.budget(step).scratch(0, Kind::Pinned, layout.bytes());
//! }
//! ledger.finish(&["a", "b"], &[vec![], vec![0]]).unwrap();
//! assert!(ledger.regions().iter().all(|r| r.offset == 0 && r.bytes == 8192));
//!
//! // `a`'s run is lent its region, by the wrapper (here by a test build's
//! // `lease`), and carves its scratch from it.
//! let lease = ledger.lease("a");
//! let mut scratch = lease.pinned(0, span);
//! scratch.fill(1.0);
//! assert_eq!(scratch.len(), 1024);
//! ```
//!
//! No step holds a `Budget` in execute mode: its body is never given one, and
//! the buffers' constructors are private to this crate, whose `budget`
//! module alone calls the raw `wwr-sys` allocators (`clippy.toml`'s ban). What
//! a body takes from the plain heap is outside the budget, small host
//! scratch by policy: the [`AllocationRecord`] a test binary installs
//! keeps it under [`RECORD_THRESHOLD`] per allocation, and the table
//! prints an execute's peak heap growth as its unbudgeted line
//! ([`Ledger::measure_execute`]).

mod buffers;
mod carve_set;
mod host;
mod lease;
mod ledger;
mod rank;
mod raw;
mod record;
mod tenant;
#[cfg(test)]
mod tests;
mod width;

pub use buffers::{Claim, DeviceBuf, HeapBuf, HeapResident, PinnedBuf, Plain, Resident};
use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
pub(crate) use host::host_available;
pub use lease::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
pub(crate) use ledger::locked;
pub use ledger::{Budget, Ledger, RegionInfo};
pub use rank::Rank;
#[cfg(any(test, feature = "test-support"))]
pub(crate) use raw::live::unplanted;
#[cfg(any(test, feature = "test-support"))]
pub use raw::live::{live_bytes, planted};
pub use record::{AllocationRecord, RECORD_THRESHOLD};
pub(crate) use record::{fold, watched};
pub use tenant::{DeviceTenant, PinnedTenant};
pub use width::{rows_under, widest, widest_in};

/// What a scratch pool is aligned to, and every region inside it.
const ALIGN: u64 = 256;

/// The two kinds of step scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// Device memory on one gpu.
    Device,
    /// Page-locked host memory, staged for one gpu.
    Pinned,
}

/// Where a ledger's bytes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Device and pinned memory through wwr.
    Real,
    /// Everything on the plain host heap, device and pinned columns included:
    /// the device-free tests run their steps with it, on no gpu.
    Host,
    /// Nothing is allocated: counted and checked only, every buffer empty.
    /// A plan budgeted so cannot be executed. No device is read: a
    /// defaulted device cap is none, and a solver's work buffer 0.
    Dry,
    /// A dry budget on the cards the run names: their handles made and
    /// their caps and solvers' work buffers read as [`Backing::Real`]
    /// reads them, so the table is the run's; no buffer allocated and
    /// nothing run, as [`Backing::Dry`].
    DryOnCards,
}

impl Backing {
    /// Whether a budget accepted over it allocates its buffers: not on a
    /// dry budget, with cards or without.
    #[must_use]
    pub fn allocates(self) -> bool {
        matches!(self, Self::Real | Self::Host)
    }

    /// Whether setup makes the devices' handles and reads their caps and
    /// solvers' sizes.
    ///
    /// ```
    /// use fb_core_gpu::budget::Backing;
    ///
    /// // `--budget-only` on a card: read like a run, allocated like `Dry`.
    /// assert!(Backing::DryOnCards.reads_cards() && !Backing::DryOnCards.allocates());
    /// ```
    #[must_use]
    pub fn reads_cards(self) -> bool {
        matches!(self, Self::Real | Self::DryOnCards)
    }
}

/// A cap as the config wrote it and as the plan is checked against it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cap {
    /// What the config gave; `None` for a defaulted cap.
    pub written: Option<u64>,
    /// What the plan is checked against.
    pub used: u64,
    /// The machine's reading it was resolved against, `None` with no
    /// reading: what a test checks a defaulted cap's arithmetic against,
    /// since a second reading moves with every other user of the card.
    pub reading: Option<u64>,
}

impl Cap {
    /// Clamp a cap to what the machine has at init. A defaulted cap is the
    /// reading less `margin`; an explicit one is used as written, the user
    /// owning the margin, unless it is past the reading, and then it is the
    /// reading itself. With no reading (a dry budget on no gpu) the cap is
    /// as written, or none.
    ///
    /// ```
    /// use fb_core_gpu::budget::Cap;
    ///
    /// let gib = 1u64 << 30;
    /// // Past the machine: the reading itself, no margin taken.
    /// assert_eq!(Cap::resolve(Some(64 * gib), Some(10 * gib), gib).used, 10 * gib);
    /// ```
    #[must_use]
    pub fn resolve(written: Option<u64>, reading: Option<u64>, margin: u64) -> Self {
        let used = match (written, reading) {
            (Some(w), Some(r)) => w.min(r),
            (Some(w), None) => w,
            (None, Some(r)) => r.saturating_sub(margin),
            (None, None) => u64::MAX,
        };
        Self {
            written,
            used,
            reading,
        }
    }
}

/// The device margin of a defaulted cap: the larger of 4 GiB and 5% of
/// the gpu's total memory.
///
/// It covers what the budget does not count, the kernels' stack the
/// largest of it (`docs/memory.md`, "Caps and margins").
#[must_use]
pub fn device_margin(total: u64) -> u64 {
    (4 << 30).max(total / 20)
}

/// The host margin of a defaulted cap: the larger of 1 GiB and 5% of the
/// available memory.
#[must_use]
pub(crate) fn host_margin(available: u64) -> u64 {
    (1 << 30).max(available / 20)
}

/// The caps the counters are checked against.
#[derive(Clone, Debug)]
pub struct Caps {
    /// Device memory, per gpu.
    pub device: Vec<Cap>,
    /// The host: heap and pinned bytes together.
    pub host: Cap,
}

impl Caps {
    /// The caps of a run over the gpus `physical` (the device each is on),
    /// each resolved against the machine ([`Cap::resolve`]): `device[i]`
    /// and `host` as the config wrote them. Where the backing reads the
    /// cards ([`Backing::reads_cards`]) a gpu's reading is its device's free memory and its margin
    /// [`device_margin`] of the total, each split evenly between the gpus
    /// on one device; read it after the handles exist, so the reading sees
    /// them. Otherwise a device cap is as written. The host's reading is
    /// [`host_available`], less [`host_margin`] when defaulted.
    ///
    /// # Errors
    /// The device's or the host's reading.
    #[debug_requires(eq!(device.len(), physical.len()), "one written device cap per gpu")]
    pub fn read(
        physical: &[i32],
        device: &[Option<u64>],
        host: Option<u64>,
        backing: Backing,
    ) -> Result<Self> {
        let mut caps = Vec::with_capacity(physical.len());
        for (&p, &written) in physical.iter().zip(device) {
            caps.push(if backing.reads_cards() {
                let gpus_on_device = physical.iter().filter(|&&q| q == p).count() as u64;
                let (free, total) = crate::device::memory(p)?;
                Cap::resolve(
                    written,
                    Some(free / gpus_on_device),
                    device_margin(total) / gpus_on_device,
                )
            } else {
                Cap::resolve(written, None, 0)
            });
        }
        let available = host_available()?;
        Ok(Self {
            device: caps,
            host: Cap::resolve(host, Some(available), host_margin(available)),
        })
    }
}

/// The least bytes the planned readers of a step need of it, the
/// planner's fold of their [`Step::demands`](crate::flow::Step::demands).
///
/// It holds the largest device bytes and the largest pinned bytes over the
/// readers, each with the name of the reader that set it, `None` where no
/// reader declared any. The producer reads it from its [`Budget::demand`].
///
/// ```
/// use fb_core_gpu::budget::Demand;
///
/// let mut demand = Demand::default();
/// demand.fold("a", 10, 4);
/// demand.fold("b", 8, 6);
/// assert_eq!((demand.device, demand.device_by), (10, Some("a")));
/// assert_eq!((demand.pinned, demand.pinned_by), (6, Some("b")));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    /// Device bytes, per GPU.
    pub device: usize,
    /// Page-locked host bytes, per GPU.
    pub pinned: usize,
    /// The reader whose device bytes are the largest.
    pub device_by: Option<&'static str>,
    /// The reader whose pinned bytes are the largest.
    pub pinned_by: Option<&'static str>,
}

impl Demand {
    /// Fold `reader`'s `device` and `pinned` bytes in: each kept where it
    /// is larger than the fold's, with `reader`'s name; the first reader
    /// keeps a tie.
    pub fn fold(&mut self, reader: &'static str, device: usize, pinned: usize) {
        if device > self.device || self.device_by.is_none() {
            (self.device, self.device_by) = (device, Some(reader));
        }
        if pinned > self.pinned || self.pinned_by.is_none() {
            (self.pinned, self.pinned_by) = (pinned, Some(reader));
        }
    }
}

/// A manager: a shared product with mutable state of its own, reached by
/// its readers under its lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ManagerId {
    /// The `EriManager`.
    Eri,
}

/// A lock, in the one global rank: every manager first, by its id, then
/// the GPUs by index.
///
/// `Ord` is derived in that order, and the wrapper takes
/// a step's declared set ascending, so no step holds a higher lock while it
/// waits for a lower one.
///
/// ```
/// use fb_core_gpu::budget::{LockId, ManagerId};
///
/// assert!(LockId::Manager(ManagerId::Eri) < LockId::Gpu(0));
/// assert!(LockId::Gpu(0) < LockId::Gpu(1));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LockId {
    /// A manager's lock.
    Manager(ManagerId),
    /// A GPU's `GpuResources`.
    Gpu(usize),
}

/// `n` bytes in the largest binary unit that keeps three digits; `u64::MAX`,
/// no cap, is `none`.
///
/// ```
/// assert_eq!(fb_core_gpu::budget::bytes(1536), "1.50 KiB");
/// ```
#[must_use]
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if n == u64::MAX {
        return "none".to_owned();
    }
    if n < 1024 {
        return format!("{n} B");
    }
    let mut value = n as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.2} {}", UNITS[unit])
}
