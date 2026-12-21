//! A step's scratch for one body: the [`Layout`] `mem_budget` and the
//! body share, the [`Lease`] the wrapper lends, and the scratch carved from it.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

use contracts::{contract_trait, requires};
use fb_core::error_handling::Status;
use fb_core::{eq, le, lt};

use crate::budget::Kind;
use crate::budget::buffers::{DeviceBuf, HeapSlab, Plain};
use crate::budget::carve_set::CarveSet;
use crate::budget::ledger::{Ledger, locked};
use crate::device::{DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Stream};

/// A slice's place in a layout: `len` elements of `T` at a byte offset of
/// the bytes the layout lays out, a step's region or an `Output`'s buffer.
/// Made by a [`Layout`]; taken by a lease's carve of scratch
/// ([`Lease::device`], [`Lease::pinned`]) and borrowed by a buffer's carve
/// of a tenant ([`DeviceBuf::tenant`](crate::budget::DeviceBuf::tenant),
/// [`PinnedBuf::tenant`](crate::budget::PinnedBuf::tenant)). Neither `Copy`
/// nor `Clone`, so a lease carves it once.
#[derive(Debug)]
pub struct Span<T> {
    pub(crate) offset: usize,
    pub(crate) len: usize,
    of: PhantomData<T>,
}

impl<T> Span<T> {
    /// The elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no element.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The byte past the slice's last: no overflow, since its layout
    /// checked it.
    pub(crate) fn end(&self) -> usize {
        self.offset + self.len * size_of::<T>()
    }

    /// The same slice `by` bytes further on: its place in an allocation
    /// whose buffer starts there.
    pub(crate) fn shifted(&self, by: usize) -> Span<T> {
        Span {
            offset: self.offset + by,
            len: self.len,
            of: PhantomData,
        }
    }
}

/// A step's region of one slab, laid out: the one function `mem_budget`
/// and the body share. `mem_budget` declares [`Layout::bytes`]; the body
/// carves the spans.
#[derive(Debug, Default)]
pub struct Layout {
    bytes: usize,
}

impl Layout {
    /// An empty layout.
    #[must_use]
    pub fn new() -> Layout {
        Layout::default()
    }

    /// The next slice: `len` elements of `T`, at the next 64-byte boundary.
    ///
    /// # Panics
    /// If the layout's end passes `isize::MAX` bytes.
    pub fn span<T>(&mut self, len: usize) -> Span<T> {
        let offset = self.bytes.next_multiple_of(64);
        let end = len
            .checked_mul(size_of::<T>())
            .and_then(|bytes| bytes.checked_add(offset))
            .filter(|&end| isize::try_from(end).is_ok());
        let Some(end) = end else {
            panic!("a layout of {len} elements past {offset} bytes passes isize::MAX");
        };
        self.bytes = end;
        Span {
            offset,
            len,
            of: PhantomData,
        }
    }

    /// The region's bytes: what `mem_budget` declares.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// A host step's staging, one layout for `mem_budget`'s declaration and
/// the body's carving: `len` doubles, the host end of its upload
/// ([`flow::upload`](crate::flow::upload)), or a packed triangle's device
/// end ([`flow::upload_triangle`](crate::flow::upload_triangle)).
#[must_use]
pub fn staging(len: usize) -> (Layout, Span<f64>) {
    let mut l = Layout::new();
    let span = l.span(len);
    (l, span)
}

/// The length of the packed lower triangle of order `n`, `n (n + 1) / 2`.
#[must_use]
pub fn triangle_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// One region of a lease: a step's bytes of one slab.
pub(crate) struct LeaseRegion {
    pub(crate) gpu: usize,
    pub(crate) kind: Kind,
    pub(crate) ptr: *mut u8,
    pub(crate) bytes: usize,
    /// Whether the bytes are host memory: pinned, or a host-backed plan's.
    pub(crate) host: bool,
}

/// A step's scratch for the length of one body, `compute` or `load`, or
/// of its `write`: its region of each slab.
/// It borrows from the ledger, and what it carves borrows from it, so
/// nothing carved can be stored in an `Output`, which is `'static`:
///
/// ```compile_fail,E0521
/// use fb_core_gpu::budget::{PinnedScratch, Layout, Lease};
/// fn keep(lease: &Lease<'_>, output: &mut Vec<PinnedScratch<'static, f64>>) {
///     let mut layout = Layout::new();
///     output.push(lease.pinned(0, layout.span::<f64>(4)));
/// }
/// ```
///
/// The same with the borrow's own lifetime is a program:
///
/// ```no_run
/// use fb_core_gpu::budget::{PinnedScratch, Layout, Lease};
/// fn carve<'a>(lease: &'a Lease<'_>, local: &mut Vec<PinnedScratch<'a, f64>>) {
///     let mut layout = Layout::new();
///     local.push(lease.pinned(0, layout.span::<f64>(4)));
/// }
/// ```
///
/// A step holds one lease at a time ([`Ledger::lease`]), and two scratch
/// slices carved from it never meet: each carve is recorded, always on, so two
/// layouts over one region cannot hand out the same bytes twice.
pub struct Lease<'r> {
    pub(crate) ledger: &'r Ledger,
    pub(crate) step: String,
    pub(crate) regions: Vec<LeaseRegion>,
    /// The byte ranges carved so far, a record by gpu and kind.
    pub(crate) carved: Mutex<Vec<(usize, Kind, CarveSet)>>,
}

// SAFETY: a lease is addresses and a record behind a `Mutex`; a step's
// inner tasks carve disjoint scratch from it from several threads, and the
// record keeps them disjoint.
unsafe impl Send for Lease<'_> {}
// SAFETY: as above.
unsafe impl Sync for Lease<'_> {}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        locked(&self.ledger.leased).retain(|s| *s != self.step);
    }
}

impl Lease<'_> {
    fn region(&self, gpu: usize, kind: Kind) -> Option<&LeaseRegion> {
        self.regions.iter().find(|r| r.gpu == gpu && r.kind == kind)
    }

    /// The bytes the step declared on `gpu` for `kind`.
    #[must_use]
    pub fn bytes(&self, gpu: usize, kind: Kind) -> usize {
        self.region(gpu, kind).map_or(0, |r| r.bytes)
    }

    /// The step's remainder on `gpu`, as elements of `T`: the memory the
    /// final node granted its claim
    /// ([`Budget::remainder`](crate::budget::Budget::remainder)), moved
    /// out for the step's `Output` to own from its first body, as a GPU's
    /// handles take their workspace. `None` on every later call, with no
    /// claim, or when the cap left no unit; a body allocates nothing by
    /// it, the final node did.
    ///
    /// # Panics
    /// If the claim's unit is not a whole number of `T`.
    #[must_use]
    pub fn remainder<T: Plain>(&self, gpu: usize) -> Option<DeviceBuf<T>> {
        self.ledger.take_remainder(&self.step, gpu)
    }

    /// The step's next heap slab of `T` the final node made, in the order
    /// it declared them ([`Budget::heap_past`](crate::budget::Budget::heap_past)),
    /// moved out for its `Output` to own from its first body, as
    /// [`Lease::remainder`] is. `None` on every later call, with none
    /// declared, or on a plan that allocates nothing; a body allocates
    /// nothing by it, the final node did.
    #[must_use]
    pub fn heap<T: Plain>(&self) -> Option<HeapSlab<T>> {
        self.ledger.take_heap(&self.step)
    }

    /// The heap bytes the final node found the step's body gives back
    /// ([`Budget::give_back`](crate::budget::Budget::give_back)): what the
    /// step declared, or the part of it the plan's remainders hold. The body acts
    /// on this and decides nothing itself, so it does what the budget
    /// table printed.
    #[must_use]
    pub fn given_back(&self) -> u64 {
        self.ledger.given_back(&self.step)
    }

    /// Set every byte of every host-addressable region to `0xFF`: NaN as an
    /// `f64`, -1 as an `i32`. The wrapper's test-mode fill, before any
    /// scratch is carved; the device regions of a real plan are filled on
    /// the step's stream.
    pub(crate) fn fill_host(&mut self) {
        for r in self.regions.iter().filter(|r| r.host) {
            // SAFETY: the region is `bytes` of host memory, this step's for
            // a run that has not started, and `&mut self` means no scratch
            // carved from it is alive.
            unsafe { std::ptr::write_bytes(r.ptr, 0xFF, r.bytes) };
        }
    }

    /// Enqueue the test-mode fill of the step's device region on `gpu` on
    /// `stream`, every byte `0xFF`, before any scratch is carved: the device
    /// half of [`Lease::fill_host`], which fills a host-backed plan's
    /// device regions itself, so nothing is enqueued for one. The wrapper
    /// forks the step's other streams from `stream`, and joins it into the
    /// GPU's, before they may find the region.
    ///
    /// # Errors
    /// The enqueue's failure.
    #[requires(
        lt!(gpu, self.ledger.physical.len()),
        "gpu is a gpu of the run"
    )]
    #[requires(
        eq!(stream.physical(), self.ledger.physical[gpu]),
        "the stream is on the region's device"
    )]
    #[track_caller]
    pub(crate) fn fill_device(&mut self, gpu: usize, stream: &Stream) -> Status {
        let Some(r) = self.region(gpu, Kind::Device).filter(|r| !r.host) else {
            return Ok(());
        };
        // The step's whole region, carved by no one: `&mut self` means
        // nothing has been carved from it for this run.
        let mut whole = DeviceScratch::<u8> {
            ptr: r.ptr,
            len: r.bytes,
            host: false,
            life: PhantomData,
        };
        stream.fill(&mut whole, 0xFF)
    }

    /// Where scratch `span` of `gpu`'s `kind` starts, its bytes recorded as
    /// carved.
    ///
    /// # Panics
    /// If the span meets scratch already carved from the lease.
    fn carve<T>(&self, gpu: usize, kind: Kind, span: &Span<T>) -> *mut T {
        if span.len == 0 {
            return std::ptr::NonNull::dangling().as_ptr();
        }
        let (begin, end) = (span.offset, span.end());
        let mut carved = locked(&self.carved);
        let i = match carved.iter().position(|&(g, k, _)| g == gpu && k == kind) {
            Some(i) => i,
            None => {
                carved.push((gpu, kind, CarveSet::default()));
                carved.len() - 1
            }
        };
        if let Err((b, e)) = carved[i].2.insert((begin, end)) {
            panic!(
                "step '{}' carves bytes {begin}..{end} of its {kind:?} scratch on gpu {gpu}, \
                 which meet the tenant already carved at {b}..{e}",
                self.step
            );
        }
        let region = self.region(gpu, kind).expect("the span is within a region");
        // In range: the contract keeps the span inside the region.
        region.ptr.wrapping_add(begin).cast()
    }

    /// The scratch `span` of the step's device region on `gpu`.
    ///
    /// # Panics
    /// If the span meets scratch already carved from this lease.
    #[requires(
        le!(span.end(), self.bytes(gpu, Kind::Device)),
        "a run carves what its mem_budget declared: the two come from one layout"
    )]
    #[track_caller]
    pub fn device<T: Plain>(&self, gpu: usize, span: Span<T>) -> DeviceScratch<'_, T> {
        let host = self.region(gpu, Kind::Device).is_some_and(|r| r.host);
        // The closure invariant: this region overlaps another step's only
        // if the DAG orders the two steps or both hold one manager's lock
        // (`fb_core::pack::pack`), and a finished node is finished device
        // work, its locks released only after the wrapper's step-end sync,
        // so while this lease lives no other step touches these bytes.
        // Within the step, `carve` keeps its scratch apart.
        DeviceScratch {
            ptr: self.carve(gpu, Kind::Device, &span),
            len: span.len,
            host,
            life: PhantomData,
        }
    }

    /// The scratch `span` of the step's pinned region on `gpu`: a slice
    /// for the host, and the host end of a copy. Its contents on entry are
    /// undefined, and plain data.
    ///
    /// # Panics
    /// If the span meets scratch already carved from this lease.
    #[requires(
        le!(span.end(), self.bytes(gpu, Kind::Pinned)),
        "a run carves what its mem_budget declared: the two come from one layout"
    )]
    #[track_caller]
    pub fn pinned<T: Plain>(&self, gpu: usize, span: Span<T>) -> PinnedScratch<'_, T> {
        PinnedScratch {
            ptr: self.carve(gpu, Kind::Pinned, &span),
            len: span.len,
            life: PhantomData,
        }
    }
}

/// Scratch of a step's device region, held until the body ends.
pub struct DeviceScratch<'a, T> {
    ptr: *mut T,
    len: usize,
    host: bool,
    life: PhantomData<&'a mut [T]>,
}

// SAFETY: device memory is not tied to a host thread, and the scratch is
// this one's alone.
unsafe impl<T: Send> Send for DeviceScratch<'_, T> {}

impl<T: Plain> DeviceScratch<'_, T> {
    /// The bytes as host memory, under [`Backing::Host`](crate::budget::Backing)
    /// only.
    pub fn host(&mut self) -> Option<&mut [T]> {
        // SAFETY: host memory of a host-backed plan, `len` plain elements
        // (filled when made or by a run before), the scratch this one's
        // alone, and `&mut self` its one user.
        self.host
            .then(|| unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
    }
}

// SAFETY: `len` elements of the step's region, live while the lease is,
// apart from all other scratch (`Lease::carve`) and the region of every
// step that may run at once with this one (the closure and the locks).
unsafe impl<T> DeviceSlice<T> for DeviceScratch<'_, T> {
    fn as_ptr(&self) -> *const T {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl<T> DeviceSliceMut<T> for DeviceScratch<'_, T> {
    fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

/// Scratch of a step's pinned region, held until the body ends: a
/// host slice, and the host end of a copy, taken by value as a
/// [`PinnedBuf`](crate::budget::PinnedBuf) is. A copy's `Pending` dropped
/// unsynced leaks it at no cost: its bytes stay carved, so no scratch meets them,
/// until the lease drops after the step-end sync.
pub struct PinnedScratch<'a, T> {
    ptr: *mut T,
    len: usize,
    life: PhantomData<&'a mut [T]>,
}

// SAFETY: as `&mut [T]` moves when `T: Send`: the scratch is this one's.
unsafe impl<T: Send> Send for PinnedScratch<'_, T> {}
// SAFETY: as `&mut [T]` is shared when `T: Sync`.
unsafe impl<T: Sync> Sync for PinnedScratch<'_, T> {}

impl<T: Plain> Deref for PinnedScratch<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `len` plain elements of host memory, filled when made,
        // this scratch's alone while the lease lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Plain> DerefMut for PinnedScratch<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as `deref`, and `&mut self` is the one user.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

// SAFETY: `len` elements of host memory, live while the lease is and
// reached only through this scratch (`Lease::carve` hands its bytes out
// once). One never dropped leaves them carved, so reached by no one, until
// the lease drops, which the step wrapper does only after its step-end
// sync has finished the step's device work (`docs/memory.md`, "Step
// scratch").
unsafe impl<T: Plain> HostSlice<T> for PinnedScratch<'_, T> {
    fn as_ptr(&self) -> *const T {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl<T: Plain> HostSliceMut<T> for PinnedScratch<'_, T> {
    fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}
