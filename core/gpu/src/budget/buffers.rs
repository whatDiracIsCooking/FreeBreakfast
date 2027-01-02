//! What a [`Budget`](crate::budget::Budget) hands back for memory an `Output`
//! owns: a device buffer, a pinned buffer, a heap buffer, and the handles
//! the ledger's finish fills: a gpu's [`Claim`] on its remainder and a
//! [`HeapResident`] buffer. Fixed size, freed with the `Output`; only a
//! `Budget` makes one.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Range};
use std::sync::{Arc, OnceLock, Weak};

use contracts::{contract_trait, requires};
use fb_core::{eq, le};

use crate::budget::lease::Span;
use crate::budget::raw::RawBuf;
use crate::budget::tenant::{DeviceTenant, PinnedTenant, Tenancy, carve};
use crate::device::{DevicePtr, DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut};

mod sealed {
    pub trait Sealed {}
}

/// The element types host-visible budget memory is read as: plain data,
/// every bit pattern a value.
///
/// A NaN-filled or reused region is therefore still valid to hold. Sealed:
/// a type with an invalid bit pattern cannot join.
pub trait Plain: sealed::Sealed + Copy + Send + Sync + 'static {}

macro_rules! plain {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Plain for $t {}
    )*};
}
plain!(f64, f32, wwr_sys::wwr_half, i64, u64, i32, u32, u8);

/// `raw`'s first `len` elements, the length a buffer reports: none when
/// nothing was allocated, so an empty buffer's slice promises nothing.
fn allocated(raw: Option<&Arc<Tenancy>>, len: usize) -> usize {
    raw.map_or(0, |_| len)
}

/// Device memory a step's `Output` owns. Empty, of length 0, under a dry
/// or refused budget.
///
/// Its bytes can be carved into typed tenants ([`DeviceBuf::tenant`]),
/// several live at once, while the whole is not reached.
pub struct DeviceBuf<T> {
    pub(crate) raw: Option<Arc<Tenancy>>,
    pub(crate) len: usize,
    /// Where its bytes start in the allocation: 0, but for the second part
    /// of a split ([`DeviceBuf::split_at`]).
    pub(crate) offset: usize,
    pub(crate) of: PhantomData<T>,
}

impl<T> DeviceBuf<T> {
    /// Its bytes in the allocation, for a reach of the whole.
    fn bytes(&self) -> (usize, usize) {
        (self.offset, self.offset + self.len * size_of::<T>())
    }
}

impl<T: Plain> DeviceBuf<T> {
    /// `raw`'s first `len` elements, or an empty buffer.
    pub(crate) fn new(raw: Option<RawBuf>, len: usize) -> Self {
        Self {
            raw: raw.map(Tenancy::new),
            len,
            offset: 0,
            of: PhantomData,
        }
    }

    /// The bytes as host memory, under [`Backing::Host`](crate::budget::Backing)
    /// only: how the device-free tests read and write a "device" buffer on
    /// no gpu.
    ///
    /// # Panics
    /// If a tenant of the buffer is live.
    #[track_caller]
    pub fn host(&mut self) -> Option<&mut [T]> {
        let t = self.raw.as_ref().filter(|t| t.raw.is_host())?;
        let ptr = t.base(self.bytes(), "device buffer");
        // SAFETY: `len` elements of zeroed host memory, a valid `T` at any
        // bit pattern (`Plain`), no tenant carved from them (`whole`), and
        // `&mut self` is the one user.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr.cast(), self.len) })
    }

    /// The tenant `span` of the buffer's bytes, typed `U`: carved from a
    /// [`Layout`](crate::budget::Layout) over them, as a lease's scratch is, and
    /// handed back by dropping it. Several are live at once, and the same
    /// span may be carved again once its tenant is dropped.
    ///
    /// # Panics
    /// If the span meets a live tenant of the buffer, or the buffer holds
    /// nothing (a dry or refused budget's).
    #[requires(
        le!(span.end(), self.len() * size_of::<T>()),
        "the span is inside the buffer's bytes"
    )]
    #[requires(
        eq!((self.offset + span.offset) % align_of::<U>(), 0),
        "the tenant starts aligned to its element type"
    )]
    #[track_caller]
    pub fn tenant<U: Plain>(&mut self, span: &Span<U>) -> DeviceTenant<U> {
        let t = self
            .raw
            .as_ref()
            .expect("a span inside the bytes means an allocation");
        DeviceTenant::new(carve(t, &span.shifted(self.offset), "device buffer"))
    }

    /// The buffer cut at byte `at` into two over its one allocation: its
    /// first `at` bytes as `A`, the rest as `B`, each as many whole
    /// elements as its bytes hold. Nothing is allocated, charged or
    /// copied; the allocation is freed with the last of the two and their
    /// tenants. Each part is reached whole, and carved, apart from the
    /// other. An empty buffer (a dry or refused budget's) splits into two
    /// empty ones of those lengths.
    ///
    /// What it is for: one charge holding two element types, such as a
    /// claim's buffer ([`Claim`]) of
    /// rows of B in both precisions, with no padding between them, where
    /// a [`Layout`](crate::budget::Layout)'s spans start on 64 bytes.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Caps, Ledger};
    /// use fb_core_gpu::device::DeviceSlice;
    ///
    /// let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    /// let rows = ledger.budget("eri").device::<u8>(0, 12 * 5);
    /// let (wide, narrow) = rows.split_at::<f64, f32>(8 * 5);
    /// assert_eq!((wide.len(), narrow.len()), (0, 0)); // dry: nothing allocated
    /// ```
    #[requires(le!(at, self.len * size_of::<T>()), "the cut is inside the buffer's bytes")]
    #[requires(
        eq!(self.offset % align_of::<A>(), 0) && eq!((self.offset + at) % align_of::<B>(), 0),
        "each part starts aligned to its element type"
    )]
    #[must_use]
    pub fn split_at<A: Plain, B: Plain>(self, at: usize) -> (DeviceBuf<A>, DeviceBuf<B>) {
        let rest = self.len * size_of::<T>() - at;
        let first = DeviceBuf {
            raw: self.raw.clone(),
            len: at / size_of::<A>(),
            offset: self.offset,
            of: PhantomData,
        };
        let second = DeviceBuf {
            raw: self.raw,
            len: rest / size_of::<B>(),
            offset: self.offset + at,
            of: PhantomData,
        };
        (first, second)
    }
}

// SAFETY: `len()` elements of device memory (0 when not allocated), live
// while `self` is; only `as_mut_ptr`, through `&mut self`, writes it, and
// neither hands out the address while a tenant is carved (`whole`), so no
// tenant writes it meanwhile.
unsafe impl<T> DeviceSlice<T> for DeviceBuf<T> {
    #[track_caller]
    fn as_ptr(&self) -> DevicePtr<T> {
        // A `match`, not `map_or`: a closure is not `#[track_caller]`, and
        // the refusal would be located here.
        let raw = match &self.raw {
            Some(t) => t.base(self.bytes(), "device buffer").cast_const().cast(),
            None => std::ptr::null(),
        };
        DevicePtr::new(raw, self)
    }
    fn len(&self) -> usize {
        allocated(self.raw.as_ref(), self.len)
    }
    fn physical(&self) -> Option<i32> {
        self.raw.as_ref().and_then(|t| t.raw.physical())
    }
}

// SAFETY: as above, and `&mut self` is the one user. Its refusal is
// located at the trait's wrapper; `write_address` meets the same refusal
// in `as_ptr` first, at its caller's line.
#[contract_trait]
unsafe impl<T> DeviceSliceMut<T> for DeviceBuf<T> {
    fn as_mut_ptr(&mut self) -> DevicePtr<T> {
        let raw = self.raw.as_ref().map_or(std::ptr::null_mut(), |t| {
            t.base(self.bytes(), "device buffer").cast()
        });
        DevicePtr::new(raw, self)
    }
}

/// Page-locked host memory a step's `Output` owns, staged for one gpu,
/// filled with `0xFF` when made. Read and written as a slice, and the host
/// end of a copy ([`HostSlice`]). Empty under a dry or refused budget.
///
/// A copy takes it by value and its [`Pending`](crate::device::Pending)
/// holds it until its wait, so the host cannot touch the bytes while the
/// copy may still run:
///
/// ```compile_fail,E0382
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::Stream;
///
/// fn rewrite(stream: &Stream, dst: &mut DeviceBuf<f64>, mut staged: PinnedBuf<f64>) {
///     let upload = stream.upload(dst, staged).unwrap();
///     staged[0] = 1.0; // the upload's `Pending` holds it
///     let _ = upload.sync();
/// }
/// ```
///
/// The `Pending`'s sync hands it back:
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::Stream;
/// use fb_core::error_handling::Result;
///
/// fn rewrite(
///     stream: &Stream,
///     dst: &mut DeviceBuf<f64>,
///     staged: PinnedBuf<f64>,
/// ) -> Result<PinnedBuf<f64>> {
///     let mut staged = stream.upload(dst, staged)?.sync()?;
///     staged[0] = 1.0;
///     Ok(staged)
/// }
/// ```
///
/// Its bytes can also be carved into typed tenants ([`PinnedBuf::tenant`]),
/// each the host end of a copy of its own, several in flight at once,
/// while the whole is not reached.
pub struct PinnedBuf<T> {
    pub(crate) raw: Option<Arc<Tenancy>>,
    pub(crate) len: usize,
    pub(crate) of: PhantomData<T>,
}

impl<T: Plain> PinnedBuf<T> {
    /// `raw`'s first `len` elements, or an empty buffer.
    pub(crate) fn new(raw: Option<RawBuf>, len: usize) -> Self {
        Self {
            raw: raw.map(Tenancy::new),
            len,
            of: PhantomData,
        }
    }

    /// The tenant `span` of the buffer's bytes, typed `U`: carved from a
    /// [`Layout`](crate::budget::Layout) over them, as a lease's scratch is, and
    /// handed back by dropping it, or by the sync of the copy it moved
    /// into. Several are live at once, and the same span may be carved
    /// again once its tenant is dropped; a copy's `Pending` dropped
    /// unsynced leaks the tenant, and its bytes stay carved.
    ///
    /// The carve takes the buffer by `&mut`, so no slice of the whole is
    /// alive beside a tenant:
    ///
    /// ```compile_fail,E0502
    /// use fb_core_gpu::budget::{Layout, PinnedBuf};
    ///
    /// fn alias(staging: &mut PinnedBuf<u8>) {
    ///     let whole: &[u8] = staging;
    ///     let mut tenant = staging.tenant(&Layout::new().span::<u8>(8));
    ///     tenant[0] = whole[0];
    /// }
    /// ```
    ///
    /// # Panics
    /// If the span meets a live tenant of the buffer, or the buffer holds
    /// nothing (a dry or refused budget's).
    #[requires(
        le!(span.end(), self.len() * size_of::<T>()),
        "the span is inside the buffer's bytes"
    )]
    #[track_caller]
    pub fn tenant<U: Plain>(&mut self, span: &Span<U>) -> PinnedTenant<U> {
        let t = self
            .raw
            .as_ref()
            .expect("a span inside the bytes means an allocation");
        PinnedTenant::new(carve(t, span, "pinned buffer"))
    }

    /// The whole buffer's first element.
    ///
    /// # Panics
    /// If a tenant of the buffer is live or leaked.
    #[track_caller]
    fn base(&self) -> *mut T {
        // A `match`, as `DeviceBuf::as_ptr`'s, so the refusal is located
        // at the caller.
        match &self.raw {
            Some(t) => t
                .base((0, self.len * size_of::<T>()), "pinned buffer")
                .cast(),
            None => std::ptr::NonNull::dangling().as_ptr(),
        }
    }
}

/// Reached whole, with no tenant carved.
///
/// # Panics
/// If a tenant of the buffer is live or leaked.
impl<T: Plain> Deref for PinnedBuf<T> {
    type Target = [T];
    #[track_caller]
    fn deref(&self) -> &[T] {
        let len = allocated(self.raw.as_ref(), self.len);
        // SAFETY: `len` elements of host memory filled when made (none,
        // from a dangling pointer, when not allocated), a valid `T` at any
        // bit pattern (`Plain`), borrowed with `self`, and no tenant carved
        // from them (`whole`): the carve takes `&mut self`, so none starts
        // while this borrow lives.
        unsafe { std::slice::from_raw_parts(self.base(), len) }
    }
}

impl<T: Plain> DerefMut for PinnedBuf<T> {
    #[track_caller]
    fn deref_mut(&mut self) -> &mut [T] {
        let len = allocated(self.raw.as_ref(), self.len);
        // SAFETY: as `deref`, and `&mut self` is the one user.
        unsafe { std::slice::from_raw_parts_mut(self.base(), len) }
    }
}

// SAFETY: `len()` elements of host memory, live while `self` is and
// reached only through it (`Deref` borrows it); one never dropped is never
// freed.
unsafe impl<T: Plain> HostSlice<T> for PinnedBuf<T> {
    fn as_ptr(&self) -> *const T {
        self.deref().as_ptr()
    }
    fn len(&self) -> usize {
        allocated(self.raw.as_ref(), self.len)
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl<T: Plain> HostSliceMut<T> for PinnedBuf<T> {
    fn as_mut_ptr(&mut self) -> *mut T {
        self.deref_mut().as_mut_ptr()
    }
}

/// Budgeted host heap: a boxed slice, so it has no `push`, `reserve` or
/// `extend`, and every page was touched when it was made.
///
/// Only a [`Budget`](crate::budget::Budget) makes one. It is the host end
/// of a copy too, taken by value as a [`PinnedBuf`] is.
pub struct HeapBuf<T>(pub(crate) Box<[T]>);

/// It is uncounted from the live bytes when it goes, in a test build
/// alone ([`live_bytes`](crate::budget::live_bytes)).
#[cfg(any(test, feature = "test-support"))]
impl<T> Drop for HeapBuf<T> {
    fn drop(&mut self) {
        crate::budget::raw::live::freed(crate::budget::raw::Mem::Heap, size_of_val::<[T]>(&self.0));
    }
}

impl<T> Deref for HeapBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> DerefMut for HeapBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T: Plain> HeapBuf<T> {
    /// Give the pages of the buffer's elements `range` back to the system
    /// and keep the buffer: its length and addresses hold, every element in
    /// a page given back reads zero, and a page is the host's again at its
    /// next write. What a step's body calls on a [`Resident::ViaHost`]
    /// buffer's resident ranges ([`HeapResident::release_resident`])
    /// once nothing on the host reads them, so a replay that writes them again
    /// allocates nothing. The bytes given back: the whole pages inside the
    /// range, so up to a page less at each end, and none where the system
    /// has no such call.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = Cap { written: Some(1 << 30), used: 1 << 30, reading: None };
    /// let caps = Caps { device: vec![cap], host: cap };
    /// let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
    /// let mut buf = ledger.budget("a").heap::<f64>(1 << 20);
    /// buf.fill(1.0);
    /// // The second half's pages; the first half is untouched.
    /// let given = buf.release_pages(1 << 19..1 << 20);
    /// assert!(given <= 4 << 20);
    /// assert_eq!(buf[(1 << 19) - 1], 1.0);
    /// // On Linux all but the ends' pages went (a page is at most 64 KiB,
    /// // aarch64's), and read zero; the buffer is written again where it was.
    /// if cfg!(target_os = "linux") {
    ///     assert!(given >= (4 << 20) - 2 * 65536);
    ///     assert_eq!(buf[3 << 18], 0.0);
    /// }
    /// let all = buf.len();
    /// buf.release_pages(0..all);
    /// buf.fill(2.0);
    /// assert_eq!(buf.len(), 1 << 20);
    /// ```
    #[requires(
        le!(range.start, range.end) && le!(range.end, self.len()),
        "the range is inside the buffer"
    )]
    pub fn release_pages(&mut self, range: Range<usize>) -> usize {
        let part = &mut self.0[range];
        let bytes = size_of_val::<[T]>(part);
        // SAFETY: the buffer's own bytes, live, anonymous heap memory
        // reached through `&mut self` alone, and `T: Plain` holds zeros.
        unsafe { crate::budget::raw::release_pages(part.as_mut_ptr().cast(), bytes) }
    }
}

// SAFETY: the slice's elements, pageable memory, live while `self` is and
// reached only through it; one never dropped is never freed.
unsafe impl<T> HostSlice<T> for HeapBuf<T> {
    fn as_ptr(&self) -> *const T {
        self.0.as_ptr()
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl<T> HostSliceMut<T> for HeapBuf<T> {
    fn as_mut_ptr(&mut self) -> *mut T {
        self.0.as_mut_ptr()
    }
}

/// How a build gets a heap buffer's resident rows onto the device
/// ([`Budget::heap_resident`](crate::budget::Budget::heap_resident)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resident {
    /// Written straight to the device: the rows' host ranges are never
    /// written, touched or charged, and the buffer keeps its full length
    /// and offsets.
    Direct,
    /// Written to the host, then uploaded: charged in full, the rows'
    /// pages released once the upload is done
    /// ([`HeapResident::release_resident`]).
    ViaHost,
}

/// What finish granted a [`Claim`]: its units, and their memory on an
/// accepted plan that allocates.
pub(crate) struct Grant {
    pub(crate) units: usize,
    pub(crate) buf: Option<DeviceBuf<u8>>,
}

/// A gpu's claim on its remainder
/// ([`Budget::claim`](crate::budget::Budget::claim)), filled by the
/// ledger's finish: the units granted and their device memory, which the
/// `Output` holding it owns.
pub struct Claim {
    pub(crate) grant: Arc<OnceLock<Grant>>,
}

impl Claim {
    /// An unfilled claim, and the ledger's reference to fill it by.
    pub(crate) fn new() -> (Self, Weak<OnceLock<Grant>>) {
        let grant = Arc::new(OnceLock::new());
        let weak = Arc::downgrade(&grant);
        (Self { grant }, weak)
    }

    /// The leading units finish granted: none before it.
    #[must_use]
    pub fn units(&self) -> usize {
        self.grant.get().map_or(0, |g| g.units)
    }

    /// The granted units' device memory, their bytes in order, moved out
    /// once: `None` before finish, on a dry or refused plan, with no unit
    /// granted, and after the first take.
    pub fn take(&mut self) -> Option<DeviceBuf<u8>> {
        Arc::get_mut(&mut self.grant)?.get_mut()?.buf.take()
    }
}

/// What finish made of a [`HeapResident`] declaration.
pub(crate) struct Filled<T> {
    pub(crate) buf: HeapBuf<T>,
    pub(crate) ranges: Vec<Range<usize>>,
    pub(crate) resident: Resident,
}

/// A heap buffer whose resident rows a device holds
/// ([`Budget::heap_resident`](crate::budget::Budget::heap_resident)),
/// filled by the ledger's finish: reached as its [`HeapBuf`], which is
/// empty before finish and on a dry or refused plan.
pub struct HeapResident<T> {
    pub(crate) made: Arc<OnceLock<Filled<T>>>,
    /// What it reaches while nothing is made.
    empty: HeapBuf<T>,
}

impl<T> HeapResident<T> {
    /// An unfilled buffer, and the ledger's reference to fill it by.
    pub(crate) fn new() -> (Self, Weak<OnceLock<Filled<T>>>) {
        let made = Arc::new(OnceLock::new());
        let weak = Arc::downgrade(&made);
        let empty = HeapBuf(Box::default());
        (Self { made, empty }, weak)
    }

    /// The resident rows' element ranges, sorted and apart, the first of
    /// each claiming gpu's run: the same on a dry budget, none before
    /// finish.
    #[must_use]
    pub fn ranges(&self) -> &[Range<usize>] {
        self.made.get().map_or(&[], |f| &f.ranges)
    }
}

impl<T: Plain> HeapResident<T> {
    /// Release the resident ranges' pages ([`HeapBuf::release_pages`])
    /// once nothing on the host reads them: under [`Resident::ViaHost`],
    /// after their upload. The bytes released; none under
    /// [`Resident::Direct`], whose pages the buffer never held, and none
    /// while nothing is made.
    pub fn release_resident(&mut self) -> usize {
        let Some(filled) = Arc::get_mut(&mut self.made).and_then(OnceLock::get_mut) else {
            return 0;
        };
        if filled.resident == Resident::Direct || filled.buf.is_empty() {
            return 0;
        }
        (filled.ranges.iter())
            .map(|r| filled.buf.release_pages(r.clone()))
            .sum()
    }
}

impl<T> Deref for HeapResident<T> {
    type Target = HeapBuf<T>;
    fn deref(&self) -> &HeapBuf<T> {
        self.made.get().map_or(&self.empty, |f| &f.buf)
    }
}

impl<T> DerefMut for HeapResident<T> {
    fn deref_mut(&mut self) -> &mut HeapBuf<T> {
        match Arc::get_mut(&mut self.made).and_then(OnceLock::get_mut) {
            Some(filled) => &mut filled.buf,
            None => &mut self.empty,
        }
    }
}
