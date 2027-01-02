//! Tenants of an `Output`'s own buffers: a typed piece of a
//! [`PinnedBuf`](crate::budget::PinnedBuf) or a [`DeviceBuf`](crate::budget::DeviceBuf),
//! carved by a [`Span`] of a [`Layout`](crate::budget::Layout) over the buffer's
//! bytes, as a lease's scratch is carved from a step's region, and handed
//! back by dropping it, where scratch is live until the body ends. A
//! manager's ring carves the same bytes again on every turn.
//!
//! **Each carve is recorded in the buffer, always on, and dropping the
//! tenant clears it.** A carve that meets a live one panics, so no two
//! tenants overlap. A pinned tenant is the host end of a copy
//! and moves into the copy's `Pending`; a `Pending` dropped unsynced leaks
//! it, so its record stays: those bytes are never carved again, and the
//! buffer is never reached whole again, while the copy may still run.
//!
//! **A tenant holds the allocation by an `Arc`.** It keeps the buffer's
//! allocation alive beside the buffer, so a leaked tenant leaks the
//! memory, never freeing bytes a copy may use, and a buffer dropped before
//! its tenants frees its memory with the last of them.
//!
//! **A buffer with a live tenant is not reached whole.** Carving takes the
//! buffer by `&mut`, so no borrow of the whole is alive at the carve, and
//! every later reach of the whole (its slice, its pointer as a copy's or a
//! kernel's operand) panics while a carve is recorded.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

use contracts::{contract_trait, debug_invariant};

use crate::budget::buffers::Plain;
use crate::budget::carve_set::CarveSet;
use crate::budget::lease::Span;
use crate::budget::ledger::locked;
use crate::budget::raw::RawBuf;
use crate::device::{DevicePtr, DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut};

/// One allocation of an `Output`'s buffer and the byte ranges carved from
/// it, held by an `Arc` in the buffer and in each of its tenants.
pub(crate) struct Tenancy {
    pub(crate) raw: RawBuf,
    carved: Mutex<CarveSet>,
}

#[debug_invariant(self.inside(), "every record is a run of the allocation's bytes")]
impl Tenancy {
    /// `raw`, nothing carved.
    pub(crate) fn new(raw: RawBuf) -> Arc<Self> {
        Arc::new(Self {
            raw,
            carved: Mutex::new(CarveSet::default()),
        })
    }

    /// The allocation's byte `begin`, for a reach of the whole of a buffer
    /// whose bytes are `begin..end` of it: all of it, or one part of a
    /// split ([`DeviceBuf::split_at`](crate::budget::DeviceBuf::split_at)).
    ///
    /// # Panics
    /// If a tenant, live or leaked, is carved from those bytes, naming
    /// `what`.
    #[track_caller]
    pub(crate) fn base(&self, (begin, end): (usize, usize), what: &str) -> *mut u8 {
        if let Some((b, e)) = locked(&self.carved).meets((begin, end)) {
            panic!("a {what} is reached whole while its bytes {b}..{e} are a tenant's");
        }
        // In range: a buffer's bytes are inside its allocation.
        self.raw.ptr.wrapping_add(begin)
    }

    /// Record `span`'s bytes as carved; where they start.
    ///
    /// # Panics
    /// If they meet a tenant already carved, naming `what`.
    #[track_caller]
    fn carve<U>(&self, span: &Span<U>, what: &str) -> (*mut U, (usize, usize)) {
        let (begin, end) = (span.offset, span.end());
        let mut carved = locked(&self.carved);
        if span.len > 0
            && let Err((b, e)) = carved.insert((begin, end))
        {
            panic!(
                "a tenant of a {what} carves bytes {begin}..{end}, which meet the tenant \
                 carved at {b}..{e}"
            );
        }
        // In range: the caller's contract keeps the span inside the bytes.
        (self.raw.ptr.wrapping_add(begin).cast(), (begin, end))
    }

    /// Clear the record of `range`.
    fn release(&self, range: (usize, usize)) {
        locked(&self.carved).remove(range);
    }
}

impl Tenancy {
    /// Whether every record is a non-empty run of the allocation's bytes:
    /// what `base` and `carve` offset its pointer by. Outside the
    /// invariant's `impl`, which would check it around itself.
    fn inside(&self) -> bool {
        locked(&self.carved).within(self.raw.bytes)
    }
}

/// A carve of `span` from `tenancy`: the pointer, the length and the `Arc`.
#[track_caller]
pub(crate) fn carve<U>(tenancy: &Arc<Tenancy>, span: &Span<U>, what: &str) -> Carve<U> {
    let (ptr, range) = tenancy.carve(span, what);
    Carve {
        ptr,
        len: span.len,
        range,
        tenancy: Arc::clone(tenancy),
    }
}

/// What both tenants hold: their elements and their `Arc` of the
/// allocation, the record cleared on drop.
pub(crate) struct Carve<U> {
    ptr: *mut U,
    len: usize,
    range: (usize, usize),
    tenancy: Arc<Tenancy>,
}

impl<U> Drop for Carve<U> {
    fn drop(&mut self) {
        if self.len > 0 {
            self.tenancy.release(self.range);
        }
    }
}

/// A tenant of a [`PinnedBuf`](crate::budget::PinnedBuf): a slice for the host,
/// and the host end of a copy, taken by value as the whole buffer is. Made
/// by [`PinnedBuf::tenant`](crate::budget::PinnedBuf::tenant).
///
/// A copy's [`Pending`](crate::device::Pending) dropped unsynced leaks it,
/// so its bytes stay carved and the allocation stays alive:
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, Layout, PinnedBuf};
/// use fb_core_gpu::device::Stream;
///
/// fn leak(stream: &Stream, dst: &mut DeviceBuf<f64>, staging: &mut PinnedBuf<u8>) {
///     let mut layout = Layout::new();
///     let span = layout.span::<f64>(4);
///     let tenant = staging.tenant(&span);
///     drop(stream.upload(dst, tenant).unwrap()); // unsynced: leaked
///     let _again = staging.tenant(&span); // panics: the bytes are still carved
/// }
/// ```
pub struct PinnedTenant<U>(Carve<U>);

/// A tenant of a [`DeviceBuf`](crate::budget::DeviceBuf): a typed run of its
/// device memory, apart from every other live tenant. Made by
/// [`DeviceBuf::tenant`](crate::budget::DeviceBuf::tenant).
pub struct DeviceTenant<U>(Carve<U>);

impl<U> PinnedTenant<U> {
    pub(crate) fn new(carve: Carve<U>) -> Self {
        Self(carve)
    }
}

impl<U> DeviceTenant<U> {
    pub(crate) fn new(carve: Carve<U>) -> Self {
        Self(carve)
    }
}

// SAFETY: as `&mut [U]` moves when `U: Send`: the tenant's bytes are its
// alone (the record), and the allocation is held by an `Arc` of
// `Send + Sync` parts.
unsafe impl<U: Send> Send for PinnedTenant<U> {}
// SAFETY: as `&mut [U]` is shared when `U: Sync`.
unsafe impl<U: Sync> Sync for PinnedTenant<U> {}
// SAFETY: device memory is not tied to a host thread, and the tenant is
// this one's alone.
unsafe impl<U: Send> Send for DeviceTenant<U> {}
// SAFETY: a `&DeviceTenant` hands out its address alone.
unsafe impl<U: Sync> Sync for DeviceTenant<U> {}

impl<U: Plain> Deref for PinnedTenant<U> {
    type Target = [U];
    fn deref(&self) -> &[U] {
        // SAFETY: `len` plain elements of the buffer's host memory, filled
        // when made, kept alive by the `Arc`, and this tenant's alone while
        // it lives (the record keeps tenants apart, and the whole buffer is
        // not reached while one is recorded).
        unsafe { std::slice::from_raw_parts(self.0.ptr, self.0.len) }
    }
}

impl<U: Plain> DerefMut for PinnedTenant<U> {
    fn deref_mut(&mut self) -> &mut [U] {
        // SAFETY: as `deref`, and `&mut self` is the one user.
        unsafe { std::slice::from_raw_parts_mut(self.0.ptr, self.0.len) }
    }
}

// SAFETY: `len` elements of host memory, reached only through this tenant
// (the record hands its bytes out once, and the whole buffer refuses to be
// reached while they are recorded). One never dropped keeps its record
// and its `Arc`, so the bytes stay valid and reached by no one for as long
// as the process lives.
unsafe impl<U: Plain> HostSlice<U> for PinnedTenant<U> {
    fn as_ptr(&self) -> *const U {
        self.0.ptr
    }
    fn len(&self) -> usize {
        self.0.len
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl<U: Plain> HostSliceMut<U> for PinnedTenant<U> {
    fn as_mut_ptr(&mut self) -> *mut U {
        self.0.ptr
    }
}

// SAFETY: `len` elements of the buffer's device memory, kept alive by the
// `Arc`, apart from every other live tenant (the record) and from the
// whole buffer, which refuses to be reached while a tenant is recorded;
// only `as_mut_ptr`, through `&mut self`, writes it.
unsafe impl<U> DeviceSlice<U> for DeviceTenant<U> {
    fn as_ptr(&self) -> DevicePtr<U> {
        DevicePtr::new(self.0.ptr, self)
    }
    fn len(&self) -> usize {
        self.0.len
    }
    fn physical(&self) -> Option<i32> {
        self.0.tenancy.raw.physical()
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl<U> DeviceSliceMut<U> for DeviceTenant<U> {
    fn as_mut_ptr(&mut self) -> DevicePtr<U> {
        DevicePtr::new(self.0.ptr, self)
    }
}
