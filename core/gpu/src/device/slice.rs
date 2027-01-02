//! Device memory with its length, runs cut from it, and the host end of a
//! copy.

use std::marker::PhantomData;

use contracts::{contract_trait, debug_ensures, requires};
use fb_core::{eq, le};

use crate::device::Stream;

/// A device slice's address and the device it is on: what
/// [`DeviceSlice::as_ptr`] and [`DeviceSliceMut::as_mut_ptr`] return.
///
/// It is no raw pointer, so a launch's `extern "C"` call does not take it:
///
/// ```compile_fail,E0308
/// use fb_core_gpu::device::DeviceSlice;
///
/// unsafe extern "C" fn launch(_x: *const f64) {}
///
/// fn wrapper(x: &impl DeviceSlice<f64>) {
///     // SAFETY: a doctest's; never run.
///     unsafe { launch(x.as_ptr()) }
/// }
/// ```
///
/// The raw pointer comes of [`DevicePtr::on`] the launch's stream, and a
/// write's of [`write_address`]:
///
/// ```
/// use fb_core_gpu::device::{DeviceSlice, Stream};
///
/// # unsafe extern "C" fn launch(_x: *const f64) {}
/// fn wrapper(stream: &Stream, x: &impl DeviceSlice<f64>) {
///     // SAFETY: a doctest's; never run.
///     unsafe { launch(x.as_ptr().on(stream)) }
/// }
/// ```
pub struct DevicePtr<T> {
    raw: *const T,
    empty: bool,
    physical: Option<i32>,
}

impl<T> Clone for DevicePtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DevicePtr<T> {}

impl<T> DevicePtr<T> {
    /// `raw`, the first element of `of`: what an implementor of
    /// [`DeviceSlice`] makes its address of.
    pub fn new(raw: *const T, of: &impl DeviceSlice<T>) -> Self {
        Self {
            raw,
            empty: of.is_empty(),
            physical: of.physical(),
        }
    }

    /// The raw pointer, for a call enqueued on `stream`. An empty slice's
    /// passes wherever it is, since no call reaches its memory.
    #[requires(
        eq!(self.found_on(stream.physical()), Some(stream.physical())),
        "the operand is on the stream's device"
    )]
    #[must_use]
    #[track_caller]
    pub fn on(self, stream: &Stream) -> *const T {
        self.raw
    }

    /// The device a call on device `on` finds it on, as [`device_of`].
    fn found_on(&self, on: i32) -> Option<i32> {
        if self.empty { Some(on) } else { self.physical }
    }

    /// The address alone, to compare two slices by or to align one: no
    /// pointer, so no call takes it.
    #[must_use]
    pub fn addr(self) -> usize {
        self.raw.addr()
    }
}

/// Device memory to read: `len()` elements of `T` from `as_ptr()`.
///
/// # Safety
/// An implementor promises that, for as long as `self` is borrowed and
/// until the device work enqueued during that borrow has finished:
///
/// - `as_ptr()` is valid device memory for `len()` elements of `T`, on
///   device `physical()`;
/// - nothing writes it, unless through the slice's own
///   [`DeviceSliceMut::as_mut_ptr`].
///
/// Every method returns the same value on every call.
///
/// A call reaches the memory through [`DevicePtr::on`] its stream, which
/// refuses a slice that is not empty and not on the stream's device.
pub unsafe trait DeviceSlice<T> {
    /// The first element, on the device: [`DevicePtr::new`] of it and
    /// `self`.
    fn as_ptr(&self) -> DevicePtr<T>;

    /// The length, in elements.
    fn len(&self) -> usize;

    /// The physical device the memory is on; `None` with no device memory,
    /// an unallocated buffer's or a host-backed plan's.
    fn physical(&self) -> Option<i32>;

    /// Whether it has no elements.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The device a call on device `on` finds `of` on: `on` for an empty
/// slice, whose memory no call reaches, else its own.
pub(crate) fn device_of<T>(of: &impl DeviceSlice<T>, on: i32) -> Option<i32> {
    if of.is_empty() {
        Some(on)
    } else {
        of.physical()
    }
}

/// Device memory to write: [`DeviceSlice`], and `as_mut_ptr()` the same
/// address to write through.
///
/// # Safety
/// [`DeviceSlice`]'s promise, and: for that same span nothing else reads or
/// writes the memory, so a call handed this slice is its only user.
///
/// A call bounds its writes by `len()`, which describes the memory at
/// `as_ptr()`, so the address it writes through must be that one. The
/// trait's contract holds each implementor to it, its `impl` written under
/// `#[contract_trait]` as the trait is, as [`HostSliceMut`]'s are. The
/// wrapper the attribute makes is not `#[track_caller]`, so a call takes
/// the address through [`write_address`], which keeps a refusal at its
/// caller's line.
#[contract_trait]
pub unsafe trait DeviceSliceMut<T>: DeviceSlice<T> {
    /// The first element, on the device, to write through.
    #[debug_ensures(ret.addr() == self.as_ptr().addr(), "the write address is the read address")]
    fn as_mut_ptr(&mut self) -> DevicePtr<T>;
}

/// `of`'s write address for a call enqueued on `stream`,
/// [`DeviceSliceMut::as_mut_ptr`]'s [`on`](DevicePtr::on) it, with a
/// refusal located at the caller's line: how a call takes the address of a
/// slice it writes.
///
/// A [`DeviceBuf`](crate::budget::DeviceBuf) refuses to be reached whole
/// while a tenant is carved from it, in `as_ptr` and in `as_mut_ptr`
/// alike. `as_mut_ptr` is reached through the wrapper of the trait's
/// contract, which drops `#[track_caller]`, so its refusal would be
/// located at the trait; `as_ptr` is under no contract, so it is asked
/// first, and its refusal is located at the caller of the
/// `#[track_caller]` chain that reached it.
///
/// ```
/// use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Stream, write_address};
///
/// /// The address one past the last element of `a`, to write on `stream`.
/// fn end(stream: &Stream, a: &mut impl DeviceSliceMut<f64>) -> *mut f64 {
///     let n = a.len();
///     write_address(a, stream).wrapping_add(n)
/// }
/// ```
///
/// # Panics
/// If `of` refuses to be reached now, a `DeviceBuf` with a tenant carved,
/// or is not empty and on another device than `stream`.
#[track_caller]
pub fn write_address<T>(of: &mut impl DeviceSliceMut<T>, stream: &Stream) -> *mut T {
    reached(of).on(stream).cast_mut()
}

/// `of`'s write address on no stream yet, a refusal to reach it at the
/// caller's line.
#[track_caller]
fn reached<T>(of: &mut impl DeviceSliceMut<T>) -> DevicePtr<T> {
    // The refusal, at the caller's line; `as_mut_ptr` then finds the same
    // state, since `&mut` holds it.
    let _ = of.as_ptr();
    of.as_mut_ptr()
}

/// Host memory a copy reads: `len()` elements of `T` from `as_ptr()`,
/// handed to the copy by value.
///
/// Not `[T]`, and never a reference: an asynchronous copy from pinned
/// memory runs after the call returns, and a borrow that ends with the
/// call, or with a `Pending` dropped early, says nothing about a copy that
/// has not run. A copy takes its host end by value and keeps it in the
/// [`Pending`](crate::device::Pending) it returns until its wait covers the
/// copy, so nothing reaches the bytes meanwhile. The memory's
/// owner (the budget's pinned and heap buffers and a lease's pinned
/// tenants) makes the promise below.
///
/// # Safety
/// An implementor promises that `as_ptr()` is valid host memory for
/// `len()` elements of `T` for as long as the value lives, reached by no
/// one but through the value; and that a value never dropped (a `Pending`
/// dropped unsynced leaks it) leaves the memory valid and reached by no one
/// until the device work enqueued while it lived has finished. A reference
/// cannot promise it: the borrow ends when the reference is gone, leaked or
/// not. Both methods return the same values on every call.
pub unsafe trait HostSlice<T> {
    /// The first element.
    fn as_ptr(&self) -> *const T;

    /// The length, in elements.
    fn len(&self) -> usize;

    /// Whether it has no elements.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Host memory a copy writes: [`HostSlice`], and `as_mut_ptr()` the same
/// address to write through.
///
/// # Safety
/// [`HostSlice`]'s promise.
///
/// A copy bounds its writes by `len()`, which describes the memory at
/// `as_ptr()`, so the address it writes through must be that one. The
/// trait's contract holds each implementor to it, its `impl` written under
/// `#[contract_trait]` as the trait is:
///
/// ```compile_fail,E0046
/// use fb_core_gpu::device::{HostSlice, HostSliceMut};
///
/// struct Staged(Vec<f64>);
///
/// // SAFETY: a doctest's; never handed to a copy.
/// unsafe impl HostSlice<f64> for Staged {
///     fn as_ptr(&self) -> *const f64 {
///         self.0.as_ptr()
///     }
///     fn len(&self) -> usize {
///         self.0.len()
///     }
/// }
///
/// // SAFETY: as above.
/// unsafe impl HostSliceMut<f64> for Staged {
///     fn as_mut_ptr(&mut self) -> *mut f64 {
///         self.0.as_mut_ptr()
///     }
/// }
/// ```
#[contract_trait]
pub unsafe trait HostSliceMut<T>: HostSlice<T> {
    /// The first element, to write through.
    #[debug_ensures(ret.cast_const() == self.as_ptr(), "the write address is the read address")]
    fn as_mut_ptr(&mut self) -> *mut T;
}

/// A borrowed run of a [`DeviceSlice`], to read, as `&slice[a..b]` borrows
/// from a slice. Made by [`part`].
pub struct Part<'a, T> {
    ptr: *const T,
    len: usize,
    physical: Option<i32>,
    life: PhantomData<&'a [T]>,
}

impl<T> Clone for Part<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Part<'_, T> {}

// SAFETY: a part is a pointer and a length into device memory, which no
// host thread dereferences; sharing or moving it between threads moves the
// address alone, as `&[T]` may be when `T: Sync`.
unsafe impl<T: Sync> Send for Part<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Part<'_, T> {}

// SAFETY: a part is `len` elements inside the slice it was cut from, on its
// device, which promised `DeviceSlice` over all of them (`part`'s
// contract); that slice is
// borrowed shared for `'a`, so nothing writes it through its own
// `as_mut_ptr`, which needs it exclusively, while the part lives. The
// slice's promise lasts until the work enqueued during its borrow has
// finished, and the part's borrow lies inside it.
unsafe impl<T> DeviceSlice<T> for Part<'_, T> {
    fn as_ptr(&self) -> DevicePtr<T> {
        DevicePtr::new(self.ptr, self)
    }

    fn len(&self) -> usize {
        self.len
    }

    fn physical(&self) -> Option<i32> {
        self.physical
    }
}

/// A borrowed run of a [`DeviceSliceMut`], to write, as `&mut slice[a..b]`
/// borrows from a slice. Made by [`part_mut`], and cut again the same way.
///
/// The parent is borrowed exclusively while a part lives, so neither it
/// nor a second part of it can be used beside the part:
///
/// ```compile_fail,E0499
/// use fb_core_gpu::device::{DeviceSliceMut, part_mut};
///
/// fn both(a: &mut impl DeviceSliceMut<f64>) {
///     let head = part_mut(a, 0, 1);
///     let _again = part_mut(a, 1, 1);
///     drop(head);
/// }
/// ```
pub struct PartMut<'a, T> {
    ptr: *mut T,
    len: usize,
    physical: Option<i32>,
    life: PhantomData<&'a mut [T]>,
}

// SAFETY: as `Part`'s, for an exclusive borrow, as `&mut [T]` moves when
// `T: Send`.
unsafe impl<T: Send> Send for PartMut<'_, T> {}

// SAFETY: a part is `len` elements inside the slice it was cut from, on its
// device, which promised `DeviceSlice` over all of them (the contract of
// `part_mut` or
// `split_at_mut`); the slice is borrowed exclusively for `'a`, and the
// promise lasts until the work enqueued during its borrow has finished.
unsafe impl<T> DeviceSlice<T> for PartMut<'_, T> {
    fn as_ptr(&self) -> DevicePtr<T> {
        DevicePtr::new(self.ptr, self)
    }

    fn len(&self) -> usize {
        self.len
    }

    fn physical(&self) -> Option<i32> {
        self.physical
    }
}

// SAFETY: the parent is borrowed exclusively for `'a`, so nothing uses it
// while the part lives, and the two parts of one split cover disjoint
// elements.
#[contract_trait]
unsafe impl<T> DeviceSliceMut<T> for PartMut<'_, T> {
    fn as_mut_ptr(&mut self) -> DevicePtr<T> {
        DevicePtr::new(self.ptr, self)
    }
}

/// Elements `[offset, offset + len)` of `of`, to read.
///
/// ```
/// use fb_core_gpu::device::{DeviceSlice, part};
///
/// /// Column `j` of a column-major `n × n` matrix.
/// fn column(a: &impl DeviceSlice<f64>, n: usize, j: usize) -> usize {
///     part(a, j * n, n).len()
/// }
/// ```
#[requires(
    le!(offset, of.len()) && le!(len, of.len() - offset),
    "the run is inside the slice"
)]
#[track_caller]
pub fn part<T>(of: &impl DeviceSlice<T>, offset: usize, len: usize) -> Part<'_, T> {
    Part {
        // `wrapping_add`, not `add`: device memory is no allocation the
        // host's provenance rules know of, and the contract keeps the run
        // inside the slice.
        ptr: of.as_ptr().raw.wrapping_add(offset),
        len,
        physical: of.physical(),
        life: PhantomData,
    }
}

/// Elements `[offset, offset + len)` of `of`, to write.
///
/// ```
/// use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part_mut};
///
/// /// The trailing `rest` elements of `a`.
/// fn tail(a: &mut impl DeviceSliceMut<f64>, rest: usize) -> usize {
///     let n = a.len();
///     part_mut(a, n - rest, rest).len()
/// }
/// ```
#[requires(
    le!(offset, of.len()) && le!(len, of.len() - offset),
    "the run is inside the slice"
)]
#[track_caller]
pub fn part_mut<T>(of: &mut impl DeviceSliceMut<T>, offset: usize, len: usize) -> PartMut<'_, T> {
    let physical = of.physical();
    PartMut {
        // `wrapping_add`, as in `part`.
        ptr: reached(of).raw.cast_mut().wrapping_add(offset),
        len,
        physical,
        life: PhantomData,
    }
}

/// `of` cut at element `mid` into two writable parts, `[0, mid)` and
/// `[mid, len)`, which do not meet, as `<[T]>::split_at_mut`: how a
/// recipe reaches two panels of one matrix at once.
#[requires(le!(mid, of.len()), "mid is within the slice")]
#[track_caller]
pub fn split_at_mut<T>(
    of: &mut impl DeviceSliceMut<T>,
    mid: usize,
) -> (PartMut<'_, T>, PartMut<'_, T>) {
    let (len, physical) = (of.len(), of.physical());
    let ptr = reached(of).raw.cast_mut();
    let cut = |ptr, len| PartMut {
        ptr,
        len,
        physical,
        life: PhantomData,
    };
    // `wrapping_add`, as in `part`.
    (cut(ptr, mid), cut(ptr.wrapping_add(mid), len - mid))
}
