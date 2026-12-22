//! The one place memory is taken and given back.

use std::ffi::c_void;

use fb_core::error_handling::check_or_abort;

use crate::budget::ALIGN;
use crate::device::{ScopedDevice, runtime_status};

/// Where an allocation lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mem {
    /// Device memory on a physical device.
    Device(i32),
    /// Page-locked host memory, portable.
    Pinned,
    /// The plain host heap, zeroed: a host-backed plan's every kind.
    Heap,
}

/// One allocation of at least a byte, freed on drop.
pub(crate) struct RawBuf {
    pub(crate) ptr: *mut u8,
    pub(crate) bytes: usize,
    pub(crate) mem: Mem,
}

// SAFETY: an allocation is not tied to a host thread; the step graph, and
// the borrows of the buffers that own one, order its users.
unsafe impl Send for RawBuf {}
// SAFETY: as above; `RawBuf` itself hands out only its address.
unsafe impl Sync for RawBuf {}

impl RawBuf {
    fn host_layout(bytes: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(bytes, ALIGN as usize).expect("a valid layout")
    }

    /// `bytes` of `mem`, aborting at the caller's line if the runtime or
    /// the allocator refuses: the budget already accepted them, so a
    /// refusal here is the machine's, past the margin. Pinned memory is
    /// filled with `0xFF`, so the host never reads it uninitialised.
    #[allow(
        clippy::disallowed_methods,
        reason = "the one site of the raw allocators: a Budget's buffer, a slab or a workspace, made in budget mode (docs/memory.md, \"The budget\")"
    )]
    #[track_caller]
    pub(crate) fn new(mem: Mem, bytes: usize) -> RawBuf {
        // INVARIANT: the ledger allocates only a charge of a byte or more.
        debug_assert!(bytes > 0, "an allocation holds a byte");
        let ptr = match mem {
            Mem::Device(physical) => {
                let _current = ScopedDevice::new(physical);
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: writes one pointer through a valid local, with the
                // device current.
                let made = runtime_status("wwr_malloc", || unsafe {
                    wwr_sys::wwr_malloc(&mut p, bytes)
                });
                check_or_abort(made.map_err(|e| e.with_context(format!("{bytes} bytes"))));
                p.cast::<u8>()
            }
            Mem::Pinned => {
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: writes one pointer through a valid local.
                let made = runtime_status("wwr_host_alloc", || unsafe {
                    wwr_sys::wwr_host_alloc(&mut p, bytes, 0)
                });
                check_or_abort(made.map_err(|e| e.with_context(format!("{bytes} bytes"))));
                let p = p.cast::<u8>();
                // SAFETY: `bytes` of host memory, just allocated and ours.
                unsafe { std::ptr::write_bytes(p, 0xFF, bytes) };
                p
            }
            Mem::Heap => {
                // SAFETY: the layout has a size above zero.
                let p = unsafe { std::alloc::alloc_zeroed(Self::host_layout(bytes)) };
                if p.is_null() {
                    std::alloc::handle_alloc_error(Self::host_layout(bytes));
                }
                p
            }
        };
        live::made(mem, bytes);
        RawBuf { ptr, bytes, mem }
    }

    /// Whether the bytes are host memory: pinned, or a host-backed plan's.
    pub(crate) fn is_host(&self) -> bool {
        !matches!(self.mem, Mem::Device(_))
    }
}

impl Drop for RawBuf {
    /// Free once; a failed free is logged at error and the drop carries on
    /// (`docs/diagnostics.md`, "`Drop` cannot fail").
    fn drop(&mut self) {
        let freed = match self.mem {
            Mem::Device(physical) => {
                let _current = ScopedDevice::new(physical);
                // SAFETY: allocated by wwr_malloc on this device, freed once.
                runtime_status("wwr_free", || unsafe { wwr_sys::wwr_free(self.ptr.cast()) })
            }
            Mem::Pinned => {
                // SAFETY: allocated by wwr_host_alloc, freed once.
                runtime_status("wwr_free_host", || unsafe {
                    wwr_sys::wwr_free_host(self.ptr.cast())
                })
            }
            Mem::Heap => {
                // SAFETY: allocated with this layout, freed once.
                unsafe { std::alloc::dealloc(self.ptr, Self::host_layout(self.bytes)) };
                Ok(())
            }
        };
        if let Err(e) = freed {
            log::error!("a budget buffer's free failed: {e}");
        }
        live::freed(self.mem, self.bytes);
    }
}

/// The bytes the budget's allocations hold, by where, and the most each
/// place has held at once: always counted, since a run's report reads the
/// devices' peaks ([`Ledger::device_peaks`](crate::budget::Ledger::device_peaks)).
pub(crate) mod live {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use super::Mem;
    use crate::budget::locked;

    /// The bytes held and the most held at once, by where: the host (heap
    /// slabs, pinned and host-backed buffers) under `None`, each physical
    /// device under its own. Every [`RawBuf`](super::RawBuf), and in a test
    /// build every `HeapBuf`, is counted here when made and uncounted when
    /// dropped, and every budget byte is one of theirs, so a device's count
    /// is exact always and the host's in a test build.
    static LIVE: Mutex<BTreeMap<Option<i32>, (u64, u64)>> = Mutex::new(BTreeMap::new());

    fn place(mem: Mem) -> Option<i32> {
        match mem {
            Mem::Device(physical) => Some(physical),
            Mem::Pinned | Mem::Heap => None,
        }
    }

    pub(crate) fn made(mem: Mem, bytes: usize) {
        let mut live = locked(&LIVE);
        let (held, peak) = live.entry(place(mem)).or_insert((0, 0));
        *held += bytes as u64;
        *peak = (*peak).max(*held);
    }

    /// Never panics: it runs in a drop.
    pub(crate) fn freed(mem: Mem, bytes: usize) {
        let mut live = locked(&LIVE);
        let (held, _) = live.entry(place(mem)).or_insert((0, 0));
        // A buffer is freed once, after it was counted made, so the place
        // holds at least its bytes and this never saturates.
        *held = held.saturating_sub(bytes as u64);
    }

    /// The most bytes the budget's buffers have held at once on the
    /// physical device `device`, process wide.
    pub(crate) fn peak_bytes(device: i32) -> u64 {
        locked(&LIVE)
            .get(&Some(device))
            .map_or(0, |&(_, peak)| peak)
    }

    /// The bytes the budget's buffers hold now, process wide: on the
    /// physical device `device`, or with `None` on the host (heap slabs,
    /// pinned buffers and a host-backed plan's alike), for the leak cases
    /// (`docs/testing.md`, "The steps' tests"), in a test build alone, like
    /// the fault seam. Counted as each buffer is made and dropped, so a run
    /// torn down leaves what it found, and a buffer leaked (`mem::forget`,
    /// an `Arc` cycle) stays counted. Another thread's buffers count too, so
    /// a case that reads it twice holds the card between the reads. Read by
    /// the leak cases, `fb-steps`' `tests/leak_device.rs`, whose planted
    /// leak forgets a buffer of each kind.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn live_bytes(device: Option<i32>) -> u64 {
        locked(&LIVE).get(&device).map_or(0, |&(held, _)| held)
    }
}

/// Ask for huge pages under a fresh heap slab, before its pages are
/// touched. On a 2×A100 VM, touching gly10's 7.3 GiB B by a write alone
/// took 4.4 s at 4 KiB a page and 0.7 s with huge pages, by a one-off
/// touch probe (`docs/memory.md`, "What the budget measured"). The advice
/// holds only for a page first touched by a write: one read first is
/// backed by the shared zero page and then taken 4 KiB at a time. Advice
/// only: where the kernel gives none the slab is touched a small page at a
/// time.
pub(crate) fn huge_pages(ptr: *mut u8, bytes: usize) {
    // Miri cannot make the call, and the advice changes nothing a program
    // can read, so under Miri there is none.
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        const HUGE: usize = 2 << 20;
        const MADV_HUGEPAGE: i32 = 14;
        unsafe extern "C" {
            fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        }
        let (first, len) = whole_pages(ptr, bytes, HUGE);
        if len > 0 {
            // SAFETY: the range is whole pages inside the slab's allocation,
            // and the advice changes nothing a program can read.
            unsafe { madvise(first.cast(), len, MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    let _ = (ptr, bytes);
}

/// The whole pages of `page` bytes inside `bytes` at `ptr`: the first's
/// address, derived from `ptr` so it keeps its provenance, and their length,
/// zero where the range holds no whole page.
#[cfg(target_os = "linux")]
fn whole_pages(ptr: *mut u8, bytes: usize, page: usize) -> (*mut u8, usize) {
    let first = ptr.addr().next_multiple_of(page);
    let end = (ptr.addr() + bytes) / page * page;
    if end > first {
        (ptr.wrapping_add(first - ptr.addr()), end - first)
    } else {
        (ptr, 0)
    }
}

/// The system's base page size in bytes: `sysconf(_SC_PAGESIZE)`, 4 KiB on
/// x86-64 and 4 or 64 KiB on aarch64, or 4 KiB should the call fail.
#[cfg(target_os = "linux")]
pub(crate) fn page_size() -> usize {
    // glibc's and musl's value on every Linux architecture.
    const SC_PAGESIZE: i32 = 30;
    unsafe extern "C" {
        fn sysconf(name: i32) -> core::ffi::c_long;
    }
    // SAFETY: sysconf reads a constant of the system and touches no memory
    // of the caller's.
    let size = unsafe { sysconf(SC_PAGESIZE) };
    usize::try_from(size)
        .ok()
        .filter(|&p| p > 0)
        .unwrap_or(4096)
}

/// Give the whole pages inside `bytes` at `ptr` back to the system, the
/// allocation and its addresses kept: the bytes given back, which read as
/// zeros until they are written again, each page taken anew at its first
/// touch. Pages the range only partly covers stay, so a range under two
/// pages may give nothing; so does a system that refuses the advice.
///
/// # Safety
/// `ptr` is the start of `bytes` of live anonymous memory the caller alone
/// reaches, of a type whose every bit pattern is a value.
pub(crate) unsafe fn release_pages(ptr: *mut u8, bytes: usize) -> usize {
    #[cfg(target_os = "linux")]
    {
        // The system's base page, not 4 KiB: madvise refuses an address
        // off it, so on a 64 KiB-page kernel (aarch64, a GH200) a 4 KiB
        // rounding gave nothing back at all.
        let (first, len) = whole_pages(ptr, bytes, page_size());
        if len > 0 && advise_dont_need(first, len) {
            return len;
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, bytes);
        0
    }
}

/// `madvise(MADV_DONTNEED)` over `len` bytes of whole pages at `first`,
/// which `release_pages`'s caller alone reaches and whose every bit pattern is
/// a value: whether the system took the advice.
#[cfg(all(target_os = "linux", not(miri)))]
fn advise_dont_need(first: *mut u8, len: usize) -> bool {
    const MADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
    // SAFETY: the range is whole pages inside the caller's allocation,
    // which nothing else reaches; zeros are values of its type.
    unsafe { madvise(first.cast(), len, MADV_DONTNEED) == 0 }
}

/// Under Miri, which cannot make the call: the zeros the advice leaves,
/// written, so a case reads what it would on the machine and Miri checks
/// the range is the caller's.
#[cfg(all(target_os = "linux", miri))]
fn advise_dont_need(first: *mut u8, len: usize) -> bool {
    // SAFETY: the range is whole pages inside the caller's allocation,
    // which nothing else reaches; zeros are values of its type.
    unsafe { std::ptr::write_bytes(first, 0, len) };
    true
}
