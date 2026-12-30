//! The [`Budget`] handle a step's `mem_budget` allocates through: each
//! call charges the ledger's counters and the step's line of the table, or
//! records a scratch, claim, resident heap or lock declaration for finish.

use std::any::Any;
use std::ops::Range;
use std::sync::atomic::Ordering;

use contracts::{debug_requires, requires};
use fb_core::{le, lt};

use crate::budget::buffers::{
    Claim, DeviceBuf, Filled, HeapBuf, HeapResident, PinnedBuf, Plain, Resident,
};
use crate::budget::ledger::{Column, Ledger, ResidentHeap, Row, UnitClaim, locked};
use crate::budget::raw::{huge_pages, release_pages};
use crate::budget::{ALIGN, Demand, Kind, LockId, Rank};
use crate::flow::Request;

/// What a step's `mem_budget` allocates through.
pub struct Budget<'a> {
    ledger: &'a Ledger,
    step: &'static str,
    demand: Demand,
    /// The planner's fold of the readers' requests, the step's
    /// [`Request`] type; `None` on a handle a test made by hand.
    request: Option<&'a (dyn Any + Send + Sync)>,
}

impl Ledger {
    /// The handle `step`'s `mem_budget` allocates through, with no
    /// reader's demand on it ([`Budget::with_demand`] adds the planner's
    /// fold).
    #[must_use]
    pub fn budget(&self, step: &'static str) -> Budget<'_> {
        Budget {
            ledger: self,
            step,
            demand: Demand::default(),
            request: None,
        }
    }
}

impl<'a> Budget<'a> {
    /// The handle with `request` on it, the planner's fold of the planned
    /// readers' requests of the step, its [`Step::Request`]
    /// ([`crate::flow::Plan::budget`]), or a test's by hand.
    ///
    /// [`Step::Request`]: crate::flow::Step::Request
    #[must_use]
    pub fn with_request<R: Request>(self, request: &'a R) -> Self {
        Budget {
            request: Some(request),
            ..self
        }
    }

    /// What the planned readers asked of the step beyond bytes, folded by
    /// the planner with [`Request::fold`]: the step's own request type,
    /// `budget.request::<Self::Request>()`, and its `Default` where no
    /// reader asked, or for a type that is not the one the handle holds.
    #[must_use]
    pub fn request<R: Request>(&self) -> R {
        self.request
            .and_then(|r| r.downcast_ref::<R>())
            .cloned()
            .unwrap_or_default()
    }
}

impl Budget<'_> {
    /// The handle with `demand` on it, the planner's fold of the planned
    /// readers' demands on the step ([`crate::flow::Plan::budget`]), or a
    /// test's by hand.
    #[must_use]
    pub fn with_demand(self, demand: Demand) -> Self {
        Budget { demand, ..self }
    }

    /// The least bytes the planned readers need of the step, folded by
    /// the planner, each with the reader that set it: zero and no name
    /// where no reader declared (`docs/memory.md`, "Demands").
    #[must_use]
    pub fn demand(&self) -> Demand {
        self.demand
    }

    /// The gpus of the run.
    #[must_use]
    pub fn gpus(&self) -> usize {
        self.ledger.gpus()
    }

    /// `len` elements of device memory on `gpu`, the step's `Output`'s for
    /// the run. Uninitialized on a real plan, zeroed on a host-backed one.
    ///
    /// # Panics
    /// On a sealed ledger.
    #[requires(
        le!(len, isize::MAX as usize / size_of::<T>().max(1)),
        "the buffer's bytes fit an allocation"
    )]
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    #[track_caller]
    pub fn device<T: Plain>(&self, gpu: usize, len: usize) -> DeviceBuf<T> {
        let size = len * size_of::<T>();
        let raw = self
            .ledger
            .charge(self.step, Column::Device(gpu), size as u64)
            .then(|| self.ledger.take(self.ledger.mem(gpu, Kind::Device), size));
        DeviceBuf::new(raw, len)
    }

    /// `len` elements of page-locked host memory an `Output` owns, staged
    /// for `gpu`: charged to that GPU's pinned column and checked against
    /// the host cap. Filled with `0xFF`.
    ///
    /// # Panics
    /// On a sealed ledger.
    #[requires(
        le!(len, isize::MAX as usize / size_of::<T>().max(1)),
        "the buffer's bytes fit an allocation"
    )]
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    #[track_caller]
    pub fn pinned<T: Plain>(&self, gpu: usize, len: usize) -> PinnedBuf<T> {
        let size = len * size_of::<T>();
        let raw = self
            .ledger
            .charge(self.step, Column::Pinned(gpu), size as u64)
            .then(|| self.ledger.take(self.ledger.mem(gpu, Kind::Pinned), size));
        PinnedBuf::new(raw, len)
    }

    /// `len` elements of host heap that cannot grow, huge pages asked for
    /// and every page touched here: zeroed memory is handed out lazily, so
    /// an untouched buffer would "succeed" without existing and fail at
    /// first touch mid-run. The host cap is checked before the buffer is
    /// made, and one past it is never made: empty.
    ///
    /// # Panics
    /// On a sealed ledger.
    #[requires(
        le!(len, isize::MAX as usize / size_of::<T>().max(1)),
        "the buffer's bytes fit an allocation"
    )]
    pub fn heap<T: Copy + Default>(&self, len: usize) -> HeapBuf<T> {
        let size = len * size_of::<T>();
        if !self.ledger.charge(self.step, Column::Heap, size as u64) {
            return HeapBuf(Box::default());
        }
        self.ledger.allocations.fetch_add(1, Ordering::AcqRel);
        HeapBuf(touched(len, &[]))
    }

    /// Declare `bytes` of step scratch on `gpu`: memory the step needs
    /// during its body and nothing reads afterwards. Records a line of the
    /// table, rounded up to a scratch pool's alignment; charges and
    /// allocates nothing.
    /// Finish packs it, and the body is lent the region. Calls for one
    /// gpu and kind add up.
    ///
    /// # Panics
    /// On a sealed ledger.
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    pub fn scratch(&self, gpu: usize, kind: Kind, bytes: usize) {
        self.ledger.assert_open(self.step);
        let bytes = (bytes as u64).div_ceil(ALIGN) * ALIGN;
        let column = Column::scratch(gpu, kind);
        let mut rows = locked(&self.ledger.scratch);
        match rows
            .iter_mut()
            .find(|r| r.step == self.step && r.column == column)
        {
            Some(row) => row.bytes += bytes,
            None => rows.push(Row {
                step: self.step,
                column,
                bytes,
            }),
        }
    }

    /// Claim, at `rank`, what `gpu`'s device cap leaves once every step is
    /// budgeted, in `units` taken in order, each its device bytes and the
    /// elements of the step's [`Budget::heap_resident`] buffers it makes
    /// resident. After every other charge of the gpu, finish walks its
    /// claims in rank order and grants each the most leading units whose
    /// bytes together the cap still holds, but only while every lower
    /// rank was granted whole: once one is cut short, every higher rank is
    /// granted nothing. So the grants are the same under any budget order
    /// and on a dry budget checked against the run's cap. A leading unit
    /// of no bytes is granted with its claim: rows a limit already holds
    /// on the device. The granted units' elements are a resident range of
    /// each of those buffers, from element `at`, the first of the claim's
    /// run. Nothing is charged here, so no plan is refused for the claim.
    /// A step may hold several ranks of one gpu, each claim its own range
    /// of its buffers; [`Ledger::remainder`] is the gpu's grants' sum. The
    /// returned claim is filled by finish, and the `Output` holding it
    /// owns the memory. An empty `units` claims the rank and is granted
    /// nothing.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, Rank, Resident};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// // The workspace's 128 MiB and 3 MiB beside it, on each of two gpus.
    /// let caps = Caps { device: vec![cap(131 << 20); 2], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
    /// let a = ledger.budget("a");
    /// // Rows of 100 elements, a MiB each on the device: gpu 0's run is
    /// // rows 0 to 4, gpu 1's rows 5 to 9.
    /// let unit = (1 << 20, 100);
    /// let claims = [
    ///     a.claim(0, Rank::EriRows, 0, vec![unit; 5]),
    ///     a.claim(1, Rank::EriRows, 500, vec![unit; 5]),
    /// ];
    /// let rows = a.heap_resident::<f64>(1000, Resident::Direct);
    /// ledger.finish(&["a"], &[vec![]]).unwrap();
    /// assert_eq!(claims.each_ref().map(|c| c.units()), [3, 3]);
    /// assert_eq!(rows.ranges(), [0..300, 500..800]);
    /// // The streamed rows, four of ten.
    /// assert_eq!(ledger.heap_total(), 8 * 400);
    /// ```
    ///
    /// # Panics
    /// After finish, or if `gpu`'s remainder is already claimed at `rank`,
    /// naming both steps.
    #[requires(
        le!(
            (units.iter()).try_fold(0usize, |s, u| s.checked_add(u.0)).unwrap_or(usize::MAX),
            isize::MAX as usize
        ),
        "the units' bytes fit an allocation"
    )]
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    pub fn claim(&self, gpu: usize, rank: Rank, at: usize, units: Vec<(usize, usize)>) -> Claim {
        self.ledger.assert_open(self.step);
        let mut claims = locked(&self.ledger.claims);
        // Kept in gpu and rank order: finish grants in it, and the table
        // prints it, whatever order the steps budgeted in.
        let key = |c: &UnitClaim| (c.gpu, c.rank);
        let i = claims.partition_point(|c| key(c) < (gpu, rank));
        if let Some(first) = claims.get(i).filter(|c| key(c) == (gpu, rank)) {
            panic!(
                "step '{}' claims the remainder of gpu {gpu} at rank {rank:?}, which step '{}' \
                 claimed",
                self.step, first.step
            );
        }
        let (claim, grant) = Claim::new();
        claims.insert(
            i,
            UnitClaim {
                step: self.step,
                gpu,
                rank,
                at,
                units: (units.into_iter()).map(|(b, e)| (b as u64, e)).collect(),
                granted: 0,
                grant: Some(grant),
            },
        );
        claim
    }

    /// `len` elements of host heap whose resident rows a device holds:
    /// the ranges the step's claims' granted units make resident
    /// ([`Budget::claim`]), which finish decides, so it makes the buffer
    /// and fills the handle. How the build gets those rows onto the
    /// device decides what the host holds:
    ///
    /// - [`Resident::Direct`]: the rest alone, charged by finish once the
    ///   claims are granted, before the host cap is checked; the resident
    ///   ranges' pages are never touched, and released should the
    ///   allocator have touched them, and the buffer keeps its full
    ///   length and offsets.
    /// - [`Resident::ViaHost`]: all of it, charged here as
    ///   [`Budget::heap`] charges, every page touched; the resident
    ///   ranges' bytes are what comes back once the body releases them
    ///   ([`HeapResident::release_resident`]).
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, Rank, Resident};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// let caps = Caps { device: vec![cap(1 << 30)], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
    /// let a = ledger.budget("a");
    /// // Two rows a limit holds on the device, and up to three more.
    /// let units = vec![(0, 10), (0, 10), (80, 10), (80, 10), (80, 10)];
    /// let _claim = a.claim(0, Rank::EriRows, 0, units);
    /// let mut rows = a.heap_resident::<f64>(100, Resident::ViaHost);
    /// assert!(rows.is_empty(), "made by finish");
    /// ledger.finish(&["a"], &[vec![]]).unwrap();
    /// assert_eq!((rows.len(), rows.ranges()), (100, &[0..50][..]));
    /// assert_eq!(ledger.heap_total(), 800, "charged whole");
    /// rows.fill(1.0);
    /// rows.release_resident();
    /// ```
    ///
    /// # Panics
    /// After finish.
    #[requires(
        le!(len, isize::MAX as usize / size_of::<T>().max(1)),
        "the buffer's bytes fit an allocation"
    )]
    pub fn heap_resident<T: Plain + Default>(
        &self,
        len: usize,
        resident: Resident,
    ) -> HeapResident<T> {
        let size = len * size_of::<T>();
        match resident {
            Resident::Direct => self.ledger.assert_open(self.step),
            Resident::ViaHost => {
                self.ledger.charge(self.step, Column::Heap, size as u64);
            }
        }
        let (buf, made) = HeapResident::new();
        let fill = move |ranges: &[Range<usize>], make: bool| {
            let Some(cell) = made.upgrade() else {
                return false;
            };
            let buf = if make {
                let skip = match resident {
                    Resident::Direct => ranges,
                    Resident::ViaHost => &[],
                };
                let mut heap = touched::<T>(len, skip);
                for r in skip {
                    let part = &mut heap[r.clone()];
                    // SAFETY: the buffer's own elements, live, anonymous
                    // heap memory nothing else reaches yet, and `T: Plain`
                    // holds zeros.
                    unsafe { release_pages(part.as_mut_ptr().cast(), size_of_val::<[T]>(part)) };
                }
                HeapBuf(heap)
            } else {
                HeapBuf(Box::default())
            };
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the cell is set once: one already filled keeps its buffer"
            )]
            let _ = cell.set(Filled {
                buf,
                ranges: ranges.to_vec(),
                resident,
            });
            make
        };
        locked(&self.ledger.heaps).push(ResidentHeap {
            step: self.step,
            len,
            size: size_of::<T>(),
            resident,
            ranges: Vec::new(),
            fill: Some(Box::new(fill)),
        });
        buf
    }

    /// Declare the locks the step takes: the wrapper takes them in rank
    /// order before the body and releases them after the step-end sync. A step
    /// that calls the library on a GPU declares that GPU's lock; a reader
    /// that calls a manager's methods declares the manager's.
    ///
    /// # Panics
    /// On a sealed ledger.
    #[debug_requires(
        locks.clone().into_iter().all(|l| match l {
            LockId::Gpu(gpu) => gpu < self.gpus(),
            LockId::Manager(_) => true,
        }),
        "every gpu lock is a gpu of the run"
    )]
    pub fn locks<I>(&self, locks: I)
    where
        I: IntoIterator<Item = LockId> + Clone,
    {
        self.ledger.assert_open(self.step);
        locked(&self.ledger.locks).extend(locks.into_iter().map(|lock| (self.step, lock)));
    }
}

/// `len` elements, each `T::default()`, huge pages asked for and every
/// page outside the ranges `skip` (sorted and apart) touched, by a write
/// alone: zeroed memory is handed out lazily, so an untouched buffer would
/// "succeed" without existing and fail at first touch mid-run.
fn touched<T: Copy + Default>(len: usize, skip: &[Range<usize>]) -> Box<[T]> {
    let mut buf = vec![T::default(); len].into_boxed_slice();
    #[cfg(any(test, feature = "test-support"))]
    crate::budget::raw::live::made(crate::budget::raw::Mem::Heap, size_of_val::<[T]>(&buf));
    let starts = std::iter::once(0).chain(skip.iter().map(|r| r.end));
    let ends = skip.iter().map(|r| r.start).chain([len]);
    for (from, to) in starts.zip(ends).filter(|(from, to)| from < to) {
        touch(&mut buf, from..to);
    }
    buf
}

/// Ask for huge pages over `buf`'s elements `gap` and touch each page of
/// them.
fn touch<T: Copy + Default>(buf: &mut [T], gap: Range<usize>) {
    let part = &mut buf[gap.clone()];
    huge_pages(part.as_mut_ptr().cast(), size_of_val::<[T]>(part));
    let stride = (4096 / size_of::<T>().max(1)).max(1);
    for i in gap.step_by(stride) {
        let p: *mut T = &raw mut buf[i];
        // A write with no read before it. A read of a page not yet there
        // maps the kernel's shared zero page, the huge one under the
        // advice, and the write behind it then takes the page 4 KiB at a
        // time, so the buffer never gets a huge page and its first touch
        // is several times slower.
        // SAFETY: `p` is element `i` of `buf`, in range; the write
        // is of the value already there, every element's, volatile so
        // the page is really touched.
        unsafe { std::ptr::write_volatile(p, T::default()) };
    }
}
