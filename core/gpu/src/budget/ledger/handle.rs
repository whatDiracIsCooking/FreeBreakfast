//! The [`Budget`] handle a step's `mem_budget` allocates through: each
//! call charges the ledger's counters and the step's row of the table, or
//! records a scratch, remainder, claim, resident heap, give-back or lock
//! row for the final node.

use std::any::Any;
use std::ops::Range;
use std::sync::atomic::Ordering;

use contracts::{debug_requires, requires};
use fb_core::{le, lt};

use crate::budget::buffers::{
    Claim, DeviceBuf, Filled, HeapBuf, HeapResident, PinnedBuf, Plain, Resident,
};
use crate::budget::ledger::{
    Column, Give, Ledger, Past, Remainder, ResidentHeap, Row, UnitClaim, locked,
};
use crate::budget::raw::{huge_pages, release_pages};
use crate::budget::{ALIGN, Demand, Kind, LockId};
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
    /// After the final node.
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
    /// for `gpu`: charged to that GPU's pinned column and held against the
    /// host. Filled with `0xFF`.
    ///
    /// # Panics
    /// After the final node.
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
    /// an untouched slab would "succeed" without existing and fail at first
    /// touch mid-run. The host cap is checked before the slab is made, and
    /// a slab past it is never made: empty.
    ///
    /// # Panics
    /// After the final node.
    #[requires(
        le!(len, isize::MAX as usize / size_of::<T>().max(1)),
        "the slab's bytes fit an allocation"
    )]
    pub fn heap<T: Copy + Default>(&self, len: usize) -> HeapBuf<T> {
        let size = len * size_of::<T>();
        if !self.ledger.charge(self.step, Column::Heap, size as u64) {
            return HeapBuf(Box::default());
        }
        self.ledger.allocations.fetch_add(1, Ordering::AcqRel);
        HeapBuf(touched(len, &[]))
    }

    /// `len` elements of host heap whose first rows a device holds, so the
    /// host never does: `rows` rows of `row` elements, and one more for
    /// each unit the final node grants the step's remainder claims
    /// ([`Budget::remainder`]), each unit a row, or those its granted
    /// units are home to ([`Budget::remainder_steps`]). Only the rest is charged,
    /// and only by the final node, which knows the grants: the step's heap
    /// cell and the host's total are those bytes alone, held against the
    /// host cap with the rest. The final node then makes the slab whole,
    /// its addresses the rows' as for any slab, and touches the held part's
    /// pages alone, as [`Budget::heap`] touches a slab's; the first rows'
    /// pages are never touched, and given back should the allocator have
    /// touched them. The step's first body takes it ([`Lease::heap`]);
    /// what this returns is an empty slab to stand in for it until then.
    /// A step whose rows are not a slab's first, or whose remainder's
    /// units are not its rows, declares its slab with [`Budget::heap`].
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// // The workspace's 128 MiB and three rows of a MiB.
    /// let caps = Caps { device: vec![cap(131 << 20)], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
    /// let a = ledger.budget("a");
    /// // Ten rows of 2^17 f64, one placed at the call and the rest claimed.
    /// let row = 1 << 17;
    /// a.remainder(0, 8 * row, 9);
    /// assert!(a.heap_past::<f64>(10 * row, (row, 1)).is_empty());
    /// ledger.finish(&["a"], &[vec![]]).unwrap();
    /// // Three granted, four on the device: six rows held.
    /// assert_eq!(ledger.heap_total(), 6 * 8 * row as u64);
    /// let slab = ledger.lease("a").heap::<f64>().expect("made");
    /// assert_eq!(slab.len(), 10 * row);
    /// ```
    ///
    /// [`Lease::heap`]: crate::budget::Lease::heap
    ///
    /// # Panics
    /// After the final node.
    #[requires(
        le!(len, isize::MAX as usize / size_of::<T>().max(1)),
        "the slab's bytes fit an allocation"
    )]
    pub fn heap_past<T: Plain + Default>(
        &self,
        len: usize,
        (row, rows): (usize, usize),
    ) -> HeapBuf<T> {
        self.ledger.assert_open(self.step);
        locked(&self.ledger.pasts).push(Past {
            step: self.step,
            len,
            size: size_of::<T>(),
            row,
            rows,
            placed: 0,
            make: made::<T>,
            slab: None,
        });
        HeapBuf(Box::default())
    }

    /// Declare `bytes` of step scratch on `gpu`: memory the step needs
    /// during its body and nothing reads afterwards. Records a row,
    /// rounded up to the slab's alignment; charges and allocates nothing.
    /// The final node packs it, and the body is lent the region. Calls for one
    /// gpu and kind add up.
    ///
    /// # Panics
    /// After the final node.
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

    /// Claim what `gpu`'s device cap leaves once every step is budgeted,
    /// in units of `unit` bytes, at most `most` of them: memory the step's
    /// `Output` can use any amount of and needs none of. It charges and
    /// allocates nothing here, so no plan is refused for it. The final
    /// node, with every other charge of the gpu counted (the `Output`s,
    /// the packed scratch, the handle workspace), grants the whole units
    /// the cap still holds; [`Ledger::remainder`] is the grant, and the
    /// step's first body takes the memory ([`Lease::remainder`]). The
    /// grant is a function of the cap and the other charges alone, so it
    /// is the same under any budget order, and on a dry budget held to
    /// the run's cap.
    ///
    /// One step claims a gpu's remainder: two claims would have to split
    /// it by a rule of the ledger's, and no second claimant exists.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// // 200 MiB of device cap, of which the handle workspace takes 128.
    /// let caps = Caps { device: vec![cap(200 << 20)], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    /// let a = ledger.budget("a");
    /// let _output = a.device::<u8>(0, 8 << 20);
    /// // Rows of 10 MiB, as many as 100: the cap leaves 64 MiB, six rows.
    /// a.remainder(0, 10 << 20, 100);
    /// ledger.finish(&["a"], &[vec![]]).unwrap();
    /// assert_eq!(ledger.remainder(0), 60 << 20);
    /// assert_eq!(ledger.device_total(0), 196 << 20);
    /// ```
    ///
    /// # Panics
    /// After the final node, or if `gpu`'s remainder is already claimed.
    #[requires(lt!(0, unit), "a unit holds a byte")]
    #[requires(
        le!(most, isize::MAX as usize / unit.max(1)),
        "the most units' bytes fit an allocation"
    )]
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    pub fn remainder(&self, gpu: usize, unit: usize, most: usize) {
        self.record_remainder(gpu, (unit as u64, most as u64), Vec::new());
    }

    /// Claim `gpu`'s remainder as [`Budget::remainder`] does, in units of
    /// unequal size taken in order: `units[i]` is unit `i`'s bytes and
    /// what it is home to on the step's heap, and the final node grants
    /// the most leading units whose bytes together the cap still holds.
    /// What a unit is home to is counted as the step's heap declarations
    /// count it: rows past a slab's placed rows ([`Budget::heap_past`]),
    /// where a [`Budget::remainder`] unit is one row, and bytes its body
    /// gives back ([`Budget::give_back`]), where a [`Budget::remainder`]
    /// unit is its own bytes. So a step whose rows are of unequal length
    /// and whose device holds them in another layout than the heap's
    /// states each unit's device bytes and its heap rows or bytes apart.
    /// [`Ledger::remainder`] is the granted units' bytes, and the step's
    /// first body takes them as one buffer ([`Lease::remainder`]). An
    /// empty `units` claims nothing: no unit is granted, no other step's
    /// claim on `gpu` is refused for it, and the step's give-backs are
    /// those of a step with no claim there.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// // The workspace's 128 MiB and 7 MiB beside it.
    /// let caps = Caps { device: vec![cap(135 << 20)], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    /// let a = ledger.budget("a");
    /// // A slab of 100 elements whose rows are 10, 20 and 30 elements on
    /// // the heap and 2, 4 and 8 MiB on the device.
    /// a.remainder_steps(0, &[(2 << 20, 10), (4 << 20, 20), (8 << 20, 30)]);
    /// assert!(a.heap_past::<f64>(100, (1, 0)).is_empty());
    /// ledger.finish(&["a"], &[vec![]]).unwrap();
    /// // The first two fit: 6 MiB on the device, 30 elements placed.
    /// assert_eq!(ledger.remainder(0), 6 << 20);
    /// assert_eq!(ledger.heap_total(), 8 * 70);
    /// ```
    ///
    /// [`Lease::remainder`]: crate::budget::Lease::remainder
    ///
    /// # Panics
    /// After the final node, or if `gpu`'s remainder is already claimed.
    #[requires(
        le!(
            (units.iter()).try_fold(0usize, |s, u| s.checked_add(u.0)).unwrap_or(usize::MAX),
            isize::MAX as usize
        ),
        "the units' bytes fit an allocation"
    )]
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    pub fn remainder_steps(&self, gpu: usize, units: &[(usize, usize)]) {
        if units.is_empty() {
            // No claim: an empty `steps` is the record of a claim in equal
            // units, whose zero unit the final node would divide by.
            self.ledger.assert_open(self.step);
            return;
        }
        let steps: Vec<(u64, u64)> = (units.iter()).map(|&(b, h)| (b as u64, h as u64)).collect();
        self.record_remainder(gpu, (0, steps.len() as u64), steps);
    }

    /// Record the step's claim on `gpu`'s remainder: equal units of
    /// `unit` bytes, at most `most`, or the unequal `steps`.
    fn record_remainder(&self, gpu: usize, (unit, most): (u64, u64), steps: Vec<(u64, u64)>) {
        self.ledger.assert_open(self.step);
        let mut claims = locked(&self.ledger.remainders);
        self.unclaimed(gpu, &claims, &locked(&self.ledger.claims));
        claims.push(Remainder {
            step: self.step,
            gpu,
            unit,
            most,
            steps,
            granted: 0,
            buf: None,
        });
    }

    /// # Panics
    /// If `gpu`'s remainder is already claimed, by either call. The
    /// caller holds both lists' locks, the remainders' first, until it
    /// records its claim.
    fn unclaimed(&self, gpu: usize, remainders: &[Remainder], claims: &[UnitClaim]) {
        let first = (remainders.iter())
            .find(|r| r.gpu == gpu)
            .map(|r| r.step)
            .or_else(|| claims.iter().find(|c| c.gpu == gpu).map(|c| c.step));
        if let Some(first) = first {
            panic!(
                "step '{}' claims the remainder of gpu {gpu}, which step '{first}' claimed",
                self.step
            );
        }
    }

    /// Claim what `gpu`'s device cap leaves once every step is budgeted,
    /// in `units` taken in order, each its device bytes and the elements
    /// of the step's [`Budget::heap_resident`] buffers it makes resident:
    /// finish grants the most leading units whose bytes together the cap
    /// still holds, after every other charge of the gpu, so the grant is
    /// the same under any budget order and on a dry budget held to the
    /// run's cap. A unit of no bytes is always granted: rows a limit
    /// already holds on the device. The granted units' elements are a
    /// resident range of each of those buffers, from element `at`, the
    /// first of the gpu's run. Nothing is charged here, so no plan is
    /// refused for the claim, and one step claims a gpu's remainder,
    /// through this call or [`Budget::remainder`]. The returned claim is
    /// filled by finish, and the `Output` holding it owns the memory.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, Resident};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// // The workspace's 128 MiB and 3 MiB beside it, on each of two gpus.
    /// let caps = Caps { device: vec![cap(131 << 20); 2], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0, 1], false);
    /// let a = ledger.budget("a");
    /// // Rows of 100 elements, a MiB each on the device: gpu 0's run is
    /// // rows 0 to 4, gpu 1's rows 5 to 9.
    /// let unit = (1 << 20, 100);
    /// let claims = [a.claim(0, 0, vec![unit; 5]), a.claim(1, 500, vec![unit; 5])];
    /// let rows = a.heap_resident::<f64>(1000, Resident::Direct);
    /// ledger.finish(&["a"], &[vec![]]).unwrap();
    /// assert_eq!(claims.each_ref().map(|c| c.units()), [3, 3]);
    /// assert_eq!(rows.ranges(), [0..300, 500..800]);
    /// // The rows no gpu holds, four of ten.
    /// assert_eq!(ledger.heap_total(), 8 * 400);
    /// ```
    ///
    /// # Panics
    /// After finish, or if `gpu`'s remainder is already claimed.
    #[requires(
        le!(
            (units.iter()).try_fold(0usize, |s, u| s.checked_add(u.0)).unwrap_or(usize::MAX),
            isize::MAX as usize
        ),
        "the units' bytes fit an allocation"
    )]
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    pub fn claim(&self, gpu: usize, at: usize, units: Vec<(usize, usize)>) -> Claim {
        self.ledger.assert_open(self.step);
        let remainders = locked(&self.ledger.remainders);
        let mut claims = locked(&self.ledger.claims);
        self.unclaimed(gpu, &remainders, &claims);
        let (claim, grant) = Claim::new();
        claims.push(UnitClaim {
            step: self.step,
            gpu,
            at,
            units: (units.into_iter()).map(|(b, e)| (b as u64, e)).collect(),
            granted: 0,
            grant: Some(grant),
        });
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
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger, Resident};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// let caps = Caps { device: vec![cap(1 << 30)], host: cap(1 << 30) };
    /// let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
    /// let a = ledger.budget("a");
    /// // Two rows a limit holds on the device, and up to three more.
    /// let _claim = a.claim(0, 0, vec![(0, 10), (0, 10), (80, 10), (80, 10), (80, 10)]);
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
                let mut slab = touched::<T>(len, skip);
                for r in skip {
                    let part = &mut slab[r.clone()];
                    // SAFETY: the buffer's own elements, live, anonymous
                    // heap memory nothing else reaches yet, and `T: Plain`
                    // holds zeros.
                    unsafe { release_pages(part.as_mut_ptr().cast(), size_of_val::<[T]>(part)) };
                }
                HeapBuf(slab)
            } else {
                HeapBuf(Box::default())
            };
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

    /// Declare that the step's body gives `bytes` of the heap it charged
    /// back to the system once nothing reads them
    /// ([`HeapBuf::release_pages`]): a build's transient, whose home for the
    /// calculation is elsewhere. Nothing is charged less: the bytes stay
    /// in the heap's sum and against the host cap, since the build holds
    /// them, so no plan is accepted for it. The final node decides how
    /// many the body gives back: all of them, or, where the step claimed
    /// remainders ([`Budget::remainder`]), whose units are their home, at
    /// most the bytes those were granted, the rest kept. [`Ledger::given_back`] is the
    /// decision, the same under any budget order and on a dry budget held
    /// to the run's caps, and the step's body reads it from its lease
    /// ([`Lease::given_back`]). Calls add up.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// let plan = |device: u64| {
    ///     let caps = Caps { device: vec![cap(device)], host: cap(1 << 30) };
    ///     let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    ///     let a = ledger.budget("a");
    ///     // 80 MiB on the heap, at home in eight units of the remainder.
    ///     let _built = a.heap::<u8>(80 << 20);
    ///     a.remainder(0, 10 << 20, 8);
    ///     a.give_back(80 << 20);
    ///     ledger.finish(&["a"], &[vec![]]).unwrap();
    ///     (ledger.given_back("a"), ledger.heap_total())
    /// };
    /// // The cap holds the workspace's 128 MiB and all eight units.
    /// assert_eq!(plan(208 << 20), (80 << 20, 80 << 20));
    /// // Seven units: the eighth's bytes are kept.
    /// assert_eq!(plan(207 << 20), (70 << 20, 80 << 20));
    /// ```
    ///
    /// # Panics
    /// After the final node.
    #[debug_requires(
        le!(bytes as u64, self.ledger.heap_kept(self.step)),
        "the step charged the heap bytes it gives back"
    )]
    pub fn give_back(&self, bytes: usize) {
        self.ledger.assert_open(self.step);
        locked(&self.ledger.gives).push(Give {
            step: self.step,
            bytes: bytes as u64,
            given: 0,
        });
    }

    /// Declare the locks the step takes: the wrapper takes them in rank
    /// order before the body and releases them after the step-end sync. A step
    /// that calls the library on a GPU declares that GPU's lock; a reader
    /// that calls a manager's methods declares the manager's.
    ///
    /// # Panics
    /// After the final node.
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
/// alone: zeroed memory is handed out lazily, so an untouched slab would
/// "succeed" without existing and fail at first touch mid-run.
fn touched<T: Copy + Default>(len: usize, skip: &[Range<usize>]) -> Box<[T]> {
    let mut slab = vec![T::default(); len].into_boxed_slice();
    #[cfg(any(test, feature = "test-support"))]
    crate::budget::raw::live::made(crate::budget::raw::Mem::Heap, size_of_val::<[T]>(&slab));
    let starts = std::iter::once(0).chain(skip.iter().map(|r| r.end));
    let ends = skip.iter().map(|r| r.start).chain([len]);
    for (from, to) in starts.zip(ends).filter(|(from, to)| from < to) {
        touch(&mut slab, from..to);
    }
    slab
}

/// Ask for huge pages over `slab`'s elements `gap` and touch each page of
/// them.
fn touch<T: Copy + Default>(slab: &mut [T], gap: Range<usize>) {
    let held = &mut slab[gap.clone()];
    huge_pages(held.as_mut_ptr().cast(), size_of_val::<[T]>(held));
    let stride = (4096 / size_of::<T>().max(1)).max(1);
    for i in gap.step_by(stride) {
        let p: *mut T = &raw mut slab[i];
        // A write with no read before it. A read of a page not yet there
        // maps the kernel's shared zero page, the huge one under the
        // advice, and the write behind it then takes the page 4 KiB at a
        // time, so the slab never got a huge page: gly10's 7.27 GiB B
        // took 5.7 s so, and 0.7 s written first (#2589).
        // SAFETY: `p` is element `i` of the slab, in range; the write
        // is of the value already there, every element's, volatile so
        // the page is really touched.
        unsafe { std::ptr::write_volatile(p, T::default()) };
    }
}

/// [`Budget::heap_past`]'s slab, made by the final node: `len` elements,
/// the first `placed` neither touched nor kept.
fn made<T: Plain + Default>(len: usize, placed: usize) -> Box<dyn Any + Send> {
    let mut slab = touched::<T>(len, std::slice::from_ref(&(0..placed)));
    let first = &mut slab[..placed];
    // SAFETY: the slab's own leading elements, live, anonymous heap memory
    // nothing else reaches yet, and `T: Plain` holds zeros.
    unsafe { release_pages(first.as_mut_ptr().cast(), size_of_val::<[T]>(first)) };
    Box::new(HeapBuf(slab))
}
