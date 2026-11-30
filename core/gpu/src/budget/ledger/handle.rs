//! The [`Budget`] handle a step's `mem_budget` allocates through: each
//! call charges the ledger's counters and the step's row of the table, or
//! records a scratch, remainder, give-back or lock row for the final node.

use std::sync::atomic::Ordering;

use contracts::{debug_requires, requires};
use fb_core::{le, lt};

use crate::budget::buffers::{DeviceBuf, HeapSlab, PinnedBuf, Plain};
use crate::budget::ledger::{Column, Give, Ledger, Remainder, ScratchRow, locked};
use crate::budget::raw::huge_pages;
use crate::budget::{ALIGN, Kind, LockId};

/// What a step's `mem_budget` allocates through.
pub struct Budget<'a> {
    ledger: &'a Ledger,
    step: &'static str,
}

impl Ledger {
    /// The handle `step`'s `mem_budget` allocates through.
    #[must_use]
    pub fn budget(&self, step: &'static str) -> Budget<'_> {
        Budget { ledger: self, step }
    }
}

impl Budget<'_> {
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
    pub fn heap<T: Copy + Default>(&self, len: usize) -> HeapSlab<T> {
        let size = len * size_of::<T>();
        if !self.ledger.charge(self.step, Column::Heap, size as u64) {
            return HeapSlab(Box::default());
        }
        let mut slab = vec![T::default(); len].into_boxed_slice();
        huge_pages(slab.as_mut_ptr().cast(), size);
        let stride = (4096 / size_of::<T>().max(1)).max(1);
        for i in (0..len).step_by(stride) {
            let p: *mut T = &raw mut slab[i];
            // SAFETY: `p` is element `i` of the slab, in range; the write
            // is of the value already there, volatile so the page is
            // really touched.
            let value = unsafe { std::ptr::read(p) };
            // SAFETY: as above.
            unsafe { std::ptr::write_volatile(p, value) };
        }
        self.ledger.allocations.fetch_add(1, Ordering::AcqRel);
        HeapSlab(slab)
    }

    /// Declare `bytes` of step scratch on `gpu`: memory the step needs
    /// during its `run` and nothing reads afterwards. Records a row,
    /// rounded up to the slab's alignment; charges and allocates nothing.
    /// The final node packs it, and `run` is lent the region. Calls for one
    /// gpu and kind add up.
    ///
    /// # Panics
    /// After the final node.
    #[debug_requires(lt!(gpu, self.gpus()), "the gpu is in the run")]
    pub fn scratch(&self, gpu: usize, kind: Kind, bytes: usize) {
        self.ledger.assert_open(self.step);
        let bytes = (bytes as u64).div_ceil(ALIGN) * ALIGN;
        let mut rows = locked(&self.ledger.scratch);
        match rows
            .iter_mut()
            .find(|r| r.step == self.step && r.gpu == gpu && r.kind == kind)
        {
            Some(row) => row.bytes += bytes,
            None => rows.push(ScratchRow {
                step: self.step,
                gpu,
                kind,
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
    /// step's first `run` takes the memory ([`Lease::remainder`]). The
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
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes };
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
        self.ledger.assert_open(self.step);
        let mut claims = locked(&self.ledger.remainders);
        if let Some(first) = claims.iter().find(|r| r.gpu == gpu) {
            panic!(
                "step '{}' claims the remainder of gpu {gpu}, which step '{}' claimed",
                self.step, first.step
            );
        }
        claims.push(Remainder {
            step: self.step,
            gpu,
            unit: unit as u64,
            most: most as u64,
            granted: 0,
            buf: None,
        });
    }

    /// Declare that the step's `run` gives `bytes` of the heap it charged
    /// back to the system once nothing reads them
    /// ([`HeapSlab::give_back`]): a build's transient, whose home for the
    /// calculation is elsewhere. Nothing is charged less: the bytes stay
    /// in the heap's sum and against the host cap, since the build holds
    /// them, so no plan is accepted for it. The final node decides how
    /// many the run gives back: all of them, or, where the step claimed
    /// remainders ([`Budget::remainder`]), whose units are their home, at
    /// most the bytes those were granted, the rest kept. [`Ledger::given_back`] is the
    /// decision, the same under any budget order and on a dry budget held
    /// to the run's caps, and the step's `run` reads it from its lease
    /// ([`Lease::given_back`]). Calls add up.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes };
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
    /// order before `run` and releases them after the step-end sync. A step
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
