//! Holds what a class's walk ran at and read, and says where its fields are stored.
//!
//! # The held set's storage
//!
//! U (`d × m`), V, M and M_Δ (`d × d` at most, `m ≤ d`) are a report's
//! d²-sized fields, 2 MiB each at n_act = 8 (d = 512), and its rows, y,
//! Δ, ȳ and each bra's, `shares · tuples · m` a share or a bra, Srsi's
//! y about 2.7 GiB at L-RSB: past the allocation record a step's body is
//! held to, and large host data is a `HeapBuf` (`docs/memory.md`, "The
//! budget"). They are [`Held`]'s type parameter: a `Vec` by default, what [`class_energy_walk`](super::class_energy_walk) and
//! [`class_couplings_walk`](super::class_couplings_walk) report, or [`Pooled`], what
//! [`class_couplings_walk_pooled`](super::class_couplings_walk_pooled) reports, each field on a slab of a
//! [`HeldPool`] and back in it when the field drops. The slabs are
//! `HeapBuf`s a step's `mem_budget` made through its `Budget`, the heap
//! kind ("The budget" there), owned by its `Output` and lent
//! to its body, so a report allocates nothing past the record and a
//! replay reuses the same slabs. Either reads as `[f64]`. A fixed walk
//! takes a held set of either, or one whose four fields are on the
//! device, [`Part`]s of its caller's scratch, which it copies from
//! without a turn through the host ([`HeldField`]): the Hessian-vector
//! product's ([`crate::nevpt2::pc_hvp`]), whose held sets are made on the device
//! and take their rows a batch at a time from their caller.

use std::ops::{Deref, DerefMut, Range};
use std::sync::{Arc, Mutex, PoisonError};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::HeapBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, part, part_mut,
};
use fb_core_gpu::turn_read;

use crate::class::{Class, n1, shares, sizes, tuples};
use crate::integrals::Counts;

/// Records what a class's walk ran at and read (the module's "The fixed
/// walk"): the held set a fixed walk takes in place of its own solve and
/// multipliers.
///
/// Rows are the whole extent's, each tuple's `m` modes in [`crate::nevpt2::pc`]'s
/// tuple order, `m` the kept count. Its four d²-sized fields, U, V, M and
/// M_Δ, and its rows, y, Δ, ȳ and each bra's, are `B`'s: a `Vec` by
/// default, or a [`HeldPool`]'s slabs, [`Pooled`] (the module's "The held
/// set's storage"), either read as `[f64]`; a fixed walk also takes the
/// four on the device, as [`Part`]s ([`HeldField`]), and its rows then a
/// batch at a time from its caller.
#[derive(Clone, Debug)]
pub struct Held<B = Vec<f64>> {
    /// U, `d × m` column-major. A fixed walk reports it empty: it ran at
    /// the held set's.
    pub u: B,
    /// K′'s eigenvalues λ, ascending, `m` of them.
    pub lambda: Vec<f64>,
    /// S's eigenvectors V, `d × d` column-major, the dropped first. A
    /// fixed walk reports it empty: it ran at the held set's.
    pub v: B,
    /// S's eigenvalues σ, ascending, `d` of them.
    pub sigma: Vec<f64>,
    /// The read `y`, Srsi's exchange rows after its own.
    pub y: B,
    /// Each tuple's Δ.
    pub delta: B,
    /// `ȳ`, laid as `y`. A fixed walk reports it empty: it ran at the
    /// held set's.
    pub y_bar: B,
    /// `M = Σ_t a_t w_tᵀ`, `m × m` column-major. A fixed walk reports it
    /// empty: it ran at the held set's.
    pub m: B,
    /// `M_Δ = Σ_t Δ_t a_t w_tᵀ`, `m × m` column-major. A fixed walk
    /// reports it empty.
    pub m_delta: B,
    /// The bar on the core orbital energies.
    pub core_bar: Vec<f64>,
    /// The bar on the virtual orbital energies.
    pub virt_bar: Vec<f64>,
    /// Each bra's read `y_{I←J}`, laid as `y`'s own rows, one bra after
    /// another (the module's "PC-QD"); empty with no bra.
    pub ys: B,
    /// Each bra's `ȳ` on `y_{I←J}`, laid as `ys`: `−W̄_IJ w` at an own
    /// walk; empty with no bra, and from a fixed walk, which ran at the
    /// held set's.
    pub ys_bar: B,
    /// A uniform walk's bar on the eigenframe's h′ through its
    /// denominators, `H̄′_KN = −Σ_tλ a_K w_N`, `n × n` row-major (the
    /// module's "The uniform solve backwards"); empty otherwise.
    pub h_frame: Vec<f64>,
}

impl Default for Held {
    fn default() -> Self {
        Self::empty()
    }
}

impl<B: Default> Held<B> {
    /// Every field empty.
    pub(in crate::nevpt2) fn empty() -> Self {
        Self {
            u: B::default(),
            lambda: Vec::new(),
            v: B::default(),
            sigma: Vec::new(),
            y: B::default(),
            delta: B::default(),
            y_bar: B::default(),
            m: B::default(),
            m_delta: B::default(),
            core_bar: Vec::new(),
            virt_bar: Vec::new(),
            ys: B::default(),
            ys_bar: B::default(),
            h_frame: Vec::new(),
        }
    }
}

impl<B: HeldField> Held<B> {
    /// `InvalidConfig` unless every field a fixed walk reads is its
    /// length for `class` over `counts`, and `mats`, the held matrices'
    /// length, [`matrices_len`], or that and `bras` bras'
    /// [`transition_matrices_len`].
    pub(super) fn fits(
        &self,
        class: Class,
        counts: &Counts,
        mats: Option<usize>,
        bras: usize,
        rows_given: bool,
    ) -> Status {
        let (d, extent) = sizes(class, counts);
        // The ket's matrices, or the ket's and every bra's.
        let own = matrices_len(class, counts);
        let mats = mats.map(|l| {
            if l == own + bras * transition_matrices_len(class, counts) {
                own
            } else {
                l
            }
        });
        let m = self.lambda.len();
        // A walk given its rows a batch at a time holds no ȳ.
        let rows = if rows_given {
            0
        } else {
            shares(class) * tuples(class, counts, extent) * m
        };
        let want = [
            ("U", self.u.doubles(), d * m),
            ("V", self.v.doubles(), d * d),
            ("σ", self.sigma.len(), d),
            ("ȳ", self.y_bar.host().len(), rows),
            ("M", self.m.doubles(), m * m),
            ("M_Δ", self.m_delta.doubles(), m * m),
            ("the core bar", self.core_bar.len(), counts.core),
            ("the virtual bar", self.virt_bar.len(), counts.virt),
            (
                "the matrices",
                mats.unwrap_or(0),
                if mats.is_some() {
                    matrices_len(class, counts)
                } else {
                    0
                },
            ),
        ];
        if m == 0 || m > d {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} fixed walk: {m} kept modes of {d}"
            )));
        }
        match want.iter().find(|(_, got, len)| got != len) {
            Some((what, got, len)) => Err(Error::config(format!(
                "nevpt2 PC {class:?} fixed walk: {what} is {got} doubles, not {len}"
            ))),
            None => Ok(()),
        }
    }
}

/// Holds the heap slabs a walk's report keeps its d²-sized fields and its
/// rows on (the module's "The held set's storage").
///
/// They are slabs a step's `mem_budget` made through its `Budget`, each
/// lent whole to one field, the shortest free one that holds it, and back
/// when the field drops. An own walk's report takes four slabs of `d²` and
/// one a row field.
///
/// ```
/// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
/// use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
///
/// let cap = Cap { written: Some(1 << 30), used: 1 << 30, reading: None };
/// let caps = Caps { device: vec![cap], host: cap };
/// let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
/// let budget = ledger.budget("a");
/// let pool = HeldPool::new((0..4).map(|_| budget.heap::<f64>(64)).collect());
/// assert_eq!(pool.free(), 4);
/// ```
#[derive(Clone)]
pub struct HeldPool(Arc<Mutex<Vec<HeapBuf<f64>>>>);

impl HeldPool {
    /// The pool of `slabs`.
    #[must_use]
    pub fn new(slabs: Vec<HeapBuf<f64>>) -> Self {
        Self(Arc::new(Mutex::new(slabs)))
    }

    /// The slabs not lent.
    #[must_use]
    pub fn free(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    /// The shortest free slab that holds `len` doubles, read as its first
    /// `len`, its contents unspecified; none for none; `InvalidConfig`
    /// naming `what` when no free slab holds them.
    fn lend(&self, what: &str, len: usize) -> Result<Pooled> {
        if len == 0 {
            return Ok(Pooled::default());
        }
        let slab = {
            let mut free = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let at = free
                .iter()
                .enumerate()
                .filter(|(_, s)| s.len() >= len)
                .min_by_key(|(_, s)| s.len())
                .map(|(k, _)| k)
                .ok_or_else(|| {
                    Error::config(format!(
                        "nevpt2 PC report: no free slab of the pool holds {what}'s {len} doubles"
                    ))
                })?;
            free.swap_remove(at)
        };
        Ok(Pooled {
            slab: Some(slab),
            len,
            home: Some(self.clone()),
        })
    }
}

/// A field of a pooled report: a [`HeldPool`]'s slab, read as its first
/// `len` doubles, back in the pool when it drops.
#[derive(Default)]
pub struct Pooled {
    slab: Option<HeapBuf<f64>>,
    len: usize,
    home: Option<HeldPool>,
}

impl std::fmt::Debug for HeldPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeldPool {{ free: {} }}", self.free())
    }
}

impl std::fmt::Debug for Pooled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Deref for Pooled {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        self.slab.as_ref().map_or(&[], |s| &s[..self.len])
    }
}

impl DerefMut for Pooled {
    fn deref_mut(&mut self) -> &mut [f64] {
        let len = self.len;
        self.slab.as_mut().map_or(&mut [], |s| &mut s[..len])
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        if let (Some(slab), Some(home)) = (self.slab.take(), &self.home) {
            // The pool's `Vec` kept its capacity when the slab was taken,
            // so the push allocates nothing.
            home.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(slab);
        }
    }
}

/// Says where a held set's d²-sized fields, U, V, M and M_Δ, are read from
/// (the module's "The held set's storage").
///
/// It is the host, a `Vec` or a [`Pooled`], put through the walk's host
/// end, or the device, a [`Part`] of the caller's scratch, copied on the
/// device.
pub trait HeldField {
    /// The doubles it holds.
    fn doubles(&self) -> usize;

    /// Its doubles on the host, which a walk reads its held rows from
    /// when given no batch hooks: a device field's none.
    fn host(&self) -> &[f64];

    /// It into the head of `dst`, a host field through `host`, the walk's
    /// host end, which holds `dst`.
    ///
    /// # Errors
    /// The copy's failure.
    ///
    /// # Panics
    /// If `host` is not home (an earlier read failed and took it), or a
    /// host field's `dst` is longer than the host end.
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status;

    /// `len` doubles of the heap kind beside a held set of this storage,
    /// for the rows a Hessian-vector product carries from one fixed walk
    /// to the next ([`crate::nevpt2::pc_hvp`], "What it holds"): a [`Pooled`]'s
    /// a free slab of its pool, its contents unspecified; `None` of any
    /// other storage, whose caller holds them itself.
    ///
    /// # Errors
    /// `InvalidConfig` when no free slab of the pool holds `len` doubles.
    fn lend(&self, len: usize) -> Result<Option<Pooled>> {
        let _ = len;
        Ok(None)
    }
}

/// `from` into the head of `dst` through the host end `host`.
#[track_caller]
fn put_host<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    from: &[f64],
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut end = fb_mcscf::home(host, "nevpt2 PC's");
    let len = dst.len().min(from.len());
    end[..len].copy_from_slice(&from[..len]);
    *host = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(dst, 0, len), end)?
    )?);
    Ok(())
}

impl HeldField for Vec<f64> {
    fn doubles(&self) -> usize {
        self.as_slice().len()
    }

    fn host(&self) -> &[f64] {
        self
    }

    #[track_caller]
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        put_host(self, gpu, host, dst)
    }
}

impl HeldField for Pooled {
    fn doubles(&self) -> usize {
        self.deref().len()
    }

    fn host(&self) -> &[f64] {
        self
    }

    fn lend(&self, len: usize) -> Result<Option<Pooled>> {
        self.home
            .as_ref()
            .map(|pool| pool.lend("a Hessian-vector product's rows", len))
            .transpose()
    }

    #[track_caller]
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        put_host(self, gpu, host, dst)
    }
}

impl HeldField for Part<'_, f64> {
    fn doubles(&self) -> usize {
        DeviceSlice::len(self)
    }

    fn host(&self) -> &[f64] {
        &[]
    }

    #[track_caller]
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        _: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let len = dst.len().min(DeviceSlice::len(self));
        gpu.stream()
            .copy_device(&mut part_mut(dst, 0, len), &part(self, 0, len))
    }
}

/// Where a walk's report goes: `false` none, `true` a `Vec` each field,
/// a [`HeldPool`] its d²-sized fields and its rows on the pool's slabs.
pub(in crate::nevpt2) trait Report {
    /// The storage of U, V, M, M_Δ and the rows.
    type Buf: DerefMut<Target = [f64]> + Default;
    /// Whether the walk reports.
    fn on(&self) -> bool;
    /// `len` zeros, the field `what`, held.
    fn lend(&self, what: &str, len: usize) -> Result<Self::Buf>;
    /// `from`, the field `what`, held.
    fn hold(&self, what: &str, from: &[f64]) -> Result<Self::Buf> {
        let mut held = self.lend(what, from.len())?;
        held.copy_from_slice(from);
        Ok(held)
    }
}

/// A fixed walk's rows a batch at a time, in place of its held set's `ȳ`
/// and its report's y (the module's "The fixed walk"): the walk asks for
/// each batch's `ȳ` before it walks the batch back, and hands over what
/// the batch read, so no row-long copy is formed on either side. A batch
/// is the tuples `ts`, a run of [`crate::nevpt2::pc`]'s tuple order on whole
/// extent rows, so Sijr's partner rows and Srsi's exchange rows are in
/// it; its rows are laid as [`Held`]'s, `ts.len() · m` a share or a bra,
/// `m` the held set's kept count.
pub(in crate::nevpt2) trait Rows<H> {
    /// The batch's `ȳ`, share by share, into `y_bar`, and each bra's,
    /// bra by bra, into `ys_bar`.
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]);

    /// What the batch read: its y share by share, each bra's `y_{I←J}`
    /// and each tuple's Δ.
    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], delta: &[f64]);

    /// The same y and each bra's on the device, `y` and `ys`, the walk's
    /// host end `host` free to use; nothing by default.
    ///
    /// # Errors
    /// A copy's or a gemm's failure.
    fn on_device(
        &mut self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        ts: Range<usize>,
        (y, ys): (Part<'_, f64>, Part<'_, f64>),
    ) -> Status {
        let _ = (gpu, host, ts, y, ys);
        Ok(())
    }
}

impl Report for bool {
    type Buf = Vec<f64>;

    fn on(&self) -> bool {
        *self
    }

    #[expect(
        clippy::disallowed_macros,
        reason = "the Vec report of the layer's own callers; a step's report is a HeldPool's"
    )]
    fn lend(&self, _: &str, len: usize) -> Result<Vec<f64>> {
        Ok(vec![0.0; len])
    }

    fn hold(&self, _: &str, from: &[f64]) -> Result<Vec<f64>> {
        Ok(from.to_vec())
    }
}

impl Report for &HeldPool {
    type Buf = Pooled;

    fn on(&self) -> bool {
        true
    }

    fn lend(&self, what: &str, len: usize) -> Result<Pooled> {
        let mut held = HeldPool::lend(self, what, len)?;
        held.fill(0.0);
        Ok(held)
    }
}

impl Report for Option<&HeldPool> {
    type Buf = Pooled;

    fn on(&self) -> bool {
        self.is_some()
    }

    fn lend(&self, what: &str, len: usize) -> Result<Pooled> {
        match self {
            Some(pool) => <&HeldPool as Report>::lend(pool, what, len),
            None => Ok(Pooled::default()),
        }
    }
}

/// The doubles of a class's S, K and S₁ held one after another: `d²`
/// each of S and K, symmetrized, then S₁, row-major `d × n1`; none for
/// Sijrs.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::matrices_len;
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(matrices_len(Class::Sijr, &counts), 2 * 9);
/// assert_eq!(matrices_len(Class::Sr, &counts), 2 * 27 * 27 + 27 * 3);
/// ```
#[must_use]
pub fn matrices_len(class: Class, counts: &Counts) -> usize {
    let d = sizes(class, counts).0;
    2 * d * d + d * n1(class, counts.act)
}

/// Returns the doubles of one bra's transition metrics a walk with bras
/// keeps after the ket's [`matrices_len`]: S^(J,I), `d²` unsymmetrized,
/// then S₁^(J,I), row-major `d × n1`; none for Sijrs.
///
/// A walk at the base inputs reads them as it reads the ket's: a build's
/// atomics differ by their rounding, which the solve amplifies by 1 /
/// kept.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{matrices_len, transition_matrices_len};
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(transition_matrices_len(Class::Sijr, &counts), 9);
/// assert_eq!(matrices_len(Class::Sr, &counts) - transition_matrices_len(Class::Sr, &counts), 27 * 27);
/// ```
#[must_use]
pub fn transition_matrices_len(class: Class, counts: &Counts) -> usize {
    let d = sizes(class, counts).0;
    d * d + d * n1(class, counts.act)
}
