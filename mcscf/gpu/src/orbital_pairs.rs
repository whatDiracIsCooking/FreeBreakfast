//! Holds the packed order of a CASSCF's or a RASSCF's non-redundant orbital
//! pairs, and the two maps between it and the full `nmo × nmo` column-major
//! matrix on the device.
//!
//! The order is the one the orbital gradient, the Hessian's products and the
//! optimiser's step share (the packed order of
//! `cpp-final:src/response/README.md`, extended to active subspaces in
//! `docs/rasscf.md`, "The pairs"). The port of
//! `cpp-final:src/response/orbital_pairs`.
//!
//! The orbitals are the core `[0, ncore)`, the active orbitals
//! `[ncore, nocc)`, `nocc = ncore + ncas`, split in order into one to three
//! active subspaces (one for a CASSCF; RAS1, RAS2 and RAS3 for a RASSCF),
//! then the virtuals: the **spaces** are the core, each active subspace and
//! the virtuals. A rotation is `C exp(κ)` with κ real antisymmetric, and
//! only the pairs that change the energy are kept: a rotation within one
//! space is redundant, and one across two spaces is not. The pairs are
//! `x_pq`, **p > q**, with `κ_pq = x_pq` and `κ_qp = −x_pq`; **for q in a
//! space, p runs over every orbital of the later spaces**, packed column
//! by column of κ's lower triangle, q outer and p ascending within a
//! column. For q in a space `[s, t)` that is not the virtuals, at the
//! offset `at(s)` of the pairs of the spaces before it,
//!
//! ```text
//! x_pq, p in [t, nmo):  at(s) + (q − s)(nmo − t) + (p − t)
//! ```
//!
//! So the packed vector is one column-major block of the full matrix a
//! space, rows `[t, nmo)` of columns `[s, t)`, and a pack or an unpack is
//! one 2D copy a non-empty space across the two leading dimensions
//! ([`Stream::copy_2d`](fb_core_gpu::device::Stream::copy_2d)), with no
//! gather kernel; an unpack also writes each block's negated transpose.
//! One active subspace is the CASSCF's two blocks, core–active and
//! core–virtual, then active–virtual:
//!
//! ```text
//! q core,   p in [ncore, nmo):  q (nmo − ncore) + (p − ncore)
//! q active, p in [nocc, nmo):   ncore (nmo − ncore) + (q − ncore)(nmo − nocc) + (p − nocc)
//! ```
//!
//! **A held RAS1** ([`Pairs::holding_ras1`]; `docs/rasscf.md`, "The
//! pairs") leaves out every pair with an orbital of the first active
//! subspace: its own block, and its rows of the core's, which then start
//! past it. Nothing else of the order changes.
//!
//! It is PySCF's `uniq_var_indices` mask read in column-major order, where
//! PySCF's own packing reads it row-major: a comparison with PySCF matches
//! pairs by (p, q), not by position ([`Pairs::position`]).

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut};

use crate::OP_T;
use crate::as_i32;

/// The spaces of a CASSCF's or a RASSCF's orbitals, and the packed order
/// of their non-redundant pairs (the module's doc).
///
/// ```
/// use fb_mcscf::orbital_pairs::Pairs;
///
/// // 2 core, 3 active and 4 virtual orbitals: 2 · 7 + 3 · 4 pairs.
/// let pairs = Pairs::new(9, 2, 3).unwrap();
/// assert_eq!(pairs.count(), 26);
/// assert_eq!(pairs.position(2, 0), Some(0)); // the first core column's first row
/// assert_eq!(pairs.position(5, 2), Some(14)); // the first active column's
/// assert_eq!(pairs.position(3, 2), None); // active–active is redundant
///
/// // The same active orbitals as RAS1 [2, 3) and RAS2 [3, 5): the RAS1
/// // column gains the RAS2 rows 3 and 4.
/// let ras = Pairs::with_subspaces(9, 2, &[1, 2]).unwrap();
/// assert_eq!(ras.count(), 26 + 2);
/// assert_eq!(ras.position(3, 2), Some(14));
/// assert_eq!(ras.position(5, 2), Some(16));
/// assert_eq!(ras.position(4, 3), None); // within RAS2
///
/// // RAS1 held: the core's 2 · 6 rows past it, and RAS2's 2 · 4.
/// let held = ras.holding_ras1();
/// assert_eq!(held.count(), 12 + 8);
/// assert_eq!((held.position(2, 0), held.position(5, 2)), (None, None));
/// assert_eq!(held.position(3, 0), Some(0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pairs {
    nmo: usize,
    ncore: usize,
    /// The active subspaces' sizes in order, trailing ones 0.
    active: [usize; MAX_SUBSPACES],
    /// Whether the first active subspace's pairs are left out.
    holds_ras1: bool,
}

/// The most active subspaces: RAS1, RAS2 and RAS3 (`docs/rasscf.md`, "Out
/// of scope": no more than three subspaces).
const MAX_SUBSPACES: usize = 3;

impl Pairs {
    /// The pairs of `nmo` orbitals, the first `ncore` core and the next
    /// `ncas` active, one active subspace.
    ///
    /// # Errors
    /// `InvalidConfig` when `ncore + ncas` exceeds `nmo`; `Unsupported`
    /// for an `nmo²` past the BLAS's `i32`.
    pub fn new(nmo: usize, ncore: usize, ncas: usize) -> Result<Pairs> {
        Pairs::with_subspaces(nmo, ncore, &[ncas])
    }

    /// The pairs of `nmo` orbitals, the first `ncore` core and the next
    /// `active.iter().sum()` active, split in order into the subspaces of
    /// `active`'s sizes, any of them empty (a `fb_mcscf::ras::Spec`'s
    /// `ras()`). `&[ncas]` is [`Pairs::new`].
    ///
    /// # Errors
    /// `InvalidConfig` when the core and active orbitals exceed `nmo`;
    /// `Unsupported` for more than three subspaces, or an `nmo²` past the
    /// BLAS's `i32`.
    pub fn with_subspaces(nmo: usize, ncore: usize, active: &[usize]) -> Result<Pairs> {
        if active.len() > MAX_SUBSPACES {
            return Err(Error::unsupported(format!(
                "mcscf: {} active subspaces {active:?}, past RAS1, RAS2 and RAS3",
                active.len()
            )));
        }
        if active
            .iter()
            .try_fold(ncore, |n, &a| n.checked_add(a))
            .is_none_or(|nocc| nocc > nmo)
        {
            return Err(Error::config(format!(
                "mcscf: {ncore} core and {active:?} active orbitals exceed the {nmo} orbitals"
            )));
        }
        if nmo
            .checked_mul(nmo)
            .and_then(|n2| i32::try_from(n2).ok())
            .is_none()
        {
            return Err(Error::unsupported(format!(
                "mcscf: the {nmo} × {nmo} orbital matrix is past the BLAS's i32"
            )));
        }
        let mut sizes = [0; MAX_SUBSPACES];
        sizes[..active.len()].copy_from_slice(active);
        Ok(Pairs {
            nmo,
            ncore,
            active: sizes,
            holds_ras1: false,
        })
    }

    /// These pairs less every one with an orbital of the first active
    /// subspace, RAS1, which no rotation over the pairs left moves (the
    /// module's doc).
    #[must_use]
    pub fn holding_ras1(self) -> Pairs {
        Pairs {
            holds_ras1: true,
            ..self
        }
    }

    /// The orbitals, `nmo`.
    #[must_use]
    pub fn nmo(&self) -> usize {
        self.nmo
    }

    /// The core orbitals.
    #[must_use]
    pub fn ncore(&self) -> usize {
        self.ncore
    }

    /// The active orbitals, every subspace's.
    #[must_use]
    pub fn nact(&self) -> usize {
        self.active.iter().sum()
    }

    /// The active subspaces' sizes in order, trailing ones 0.
    pub(crate) fn active(&self) -> [usize; MAX_SUBSPACES] {
        self.active
    }

    /// Whether RAS1 is held ([`Pairs::holding_ras1`]).
    pub(crate) fn holds_ras1(&self) -> bool {
        self.holds_ras1
    }

    /// Whether a pair is across two active subspaces.
    pub(crate) fn crosses_subspaces(&self) -> bool {
        let nocc = self.ncore + self.nact();
        (self.blocks().iter().skip(1)).any(|b| b.cols > 0 && b.row < nocc)
    }

    /// The number of pairs, the sum over the spaces `[s, t)` of
    /// `(t − s)(nmo − t)`: the packed vector's length. One subspace's is
    /// `ncore (nmo − ncore) + ncas (nmo − nocc)`. RAS1 held, its term and
    /// its `ncore n1` rows of the core's are not in it.
    #[must_use]
    pub fn count(&self) -> usize {
        self.blocks().iter().map(|b| b.rows * b.cols).sum()
    }

    /// The packed position of the pair `(p, q)`, `p > q` (the module's
    /// formula); `None` for a pair within one space, an active subspace
    /// among them, for one of a held RAS1, for `p ≤ q` and for an orbital past `nmo`.
    #[must_use]
    pub fn position(&self, p: usize, q: usize) -> Option<usize> {
        self.blocks().into_iter().find_map(|b| {
            let (i, j) = (p.checked_sub(b.row)?, q.checked_sub(b.col)?);
            (i < b.rows && j < b.cols).then_some(b.at + i + b.rows * j)
        })
    }

    /// The pairs of the `nmo × nmo` column-major device matrix `full` into
    /// the device vector `packed`, in the packed order: one 2D copy a block
    /// on `gpu`'s stream, not synchronized. Only the lower blocks of `full`
    /// are read, so it need not be antisymmetric.
    ///
    /// # Errors
    /// The failure of a copy's enqueue.
    #[debug_requires(le!(self.nmo * self.nmo, full.len()), "full holds the nmo × nmo matrix")]
    #[debug_requires(le!(self.count(), packed.len()), "packed holds the pairs")]
    pub fn pack(
        &self,
        gpu: &GpuResources,
        full: &impl DeviceSlice<f64>,
        packed: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = as_i32(self.nmo)?;
        for b in self.blocks().into_iter().filter(|b| b.rows * b.cols > 0) {
            let (rows, cols) = (as_i32(b.rows)?, as_i32(b.cols)?);
            let from = b.row + self.nmo * b.col;
            let lower = part(full, from, full.len() - from);
            let mut to = part_mut(packed, b.at, b.rows * b.cols);
            gpu.stream().copy_2d(&mut to, rows, &lower, n, rows, cols)?;
        }
        Ok(())
    }

    /// The antisymmetric κ of the device vector `packed` into the
    /// `nmo × nmo` column-major device matrix `kappa`: `κ_pq = x_pq` and
    /// `κ_qp = −x_pq` for each pair, every other element 0. A zero, then a
    /// block's lower part by a 2D copy and its upper written as its negated
    /// transpose by a `geam`, both from `packed`, on `gpu`'s stream, not
    /// synchronized.
    ///
    /// # Errors
    /// The failure of the zero's or a copy's enqueue, or the library's
    /// refusal of a `geam`.
    #[debug_requires(le!(self.count(), packed.len()), "packed holds the pairs")]
    #[debug_requires(le!(self.nmo * self.nmo, kappa.len()), "kappa holds the nmo × nmo matrix")]
    pub fn unpack(
        &self,
        gpu: &GpuResources,
        packed: &impl DeviceSlice<f64>,
        kappa: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = as_i32(self.nmo)?;
        let mut square = part_mut(kappa, 0, self.nmo * self.nmo);
        gpu.stream().zero(&mut square)?;
        for b in self.blocks().into_iter().filter(|b| b.rows * b.cols > 0) {
            let (rows, cols) = (as_i32(b.rows)?, as_i32(b.cols)?);
            let x = part(packed, b.at, b.rows * b.cols);
            // κ_pq = x_pq: rows [row, row + rows) of columns [col, col + cols).
            let at = b.row + self.nmo * b.col;
            let len = square.len() - at;
            let mut lower = part_mut(&mut square, at, len);
            gpu.stream().copy_2d(&mut lower, n, &x, rows, rows, cols)?;
            // κ_qp = −x_pq: rows [col, col + cols) of columns [row, row + rows).
            let at = b.col + self.nmo * b.row;
            let len = square.len() - at;
            let mut upper = part_mut(&mut square, at, len);
            gpu.geam(
                OP_T, OP_T, cols, rows, -1.0, &x, rows, 0.0, &x, rows, &mut upper, n,
            )?;
        }
        Ok(())
    }

    /// The packed order's blocks of the full matrix, a space each but the
    /// virtuals: the core columns' rows past the core, then each active
    /// subspace's columns' rows past it; an empty space's block is empty,
    /// and so is a held RAS1's, whose rows the core's start past.
    fn blocks(&self) -> [Block; 1 + MAX_SUBSPACES] {
        let mut blocks = [Block {
            row: 0,
            rows: 0,
            col: 0,
            cols: 0,
            at: 0,
        }; 1 + MAX_SUBSPACES];
        let (mut col, mut at) = (0, 0);
        for (space, (b, size)) in blocks
            .iter_mut()
            .zip([self.ncore].iter().chain(&self.active))
            .enumerate()
        {
            let end = col + size;
            // A held RAS1: past its rows in the core's block, no column in
            // its own.
            let (row, cols) = match (self.holds_ras1, space) {
                (true, 0) => (end + self.active[0], *size),
                (true, 1) => (end, 0),
                _ => (end, *size),
            };
            *b = Block {
                row,
                rows: self.nmo - row,
                col,
                cols,
                at,
            };
            (col, at) = (end, at + b.rows * b.cols);
        }
        blocks
    }
}

/// One block of the packed order: rows `[row, row + rows)` of columns
/// `[col, col + cols)` of the full matrix, column-major from packed
/// position `at`.
#[derive(Clone, Copy)]
struct Block {
    row: usize,
    rows: usize,
    col: usize,
    cols: usize,
    at: usize,
}
