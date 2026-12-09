//! The packed order of a CASSCF's non-redundant orbital pairs, the order
//! the orbital gradient, the Hessian's products and the optimiser's step
//! share (the packed order of
//! `cpp-final:src/response/README.md`), and the two maps between it and the full `nmo × nmo`
//! column-major matrix on the device.
//!
//! The orbitals are the core `[0, ncore)`, the active space
//! `[ncore, nocc)`, `nocc = ncore + ncas`, then the virtuals. A rotation
//! is `C exp(κ)` with κ real antisymmetric, and only the pairs that change
//! the energy are kept: **core–active, core–virtual and active–virtual**;
//! rotations within one space are redundant for a CASSCF. The pairs are
//! `x_pq`, **p > q**, with `κ_pq = x_pq` and `κ_qp = −x_pq`, packed
//! **column by column of κ's lower triangle**, q outer and p ascending
//! within a column:
//!
//! ```text
//! q core,   p in [ncore, nmo):  q (nmo − ncore) + (p − ncore)
//! q active, p in [nocc, nmo):   ncore (nmo − ncore) + (q − ncore)(nmo − nocc) + (p − nocc)
//! ```
//!
//! So the packed vector is two column-major blocks of the full matrix,
//! rows `[ncore, nmo)` of columns `[0, ncore)` and rows `[nocc, nmo)` of
//! columns `[ncore, nocc)`, and a pack or an unpack is one 2D copy a
//! block, a BLAS `geam` at β = 0 across the two leading dimensions, with
//! no gather kernel. It is PySCF's `uniq_var_indices` mask read in
//! column-major order, where PySCF's own packing reads it row-major: a
//! comparison with PySCF matches pairs by (p, q), not by position
//! ([`Pairs::position`]).
//!
//! | C++ (`cpp-final:src/response/orbital_pairs`) | Rust |
//! |---|---|
//! | `check_orbital_pairs`'s `InvalidConfig` | [`Pairs::new`] |
//! | `pack_orbital_pairs` | [`Pairs::pack`] |
//! | `unpack_orbital_pairs` | [`Pairs::unpack`] |

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut};

use crate::OP_N;
use crate::OP_T;

/// The three spaces of a CASSCF's orbitals, and the packed order of their
/// non-redundant pairs (the module's doc).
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
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pairs {
    nmo: usize,
    ncore: usize,
    ncas: usize,
}

impl Pairs {
    /// The pairs of `nmo` orbitals, the first `ncore` core and the next
    /// `ncas` active.
    ///
    /// # Errors
    /// `InvalidConfig` when `ncore + ncas` exceeds `nmo`; `Unsupported`
    /// for an `nmo²` past the BLAS's `i32`.
    pub fn new(nmo: usize, ncore: usize, ncas: usize) -> Result<Pairs> {
        if ncore.checked_add(ncas).is_none_or(|nocc| nocc > nmo) {
            return Err(Error::config(format!(
                "mcscf: {ncore} core and {ncas} active orbitals exceed the {nmo} orbitals"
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
        Ok(Pairs { nmo, ncore, ncas })
    }

    /// The number of pairs, `ncore (nmo − ncore) + ncas (nmo − nocc)`: the
    /// packed vector's length.
    #[must_use]
    pub fn count(&self) -> usize {
        self.blocks().iter().map(|b| b.rows * b.cols).sum()
    }

    /// The packed position of the pair `(p, q)`, `p > q` (the module's
    /// formula); `None` for a pair within one space, for `p ≤ q` and for
    /// an orbital past `nmo`.
    #[must_use]
    pub fn position(&self, p: usize, q: usize) -> Option<usize> {
        self.blocks().into_iter().find_map(|b| {
            let (i, j) = (p.checked_sub(b.row)?, q.checked_sub(b.col)?);
            (i < b.rows && j < b.cols).then_some(b.at + i + b.rows * j)
        })
    }

    /// The pairs of the `nmo × nmo` column-major device matrix `full` into
    /// the device vector `packed`, in the packed order: one `geam` a block
    /// on `gpu`'s stream, not synchronized. Only the lower blocks of `full`
    /// are read, so it need not be antisymmetric.
    ///
    /// # Errors
    /// The library's refusal of a `geam`.
    #[debug_requires(le!(self.nmo * self.nmo, full.len()), "full holds the nmo × nmo matrix")]
    #[debug_requires(le!(self.count(), packed.len()), "packed holds the pairs")]
    pub fn pack(
        &self,
        gpu: &GpuResources,
        full: &impl DeviceSlice<f64>,
        packed: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.nmo as i32;
        for b in self.blocks().into_iter().filter(|b| b.rows * b.cols > 0) {
            let (rows, cols) = (b.rows as i32, b.cols as i32);
            let from = b.row + self.nmo * b.col;
            let lower = part(full, from, full.len() - from);
            let mut to = part_mut(packed, b.at, b.rows * b.cols);
            gpu.geam(
                OP_N, OP_N, rows, cols, 1.0, &lower, n, 0.0, &lower, n, &mut to, rows,
            )?;
        }
        Ok(())
    }

    /// The antisymmetric κ of the device vector `packed` into the
    /// `nmo × nmo` column-major device matrix `kappa`: `κ_pq = x_pq` and
    /// `κ_qp = −x_pq` for each pair, every other element 0. A zero and two
    /// `geam`s a block, the lower block copied and the upper written as its
    /// negated transpose, both from `packed`, on `gpu`'s stream, not
    /// synchronized.
    ///
    /// # Errors
    /// The failure of the zero's enqueue, or the library's refusal of a
    /// `geam`.
    #[debug_requires(le!(self.count(), packed.len()), "packed holds the pairs")]
    #[debug_requires(le!(self.nmo * self.nmo, kappa.len()), "kappa holds the nmo × nmo matrix")]
    pub fn unpack(
        &self,
        gpu: &GpuResources,
        packed: &impl DeviceSlice<f64>,
        kappa: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.nmo as i32;
        let mut square = part_mut(kappa, 0, self.nmo * self.nmo);
        gpu.stream().zero(&mut square)?;
        for b in self.blocks().into_iter().filter(|b| b.rows * b.cols > 0) {
            let (rows, cols) = (b.rows as i32, b.cols as i32);
            let x = part(packed, b.at, b.rows * b.cols);
            // κ_pq = x_pq: rows [row, row + rows) of columns [col, col + cols).
            let at = b.row + self.nmo * b.col;
            let len = square.len() - at;
            let mut lower = part_mut(&mut square, at, len);
            gpu.geam(
                OP_N, OP_N, rows, cols, 1.0, &x, rows, 0.0, &x, rows, &mut lower, n,
            )?;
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

    /// The packed order's two blocks of the full matrix: the core columns'
    /// active and virtual rows, then the active columns' virtual rows.
    fn blocks(&self) -> [Block; 2] {
        let nocc = self.ncore + self.ncas;
        let core = Block {
            row: self.ncore,
            rows: self.nmo - self.ncore,
            col: 0,
            cols: self.ncore,
            at: 0,
        };
        let active = Block {
            row: nocc,
            rows: self.nmo - nocc,
            col: self.ncore,
            cols: self.ncas,
            at: core.rows * core.cols,
        };
        [core, active]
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
