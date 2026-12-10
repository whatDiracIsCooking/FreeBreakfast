//! The packed order of a CASSCF's or a RASSCF's non-redundant orbital
//! pairs, the order the orbital gradient, the Hessian's products and the
//! optimiser's step share (the packed order of
//! `cpp-final:src/response/README.md`, extended to active subspaces in
//! `docs/rasscf.md`, "The pairs"), and the two maps between it and the full
//! `nmo × nmo` column-major matrix on the device.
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
//! one 2D copy a non-empty space, a BLAS `geam` at β = 0 across the two
//! leading dimensions, with no gather kernel. One active subspace is the
//! CASSCF's two blocks, core–active and core–virtual, then
//! active–virtual:
//!
//! ```text
//! q core,   p in [ncore, nmo):  q (nmo − ncore) + (p − ncore)
//! q active, p in [nocc, nmo):   ncore (nmo − ncore) + (q − ncore)(nmo − nocc) + (p − nocc)
//! ```
//!
//! It is PySCF's `uniq_var_indices` mask read in column-major order, where
//! PySCF's own packing reads it row-major: a comparison with PySCF matches
//! pairs by (p, q), not by position ([`Pairs::position`]).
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
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pairs {
    nmo: usize,
    ncore: usize,
    /// The active subspaces' sizes in order, trailing ones 0.
    active: [usize; MAX_SUBSPACES],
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
        })
    }

    /// The number of pairs, the sum over the spaces `[s, t)` of
    /// `(t − s)(nmo − t)`: the packed vector's length. One subspace's is
    /// `ncore (nmo − ncore) + ncas (nmo − nocc)`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.blocks().iter().map(|b| b.rows * b.cols).sum()
    }

    /// The packed position of the pair `(p, q)`, `p > q` (the module's
    /// formula); `None` for a pair within one space, an active subspace
    /// among them, for `p ≤ q` and for an orbital past `nmo`.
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

    /// The packed order's blocks of the full matrix, a space each but the
    /// virtuals: the core columns' rows past the core, then each active
    /// subspace's columns' rows past it; an empty space's block is empty.
    fn blocks(&self) -> [Block; 1 + MAX_SUBSPACES] {
        let mut blocks = [Block {
            row: 0,
            rows: 0,
            col: 0,
            cols: 0,
            at: 0,
        }; 1 + MAX_SUBSPACES];
        let (mut col, mut at) = (0, 0);
        for (b, cols) in blocks
            .iter_mut()
            .zip([self.ncore].iter().chain(&self.active))
        {
            let row = col + cols;
            *b = Block {
                row,
                rows: self.nmo - row,
                col,
                cols: *cols,
                at,
            };
            (col, at) = (row, at + b.rows * b.cols);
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
