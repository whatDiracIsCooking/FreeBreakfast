//! The MO store: the fitted tensor B carried to the SCF's orbitals by
//! blocks, `(ij|Q)`, `(ai|Q)` and `(ab|Q)`, built by
//! [`EriManager::mo_store`] into a caller's host slabs beside AO B, which
//! it leaves as it is (`docs/memory.md`, "The MO store"). Each block is a
//! run of [`EriManager::transform`]s over a chunk of left orbitals at a
//! time, scattered from the transform's aux-fastest slab into the store's
//! rows.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;

use super::{EriDims, EriManager};
use fb_core::primitives::{lower_index, triangle_len};

/// The block a transform of the build fills.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Block {
    /// `(ij|Q)`, the occupied triangle.
    OccOcc,
    /// `(ai|Q)`, every virtual against every occupied orbital.
    VirOcc,
    /// `(ab|Q)`, the virtual triangle.
    VirVir,
}

/// One transform of the build: its block, and its left and right runs of
/// orbitals, each a range of the block's own index (`0..n_occ` or
/// `0..n_vir`). A triangle's right run is `0..left.end`, every column a
/// left orbital's packed row reads; the vir-occ block's left run is
/// occupied and its right run every virtual.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Call {
    block: Block,
    left: Range<usize>,
    right: Range<usize>,
}

/// `n (n + 1) / 2`, a triangle's pairs; `None` past a `usize`.
fn triangle(n: usize) -> Option<usize> {
    n.checked_mul(n + 1).map(|t| t / 2)
}

/// The build's transforms at a chunk of `cols` columns of `n_aux` doubles
/// (`chunk / n_aux`) for `n_occ` occupied and `n_vir` virtual orbitals,
/// in the order they run: the occupied triangle, the vir-occ block, the
/// virtual triangle. Each holds as many left orbitals as its slab, `left ×
/// right` columns, fits in the chunk, at least one: a chunk of `max(n_occ,
/// n_vir)` columns holds one left orbital against any right run.
fn calls(cols: usize, (n_occ, n_vir): (usize, usize)) -> Vec<Call> {
    let mut calls = Vec::new();
    triangle_calls(&mut calls, Block::OccOcc, n_occ, cols);
    // Not `budget::rows_under`: with no virtuals this takes `cols`, not `n_occ`.
    let k = (cols / n_vir.max(1)).clamp(1, n_occ.max(1));
    let mut i0 = 0;
    while i0 < n_occ {
        let i1 = (i0 + k).min(n_occ);
        calls.push(Call {
            block: Block::VirOcc,
            left: i0..i1,
            right: 0..n_vir,
        });
        i0 = i1;
    }
    triangle_calls(&mut calls, Block::VirVir, n_vir, cols);
    calls
}

/// A triangle's transforms over `n` orbitals into `calls`: left orbitals
/// `p0..p0 + k` against `0..p0 + k`, the most k whose `k (p0 + k)`
/// columns the chunk's `cols` hold, at least one.
fn triangle_calls(calls: &mut Vec<Call>, block: Block, n: usize, cols: usize) {
    let mut p0 = 0;
    while p0 < n {
        let mut k = 1;
        while p0 + k < n && (k + 1) * (p0 + k + 1) <= cols {
            k += 1;
        }
        calls.push(Call {
            block,
            left: p0..p0 + k,
            right: 0..p0 + k,
        });
        p0 += k;
    }
}

/// Copy a transform's slab, column `c` of `n_aux` doubles at `c n_aux`,
/// into rows of `width` doubles of `dst`, column `c` to `dst_col(c)` of
/// every row, for the `n_cols` columns `dst_col` names (`None` skips
/// one): a transpose, a tile of columns at a time, so each row's writes
/// meet and each column's reads run on.
fn scatter(
    src: &[f64],
    n_aux: usize,
    n_cols: usize,
    dst_col: impl Fn(usize) -> Option<usize>,
    (dst, width): (&mut [f64], usize),
) {
    const TILE: usize = 16;
    let mut tile = [(0, 0); TILE];
    let mut c0 = 0;
    while c0 < n_cols {
        let mut len = 0;
        for c in c0..(c0 + TILE).min(n_cols) {
            if let Some(d) = dst_col(c) {
                tile[len] = (c * n_aux, d);
                len += 1;
            }
        }
        for (q, row) in dst.chunks_exact_mut(width).enumerate().take(n_aux) {
            for &(from, to) in &tile[..len] {
                row[to] = src[from + q];
            }
        }
        c0 += TILE;
    }
}

impl EriManager {
    /// The MO store's lengths in doubles at `n_aux` aux functions and
    /// `(n_occ, n_vir)` orbitals, `[oo, vo, vv, chunk]`: the three blocks,
    /// `n_aux n_occ (n_occ + 1) / 2`, `n_aux n_vir n_occ` and
    /// `n_aux n_vir (n_vir + 1) / 2`, and the chunk [`Self::mo_store`]
    /// stages a run of left orbitals' transform in, an eighth of the
    /// three summed and never under one left orbital against the widest
    /// right run, `n_aux max(n_occ, n_vir)`. `None` past a `usize`.
    ///
    /// ```
    /// use fb_integrals::df_eri::EriManager;
    ///
    /// let [oo, vo, vv, chunk] = EriManager::mo_store_lens(116, (5, 19)).unwrap();
    /// assert_eq!((oo, vo, vv), (116 * 15, 116 * 95, 116 * 190));
    /// assert_eq!(chunk, (oo + vo + vv) / 8, "an eighth of the store");
    /// // One orbital, one virtual: the least, a left orbital against a run.
    /// assert_eq!(EriManager::mo_store_lens(116, (1, 1)).unwrap()[3], 116);
    /// ```
    #[must_use]
    pub fn mo_store_lens(n_aux: usize, (n_occ, n_vir): (usize, usize)) -> Option<[usize; 4]> {
        let oo = triangle(n_occ)?.checked_mul(n_aux)?;
        let vo = n_vir.checked_mul(n_occ)?.checked_mul(n_aux)?;
        let vv = triangle(n_vir)?.checked_mul(n_aux)?;
        let least = n_occ.max(n_vir).checked_mul(n_aux)?;
        let sum = oo.checked_add(vo)?.checked_add(vv)?;
        Some([oo, vo, vv, sum.div_ceil(8).max(least)])
    }

    /// The `(device, pinned)` bytes of the ERI buffer and its staging
    /// [`Self::mo_store`] takes at aux batches of one row: the largest of
    /// its transforms' ([`Self::transform_least`]) at the chunk
    /// [`Self::mo_store_lens`] gives.
    #[must_use]
    pub fn mo_store_least(dims: &EriDims, orbitals: (usize, usize)) -> (usize, usize) {
        let cols =
            Self::mo_store_lens(dims.n_aux, orbitals).map_or(0, |l| l[3] / dims.n_aux.max(1));
        calls(cols, orbitals).iter().fold((0, 0), |least, call| {
            let one = Self::transform_least(dims, (call.left.len(), call.right.len()));
            (least.0.max(one.0), least.1.max(one.1))
        })
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under
    /// [`Self::mo_store_least`], the plan's question before any device
    /// work; with the key unset nothing is refused.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let least = EriManager::mo_store_least(&dims, (4, 10)).0 as u64;
    /// assert!(EriManager::mo_store_fits(&dims, (4, 10), Some(least)).is_ok());
    /// assert!(EriManager::mo_store_fits(&dims, (4, 10), Some(least - 1)).is_err());
    /// assert!(EriManager::mo_store_fits(&dims, (4, 10), None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the store's least batch takes of the ERI buffer.
    pub fn mo_store_fits(
        dims: &EriDims,
        (n_occ, n_vir): (usize, usize),
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::mo_store_least(dims, (n_occ, n_vir)).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the MO store of {n_occ} occupied and {n_vir} \
                 virtual orbitals takes {least} bytes of the ERI buffer at aux batches of one \
                 row; raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// The MO store: B carried to the SCF's orbitals by blocks,
    ///
    /// ```text
    /// (ij|Q) = (C_oᵀ B_Q C_o)_ij      i ≥ j
    /// (ai|Q) = (C_vᵀ B_Q C_o)_ai
    /// (ab|Q) = (C_vᵀ B_Q C_v)_ab      a ≥ b
    /// ```
    ///
    /// so `(pq|rs) ≈ Σ_Q (pq|Q) (rs|Q)` over the orbitals, each block's
    /// fitting vectors alone, left in `oo`, `vo` and `vv` on the host. `c`
    /// is C on gpu0, `n_ao × (n_occ + n_vir)` column-major, the occupied
    /// columns first; `chunk` is the staging [`Self::mo_store_lens`]
    /// sizes, whose contents on entry are not read. The narrowest aux
    /// batch the transforms ran at is returned, in rows of B, a
    /// measurement. AO B is left as it is: the store lives beside it. The
    /// locks are the caller's, as for [`Self::transform`].
    ///
    /// **The rows.** Each block is `n_aux` rows, row `Q` one contiguous
    /// run, so a batch of aux rows is one slice, as B's host copy is:
    ///
    /// | Block | Row `Q`'s element | At |
    /// |---|---|---|
    /// | `oo` | `(ij\|Q)`, `i ≥ j` | `Q n_oo + i (i + 1) / 2 + j` |
    /// | `vo` | `(ai\|Q)` | `Q n_vo + a + n_vir i` |
    /// | `vv` | `(ab\|Q)`, `a ≥ b` | `Q n_vv + a (a + 1) / 2 + b` |
    ///
    /// with `n_oo = n_occ (n_occ + 1) / 2`, `n_vo = n_vir n_occ` and
    /// `n_vv = n_vir (n_vir + 1) / 2`: the triangles packed by rows of the
    /// lower triangle, as PySCF packs a transformed `cderi`, and a row of
    /// `vo` the `n_vir × n_occ` column-major matrix the CPHF's `U` is.
    ///
    /// # The build
    ///
    /// A run of [`Self::transform`]s, each over every GPU's share of B's
    /// rows, its resident rows where they lie and the rest streamed, the
    /// transform's batching and its placement: per aux row `B_Q C_left`,
    /// then `C_rightᵀ (B_Q C_left)`. A transform takes a chunk of left
    /// orbitals against the right run its rows read, as many as `chunk`
    /// holds: for a triangle, left orbitals `p0..p1` against `0..p1`, the
    /// columns their packed rows read and a `k (k − 1) / 2` corner more;
    /// for `vo`, occupied orbitals against every virtual. The host then
    /// copies the chunk's aux-fastest slab into the blocks' rows. Each
    /// element is one transform's, so the store does not depend on the
    /// chunk, the batch width, the resident rows nor the GPU count but to
    /// the rounding of the gemms' order.
    ///
    /// # Errors
    /// [`Self::transform`]'s: a launch's, a copy's or the library's
    /// failure, and `Unsupported` when the ERI buffer holds no batch of
    /// one row of a transform ([`Self::mo_store_fits`] asks it of a plan).
    ///
    /// # Panics
    /// [`Self::transform`]'s: the manager's state held elsewhere, or a
    /// guard of B held across the call.
    #[debug_requires(le!(1, n_occ) && le!(1, n_vir), "an occupied and a virtual orbital")]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * (n_occ + n_vir)),
        "C is n_ao × (n_occ + n_vir)"
    )]
    #[debug_requires(
        Self::mo_store_lens(dims.n_aux, (n_occ, n_vir))
            .is_some_and(|l| oo.len() == l[0] && vo.len() == l[1] && vv.len() == l[2]),
        "the blocks are mo_store_lens' lengths"
    )]
    #[debug_requires(
        le!(dims.n_aux * n_occ.max(n_vir), chunk.len()),
        "the chunk holds one left orbital against the widest right run"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::mo_store_least(dims, (n_occ, n_vir)).0, self.least.0)
            && le!(Self::mo_store_least(dims, (n_occ, n_vir)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn mo_store(
        &self,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, n_occ, n_vir): (Part<'_, f64>, usize, usize),
        chunk: &mut [f64],
        (oo, vo, vv): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<usize> {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let mut narrowest = usize::MAX;
        for call in calls(chunk.len() / q, (n_occ, n_vir)) {
            let (k, r) = (call.left.len(), call.right.len());
            // The block's first column of C: the virtuals follow the
            // occupied orbitals.
            let (left_at, right_at) = match call.block {
                Block::OccOcc => (0, 0),
                Block::VirOcc => (0, n_occ),
                Block::VirVir => (n_occ, n_occ),
            };
            let slab = &mut chunk[..q * k * r];
            let width = self.transform(
                dims,
                basis,
                held,
                (part(&c, n * (left_at + call.left.start), n * k), k),
                (part(&c, n * (right_at + call.right.start), n * r), r),
                (None, slab),
            )?;
            narrowest = narrowest.min(width);
            // The slab's column for left orbital p0 + l and right q is
            // q + r l; each block's row column as its table says.
            let p0 = call.left.start;
            match call.block {
                Block::VirOcc => {
                    let width = n_vir * n_occ;
                    scatter(slab, q, k * r, |col| Some(n_vir * p0 + col), (vo, width));
                }
                Block::OccOcc | Block::VirVir => {
                    let (dst, side) = if call.block == Block::OccOcc {
                        (&mut *oo, n_occ)
                    } else {
                        (&mut *vv, n_vir)
                    };
                    let width = triangle_len(side);
                    let at = |col: usize| {
                        let (j, p) = (col % r, p0 + col / r);
                        (j <= p).then(|| lower_index(p, j))
                    };
                    scatter(slab, q, k * r, at, (dst, width));
                }
            }
        }
        Ok(narrowest)
    }
}

#[cfg(test)]
mod tests {
    //! The build's chunking and its scatter (host arithmetic, no device).

    use super::*;

    /// Every left orbital of every block in exactly one transform, in
    /// order, each slab within the chunk, a triangle's right run the
    /// columns its rows read, at chunks from the least up to the whole.
    #[test]
    fn the_transforms_cover_each_block_once_within_the_chunk() {
        for (o, v) in [(1, 1), (5, 19), (80, 299), (19, 5)] {
            let least = o.max(v);
            for cols in [least, least + 1, 3 * least, o * v, 100 * least] {
                let calls = calls(cols, (o, v));
                for (block, n) in [(Block::OccOcc, o), (Block::VirOcc, o), (Block::VirVir, v)] {
                    let mut next = 0;
                    for call in calls.iter().filter(|c| c.block == block) {
                        assert_eq!(call.left.start, next, "{o} {v} {cols} {call:?}");
                        assert!(!call.left.is_empty());
                        let r = call.right.len();
                        assert!(call.left.len() * r <= cols, "{cols} {call:?}");
                        if block == Block::VirOcc {
                            assert_eq!(call.right, 0..v);
                        } else {
                            assert_eq!(call.right, 0..call.left.end);
                        }
                        next = call.left.end;
                    }
                    assert_eq!(next, n, "{block:?} covered at {cols}");
                }
            }
        }
    }

    /// The lengths, and a chunk at the least of one left orbital against
    /// the widest run when an eighth of the store is less.
    #[test]
    fn the_lengths_are_the_blocks_and_an_eighth_of_them() {
        let [oo, vo, vv, chunk] = EriManager::mo_store_lens(1861, (80, 299)).unwrap();
        assert_eq!(oo, 1861 * 80 * 81 / 2);
        assert_eq!(vo, 1861 * 299 * 80);
        assert_eq!(vv, 1861 * 299 * 300 / 2);
        assert_eq!(chunk, (oo + vo + vv).div_ceil(8));
        assert_eq!(EriManager::mo_store_lens(10, (2, 3)).unwrap()[3], 30);
        assert!(EriManager::mo_store_lens(usize::MAX, (2, 3)).is_none());
    }

    /// A slab of three aux rows by four columns into rows of five, the
    /// second column skipped: every named column lands transposed.
    #[test]
    fn the_scatter_transposes_the_named_columns() {
        let src: Vec<f64> = (0..12).map(f64::from).collect();
        let mut dst = [f64::NAN; 15];
        let to = |c: usize| (c != 1).then_some(4 - c);
        scatter(&src, 3, 4, to, (&mut dst, 5));
        for q in 0..3 {
            for c in [0, 2, 3] {
                assert_eq!(dst[5 * q + 4 - c], src[q + 3 * c], "row {q} column {c}");
            }
            assert!(dst[5 * q + 3].is_nan() && dst[5 * q].is_nan());
        }
    }
}
