//! The cross terms' layout of the ERI buffer and the store columns a batch
//! of it holds, and the leasts a plan hands the manager from that layout.

use fb_basis::BasisSet;
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::DeviceSlice;

use super::{HessianInto, MAX_PAIRS};
use crate::df_eri::gradient::Store;
use crate::df_eri::jk_derivative::{CELL_FIELDS, Sizing, block_sizes};
use crate::df_eri::layout::Regions;
use crate::df_eri::{EriDims, EriManager};

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::hessian`]'s cross terms at
    /// `columns` store columns a batch, a store of `n_occ` left columns
    /// that is its own partner, the atoms of `aux` and every shell pair of
    /// `dims` kept: what a plan that asks for them hands [`Self::new`] as
    /// its `least`, so the ERI buffer and its staging hold them. One column
    /// is the least a call runs with (k walks); k columns take every block
    /// in one walk. A store with a partner of its own takes twice a
    /// column's blocks, so its batch of c columns is held at `2 c`. It
    /// holds them on any number of GPUs and any k: with room for both
    /// sides' factors at k up to `n_ao` and for `M¹`, which a GPU past gpu0
    /// holds copies of.
    #[must_use]
    pub fn hessian_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let at = Sides::planned(dims, aux, n_occ, 1, 1);
        let l = cross_layout(dims, &at, columns, false);
        (l.r.bytes(), l.p.bytes())
    }

    /// [`Self::hessian_least`] for a pass of two pairs of sides
    /// ([`HessianInto::cross`]), four sides of `n_occ` left columns at
    /// `columns` store columns a batch: each side's columns and blocks,
    /// the second pair's two Coulomb vectors and fitted vectors, and on a
    /// GPU past gpu0 its copies of the second pair's factors, past one
    /// pair's at four sides. What a plan whose pass takes two pairs hands
    /// [`Self::new`] as its `least`.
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
    /// let one = EriManager::hessian_least(&dims, &aux, 5, 1);
    /// let two = EriManager::hessian_two_pairs_least(&dims, &aux, 5, 1);
    /// assert!(two.0 > one.0 && two.1 >= one.1);
    /// ```
    #[must_use]
    pub fn hessian_two_pairs_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let at = Sides::planned(dims, aux, n_occ, 2 * MAX_PAIRS, MAX_PAIRS);
        let l = cross_layout(dims, &at, columns, false);
        (l.r.bytes(), l.p.bytes())
    }

    /// The cross terms' least of `into` at one column a batch, at the
    /// explicit store's `n_occ`: [`Self::hessian_least`]'s for one pair,
    /// [`Self::hessian_two_pairs_least`]'s for two, none without them.
    pub(super) fn cross_least(
        dims: &EriDims,
        aux: &BasisSet,
        store: &Store<'_>,
        into: &HessianInto<'_>,
    ) -> (usize, usize) {
        let n_occ = store.left.len() / dims.n_ao;
        match into.cross.as_ref().map(|(_, pairs, _)| pairs.len()) {
            None => (0, 0),
            Some(1) => Self::hessian_least(dims, aux, n_occ, 1),
            Some(_) => Self::hessian_two_pairs_least(dims, aux, n_occ, 1),
        }
    }

    /// [`Self::hessian_least`] with U, the swapped half's `X L`
    /// (`docs/hessian.md`, "The passes", item 2), held over the walks: an
    /// ERI buffer of these bytes at `columns = n_occ` takes one walk with
    /// U held, where [`Self::hessian_least`]'s forms it every walk.
    #[must_use]
    pub fn hessian_held_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let at = Sides::planned(dims, aux, n_occ, 1, 1);
        let l = cross_layout(dims, &at, columns, true);
        (l.r.bytes(), l.p.bytes())
    }
}

/// The ERI buffer and its staging during the cross terms, at `columns`
/// store columns a batch of `sides` sides (one for a store that is its
/// own partner, else two), `n_occ` left columns over `n_atom` atoms, the
/// largest aux atom `nb` functions, the largest launch `cells` cells and a
/// block's cells `h_cells` bytes, U held over the walks or not: a vector
/// of twos (`n_ao`), each side's fitted columns (`n_aux n_occ` a column),
/// one aux atom's X (`3 n_ao² nb`), its half-transform W (`n_ao nb` a
/// column, also a density's contraction), `U = X L` (`n_ao nb n_occ`, or
/// held, `3 n_ao n_aux n_occ` a side), each side's T^x on an aux atom's
/// rows (`3 n_atom nb n_occ` a column), the cells of the largest launch,
/// then each
/// side's blocks, r for every coordinate (`3 n_atom n_aux n_occ` a
/// column), the two Coulomb vectors t (`3 n_atom n_aux` each) and
/// exchange's Gram matrix (`(3 n_atom)²`), both summed over the GPU's
/// batches, the two pairs' fitted vectors; on a GPU past gpu0, its copies
/// of both sides' factors (at k up to `n_ao`) and M¹, the second side's
/// left region, on one side, a localized batch's gathered left factor on
/// every GPU; a localized run's U (`n_occ²`); with a second pair of sides
/// ([`SecondPair`]), past them, its two Coulomb vectors and fitted vectors
/// and on a GPU past gpu0 its copies of its factors. Pinned: the twos,
/// one column of a slab (`n_aux n_occ`), a block's cells, the host end of
/// a factor or M¹ crossing from gpu0, of the Gram matrix and t summed onto
/// gpu0, and of the fitted vectors.
pub(super) struct CrossLayout {
    pub(super) r: Regions,
    pub(super) p: Regions,
    pub(super) twos: usize,
    pub(super) cf: usize,
    pub(super) x: usize,
    pub(super) w: usize,
    pub(super) u: usize,
    pub(super) v: usize,
    pub(super) cells: usize,
    pub(super) blocks: usize,
    pub(super) t: usize,
    pub(super) gram: usize,
    pub(super) dd: usize,
    pub(super) lc: [usize; 2],
    pub(super) rc: [usize; 2],
    pub(super) m1: usize,
    pub(super) rot: usize,
    pub(super) second: Option<SecondPair>,
    pub(super) h_twos: usize,
    pub(super) h_pairs: usize,
    pub(super) h_cells: usize,
    pub(super) h_x: usize,
    pub(super) h_gram: usize,
    pub(super) h_t: usize,
    pub(super) h_dd: usize,
}

/// A second pair of sides' own regions in [`CrossLayout`], laid out after
/// every one-pair region, so that a pass of one pair is laid out as without it:
/// its two Coulomb vectors t (`3 n_atom n_aux` each), its fitted vectors
/// (`n_aux` each), and its factors' copies on a GPU past gpu0.
pub(super) struct SecondPair {
    pub(super) t: usize,
    pub(super) dd: usize,
    pub(super) lc: [usize; 2],
    pub(super) rc: [usize; 2],
}

/// What the cross terms' layout is cut for, whatever a batch's width: the
/// store's left columns, the molecule's atoms, the aux atoms' block sizes
/// ([`block_sizes`]) and the sides.
#[derive(Clone, Copy)]
pub(super) struct Sides {
    /// The store's left columns.
    pub(super) n_occ: usize,
    pub(super) n_atom: usize,
    /// The largest aux atom's functions.
    pub(super) nb: usize,
    /// The largest launch's cells.
    pub(super) cells: usize,
    /// A block's cells, in bytes.
    pub(super) h_cells: usize,
    /// The sides: one for a pair whose partner is its store, else two a
    /// pair.
    pub(super) sides: usize,
    /// The pairs of sides, one or two.
    pub(super) pairs: usize,
}

impl Sides {
    /// The cut a plan asks its least at: `sides` sides of `pairs` pairs at
    /// `n_occ` left columns, the atoms of `aux` and every shell pair of
    /// `dims` kept.
    fn planned(dims: &EriDims, aux: &BasisSet, n_occ: usize, sides: usize, pairs: usize) -> Self {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        Self {
            n_occ,
            n_atom: aux.natoms() as usize,
            nb,
            cells,
            h_cells,
            sides,
            pairs,
        }
    }
}

/// The bytes of an ERI buffer and of its pinned staging.
#[derive(Clone, Copy)]
pub(super) struct Room {
    pub(super) device: usize,
    pub(super) pinned: usize,
}

/// [`CrossLayout`] at `at`'s sides and `columns` store columns a batch, U
/// held over the walks or not (two pairs are four sides; one pair one side
/// when the partner is the store, else two).
pub(super) fn cross_layout(d: &EriDims, at: &Sides, columns: usize, held: bool) -> CrossLayout {
    let Sides {
        n_occ,
        n_atom,
        nb,
        cells,
        h_cells,
        sides,
        pairs,
    } = *at;
    let (n, q, n3) = (d.n_ao, d.n_aux, 3 * n_atom);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let mut layout = CrossLayout {
        twos: r.add::<f64>(n),
        cf: r.add::<f64>(sides * q * n_occ * columns),
        x: r.add::<f64>(3 * n * n * nb),
        w: r.add::<f64>(n * nb * columns),
        u: r.add::<f64>(if held { sides * 3 * n * q } else { n * nb } * n_occ),
        v: r.add::<f64>(sides * 3 * n_atom * nb * n_occ * columns),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        blocks: r.add::<f64>(sides * n3 * q * n_occ * columns),
        t: r.add::<f64>(2 * n3 * q),
        gram: r.add::<f64>(n3 * n3),
        dd: r.add::<f64>(2 * q),
        lc: [r.add::<f64>(n * n_occ), r.add::<f64>(n * n_occ)],
        rc: [r.add::<f64>(n * n), r.add::<f64>(n * n)],
        m1: r.add::<f64>(3 * q * q),
        rot: r.add::<f64>(n_occ * n_occ),
        second: None,
        h_twos: p.add::<f64>(n),
        h_pairs: p.add::<f64>(q * n_occ),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>((n * n).max(3 * q * q)),
        h_gram: p.add::<f64>(n3 * n3),
        h_t: p.add::<f64>(2 * n3 * q),
        h_dd: p.add::<f64>(q),
        r,
        p,
    };
    if pairs > 1 {
        let r = &mut layout.r;
        layout.second = Some(SecondPair {
            t: r.add::<f64>(2 * n3 * q),
            dd: r.add::<f64>(2 * q),
            lc: [r.add::<f64>(n * n_occ), r.add::<f64>(n * n_occ)],
            rc: [r.add::<f64>(n * n), r.add::<f64>(n * n)],
        });
    }
    layout
}

/// The store columns a batch of the cross terms in an ERI buffer of
/// `room`, at `at`'s sides and `k` right columns, on `n_gpus` GPUs, and
/// whether U is held over the walks: the widest that fits, evened over
/// the walks it gives, the walks at least one a GPU (at most k), U held
/// when that costs no walk; `None` when no column fits, or a BLAS or
/// kernel extent of one passes an i32.
pub(super) fn cross_batches(
    d: &EriDims,
    at: &Sides,
    k: usize,
    n_gpus: usize,
    room: Room,
) -> Option<(usize, bool)> {
    let Sides {
        n_occ,
        n_atom,
        nb,
        sides,
        ..
    } = *at;
    let (q, max) = (d.n_aux, i32::MAX as usize);
    let fits = |columns: usize, held: bool| {
        let l = cross_layout(d, at, columns, held);
        [
            3 * q * n_occ * columns,
            sides * 3 * n_atom * n_occ * columns,
            3 * d.n_ao * d.n_ao * nb,
        ]
        .iter()
        .all(|&e| e <= max)
            && l.r.bytes() <= room.device
            && l.p.bytes() <= room.pinned
    };
    let walks = |held: bool| {
        let at = |columns| fits(columns, held);
        at(1).then(|| {
            k.div_ceil(widest_in(1, k, &at).unwrap_or(1))
                .max(n_gpus.min(k))
        })
    };
    let free = walks(false)?;
    let held = walks(true).is_some_and(|w| w <= free);
    Some((k.div_ceil(free), held))
}

/// Side `s`'s left and right copy regions of `l` on a GPU past gpu0: the
/// first pair's, then the second's.
pub(super) fn copies(l: &CrossLayout, s: usize) -> (usize, usize) {
    match (&l.second, s) {
        (Some(second), 2..) => (second.lc[s - 2], second.rc[s - 2]),
        _ => (l.lc[s], l.rc[s]),
    }
}
