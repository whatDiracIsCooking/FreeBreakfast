//! The one-hop builds' walk over their columns: the records [`rdm3`](super::rdm3),
//! [`trans_rdm3_f3`](super::trans_rdm3_f3) and [`trans_rdm3`](super::trans_rdm3)
//! hand their stages, and the stages, each a method of [`Walk`] in the
//! order a build runs them.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, PartMut, part_mut,
};

use super::{Parity, folded_dm1};
use crate::launch::rdm as launch;
use crate::launch::rdm::wedge_rows;
use crate::strings::DeviceStringSet;

/// The two string sets and the two vectors over them a build reads, with
/// the parities their caller declares.
pub(super) struct Vectors<'a, B, K> {
    /// The α strings' set.
    pub(super) alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set.
    pub(super) beta: &'a DeviceStringSet<'a>,
    /// The bra ⟨I|, whose Φ and L2 a build gathers.
    pub(super) bra: &'a B,
    /// The ket |J⟩, whose Φ̃, R and W a build gathers; one vector's build has
    /// it the bra.
    pub(super) ket: &'a K,
    /// The bra's parity, then the ket's.
    pub(super) parity: (Parity, Parity),
}

/// dm1 and dm2 as a build writes them: a transition's outputs, or one
/// vector's regions of the scratch.
pub(super) struct Lower<'a> {
    /// dm1, `n²`.
    pub(super) dm1: PartMut<'a, f64>,
    /// dm2, `n⁴`.
    pub(super) dm2: PartMut<'a, f64>,
}

/// The three `n⁶` outputs of [`build`].
pub(super) struct Tensors<'a, D, CA, AC> {
    /// dm3.
    pub(super) dm3: &'a mut D,
    /// f3ca.
    pub(super) f3ca: &'a mut CA,
    /// f3ac.
    pub(super) f3ac: &'a mut AC,
}

/// What a tile's gathers read.
pub(super) struct Sources<'r, K, T, P, IA, IB> {
    /// The ket, whose R every tile gathers.
    pub(super) ket: &'r K,
    /// The ket's Φ̃, which W reads; where R alone is gathered, the Φ that
    /// stands in for it unread.
    pub(super) tilde: &'r T,
    /// The bra's Φ, which L2 reads.
    pub(super) phi: &'r P,
    /// The two sets' pair indices.
    pub(super) index: launch::PairIndex<'r, IA, IB>,
}

/// The tile's two regions of the scratch, and the columns they hold.
pub(super) struct TileRoom<'r, 's> {
    /// The widest tile, in columns.
    pub(super) width: usize,
    /// B's region, or R's alone.
    pub(super) b: &'r mut PartMut<'s, f64>,
    /// L2's region.
    pub(super) l2: &'r mut PartMut<'s, f64>,
}

/// A build's walk over its columns, which its stages share.
#[derive(Clone, Copy)]
pub(super) struct Walk<'a> {
    /// The guard whose stream and BLAS the build runs on.
    pub(super) gpu: &'a GpuResources,
    /// The sets and every column the build walks, as one span.
    pub(super) all: launch::Span<'a>,
    /// Whether the columns are the spin-swap triangle's.
    pub(super) folded: bool,
    /// The swap parity a folded Φ is read with ([`sigma`]).
    pub(super) sigma: i32,
}

impl Walk<'_> {
    /// Φ̃ = Φ consumeᵀ of `ket` into `tilde`, through the consume's copy of
    /// `eri` in `out`'s front; then the bra's Φ over the ket's in `phi`, when
    /// a transition gives one, and Out zeroed.
    pub(super) fn intermediates(
        &self,
        bra: Option<&impl DeviceSlice<f64>>,
        ket: &impl DeviceSlice<f64>,
        eri: &impl DeviceSlice<f64>,
        phi: &mut PartMut<'_, f64>,
        tilde: &mut PartMut<'_, f64>,
        out: &mut PartMut<'_, f64>,
    ) -> Status {
        let Walk {
            gpu, all, folded, ..
        } = *self;
        let (n, sets) = (all.n, (all.alpha, all.beta));
        // Φ̃ is the ket's and Φ the bra's: a transition gathers the ket's Φ
        // first, for Φ̃, and then the bra's over it.
        launch::gather_phi(gpu, folded, n, sets, None, ket, phi)?;
        // The consume's copy lives in Out's region until Φ̃ is written.
        let mut consume = part_mut(out, 0, n.pow(4));
        launch::consume_eri(gpu, n, eri, &mut consume)?;
        // Φ's rows fit the gathers' i32, and n² at most 2⁸. Φ̃ᵀ = consumeᵀ Φᵀ,
        // column-major: Φ and Φ̃ are n² × columns and the consume n² × n²,
        // consume[x a, p q] at (x a) n² + p q.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_phi's contracts: n is at most 16, and the determinants fit an i32"
        )]
        let (nn32, d32) = ((n * n) as i32, all.count as i32);
        gpu.gemm(
            OP_T, OP_N, nn32, d32, nn32, 1.0, &consume, nn32, &*phi, nn32, 0.0, tilde, nn32,
        )?;
        if let Some(bra) = bra {
            launch::gather_phi(gpu, folded, n, sets, None, bra, phi)?;
        }
        gpu.stream().zero(out)
    }

    /// The α set's pair index into `alpha_index` and, unless the walk
    /// folds, the β set's into `beta_index`: over a fold one set's stands
    /// for both.
    pub(super) fn pair_indices(
        &self,
        alpha_index: &mut PartMut<'_, f64>,
        beta_index: &mut PartMut<'_, f64>,
    ) -> Status {
        let Walk {
            gpu, all, folded, ..
        } = *self;
        launch::pair_index(gpu, all.n, all.alpha, alpha_index)?;
        if !folded {
            launch::pair_index(gpu, all.n, all.beta, beta_index)?;
        }
        Ok(())
    }

    /// The digest `Out += B L2ᵀ` over every tile of `room`'s width, B and L2
    /// gathered by one hop: `with_w` takes `[R | W_ca | W_ac]`, `3 n²` a
    /// column, and without it R alone, `n²`. Over a restricted space L2's
    /// gather is over `from_phi`. Returns the number of tiles.
    pub(super) fn digest(
        &self,
        with_w: bool,
        from_phi: Option<(usize, usize)>,
        from: &Sources<
            '_,
            impl DeviceSlice<f64>,
            impl DeviceSlice<f64>,
            impl DeviceSlice<f64>,
            impl DeviceSlice<f64>,
            impl DeviceSlice<f64>,
        >,
        room: &mut TileRoom<'_, '_>,
        out: &mut PartMut<'_, f64>,
    ) -> Result<usize> {
        let Walk {
            gpu, all, sigma, ..
        } = *self;
        let (nn, rows) = (all.n * all.n, wedge_rows(all.n));
        let lead = if with_w { 3 * nn } else { nn };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "pair_index's contract: n is at most 16, so 3 n² is 768 and the wedge 32 896 rows"
        )]
        let (lead32, rows32) = (lead as i32, rows as i32);
        let mut tiles = 0;
        for begin in (0..all.count).step_by(room.width) {
            let count = room.width.min(all.count - begin);
            let mut bt = part_mut(&mut *room.b, 0, count * lead);
            let mut l2t = part_mut(&mut *room.l2, 0, count * rows);
            let tile = launch::Span {
                begin,
                count,
                ..all
            };
            let over_phi = launch::Span {
                space: from_phi,
                ..tile
            };
            launch::gather_b(gpu, sigma, with_w, &tile, from.ket, from.tilde, &mut bt)?;
            launch::gather_l2(gpu, sigma, true, &over_phi, &from.index, from.phi, &mut l2t)?;
            // Out[x, w] += Σ_K B[K, x] L2[K, w] over the wedge's rows w:
            // column-major, Out is 3 n² or n² × P, B as many × count and L2
            // P × count.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "gather_l2's contract on the columns' end"
            )]
            let c32 = count as i32;
            gpu.gemm(
                OP_N, OP_T, lead32, rows32, c32, 1.0, &bt, lead32, &l2t, rows32, 1.0, out, lead32,
            )?;
            tiles += 1;
        }
        Ok(tiles)
    }

    /// `dm1 = Φᵀ ket` over every determinant, `phi` the bra's Φ: one gemv,
    /// or over a fold [`folded_dm1`]'s products a string.
    pub(super) fn dm1(
        &self,
        phi: &impl DeviceSlice<f64>,
        ket: &impl DeviceSlice<f64>,
        dm1: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Walk {
            gpu,
            all,
            folded,
            sigma,
        } = *self;
        if folded {
            return folded_dm1(gpu, all.n, all.alpha.strings().len(), sigma, phi, ket, dm1);
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_phi's contracts hold n at most 16 and the determinants within an i32, and Space::new a dimension under 2³¹"
        )]
        let (nn32, d32) = ((all.n * all.n) as i32, all.count as i32);
        gpu.gemv(OP_N, nn32, d32, 1.0, phi, nn32, ket, 0.0, dm1)
    }

    /// dm2 traced from Out's dm3 with `lower`'s dm1, then each tensor
    /// rebuilt from Out, its rows `(pq) < (rs)` through the commutator with
    /// the tensor of one excitation fewer: dm3's with dm2, and each f3's
    /// with its order's fdm2, which a `transition`'s ca order reads over dm3
    /// as it stands.
    pub(super) fn rebuilt(
        &self,
        transition: bool,
        eri: &impl DeviceSlice<f64>,
        out: &impl DeviceSlice<f64>,
        lower: &mut Lower<'_>,
        fdm2: &mut PartMut<'_, f64>,
        tensors: &mut Tensors<
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
        >,
    ) -> Status {
        let Walk { gpu, all, .. } = *self;
        let n = all.n;
        let Tensors { dm3, f3ca, f3ac } = tensors;
        let electrons = all.alpha.n_electrons() + all.beta.n_electrons();
        launch::traced_dm2(gpu, n, electrons, 3, out, &lower.dm1, &mut lower.dm2)?;
        launch::rebuild(gpu, n, 3, 0, out, &lower.dm2, &mut **dm3)?;
        launch::fdm2(gpu, false, transition, n, eri, &**dm3, fdm2)?;
        launch::rebuild(gpu, n, 3, 1, out, &*fdm2, &mut **f3ca)?;
        launch::fdm2(gpu, true, transition, n, eri, &**dm3, fdm2)?;
        launch::rebuild(gpu, n, 3, 2, out, &*fdm2, &mut **f3ac)
    }
}
