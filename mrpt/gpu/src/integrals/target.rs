//! Says where an adjoint adds its bars, and seats the whole Λ and the block
//! bars.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, PartMut};

use super::{Counts, Mo, MoBlocks, from, lambda_len};
#[cfg(doc)]
use super::{
    LambdaRows, StreamedBars, h2e_adjoint, mo_blocks_adjoint, mo_blocks_adjoint_rows, slab_adjoint,
};

/// Says where an adjoint adds its bars: the whole Λ, the block bars or the
/// streamed bars (the module's "The adjoints").
///
/// The adjoints are [`h2e_adjoint`], [`slab_adjoint`], and the class walks
/// backwards that call them. A target is **the whole Λ**, `(Λ, frozen)`, Λ
/// `[p][q][Q]` over every orbital and the frozen orbitals before the
/// correlated frame, each bar at its block's corner; or **the block
/// bars**, a [`MoBlocks`] of device bars each its block's `[x][y][Q]`
/// layout over the frame and [`Counts::lens`]' length, B_vc's its own,
/// which [`mo_blocks_adjoint`] or [`mo_blocks_adjoint_rows`] then adds
/// onto Λ; or **the streamed bars**, a [`StreamedBars`], B_cv's and B_vc's
/// a run of rows at a time flushed onto Λ's rows ([`LambdaRows`]). A
/// `&mut` of any is one too, so a walk lends its target on. Each element
/// gets the same products every way, a gemm's own summed in the order its
/// shape gives them: one gemm onto the bars, a batch onto the whole Λ. The
/// gemms add in the same order, but for B_vc's as X, which the whole Λ
/// adds at B_cv's corner in turn with B_cv's, and for a streamed slot that
/// moves, whose flushes regroup the adds a walk makes onto an element.
///
/// ```
/// use fb_core_gpu::budget::DeviceBuf;
/// use fb_mrpt::integrals::{LambdaTarget, MoBlocks};
///
/// fn onto(_: impl LambdaTarget) {}
/// fn both(lambda: &mut DeviceBuf<f64>, bars: &mut MoBlocks<DeviceBuf<f64>>) {
///     onto((&mut *lambda, 2));
///     onto(&mut *bars);
/// }
/// ```
pub trait LambdaTarget {
    /// Whether it is laid out over `counts`: Λ `n_aux n_mo²` over every
    /// orbital, or each bar [`Counts::lens`]' length.
    fn fits(&self, counts: &Counts) -> bool;

    /// Block `m`'s bar from its element `(0, x, y)` on, `[x, y]` in the
    /// block's own pair; the doubles between its rows of `x`; and whether
    /// the pair lies swapped, B_vc's at B_cv's corner of the whole Λ, its
    /// rows of `x` then `n_aux` apart and its rows of `y` the stride.
    fn seat(&mut self, counts: &Counts, m: Mo, at: [usize; 2]) -> (PartMut<'_, f64>, usize, bool);

    /// Ready block `m`'s bar for adds onto its rows `rows` of its first
    /// orbital, before [`Self::seat`] seats them, on `gpu`'s stream: a
    /// target that holds a bar a run of its rows at a time
    /// ([`StreamedBars`]) moves its slot onto them. The whole Λ and the
    /// block bars hold every row, so they do nothing.
    ///
    /// # Errors
    /// A target's refusal of a run its slot does not hold, and its
    /// flush's failure.
    fn open(&mut self, gpu: &GpuResources, counts: &Counts, m: Mo, rows: Range<usize>) -> Status {
        let _ = (gpu, counts, m, rows);
        Ok(())
    }
}

impl<D: DeviceSliceMut<f64>> LambdaTarget for (&mut D, usize) {
    fn fits(&self, counts: &Counts) -> bool {
        self.0.len() == lambda_len(counts, self.1)
    }

    fn seat(
        &mut self,
        counts: &Counts,
        m: Mo,
        [x, y]: [usize; 2],
    ) -> (PartMut<'_, f64>, usize, bool) {
        let (lambda, frozen) = (&mut *self.0, self.1);
        let n_mo = frozen + counts.core + counts.act + counts.virt;
        let ([x0, y0], swapped) = m.corner(counts, frozen);
        let [p, r] = if swapped {
            [x0 + y, y0 + x]
        } else {
            [x0 + x, y0 + y]
        };
        let line = n_mo * counts.aux;
        (from(lambda, p * line + r * counts.aux), line, swapped)
    }
}

impl<D: DeviceSliceMut<f64>> LambdaTarget for MoBlocks<D> {
    fn fits(&self, counts: &Counts) -> bool {
        let lens = counts.lens();
        [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc]
            .iter()
            .all(|&m| self.get(m).len() == *lens.get(m))
    }

    fn seat(
        &mut self,
        counts: &Counts,
        m: Mo,
        [x, y]: [usize; 2],
    ) -> (PartMut<'_, f64>, usize, bool) {
        let [_, ny] = m.extents(counts);
        let line = ny * counts.aux;
        let bar = match m {
            Mo::Aa => &mut self.aa,
            Mo::Ca => &mut self.ca,
            Mo::Va => &mut self.va,
            Mo::Cv => &mut self.cv,
            Mo::Vc => &mut self.vc,
        };
        (from(bar, x * line + y * counts.aux), line, false)
    }
}

impl<T: LambdaTarget> LambdaTarget for &mut T {
    fn fits(&self, counts: &Counts) -> bool {
        (**self).fits(counts)
    }

    fn seat(&mut self, counts: &Counts, m: Mo, at: [usize; 2]) -> (PartMut<'_, f64>, usize, bool) {
        (**self).seat(counts, m, at)
    }

    fn open(&mut self, gpu: &GpuResources, counts: &Counts, m: Mo, rows: Range<usize>) -> Status {
        (**self).open(gpu, counts, m, rows)
    }
}
