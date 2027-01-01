//! Refuses what [`uniform_class_hvp`](super::uniform_class_hvp) cannot
//! take and sizes what it can: its stages before the scratch is carved,
//! and the steps along its line.

use std::ops::{Deref, DerefMut};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, HostSliceMut, PartMut};

use super::lends::Lends;
use super::{Extents, Given};
use crate::class::{Class, shares, sizes, tuples};
use crate::class_solve::relative_cut;
use crate::nevpt2::pc_hvp::energy::{ENTRY, Rotation};
use crate::nevpt2::pc_hvp::frame_turn::FrameTurn;
use crate::nevpt2::pc_hvp::uniform_slabs::{shifted_pairs_len, uniform_algebra_len};
use crate::nevpt2::sc_hvp::{STEP_DIVISOR, line_step, metric_step, shifted_lens};

impl<X: DeviceSlice<f64>, Y: DeviceSlice<f64>, B: Deref<Target = [f64]>> Given<'_, X, Y, B> {
    /// The sizes and h′'s frame along ḣ, after the refusals of the class,
    /// the frame's turn, the base walk and the scratch; `None` for a class
    /// with no tuple.
    pub(super) fn extents(
        &self,
        host_len: usize,
        scratch_len: usize,
    ) -> Result<Option<(Extents, FrameTurn)>> {
        let (class, counts, what) = (self.class, self.counts, &self.what);
        let roots = self.pairs.len().isqrt();
        if class == Class::Sijrs {
            return Err(Error::unsupported(format!(
                "{what}: Sijrs has no solve, and its product is SC's (sc_hvp)"
            )));
        }
        let turn = FrameTurn::new(what, self.h, self.h_dot, self.w_bar, roots)?;
        let (d, extent) = sizes(class, counts);
        let big = roots * d;
        let total = tuples(class, counts, extent);
        let sh = shares(class);
        let m = self.base.lambda.len();
        if total == 0 {
            return Ok(None);
        }
        let rows_len = roots * sh * total * m;
        self.walked(roots, big, total, rows_len)?;
        let lens = shifted_lens(counts);
        let mut entry_lens = lens;
        entry_lens[ENTRY..].fill(0);
        let (ket_len, entry_len) = (lens.iter().sum::<usize>(), entry_lens.iter().sum::<usize>());
        let shifted_len = shifted_pairs_len(counts, roots);
        let alg_len = uniform_algebra_len(big);
        if scratch_len < shifted_len + alg_len || host_len < (big * big).max(8) {
            return Err(Error::config(format!(
                "{what}: its scratch is {scratch_len} doubles and its host end {host_len}, under \
                 the {} and {} it takes before the walks'",
                shifted_len + alg_len,
                (big * big).max(8)
            )));
        }
        let n = Extents {
            roots,
            big,
            total,
            sh,
            m,
            rows_len,
            lens,
            entry_lens,
            ket_len,
            entry_len,
            shifted_len,
            alg_len,
            host_len,
        };
        Ok(Some((n, turn)))
    }

    /// What the pool lends and how the walks' rows are laid, at the sizes
    /// `n`.
    pub(super) fn lends(&self, n: &Extents) -> Lends<'_, B> {
        Lends {
            pool: self.pool,
            counts: self.counts,
            base: self.base,
            roots: n.roots,
            big: n.big,
            m: n.m,
            sh: n.sh,
            total: n.total,
        }
    }

    /// Refuses a base walk that keeps no mode or too many, one without its
    /// report, one walked at another floor, and `Rotation::Out` where the
    /// cut drops a mode above the round-off cut at two roots or more.
    fn walked(&self, roots: usize, big: usize, total: usize, rows_len: usize) -> Status {
        let (base, floor, what) = (self.base, self.floor, &self.what);
        let m = base.lambda.len();
        if m == 0 || m > big {
            return Err(Error::config(format!(
                "{what}: its base walk keeps {m} modes of {big}"
            )));
        }
        let fields = [
            ("U", base.u.len(), big * m),
            ("y", base.y.len(), rows_len),
            ("ȳ", base.y_bar.len(), rows_len),
            ("Δ", base.delta.len(), total),
            ("M", base.m.len(), m * m),
            ("M_Δ", base.m_delta.len(), m * m),
            ("H̄′", base.h_frame.len(), roots * roots),
            (
                "σ",
                base.sigma.len(),
                if m < big { big } else { base.sigma.len() },
            ),
        ];
        if let Some((field, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
            return Err(Error::config(format!(
                "{what}: its base walk reports {got} doubles of {field}, not {want}: it was \
                 walked without its report"
            )));
        }
        if m < big {
            let top = base.sigma[big - 1];
            let below = |cut: f64| base.sigma.iter().take_while(|&&e| e <= cut * top).count();
            let dropped = below(relative_cut(big, floor));
            if dropped != big - m {
                return Err(Error::config(format!(
                    "{what}: its base walk keeps {m} of {big} modes, and the cut at the floor \
                     {floor:e} keeps {}: it was walked at another floor",
                    big - dropped
                )));
            }
            let round_off = below(relative_cut(big, 0.0));
            if roots > 1 && dropped > round_off && self.rotation == Rotation::Out {
                return Err(Error::config(format!(
                    "{what}: Rotation::Out where the floor {floor:e} drops {} modes above the \
                     round-off cut, where the product misses without the kept span's rotation \
                     (Rotation::In)",
                    dropped - round_off
                )));
            }
        }
        Ok(())
    }

    /// The rungs' step and the metric's, the least over the pairs.
    pub(super) fn steps<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        host: &mut Option<H>,
        work: &mut PartMut<'_, f64>,
    ) -> Result<(f64, f64)> {
        let (gpu, blocks, dot_blocks) = (self.gpu, self.blocks, self.dot_blocks);
        let mut step = None;
        let mut metric = None;
        for (&at, &dot) in self.pairs.iter().zip(self.dot_pairs) {
            let s = line_step(gpu, (blocks, at), (dot_blocks, dot), false, host, work)?;
            let sm = metric_step(gpu, (blocks, at), (dot_blocks, dot), host, work)?;
            let least = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(a), Some(b)) => Some(f64::min(a, b)),
                (a, b) => a.or(b),
            };
            step = least(step, s);
            metric = least(metric, sm);
        }
        // h at fixed multipliers enters the bars linearly and S h′ is affine
        // in h, so a direction along ḣ alone is exact at any step.
        Ok((step.unwrap_or(1.0 / STEP_DIVISOR), metric.unwrap_or(1.0)))
    }
}
