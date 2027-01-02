//! Takes the pairs of coordinates that break SC's symmetry again, as each other's partners.
//!
//! # The partnered pairs
//!
//! [`sc_hessian_product`] along a coordinate's own t is SC's element with
//! every coordinate that populates no empty perturber along with it, and
//! reports what it populated ([`EmptyReport`]). A coordinate **breaks the
//! symmetry** when it populates an empty perturber against the **largest**
//! population scale over the coordinates, not its own
//! ([`breaking_pairs`]): the rows are orthonormal, so every coordinate has
//! one size, and one that moves nothing (a rigid translation) has a
//! round-off scale against which round-off populates everything. Every
//! pair of breaking coordinates is taken again as each other's partners
//! ([`PartneredPairs`]): the ray's limit at the pair's mean η, element
//! (i, j) from the product along t_j partnered by t_i, one direction and
//! its partner a call. That element reads ⟨t_i, ·⟩ alone, and t_i is the
//! partner. A pair the walk refuses (its weighted ρ_τ past 1e-6) is
//! collected, and when any is the pairs are `Numerical`, naming every
//! refused one: refused, never reported.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, blas_extent, part,
    part_mut,
};

use super::super::adjoint::read;
use super::super::hessian_product::{product_len, sc_hessian_product};
use super::super::sc_hvp::{EmptyReport, POPULATED};
use crate::class::Batch;
use crate::functional::Functional;

/// Returns the pairs (i, j), i < j, of coordinates that both break the
/// symmetry (the module's "The partnered pairs").
///
/// A coordinate breaks it when its report's population is past
/// [`POPULATED`] of the **largest** scale over every coordinate's report.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::breaking_pairs;
/// use fb_mrpt::nevpt2::sc_hvp::EmptyReport;
///
/// let report = |population: f64, scale: f64| EmptyReport { population, scale, ..EmptyReport::default() };
/// // A translation's round-off population against its own round-off
/// // scale breaks nothing against the vibrations' scale.
/// let reports = [report(1.0, 2.0), report(1e-29, 1e-28), report(0.5, 1.0), report(0.0, 1.0)];
/// assert_eq!(breaking_pairs(&reports), vec![(0, 2)]);
/// ```
#[must_use]
pub fn breaking_pairs(reports: &[EmptyReport]) -> Vec<(usize, usize)> {
    let scale = reports.iter().fold(0.0_f64, |s, r| s.max(r.scale));
    let breaks: Vec<bool> = reports
        .iter()
        .map(|r| r.population > POPULATED * scale)
        .collect();
    let mut pairs = Vec::new();
    for j in 0..reports.len() {
        for i in 0..j {
            if breaks[i] && breaks[j] {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// What SC's product is taken at, as [`sc_hessian_product`] takes it.
#[derive(Clone, Copy)]
pub struct ScPoint<'a> {
    /// The functional's shape.
    pub f: &'a Functional,
    /// h, `n_mo²`.
    pub h_mo: Part<'a, f64>,
    /// B, `n_aux n_mo²`.
    pub b_mo: Part<'a, f64>,
    /// The unit root.
    pub vector: Part<'a, f64>,
    /// The α and β strings.
    pub strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The fixed multipliers, `n_mo²`.
    pub z: Part<'a, f64>,
    /// The class walks' batch.
    pub batch: Batch,
}

/// One coordinate's tangent on gpu0.
#[derive(Clone, Copy)]
pub struct Tangent<'a> {
    /// ḣ, `n_mo²`.
    pub h_dot: Part<'a, f64>,
    /// Ḃ, `n_aux n_mo²`.
    pub b_dot: Part<'a, f64>,
    /// ċ, a [`ScPoint::vector`]'s.
    pub c_dot: Part<'a, f64>,
}

/// What a pair runs through.
pub struct ScRun<'a, 's, H, P, S> {
    /// The sigma.
    pub sigma: &'a mut Sigma<'s>,
    /// The host end,
    /// [`sc_hessian_product_scratch`](super::super::hessian_product::sc_hessian_product_scratch)'s.
    pub host: &'a mut Option<H>,
    /// The host work, its too.
    pub work: &'a mut [f64],
    /// One direction's product, [`product_len`].
    pub product: &'a mut P,
    /// The device scratch, its at two sets.
    pub scratch: &'a mut S,
}

/// What the partnered pairs found, taken a pair at a time.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::PartneredPairs;
///
/// // No pair taken, none refused.
/// assert_eq!(PartneredPairs::default().defect().unwrap(), 0.0);
/// ```
#[derive(Clone, Debug, Default)]
pub struct PartneredPairs {
    defect: f64,
    refused: String,
}

impl PartneredPairs {
    /// Returns the elements (i, j) and (j, i) of the pair `[i, j]` as each
    /// other's partners, its `tangents` t_i and t_j; `None` where the walk
    /// refuses the pair, which is then named by [`PartneredPairs::defect`].
    ///
    /// Each element is one call of [`sc_hessian_product`]: along t_j
    /// partnered by t_i read against t_i, then the other way round.
    ///
    /// # Errors
    /// [`sc_hessian_product`]'s, but its `Numerical`, which is collected;
    /// `Unsupported` for an extent past the BLAS's 32-bit dispatch; a
    /// gemv's or a read's failure.
    ///
    /// # Panics
    /// If the host end is not home: an earlier read failed and took it.
    #[debug_requires(
        tangents.iter().all(|t| t.h_dot.len() == at.h_mo.len()
            && t.b_dot.len() == at.b_mo.len()
            && t.c_dot.len() == at.vector.len()),
        "each tangent is one coordinate's"
    )]
    #[debug_requires(
        le!(product_len(at.f, at.vector.len()), run.product.len()),
        "the product's room holds one direction's"
    )]
    #[track_caller]
    pub fn take<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        gpu: &GpuResources,
        at: &ScPoint<'_>,
        [i, j]: [usize; 2],
        tangents: [Tangent<'_>; 2],
        run: &mut ScRun<'_, '_, H, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    ) -> Result<Option<[f64; 2]>> {
        let [t_i, t_j] = tangents;
        let len = product_len(at.f, at.vector.len());
        let mut elements = [0.0; 2];
        for (at_element, (direction, partner)) in [(t_j, t_i), (t_i, t_j)].into_iter().enumerate() {
            let got = sc_hessian_product(
                gpu,
                at.f,
                (at.h_mo, at.b_mo),
                (&mut *run.sigma, at.strings),
                at.vector,
                at.z,
                at.batch,
                (direction.h_dot, direction.b_dot, direction.c_dot),
                (partner.h_dot, partner.b_dot, partner.c_dot),
                (&mut part_mut(run.product, 0, len), false),
                (&mut *run.host, &mut *run.work),
                run.scratch,
            );
            let got = match got {
                Ok(got) => got,
                Err(e) if e.kind == ErrorKind::Numerical => {
                    self.refused
                        .push_str(&format!("; ({i}, {j}): {}", e.message));
                    return Ok(None);
                }
                Err(e) => return Err(e),
            };
            for report in &got.reports {
                self.defect = report.defects.iter().fold(self.defect, |d, &x| d.max(x));
            }
            let mut one = part_mut(run.scratch, 0, 1);
            against(gpu, &partner, &part(run.product, 0, len), &mut one)?;
            elements[at_element] = read(gpu, run.host, &one)?[0];
        }
        Ok(Some(elements))
    }

    /// Returns the largest accepted pair's weighted defect, 0 when none.
    ///
    /// # Errors
    /// `Numerical` naming every refused pair with its message.
    pub fn defect(&self) -> Result<f64> {
        if self.refused.is_empty() {
            return Ok(self.defect);
        }
        Err(Error::numerical(format!(
            "nevpt2 SC Hessian: SC-NEVPT2 has no Hessian on these coordinate pairs: their empty \
             perturbers' energy is not a quadratic form on the pair{}",
            self.refused
        )))
    }
}

/// `one` = ⟨t, P⟩: `t`'s ḣ, Ḃ and ċ against one direction's ḣ̄, Λ̇ and ẏ,
/// which lie in that order at the head of its `product`.
fn against(
    gpu: &GpuResources,
    t: &Tangent<'_>,
    product: &Part<'_, f64>,
    one: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut from = 0;
    for (stack, beta) in [(&t.h_dot, 0.0), (&t.b_dot, 1.0), (&t.c_dot, 1.0)] {
        let len = stack.len();
        let n = blas_extent("nevpt2 SC Hessian: a field of a pair", len)?;
        let field = part(product, from, len);
        gpu.gemv(OP_T, n, 1, 1.0, stack, n, &field, beta, one)?;
        from += len;
    }
    Ok(())
}
