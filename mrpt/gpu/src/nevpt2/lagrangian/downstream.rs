//! Holds what follows any functional's adjoint, for NEVPT2's Lagrangians
//! and CASPT2's: the tenants, their layout, and the steps over them.
//!
//! - `spans`: the layout and its carve, [`Spans`].
//! - `steps`: [`Tenants::lend`], [`Tenants::inactive`], [`Tenants::phi`] and
//!   [`Tenants::respond`], their header the section "The downstream".
//! - `stages`: the steps' stages, one a right-hand side, a solve or a gate.
//! - `own_fock`: z^c and Φ of a Fock beside the point's.

use fb_ci::sigma::Sigma;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, OP_N, OP_T, Part, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::zvector::{BlockTenants, Dynamic, rotating_pairs};
use fb_mcscf::{coupled, home};

use super::GPU0;
#[cfg(doc)]
use super::Shape;
use super::gate::Gate;
use crate::functional::Functional;

pub(super) mod own_fock;
mod spans;
mod stages;
pub(super) mod steps;

pub use spans::Spans;
pub(super) use spans::Switches;

/// The downstream's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    /// The method its messages name ([`Shape::method`]).
    pub(super) method: &'static str,
    pub(super) f: Functional,
    pub(super) roots: usize,
    /// The seeds E\[W\] backwards takes at once, a ȳ each: one, but for NEVPT2's streamed layout at two.
    pub(super) seeds: usize,
    pub(super) dim: usize,
    pub(super) count: usize,
    pub(super) overlaps: Option<DeviceScratch<'a, f64>>,
    pub(super) y: DeviceScratch<'a, f64>,
    pub(super) a: DeviceScratch<'a, f64>,
    pub(super) z: DeviceScratch<'a, f64>,
    pub(super) w_act: DeviceScratch<'a, f64>,
    pub(super) packed: DeviceScratch<'a, f64>,
    pub(super) scratch: DeviceScratch<'a, f64>,
    pub(super) sigma: Sigma<'a>,
    pub(super) block: BlockTenants<'a>,
    /// [`Spans`]' `coupled`, carved: step 6 takes the coupled solve.
    pub(super) coupled: Option<(coupled::Tenants<'a>, DeviceScratch<'a, f64>)>,
    pub(super) host: Option<PinnedScratch<'a, f64>>,
    pub(super) work: PinnedScratch<'a, f64>,
    /// [`Spans`]' `gated`.
    pub(super) gated: bool,
    /// Whether a folded solve has said it skips the gate.
    pub(super) folded: bool,
    pub(super) gate: Option<Gate<'a>>,
    /// A control for the steps' tests, false when carved: true takes
    /// W′ = 0 in [`Tenants::respond`], q and u zero and the Z-vector
    /// the fixed-weight solve's (no `Dynamic` term in H̃; p and a
    /// still reported), the fixed-weight Lagrangian at the converged
    /// weights, which misses a dynamically weighted reference
    /// (`docs/nevpt2_gradient.md`, "The bars"); its gate's blocks are
    /// returned, not refused.
    #[doc(hidden)]
    pub without_q_and_u: bool,
}

impl Tenants<'_> {
    /// A of the functional and Φ, `n_mo²` column-major on gpu0, A_pq at
    /// `p + n_mo q`, after a Lagrangian.
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        part(&self.a, 0, self.a.len())
    }

    /// ȳ + y^c, raw, every root's CI vector's layout on gpu0, the first
    /// seed's, after a Lagrangian.
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        part(&self.y, 0, self.roots * self.dim)
    }

    /// The coupled solve's refusals, before anything is enqueued, on
    /// tenants laid out with it (`coupled`): `weights` that rotate a pair,
    /// `dynamic` weights or a `start`, none of which it takes
    /// (`fb_mcscf::coupled`, "Not taken").
    pub(super) fn refuse_coupled(&self, weights: &[f64], dynamic: bool, start: bool) -> Result<()> {
        if self.coupled.is_none() {
            return Ok(());
        }
        let what = if rotating_pairs(weights).any(|r| r) {
            format!("rotation rows, and the weights {weights:?} rotate a pair")
        } else if dynamic {
            "dynamic weights' term".to_owned()
        } else if start {
            "start λ₀".to_owned()
        } else {
            return Ok(());
        };
        Err(Error::config(format!(
            "{} QD Lagrangian: the coupled solve takes no {what}: lay the tenants out for the \
             block solve",
            self.method
        )))
    }

    /// M = Cᵀ ȳ over `roots`, the tenants' ȳ from its root `column`, `n × n`
    /// column-major on the host, M_ij = c_i · ȳ_j: one gemm on gpu0 and one
    /// read.
    fn overlaps(
        &mut self,
        held: &mut Held<'_>,
        roots: &Part<'_, f64>,
        column: usize,
    ) -> Result<Vec<f64>> {
        let (n, dim) = (roots.len() / self.dim, self.dim);
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        let ni = blas_extent("nevpt2 QD Lagrangian: the roots", n)?;
        let di = blas_extent("nevpt2 QD Lagrangian: n_det", dim)?;
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            roots,
            di,
            &part(&self.y, column * dim, n * dim),
            di,
            0.0,
            overlaps,
            ni,
        )?;
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n * n))?)?;
        let got = end[..n * n].to_vec();
        self.host = Some(end);
        Ok(got)
    }

    /// Gᵀ Z over the roots on the host, `dynamic`'s G against the solve's Z
    /// (`z_o`, over the pairs): Z up into the packed pairs, one gemv on
    /// gpu0 and one read.
    fn along_gradients(
        &mut self,
        held: &mut Held<'_>,
        dynamic: &Dynamic<'_>,
        z_o: &[f64],
    ) -> Result<Vec<f64>> {
        let (n, count) = (self.roots, self.count);
        let ni = blas_extent("nevpt2 QD Lagrangian: the roots", n)?;
        let ci = blas_extent("nevpt2 QD Lagrangian: the pairs", count)?;
        let gpu = held.gpu(GPU0);
        let mut end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        end[..count].copy_from_slice(z_o);
        end = turn_read!(gpu.stream().upload(&mut self.packed, end)?)?;
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        gpu.gemv(
            OP_T,
            ci,
            ni,
            1.0,
            &dynamic.gradients,
            ci,
            &part(&self.packed, 0, count),
            0.0,
            &mut part_mut(overlaps, 0, n),
        )?;
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n))?)?;
        let got = end[..n].to_vec();
        self.host = Some(end);
        Ok(got)
    }
}
