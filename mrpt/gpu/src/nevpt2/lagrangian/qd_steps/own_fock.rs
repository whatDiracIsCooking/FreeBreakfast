//! Holds z^c and Φ of a functional that reads a Fock of its own beside
//! f^SA, taken inside the caller's adjoint
//! (`docs/caspt2_gradient.md`, "XDW and RMS").
//!
//! It is [`Tenants::inactive`](super::super::Tenants::inactive)'s step at
//! h, B, h̄ and Λ whole on gpu0 in the Fock's own frame: A there is two
//! products of theirs, no manager's pass, so it runs on the one GPU's guard
//! while the caller holds the rest of the tenants
//! ([`Lent`](super::super::Lent)).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, blas_extent, part, part_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::home;
use fb_recipes::einsum::{Block, permute};

use super::super::{FockSeed, FockTerms};
use super::stages::seeded_multipliers;
use crate::integrals::{BMo, BRead};
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::zc;

/// The tenants an own Fock's z^c and Φ take, lent beside the caller's
/// ([`Lent`](super::super::Lent)).
pub struct OwnFocks<'t, 'a> {
    pub(super) method: &'static str,
    pub(super) f: Functional,
    pub(super) a: PartMut<'t, f64>,
    pub(super) z: PartMut<'t, f64>,
    pub(super) w_act: PartMut<'t, f64>,
    pub(super) work: &'t mut PinnedScratch<'a, f64>,
}

/// A Fock of its own and where it is taken: everything on gpu0, in the
/// frame it is canonical in.
#[derive(Clone, Copy)]
pub struct OwnFock<'f> {
    /// h, `n_mo²`.
    pub h: Part<'f, f64>,
    /// B, `[p][q][Q]` over every orbital.
    pub b: Part<'f, f64>,
    /// The α and the β strings.
    pub strings: (&'f DeviceStringSet<'f>, &'f DeviceStringSet<'f>),
    /// The weights of its density over `vectors`, summing to 1.
    pub weights: &'f [f64],
    /// A CI vector a weight, side by side.
    pub vectors: Part<'f, f64>,
    /// ε over every orbital, the Fock's diagonal; the active ones unread.
    pub epsilon: &'f [f64],
    /// The Fock and the functional's bar on it.
    pub seed: FockSeed<'f>,
}

/// What an own Fock's Φ adds onto, and the caller's ends.
pub struct OwnBars<'o, 's, H> {
    /// h̄ and Λ of the functional whole in the frame, which z^c is formed
    /// from.
    pub h_bar: PartMut<'o, f64>,
    /// Λ, B's layout.
    pub lambda: PartMut<'o, f64>,
    /// The bar on [`OwnFock::vectors`].
    pub y: PartMut<'o, f64>,
    /// The sigma over the strings, left with 𝒲's operator.
    pub sigma: &'o mut Sigma<'s>,
    /// The host end, [`zc::adjoint_batched_scratch`]'s doubles and `n_mo²`
    /// at least, left home.
    pub host: &'o mut Option<H>,
    /// Device scratch, [`zc::adjoint_batched_scratch`]'s at least.
    pub scratch: PartMut<'o, f64>,
}

/// What [`OwnFocks::inactive`] returns beside the bars it adds onto.
#[derive(Clone, Debug)]
pub struct OwnInactive {
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ = ⟨f̄ + z^c, f⟩.
    pub phi: f64,
    /// 𝒲 = ∂Φ/∂D over the active block, `n_act²`, symmetric.
    pub w: Vec<f64>,
}

impl OwnFocks<'_, '_> {
    /// z^c of `of`'s Fock into `inactive`, `n_mo²` in its frame without f̄,
    /// and Φ = ⟨f̄ + z^c, f⟩ backwards onto `onto`: h̄ gains z, Λ gains Λ^Φ
    /// and ȳ gains y^c, raw.
    ///
    /// # Errors
    /// [`zc::multipliers`]' (`Numerical` for a near-degenerate inactive pair
    /// A resolves) and [`zc::adjoint_batched`]'s; a read's or an enqueue's
    /// failure.
    ///
    /// # Panics
    /// If the host end is not home: an earlier read failed and took it.
    #[debug_requires(
        eq!(of.h.len(), self.f.n_mo().pow(2)) && eq!(onto.h_bar.len(), of.h.len())
            && eq!(inactive.len(), of.h.len()),
        "h, h̄ and z^c are n_mo²"
    )]
    #[debug_requires(
        eq!(of.b.len(), self.f.counts.aux * of.h.len()) && eq!(onto.lambda.len(), of.b.len()),
        "B and Λ are n_mo² n_aux"
    )]
    #[debug_requires(eq!(of.epsilon.len(), self.f.n_mo()), "an energy an orbital")]
    #[track_caller]
    pub fn inactive<H>(
        &mut self,
        gpu: &GpuResources,
        of: &OwnFock<'_>,
        mut onto: OwnBars<'_, '_, H>,
        inactive: &mut [f64],
    ) -> Result<OwnInactive>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        self.source(gpu, of, &onto.h_bar, &onto.lambda)?;
        let terms = FockTerms {
            epsilon: of.epsilon,
            seed: Some(of.seed),
            column: 0,
            weighted: false,
        };
        let into = [&mut self.a, &mut self.z];
        let f = &self.f;
        let multipliers =
            seeded_multipliers(gpu, self.method, f, &terms, into, onto.host, inactive)?;

        let _phi = scope!("z^c adjoint");
        let phi = zc::adjoint_batched(
            gpu,
            f,
            (of.h, BRead::Lent(BMo::Device(of.b))),
            (onto.sigma, of.strings),
            (of.weights, of.vectors),
            part(&self.z, 0, self.z.len()),
            (
                &mut onto.h_bar,
                &mut onto.lambda,
                &mut onto.y,
                &mut self.w_act,
            ),
            (onto.host, &mut self.work[..]),
            &mut onto.scratch,
        )?;
        let end = home(onto.host, "an own Fock's");
        let end = turn_read!(gpu.stream().download(end, &self.w_act)?)?;
        let w = end[..self.w_act.len()].to_vec();
        *onto.host = Some(end);
        Ok(OwnInactive {
            multipliers,
            phi,
            w,
        })
    }

    /// A = X − Xᵀ, X = 2 h h̄ + 2 Σ_L B^L Λ_L, into the tenants' A, X left
    /// in their z.
    #[track_caller]
    fn source(
        &mut self,
        gpu: &GpuResources,
        of: &OwnFock<'_>,
        h_bar: &impl DeviceSlice<f64>,
        lambda: &impl DeviceSlice<f64>,
    ) -> Status {
        let _source = scope!("orbital source");
        let m = self.f.n_mo();
        let mi = blas_extent("an own Fock's source: n_mo", m)?;
        let qm = blas_extent("an own Fock's source: n_aux n_mo", self.f.counts.aux * m)?;
        let x = &mut self.z;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qm, 2.0, &of.b, qm, lambda, qm, 0.0, x, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &of.h, mi, h_bar, mi, 1.0, x, mi,
        )?;
        let whole = Block::whole(&[m, m]);
        gpu.stream().copy_device(&mut self.a, &*x)?;
        let (from, a) = (part(&*x, 0, m * m), &mut part_mut(&mut self.a, 0, m * m));
        permute(
            gpu,
            -1.0,
            (&from, &whole.permuted(&[1, 0])),
            1.0,
            (a, &whole),
        )
    }
}
