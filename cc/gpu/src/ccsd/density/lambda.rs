//! Forms Λ1's residual by aux batch, and its tangents.
//!
//! The deal and the gather of its shares, and the run of one GPU's share:
//! g1 ([`DensityPhase::run_lambda_share`]), its tangent in the integrals
//! ([`DensityPhase::run_lambda_x_share`]) and its tangent in t
//! ([`DensityPhase::run_lambda_t_share`]).

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::primitives::triangle_len;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Part};

use super::DensityPhase;
use super::batches::{Batch, Batched, FirstOrder, Sources};
use super::tangent::TangentSources;
use crate::ccsd::{Pinned, Share};

/// What g1's tangent in t reads beside a share's [`Sources`].
#[derive(Clone, Copy)]
pub struct TangentInT<'a> {
    /// The core Hamiltonian in the orbitals, `n_mo × n_mo` row-major on the
    /// host.
    pub h: &'a [f64],
    /// The ladder's part's tangent on the host, in the ladder's part's
    /// layout.
    pub lad_x: &'a [f64],
    /// `t1ˣ` on the device, in t1's layout.
    pub t1x: Part<'a, f64>,
    /// `t2ˣ` on the device, in t2's layout, with the pair symmetry.
    pub t2x: Part<'a, f64>,
}

impl DensityPhase {
    /// The host ends of Λ1's shares, dealt over `n` GPUs: element `k` is
    /// GPU `k`'s, what its
    /// [`run_lambda_share`](DensityPhase::run_lambda_share) takes, the
    /// batches `p ≡ k (mod n)` in order, each `n_act n_vir` doubles of
    /// `shares`, which holds [`batch_tasks`](DensityPhase::batch_tasks)
    /// times that and is not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(shares.len(), self.batch_tasks() * self.n_act * self.n_vir),
        "shares holds every batch's"
    )]
    #[must_use]
    pub fn deal_lambda<'a>(&self, n: usize, shares: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let len = self.n_act * self.n_vir;
        Self::deal_by(n, shares, self.batches().map(|_| len))
    }

    /// Enqueue one GPU's share of Λ1's residual on `gpu`'s stream and bring
    /// its shares down (`docs/ccsd_gradient.md`, "Λ"):
    ///
    /// ```text
    /// g1_ia = [𝒯(h)ᵀ D̃ − D̃ 𝒯(h)ᵀ + Σ_Q (B̃_Qᵀ Γ̃3_Q − Γ̃3_Q B̃_Qᵀ)]_ai
    /// ```
    ///
    /// Each batch forms its rows of B̃ and of Γ̃3 as
    /// [`run_share`](DensityPhase::run_share) does, every block (the ladder's
    /// part from `lad`), and in place of undressing them contracts them into
    /// its share, `n_act × n_vir` row-major into its host end; the first
    /// batch's adds h's term. Nothing of Γ̃3 outlives its batch.
    /// [`gather_lambda`](DensityPhase::gather_lambda) adds the shares.
    ///
    /// `h` is the core Hamiltonian in the orbitals, `n_mo × n_mo` row-major
    /// on the host; `tasks` as [`deal_lambda`](DensityPhase::deal_lambda)
    /// cut them; the rest as [`run_share`](DensityPhase::run_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(h.len(), self.n_mo() * self.n_mo()) && eq!(from.lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "h is n_mo × n_mo, lad n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(from.t1.len(), self.n_act * self.n_vir)
            && eq!(from.l1.len(), from.t1.len())
            && eq!(from.t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(from.l2.len(), from.t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&pinned.staging))
            && le!(self.landing_len(), HostSlice::len(&pinned.landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    pub fn run_lambda_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: Sources<'_>,
        h: &[f64],
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let from = Batched::of(from, Batch::Lambda(h));
        self.densities(share, pinned, from, scratch, None, tasks)
    }

    /// Enqueue one GPU's share of g1's tangent in its integrals at fixed t
    /// and λ on `gpu`'s stream and bring its shares down
    /// (`docs/ccsd_hessian.md`, "The first-order quantities"), with
    /// `Γ̃3[X]` the dressed Γ̃3 at X in every integral slot and `C(X, Y) =
    /// Σ_Q (X_Qᵀ Y_Q − Y_Q X_Qᵀ)_ai`:
    ///
    /// ```text
    /// g1ˣ_ia = [𝒯(h)ˣᵀ D̃ − D̃ 𝒯(h)ˣᵀ]_ai + C(B̃ˣ, Γ̃3[B̃]) + C(B̃, Γ̃3[B̃ˣ])
    /// ```
    ///
    /// D̃ holding no integral. Each batch forms its rows of B̃ and Γ̃3[B̃]
    /// as [`run_lambda_share`](DensityPhase::run_lambda_share) does, then
    /// `Γ̃3[B̃ˣ]` by the same ops over its rows of `B̃ˣ`, each Γ̃3 before
    /// any undressing, and contracts both into its share, the first
    /// batch's with 𝒯(h)ˣ's term; nothing first-order outlives its batch.
    /// [`gather_lambda`](DensityPhase::gather_lambda) adds the shares, as
    /// g1's.
    ///
    /// `first.rows` are along t1ˣ the commutator's `𝒯(Bˣ) + [B̃, x(t1ˣ)]`;
    /// their ov block is the undressed `Bˣ_ov`, which the dressing leaves.
    /// `first.lad_x` is
    /// [`run_ladder_x_share`](DensityPhase::run_ladder_x_share)'s without
    /// its tangent. The rest are
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s, at t.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(from.store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(from.store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(first.rows.len(), self.n_aux * self.n_mo() * self.n_mo())
            && eq!(first.h_x.len(), self.n_mo() * self.n_mo()),
        "B̃ˣ is n_aux × n_mo × n_mo, 𝒯(h)ˣ n_mo × n_mo"
    )]
    #[debug_requires(
        eq!(from.lad.len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(first.lad_x.len(), from.lad.len()),
        "lad and lad_x are n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(from.t1.len(), self.n_act * self.n_vir)
            && eq!(from.l1.len(), from.t1.len())
            && eq!(from.t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(from.l2.len(), from.t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&pinned.staging))
            && le!(self.landing_len(), HostSlice::len(&pinned.landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    pub fn run_lambda_x_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: Sources<'_>,
        first: FirstOrder<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let from = Batched::of(from, Batch::Tangent(first));
        self.densities(share, pinned, from, scratch, None, tasks)
    }

    /// The device scratch [`run_lambda_t_share`](DensityPhase::run_lambda_t_share)
    /// takes, in doubles: every slot of a batch with its twin, and the
    /// largest of the tangent's contractions' scratch.
    #[must_use]
    pub fn lambda_t_len(&self) -> usize {
        self.lambda_tangent_len(self.batch)
    }

    /// Enqueue one GPU's share of g1's tangent in t at fixed integrals and
    /// λ on `gpu`'s stream and bring its shares down
    /// (`docs/ccsd_hessian.md`, "The first-order quantities"),
    /// `∂g1/∂t · (t1ˣ, t2ˣ)`, ζˣ's singles: each op of
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s with its
    /// forward-mode twin, as [`Tangent`](crate::ccsd::hessian::density::Tangent)'s
    /// for Γ3, `t2ˣ` and `uˣ` in each t2 slot and `t1ˣ` through `xˣ = −t1ˣ`
    /// and `yˣ = t1ˣ` in every dressed block, the frozen rows' included,
    /// and in 𝒯(h). [`gather_lambda`](DensityPhase::gather_lambda) adds the
    /// shares, as g1's.
    ///
    /// `along.lad_x` is
    /// [`run_ladder_x_share`](DensityPhase::run_ladder_x_share)'s at
    /// `B̃_vv`'s tangent with t2ˣ; the scratch is
    /// [`lambda_t_len`](DensityPhase::lambda_t_len) doubles. The rest are
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(from.store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(from.store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(along.h.len(), self.n_mo() * self.n_mo())
            && eq!(from.lad.len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(along.lad_x.len(), from.lad.len()),
        "h is n_mo × n_mo, lad and its tangent n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(from.t1.len(), self.n_act * self.n_vir)
            && eq!(from.l1.len(), from.t1.len())
            && eq!(along.t1x.len(), from.t1.len())
            && eq!(from.t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(from.l2.len(), from.t2.len())
            && eq!(along.t2x.len(), from.t2.len()),
        "t1, λ1 and t1ˣ are n_act × n_vir, t2, λ2 and t2ˣ n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.lambda_t_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&pinned.staging))
            && le!(self.landing_len(), HostSlice::len(&pinned.landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    pub fn run_lambda_t_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: Sources<'_>,
        along: TangentInT<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let from = TangentSources {
            store: from.store,
            lad: from.lad,
            lad_x: along.lad_x,
            h: Some(along.h),
            inputs: [from.t1, from.t2, from.l1, from.l2, along.t1x, along.t2x],
        };
        self.twins(share, pinned, from, scratch, None, tasks)
    }

    /// g1 into `g1`, `n_act × n_vir` row-major, from every batch's share as
    /// [`deal_lambda`](DensityPhase::deal_lambda) cut them and
    /// [`run_lambda_share`](DensityPhase::run_lambda_share) (or a tangent's
    /// run) filled them, added in batch order, so the same whatever the GPU count.
    #[debug_requires(
        eq!(g1.len(), self.n_act * self.n_vir)
            && eq!(shares.len(), self.batch_tasks() * g1.len()),
        "g1 is n_act × n_vir, shares every batch's"
    )]
    pub fn gather_lambda(&self, shares: &[f64], g1: &mut [f64]) {
        g1.fill(0.0);
        for share in shares.chunks_exact(g1.len()) {
            g1.iter_mut().zip(share).for_each(|(g, s)| *g += s);
        }
    }
}
