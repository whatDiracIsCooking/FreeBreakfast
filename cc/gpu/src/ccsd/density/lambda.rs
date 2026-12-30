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
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, part,
};

use super::DensityPhase;
use super::batches::{Batch, FirstOrder, Sources};
use super::ops::{Pinned, Share};
use super::tangent::TangentSources;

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
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(h.len(), self.n_mo() * self.n_mo()) && eq!(lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "h is n_mo × n_mo, lad n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn run_lambda_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: &[f64],
        h: &[f64],
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let amplitudes = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
        ];
        let share = Share {
            k: share.0,
            n_gpus: share.1,
            gpu,
            ring,
        };
        let from = Sources {
            store,
            lad,
            batch: Batch::Lambda(h),
            amplitudes,
        };
        self.densities(
            share,
            Pinned { staging, landing },
            from,
            scratch,
            None,
            tasks,
        )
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
    /// `first` is the first-order dressed rows `B̃ˣ`, in Γ3's layout
    /// ([`deal_batches`](DensityPhase::deal_batches)), along t1ˣ the
    /// commutator's `𝒯(Bˣ) + [B̃, x(t1ˣ)]`; their ov block is the undressed
    /// `Bˣ_ov`, which the dressing leaves. `lad_x` is the ladder's part at
    /// `B̃ˣ_vv`, in `lad`'s layout
    /// ([`run_ladder_x_share`](DensityPhase::run_ladder_x_share) without
    /// its tangent); `h_x` is 𝒯(h)ˣ, `n_mo × n_mo` row-major. The rest are
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s, at t.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(first.len(), self.n_aux * self.n_mo() * self.n_mo())
            && eq!(h_x.len(), self.n_mo() * self.n_mo()),
        "B̃ˣ is n_aux × n_mo × n_mo, 𝒯(h)ˣ n_mo × n_mo"
    )]
    #[debug_requires(
        eq!(lad.0.len(), self.n_aux * self.n_vir * self.n_vir) && eq!(lad.1.len(), lad.0.len()),
        "lad and lad_x are n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn run_lambda_x_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: (&[f64], &[f64]),
        first: &[f64],
        h_x: &[f64],
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let amplitudes = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
        ];
        let share = Share {
            k: share.0,
            n_gpus: share.1,
            gpu,
            ring,
        };
        let batch = Batch::Tangent(FirstOrder {
            rows: first,
            lad_x: lad.1,
            h_x,
        });
        let from = Sources {
            store,
            lad: lad.0,
            batch,
            amplitudes,
        };
        self.densities(
            share,
            Pinned { staging, landing },
            from,
            scratch,
            None,
            tasks,
        )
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
    /// `lad` is the ladder's part at t and its tangent, both in `lad`'s
    /// layout of [`run_lambda_share`](DensityPhase::run_lambda_share), the
    /// tangent [`run_ladder_x_share`](DensityPhase::run_ladder_x_share)'s
    /// at `B̃_vv`'s tangent with t2ˣ; `t1x` and `t2x` are t1's and t2's
    /// layouts, `t2x` with the pair symmetry; the scratch is
    /// [`lambda_t_len`](DensityPhase::lambda_t_len) doubles. The rest are
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(h.len(), self.n_mo() * self.n_mo())
            && eq!(lad.0.len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(lad.1.len(), lad.0.len()),
        "h is n_mo × n_mo, lad and its tangent n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t1x.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len())
            && eq!(t2x.len(), t2.len()),
        "t1, λ1 and t1ˣ are n_act × n_vir, t2, λ2 and t2ˣ n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.lambda_t_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn run_lambda_t_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: (&[f64], &[f64]),
        h: &[f64],
        (t1, t2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (l1, l2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (t1x, t2x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let inputs = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
            part(t1x, 0, t1x.len()),
            part(t2x, 0, t2x.len()),
        ];
        let share = Share {
            k: share.0,
            n_gpus: share.1,
            gpu,
            ring,
        };
        let from = TangentSources {
            store,
            lad: lad.0,
            lad_x: lad.1,
            h: Some(h),
            inputs,
        };
        self.twins(
            share,
            Pinned { staging, landing },
            from,
            scratch,
            None,
            tasks,
        )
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
