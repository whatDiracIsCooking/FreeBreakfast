//! Holds the first-order densities (`docs/ccsd_hessian.md`, "The first-order
//! quantities", "The Hessian").
//!
//! They are the unrelaxed D and Γ3's two families at first order, returned
//! apart, since the Hessian weights them apart.
//!
//! - **The tangent in t**, `𝒟^(x) = (∂D/∂t · t^x, ∂Γ3/∂t · t^x)` at fixed
//!   B and λ, is [`Tangent`]'s: the density phase's batch with `t^x` in
//!   each t slot in turn and the undressing's own derivative in `t1^x`.
//! - **The blocks' family**, `Γ3_rel[X] = Γ3[X] + Γ3z[X]` at `X = β^x`, is
//!   the plain phase's, Γ3 being linear in B at fixed t and λ:
//!   [`DensityPhase::run_share`] over X's three blocks for `Γ3[X]`, its `d`
//!   none, and [`separable`] over X's occupied blocks for `Γ3z[X]`.
//!
//! The ladder's part of each, `2 Σ_bd M_abcd B̃_Q,bd` differentiated, is
//! formed by row block apart, by [`DensityPhase::run_ladder_x_share`]: an
//! input of both, the tangent's `lad_x` (M^(x) against `B̃_vv` and M
//! against its tangent in `t1^x`) and `run_share`'s `lad` at X (M against
//! `𝒯(X)_vv` alone). Written from the safe wrappers alone.
//!
//! [`separable`]: crate::ccsd::relaxation::separable

#![forbid(unsafe_code)]

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::triangle_len;
use fb_core::{fits_i32, le, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Part};

use crate::ccsd::density::{DensityPhase, Sources, TangentSources};
use crate::ccsd::{Pinned, Share};

/// What a share of the tangent in t reads: the density phase's sources
/// and the direction `t^x`.
#[derive(Clone, Copy)]
pub struct AlongT<'a> {
    /// The MO store, the ladder's part, the amplitudes and the multipliers,
    /// as [`DensityPhase::run_share`] takes them.
    pub from: Sources<'a>,
    /// The ladder's first-order part, in the ladder's part's layout.
    pub lad_x: &'a [f64],
    /// `t1^x`, in `t1`'s layout.
    pub t1x: Part<'a, f64>,
    /// `t2^x`, in `t2`'s layout, with the pair symmetry.
    pub t2x: Part<'a, f64>,
}

/// The density phase's tangent in t at fixed B and λ, cut from the device
/// bytes its caller grants: the aux batch.
///
/// Every op of [`DensityPhase`]'s densities' family is linear or bilinear
/// in its operands, so its tangent is the op over each operand's tangent in
/// turn, each slot of the batch's scratch with a twin holding its tangent:
/// `t2^x` and `u^x` in u, F̄, X̄, Ȳ, W̄ and Ō, through Z and V, `t1^x`
/// through `x^x = −t^x`, `y^x = t^x` in the dressing `B̃ = x B y` and the
/// undressing `Γ3 = sym(xᵀ Γ̃3 yᵀ)`:
///
/// ```text
/// Γ3^(x)_Q = sym(x^xᵀ Γ̃3_Q yᵀ + xᵀ Γ̃3_Q y^xᵀ + xᵀ Γ̃3^(x)_Q yᵀ)        D^(x) the same over D̃
/// ```
///
/// A task is a batch of aux rows, formed, undressed and written by one
/// GPU, so no first-order `n_aux n_mo²` is whole on a device; D^(x) is
/// formed once a GPU and brought down where asked. The twins double the
/// plain phase's batch scratch.
///
/// ```
/// use fb_cc::ccsd::hessian::density::Tangent;
///
/// let (q, f, o, v) = (30, 1, 3, 6);
/// let tangent = Tangent::new(q, f, o, v, usize::MAX).unwrap();
/// assert_eq!((tangent.batch(), tangent.batch_tasks()), (30, 1));
/// let least = Tangent::least_bytes(q, f, o, v);
/// assert_eq!(Tangent::new(q, f, o, v, least).unwrap().batch(), 1);
/// let refused = Tangent::new(q, f, o, v, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&format!("{} bytes", least - 1)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tangent {
    phase: DensityPhase,
}

impl Tangent {
    /// The fewest device bytes the tangent runs at, a batch of one aux
    /// row; `usize::MAX` when a contraction's extents pass its gemm's.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual at least"
    )]
    #[must_use]
    pub fn least_bytes(n_aux: usize, n_frz: usize, n_act: usize, n_vir: usize) -> usize {
        match DensityPhase::tangent_cut(n_aux, n_frz, n_act, n_vir, usize::MAX) {
            Some(phase) => phase.tangent_len(1).saturating_mul(size_of::<f64>()),
            None => usize::MAX,
        }
    }

    /// The tangent over [`DensityPhase::new`]'s dimensions at the widest
    /// aux batch that fits `device_bytes`.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under [`least_bytes`](Tangent::least_bytes), naming
    /// both.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual at least"
    )]
    #[debug_requires(
        fits_i32!(n_aux) && fits_i32!(n_frz + n_act + n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    pub fn new(
        n_aux: usize,
        n_frz: usize,
        n_act: usize,
        n_vir: usize,
        device_bytes: usize,
    ) -> Result<Self> {
        let least = Self::least_bytes(n_aux, n_frz, n_act, n_vir);
        match DensityPhase::tangent_cut(n_aux, n_frz, n_act, n_vir, device_bytes) {
            Some(phase) if device_bytes >= least => Ok(Self { phase }),
            _ => Err(Error::config(format!(
                "the CCSD first-order density phase's grant is {device_bytes} bytes, under the {least} it runs at"
            ))),
        }
    }

    /// The aux rows a batch holds.
    #[must_use]
    pub fn batch(&self) -> usize {
        self.phase.batch()
    }

    /// The aux batches, the tasks.
    #[must_use]
    pub fn batch_tasks(&self) -> usize {
        self.phase.batch_tasks()
    }

    /// The device scratch [`run_share`](Tangent::run_share) takes, in
    /// doubles.
    #[must_use]
    pub fn device_len(&self) -> usize {
        self.phase.tangent_len(self.phase.batch())
    }

    /// The pinned staging [`run_share`](Tangent::run_share) takes, in
    /// doubles: the plain phase's at this batch.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.phase.staging_len()
    }

    /// The pinned landing [`run_share`](Tangent::run_share) takes, in
    /// doubles: the plain phase's at this batch.
    #[must_use]
    pub fn landing_len(&self) -> usize {
        self.phase.landing_len()
    }

    /// The host ends of Γ3^(x), dealt over `n` GPUs as
    /// [`DensityPhase::deal_batches`] deals Γ3, at this batch.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[must_use]
    pub fn deal_batches<'a>(&self, n: usize, g3: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        self.phase.deal_batches(n, g3)
    }

    /// Enqueue one GPU's share of the tangent on the share's stream and
    /// bring its rows of Γ3^(x) down, and D^(x) where asked, as
    /// [`DensityPhase::run_share`] brings down Γ3 and D: its `share`,
    /// `along.from`, `d` and `tasks` (cut by
    /// [`deal_batches`](Tangent::deal_batches)) are these, and the result
    /// its at fixed B, `lad` and λ differentiated along `along.t1x` and
    /// `along.t2x`. `along.lad_x` is added to Γ̃3^(x)'s virtual block
    /// before the undressing. The scratch, the staging and the landing are [`device_len`](Tangent::device_len),
    /// [`staging_len`](Tangent::staging_len) and
    /// [`landing_len`](Tangent::landing_len) doubles, none's contents read,
    /// both pinned buffers handed back, staging first.
    ///
    /// # Errors
    /// [`DensityPhase::run_share`]'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        {
            let [q, f, o, v] = self.phase.extents();
            let no = f + o;
            along.from.store[0].len() == q * triangle_len(no)
                && along.from.store[1].len() == q * v * no
                && along.from.store[2].len() == q * triangle_len(v)
        },
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        {
            let [q, _, _, v] = self.phase.extents();
            along.from.lad.len() == q * v * v && along.lad_x.len() == along.from.lad.len()
        },
        "lad and lad_x are n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        {
            let [_, _, o, v] = self.phase.extents();
            let Sources { t1, t2, l1, l2, .. } = along.from;
            t1.len() == o * v && l1.len() == t1.len() && along.t1x.len() == t1.len()
                && t2.len() == o * o * v * v && l2.len() == t2.len() && along.t2x.len() == t2.len()
        },
        "t1, λ1 and t1^x are n_act × n_vir, t2, λ2 and t2^x n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        d.as_ref().is_none_or(|d| {
            let [_, f, o, v] = self.phase.extents();
            d.len() == (f + o + v) * (f + o + v)
        }),
        "D^(x) is n_mo × n_mo"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&pinned.staging))
            && le!(self.landing_len(), HostSlice::len(&pinned.landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    pub fn run_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        along: AlongT<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let Sources {
            store,
            lad,
            t1,
            t2,
            l1,
            l2,
        } = along.from;
        let from = TangentSources {
            store,
            lad,
            lad_x: along.lad_x,
            h: None,
            inputs: [t1, t2, l1, l2, along.t1x, along.t2x],
        };
        self.phase
            .tangent_share(share, pinned, from, scratch, d, tasks)
    }
}
