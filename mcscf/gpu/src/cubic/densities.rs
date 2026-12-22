//! The cubic's first-order densities 𝔡^z (`docs/casscf_cubic.md`, "A
//! state average's root", each group by its densities), held in the
//! Hessian's generator-plus-base form, never as a store: one [`FirstOrder`] is a generator M acting on
//! every index of base RDMs at ω = 1, along C → C (1 + ε M), plus
//! transition RDMs at fixed orbitals and ω = 0.
//!
//! | Density | Generator | Base | Transition |
//! |---|---|---|---|
//! | ∂_λ 𝔡_r·a, root r along a ([`FirstOrder::rotation`]) | K_a, a's orbital pairs unpacked | root r's (γ_r, Γ_r) | `⟨a_r\|E\|c_r⟩ + ⟨c_r\|E\|a_r⟩`, `a_r` a's change of root r ([`sa_terms::Tenants::z_c`](crate::sa_terms::Tenants::z_c) at one-hot weights) |
//! | the Hessian's 𝔡_ζ at the weights w ([`FirstOrder::rotation`]) | K_ζ | the average's (γ̄, Γ̄) | `Σ_r w_r (⟨ζ_r\|E\|c_r⟩ + ⟨c_r\|E\|ζ_r⟩)`, `z_c`'s at w |
//! | 𝔡 ∘ τ^z ([`FirstOrder::transformed`]) | τ^z, symmetric | 𝔡's (γ, Γ) | none |
//!
//! 𝔡 ∘ τ^z joins k = 2's explicit pass alone, not its connection terms
//! ([`FirstOrder::explicit_only`]): `exy`'s rotation leans on the
//! generator's antisymmetry and never sees τ. The explicit pass
//! ([`FirstOrder::explicit`]) is linear in the density:
//! [`hessian_explicit::Tenants::rotated`] at (M, base) plus
//! [`hessian_explicit::Tenants::build`] at the transition with ω = 0, no
//! pass or kernel of its own.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::hessian_explicit::{self, Pieces};

/// One first-order density, every array the caller's: the orbitals and the
/// generator on gpu0, the RDMs on the host in `make_rdm12`'s spin-summed
/// convention (`γ_tu` at `t + n_act u`, `Γ_tuvw` at
/// `t + n_act (u + n_act (v + n_act w))`).
#[derive(Clone, Copy)]
pub struct FirstOrder<'a> {
    /// The orbitals it is at, `n_ao × n_mo` column-major: C, or a
    /// displaced C (1 + s M′) of a caller's stencil.
    pub orbitals: Part<'a, f64>,
    /// M, `n_mo × n_mo` column-major over C's columns: the density moves
    /// as C → C (1 + ε M).
    pub generator: Part<'a, f64>,
    /// The base (γ, Γ) M acts on, at ω = 1.
    pub base: (&'a [f64], &'a [f64]),
    /// The transition (γ_T, Γ_T) at fixed orbitals and ω = 0.
    pub transition: Option<(&'a [f64], &'a [f64])>,
    /// Whether the density joins the explicit pass alone: 𝔡 ∘ τ^z.
    pub explicit_only: bool,
}

impl<'a> FirstOrder<'a> {
    /// A rotation's density: K, antisymmetric, on `base`, plus
    /// `transition`, the module table's ∂_λ 𝔡_r·a and 𝔡_ζ.
    #[must_use]
    pub fn rotation(
        orbitals: Part<'a, f64>,
        kappa: Part<'a, f64>,
        base: (&'a [f64], &'a [f64]),
        transition: (&'a [f64], &'a [f64]),
    ) -> FirstOrder<'a> {
        FirstOrder {
            orbitals,
            generator: kappa,
            base,
            transition: Some(transition),
            explicit_only: false,
        }
    }

    /// The one-index transformed density 𝔡 ∘ τ, `τ D + D τᵀ` and τ on every
    /// index of Γ: τ, symmetric, on `base`, explicit-only.
    #[must_use]
    pub fn transformed(
        orbitals: Part<'a, f64>,
        tau: Part<'a, f64>,
        base: (&'a [f64], &'a [f64]),
    ) -> FirstOrder<'a> {
        FirstOrder {
            orbitals,
            generator: tau,
            base,
            transition: None,
            explicit_only: true,
        }
    }

    /// The explicit pass's five pieces at the density into `into`, each
    /// where [`hessian_explicit::Tenants::build`] leaves it:
    /// `explicit`'s [`rotated`](hessian_explicit::Tenants::rotated) at
    /// (M, base) with no base of its own, then, with a transition,
    /// [`build`](hessian_explicit::Tenants::build) at it with ω = 0 into
    /// `spare`, added to `into`. `explicit` is laid out with its rotation
    /// for these orbitals and every atom; `store` and `partner` are the
    /// host's `n_aux × n_occ × n_mo`, the transition's pass taking their
    /// `n_aux × n_occ²` heads. Every other argument is `rotated`'s.
    ///
    /// # Errors
    /// `rotated`'s and `build`'s.
    ///
    /// # Panics
    /// As `rotated`'s and `build`'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's passes, the spaces, the fit, the store and where each piece goes"
    )]
    #[track_caller]
    pub fn explicit(
        &self,
        explicit: &mut hessian_explicit::Tenants<'_>,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (n_core, n_act): (usize, usize),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (into, spare): (Pieces<'_>, Pieces<'_>),
    ) -> Status {
        let n_mo = self.orbitals.len() / dims.n_ao;
        explicit.rotated(
            manager,
            (dims, bases),
            held,
            (self.orbitals, n_mo),
            (n_core, n_act),
            self.base,
            None,
            (metric, m1),
            self.generator,
            (&mut *store, &mut *partner),
            Pieces {
                three_center: &mut *into.three_center,
                cross_coulomb: &mut *into.cross_coulomb,
                cross_exchange: &mut *into.cross_exchange,
                cross_active: &mut *into.cross_active,
                w: &mut *into.w,
            },
        )?;
        let Some((gamma, gamma2)) = self.transition else {
            return Ok(());
        };
        let head = dims.n_aux * (n_core + n_act) * (n_core + n_act);
        explicit.build(
            manager,
            (dims, bases),
            held,
            (self.orbitals, n_mo),
            (n_core, n_act),
            (gamma, gamma2, 0.0),
            (metric, m1),
            (&mut store[..head], &mut partner[..head]),
            Pieces {
                three_center: &mut *spare.three_center,
                cross_coulomb: &mut *spare.cross_coulomb,
                cross_exchange: &mut *spare.cross_exchange,
                cross_active: &mut *spare.cross_active,
                w: &mut *spare.w,
            },
        )?;
        for (to, from) in [
            (into.three_center, &*spare.three_center),
            (into.cross_coulomb, &*spare.cross_coulomb),
            (into.cross_exchange, &*spare.cross_exchange),
            (into.cross_active, &*spare.cross_active),
            (into.w, &*spare.w),
        ] {
            for (t, f) in to.iter_mut().zip(from) {
                *t += f;
            }
        }
        Ok(())
    }
}
