//! The cubic's explicit pass, k = 3's (`docs/casscf_cubic.md`, "Steps"):
//! the third-derivative integrals contracted at a CASSCF gradient's
//! density `d = (D, Γ, ω)`, every fitted coefficient held fixed,
//!
//! ```text
//! ⟨I^(xyz), d⟩ = ⟨D, h^xyz⟩ + ω V_nn^xyz + Σ_P ⟨Γ_P, T_P^xyz⟩ + ⟨W, M^xyz⟩
//! ```
//!
//! h = T + V the one-electron integrals, T_P the three-centre `(mn|P)`
//! and M the metric `(P|Q)`. Γ is the gradient's store and Coulomb pairs
//! as [`crate::hessian_explicit`] hands them to [`EriManager::hessian`]
//! (`docs/casscf_gradient.md`, "The store and the pairs"), here to
//! [`EriManager::cubic`]; W is the fit's metric weight
//! [`crate::gradient::build`] leaves, and D its AO density. So the tensor
//! is the derivative along z of the Hessian's direct pass, its terms but
//! the cross terms, at the same fixed d. The overlap's `−⟨W_S, S^xyz⟩`
//! and the derivative of the store along the fit are not its.
//!
//! The terms, each written into the caller's work then added: the
//! manager's pass into `into` first, then on the host pool
//! [`kinetic_cubic_into`] and [`potential_en_cubic_into`] at D,
//! [`nuclear_repulsion_cubic_into`] at ω and [`metric_cubic_into`] at W.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic_into};
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{CoulombPair, CubicInto, EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;

/// `⟨I^(xyz), d⟩` into `into` (the module's sum), at `density` D
/// (column-major), the fit's metric weight `w`, ω, and the gradient's
/// `store` and `coulomb` pairs, which [`EriManager::cubic`] takes as
/// [`EriManager::hessian`] does. `term` is the host's work for one term.
/// `scratch` holds the
/// pass's tenants: the step's regions on every GPU hold
/// [`EriManager::cubic_scratch`]'s bytes at `coulomb`'s count, past the
/// scratch's own `past`. The manager is the SCF's, its passes over every
/// GPU with the GPU guards and the manager's in `held`; `bases` are the
/// orbital and aux sets it was built for, on `molecule`'s atoms.
///
/// # Errors
/// [`EriManager::cubic`]'s, `Unsupported` among them for a basis past the
/// cubic kernels ([`EriManager::cubic_reach`]) before anything is
/// launched.
///
/// # Panics
/// [`EriManager::cubic`]'s: the manager's state held elsewhere, or a
/// scratch carved by another kind of call.
#[debug_requires(
    eq!(molecule.natoms(), bases.0.natoms()),
    "the bases are placed on the molecule"
)]
#[debug_requires(
    eq!(density.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_aux * dims.n_aux),
    "D is n_ao² and W n_aux²"
)]
#[debug_requires(
    eq!(into.len(), (3 * molecule.natoms() as usize).pow(3)) && eq!(term.len(), into.len()),
    "the tensor and the work are (3 n_atom)³"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the manager's pass, the density's three parts and where the tensor goes"
)]
#[track_caller]
pub fn build(
    manager: &EriManager,
    (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
    (held, pool): (&mut Held<'_>, &HostPool),
    scratch: &mut ResidentScratch<'_>,
    (store, coulomb): (Store<'_>, &[CoulombPair<'_>]),
    (density, w, omega): (&[f64], &[f64], f64),
    (into, term): (&mut [f64], &mut [f64]),
) -> Status {
    manager.cubic(
        dims,
        bases,
        held,
        scratch,
        coulomb,
        store,
        CubicInto {
            three_center: into,
            exchange: None,
            hessian: None,
        },
    )?;
    let (basis, aux) = bases;
    let charges = point_charges(molecule);
    let add = |into: &mut [f64], term: &[f64], scale: f64| {
        for (t, x) in into.iter_mut().zip(term) {
            *t += scale * x;
        }
    };
    pool.install(|| {
        kinetic_cubic_into(basis, density, term);
        add(into, term, 1.0);
        potential_en_cubic_into(basis, &charges, density, term);
        add(into, term, 1.0);
        nuclear_repulsion_cubic_into(molecule, term);
        add(into, term, omega);
        metric_cubic_into(aux, w, term);
        add(into, term, 1.0);
    });
    Ok(())
}
