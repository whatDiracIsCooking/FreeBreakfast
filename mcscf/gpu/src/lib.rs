//! The CASSCF's orbital side on one GPU's guard, gpu0's in a run: the
//! packed order of the non-redundant orbital pairs, pack and unpack
//! between it and the full `nmo × nmo` matrix ([`orbital_pairs`]), the
//! rotation `exp(κ)` of a full real antisymmetric κ ([`rotation`]), and
//! the energy, the Fock matrices and the orbital gradient at fixed
//! orbitals and RDMs ([`fock`]), whose one J/K call is the SCF's
//! `EriManager`'s, and the orbital Hessian at fixed CI, its product a
//! `fb_recipes::LinearOperator` with a J/K call a column ([`hessian`]),
//! and the orbital Hessian with the CI relaxed, H's product plus the CI's
//! response through `fb-ci`'s sigma and RDMs ([`relaxed_hessian`]); and
//! the two-step, state-averaged CASSCF loop over them ([`solve`]), its
//! step `fb-orbital-opt`'s TRAH over the CI-relaxed Hessian, and the
//! canonical core and virtual orbitals at its solution
//! ([`solve::Tenants::canonicalize`]), its weights fixed or set from the
//! roots' energies ([`dynamic_weights`]); and one root's Lagrange multipliers
//! over that Hessian, the Z-vector, and the Hessian's CP columns in one
//! block solve ([`zvector`]), and with dynamic weights
//! every root's and the correction their response adds to a functional's
//! mix ([`dynamic_response`]), and the W′ and W″ terms they add to a
//! root's Hessian, host arithmetic ([`dynamic_hessian`]), and a state average's parameter third
//! derivative along a fixed z as an action ([`third_derivative`]), and the
//! eliminated pairs of its roots, their couplings and each root's term
//! ([`root_rotation`]), and a state-averaged root's L_xλ, the caller's
//! right-hand side plus I^x z ([`sa_terms`]), and the DF second derivative
//! at a caller's MO adjoint, Σ h̄ h^xy + Σ Λ B^xy ([`adjoint_xy`]), and its
//! third, Σ h̄ h^xyz + Σ Λ B^xyz ([`adjoint_xyz`]), and
//! the CP-CASSCF response's shared pieces, its terms' names, Λ's columns
//! on the host and the field's dipole products ([`hessian_response`]), and
//! the DF-CASSCF Hessian's body, a state average's root's tenants and
//! passes ([`df_hessian`]). The
//! orbitals are rotated as `C exp(κ)`, κ unpacked from the step TRAH takes
//! over the pairs.
//! Beside the loop, the CASCI at fixed orbitals ([`casci`]), the body of
//! `fb-steps`' `[casci]`, so the steps hold their wiring alone; and the
//! spec of a restricted active space and its refusals ([`ras`]), whose
//! subspaces the pairs pack across; and the dipoles between two sets of
//! roots over one set of orbitals ([`transition_dipoles`]), and the
//! overlaps between the roots of two solutions, each over its own
//! orbitals and basis ([`state_overlap`]), or over orbitals that follow
//! the nuclei ([`followed`]).
//! It ports `cpp-final:src/response` and `cpp-final:src/mcscf`, one
//! module at a time; the perturbation theories over its references are
//! `fb-mrpt`'s.
//!
//! **It knows nothing of a step of the run's graph**: it takes device
//! slices, the dimensions of the three spaces and, for the Fock, the
//! manager and its active-space integrals, and for the relaxed Hessian
//! and the loop the CI's sigmas, string sets and roots, and allocates
//! nothing: its scratch is the caller's lease, laid out in `mem_budget`.
//! **One crate, not a module of a neighbour** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): it links,
//! through `fb-core-gpu`, where `fb-core` beside it does not, and
//! `fb-orbital-opt`, the SCF's optimiser, which it shares no code with,
//! has a different set of dependents (`fb-scf`).

#![forbid(unsafe_code)]

pub mod adjoint_xy;
pub mod adjoint_xyz;
pub mod canonical;
pub mod casci;
pub mod coupled;
pub mod cubic;
pub mod derivative;
pub mod df_cubic;
pub mod df_hessian;
pub mod dynamic_hessian;
pub mod dynamic_response;
pub mod dynamic_weights;
pub mod exy;
pub mod fock;
pub mod followed;
pub mod fourth_derivative;
pub mod gradient;
pub mod hessian;
pub mod hessian_explicit;
pub mod hessian_response;
pub mod nac;
pub mod orbital_pairs;
pub mod ras;
pub mod relaxed_hessian;
pub mod root_rotation;
pub mod rotation;
pub mod sa_terms;
pub mod solve;
pub mod state_overlap;
#[cfg(feature = "test-support")]
pub mod testing;
pub mod third_derivative;
pub mod transition_dipoles;
pub mod transport;
pub mod zeta_terms;
pub mod zvector;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{OP_N, OP_T, PartMut, RIGHT, split_at_mut};

/// `x` as a BLAS dimension or increment. A product is formed in `usize`
/// and handed whole: each is the length of a buffer that exists, or a
/// factor of one, so the `usize` product itself does not wrap.
pub(crate) fn as_i32(x: usize) -> Result<i32> {
    i32::try_from(x).map_err(|_| Error::unsupported(format!("an extent of {x} is past BLAS's i32")))
}

/// `x` as a batched call's stride.
pub(crate) fn as_i64(x: usize) -> Result<i64> {
    i64::try_from(x).map_err(|_| Error::unsupported(format!("a stride of {x} is past BLAS's i64")))
}

/// Take a host end home: a tenants' host end is `None` once a read has
/// failed, which took it with it.
///
/// # Panics
/// On an end that is not home, naming it as `what`.
pub fn home<T>(end: &mut Option<T>, what: &str) -> T {
    end.take()
        .unwrap_or_else(|| panic!("the {what}'s host end is home: no earlier read failed"))
}

/// `of` cut into runs of `lens`, one after another from its start, handed
/// to `go` as one slice, after `done`'s, which a first call passes empty.
pub fn cut<'a, R>(
    mut of: PartMut<'a, f64>,
    lens: &[usize],
    done: Vec<PartMut<'a, f64>>,
    go: impl for<'x> FnOnce(&mut [PartMut<'x, f64>]) -> R,
) -> R {
    match lens.split_first() {
        None => {
            let mut done = done;
            go(&mut done)
        }
        Some((&len, rest)) => {
            let (head, tail) = split_at_mut(&mut of, len);
            let mut done: Vec<PartMut<'_, f64>> = done;
            done.push(head);
            cut(tail, rest, done, go)
        }
    }
}
