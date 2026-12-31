//! Adds a Fock seed's own share to the orbital source term A, before z^c
//! is divided out of it (`docs/caspt2_gradient.md`, "f̄, z^c and Φ").

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, blas_extent, part, part_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::nevpt2::adjoint::Functional;

/// Adds `2 (f f̄ − f̄ f)` onto `a`, A of a functional's h̄ and Λ, which makes
/// it A of the functional and ⟨f̄, f⟩ together on every core–core and
/// virtual–virtual pair.
///
/// f turns with the orbitals of one inactive space, D invariant there, so
/// ⟨f̄, f⟩'s A on such a pair is the commutator's and takes no Fock build.
/// Off those pairs what is added is no derivative: [`multipliers`] reads
/// none of it. `fock` is f and `seed` f̄, each symmetric over every
/// orbital, the frozen core's included; `a` is column-major, A_pq at
/// `p + n_mo q`; `scratch` is left f f̄'s. Every array holds `n_mo²`
/// doubles on gpu0.
///
/// # Errors
/// `Unsupported` for an `n_mo` past the BLAS's 32-bit dispatch; an
/// enqueue's failure.
///
/// [`multipliers`]: super::multipliers
#[debug_requires(
    eq!(fock.len(), f.n_mo().pow(2)) && eq!(seed.len(), f.n_mo().pow(2)),
    "f and f̄ are n_mo²"
)]
#[debug_requires(
    le!(f.n_mo().pow(2), a.len()) && le!(f.n_mo().pow(2), scratch.len()),
    "A and the scratch hold n_mo²"
)]
#[track_caller]
pub fn add_seed_source(
    gpu: &GpuResources,
    f: &Functional,
    fock: &impl DeviceSlice<f64>,
    seed: &impl DeviceSlice<f64>,
    a: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = f.n_mo();
    let mi = blas_extent("the Fock seed's source: n_mo", m)?;
    let mut product = part_mut(scratch, 0, m * m);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        mi,
        mi,
        2.0,
        fock,
        mi,
        seed,
        mi,
        0.0,
        &mut product,
        mi,
    )?;
    // f̄ f is the product's transpose, f and f̄ symmetric.
    let mut a = part_mut(a, 0, m * m);
    let (product, whole) = (part(&product, 0, m * m), Block::whole(&[m, m]));
    permute(gpu, 1.0, (&product, &whole), 1.0, (&mut a, &whole))?;
    let transposed = whole.permuted(&[1, 0]);
    permute(gpu, -1.0, (&product, &transposed), 1.0, (&mut a, &whole))
}
