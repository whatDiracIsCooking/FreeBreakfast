//! The NEVPT2 cubic's own parts, for the steps to assemble
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "One root, assembled"): each `(3 n_atom)³` in the coordinates the
//! caller's stacks are in, at `(A n + B) n + C`, symmetric in (A, B, C)
//! by its sum over the six orderings.
//!
//! - [`rotation`]: eq. rot3, t's parts with κ and no second- or
//!   third-derivative integral, at N's adjoint and at each coordinate's
//!   first-order adjoint, and the CI vectors' jets.
//! - [`koo`]: eq. koo3, the κ_oo rows, what κ_oo adds to Ψ's third path
//!   derivative and the multiplier term past their parts along (κ_nr, c).
//! - [`eigenvalue`]: eq. qd3, a QD state's eigenvalue terms past term (i)
//!   from the couplings and the gaps, with its gap and mixing refusals.
//! - [`product`]: N‴ over every triple, `product_terms`, by polarization
//!   of a caller's second line tangent along t_A and t_A ± t_B, with SC's
//!   refusal of a coordinate that populates an empty perturber.
//! - [`skeleton_second`]: k = 2 of N, `adjoint_xy`'s build at each
//!   coordinate's first-order adjoint and its one-index term.
//! - [`dynamic`]: eq. dw3, the dynamic weights' W′, W″ and W‴ products
//!   and μ^C's, from per-root scalars.
//! - [`multiplier_z`]: the multiplier term's g_cas share over a run of C,
//!   the Hessian's Z terms at each λ^C.

pub mod dynamic;
pub mod eigenvalue;
pub mod koo;
pub mod product;
pub mod rotation;
pub mod skeleton_second;

use std::ops::Range;

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};

/// Σ_(AB|C) λ^C·D_AB g_cas over the coordinates C of `run`, added onto
/// `into`, `n³` at `(A n + B) n + C` (`docs/nevpt2_cubic.md`, "The 2n+1
/// form", "One root, assembled"'s `multiplier_z`). `z_terms` writes
/// coordinate C's λ^C·D_AB g_cas into `block`, `n²` at `A n + B`: the
/// Hessian's Z terms at λ^C
/// ([`sa_terms::Tenants::z_terms`](crate::sa_terms::Tenants::z_terms), the
/// operator built at λ^C), run at eq. koo3's λ̂^C = (Z^C + [κ_oo^C, Z],
/// z^C) for the term along (κ_nr, c).
///
/// ```
/// use fb_mcscf::nevpt2::cubic::multiplier_z;
///
/// // One coordinate's block lands in each of its three splits.
/// let n = 2;
/// let mut into = vec![0.0; n * n * n];
/// let mut block = vec![0.0; n * n];
/// multiplier_z(1..2, &mut block, |_, b| { b.fill(1.0); Ok(()) }, &mut into)?;
/// assert_eq!(into, [0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 3.0]);
/// # Ok::<(), fb_core::error_handling::Error>(())
/// ```
///
/// # Errors
/// `z_terms`' first failure, with `into` holding the coordinates before it.
#[debug_requires(
    eq!(into.len(), block.len() * block.len().isqrt()),
    "the block is n² and into n³"
)]
#[debug_requires(
    le!(run.end, block.len().isqrt()),
    "the run is of the n coordinates"
)]
pub fn multiplier_z<F>(
    run: Range<usize>,
    block: &mut [f64],
    mut z_terms: F,
    into: &mut [f64],
) -> Status
where
    F: FnMut(usize, &mut [f64]) -> Status,
{
    let n = block.len().isqrt();
    for c in run {
        z_terms(c, block)?;
        for a in 0..n {
            for b in 0..n {
                let v = block[a * n + b];
                into[(a * n + b) * n + c] += v;
                into[(c * n + a) * n + b] += v;
                into[(a * n + c) * n + b] += v;
            }
        }
    }
    Ok(())
}
