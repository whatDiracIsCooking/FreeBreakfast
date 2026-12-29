//! The closed-shell DF-MP2 energy's pair phase on one GPU, or dealt over
//! a run's several:
//! `libfb_mp2_kernels.so`'s C ABI as raw FFI (`docs/gpu_layer.md`,
//! "Layering"), the library's load check, the safe launch of its kernel on
//! a GPU's guard ([`pair_energies`]), and the block walk over it
//! ([`PairPhase`]), whose result the host adds ([`sum`]). Over several
//! GPUs each runs its share of the block pairs
//! ([`PairPhase::run_share`]) and the host lays what comes down from each
//! out by pair ([`PairPhase::gather`]) before the one sum: no collective,
//! no communicator, and the crate spawns nothing, a share being enqueued
//! from whatever thread its caller's fan-out gives its GPU.
//!
//! With `B_ia` the fitted three-index integrals in the occupied-virtual
//! block, `(ia|jb) = Σ_Q B_Q,ia B_Q,jb`, the correlation energy is, in its
//! two spin parts,
//!
//! ```text
//! E_os = Σ_ij e_os(i, j)      e_os(i, j) = Σ_ab (ia|jb)² / Δ
//! E_ss = Σ_ij e_ss(i, j)      e_ss(i, j) = Σ_ab (ia|jb) [(ia|jb) − (ib|ja)] / Δ
//! Δ = ε_i + ε_j − ε_a − ε_b
//! ```
//!
//! over the active occupied orbitals i, j and the virtuals a, b. The pair
//! energies are symmetric in i and j, so the phase computes `i ≥ j` and
//! [`sum`] counts an off-diagonal pair twice. `E_os + E_ss` is the MP2
//! correlation energy and `6/5 E_os + 1/3 E_ss` Grimme's SCS one; both are
//! the caller's sums.
//!
//! Like `fb-scf` it takes its inputs as buffers and slices and knows
//! nothing of steps: `B_ia` as a host slice, the orbital energies and its
//! scratch as device slices, its staging as a pinned host end. It
//! allocates nothing and reads no free memory: [`PairPhase::new`] cuts the
//! phase from the device bytes its caller grants, and says what it takes.
//!
//! The bindings are generated from `mp2/kernels/fb_mp2.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check` regenerates
//! and diffs them. The launch wrappers hold the `unsafe`: the C side trusts
//! its device pointers and lengths, and only enqueues on the stream it is
//! given.
//!
//! **The density phase** is the gradient's amplitude half over the same
//! `B_ia` and the same two regimes ([`DensityPhase`]; `docs/mp2_gradient.md`,
//! "The amplitudes and the densities"): with `t = (ia|jb) / Δ` and
//! `T̃_ij^ab = 2 t_ij^ab − t_ij^ba`, the three-index density
//! `Γ_Q,ia = Σ_jb T̃_ij^ab B_Q,jb`, unfitted and laid out as `B_ia`, and the
//! unrelaxed density's two blocks, `P_ij = −2 Σ_kab t_ik^ab T̃_jk^ab` and
//! `P_ab = 2 Σ_ijc t_ij^ac T̃_ij^bc`. It walks by occupied block over every
//! active orbital, a block's row of `(ia|jb)` turned in place by two
//! launches ([`amplitudes`], [`density_factors`]), and its blocks are
//! dealt over a run's GPUs as the pair phase's block pairs are
//! ([`DensityPhase::run_share`], [`DensityPhase::deal`]), the host adding
//! the blocks' shares of the density in block order
//! ([`DensityPhase::add`]). Its rows hold every `(ia|jb)`, so it gives the
//! pair energies too, by the pair phase's kernel at a block of one
//! orbital, gathered by pair ([`DensityPhase::gather`]) for [`sum`].
//!
//! **The response phase** is the Hessian's first-order change of the
//! density phase's three, for a batch of perturbations ([`ResponsePhase`];
//! `docs/mp2_hessian.md`, "The first-order response"): from a first-order
//! `B̃^x` and the first-order Fock matrix's active-occupied and virtual
//! blocks, the non-canonical first-order amplitudes a row at a time, never
//! stored, and from them Γ^x, P^x_ij and P^x_ab. It walks by occupied
//! block as the density phase does, a pass of perturbations at a time,
//! with the same kernel turning its rows ([`combine_tiles`],
//! [`density_factors`]), and deals its tasks over a run's GPUs the same
//! way ([`ResponsePhase::run_share`], [`ResponsePhase::deal`],
//! [`ResponsePhase::add`]).
//!
//! **The Lagrangian** is the gradient's Z-vector right-hand side and what
//! it is formed from ([`Lagrangian`]; `docs/mp2_gradient.md`, "The
//! Lagrangian"): Γ against AO B in the manager's two passes
//! (`EriManager::lambda`), the four projections and the frozen-active
//! block on the host, `P⁰_AO` and one J/K call over it
//! (`EriManager::build_jk`) on gpu0, in tenants of its caller's step
//! scratch, and ℓ. It reads no host integral.
//!
//! **The relaxation** is the gradient's two densities after the Z-vector
//! (`docs/mp2_gradient.md`, "The Z-vector", "The energy-weighted
//! density"), in two functions over the caller's buffers: X's part that
//! holds no z on the host ([`x_without_z`]), and, after the caller's
//! solve and z's block's J/K call, P_AO and W on gpu0
//! ([`relaxed_densities`]), and the relaxed density in the MO basis from
//! z on the host ([`relaxed_mo`]). The solve, which is the CPHF's, is the
//! caller's: the crate names neither it nor its operator.
//!
//! **The three-center term** is the gradient's two-electron part after
//! the relaxation ([`DfGradient`]; `docs/mp2_gradient.md`, "The store"):
//! the store `L⁻ᵀ (T D̄ − 2 Γ)` from the manager's two transforms and its
//! fit, the metric weight W_PQ, the two fitted Coulomb vectors and pass
//! two once over the total three-index density, in tenants of its
//! caller's step scratch.
//!
//! One crate, not a `-sys` crate and a safe one, as `fb-recipes` is: it
//! declares the library's `links` key, so a change under `mp2/kernels/`
//! selects it and the crates above it and no other (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"). `bindings`
//! and `launch` are the two modules that hold `unsafe`
//! (`docs/programming_model.md`, "Capabilities are enforced by lints");
//! the block walks forbid it.
//!
//! The kernel library has no C++ ancestor. A one-GPU prototype, since
//! deleted, came first (`docs/measured/mp2.md`, "Measured"): its gemm, block walk
//! and two regimes are [`PairPhase::run`]'s, and its host reduction of
//! every `(ia|jb)` is what the kernel replaces.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]


#[rustfmt::skip]
mod bindings;
mod density_phase;
mod df_gradient;
pub mod hessian;
mod lagrangian;
mod launch;
mod pair_phase;
mod relaxation;
mod response_phase;

pub use bindings::*;
pub use density_phase::DensityPhase;
pub use df_gradient::DfGradient;
pub use lagrangian::Lagrangian;
pub use launch::{amplitudes, combine_tiles, density_factors, pair_energies};
pub use pair_phase::{PairPhase, sum};
pub use relaxation::{relaxed_densities, relaxed_mo, x_without_z};
pub use response_phase::ResponsePhase;

use fb_kernel_abi::Backend;

/// Checks that the `libfb_mp2_kernels.so` this process loaded is the one
/// these bindings describe.
///
/// It is [`fb_kernel_abi::check_library`] over its
/// [`fb_mp2_abi_version`] and [`fb_mp2_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "mp2",
        (fb_mp2_abi_version(), fb_mp2_backend()),
        (
            FB_MP2_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}
