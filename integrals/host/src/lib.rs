//! `integrals/host`: the integrals built on the host, plain Rust on one
//! rayon pool, with no device and no kernel library
//! (`docs/programming_model.md`, "CPU workers"). It links nothing, so it
//! builds and tests on a machine with no GPU library; the integrals built
//! on the GPUs are `fb-integrals`' (`docs/testing.md`, "Selection: the
//! workspace graph is the selection graph").
//!
//! - [`pool`]: [`HostPool`](pool::HostPool), the one rayon pool the host
//!   integrals run on, which `fb-steps` starts in setup.
//! - [`s_overlap`], [`t_kinetic`], [`v_potential_en`]: the spherical AO
//!   overlap S, kinetic energy T and nuclear attraction V.
//! - [`df_metric`]: the density-fitting Coulomb metric (P|Q).
//! - [`s_overlap_gradient`], [`t_kinetic_gradient`],
//!   [`v_potential_en_gradient`], [`df_metric_gradient`]: the nuclear
//!   derivatives of the four, each contracted with a caller's spherical
//!   matrix into an `n_atom × 3` gradient; and the overlap's half
//!   derivative, on the bra's centre alone, for a matrix that is not
//!   symmetric.
//! - [`df_gradient`]: the DF gradient's host terms, the one-electron
//!   ones at a D and a W with the nuclear repulsion and a pass's
//!   two-electron term at its W, and their sum into a total and a table,
//!   which every DF gradient step calls.
//! - [`df_hessian`]: the DF Hessian's host terms, the one-electron ones
//!   at a D and a W with the nuclear repulsion, from the second
//!   derivatives' store or built a run at a time, their sum into a total
//!   and a table, its symmetrized form and sum rule, and the moments'
//!   derivatives' host part, which every DF Hessian step calls.
//! - [`df_metric_hessian`]: the metric's second derivative contracted
//!   into a `3 n_atom × 3 n_atom` Hessian, at one matrix or a run of
//!   them, and its first derivative uncontracted, `M¹`, which the
//!   Hessian's cross terms read.
//! - [`df_metric_cubic`]: the metric's third derivative contracted into a
//!   `(3 n_atom)³` tensor.
//! - [`s_overlap_hessian`], [`t_kinetic_hessian`],
//!   [`v_potential_en_hessian`]: the second nuclear derivatives of S, T
//!   and V, each contracted with a caller's spherical matrix into a
//!   `3 n_atom × 3 n_atom` Hessian.
//! - [`s_overlap_cubic`], [`t_kinetic_cubic`], [`v_potential_en_cubic`]:
//!   the third nuclear derivatives of S, T and V, each contracted with a
//!   caller's spherical matrix into a `(3 n_atom)³` tensor.
//! - [`hessian_store`]: the second derivatives of S, T and V uncontracted,
//!   by shell pair, laid out by its [`HessianLayout`](hessian_store::HessianLayout),
//!   V's pairs screened, and their contractions with a matrix.
//! - [`one_electron_derivative`]: the first derivatives of S, T and V as
//!   spherical matrices for a run of atoms, the CPHF's right-hand sides'.
//! - [`r_moment`]: the multipole moment integrals about a fixed origin,
//!   the dipole, quadrupole and octupole behind one order, as spherical
//!   matrices.
//! - [`r_moment_gradient`]: the moment integrals' nuclear derivative at
//!   any order contracted with a caller's matrix, the dipole's the IR
//!   intensities'.
//! - [`r_moment_hessian`]: their second nuclear derivative at any order
//!   contracted with a caller's matrix, with no consumer yet.
//! - [`plane_wave`]: the plane-wave integrals `<μ| exp(i s·r) |ν>` for a
//!   run of scattering vectors, their cos and sin parts as packed
//!   triangles, with no consumer yet.
//!
//! Each integral is a loop over shell pairs, one rayon task per center
//! writing a disjoint run of rows of a packed lower
//! triangle; it submits its tasks to whichever pool it is called in and
//! never names [`pool`]. The metric and V start from the Boys function,
//! `boys`, a private module: the C++ tree's `eval_boys` with its
//! coefficients, which `gen_boys_series.py` beside the crate's manifest
//! copies from the kernels' `eval_boys_M.h`; both read it through one
//! table of Hermite Coulomb integrals, `hermite`, another private module.
//! What the four share around their block maths, the shells grouped by
//! center and the rayon drivers over the triangle, is `shells`, a third.
//! What the gradients and the Hessians share, the shells with their atoms,
//! a pair's block of the matrix carried to its Cartesian functions and the
//! rayon driver over the pairs one task per atom, is `gradients`, a fourth.

#![forbid(unsafe_code)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]
#![expect(
    clippy::too_long_first_doc_paragraph,
    reason = "style milestone: not yet converted"
)]

// The hot loops and the Boys series are `f64::mul_add`, which is one
// instruction with the FMA target feature and a software call, about 50%
// slower than a multiply and an add, without it. The workspace's
// `.cargo/config.toml` turns the feature on for every member; this refuses
// a build that lost it (cargo run from outside the repository, or a RUSTFLAGS in
// the environment, which replaces the file's). rustdoc generates no code and
// reads RUSTDOCFLAGS instead, so a documentation build is exempt.
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "fma"),
    not(doc),
    not(doctest)
))]
compile_error!(
    "fb-integrals-host needs the FMA target feature: build from the repository root, whose \
     .cargo/config.toml sets it, or add `-C target-feature=+fma` to RUSTFLAGS"
);

mod boys;
pub mod df_gradient;
pub mod df_hessian;
pub mod df_metric;
pub mod df_metric_cubic;
pub mod df_metric_gradient;
pub mod df_metric_hessian;
mod gradients;
mod hermite;
pub mod hessian_store;
pub mod one_electron_derivative;
pub mod plane_wave;
pub mod pool;
pub mod r_moment;
pub mod r_moment_gradient;
pub mod r_moment_hessian;
pub mod s_overlap;
pub mod s_overlap_cubic;
pub mod s_overlap_gradient;
pub mod s_overlap_hessian;
mod shells;
pub mod t_kinetic;
pub mod t_kinetic_cubic;
pub mod t_kinetic_gradient;
pub mod t_kinetic_hessian;
pub mod v_potential_en;
pub mod v_potential_en_cubic;
pub mod v_potential_en_gradient;
pub mod v_potential_en_hessian;
