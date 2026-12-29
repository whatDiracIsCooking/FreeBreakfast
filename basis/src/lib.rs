//! `cpp-final:src/basis` (module `free_breakfast.basis`): the description of
//! a Gaussian basis, the data an integral engine consumes. It evaluates no
//! integrals.
//!
//! Everything is in atomic units: shell centers in bohr, primitive exponents
//! in inverse bohr².
//!
//! **Spherical basis, evaluated as Cartesian.** Every shell means the `2l+1`
//! real solid harmonics of its angular momentum `l`, and is evaluated over
//! the `(l+1)(l+2)/2` Cartesian Gaussians `x^a y^b z^c`, `a + b + c = l`, in
//! the one canonical order [`cartesian_powers`] gives (`a` highest, then `b`):
//! `(x, y, z)` for p, `(xx, xy, xz, yy, yz, zz)` for d. A [`BasisSet`]
//! therefore has two parallel AO layouts, the Cartesian one the kernels
//! evaluate and the spherical one the basis means, and
//! [`spherical_transform_matrix`] bridges them.
//!
//! **Contractions are not renormalized.** A shell's coefficients are stored
//! as supplied; [`ShellStamp::primitive_normalized`] folds in each
//! primitive's own normalization and nothing more, as in the C++ tree.
//!
//! **The two `place` overloads are methods.** Rust has no overloading, and
//! the receiver says which: `shell_stamp.place(center)` makes a [`Shell`],
//! `basis_stamp.place(&molecule)` a [`BasisSet`].
//!
//! **There is no moved-from basis.** The C++ counts check for the empty
//! offset vectors a move leaves; a Rust move leaves nothing to read. The
//! empty state that remains is [`BasisSet::default`], which `std::mem::take`
//! leaves behind, and it reads as no shells and no functions.
//!
//! **The angular-momentum ceiling is the crate's.** In the C++ tree
//! `kMaxAngularMomentum` lives beside `function_count_cart`, in a header the
//! basis module and device code share, so it is here too, not in
//! `fb_core::constants`. Nothing here enforces it: a shell of any `l` is accepted, and an
//! engine refuses what its kernels do not cover.
//!
//! **Placing onto a molecule needs no device.** A C++ `Molecule` owns its
//! nuclei on the device, so `place(stamp, molecule)` is tested in a GPU
//! binary there; a [`molecule::Molecule`] is host data, so those cases are
//! unit tests here.

#![forbid(unsafe_code)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]

mod ao;
mod basis_set;
mod basis_stamp;
mod harmonics;
pub mod molecule;
mod shell;
mod shell_stamp;
mod solid_harmonics;

pub use ao::cartesian_powers;
pub use basis_set::{BasisSet, spherical_transform_matrix};
pub use basis_stamp::BasisStamp;
pub use harmonics::solid_harmonic_block;
pub use shell::{MAX_ANGULAR_MOMENTUM, Primitive, Shell, function_count_cart, function_count_sphe};
pub use shell_stamp::ShellStamp;
pub use solid_harmonics::{HarmonicTerm, SolidHarmonics, to_spherical};

/// `cpp-final:test/basis/gaussian_moments.h`: the closed-form Gaussian-moment
/// algebra the harmonics and basis-set cases check against, written out
/// independently of the crate's own.
#[cfg(test)]
mod moments_tests;
