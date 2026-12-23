//! The dipole and the electric field gradient under the spin-free X2C and
//! DLU picture change (#5650; `notes/property.md` is the account).
//!
//! **The transformation.** A one-electron operator `O` added to the
//! nuclear potential enters the modified Dirac problem as `O` in the large
//! block and `(σ·p) O (σ·p) / 4c²` in the small one. The decoupled operator
//! is then, over the uncontracted primitives,
//!
//! ```text
//! O_X2C = Rᵀ ( O + Xᵀ (p·O p) X / 4c² ) R,      then Pᵀ O_X2C P
//! ```
//!
//! with the same `X` and `R` as the Hamiltonian's. The spin-dependent part
//! of `(σ·p) O (σ·p) = p·O p + i σ·(pO × p)` is dropped: this is the
//! spin-free picture change, as [`crate::x2c`] keeps only `p·Vp`.
//! [`picture_changed`] is the formula for any operator given as its pair
//! `(O, p·O p)`, generic in where `X` and `R` come from ([`Decoupled`]:
//! the molecular [`X2cParts`] or the atom-diagonal [`DluParts`]); the
//! untransformed operator `Pᵀ O P` is what the picture-change error is
//! measured against.
//!
//! **The two instances**, each contracted with the [`Uncontraction`]:
//!
//! - [`dipole`]: `O = (r − origin)_c`, three matrices, `O` from
//!   `fb_integrals_host::r_moment` and `p·O p` from
//!   [`crate::pvp_property::dipole`];
//! - [`field_gradient`]: `O = ∂_c ∂_d 1/|r − C|`, the six components and
//!   `δ(r − C)` apart, as [`crate::pvp_property::field_gradient`] returns
//!   them ([`FieldGradient`]). The transformation is linear, so the
//!   components' trace is still `−4π` times the transformed delta, and the
//!   traceless gradient is [`FieldGradient::traceless`].
//!
//! No property gradient. Matrices are column-major `Vec<f64>`: `N × N`
//! over the uncontracted set, `n × n` over the contracted one.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_core::eq;
use fb_integrals_host::r_moment::moment_into;

use crate::dlu::DluParts;
use crate::pvp_property::{self, FIELD_GRADIENT_COMPONENTS};
use crate::x2c::{Uncontraction, X2cParts};

/// A decoupling over the uncontracted set: its `X` and `R`, each
/// column-major `N × N`.
pub trait Decoupled {
    /// `N`.
    fn n(&self) -> usize;
    /// The decoupling `X`.
    fn x(&self) -> &[f64];
    /// The renormalization `R`.
    fn r(&self) -> &[f64];
}

impl Decoupled for X2cParts {
    fn n(&self) -> usize {
        self.n
    }
    fn x(&self) -> &[f64] {
        &self.x
    }
    fn r(&self) -> &[f64] {
        &self.r
    }
}

impl Decoupled for DluParts {
    fn n(&self) -> usize {
        self.n
    }
    fn x(&self) -> &[f64] {
        &self.x
    }
    fn r(&self) -> &[f64] {
        &self.r
    }
}

/// `Rᵀ (O + Xᵀ (p·O p) X / 4c²) R` over the uncontracted set, column-major
/// `N × N`, of the operator `o` and its small-component `pop`, each
/// column-major `N × N`, at speed of light `c` (the one `parts` was built
/// at).
#[must_use]
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(eq!(o.len(), parts.n() * parts.n()), "o is N × N")]
#[debug_requires(eq!(pop.len(), parts.n() * parts.n()), "pop is N × N")]
pub fn picture_changed(parts: &impl Decoupled, o: &[f64], pop: &[f64], c: f64) -> Vec<f64> {
    let n = parts.n();
    let m = |a| MatRef::from_column_major_slice(a, n, n);
    let (x, r) = (m(parts.x()), m(parts.r()));
    let inner = m(o) + x.transpose() * m(pop) * x * faer::Scale(0.25 / (c * c));
    to_vec(&(r.transpose() * &inner * r))
}

/// The picture-changed field gradient at one point, each matrix
/// column-major `n × n` over the contracted set.
#[derive(Clone, Debug)]
pub struct FieldGradient {
    /// `∂_c ∂_d 1/|r − C|`, delta term included, in
    /// [`FIELD_GRADIENT_COMPONENTS`]' order.
    pub components: [Vec<f64>; 6],
    /// `δ(r − C)`: the components' trace is `−4π` times it.
    pub delta: Vec<f64>,
}

impl FieldGradient {
    /// The traceless components, `O_cd − δ_cd (Σ_e O_ee) / 3`, in
    /// [`FIELD_GRADIENT_COMPONENTS`]' order.
    #[must_use]
    pub fn traceless(&self) -> [Vec<f64>; 6] {
        traceless(&self.components)
    }
}

/// `components` less a third of their trace on the diagonal ones.
fn traceless(components: &[Vec<f64>; 6]) -> [Vec<f64>; 6] {
    let diagonal: Vec<usize> = (0..6)
        .filter(|&k| FIELD_GRADIENT_COMPONENTS[k].0 == FIELD_GRADIENT_COMPONENTS[k].1)
        .collect();
    let third: Vec<f64> = (0..components[0].len())
        .map(|i| diagonal.iter().map(|&k| components[k][i]).sum::<f64>() / 3.0)
        .collect();
    std::array::from_fn(|k| {
        let (c, d) = FIELD_GRADIENT_COMPONENTS[k];
        components[k]
            .iter()
            .zip(&third)
            .map(|(v, t)| if c == d { v - t } else { *v })
            .collect()
    })
}

/// The picture-changed dipole `(r − origin)_c`, `c` the array's index
/// (x, y, z), each column-major `n × n` over `uncontraction`'s contracted
/// set: [`picture_changed`] of the moment and [`pvp_property::dipole`]
/// over `uncontraction.basis`, contracted.
#[must_use]
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(eq!(parts.n(), uncontraction.n_uncontracted), "parts are over the uncontracted set")]
pub fn dipole(
    uncontraction: &Uncontraction,
    parts: &impl Decoupled,
    origin: [f64; 3],
    c: f64,
) -> [Vec<f64>; 3] {
    let large = moment(uncontraction, origin);
    let small = pvp_property::dipole(&uncontraction.basis, origin);
    std::array::from_fn(|k| {
        uncontraction.contract(&picture_changed(parts, &large[k], &small[k], c))
    })
}

/// The picture-changed field gradient `∂_c ∂_d 1/|r − at|` and delta
/// function at `at` ([`FieldGradient`]), over `uncontraction`'s contracted
/// set: [`picture_changed`] of [`pvp_property::field_gradient`]'s pairs
/// over `uncontraction.basis`, contracted.
#[must_use]
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(eq!(parts.n(), uncontraction.n_uncontracted), "parts are over the uncontracted set")]
pub fn field_gradient(
    uncontraction: &Uncontraction,
    parts: &impl Decoupled,
    at: [f64; 3],
    c: f64,
) -> FieldGradient {
    let pairs = pvp_property::field_gradient(&uncontraction.basis, at);
    let change =
        |o: &[f64], pop: &[f64]| uncontraction.contract(&picture_changed(parts, o, pop, c));
    FieldGradient {
        components: std::array::from_fn(|k| change(&pairs.large[k], &pairs.small[k])),
        delta: change(&pairs.large_delta, &pairs.small_delta),
    }
}

/// The uncontracted set's `(r − origin)_c`, each column-major `N × N`.
fn moment(uncontraction: &Uncontraction, origin: [f64; 3]) -> [Vec<f64>; 3] {
    let n = uncontraction.n_uncontracted;
    let mut all = vec![0.0; 3 * n * n];
    moment_into(&uncontraction.basis, origin, 1, &mut all);
    std::array::from_fn(|k| all[k * n * n..(k + 1) * n * n].to_vec())
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
