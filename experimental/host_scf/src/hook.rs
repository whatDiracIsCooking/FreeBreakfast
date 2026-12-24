//! The Fock hook: a caller's density-dependent term in the SCF.
//!
//! A [`Hook`] is what another prototype (a reaction field, a relativistic
//! correction on a grid, an embedding) hands [`crate::rhf::rhf`] to add a
//! term to the SCF without touching it. **The contract:**
//!
//! - Each Fock build calls it once with the turn's density `D` (column-major
//!   `nao × nao`, symmetric, the closed-shell `2 C_occ C_occᵀ`), and it
//!   returns the term's Fock contribution `V[D]` (column-major `nao × nao`,
//!   symmetric) and **its energy as the callee defines it**, `E_term[D]`.
//!   The SCF adds `V` to `F = h + J − K/2` and `E_term` to
//!   `E = tr(D h) + ½ tr(D G) + E_nuc`, and nothing else: the residual and
//!   the DIIS are over the full `F`, so the term converges with the rest.
//! - **The ½ is the callee's.** The SCF never forms `½ tr(D V)` or
//!   `tr(D V)` of a hook's matrix; the number it returns is the energy.
//!   For the SCF's point to be stationary, `V` must be `∂E_term / ∂D`:
//!   a fixed field's energy is `tr(D V)` (no ½: the field is not the
//!   density's own), a reaction field's quadratic `½ tr(D V[D])` (the ½ of a
//!   self-interaction), [`quadratic`]'s `λ/2 tr(D M D M)` against
//!   `V = λ M D M` ([`overlap_toy`] its `M = S`).
//! - **A nuclear part is the callee's too.** A term that also acts on the
//!   nuclei (the point charges' field on them, a reaction field's nuclear
//!   share) folds that constant into the number it returns; the SCF adds
//!   `E_nuc` of the molecule alone.
//! - **A fixed one-electron term needs no hook**: it is added to `core`.
//!   [`Embedding`] is both forms of one, the check that the hook's seam is
//!   exact: its `potential` added to `core` (and its `nuclear` to the
//!   energy by the caller), or [`Embedding::hook`], must be the same SCF.
//!
//! The callee may hold state (a cavity's charges from the last turn, a
//! counter): it is an `FnMut`, called in the loop's order, once per build.
//! It is not called at a density the loop does not build `F` from.
//!
//! **The open shell's two kinds of term.** [`crate::uhf::uhf`] takes a
//! [`UhfHook`], either
//!
//! - [`UhfHook::Total`], the [`Hook`] above, called with the total density
//!   `D = D_α + D_β`, its one matrix added to both spins' Fock matrices: a
//!   term of the charge density (a reaction field, an embedding); or
//! - [`UhfHook::Spin`], a [`SpinHook`], for a term that sees the spins apart
//!   (a spin-polarized functional): from `(D_α, D_β)` it returns
//!   `(V_α, V_β, E_term)`, and `V_σ` is added to `F_σ` alone.
//!
//! A spin hook's contract is the one above, spin by spin: called once per
//! build, every ½ and constant its own, and for the SCF's point to be
//! stationary `V_σ = ∂E_term/∂D_σ`, **the other spin's density held fixed**.
//! `D_σ = C_σ,occ C_σ,occᵀ` is singly occupied, so no ½ comes from the
//! occupation. A term of `D_α + D_β` alone has `V_α = V_β = V`, and is the
//! same SCF by either kind.
//!
//! **The gradient's term.** [`crate::rhf_gradient::rhf_gradient`] takes the
//! same caller's [`GradientHook`], called once, at the converged `D`:
//!
//! - It returns `∂E_term/∂R` **at that `D` held fixed**, `3 natoms` numbers
//!   at `3 A + k` in hartree/bohr: everything of the term that moves with the
//!   nuclei (the basis functions in its integrals, its own nuclear part, a
//!   cavity), and nothing of `∂D/∂R`. The gradient adds it as it stands.
//! - The SCF's part is already right: `W = ½ D F D` is over the full `F`,
//!   `V` included, so the overlap term carries the hook's `V`.
//! - That is the whole derivative **if `V = ∂E_term/∂D`**, the SCF's own
//!   requirement, and if any variables of the term's own are either
//!   stationary at the returned energy or differentiated by the callee: a
//!   term whose energy is not stationary in them (a reaction field with a
//!   nonsymmetric response) owes their response inside this number. Neither
//!   is checked here.
//! - A fixed term added to `core` has the same derivative, passed the same
//!   way: `rhf_gradient` differentiates `T + V` alone.
//!   [`embedding_gradient`] is [`Embedding`]'s.
//!
//! [`crate::uhf_gradient::uhf_gradient`] takes a [`UhfGradientHook`], of the
//! same kind as the SCF's [`UhfHook`]: `Total`, the [`GradientHook`] above at
//! `D_α + D_β`, or `Spin`, a [`SpinGradientHook`], called once with
//! `(D_α, D_β)`, its `∂E_term/∂R` at **both held fixed**. The rules are the
//! same, `V_σ = ∂E_term/∂D_σ` reaching the overlap term through
//! `W = Σ_σ D_σ F_σ D_σ`.
//!
//! **The Hessian's terms.** [`crate::rhf_hessian::rhf_hessian`] takes the
//! same caller's [`HessianHook`], three parts of one energy:
//!
//! - [`HessianTerm::second`], `∂²E_term/∂R∂R'` **at the converged `D` held
//!   fixed**, everything of the term that moves with the nuclei moving
//!   twice, and nothing of `∂D/∂R`. The Hessian adds it as it stands. It is
//!   the derivative of the [`GradientHook`]'s number at a fixed `D`.
//! - [`HessianTerm::potentials`], `∂V/∂R_x` at that `D` held fixed, a
//!   symmetric matrix per nuclear coordinate. It is added to the Fock
//!   matrix's derivative, so it reaches the right-hand sides and the
//!   response part. With `V = ∂E_term/∂D` it is also `∂/∂D` of the
//!   gradient's number, by which the two orders check each other.
//! - [`HessianHook::kernel`], the linear response `δD -> δF` at that `D`,
//!   [`crate::cphf`]'s [`Kernel`]: `V`'s derivative by `D` with the nuclei
//!   held. `None` says that `V` does not depend on `D`, as a fixed field's
//!   does not; it is never a default, since a term that has a kernel and
//!   names none gives a wrong response that nothing here can detect.
//!
//! The `½` and the stationarity are the callee's again: each part is of the
//! energy that the [`Hook`] returned, and a term with variables of its own
//! that are not stationary owes their response in all three. The SCF's part
//! is right as in the gradient, `W` and the orbital energies being of the
//! full `F`. [`embedding_hessian`] is [`Embedding`]'s, with no kernel;
//! [`quadratic`] in an `M` that does not move has zeros and the kernel
//! `δD -> λ M δD M`.
//!
//! **The cubic's terms.** [`crate::rhf_cubic::rhf_cubic`] takes the same
//! caller's [`CubicHook`], one order past the [`HessianHook`] and along two
//! displacements `a` and `b` of the atoms (`3N` values each). Every
//! derivative is of the energy the [`Hook`] returned, at the converged `D`;
//! the nuclei's are at `D` held fixed and `D`'s with the nuclei held. With a
//! subscript a derivative along a displacement, `R` a coordinate, `δ` a
//! change of the density and `k` the kernel:
//!
//! - [`CubicTerm::third`], `∂E_ab/∂R`;
//! - [`CubicTerm::potentials`], `∂V/∂R_x`, [`HessianTerm::potentials`]
//!   itself, and [`CubicTerm::second`], the matrix `V_ab`;
//! - [`CubicHook::potential_gradient`], `(δ, a) -> ∂/∂R Σ δ V_a`: `V`'s
//!   second derivatives where the free coordinate is in the term, which is
//!   the change along `δ` of [`HessianTerm::second`] times `a`;
//! - [`CubicHook::kernel`], none for a `V` that does not depend on `D`, else
//!   [`CubicKernel`]'s four: `k[δ]`, its derivative by `D` along a second
//!   change, `k_a[δ]` as a matrix, and `∂/∂R Σ δ k[δ']`.
//!
//! [`embedding_cubic`] is [`Embedding`]'s and [`quadratic_cubic`]
//! [`quadratic`]'s in an `M` that does not move.
//!
//! [`crate::uhf_hessian::uhf_hessian`] takes a [`UhfHessianHook`], of the
//! same kind as the SCF's [`UhfHook`]: `Total`, the [`HessianHook`] above at
//! `D_α + D_β`, its `∂V/∂R_x` and its kernel's `k[δD_α + δD_β]` both spins';
//! or `Spin`, a [`SpinHessianHook`], the same three parts over the two spin
//! densities:
//!
//! - [`SpinHessianTerm::second`], `∂²E_term/∂R∂R'` with **both `D_α` and
//!   `D_β` held fixed**, the derivative of the [`SpinGradientHook`]'s number;
//! - [`SpinHessianTerm::potentials`], `∂V_σ/∂R_x` for each spin, `V_σ`'s
//!   derivative at both densities held fixed, added to that spin's Fock
//!   matrix's derivative alone;
//! - [`SpinHessianHook::kernel`], [`crate::ucphf`]'s [`SpinKernel`] ("The
//!   spin kernel"): `(δD_α, δD_β) -> (δF_α, δF_β)`, each
//!   `Σ_τ (∂V_σ/∂D_τ) δD_τ`, the opposite spin's part included.

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_integrals_host::one_electron_derivative::potential_en_derivative_into;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges, potential_en};
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::cphf::Kernel;
use crate::linalg::unpack_lower;
use crate::one_electron_second::attraction_second;
use crate::two_electron_cubic::times;
use crate::ucphf::SpinKernel;

/// A caller's term: from the turn's `D`, its Fock contribution `V[D]`
/// (`nao × nao`, symmetric) and its energy `E_term[D]`, nuclear part
/// included; the module's documentation is the contract.
pub type Hook<'a> = dyn FnMut(&[f64]) -> (Vec<f64>, f64) + 'a;

/// A caller's term of the two spin densities: from the turn's `D_α` and
/// `D_β`, in that order, `(V_α, V_β, E_term)`, `V_σ = ∂E_term/∂D_σ` the
/// contribution to `F_σ` (`nao × nao`, symmetric); the module's
/// documentation ("The open shell's two kinds of term") is the contract.
pub type SpinHook<'a> = dyn FnMut(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>, f64) + 'a;

/// The term an unrestricted SCF takes; the module's documentation ("The
/// open shell's two kinds of term") is the contract.
pub enum UhfHook<'a> {
    /// A term of the total density `D_α + D_β`, the same matrix for both
    /// spins.
    Total(&'a mut Hook<'a>),
    /// A term of the two spin densities, a matrix for each spin.
    Spin(&'a mut SpinHook<'a>),
}

/// The term's part of the gradient: from the converged `D`, `∂E_term/∂R` at
/// that `D` held fixed, `3 natoms` values; the module's documentation ("The
/// gradient's term") is the contract.
pub type GradientHook<'a> = dyn FnMut(&[f64]) -> Vec<f64> + 'a;

/// A [`SpinHook`]'s part of the gradient: from the converged `D_α` and
/// `D_β`, in that order, `∂E_term/∂R` at both held fixed, `3 natoms` values;
/// the module's documentation ("The gradient's term") is the contract.
pub type SpinGradientHook<'a> = dyn FnMut(&[f64], &[f64]) -> Vec<f64> + 'a;

/// The term an unrestricted gradient takes, of the kind of the SCF's
/// [`UhfHook`]; the module's documentation ("The gradient's term") is the
/// contract.
pub enum UhfGradientHook<'a> {
    /// A term of the total density `D_α + D_β`.
    Total(&'a mut GradientHook<'a>),
    /// A term of the two spin densities.
    Spin(&'a mut SpinGradientHook<'a>),
}

/// The term's parts of the Hessian at the converged `D` held fixed; the
/// module's documentation ("The Hessian's terms") is the contract.
#[derive(Clone, Debug, PartialEq)]
pub struct HessianTerm {
    /// `∂²E_term/∂R∂R'`, `3N × 3N` at `(3 A + i) * 3N + 3 B + j`, symmetric.
    pub second: Vec<f64>,
    /// `∂V/∂R_x` for each `x = 3 A + k` in order, `3N` matrices, each
    /// column-major `nao × nao`, symmetric.
    pub potentials: Vec<Vec<f64>>,
}

/// The term in the Hessian: its two parts at a fixed `D` and its response;
/// the module's documentation ("The Hessian's terms") is the contract.
pub struct HessianHook<'a> {
    /// Called once, with the converged `D`.
    pub term: &'a mut (dyn FnMut(&[f64]) -> HessianTerm + 'a),
    /// The term's linear response at that `D`, `None` for a `V` that does
    /// not depend on it.
    pub kernel: Option<&'a mut Kernel<'a>>,
}

/// The term's parts of the cubic along two displacements `a` and `b`, at the
/// converged `D` held fixed; the module's documentation ("The cubic's
/// terms") is the contract.
#[derive(Clone, Debug, PartialEq)]
pub struct CubicTerm {
    /// `∂³E_term/∂R ∂a ∂b`, `3 natoms` values.
    pub third: Vec<f64>,
    /// `∂V/∂R_x`, as [`HessianTerm::potentials`].
    pub potentials: Vec<Vec<f64>>,
    /// `∂²V/∂a ∂b`, column-major `nao × nao`, symmetric.
    pub second: Vec<f64>,
}

/// The term in the cubic; the module's documentation ("The cubic's terms")
/// is the contract.
pub struct CubicHook<'a> {
    /// `(D, a, b) ->` the parts at that `D`, called once, with the converged
    /// one.
    pub term: Box<TermAlong<'a>>,
    /// `(δ, a) -> ∂/∂R Σ δ ∂V/∂a`, `3 natoms` values, `δ` a symmetric
    /// `nao × nao` change of the density.
    pub potential_gradient: Box<PairFn<'a>>,
    /// The term's responses to the density, `None` for a `V` that does not
    /// depend on it.
    pub kernel: Option<CubicKernel<'a>>,
}

/// `(D, a, b) -> CubicTerm`.
pub type TermAlong<'a> = dyn FnMut(&[f64], &[f64], &[f64]) -> CubicTerm + 'a;

/// A function of two arrays, each a change of the density or a displacement
/// as its field says.
pub type PairFn<'a> = dyn FnMut(&[f64], &[f64]) -> Vec<f64> + 'a;

/// The kernel `k = ∂V/∂D` at the converged `D` and its derivatives; the
/// module's documentation ("The cubic's terms") is the contract. Every
/// matrix is column-major `nao × nao` and symmetric.
pub struct CubicKernel<'a> {
    /// `δ -> k[δ]`, [`HessianHook::kernel`]'s.
    pub response: Box<Kernel<'a>>,
    /// `(δ, δ') -> ∂k[δ]/∂D` along `δ'`, symmetric in the two: a matrix.
    pub second: Box<PairFn<'a>>,
    /// `(δ, a) -> ∂k[δ]/∂a`: a matrix.
    pub derivative: Box<PairFn<'a>>,
    /// `(δ, δ') -> ∂/∂R Σ δ k[δ']`, `3 natoms` values.
    pub gradient: Box<PairFn<'a>>,
}

/// A [`SpinHook`]'s parts of the Hessian at the converged `D_α` and `D_β`,
/// both held fixed; the module's documentation ("The Hessian's terms") is
/// the contract.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinHessianTerm {
    /// `∂²E_term/∂R∂R'`, laid out as [`HessianTerm::second`].
    pub second: Vec<f64>,
    /// `∂V_σ/∂R_x` of each spin, α first, each laid out as
    /// [`HessianTerm::potentials`].
    pub potentials: [Vec<Vec<f64>>; 2],
}

/// A [`SpinHook`]'s term in the Hessian: its parts at fixed densities and its
/// response; the module's documentation ("The Hessian's terms") is the
/// contract.
pub struct SpinHessianHook<'a> {
    /// Called once, with the converged `D_α` and `D_β`, in that order.
    pub term: &'a mut (dyn FnMut(&[f64], &[f64]) -> SpinHessianTerm + 'a),
    /// The term's linear response at those densities, `None` for a `V_σ` that
    /// depends on neither.
    pub kernel: Option<&'a mut SpinKernel<'a>>,
}

/// The term an unrestricted Hessian takes, of the kind of the SCF's
/// [`UhfHook`]; the module's documentation ("The Hessian's terms") is the
/// contract.
pub enum UhfHessianHook<'a> {
    /// A term of the total density `D_α + D_β`.
    Total(HessianHook<'a>),
    /// A term of the two spin densities.
    Spin(SpinHessianHook<'a>),
}

/// A density-independent term as a hook: `V` is `matrix` (column-major
/// `nao × nao`, symmetric) at every `D`, its energy `tr(D V) + constant`.
/// The same term added to `core`, its `constant` to the energy, is the
/// same SCF.
///
/// The closure panics if a `D` is not `matrix`'s size.
pub fn fixed(matrix: &[f64], constant: f64) -> impl FnMut(&[f64]) -> (Vec<f64>, f64) + '_ {
    move |d: &[f64]| {
        assert_eq!(d.len(), matrix.len(), "D is the fixed term's size");
        (matrix.to_vec(), trace_product(d, matrix) + constant)
    }
}

/// Electrostatic embedding in point charges: their potential on the
/// electrons and their energy with the nuclei. No charge-charge energy is
/// carried (an MM term's, not the SCF's), as PySCF's `qmmm.mm_charge`
/// carries none.
#[derive(Clone, Debug)]
pub struct Embedding {
    /// `V_μν = −Σ_i q_i ⟨μ| 1 / |r − r_i| |ν⟩`, column-major `nao × nao`:
    /// `fb_integrals_host::potential_en` over the charges.
    pub potential: Vec<f64>,
    /// `Σ_A Σ_i Z_A q_i / |R_A − r_i|`, hartree.
    pub nuclear: f64,
}

impl Embedding {
    /// The charges' field in `basis` (placed `primitive_normalized()` on
    /// `molecule`) and on `molecule`'s nuclei.
    #[must_use]
    pub fn new(basis: &BasisSet, molecule: &Molecule, charges: &[PointCharge]) -> Self {
        let n = basis.nao_sphe() as usize;
        let potential = unpack_lower(n, &potential_en(basis, charges));
        let nuclear = point_charges(molecule)
            .iter()
            .flat_map(|z| {
                charges.iter().map(move |q| {
                    let r: f64 = (0..3)
                        .map(|k| (z.position[k] - q.position[k]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    z.charge * q.charge / r
                })
            })
            .sum();
        Embedding { potential, nuclear }
    }

    /// The field as a hook, its nuclear part folded into the energy:
    /// [`fixed`]`(potential, nuclear)`.
    pub fn hook(&self) -> impl FnMut(&[f64]) -> (Vec<f64>, f64) + '_ {
        fixed(&self.potential, self.nuclear)
    }
}

/// [`Embedding`]'s [`GradientHook`] value at the density `d` (column-major
/// `nao × nao`): the derivative of `tr(D V) + Σ_A Σ_i Z_A q_i / |R_A − r_i|`
/// by each nucleus's position, `3 natoms` values, `basis` moving with the
/// nuclei and the charges held where they are.
///
/// `V`'s is `fb_integrals_host::potential_en_gradient` over the charges as
/// atoms with no shells; what it returns on them, the force on the charges,
/// is dropped.
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(d.len(), (basis.nao_sphe() as usize).pow(2)), "d is nao × nao")]
#[must_use]
pub fn embedding_gradient(
    basis: &BasisSet,
    molecule: &Molecule,
    charges: &[PointCharge],
    d: &[f64],
) -> Vec<f64> {
    let nuclei = point_charges(molecule);
    let (widened, sources) = with_charges_as_atoms(basis, &nuclei, charges);
    let mut out = potential_en_gradient(&widened, &sources, d);
    out.truncate(3 * nuclei.len());
    for (out, z) in out.as_chunks_mut::<3>().0.iter_mut().zip(&nuclei) {
        for q in charges {
            let r = [0, 1, 2].map(|k| z.position[k] - q.position[k]);
            let distance = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            for (out, r) in out.iter_mut().zip(r) {
                *out -= z.charge * q.charge * r / distance.powi(3);
            }
        }
    }
    out
}

/// [`Embedding`]'s [`HessianTerm`] at the density `d` (column-major
/// `nao × nao`): the second derivative of `tr(D V) + Σ_A Σ_i Z_A q_i /
/// |R_A − r_i|` by the nuclei's positions and `V`'s first ones, `basis`
/// moving with the nuclei and the charges held where they are. The field
/// does not depend on `D`, so its [`HessianHook`] has no kernel.
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(d.len(), (basis.nao_sphe() as usize).pow(2)), "d is nao × nao")]
#[must_use]
pub fn embedding_hessian(
    basis: &BasisSet,
    molecule: &Molecule,
    charges: &[PointCharge],
    d: &[f64],
) -> HessianTerm {
    let nuclei = point_charges(molecule);
    let (widened, sources) = with_charges_as_atoms(basis, &nuclei, charges);
    let n3 = 3 * nuclei.len();
    // The nuclei's rows and columns of the widened set's matrix.
    let all = potential_en_hessian(&widened, &sources, d);
    let mut second: Vec<f64> = all
        .chunks_exact(3 * sources.len())
        .take(n3)
        .flat_map(|row| row[..n3].iter().copied())
        .collect();
    for (a, z) in nuclei.iter().enumerate() {
        for q in charges {
            let r = [0, 1, 2].map(|k| z.position[k] - q.position[k]);
            let square = r.iter().map(|x| x * x).sum::<f64>();
            let scale = z.charge * q.charge / (square * square.sqrt());
            for i in 0..3 {
                for j in 0..3 {
                    let one = if i == j { 1.0 } else { 0.0 };
                    second[(3 * a + i) * n3 + 3 * a + j] +=
                        scale * (3.0 * r[i] * r[j] / square - one);
                }
            }
        }
    }
    HessianTerm {
        second,
        potentials: potential_derivatives(&widened, &sources, nuclei.len()),
    }
}

/// [`Embedding`]'s [`CubicHook`]: `basis` moves with the nuclei, the charges
/// are held where they are, and the field does not depend on `D`, so there
/// is no kernel.
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[must_use]
pub fn embedding_cubic<'a>(
    basis: &'a BasisSet,
    molecule: &'a Molecule,
    charges: &'a [PointCharge],
) -> CubicHook<'a> {
    let nuclei = point_charges(molecule);
    let (widened, sources) = with_charges_as_atoms(basis, &nuclei, charges);
    let n3 = 3 * nuclei.len();
    // A displacement of the widened set's atoms, the charges at rest.
    let len = 3 * sources.len();
    let widen = move |a: &[f64]| {
        let mut a = a.to_vec();
        a.resize(len, 0.0);
        a
    };
    let (basis_of_hessian, sources_of_hessian) = (widened.clone(), sources.clone());
    let term = move |d: &[f64], a: &[f64], b: &[f64]| {
        let all = potential_en_cubic(&widened, &sources, d);
        let mut third = times(&times(&all, &widen(b)), &widen(a));
        third.truncate(n3);
        let (by_a, by_b) = (a.as_chunks::<3>().0, b.as_chunks::<3>().0);
        for (at, z) in nuclei.iter().enumerate() {
            let (a, b) = (by_a[at], by_b[at]);
            for q in charges {
                let r = [0, 1, 2].map(|k| z.position[k] - q.position[k]);
                let dot = |x: [f64; 3], y: [f64; 3]| (0..3).map(|k| x[k] * y[k]).sum::<f64>();
                let (rr, ra, rb, ab) = (dot(r, r), dot(r, a), dot(r, b), dot(a, b));
                let scale = 3.0 * z.charge * q.charge / (rr * rr * rr.sqrt());
                for k in 0..3 {
                    third[3 * at + k] +=
                        scale * (ab * r[k] + ra * b[k] + rb * a[k] - 5.0 * ra * rb * r[k] / rr);
                }
            }
        }
        CubicTerm {
            third,
            potentials: potential_derivatives(&widened, &sources, nuclei.len()),
            second: attraction_second(basis, charges, &vec![None; charges.len()], a, b),
        }
    };
    let potential_gradient = move |dd: &[f64], a: &[f64]| {
        let all = potential_en_hessian(&basis_of_hessian, &sources_of_hessian, dd);
        let mut out = times(&all, &widen(a));
        out.truncate(n3);
        out
    };
    CubicHook {
        term: Box::new(term),
        potential_gradient: Box::new(potential_gradient),
        kernel: None,
    }
}

/// `∂V/∂R_x` of the potential of `sources` by the first `atoms` atoms of the
/// `widened` set, a matrix for each coordinate.
fn potential_derivatives(
    widened: &BasisSet,
    sources: &[PointCharge],
    atoms: usize,
) -> Vec<Vec<f64>> {
    let size = (widened.nao_sphe() as usize).pow(2);
    let mut potentials = vec![0.0; 3 * atoms * size];
    potential_en_derivative_into(widened, sources, 0..atoms, &mut potentials);
    potentials.chunks_exact(size).map(<[f64]>::to_vec).collect()
}

/// `basis` with each of `charges` a further atom that has no shells, and
/// the potential's sources over those atoms, `nuclei` silent at charge 0:
/// `fb_integrals_host`'s derivatives of the potential take one charge per
/// atom of the set.
fn with_charges_as_atoms(
    basis: &BasisSet,
    nuclei: &[PointCharge],
    charges: &[PointCharge],
) -> (BasisSet, Vec<PointCharge>) {
    let mut offsets: Vec<u32> = (0..basis.natoms())
        .map(|a| basis.atom_shell_offset(a))
        .collect();
    offsets.resize(nuclei.len() + charges.len() + 1, basis.nshells());
    let widened = BasisSet::with_atoms(basis.shells().to_vec(), offsets, "");
    let silent = nuclei.iter().map(|z| PointCharge { charge: 0.0, ..*z });
    (widened, silent.chain(charges.iter().copied()).collect())
}

/// The issue's density-dependent toy, `V = λ S D S` and
/// `E_term = λ/2 tr(D S D S)`, `s` the column-major `n × n` overlap:
/// [`quadratic`] in `M = S`. It is linear in `D`, so its response kernel
/// is `δD -> λ S δD S`, the same closure's matrix (#5663 takes it so).
///
/// **It is constant on the SCF's densities.** A closed-shell `D` has
/// `(D S)² = 2 D S`, so `E_term = λ tr(D S) = λ N` at every one, and
/// `V = λ S D S` is `2λ` on the occupied space and 0 on the virtual: it
/// shifts the occupied orbital energies by `2λ` and leaves `D` and the
/// rest of the energy as the plain SCF's. The SCF's convergence and
/// stationarity in it hold, and check the seam and the ½ (`E_term = λ N`
/// exactly), but a term that moves `D` is [`quadratic`] in another `M`;
/// its response kernel is not trivial, since a response density has an
/// occupied-virtual block.
pub fn overlap_toy(s: &[f64], n: usize, lambda: f64) -> impl FnMut(&[f64]) -> (Vec<f64>, f64) + '_ {
    quadratic(s, n, lambda)
}

/// A quadratic term in a fixed symmetric `m` (column-major `n × n`),
/// `V = λ M D M` and `E_term = λ/2 tr(D M D M)`: the energy's derivative
/// is the matrix, so the SCF's point is stationary in it, and its ½ is the
/// self-interaction's, as a reaction field's.
///
/// The closure panics if a `D` is not `n × n`.
#[debug_requires(eq!(m.len(), n * n), "m is n × n")]
pub fn quadratic(m: &[f64], n: usize, lambda: f64) -> impl FnMut(&[f64]) -> (Vec<f64>, f64) + '_ {
    move |d: &[f64]| {
        assert_eq!(d.len(), n * n, "D is n × n");
        let (mm, dm) = (view(m, n), view(d, n));
        let mdm = mm * dm * mm;
        let mut v = Vec::with_capacity(n * n);
        for j in 0..n {
            v.extend(mdm.col(j).iter().map(|x| lambda * x));
        }
        let energy = 0.5 * trace_product(d, &v);
        (v, energy)
    }
}

/// [`quadratic`]'s [`CubicHook`] on a molecule of `natoms`, `m` held where
/// it is: the kernel `λ M δ M`, and every nuclear derivative and the kernel's
/// own by `D` zero.
#[debug_requires(eq!(m.len(), n * n), "m is n × n")]
pub fn quadratic_cubic(m: &[f64], n: usize, lambda: f64, natoms: usize) -> CubicHook<'_> {
    let gradient = move || vec![0.0; 3 * natoms];
    let matrix = move || vec![0.0; n * n];
    let mut response = quadratic(m, n, lambda);
    CubicHook {
        term: Box::new(move |_, _, _| CubicTerm {
            third: gradient(),
            potentials: vec![matrix(); 3 * natoms],
            second: matrix(),
        }),
        potential_gradient: Box::new(move |_, _| gradient()),
        kernel: Some(CubicKernel {
            response: Box::new(move |d| response(d).0),
            second: Box::new(move |_, _| matrix()),
            derivative: Box::new(move |_, _| matrix()),
            gradient: Box::new(move |_, _| gradient()),
        }),
    }
}

/// `tr(A B) = Σ A_ij B_ij` of two symmetric column-major matrices.
fn trace_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn view(a: &[f64], n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, n, n)
}
