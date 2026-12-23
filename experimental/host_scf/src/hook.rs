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

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges, potential_en};

use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

use crate::linalg::unpack_lower;

/// A caller's term: from the turn's `D`, its Fock contribution `V[D]`
/// (`nao × nao`, symmetric) and its energy `E_term[D]`, nuclear part
/// included; the module's documentation is the contract.
pub type Hook<'a> = dyn FnMut(&[f64]) -> (Vec<f64>, f64) + 'a;

/// The term's part of the gradient: from the converged `D`, `∂E_term/∂R` at
/// that `D` held fixed, `3 natoms` values; the module's documentation ("The
/// gradient's term") is the contract.
pub type GradientHook<'a> = dyn FnMut(&[f64]) -> Vec<f64> + 'a;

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
/// `V`'s is `fb_integrals_host::potential_en_gradient`, whose charges are its
/// basis's atoms: it is given the charges as further atoms with no shells
/// beside the molecule's own at charge zero, and what it returns on them,
/// the force on the charges, is dropped.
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
    let shells = basis.shells().to_vec();
    let mut offsets: Vec<u32> = (0..basis.natoms())
        .map(|a| basis.atom_shell_offset(a))
        .collect();
    offsets.resize(nuclei.len() + charges.len() + 1, basis.nshells());
    let widened = BasisSet::with_atoms(shells, offsets, "");
    let silent = nuclei.iter().map(|z| PointCharge { charge: 0.0, ..*z });
    let sources: Vec<PointCharge> = silent.chain(charges.iter().copied()).collect();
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

/// `tr(A B) = Σ A_ij B_ij` of two symmetric column-major matrices.
fn trace_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn view(a: &[f64], n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, n, n)
}
