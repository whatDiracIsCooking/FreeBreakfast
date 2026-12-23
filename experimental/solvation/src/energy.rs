//! The charges, the solvation free energy and its Fock term at a fixed
//! density (#5669), the README's "The energy and the Fock term":
//! `pyscf.solvent.pcm.PCM._get_vind`.
//!
//! A [`Pcm`] is evaluated at many densities (an SCF's builds, a response's
//! products), so it holds the tensor `(μν|P)` over the surface, a few
//! megabytes here, instead of calling `esp`'s two direct contractions, which
//! rebuild it: the same integrals, contracted by a matrix product.

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core::primitives::lower_index;
use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::three_center::{pair_count, tensor_into};

use crate::esp::{aux_set, nuclear};
use crate::matrices::{Matrices, Method, Solver};
use crate::surface::{Options, Surface};

/// A molecule in its cavity: the surface, its factored equations and its
/// auxiliary set, for any density of one basis.
#[derive(Clone, Debug)]
pub struct Pcm {
    /// The solute's nuclei.
    pub molecule: Molecule,
    /// The method.
    pub method: Method,
    /// The dielectric constant.
    pub epsilon: f64,
    /// The cavity's discretization.
    pub options: Options,
    /// The cavity.
    pub surface: Surface,
    /// `K q = R v`, factored.
    pub solver: Solver,
    /// The orbital set.
    pub basis: BasisSet,
    /// The smeared charges as an all-s set.
    pub aux: BasisSet,
    /// The nuclei's potential on the surface.
    pub nuclear: Vec<f64>,
    /// `(P|μν)`, column-major `n × nao (nao + 1) / 2`, the pair `ν <= μ` at
    /// `lower_index(μ, ν)`.
    tensor: Vec<f64>,
}

impl Pcm {
    /// `molecule`, with its electrons in `basis` (placed on it and
    /// primitive-normalized), in a solvent of dielectric constant
    /// `epsilon`.
    ///
    /// # Errors
    ///
    /// [`Surface::new`]'s.
    pub fn new(
        molecule: &Molecule,
        basis: &BasisSet,
        method: Method,
        epsilon: f64,
        options: &Options,
    ) -> Result<Pcm> {
        let surface = Surface::new(molecule, options)?;
        let aux = aux_set(&surface);
        let mut tensor = vec![0.0; pair_count(basis.nao_sphe() as usize) * surface.len()];
        tensor_into(basis, &aux, &mut tensor);
        Ok(Pcm {
            molecule: molecule.clone(),
            method,
            epsilon,
            options: options.clone(),
            solver: Solver::new(&Matrices::new(&surface), method, epsilon),
            basis: basis.clone(),
            aux,
            tensor,
            nuclear: nuclear(molecule, &surface),
            surface,
        })
    }

    /// The electrons' potential on the surface, `−Σ_μν (μν|P) D_μν`
    /// (`esp::electronic`'s), at the symmetric `d`.
    #[debug_requires(eq!(d.len(), self.nao().pow(2)), "D is nao × nao")]
    #[must_use]
    pub fn electronic(&self, d: &[f64]) -> Vec<f64> {
        let n = self.nao();
        let mut packed = vec![0.0; pair_count(n)];
        for mu in 0..n {
            for nu in 0..mu {
                packed[lower_index(mu, nu)] = -(d[mu + n * nu] + d[nu + n * mu]);
            }
            packed[lower_index(mu, mu)] = -d[mu + n * mu];
        }
        let v = self.tensor() * MatRef::from_column_major_slice(&packed, packed.len(), 1);
        v.col(0).iter().copied().collect()
    }

    /// The Fock term of the surface charges `q`, `−Σ_P (μν|P) q_P`
    /// (`esp::fock`'s), column-major `nao × nao`.
    #[debug_requires(eq!(q.len(), self.surface.len()), "one charge per surface point")]
    #[must_use]
    pub fn fock(&self, q: &[f64]) -> Vec<f64> {
        let f = self.tensor().transpose() * MatRef::from_column_major_slice(q, q.len(), 1);
        let packed: Vec<f64> = f.col(0).iter().map(|f| -f).collect();
        unpack_lower(self.nao(), &packed)
    }

    /// The solute's potential on the surface, nuclei and electrons, at the
    /// symmetric density `d`.
    #[must_use]
    pub fn potential(&self, d: &[f64]) -> Vec<f64> {
        let electrons = self.electronic(d);
        self.nuclear
            .iter()
            .zip(&electrons)
            .map(|(n, e)| n + e)
            .collect()
    }

    fn nao(&self) -> usize {
        self.basis.nao_sphe() as usize
    }

    fn tensor(&self) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(&self.tensor, self.surface.len(), pair_count(self.nao()))
    }

    /// The solvent's contribution at the density `d`: the Fock term
    /// `F = ∂G/∂D` (column-major `nao × nao`) and the free energy `G`, in
    /// hartree, the pair an `fb_host_scf::hook::Hook` returns. The ½ and the
    /// nuclei's share are in `G`.
    #[must_use]
    pub fn term(&self, d: &[f64]) -> (Vec<f64>, f64) {
        let v = self.potential(d);
        let q = symmetric_charges(&self.solver, &v);
        (self.fock(&q), 0.5 * dot(&q, &v))
    }
}

/// `½ (K⁻¹ R + Rᵀ K⁻ᵀ) v`, the charges the energy's derivatives carry:
/// `G = ½ vᵀ K⁻¹ R v` sees only the symmetric part of `K⁻¹ R`, so
/// `∂G/∂v` is this and not `K⁻¹ R v`, except for C-PCM, where they are the
/// same.
#[must_use]
pub fn symmetric_charges(solver: &Solver, v: &[f64]) -> Vec<f64> {
    let (q, transposed) = (solver.solve(v), solver.solve_transpose(v));
    q.iter()
        .zip(&transposed)
        .map(|(a, b)| 0.5 * (a + b))
        .collect()
}

/// `a · b`.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
