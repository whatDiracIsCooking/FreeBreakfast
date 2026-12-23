//! Projected atomic orbitals (PAOs), the redundant virtual space, and their
//! quasi-canonical non-redundant form inside a domain (#5526).
//!
//! [`Paos::new`] projects every occupied orbital, the frozen core included,
//! out of every AO: `P̃ = 1 − C_occ C_occᵀ S`, column μ̃ the PAO of AO μ,
//! normalized to `S̃_μ̃μ̃ = 1`. PAO μ̃ sits on its AO's atom ([`ao_atoms`]).
//! It also holds the PAO overlap `S̃ = P̃ᵀ S P̃` and Fock `F̃ = P̃ᵀ F P̃`, with
//! the AO Fock `F = S C ε Cᵀ S` rebuilt from the canonical orbitals.
//! [`Paos::from_fock`] takes the AO Fock itself, and so any occupied
//! orbitals (#5750).
//!
//! [`Paos::domain`] takes a list of atoms, hence of PAOs: the domain block
//! of `S̃` is diagonalized, its eigenvectors below `s_cut` relative to the
//! largest eigenvalue dropped, the rest orthonormalized (`U λ^{-1/2}`), and
//! the Fock block diagonalized in that basis. The result is the
//! transformation from the domain's redundant PAOs to its quasi-canonical
//! non-redundant PAOs and their energies ([`Domain`]); each domain has
//! energies of its own. [`Paos::domain_at_rank`] keeps a given number of
//! overlap eigenvectors instead of cutting at `s_cut` (#5750).
//! `notes/pao.md` is the account.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};

use crate::linalg::{eigh, inverse_sqrt, matmul};

/// The atom of each spherical AO of `basis`, in the tree's AO order: the
/// atom a PAO sits on.
#[must_use]
pub fn ao_atoms(basis: &BasisSet) -> Vec<usize> {
    let mut atoms = Vec::with_capacity(basis.nao_sphe() as usize);
    for a in 0..basis.natoms() {
        let first = basis.atom_shell_offset(a);
        for s in first..first + basis.atom_shell_count(a) {
            let width = basis.shells()[s as usize].function_count_sphe() as usize;
            atoms.extend(std::iter::repeat_n(a as usize, width));
        }
    }
    atoms
}

/// The redundant PAOs of a molecule: one per AO, column-major arrays.
#[derive(Clone, Debug)]
pub struct Paos {
    /// AOs, and so PAOs.
    pub nao: usize,
    /// `P̃`, `nao × nao`: column μ̃ is PAO μ̃ in the AOs, unit norm in S.
    pub coefficients: Vec<f64>,
    /// `S̃ = P̃ᵀ S P̃`, `nao × nao`, unit diagonal.
    pub overlap: Vec<f64>,
    /// `F̃ = P̃ᵀ F P̃`, `nao × nao`, hartree.
    pub fock: Vec<f64>,
    /// The atom each PAO sits on, `nao` long.
    pub atoms: Vec<usize>,
}

/// A domain's quasi-canonical non-redundant PAOs.
#[derive(Clone, Debug)]
pub struct Domain {
    /// The domain's redundant PAOs, ascending: those whose atom is in the
    /// domain.
    pub paos: Vec<usize>,
    /// `paos.len() × energies.len()`, column-major: column a is
    /// quasi-canonical PAO a in the domain's redundant PAOs, so
    /// `transformᵀ S̃_D transform = 1` and `transformᵀ F̃_D transform =
    /// diag(energies)`.
    pub transform: Vec<f64>,
    /// The quasi-canonical PAOs' energies, ascending, hartree.
    pub energies: Vec<f64>,
}

impl Domain {
    /// The number of non-redundant PAOs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// No PAO survived (an empty domain).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }
}

impl Paos {
    /// The PAOs of the closed-shell reference with AO overlap `s` (`nao ×
    /// nao`), canonical orbitals `c` (`nao × nmo`, the first `n_occupied`
    /// doubly occupied, core included) and their energies `mo_energy`;
    /// `atoms` is [`ao_atoms`] of the basis, whose length is `nao`.
    ///
    /// # Errors
    ///
    /// [`Error::numerical`] if a PAO has no norm left (its AO lies in the
    /// occupied space).
    #[debug_requires(eq!(s.len(), atoms.len() * atoms.len()), "s is nao × nao")]
    #[debug_requires(eq!(c.len(), atoms.len() * mo_energy.len()), "c is nao × nmo")]
    #[debug_requires(n_occupied <= mo_energy.len(), "the occupied orbitals are among c's")]
    pub fn new(
        s: &[f64],
        c: &[f64],
        mo_energy: &[f64],
        n_occupied: usize,
        atoms: Vec<usize>,
    ) -> Result<Paos> {
        let n = atoms.len();
        let nmo = mo_energy.len();
        Paos::projected(s, &c[..n * n_occupied], atoms, |_, s_p| {
            // F̃ = P̃ᵀ S C ε Cᵀ S P̃ = Mᵀ ε M with M = Cᵀ S P̃.
            let m = matmul(c, (n, nmo), true, s_p, (n, n), false);
            let mut eps_m = m.clone();
            for col in eps_m.chunks_exact_mut(nmo) {
                col.iter_mut().zip(mo_energy).for_each(|(x, e)| *x *= e);
            }
            matmul(&m, (nmo, n), true, &eps_m, (nmo, n), false)
        })
    }

    /// The PAOs of the occupied orbitals `c_occ` (`nao × n_occupied`, core
    /// included) with AO overlap `s` and AO Fock matrix `f_ao` (each `nao ×
    /// nao` and symmetric): the map `(C_occ, S, F_ao) → (P̃, S̃, F̃)`, each a
    /// free argument. `c_occ` need not diagonalize `f_ao`, nor be
    /// orthonormal in `s`: `P̃` is `1 − C_occ C_occᵀ S`, normalized, as
    /// written. `atoms` is as [`Paos::new`]'s.
    ///
    /// # Errors
    ///
    /// As [`Paos::new`].
    #[debug_requires(eq!(s.len(), atoms.len() * atoms.len()), "s is nao × nao")]
    #[debug_requires(eq!(f_ao.len(), atoms.len() * atoms.len()), "f_ao is nao × nao")]
    #[debug_requires(eq!(c_occ.len() % atoms.len().max(1), 0), "c_occ is nao × n_occupied")]
    pub fn from_fock(s: &[f64], c_occ: &[f64], f_ao: &[f64], atoms: Vec<usize>) -> Result<Paos> {
        let n = atoms.len();
        Paos::projected(s, c_occ, atoms, |p, _| {
            let f_p = matmul(f_ao, (n, n), false, p, (n, n), false);
            matmul(p, (n, n), true, &f_p, (n, n), false)
        })
    }

    /// The PAOs of `c_occ`, their Fock `F̃` from `fock(P̃, S P̃)`.
    fn projected(
        s: &[f64],
        c_occ: &[f64],
        atoms: Vec<usize>,
        fock: impl FnOnce(&[f64], &[f64]) -> Vec<f64>,
    ) -> Result<Paos> {
        let n = atoms.len();
        let n_occupied = c_occ.len() / n.max(1);
        // P̃ = 1 − C_occ (S C_occ)ᵀ, S symmetric.
        let s_c_occ = matmul(s, (n, n), false, c_occ, (n, n_occupied), false);
        let mut p = matmul(
            c_occ,
            (n, n_occupied),
            false,
            &s_c_occ,
            (n, n_occupied),
            true,
        );
        for (k, x) in p.iter_mut().enumerate() {
            *x = if k % (n + 1) == 0 { 1.0 - *x } else { -*x };
        }
        // Each column to unit norm in S.
        let s_p = matmul(s, (n, n), false, &p, (n, n), false);
        for mu in 0..n {
            let column = mu * n..(mu + 1) * n;
            let norm2: f64 = p[column.clone()]
                .iter()
                .zip(&s_p[column.clone()])
                .map(|(a, b)| a * b)
                .sum();
            if norm2 <= 0.0 {
                return Err(Error::numerical(format!(
                    "PAO {mu} has squared norm {norm2:e}: its AO lies in the occupied space"
                )));
            }
            let factor = norm2.sqrt().recip();
            p[column].iter_mut().for_each(|x| *x *= factor);
        }
        let s_p = matmul(s, (n, n), false, &p, (n, n), false);
        let overlap = matmul(&p, (n, n), true, &s_p, (n, n), false);
        let fock = fock(&p, &s_p);
        Ok(Paos {
            nao: n,
            coefficients: p,
            overlap: symmetrized(&overlap, n),
            fock: symmetrized(&fock, n),
            atoms,
        })
    }

    /// The redundant PAOs on `atoms`, ascending.
    #[must_use]
    pub fn on_atoms(&self, atoms: &[usize]) -> Vec<usize> {
        (0..self.nao)
            .filter(|&mu| atoms.contains(&self.atoms[mu]))
            .collect()
    }

    /// The quasi-canonical non-redundant PAOs of the domain `atoms` (any
    /// list of atom indices; order and repeats do not matter). An overlap
    /// eigenvector whose eigenvalue is below `s_cut` times the block's
    /// largest is dropped; an empty domain has no PAOs.
    ///
    /// # Errors
    ///
    /// [`Error::numerical`] if an eigendecomposition does not converge.
    pub fn domain(&self, atoms: &[usize], s_cut: f64) -> Result<Domain> {
        self.domain_keeping(atoms, |values| {
            let largest = values.last().copied().unwrap_or(0.0);
            values
                .iter()
                .filter(|&&lambda| lambda >= s_cut * largest && lambda > 0.0)
                .count()
        })
    }

    /// [`Paos::domain`] with the number of non-redundant PAOs given in
    /// place of the cutoff: the overlap eigenvectors of the `rank` largest
    /// eigenvalues, whatever their values.
    ///
    /// # Errors
    ///
    /// As [`Paos::domain`], and if one of the `rank` largest eigenvalues is
    /// not positive.
    #[debug_requires(le!(rank, self.on_atoms(atoms).len()), "rank is within the domain's PAOs")]
    pub fn domain_at_rank(&self, atoms: &[usize], rank: usize) -> Result<Domain> {
        self.domain_keeping(atoms, |_| rank)
    }

    /// The domain of the overlap eigenvectors of the largest eigenvalues,
    /// as many as `rank` says of all of them, ascending.
    fn domain_keeping(
        &self,
        atoms: &[usize],
        rank: impl FnOnce(&[f64]) -> usize,
    ) -> Result<Domain> {
        let paos = self.on_atoms(atoms);
        let d = paos.len();
        let overlap = self.block(&self.overlap, &paos);
        let fock = self.block(&self.fock, &paos);
        let (values, vectors) = eigh(&overlap, d)?;
        let kept = rank(&values);
        // X = U_kept λ^{-1/2}: an orthonormal basis of the span.
        let mut x = Vec::with_capacity(d * kept);
        for (j, &lambda) in values.iter().enumerate().skip(d - kept) {
            if lambda <= 0.0 {
                return Err(Error::numerical(format!(
                    "a domain of {d} PAOs has no rank {kept}: its overlap eigenvalue {j}, \
                     {lambda:e}, is not positive"
                )));
            }
            let factor = lambda.sqrt().recip();
            x.extend(vectors[j * d..(j + 1) * d].iter().map(|v| v * factor));
        }
        // One Löwdin step, X ← X G^{-1/2} with G = Xᵀ S̃_D X: an eigenvector's
        // own error is amplified by λ^{-1/2}, so a kept direction near
        // `s_cut` leaves G − 1 near 1e-10; one step takes it back towards
        // rounding (`notes/pao.md`, "Orthonormality near the cutoff").
        let sx = matmul(&overlap, (d, d), false, &x, (d, kept), false);
        let g = symmetrized(&matmul(&x, (d, kept), true, &sx, (d, kept), false), kept);
        let x = matmul(
            &x,
            (d, kept),
            false,
            &inverse_sqrt(&g, kept)?,
            (kept, kept),
            false,
        );
        let fx = matmul(&fock, (d, d), false, &x, (d, kept), false);
        let xfx = symmetrized(&matmul(&x, (d, kept), true, &fx, (d, kept), false), kept);
        let (energies, w) = eigh(&xfx, kept)?;
        let transform = matmul(&x, (d, kept), false, &w, (kept, kept), false);
        Ok(Domain {
            paos,
            transform,
            energies,
        })
    }

    /// The `paos × paos` block of the `nao × nao` matrix `full`.
    fn block(&self, full: &[f64], paos: &[usize]) -> Vec<f64> {
        let mut out = Vec::with_capacity(paos.len() * paos.len());
        for &nu in paos {
            out.extend(paos.iter().map(|&mu| full[mu + nu * self.nao]));
        }
        out
    }
}

/// `(A + Aᵀ) / 2` of the column-major `n × n` `a`: a product meant
/// symmetric, made so to the bit.
fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = a.to_vec();
    for j in 0..n {
        for i in 0..j {
            let mean = 0.5 * (a[i + j * n] + a[j + i * n]);
            out[i + j * n] = mean;
            out[j + i * n] = mean;
        }
    }
    out
}
