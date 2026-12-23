//! One pair's pair natural orbitals (PNOs) from its semicanonical
//! amplitudes, and the truncation correction (#5528).
//!
//! The input of pair ij is its exchange block `K^ij_μ̃ν̃ = (i μ̃|j ν̃)` in the
//! pair domain's quasi-canonical non-redundant PAOs (`n × n`, column-major,
//! not symmetric for i ≠ j; `K^ji = K^ijᵀ`), their energies ε, and the
//! diagonal occupied Fock elements `F_ii`, `F_jj`. Paper I's equations:
//!
//! - [`amplitudes`] (Eq. 18): `T^ij_μ̃ν̃ = −K^ij_μ̃ν̃ / (ε_μ̃ + ε_ν̃ − F_ii − F_jj)`;
//! - [`pair_energy`] (Eq. 14): `ε_ij = Σ K^ij_μ̃ν̃ T̃^ij_μ̃ν̃`, with
//!   `T̃^ij = (4 T^ij − 2 T^ijᵀ) / (1 + δ_ij)`, for i ≤ j;
//! - [`pair_density`]: `D^ij = T̃^ijᵀ T^ij + T̃^ij T^ijᵀ`, ORCA's
//!   normalization, which fixes what `t_cut_pno` means;
//! - [`Pnos::new`]: the eigenvectors of D with occupation at least
//!   `t_cut_pno`, recanonicalized in the (diagonal) PAO Fock, so the PNOs
//!   carry energies of their own;
//! - [`Pnos::correction`]: `ΔE_PNO(ij) = ε_ij[PAO] − ε_ij[PNO]`.
//!
//! [`pair`] runs them in order for one pair. [`Pnos::at_count`] and
//! [`pair_at_count`] keep a given number of PNOs instead of cutting at
//! `t_cut_pno` (#5750). `notes/pno.md` is the account.

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le};

use crate::linalg::{eigh, matmul};

/// The semicanonical amplitudes `T_μ̃ν̃ = −K_μ̃ν̃ / (ε_μ̃ + ε_ν̃ − F_ii − F_jj)`,
/// column-major `n × n`, of the column-major `n × n` exchange block `k` in
/// PAOs (or PNOs) of energies `energies`.
#[debug_requires(eq!(k.len(), energies.len() * energies.len()), "k is n × n")]
#[debug_requires(
    energies.iter().all(|&e| e + e > f_ii + f_jj),
    "every denominator is positive"
)]
#[must_use]
pub fn amplitudes(k: &[f64], energies: &[f64], f_ii: f64, f_jj: f64) -> Vec<f64> {
    let n = energies.len();
    let shift = f_ii + f_jj;
    let mut t = Vec::with_capacity(n * n);
    for (nu, &e_nu) in energies.iter().enumerate() {
        t.extend(
            energies
                .iter()
                .zip(&k[nu * n..(nu + 1) * n])
                .map(|(&e_mu, &k_mu_nu)| -k_mu_nu / (e_mu + e_nu - shift)),
        );
    }
    t
}

/// `T̃ = (4 T − 2 Tᵀ) / (1 + δ_ij)` of the column-major `n × n` `t`;
/// `diagonal` is `i == j`.
#[debug_requires(eq!(t.len(), n * n), "t is n × n")]
#[must_use]
pub fn contravariant(t: &[f64], n: usize, diagonal: bool) -> Vec<f64> {
    let scale = if diagonal { 0.5 } else { 1.0 };
    let mut out = Vec::with_capacity(n * n);
    for nu in 0..n {
        out.extend((0..n).map(|mu| scale * (4.0 * t[mu + nu * n] - 2.0 * t[nu + mu * n])));
    }
    out
}

/// The pair energy `ε_ij = Σ_μ̃ν̃ K_μ̃ν̃ T̃_μ̃ν̃` of the column-major `n × n`
/// exchange block `k` and amplitudes `t`; `diagonal` is `i == j`.
#[debug_requires(eq!(k.len(), n * n), "k is n × n")]
#[debug_requires(eq!(t.len(), n * n), "t is n × n")]
#[must_use]
pub fn pair_energy(k: &[f64], t: &[f64], n: usize, diagonal: bool) -> f64 {
    k.iter()
        .zip(&contravariant(t, n, diagonal))
        .map(|(a, b)| a * b)
        .sum()
}

/// The pair density `D = T̃ᵀ T + T̃ Tᵀ`, column-major `n × n`, symmetric to
/// the bit and positive semidefinite, of the column-major `n × n`
/// amplitudes `t`; `diagonal` is `i == j`.
#[debug_requires(eq!(t.len(), n * n), "t is n × n")]
#[must_use]
pub fn pair_density(t: &[f64], n: usize, diagonal: bool) -> Vec<f64> {
    let tilde = contravariant(t, n, diagonal);
    let mut d = matmul(&tilde, (n, n), true, t, (n, n), false);
    let second = matmul(&tilde, (n, n), false, t, (n, n), true);
    d.iter_mut().zip(&second).for_each(|(a, b)| *a += b);
    symmetrized(&d, n)
}

/// A pair's PNOs in its domain's quasi-canonical PAOs.
#[derive(Clone, Debug)]
pub struct Pnos {
    /// The pair domain's quasi-canonical PAOs.
    pub n: usize,
    /// `d`, `n × len()`, column-major: column a is PNO a in the PAOs,
    /// recanonicalized, so `dᵀ d = 1` and `dᵀ diag(ε_PAO) d =
    /// diag(energies)`.
    pub transform: Vec<f64>,
    /// The PNOs' energies, ascending, hartree: column a of `transform` has
    /// energy a.
    pub energies: Vec<f64>,
    /// The occupations kept, descending: every one at least the cutoff
    /// ([`Pnos::new`]), or the `count` largest ([`Pnos::at_count`]).
    /// Recanonicalization mixes the kept natural orbitals, so these name
    /// the space, not a column of `transform`.
    pub occupations: Vec<f64>,
    /// The occupations dropped, descending: the rest.
    pub dropped: Vec<f64>,
}

impl Pnos {
    /// The PNOs of the column-major `n × n` pair density `density` over
    /// PAOs of energies `paos` (`n` long): the natural orbitals of
    /// occupation at least `t_cut_pno` (all of them when `t_cut_pno` is
    /// zero), then the PAO Fock `diag(paos)` diagonalized in their span.
    ///
    /// # Errors
    ///
    /// [`fb_core::error_handling::Error::numerical`] if an
    /// eigendecomposition does not converge.
    #[debug_requires(eq!(density.len(), paos.len() * paos.len()), "density is n × n")]
    pub fn new(density: &[f64], paos: &[f64], t_cut_pno: f64) -> Result<Pnos> {
        Pnos::keeping(density, paos, |occupations| {
            occupations
                .iter()
                .filter(|&&n| t_cut_pno <= 0.0 || n >= t_cut_pno)
                .count()
        })
    }

    /// [`Pnos::new`] with the number of PNOs given in place of the cutoff:
    /// the natural orbitals of the `count` largest occupations, whatever
    /// their values.
    ///
    /// # Errors
    ///
    /// As [`Pnos::new`].
    #[debug_requires(eq!(density.len(), paos.len() * paos.len()), "density is n × n")]
    #[debug_requires(le!(count, paos.len()), "count is within the PAOs")]
    pub fn at_count(density: &[f64], paos: &[f64], count: usize) -> Result<Pnos> {
        Pnos::keeping(density, paos, |_| count)
    }

    /// The PNOs of the largest occupations, as many as `count` says of all
    /// `n`, ascending.
    fn keeping(density: &[f64], paos: &[f64], count: impl FnOnce(&[f64]) -> usize) -> Result<Pnos> {
        let n = paos.len();
        let (values, vectors) = eigh(density, n)?;
        let kept = count(&values);
        // Descending: eigh's values ascend.
        let mut occupations: Vec<f64> = values.iter().rev().copied().collect();
        let dropped = occupations.split_off(kept);
        let mut natural = Vec::with_capacity(n * kept);
        for j in (n - kept..n).rev() {
            natural.extend_from_slice(&vectors[j * n..(j + 1) * n]);
        }
        // Recanonicalize: the PNO Fock Uᵀ diag(ε) U = W e Wᵀ, d = U W.
        let mut scaled = natural.clone();
        for column in scaled.chunks_exact_mut(n.max(1)) {
            column.iter_mut().zip(paos).for_each(|(x, e)| *x *= e);
        }
        let fock = symmetrized(
            &matmul(&natural, (n, kept), true, &scaled, (n, kept), false),
            kept,
        );
        let (energies, w) = eigh(&fock, kept)?;
        let transform = matmul(&natural, (n, kept), false, &w, (kept, kept), false);
        Ok(Pnos {
            n,
            transform,
            energies,
            occupations,
            dropped,
        })
    }

    /// The number of PNOs kept.
    #[must_use]
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// No PNO was kept.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }

    /// `dᵀ K d`, column-major `len() × len()`: the column-major `n × n`
    /// exchange block `k` in PAOs, carried to the PNOs.
    #[debug_requires(eq!(k.len(), self.n * self.n), "k is n × n")]
    #[must_use]
    pub fn exchange(&self, k: &[f64]) -> Vec<f64> {
        let (n, m) = (self.n, self.len());
        let kd = matmul(k, (n, n), false, &self.transform, (n, m), false);
        matmul(&self.transform, (n, m), true, &kd, (n, m), false)
    }

    /// The semicanonical pair energy in the PNOs: [`pair_energy`] of
    /// `dᵀ K d` and its [`amplitudes`] over the PNO energies.
    #[debug_requires(eq!(k.len(), self.n * self.n), "k is n × n")]
    #[must_use]
    pub fn pair_energy(&self, k: &[f64], f_ii: f64, f_jj: f64, diagonal: bool) -> f64 {
        let k_pno = self.exchange(k);
        let t_pno = amplitudes(&k_pno, &self.energies, f_ii, f_jj);
        pair_energy(&k_pno, &t_pno, self.len(), diagonal)
    }

    /// `ΔE_PNO(ij) = ε_ij[PAO] − ε_ij[PNO]`: `pair_energy_pao`, the
    /// semicanonical pair energy in the full PAO space, minus
    /// [`Pnos::pair_energy`].
    #[debug_requires(eq!(k.len(), self.n * self.n), "k is n × n")]
    #[must_use]
    pub fn correction(
        &self,
        k: &[f64],
        pair_energy_pao: f64,
        f_ii: f64,
        f_jj: f64,
        diagonal: bool,
    ) -> f64 {
        pair_energy_pao - self.pair_energy(k, f_ii, f_jj, diagonal)
    }
}

/// One pair end to end: what [`pair`] returns.
#[derive(Clone, Debug)]
pub struct Pair {
    /// The PNOs.
    pub pnos: Pnos,
    /// `dᵀ K d`, the exchange block in the PNOs, `len() × len()`.
    pub exchange: Vec<f64>,
    /// The semicanonical pair energy in the full PAO space, hartree.
    pub energy_pao: f64,
    /// `ΔE_PNO(ij)`, hartree.
    pub correction: f64,
}

/// Pair ij's PNOs from the column-major `n × n` exchange block `k` in its
/// domain's quasi-canonical PAOs of energies `paos`: the semicanonical
/// amplitudes, the pair energy and density, the PNOs at `t_cut_pno` and
/// `ΔE_PNO(ij)`; `diagonal` is `i == j`.
///
/// # Errors
///
/// [`fb_core::error_handling::Error::numerical`] if an eigendecomposition
/// does not converge.
#[debug_requires(eq!(k.len(), paos.len() * paos.len()), "k is n × n")]
pub fn pair(
    k: &[f64],
    paos: &[f64],
    f_ii: f64,
    f_jj: f64,
    diagonal: bool,
    t_cut_pno: f64,
) -> Result<Pair> {
    pair_with(k, paos, f_ii, f_jj, diagonal, |density| {
        Pnos::new(density, paos, t_cut_pno)
    })
}

/// [`pair`] with the number of PNOs given in place of the cutoff
/// ([`Pnos::at_count`]).
///
/// # Errors
///
/// As [`pair`].
#[debug_requires(eq!(k.len(), paos.len() * paos.len()), "k is n × n")]
#[debug_requires(le!(count, paos.len()), "count is within the PAOs")]
pub fn pair_at_count(
    k: &[f64],
    paos: &[f64],
    f_ii: f64,
    f_jj: f64,
    diagonal: bool,
    count: usize,
) -> Result<Pair> {
    pair_with(k, paos, f_ii, f_jj, diagonal, |density| {
        Pnos::at_count(density, paos, count)
    })
}

/// [`pair`], its PNOs chosen by `pnos` from the pair density.
fn pair_with(
    k: &[f64],
    paos: &[f64],
    f_ii: f64,
    f_jj: f64,
    diagonal: bool,
    pnos: impl FnOnce(&[f64]) -> Result<Pnos>,
) -> Result<Pair> {
    let n = paos.len();
    let t = amplitudes(k, paos, f_ii, f_jj);
    let energy_pao = pair_energy(k, &t, n, diagonal);
    let pnos = pnos(&pair_density(&t, n, diagonal))?;
    let exchange = pnos.exchange(k);
    let correction = pnos.correction(k, energy_pao, f_ii, f_jj, diagonal);
    Ok(Pair {
        pnos,
        exchange,
        energy_pao,
        correction,
    })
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
