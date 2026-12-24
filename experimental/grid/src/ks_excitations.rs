//! The singlet and the triplet excitation energies of a converged
//! closed-shell Kohn-Sham SCF ([`crate::ks_scf::Rks`]), in the adiabatic
//! approximation: the Tamm-Dancoff one ([`tda`](crate::ks_excitations::tda),
//! [`triplet_tda`](crate::ks_excitations::triplet_tda)) and full linear
//! response ([`tddft`](crate::ks_excitations::tddft),
//! [`triplet_tddft`](crate::ks_excitations::triplet_tddft)), dense over
//! every occupied-virtual pair, so every state is returned.
//!
//! **The singlets' matrices**
//! ([`matrices`](crate::ks_excitations::matrices)), i and j occupied, a and b virtual, x the functional's fraction of exact exchange,
//! the integrals over real orbitals and fitted as the SCF's:
//!
//! ```text
//! A_ai,bj = δ_ij δ_ab (ε_a − ε_i) + 2 (ai|bj) + 2 (ai|f_xc|bj) − x (ab|ij),
//! B_ai,bj =                         2 (ai|bj) + 2 (ai|f_xc|bj) − x (aj|ib),
//! ```
//!
//! `f_xc` the singlet kernel,
//! [`KsKernel`](crate::ks_kernel::KsKernel)'s. A column is built from the
//! transition density of its pair, `P = C_b C_jᵀ`, one Fock build a pair:
//!
//! ```text
//! A_·,bj = C_virᵀ ( (J + f_xc)[P + Pᵀ] − x K[P]  ) C_occ + the gap,
//! B_·,bj = C_virᵀ ( (J + f_xc)[P + Pᵀ] − x K[P]ᵀ ) C_occ.
//! ```
//!
//! J and `f_xc` see the symmetric part alone, and are the same in both; P
//! itself is not symmetric, and neither is its exchange matrix
//! ([`fb_host_scf::jk::exchange`]), whose transpose is `K[Pᵀ]`. With both
//! orders of P, `A + B` is [`fb_host_scf::cphf::product`]'s orbital Hessian.
//! A pure functional builds no K, and its `A − B` is the diagonal of gaps.
//!
//! **The triplets' matrices**
//! ([`triplet_matrices`](crate::ks_excitations::triplet_matrices)): the two
//! spins' transition densities are opposite, so their Coulomb terms cancel
//! and the kernel is the spin-antisymmetric one,
//! `f_t = ½ (f_αα − f_αβ)` where the singlet's is `½ (f_αα + f_αβ)`:
//!
//! ```text
//! A_ai,bj = δ_ij δ_ab (ε_a − ε_i) + 2 (ai|f_t|bj) − x (ab|ij),
//! B_ai,bj =                         2 (ai|f_t|bj) − x (aj|ib).
//! ```
//!
//! `f_t[P + Pᵀ]` is the alpha matrix of
//! [`UksKernel`](crate::uks_kernel::UksKernel) at the ground state
//! `(D/2, D/2)`, applied to `(½ (P + Pᵀ), −½ (P + Pᵀ))`; the columns are
//! then the singlets', J dropped. `A − B` is the singlets' too.
//!
//! **TDA** drops B: `A X = ω X`, `Xᵀ X = 1`.
//!
//! **Full TDDFT** is `A X + B Y = ω X`, `B X + A Y = −ω Y`. With
//! `S = (A − B)^½` it is the symmetric problem of the same size
//!
//! ```text
//! S (A + B) S Z = ω² Z,   X + Y = ω^(−½) S Z,   X − Y = ω^(−1) (A + B) (X + Y),
//! ```
//!
//! normalised to `Xᵀ X − Yᵀ Y = 1`. It is posed where `A − B` and `A + B`
//! are positive definite, a stable SCF. A closed shell stable to every
//! closed-shell change can still have a negative eigenvalue of the triplets'
//! `A + B`, a lower open-shell determinant beside it (a bond stretched past
//! its Coulson-Fischer point): the triplet instability, whose ω² is negative.
//!
//! **The oscillator strengths**, length gauge: the transition dipole is
//! `d_k = √2 Σ_ai (X + Y)_ai (a|r_k|i)`, the √2 the singlet's two spins, and
//! `f = ⅔ ω |d|²`. Since `(A + B)⁻¹ = Σ_n (X+Y)_n (X+Y)_nᵀ / ω_n`, the
//! full response's states sum to the static polarizability exactly,
//! `α_kl = Σ_n 2 d_k d_l / ω_n`, whose mean over the axes is `Σ_n f_n/ω_n²`.
//! A triplet's transition dipole is zero, the two spins' cancelling, so the
//! triplets carry neither ([`Triplets`](crate::ks_excitations::Triplets)).

use fb_core::error_handling::{Error, Result};
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::jk::{coulomb, exchange};
use fb_host_scf::linalg::{eigh, sqrt};
use rayon::prelude::*;

use crate::ao::Ao;
use crate::ks_kernel::KsKernel;
use crate::ks_scf::Rks;
use crate::uks_kernel::UksKernel;

/// The A and B of one SCF (module doc), hartree, each
/// `pairs × pairs` column-major, the pair `(a, i)` at `a + nvir i`, a
/// counted from the first virtual: the order of [`fb_host_scf::cphf`]'s
/// vectors. Symmetric to rounding, as built.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrices {
    /// The occupied-virtual pairs, `nvir nocc`.
    pub pairs: usize,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

/// The triplet A and B of one SCF: a type of their own, so that neither
/// symmetry's solve takes the other's.
#[derive(Clone, Debug, PartialEq)]
pub struct TripletMatrices(pub Matrices);

/// The singlet states of a dense solve, in ascending order of energy.
#[derive(Clone, Debug, PartialEq)]
pub struct Excitations {
    /// The excitation energies ω, hartree.
    pub energies: Vec<f64>,
    /// X, `pairs × states` column-major, in [`Matrices`]' pair order; the
    /// sign of a state, and the basis of a degenerate set, are arbitrary.
    pub x: Vec<f64>,
    /// Y, likewise; zero in the Tamm-Dancoff approximation.
    pub y: Vec<f64>,
    /// The transition dipoles, a.u.
    pub dipoles: Vec<[f64; 3]>,
    /// The oscillator strengths.
    pub strengths: Vec<f64>,
}

/// The triplet states of a dense solve, in ascending order of energy, each
/// once for its three components.
#[derive(Clone, Debug, PartialEq)]
pub struct Triplets {
    /// The excitation energies ω, hartree. A Tamm-Dancoff one is negative
    /// where the triplet lies below the closed shell.
    pub energies: Vec<f64>,
    /// X, as [`Excitations::x`].
    pub x: Vec<f64>,
    /// Y, as [`Excitations::y`].
    pub y: Vec<f64>,
}

/// The A and B of `rks`'s singlets: one Coulomb, one kernel and, for a
/// hybrid, one exchange build for each occupied-virtual pair.
///
/// # Panics
///
/// For a meta-GGA, whose second partials are not written, by name.
#[must_use]
pub fn matrices(rks: &Rks) -> Matrices {
    let scf = &rks.scf;
    let ao = Ao::new(&rks.basis);
    let kernel = KsKernel::new(&rks.grid, &ao, &scf.density, rks.functional);
    columns(rks, |both| {
        let mut f = coulomb(&scf.fit, both);
        for (f, xc) in f.iter_mut().zip(kernel.apply(both)) {
            *f += xc;
        }
        f
    })
}

/// The A and B of `rks`'s triplets: one kernel and, for a hybrid, one
/// exchange build for each occupied-virtual pair.
///
/// # Panics
///
/// As [`matrices`].
#[must_use]
pub fn triplet_matrices(rks: &Rks) -> TripletMatrices {
    let ao = Ao::new(&rks.basis);
    let half: Vec<f64> = rks.scf.density.iter().map(|d| 0.5 * d).collect();
    let kernel = UksKernel::new(&rks.grid, &ao, [&half, &half], rks.functional);
    TripletMatrices(columns(rks, |both| {
        let up: Vec<f64> = both.iter().map(|p| 0.5 * p).collect();
        let down: Vec<f64> = up.iter().map(|p| -p).collect();
        let [f, _] = kernel.apply([&up, &down]);
        f
    }))
}

/// A and B by columns (module doc): `respond` gives the part both take, the
/// response matrix of a pair's `P + Pᵀ`; the gaps and the scaled exchange,
/// which the two spin symmetries share, are added here.
fn columns(rks: &Rks, respond: impl Fn(&[f64]) -> Vec<f64>) -> Matrices {
    let scf = &rks.scf;
    let (occupied, virtual_) = orbitals(rks);
    let (n, x) = (scf.fit.nao(), scf.exchange);
    let project = |f: &[f64]| transpose_product(virtual_, &transpose_product(f, occupied, n), n);

    let (nocc, pairs) = (scf.occupied, (scf.nmo() - scf.occupied) * scf.occupied);
    let mut a = Vec::with_capacity(pairs * pairs);
    let mut b = Vec::with_capacity(pairs * pairs);
    for (j, cj) in occupied.chunks_exact(n).enumerate() {
        for (vb, cb) in virtual_.chunks_exact(n).enumerate() {
            // P + Pᵀ, summed so that it is symmetric exactly.
            let both: Vec<f64> = (0..n * n)
                .map(|at| {
                    let (mu, nu) = (at % n, at / n);
                    cb[mu] * cj[nu] + cj[mu] * cb[nu]
                })
                .collect();
            let (from, both) = (a.len(), project(&respond(&both)));
            a.extend_from_slice(&both);
            b.extend_from_slice(&both);
            if x != 0.0 {
                let p: Vec<f64> = cj
                    .iter()
                    .flat_map(|j| cb.iter().map(move |b| b * j))
                    .collect();
                let k = exchange(&scf.fit, &p);
                let transposed: Vec<f64> = (0..n * n).map(|at| k[at / n + n * (at % n)]).collect();
                // `project` takes Fᵀ C_occ, so K goes in as its transpose.
                for (a, k) in a[from..].iter_mut().zip(project(&transposed)) {
                    *a -= x * k;
                }
                for (b, k) in b[from..].iter_mut().zip(project(&k)) {
                    *b -= x * k;
                }
            }
            let eps = &scf.orbital_energies;
            a[from + from / pairs] += eps[nocc + vb] - eps[j];
        }
    }
    Matrices { pairs, a, b }
}

/// Every singlet state of the Tamm-Dancoff approximation, `matrices` of `rks`.
///
/// # Errors
///
/// [`eigh`]'s.
pub fn tda(rks: &Rks, matrices: &Matrices) -> Result<Excitations> {
    let (energies, x) = eigh(&matrices.a, matrices.pairs)?;
    let y = vec![0.0; x.len()];
    Ok(states(rks, energies, x, y))
}

/// Every singlet state of the full linear response, `matrices` of `rks`.
///
/// # Errors
///
/// [`eigh`]'s, and [`Error::numerical`] if `A − B` or `A + B` is not
/// positive definite: the SCF is not a stable minimum.
pub fn tddft(rks: &Rks, matrices: &Matrices) -> Result<Excitations> {
    let (energies, x, y) = full_response(&matrices.a, &matrices.b, matrices.pairs)?;
    Ok(states(rks, energies, x, y))
}

/// Every triplet state of the Tamm-Dancoff approximation.
///
/// # Errors
///
/// [`eigh`]'s.
pub fn triplet_tda(TripletMatrices(matrices): &TripletMatrices) -> Result<Triplets> {
    let (energies, x) = eigh(&matrices.a, matrices.pairs)?;
    let y = vec![0.0; x.len()];
    Ok(Triplets { energies, x, y })
}

/// Every triplet state of the full linear response.
///
/// # Errors
///
/// [`eigh`]'s, and [`Error::numerical`]: a triplet instability, by that name,
/// if `A + B` has a negative eigenvalue; or if `A − B` has one.
pub fn triplet_tddft(TripletMatrices(matrices): &TripletMatrices) -> Result<Triplets> {
    // ω² would show it only past the root of A − B, which can fail first.
    let sum: Vec<f64> = (matrices.a.iter().zip(&matrices.b))
        .map(|(a, b)| a + b)
        .collect();
    let (stability, _) = eigh(&sum, matrices.pairs)?;
    if let Some(least) = stability.first().filter(|least| **least < 0.0) {
        return Err(Error::numerical(format!(
            "a triplet instability: the lowest eigenvalue of the triplets' A + B is {least:e} \
             hartree, so an open-shell determinant lies below the closed shell"
        )));
    }
    let (energies, x, y) = full_response(&matrices.a, &matrices.b, matrices.pairs)?;
    Ok(Triplets { energies, x, y })
}

/// The energies, X and Y of every state of the full linear response of the
/// `n × n` `a` and `b` (module doc): the singlets', the triplets' or, over
/// both spins' pairs, [`crate::uks_excitations`]'.
///
/// # Errors
///
/// [`tddft`]'s.
pub(crate) fn full_response(
    a: &[f64],
    b: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let sum: Vec<f64> = a.iter().zip(b).map(|(a, b)| a + b).collect();
    let difference: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    let root = sqrt(&difference, n)?;
    let (squares, z) = eigh(
        &transpose_product(&root, &transpose_product(&sum, &root, n), n),
        n,
    )?;
    if let Some(square) = squares.iter().find(|s| **s <= 0.0) {
        return Err(Error::numerical(format!(
            "the square of an excitation energy is {square:e}: the SCF is not a stable minimum"
        )));
    }
    let energies: Vec<f64> = squares.iter().map(|s| s.sqrt()).collect();
    let mut plus = transpose_product(&root, &z, n);
    for (plus, omega) in plus.chunks_exact_mut(n).zip(&energies) {
        plus.iter_mut().for_each(|p| *p /= omega.sqrt());
    }
    let mut minus = transpose_product(&sum, &plus, n);
    for (minus, omega) in minus.chunks_exact_mut(n).zip(&energies) {
        minus.iter_mut().for_each(|m| *m /= omega);
    }
    let half = |sign: f64| -> Vec<f64> {
        let both = plus.iter().zip(&minus);
        both.map(|(p, m)| 0.5 * (p + sign * m)).collect()
    };
    Ok((energies, half(1.0), half(-1.0)))
}

/// The singlet states with their transition dipoles and strengths.
fn states(rks: &Rks, energies: Vec<f64>, x: Vec<f64>, y: Vec<f64>) -> Excitations {
    let n = rks.scf.fit.nao();
    let (occupied, virtual_) = orbitals(rks);
    let moments = dipole_matrices(&rks.basis)
        .map(|m| transpose_product(virtual_, &transpose_product(&m, occupied, n), n));
    let pairs = moments[0].len();
    let dipoles: Vec<[f64; 3]> = (x.chunks_exact(pairs).zip(y.chunks_exact(pairs)))
        .map(|(x, y)| {
            [0, 1, 2].map(|k| {
                let terms = moments[k].iter().zip(x.iter().zip(y));
                2.0_f64.sqrt() * terms.map(|(m, (x, y))| m * (x + y)).sum::<f64>()
            })
        })
        .collect();
    let strengths = (energies.iter().zip(&dipoles))
        .map(|(omega, d)| 2.0 / 3.0 * omega * d.iter().map(|d| d * d).sum::<f64>())
        .collect();
    Excitations {
        energies,
        x,
        y,
        dipoles,
        strengths,
    }
}

/// `rks`'s occupied and virtual orbitals, each `nao` rows column-major.
fn orbitals(rks: &Rks) -> (&[f64], &[f64]) {
    rks.scf.c.split_at(rks.scf.fit.nao() * rks.scf.occupied)
}

/// `Aᵀ B` of two column-major matrices of `n` rows, a column a task.
pub(crate) fn transpose_product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let column = |b: &[f64]| -> Vec<f64> {
        let dot = |a: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum();
        a.chunks_exact(n).map(dot).collect()
    };
    let columns: Vec<Vec<f64>> = b.par_chunks_exact(n).map(column).collect();
    columns.concat()
}
