//! The spin-conserving excitation energies of a converged open-shell
//! Kohn-Sham SCF ([`crate::uks_scf::Uks`]), in the adiabatic approximation:
//! [`crate::ks_excitations`] over two spins, the Tamm-Dancoff approximation
//! ([`tda`](crate::uks_excitations::tda)) and full linear response
//! ([`tddft`](crate::uks_excitations::tddft)), dense over both spins'
//! occupied-virtual pairs together, so every state is returned.
//!
//! **The matrices** ([`matrices`](crate::uks_excitations::matrices)), σ and τ
//! spins, i and a an occupied and a virtual orbital of σ, j and b of τ, x the
//! functional's fraction of exact exchange, the integrals over real orbitals
//! and fitted as the SCF's:
//!
//! ```text
//! A_σai,τbj = δ_στ δ_ij δ_ab (ε_σa − ε_σi) + (ai|bj) + (ai|f_στ|bj) − δ_στ x (ab|ij),
//! B_σai,τbj =                                (ai|bj) + (ai|f_στ|bj) − δ_στ x (aj|ib),
//! ```
//!
//! `f_στ` the spin-polarized kernel, [`UksKernel`](crate::uks_kernel::UksKernel)'s.
//! J and `f` couple the spins; exchange does not. A column is built from its
//! pair's transition density `P = C_τb C_τjᵀ`, and `P_s = ½ (P + Pᵀ)`, which
//! is all that J and `f` see of it:
//!
//! ```text
//! A_σ·,τbj = C_σ,virᵀ ( J[P_s] + f_στ[P_s] − δ_στ x K[P]  ) C_σ,occ + the gap,
//! B_σ·,τbj = C_σ,virᵀ ( J[P_s] + f_στ[P_s] − δ_στ x K[P]ᵀ ) C_σ,occ.
//! ```
//!
//! `A + B` is [`fb_host_scf::ucphf::product`]'s orbital Hessian. A pure
//! functional builds no K, and its `A − B` is the diagonal of gaps.
//!
//! **The two problems**, their solutions and their normalisation
//! `Xᵀ X − Yᵀ Y = 1`, now over both spins' pairs, are
//! [`crate::ks_excitations`]'s.
//!
//! **The oscillator strengths**, length gauge: the transition dipole is
//! `d_k = Σ_σai (X + Y)_σai (a|r_k|i)`, without the singlet's √2, both spins
//! being in the sum, and `f = ⅔ ω |d|²`. The full response's states sum to the
//! static polarizability, `α_kl = Σ_n 2 d_k d_l / ω_n`.
//!
//! **A closed shell**, `C_α = C_β`: `A_αα + A_αβ` is the singlets' A of
//! [`crate::ks_excitations`] and `A_αα − A_αβ` the triplets', B likewise, so
//! the states are the singlets and the `S_z = 0` triplets together, the latter
//! dark.
//!
//! **What a state is not.** The determinant of an open shell is not in general
//! an eigenfunction of `S²`, and neither are these states: their `⟨S²⟩` is not
//! computed, and nothing here marks a contaminated one. The spin-flip states
//! are another problem.

use fb_core::error_handling::{Error, Result};
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::jk::{coulomb, exchange};
use fb_host_scf::linalg::{eigh, sqrt};
use fb_host_scf::uhf::Spin;

use crate::ao::Ao;
use crate::ks_excitations::{Excitations, transpose_product};
use crate::uks_kernel::UksKernel;
use crate::uks_scf::Uks;

/// The A and B of one SCF (module doc), hartree, each `n × n` column-major,
/// `n` the two spins' pairs: every alpha pair, then every beta one, the pair
/// `(a, i)` of a spin at `a + nvir_σ i`, a counted from the spin's first
/// virtual. That is [`fb_host_scf::ucphf`]'s two blocks end to end. Symmetric
/// to rounding, as built.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrices {
    /// Each spin's occupied-virtual pairs, `nvir_σ nocc_σ`, alpha then beta.
    pub pairs: [usize; 2],
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

/// The A and B of `uks`: one Coulomb, one kernel and, for a hybrid, one
/// exchange build for each occupied-virtual pair of either spin.
#[must_use]
pub fn matrices(uks: &Uks) -> Matrices {
    let scf = &uks.scf;
    let (n, x) = (scf.fit.nao(), scf.exchange);
    let spins = [&scf.alpha, &scf.beta];
    let ao = Ao::new(&uks.basis);
    let densities = spins.map(|s| &s.density[..]);
    let kernel = UksKernel::new(&uks.grid, &ao, densities, uks.functional);

    let pairs = spins.map(|s| (s.orbital_energies.len() - s.occupied) * s.occupied);
    let total = pairs[0] + pairs[1];
    let mut a = Vec::with_capacity(total * total);
    let mut b = Vec::with_capacity(total * total);
    let zero = vec![0.0; n * n];
    for (tau, spin) in spins.into_iter().enumerate() {
        // Where the column's own spin starts in it.
        let own = tau * pairs[0];
        let (occupied, virtual_) = orbitals(spin, n);
        for (j, cj) in occupied.chunks_exact(n).enumerate() {
            for (vb, cb) in virtual_.chunks_exact(n).enumerate() {
                // P_s, summed so that it is symmetric exactly.
                let half: Vec<f64> = (0..n * n)
                    .map(|at| {
                        let (mu, nu) = (at % n, at / n);
                        0.5 * (cb[mu] * cj[nu] + cj[mu] * cb[nu])
                    })
                    .collect();
                let coulomb = coulomb(&scf.fit, &half);
                let mut trial = [&zero[..]; 2];
                trial[tau] = &half;
                let from = a.len();
                for (sigma, mut f) in spins.into_iter().zip(kernel.apply(trial)) {
                    f.iter_mut().zip(&coulomb).for_each(|(f, j)| *f += j);
                    a.extend(project(sigma, &f, n));
                }
                b.extend_from_slice(&a[from..]);
                if x != 0.0 {
                    let p: Vec<f64> = cj
                        .iter()
                        .flat_map(|j| cb.iter().map(move |b| b * j))
                        .collect();
                    let k = exchange(&scf.fit, &p);
                    let transposed: Vec<f64> =
                        (0..n * n).map(|at| k[at / n + n * (at % n)]).collect();
                    // `project` takes Fᵀ C_occ, so K goes in as its transpose.
                    for (m, k) in [(&mut a, &transposed), (&mut b, &k)] {
                        for (m, k) in m[from + own..].iter_mut().zip(project(spin, k, n)) {
                            *m -= x * k;
                        }
                    }
                }
                let eps = &spin.orbital_energies;
                a[from + from / total] += eps[spin.occupied + vb] - eps[j];
            }
        }
    }
    Matrices { pairs, a, b }
}

/// Every state of the Tamm-Dancoff approximation, `matrices` of `uks`; X and
/// Y are in [`Matrices`]' pair order.
///
/// # Errors
///
/// [`eigh`]'s.
pub fn tda(uks: &Uks, matrices: &Matrices) -> Result<Excitations> {
    let (energies, x) = eigh(&matrices.a, matrices.pairs.iter().sum())?;
    let y = vec![0.0; x.len()];
    Ok(states(uks, energies, x, y))
}

/// Every state of the full linear response, `matrices` of `uks`; X and Y are
/// in [`Matrices`]' pair order.
///
/// # Errors
///
/// [`eigh`]'s, and [`Error::numerical`] if `A − B` or `A + B` is not
/// positive definite: the SCF is not a stable minimum.
pub fn tddft(uks: &Uks, matrices: &Matrices) -> Result<Excitations> {
    let Matrices { pairs, a, b } = matrices;
    let n = pairs[0] + pairs[1];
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
    // X + Y = ω^(−½) S Z, then X − Y = ω^(−1) (A + B) (X + Y).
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
    Ok(states(uks, energies, half(1.0), half(-1.0)))
}

/// The states with their transition dipoles and strengths.
fn states(uks: &Uks, energies: Vec<f64>, x: Vec<f64>, y: Vec<f64>) -> Excitations {
    let (scf, n) = (&uks.scf, uks.scf.fit.nao());
    let moments = dipole_matrices(&uks.basis)
        .map(|m| [&scf.alpha, &scf.beta].map(|s| project(s, &m, n)).concat());
    let pairs = moments[0].len();
    let dipoles: Vec<[f64; 3]> = (x.chunks_exact(pairs).zip(y.chunks_exact(pairs)))
        .map(|(x, y)| {
            [0, 1, 2].map(|k| {
                let terms = moments[k].iter().zip(x.iter().zip(y));
                terms.map(|(m, (x, y))| m * (x + y)).sum()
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

/// `C_virᵀ Fᵀ C_occ` of one spin, `n` the AOs.
fn project(spin: &Spin, f: &[f64], n: usize) -> Vec<f64> {
    let (occupied, virtual_) = orbitals(spin, n);
    transpose_product(virtual_, &transpose_product(f, occupied, n), n)
}

/// `spin`'s occupied and virtual orbitals, each `n` rows column-major.
fn orbitals(spin: &Spin, n: usize) -> (&[f64], &[f64]) {
    spin.c.split_at(n * spin.occupied)
}
