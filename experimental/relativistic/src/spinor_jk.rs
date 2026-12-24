//! The fitted Coulomb and exchange matrices of a complex two-component
//! density (#6165), over `fb_host_scf`'s real ones: what a general
//! Hartree-Fock over spinors adds to its core Hamiltonian.
//!
//! **The matrices.** A two-component matrix is `2n × 2n` complex,
//! column-major, all alpha functions then all beta (PySCF's GHF order), so
//! block `(s, t)`'s element `(μ, ν)` is at `(μ + n s) + 2n (ν + n t)`. The
//! density of spinors `C` with occupations `f` is `D = C f C†`,
//! `D_μs,νt = Σ_i C_μs,i f_i C*_νt,i`.
//!
//! **The sums.** With [`Fit`]'s `B`, real and symmetric in its pair,
//!
//! ```text
//! J_st,μν = δ_st Σ_R B_R,μν Σ_λσ B_R,λσ (D_aa + D_bb)_λσ
//! K_st,μν = Σ_R Σ_λσ B_R,μλ D_st,λσ B_R,σν       (K_st = Σ_R B_R D_st B_R)
//! ```
//!
//! **The index order of `K` is `D`'s.** Block `(s, t)` of `K` comes from
//! block `(s, t)` of `D`, and `D`'s row index `λ` is contracted beside
//! `K`'s row index `μ`: nothing is transposed or conjugated. The Fock
//! matrix is `F = h + J − K`, no half (each spinor holds one electron), and
//! the two-electron energy is `½ Re tr[D (J − K)]`. A build that transposed
//! `D` (`Dᵀ = D*`) would give `Kᵀ = K*`, Hermitian too and the same for a
//! real density, so only a complex reference tells the two apart
//! (`tests/spinor_jk.rs`).
//!
//! **The parts.** `D_aa + D_bb` is Hermitian, so its imaginary part is
//! antisymmetric and falls out against `B`'s symmetric pair: `J` is one
//! [`coulomb`] of the real part, real, the same in both spin blocks. `B` is
//! real, so each block of `K` is two [`exchange`]s, of the real and the
//! imaginary part. The three blocks `aa`, `bb` and `ba` are computed and
//! `K_ab = K_ba†`: seven real builds in all.
//!
//! Only `D`'s lower triangle is read, as `linalg::eigh_hermitian` reads its
//! input: `D_ba` whole, and the lower triangles of `D_aa` and `D_bb`, their
//! diagonals' imaginary parts taken as zero. Both results are exactly
//! Hermitian, the diagonal blocks of `K` as `(K + K†) / 2`.

use contracts::debug_requires;
use faer::c64;
use fb_core::eq;
use fb_host_scf::jk::{Fit, coulomb, exchange};

/// The fitted Coulomb and exchange matrices `(J, K)` of the Hermitian
/// two-component `density`, `D = C f C†`, each `2n × 2n` column-major in the
/// module's order, `n = fit.nao()`, and exactly Hermitian; the Fock matrix
/// is `h + J − K`. Only `density`'s lower triangle is read; it need not be
/// positive.
#[debug_requires(eq!(density.len(), 4 * fit.nao() * fit.nao()), "density is 2n × 2n")]
#[must_use]
pub fn jk(fit: &Fit, density: &[c64]) -> (Vec<c64>, Vec<c64>) {
    let n = fit.nao();
    let at = |row: usize, col: usize| row + 2 * n * col;
    let mut j = vec![c64::new(0.0, 0.0); 4 * n * n];
    let mut k = j.clone();

    let mut charge = vec![0.0; n * n];
    for nu in 0..n {
        for mu in nu..n {
            charge[mu + n * nu] = density[at(mu, nu)].re + density[at(n + mu, n + nu)].re;
        }
    }
    let real = coulomb(fit, &charge);
    for nu in 0..n {
        for mu in 0..n {
            let value = c64::new(real[mu + n * nu], 0.0);
            j[at(mu, nu)] = value;
            j[at(n + mu, n + nu)] = value;
        }
    }

    for start in [0, n] {
        let block = block_exchange(fit, |mu, nu| {
            if mu > nu {
                density[at(start + mu, start + nu)]
            } else if mu == nu {
                c64::new(density[at(start + mu, start + mu)].re, 0.0)
            } else {
                density[at(start + nu, start + mu)].conj()
            }
        });
        for nu in 0..n {
            for mu in 0..n {
                let (x, y) = (block[mu + n * nu], block[nu + n * mu]);
                k[at(start + mu, start + nu)] = c64::new(0.5 * (x.re + y.re), 0.5 * (x.im - y.im));
            }
        }
    }
    let block = block_exchange(fit, |mu, nu| density[at(n + mu, nu)]);
    for nu in 0..n {
        for mu in 0..n {
            let value = block[mu + n * nu];
            k[at(n + mu, nu)] = value;
            k[at(nu, n + mu)] = value.conj();
        }
    }
    (j, k)
}

/// `Σ_R B_R D B_R`, column-major `n × n`, of one spin block `D`, its
/// element `(μ, ν)` given by `block`.
fn block_exchange(fit: &Fit, block: impl Fn(usize, usize) -> c64) -> Vec<c64> {
    let n = fit.nao();
    let elements: Vec<c64> = (0..n * n).map(|i| block(i % n, i / n)).collect();
    let part = |of: fn(&c64) -> f64| -> Vec<f64> {
        exchange(fit, &elements.iter().map(of).collect::<Vec<f64>>())
    };
    part(|z| z.re)
        .into_iter()
        .zip(part(|z| z.im))
        .map(|(re, im)| c64::new(re, im))
        .collect()
}
