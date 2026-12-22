//! The host's ends of layout A's contraction: the packed density `Dp`
//! that the lines take as `x`, and the fold of the six vectors `v^m_k`,
//! `v^n_k` into the gradient (`reference/README.md`, "Conventions").

use contracts::debug_requires;
use fb_basis::BasisSet;

use crate::cuts::{pidx, tri};

/// `D` (`n_ao × n_ao`, row-major) packed: `Dp[pidx(m, n)]` is
/// `D_mn + D_nm` off the diagonal and `D_mm` on it.
#[debug_requires(density.len() == n_ao * n_ao, "the density is n_ao × n_ao")]
pub fn packed(density: &[f64], n_ao: usize) -> Vec<f64> {
    let mut dp = Vec::with_capacity(tri(n_ao));
    for m in 0..n_ao {
        for n in 0..m {
            dp.push(density[m * n_ao + n] + density[n * n_ao + m]);
        }
        dp.push(density[m * n_ao + m]);
    }
    dp
}

/// The atom of each of `basis`' spherical AOs.
fn ao_atoms(basis: &BasisSet) -> Vec<usize> {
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

/// `g[A, k] = Σ_(mn) Dp_mn ([m on A] v^m_k[mn] + [n on A] v^n_k[mn])`,
/// hartree/bohr, an atom's three directions a row. `v` is the six
/// vectors back to back, `v^m_x, v^m_y, v^m_z, v^n_x, v^n_y, v^n_z`, each
/// `n_pp` long.
#[debug_requires(basis.natoms() > 0, "the basis is placed on a molecule")]
#[debug_requires(
    dp.len() == tri(basis.nao_sphe() as usize) && v.len() == 6 * dp.len(),
    "Dp is n_pp long and v six vectors of n_pp"
)]
pub fn fold(basis: &BasisSet, dp: &[f64], v: &[f64]) -> Vec<[f64; 3]> {
    let atoms = ao_atoms(basis);
    let n_pp = dp.len();
    let mut g = vec![[0.0; 3]; basis.natoms() as usize];
    for (m, &am) in atoms.iter().enumerate() {
        for (n, &an) in atoms[..=m].iter().enumerate() {
            let p = pidx(m, n);
            for k in 0..3 {
                g[am][k] += dp[p] * v[k * n_pp + p];
                g[an][k] += dp[p] * v[(3 + k) * n_pp + p];
            }
        }
    }
    g
}
