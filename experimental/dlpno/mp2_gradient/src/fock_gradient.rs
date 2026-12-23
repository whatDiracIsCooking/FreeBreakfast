//! A matrix contracted with the AO Fock matrix's nuclear derivative at a
//! fixed density (#5760), `Σ_μν M_μν ∂F_μν/∂x`, and the Fock matrix it is
//! the derivative of: `F = T + V + J[D] − ½ K[D]`, J and K fitted in the
//! molecule's fitting set, as `fb_host_scf::jk` fits them.
//!
//! The density's own dependence on the geometry is the orbital response's,
//! not this module's. `notes/fock_gradient.md` derives the two-electron
//! part: one `Γ` for the three-centre derivative and one matrix for the
//! metric's.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2::linalg::{cholesky_solve, matmul, unpack_lower};
use fb_dlpno_mp2::molecules::TestMolecule;
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::rhf::core_hamiltonian;
use fb_host_scf::three_center::{pair_count, tensor_into};
use fb_host_scf::three_center_gradient::{atoms_of, contract_gamma};
use fb_integrals_host::df_metric::metric;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use rayon::prelude::*;

/// The closed-shell Fock matrix of the symmetric `density` (`2 C_occ
/// C_occᵀ` for an SCF's), both column-major `nao × nao`. Only the
/// density's lower triangle is read.
///
/// # Errors
///
/// A set is not carried, or the fitting metric is not positive definite.
pub fn fock(molecule: &TestMolecule, density: &[f64]) -> Result<Vec<f64>> {
    let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
    let (j, k) = jk(&Fit::new(&basis, &aux)?, density);
    let mut f = core_hamiltonian(&basis, &molecule.molecule);
    for (f, (j, k)) in f.iter_mut().zip(j.iter().zip(&k)) {
        *f += j - 0.5 * k;
    }
    Ok(f)
}

/// `Σ_μν M_μν ∂F_μν/∂x` of [`fock`] at the fixed `density`, at `3 A + k`.
/// Only the symmetric part of `m` enters, and only the density's lower
/// triangle is read.
///
/// # Errors
///
/// As [`fock`]'s.
#[debug_requires(eq!(m.len(), density.len()), "m and the density are both nao × nao")]
pub fn fock_gradient(molecule: &TestMolecule, density: &[f64], m: &[f64]) -> Result<Vec<f64>> {
    let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let m = symmetric(n, |mu, nu| 0.5 * (m[mu + n * nu] + m[nu + n * mu]));
    let d = symmetric(n, |mu, nu| density[mu + n * nu]);

    // X = V⁻¹ (P|μν), naux × npairs.
    let v = unpack_lower(naux, &metric(&aux));
    let mut eri3 = vec![0.0; pair_count(n) * naux];
    tensor_into(&basis, &aux, &mut eri3);
    let x = cholesky_solve(&v, naux, &eri3, pair_count(n))?;
    drop(eri3);
    let (gamma, metric_bar) = two_electron_adjoints(&x, naux, n, &d, &m);

    let mut out = contract_gamma(&basis, &aux, &atoms_of(&aux), &gamma).atoms;
    let terms = [
        kinetic_gradient(&basis, &m),
        potential_en_gradient(&basis, &point_charges(&molecule.molecule), &m),
        metric_gradient(&aux, &metric_bar),
    ];
    for term in &terms {
        for (o, t) in out.iter_mut().zip(term) {
            *o += t;
        }
    }
    Ok(out)
}

/// The adjoints of `⟨M, J[D] − ½ K[D]⟩` in the three-centre tensor and in
/// the metric, from `x = V⁻¹ (P|μν)` (`naux × npairs`) and symmetric `d`
/// and `m`: `Γ` in `contract_gamma`'s layout, each pair's both orders
/// summed, and the full `naux × naux` matrix.
fn two_electron_adjoints(
    x: &[f64],
    naux: usize,
    n: usize,
    d: &[f64],
    m: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let npairs = pair_count(n);
    let pack = |a: &[f64]| -> Vec<f64> {
        let mut packed = Vec::with_capacity(npairs);
        for mu in 0..n {
            for nu in 0..=mu {
                packed.push(if mu == nu { 1.0 } else { 2.0 } * a[mu + n * nu]);
            }
        }
        packed
    };
    let (d_packed, m_packed) = (pack(d), pack(m));
    // The densities' fitting coefficients, V⁻¹ (P|D) and V⁻¹ (P|M).
    let fitted = |a: &[f64]| matmul(x, (naux, npairs), false, a, (npairs, 1), false);
    let (c_d, c_m) = (fitted(&d_packed), fitted(&m_packed));

    // K's: per P, G_P = D X_P M + M X_P D, packed as the densities are;
    // npairs × naux.
    let exchange: Vec<f64> = (0..naux)
        .into_par_iter()
        .flat_map_iter(|p| {
            let x_p = symmetric(n, |mu, nu| x[p + naux * lower_index(mu, nu)]);
            let dx = matmul(d, (n, n), false, &x_p, (n, n), false);
            let z = matmul(&dx, (n, n), false, m, (n, n), false);
            pack(&symmetric(n, |mu, nu| z[mu + n * nu] + z[nu + n * mu]))
        })
        .collect();
    // Σ_μν X_P G_Q = 2 tr(M X_P D X_Q).
    let mut metric_bar = matmul(x, (naux, npairs), false, &exchange, (npairs, naux), false);
    for (column, c_d) in metric_bar.chunks_exact_mut(naux).zip(&c_d) {
        for (v, c_m) in column.iter_mut().zip(&c_m) {
            *v = 0.25 * *v - c_m * c_d;
        }
    }

    let mut gamma = vec![0.0; npairs * naux];
    for (k, row) in gamma.chunks_exact_mut(naux).enumerate() {
        for (p, g) in row.iter_mut().enumerate() {
            *g = m_packed[k] * c_d[p] + d_packed[k] * c_m[p] - 0.5 * exchange[k + npairs * p];
        }
    }
    (gamma, metric_bar)
}

/// The symmetric column-major `n × n` matrix of `f(μ, ν)`, `ν <= μ`.
fn symmetric(n: usize, f: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for mu in 0..n {
        for nu in 0..=mu {
            let value = f(mu, nu);
            out[mu + n * nu] = value;
            out[nu + n * mu] = value;
        }
    }
    out
}
