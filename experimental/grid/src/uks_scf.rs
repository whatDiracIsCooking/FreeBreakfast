//! The self-consistent open-shell Kohn-Sham energy of a pure functional or
//! a hybrid, and its nuclear gradient and Hessian, density-fitted: [`fb_host_scf::uhf::uhf`] with [`uks::vxc`]
//! through its spin hook, PySCF's `dft.UKS(mol).density_fit()`;
//! [`crate::ks_scf`] for two spins, and its energy at a singlet.
//!
//! **The equations.** With `D_σ = C_σ,occ C_σ,occᵀ`, `D = D_α + D_β`,
//! `h = T + V`, J and K fitted, x the functional's fraction of exact exchange
//! ([`crate::xc::Functional::exact_exchange`]) and E_xc its semilocal part,
//! the quadrature of [`crate::uks`] on one molecular grid,
//!
//! ```text
//! E   = tr(D h) + ½ tr(D J) − (x/2) Σ_σ tr(D_σ K[D_σ]) + E_xc[D_α, D_β] + E_nuc,
//! F_σ = ∂E/∂D_σ = h + J[D] − x K[D_σ] + V_σ,   V_σ = ∂E_xc/∂D_σ,
//! ```
//!
//! so the SCF is `uhf`'s at the exchange fraction x (a pure functional's is
//! 0, and no K is built) with a [`fb_host_scf::hook::UhfHook::Spin`] that
//! returns `(V_α, V_β, E_xc)` at each turn's `(D_α, D_β)`. Each `V_σ` is the exact
//! derivative of the quadrature `uks::vxc` sums, so the energy is stationary
//! in each spin's converged orbitals whatever the grid's error.
//!
//! **The occupation and the start** are `uhf`'s: `N_α − N_β` from the
//! molecule's multiplicity, and the SAD density split by it. A singlet's
//! spins start equal and stay so, which is [`crate::ks_scf::rks`]'s run; a
//! broken-symmetry one is not looked for.
//!
//! **The grid**, and why the last hook call's E_xc and electron counts are
//! the converged densities', are [`crate::ks_scf`]'s.
//!
//! **The gradient** ([`gradient`](crate::uks_scf::gradient)) is the
//! derivative of that energy with the grid, the AOs and the fitting set all
//! moving with the nuclei. The energy is stationary in both spin densities,
//! so their own responses enter only through each spin's orthonormality,
//! `−Σ W ∂S` with `W = Σ_σ D_σ F_σ D_σ` over the full F_σ, V_σ in it:
//!
//! ```text
//! dE/dR = dE_DF-UHF/dR (at x, W over F_σ) + ∂E_xc/∂R |_{D_α, D_β},
//! ```
//!
//! [`fb_host_scf::uhf_gradient::uhf_gradient`] at the SCF's exchange
//! fraction with [`uks_gradient::gradient`](crate::uks_gradient::gradient)
//! as its [`fb_host_scf::hook::UhfGradientHook::Spin`]'s term, whose three
//! terms carry the whole of the grid's response. So the gradient is the
//! derivative of the energy `uks` returns, not of the grid-free one, and its
//! sum over the atoms is zero.
//!
//! **The polarizability** ([`polarizability`](crate::uks_scf::polarizability))
//! is [`fb_host_scf::ucphf`]'s, the two spins' coupled-perturbed equations at
//! the SCF's exchange fraction with
//! [`UksKernel::apply`](crate::uks_kernel::UksKernel::apply) as their
//! `SpinKernel`:
//!
//! ```text
//! (ε_σa − ε_σi) U_σ,ai + C_σ,virᵀ (J[δD_α + δD_β] − x K[δD_σ] + f_σ[δD_α, δD_β]) C_σ,occ
//!     = −C_σ,virᵀ r C_σ,occ.
//! ```
//!
//! The grid stands still, as in [`crate::ks_scf`]'s.
//!
//! **The Hessian** ([`hessian`](crate::uks_scf::hessian)) is that gradient's
//! derivative, [`fb_host_scf::uhf_hessian::uhf_hessian`] at the SCF's
//! exchange fraction with the xc term's three parts as its
//! [`fb_host_scf::hook::UhfHessianHook::Spin`]:
//!
//! ```text
//! ∂²E_xc/∂R∂R' |_{D_α, D_β}   uks_hessian,         over the 3N unit directions,
//! ∂V_σ/∂R |_{D_α, D_β}        uks_vxc_derivative,  in F_σ^R,
//! Σ_τ (∂V_σ/∂D_τ) δD_τ        uks_kernel,          wherever G_σ meets a change of the densities.
//! ```
//!
//! Which of them the grid's response is in, and what
//! [`GridResponse::Fixed`](crate::ks_hessian::GridResponse) leaves out, are
//! [`crate::ks_scf`]'s.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::cphf;
use fb_host_scf::hook::{
    SpinHessianHook, SpinHessianTerm, UhfGradientHook, UhfHessianHook, UhfHook,
};
use fb_host_scf::rhf::{Options, core_hamiltonian};
use fb_host_scf::ucphf;
use fb_host_scf::uhf::{Uhf, uhf};
use fb_host_scf::uhf_gradient::uhf_gradient;
use fb_host_scf::uhf_hessian::uhf_hessian;

use crate::ao::Ao;
use crate::becke::Scheme;
use crate::ks_hessian::GridResponse;
use crate::ks_scf::{Gradient, Hessian, HessianOptions, nuclei};
use crate::molecule::MolecularGrid;
use crate::response;
use crate::uks;
use crate::uks_gradient;
use crate::uks_hessian::hessian_products;
use crate::uks_kernel::UksKernel;
use crate::uks_vxc_derivative::{vxc_derivative, vxc_derivative_terms};
use crate::xc::Functional;

/// A converged open-shell Kohn-Sham SCF, [`crate::ks_scf::Rks`]'s
/// counterpart.
#[derive(Clone, Debug)]
pub struct Uks {
    /// The SCF: its `energy` the total, E_xc and the nuclear repulsion
    /// included, each spin's `fock` `h + J − x K_σ + V_σ`, its `exchange` x.
    pub scf: Uhf,
    /// The functional it ran with.
    pub functional: Functional,
    /// The semilocal `E_xc` at the converged spin densities, hartree: a
    /// hybrid's exact exchange is not in it.
    pub exc: f64,
    /// Each spin's electron count on the grid, `Σ_g w_g ρ_σ,g`, alpha then
    /// beta.
    pub electrons: [f64; 2],
    /// The grid every build took.
    pub grid: MolecularGrid,
    /// The molecule, and the two bases placed on it, it ran on.
    pub molecule: Molecule,
    pub basis: BasisSet,
    pub aux: BasisSet,
}

/// The self-consistent Kohn-Sham energy of `molecule` at its multiplicity,
/// the arguments [`crate::ks_scf::rks`]'s: `options.exchange` is not read.
///
/// # Errors
///
/// - [`MolecularGrid::new`]'s, for a level or an element without a grid;
/// - [`uks::vxc`]'s;
/// - [`uhf`]'s: a multiplicity the electron count does not have, a metric or
///   an eigensolve that fails, or a run that does not converge.
pub fn uks(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    level: usize,
    functional: Functional,
    options: &Options,
) -> Result<Uks> {
    let (charges, nuclei) = nuclei(molecule);
    let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf)?;
    let ao = Ao::new(basis);
    let core = core_hamiltonian(basis, molecule);
    let options = Options {
        exchange: functional.exact_exchange(),
        ..*options
    };
    // The last build's E_xc and counts, or the first error: a hook returns no
    // Result, so a failed build hands the SCF zeros and is reported after.
    let mut last = Ok((0.0, [0.0; 2]));
    let mut hook = |da: &[f64], db: &[f64]| match uks::vxc(&grid, &ao, [da, db], functional) {
        Ok(xc) => {
            if last.is_ok() {
                last = Ok((xc.exc, xc.electrons));
            }
            let [va, vb] = xc.matrices;
            (va, vb, xc.exc)
        }
        Err(e) => {
            if last.is_ok() {
                last = Err(e);
            }
            (vec![0.0; da.len()], vec![0.0; db.len()], 0.0)
        }
    };
    let hook = Some(UhfHook::Spin(&mut hook));
    let scf = uhf(molecule, basis, aux, &core, hook, &options);
    let (exc, electrons) = last?;
    Ok(Uks {
        scf: scf?,
        functional,
        exc,
        electrons,
        grid,
        molecule: molecule.clone(),
        basis: basis.clone(),
        aux: aux.clone(),
    })
}

/// The nuclear gradient of `uks`'s energy and its terms, every response of
/// the grid and of the fitting set in it (module doc): `terms` are
/// [`uhf_gradient`]'s, `xc` the semilocal E_xc's at fixed `D_α` and `D_β`.
/// Its error is first order in the SCF's residual.
///
/// # Errors
///
/// [`uks_gradient::gradient`]'s.
pub fn gradient(uks: &Uks) -> Result<Gradient> {
    let scf = &uks.scf;
    let densities = [&scf.alpha, &scf.beta].map(|spin| spin.density.as_slice());
    let xc = uks_gradient::gradient(&uks.grid, &uks.basis, densities, uks.functional)?;
    // The hook is called at the two densities `xc` is at.
    let mut hook = |_: &[f64], _: &[f64]| xc.total();
    let hook = Some(UhfGradientHook::Spin(&mut hook));
    let rest = uhf_gradient(&uks.molecule, &uks.basis, &uks.aux, scf, hook);
    Ok(Gradient {
        dispersion: vec![0.0; rest.total.len()],
        total: rest.total,
        terms: rest.terms,
        xc,
    })
}

/// The static dipole polarizability of a converged [`Uks`], both spins'
/// response in it, `α[k][l] = ∂μ_k/∂E_l`, atomic units (module doc). Its
/// error is first order in the SCF's and in the response's residual,
/// `options.tolerance`.
///
/// # Errors
///
/// [`fb_host_scf::ucphf::polarizability`]'s: the SCF is not a minimum, or
/// the equations did not converge.
pub fn polarizability(uks: &Uks, options: &cphf::Options) -> Result<[[f64; 3]; 3]> {
    let ao = Ao::new(&uks.basis);
    let densities = [&uks.scf.alpha.density[..], &uks.scf.beta.density[..]];
    let kernel = UksKernel::new(&uks.grid, &ao, densities, uks.functional);
    let mut apply = |da: &[f64], db: &[f64]| kernel.apply([da, db]).into();
    ucphf::polarizability(&uks.scf, &uks.basis, Some(&mut apply), options)
}

/// The nuclear Hessian of `uks`'s energy and its terms, every response of the
/// grid and of the fitting set in it unless `options` holds the grid (module
/// doc): `terms` are [`uhf_hessian`]'s, the response's holding both spins',
/// `xc` the semilocal E_xc's at fixed `D_α` and `D_β`. Its error is first
/// order in the SCF's and in the response's residual.
///
/// # Errors
///
/// - [`hessian_products`]' and [`vxc_derivative`]'s;
/// - [`uhf_hessian`]'s: the SCF is not a minimum, or a coordinate's
///   equations did not converge.
pub fn hessian(uks: &Uks, options: &HessianOptions) -> Result<Hessian> {
    let (grid, basis, functional) = (&uks.grid, &uks.basis, uks.functional);
    let densities = [&uks.scf.alpha, &uks.scf.beta].map(|spin| spin.density.as_slice());
    let n3 = 3 * grid.nuclei.len();
    let units: Vec<Vec<f64>> = (0..n3)
        .map(|c| (0..n3).map(|r| f64::from(u8::from(r == c))).collect())
        .collect();
    let columns = hessian_products(grid, basis, densities, functional, options.grid, &units)?;
    let matrix = |term: fn(&response::Gradient) -> &Vec<f64>| -> Vec<f64> {
        (0..n3 * n3)
            .map(|at| term(&columns[at % n3])[at / n3])
            .collect()
    };
    let xc = [
        matrix(|c| &c.explicit),
        matrix(|c| &c.riding),
        matrix(|c| &c.weight),
    ];
    // The hook is called once, at the two densities its parts are at.
    let mut parts = Some(SpinHessianTerm {
        second: (0..n3 * n3)
            .map(|at| xc.iter().map(|t| t[at]).sum())
            .collect(),
        potentials: match options.grid {
            GridResponse::Full => vxc_derivative(grid, basis, densities, functional)?,
            GridResponse::Fixed => {
                vxc_derivative_terms(grid, basis, densities, functional)?.map(|spin| spin.explicit)
            }
        },
    });
    let ao = Ao::new(basis);
    let kernel = UksKernel::new(grid, &ao, densities, functional);
    let mut term = |_: &[f64], _: &[f64]| parts.take().expect("the hook is called once");
    let mut apply = |da: &[f64], db: &[f64]| kernel.apply([da, db]).into();
    let hook = UhfHessianHook::Spin(SpinHessianHook {
        term: &mut term,
        kernel: Some(&mut apply),
    });
    let rest = uhf_hessian(
        &uks.molecule,
        basis,
        &uks.aux,
        &uks.scf,
        Some(hook),
        &options.response,
    )?;
    Ok(Hessian {
        total: rest.total,
        terms: rest.terms,
        xc,
        iterations: rest.iterations,
    })
}
