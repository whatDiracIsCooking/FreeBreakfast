//! The self-consistent closed-shell Kohn-Sham energy of a pure functional,
//! a meta-GGA among them, or a hybrid, and its nuclear gradient and Hessian, density-fitted:
//! [`fb_host_scf::rhf::rhf`] with [`ks::vxc`] through its Fock hook, PySCF's `dft.RKS(mol).density_fit()`.
//!
//! **The equations.** With `D = 2 C_occ C_occᵀ`, `h = T + V`, J and K
//! fitted, x the functional's fraction of exact exchange
//! ([`crate::xc::Functional::exact_exchange`]) and E_xc its semilocal part, the
//! quadrature of [`crate::ks`] on one molecular grid,
//!
//! ```text
//! E = tr(D h) + ½ tr(D J) − (x/4) tr(D K) + E_xc[D] + E_nuc,
//! F = ∂E/∂D = h + J − (x/2) K + V_xc[D],   V_xc = ∂E_xc/∂D,
//! ```
//!
//! so the SCF is `rhf`'s at the exchange fraction x
//! ([`fb_host_scf::rhf::Options::exchange`]; a pure functional's is 0, and
//! no K is built) with a hook that returns `(V_xc[D], E_xc[D])` at each
//! turn's D, the hook's contract
//! ([`fb_host_scf::hook`]) as it stands: `E_xc` is not linear in D, and
//! `V_xc` is its derivative, not a half of anything. `ks::vxc`'s V is the
//! exact derivative of the quadrature `ks::vxc` sums, not of the integral
//! it stands for, so the energy is stationary at the converged orbitals
//! whatever the grid's error.
//!
//! **A range-separated hybrid** ([`crate::xc::Functional::long_range`],
//! `(ω, β)`) adds `−(β/4) tr(D K_lr)` to E and `−(β/2) K_lr` to F, `K_lr` the
//! exchange of `erf(ω r)/r` ([`fb_host_scf::rhf::Options::long_range`]), and
//! its derivative to the gradient. [`rks`](crate::ks_scf::rks) and [`gradient`](crate::ks_scf::gradient) take one;
//! [`polarizability`](crate::ks_scf::polarizability) and
//! [`hessian`](crate::ks_scf::hessian) panic with its name, as every
//! caller of a second partial does ([`crate::xc::Functional::eval2`]).
//!
//! **The grid** is built once, under [`crate::becke::Scheme::Ssf`], and
//! held for the whole SCF: it depends on the nuclei alone. The AOs are evaluated chunk
//! by chunk at every build, not kept.
//!
//! **What is returned.** `rhf`'s last build is the converged one and its
//! `Scf` is that build's (`density` the D it was given, `fock` and
//! `energy` its own), so the last hook call's E_xc and electron count
//! belong to the same D.
//!
//! **The gradient** ([`gradient`](crate::ks_scf::gradient)) is the derivative of that energy with the
//! grid, the AOs and the fitting set all moving with the nuclei. The energy
//! is stationary in D, so D's own response enters only through the
//! orbitals' orthonormality, `−Σ W ∂S` with `W = ½ D F D` over the full F,
//! V_xc in it:
//!
//! ```text
//! dE/dR = dE_DF-RHF/dR (at x, W over F) + ∂E_xc/∂R |_D,
//! ```
//!
//! [`fb_host_scf::rhf_gradient::rhf_gradient`] at the SCF's exchange
//! fraction with [`ks_gradient::gradient`](crate::ks_gradient::gradient) as
//! its hook's term, whose three terms carry the whole of the grid's
//! response. So the gradient is the derivative of the energy `rks` returns,
//! not of the grid-free one, and its sum over the atoms is zero.
//!
//! **The polarizability** ([`polarizability`](crate::ks_scf::polarizability))
//! is [`fb_host_scf::cphf`]'s, the coupled-perturbed equations at the SCF's
//! exchange fraction with [`KsKernel::apply`](crate::ks_kernel::KsKernel::apply)
//! as their `Kernel`:
//!
//! ```text
//! (ε_a − ε_i) U_ai + C_virᵀ (J − (x/2) K + f_xc)[δD] C_occ = −C_virᵀ r C_occ.
//! ```
//!
//! A uniform field moves neither the nuclei nor the AOs, so the grid stands
//! still and no response of it enters: α is the derivative of the dipole of
//! the SCF on this grid.
//!
//! **The Hessian** ([`hessian`](crate::ks_scf::hessian)) is that gradient's
//! derivative, [`fb_host_scf::rhf_hessian::rhf_hessian`] at the SCF's
//! exchange fraction with the xc term's three parts as its hook
//! ([`fb_host_scf::hook`], "The Hessian's terms"):
//!
//! ```text
//! ∂²E_xc/∂R∂R' |_D     ks_hessian,      over the 3N unit directions,
//! ∂V_xc/∂R |_D         vxc_derivative,  in F^R: the right-hand sides and the response,
//! f_xc[δD]             ks_kernel,       wherever G meets a change of D.
//! ```
//!
//! The grid stands still while D alone changes, so its response is in the
//! first two and not in the kernel.
//! [`GridResponse::Fixed`](crate::ks_hessian::GridResponse) leaves the
//! riding and weight terms out of both, which is what PySCF's analytic
//! Hessian computes: not the derivative of any gradient here, and not
//! translation invariant.
//!
//! **A meta-GGA** has the energy and the gradient alone: its second partials
//! are not written, so the polarizability and the Hessian are errors that
//! name it.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result};
use fb_host_scf::cphf;
use fb_host_scf::hook::{HessianHook, HessianTerm};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::rhf_hessian::rhf_hessian;

use crate::ao::Ao;
use crate::becke::Scheme;
use crate::ks;
use crate::ks_gradient;
use crate::ks_hessian::{GridResponse, hessian_products};
use crate::ks_kernel::KsKernel;
use crate::molecule::MolecularGrid;
use crate::response;
use crate::vxc_derivative::vxc_derivative;
use crate::xc::Functional;

/// A converged closed-shell Kohn-Sham SCF.
#[derive(Clone, Debug)]
pub struct Rks {
    /// The SCF: its `energy` the total, E_xc and the nuclear repulsion
    /// included, its `fock` `h + J − (x/2) K + V_xc`, its `exchange` x.
    pub scf: Scf,
    /// The functional it ran with.
    pub functional: Functional,
    /// The semilocal `E_xc` at `scf.density`, hartree: a hybrid's exact
    /// exchange is not in it.
    pub exc: f64,
    /// The electron count on the grid at `scf.density`, `Σ_g w_g ρ_g`.
    pub electrons: f64,
    /// The grid every build took.
    pub grid: MolecularGrid,
    /// The molecule, and the two bases placed on it, it ran on.
    pub molecule: Molecule,
    pub basis: BasisSet,
    pub aux: BasisSet,
}

/// The nuclear gradient of a converged [`Rks`] and its terms, hartree/bohr,
/// each `3 natoms` values, `3 A + k`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// `dE/dR`, every term's sum.
    pub total: Vec<f64>,
    /// [`fb_host_scf::rhf_gradient::NuclearGradient::terms`]'s: kinetic,
    /// potential, overlap, Coulomb, exact exchange (zero for a pure
    /// functional) and nuclear repulsion.
    pub terms: [Vec<f64>; 6],
    /// The semilocal E_xc's, at fixed D: explicit, riding and weight.
    pub xc: response::Gradient,
}

/// The self-consistent Kohn-Sham energy of the closed-shell `molecule` in
/// `basis`, fitted in `aux` (both placed `primitive_normalized()` on
/// `molecule`, `basis` by name, as [`rhf`] takes them), with `functional`
/// on the [`Scheme::Ssf`] grid of `level`.
///
/// `options` is [`rhf`]'s, but for its exchange, which is `functional`'s
/// [`exact_exchange`](Functional::exact_exchange) and
/// [`long_range`](Functional::long_range): whatever `options.exchange` and
/// `options.long_range` hold is not read.
///
/// # Errors
///
/// - [`MolecularGrid::new`]'s, for a level or an element without a grid;
/// - [`ks::vxc`]'s;
/// - [`rhf`]'s: an open shell, a metric or an eigensolve that fails, or a
///   run that does not converge.
pub fn rks(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    level: usize,
    functional: Functional,
    options: &Options,
) -> Result<Rks> {
    let (charges, nuclei) = nuclei(molecule);
    let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf)?;
    let ao = Ao::new(basis);
    let core = core_hamiltonian(basis, molecule);
    let options = Options {
        exchange: functional.exact_exchange(),
        long_range: functional.long_range(),
        ..*options
    };
    // The last build's E_xc and N, or the first error: a hook returns no
    // Result, so a failed build hands the SCF zeros and is reported after.
    let mut last = Ok((0.0, 0.0));
    let mut hook = |d: &[f64]| match ks::vxc(&grid, &ao, d, functional) {
        Ok(xc) => {
            if last.is_ok() {
                last = Ok((xc.exc, xc.electrons));
            }
            (xc.matrix, xc.exc)
        }
        Err(e) => {
            if last.is_ok() {
                last = Err(e);
            }
            (vec![0.0; d.len()], 0.0)
        }
    };
    let scf = rhf(molecule, basis, aux, &core, Some(&mut hook), &options);
    let (exc, electrons) = last?;
    Ok(Rks {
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

/// The nuclear gradient of `rks`'s energy, every response of the grid and
/// of the fitting set in it (module doc). Its error is first order in the
/// SCF's residual.
///
/// # Errors
///
/// [`ks_gradient::gradient`]'s.
pub fn gradient(rks: &Rks) -> Result<Gradient> {
    let scf = &rks.scf;
    let xc = ks_gradient::gradient(&rks.grid, &rks.basis, &scf.density, rks.functional)?;
    // The hook is called at `scf.density`, the D `xc` is at.
    let mut hook = |_: &[f64]| xc.total();
    let rest = rhf_gradient(&rks.molecule, &rks.basis, &rks.aux, scf, Some(&mut hook));
    Ok(Gradient {
        total: rest.total,
        terms: rest.terms,
        xc,
    })
}

/// An error naming the functional where it is a meta-GGA, for `what`, which
/// takes the kernel f_xc.
fn refuse_meta_gga(functional: Functional, what: &str) -> Result<()> {
    if functional.needs_tau() {
        return Err(Error::unsupported(format!(
            "ks_scf::{what}: {functional:?} is a meta-GGA, whose second partials are not written"
        )));
    }
    Ok(())
}

/// The static dipole polarizability of a converged [`Rks`], `α[k][l] =
/// ∂μ_k/∂E_l`, atomic units (module doc). Its error is first order in the
/// SCF's and in the response's residual, `options.tolerance`.
///
/// # Panics
///
/// For a range-separated hybrid ([`Functional::eval2`]).
///
/// # Errors
///
/// - a meta-GGA, refused by name;
/// - [`fb_host_scf::cphf::polarizability`]'s: the SCF is not a minimum, or
///   the equations did not converge.
pub fn polarizability(rks: &Rks, options: &cphf::Options) -> Result<[[f64; 3]; 3]> {
    refuse_meta_gga(rks.functional, "polarizability")?;
    let ao = Ao::new(&rks.basis);
    let kernel = KsKernel::new(&rks.grid, &ao, &rks.scf.density, rks.functional);
    let mut apply = |d: &[f64]| kernel.apply(d);
    cphf::polarizability(&rks.scf, &rks.basis, Some(&mut apply), options)
}

/// What [`hessian`] runs with.
#[derive(Clone, Copy, Debug)]
pub struct HessianOptions {
    /// The orbitals' response's.
    pub response: cphf::Options,
    /// Whether the grid moves with the nuclei. Default
    /// [`GridResponse::Full`], the derivative of [`gradient`].
    pub grid: GridResponse,
}

impl Default for HessianOptions {
    fn default() -> Self {
        Self {
            response: cphf::Options::default(),
            grid: GridResponse::Full,
        }
    }
}

/// The nuclear Hessian of a converged [`Rks`] and its terms, hartree/bohr²,
/// each `3N × 3N` with `(3 A + i, 3 B + j)` at `(3 A + i) * 3N + 3 B + j`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hessian {
    /// `d²E/dR dR'`, every term's sum, symmetric to the response's residual.
    pub total: Vec<f64>,
    /// [`fb_host_scf::rhf_hessian::NuclearHessian::terms`]'s: one-electron,
    /// nuclear repulsion, Coulomb, exact exchange (zero for a pure
    /// functional) and the orbitals' response, V_xc's part in it.
    pub terms: [Vec<f64>; 5],
    /// The semilocal E_xc's at fixed D, the derivatives of the gradient's
    /// explicit, riding and weight terms ([`crate::ks_hessian`]).
    pub xc: [Vec<f64>; 3],
    /// The orbital Hessian's products each coordinate's equations took.
    pub iterations: Vec<usize>,
}

/// The nuclear Hessian of `rks`'s energy, every response of the grid and of
/// the fitting set in it unless `options` holds the grid (module doc). Its
/// error is first order in the SCF's and in the response's residual.
///
/// # Panics
///
/// For a range-separated hybrid ([`Functional::eval2`]).
///
/// # Errors
///
/// - a meta-GGA, refused by name;
/// - [`hessian_products`]' and [`vxc_derivative`]'s;
/// - [`rhf_hessian`]'s: the SCF is not a minimum, or a coordinate's
///   equations did not converge.
pub fn hessian(rks: &Rks, options: &HessianOptions) -> Result<Hessian> {
    let (grid, basis, functional) = (&rks.grid, &rks.basis, rks.functional);
    refuse_meta_gga(functional, "hessian")?;
    let density = &rks.scf.density;
    let n3 = 3 * grid.nuclei.len();
    let units: Vec<Vec<f64>> = (0..n3)
        .map(|c| (0..n3).map(|r| f64::from(u8::from(r == c))).collect())
        .collect();
    let columns = hessian_products(grid, basis, density, functional, options.grid, &units)?;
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
    let potentials = vxc_derivative(grid, basis, density, functional)?;
    // The hook is called once, at `scf.density`, the D its parts are at.
    let mut parts = Some(HessianTerm {
        second: (0..n3 * n3)
            .map(|at| xc.iter().map(|t| t[at]).sum())
            .collect(),
        potentials: match options.grid {
            GridResponse::Full => potentials.total(),
            GridResponse::Fixed => potentials.explicit,
        },
    });
    let ao = Ao::new(basis);
    let kernel = KsKernel::new(grid, &ao, density, functional);
    let mut term = |_: &[f64]| parts.take().expect("the hook is called once");
    let mut apply = |d: &[f64]| kernel.apply(d);
    let hook = HessianHook {
        term: &mut term,
        kernel: Some(&mut apply),
    };
    let rest = rhf_hessian(
        &rks.molecule,
        basis,
        &rks.aux,
        &rks.scf,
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

/// The charges and positions (bohr) of `molecule`'s nuclei, as a grid takes
/// them.
pub(crate) fn nuclei(molecule: &Molecule) -> (Vec<u32>, Vec<[f64; 3]>) {
    molecule
        .atoms()
        .iter()
        .map(|atom| {
            let r = &atom.position;
            (u32::from(atom.element.z()), [r.x, r.y, r.z])
        })
        .unzip()
}
