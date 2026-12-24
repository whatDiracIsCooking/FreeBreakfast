//! The total nuclear Hessian of the solvated DF-RKS (#6411), the derivative
//! of `ks_gradient::gradient`: `fb_host_scf::rhf_hessian` at the functional's
//! exchange fraction, each of its hook's three parts the grid crate's and
//! this package's summed:
//!
//! | The hook's part | The functional's | The solvent's |
//! |-----------------|------------------|---------------|
//! | `second`, at a fixed D | `fb_grid::ks_hessian` over the 3N unit directions | `hessian::solvent_hessian` |
//! | `potentials`, `∂F/∂R` at a fixed D | `fb_grid::vxc_derivative` | `fock_derivative::fock_derivative` |
//! | `kernel`, `δD → δF` | `fb_grid::ks_kernel` | `response::kernel` |
//!
//! `total_hessian::solvent_term` is the solvent's first two. The two models
//! meet in the orbitals' response alone.
//!
//! [`GridResponse::Fixed`] holds the grid's points and weights in the
//! functional's parts, as PySCF's analytic Hessian does: then it is the
//! derivative of no gradient. The cavity moves with the nuclei in both.

use fb_core::error_handling::Result;
use fb_grid::ao::Ao;
use fb_grid::ks_hessian::{GridResponse, hessian_products};
use fb_grid::ks_kernel::KsKernel;
use fb_grid::ks_scf::HessianOptions;
use fb_grid::response;
use fb_grid::vxc_derivative::vxc_derivative;
use fb_host_scf::hook::{HessianHook, HessianTerm};
use fb_host_scf::rhf_hessian::rhf_hessian;

use crate::energy::Pcm;
use crate::ks::SolvatedRks;
use crate::ks_response::kernel;
use crate::total_hessian::solvent_term;

/// The Hessian and its terms, hartree/bohr², each `3N × 3N` with
/// `(3 A + i, 3 B + j)` at `(3 A + i) * 3N + 3 B + j`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hessian {
    /// `d²E/dR dR'`, every term's sum. Not symmetrized: its asymmetry is the
    /// response's residual.
    pub total: Vec<f64>,
    /// `fb_host_scf::rhf_hessian::NuclearHessian::terms`' five at the
    /// solvated density, the orbitals' response with both models in it.
    pub terms: [Vec<f64>; 5],
    /// The semilocal E_xc's at fixed D: the derivatives of the gradient's
    /// explicit, riding and weight terms.
    pub xc: [Vec<f64>; 3],
    /// The solvent's, `∂²G/∂R∂R'` at fixed D.
    pub solvent: Vec<f64>,
    /// The orbital Hessian's products each coordinate's equations took.
    pub iterations: Vec<usize>,
}

/// The nuclear Hessian of `solvated`, `ks::solvated_rks`'s in `pcm`. Its
/// error is first order in the SCF's and in the response's residual.
///
/// # Errors
///
/// `hessian_products`', `vxc_derivative`'s and [`solvent_term`]'s; and
/// `rhf_hessian`'s: the SCF is not a minimum, or a coordinate's equations did
/// not converge.
pub fn hessian(pcm: &Pcm, solvated: &SolvatedRks, options: &HessianOptions) -> Result<Hessian> {
    let rks = &solvated.rks;
    let (grid, basis, functional) = (&rks.grid, &rks.basis, rks.functional);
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
    let derivative = vxc_derivative(grid, basis, density, functional)?;
    let functional_potentials = match options.grid {
        GridResponse::Full => derivative.total(),
        GridResponse::Fixed => derivative.explicit,
    };

    let mut term = solvent_term(pcm, density)?;
    let solvent = term.second.clone();
    for part in &xc {
        add(&mut term.second, part);
    }
    for (potential, part) in term.potentials.iter_mut().zip(&functional_potentials) {
        add(potential, part);
    }
    // The hook is called once, at `density`, the D its parts are at.
    let mut term = Some(term);
    let mut term = |_: &[f64]| -> HessianTerm { term.take().expect("the hook is called once") };
    let ao = Ao::new(basis);
    let functional_kernel = KsKernel::new(grid, &ao, density, functional);
    let mut apply = |delta: &[f64]| kernel(&functional_kernel, pcm, delta);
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
        solvent,
        iterations: rest.iterations,
    })
}

fn add(to: &mut [f64], x: &[f64]) {
    to.iter_mut().zip(x).for_each(|(to, x)| *to += x);
}
