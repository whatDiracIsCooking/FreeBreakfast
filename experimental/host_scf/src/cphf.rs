//! The closed-shell coupled-perturbed Hartree-Fock equations, and the
//! static dipole polarizability.
//!
//! **The equations.** A real one-electron perturbation `h¹` (column-major
//! `nao × nao`, symmetric) of a converged [`Scf`] turns the occupied
//! orbitals into the virtual ones, `δC_occ = C_vir U`, `U` the
//! occupied-virtual block (`nvir × nocc`, column-major, `U_ai` at
//! `a + nvir i`). Its response density is
//!
//! ```text
//! δD = 2 (C_vir U C_occᵀ + C_occ Uᵀ C_virᵀ)
//! ```
//!
//! (symmetric, not positive: what [`crate::jk::jk`] already takes), and the
//! first-order stationarity of `F`'s occupied-virtual block is
//!
//! ```text
//! H U = −C_virᵀ h¹ C_occ,   H U = (ε_a − ε_i) U_ai + C_virᵀ (G[δD] + k[δD]) C_occ
//! ```
//!
//! with `G[δD] = J[δD] − (x/2) K[δD]` the fitted two-electron response, `x`
//! the SCF's own exchange fraction ([`Scf::exchange`], 1 for Hartree-Fock;
//! at `x = 0` no K is built), and `k` the caller's [`Kernel`], the linear response `δD -> δF` of a
//! [`crate::hook`] term the SCF ran with (none without a hook). [`product`]
//! is `H U`. It is symmetric, `⟨A, H B⟩ = Σ Δε A B + ¼ tr(δD_A (G + k)[δD_B])`,
//! and positive definite at a stable closed-shell minimum, so the equations
//! are solved by a conjugate gradient, preconditioned by the orbital-energy
//! differences `ε_a − ε_i` ([`solve`]).
//!
//! **The right-hand side.** [`solve`] takes AO matrices `h¹`, for a
//! perturbation that leaves the overlap alone. [`solve_right_hand_sides`]
//! takes the `b` of `H U = b` itself, already in the occupied-virtual
//! space: a nuclear displacement's holds the overlap's derivative weighted
//! by the orbital energies, `ε_i C_virᵀ S¹ C_occ`, which is the projection
//! of no one AO matrix the caller has. [`solve`] projects and calls it.
//!
//! **The solver.** One conjugate gradient per right-hand side, all of them
//! stepped together, each with its own step lengths. A right-hand side is
//! done when its residual's largest element, recomputed as the true
//! residual `b − H x` (not the recurrence's), is under
//! [`Options::tolerance`] (1e-8); a recurrence that claims convergence the
//! true residual does not bear out restarts from the true residual. Not
//! converging in [`Options::max_iterations`] products is an error, as is
//! a non-positive orbital-energy difference or curvature `pᵀ H p`: the
//! SCF is not a minimum the equations are posed at.
//!
//! **A Kohn-Sham SCF** is one with a fraction x and its
//! exchange-correlation term in the hook. The fraction is read off the
//! [`Scf`]; the exchange-correlation kernel `f_xc[δD]` is the caller's
//! [`Kernel`]. An [`Scf`] does not record that it ran with a hook, so
//! nothing here can tell that a kernel is missing: a Kohn-Sham SCF solved
//! without one converges to the wrong response.
//!
//! **The polarizability** ([`polarizability`]) is the one consumer here:
//! with the electron's dipole operator `−r` and a field `E` entering as
//! `h¹ = E · r` (`fb_integrals_host::r_moment`'s dipole matrices `M_k`),
//! `μ_k = −tr(D M_k) + Σ_A Z_A R_A,k`, so
//! `α_kl = ∂μ_k / ∂E_l = −tr(M_k δD_l)` with `δD_l` the response to
//! `h¹ = M_l`. The moments are about the origin; the response density is
//! orthogonal to `S` (`tr(S δD) = 0`), so `α` does not depend on it.

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::r_moment::moment_into;

use crate::jk::{coulomb, jk};
use crate::rhf::Scf;

/// The linear response of a hook's term: from a response density `δD`
/// (column-major `nao × nao`, symmetric), its Fock response `δF`
/// (`nao × nao`, symmetric), added to `G[δD]` in the product. For
/// `hook::quadratic(m, n, λ)`, which is linear in `D`, it is the same
/// closure's matrix, `λ M δD M`.
pub type Kernel<'a> = dyn FnMut(&[f64]) -> Vec<f64> + 'a;

/// What [`solve`] runs with.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The largest element of the true residual `b − H x` under which a
    /// right-hand side has converged. Default 1e-8.
    pub tolerance: f64,
    /// The most products per right-hand side. Default 100.
    pub max_iterations: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            tolerance: 1e-8,
            max_iterations: 100,
        }
    }
}

/// The solutions of [`solve`] or [`solve_right_hand_sides`], one per
/// perturbation or right-hand side, in their order.
#[derive(Clone, Debug)]
pub struct Response {
    /// The occupied-virtual `U` of each, column-major
    /// `nvir × nocc`.
    pub solutions: Vec<Vec<f64>>,
    /// The response density `δD` of each, column-major `nao × nao`,
    /// symmetric.
    pub densities: Vec<Vec<f64>>,
    /// The products each took, the true residuals' included.
    pub iterations: Vec<usize>,
}

/// The occupied-virtual space of one set of converged orbitals: a
/// closed-shell SCF's ([`Space::of`]), or one spin's of a UHF.
pub(crate) struct Space<'a> {
    nao: usize,
    nocc: usize,
    nvir: usize,
    occupied: MatRef<'a, f64>,
    virtual_: MatRef<'a, f64>,
    /// The electrons an occupied orbital holds, 2 or a spin's 1.
    occupation: f64,
    /// `ε_a − ε_i`, `nvir × nocc` column-major.
    pub(crate) gaps: Vec<f64>,
}

impl<'a> Space<'a> {
    fn of(scf: &'a Scf) -> Space<'a> {
        Space::new(&scf.c, &scf.orbital_energies, scf.occupied, 2.0)
    }

    /// Of the orbitals `c` (column-major, one per energy of `eps`), the
    /// first `nocc` of them holding `occupation` electrons each.
    pub(crate) fn new(c: &'a [f64], eps: &[f64], nocc: usize, occupation: f64) -> Space<'a> {
        let nmo = eps.len();
        let nao = c.len() / nmo;
        let nvir = nmo - nocc;
        let c = MatRef::from_column_major_slice(c, nao, nmo);
        let mut gaps = Vec::with_capacity(nvir * nocc);
        for i in 0..nocc {
            gaps.extend((nocc..nmo).map(|a| eps[a] - eps[i]));
        }
        Space {
            nao,
            nocc,
            nvir,
            occupied: c.subcols(0, nocc),
            virtual_: c.subcols(nocc, nvir),
            occupation,
            gaps,
        }
    }

    /// `δD = n (C_vir U C_occᵀ + C_occ Uᵀ C_virᵀ)`, `n` the occupation.
    pub(crate) fn density(&self, u: &[f64]) -> Vec<f64> {
        let u = MatRef::from_column_major_slice(u, self.nvir, self.nocc);
        let half = self.virtual_ * u * self.occupied.transpose();
        let n = self.nao;
        let mut d = Vec::with_capacity(n * n);
        for j in 0..n {
            d.extend((0..n).map(|i| self.occupation * (half[(i, j)] + half[(j, i)])));
        }
        d
    }

    /// `C_virᵀ X C_occ` of a column-major `nao × nao` `x`.
    pub(crate) fn project(&self, x: &[f64]) -> Vec<f64> {
        let x = MatRef::from_column_major_slice(x, self.nao, self.nao);
        to_vec((self.virtual_.transpose() * x * self.occupied).as_ref())
    }

    /// `H U`.
    fn product(&self, scf: &Scf, u: &[f64], kernel: &mut Option<&mut Kernel<'_>>) -> Vec<f64> {
        let d = self.density(u);
        let x = scf.exchange;
        let mut f: Vec<f64> = if x == 0.0 {
            coulomb(&scf.fit, &d)
        } else {
            let (j, k) = jk(&scf.fit, &d);
            j.iter().zip(&k).map(|(j, k)| j - 0.5 * x * k).collect()
        };
        if let Some(kernel) = kernel.as_mut() {
            let response = kernel(&d);
            assert_eq!(response.len(), f.len(), "the kernel's matrix is nao × nao");
            for (f, r) in f.iter_mut().zip(&response) {
                *f += r;
            }
        }
        let mut out = self.project(&f);
        for ((o, g), u) in out.iter_mut().zip(&self.gaps).zip(u) {
            *o += g * u;
        }
        out
    }
}

/// The orbital Hessian's product `H U` at a converged `scf`, `u` an
/// occupied-virtual vector (column-major `nvir × nocc`, `nvir = nmo −
/// occupied`), with the hook term's response `kernel` if given: the
/// module's "The equations".
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
#[debug_requires(
    eq!(u.len(), (scf.nmo() - scf.occupied) * scf.occupied),
    "u is nvir × nocc"
)]
#[debug_requires(scf.long_range.is_none(), "the SCF ran without a long-range exchange")]
#[must_use]
pub fn product(scf: &Scf, u: &[f64], mut kernel: Option<&mut Kernel<'_>>) -> Vec<f64> {
    Space::of(scf).product(scf, u, &mut kernel)
}

/// The response density `δD = 2 (C_vir U C_occᵀ + C_occ Uᵀ C_virᵀ)` of an
/// occupied-virtual `u` (column-major `nvir × nocc`), column-major
/// `nao × nao`.
#[debug_requires(
    eq!(u.len(), (scf.nmo() - scf.occupied) * scf.occupied),
    "u is nvir × nocc"
)]
#[must_use]
pub fn response_density(scf: &Scf, u: &[f64]) -> Vec<f64> {
    Space::of(scf).density(u)
}

/// The coupled-perturbed equations `H U = −C_virᵀ h¹ C_occ` of a converged
/// `scf` for each of `perturbations` (column-major `nao × nao`,
/// symmetric), with the hook term's response `kernel` if the SCF ran with
/// a hook: the module's "The solver".
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// [`solve_right_hand_sides`]'s.
#[debug_requires(
    perturbations.iter().all(|h| h.len() == scf.density.len()),
    "every perturbation is nao × nao"
)]
#[debug_requires(scf.long_range.is_none(), "the SCF ran without a long-range exchange")]
pub fn solve(
    scf: &Scf,
    perturbations: &[&[f64]],
    kernel: Option<&mut Kernel<'_>>,
    options: &Options,
) -> Result<Response> {
    let space = Space::of(scf);
    let right: Vec<Vec<f64>> = perturbations
        .iter()
        .map(|h| space.project(h).iter().map(|x| -x).collect())
        .collect();
    let right: Vec<&[f64]> = right.iter().map(Vec::as_slice).collect();
    solve_right_hand_sides(scf, &right, kernel, options)
}

/// The equations `H U = b` of a converged `scf` for each `b` of
/// `right_hand_sides`, given in the occupied-virtual space (column-major
/// `nvir × nocc`, `nvir = nmo − occupied`, signs as they stand), with the
/// hook term's response `kernel` if the SCF ran with a hook: the module's
/// "The right-hand side" and "The solver".
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// [`Error::numerical`] if an orbital-energy difference `ε_a − ε_i` or a
/// curvature `pᵀ H p` is not positive, and
/// [`Error::max_iterations_exceeded`] if a right-hand side's true residual
/// is not under `options.tolerance` in `options.max_iterations` products.
#[debug_requires(
    right_hand_sides.iter().all(|b| b.len() == (scf.nmo() - scf.occupied) * scf.occupied),
    "every right-hand side is nvir × nocc"
)]
#[debug_requires(scf.long_range.is_none(), "the SCF ran without a long-range exchange")]
pub fn solve_right_hand_sides(
    scf: &Scf,
    right_hand_sides: &[&[f64]],
    mut kernel: Option<&mut Kernel<'_>>,
    options: &Options,
) -> Result<Response> {
    let space = Space::of(scf);
    let runs = conjugate_gradient(
        &space.gaps,
        right_hand_sides,
        |u| space.product(scf, u, &mut kernel),
        options,
    )?;
    let densities = runs.iter().map(|(x, _)| space.density(x)).collect();
    let (solutions, iterations) = runs.into_iter().unzip();
    Ok(Response {
        solutions,
        densities,
        iterations,
    })
}

/// The module's "The solver": the solution `x` of `H x = b` for each `b` of
/// `right_hand_sides`, and the products it took. `product` is `H`, `gaps`
/// its diagonal's orbital-energy differences and its preconditioner.
///
/// # Errors
///
/// [`solve_right_hand_sides`]'s.
pub(crate) fn conjugate_gradient(
    gaps: &[f64],
    right_hand_sides: &[&[f64]],
    mut product: impl FnMut(&[f64]) -> Vec<f64>,
    options: &Options,
) -> Result<Vec<(Vec<f64>, usize)>> {
    if let Some(gap) = gaps.iter().copied().find(|g| *g <= 0.0) {
        return Err(Error::numerical(format!(
            "an orbital-energy difference ε_a − ε_i is {gap:e}: the SCF is not aufbau"
        )));
    }
    let precondition = |r: &[f64]| -> Vec<f64> { r.iter().zip(gaps).map(|(r, g)| r / g).collect() };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let largest = |a: &[f64]| a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));

    /// One right-hand side's conjugate gradient.
    struct Run {
        b: Vec<f64>,
        x: Vec<f64>,
        r: Vec<f64>,
        z: Vec<f64>,
        p: Vec<f64>,
        rz: f64,
        products: usize,
        done: bool,
    }
    let mut runs: Vec<Run> = right_hand_sides
        .iter()
        .map(|b| {
            let b = b.to_vec();
            let z = precondition(&b);
            Run {
                x: vec![0.0; gaps.len()],
                r: b.clone(),
                rz: dot(&b, &z),
                p: z.clone(),
                z,
                b,
                products: 0,
                done: false,
            }
        })
        .collect();

    while runs.iter().any(|run| !run.done) {
        for (index, run) in runs.iter_mut().enumerate().filter(|(_, run)| !run.done) {
            if largest(&run.r) < options.tolerance {
                // The recurrence's residual: check it against the true one.
                let hx = product(&run.x);
                run.products += 1;
                let true_r: Vec<f64> = run.b.iter().zip(&hx).map(|(b, h)| b - h).collect();
                if largest(&true_r) < options.tolerance {
                    run.done = true;
                    continue;
                }
                run.z = precondition(&true_r);
                run.rz = dot(&true_r, &run.z);
                run.p.clone_from(&run.z);
                run.r = true_r;
            }
            if run.products >= options.max_iterations {
                return Err(Error::max_iterations_exceeded(format!(
                    "the CPHF of right-hand side {index} did not converge in {} products: the \
                     residual's largest element is {:e}, the tolerance {:e}",
                    options.max_iterations,
                    largest(&run.r),
                    options.tolerance
                )));
            }
            let hp = product(&run.p);
            run.products += 1;
            let curvature = dot(&run.p, &hp);
            if curvature <= 0.0 {
                return Err(Error::numerical(format!(
                    "the orbital Hessian's curvature pᵀ H p is {curvature:e} on right-hand \
                     side {index}: the SCF is not a minimum"
                )));
            }
            let step = run.rz / curvature;
            for ((x, r), (p, hp)) in run.x.iter_mut().zip(&mut run.r).zip(run.p.iter().zip(&hp)) {
                *x += step * p;
                *r -= step * hp;
            }
            run.z = precondition(&run.r);
            let rz = dot(&run.r, &run.z);
            let beta = rz / run.rz;
            run.rz = rz;
            for (p, z) in run.p.iter_mut().zip(&run.z) {
                *p = z + beta * *p;
            }
        }
    }

    Ok(runs.into_iter().map(|run| (run.x, run.products)).collect())
}

/// The dipole matrices `M_k = ⟨μ| r_k |ν⟩` of `basis` about the origin,
/// x, y, z, each column-major `nao × nao`: `fb_integrals_host::r_moment`'s
/// order 1.
#[must_use]
pub fn dipole_matrices(basis: &BasisSet) -> [Vec<f64>; 3] {
    let n = basis.nao_sphe() as usize;
    let mut all = vec![0.0; 3 * n * n];
    moment_into(basis, [0.0; 3], 1, &mut all);
    std::array::from_fn(|k| all[k * n * n..(k + 1) * n * n].to_vec())
}

/// The static dipole polarizability `α_kl = −tr(M_k δD_l)` of a converged
/// `scf` in `basis` (the SCF's, placed `primitive_normalized()`), `δD_l`
/// the response to the field's `h¹ = M_l`, with the hook term's response
/// `kernel` if the SCF ran with a hook; `α[k][l]`, atomic units.
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// [`solve`]'s.
#[debug_requires(
    eq!((basis.nao_sphe() as usize).pow(2), scf.density.len()),
    "basis is the SCF's"
)]
#[debug_requires(scf.long_range.is_none(), "the SCF ran without a long-range exchange")]
pub fn polarizability(
    scf: &Scf,
    basis: &BasisSet,
    kernel: Option<&mut Kernel<'_>>,
    options: &Options,
) -> Result<[[f64; 3]; 3]> {
    let dipoles = dipole_matrices(basis);
    let perturbations: Vec<&[f64]> = dipoles.iter().map(Vec::as_slice).collect();
    let response = solve(scf, &perturbations, kernel, options)?;
    let mut alpha = [[0.0; 3]; 3];
    for (k, m) in dipoles.iter().enumerate() {
        for (l, d) in response.densities.iter().enumerate() {
            alpha[k][l] = -m.iter().zip(d).map(|(m, d)| m * d).sum::<f64>();
        }
    }
    Ok(alpha)
}

fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
