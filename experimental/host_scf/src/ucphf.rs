//! The unrestricted coupled-perturbed Hartree-Fock equations, with a
//! caller's spin kernel, and the static dipole polarizability: [`crate::cphf`]
//! over the two spins of a converged [`Uhf`].
//!
//! **The equations.** A real one-electron perturbation, `h¹_σ` for each spin
//! (the same matrix twice for a field that does not see the spin), turns each
//! spin's occupied orbitals into its own virtual ones,
//! `δC_σ,occ = C_σ,vir U_σ`. The unknowns are the pair `U = (U_α, U_β)`, each
//! column-major `nvir_σ × nocc_σ`; the two blocks differ in shape. An
//! occupied orbital holds one electron, so the response densities are
//!
//! ```text
//! δD_σ = C_σ,vir U_σ C_σ,occᵀ + C_σ,occ U_σᵀ C_σ,virᵀ
//! ```
//!
//! without the closed shell's 2. The first order of
//! `F_σ = h + J[D_α + D_β] − x K[D_σ] + V_σ` ([`crate::uhf`]) in the
//! stationarity `C_σ,virᵀ F_σ C_σ,occ = 0` is
//!
//! ```text
//! (H U)_σ = −C_σ,virᵀ h¹_σ C_σ,occ
//! (H U)_σ = (ε_σa − ε_σi) U_σ,ai
//!         + C_σ,virᵀ (J[δD_α + δD_β] − x K[δD_σ] + k_σ[δD_α, δD_β]) C_σ,occ
//! ```
//!
//! with `x` the SCF's own fraction ([`Uhf::exchange`]; at 0 no K is built).
//! J couples the spins, K does not, and `k` may do either. [`product`] is
//! `H U`. It is symmetric,
//! `⟨A, H B⟩ = Σ_σ (Σ Δε_σ A_σ B_σ + ½ tr(δD_σ[A] δF_σ[B]))`, `δF_σ` the
//! bracket above, and positive definite at a stable minimum.
//!
//! **The closed shell.** At `U_α = U_β = U` the total `δD_α + δD_β` is
//! [`crate::cphf`]'s `δD` and `x K[δD_σ]` its `(x/2) K[δD]`, so each block is
//! its `H U`: a singlet's response to a spin-free perturbation is the
//! restricted one.
//!
//! **The spin kernel.** A [`SpinKernel`] is the linear response of the hook
//! term the SCF ran with ([`crate::hook::UhfHook`]), from both spins' `δD` to
//! both spins' `δF`, called once per product:
//!
//! - for a [`crate::hook::UhfHook::Spin`] term it is
//!   `k_σ = Σ_τ (∂V_σ/∂D_τ) δD_τ`, the same-spin and the opposite-spin parts
//!   summed by the callee (a spin-polarized functional's `f_αα`, `f_αβ` and
//!   `f_ββ`); with `V_σ = ∂E_term/∂D_σ` it is a second derivative, and that
//!   is what keeps `H` symmetric;
//! - for a [`crate::hook::UhfHook::Total`] term with the
//!   [`crate::cphf::Kernel`] `k`, both are `k[δD_α + δD_β]`;
//! - a term linear in the densities is its own kernel, and one whose `V`
//!   does not depend on them has none.
//!
//! No factor is added to what it returns. A [`Uhf`] does not record that it
//! ran with a hook, so without the kernel the solver converges to the wrong
//! response and nothing here can tell.
//!
//! **The solver** is [`crate::cphf`]'s ("The solver"), its [`Options`], its
//! true-residual check and its errors, over the two blocks laid end to end:
//! one conjugate gradient per right-hand side with one step length for both
//! spins, the largest residual element taken over both. A spin with no
//! occupied orbital has an empty block.
//!
//! **A degenerate open shell** has a flat direction. The hydroxyl radical's
//! hole may point anywhere about the bond, so `H` has a zero eigenvalue, the
//! β rotation between the two π orbitals. The equations then have a solution
//! only for a right-hand side orthogonal to that rotation, which a uniform
//! field's is by the molecule's mirror planes; the conjugate gradient stays
//! orthogonal to it. The response is the one **at the orientation the SCF
//! stopped at, held there**. A finite field across the bond instead turns the
//! hole to the orientation it prefers, however weak the field.
//!
//! **The polarizability** ([`polarizability`]) is [`crate::cphf`]'s with the
//! total density: `α_kl = −Σ_σ tr(M_k δD_σ,l)`, `δD_l` the response to
//! `h¹_α = h¹_β = M_l`.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::cphf::{Options, Space, conjugate_gradient, dipole_matrices};
use crate::jk::{coulomb, jk};
use crate::uhf::{Spin, Uhf};

/// The linear response of an unrestricted hook's term: from the response
/// densities `δD_α` and `δD_β`, in that order (column-major `nao × nao`,
/// symmetric), the Fock responses `(δF_α, δF_β)` (`nao × nao`, symmetric);
/// the module's documentation ("The spin kernel") is the contract.
pub type SpinKernel<'a> = dyn FnMut(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>) + 'a;

/// The solutions of [`solve`] or [`solve_right_hand_sides`], one per
/// perturbation or right-hand side, in their order, each `[α, β]`.
#[derive(Clone, Debug)]
pub struct Response {
    /// The occupied-virtual `U_σ` of each, column-major `nvir_σ × nocc_σ`.
    pub solutions: Vec<[Vec<f64>; 2]>,
    /// The response densities `δD_σ` of each, column-major `nao × nao`,
    /// symmetric.
    pub densities: Vec<[Vec<f64>; 2]>,
    /// The products each took, the true residuals' included.
    pub iterations: Vec<usize>,
}

/// `nvir_σ nocc_σ` of each spin, α first.
fn lengths(scf: &Uhf) -> [usize; 2] {
    [&scf.alpha, &scf.beta]
        .map(|spin| (spin.orbital_energies.len() - spin.occupied) * spin.occupied)
}

/// Whether each spin's occupied-virtual vector has its own length.
fn fits(scf: &Uhf, u: &[&[f64]; 2]) -> bool {
    u.map(<[f64]>::len) == lengths(scf)
}

/// Both spins' occupied-virtual spaces, α first.
fn spaces(scf: &Uhf) -> [Space<'_>; 2] {
    [&scf.alpha, &scf.beta]
        .map(|spin: &Spin| Space::new(&spin.c, &spin.orbital_energies, spin.occupied, 1.0))
}

fn densities(spaces: &[Space<'_>; 2], [ua, ub]: [&[f64]; 2]) -> [Vec<f64>; 2] {
    [spaces[0].density(ua), spaces[1].density(ub)]
}

/// `H U`, a block for each spin.
fn apply(
    scf: &Uhf,
    spaces: &[Space<'_>; 2],
    u: [&[f64]; 2],
    kernel: &mut Option<&mut SpinKernel<'_>>,
) -> [Vec<f64>; 2] {
    let [da, db] = densities(spaces, u);
    let x = scf.exchange;
    let mut f = if x == 0.0 {
        let total: Vec<f64> = da.iter().zip(&db).map(|(a, b)| a + b).collect();
        let j = coulomb(&scf.fit, &total);
        [j.clone(), j]
    } else {
        let [(ja, ka), (jb, kb)] = [jk(&scf.fit, &da), jk(&scf.fit, &db)];
        [ka, kb].map(|k| {
            let j = ja.iter().zip(&jb).map(|(a, b)| a + b);
            j.zip(&k).map(|(j, k)| j - x * k).collect()
        })
    };
    if let Some(kernel) = kernel.as_mut() {
        let (ra, rb) = kernel(&da, &db);
        for (f, response) in f.iter_mut().zip([ra, rb]) {
            assert_eq!(
                response.len(),
                f.len(),
                "the kernel's matrices are nao × nao"
            );
            for (f, r) in f.iter_mut().zip(&response) {
                *f += r;
            }
        }
    }
    [0, 1].map(|spin| {
        let mut out = spaces[spin].project(&f[spin]);
        for ((o, g), u) in out.iter_mut().zip(&spaces[spin].gaps).zip(u[spin]) {
            *o += g * u;
        }
        out
    })
}

/// The orbital Hessian's product `H U` at a converged `scf`, `u` the
/// occupied-virtual blocks `[U_α, U_β]` (each column-major
/// `nvir_σ × nocc_σ`), with the hook term's response `kernel` if given: the
/// module's "The equations".
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
#[debug_requires(fits(scf, &u), "each spin's u is nvir × nocc")]
#[must_use]
pub fn product(
    scf: &Uhf,
    u: [&[f64]; 2],
    mut kernel: Option<&mut SpinKernel<'_>>,
) -> [Vec<f64>; 2] {
    apply(scf, &spaces(scf), u, &mut kernel)
}

/// The response densities `δD_σ = C_vir U C_occᵀ + C_occ Uᵀ C_virᵀ` of the
/// occupied-virtual blocks `u` (`[U_α, U_β]`, each column-major
/// `nvir_σ × nocc_σ`), each column-major `nao × nao`.
#[debug_requires(fits(scf, &u), "each spin's u is nvir × nocc")]
#[must_use]
pub fn response_density(scf: &Uhf, u: [&[f64]; 2]) -> [Vec<f64>; 2] {
    densities(&spaces(scf), u)
}

/// The coupled-perturbed equations `(H U)_σ = −C_σ,virᵀ h¹_σ C_σ,occ` of a
/// converged `scf` for each of `perturbations` (`[h¹_α, h¹_β]`, each
/// column-major `nao × nao`, symmetric), with the hook term's response
/// `kernel` if the SCF ran with a hook.
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// [`solve_right_hand_sides`]'s.
#[debug_requires(
    perturbations.iter().flatten().all(|h| h.len() == scf.alpha.density.len()),
    "every perturbation is nao × nao"
)]
pub fn solve(
    scf: &Uhf,
    perturbations: &[[&[f64]; 2]],
    kernel: Option<&mut SpinKernel<'_>>,
    options: &Options,
) -> Result<Response> {
    let spaces = spaces(scf);
    let right: Vec<[Vec<f64>; 2]> = perturbations
        .iter()
        .map(|h| [0, 1].map(|spin| spaces[spin].project(h[spin]).iter().map(|x| -x).collect()))
        .collect();
    let right: Vec<[&[f64]; 2]> = right.iter().map(|[a, b]| [&a[..], &b[..]]).collect();
    solve_right_hand_sides(scf, &right, kernel, options)
}

/// The equations `H U = b` of a converged `scf` for each `b` of
/// `right_hand_sides`, given in the occupied-virtual spaces (`[b_α, b_β]`,
/// each column-major `nvir_σ × nocc_σ`, signs as they stand), with the hook
/// term's response `kernel` if the SCF ran with a hook: for a perturbation
/// that moves the overlap, as [`crate::cphf`]'s "The right-hand side".
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// [`Error::numerical`](fb_core::error_handling::Error::numerical) if an
/// orbital-energy difference `ε_a − ε_i` of either spin or a curvature
/// `pᵀ H p` is not positive, and
/// [`Error::max_iterations_exceeded`](fb_core::error_handling::Error::max_iterations_exceeded)
/// if a right-hand side's true residual is not under `options.tolerance` in
/// `options.max_iterations` products.
#[debug_requires(
    right_hand_sides.iter().all(|b| fits(scf, b)),
    "each spin's right-hand side is nvir × nocc"
)]
pub fn solve_right_hand_sides(
    scf: &Uhf,
    right_hand_sides: &[[&[f64]; 2]],
    mut kernel: Option<&mut SpinKernel<'_>>,
    options: &Options,
) -> Result<Response> {
    let spaces = spaces(scf);
    let gaps = [&spaces[0].gaps[..], &spaces[1].gaps[..]].concat();
    let split = spaces[0].gaps.len();
    let right: Vec<Vec<f64>> = right_hand_sides.iter().map(|b| b.concat()).collect();
    let right: Vec<&[f64]> = right.iter().map(Vec::as_slice).collect();
    let product = |u: &[f64]| apply(scf, &spaces, u.split_at(split).into(), &mut kernel).concat();
    let runs = conjugate_gradient(&gaps, &right, product, options)?;
    let (solutions, iterations): (Vec<[Vec<f64>; 2]>, _) = runs
        .into_iter()
        .map(|(mut a, products)| {
            let b = a.split_off(split);
            ([a, b], products)
        })
        .unzip();
    Ok(Response {
        densities: solutions
            .iter()
            .map(|[a, b]| densities(&spaces, [a, b]))
            .collect(),
        solutions,
        iterations,
    })
}

/// The static dipole polarizability `α_kl = −Σ_σ tr(M_k δD_σ,l)` of a
/// converged `scf` in `basis` (the SCF's, placed `primitive_normalized()`),
/// `δD_l` the response to the field's `h¹ = M_l` on both spins, with the
/// hook term's response `kernel` if the SCF ran with a hook; `α[k][l]`,
/// atomic units.
///
/// # Panics
///
/// If `kernel` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// [`solve`]'s.
#[debug_requires(
    eq!((basis.nao_sphe() as usize).pow(2), scf.alpha.density.len()),
    "basis is the SCF's"
)]
pub fn polarizability(
    scf: &Uhf,
    basis: &BasisSet,
    kernel: Option<&mut SpinKernel<'_>>,
    options: &Options,
) -> Result<[[f64; 3]; 3]> {
    let dipoles = dipole_matrices(basis);
    let perturbations: Vec<[&[f64]; 2]> = dipoles.iter().map(|m| [&m[..], &m[..]]).collect();
    let response = solve(scf, &perturbations, kernel, options)?;
    let mut alpha = [[0.0; 3]; 3];
    for (k, m) in dipoles.iter().enumerate() {
        for (l, [da, db]) in response.densities.iter().enumerate() {
            let traces = m
                .iter()
                .zip(da.iter().zip(db))
                .map(|(m, (a, b))| m * (a + b));
            alpha[k][l] = -traces.sum::<f64>();
        }
    }
    Ok(alpha)
}
