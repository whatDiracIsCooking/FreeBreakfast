//! z^x, the multiplier's first-order response (`docs/casscf_cubic.md`,
//! "A state average's root", eq. zx): 3 n_atom more columns on the
//! operator the Hessian's CP columns λ^x invert,
//!
//! ```text
//! A z^x = −b^x,   b^x = (G_I^x + A^x z) + (𝒜_I λ^x + 𝒯(z, λ^x, ·))
//! ```
//!
//! b^x the Hessian's `L_xλ + L_λλ λ^x` as a covector, before its pairing
//! with λ^y ([`crate::df_hessian::Sa`]'s three terms): L_xλ by
//! [`crate::sa_terms::Tenants::lxl`] over root I's own right-hand sides,
//! `∇²E_I λ^x` by [`crate::df_hessian::ColumnBlock::root_hessian`] at root I's
//! RDMs and Fock, and `T(·, λ^x, z)` by
//! [`crate::third_derivative::ThirdDerivative::apply`]; then z^x by
//! [`crate::zvector::BlockTenants::solve`] at the average's weights, as
//! λ^x was solved. State-specific, `g_I = F = 0`: z = z^x = 0 and no
//! solve.
//!
//! A pair of equal weights holding root I adds eq. bphi's
//! `2 Σ_s φ^x_Is ∇_λ H_Is` to b^x before the solve
//! ([`crate::root_rotation::Tenants::block`], "Root rotations"), and
//! leaves the block's ℍ^x and φ^x for eq. elim. With dynamic weights
//! (`docs/casscf_cubic.md`, "Dynamic weights") b^x is eq. bdw's,
//!
//! ```text
//! b^x = 𝗀_I^x + Σ_r (w_r h_r^x + w_r^x h_r) + Σ_s (u_s 𝗀_s^x + u_s^x g_s)
//! ```
//!
//! root I's terms at the mix v = e_I + u, each root's ∇²E_s at its
//! one-hot weights, w^x and u^x by
//! [`crate::dynamic_hessian::moved_weights`], and z^x solves Jᵀ z^x = −b^x
//! by the gradient's Woodbury step on z^x_0 = −A⁻¹ b^x
//! ([`crate::zvector::BlockTenants::solve_transposed`]) over the roots'
//! g_r and z_r, `casscf_response`'s; no pair is eliminated.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::flow::Held;

use crate::df_hessian::{CpInputs, CpOutput, CpTenants, Cubic, Mode, cp_pass};
use crate::root_rotation::gaps;
use crate::zvector::Lambda;

/// Holds what [`solve`] writes, every coordinate's column.
///
/// That is b^x in the energy's rows, over the pairs, the CI rows (`R L`) and
/// the rotating pairs, as [`crate::derivative::Stacks`] holds a right-hand
/// side; z^x in the solve's, with each column's products and unreduced
/// residual; and the equal-weight block's ℍ^x and φ^x, `R²` a coordinate
/// each in [`crate::root_rotation::Block`]'s layouts, zero but on its pairs;
/// and with dynamic weights eq. bdw's per-root scalars, `R` a coordinate at
/// `s + R x`, zero at fixed weights.
pub struct Response<'s> {
    /// b^x's three stacks.
    pub b: [&'s mut [f64]; 3],
    /// z^x.
    pub zx: Lambda<'s>,
    /// ℍ^x over the block.
    pub coupling: &'s mut [f64],
    /// φ^x.
    pub phi: &'s mut [f64],
    /// g_s·λ^x, dE_s/dx's share through λ^x.
    pub g_lambda: &'s mut [f64],
    /// D_x a_r = z·g_r^(x) + z·H_r·λ^x.
    pub moved: &'s mut [f64],
}

/// Builds b^x and solves for z^x (the module's) over the CP columns
/// `lambda`, in batches of `k`, at `x`'s point, z and root I's stacks.
///
/// `lambda` is (λ_o, λ_c, Θ as [`crate::zvector::BlockTenants::solve`]
/// leaves them, a coordinate a column); z^x's columns to `x.tolerance` as
/// λ^x's are, H̃'s CI responses at
/// [`crate::zvector::response_tolerance_for`] it; into `out`, the block
/// solve's probe ρ back (0 for one root). `t` is
/// [`crate::df_hessian::cp_layout`]'s at the weights, fixed, and batches of
/// `k` columns, carved from its lease; `first` fills M¹, S^x, h^x and V^x's
/// host ends ([`crate::df_hessian::Sa::first_derivatives`]) before L_xλ.
/// With dynamic weights `t` is laid out dynamic, `x.stacks` holds E_s^(x) +
/// V_nn^x, z·g_r^(x) and the mix's own right-hand sides, and `x.z` the mix
/// and the roots' slabs; with `x.corrections` off (the control, W′ = W″ = 0)
/// the mix is read as e_I and z^x is z^x_0.
///
/// # Errors
/// `Numerical` for a pair of equal weights under 1e-8 hartree apart,
/// before any device work, mixing above 1 per bohr, naming the pair and
/// the coordinate, or a singular `1 + M W′ᵀ`, naming β;
/// `InvalidConfig` at a state average with no z; the point's, the terms'
/// and [`crate::zvector::BlockTenants::solve`]'s failures, the unreduced
/// residual's `Divergence` among them.
#[debug_requires(
    eq!(out.zx.products.len(), 3 * x.n_atom)
        && eq!(out.zx.residuals.len(), out.zx.products.len())
        && eq!(lambda[0].len(), out.zx.orbital.len())
        && eq!(lambda[1].len(), out.zx.ci.len())
        && eq!(lambda[2].len(), out.zx.theta.len())
        && eq!(out.b[0].len(), out.zx.orbital.len())
        && eq!(out.b[1].len(), out.zx.ci.len())
        && eq!(out.b[2].len(), out.zx.theta.len()),
    "λ^x, b^x and z^x a column a coordinate, in the same parts"
)]
#[debug_requires(
    eq!(out.coupling.len(), 3 * x.n_atom * x.weights.len().pow(2))
        && eq!(out.phi.len(), out.coupling.len()),
    "ℍ^x and φ^x are R² a coordinate"
)]
#[debug_requires(
    eq!(out.g_lambda.len(), 3 * x.n_atom * x.weights.len())
        && eq!(out.moved.len(), out.g_lambda.len()),
    "the per-root scalars are R a coordinate"
)]
pub fn solve(
    x: CpInputs<'_>,
    (lambda, k): ([&[f64]; 3], usize),
    held: &mut Held<'_>,
    t: (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    out: &mut Response<'_>,
) -> Result<f64> {
    let weights = x.weights;
    out.coupling.fill(0.0);
    out.phi.fill(0.0);
    out.g_lambda.fill(0.0);
    out.moved.fill(0.0);
    if weights.len() == 1 {
        out.b.iter_mut().for_each(|stack| stack.fill(0.0));
        let zx = &mut out.zx;
        for stack in [&mut *zx.orbital, &mut *zx.ci, &mut *zx.theta] {
            stack.fill(0.0);
        }
        zx.products.fill(0);
        zx.residuals.fill(0.0);
        return Ok(0.0);
    }
    gaps(weights, &x.energies[..weights.len()])?; // before any device work
    let Response {
        b,
        zx,
        coupling,
        phi,
        g_lambda,
        moved,
    } = out;
    let mut rho = 0.0;
    let mut into = CpOutput {
        lambda_orbital: &mut *zx.orbital,
        lambda_ci: &mut *zx.ci,
        lambda_theta: &mut *zx.theta,
        response: &mut [],
        field: &mut [],
        field_terms: &mut [],
        terms: &mut [],
        products: &mut *zx.products,
        residuals: &mut *zx.residuals,
        g_lambda: &mut [],
        d_a: &mut [],
        rho: &mut rho,
        columns: k,
    };
    let [b_o, b_c, b_t] = b;
    let mut cubic = Cubic {
        lambda,
        b: [&mut **b_o, &mut **b_c, &mut **b_t],
        block: [&mut **coupling, &mut **phi],
        scalars: [&mut **g_lambda, &mut **moved],
    };
    cp_pass(x, held, t, first, &mut into, Mode::Cubic(&mut cubic))?;
    Ok(rho)
}
