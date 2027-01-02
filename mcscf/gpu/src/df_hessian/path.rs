//! Each root's path Hessian and its ε derivatives at dynamic weights
//! (`docs/casscf_cubic.md`, "Dynamic weights"; the notes' "The path
//! derivatives", eq. a2), the per-root scalars eq. dw reads past the
//! first-order ones `crate::cubic::response` gives. The path is linear in
//! δ, so no second-order response enters:
//!
//! ```text
//! D_xy E_s = e_s^xy + G_s^x·λ^y + G_s^y·λ^x + λ^x·A_s λ^y
//! a_{s,xy} = z·𝗀_s^xy + z^x·𝗀_s^y + z^y·𝗀_s^x,   𝗀_s^y = G_s^y + A_s λ^y
//! a_{s,x}  = D_x a_s + z^x·g_s
//! ```
//!
//! Each is the fixed-weight 2n+1 Hessian's assembly of root s alone, the
//! pieces at its one-hot weights e_s, the average's λ^x, z and z^x given
//! and no solve made: e_s^xy and z·G_s^xy are `df_hessian`'s explicit
//! terms at e_s without and with z, and [`root_path`] the response's,
//! `casscf_hessian_response`'s root terms at e_s over the columns
//! [Λ, Z^x]; [`path_hessian`] sums them on the host.
//!
//! Θ at e_s is laid by the average's pairs, every pair r < s at dynamic
//! weights, so Y's columns enter as they are. At three or more roots a
//! pair (r, t) of two other roots weighs 0 at e_s, and E_s is root s's
//! alone. Its second-order terms are exactly zero: G_s^x's Θ_rt row is
//! 2 (w_r − w_t) H_rt(I^x) and ∇²E_s's 2 (δ_sr − δ_st) times the
//! products (`docs/casscf_hessian.md`, "Root rotations"), both 0 at e_s,
//! and so its column. Its third-order ones are not: along the roots'
//! exponential, c_s gains ½ Θ_rt Θ_ts c_r at second order, so T_s couples
//! Θ_rt to Θ_ts, Θ_rs and the orbitals, and the operator at e_s takes
//! every pair as a parameter ([`Rotations::Every`]).
//!
//! [`Rotations::Every`]: crate::third_derivative::Rotations::Every

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::flow::Held;

use super::cp::{CpInputs, CpOutput, CpTenants, Mode, Path, cp_pass};
use crate::zvector::rotating_pairs;

/// Computes root e_s's response terms along the columns `y`, Λ's `3 n_atom`
/// first and then any others (Z^x's).
///
/// With `x.one_hot` the root's one-hot weights e_s and `x.stacks.root_rhs`
/// its own right-hand sides G_s^x from `df_hessian` at e_s, its Θ stack
/// sized for every pair ([`BodyOut`]'s); no CP column is solved, so `t` is
/// [`cp_layout`] for [`CpRun::Terms`] at the average's weights, fixed, in a
/// batch of every column of `y`. Into `[g, lxl, third, square]`: G_s^x·Y_j,
/// `3 n_atom × n_y` at `x n_y + j`, n_y Y's columns; L_xλ Λ at z, (G_s^x +
/// z·A_s^x)·λ^y, and λ^x · T_s(·, λ^y, z), each `3 n_atom` squared at `x 3
/// n_atom + y`; and Yᵀ ∇²E_s Y, `n_y` squared.
///
/// [`cp_layout`]: super::cp_layout
/// [`CpRun::Terms`]: super::CpRun::Terms
/// [`BodyOut`]: super::BodyOut
///
/// # Errors
/// `Unsupported` where a pair does not rotate at the average's weights, a
/// degenerate pair, before any device work; `InvalidConfig` with no z;
/// the point's and the terms' failures.
#[debug_requires(
    eq!(into[1].len(), (3 * x.n_atom).pow(2)) && eq!(into[2].len(), into[1].len()),
    "the Λ blocks are 3 n_atom squared"
)]
#[debug_requires(
    le!(3 * x.n_atom, into[0].len() / (3 * x.n_atom).max(1))
        && eq!(into[3].len(), (into[0].len() / (3 * x.n_atom).max(1)).pow(2)),
    "G_s^x·Y is 3 n_atom × n_y, Λ among Y's columns, and Yᵀ ∇²E_s Y n_y squared"
)]
pub fn root_path(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    t: (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    y: [&[f64]; 3],
    into: [&mut [f64]; 4],
) -> Status {
    if !rotating_pairs(x.weights).all(|p| p) {
        return Err(Error::unsupported(
            "a root's path terms at its one-hot weights: a pair of roots whose weights \
             agree at the average's dynamic weights, a degenerate pair",
        ));
    }
    let n3 = 3 * x.n_atom;
    let n_y = into[0].len() / n3;
    let count = y[0].len() / n_y;
    let [orbital, ci, theta] = x.stacks.root_rhs;
    let [g, lxl, third, square] = into;
    // G_s^x·Y on the host: the right-hand side is L_xλ at z = 0, added to
    // the operator's covector as it is, Θ over every pair (`df_hessian::
    // body`'s at e_s, sized for every pair).
    let (rows, pairs) = (y[1].len() / n_y, y[2].len() / n_y);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    for c in 0..n3 {
        for j in 0..n_y {
            g[c * n_y + j] = dot(&orbital[c * count..][..count], &y[0][j * count..][..count])
                + dot(&ci[c * rows..][..rows], &y[1][j * rows..][..rows])
                + dot(&theta[c * pairs..][..pairs], &y[2][j * pairs..][..pairs]);
        }
    }
    let mut rho = 0.0;
    let mut out = CpOutput {
        lambda_orbital: &mut [],
        lambda_ci: &mut [],
        lambda_theta: &mut [],
        response: &mut [],
        field: &mut [],
        field_terms: &mut [],
        terms: &mut [],
        products: &mut [],
        residuals: &mut [],
        g_lambda: &mut [],
        d_a: &mut [],
        rho: &mut rho,
        columns: n_y,
    };
    let mut path = Path {
        columns: y,
        into: [lxl, third, square],
    };
    cp_pass(x, held, t, first, &mut out, Mode::Path(&mut path))
}

/// Writes root `s`'s D_xy E_s, a_{s,xy} and a_{s,x} (the module's) into
/// `de_xy`, `a_xy` and `a_x`.
///
/// `de_xy` and `a_xy` are each `R (3 n_atom)²` at `s + R (x + 3 n_atom y)`,
/// and `a_x`, `R 3 n_atom` at `s + R x`, R the roots: from `explicit`, E_xy
/// at the root's densities without and with z's (`3 n_atom` squared at `x 3
/// n_atom + y`, each `df_hessian`'s at e_s summed with its host terms),
/// [`root_path`]'s four terms over Y = [Λ, Z^x], and `first`, the root's D_x
/// a_s (`R 3 n_atom`, `cubic::response`'s `moved`) and z^x·g_s, `3 n_atom`.
#[debug_requires(
    eq!(explicit.0.len(), first.1.len().pow(2)) && eq!(explicit.1.len(), explicit.0.len()),
    "E_xy is 3 n_atom squared, without and with z"
)]
#[debug_requires(
    eq!(terms[0].len(), 2 * explicit.0.len())
        && eq!(terms[1].len(), explicit.0.len())
        && eq!(terms[2].len(), explicit.0.len())
        && eq!(terms[3].len(), 4 * explicit.0.len()),
    "the terms over Y = [Λ, Z^x]"
)]
#[debug_requires(
    eq!(de_xy.len(), a_x.len() * first.1.len())
        && eq!(a_xy.len(), de_xy.len())
        && eq!(first.0.len(), a_x.len())
        && lt!(s * first.1.len(), a_x.len()),
    "the stacks are R roots', root s among them"
)]
pub fn path_hessian(
    s: usize,
    explicit: (&[f64], &[f64]),
    terms: [&[f64]; 4],
    first: (&[f64], &[f64]),
    [de_xy, a_xy, a_x]: [&mut [f64]; 3],
) {
    let n3 = first.1.len();
    let (r, n_y) = (a_x.len() / n3, 2 * n3);
    let [g, lxl, third, square] = terms;
    let (e0, ez) = explicit;
    // z^x·𝗀_s^y = z^x·G_s^y + λ^y·A_s z^x, Z^x's columns past Λ's.
    let zx_g = |x: usize, y: usize| g[y * n_y + n3 + x] + square[y * n_y + n3 + x];
    for x in 0..n3 {
        for y in 0..n3 {
            let (at, to) = (x * n3 + y, s + r * (x + n3 * y));
            let (g_xy, g_yx) = (g[x * n_y + y], g[y * n_y + x]);
            de_xy[to] = e0[at] + g_xy + g_yx + square[x * n_y + y];
            let z_g = ez[at] - e0[at] + (lxl[at] - g_xy) + (lxl[y * n3 + x] - g_yx) + third[at];
            a_xy[to] = z_g + zx_g(x, y) + zx_g(y, x);
        }
        a_x[s + r * x] = first.0[s + r * x] + first.1[x];
    }
}
