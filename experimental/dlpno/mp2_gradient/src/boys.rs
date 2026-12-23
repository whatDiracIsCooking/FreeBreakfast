//! The Foster–Boys functional to second order (#5759): its gradient, its
//! Hessian applied to a vector, and the linear solve the response of its
//! maximum needs.
//!
//! `L = Σ_i Σ_x (D^x_ii)²` of the orbitals turned by `exp(A)`, A the
//! antisymmetric matrix with `A_ji = κ_ij = −A_ij`, i < j (orbital i gains
//! `κ_ij` of j), at κ = 0:
//!
//! - [`gradient`]: `Q_ij`; `∂L/∂κ_ij = 4 Q_ij`;
//! - [`hessian_vector`]: `H v`, `H = ∂²L/∂κ∂κ`, stationary or not;
//! - [`solve`]: `H z = b` at a maximum, by conjugate gradients on `−H`.
//!
//! `d` is everywhere the three dipole matrices in the orbitals, each
//! `n × n`, symmetric and column-major, component x at `x n²`. A vector
//! over the rotations holds the pairs i < j in the order (0, 1), (0, 2),
//! (1, 2), (0, 3), …: [`pair_index`]. `notes/boys.md` derives H.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_core::{eq, lt};
use fb_dlpno_mp2::linalg::matmul;

/// A direction whose curvature is at or below this of the largest seen is
/// not one `−H` is definite along: at rounding, its quotient is noise.
const CURVATURE_FLOOR: f64 = 1e-12;

/// The rotations of `n` orbitals, `n (n − 1) / 2`.
#[must_use]
pub fn pair_count(n: usize) -> usize {
    n * n.saturating_sub(1) / 2
}

/// Where the rotation of i and j is in a vector over the rotations.
#[debug_requires(lt!(i, j), "a rotation is stored once, i < j")]
#[must_use]
pub fn pair_index(i: usize, j: usize) -> usize {
    lower_index(j - 1, i)
}

/// `Q_ij = Σ_x D^x_ij (D^x_ii − D^x_jj)` per rotation: a quarter of the
/// functional's derivative, and what `fb_dlpno_mp2::localize` brings to
/// zero.
#[debug_requires(eq!(d.len(), 3 * n * n), "d is three n × n")]
#[must_use]
pub fn gradient(d: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; pair_count(n)];
    for dx in components(d, n) {
        add_differences(&mut out, 1.0, dx, dx, n);
    }
    out
}

/// `H v`: the second derivative of the functional along each rotation and
/// `v`.
#[debug_requires(eq!(d.len(), 3 * n * n), "d is three n × n")]
#[debug_requires(eq!(v.len(), pair_count(n)), "v is over the rotations")]
#[must_use]
pub fn hessian_vector(d: &[f64], n: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; pair_count(n)];
    if out.is_empty() {
        return out;
    }
    let nn = (n, n);
    let mut b = vec![0.0; n * n];
    for j in 1..n {
        for i in 0..j {
            b[j + i * n] = v[pair_index(i, j)];
            b[i + j * n] = -v[pair_index(i, j)];
        }
    }
    for dx in components(d, n) {
        // E = [D, B] = D B + (D B)ᵀ, the first-order change of D.
        let db = matmul(dx, nn, false, &b, nn, false);
        let e: Vec<f64> = (0..n * n)
            .map(|k| db[k] + db[k / n + (k % n) * n])
            .collect();
        // G = [B, diag(D)], symmetric, and G D, whose antisymmetric part
        // is half of [G, D].
        let g: Vec<f64> = (0..n * n)
            .map(|k| b[k] * (dx[(k / n) * (n + 1)] - dx[(k % n) * (n + 1)]))
            .collect();
        let gd = matmul(&g, nn, false, dx, nn, false);
        add_differences(&mut out, 4.0, dx, &e, n);
        add_differences(&mut out, 2.0, &e, dx, n);
        for j in 1..n {
            for i in 0..j {
                out[pair_index(i, j)] += 2.0 * (gd[i + j * n] - gd[j + i * n]);
            }
        }
    }
    out
}

/// `z` with `H z = b`, `|H z − b| ≤ tolerance |b|` of the residual formed
/// from `z`, not of the recurrence's. H must be negative definite, as it is
/// at an isolated maximum.
///
/// # Errors
///
/// [`Error::numerical`] if H is not negative definite, along a direction
/// the iterations meet (the orbitals are at a saddle or a minimum, or a
/// rotation leaves the functional unchanged), or if the tolerance is not
/// reached in ten iterations per rotation and fifty more.
#[debug_requires(eq!(d.len(), 3 * n * n), "d is three n × n")]
#[debug_requires(eq!(b.len(), pair_count(n)), "b is over the rotations")]
#[debug_requires(tolerance > 0.0, "the tolerance is positive")]
pub fn solve(d: &[f64], n: usize, b: &[f64], tolerance: f64) -> Result<Vec<f64>> {
    let mut z = vec![0.0; b.len()];
    let target = tolerance * dot(b, b).sqrt();
    // Descent on ½ zᵀ (−H) z + bᵀ z: r = H z − b.
    let mut r: Vec<f64> = b.iter().map(|b| -b).collect();
    let mut rr = dot(&r, &r);
    let mut p = r.clone();
    let mut stiffest = 0.0_f64;
    let cap = 10 * b.len() + 50;
    for iteration in 0..=cap {
        if rr.sqrt() <= target {
            // The recurrence drifts from the residual it stands for.
            r = hessian_vector(d, n, &z);
            r.iter_mut().zip(b).for_each(|(r, b)| *r -= b);
            rr = dot(&r, &r);
            if rr.sqrt() <= target {
                return Ok(z);
            }
            p.clone_from(&r);
        }
        let h_p = hessian_vector(d, n, &p);
        let curvature = -dot(&p, &h_p);
        let quotient = curvature / dot(&p, &p);
        stiffest = stiffest.max(quotient);
        if quotient.is_nan() || quotient <= CURVATURE_FLOOR * stiffest {
            return Err(Error::numerical(format!(
                "the Foster–Boys Hessian is not negative definite: a curvature of {:e} bohr² \
                 along conjugate direction {iteration}, so the orbitals are not an isolated \
                 maximum",
                -quotient
            )));
        }
        let alpha = rr / curvature;
        z.iter_mut().zip(&p).for_each(|(z, p)| *z += alpha * p);
        r.iter_mut().zip(&h_p).for_each(|(r, h)| *r += alpha * h);
        let next = dot(&r, &r);
        let beta = next / rr;
        rr = next;
        p.iter_mut().zip(&r).for_each(|(p, r)| *p = r + beta * *p);
    }
    Err(Error::numerical(format!(
        "the Foster–Boys response did not reach {tolerance:e} in {cap} iterations: its \
         residual is {:e} of the right-hand side",
        rr.sqrt() / dot(b, b).sqrt()
    )))
}

/// The three matrices of `d`.
fn components(d: &[f64], n: usize) -> impl Iterator<Item = &[f64]> {
    d.chunks_exact((n * n).max(1))
}

/// `out_ij += factor a_ij (b_ii − b_jj)`.
fn add_differences(out: &mut [f64], factor: f64, a: &[f64], b: &[f64], n: usize) {
    for j in 1..n {
        for i in 0..j {
            out[pair_index(i, j)] += factor * a[i + j * n] * (b[i * (n + 1)] - b[j * (n + 1)]);
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
