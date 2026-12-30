//! Checks a QD Lagrangian's W and weights before anything is enqueued, and
//! makes a QD state's W from H_eff's eigenvectors.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le, lt};
use fb_mcscf::gradient::split_pairs;
use fb_mcscf::zvector::{ROTATION_WEIGHT_TOLERANCE, rotating_pairs};

/// W's symmetry, and its trace's distance from 1 or 0, is held to this.
const W_SYMMETRY: f64 = 1e-12;

/// Below this two QD states are one: u_K has no derivative there.
const STATE_GAP: f64 = 1e-8;

/// Returns QD state `k`'s W = u_k u_kᵀ, the state form
/// [`Tenants::qd_lagrangian`] takes (`docs/nevpt2_gradient.md`, "The QD
/// functional and its Lagrangian"), and H_eff's smallest gap.
///
/// W is `n²`, `W_MN` at `M + n N`, from H_eff's `eigenvalues` and
/// `eigenvectors` (column k at `k n`), as `nevpt2::state`'s
/// quasi-degenerate step leaves them; and H_eff's smallest gap, the
/// `heff_gap` beside it. A sign of u_k drops out of W.
///
/// ```
/// use fb_mrpt::nevpt2::lagrangian::state;
///
/// let (s, c) = (0.6_f64, 0.8_f64);
/// let (w, gap) = state(&[-1.0, -0.5], &[c, s, -s, c], 1).unwrap();
/// assert!((w[0] - s * s).abs() < 1e-15 && (w[1] + s * c).abs() < 1e-15);
/// assert_eq!(gap, 0.5);
/// ```
///
/// # Errors
/// `Numerical` naming both states for a state within 1e-8 hartree of
/// another, or an eigenvalue not finite.
#[debug_requires(
    le!(1, eigenvalues.len()) && lt!(k, eigenvalues.len()),
    "a state, and k one of them"
)]
#[debug_requires(
    eq!(eigenvectors.len(), eigenvalues.len() * eigenvalues.len()),
    "an eigenvector a state"
)]
pub fn state(eigenvalues: &[f64], eigenvectors: &[f64], k: usize) -> Result<(Vec<f64>, f64)> {
    let n = eigenvalues.len();
    let mut gap = f64::INFINITY;
    for i in 0..n {
        for j in i + 1..n {
            let d = (eigenvalues[j] - eigenvalues[i]).abs();
            let near = !d.is_finite() || d < STATE_GAP;
            if near && (i == k || j == k) {
                return Err(Error::numerical(format!(
                    "nevpt2 QD state: states {i} and {j} of H_eff are {d:.3e} hartree apart, \
                     under {STATE_GAP:e}: the state's eigenvector has no derivative there"
                )));
            }
            gap = gap.min(d);
        }
    }
    let u = &eigenvectors[k * n..(k + 1) * n];
    let w = (0..n * n).map(|at| u[at % n] * u[at / n]).collect();
    Ok((w, gap))
}

/// W's and the weights' refusal before a QD Lagrangian (the module's "The
/// QD Lagrangian in the W form", step 1): ω = tr W, 1 or 0.
pub(super) fn check_w(w: &[f64], weights: &[f64]) -> Result<f64> {
    let n = weights.len();
    let refuse = |why: String| Err(Error::config(format!("nevpt2 QD Lagrangian: {why}")));
    if w.len() != n * n {
        return refuse(format!(
            "W holds {} elements, not the {n} × {n} of the roots",
            w.len()
        ));
    }
    if let Some(v) = w.iter().find(|v| !v.is_finite()) {
        return refuse(format!("W holds {v}, not finite"));
    }
    for r in 0..n {
        for s in 0..r {
            let gap = (w[r + n * s] - w[s + n * r]).abs();
            if gap > W_SYMMETRY {
                return refuse(format!(
                    "W is not symmetric: W_{r}{s} and W_{s}{r} differ by {gap:.3e}, past \
                     {W_SYMMETRY:e}"
                ));
            }
        }
    }
    if let Some(r) = weights
        .iter()
        .position(|&x| x.is_nan() || x < ROTATION_WEIGHT_TOLERANCE)
    {
        return refuse(format!(
            "the weights {weights:?} hold root {r}'s under {ROTATION_WEIGHT_TOLERANCE:e}: it \
             has no CI row to divide into"
        ));
    }
    let trace: f64 = (0..n).map(|r| w[r + n * r]).sum();
    if (trace - 1.0).abs() <= W_SYMMETRY {
        return Ok(1.0);
    }
    if trace.abs() <= W_SYMMETRY {
        return Ok(0.0);
    }
    refuse(format!(
        "tr W is {trace}, neither 1 (a state) nor 0 (a coupling) within {W_SYMMETRY:e}"
    ))
}

/// Whether the symmetric `n × n` `w` is a state's, W² = W within
/// [`W_SYMMETRY`] an element: at trace 1, u uᵀ for a unit u.
fn is_state(w: &[f64], n: usize) -> bool {
    (0..n * n).all(|at| {
        let (i, j) = (at % n, at / n);
        let square: f64 = (0..n).map(|k| w[i + n * k] * w[k + n * j]).sum();
        (square - w[at]).abs() <= W_SYMMETRY
    })
}

/// The uniform Lagrangian's W ([`check_w`]'s ω): a state's, trace 1 and
/// W² = W within [`W_SYMMETRY`], or a coupling's, trace 0.
#[expect(
    clippy::float_cmp,
    reason = "check_w returns the literal 1.0 for a trace it took as a state's"
)]
pub(super) fn uniform_w(w: &[f64], weights: &[f64]) -> Result<f64> {
    let omega = check_w(w, weights)?;
    if omega == 1.0 && !is_state(w, weights.len()) {
        return Err(Error::config(
            "nevpt2 QD Lagrangian: the uniform perturber space's takes a state's W, u uᵀ, or \
             a coupling's, of trace 0",
        ));
    }
    Ok(omega)
}

/// The uniform space's pairs at `w` of trace `omega`
/// (`docs/nevpt2_gradient.md`, "The uniform perturber space"), every pair
/// r < s from `overlaps` (M_ij = c_i · ȳ_j at `i + n j`, ȳ without the
/// reference block's): into `tau` the whole functional's τ_sr = c_s · ȳ_r
/// − c_r · ȳ_s + 2 W_rs (E_s − E_r), a rotation row's, and into `zeta`
/// E\[W\]'s reference block whole, Σ W_rs ⟨c_r|H|c_s⟩'s ζ_sr = 2 W_rs. At
/// a state's W an equal-weight pair takes no ζ of its own, max |τ_sr|
/// over them returned; at a coupling's, after [`split_pairs`]' refusal,
/// its ζ_sr is 2 W_rs − τ_sr / (E_s − E_r), and 0 is returned.
pub(super) fn uniform_pairs(
    overlaps: &[f64],
    weights: &[f64],
    energies: &[f64],
    w: &[f64],
    omega: f64,
    tau: &mut [f64],
    zeta: &mut [f64],
) -> Result<f64> {
    let coupling = omega == 0.0;
    if coupling {
        split_pairs(overlaps, (weights, energies), (tau, zeta))?;
    }
    let n = weights.len();
    let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    let mut worst = 0.0_f64;
    for (at, ((r, s), rotates)) in pairs.zip(rotating_pairs(weights)).enumerate() {
        let (w_rs, gap) = (2.0 * w[r + n * s], energies[s] - energies[r]);
        tau[at] = overlaps[s + n * r] - overlaps[r + n * s] + w_rs * gap;
        zeta[at] = match (rotates, coupling) {
            (false, true) => w_rs - tau[at] / gap,
            _ => w_rs,
        };
        if !rotates && !coupling {
            worst = worst.max(tau[at].abs());
        }
    }
    Ok(worst)
}
