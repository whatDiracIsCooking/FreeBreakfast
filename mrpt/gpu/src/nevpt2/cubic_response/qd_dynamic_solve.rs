//! Solves the multiplier responses at a QD state at dynamic weights
//! (`docs/nevpt2_cubic.md`, "Dynamic weights", eqs. dw3 and muA).
//!
//! With the weights' rows ω of b^A and v^A = b^A_ω + p^Φ\[z^c,A\],
//! p^Φ_r\[z\] = ⟨𝒲(z), γ_r⟩ Φ^SA's weight derivative at z,
//!
//! ```text
//! Jᵀ (Z, {z_r}, Θ)^A = −(b^A_x + f_xᵀ z^c,A + G W′ᵀ v^A),   Jᵀ = A_SA + G W′ᵀ Gᵀ
//! μ^A_r = −(v^A_r + g_r·(Z, {z_r}, Θ)^A)
//! ```
//!
//! G = \[g_r\] the roots' energy gradients over the CAS rows, nonzero on
//! κ_nr's alone (the roots are H's), W′ the weights' Jacobian at the
//! CASSCF energies. [`qd_solve`] gives z₀^A = −A_SA⁻¹ (b^A_x + f_xᵀ
//! z^c,A) and z^c,A; R more columns on the same operator give
//! Y = A_SA⁻¹ G; then on the host, by Woodbury with M = Gᵀ Y,
//!
//! ```text
//! z̃^A = z₀^A − Y W′ᵀ v^A      z^A = z̃^A − Y W′ᵀ (1 + M W′ᵀ)⁻¹ Gᵀ z̃^A
//! ```
//!
//! Every pair rotates and ζ^A is empty. With no dynamic weights
//! (W′ = 0) the responses are [`qd_solve`]'s and μ^A = −(v^A + Gᵀ z^A).
//! A pivot of 1 + M W′ᵀ at or under 1e-12 of its largest element is
//! `Numerical`, naming β.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{self, trans_rdm1};
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::dynamic_response::lu_solve;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{BlockTenants, rotating_pairs};

use super::super::adjoint::read;
use super::super::hessian_tangents::Degenerate;
use super::qd_pairs_share::Ci;
use super::qd_solve::{QdResponses, qd_solve, qd_solve_scratch};
use super::solve::{BlockRun, BlockSolved, CasRows, solve_columns};
use crate::functional::Functional;

/// What [`qd_dynamic_solve`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct QdDynamicResponses {
    /// z^c,A and (Z, {z_r}, Θ)^A, [`qd_solve`]'s layouts; its products and
    /// residuals z₀^A's columns'.
    pub responses: QdResponses,
    /// μ^A, R a coordinate.
    pub mu: Vec<f64>,
    /// Y's columns' unreduced residuals, a root each (none without
    /// dynamic weights).
    pub residuals: Vec<f64>,
}

/// The `(device, host, work)` doubles [`qd_dynamic_solve`] takes past the
/// block solve's own: [`qd_solve_scratch`]'s, or every root's γ_r and the
/// one-RDM's scratch, the larger.
#[must_use]
pub fn qd_dynamic_solve_scratch(
    f: &Functional,
    sizing: &SigmaSpans,
    roots: usize,
) -> (usize, usize, usize) {
    let full = CiLayout::Full;
    let l = sizing.dim(full);
    let a = f.counts.act;
    let (need, pinned, work) = qd_solve_scratch(f, sizing, roots);
    (
        need.max(roots * a * a + rdm::scratch_len(a, l)),
        pinned.max(roots * a * a),
        work,
    )
}

/// Solves the responses of the module's doc over the coordinates of b^A.
///
/// b^A is `(rows, koo)` as [`qd_solve`] takes them and `omega` its
/// weights' rows, R a coordinate; `gradients` G, the roots' energy
/// gradients over κ_nr's packed pairs side by side, and `dynamic` the
/// weights' function, none at fixed weights; the rest [`qd_solve`]'s,
/// `scratch`, the host end and `work` holding
/// [`qd_dynamic_solve_scratch`]'s.
///
/// # Errors
/// [`qd_solve`]'s; `InvalidConfig` for a scratch or a host end under the
/// roots' one-RDMs'; `Numerical` for a Y column whose
/// unreduced residual is above `tolerance`, naming its root, and for a
/// singular 1 + M W′ᵀ, naming β; the one-RDM's,
/// [`BlockTenants::solve`]'s, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(energies.len(), relaxed.weights.len()), "an energy a root")]
#[debug_requires(
    rotating_pairs(relaxed.weights).all(|p| p),
    "every pair rotates at dynamic weights"
)]
#[debug_requires(
    eq!(koo.len() % (f.n_mo() * f.n_mo()), 0)
        && eq!(omega.len() * f.n_mo() * f.n_mo(), koo.len() * energies.len()),
    "the weights' rows are a root a coordinate"
)]
#[debug_requires(
    eq!(
        gradients.len(),
        energies.len() * Pairs::new(f.n_mo(), f.counts.core, f.counts.act).map_or(0, |p| p.count())
    ),
    "G is the pairs a root"
)]
#[debug_requires(le!(1, energies.len()), "a root")]
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_dynamic_solve<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    held: &mut Held<'_>,
    (block, relaxed): (&mut BlockTenants<'_>, &mut RelaxedHessian<'_, '_>),
    (diagonal, tolerance): (&[f64], f64),
    f: &Functional,
    ((rows, koo, omega), epsilon, pc): ((&[f64], &[f64], &[f64]), &[f64], Option<&[Degenerate]>),
    (energies, gradients, dynamic): (&[f64], &[f64], Option<DynamicWeights>),
    ((h_mo, b_mo), (h_host, b_host), roots): (
        (Part<'_, f64>, Part<'_, f64>),
        (&[f64], &[f64]),
        Part<'_, f64>,
    ),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut PartMut<'_, f64>,
) -> Result<QdDynamicResponses> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, a2) = (m * m, c.act * c.act);
    let nr = relaxed.weights.len();
    let ny = roots.len();
    let l = ny / nr;
    let k = koo.len() / m2;

    // qd_solve checks its own; γ's beside the one-RDM's scratch here.
    let need = (nr * a2 + rdm::scratch_len(c.act, l), nr * a2);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need.0 || room < need.1 {
        return Err(Error::config(format!(
            "nevpt2 cubic QD dynamic response: the scratch holds {} doubles and the host end \
             {room}, under the {} and {} the roots' one-RDMs take",
            scratch.len(),
            need.0,
            need.1
        )));
    }

    // z₀^A and z^c,A.
    let mut responses = qd_solve(
        held,
        (&mut *block, &mut *relaxed),
        (diagonal, tolerance),
        f,
        ((rows, koo), epsilon, pc),
        (energies, &[]),
        ((h_mo, b_mo), (h_host, b_host), roots),
        (&mut *sigma, strings),
        (&mut *host, &mut *work),
        &mut *scratch,
    )?;

    // v^A = b^A_ω + p^Φ[z^c,A], p^Φ_r = ⟨𝒲(z^c,A), γ_r⟩.
    let ci = Ci {
        sigma,
        alpha: strings.0,
        beta: strings.1,
    };
    let gammas = root_rdms(held.gpu(0), &ci, roots, nr, a2, scratch, host)?;
    let v = weights_rows(omega, &responses.w, &gammas, nr, a2);

    // Y's columns, −Y = the block solve's at G, then the Woodbury step.
    let mut residuals = Vec::new();
    if let Some(weights_fn) = dynamic {
        let mut run = BlockRun {
            block,
            relaxed,
            diagonal,
            tolerance,
        };
        let y = y_columns(held, &mut run, gradients, ny)?;
        let jacobian = weights_fn.jacobian(energies);
        let w_t: Vec<f64> = (0..nr * nr)
            .map(|at| jacobian[at / nr + nr * (at % nr)])
            .collect();
        let z = CasRows {
            orbital: &mut responses.orbital[..],
            ci: &mut responses.ci[..],
            theta: &mut responses.theta[..],
        };
        woodbury_step(y.rows.borrowed(), gradients, &w_t, weights_fn.beta(), &v, z)?;
        residuals = y.residuals;
    }

    // μ^A_r = −(v^A_r + g_r·z^A).
    let mu = mu_rows(&v, gradients, &responses.orbital, nr, k);
    let max_mu = mu.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    log::info!(
        "nevpt2 cubic QD dynamic response: max |μ^A| {max_mu:.3e} over {k} columns, Y's largest \
         unreduced residual {:.3e}",
        residuals.iter().fold(0.0_f64, |l, r| l.max(*r))
    );
    Ok(QdDynamicResponses {
        responses,
        mu,
        residuals,
    })
}

/// Every root's γ_r on gpu0, read to the host: `n_act²` (`a2`) a root of
/// the `nr` in `roots`.
///
/// # Errors
/// The one-RDM's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[track_caller]
fn root_rdms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ci: &Ci<'_, '_, '_, '_>,
    roots: Part<'_, f64>,
    nr: usize,
    a2: usize,
    scratch: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let l = roots.len() / nr;
    let (mut gamma, mut rest) = split_at_mut(scratch, nr * a2);
    for r in 0..nr {
        trans_rdm1(
            gpu,
            (ci.alpha, ci.beta),
            CiLayout::Full,
            &part(&roots, r * l, l),
            &part(&roots, r * l, l),
            &mut part_mut(&mut gamma, r * a2, a2),
            &mut rest,
        )?;
    }
    read(gpu, host, &part(&gamma, 0, nr * a2))
}

/// v^A = b^A_ω + p^Φ\[z^c,A\], R a coordinate: `omega` b^A's weights'
/// rows, p^Φ_r = ⟨𝒲, γ_r⟩ over `w`'s coordinates and the `nr` roots'
/// `gammas`, `a2` each.
fn weights_rows(omega: &[f64], w: &[f64], gammas: &[f64], nr: usize, a2: usize) -> Vec<f64> {
    let mut v = omega.to_vec();
    for (col, w) in w.chunks_exact(a2).enumerate() {
        for (r, gamma) in gammas.chunks_exact(a2).enumerate() {
            v[col * nr + r] += w.iter().zip(gamma).map(|(w, g)| w * g).sum::<f64>();
        }
    }
    v
}

/// −Y = −A_SA⁻¹ G, the block solve's at `gradients`, a root's column each
/// over `ny` CI rows, every column's unreduced residual held under the
/// run's tolerance.
///
/// # Errors
/// [`solve_columns`]'s, naming the root.
#[expect(
    clippy::disallowed_macros,
    reason = "the responses are held on the host, as qd_solve's"
)]
fn y_columns(
    held: &mut Held<'_>,
    run: &mut BlockRun<'_, '_, '_, '_>,
    gradients: &[f64],
    ny: usize,
) -> Result<BlockSolved> {
    let nr = run.relaxed.weights.len();
    let (zero_c, zero_t) = (vec![0.0; nr * ny], vec![0.0; nr * (nr * (nr - 1) / 2)]);
    let rhs = CasRows {
        orbital: gradients,
        ci: &zero_c[..],
        theta: &zero_t[..],
    };
    solve_columns(held, run, &rhs, nr, |r| {
        format!("nevpt2 cubic QD dynamic response: Y's column for root {r}")
    })
}

/// μ^A_r = −(v^A_r + g_r·z^A), R a coordinate of the `k`: `v` v^A,
/// `gradients` G a root each and `orbital` z^A's orbital rows.
#[expect(
    clippy::disallowed_methods,
    reason = "the responses are held on the host, as qd_solve's"
)]
fn mu_rows(v: &[f64], gradients: &[f64], orbital: &[f64], nr: usize, k: usize) -> Vec<f64> {
    let count = gradients.len() / nr;
    let mut mu = Vec::with_capacity(k * nr);
    for col in 0..k {
        let o = &orbital[col * count..(col + 1) * count];
        for r in 0..nr {
            let g = &gradients[r * count..(r + 1) * count];
            mu.push(-(v[col * nr + r] + g.iter().zip(o).map(|(g, z)| g * z).sum::<f64>()));
        }
    }
    mu
}

/// The Woodbury step of the module's doc over every column, on the host:
/// `lambda` the block solve's −Y = −A_SA⁻¹ G, a root's orbital, CI and
/// pair rows each; `gradients` G over the orbital rows, a root each;
/// `w_t` W′ᵀ, column-major R × R, at the weights' `beta`; `v` v^A, R a
/// column; and `z` z₀^A's rows a column each, left z^A.
///
/// # Errors
/// `Numerical` naming β for a singular 1 + M W′ᵀ (a pivot at or under
/// 1e-12 of its largest element).
#[debug_requires(eq!(lambda.orbital.len(), gradients.len()), "Y's orbital rows are G's")]
fn woodbury_step(
    lambda: CasRows<&[f64]>,
    gradients: &[f64],
    w_t: &[f64],
    beta: f64,
    v: &[f64],
    z: CasRows<&mut [f64]>,
) -> Result<()> {
    let nr = v.len().min(w_t.len().isqrt());
    let (count, ny, n_rot) = (
        gradients.len() / nr,
        lambda.ci.len() / nr,
        lambda.theta.len() / nr,
    );
    let g = |r: usize| &gradients[r * count..(r + 1) * count];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    // M_rs = g_r·Y_s = −g_r·λ_s.
    let m_rs: Vec<f64> = (0..nr * nr)
        .map(|at| {
            -dot(
                g(at % nr),
                &lambda.orbital[(at / nr) * count..(at / nr + 1) * count],
            )
        })
        .collect();
    // z += λ c, the roots' columns of λ weighted by c.
    let add = |(o, ci, t): (&mut [f64], &mut [f64], &mut [f64]), c: &[f64]| {
        for (s, &cs) in c.iter().enumerate() {
            for (to, from, n) in [
                (&mut *o, lambda.orbital, count),
                (&mut *ci, lambda.ci, ny),
                (&mut *t, lambda.theta, n_rot),
            ] {
                to.iter_mut()
                    .zip(&from[s * n..(s + 1) * n])
                    .for_each(|(z, y)| *z += cs * y);
            }
        }
    };
    let CasRows {
        orbital: z_o,
        ci: z_c,
        theta: z_t,
    } = z;
    for (col, vc) in v.chunks_exact(nr).enumerate() {
        let (o, ci, t) = (
            &mut z_o[col * count..(col + 1) * count],
            &mut z_c[col * ny..(col + 1) * ny],
            &mut z_t[col * n_rot..(col + 1) * n_rot],
        );
        // z̃ = z₀ − Y W′ᵀ v = z₀ + λ (W′ᵀ v).
        let wv: Vec<f64> = (0..nr)
            .map(|s| (0..nr).map(|r| w_t[s + nr * r] * vc[r]).sum())
            .collect();
        add((&mut *o, &mut *ci, &mut *t), &wv);
        // z = z̃ − Y W′ᵀ (1 + M W′ᵀ)⁻¹ Gᵀ z̃ = z̃ + λ u.
        let mut x: Vec<f64> = (0..nr).map(|r| dot(g(r), o)).collect();
        let mut lu: Vec<f64> = (0..nr * nr)
            .map(|at| {
                let (row, col) = (at % nr, at / nr);
                let mw: f64 = (0..nr)
                    .map(|q| m_rs[row + nr * q] * w_t[q + nr * col])
                    .sum();
                f64::from(u8::from(row == col)) + mw
            })
            .collect();
        if !lu_solve(&mut lu, &mut x, nr) {
            return Err(Error::numerical(format!(
                "nevpt2 cubic QD dynamic response: 1 + M W′ᵀ is singular at \
                 dynamic_weights_beta = {beta:e}: the weights' fixed point is not isolated"
            )));
        }
        let u: Vec<f64> = (0..nr)
            .map(|s| (0..nr).map(|r| w_t[s + nr * r] * x[r]).sum())
            .collect();
        add((o, ci, t), &u);
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own host arrays, a few dozen doubles"
)]
mod tests {
    use super::*;

    /// The dense system's pieces.
    struct Dense {
        /// A seeded SPD A over `n` rows.
        a: Vec<f64>,
        /// G over A's first `count` rows, a root each.
        g: Vec<f64>,
        /// W′ᵀ, the right-hand side and v.
        w_t: Vec<f64>,
        rhs: Vec<f64>,
        v: Vec<f64>,
    }

    /// The seeded system over `n` rows, G over its first `count`, at
    /// `scale` W′.
    fn system(n: usize, count: usize, nr: usize, scale: f64) -> Dense {
        let mut seed = 0x2545_f491_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2001) as f64 / 1000.0 - 1.0
        };
        let b: Vec<f64> = (0..n * n).map(|_| next()).collect();
        let a: Vec<f64> = (0..n * n)
            .map(|at| {
                let (i, j) = (at % n, at / n);
                (0..n).map(|k| b[i + n * k] * b[j + n * k]).sum::<f64>()
                    + if i == j { n as f64 } else { 0.0 }
            })
            .collect();
        let g: Vec<f64> = (0..nr * count).map(|_| next()).collect();
        let w_t: Vec<f64> = (0..nr * nr).map(|_| scale * next()).collect();
        let rhs: Vec<f64> = (0..n).map(|_| next()).collect();
        let v: Vec<f64> = (0..nr).map(|_| next()).collect();
        Dense { a, g, w_t, rhs, v }
    }

    /// −A⁻¹ x, as the block solve leaves it.
    fn minus_solve(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
        let (mut lu, mut y) = (a.to_vec(), x.to_vec());
        assert!(lu_solve(&mut lu, &mut y, n));
        y.iter().map(|y| -y).collect()
    }

    /// Splits a vector over `n = count + ny + n_rot` rows into its three.
    fn split(z: &[f64], count: usize, ny: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (
            z[..count].to_vec(),
            z[count..count + ny].to_vec(),
            z[count + ny..].to_vec(),
        )
    }

    /// Runs the step on the dense system at `scale` W′ and returns z and
    /// the dense Jᵀ z = −(rhs + G W′ᵀ v)'s z.
    fn step_and_dense(scale: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (count, ny, n_rot, nr) = (4, 3, 1, 2);
        let n = count + ny + n_rot;
        let Dense { a, g, w_t, rhs, v } = system(n, count, nr, scale);
        let full_g = |r: usize| {
            let mut c = g[r * count..(r + 1) * count].to_vec();
            c.resize(n, 0.0);
            c
        };
        let (mut lo, mut lc, mut lt) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..nr {
            let (o, c, t) = split(&minus_solve(&a, &full_g(r), n), count, ny);
            lo.extend(o);
            lc.extend(c);
            lt.extend(t);
        }
        let z0 = minus_solve(&a, &rhs, n);
        let (mut o, mut c, mut t) = split(&z0, count, ny);
        let lambda = CasRows {
            orbital: &lo[..],
            ci: &lc[..],
            theta: &lt[..],
        };
        let z = CasRows {
            orbital: &mut o[..],
            ci: &mut c[..],
            theta: &mut t[..],
        };
        woodbury_step(lambda, &g, &w_t, 3.0, &v, z).unwrap();
        let mut j = a;
        let mut full_rhs = rhs;
        for p in 0..nr {
            for q in 0..nr {
                let (gp, gq) = (full_g(p), full_g(q));
                for col in 0..n {
                    for row in 0..n {
                        j[row + n * col] += gp[row] * w_t[p + nr * q] * gq[col];
                    }
                }
                full_rhs
                    .iter_mut()
                    .zip(&gp)
                    .for_each(|(x, g)| *x += g * w_t[p + nr * q] * v[q]);
            }
        }
        let want = minus_solve(&j, &full_rhs, n);
        let got = [o, c, t].concat();
        (got, want, z0)
    }

    /// The step's z is the dense Jᵀ's solve.
    #[test]
    fn the_woodbury_step_solves_the_dynamic_operator() {
        let (got, want, z0) = step_and_dense(0.7);
        let off = got
            .iter()
            .zip(&want)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let moved = got
            .iter()
            .zip(&z0)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        assert!(off < 1e-12, "the step is off the dense solve by {off:e}");
        assert!(moved > 1e-3, "W′ moved z by only {moved:e}");
    }

    /// At W′ = 0 the step leaves the fixed-weight responses.
    #[test]
    fn at_zero_jacobian_the_step_is_the_fixed_weight_response() {
        let (got, want, z0) = step_and_dense(0.0);
        let off = got
            .iter()
            .zip(&z0)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let dense = got
            .iter()
            .zip(&want)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        assert!(
            off <= 1e-10 && dense <= 1e-10,
            "off z₀ by {off:e}, the dense solve by {dense:e}"
        );
    }

    /// A singular 1 + M W′ᵀ is refused naming β.
    #[test]
    fn a_singular_woodbury_pivot_is_refused_naming_beta() {
        // R = 1, count 1: M = g·Y = 1 with λ = −1, g = 1; W′ᵀ = −1 makes
        // 1 + M W′ᵀ = 0.
        let (mut o, mut c, mut t) = (vec![0.5], vec![], vec![]);
        let lambda = CasRows {
            orbital: &[-1.0][..],
            ci: &[][..],
            theta: &[][..],
        };
        let z = CasRows {
            orbital: &mut o[..],
            ci: &mut c[..],
            theta: &mut t[..],
        };
        let e = woodbury_step(lambda, &[1.0], &[-1.0], 2.5, &[0.25], z).unwrap_err();
        assert!(
            e.to_string().contains("dynamic_weights_beta = 2.5e0"),
            "{e}"
        );
    }
}
