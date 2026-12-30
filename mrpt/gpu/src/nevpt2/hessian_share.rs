//! Computes E_ρ's share of the QD-NEVPT2 Hessian
//! (`docs/nevpt2_hessian.md`, "The QD Hessian").
//!
//! It is the port of the E_ρ step of
//! `cpp-final:src/hessian/df_qd_nevpt2.cpp`'s `df_qd_sc_nevpt2` (its
//! README's "The SC-QD-NEVPT2 Hessian", step 5, and x's layout).
//!
//! E_ρ = Σ_r ρ_r E_r, ρ = diag W, takes E_cas's place in the QD
//! Lagrangian. It is not stationary in the state average's parameters
//! (the multipliers make the Lagrangian so), so its share is not a
//! CASSCF Hessian but its three places, as a state average's root's at
//! one-hot weights is (`docs/casscf_hessian.md`, "The state-averaged
//! Hessian"):
//!
//! ```text
//! E_ρ^xy                    the explicit second derivative at ρ's RDMs and F^[x]
//! G_ρ^x · x^y + G_ρ^y · x^x  the CP right-hand side at ρ against x, both orders
//! x^x · H̃_ρ x^y             the unreduced coupled product at ρ
//! ```
//!
//! The first is `fb_mcscf::df_hessian::body`'s at ρ in place of root I's
//! one-hot weights, with no z; [`share`] adds the other two. **x's layout
//! is `third_derivative`'s with every pair's rotation**
//! ([`Rotations::Every`]), at all-equal weights too: the QD response moves
//! an equal-weight pair (`super::hessian_tangents::QdResponse::theta`),
//! and E_ρ sees it. Its orbital part is the packed pairs, its CI part each
//! root's rows in the full layout, and its Θ every pair r < s in row
//! order; [`every_pair`] takes the CP columns' Θ, the rotating pairs', to
//! it, and so the right-hand side's at ρ.
//!
//! **The scales are the energy's**: H̃_ρ's CI rows times 2 ρ_r and its
//! rotation rows times 2 (ρ_r − ρ_s), the rows'
//! [`RelaxedHessian::apply_coupled_with`] leaves out; the right-hand side
//! at ρ as `derivative` writes it at those weights, an equal pair of ρ's
//! Θ row zero. ρ must be a mixture ([`mixture`]).
//!
//! **A coupling's W^PQ** = ½ (R_P R_Qᵀ + R_Q R_Pᵀ) (`docs/nevpt2_cubic.md`,
//! "A QD state", eq. hab) is symmetric of trace 0, so ρ = diag W^PQ has
//! entries of either sign and the core's weight Σ ρ = 0, which no
//! operator at ρ's RDMs holds (it takes the core at weight 1). Its share
//! is Σ_s ρ_s of the one-hot pieces' ([`coupling`]), each a mixture's,
//! the dynamic mix's path (`docs/nevpt2_hessian.md`, "Dynamic weights").
//!
//! **At one-hot ρ = e_I, with x the CP columns alone**, the share is the
//! CASSCF Hessian's root I's `exy`, `lxlambda_lambda` and `root_hessian`
//! at z = 0: its z terms and `third` are the multipliers', and its
//! `rotation` the eliminated pairs', which x carries as parameters
//! instead.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSliceMut, HostSliceMut, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::sa_terms::Rhs;
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::zvector::rotating_pairs;

/// The GPU the product runs on.
const GPU0: usize = 0;

/// How far ρ's sum may sit from 1.
const SUM: f64 = 1e-12;

/// ρ is a mixture: every entry finite and non-negative, their sum 1
/// within 1e-12.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_share::mixture;
///
/// assert!(mixture(&[0.5, 0.5]).is_ok());
/// assert!(mixture(&[1.5, -0.5]).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` for a negative or non-finite entry, naming it, or a
/// sum off 1, naming it.
pub fn mixture(rho: &[f64]) -> Status {
    if let Some((r, w)) = rho
        .iter()
        .enumerate()
        .find(|(_, w)| !w.is_finite() || **w < 0.0)
    {
        return Err(Error::config(format!(
            "the QD Hessian's E_ρ: ρ_{r} is {w:e}, and ρ must be a mixture (a negative entry is \
             the crossing forms', which are out of scope)"
        )));
    }
    let sum: f64 = rho.iter().sum();
    if (sum - 1.0).abs() > SUM {
        return Err(Error::config(format!(
            "the QD Hessian's E_ρ: ρ sums to {sum:.15}, not 1"
        )));
    }
    Ok(())
}

/// Returns the share at a coupling's ρ (the module's "A coupling's W^PQ").
///
/// It is Σ_s ρ_s `piece(e_s)` over the s with ρ_s ≠ 0, `piece` the share
/// at the one-hot ρ = e_s, `n × n`, which [`share`] gives at that root's
/// operator. A mixture's ρ is [`share`]'s alone.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_share::coupling;
///
/// // A share linear in ρ: each piece is root s's 1 × 1 "share", s + 1.
/// let piece = |e: &[f64]| Ok(Vec::from([e.iter().enumerate().map(|(s, w)| w * (s as f64 + 1.0)).sum()]));
/// assert_eq!(coupling(&[0.5, 0.0, -0.5], 1, piece).unwrap(), [-1.0]);
/// assert!(coupling(&[0.5, 0.3, 0.2], 1, piece).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` for a non-finite entry, naming it, or a sum off 0 by
/// more than [`mixture`]'s 1e-12, naming it, before any piece; a piece's
/// failure.
///
/// # Panics
/// If a piece is not `n × n`.
#[expect(
    clippy::panic_in_result_fn,
    reason = "a piece of another size is the closure's bug, named under Panics, and no outcome"
)]
pub fn coupling(
    rho: &[f64],
    n: usize,
    mut piece: impl FnMut(&[f64]) -> fb_core::error_handling::Result<Vec<f64>>,
) -> fb_core::error_handling::Result<Vec<f64>> {
    if let Some((r, w)) = rho.iter().enumerate().find(|(_, w)| !w.is_finite()) {
        return Err(Error::config(format!(
            "the QD Hessian's coupling share: ρ_{r} is {w:e}"
        )));
    }
    let sum: f64 = rho.iter().sum();
    if sum.abs() > SUM {
        return Err(Error::config(format!(
            "the QD Hessian's coupling share: ρ sums to {sum:e}, not 0 (a coupling's W^PQ has \
             trace 0)"
        )));
    }
    let mut got: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
    for (s, &w) in rho.iter().enumerate().filter(|(_, w)| **w != 0.0) {
        let one_hot: Vec<f64> = (0..rho.len())
            .map(|r| f64::from(u8::from(r == s)))
            .collect();
        let at = piece(&one_hot)?;
        assert_eq!(at.len(), n * n, "root {s}'s piece is n × n");
        got.iter_mut().zip(&at).for_each(|(g, p)| *g += w * p);
    }
    Ok(got)
}

/// Spreads `theta` to every pair r < s in row order for its first
/// `columns` columns, 0 at the pairs that do not rotate.
///
/// `theta` is a value a pair that rotates at `weights`
/// ([`rotating_pairs`]) a column after another: the CP columns' Θ, or a
/// right-hand side's, in x's layout.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_share::every_pair;
///
/// // 0.4, 0.4, 0.2: the pair (0, 1) is equal, (0, 2) and (1, 2) rotate.
/// let got = every_pair(&[0.4, 0.4, 0.2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2);
/// assert_eq!(got, [0.0, 1.0, 2.0, 0.0, 3.0, 4.0]);
/// // No pair rotates at equal weights: every Θ is 0.
/// assert_eq!(every_pair(&[0.5, 0.5], &[], 2), [0.0, 0.0]);
/// ```
#[debug_requires(
    le!(columns * rotating_pairs(weights).filter(|&p| p).count(), theta.len()),
    "theta holds the columns"
)]
#[must_use]
pub fn every_pair(weights: &[f64], theta: &[f64], columns: usize) -> Vec<f64> {
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    (0..columns)
        .flat_map(|j| {
            let mut column = theta[j * rotating..(j + 1) * rotating].iter();
            rotating_pairs(weights).map(move |rotates| {
                if rotates {
                    column.next().copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            })
        })
        .collect()
}

/// Adds the two response places of E_ρ's share (the module's doc) onto
/// `into`, `n × n` at `a n + b` over x's `n` columns.
///
/// The caller has filled `into` with E_ρ^xy, or zero. The two places are
/// G_ρ^a · x^b + G_ρ^b · x^a, `rhs` the right-hand side at ρ (its weights
/// ρ, its columns the coordinates', at least `n`), and x^a · H̃_ρ x^b,
/// `relaxed` the operator at ρ's RDMs and Fock moved to `rho`
/// ([`RelaxedHessian::at_weights`]), its coupled product over `k` columns
/// at a time at [`Rotations::Every`], each column's rows scaled to the
/// energy's. x is `(x_o, x_c, x_t)` in its layout (the module's doc),
/// `count` packed pairs and `rows` CI rows a column; `v` and `y` are `k
/// (count + rows)` doubles on gpu0 and `io` a host end of as many.
///
/// # Errors
/// [`mixture`]'s, before anything is enqueued; the product's, an
/// upload's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier call failed partway.
#[debug_requires(rhs.weights == rho, "the right-hand side is at ρ")]
#[debug_requires(
    le!(1, count) && eq!(x_o.len() % count, 0) && eq!(x_c.len(), x_o.len() / count * rows)
        && eq!(
            x_t.len(),
            x_o.len() / count * (rho.len() * rho.len().saturating_sub(1) / 2)
        ),
    "x is whole columns of the pairs, the CI rows and every pair's Θ"
)]
#[debug_requires(
    le!(x_o.len(), rhs.orbital.len()) && le!(x_c.len(), rhs.ci.len()),
    "the right-hand side holds a column a coordinate of x"
)]
#[debug_requires(eq!(into.len(), (x_o.len() / count).pow(2)), "into is n × n")]
#[debug_requires(
    le!(1, k) && le!(k * (count + rows), v.len()) && le!(k * (count + rows), y.len()),
    "v and y hold k columns"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the operator, ρ, x, the right-hand side, the batch, the scratch and into"
)]
#[track_caller]
pub fn share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    rho: &[f64],
    (x_o, x_c, x_t): (&[f64], &[f64], &[f64]),
    (count, rows): (usize, usize),
    rhs: &Rhs<'_>,
    k: usize,
    (v, y): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    io: &mut Option<H>,
    into: &mut [f64],
) -> Status {
    mixture(rho)?;
    let r = rho.len();
    let n = x_o.len() / count;
    let pairs = r * r.saturating_sub(1) / 2;
    let dim = rows / r;
    let rhs_theta = every_pair(rhs.weights, rhs.theta, n);
    // Each pair's row scale, 2 (ρ_r − ρ_s), in row order.
    let scale: Vec<f64> = (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| 2.0 * (rho[low] - rho[high])))
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();

    // G_ρ^a · x^b in both orders.
    for a in 0..n {
        for b in 0..n {
            let g = |a: usize, b: usize| {
                dot(
                    &rhs.orbital[a * count..][..count],
                    &x_o[b * count..][..count],
                ) + dot(&rhs.ci[a * rows..][..rows], &x_c[b * rows..][..rows])
                    + dot(&rhs_theta[a * pairs..][..pairs], &x_t[b * pairs..][..pairs])
            };
            into[a * n + b] += g(a, b) + g(b, a);
        }
    }

    // x^a · H̃_ρ x^b, k columns of x at a time.
    for first in (0..n).step_by(k) {
        let kk = k.min(n - first);
        let on = held.gpu(GPU0).stream();
        let mut end = fb_mcscf::home(io, "E_ρ share's");
        end[..kk * count].copy_from_slice(&x_o[first * count..][..kk * count]);
        end[kk * count..kk * (count + rows)].copy_from_slice(&x_c[first * rows..][..kk * rows]);
        end = turn_read!(on.upload(&mut part_mut(v, 0, kk * (count + rows)), end)?)?;
        let (theta_rows, _) = end.split_at_mut(kk * pairs);
        let mut out = part_mut(y, 0, kk * (count + rows));
        let (mut y_o, mut y_c) = split_at_mut(&mut out, kk * count);
        relaxed.apply_coupled_with(
            held,
            kk,
            Rotations::Every,
            (
                &part(&*v, 0, kk * count),
                &part(&*v, kk * count, kk * rows),
                &x_t[first * pairs..][..kk * pairs],
            ),
            (&mut y_o, &mut y_c, theta_rows),
        )?;
        for (j, b) in (first..first + kk).enumerate() {
            for a in 0..n {
                into[a * n + b] += (0..pairs)
                    .map(|p| x_t[a * pairs + p] * scale[p] * theta_rows[j * pairs + p])
                    .sum::<f64>();
            }
        }
        let on = held.gpu(GPU0).stream();
        end = turn_read!(on.download(end, &part(&*y, 0, kk * (count + rows)))?)?;
        for (j, b) in (first..first + kk).enumerate() {
            let (y_o, y_c) = (
                &end[j * count..][..count],
                &end[kk * count + j * rows..][..rows],
            );
            for a in 0..n {
                let ci: f64 = (x_c[a * rows..][..rows].iter())
                    .zip(y_c)
                    .enumerate()
                    .map(|(at, (u, w))| 2.0 * rho[at / dim] * u * w)
                    .sum();
                into[a * n + b] += dot(&x_o[a * count..][..count], y_o) + ci;
            }
        }
        *io = Some(end);
    }
    Ok(())
}
