//! b^A's weights' rows at a QD state at dynamic weights
//! (`docs/nevpt2_cubic.md`, "Dynamic weights"): D_A L_ω with μ held,
//! L_ω = p_r + a_r + μ_r, over a run of coordinates, in the fixture's own
//! frame, the ω that [`super::qd_dynamic_solve`] takes,
//!
//! ```text
//! b^A_ω,r = ṗ^A_r + D_A a_r,   a_r = Z·g_r + 2 z_r·(H − E_r) c_r
//! ```
//!
//! - **N's**, ṗ^A_r: the QD product's `p_dot` along t_A, its weight slot
//!   ẇ^A included, the product N's share is read from.
//! - **Z's**, D_A a_r: with z = (Z, {z_r}) held, z against E_r's rows'
//!   derivative, [`super::rho_share`] at ρ = e_r, root r's one-hot
//!   weights: its orbital rows against Z and root r's own CI rows against
//!   z_r. Its pair rows are E_r's 2 ⟨c_s|H|c_r⟩, which a_r does not read.
//!
//! E_ρ's, the pairs' and the weights' term's ω rows are zero: E_ρ reads no
//! weight, the pairs' 2 Θ_sr ⟨c_s|H|c_r⟩ moves by D_A ⟨c_s|H|c_r⟩, which
//! the rotating pairs' CP rows make zero, and μ is held.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::device::{GpuResources, HostSliceMut, PartMut};

use super::super::adjoint::Functional;
use super::rho_share::{rho_share, rho_share_scratch};
use fb_mcscf::orbital_pairs::Pairs;

/// The `(device, host)` doubles [`qd_weight_rows`] takes:
/// [`rho_share_scratch`]'s.
#[must_use]
pub fn qd_weight_rows_scratch(sizing: &SigmaSpans, n_act: usize, roots: usize) -> (usize, usize) {
    rho_share_scratch(sizing, n_act, roots)
}

/// b^A's ω rows (the module's doc), R a coordinate, root r's at `r + R x`,
/// over the k coordinates of the MO tangents `(h_dot, b_dot, c_dot)` at
/// the integrals `(h_mo, b_mo)` and the orthonormal `roots` as
/// [`rho_share`] takes them, the product's `p_dot` along the same
/// coordinates ([`super::super::hessian_product::QdScHessianProduct`]'s,
/// or the PC one's) and the held multipliers `(z_o, z_c)`, Z over
/// [`Pairs`]' packed order and z every root's full layout; `sigma`,
/// `sets`, `scratch`, `b_line` and the host end as [`rho_share`] takes them, at
/// [`qd_weight_rows_scratch`]'s.
///
/// # Errors
/// [`rho_share`]'s; [`Pairs::new`]'s.
#[debug_requires(
    eq!(roots.len() % n_det, 0) && eq!(z_c.len(), roots.len()),
    "z is every root's full layout"
)]
#[debug_requires(
    eq!(
        p_dot.len() * f.n_mo() * f.n_mo(),
        directions.0.len() * (roots.len() / n_det)
    ),
    "ṗ is a number a root a coordinate"
)]
#[debug_requires(
    le!(f.counts.core + f.counts.act, f.n_mo()),
    "the active space within the orbitals"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "rho_share's, the product's ṗ and the multipliers"
)]
#[allow(
    clippy::type_complexity,
    reason = "rho_share's directions and the multipliers' two parts"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "b^A's rows are held on the host, as rho_share's"
)]
#[track_caller]
pub fn qd_weight_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (&[f64], &[f64]),
    (roots, n_det): (&[f64], usize),
    directions: (&[f64], &[f64], &[f64]),
    p_dot: &[f64],
    (z_o, z_c): (&[f64], &[f64]),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (scratch, b_line): (&mut PartMut<'_, f64>, &mut [f64]),
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let nr = roots.len() / n_det;
    let m2 = f.n_mo() * f.n_mo();
    let k = directions.0.len() / m2;
    let count = Pairs::new(f.n_mo(), f.counts.core, f.counts.act)?.count();
    let per = count + roots.len() + nr * nr.saturating_sub(1) / 2;
    let mut omega = p_dot.to_vec();
    for r in 0..nr {
        let mut rho = vec![0.0; nr];
        rho[r] = 1.0;
        let share = rho_share(
            gpu,
            f,
            (h_mo, b_mo),
            ((roots, n_det), &rho),
            directions,
            (&mut *sigma, sets),
            (&mut *scratch, &mut *b_line),
            host,
        )?;
        add_root(&mut omega, (r, nr), &share.rows[..k * per], (z_o, z_c));
    }
    Ok(omega)
}

/// Root `r` of `nr`'s z·D_A g_r onto its ω rows, `rows` [`rho_share`]'s
/// at ρ = e_r and `(z_o, z_c)` as [`qd_weight_rows`] takes them.
pub(in crate::nevpt2) fn add_root(
    omega: &mut [f64],
    (r, nr): (usize, usize),
    rows: &[f64],
    (z_o, z_c): (&[f64], &[f64]),
) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (count, n_det) = (z_o.len(), z_c.len() / nr);
    let per = rows.len() * nr / omega.len();
    let own = &z_c[r * n_det..(r + 1) * n_det];
    for (x, rows) in rows.chunks_exact(per).enumerate() {
        let ci = &rows[count + r * n_det..count + (r + 1) * n_det];
        omega[r + nr * x] += dot(z_o, &rows[..count]) + dot(own, ci);
    }
}
