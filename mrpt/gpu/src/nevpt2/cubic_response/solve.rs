//! Solves the multiplier responses at one root (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eqs. zcx and zx).
//!
//! They are solved in the transposed block-triangular order: z^c,A first,
//! by [`super::zc_response`] over b^A's κ_oo rows, then (Z, z)^A, 3 n_atom
//! columns on the operator the Hessian's CP solve inverts,
//!
//! ```text
//! A_casᵀ (Z, z)^A = −(b^A_cas + f_xᵀ z^c,A)
//! ```
//!
//! by [`BlockTenants::solve`], A_cas symmetric at one root. f_xᵀ z^c,A is
//! the (κ_nr, c) gradient of Φ = ⟨z^c,A, f⟩ at fixed z, linear in it:
//! [`zc::adjoint`] at z^c,A, then the orbital source term's
//! X = 2 h h̄^Φ + 2 Σ_L B^L Λ^Φ_L (`super::super::hessian_product`, "X and
//! A") at the pairs, A_pq = X_pq − X_qp, and the root's Q y^c, the rows
//! the gradient's Z-vector takes Φ's share in. Each column's unreduced
//! residual is held under the run's τ ("The residuals").

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{BlockTenants, Lambda};

use super::super::adjoint::{Functional, put, read};
use super::super::hessian_tangents::Degenerate;
use super::super::zc;
use super::source::Source;
use super::zc_response::zc_response;

/// What [`solve`] returns, each a coordinate's column after another.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Responses {
    /// z^c,A in [`zc_response`]'s layout.
    pub zc: Vec<f64>,
    /// The largest |z^c,A|.
    pub max_zc: f64,
    /// Z^A over [`Pairs`]' packed order, in the solve's coordinates, as
    /// [`Lambda`] holds it.
    pub orbital: Vec<f64>,
    /// z^A over the root's full layout, likewise.
    pub ci: Vec<f64>,
    /// Each column's products of H̃.
    pub products: Vec<usize>,
    /// Each column's unreduced residual.
    pub residuals: Vec<f64>,
}

/// Returns the `(device, host, work)` doubles [`solve`] takes past the
/// block solve's own.
///
/// They are z^c,A's column, Φ's adjoint and X, and
/// [`zc::adjoint_scratch`]'s at one root over the strings `sizing` was
/// laid out for; on the host its end and its work, the end at least a
/// column of X or of the root.
#[must_use]
pub fn solve_scratch(f: &Functional, sizing: &SigmaSpans) -> (usize, usize, usize) {
    let full = CiLayout::Full;
    lens(
        f,
        (
            sizing.dim(full),
            sizing.scratch_len(full),
            sizing.staging_len(),
        ),
    )
}

/// [`solve_scratch`]'s over the sigma's dimension, scratch and staging.
fn lens(f: &Functional, (l, work, staging): (usize, usize, usize)) -> (usize, usize, usize) {
    let (m2, q, a) = (f.n_mo() * f.n_mo(), f.counts.aux, f.counts.act);
    let (need, pinned, work) = zc::lens(f, 1, (l, work, staging));
    (
        3 * m2 + q * m2 + l + a * a + need,
        pinned.max(m2).max(l),
        work,
    )
}

/// Solves the responses z^c,A and (Z, z)^A (the module's) over the
/// coordinates of `b`, b^A at the point ([`super::source::source`]).
///
/// `epsilon` and `pc` are as [`zc_response`] takes them. It runs Φ's
/// adjoint at the point's `h_mo`, `b_mo` and unit `root` (gpu0,
/// [`zc::adjoint`]'s layouts) through `sigma`, a spare sigma over
/// `strings` whose integrals this rewrites; then `block`'s solve on
/// `relaxed`, H̃ at the root of weight 1, `diagonal` H's over the pairs,
/// every column to `tolerance`. `scratch`, the host end and `work` hold
/// [`solve_scratch`]'s.
///
/// # Errors
/// [`zc_response`]'s refusal of a degenerate pair, before any device
/// work; `InvalidConfig` for a scratch, a host end or a work under
/// [`solve_scratch`]'s; `Numerical` for a column whose unreduced residual
/// is above `tolerance`, naming it; [`zc::adjoint`]'s,
/// [`BlockTenants::solve`]'s, a gemm's, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the cubic is all-electron")]
#[debug_requires(eq!(relaxed.weights.len(), 1), "one root, of weight 1")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "h and B are the point's MO integrals"
)]
#[debug_requires(eq!(root.len(), sigma.dim(CiLayout::Full)), "the root is the sigma's")]
#[debug_requires(
    eq!(b.koo.len() % (f.n_mo() * f.n_mo()), 0)
        && eq!(
            b.rows.len() * f.n_mo() * f.n_mo(),
            b.koo.len()
                * (Pairs::new(f.n_mo(), f.counts.core, f.counts.act).map_or(0, |p| p.count())
                    + root.len())
        ),
    "b^A is whole coordinates over the pairs and the root's rows"
)]
#[debug_requires(tolerance > 0.0, "a positive tolerance")]
#[expect(
    clippy::too_many_arguments,
    reason = "the solve and its stop, b^A and the gaps, Φ's point and sigma, and the scratches"
)]
#[expect(
    clippy::too_many_lines,
    reason = "z^c,A, Φ's rows a coordinate, then the solve"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the responses are held on the host, as the Hessian's λ^x"
)]
#[track_caller]
pub fn solve<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    held: &mut Held<'_>,
    (block, relaxed): (&mut BlockTenants<'_>, &mut RelaxedHessian<'_, '_>),
    (diagonal, tolerance): (&[f64], f64),
    f: &Functional,
    (b, epsilon, pc): (&Source, &[f64], Option<&[Degenerate]>),
    ((h_mo, b_mo), root): ((Part<'_, f64>, Part<'_, f64>), Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut PartMut<'_, f64>,
) -> Result<Responses> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, qm2, a2) = (m * m, c.aux * m * m, c.act * c.act);
    let pairs = Pairs::new(m, c.core, c.act)?;
    let (count, l) = (pairs.count(), root.len());
    let per = count + l;
    let k = b.koo.len() / m2;

    let mut zc = vec![0.0; k * m2];
    let max_zc = zc_response(f, &b.koo, epsilon, pc, &mut zc)?;

    let full = CiLayout::Full;
    let need = lens(f, (l, sigma.scratch_len(full), sigma.staging_len()));
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need.0 || room < need.1 || work.len() < need.2 {
        return Err(Error::config(format!(
            "nevpt2 cubic response: the scratch holds {} doubles, the host end {room} and the \
             work {}, under the {}, {} and {} it takes",
            scratch.len(),
            work.len(),
            need.0,
            need.1,
            need.2
        )));
    }
    let (mut z, mut rest) = split_at_mut(scratch, m2);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut x, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, qm2);
    let (mut y, mut rest) = split_at_mut(&mut rest, l);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a2);
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let (mi, qmi) = (
        i32::try_from(m).map_err(|_| Error::config("nevpt2 cubic response: n_mo past i32"))?,
        i32::try_from(c.aux * m)
            .map_err(|_| Error::config("nevpt2 cubic response: n_aux n_mo past i32"))?,
    );

    // The right-hand side, b^A_cas + f_xᵀ z^c,A, a coordinate at a time.
    let c_host = read(held.gpu(0), host, &root)?;
    let (mut rhs_o, mut rhs_c) = (vec![0.0; k * count], vec![0.0; k * l]);
    for col in 0..k {
        let gpu = &*held.gpu(0);
        put(
            gpu,
            host,
            &mut z,
            zc[col * m2..(col + 1) * m2].iter().copied(),
        )?;
        let stream = gpu.stream();
        stream.zero(&mut h_bar)?;
        stream.zero(&mut lambda)?;
        stream.zero(&mut y)?;
        zc::adjoint(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (&[1.0], root),
            part(&z, 0, m2),
            (&mut h_bar, &mut lambda, &mut y, &mut w_act),
            (&mut *host, &mut *work),
            &mut rest,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &h_mo, mi, &h_bar, mi, 0.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &b_mo, qmi, &lambda, qmi, 1.0, &mut x, mi,
        )?;
        let x_host = read(gpu, host, &part(&x, 0, m2))?;
        let y_host = read(gpu, host, &part(&y, 0, l))?;
        let column = &b.rows[col * per..(col + 1) * per];
        let o = &mut rhs_o[col * count..(col + 1) * count];
        o.copy_from_slice(&column[..count]);
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    o[at] += x_host[p + m * q] - x_host[q + m * p];
                }
            }
        }
        let along: f64 = y_host.iter().zip(&c_host).map(|(y, c)| y * c).sum();
        let ci = &mut rhs_c[col * l..(col + 1) * l];
        for (((r, b), y), c) in ci
            .iter_mut()
            .zip(&column[count..])
            .zip(&y_host)
            .zip(&c_host)
        {
            *r = b + y - along * c;
        }
    }

    // A_casᵀ (Z, z)^A = −rhs, every column held under τ.
    let (mut orbital, mut ci) = (vec![0.0; k * count], vec![0.0; k * l]);
    let (mut products, mut residuals) = (vec![0; k], vec![0.0; k]);
    let mut into = Lambda {
        orbital: &mut orbital,
        ci: &mut ci,
        theta: &mut [],
        products: &mut products,
        residuals: &mut residuals,
    };
    block.solve(
        held,
        relaxed,
        (&rhs_o, &rhs_c, &[]),
        diagonal,
        tolerance,
        None,
        None,
        &mut into,
    )?;
    if let Some((col, r)) =
        (residuals.iter().enumerate()).find(|(_, r)| r.is_nan() || **r > tolerance)
    {
        return Err(Error::numerical(format!(
            "nevpt2 cubic response: (Z, z)^A's column {col}'s unreduced residual is {r:.3e} after \
             {} products, above the response tolerance {tolerance:e}",
            products[col]
        )));
    }
    let most = residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    log::info!(
        "nevpt2 cubic response: max |z^c,A| {max_zc:.3e}; (Z, z)^A over {k} columns, {} products, \
         the largest unreduced residual {most:.3e}",
        products.iter().sum::<usize>()
    );
    Ok(Responses {
        zc,
        max_zc,
        orbital,
        ci,
        products,
        residuals,
    })
}
