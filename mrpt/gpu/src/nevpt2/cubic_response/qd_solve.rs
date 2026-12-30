//! Solves the multiplier responses at a QD state (`docs/nevpt2_cubic.md`,
//! "A QD state", eqs. zcx, zetax and zx).
//!
//! They are term (i)'s at L\[W\] over the state average, in the transposed
//! block-triangular order: z^c,A first, by [`super::zc_response`] at ε =
//! diag f^SA; then over the equal-weight rotations' rows θ_sr of b^A
//!
//! ```text
//! ζ^A_sr = −b^A_θsr / (E_s − E_r)
//! ```
//!
//! and then (Z, {z_r}, Θ)^A, 3 n_atom columns on the state average's
//! operator over the rotating pairs,
//!
//! ```text
//! A_SAᵀ (Z, {z_r}, Θ)^A = −(b^A_cas + f_xᵀ z^c,A + Σ_sr ζ^A_sr ∇⟨c_s|H|c_r⟩)
//! ```
//!
//! by [`BlockTenants::solve`] on H̃ at the weights. f_xᵀ z^c,A is
//! [`super::solve`]'s at the weights: X's orbital rows, root r's ȳ_r and
//! a rotating pair's c_s·ȳ_r − c_r·ȳ_s; ∇⟨c_s|H|c_r⟩ over the same rows
//! is the pairs' share's value at the point ([`super::qd_pairs_share`]'s
//! gradient), one equal pair at a time. Root r's rows of the sum are projected off every
//! root, the solve's CI rows' space. One call
//! serves one W: the state's b^A, or each W^PQ's under the coupling
//! request. Each column's unreduced residual is held under the run's τ
//! ("The residuals").
//!
//! **Refusals** ("The divisions"), each `Numerical` before any device
//! work: an equal pair whose roots are under 1e-8 Eh apart, naming it and
//! the gap; and an equal pair whose θ^A_sr is above 1 per bohr, the
//! cubic's pair bound, naming it and the coordinate, since ζ^A divides by
//! the same gap.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::root_rotation::{GAP_FLOOR, MAX_CUBIC_ROTATION};
use fb_mcscf::zvector::{BlockTenants, Lambda, rotating_pairs};

use super::super::adjoint::{Functional, put, read};
use super::super::hessian_tangents::Degenerate;
use super::super::zc;
use super::qd_pairs_share::{
    Ci, Frame, Point, qd_pairs_gradient, qd_pairs_share_scratch, symmetric,
};
use super::zc_response::zc_response;

/// What [`qd_solve`] returns, each a coordinate's column after another.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct QdResponses {
    /// z^c,A in [`zc_response`]'s layout.
    pub zc: Vec<f64>,
    /// The largest |z^c,A|.
    pub max_zc: f64,
    /// ζ^A, an equal pair r < s in order a coordinate.
    pub zeta: Vec<f64>,
    /// The largest |ζ^A|.
    pub max_zeta: f64,
    /// Z^A over [`Pairs`]' packed order, in the solve's coordinates, as
    /// [`Lambda`] holds it.
    pub orbital: Vec<f64>,
    /// {z_r}^A, every root's full layout side by side, likewise.
    pub ci: Vec<f64>,
    /// Θ^A, a rotating pair r < s in order, likewise.
    pub theta: Vec<f64>,
    /// 𝒲 of Φ's adjoint at z^c,A ([`zc::adjoint`]'s), the active
    /// `n_act²` a coordinate.
    pub w: Vec<f64>,
    /// Each column's products of H̃.
    pub products: Vec<usize>,
    /// Each column's unreduced residual.
    pub residuals: Vec<f64>,
}

/// Returns the `(device, host, work)` doubles [`qd_solve`] takes past the
/// block solve's own over `roots` roots of the strings `sizing` was laid
/// out for.
///
/// They are z^c,A's column, Φ's adjoint and X, and the larger of
/// [`zc::adjoint_scratch`]'s and [`qd_pairs_share_scratch`]'s; on the host
/// its end and its work, the end at least a column of X and every root.
#[must_use]
pub fn qd_solve_scratch(
    f: &Functional,
    sizing: &SigmaSpans,
    roots: usize,
) -> (usize, usize, usize) {
    let full = CiLayout::Full;
    let l = sizing.dim(full);
    let (m2, q, a) = (f.n_mo() * f.n_mo(), f.counts.aux, f.counts.act);
    let (need, pinned, work) = zc::lens(
        f,
        roots,
        (l, sizing.scratch_len(full), sizing.staging_len()),
    );
    let pairs = qd_pairs_share_scratch(sizing, a, roots);
    (
        3 * m2 + q * m2 + roots * l + a * a + need.max(pairs.0),
        pinned.max(m2).max(roots * l).max(pairs.1),
        work,
    )
}

/// The equal pairs of `weights`, r < s in order: each `(r, s)` and its
/// index among every pair.
fn equal_pairs(weights: &[f64]) -> Vec<((usize, usize), usize)> {
    let n = weights.len();
    let every = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    (every.zip(rotating_pairs(weights)).enumerate())
        .filter(|(_, (_, rotates))| !rotates)
        .map(|(at, (pair, _))| (pair, at))
        .collect()
}

/// The refusals of the module's doc over the equal pairs `equal`, at the
/// CASSCF `energies` and θ^A `theta` (an equal pair a coordinate).
///
/// # Errors
/// As the module's doc says.
fn divisions(equal: &[((usize, usize), usize)], energies: &[f64], theta: &[f64]) -> Status {
    for &((r, s), _) in equal {
        let gap = energies[s] - energies[r];
        if gap.abs() < GAP_FLOOR {
            return Err(Error::numerical(format!(
                "nevpt2 cubic response: the equal-weight roots {r} and {s} are {:.3e} hartree \
                 apart, under {GAP_FLOOR:.0e}: ζ^A divides by their gap",
                gap.abs()
            )));
        }
    }
    if equal.is_empty() {
        return Ok(());
    }
    for (x, column) in theta.chunks_exact(equal.len()).enumerate() {
        for (&((r, s), _), value) in equal.iter().zip(column) {
            if value.abs() > MAX_CUBIC_ROTATION {
                return Err(Error::numerical(format!(
                    "nevpt2 cubic response: the equal-weight roots {r} and {s} mix at {:.3e} per \
                     bohr along atom {}'s {}, past the cubic's {MAX_CUBIC_ROTATION}: ζ^A's \
                     division is refused with θ^A's",
                    value.abs(),
                    x / 3,
                    ["x", "y", "z"][x % 3]
                )));
            }
        }
    }
    Ok(())
}

/// Solves the responses z^c,A, ζ^A and (Z, {z_r}, Θ)^A (the module's) over
/// the coordinates of b^A at the QD state's W.
///
/// b^A is `(rows, koo)` as [`super::qd_source`]'s
/// [`Source`](super::source::Source) holds them (every pair r < s a row),
/// with `epsilon` diag f^SA and `pc` as [`zc_response`] takes them, the
/// CASSCF `energies` and the equal pairs' θ^A `theta` (an equal pair a
/// coordinate), at the point's MO integrals on gpu0 and on the host and
/// its orthonormal `roots`, every root's side by side: Φ's adjoint and the
/// pairs' gradients through `sigma`, a spare sigma over `strings` whose
/// integrals this rewrites; then `block`'s solve on `relaxed`, H̃ at the
/// state average's weights, `diagonal` H's over the pairs, every column to
/// `tolerance`. `scratch`, the host end and `work` hold
/// [`qd_solve_scratch`]'s.
///
/// # Errors
/// The module's refusals and [`zc_response`]'s, before any device work;
/// `InvalidConfig` for a scratch, a host end or a work under
/// [`qd_solve_scratch`]'s; `Numerical` for a column whose unreduced
/// residual is above `tolerance`, naming it; [`zc::adjoint`]'s, the
/// pairs' gradient's, [`BlockTenants::solve`]'s, a gemm's, a copy's or a
/// read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the cubic is all-electron")]
#[debug_requires(eq!(energies.len(), relaxed.weights.len()), "an energy a root")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "h and B are the point's MO integrals"
)]
#[debug_requires(
    eq!(h_host.len(), h_mo.len()) && eq!(b_host.len(), b_mo.len()),
    "the host's integrals are the device's"
)]
#[debug_requires(
    eq!(roots.len(), relaxed.weights.len() * sigma.dim(CiLayout::Full)),
    "every root is the sigma's"
)]
#[debug_requires(
    eq!(koo.len() % (f.n_mo() * f.n_mo()), 0)
        && eq!(
            rows.len() * f.n_mo() * f.n_mo(),
            koo.len()
                * (Pairs::new(f.n_mo(), f.counts.core, f.counts.act).map_or(0, |p| p.count())
                    + roots.len()
                    + relaxed.weights.len() * (relaxed.weights.len() - 1) / 2)
        ),
    "b^A is whole coordinates over the pairs, the roots' rows and every pair of them"
)]
#[debug_requires(
    eq!(
        theta.len() * f.n_mo() * f.n_mo(),
        koo.len() * equal_pairs(relaxed.weights).len()
    ),
    "θ^A is an equal pair a coordinate"
)]
#[debug_requires(tolerance > 0.0, "a positive tolerance")]
#[expect(
    clippy::too_many_arguments,
    reason = "the solve and its stop, b^A and the gaps, the point and its sigma, and the scratches"
)]
#[expect(
    clippy::too_many_lines,
    reason = "z^c,A and ζ^A, the pairs' gradients, Φ's rows a coordinate, then the solve"
)]
#[expect(
    clippy::type_complexity,
    reason = "the point's integrals on gpu0 and on the host, and its roots"
)]
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the responses are held on the host, as the Hessian's λ^x"
)]
#[track_caller]
pub fn qd_solve<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    held: &mut Held<'_>,
    (block, relaxed): (&mut BlockTenants<'_>, &mut RelaxedHessian<'_, '_>),
    (diagonal, tolerance): (&[f64], f64),
    f: &Functional,
    ((rows, koo), epsilon, pc): ((&[f64], &[f64]), &[f64], Option<&[Degenerate]>),
    (energies, theta): (&[f64], &[f64]),
    ((h_mo, b_mo), (h_host, b_host), roots): (
        (Part<'_, f64>, Part<'_, f64>),
        (&[f64], &[f64]),
        Part<'_, f64>,
    ),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut PartMut<'_, f64>,
) -> Result<QdResponses> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, qm2, a2) = (m * m, c.aux * m * m, c.act * c.act);
    let pairs = Pairs::new(m, c.core, c.act)?;
    let weights = relaxed.weights.to_vec();
    let nr = weights.len();
    let (count, ny) = (pairs.count(), roots.len());
    let l = ny / nr;
    let n_pairs = nr * (nr - 1) / 2;
    let per = count + ny + n_pairs;
    let k = koo.len() / m2;
    let equal = equal_pairs(&weights);
    let rotating: Vec<usize> = (rotating_pairs(&weights).enumerate())
        .filter_map(|(at, rotates)| rotates.then_some(at))
        .collect();
    let pair_of: Vec<(usize, usize)> = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .collect();

    divisions(&equal, energies, theta)?;
    let mut zc = vec![0.0; k * m2];
    let max_zc = zc_response(f, koo, epsilon, pc, &mut zc)?;
    let mut zeta = Vec::with_capacity(k * equal.len());
    for x in 0..k {
        for &((r, s), at) in &equal {
            zeta.push(-rows[x * per + count + ny + at] / (energies[s] - energies[r]));
        }
    }
    let max_zeta = zeta.iter().fold(0.0_f64, |l, z| l.max(z.abs()));

    let full = CiLayout::Full;
    let lens = zc::lens(f, nr, (l, sigma.scratch_len(full), sigma.staging_len()));
    let room = host.as_ref().map_or(0, HostSlice::len);
    let need = (
        3 * m2 + qm2 + ny + a2 + lens.0,
        lens.1.max(m2).max(ny),
        lens.2,
    );
    if scratch.len() < need.0 || room < need.1 || work.len() < need.2 {
        return Err(Error::config(format!(
            "nevpt2 cubic QD response: the scratch holds {} doubles, the host end {room} and the \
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
    let (mut y, mut rest) = split_at_mut(&mut rest, ny);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a2);
    let (mi, qmi) = (
        i32::try_from(m).map_err(|_| Error::config("nevpt2 cubic QD response: n_mo past i32"))?,
        i32::try_from(c.aux * m)
            .map_err(|_| Error::config("nevpt2 cubic QD response: n_aux n_mo past i32"))?,
    );

    // ∇⟨c_s|H|c_r⟩ over the rows, an equal pair at a time.
    let c_host = read(held.gpu(0), host, &roots)?;
    let mut gradients = Vec::with_capacity(equal.len());
    let point = Point {
        h: h_host,
        b: b_host,
        roots: &c_host,
    };
    for &(_, at) in &equal {
        let mut unit = vec![0.0; n_pairs];
        unit[at] = 1.0;
        let frame = Frame {
            f,
            pairs: &pairs,
            coefficient: &symmetric(&unit, nr),
            n_det: l,
        };
        let mut ci = Ci {
            sigma: &mut *sigma,
            alpha: strings.0,
            beta: strings.1,
        };
        let g = qd_pairs_gradient(held.gpu(0), &frame, &point, &mut ci, &mut rest, host)?;
        gradients.push(g.rows);
    }

    // The right-hand side, b^A_cas + f_xᵀ z^c,A + Σ ζ^A ∇⟨c_s|H|c_r⟩, a
    // coordinate at a time.
    let root = |r: usize| &c_host[r * l..(r + 1) * l];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let n_rot = rotating.len();
    let mut w_cols = Vec::with_capacity(k * a2);
    let (mut rhs_o, mut rhs_c, mut rhs_t) = (
        vec![0.0; k * count],
        vec![0.0; k * ny],
        vec![0.0; k * n_rot],
    );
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
            (&weights, roots),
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
        let y_host = read(gpu, host, &part(&y, 0, ny))?;
        w_cols.extend(read(gpu, host, &part(&w_act, 0, a2))?);
        let mut column = rows[col * per..(col + 1) * per].to_vec();
        for (g, z) in gradients.iter().zip(&zeta[col * equal.len()..]) {
            column.iter_mut().zip(g).for_each(|(c, g)| *c += z * g);
        }
        let o = &mut rhs_o[col * count..(col + 1) * count];
        o.copy_from_slice(&column[..count]);
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    o[at] += x_host[p + m * q] - x_host[q + m * p];
                }
            }
        }
        let ys = |r: usize| &y_host[r * l..(r + 1) * l];
        for r in 0..nr {
            // b's, ζ's and Φ's rows together, Q-projected: the solve's CI
            // rows are off every root.
            let ci = &mut rhs_c[col * ny + r * l..col * ny + (r + 1) * l];
            ci.copy_from_slice(&column[count + r * l..count + (r + 1) * l]);
            ci.iter_mut().zip(ys(r)).for_each(|(c, y)| *c += y);
            for t in 0..nr {
                let along = dot(root(t), ci);
                ci.iter_mut()
                    .zip(root(t))
                    .for_each(|(c, u)| *c -= along * u);
            }
        }
        for (j, &at) in rotating.iter().enumerate() {
            let (r, s) = pair_of[at];
            rhs_t[col * n_rot + j] =
                column[count + ny + at] + dot(root(s), ys(r)) - dot(root(r), ys(s));
        }
    }

    // A_SAᵀ (Z, {z_r}, Θ)^A = −rhs, every column held under τ.
    let (mut orbital, mut ci, mut theta_a) = (
        vec![0.0; k * count],
        vec![0.0; k * ny],
        vec![0.0; k * n_rot],
    );
    let (mut products, mut residuals) = (vec![0; k], vec![0.0; k]);
    let mut into = Lambda {
        orbital: &mut orbital,
        ci: &mut ci,
        theta: &mut theta_a,
        products: &mut products,
        residuals: &mut residuals,
    };
    block.solve(
        held,
        relaxed,
        (&rhs_o, &rhs_c, &rhs_t),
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
            "nevpt2 cubic QD response: (Z, {{z_r}}, Θ)^A's column {col}'s unreduced residual is \
             {r:.3e} after {} products, above the response tolerance {tolerance:e}",
            products[col]
        )));
    }
    let most = residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    log::info!(
        "nevpt2 cubic QD response: max |z^c,A| {max_zc:.3e}, max |ζ^A| {max_zeta:.3e}; (Z, {{z_r}}, \
         Θ)^A over {k} columns, {} products, the largest unreduced residual {most:.3e}",
        products.iter().sum::<usize>()
    );
    Ok(QdResponses {
        zc,
        max_zc,
        zeta,
        max_zeta,
        orbital,
        ci,
        theta: theta_a,
        w: w_cols,
        products,
        residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At equal weights every pair is an equal one, at unequal none, each
    /// with its index among every pair.
    #[test]
    fn the_equal_pairs_are_the_pairs_that_do_not_rotate() {
        let third = 1.0 / 3.0;
        assert_eq!(
            equal_pairs(&[third; 3]),
            [((0, 1), 0), ((0, 2), 1), ((1, 2), 2)]
        );
        assert_eq!(
            equal_pairs(&[0.5, 0.3, 0.2]),
            [] as [((usize, usize), usize); 0]
        );
        assert_eq!(equal_pairs(&[0.4, 0.4, 0.2]), [((0, 1), 0)]);
    }

    /// Two roots under the gap's floor are refused naming them, and so is a
    /// rotation past the cubic's bound, naming its coordinate; a pair
    /// within both passes.
    #[test]
    fn a_degenerate_or_fast_mixing_equal_pair_is_refused_naming_it() {
        let equal = [((0, 1), 0)];
        let gap = divisions(&equal, &[-1.0, -1.0 + 1e-9], &[0.1, 0.1, 0.1])
            .unwrap_err()
            .to_string();
        assert!(
            gap.contains("roots 0 and 1") && gap.contains("1e-8"),
            "{gap}"
        );
        let fast = divisions(&equal, &[-1.0, -0.9], &[0.1, 0.1, 0.1, 1.5])
            .unwrap_err()
            .to_string();
        assert!(
            fast.contains("roots 0 and 1") && fast.contains("atom 1's x"),
            "{fast}"
        );
        assert!(divisions(&equal, &[-1.0, -0.9], &[0.1, -0.9, 1.0]).is_ok());
        assert!(divisions(&[], &[-1.0, -1.0], &[]).is_ok());
    }
}
