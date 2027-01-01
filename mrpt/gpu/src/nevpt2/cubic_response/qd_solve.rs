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
    DeviceSlice, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::root_rotation::{GAP_FLOOR, MAX_CUBIC_ROTATION};
use fb_mcscf::zvector::{BlockTenants, rotating_pairs};

use super::super::adjoint::read;
use super::super::hessian_tangents::Degenerate;
use super::qd_pairs_share::{
    Ci, Frame, Point, qd_pairs_gradient, qd_pairs_share_scratch, symmetric,
};
use super::solve::{BlockRun, CasRows, Need, Phi, PhiTenants, phi_column, solve_columns};
use super::zc_response::zc_response;
use crate::functional::Functional;
use crate::zc;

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
    /// [`Lambda`](fb_mcscf::zvector::Lambda) holds it.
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

/// An equal pair r < s of the roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EqualPair {
    r: usize,
    s: usize,
    /// Its index among every pair.
    at: usize,
}

/// The equal pairs of `weights`, r < s in order.
fn equal_pairs(weights: &[f64]) -> Vec<EqualPair> {
    let n = weights.len();
    let every = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    (every.zip(rotating_pairs(weights)).enumerate())
        .filter(|(_, (_, rotates))| !rotates)
        .map(|(at, ((r, s), _))| EqualPair { r, s, at })
        .collect()
}

/// The refusals of the module's doc over the equal pairs `equal`, at the
/// CASSCF `energies` and θ^A `theta` (an equal pair a coordinate).
///
/// # Errors
/// As the module's doc says.
fn divisions(equal: &[EqualPair], energies: &[f64], theta: &[f64]) -> Status {
    for &EqualPair { r, s, .. } in equal {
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
        for (&EqualPair { r, s, .. }, value) in equal.iter().zip(column) {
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

/// ζ^A_sr = −b^A_θsr / (E_s − E_r), an `equal` pair in order a coordinate.
///
/// b^A's `rows` are `per` a coordinate over `k` of them, its pairs' from
/// `pairs_at`.
#[expect(
    clippy::disallowed_methods,
    reason = "the responses are held on the host, as the Hessian's λ^x"
)]
fn zetas(
    rows: &[f64],
    energies: &[f64],
    equal: &[EqualPair],
    k: usize,
    per: usize,
    pairs_at: usize,
) -> Vec<f64> {
    let mut zeta = Vec::with_capacity(k * equal.len());
    for x in 0..k {
        for &EqualPair { r, s, at } in equal {
            zeta.push(-rows[x * per + pairs_at + at] / (energies[s] - energies[r]));
        }
    }
    zeta
}

/// The doubles Φ's adjoint and its tenants take over `nr` roots, `ny`
/// doubles side by side: [`qd_solve_scratch`]'s less the pairs' share's.
fn adjoint_need(f: &Functional, nr: usize, ny: usize, sigma: &Sigma<'_>) -> Need {
    let (m2, a) = (f.n_mo() * f.n_mo(), f.counts.act);
    let (full, l) = (CiLayout::Full, ny / nr);
    let lens = zc::lens(f, nr, (l, sigma.scratch_len(full), sigma.staging_len()));
    Need {
        device: 3 * m2 + f.counts.aux * m2 + ny + a * a + lens.0,
        host: lens.1.max(m2).max(ny),
        work: lens.2,
    }
}

/// ∇⟨c_s|H|c_r⟩ over the rows at `point`, an `equal` pair at a time.
///
/// # Errors
/// The pairs' gradient's.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a unit p, a value a pair, and a column an equal pair on the host"
)]
#[track_caller]
fn equal_gradients<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    phi: &Phi<'_>,
    point: &Point<'_>,
    equal: &[EqualPair],
    ci: &mut Ci<'_, '_, '_, '_>,
    scratch: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<Vec<Vec<f64>>> {
    let nr = phi.weights.len();
    let mut gradients = Vec::with_capacity(equal.len());
    for pair in equal {
        let mut unit = vec![0.0; nr * (nr - 1) / 2];
        unit[pair.at] = 1.0;
        let frame = Frame {
            f: phi.f,
            pairs: phi.pairs,
            coefficient: &symmetric(&unit, nr),
            n_det: point.roots.len() / nr,
        };
        let g = qd_pairs_gradient(gpu, &frame, point, ci, scratch, host)?;
        gradients.push(g.rows);
    }
    Ok(gradients)
}

/// What joins Φ's rows in the right-hand side, on the host.
struct Terms<'a> {
    /// b^A's rows, every pair r < s a row.
    rows: &'a [f64],
    /// z^c,A and ζ^A, a coordinate after another.
    zc: &'a [f64],
    zeta: &'a [f64],
    /// [`equal_gradients`]'.
    gradients: &'a [Vec<f64>],
    /// The roots, side by side.
    roots: &'a [f64],
}

/// What [`qd_right_hand_side`] returns.
struct QdRhs {
    rows: CasRows<Vec<f64>>,
    /// 𝒲's active block, a coordinate after another.
    w: Vec<f64>,
}

/// The right-hand side b^A_cas + f_xᵀ z^c,A + Σ ζ^A ∇⟨c_s|H|c_r⟩, a
/// coordinate at a time.
///
/// # Errors
/// [`phi_column`]'s or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the responses are held on the host, as the Hessian's λ^x"
)]
#[track_caller]
fn qd_right_hand_side<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    phi: &Phi<'_>,
    ci: &mut Ci<'_, '_, '_, '_>,
    terms: &Terms<'_>,
    tenants: &mut PhiTenants<'_>,
    host: &mut Option<H>,
) -> Result<QdRhs> {
    let (m2, a2) = (tenants.x.len(), tenants.w_act.len());
    let (nr, count, ny) = (phi.weights.len(), phi.pairs.count(), phi.roots.len());
    let (l, n_pairs, n_equal) = (ny / nr, nr * (nr - 1) / 2, terms.gradients.len());
    let per = count + ny + n_pairs;
    let k = terms.zc.len() / m2;
    let rotating: Vec<usize> = (rotating_pairs(phi.weights).enumerate())
        .filter_map(|(at, rotates)| rotates.then_some(at))
        .collect();
    let pair_of: Vec<(usize, usize)> = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .collect();
    let root = |r: usize| &terms.roots[r * l..(r + 1) * l];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let n_rot = rotating.len();
    let mut w_cols = Vec::with_capacity(k * a2);
    let (mut rhs_o, mut rhs_c, mut rhs_t) = (
        vec![0.0; k * count],
        vec![0.0; k * ny],
        vec![0.0; k * n_rot],
    );
    for col in 0..k {
        let z = &terms.zc[col * m2..(col + 1) * m2];
        phi_column(gpu, phi, ci, z, tenants, host)?;
        let x_host = read(gpu, host, &part(&tenants.x, 0, m2))?;
        let y_host = read(gpu, host, &part(&tenants.y, 0, ny))?;
        w_cols.extend(read(gpu, host, &part(&tenants.w_act, 0, a2))?);
        let mut column = terms.rows[col * per..(col + 1) * per].to_vec();
        for (g, z) in terms.gradients.iter().zip(&terms.zeta[col * n_equal..]) {
            column.iter_mut().zip(g).for_each(|(c, g)| *c += z * g);
        }
        let o = &mut rhs_o[col * count..(col + 1) * count];
        o.copy_from_slice(&column[..count]);
        phi.add_antisymmetric(&x_host, o);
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
    Ok(QdRhs {
        rows: CasRows {
            orbital: rhs_o,
            ci: rhs_c,
            theta: rhs_t,
        },
        w: w_cols,
    })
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
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_macros,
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
    let (nr, count, ny) = (weights.len(), pairs.count(), roots.len());
    let per = count + ny + nr * (nr - 1) / 2;
    let k = koo.len() / m2;
    let equal = equal_pairs(&weights);

    divisions(&equal, energies, theta)?;
    let mut zc = vec![0.0; k * m2];
    let max_zc = zc_response(f, koo, epsilon, pc, &mut zc)?;
    let zeta = zetas(rows, energies, &equal, k, per, count + ny);
    let max_zeta = zeta.iter().fold(0.0_f64, |l, z| l.max(z.abs()));

    adjoint_need(f, nr, ny, sigma).refuse_under(
        "nevpt2 cubic QD response",
        scratch.len(),
        host,
        work.len(),
    )?;
    let (z, mut rest) = split_at_mut(scratch, m2);
    let (h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (x, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, qm2);
    let (y, mut rest) = split_at_mut(&mut rest, ny);
    let (w_act, rest) = split_at_mut(&mut rest, a2);
    let (mi, qmi) = (
        i32::try_from(m).map_err(|_| Error::config("nevpt2 cubic QD response: n_mo past i32"))?,
        i32::try_from(c.aux * m)
            .map_err(|_| Error::config("nevpt2 cubic QD response: n_aux n_mo past i32"))?,
    );
    let phi = Phi {
        f,
        pairs: &pairs,
        h_mo,
        b_mo,
        roots,
        weights: &weights,
        m: mi,
        qm: qmi,
    };
    let mut tenants = PhiTenants {
        z,
        h_bar,
        x,
        lambda,
        y,
        w_act,
        rest,
        work,
    };
    let mut ci = Ci {
        sigma,
        alpha: strings.0,
        beta: strings.1,
    };

    // ∇⟨c_s|H|c_r⟩ over the rows, an equal pair at a time.
    let c_host = read(held.gpu(0), host, &roots)?;
    let point = Point {
        h: h_host,
        b: b_host,
        roots: &c_host,
    };
    let gpu = &*held.gpu(0);
    let gradients = equal_gradients(gpu, &phi, &point, &equal, &mut ci, &mut tenants.rest, host)?;

    // The right-hand side, b^A_cas + f_xᵀ z^c,A + Σ ζ^A ∇⟨c_s|H|c_r⟩, a
    // coordinate at a time.
    let terms = Terms {
        rows,
        zc: &zc,
        zeta: &zeta,
        gradients: &gradients,
        roots: &c_host,
    };
    let rhs = qd_right_hand_side(gpu, &phi, &mut ci, &terms, &mut tenants, host)?;

    // A_SAᵀ (Z, {z_r}, Θ)^A = −rhs, every column held under τ.
    let mut run = BlockRun {
        block,
        relaxed,
        diagonal,
        tolerance,
    };
    let solved = solve_columns(held, &mut run, &rhs.rows.borrowed(), k, |col| {
        format!("nevpt2 cubic QD response: (Z, {{z_r}}, Θ)^A's column {col}")
    })?;
    let most = solved.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    log::info!(
        "nevpt2 cubic QD response: max |z^c,A| {max_zc:.3e}, max |ζ^A| {max_zeta:.3e}; (Z, {{z_r}}, \
         Θ)^A over {k} columns, {} products, the largest unreduced residual {most:.3e}",
        solved.products.iter().sum::<usize>()
    );
    Ok(QdResponses {
        zc,
        max_zc,
        zeta,
        max_zeta,
        orbital: solved.rows.orbital,
        ci: solved.rows.ci,
        theta: solved.rows.theta,
        w: rhs.w,
        products: solved.products,
        residuals: solved.residuals,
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
        let pair = |r, s, at| EqualPair { r, s, at };
        assert_eq!(
            equal_pairs(&[third; 3]),
            [pair(0, 1, 0), pair(0, 2, 1), pair(1, 2, 2)]
        );
        assert_eq!(equal_pairs(&[0.5, 0.3, 0.2]), []);
        assert_eq!(equal_pairs(&[0.4, 0.4, 0.2]), [pair(0, 1, 0)]);
    }

    /// Two roots under the gap's floor are refused naming them, and so is a
    /// rotation past the cubic's bound, naming its coordinate; a pair
    /// within both passes.
    #[test]
    fn a_degenerate_or_fast_mixing_equal_pair_is_refused_naming_it() {
        let equal = [EqualPair { r: 0, s: 1, at: 0 }];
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
