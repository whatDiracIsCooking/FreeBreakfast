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
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{BlockTenants, Lambda};

use super::super::adjoint::{put, read};
use super::super::hessian_tangents::Degenerate;
use super::qd_pairs_share::Ci;
use super::source::Source;
use super::zc_response::zc_response;
use crate::functional::Functional;
use crate::zc;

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
    let need = lens(
        f,
        sizing.dim(full),
        sizing.scratch_len(full),
        sizing.staging_len(),
    );
    (need.device, need.host, need.work)
}

/// The doubles a response's solve takes past the block solve's own.
pub(super) struct Need {
    /// Of the device scratch.
    pub(super) device: usize,
    /// Of the host end.
    pub(super) host: usize,
    /// Of the host work.
    pub(super) work: usize,
}

impl Need {
    /// Refuses a scratch of `scratch` doubles, a host end or a work of
    /// `work` under these, as `who`.
    ///
    /// # Errors
    /// `InvalidConfig` naming the three held and the three taken.
    pub(super) fn refuse_under<H: HostSliceMut<f64>>(
        &self,
        who: &str,
        scratch: usize,
        host: &Option<H>,
        work: usize,
    ) -> Status {
        let room = host.as_ref().map_or(0, HostSlice::len);
        if scratch < self.device || room < self.host || work < self.work {
            return Err(Error::config(format!(
                "{who}: the scratch holds {scratch} doubles, the host end {room} and the work \
                 {work}, under the {}, {} and {} it takes",
                self.device, self.host, self.work
            )));
        }
        Ok(())
    }
}

/// [`solve_scratch`]'s over the sigma's dimension `l`, its scratch `work`
/// and its `staging`.
fn lens(f: &Functional, l: usize, work: usize, staging: usize) -> Need {
    let (m2, q, a) = (f.n_mo() * f.n_mo(), f.counts.aux, f.counts.act);
    let (need, pinned, work) = zc::lens(f, 1, (l, work, staging));
    Need {
        device: 3 * m2 + q * m2 + l + a * a + need,
        host: pinned.max(m2).max(l),
        work,
    }
}

/// The CAS rows' three parts, each a column after another: the orbital
/// pairs', the roots' and the rotating pairs'.
pub(super) struct CasRows<T> {
    pub(super) orbital: T,
    pub(super) ci: T,
    pub(super) theta: T,
}

impl CasRows<Vec<f64>> {
    /// The three parts borrowed.
    pub(super) fn borrowed(&self) -> CasRows<&[f64]> {
        CasRows {
            orbital: &self.orbital,
            ci: &self.ci,
            theta: &self.theta,
        }
    }
}

/// What Φ's adjoint reads at every column, on gpu0.
pub(super) struct Phi<'a> {
    pub(super) f: &'a Functional,
    pub(super) pairs: &'a Pairs,
    /// h, `n_mo²`, and B, [`zc::adjoint`]'s layouts.
    pub(super) h_mo: Part<'a, f64>,
    pub(super) b_mo: Part<'a, f64>,
    /// The roots side by side, at their `weights`.
    pub(super) roots: Part<'a, f64>,
    pub(super) weights: &'a [f64],
    /// `n_mo` and `n_aux n_mo`, the gemms' extents.
    pub(super) m: i32,
    pub(super) qm: i32,
}

impl Phi<'_> {
    /// Adds A_pq = X_pq − X_qp at the pairs onto the orbital rows `o`.
    pub(super) fn add_antisymmetric(&self, x: &[f64], o: &mut [f64]) {
        let m = self.f.n_mo();
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = self.pairs.position(p, q) {
                    o[at] += x[p + m * q] - x[q + m * p];
                }
            }
        }
    }
}

/// The scratch's tenants, in order, and the host's work.
pub(super) struct PhiTenants<'r> {
    /// z^c,A's column.
    pub(super) z: PartMut<'r, f64>,
    /// Φ's adjoints h̄ and, past X, Λ and ȳ.
    pub(super) h_bar: PartMut<'r, f64>,
    pub(super) x: PartMut<'r, f64>,
    pub(super) lambda: PartMut<'r, f64>,
    pub(super) y: PartMut<'r, f64>,
    /// 𝒲's active block.
    pub(super) w_act: PartMut<'r, f64>,
    /// The adjoint's own scratch.
    pub(super) rest: PartMut<'r, f64>,
    pub(super) work: &'r mut [f64],
}

/// Runs Φ's adjoint at one `column` of z^c,A, then X = 2 h h̄^Φ +
/// 2 Σ_L B^L Λ^Φ_L.
///
/// X is left in `tenants.x`, ȳ in `tenants.y` and 𝒲 in `tenants.w_act`.
///
/// # Errors
/// [`zc::adjoint`]'s, a gemm's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[track_caller]
pub(super) fn phi_column<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    phi: &Phi<'_>,
    ci: &mut Ci<'_, '_, '_, '_>,
    column: &[f64],
    tenants: &mut PhiTenants<'_>,
    host: &mut Option<H>,
) -> Status {
    let (mi, qmi) = (phi.m, phi.qm);
    put(gpu, host, &mut tenants.z, column.iter().copied())?;
    let stream = gpu.stream();
    stream.zero(&mut tenants.h_bar)?;
    stream.zero(&mut tenants.lambda)?;
    stream.zero(&mut tenants.y)?;
    zc::adjoint(
        gpu,
        phi.f,
        (phi.h_mo, phi.b_mo),
        (&mut *ci.sigma, (ci.alpha, ci.beta)),
        (phi.weights, phi.roots),
        part(&tenants.z, 0, column.len()),
        (
            &mut tenants.h_bar,
            &mut tenants.lambda,
            &mut tenants.y,
            &mut tenants.w_act,
        ),
        (&mut *host, &mut *tenants.work),
        &mut tenants.rest,
    )?;
    let (h_mo, b_mo) = (&phi.h_mo, &phi.b_mo);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        mi,
        mi,
        2.0,
        h_mo,
        mi,
        &tenants.h_bar,
        mi,
        0.0,
        &mut tenants.x,
        mi,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        qmi,
        2.0,
        b_mo,
        qmi,
        &tenants.lambda,
        qmi,
        1.0,
        &mut tenants.x,
        mi,
    )
}

/// The block solve and its stop.
pub(super) struct BlockRun<'a, 'b, 'p, 'q> {
    pub(super) block: &'a mut BlockTenants<'b>,
    /// H̃ at the weights.
    pub(super) relaxed: &'a mut RelaxedHessian<'p, 'q>,
    /// H's diagonal over the pairs.
    pub(super) diagonal: &'a [f64],
    pub(super) tolerance: f64,
}

/// What [`solve_columns`] returns.
pub(super) struct BlockSolved {
    /// The solutions, in the solve's coordinates.
    pub(super) rows: CasRows<Vec<f64>>,
    /// Each column's products of H̃ and its unreduced residual.
    pub(super) products: Vec<usize>,
    pub(super) residuals: Vec<f64>,
}

/// Solves `run`'s block system at the `k` columns of `rhs`, every column's
/// unreduced residual held under the run's tolerance.
///
/// # Errors
/// `Numerical` for a column whose unreduced residual is above the
/// tolerance, `named` by its index; [`BlockTenants::solve`]'s.
#[expect(
    clippy::disallowed_macros,
    reason = "the responses are held on the host, as the Hessian's λ^x"
)]
pub(super) fn solve_columns(
    held: &mut Held<'_>,
    run: &mut BlockRun<'_, '_, '_, '_>,
    rhs: &CasRows<&[f64]>,
    k: usize,
    named: impl Fn(usize) -> String,
) -> Result<BlockSolved> {
    let tolerance = run.tolerance;
    let mut rows = CasRows {
        orbital: vec![0.0; rhs.orbital.len()],
        ci: vec![0.0; rhs.ci.len()],
        theta: vec![0.0; rhs.theta.len()],
    };
    let (mut products, mut residuals) = (vec![0; k], vec![0.0; k]);
    let mut into = Lambda {
        orbital: &mut rows.orbital,
        ci: &mut rows.ci,
        theta: &mut rows.theta,
        products: &mut products,
        residuals: &mut residuals,
    };
    run.block.solve(
        held,
        &mut *run.relaxed,
        (rhs.orbital, rhs.ci, rhs.theta),
        run.diagonal,
        tolerance,
        None,
        None,
        &mut into,
    )?;
    if let Some((col, r)) =
        (residuals.iter().enumerate()).find(|(_, r)| r.is_nan() || **r > tolerance)
    {
        return Err(Error::numerical(format!(
            "{}'s unreduced residual is {r:.3e} after {} products, above the response tolerance \
             {tolerance:e}",
            named(col),
            products[col]
        )));
    }
    Ok(BlockSolved {
        rows,
        products,
        residuals,
    })
}

/// The right-hand side b^A_cas + f_xᵀ z^c,A, a coordinate of `zc` at a
/// time.
///
/// # Errors
/// [`phi_column`]'s or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[expect(
    clippy::disallowed_macros,
    reason = "the responses are held on the host, as the Hessian's λ^x"
)]
#[track_caller]
fn right_hand_side<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    phi: &Phi<'_>,
    ci: &mut Ci<'_, '_, '_, '_>,
    b: &Source,
    zc: &[f64],
    tenants: &mut PhiTenants<'_>,
    host: &mut Option<H>,
) -> Result<CasRows<Vec<f64>>> {
    let m2 = phi.f.n_mo() * phi.f.n_mo();
    let (count, l) = (phi.pairs.count(), phi.roots.len());
    let per = count + l;
    let k = zc.len() / m2;
    let c_host = read(gpu, host, &phi.roots)?;
    let (mut rhs_o, mut rhs_c) = (vec![0.0; k * count], vec![0.0; k * l]);
    for col in 0..k {
        phi_column(gpu, phi, ci, &zc[col * m2..(col + 1) * m2], tenants, host)?;
        let x_host = read(gpu, host, &part(&tenants.x, 0, m2))?;
        let y_host = read(gpu, host, &part(&tenants.y, 0, l))?;
        let column = &b.rows[col * per..(col + 1) * per];
        let o = &mut rhs_o[col * count..(col + 1) * count];
        o.copy_from_slice(&column[..count]);
        phi.add_antisymmetric(&x_host, o);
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
    Ok(CasRows {
        orbital: rhs_o,
        ci: rhs_c,
        theta: Vec::new(),
    })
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
    reason = "its callers are outside this file group"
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
    let l = root.len();
    let k = b.koo.len() / m2;

    let mut zc = vec![0.0; k * m2];
    let max_zc = zc_response(f, &b.koo, epsilon, pc, &mut zc)?;

    let full = CiLayout::Full;
    lens(f, l, sigma.scratch_len(full), sigma.staging_len()).refuse_under(
        "nevpt2 cubic response",
        scratch.len(),
        host,
        work.len(),
    )?;
    let (z, mut rest) = split_at_mut(scratch, m2);
    let (h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (x, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, qm2);
    let (y, mut rest) = split_at_mut(&mut rest, l);
    let (w_act, rest) = split_at_mut(&mut rest, a2);
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let (mi, qmi) = (
        i32::try_from(m).map_err(|_| Error::config("nevpt2 cubic response: n_mo past i32"))?,
        i32::try_from(c.aux * m)
            .map_err(|_| Error::config("nevpt2 cubic response: n_aux n_mo past i32"))?,
    );
    let phi = Phi {
        f,
        pairs: &pairs,
        h_mo,
        b_mo,
        roots: root,
        weights: &[1.0],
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

    // The right-hand side, b^A_cas + f_xᵀ z^c,A, a coordinate at a time.
    let rhs = right_hand_side(held.gpu(0), &phi, &mut ci, b, &zc, &mut tenants, host)?;

    // A_casᵀ (Z, z)^A = −rhs, every column held under τ.
    let mut run = BlockRun {
        block,
        relaxed,
        diagonal,
        tolerance,
    };
    let solved = solve_columns(held, &mut run, &rhs.borrowed(), k, |col| {
        format!("nevpt2 cubic response: (Z, z)^A's column {col}")
    })?;
    let most = solved.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    log::info!(
        "nevpt2 cubic response: max |z^c,A| {max_zc:.3e}; (Z, z)^A over {k} columns, {} products, \
         the largest unreduced residual {most:.3e}",
        solved.products.iter().sum::<usize>()
    );
    Ok(Responses {
        zc,
        max_zc,
        orbital: solved.rows.orbital,
        ci: solved.rows.ci,
        products: solved.products,
        residuals: solved.residuals,
    })
}
