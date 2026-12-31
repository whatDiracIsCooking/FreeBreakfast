//! The couplings' residuals over a class's dropped modes
//! (`docs/caspt2_gradient.md`, "The kept span").
//!
//! For each class P with a [`Solved::span`], V_n its dropped modes,
//!
//! ```text
//! R_P = V_nᵀ Σ_R C^{PR} U_R (T_R L_Pᵀ + L_R T_Pᵀ)
//! ```
//!
//! is the forward's σ toward P with V_n in U_P's place, once at y_R = T and
//! once at L, against P's other amplitudes. That is two products with P's
//! couplings and a factor build an f_it pair, where the solve runs a
//! product a sweep.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, OP_T, Part, blas_extent, part, part_mut,
    split_at_mut,
};

use super::{Laid, Reverse, Tenants, index};
#[cfg(doc)]
use crate::caspt2::Solved;
use crate::caspt2::sigma_it::{basis, tuples};
use crate::caspt2::sigma_ta::{Toward, sigma_ta, sigma_ta_scratch};
use crate::caspt2::solve::{IA, down, up};
use crate::caspt2::{CLASSES, Space, Span, sigma_ia, sigma_it, sigma_ta};
use crate::class::Class;

/// The doubles a class's residual takes: V_n, σ and R, then the most of a
/// coupling's, an f_it pair's with its factors and an f_ta pair's with its
/// lower class's S.
pub(super) fn residuals_len(space: &Space) -> Result<usize> {
    let c = &space.counts;
    let d = |class| basis(class, c.act);
    let mut coupling = 0;
    for pair in sigma_it::PAIRS {
        coupling = coupling.max(sigma_it::factor_len(pair, c)? + sigma_it::scratch(pair, c)?);
    }
    for pair in sigma_ta::PAIRS {
        let (lo, hi) = pair.classes();
        coupling = coupling.max(d(lo).pow(2) + sigma_ta_scratch(pair, space, (d(lo), d(hi)))?);
    }
    for (small, big) in IA {
        for (from, to) in [(small, big), (big, small)] {
            coupling = coupling.max(sigma_ia::sigma_scratch(space, from, to)?);
        }
    }
    let own = |class| 2 * d(class).pow(2) + tuples(class, c) * d(class);
    Ok(CLASSES.into_iter().map(own).max().unwrap_or(0) + coupling)
}

/// The class a σ is taken toward, over its dropped modes.
struct Target<'a> {
    class: Class,
    v_n: Part<'a, f64>,
    dropped: usize,
}

impl Reverse<'_> {
    /// Each class's R_P in [`CLASSES`]' order, `n_d × m` column-major, with
    /// `outside`'s share added, the spans' in turn; none without a span.
    #[track_caller]
    pub(super) fn residuals<H>(
        &self,
        t: &mut Tenants<'_>,
        laid: &Laid,
        mut outside: Option<&[f64]>,
        host: &mut Option<H>,
    ) -> Result<[Option<Vec<f64>>; 8]>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let mut out = [const { None }; 8];
        for (out, solved) in out.iter_mut().zip(&self.state.solution.classes) {
            let Some(span) = &solved.span else { continue };
            let mut own = self.residual(t, laid, solved.class, span, host)?;
            if let Some(from) = outside {
                let (share, rest) = from.split_at(own.len());
                own.iter_mut().zip(share).for_each(|(x, y)| *x += y);
                outside = Some(rest);
            }
            *out = Some(own);
        }
        Ok(out)
    }

    /// R_P of `class`.
    #[track_caller]
    fn residual<H>(
        &self,
        t: &mut Tenants<'_>,
        laid: &Laid,
        class: Class,
        span: &Span,
        host: &mut Option<H>,
    ) -> Result<Vec<f64>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let gpu = self.gpu;
        let (n, [_, at, m, len]) = (span.dropped, laid.0[index(class)]);
        let d = basis(class, self.inputs.space.counts.act);
        let what = "caspt2 energy_adjoint: a class's modes";
        let (ni, mi) = (blas_extent(what, n)?, blas_extent(what, m)?);
        let ti = blas_extent(what, len / m)?;
        let (mut v_n, mut rest) = split_at_mut(&mut t.work, d * n);
        let (mut sigma, mut rest) = split_at_mut(&mut rest, len / m * n);
        let (mut r, mut work) = split_at_mut(&mut rest, n * m);
        up(gpu, host, &mut v_n, &span.v[..d * n])?;
        gpu.stream().zero(&mut r)?;
        let to = Target {
            class,
            v_n: part(&v_n, 0, d * n),
            dropped: n,
        };
        for (from, own) in [(&t.right, &t.left), (&t.left, &t.right)] {
            gpu.stream().zero(&mut sigma)?;
            let u = part(&t.u, 0, t.u.len());
            let from = part(from, 0, from.len());
            self.toward(&to, laid, [u, from], &mut sigma, host, &mut work)?;
            let own = part(own, at, len);
            gpu.gemm(
                OP_N, OP_T, ni, mi, ti, 1.0, &sigma, ni, &own, mi, 1.0, &mut r, ni,
            )?;
        }
        down(gpu, host, &r)
    }

    /// σ toward `to` of every class's amplitudes `y` over the bases `u`,
    /// both as [`Laid`] lays them, added onto `sigma`.
    #[track_caller]
    fn toward<H>(
        &self,
        to: &Target<'_>,
        laid: &Laid,
        [u, y]: [Part<'_, f64>; 2],
        sigma: &mut impl DeviceSliceMut<f64>,
        host: &mut Option<H>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, inputs) = (self.gpu, &self.inputs);
        let solution = self.state.solution;
        let (class, n) = (to.class, to.dropped);
        // The other class of a pair, none where it has no amplitude.
        let other = |(p, q): (Class, Class)| {
            let from = if p == class { q } else { p };
            let [at_u, at, m, len] = laid.0[index(from)];
            let modes = solution.classes[index(from)].u.len();
            ((p == class || q == class) && len > 0)
                .then(|| (from, part(&u, at_u, modes), part(&y, at, len), m))
        };
        for pair in sigma_it::PAIRS {
            let Some((from, u, y, m)) = other(pair) else {
                continue;
            };
            let factor_len = sigma_it::factor_len(pair, &inputs.space.counts)?;
            let (mut h, mut work) = split_at_mut(work, factor_len);
            let (bases, kept) = if pair.0 == class {
                ((to.v_n, u), (n, m))
            } else {
                ((u, to.v_n), (m, n))
            };
            sigma_it::factor(gpu, pair, inputs, bases, kept, host, &mut h, &mut work)?;
            let ends = (class, from);
            sigma_it::sigma(gpu, ends, inputs, &h, (n, m), &y, sigma, &mut work)?;
        }
        for pair in sigma_ta::PAIRS {
            let Some((_, u, y, m)) = other(pair.classes()) else {
                continue;
            };
            let metric = &solution.metrics[index(pair.classes().0)];
            let (mut s, mut work) = split_at_mut(work, metric.len());
            up(gpu, host, &mut part_mut(&mut s, 0, metric.len()), metric)?;
            let (toward, lower, upper) = if pair.classes().0 == class {
                (Toward::Lower, (&to.v_n, n), (&u, m))
            } else {
                (Toward::Upper, (&u, m), (&to.v_n, n))
            };
            sigma_ta(
                gpu, inputs, pair, toward, &s, lower, upper, &y, sigma, &mut work,
            )?;
        }
        for pair in IA {
            if let Some((from, u, y, _)) = other(pair) {
                let onto = (class, &to.v_n, &mut *sigma);
                sigma_ia::sigma(gpu, inputs, (from, &u, &y), onto, work)?;
            }
        }
        Ok(())
    }
}
