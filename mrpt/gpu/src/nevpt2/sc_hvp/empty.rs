//! Reads the empty perturbers along a direction and scores its partners
//! on them.
//!
//! The sections its items cite are [`super`]'s header's.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, split_at_mut};

use super::{LINE, line_step, rungs, rungs_into};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::sc::NUMERICAL_ZERO;
#[cfg(doc)]
use crate::nevpt2::sc::perturbers;
use crate::nevpt2::sc_adjoint::Report;
use crate::nevpt2::sc_second::{Along, Pass};

/// What one direction's product did with the empty perturbers (the
/// module's "Empty perturbers"), the walk's per-direction report, and the
/// kept ones' rounding bound.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EmptyReport {
    /// Per class in [`Class::ALL`]'s order, the empty perturbers the
    /// direction populated, each given the ray's limit, by its index in
    /// the amplitudes' order.
    pub populated: [Vec<usize>; 8],
    /// The largest N^uu over those, 0 when none.
    pub population: f64,
    /// The direction's population scale: the larger of its largest
    /// |N^uu| over every finished perturber and the largest |N| over
    /// s², `s` its step; 0 when nothing is empty. A perturber is
    /// populated past [`POPULATED`] of it.
    pub scale: f64,
    /// Per partner, in the order given, the weighted defect: max ρ_τ w_t
    /// / S over the empty perturbers both populate, 0 when none do.
    pub defects: Vec<f64>,
    /// The largest [`Rounding`] over the walk's kept perturbers, the same
    /// along every direction (the tables are the point's): none where no
    /// finished class keeps one, and on a ket W does not weigh in a QD
    /// product.
    pub rounding: Option<Rounding>,
}

/// Holds a kept perturber's relative rounding bound on its norm, ρ_t = σ_t
/// / |N_t| (`docs/nevpt2_hessian.md`, "SC", Conditioning; `cpp-final`'s
/// `norm_rounding`).
///
/// Sr's, Si's and Sir's N and H are einsums whose O(1) terms cancel, the
/// device's sums leaving half a unit round-off of them absolute, σ = ε/2;
/// every other finished class's terms do not cancel, σ = 4ε |N|. Sijrs,
/// which has no finish, and a one-function class, whose amplitudes do not
/// read N, take none.
///
/// ```
/// use fb_mrpt::class::Class;
/// use fb_mrpt::nevpt2::sc_hvp::Rounding;
///
/// let si = Rounding::of(Class::Si, 7, 2.9e-11);
/// assert!((si.rho - 0.5 * f64::EPSILON / 2.9e-11).abs() < 1e-20);
/// assert_eq!(Rounding::of(Class::Srs, 0, 2.9e-11).rho, 4.0 * f64::EPSILON);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rounding {
    /// The perturber's class.
    pub class: Class,
    /// Its index in the class's amplitudes' order.
    pub perturber: usize,
    /// Its N_t.
    pub norm: f64,
    /// ρ_t.
    pub rho: f64,
}

impl Rounding {
    /// The bound of `class`'s perturber `perturber` of norm `norm`.
    #[must_use]
    pub fn of(class: Class, perturber: usize, norm: f64) -> Self {
        let rho = match class {
            Class::Sr | Class::Si | Class::Sir => 0.5 * f64::EPSILON / norm.abs(),
            _ => 4.0 * f64::EPSILON,
        };
        Self {
            class,
            perturber,
            norm,
            rho,
        }
    }

    /// The largest over `class`'s kept perturbers in the tables `read`:
    /// none for Sijrs, a one-function class, or nothing kept.
    pub(in crate::nevpt2) fn largest(
        class: Class,
        read: &Report<impl Deref<Target = [f64]>>,
    ) -> Option<Self> {
        if class == Class::Sijrs || read.eta.is_some() {
            return None;
        }
        (read.norm.iter().enumerate())
            .filter(|(_, n)| n.abs() > NUMERICAL_ZERO)
            .map(|(t, &n)| Self::of(class, t, n))
            .fold(None, |m, r| Self::larger(m, Some(r)))
    }

    /// The larger ρ of `a` and `b`, the first on a tie.
    pub(in crate::nevpt2) fn larger(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(x), Some(y)) => Some(if y.rho > x.rho { y } else { x }),
            (x, y) => x.or(y),
        }
    }
}

/// Sets the fraction of a direction's population scale ([`EmptyReport`])
/// above which an empty perturber's N^uu counts as populated by the
/// direction.
///
/// It lies between the round-off a direction that keeps the symmetry
/// leaves on it and the smallest real population (`cpp-final`'s
/// `kEmptyPopulationFloor`).
pub const POPULATED: f64 = 1e-10;

/// A pair is refused past this weighted defect (`docs/nevpt2_hessian.md`,
/// "SC").
pub(in crate::nevpt2) const DEFECT: f64 = 1e-6;

/// One finished class's reads along a line: the base point's, each rung's
/// in [`LINE`]'s order (+ then −), and the step. Its rows are `B`'s, as
/// [`Report`]'s.
pub(in crate::nevpt2) struct Line<B = Vec<f64>> {
    pub(in crate::nevpt2) base: Report<B>,
    pub(in crate::nevpt2) rungs: Vec<Report<B>>,
    pub(in crate::nevpt2) step: f64,
}

impl<B: Deref<Target = [f64]>> Line<B> {
    /// Whether perturber `t` is one the energy's guard drops: |N| ≤ 1e-14,
    /// never a one-function class's.
    pub(in crate::nevpt2) fn guarded(&self, t: usize) -> bool {
        self.base.eta.is_none() && self.base.norm[t].abs() <= NUMERICAL_ZERO
    }

    /// η at perturber `t` where it is kept: its H / N, or a one-function
    /// class's ⟨X, Y⟩ / S.
    pub(in crate::nevpt2) fn eta(&self, t: usize) -> f64 {
        match self.base.eta {
            Some((xy, s)) => xy / s,
            None => self.base.h[t] / self.base.norm[t],
        }
    }

    /// The second derivatives along the line, (N's, H's), every perturber.
    #[expect(
        clippy::disallowed_macros,
        reason = "a table a perturber, as the reverse's own finish"
    )]
    pub(in crate::nevpt2) fn second(&self) -> (Vec<f64>, Vec<f64>) {
        let count = self.base.norm.len();
        let (mut n, mut h) = (vec![0.0; count], vec![0.0; count]);
        self.second_into((&mut n, &mut h));
        (n, h)
    }

    /// [`Line::second`] into the rows `(n, h)`.
    #[debug_requires(
        n.len() == self.base.norm.len() && h.len() == self.base.h.len(),
        "each row is a perturber's table"
    )]
    pub(in crate::nevpt2) fn second_into(&self, (n, h): (&mut [f64], &mut [f64])) {
        second_into(&self.base.norm, &self.rungs, |r| &r.norm[..], self.step, n);
        second_into(&self.base.h, &self.rungs, |r| &r.h[..], self.step, h);
    }
}

/// The seven-point second difference over a line's reads into `out`,
/// `(Σ_k w_k (A(k s) + A(−k s)) − 490 A(0)) / 180 s²`, `w = (270, −27,
/// 2)`, exact for A a polynomial of degree at most seven, so for N and H
/// (the module's "Empty perturbers").
#[debug_requires(out.len() == at.len(), "out is the base row's length")]
#[debug_requires(eq!(rungs.len(), 2 * LINE.len()), "a read a rung")]
fn second_into<B>(
    at: &[f64],
    rungs: &[Report<B>],
    of: impl Fn(&Report<B>) -> &[f64],
    s: f64,
    out: &mut [f64],
) {
    const W: [f64; 3] = [270.0, -27.0, 2.0];
    for (o, x) in out.iter_mut().zip(at) {
        *o = -490.0 * x;
    }
    for (k, w) in W.iter().enumerate() {
        for r in &rungs[2 * k..2 * k + 2] {
            for (o, x) in out.iter_mut().zip(of(r)) {
                *o += w * x;
            }
        }
    }
    let scale = 180.0 * s * s;
    out.iter_mut().for_each(|o| *o /= scale);
}

/// One empty perturber's second tables along a pair (u, v): N^ww and H^ww
/// for w = u, v, and the cross N^uv and H^uv.
#[derive(Clone, Copy)]
pub(in crate::nevpt2) struct Pair {
    pub(in crate::nevpt2) nuu: f64,
    pub(in crate::nevpt2) huu: f64,
    pub(in crate::nevpt2) nvv: f64,
    pub(in crate::nevpt2) hvv: f64,
    pub(in crate::nevpt2) nuv: f64,
    pub(in crate::nevpt2) huv: f64,
}

impl Pair {
    /// ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η| at unit populations,
    /// c = N^uv / √(N^uu N^vv), κ = H^uv / √(N^uu N^vv), η_w = H^ww / N^ww
    /// and η their mean: zero exactly when H is proportional to N on the
    /// pair, and the same under a rescaling of either direction.
    pub(in crate::nevpt2) fn defect(&self, delta: f64) -> f64 {
        let root = (self.nuu * self.nvv).sqrt();
        let (eta_u, eta_v) = (self.huu / self.nuu, self.hvv / self.nvv);
        let eta = 0.5 * (eta_u + eta_v);
        let off = (self.huv / root - self.nuv / root * eta).abs();
        (eta_u - eta_v).abs().max(2.0 * off) / (delta + eta).abs()
    }
}

/// The largest |N| over `lines`' base reads.
fn largest_norm<L: Deref<Target = [f64]>>(lines: &[(Class, Line<L>)]) -> f64 {
    lines
        .iter()
        .flat_map(|(_, l)| l.base.norm.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// A direction's population scale ([`EmptyReport::scale`]) over `lines`
/// at the step `s`, its second tables of N `n`.
pub(in crate::nevpt2) fn population_scale(lines: &[(Class, Line)], n: &[Vec<f64>], s: f64) -> f64 {
    n.iter()
        .flatten()
        .fold(largest_norm(lines) / (s * s), |m, x| m.max(x.abs()))
}

/// A direction's second tables of N and H over the finished classes'
/// `lines`, a row a line, and its population scale
/// ([`EmptyReport::scale`]). The lines' rows are `L`'s and the tables'
/// `R`'s.
pub(in crate::nevpt2) struct Seconds<'t, L = Vec<f64>, R = Vec<f64>> {
    pub(in crate::nevpt2) lines: &'t [(Class, Line<L>)],
    pub(in crate::nevpt2) n: &'t [R],
    pub(in crate::nevpt2) h: &'t [R],
    pub(in crate::nevpt2) scale: f64,
}

/// The empty perturbers of the finished classes' `lines` along `direction`
/// (the module's "Empty perturbers"): the population, each partner's
/// score and refusal, then the ray's limit's six shifted passes of each
/// class with a populated one, onto `pass`'s bars and Λ. `pass` is the
/// walk's at any class: its class is left the last line's with a populated
/// perturber.
#[expect(
    clippy::disallowed_macros,
    reason = "a defect a partner, as the reverse's own finish"
)]
#[track_caller]
pub(super) fn empties<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    direction: &Along<'_, '_, D>,
    partners: &[(&MoBlocks<D>, &EnergyInputs<'_>)],
    lines: &[(Class, Line)],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<EmptyReport>
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut report = EmptyReport {
        defects: vec![0.0; partners.len()],
        ..EmptyReport::default()
    };
    let any = lines
        .iter()
        .any(|(_, l)| (0..l.base.norm.len()).any(|t| l.guarded(t)));
    let Some(s_u) = lines.first().map(|(_, l)| l.step) else {
        return Ok(report);
    };
    if !any {
        return Ok(report);
    }
    let (n_u, h_u): (Vec<Vec<f64>>, Vec<Vec<f64>>) = lines.iter().map(|(_, l)| l.second()).unzip();
    report.scale = population_scale(lines, &n_u, s_u);
    let of = Seconds {
        lines,
        n: &n_u,
        h: &h_u,
        scale: report.scale,
    };
    let mut eta = populated_etas(&of, &mut report);
    if report.population == 0.0 {
        return Ok(report);
    }
    let defects = &mut report.defects;
    partners_scored(pass, direction, partners, &of, &mut eta, defects, scratch)?;
    rays_limit(pass, direction, lines, &eta, s_u, scratch)?;
    Ok(report)
}

/// η's sum and count on each perturber of `of`'s lines the direction
/// populates, its own H^uu / N^uu and 1, zeros elsewhere; `report` takes
/// each one's index and the largest population.
#[expect(
    clippy::disallowed_macros,
    reason = "a sum and a count a perturber, as the reverse's own finish"
)]
fn populated_etas(of: &Seconds<'_>, report: &mut EmptyReport) -> Vec<Vec<(f64, f64)>> {
    let (lines, n_u, h_u) = (of.lines, of.n, of.h);
    let populated = |k: usize, t: usize, n: &[Vec<f64>], scale: f64| {
        lines[k].1.guarded(t) && n[k][t] > POPULATED * scale
    };
    // η's sum and count on each populated perturber: u's, then each
    // partner's that populates it too.
    let mut eta: Vec<Vec<(f64, f64)>> = lines
        .iter()
        .map(|(_, l)| vec![(0.0, 0.0); l.base.norm.len()])
        .collect();
    for (k, (class, l)) in lines.iter().enumerate() {
        let at = Class::ALL.iter().position(|c| c == class).unwrap_or(0);
        for t in 0..l.base.norm.len() {
            if populated(k, t, n_u, report.scale) {
                report.populated[at].push(t);
                report.population = report.population.max(n_u[k][t]);
                eta[k][t] = (h_u[k][t] / n_u[k][t], 1.0);
            }
        }
    }
    eta
}

/// Each of `partners`' score against `direction` on the perturbers both
/// populate, its largest weighted defect into its entry of `defects` and
/// its η_v added onto `eta`'s sum and count: the mean η over u and every
/// partner that populates the perturber.
///
/// # Errors
/// `Numerical` naming every partner, class, perturber and ρ_τ whose
/// weighted defect is past [`DEFECT`]; [`partner_scores`]'.
#[track_caller]
fn partners_scored<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    direction: &Along<'_, '_, D>,
    partners: &[(&MoBlocks<D>, &EnergyInputs<'_>)],
    of: &Seconds<'_>,
    eta: &mut [Vec<(f64, f64)>],
    defects: &mut [f64],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut refused = Vec::new();
    for (j, &(blocks, inputs)) in partners.iter().enumerate() {
        let v = Along { blocks, inputs };
        let Some(scores) = partner_scores(pass, direction, &v, of, scratch)? else {
            continue;
        };
        for (((class, _), eta), scores) in of.lines.iter().zip(&mut *eta).zip(&scores) {
            for (t, (e, score)) in eta.iter_mut().zip(scores).enumerate() {
                let Some(score) = score else { continue };
                let (rho, weighted) = (score.rho, score.weighted);
                defects[j] = defects[j].max(weighted);
                if weighted > DEFECT {
                    refused.push(format!(
                        "partner {j}, {class:?} perturber {t}: rho_tau {rho:.3e}, weighted \
                         {weighted:.3e}"
                    ));
                }
                *e = (e.0 + score.eta_v, e.1 + 1.0);
            }
        }
    }
    if !refused.is_empty() {
        return Err(Error::numerical(format!(
            "nevpt2 SC Hessian-vector product: {} empty perturber(s) (|N| <= 1e-14) the \
             direction and a partner both populate have H not proportional to N on the pair, \
             their weighted defect past {DEFECT:e}; the energy has no Hessian on those pairs: \
             {}",
            refused.len(),
            refused.join("; ")
        )));
    }
    Ok(())
}

/// The ray's limit of each of `lines`' classes with a populated perturber,
/// by `eta`'s sums and counts: P̄ = 2T̄ + ΔT̄², Q̄ = T̄², T̄ = −1 / (Δ + η),
/// at fixed multipliers along `direction` at the step `s_u`. It sets
/// `pass`'s class to each such line's in turn.
#[expect(
    clippy::disallowed_macros,
    reason = "the multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
fn rays_limit<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    direction: &Along<'_, '_, D>,
    lines: &[(Class, Line)],
    eta: &[Vec<(f64, f64)>],
    s_u: f64,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    for (k, (class, l)) in lines.iter().enumerate() {
        let count = l.base.norm.len();
        let (mut p, mut q) = (vec![0.0; count], vec![0.0; count]);
        let mut any = false;
        for t in 0..count {
            let (sum, n) = eta[k][t];
            if n == 0.0 {
                continue;
            }
            let delta = l.base.delta[t];
            let tbar = -1.0 / (delta + sum / n);
            p[t] = 2.0 * tbar + delta * tbar * tbar;
            q[t] = tbar * tbar;
            any = true;
        }
        if any {
            pass.class = *class;
            rungs(pass, direction, s_u, Some((&p, &q, (0.0, 0.0))), scratch)?;
        }
    }
    Ok(())
}

/// One partner's score on an empty perturber the direction and it both
/// populate (the module's "Empty perturbers", Partners).
#[derive(Clone, Copy)]
pub(in crate::nevpt2) struct Score {
    /// ρ_τ at unit populations.
    pub(in crate::nevpt2) rho: f64,
    /// ρ_τ weighted by the perturber's share of the pair's Hessian over S.
    pub(in crate::nevpt2) weighted: f64,
    /// The partner's own η_v = H^vv / N^vv.
    pub(in crate::nevpt2) eta_v: f64,
}

/// Partner `v`'s score against the direction `u` over the finished classes'
/// lines at `pass`'s point (the module's "Empty perturbers", Partners): its
/// second tables and (u + v)'s, by six zero-multiplier passes of each class
/// along each, and per class and perturber its [`Score`] where both
/// populate it, `None` elsewhere; `None` for a partner that does not move
/// the walk's inputs. `of` is the direction's second tables and its
/// population scale; `pass`'s class is unread. [`partner_scores_into`]
/// over rows of its own.
#[expect(
    clippy::disallowed_macros,
    reason = "the tables and the scores, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
pub(in crate::nevpt2) fn partner_scores<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    u: &Along<'_, '_, D>,
    v: &Along<'_, '_, D>,
    of: &Seconds<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Option<Vec<Vec<Option<Score>>>>>
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let row = |n: usize| vec![0.0; n];
    let counts_of: Vec<usize> = of.lines.iter().map(|(_, l)| l.base.norm.len()).collect();
    let mut tables: Vec<[Vec<f64>; 4]> = counts_of
        .iter()
        .map(|&c| std::array::from_fn(|_| row(c)))
        .collect();
    let mut scores: Vec<[Vec<f64>; 5]> = counts_of
        .iter()
        .map(|&c| std::array::from_fn(|_| row(c)))
        .collect();
    let most = counts_of.iter().copied().max().unwrap_or(0);
    let mut rung: Vec<Report> = (0..2 * LINE.len())
        .map(|_| Report {
            norm: row(most),
            h: row(most),
            delta: row(most),
            eta: None,
        })
        .collect();
    let n_u: Vec<&[f64]> = of.n.iter().map(Vec::as_slice).collect();
    let h_u: Vec<&[f64]> = of.h.iter().map(Vec::as_slice).collect();
    let moved = partner_scores_into(
        pass.gpu,
        pass.counts,
        (pass.blocks, pass.inputs),
        ((u.blocks, u.inputs), (v.blocks, v.inputs)),
        pass.batch,
        (of.lines, &n_u, &h_u, of.scale),
        (&mut tables, &mut scores, &mut rung),
        pass.bars,
        (&mut *pass.lambda, pass.frozen),
        pass.host,
        scratch,
    )?;
    Ok(moved.then(|| {
        scores
            .iter()
            .map(|[both, rho, weighted, _, eta_v]| {
                (0..both.len())
                    .map(|t| {
                        (both[t] != 0.0).then(|| Score {
                            rho: rho[t],
                            weighted: weighted[t],
                            eta_v: eta_v[t],
                        })
                    })
                    .collect()
            })
            .collect()
    }))
}

/// [`partner_scores`] over the caller's rows, each class's perturbers long
/// ([`perturbers`]), one set a line: `tables`, partner v's second tables
/// N^vv and H^vv and (u + v)'s; `scores`, where both populate a perturber
/// 1, its [`Score`]'s ρ_τ and weighted ρ_τ, the pair's mean η, ½ (η_u +
/// η_v), and η_v, else 0 and
/// the rest unspecified; and `rung`, each rung's reads, [`LINE`]'s order,
/// rows of the longest class's at least. It returns whether the partner
/// moves the walk's inputs, the rows unwritten where it does not.
///
/// # Errors
/// `InvalidConfig` for rows not one set a line, a row of `tables` or
/// `scores` not its class's perturbers, or `rung` not a read a rung of the
/// longest class's at least; then [`partner_scores`]'.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn partner_scores_into<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: Deref<Target = [f64]>,
    B: DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (direction, v): (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    batch: Batch,
    (lines, n_u, h_u, scale): (&[(Class, Line<L>)], &[&[f64]], &[&[f64]], f64),
    (tables, scores, rung): (&mut [[B; 4]], &mut [[B; 5]], &mut [Report<B>]),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<bool> {
    let most = lines
        .iter()
        .map(|(_, l)| l.base.norm.len())
        .max()
        .unwrap_or(0);
    let fits = tables.len() == lines.len()
        && scores.len() == lines.len()
        && rung.len() == 2 * LINE.len()
        && lines
            .iter()
            .zip(tables.iter())
            .zip(scores.iter())
            .all(|(((_, l), t), s)| {
                let count = l.base.norm.len();
                t.iter().all(|r| r.len() == count) && s.iter().all(|r| r.len() == count)
            })
        && rung
            .iter()
            .all(|r| r.norm.len() >= most && r.h.len() >= most && r.delta.len() >= most);
    if !fits {
        return Err(Error::config(format!(
            "nevpt2 SC partner score: {} lines take as many sets of tables and scores, each \
             row its class's perturbers, and {} rung reads of {most} doubles at least; given {} \
             and {} sets and {} rung reads",
            lines.len(),
            2 * LINE.len(),
            tables.len(),
            scores.len(),
            rung.len()
        )));
    }
    let Some((first, s_u)) = lines.first().map(|(class, l)| (*class, l.step)) else {
        return Ok(false);
    };
    let s_v = {
        let (_, mut work) = split_at_mut(scratch, 0);
        line_step(gpu, point, v, false, host, &mut work)?
    };
    let Some(s_v) = s_v else { return Ok(false) };
    let s_uv = s_u.min(s_v) / 2.0;
    let mut pass = Pass {
        gpu,
        class: first,
        counts,
        blocks: point.0,
        inputs: point.1,
        batch,
        bars,
        lambda,
        frozen,
        host,
    };
    let pair = [
        Along {
            blocks: direction.0,
            inputs: direction.1,
        },
        Along {
            blocks: v.0,
            inputs: v.1,
        },
    ];
    pair_tables(&mut pass, &pair, lines, [s_v, s_uv], tables, rung, scratch)?;
    let of = Seconds {
        lines,
        n: n_u,
        h: h_u,
        scale,
    };
    pair_scores(&of, s_v, tables, scores);
    Ok(true)
}

/// Partner v's second tables and (u + v)'s into `tables` over `pair`, (u,
/// v), by zero-multiplier passes of each of `lines`' classes at `steps`,
/// v's and (u + v)'s, their reads in `rung`: N^uv = (N^(u+v)(u+v) − N^uu −
/// N^vv) / 2, H^uv likewise. `pass`'s class is unread.
#[track_caller]
fn pair_tables<D, P, M, H, L, B>(
    pass: &mut Pass<'_, '_, '_, P, M, H>,
    pair: &[Along<'_, '_, D>; 2],
    lines: &[(Class, Line<L>)],
    steps: [f64; 2],
    tables: &mut [[B; 4]],
    rung: &mut [Report<B>],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    D: DeviceSlice<f64>,
    P: DeviceSlice<f64>,
    M: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: Deref<Target = [f64]>,
    B: DerefMut<Target = [f64]>,
{
    let [direction, v] = pair.each_ref().map(|a| (a.blocks, a.inputs));
    let [s_v, s_uv] = steps;
    for ((class, l), [n_v, h_v, n_x, h_x]) in lines.iter().zip(tables.iter_mut()) {
        let count = l.base.norm.len();
        for (along, s, n, h) in [
            (&[(v, 1.0)][..], s_v, n_v, h_v),
            (&[(direction, 1.0), (v, 1.0)][..], s_uv, n_x, h_x),
        ] {
            let mut reads: Vec<Report<&mut [f64]>> = rung
                .iter_mut()
                .map(|r| Report {
                    norm: &mut r.norm[..count],
                    h: &mut r.h[..count],
                    delta: &mut r.delta[..count],
                    eta: None,
                })
                .collect();
            rungs_into(
                pass.gpu,
                *class,
                pass.counts,
                (pass.blocks, pass.inputs),
                along,
                (pass.batch, s),
                None,
                (&mut reads, (&mut [][..], &mut [][..])),
                pass.bars,
                (&mut *pass.lambda, pass.frozen),
                pass.host,
                scratch,
            )?;
            second_into(&l.base.norm, &reads, |r| &r.norm[..], s, &mut n[..]);
            second_into(&l.base.h, &reads, |r| &r.h[..], s, &mut h[..]);
        }
    }
    Ok(())
}

/// The pair's scores into `scores` ([`partner_scores_into`]'s) from partner
/// v's `tables` at its step `s_v` against the direction's `of`.
fn pair_scores<L, B>(
    of: &Seconds<'_, L, &[f64]>,
    s_v: f64,
    tables: &[[B; 4]],
    scores: &mut [[B; 5]],
) where
    L: Deref<Target = [f64]>,
    B: DerefMut<Target = [f64]>,
{
    let (lines, n_u, h_u, scale) = (of.lines, of.n, of.h, of.scale);
    let populated = |k: usize, t: usize, n: &[f64], scale: f64| {
        lines[k].1.guarded(t) && n[t] > POPULATED * scale
    };
    let n_v: Vec<&[f64]> = tables.iter().map(|t| &t[0][..]).collect();
    let scale_v = n_v
        .iter()
        .copied()
        .flatten()
        .fold(largest_norm(lines) / (s_v * s_v), |m, x| m.max(x.abs()));
    let pair = |k: usize, t: usize| {
        let [n_v, h_v, n_x, h_x] = &tables[k];
        Pair {
            nuu: n_u[k][t],
            huu: h_u[k][t],
            nvv: n_v[t],
            hvv: h_v[t],
            nuv: 0.5 * (n_x[t] - n_u[k][t] - n_v[t]),
            huv: 0.5 * (h_x[t] - h_u[k][t] - h_v[t]),
        }
    };
    let both = |k: usize, t: usize| {
        populated(k, t, n_u[k], scale) && populated(k, t, &tables[k][0], scale_v)
    };
    // S: the largest share √|N^uu N^vv| / |Δ + η| over every finished
    // perturber, η its own, or an empty one's mean.
    let mut share_scale = 0.0_f64;
    for (k, (_, l)) in lines.iter().enumerate() {
        for t in 0..l.base.norm.len() {
            let p = pair(k, t);
            let eta = if !l.guarded(t) {
                l.eta(t)
            } else if both(k, t) {
                0.5 * (p.huu / p.nuu + p.hvv / p.nvv)
            } else {
                continue;
            };
            share_scale =
                share_scale.max((p.nuu * p.nvv).abs().sqrt() / (l.base.delta[t] + eta).abs());
        }
    }
    for (k, ((_, l), [flag, rho_at, weighted_at, eta_at, eta_v_at])) in
        lines.iter().zip(scores.iter_mut()).enumerate()
    {
        for t in 0..l.base.norm.len() {
            if !both(k, t) {
                flag[t] = 0.0;
                continue;
            }
            let p = pair(k, t);
            let delta = l.base.delta[t];
            let mean = 0.5 * (p.huu / p.nuu + p.hvv / p.nvv);
            let rho = p.defect(delta);
            flag[t] = 1.0;
            rho_at[t] = rho;
            weighted_at[t] = rho * (p.nuu * p.nvv).sqrt() / (delta + mean).abs() / share_scale;
            eta_at[t] = mean;
            eta_v_at[t] = p.hvv / p.nvv;
        }
    }
}
