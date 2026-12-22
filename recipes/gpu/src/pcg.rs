//! A preconditioned conjugate gradient over a block of right-hand sides on
//! gpu0, every column in lockstep: the CPHF's solver (`docs/hessian.md`,
//! "The solver"). A port of `cpp-final:src/recipes/pcg` as
//! `cpp-final:src/response/cphf` drives it: from zero, the preconditioner a
//! diagonal on the device, and a direction with `p·Ap ≤ 0` an error.
//!
//! It solves `A X = B` for the columns of B, each by its own recurrence,
//! `A` symmetric positive definite and known only as the caller's
//! operator, `M` a diagonal. From `x = 0`, `r = b`, `p = s = M r`, a sweep:
//!
//! 1. applies `A` once, to the directions of the **active** columns, those
//!    whose `‖r‖` is above the tolerance, gathered side by side, and reads
//!    their `p·Ap`;
//! 2. steps each: `α = r·s / p·Ap`, `x += α p`, `r −= α Ap`;
//! 3. applies `M` to their residuals, gathered the same way, reads `‖r‖`
//!    and `r·s`, and sets `p = s + β p`, `β = r·s / (r·s)_old`, for each
//!    column another sweep can read.
//!
//! A column below the tolerance is never read or written again, so its X
//! is what it was when it stopped. At the end one more product over every
//! column gives the true residuals `‖A x − b‖`, which the recurrence's
//! `r` drifts from in rounding.
//!
//! **fp32 sweeps, then fp64 from a restart.** When the caller allows
//! them, the sweeps' products are asked of the operator in fp32 while
//! some column's `‖r‖` is above `ρ ‖b‖`, `ρ = 1e-7`, for at most
//! half the sweeps allowed.
//! An fp32 product is not A's: its error, a few `ε_f32` of it, enters
//! the recurrence's `r` as drift, so `r` no longer tracks `b − A x`
//! below about that error. At the first sweep past the fp32 phase the
//! recurrence restarts from the x it has, every column, with one fp64
//! product: `r = b − A x`, `p = s = M r`. Every later product is fp64,
//! the true residuals' too, so what the solve stops on and returns is the
//! fp64 recurrence's, whose drift is from the restart alone. Without
//! them every product is fp64 and the solve is the one above. A bound
//! early or late costs sweeps, never the stopping rule. The policy is
//! the solve's alone ([`Solver::solve`], the one entry): its callers say
//! whether their operator's fp32 product may be asked, and read back how
//! many were.
//!
//! **Two turns a sweep.** The host decides twice a sweep, on `p·Ap` (the
//! step) and on `‖r‖` and `r·s` (the stop and the next direction); each
//! decision reads its turn's scalars through one download after the turn's
//! last enqueue (`turn_read!`, `docs/gpu_layer.md`, "The runtime"), and
//! enqueues nothing before it has read them. The dots are one batched
//! GEMM each, and every `x`, `r` and `p` update a one-column GEMM against
//! a device `1.0`: every scalar a BLAS call takes is a host value.
//!
//! **Deflation** ([`Solver::solve_grouped`] over [`Pcg::deflating`]'s
//! layout; Saad, Yeung, Erhel and Guyomarc'h, SIAM J. Sci. Comput. 21,
//! 1909 (2000)). Given for each group m vectors W and their images AW
//! under its A, the solve starts from `x = W E⁻¹ Wᵀ b`, `E = WᵀAW`, so
//! `r = b − AW E⁻¹ Wᵀ b` is orthogonal to W, and makes every direction
//! A-orthogonal to W, `p = s + β p − W E⁻¹ (AW)ᵀ s`: the recurrence then
//! runs on A restricted to W's A-orthogonal complement, and converges at
//! that part's condition, without the spectrum W spans. α, β, the stop
//! and the true residuals are the plain solve's; each group's `E⁻¹` is
//! one read of E and a host Cholesky at the start (E not positive
//! definite is a `Divergence`), and each direction three small device
//! gemms more, no product and no read. The caller computes AW: A's m
//! products a group, once for as many solves as the space serves.
//!
//! **Harvest** ([`Deflation::Harvest`]; eigCG, Stathopoulos and
//! Orginos, SIAM J. Sci. Comput. 32, 439 (2010)). A plain grouped solve
//! can gather the W a later one deflates by, from the first column of
//! each group, with no product. Its vectors `v_k = s_k / √(r_k·s_k)`
//! satisfy `Vᵀ A V = T`, the Lanczos tridiagonal of its α and β with
//! off-diagonals `−√β_k / α_k`, and `Vᵀ M⁻¹ V = I`, so `T y = θ y` gives
//! `u = V y` with `M A u ≈ θ u`. The window holds at most `3 m` vectors;
//! full, it restarts on the m smallest Ritz vectors of T and the m of T
//! without its newest vector, orthonormalized (at most 2m kept, a
//! direction under 1e-10 after the others dropped), V ← V Q and
//! T ← Qᵀ T Q, the next vector coupled to the kept ones by the old
//! newest vector's row of Q. At the end the m smallest Ritz vectors of
//! the window are the group's W; a group with no column, or a window
//! under m vectors, harvests none, and the counts say so.
//!
//! **Flexible** ([`Solver::solve_flexible`] over [`Pcg::flexible`]'s
//! layout; Notay, SIAM J. Sci. Comput. 22, 1444 (2000)). An outer
//! recurrence on the exact operator whose preconditioner is itself a
//! solve: a lockstep PCG from zero on an inner operator the caller
//! gives, an approximation of A that is cheaper (fp32, or screened),
//! under the caller's diagonal, as above. A preconditioner that changes from
//! sweep to sweep breaks the residuals' M-orthogonality the plain β
//! rests on, so the outer takes Polak-Ribière's, `β = (r − r_old)·s /
//! (r·s)_old`, which keeps the local one. From `x = 0`, `r = b`, `p = s`,
//! `s` the inner's solution of `Ã s = r`, a sweep applies A once to the
//! active columns' p, steps `x += α p`, `r −= α Ap` with `α = r·s / p·Ap`,
//! drops a column whose `‖r‖` is at or under the tolerance, and asks the
//! inner for each column still going. The inner solves `r / ‖r‖`, each
//! column stopped once its own `‖r‖` is at or under the caller's
//! fraction of it (1e-2 in `experimental/optimize_nuclear_hessian`), in the precision the
//! caller asks, with no closing product. The scale of `s` is no matter:
//! α, β and the steps are the same for any positive multiple of it. One
//! closing product by A over every column gives the true residuals. The
//! sweeps, and each level's product-columns by precision, are returned
//! ([`FlexibleCounts`]). The outer converges to the tolerance whatever
//! the inner's operator lacks, as long as each `s` is a fair step: the
//! inner alone stops at its own operator's solution.
//!
//! **Its vectors are the caller's step scratch**, laid out by [`Pcg::new`]
//! in `mem_budget` and again in the body: on gpu0, `r` and `p`, `n × k` each,
//! the operator's gathered input and its output, `n × k` each at most, the
//! `2k` scalars and the `1.0`; pinned, the scalars' host end and the
//! `1.0`'s. A lease's spans are carved once a body, so the body carves them
//! once ([`Pcg::carve`]) and the [`Solver`] it gets solves as many blocks
//! of at most `k` columns as the caller has, one after another, in them.
//! A flexible solve's outer vectors, `r`, `p`, `r_old`, `s` and the
//! inner's right-hand side, are `5 n k` more ([`Pcg::flexible`]); the
//! inner runs in the plain solve's.

#![forbid(unsafe_code)]

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
    wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::LinearOperator;

/// The GPU the solver runs on: the privileged one.
const GPU0: usize = 0;

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the left: `diag(x) A`.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;

/// The bound ρ of the module's "fp32 sweeps", where a solve allows them:
/// fp32 products while some column's `‖r‖` is above `ρ ‖b‖` and the
/// tolerance. Under the CPHF's tolerance over a right-hand side's norm,
/// so its fp32 phase ends on the tolerance, the cheapest switch
/// (`docs/measured/hessian.md`, "fp32 early sweeps").
const FP32_UNTIL: f64 = 1e-7;

/// A lockstep solve's tenants of the caller's scratch, for blocks of at
/// most `k` columns of order `n`: the one layout `mem_budget` declares and
/// the body carves.
pub struct Pcg {
    n: usize,
    k: usize,
    r: Span<f64>,
    p: Span<f64>,
    gathered: Span<f64>,
    product: Span<f64>,
    scalars: Span<f64>,
    one: Span<f64>,
    h_scalars: Span<f64>,
    h_one: Span<f64>,
    /// A deflated grouped solve's tenants ([`Pcg::deflating`]).
    deflation: Option<DeflationSpans>,
    /// A flexible solve's tenants ([`Pcg::flexible`]).
    flexible: Option<flexible::Spans>,
}

/// The tenants of a deflation over `m` vectors a group, `groups` groups:
/// each group's `(WᵀAW)⁻¹` on the device and its host end, two
/// m-vectors, and a harvest's windows of `WINDOW m` vectors a group and
/// its restart's `2 m`.
struct DeflationSpans {
    m: usize,
    groups: usize,
    inverse: Span<f64>,
    t: Span<f64>,
    h_inverse: Span<f64>,
    window: Span<f64>,
    restart: Span<f64>,
}

/// [`DeflationSpans`] carved.
struct Deflated<'a> {
    m: usize,
    groups: usize,
    inverse: DeviceScratch<'a, f64>,
    t: DeviceScratch<'a, f64>,
    /// The host end, home between turns; `None` once a read has failed.
    h: Option<PinnedScratch<'a, f64>>,
    window: DeviceScratch<'a, f64>,
    restart: DeviceScratch<'a, f64>,
}

/// A harvest's window, in vectors, over the m it keeps: a restart keeps
/// `2 m` of `WINDOW m` (the module's "Harvest").
const WINDOW: usize = 3;

/// What a deflated grouped solve does with its layout's tenants
/// ([`Solver::solve_grouped`], the module's "Deflation" and "Harvest").
pub enum Deflation<'s, 'p> {
    /// Harvest each group's m smallest Ritz vectors of `M A`, from the
    /// group's first column, into group g's `n m` at `g n m` of the slice,
    /// and how many it wrote into the group's place of the counts: m, or 0
    /// for a group with no column or a window of fewer than m vectors,
    /// whose place is left as it was.
    Harvest(&'s mut PartMut<'p, f64>, &'s mut [usize]),
    /// Deflate by W and AW, every group's m vectors at `g n m` of each.
    By(&'s Part<'p, f64>, &'s Part<'p, f64>),
}

/// The solve's tenants carved from a lease for one body
/// ([`Pcg::carve`]): it solves block after block in them.
pub struct Solver<'a> {
    n: usize,
    k: usize,
    r: DeviceScratch<'a, f64>,
    p: DeviceScratch<'a, f64>,
    gathered: DeviceScratch<'a, f64>,
    product: DeviceScratch<'a, f64>,
    scalars: DeviceScratch<'a, f64>,
    one: DeviceScratch<'a, f64>,
    /// The scalars' host end, home between turns; `None` once a read has
    /// failed, which ends the solver.
    h: Option<PinnedScratch<'a, f64>>,
    /// The `1.0`'s host end, likewise.
    h_one: Option<PinnedScratch<'a, f64>>,
    deflation: Option<Deflated<'a>>,
    flexible: Option<flexible::Carved<'a>>,
}

impl Pcg {
    /// The solve's tenants, after what `device` and `pinned` already hold:
    /// `4 n k + 2 k + 1` doubles of gpu0's device scratch and `2 k + 1` of
    /// its pinned.
    #[requires(fits_i32!(n.checked_mul(k)), "a block of k columns of order n fits a 32-bit index")]
    #[debug_requires(le!(1, n) && le!(1, k), "a column, and an unknown")]
    pub fn new(device: &mut Layout, pinned: &mut Layout, n: usize, k: usize) -> Pcg {
        Pcg {
            n,
            k,
            r: device.span(n * k),
            p: device.span(n * k),
            gathered: device.span(n * k),
            product: device.span(n * k),
            scalars: device.span(2 * k),
            one: device.span(1),
            h_scalars: pinned.span(2 * k),
            h_one: pinned.span(1),
            deflation: None,
            flexible: None,
        }
    }

    /// These tenants and a deflation's for [`Solver::solve_grouped`]
    /// over `m` vectors a group and `groups` groups, after what `device`
    /// and `pinned` already hold: `m² max(groups, 6) + 2 m + n m (3 groups
    /// + 2)` doubles of gpu0's device scratch and `m² max(groups, 6)` of
    /// its pinned (the module's "Deflation" and "Harvest").
    #[requires(
        fits_i32!(self.n.checked_mul(WINDOW * m)),
        "a group's window of n × 3m vectors fits a 32-bit index"
    )]
    #[debug_requires(le!(1, m) && le!(1, groups), "a vector, and a group")]
    #[must_use]
    pub fn deflating(
        mut self,
        device: &mut Layout,
        pinned: &mut Layout,
        m: usize,
        groups: usize,
    ) -> Pcg {
        self.deflation = Some(DeflationSpans {
            m,
            groups,
            inverse: device.span(m * m * groups.max(2 * WINDOW)),
            t: device.span(2 * m),
            h_inverse: pinned.span(m * m * groups.max(2 * WINDOW)),
            window: device.span(self.n * WINDOW * m * groups),
            restart: device.span(self.n * 2 * m),
        });
        self
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Solver<'a> {
        Solver {
            n: self.n,
            k: self.k,
            r: scratch.device(GPU0, self.r),
            p: scratch.device(GPU0, self.p),
            gathered: scratch.device(GPU0, self.gathered),
            product: scratch.device(GPU0, self.product),
            scalars: scratch.device(GPU0, self.scalars),
            one: scratch.device(GPU0, self.one),
            h: Some(scratch.pinned(GPU0, self.h_scalars)),
            h_one: Some(scratch.pinned(GPU0, self.h_one)),
            deflation: self.deflation.map(|d| Deflated {
                m: d.m,
                groups: d.groups,
                inverse: scratch.device(GPU0, d.inverse),
                t: scratch.device(GPU0, d.t),
                h: Some(scratch.pinned(GPU0, d.h_inverse)),
                window: scratch.device(GPU0, d.window),
                restart: scratch.device(GPU0, d.restart),
            }),
            flexible: self.flexible.map(|f| f.carve(scratch)),
        }
    }
}

impl Solver<'_> {
    /// X from zero for the `k` columns of `b` into `x`, each `n` long and
    /// one after another, `k` at most the layout's, the preconditioner
    /// `diag(diagonal)`, until every column's `‖r‖` is at or below
    /// `tolerance`; the true residuals `‖A x − b‖` into `residuals`, one a
    /// column, and the sweeps run with, of those, the sweeps whose product
    /// was asked in fp32.
    ///
    /// `op` is A ([`LinearOperator::apply`]): once a sweep, over the
    /// active columns, and once at the end over every column with `x` as
    /// its input. With `fp32` its fp32 product is asked in the module's
    /// "fp32 sweeps", until their bound `ρ` or half `max_iterations` ends
    /// them; the restart's product and every later one are fp64. Without
    /// it every product is fp64 and the fp32 sweeps are none.
    ///
    /// # Errors
    /// `MaxIterationsExceeded`, naming `step`, when a column is still above
    /// the tolerance after `max_iterations` sweeps; `Divergence`, naming
    /// `step`, when a direction has `p·Ap ≤ 0` (or NaN), so `A` is not
    /// positive definite; or the operator's, an enqueue's or a read's
    /// failure. After an error, `x` holds the iterate as far as it got.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took the scalars' host end
    /// with it.
    #[debug_requires(
        le!(1, residuals.len())
            && le!(residuals.len(), self.k)
            && le!(self.n * residuals.len(), b.len())
            && le!(self.n, diagonal.len())
            && le!(self.n * residuals.len(), x.len()),
        "a column and at most k, b and x hold them, diagonal one"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations, fp32): (f64, usize, bool),
        residuals: &mut [f64],
        op: &mut impl LinearOperator,
    ) -> Result<(usize, usize)> {
        let mut fp32_sweeps = 0;
        let sweeps = self.recurrence(
            held,
            step,
            (b, diagonal, &|_| 0),
            x,
            (tolerance, max_iterations, fp32.then_some(FP32_UNTIL)),
            (residuals, false, None, true),
            |held, columns, input, output, fp32| {
                fp32_sweeps += usize::from(fp32);
                op.apply(held, columns, input, output, fp32)
            },
        )?;
        Ok((sweeps, fp32_sweeps))
    }

    /// [`Solver::solve`] with a diagonal of the preconditioner for each
    /// group of columns: column `j`'s is `diagonals[of(j) n..][..n]`, so
    /// one solve takes systems that differ in their preconditioner as well
    /// as in their operator (a shift a column the operator reads from the
    /// `columns` it is given), and each sweep's two reads are shared by
    /// all of them. Every product is fp64. Each column's recurrence is its
    /// own, as in [`Solver::solve`]: a column solved here takes the
    /// arithmetic it takes in a solve of its group alone, but for the
    /// operator's. It returns the sweeps run with. At the debug level it
    /// says each column's Ritz values of `M A` at the end, from the α
    /// and β it read (whether a deflation would cut the sweeps),
    /// which costs no product and moves nothing.
    ///
    /// With [`Deflation::By`] `(W, AW)` the solve is deflated (the
    /// module's "Deflation"): group g's m vectors `W_g` at `g n m` of W,
    /// n each, and their images under the group's A at the same place of
    /// AW, the layout's m and groups ([`Pcg::deflating`]). With
    /// [`Deflation::Harvest`] it is the plain solve, and each group's
    /// first column harvests its m smallest Ritz vectors of `M A` into
    /// the slice at `g n m` when it ends (the module's "Harvest").
    ///
    /// # Errors
    /// [`Solver::solve`]'s, and a `Divergence` naming `step` and the
    /// group when the `WᵀAW` of a group with a column is not positive
    /// definite.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took the scalars' host end
    /// with it.
    #[debug_requires(
        le!(1, residuals.len())
            && le!(residuals.len(), self.k)
            && le!(self.n * residuals.len(), b.len())
            && le!(self.n * residuals.len(), x.len()),
        "a column and at most k, b and x hold them"
    )]
    #[debug_requires(
        (0..residuals.len()).all(|j| self.n * (of(j) + 1) <= diagonals.len()),
        "diagonals holds each column's"
    )]
    #[debug_requires(
        deflation.is_none() || self.deflation.as_ref().is_some_and(|d| {
            let whole = self.n * d.m * d.groups;
            let held = match &deflation {
                Some(Deflation::By(w, aw)) => whole <= w.len() && whole <= aw.len(),
                Some(Deflation::Harvest(w, counts)) => whole <= w.len() && d.groups <= counts.len(),
                None => true,
            };
            held && (0..residuals.len()).all(|j| of(j) < d.groups)
        }),
        "a deflation takes the layout's, its spaces hold every group's, a harvest's counts every \
         group's, and each column's group is one"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    pub fn solve_grouped(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonals, of): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &dyn Fn(usize) -> usize,
        ),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations): (f64, usize),
        (residuals, deflation): (&mut [f64], Option<Deflation<'_, '_>>),
        op: &mut impl LinearOperator,
    ) -> Result<usize> {
        self.recurrence(
            held,
            step,
            (b, diagonals, of),
            x,
            (tolerance, max_iterations, None),
            (residuals, true, deflation, true),
            |held, columns, input, output, fp32| op.apply(held, columns, input, output, fp32),
        )
    }

    /// [`Solver::solve`]'s recurrence, the fp32 phase's bound `ρ` given
    /// (`fp32_until`), column `j`'s diagonal at `of(j) n` of `diagonal`,
    /// `op` the operator; its contracts are the entries'. With `ritz` and
    /// the debug level on, each column's Ritz values are said at the end
    /// ([`ritz_values`]). With `deflation` it is the module's
    /// "Deflation", over the layout's. Without `closing` no product is
    /// made after the last sweep, and `residuals` take the recurrence's
    /// `‖r‖` (the flexible solve's preconditioner, the module's
    /// "Flexible").
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    #[allow(clippy::too_many_lines, reason = "the recurrence, turn for turn")]
    fn recurrence(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal, of): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &dyn Fn(usize) -> usize,
        ),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations, fp32_until): (f64, usize, Option<f64>),
        (residuals, ritz, deflation, closing): (&mut [f64], bool, Option<Deflation<'_, '_>>, bool),
        mut op: impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<usize> {
        let Solver {
            n,
            r,
            p,
            gathered,
            product,
            scalars,
            one,
            h: home,
            h_one: home_one,
            deflation: tenants,
            ..
        } = self;
        let (n, k) = (*n, residuals.len());
        let mut h = home
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let h_one = home_one
            .take()
            .expect("the 1.0's host end is home: no earlier read failed");
        // In range: `new` refused an n k past i32, and k is at most its.
        let (ni, ki, nk) = (n as i32, k as i32, n * k);
        #[allow(
            clippy::disallowed_macros,
            reason = "per column of the batch, ‖r‖ and r·s: 2 k doubles"
        )]
        let (mut norm, mut rs) = (vec![0.0; k], vec![0.0; k]);
        #[allow(
            clippy::disallowed_methods,
            reason = "the batch's column indices, k of them"
        )]
        let mut active = Vec::with_capacity(k);
        active.extend(0..k);
        let m_of = (diagonal, of);
        // Each column's α and β, host scalars the recurrence already
        // reads, kept for its Ritz values when they are said.
        let ritz = ritz && log::log_enabled!(log::Level::Debug);
        #[allow(
            clippy::disallowed_macros,
            reason = "debug only: per column, its α and β, two per sweep"
        )]
        let mut lanczos: Vec<(Vec<f64>, Vec<f64>)> =
            vec![(Vec::new(), Vec::new()); if ritz { k } else { 0 }];

        // x = 0, r = b, p = s = M r, and the device 1.0; deflated,
        // x = W (WᵀAW)⁻¹ Wᵀ b, r = b − A x and p = s − W (WᵀAW)⁻¹ (AW)ᵀ s.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut part_mut(x, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(r, 0, nk), &part(b, 0, nk))?;
        let (mut deflation, mut harvest) = match (deflation, tenants.as_mut()) {
            (Some(Deflation::By(w, aw)), Some(d)) => (Some(((w, aw), d)), None),
            (Some(Deflation::Harvest(into, counts)), Some(d)) => {
                let windows = (0..d.groups)
                    .map(|g| Window::new((0..k).find(|&j| of(j) == g).unwrap_or(k), d.m))
                    .collect();
                (
                    None,
                    Some(Harvest {
                        into,
                        counts,
                        d,
                        windows,
                    }),
                )
            }
            _ => (None, None),
        };
        if let Some((spaces, d)) = deflation.as_mut() {
            if let Err(error) = invert(gpu, step, n, *spaces, d, &|g| (0..k).any(|j| of(j) == g)) {
                *home = Some(h);
                *home_one = Some(h_one);
                return Err(error);
            }
            for j in 0..k {
                start(
                    gpu,
                    n,
                    (*spaces, &mut **d, of(j)),
                    &part(b, j * n, n),
                    (&mut part_mut(x, j * n, n), &mut part_mut(r, j * n, n)),
                )?;
            }
        }
        precondition(gpu, n, m_of, &active, &*r, &mut part_mut(p, 0, nk))?;
        dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
        dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
        if let Some((spaces, d)) = deflation.as_mut() {
            // s again, into the gathered block, which nothing holds yet.
            precondition(gpu, n, m_of, &active, &*r, &mut part_mut(gathered, 0, nk))?;
            for j in 0..k {
                deflate(
                    gpu,
                    n,
                    (*spaces, &mut **d, of(j)),
                    &part(&*gathered, j * n, n),
                    &mut part_mut(p, j * n, n),
                )?;
            }
        }
        let mut h_one = h_one;
        h_one[0] = 1.0;
        let staged_one = gpu.stream().upload(one, h_one)?;
        let read = gpu.stream().download(h, &part(&*scalars, 0, 2 * k))?;
        let (read, h_one) = turn_read!(read.join(staged_one)?)?;
        h = read;
        *home_one = Some(h_one);
        for j in 0..k {
            (norm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
        }
        if let Some(harvest) = harvest.as_mut() {
            for g in 0..harvest.windows.len() {
                let j = harvest.windows[g].column;
                if j == k {
                    continue;
                }
                harvest.append(gpu, n, g, &part(&*p, j * n, n), (rs[j], None))?;
            }
        }

        // ‖b‖ of each column, which the fp32 phase's bound ρ scales.
        #[allow(
            clippy::disallowed_methods,
            reason = "per column of the batch, ‖b‖: k doubles"
        )]
        let b_norm = norm.clone();
        let mut fp32 = fp32_until.is_some();
        let rho = fp32_until.unwrap_or(0.0);
        let mut sweeps = 0;
        loop {
            // The fp32 phase ends at its cap, or once every column is at
            // or under ρ ‖b‖ or the tolerance: a column the fp32
            // recurrence stopped is restarted too.
            if fp32
                && (sweeps >= max_iterations / 2
                    || (0..k).all(|j| norm[j] <= rho * b_norm[j] || norm[j] <= tolerance))
            {
                // The restart: r = b − A x by an fp64 product over every
                // column, p = s = M r, and their ‖r‖ and r·s.
                let largest =
                    |norm: &[f64]| (0..k).fold(0.0_f64, |l, j| l.max(norm[j] / b_norm[j]));
                let fp32_ratio = largest(&norm);
                fp32 = false;
                active.clear();
                active.extend(0..k);
                op(
                    held,
                    &active,
                    &part(&*x, 0, nk),
                    &mut part_mut(product, 0, nk),
                    false,
                )?;
                let gpu = held.gpu(GPU0);
                gpu.geam(
                    OP_N,
                    OP_N,
                    ni,
                    ki,
                    1.0,
                    &part(b, 0, nk),
                    ni,
                    -1.0,
                    &part(&*product, 0, nk),
                    ni,
                    &mut part_mut(r, 0, nk),
                    ni,
                )?;
                precondition(gpu, n, m_of, &active, &*r, &mut part_mut(p, 0, nk))?;
                dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
                dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
                h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, 2 * k))?)?;
                for j in 0..k {
                    (norm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
                }
                log::info!(
                    "{step}: fp32 products end after {sweeps} sweeps at the largest |r| / |b| \
                     {fp32_ratio:.3e} against {rho:.1e}; fp64 from a restart at x, its true \
                     |r| / |b| {:.3e}",
                    largest(&norm)
                );
            }
            // A NaN norm is not at or below the tolerance: its column stays
            // active, and its NaN curvature then stops the solve.
            active.clear();
            active.extend((0..k).filter(|&j| norm[j] > tolerance || norm[j].is_nan()));
            if active.is_empty() {
                break;
            }
            if sweeps == max_iterations {
                let largest = active.iter().fold(0.0_f64, |l, &j| l.max(norm[j]));
                *home = Some(h);
                return Err(Error::max_iterations_exceeded(format!(
                    "{step}: {} of {k} columns above the tolerance {tolerance:.1e} after \
                     {max_iterations} sweeps, the largest |r| {largest:.3e}",
                    active.len()
                )));
            }
            sweeps += 1;
            let (m, every) = (active.len(), active.len() == k);

            // A p over the active columns, gathered unless they are all, and
            // their p·Ap.
            let gpu = held.gpu(GPU0);
            if !every {
                gather(gpu, n, &active, &*p, gathered)?;
            }
            {
                let directions = part(if every { &*p } else { &*gathered }, 0, n * m);
                op(
                    held,
                    &active,
                    &directions,
                    &mut part_mut(product, 0, n * m),
                    fp32,
                )?;
                let gpu = held.gpu(GPU0);
                dots(
                    gpu,
                    n,
                    m,
                    (&directions, &*product),
                    &mut part_mut(scalars, 0, m),
                )?;
            }
            let gpu = held.gpu(GPU0);
            h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, m))?)?;
            if let Some((i, &j)) = active
                .iter()
                .enumerate()
                .find(|&(i, _)| h[i] <= 0.0 || h[i].is_nan())
            {
                let curvature = h[i];
                *home = Some(h);
                return Err(Error::divergence(format!(
                    "{step}: p·Ap = {curvature:.3e} in column {j} at sweep {sweeps}: the \
                     operator is not positive definite"
                )));
            }
            for (i, &j) in active.iter().enumerate() {
                let alpha = rs[j] / h[i];
                if let Some((alphas, _)) = lanczos.get_mut(j) {
                    alphas.push(alpha);
                }
                if let Some(harvest) = harvest.as_mut() {
                    harvest.step(gpu, n, j, alpha)?;
                }
                axpy(
                    gpu,
                    n,
                    alpha,
                    &part(&*p, j * n, n),
                    one,
                    (1.0, &mut part_mut(x, j * n, n)),
                )?;
                axpy(
                    gpu,
                    n,
                    -alpha,
                    &part(&*product, i * n, n),
                    one,
                    (1.0, &mut part_mut(r, j * n, n)),
                )?;
            }

            // s = M r over the same columns into the product (A p is spent),
            // and their ‖r‖² and r·s.
            if !every {
                gather(gpu, n, &active, &*r, gathered)?;
            }
            {
                let residual = part(if every { &*r } else { &*gathered }, 0, n * m);
                let mut s = part_mut(product, 0, n * m);
                precondition(gpu, n, m_of, &active, &residual, &mut s)?;
                dots(
                    gpu,
                    n,
                    m,
                    (&residual, &residual),
                    &mut part_mut(scalars, 0, m),
                )?;
                dots(gpu, n, m, (&residual, &s), &mut part_mut(scalars, m, m))?;
            }
            h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, 2 * m))?)?;
            // p = s + β p for each column another sweep can read: not one
            // at the tolerance, and none after the last sweep.
            let last = sweeps == max_iterations;
            for (i, &j) in active.iter().enumerate() {
                norm[j] = h[i].sqrt();
                if last || norm[j] <= tolerance {
                    continue;
                }
                let beta = h[m + i] / rs[j];
                if let Some((_, betas)) = lanczos.get_mut(j) {
                    betas.push(beta);
                }
                axpy(
                    gpu,
                    n,
                    1.0,
                    &part(&*product, i * n, n),
                    one,
                    (beta, &mut part_mut(p, j * n, n)),
                )?;
                if let Some((spaces, d)) = deflation.as_mut() {
                    deflate(
                        gpu,
                        n,
                        (*spaces, &mut **d, of(j)),
                        &part(&*product, i * n, n),
                        &mut part_mut(p, j * n, n),
                    )?;
                }
                if let Some(harvest) = harvest.as_mut()
                    && let Some(g) = harvest.windows.iter().position(|w| w.column == j)
                {
                    harvest.append(
                        gpu,
                        n,
                        g,
                        &part(&*product, i * n, n),
                        (h[m + i], Some(beta)),
                    )?;
                }
                rs[j] = h[m + i];
            }
        }

        if let Some(harvest) = harvest {
            harvest.finish(held.gpu(GPU0), step, n)?;
        }

        for (j, (alphas, betas)) in lanczos.iter().enumerate() {
            let values = ritz_values(alphas, betas);
            if let (Some(&least), Some(&most)) = (values.first(), values.last()) {
                let shown: Vec<String> =
                    values.iter().take(20).map(|v| format!("{v:.4e}")).collect();
                log::debug!(
                    "{step}: column {j}'s Ritz values of M A over its {} sweeps, |r| {:.3e}: \
                     the largest {most:.4e}, the ratio {:.3e}, the smallest [{}]",
                    alphas.len(),
                    norm[j],
                    most / least,
                    shown.join(", ")
                );
            }
        }

        // Without the closing product, the recurrence's ‖r‖ a column.
        if !closing {
            residuals.copy_from_slice(&norm);
            *home = Some(h);
            return Ok(sweeps);
        }

        // The true residuals: A x − b over every column, by one more
        // product, into the gathered block.
        active.clear();
        active.extend(0..k);
        op(
            held,
            &active,
            &part(&*x, 0, nk),
            &mut part_mut(product, 0, nk),
            false,
        )?;
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ki,
            1.0,
            &part(&*product, 0, nk),
            ni,
            -1.0,
            &part(b, 0, nk),
            ni,
            &mut part_mut(gathered, 0, nk),
            ni,
        )?;
        dots(
            gpu,
            n,
            k,
            (&*gathered, &*gathered),
            &mut part_mut(scalars, 0, k),
        )?;
        h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, k))?)?;
        for (residual, square) in residuals.iter_mut().zip(&h[..k]) {
            *residual = square.sqrt();
        }
        *home = Some(h);
        Ok(sweeps)
    }

    /// `A x − b` of the last solve's first `columns` columns, side by side,
    /// `n` each: the vectors whose norms are its true residuals, held
    /// until the next solve. The stationary forms that read a solution's
    /// error at second order take it (`docs/hessian.md`, "The equations").
    #[debug_requires(le!(columns, self.k), "at most the layout's k columns")]
    pub fn residual(&self, columns: usize) -> Part<'_, f64> {
        part(&self.gathered, 0, self.n * columns)
    }
}

/// A deflation's W and AW, every group's.
type Spaces<'s, 'p> = (&'s Part<'p, f64>, &'s Part<'p, f64>);

/// One group's harvest window (the module's "Harvest"): its column, the
/// vectors it holds and their projected A, `T`, `WINDOW m` square and
/// column-major on the host.
struct Window {
    /// The group's first column.
    column: usize,
    /// The vectors held, each `z / √(r·z)` or a restart's combination.
    size: usize,
    t: Vec<f64>,
    /// The newest vector's α, once its step is taken.
    alpha: f64,
    /// The α and β before the newest vector's, which its diagonal takes.
    previous: Option<(f64, f64)>,
    /// After a restart, the last vector before it in the kept basis: the
    /// next vector's coupling.
    couple: Option<Vec<f64>>,
}

impl Window {
    fn new(column: usize, m: usize) -> Window {
        let size = WINDOW * m;
        #[allow(
            clippy::disallowed_macros,
            reason = "a harvest's projected A, (3m)² doubles a group"
        )]
        let t = vec![0.0; size * size];
        Window {
            column,
            size: 0,
            t,
            alpha: f64::NAN,
            previous: None,
            couple: None,
        }
    }
}

/// A harvest over the layout's windows, into the caller's slice.
struct Harvest<'h, 'p, 'a> {
    into: &'h mut PartMut<'p, f64>,
    counts: &'h mut [usize],
    d: &'h mut Deflated<'a>,
    windows: Vec<Window>,
}

impl Harvest<'_, '_, '_> {
    /// Group g's window takes the vector `s / √rs`, `s` the column's
    /// preconditioned residual and `rs` its `r·s`, coupled to the one
    /// before it by `−√β / α` when there is one (`beta`).
    fn append(
        &mut self,
        gpu: &GpuResources,
        n: usize,
        g: usize,
        s: &impl DeviceSlice<f64>,
        (rs, beta): (f64, Option<f64>),
    ) -> Status {
        let (m, window) = (self.d.m, &mut self.windows[g]);
        let order = WINDOW * m;
        let at = window.size;
        let column = (g * order + at) * n;
        // In range: `deflating` refused an n 3m past i32.
        let ni = n as i32;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            1,
            1.0 / rs.sqrt(),
            s,
            ni,
            0.0,
            s,
            ni,
            &mut part_mut(&mut self.d.window, column, n),
            ni,
        )?;
        if let Some(beta) = beta {
            let off = -beta.sqrt() / window.alpha;
            match window.couple.take() {
                Some(couple) => {
                    for (i, c) in couple.iter().enumerate() {
                        window.t[i + order * at] = off * c;
                        window.t[at + order * i] = off * c;
                    }
                }
                None => {
                    window.t[(at - 1) + order * at] = off;
                    window.t[at + order * (at - 1)] = off;
                }
            }
            window.previous = Some((window.alpha, beta));
        }
        window.size += 1;
        Ok(())
    }

    /// Column j's step α: its window's newest vector's diagonal, and a
    /// restart when the window is full.
    fn step(&mut self, gpu: &GpuResources, n: usize, j: usize, alpha: f64) -> Status {
        let Some(g) = self.windows.iter().position(|w| w.column == j) else {
            return Ok(());
        };
        let m = self.d.m;
        let order = WINDOW * m;
        let window = &mut self.windows[g];
        let at = window.size - 1;
        window.t[at + order * at] = 1.0 / alpha + window.previous.map_or(0.0, |(a, b)| b / a);
        window.alpha = alpha;
        if window.size < order {
            return Ok(());
        }
        // The restart: the m smallest Ritz vectors of the window and of
        // the window without its newest vector, orthonormal, as its basis.
        let (whole, _) = smallest(&window.t, order, order, m);
        let (before, _) = smallest(&window.t, order, order - 1, m);
        #[allow(
            clippy::disallowed_methods,
            reason = "a restart's 2m coefficient columns of order 3m"
        )]
        let mut q: Vec<Vec<f64>> = Vec::with_capacity(2 * m);
        for mut v in whole.into_iter().chain(before) {
            v.resize(order, 0.0);
            for u in &q {
                let dot: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(u).for_each(|(e, f)| *e -= dot * f);
            }
            let norm = v.iter().map(|e| e * e).sum::<f64>().sqrt();
            if norm > 1e-10 {
                v.iter_mut().for_each(|e| *e /= norm);
                q.push(v);
            }
        }
        let kept = q.len();
        #[allow(
            clippy::disallowed_macros,
            reason = "a restart's coefficients and projected A, of order 3m"
        )]
        let (mut coefficients, mut t) = (vec![0.0; order * kept], vec![0.0; order * order]);
        for (c, v) in q.iter().enumerate() {
            coefficients[c * order..][..order].copy_from_slice(v);
        }
        for a in 0..kept {
            for b in 0..kept {
                let mut sum = 0.0;
                for i in 0..order {
                    for l in 0..order {
                        sum += q[a][i] * window.t[i + order * l] * q[b][l];
                    }
                }
                t[a + order * b] = sum;
            }
        }
        window.t = t;
        window.couple = Some(q.iter().map(|v| v[order - 1]).collect());
        window.size = kept;
        // V Q into the restart's tenant, then back to the window's head.
        let d = &mut *self.d;
        let window = part(&d.window, g * order * n, order * n);
        combine(
            gpu,
            n,
            (&window, order, kept),
            &coefficients,
            (&mut d.h, &mut d.inverse),
            &mut part_mut(&mut d.restart, 0, n * kept),
        )?;
        gpu.stream().copy_device(
            &mut part_mut(&mut d.window, g * order * n, n * kept),
            &part(&d.restart, 0, n * kept),
        )
    }

    /// Each group's m smallest Ritz vectors of its window into the slice.
    ///
    /// # Errors
    /// A `Numerical` naming `step` and the group when its window holds
    /// fewer than m vectors; an enqueue's or a launch's failure.
    fn finish(self, gpu: &GpuResources, step: &str, n: usize) -> Status {
        let Harvest {
            into,
            counts,
            d,
            windows,
        } = self;
        let m = d.m;
        let order = WINDOW * m;
        for (g, window) in windows.iter().enumerate() {
            counts[g] = 0;
            if window.size < m {
                log::debug!(
                    "{step}: group {g}'s harvest holds {} vectors, fewer than its {m}: none",
                    window.size
                );
                continue;
            }
            counts[g] = m;
            let (vectors, values) = smallest(&window.t, order, window.size, m);
            log::debug!(
                "{step}: group {g}'s harvest, {m} Ritz values of M A over a window of {}: {}",
                window.size,
                values
                    .iter()
                    .map(|v| format!("{v:.4e}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            #[allow(
                clippy::disallowed_macros,
                reason = "the harvest's m coefficient columns of order 3m"
            )]
            let mut y = vec![0.0; window.size * m];
            for (c, v) in vectors.iter().enumerate() {
                y[c * window.size..][..window.size].copy_from_slice(&v[..window.size]);
            }
            combine(
                gpu,
                n,
                (
                    &part(&d.window, g * order * n, window.size * n),
                    window.size,
                    m,
                ),
                &y,
                (&mut d.h, &mut d.inverse),
                &mut part_mut(into, g * n * m, n * m),
            )?;
        }
        Ok(())
    }
}

/// `into = V C` for the `n × order` V and the host `order × columns` C,
/// C uploaded through the deflation's host end into its device tenant.
fn combine(
    gpu: &GpuResources,
    n: usize,
    (v, order, columns): (&Part<'_, f64>, usize, usize),
    c: &[f64],
    (home, tenant): (
        &mut Option<PinnedScratch<'_, f64>>,
        &mut DeviceScratch<'_, f64>,
    ),
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut staged = home
        .take()
        .expect("the deflation's host end is home: no earlier read failed");
    staged[..order * columns].copy_from_slice(c);
    let mut to = part_mut(tenant, 0, order * columns);
    *home = Some(turn_read!(gpu.stream().upload(&mut to, staged)?)?);
    // In range: `deflating` refused an n 3m past i32, and order and
    // columns are at most 3m.
    let (ni, oi, ci) = (n as i32, order as i32, columns as i32);
    gpu.gemm(OP_N, OP_N, ni, ci, oi, 1.0, v, ni, &to, oi, 0.0, into, ni)
}

/// The `count` smallest eigenpairs of the leading `size × size` block of
/// the `order`-square column-major `t`: each vector `size` long, and the
/// values ascending.
fn smallest(t: &[f64], order: usize, size: usize, count: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    #[allow(
        clippy::disallowed_macros,
        reason = "a window's block and its rotations, of order 3m"
    )]
    let (mut a, mut vectors) = (vec![0.0; size * size], vec![0.0; size * size]);
    for c in 0..size {
        a[c * size..][..size].copy_from_slice(&t[c * order..][..size]);
    }
    crate::davidson::jacobi(&mut a, &mut vectors, size);
    let order_of = crate::davidson::ascending(&a, size);
    let take = order_of.iter().take(count.min(size));
    (
        take.clone()
            .map(|&c| vectors[c * size..][..size].to_vec())
            .collect(),
        take.map(|&c| a[c + size * c]).collect(),
    )
}

/// Each group's `(WᵀAW)⁻¹` into `d`'s device tenant, by one read of
/// `WᵀAW` and a host Cholesky ([`spd_inverse`]), for the groups
/// `present` says have a column.
///
/// # Errors
/// A `Divergence` naming `step` and the group when its `WᵀAW` is not
/// positive definite, or a launch's, an enqueue's or a read's failure.
fn invert(
    gpu: &GpuResources,
    step: &str,
    n: usize,
    (w, aw): Spaces<'_, '_>,
    d: &mut Deflated<'_>,
    present: &dyn Fn(usize) -> bool,
) -> Status {
    let (m, mm) = (d.m, d.m * d.m);
    // In range: `deflating` refused an n m past i32.
    let (ni, mi) = (n as i32, m as i32);
    for g in 0..d.groups {
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            &part(w, g * n * m, n * m),
            ni,
            &part(aw, g * n * m, n * m),
            ni,
            0.0,
            &mut part_mut(&mut d.inverse, g * mm, mm),
            mi,
        )?;
    }
    let home =
        d.h.take()
            .expect("the deflation's host end is home: no earlier read failed");
    let mut e = turn_read!(
        gpu.stream()
            .download(home, &part(&d.inverse, 0, mm * d.groups))?
    )?;
    if let Some(g) = (0..d.groups).find(|&g| present(g) && !spd_inverse(&mut e[g * mm..][..mm], m))
    {
        d.h = Some(e);
        return Err(Error::divergence(format!(
            "{step}: the deflation's WᵀAW of group {g} is not positive definite"
        )));
    }
    d.h = Some(turn_read!(gpu.stream().upload(&mut d.inverse, e)?)?);
    Ok(())
}

/// A deflated column's start: `x = W μ` and `r −= AW μ`, `μ = (WᵀAW)⁻¹
/// Wᵀ b`, over group `g`'s space, `r` holding b.
fn start(
    gpu: &GpuResources,
    n: usize,
    ((w, aw), d, g): (Spaces<'_, '_>, &mut Deflated<'_>, usize),
    b: &impl DeviceSlice<f64>,
    (x, r): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let (m, mm) = (d.m, d.m * d.m);
    // In range: `deflating` refused an n m past i32.
    let (ni, mi) = (n as i32, m as i32);
    let (wg, awg) = (part(w, g * n * m, n * m), part(aw, g * n * m, n * m));
    let inverse = part(&d.inverse, g * mm, mm);
    let (mut t, mut mu) = split_at_mut(&mut d.t, m);
    gpu.gemm(OP_T, OP_N, mi, 1, ni, 1.0, &wg, ni, b, ni, 0.0, &mut t, mi)?;
    gpu.gemm(
        OP_N, OP_N, mi, 1, mi, 1.0, &inverse, mi, &t, mi, 0.0, &mut mu, mi,
    )?;
    gpu.gemm(OP_N, OP_N, ni, 1, mi, 1.0, &wg, ni, &mu, mi, 0.0, x, ni)?;
    gpu.gemm(OP_N, OP_N, ni, 1, mi, -1.0, &awg, ni, &mu, mi, 1.0, r, ni)
}

/// `p −= W (WᵀAW)⁻¹ (AW)ᵀ s` over group `g`'s space: the direction made
/// A-orthogonal to W.
fn deflate(
    gpu: &GpuResources,
    n: usize,
    ((w, aw), d, g): (Spaces<'_, '_>, &mut Deflated<'_>, usize),
    s: &impl DeviceSlice<f64>,
    p: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m, mm) = (d.m, d.m * d.m);
    // In range: `deflating` refused an n m past i32.
    let (ni, mi) = (n as i32, m as i32);
    let inverse = part(&d.inverse, g * mm, mm);
    let (mut t, mut mu) = split_at_mut(&mut d.t, m);
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        1,
        ni,
        1.0,
        &part(aw, g * n * m, n * m),
        ni,
        s,
        ni,
        0.0,
        &mut t,
        mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, 1, mi, 1.0, &inverse, mi, &t, mi, 0.0, &mut mu, mi,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        1,
        mi,
        -1.0,
        &part(w, g * n * m, n * m),
        ni,
        &mu,
        mi,
        1.0,
        p,
        ni,
    )
}

/// The inverse of the symmetric `m × m` `e` in place, by its Cholesky
/// factor, symmetrized first; false, `e` spent, when a pivot is at or
/// under 1e-14 of the largest diagonal: not positive definite to
/// rounding.
fn spd_inverse(e: &mut [f64], m: usize) -> bool {
    #[allow(
        clippy::disallowed_macros,
        reason = "the m × m factor and inverse, m a deflation's few vectors"
    )]
    let (mut l, mut inverse) = (vec![0.0; m * m], vec![0.0; m * m]);
    let largest = (0..m).fold(0.0_f64, |a, i| a.max(e[i + m * i]));
    for j in 0..m {
        for i in j..m {
            let sym = 0.5 * (e[i + m * j] + e[j + m * i]);
            let sum = sym - (0..j).map(|p| l[i + m * p] * l[j + m * p]).sum::<f64>();
            if i == j {
                if sum.is_nan() || sum <= 1e-14 * largest {
                    return false;
                }
                l[j + m * j] = sum.sqrt();
            } else {
                l[i + m * j] = sum / l[j + m * j];
            }
        }
    }
    // Column c of the inverse: L y = e_c, then Lᵀ x = y.
    for c in 0..m {
        let mut y = vec![0.0; m];
        for i in 0..m {
            let rhs = f64::from(u8::from(i == c));
            y[i] = (rhs - (0..i).map(|p| l[i + m * p] * y[p]).sum::<f64>()) / l[i + m * i];
        }
        for i in (0..m).rev() {
            y[i] = (y[i] - (i + 1..m).map(|p| l[p + m * i] * y[p]).sum::<f64>()) / l[i + m * i];
        }
        inverse[c * m..][..m].copy_from_slice(&y);
    }
    e.copy_from_slice(&inverse);
    true
}

/// The Ritz values of the preconditioned operator `M A` from one
/// column's conjugate gradient, ascending: the eigenvalues of the Lanczos
/// tridiagonal its steps `alphas` and direction updates `betas` make
/// (Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., §6.7.3),
/// `T_00 = 1 / α_0`, `T_ii = 1 / α_i + β_(i−1) / α_(i−1)` and
/// `T_(i−1)i = √β_(i−1) / α_(i−1)`, over as many sweeps as both cover.
/// Its extremes approach `M A`'s first, which is what the module's
/// convergence rests on. Host scalars alone: no product.
fn ritz_values(alphas: &[f64], betas: &[f64]) -> Vec<f64> {
    let s = alphas.len().min(betas.len() + 1);
    #[allow(
        clippy::disallowed_macros,
        reason = "debug only: the s × s tridiagonal and its rotations"
    )]
    let (mut t, mut vectors) = (vec![0.0; s * s], vec![0.0; s * s]);
    for i in 0..s {
        t[i + s * i] = 1.0 / alphas[i];
        if i > 0 {
            t[i + s * i] += betas[i - 1] / alphas[i - 1];
            let off = betas[i - 1].sqrt() / alphas[i - 1];
            t[(i - 1) + s * i] = off;
            t[i + s * (i - 1)] = off;
        }
    }
    crate::davidson::jacobi(&mut t, &mut vectors, s);
    let mut values: Vec<f64> = (0..s).map(|i| t[i + s * i]).collect();
    values.sort_by(f64::total_cmp);
    values
}

/// `into[i] = u_i · v_i` for the `m` columns of order `n` of `u` and `v`,
/// side by side: one batched GEMM of `1 × 1` products.
fn dots(
    gpu: &GpuResources,
    n: usize,
    m: usize,
    (u, v): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: `new` refused an n k past i32, and m is at most k.
    let (ni, mi, stride) = (n as i32, m as i32, n as i64);
    gpu.gemm_strided_batched(
        OP_T, OP_N, 1, 1, ni, 1.0, u, ni, stride, v, ni, stride, 0.0, into, 1, 1, mi,
    )
}

/// `y = alpha u + beta y`, one column of order `n`: a GEMM of `u` by the
/// device `1 × 1` `one`, which holds 1.0.
fn axpy(
    gpu: &GpuResources,
    n: usize,
    alpha: f64,
    u: &impl DeviceSlice<f64>,
    one: &DeviceScratch<'_, f64>,
    (beta, y): (f64, &mut impl DeviceSliceMut<f64>),
) -> Status {
    // In range: `new` refused an n k past i32.
    let ni = n as i32;
    gpu.gemm(OP_N, OP_N, ni, 1, 1, alpha, u, ni, one, 1, beta, y, ni)
}

/// `into = M from` over the listed `columns`, each of order `n`, side by
/// side in `from` and `into`: column `j`'s diagonal of M is
/// `diagonal[of(j) n..][..n]`, one `dgmm` a run of neighbours sharing it.
fn precondition(
    gpu: &GpuResources,
    n: usize,
    (diagonal, of): (&impl DeviceSlice<f64>, &dyn Fn(usize) -> usize),
    columns: &[usize],
    from: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: `new` refused an n k past i32, and a run is at most k.
    let ni = n as i32;
    let mut begin = 0;
    while begin < columns.len() {
        let d = of(columns[begin]);
        let end = (begin + 1..columns.len())
            .find(|&i| of(columns[i]) != d)
            .unwrap_or(columns.len());
        let (at, len) = (begin * n, (end - begin) * n);
        gpu.dgmm(
            LEFT,
            ni,
            (end - begin) as i32,
            &part(from, at, len),
            ni,
            &part(diagonal, d * n, n),
            &mut part_mut(into, at, len),
            ni,
        )?;
        begin = end;
    }
    Ok(())
}

/// The listed `columns` of `from`, each of order `n`, copied side by side
/// into the head of `into`.
fn gather(
    gpu: &GpuResources,
    n: usize,
    columns: &[usize],
    from: &DeviceScratch<'_, f64>,
    into: &mut DeviceScratch<'_, f64>,
) -> Status {
    for (i, &j) in columns.iter().enumerate() {
        gpu.stream()
            .copy_device(&mut part_mut(into, i * n, n), &part(from, j * n, n))?;
    }
    Ok(())
}

mod flexible;

pub use flexible::FlexibleCounts;

#[cfg(test)]
mod tests;
