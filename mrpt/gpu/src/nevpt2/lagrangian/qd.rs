//! Runs the QD Lagrangian in the W form on the tenants: the entry points at
//! fixed and dynamic weights, resident and streamed, and the uniform
//! perturber space's.
//!
//! # The QD Lagrangian in the W form
//!
//! [`Tenants::qd_lagrangian`] is the same at a caller's symmetric W over a
//! state average's roots (`docs/nevpt2_gradient.md`, "The QD functional
//! and its Lagrangian", "The Z-vector's right-hand sides"; `nevpt2.tex`
//! eq. `qdL`):
//!
//! ```text
//! L = E[W] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r
//!     + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩
//! ```
//!
//! 1. **W refused or taken** ([`Tenants::qd_lagrangian`]'s errors): ω =
//!    tr W, the mix ρ = diag W.
//! 2. **E\[W\] backwards**, `qd_adjoint` over the caller's QD walk at W: h̄,
//!    Λ, every root's raw ȳ_r, and ε_SA. [`Tenants::qd_backwards_rows`]
//!    runs it once over two W, one walk, and [`Tenants::qd_rest_rows`]
//!    each one's steps 3 to 7 after it.
//! 3. **z^c** over A^corr and ε_SA, and **Φ^SA**'s adjoint at the weights,
//!    added field by field; X and A over the sums.
//! 4. **τ and ζ**: the overlaps `M_ij = c_i · ȳ_j` (one gemm), τ_sr =
//!    c_s · ȳ_r − c_r · ȳ_s every pair, ζ_sr = −τ_sr / (E_s − E_r) at a pair
//!    of equal weights (0 at a rotating one), `fb_mcscf::gradient`'s
//!    `root_pairs` split.
//! 5. **The right-hand sides**, the energy's rows: b_o = pack(A) +
//!    g^ρ + Σ ζ_sr g^(sr), one [`fock::build`](fb_mcscf::fock::build) at γ_ρ + Σ ζ_sr γ^(sr) (the pairs'
//!    symmetrized transition RDMs, ¼ (γ(c_r + c_s) − γ(c_r − c_s)), Γ alike),
//!    the Fock's gradient affine in the RDMs, so its core part is taken
//!    ω times by subtracting (1 − ω) times the gradient at zero RDMs;
//!    b_c,r = Q ȳ_r, Q = 1 − Σ_s c_s c_sᵀ, every root; b_Θ,sr = τ_sr on
//!    each rotating pair, in [`rotating_pairs`]' order. A caller's extra
//!    orbital right-hand side e at a scale s joins last, b_o += s e: the
//!    **folded solve** (`docs/nevpt2_gradient.md`, "The coupling").
//! 6. **The Z-vector**, [`BlockTenants::solve`](fb_mcscf::zvector::BlockTenants::solve) at one column on the
//!    caller's H̃ at the weights, its unreduced residual held to the
//!    tolerance: (Z, z, Θ) in the solve's coordinates, folded the sum of
//!    the functional's and s times e's, the solve being linear. Tenants
//!    laid out with `coupled` ([`Spans::qd`](super::Spans::qd)) take
//!    [`coupled::Tenants::solve`](fb_mcscf::coupled::Tenants::solve) at one column instead, diag(H₀) its CI
//!    rows' preconditioner, the same multipliers by another route; it
//!    takes no rotation rows, dynamic weights or start.
//! 7. **The gate** (the module's "The symmetry gate") at the mix's and
//!    ζ's RDMs plus z's transition RDMs at the weights, Θ folded into z
//!    (z_r += Θ_sr c_s, z_s −= Θ_sr c_r), its core ω times, A^Z at the
//!    weighted RDMs; its residues are [`QdLagrangian::asymmetry`]. A
//!    folded solve skips it: its (Z, z, Θ) are not this Lagrangian's.
//!
//! At one root of weight 1 and W = \[1\] it is [`Tenants::lagrangian`]'s
//! arithmetic: `qd_adjoint` is `sc_adjoint`'s, no pair, and g^ρ the
//! CASSCF's own gradient.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};

use super::forward::inputs_at;
use super::w_checks::{check_w, uniform_w};
use super::{
    Adjoints, GPU0, Point, QdGiven, QdLagrangian, Response, Seed, Solved, Tenants, not_streamed,
};
use crate::integrals::{Streamed, StreamedBars};
use crate::nevpt2::adjoint::{
    BMo, BPieces, BRead, LambdaAt, LambdaMo, WalkOnto, lent, other_target,
};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, SeedHandoff};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::EnergyBars;

impl<'a> Tenants<'a> {
    /// The QD Lagrangian in the W form (the module's "The QD Lagrangian in
    /// the W form") at the orbitals `c` (`n_ao × n_mo`), the core
    /// Hamiltonian `h_ao`, `h_mo` and `b_mo` as [`Self::lagrangian`] takes
    /// them, the state average's `roots`, unit vectors side by side in the
    /// full layout over `strings`, at `weights` with their `energies`, and
    /// the caller's symmetric `w` (`n²`, `W_MN` at `M + n N`), with the QD
    /// walk `walk` (`qd_adjoint`'s, handed gpu0 first). `relaxed` is H̃ at
    /// the weights, `diagonal` H's diagonal over the pairs; `tolerance` is
    /// `[casscf] response_tolerance`. The sums' h̄, Λ and X go into
    /// `h_bar`, `lambda` and `x`; A and ȳ + y^c (every root's) stay in the
    /// tenants. z^c into `inactive` (`n_mo²`), Z into `z_o` (the pairs), z
    /// into `z_c` (every root's, the full layout), Θ into `theta` (a
    /// rotating pair each) and ζ into `zeta` (every pair r < s, 0 at a
    /// rotating one). The manager holds [`Self::lagrangian`]'s and
    /// [`Self::gate`]'s leasts. E\[W\]'s builders are not run again after a
    /// [`Self::qd_forward`] over the same inputs ([`Self::qd_forward`]'s
    /// note). With `extra`, (e, s), e over the packed pairs, the solve is
    /// the folded one (the module's step 5): s e joins b_o, and the gate's
    /// blocks are zeros, the first such call on the tenants warning. From
    /// `start`, an earlier call's (Z, z, Θ) handed back, the solve starts
    /// at that λ₀ ([`BlockTenants::solve`]'s start; with `extra`, the
    /// folded column's); `None` starts it from zero.
    ///
    /// # Errors
    /// `InvalidConfig`, before anything is enqueued, for a W not n², not
    /// finite, not symmetric to 1e-12 or of a trace other than 1 or 0, or
    /// a weight under 1e-8; `Numerical` for two equal-weight roots under
    /// 1e-8 hartree apart, or a Z-vector whose unreduced residual is past
    /// `tolerance`; `InvalidConfig` naming the coupled solve, before
    /// anything is enqueued, on tenants laid out with it for weights that
    /// rotate a pair, a `start`, or [`Self::qd_lagrangian_dynamic`]'s
    /// weights; [`coupled::Tenants::solve`]'s; `qd_adjoint`'s, the walk's, [`orbital_source`]'s,
    /// [`zc::multipliers`]', [`zc::adjoint_batched`]'s, [`fock::build`]'s and
    /// [`BlockTenants::solve`]'s; a read's or an enqueue's failure.
    ///
    /// # Panics
    /// If the tenants are not the QD layout ([`Spans::qd`]'s, or
    /// [`Spans::new`]'s over several roots). If an earlier read through the
    /// tenants failed, which took a host end with it; `qd_adjoint`'s, [`orbital_source`]'s and
    /// [`BlockTenants::solve`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve and the outputs"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_lagrangian<'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        let len = lambda.len();
        self.qd_body(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BRead::Lent(b_mo.into())),
            (strings, (roots, parity)),
            (weights, energies, w),
            |gpu, built, _, bars, onto, handoff, host, scratch| match onto {
                WalkOnto::Whole(lambda, frozen) => {
                    walk(gpu, built, bars, (lambda, frozen), handoff, host, scratch)
                }
                WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
            },
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), x),
            (inactive, z_o, z_c, theta, zeta),
            (None, extra, start),
        )
    }

    /// [`Self::qd_lagrangian`] at a dynamically weighted average
    /// (`docs/nevpt2_gradient.md`, "Dynamic weights"; the module's "Dynamic
    /// weights"): `weights` the converged ones at `energies`, and `dynamic`
    /// the weight function, G and the roots' Z-vectors as
    /// [`BlockTenants::solve_transposed`] takes them. q, the solve in the
    /// gradient's orientation and u join the fixed-weight steps, and the
    /// derivative pass's mix is ρ + q + u ([`QdLagrangian::mix`]).
    ///
    /// # Errors
    /// [`Self::qd_lagrangian`]'s, and [`BlockTenants::solve_transposed`]'s
    /// `Numerical` naming β for a singular `1 + M W′ᵀ`.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve and the outputs"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[debug_requires(
        eq!(dynamic.weights.1, energies)
            && eq!(dynamic.gradients.len(), self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_lagrangian_dynamic<'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: &Dynamic<'_>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        let len = lambda.len();
        self.qd_body(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BRead::Lent(b_mo.into())),
            (strings, (roots, parity)),
            (weights, energies, w),
            |gpu, built, _, bars, onto, handoff, host, scratch| match onto {
                WalkOnto::Whole(lambda, frozen) => {
                    walk(gpu, built, bars, (lambda, frozen), handoff, host, scratch)
                }
                WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
            },
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), x),
            (inactive, z_o, z_c, theta, zeta),
            (Some(dynamic), extra, start),
        )
    }

    /// [`Self::qd_lagrangian`], or with `dynamic` weights
    /// [`Self::qd_lagrangian_dynamic`], with Λ on the host and B_cv, B_vc
    /// and B_cc never on gpu0, as [`Self::lagrangian_rows`] is
    /// [`Self::lagrangian`], over the streamed tenants
    /// ([`Spans::streamed`]'s): E\[W\] backwards by
    /// [`qd_adjoint::qd_adjoint_streamed`] over B on its host end with its
    /// pieces ([`BPieces`]), the walk
    /// handed the [`Streamed`] source and the [`StreamedBars`] target, Λ
    /// into `lambda` (`n_aux n_mo²` on the host) a run of its rows at a
    /// time, z^c's Λ^Φ onto it a batch of aux rows at a time, and the
    /// orbital source reading it where it lies.
    ///
    /// # Errors
    /// `InvalidConfig` for tenants not the streamed layout or B whole on
    /// gpu0; [`Self::qd_lagrangian`]'s and
    /// [`Self::qd_lagrangian_dynamic`]'s,
    /// [`qd_adjoint::qd_adjoint_streamed`]' in place of `qd_adjoint`'s.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao² and h n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve, the outputs and the weights"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_lagrangian_rows<'r, 'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BPieces<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut [EnergyBars<'_>],
            &mut StreamedBars<'_, PinnedScratch<'a, f64>>,
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            impl LambdaMo,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: Option<&Dynamic<'_>>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>>
    where
        'a: 'r,
    {
        if self.stage.is_none() {
            return Err(not_streamed());
        }
        self.qd_body(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BRead::Owned(b.into())),
            (strings, (roots, parity)),
            (weights, energies, w),
            |gpu, built, source, bars, onto, handoff, host, scratch| match (onto, source) {
                (WalkOnto::Streamed(target), Some(source)) => {
                    walk(gpu, built, source, bars, target, handoff, host, scratch)
                }
                _ => Err(other_target()),
            },
            (relaxed, diagonal, tolerance),
            (h_bar, lambda.at(), x),
            (inactive, z_o, z_c, theta, zeta),
            (dynamic, extra, start),
        )
    }

    /// [`Self::qd_lagrangian_rows`] under the uniform perturber space
    /// (`docs/nevpt2_gradient.md`, "The uniform perturber space"), over
    /// [`Spans::streamed`]'s tenants at one seed, their walk's room
    /// [`qd_adjoint::uniform_streamed_scratch`]'s: E\[W\] backwards is
    /// [`qd_adjoint::qd_adjoint_uniform_streamed`], `walk` its walk handed
    /// gpu0 first: E\[W\]'s reference block taken whole and every pair's
    /// ζ_sr 2 W_rs. At a state's W the equal-weight pairs take no
    /// multiplier of their own, their max |τ| reported
    /// ([`QdLagrangian::tau`]) and their CASSCF gap divided by nothing; at
    /// a coupling's W^PQ (trace 0, the core off) an equal-weight pair's
    /// ζ_sr is 2 W_rs − τ_sr / (E_s − E_r).
    /// Every other argument and the answer are
    /// [`Self::qd_lagrangian_rows`]', `extra` its folded solve.
    ///
    /// # Errors
    /// `InvalidConfig`, before anything is enqueued, for a W neither a
    /// state's (trace 1, W² = W within 1e-12) nor a coupling's (trace 0);
    /// at a coupling's, `Numerical` naming both roots for an equal-weight
    /// pair under 1e-8 hartree apart; [`Self::qd_lagrangian_rows`]', and
    /// [`qd_adjoint::qd_adjoint_uniform_streamed`]'s in place of the
    /// state-specific adjoint's.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao² and h n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve, the outputs and the weights"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub fn qd_lagrangian_uniform_rows<'r, 'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BPieces<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &[EnergyInputs<'_>],
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut [EnergyBars<'_>],
            &mut StreamedBars<'_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            impl LambdaMo,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: Option<&Dynamic<'_>>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>>
    where
        'a: 'r,
    {
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = uniform_w(w, weights)?;
        let f = self.f;
        let mut b: BPieces<'_, '_, _> = b.into();
        let b_len = f.counts.aux * f.n_mo() * f.n_mo();
        let b_host = BMo::Host(lent(b.end, b_len)?);
        let at = inputs_at(h_mo, b_host, strings.0, strings.1, roots);
        // The uniform adjoint builds the arrays again: at a held forward's
        // inputs to the same values, which keeps its note.
        let note = (self.forward.take()).filter(|was| was.held && was.at == at);
        let stage = self.stage.as_mut().ok_or_else(not_streamed)?;
        let slot = crate::integrals::streamed_scratch(&f.counts, f.tile_bytes);
        let mut slots = part_mut(&mut stage.slots, 0, 4 * slot);
        let [first, second] = &mut stage.ends;
        let len = weights.len() * self.dim;
        let backwards = {
            let _backwards = scope!("E[W] backwards");
            let gpu: &GpuResources = held.gpu(GPU0);
            qd_adjoint::qd_adjoint_uniform_streamed(
                gpu,
                &f,
                weights,
                (h_mo, b.reborrow()),
                strings,
                (&roots, parity),
                |built, pairs, source, bars, target, host, scratch| {
                    walk(gpu, built, pairs, source, bars, target, host, scratch)
                },
                (&mut self.arrays, &mut self.bars),
                (&mut *h_bar, lambda.at(), &mut part_mut(&mut self.y, 0, len)),
                &mut self.host,
                (&mut slots, [first, second]),
                &mut self.scratch,
            )?
        };
        self.forward = note;
        let point = Point {
            manager,
            dims,
            basis,
            c,
            h_ao,
            h_mo,
            strings,
            roots,
            weights,
            energies,
        };
        self.rest(
            QdGiven {
                held,
                point,
                b: BRead::Owned(b),
                w,
            },
            Seed {
                at: 0,
                backwards,
                omega,
                uniform: true,
            },
            Response {
                relaxed,
                diagonal,
                tolerance,
                dynamic,
                start,
                extra,
            },
            Adjoints {
                h_bar,
                lambda: lambda.at(),
                x,
            },
            Solved {
                inactive,
                z_o,
                z_c,
                theta,
                zeta,
            },
        )
    }

    /// E\[W\] backwards over several seeds W^s at once, the first part of
    /// [`Self::qd_lagrangian_rows`] (the module's "The QD Lagrangian in the
    /// W form", steps 1 and 2) over the streamed tenants
    /// ([`Spans::streamed`]'s at as many seeds or more): each `ws[s]`
    /// refused as the Lagrangian refuses W, then
    /// [`qd_adjoint::qd_adjoint_streamed_seeds`]' builders and one walk
    /// `walk` over every seed (`sc_effective_hamiltonian_adjoint_seeds` or
    /// `pc_effective_hamiltonian_adjoint_seeds` at the `ws`, handed gpu0
    /// first), seed s's Λ into `lambdas[s]`, the first seed's h̄ into
    /// `h_bar` and the second's, and each seed's ȳ, into the tenants. Each
    /// seed's [`Self::qd_rest_rows`] then reads its answer, the first's
    /// first, before another backwards or Lagrangian writes the tenants.
    /// The forward's note is [`Self::qd_lagrangian`]'s.
    ///
    /// # Errors
    /// `InvalidConfig`, before anything is enqueued, for tenants not the
    /// streamed layout or laid out for fewer seeds, B whole on gpu0, or a
    /// W [`Self::qd_lagrangian`] refuses; the builders' and the walk's.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(eq!(weights.len(), self.roots), "a weight a root")]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(eq!(ws.len(), lambdas.len()), "a Λ a seed")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each and h n_mo²"
    )]
    #[debug_requires(
        h_bar.len() == self.f.n_mo() * self.f.n_mo() && lambdas.iter().all(|l| l.len() == self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "h̄ is n_mo² and each seed's Λ n_aux n_mo²"
    )]
    #[track_caller]
    pub fn qd_backwards_rows<'r, 'b, T: Clone>(
        &mut self,
        held: &mut Held<'_>,
        (h_mo, b): (
            Part<'_, f64>,
            impl Into<BPieces<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, ws): (&[f64], &[&[f64]]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut [&mut [EnergyBars<'_>]],
            &mut [&mut StreamedBars<'_, PinnedScratch<'a, f64>>],
            &mut SeedHandoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (h_bar, lambdas): (&mut impl DeviceSliceMut<f64>, &mut [impl LambdaMo]),
    ) -> Result<Vec<QdAdjoint<T>>>
    where
        'a: 'r,
    {
        if self.stage.is_none() {
            return Err(not_streamed());
        }
        for w in ws {
            check_w(w, weights)?;
        }
        let mut h_held = self.h_held.take();
        let mm = h_bar.len();
        let hs = std::iter::once(part_mut(h_bar, 0, mm));
        let mut outs: Vec<(PartMut<'_, f64>, LambdaAt<'_>)> = (hs
            .chain(h_held.as_mut().map(|h| part_mut(h, 0, mm))))
        .zip(lambdas.iter_mut())
        .map(|(h, l)| (h, l.at()))
        .collect();
        if outs.len() < ws.len() {
            self.h_held = h_held;
            return Err(Error::config(format!(
                "nevpt2 QD Lagrangian: {} seeds over tenants laid out for {}",
                ws.len(),
                self.seeds
            )));
        }
        let got = self.backwards(
            held,
            (h_mo, BRead::Owned(b.into())),
            (strings, (roots, parity)),
            weights,
            |gpu, built, source, sets, ontos, handoff, host, scratch| {
                let source = source.ok_or_else(other_target)?;
                let mut targets = Vec::new();
                for onto in ontos {
                    match onto {
                        WalkOnto::Streamed(target) => targets.push(target),
                        WalkOnto::Whole(..) | WalkOnto::Bars(_) => return Err(other_target()),
                    }
                }
                walk(
                    gpu,
                    built,
                    source,
                    sets,
                    &mut targets,
                    handoff,
                    host,
                    scratch,
                )
            },
            &mut outs,
        );
        drop(outs);
        self.h_held = h_held;
        let (walked, epsilon, each) = got?;
        Ok(each
            .into_iter()
            .map(|(gamma_bar, weight_bars)| QdAdjoint {
                walked: walked.clone(),
                epsilon: epsilon.clone(),
                gamma_bar,
                weight_bars,
            })
            .collect())
    }

    /// The rest of [`Self::qd_lagrangian_rows`] at one seed `w` after
    /// [`Self::qd_backwards_rows`] (the module's "The QD Lagrangian in the
    /// W form", steps 3 to 7): `(seed, backwards)` the seed's place among
    /// that call's `ws` and its answer, `lambda` the seed's Λ it left, `b`
    /// B lent or its pinned host end with its pieces ([`BRead`]), and
    /// `h_bar` the first seed's h̄ (the second's copied into it from the
    /// tenants first); every other argument and the answer
    /// [`Self::qd_lagrangian_rows`]'. Over one seed the two calls are
    /// [`Self::qd_lagrangian_rows`].
    ///
    /// # Errors
    /// [`Self::qd_lagrangian_rows`]' past E\[W\] backwards.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(lt!(seed, self.seeds), "the seed is among the tenants'")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao² and h n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the seed, the solve, the outputs and the weights"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the point's fields, as the Lagrangian takes them"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_rest_rows<'r, 'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BRead<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (strings, roots): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        (seed, backwards): (usize, QdAdjoint<T>),
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            impl LambdaMo,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: Option<&Dynamic<'_>>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>>
    where
        'a: 'r,
    {
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = check_w(w, weights)?;
        if let Some(h_held) = self.h_held.as_ref().filter(|_| seed > 0) {
            let len = h_bar.len();
            (held.gpu(GPU0).stream()).copy_device(&mut part_mut(h_bar, 0, len), h_held)?;
        }
        let point = Point {
            manager,
            dims,
            basis,
            c,
            h_ao,
            h_mo,
            strings,
            roots,
            weights,
            energies,
        };
        self.rest(
            QdGiven {
                held,
                point,
                b: b.into(),
                w,
            },
            Seed {
                at: seed,
                backwards,
                omega,
                uniform: false,
            },
            Response {
                relaxed,
                diagonal,
                tolerance,
                dynamic,
                start,
                extra,
            },
            Adjoints {
                h_bar,
                lambda: lambda.at(),
                x,
            },
            Solved {
                inactive,
                z_o,
                z_c,
                theta,
                zeta,
            },
        )
    }
}
