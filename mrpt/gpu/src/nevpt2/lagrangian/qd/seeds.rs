//! Runs the streamed QD Lagrangian's two parts apart: E\[W\] backwards over
//! several seeds at once, then each seed's rest.
//!
//! [`Tenants::qd_backwards_rows`] is steps 1 and 2 of the parent's "The QD
//! Lagrangian in the W form" over every seed, one walk, and
//! [`Tenants::qd_rest_rows`] steps 3 to 7 at one of them.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};

use super::super::w_checks::check_w;
use super::super::{
    Adjoints, GPU0, Point, QdGiven, QdLagrangian, Response, Seed, Solved, States, Tenants,
    not_streamed,
};
use crate::functional::{LambdaAt, LambdaMo};
use crate::inputs::EnergyBars;
use crate::integrals::{BPieces, BRead, Streamed, StreamedBars};
use crate::nevpt2::adjoint::{WalkOnto, other_target};
use crate::nevpt2::qd_adjoint::{QdAdjoint, QdBuilt, SeedHandoff};

impl<'a> Tenants<'a> {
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
    #[debug_requires(eq!(weights.len(), self.downstream.roots), "a weight a root")]
    #[debug_requires(self.downstream.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(eq!(ws.len(), lambdas.len()), "a Λ a seed")]
    #[debug_requires(
        eq!(roots.len(), self.downstream.roots * self.downstream.dim)
            && eq!(h_mo.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "the roots a CI vector each and h n_mo²"
    )]
    #[debug_requires(
        h_bar.len() == self.downstream.f.n_mo() * self.downstream.f.n_mo() && lambdas.iter().all(|l| l.len() == self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo()),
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
                self.downstream.seeds
            )));
        }
        let got = self.backwards(
            held,
            h_mo,
            BRead::Owned(b.into()),
            &States {
                strings,
                roots,
                parity,
                weights,
            },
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
        eq!(weights.len(), self.downstream.roots) && eq!(energies.len(), self.downstream.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.downstream.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(lt!(seed, self.downstream.seeds), "the seed is among the tenants'")]
    #[debug_requires(
        eq!(roots.len(), self.downstream.roots * self.downstream.dim)
            && eq!(c.len(), dims.n_ao * self.downstream.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao² and h n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.downstream.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(lambda.len(), self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(x.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(z_o.len(), self.downstream.count)
            && eq!(z_c.len(), self.downstream.roots * self.downstream.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.downstream.roots * (self.downstream.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.downstream.count * self.downstream.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.downstream.count),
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
        self.downstream
            .refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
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
