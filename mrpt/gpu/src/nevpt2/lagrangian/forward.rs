//! Runs E\[W\]'s builders and the caller's forward QD walk on the tenants,
//! and keeps the note of what they left in the arrays.
//!
//! **The state form** is [`state`](crate::lagrangian::state)'s W. H_eff is the functional's own:
//! [`Tenants::qd_forward`] runs E\[W\]'s builders and the caller's forward
//! QD walk on the same tenants first (`cpp-final`'s `qd_sc_lagrangian`,
//! its step 1).

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part_mut};
use fb_core_gpu::scope;

use super::{Forward, Tenants, not_streamed};
use crate::integrals::{BMo, BPieces, Streamed, lent};
use crate::nevpt2::adjoint::source;
use crate::nevpt2::qd_adjoint::{self, QdBuilt};

/// Where a QD build's inputs lie, [`Forward::at`]'s.
pub(super) fn inputs_at(
    h_mo: Part<'_, f64>,
    b_mo: BMo<'_>,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    roots: Part<'_, f64>,
) -> [(usize, usize); 5] {
    let b = match b_mo {
        BMo::Device(b) => b.as_ptr().addr(),
        BMo::Host(b) => b.as_ptr().addr(),
    };
    [
        (h_mo.as_ptr().addr(), h_mo.len()),
        (b, b_mo.len()),
        (std::ptr::from_ref(alpha).addr(), 0),
        (std::ptr::from_ref(beta).addr(), 0),
        (roots.as_ptr().addr(), roots.len()),
    ]
}

impl<'a> Tenants<'a> {
    /// Holds the note the last QD forward left ([`Self::qd_forward`]), if
    /// any: a QD Lagrangian reading its arrays then does not end it, and a QD
    /// forward over the same places and weights walks over them without
    /// building again, until a build into the arrays at other inputs ends
    /// it. The caller leaves what lies at the forward's inputs, h, B, the
    /// strings and the roots, as it is while it holds: the note knows
    /// where they lie, not what.
    pub fn hold_forward(&mut self) {
        if let Some(was) = self.forward.as_mut() {
            was.held = true;
        }
    }

    /// E\[W\]'s elements forward (the module's "The state form"): `qd_adjoint`'s
    /// builders over `h_mo`, `b_mo` and the state average's `roots` at
    /// `weights`, as [`Self::qd_lagrangian`] takes them, into the tenants'
    /// arrays, then the caller's forward QD walk `walk`
    /// (`sc_effective_hamiltonian` or `pc_effective_hamiltonian` over
    /// [`QdBuilt::pairs`]), handed `gpu` first, with the tenants' host end
    /// and scratch. The
    /// elements it returns give H_eff = E δ + ½ (C + Cᵀ), whose eigenvectors
    /// [`state`] turns into the W [`Self::qd_lagrangian`] is then called at:
    /// the same functional at the same orbitals, so H_eff is the one the
    /// Lagrangian differentiates. The tenants keep where `h_mo`, `b_mo`,
    /// `strings` and `roots` lie, `weights` and ε_SA, and the next QD
    /// Lagrangian over the same places and weights reads these arrays
    /// rather than building them again: between the two calls the caller
    /// leaves what lies there as it is. Any other build into the arrays,
    /// and that Lagrangian, end the note, unless the caller holds it
    /// ([`Self::hold_forward`]): then every QD Lagrangian, and every QD
    /// forward, over the same places and weights reads these arrays, the
    /// forward walking over them without building.
    ///
    /// # Errors
    /// `qd_adjoint`'s builders' and the walk's.
    ///
    /// # Panics
    /// `qd_adjoint`'s builders'.
    #[debug_requires(eq!(weights.len(), self.downstream.roots), "a weight a root")]
    #[debug_requires(self.downstream.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.downstream.roots * self.downstream.dim)
            && eq!(h_mo.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "the roots a CI vector each, h n_mo² and B n_aux n_mo²"
    )]
    #[track_caller]
    pub fn qd_forward<'b, T>(
        &mut self,
        gpu: &GpuResources,
        (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        weights: &[f64],
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
    ) -> Result<T> {
        let at = inputs_at(h_mo, b_mo.into(), strings.0, strings.1, roots);
        let held = (self.forward.as_ref())
            .filter(|was| was.held && was.at == at && was.weights == weights)
            .map(|was| was.epsilon.clone());
        let qd = if let Some(epsilon) = held {
            qd_adjoint::held(
                &self.downstream.f,
                false,
                weights.len(),
                &self.arrays,
                epsilon,
            )?
        } else {
            let _builders = scope!("builders forward");
            self.forward = None;
            let qd = qd_adjoint::builders(
                gpu,
                &self.downstream.f,
                weights,
                (h_mo, b_mo),
                strings,
                (&roots, parity),
                &mut self.arrays,
                &mut self.downstream.host,
                &mut self.downstream.scratch,
            )?;
            self.forward = Some(Forward {
                at,
                weights: weights.to_vec(),
                epsilon: qd.epsilon().to_vec(),
                held: false,
            });
            qd
        };
        let _walk = scope!("walk forward");
        let len = self.downstream.scratch.len();
        walk(
            gpu,
            &qd,
            &mut self.downstream.host,
            &mut part_mut(&mut self.downstream.scratch, 0, len),
        )
    }

    /// [`Self::qd_forward`] over the streamed tenants ([`Spans::streamed`]'s):
    /// [`qd_adjoint::builders_streamed`] over B on its host end (`b`,
    /// `[p][q][Q]` over every orbital, with its pieces: [`BPieces`]), then
    /// the walk, handed the [`Streamed`] source it reads the blocks through:
    /// B_aa, B_ca and B_va in the arrays, B_cv and B_vc from `b` through the
    /// tenants' stage.
    ///
    /// # Errors
    /// `InvalidConfig` for tenants not the streamed layout;
    /// [`qd_adjoint::builders_streamed`]' and the walk's.
    ///
    /// # Panics
    /// [`qd_adjoint::builders_streamed`]'.
    #[debug_requires(eq!(weights.len(), self.downstream.roots), "a weight a root")]
    #[debug_requires(self.downstream.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.downstream.roots * self.downstream.dim)
            && eq!(h_mo.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "the roots a CI vector each and h n_mo²"
    )]
    #[track_caller]
    pub fn qd_forward_rows<'r, 'b, T>(
        &mut self,
        gpu: &GpuResources,
        (h_mo, b): (
            Part<'_, f64>,
            impl Into<BPieces<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        weights: &[f64],
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
    ) -> Result<T>
    where
        'a: 'r,
    {
        let Some(stage) = self.stage.as_mut() else {
            return Err(not_streamed());
        };
        let b: BPieces<'_, '_, _> = b.into();
        let b_len =
            self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo();
        let at = inputs_at(
            h_mo,
            BMo::Host(lent(b.end, b_len)?),
            strings.0,
            strings.1,
            roots,
        );
        let held = (self.forward.as_ref())
            .filter(|was| was.held && was.at == at && was.weights == weights)
            .map(|was| was.epsilon.clone());
        let qd = if let Some(epsilon) = held {
            qd_adjoint::held(
                &self.downstream.f,
                true,
                weights.len(),
                &self.arrays,
                epsilon,
            )?
        } else {
            let _builders = scope!("builders forward");
            self.forward = None;
            let qd = qd_adjoint::builders_streamed(
                gpu,
                &self.downstream.f,
                weights,
                (h_mo, lent(b.end, b_len)?),
                strings,
                (&roots, parity),
                &mut self.arrays,
                &mut self.downstream.host,
                &mut self.downstream.scratch,
            )?;
            self.forward = Some(Forward {
                at,
                weights: weights.to_vec(),
                epsilon: qd.epsilon().to_vec(),
                held: false,
            });
            qd
        };
        // The source's slots, the stage's first half.
        let len = stage.slots.len() / 2;
        let mut slots = part_mut(&mut stage.slots, 0, len);
        let [end, _] = &mut stage.ends;
        let side = stage.beside.map(|[up, _]| up);
        let source = source(&qd.built.shape, &qd.built, b, &mut slots, end, side);
        let _walk = scope!("walk forward");
        let len = self.downstream.scratch.len();
        walk(
            gpu,
            &qd,
            &source,
            &mut self.downstream.host,
            &mut part_mut(&mut self.downstream.scratch, 0, len),
        )
    }
}
