//! Runs the roots' stages over the body's tenants: the state-specific
//! classes root by root, and QD-NEVPT2's couplings and effective
//! Hamiltonian.

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::blas_extent;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;

#[cfg(doc)]
use super::Spans;
use super::body::{Body, Ctx};
use super::couplings::{Qd, effective_hamiltonian};
use super::root::{
    Root, canonical_fock, classes, fock_rdms, integrals, mo_blocks_and_h2e, root_rdms,
};
use super::{GPU0, QdResults, Reference, Results, Tenants};
#[cfg(doc)]
use crate::nevpt2::qd_adjoint;

impl Tenants<'_> {
    /// Every root's classes into `results` (the module's stages), over
    /// `reference` with the GPU guards and the manager's in `held`, its CI
    /// vectors over `alpha` and `beta`, the device copies of the sets the
    /// spans were laid out for.
    ///
    /// # Errors
    /// The manager calls', an enqueue's, a read's, the canonicalization's
    /// (`Numerical` for an eigensolve's flag), `rdm3`'s and the walks':
    /// PC's refusal of a class among them, the step's error.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(results.correlation.len(), self.spans.shape.roots)
            && eq!(results.classes.len(), 8 * self.spans.shape.roots)
            && eq!(results.norms.len(), 8 * self.spans.shape.roots)
            && eq!(results.dropped.len(), 8 * self.spans.shape.roots),
        "an energy a root, eight classes a root"
    )]
    pub fn roots(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        results: &mut Results<'_>,
    ) -> Status {
        self.run(reference, held, sets, results, None)
    }

    /// QD-NEVPT2 of the roots together (`docs/nevpt2.md`, "QD-NEVPT2"),
    /// over tenants laid out by [`Spans::quasi_degenerate`]: the core and
    /// the virtuals canonicalized once over the state-averaged Fock F^I +
    /// F^A(Σ_r w_r γ_r) at `weights`, one set of orbitals, blocks and
    /// h2e every root shares (a frozen core frozen as the module's "The
    /// frozen core" has it); each root's own RDMs; the diagonal call
    /// ([`crate::nevpt2::qd::sc_effective_hamiltonian`] or
    /// [`crate::nevpt2::qd::pc_effective_hamiltonian`]) once, its elements each
    /// root's classes on the shared orbitals, into `results`; then per
    /// unordered pair I < J the transition dm1, dm2 and dm3 of (I, J) by
    /// `trans_rdm3` and of (J, I) as their indices reversed ([`qd_adjoint::reversed`](crate::nevpt2::qd_adjoint)),
    /// and the pair's call with the kets passed back; and
    /// H_eff = E_I δ_IJ + ½ (C_IJ + C_JI), E the reference's `energies`,
    /// and its eigensolve, into `qd`. Over [`Spans::uniform`]'s tenants
    /// the diagonal call and the pairs' are one: per unordered pair I < J
    /// the transition dm1, dm2, dm3, f3ca and f3ac of (I, J) by
    /// `trans_rdm3_f3`, and of (J, I) the RDMs reversed and the f3s by
    /// [`crate::intermediates`]' reversal, over no determinant, then
    /// [`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`] at the model
    /// space's h whole ([`qd_adjoint::active_hamiltonian`]
    /// over every pair), each root's classes its diagonal element's.
    ///
    /// # Errors
    /// [`Self::roots`]', `trans_rdm3`'s, the couplings' (a PC refusal
    /// naming the class and the state among them), and `Numerical` for
    /// H_eff's eigensolve flag.
    ///
    /// # Panics
    /// If the tenants were not laid out by [`Spans::quasi_degenerate`], or
    /// an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(weights.len(), self.spans.shape.roots)
            && eq!(energies.len(), self.spans.shape.roots),
        "a weight and an energy a root"
    )]
    #[debug_requires(
        eq!(qd.heff.len(), self.spans.shape.roots.pow(2))
            && eq!(qd.eigenvalues.len(), self.spans.shape.roots)
            && eq!(qd.eigenvectors.len(), self.spans.shape.roots.pow(2)),
        "H_eff and its eigenvectors n², its eigenvalues n"
    )]
    pub fn quasi_degenerate(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        (weights, energies): (&[f64], &[f64]),
        results: &mut Results<'_>,
        qd: &mut QdResults<'_>,
    ) -> Status {
        let qd = Qd {
            weights,
            energies,
            out: qd,
        };
        self.run(reference, held, sets, results, Some(qd))
    }
    /// [`Self::roots`]' and [`Self::quasi_degenerate`]'s body: QD's where
    /// `qd` holds its weights, energies and results.
    fn run(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        results: &mut Results<'_>,
        qd: Option<Qd<'_, '_>>,
    ) -> Status {
        let (scratch, mut me) = (self.scratch, self.spans);
        let mut naf = me.naf.take().map(|spans| spans.carve(scratch));
        let (m, a, roots) = (me.shape.n, me.shape.a, me.shape.roots);
        let mut ctx = Ctx {
            scratch,
            shape: me.shape,
            counts: me.shape.counts(),
            pc: me.pc,
            reference,
            sets,
        };
        let (mut body, ends, mut qd_spans) = Body::carve(scratch, me);

        // Once: the active-space integrals, F^I and δ.
        let once = scope!(info, "integrals");
        integrals(&ctx, held, &mut body, ends)?;
        drop(once);

        let ai = blas_extent("nevpt2 state: n_act²", a * a)?;
        let mm = blas_extent("nevpt2 state: n_mo²", m * m)?;
        let mut own = qd_spans.as_mut().map(|q| {
            let own: Vec<[DeviceScratch<'_, f64>; 5]> = std::mem::take(&mut q.own)
                .into_iter()
                .map(|o| o.map(|span| scratch.device(GPU0, span)))
                .collect();
            own
        });
        for r in 0..roots {
            let root = scope!(info, "root");
            // 1–3: the root's RDMs, its Fock and the orbitals over it; for
            // QD once, over the state average.
            let shared = qd.is_none() || r == 0;
            let average = qd.as_ref().filter(|_| shared).map(|q| q.weights);
            fock_rdms(&ctx, held, &mut body, average, r)?;
            if shared {
                canonical_fock(&ctx, held, &mut body, ai, mm)?;
                ctx.counts = mo_blocks_and_h2e(&ctx, held, &mut body, naf.as_mut())?;
            }
            let at = Root {
                r,
                qd: qd.is_some(),
            };
            root_rdms(&ctx, held, &mut body, own.as_mut().map(|o| &mut o[r]), at)?;
            if qd.is_none() {
                classes(&ctx, held, &mut body, results, r)?;
            }
            drop(root);
        }
        let (Some(qd), Some(spans), Some(own)) = (qd, qd_spans, own) else {
            return Ok(());
        };
        let gpu = held.gpu(GPU0);
        effective_hamiltonian(&ctx, gpu, &mut body, spans, &own, results, qd)
    }
}
