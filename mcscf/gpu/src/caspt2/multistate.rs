//! XMS, XDW and RMS of a reference's roots together on gpu0
//! (`docs/caspt2.md`, "The multistate forms"): the body of `[caspt2]
//! multistate`, [`super::state`]'s stages run once a rotated state
//! over XMS's model space and [`super::xdw`]'s weights. Over the
//! reference's `(h, B)` in its orbitals, its CI vectors and the weights:
//!
//! 1. F^I once; the roots' γ^IJ ([`super::model_dm1`]), the Fock of
//!    their average at the reference's weights ([`super::average_dm1`]),
//!    the model Fock F_IJ over it ([`super::model_fock`]), U
//!    ([`super::rotation`]) and the rotated roots ([`super::rotate`]);
//!    their γ̃^IJ, H_ĨĨ the diagonal of Uᵀ diag(E) U, and XDW's ω at ζ
//!    ([`super::xdw::weights`]), RMS's at ζ = ∞;
//! 2. per rotated state J̃: its frame from the Fock of XMS's average, or
//!    of ω's row J over the γ̃_K, its RDMs, E0 at its own γ̃ and its solve,
//!    the state-specific stages; then C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ for every other
//!    Ĩ over that frame, its ket's ([`super::couplings`]);
//! 3. H_eff over diag(E), U and C, and its eigenpairs
//!    ([`super::effective_hamiltonian`]).
//!
//! **A RAS reference** (`docs/caspt2.md`, "The multistate forms") takes
//! this path with its spec ([`Spans::restricted`]): its roots are the
//! space's CI vectors in block order over string sets whose α copy carries
//! the space's tables, so γ^IJ and the couplings' transition RDMs are
//! `fb-ci`'s over the space's blocks at the extended space, and a rotated
//! state is a vector of the space. F_IJ, and so U, is over XMS's Fock with
//! f_tu whole, OpenMolcas's order; each rotated state's H0, E0 and
//! couplings are over its frame's F̂′ ([`super::block_diagonal`]), XMS's
//! average's or ω's row's.
//!
//! A state's error carries it (`caspt2 state j`). Its scratch is the
//! caller's step scratch, [`Spans::new`]'s, the state-specific tenants
//! with the work region and the host end widened for the couplings and
//! γ^IJ, beside the rotated roots, U and γ^IJ's two ends.

use contracts::debug_requires;
use fb_ci::rdm::{Parity, scratch_len};
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, syevd_lwork};
use fb_core_gpu::{scope, turn_read};

use super::state::{self, Reference, restricted_dimensions};
use super::{
    CLASSES, EffectiveHamiltonian, Options, Shift, Space, average_dm1, couplings_scratch,
    effective_hamiltonian, model_dm1, model_dm1_len, model_fock, rotate, rotation, xdw,
};
use crate::nevpt2::pc;
use crate::ras;

/// gpu0, where it runs.
const GPU0: usize = 0;

/// The multistate result (`docs/caspt2.md`, "What a run writes").
#[derive(Clone, Debug, PartialEq)]
pub struct Results {
    /// U, row-major `U[J n + I]` = U_JI ([`super::rotation`]'s).
    pub rotation: Vec<f64>,
    /// XDW's and RMS's ω, row-major `n²`; none for XMS.
    pub omega: Option<Vec<f64>>,
    /// Each rotated state's own, its total H_ĨĨ plus its E2.
    pub states: Vec<state::Results>,
    /// H_eff, its reference block and its eigenpairs.
    pub heff: EffectiveHamiltonian,
}

/// The tenants of the caller's scratch on gpu0 (the module's).
pub struct Spans {
    state: state::Spans,
    /// The rotated roots, `roots dim`.
    rotated: Span<f64>,
    /// U on the device and on the host, `roots²`.
    u: Span<f64>,
    host_u: Span<f64>,
    /// γ^IJ, then γ̃^IJ, on the device and on the host.
    dm1: Span<f64>,
    host_dm1: Span<f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, as
    /// [`state::Spans::new`]'s for `roots` roots of `dim` determinants,
    /// tiles `width` wide, over `space`, `lwork` syevd's work at an order:
    /// the work region and the host end at least the couplings'
    /// ([`super::couplings_scratch`]) and γ^IJ's (`fb_ci::rdm::scratch_len`),
    /// and the module's own beside them.
    ///
    /// # Errors
    /// [`state::Spans::new`]'s and [`super::couplings_scratch`]'s.
    #[debug_requires(le!(1, space.counts.act) && le!(1, roots), "an active space and a root")]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        space: Space,
        (dim, roots, width): (usize, usize, usize),
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        Spans::sized(device, pinned, space, (dim, roots, width), None, lwork)
    }

    /// [`Spans::new`]'s tenants over the RAS reference `spec`, for `roots`
    /// roots of its space's CI vectors in block order, their RDMs' tiles
    /// `width` rows of its extended space wide, as
    /// [`state::Spans::restricted`]'s: γ^IJ's and the couplings' scratch
    /// over the extended space's rows.
    ///
    /// # Errors
    /// [`Spans::new`]'s, and the space's refusals
    /// (`fb_mcscf::casci::determinants`').
    #[debug_requires(le!(1, space.counts.act) && le!(1, roots), "an active space and a root")]
    #[debug_requires(
        eq!(spec.ras().iter().sum::<usize>(), space.counts.act),
        "the spec is over the active orbitals"
    )]
    pub fn restricted(
        device: &mut Layout,
        pinned: &mut Layout,
        space: Space,
        spec: &ras::Spec,
        (roots, width): (usize, usize),
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        let [dim, extended] = restricted_dimensions(spec)?;
        let at = (dim, roots, width);
        Spans::sized(device, pinned, space, at, Some((*spec, extended)), lwork)
    }

    /// The tenants of [`Spans::new`] at `(dim, roots, width)`, over a RAS
    /// reference's spec and extended space with `ras`.
    fn sized(
        device: &mut Layout,
        pinned: &mut Layout,
        space: Space,
        (dim, roots, width): (usize, usize, usize),
        ras: Option<(ras::Spec, usize)>,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        let a = space.counts.act;
        // The rows γ^IJ's D and the couplings' Φ walk.
        let rows = ras.map_or(dim, |(_, extended)| extended);
        let largest = (CLASSES.iter())
            .map(|&k| pc::sizes(k, &space.counts).0)
            .max()
            .unwrap_or(1);
        let classes = syevd_lwork(1..=largest, &mut lwork)?;
        let (work, host) = couplings_scratch(&space, rows, Parity::None, classes)?;
        let least = (work.max(scratch_len(a, rows)), host);
        let at = (dim, roots, width);
        let state = state::Spans::sized(device, pinned, space, at, ras, lwork, least)?;
        let pairs = model_dm1_len(roots, a);
        Ok(Spans {
            state,
            rotated: device.span(roots * dim),
            u: device.span(roots * roots),
            host_u: pinned.span(roots * roots),
            dm1: device.span(pairs),
            host_dm1: pinned.span(pairs),
        })
    }

    /// The tenants of `scratch` on gpu0, carved once a body by
    /// [`Tenants::states`].
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'a>) -> Tenants<'a> {
        Tenants {
            spans: self,
            scratch,
        }
    }
}

/// The body's tenants ([`Spans::carve`]).
pub struct Tenants<'a> {
    spans: Spans,
    scratch: &'a Lease<'a>,
}

impl Tenants<'_> {
    /// The multistate CASPT2 of `reference`'s roots (the module's stages)
    /// at `shift` and `ipea`, each solve stopped by `options`, on `gpu`,
    /// gpu0's guard, its CI vectors over `sets`, the device copies of the
    /// string sets the spans were laid out for: XMS with `zeta` none, its
    /// average at `weights`, the reference's; XDW at `zeta`, RMS at
    /// `f64::INFINITY`, which read no weights.
    ///
    /// # Errors
    /// An enqueue's or a read's; [`super::rotation`]'s
    /// `Numerical` for a degenerate pair; a state's,
    /// [`state::Tenants::roots`]' for one root, carrying the rotated
    /// state; and [`super::couplings`]'.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(reference.vectors.len(), self.spans.state.shape().1 * self.spans.state.shape().0)
            && eq!(reference.energies.len(), self.spans.state.shape().1)
            && eq!(weights.len(), self.spans.state.shape().1),
        "a vector, an energy and a weight a root"
    )]
    #[debug_requires(
        eq!(sets.0.dimensions(), self.spans.state.dimensions()),
        "the sets carry the RAS space's tables exactly when the spans are over one"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the reference, its form and the solve's"
    )]
    pub fn states(
        self,
        gpu: &GpuResources,
        reference: &Reference<'_>,
        (weights, zeta): (&[f64], Option<f64>),
        sets: (&DeviceStringSet, &DeviceStringSet),
        (shift, ipea): (Shift, f64),
        options: &Options,
    ) -> Result<Results> {
        let (scratch, me) = (self.scratch, self.spans);
        let ((dim, n), a) = (me.state.shape(), me.state.space().counts.act);
        let (energies, parity) = (reference.energies, reference.parity);
        let mut rotated = scratch.device(GPU0, me.rotated);
        let mut u_dev = scratch.device(GPU0, me.u);
        let mut dm1 = scratch.device(GPU0, me.dm1);
        let host_dm1 = scratch.pinned(GPU0, me.host_dm1);
        let mut body = me.state.body(scratch);
        let hb = (&reference.h, &reference.b);

        let once = scope!(info, "integrals");
        body.inactive(gpu, hb)?;
        drop(once);

        // 1: the model space, U, the rotated roots and ω.
        let stage = scope!(info, "rotation");
        let vectors = &reference.vectors;
        let (gamma, host_dm1) = model_dm1(
            gpu,
            sets,
            CiLayout::Full,
            (n, dim),
            vectors,
            &mut dm1,
            body.ends().0,
            host_dm1,
        )?;
        let average = average_dm1(&gamma, weights);
        let xms = body.frame(gpu, hb, &average)?;
        let (_, u) = rotation(&model_fock(&xms, &gamma, n), n)?;
        let host_u = scratch.pinned(GPU0, me.host_u);
        let up = rotate(gpu, (n, dim), &u, host_u, &mut u_dev, vectors, &mut rotated)?;
        let _host_u = turn_read!(up)?;
        let (tilde, _) = model_dm1(
            gpu,
            sets,
            CiLayout::Full,
            (n, dim),
            &rotated,
            &mut dm1,
            body.ends().0,
            host_dm1,
        )?;
        let h_diag: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| u[j * n + i].powi(2) * energies[j]).sum())
            .collect();
        let omega = zeta.map(|z| xdw::weights(&h_diag, z));
        stage.end([gpu.stream()])?;

        // 2: each rotated state in its own frame, then its column of C.
        #[allow(
            clippy::disallowed_methods,
            reason = "n states' results, the multistate answer's host rows"
        )]
        let mut states = Vec::with_capacity(n);
        let mut c: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
        for j in 0..n {
            let root = scope!(info, "root");
            let density = match &omega {
                None => average.clone(),
                Some(w) => average_dm1(&tilde, &w[j * n..(j + 1) * n]),
            };
            let ket = part(&rotated, j * dim, dim);
            let mut one = || -> Result<state::Results> {
                let (results, solved, canonical) = body.state(
                    gpu,
                    hb,
                    (&ket, parity, h_diag[j]),
                    sets,
                    Some(&density[..a * a]),
                    (shift, ipea),
                    options,
                )?;
                c[j * n + j] = solved.e2;
                let stage = scope!(info, "couplings");
                for i in (0..n).filter(|&i| i != j) {
                    let bra = part(&rotated, i * dim, dim);
                    let ij =
                        body.couplings(gpu, (&canonical, &solved), (sets, parity), (&bra, &ket))?;
                    c[i * n + j] = ij.iter().sum();
                }
                stage.end([gpu.stream()])?;
                Ok(results)
            };
            states.push(one().map_err(|e: Error| e.with_context(format!("caspt2 state {j}")))?);
            drop(root);
        }

        // 3: H_eff over the input roots' diag(E).
        let r: Vec<f64> = (0..n * n)
            .map(|ij| match ij / n == ij % n {
                true => energies[ij / n],
                false => 0.0,
            })
            .collect();
        Ok(Results {
            heff: effective_hamiltonian(&r, &u, &c),
            rotation: u,
            omega,
            states,
        })
    }
}
