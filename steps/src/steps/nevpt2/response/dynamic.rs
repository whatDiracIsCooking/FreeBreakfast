//! What dynamic weights add to `nevpt2_response`'s QD state
//! (`docs/nevpt2_gradient.md`, "Dynamic weights"): G, every root's
//! orbital gradient g_r at its own RDMs (on tenants of its own, since H
//! holds the step's weighted ones), and one Z-vector a root at it,
//! [`fb_mcscf::dynamic_response`]'s solves as `casscf_response`'s are; then
//! [`fb_mcscf::zvector::Dynamic`] over them for
//! [`fb_mcscf::nevpt2::lagrangian::Tenants::qd_lagrangian_dynamic`], whose
//! q, transposed solve and u make the mix ρ + q + u the derivative pass
//! takes; of a coupling, [`Roots::correct`]: d^CAS's and d^PT2's u at
//! their own right-hand sides and their multipliers moved by it; in a
//! module of its own beside the step, and what the step keeps, [`kept`].

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::nevpt2::adjoint::BMo;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::Dynamic;

pub(super) mod kept;

use super::walks::backwards;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;

/// The dynamic weights' tenants of the step's scratch: on gpu0 a root's
/// γ and Γ, `rdm12`'s scratch, [`fock::build`]'s matrices and scratch, G
/// (`count` a root), [`dynamic_response::Spans`]' (the Z-vector's and the
/// dots'), the roots' z_o (`count` a root) and z_c (`nroots · dim` a
/// root); pinned the build's energy end and the roots' Θ, a rotation a
/// pair of roots a root.
pub(in crate::steps::nevpt2) struct Spans {
    spans: dynamic_response::Spans,
    weights: DynamicWeights,
    gamma: (Span<f64>, Span<f64>),
    rdm: Span<f64>,
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    h_energy: Span<f64>,
    gradients: Span<f64>,
    z_o: Span<f64>,
    z_c: Span<f64>,
    h_theta: Span<f64>,
}

impl Spans {
    /// With `[casscf] dynamic_weights_beta` over two roots or more, the
    /// tenants after what `device` and `pinned` hold, over `n` orbitals
    /// (every one an AO's) of which `n_act` active, for `roots` roots of
    /// CI vectors `dim` long and `count` packed pairs; none at fixed
    /// weights or one root.
    ///
    /// # Errors
    /// `InvalidConfig` for a β `DynamicWeights` refuses.
    pub(super) fn new(
        shared: &Shared,
        (device, pinned): (&mut Layout, &mut Layout),
        (n, a): (usize, usize),
        (roots, dim, count): (usize, usize, usize),
    ) -> Result<Option<Spans>> {
        let casscf = shared.options::<CasscfStep>();
        let Some(weights) = casscf.dynamic_weights()?.filter(|_| roots > 1) else {
            return Ok(None);
        };
        Ok(Some(Spans {
            gamma: (device.span(a * a), device.span(a.pow(4))),
            rdm: device.span(rdm::scratch_len(a, dim)),
            matrices: [n * n, n * n, n * n, count].map(|len| device.span(len)),
            fock: device.span(fock::scratch_len(n, n, a)),
            h_energy: pinned.span(2),
            spans: dynamic_response::Spans::new(device, pinned, count, roots),
            weights,
            gradients: device.span(count * roots),
            z_o: device.span(count * roots),
            z_c: device.span(roots * dim * roots),
            h_theta: pinned.span(roots * roots * (roots - 1) / 2),
        }))
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    pub(in crate::steps::nevpt2) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Roots<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Roots {
            tenants: self.spans.carve(scratch),
            weights: self.weights,
            gamma: (dev(self.gamma.0), dev(self.gamma.1)),
            rdm: dev(self.rdm),
            matrices: self.matrices.map(dev),
            fock: dev(self.fock),
            h_energy: Some(scratch.pinned(GPU0, self.h_energy)),
            gradients: dev(self.gradients),
            z_o: dev(self.z_o),
            z_c: dev(self.z_c),
            theta: scratch.pinned(GPU0, self.h_theta),
        }
    }
}

/// The roots' side of the dynamic weights, carved: G and the roots'
/// Z-vectors, which [`Roots::solve`] leaves, and the tenants it takes G on.
pub(in crate::steps::nevpt2) struct Roots<'a> {
    tenants: dynamic_response::Tenants<'a>,
    weights: DynamicWeights,
    gamma: (DeviceScratch<'a, f64>, DeviceScratch<'a, f64>),
    rdm: DeviceScratch<'a, f64>,
    matrices: [DeviceScratch<'a, f64>; 4],
    fock: DeviceScratch<'a, f64>,
    h_energy: Option<PinnedScratch<'a, f64>>,
    gradients: DeviceScratch<'a, f64>,
    z_o: DeviceScratch<'a, f64>,
    z_c: DeviceScratch<'a, f64>,
    theta: PinnedScratch<'a, f64>,
}

/// A QD state's dynamic weights as `qd::solve` takes them: the carved
/// [`Roots`], and the point's space (core, active) and active-space
/// integrals (E_core and the manager's `ActiveSpaceInto`).
pub(super) type Weighted<'a, 'i> = (Roots<'a>, ((usize, usize), (f64, &'i ActiveSpaceInto<'i>)));

impl Roots<'_> {
    /// G, then every root's Z-vector: root r's g_r at its own RDMs over
    /// `strings` from `vectors`, every root's full layout side by side
    /// (`rdm12` at e_r, then [`fock::build`] at the CASSCF's `c` and the
    /// core Hamiltonian `h`, both on gpu0, over `space`'s core and active
    /// orbitals and its active-space integrals), then
    /// [`dynamic_response::Tenants::solve`] on `relaxed` at G, which probes
    /// H̃ first, H's diagonal over the pairs `diagonal`, each to
    /// `tolerance`; each solve's true residual into `residuals`, in the
    /// roots' order.
    ///
    /// # Errors
    /// `rdm12`'s, [`fock::build`]'s, a copy's enqueue failure, and
    /// [`dynamic_response::Tenants::solve`]'s: the probe's `Divergence` for
    /// a saddle H̃, and a solve's.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the energy's host end
    /// with it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the roots and the solve"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the point's fields, as the calls take them"
    )]
    pub(in crate::steps::nevpt2) fn solve(
        &mut self,
        (manager, (dims, basis)): (&EriManager, (&EriDims, &BasisSet)),
        held: &mut Held<'_>,
        ((c, h), (strings, vectors), space): (
            (Part<'_, f64>, Part<'_, f64>),
            ((&DeviceStringSet, &DeviceStringSet), &Part<'_, f64>),
            ((usize, usize), (f64, &ActiveSpaceInto<'_>)),
        ),
        relaxed: &mut RelaxedHessian<'_, '_>,
        (diagonal, tolerance): (&[f64], f64),
        residuals: &mut [f64],
    ) -> Status {
        let ((n_core, a), integrals) = space;
        let (roots, n) = (residuals.len(), dims.n_ao);
        let count = self.gradients.len() / roots;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, n * n),
            active: part_mut(active, 0, n * n),
            generalized: part_mut(generalized, 0, n * n),
            gradient: part_mut(gradient, 0, count),
        };
        let mut one_hot: Vec<f64> = (0..roots).map(|_| 0.0).collect();
        for r in 0..roots {
            one_hot.fill(0.0);
            one_hot[r] = 1.0;
            let (gamma, gamma2) = (&mut self.gamma.0, &mut self.gamma.1);
            let on = held.gpu(GPU0);
            rdm::rdm12(
                on,
                strings,
                CiLayout::Full,
                &one_hot,
                vectors,
                gamma,
                gamma2,
                &mut self.rdm,
            )?;
            let end = self.h_energy.take().expect("the energy's host end is home");
            let (_, end) = fock::build(
                manager,
                (dims, basis),
                held,
                (h, c, n),
                (n_core, a),
                integrals,
                (
                    part(&self.gamma.0, 0, a * a),
                    part(&self.gamma.1, 0, a.pow(4)),
                ),
                (&mut self.fock, end),
                &mut matrices,
            )?;
            self.h_energy = Some(end);
            let into = &mut part_mut(&mut self.gradients, r * count, count);
            (held.gpu(GPU0).stream()).copy_device(into, &matrices.gradient)?;
        }
        let solved = self.tenants.solve(
            held,
            relaxed,
            (&part(&self.gradients, 0, self.gradients.len()), diagonal),
            tolerance,
            (&mut self.z_o, &mut self.z_c),
            &mut self.theta[..],
        )?;
        for (to, solved) in residuals.iter_mut().zip(&solved) {
            *to = solved.residual;
        }
        Ok(())
    }

    /// The weights' term over the roots at `energies`, the CASSCF's, as
    /// the QD Lagrangian takes it: W′ there, G and the roots' Z-vectors.
    pub(in crate::steps::nevpt2) fn dynamic<'d>(&'d self, energies: &'d [f64]) -> Dynamic<'d> {
        Dynamic {
            weights: (self.weights, energies),
            gradients: part(&self.gradients, 0, self.gradients.len()),
            z: (
                part(&self.z_o, 0, self.z_o.len()),
                part(&self.z_c, 0, self.z_c.len()),
                &self.theta[..],
            ),
        }
    }

    /// A coupling's piece at dynamic weights (`docs/nevpt2_gradient.md`,
    /// "The coupling", its dynamically weighted paragraph): its fixed-weight
    /// multipliers `z_o`, `z_c` and Θ `theta` moved by its own u at its
    /// orbital right-hand side `b`, the roots' at `energies`
    /// ([`dynamic_response::Tenants::correct`] over G and the roots'
    /// Z-vectors); u back.
    ///
    /// # Errors
    /// [`dynamic_response::Tenants::correct`]'s.
    pub(super) fn correct(
        &mut self,
        held: &mut Held<'_>,
        energies: &[f64],
        b: &Part<'_, f64>,
        (z_o, z_c, theta): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, &mut [f64]),
    ) -> Result<Vec<f64>> {
        self.tenants.correct(
            held,
            (self.weights, energies),
            (&self.gradients, b),
            (
                part(&self.z_o, 0, self.z_o.len()),
                part(&self.z_c, 0, self.z_c.len()),
                &self.theta[..],
            ),
            (z_o, z_c, theta),
        )
    }
}

/// Where the Lagrangian writes Λ: on gpu0, another step's pair loop's, or
/// on the host, the step's `Output`'s (`Tenants::qd_lagrangian_rows`).
pub(in crate::steps::nevpt2) enum LambdaEnd<'x, 'y> {
    Device(&'x mut DeviceScratch<'y, f64>),
    Host(&'x mut [f64]),
}

impl<'x, 'y> From<&'x mut DeviceScratch<'y, f64>> for LambdaEnd<'x, 'y> {
    fn from(lambda: &'x mut DeviceScratch<'y, f64>) -> Self {
        LambdaEnd::Device(lambda)
    }
}

impl<'x> From<&'x mut [f64]> for LambdaEnd<'x, '_> {
    fn from(lambda: &'x mut [f64]) -> Self {
        LambdaEnd::Host(lambda)
    }
}

/// The QD Lagrangian at W = `w` over the walk [`backwards`]:
/// [`Tenants::qd_lagrangian`], or with `dynamic` the weights' term
/// [`Tenants::qd_lagrangian_dynamic`], each with Λ on gpu0, or
/// [`Tenants::qd_lagrangian_rows`] with Λ on the host ([`LambdaEnd`]), the steps' tests' control
/// (`DYNAMIC_CORRECTIONS_OFF`) dropping q and u there; `qd::solve`'s call,
/// its arguments as those take them.
///
/// # Errors
/// The two calls'.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, W, the walk, the solve and the outputs"
)]
#[allow(
    clippy::type_complexity,
    reason = "the Lagrangian's arguments, as it takes them"
)]
pub(super) fn lagrangian<'a>(
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    point: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, BMo<'_>),
    (strings, vectors): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
    (weights, energies, w): (&[f64], &[f64], &[f64]),
    (pc, counts, host_info, info): (
        Option<f64>,
        &Counts,
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
    ),
    solve: (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    (h_bar, lambda, x): (
        &mut DeviceScratch<'_, f64>,
        LambdaEnd<'_, '_>,
        &mut DeviceScratch<'_, f64>,
    ),
    into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64]),
    dynamic: Option<&Dynamic<'_>>,
) -> Result<QdLagrangian<()>> {
    // The walk, spelled at each call so that its closure takes the
    // Lagrangian's higher-ranked signature.
    // `walk!(source)`, the rows form's, reads the streamed source; else the builders' own blocks.
    macro_rules! walk {
        ($($source:ident)?) => {
            |gpu, built, $($source,)? bars, lambda, handoff, host, scratch| {
                let blocks = walk!(@blocks built $($source)?);
                let (at, ends) = ((lambda, handoff, host, scratch), (&mut *host_info, &mut *info));
                backwards(pc, w, (gpu, counts, (built, blocks), bars), at, ends)
            }
        };
        (@blocks $built:ident) => { &$built.blocks() };
        (@blocks $built:ident $source:ident) => { $source };
    }
    let roots = (strings, vectors);
    let at_w = (weights, energies, w);
    let lambda = match lambda {
        LambdaEnd::Host(lambda) => {
            lagrange.without_q_and_u =
                dynamic.is_some() && crate::steps::casscf::hessian::corrections_off();
            return lagrange.qd_lagrangian_rows(
                manager,
                at,
                held,
                point,
                roots,
                at_w,
                walk!(source),
                solve,
                (h_bar, lambda, x),
                into,
                dynamic,
            );
        }
        LambdaEnd::Device(lambda) => lambda,
    };
    let adjoint = (h_bar, lambda, x);
    match dynamic {
        Some(d) => {
            lagrange.without_q_and_u = crate::steps::casscf::hessian::corrections_off();
            lagrange.qd_lagrangian_dynamic(
                manager,
                at,
                held,
                point,
                roots,
                at_w,
                walk!(),
                solve,
                adjoint,
                into,
                d,
            )
        }
        None => lagrange.qd_lagrangian(
            manager,
            at,
            held,
            point,
            roots,
            at_w,
            walk!(),
            solve,
            adjoint,
            into,
        ),
    }
}
