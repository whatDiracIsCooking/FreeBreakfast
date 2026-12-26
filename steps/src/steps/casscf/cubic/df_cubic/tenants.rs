//! The step's scratch on gpu0 and the host's first derivatives `k3`
//! reads.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet, StringSpans};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, Part};
use fb_core_gpu::turn_read;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::df_cubic::{K3AverageSpans, K3Spans};
use fb_mcscf::df_hessian::FirstDerivatives;
use fb_mcscf::orbital_pairs::Pairs;

use super::super::{Average, average};
use crate::Nevpt2Step;
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian_shell::HessianShellOutput;
use crate::steps::selection::Space;

/// The step's scratch on gpu0: [`K3Spans`]' first (at a state average's
/// root [`K3AverageSpans`]' past them, carved before them),
/// then the root's strings, γ, Γ and the RDMs' work on the device and γ's
/// and Γ's host ends; at a state average's root also K on the device and
/// z's share's host ends: the transition's γ and Γ, the average's,
/// F\[I^(x)\] at the transition, at the average and along K, and z, its
/// orbital and CI parts read back.
pub(crate) struct Tenants {
    pub(crate) k3: K3Spans,
    pub(crate) former: Option<K3AverageSpans>,
    pub(crate) strings: StringSpans,
    pub(crate) gamma: Span<f64>,
    pub(crate) gamma2: Span<f64>,
    pub(crate) rdm: Span<f64>,
    pub(crate) h_gamma: Span<f64>,
    pub(crate) h_gamma2: Span<f64>,
    pub(crate) kappa: Span<f64>,
    pub(crate) share: [Span<f64>; 7],
    pub(crate) z: [Span<f64>; 3],
    pub(crate) bytes: (usize, usize),
}

/// [`Tenants`] at the space and its strings, the walk a run of every atom,
/// past what `device` and `pinned` hold (fresh layouts for the step's own
/// scratch, past the roots before it for `casscf_cubic_roots`'): a
/// narrower run holds no less, k = 3's every-coordinate S^x and W^z being
/// its largest tenants.
///
/// # Errors
/// [`K3Spans::new`]'s or [`K3Spans::averaged`]'s, [`K3AverageSpans::new`]'s
/// and [`Pairs::new`]'s.
pub(crate) fn tenants(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    average: Option<&Average>,
    (device, pinned): (&mut Layout, &mut Layout),
) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, nc, a) = (dims.n_ao, space.n_core, space.n_act);
    let dim = sets.0.count() * sets.1.count();
    let at = (&dims.eri, dims.n_atom);
    let (k3, former) = match average {
        None => (
            K3Spans::new(
                (&mut *device, &mut *pinned),
                at,
                (n, nc, a),
                sets,
                dims.n_atom,
            )?,
            None,
        ),
        // z's share's body past k3's, both carved from the one lease.
        Some(s) => {
            let layouts = (&mut *device, &mut *pinned);
            let k3 = K3Spans::averaged(layouts, at, (n, nc, a), sets, dims.n_atom)?;
            let layouts = (&mut *device, &mut *pinned);
            let former =
                K3AverageSpans::new(layouts, at, (n, nc, a), sets, &s.weights, dims.n_atom)?;
            (k3, Some(former))
        }
    };
    let strings = StringSpans::new(device, pinned, sets, true);
    // z's share, past one root alone.
    let (k, r, theta) = average.map_or((0, 1, 0), |s| (1, s.weights.len(), s.slots()));
    let (m, n3) = (n, 3 * dims.n_atom);
    let count = Pairs::new(m, nc, a)?.count();
    let size = count + dim * r + theta;
    let stack = k * n3 * m * m;
    let mut t = Tenants {
        k3,
        former,
        strings,
        gamma: device.span(a * a),
        gamma2: device.span(a.pow(4)),
        rdm: device.span(rdm::scratch_len(a, dim)),
        h_gamma: pinned.span(a * a),
        h_gamma2: pinned.span(a.pow(4)),
        kappa: device.span(k * m * m),
        share: [
            k * a * a,
            k * a.pow(4),
            k * a * a,
            k * a.pow(4),
            stack,
            stack,
            stack,
        ]
        .map(|l| pinned.span(l)),
        z: [k * size, k * count, k * dim * r].map(|l| pinned.span(l)),
        bytes: (0, 0),
    };
    t.bytes = (device.bytes(), pinned.bytes());
    Ok(t)
}

/// The host's first derivatives from `hessian_shell`'s store, or built
/// past its host cap (`charges` given), as [`k3`](fb_mcscf::df_cubic::k3) reads them.
pub(crate) struct FromStore<'a> {
    pub(crate) shared: &'a Shared,
    pub(crate) aux: &'a BasisSet,
    pub(crate) store: &'a HessianShellOutput,
    pub(crate) charges: Option<Vec<PointCharge>>,
}

impl FirstDerivatives for FromStore<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let atoms = 0..self.shared.dims.n_atom;
        metric_first_gather(self.aux, self.store.metric_first(), m1);
        match self.charges {
            Some(_) => overlap_derivative_into(&self.shared.basis, atoms, s_x),
            None => (self.store.layout()).gather_invariant(self.store.overlap_first(), atoms, s_x),
        }
    }

    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let basis = &self.shared.basis;
        match &self.charges {
            Some(charges) => {
                kinetic_derivative_into(basis, atoms.clone(), hx);
                potential_en_derivative_into(basis, charges, atoms.clone(), vx);
            }
            None => {
                let layout = self.store.layout();
                layout.gather_invariant(self.store.kinetic_first(), atoms.clone(), hx);
                layout.gather_potential_en(self.store.potential_first(), atoms.clone(), vx);
            }
        }
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// The run's [`Average`] ([`average`]); beside `[nevpt2]` over one root
/// that root at weight 1, whose relaxed density is the Lagrangian's (the
/// module doc's).
///
/// # Errors
/// [`average`]'s.
pub(super) fn relaxed(shared: &Shared, converged: Option<&[f64]>) -> Result<Option<Average>> {
    let one = shared.options::<CasscfStep>().nroots == 1;
    if one && shared.config.written::<Nevpt2Step>() {
        return Ok(Some(Average {
            weights: Vec::from([1.0]),
            root: 0,
            dynamic: None,
        }));
    }
    average(shared, converged)
}

/// γ and Γ of the `roots` at the weights `rho`, formed on gpu0 in
/// `[γ, Γ, work]` and read into their host ends `into`, which come back.
///
/// # Errors
/// [`rdm12`](fb_ci::rdm::rdm12)'s and the reads' failure.
pub(super) fn mixed<'s>(
    gpu: &GpuResources,
    (sets, rho, roots): (
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        &[f64],
        Part<'_, f64>,
    ),
    [mut gamma, mut gamma2, mut work]: [DeviceScratch<'s, f64>; 3],
    into: (PinnedScratch<'s, f64>, PinnedScratch<'s, f64>),
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    rdm::rdm12(
        gpu,
        sets,
        CiLayout::Full,
        rho,
        &roots,
        &mut gamma,
        &mut gamma2,
        &mut work,
    )?;
    let stream = gpu.stream();
    let reads = (stream.download(into.0, &gamma)?).join(stream.download(into.1, &gamma2)?)?;
    turn_read!(reads)
}
