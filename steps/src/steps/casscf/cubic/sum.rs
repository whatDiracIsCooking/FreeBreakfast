//! `Cubic<Casscf>`, the CASSCF's `cubic`, an impl of its own beside the
//! SCF's (`docs/casscf_cubic.md`, "Steps", "Config"), on gpu0 under its
//! lock: the four groups' sum, `df_cubic`'s k = 3 and
//! `casscf_cubic_response`'s k = 2, 1 and 0, at dynamic weights root I's
//! term T_I in eq. dw's sum over `casscf_cubic_roots`' roots
//! ([`fb_mcscf::df_cubic::dynamic()`]); its largest asymmetry, its
//! symmetrized form and its sum rule (`fb_recipes::harmonic::cubic`'s
//! [`symmetrize`] and [`sum_rule`]), then the normal-mode constants at
//! the `hessian` step's harmonic analysis, as `Cubic<Scf>` takes them.
//!
//! **Its files** are `Cubic<Scf>`'s, on by default: `cubic.npy`,
//! `cubic.json` with `root`, at a state average `weights` (at dynamic
//! weights the converged ones, and `beta`),
//! `response_residual` and `residual_estimate` beside the SCF's fields
//! and, under `[cubic]
//! terms`, `cubic_e3.npy` to `cubic_e0.npy` and each group's norm, whole,
//! since the CASSCF's groups do not split into Coulomb and exchange.
//! Beside `[nevpt2]` the NEVPT2 cubic's body ([`nevpt2_sum`]) in their
//! place, its terms' files and its keys in `cubic.json`.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{
    Demands, Held, Placement, Read, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::scope;
use fb_mcscf::cubic::dynamic::Roots;
use fb_mcscf::df_cubic::dynamic;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_recipes::harmonic::cubic::{sum_rule, symmetrize};

use super::response::{CasscfCubicResponseOutput, CasscfCubicResponseStep};
use super::roots::CasscfCubicRootsStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::casscf::hessian::sum::CasscfHessianRecord;
use crate::steps::cubes::CubicTable;
use crate::steps::cubic::{Cubic, CubicOutput, GROUPS, budgeted, cubic_files, cubic_lines, modes};
use crate::steps::densities::{Casscf, Method, Scf};
use crate::steps::df_cubic::DfCubic;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::{Hessian, HessianOutput};
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::cubic::response::Nevpt2CubicResponseStep;
use crate::steps::nevpt2::cubic::skeleton::Nevpt2CubicSkeletonStep;
use crate::steps::nevpt2::cubic::sum as nevpt2_sum;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::{Entry, StepKind};

/// The CASSCF's `cubic` step (`[cubic]` beside `[casscf]`): one root's
/// `E_I^xyz = Σ_k E_k`, k = 3, 2, 1, 0, `(3 n_atom)³` in hartree/bohr³ at
/// `(x 3 n_atom + y) 3 n_atom + z`, symmetrized, and its constants in the
/// Hessian's normal modes.
impl Step<MainBus> for Cubic<Casscf> {
    const NAME: &'static str = "cubic";
    type Output = CubicOutput;
    type Reads = (
        CasscfStep,
        CasscfHessianResponseStep,
        Hessian<Casscf>,
        DfCubic<Casscf>,
        Option<CasscfCubicResponseStep>,
        Option<CasscfCubicRootsStep>,
        Option<Nevpt2CubicSkeletonStep>,
        Option<Nevpt2CubicResponseStep>,
        Option<Nevpt2HessianResponseStep>,
        Option<Nevpt2EigenvectorResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CubicOutput> {
        &bus.cubic
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// At a QD state eq. qd3's inputs (`nevpt2_sum::demands`).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        nevpt2_sum::demands(shared, on);
    }

    /// `Cubic<Scf>`'s: the harmonic analysis's and the transform's scratch
    /// on gpu0 and its lock; the tensor, the constants, the modes and the
    /// frequencies and, under `[cubic] terms`, the four groups on the heap,
    /// and at dynamic weights the converged weights.
    ///
    /// Beside `[nevpt2]`, the NEVPT2 cubic's (`nevpt2::cubic::sum`'s
    /// `mem_budget`).
    ///
    /// # Errors
    /// `Cubic<Scf>`'s.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CubicOutput> {
        if shared.config.written::<Nevpt2Step>() {
            return nevpt2_sum::mem_budget(shared, budget);
        }
        let root = shared.options::<Self>().root.unwrap_or(0);
        let mut out = budgeted(shared, budget, (None, Some(root)), &GROUPS)?;
        let casscf = shared.options::<CasscfStep>();
        out.dynamic = (casscf.dynamic_weights_beta)
            .filter(|_| casscf.nroots > 1)
            .map(|beta| (beta, budget.heap(casscf.nroots)));
        Ok(out)
    }

    /// The groups' sum, its checks and its symmetrized form on the host;
    /// then the harmonic analysis of the Hessian and the transform on
    /// gpu0. Beside `[nevpt2]`, the NEVPT2 cubic's
    /// (`nevpt2::cubic::sum`'s `compute`).
    ///
    /// # Errors
    /// The analysis's failures, its eigensolve's `Numerical`; an
    /// enqueue's or the read's; `InvalidConfig` with a plan without the
    /// method's steps; the wrapper names the step.
    fn compute(
        out: &mut CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        if view.shared().config.written::<Nevpt2Step>() {
            return nevpt2_sum::compute(out, view, held, scratch);
        }
        {
            let _sum = scope!("sum and symmetrize");
            sum(out, view)?;
        }
        let _modes = scope!(info, "normal modes");
        let hessian = view.read(Hessian::<Casscf>(PhantomData));
        out.residuals = Some(residuals(view, &hessian, &out.total)?);
        let response = cubic_response(view)?;
        out.averaged = (!response.zx_products().is_empty()).then(|| {
            (
                response.zx_products().iter().sum(),
                response.phi().zip(response.chi()),
            )
        });
        modes(out, view.shared(), hessian.total(), held, scratch)
    }

    /// The tensor and its two checks read by the generic load, then
    /// transformed into the normal modes again.
    ///
    /// # Errors
    /// The generic load's; [`Self::compute`]'s of the transform.
    fn load(
        out: &mut CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        let _modes = scope!(info, "normal modes");
        let hessian = view.read(Hessian::<Casscf>(PhantomData));
        modes(out, view.shared(), hessian.total(), held, scratch)
    }

    fn write(
        out: &CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The four groups' sum into `out`, each group under `[cubic] terms`, its
/// asymmetry, its symmetrized form and its sum rule; at dynamic weights
/// the sum is root I's term T_I, and the total eq. dw's over it and each
/// root's D_xyz E_s and scalars, with the converged weights recorded.
///
/// # Errors
/// β's refusal ([`DynamicWeights::new`]).
fn sum(out: &mut CubicOutput, view: &View<'_, MainBus, Cubic<Casscf>>) -> Status {
    let k3 = view.read(DfCubic::<Casscf>(PhantomData));
    let response = cubic_response(view)?;
    let groups = [k3.k3(), response.e2(), response.e1(), response.e0()];
    let x = 3 * view.shared().dims.n_atom;
    for (i, v) in out.total.iter_mut().enumerate() {
        *v = groups.iter().map(|g| g[i]).sum();
    }
    if let Some(slabs) = out.groups.as_deref_mut() {
        for (slab, group) in slabs.chunks_exact_mut(x * x * x).zip(groups) {
            slab.copy_from_slice(group);
        }
    }
    if let (Some(roots), Some((beta, weights))) = (
        view.read_optional(CasscfCubicRootsStep),
        out.dynamic.as_mut(),
    ) {
        let casscf = view.read(CasscfStep);
        weights.copy_from_slice(casscf.weights());
        let scalars = Roots {
            energies: casscf.energies(),
            energy_x: roots.de_x(),
            energy_xy: roots.de_xy(),
            a: roots.a(),
            a_x: roots.a_x(),
            a_xy: roots.a_xy(),
        };
        let thirds: Vec<&[f64]> = roots.de_xyz().chunks_exact(x * x * x).collect();
        let total = dynamic(DynamicWeights::new(*beta)?, &scalars, (&out.total, &thirds));
        out.total.copy_from_slice(&total);
    }
    out.asymmetry = symmetrize(&mut out.total, x);
    out.sum_rule = sum_rule(&out.total, x);
    Ok(())
}

/// "The residuals"' worked `‖A⁻¹‖` (`docs/casscf_cubic.md`), the least
/// its estimate takes.
pub(crate) const A_INVERSE_NORM: f64 = 20.0;

/// `‖Σ_r (a_r − w_r) g_r‖`, `at` the weights a and `held` w, every root's
/// g_r in `gradients`, a root after another.
pub(crate) fn weights_residual(at: &[f64], held: &[f64], gradients: &[f64]) -> f64 {
    let count = gradients.len() / held.len();
    (0..count)
        .map(|i| {
            let roots = at.iter().zip(held).enumerate();
            let sum: f64 = roots
                .map(|(r, (a, w))| (a - w) * gradients[r * count + i])
                .sum();
            sum * sum
        })
        .sum::<f64>()
        .sqrt()
}

/// "The residuals"' τ, the largest unreduced residual of the CP columns
/// and at a state average's root of z^x, and estimate S of what the solves
/// and the converged point leave in `total`: the first-order solves
/// through the second-order responses, on `hessian`'s scale, and the
/// CASSCF's ‖g‖, at dynamic weights with the held weights' residual, and
/// the Z-vector's residual, which stay on every derivative, through the
/// third-order ones, on `total`'s.
fn residuals(
    view: &View<'_, MainBus, Cubic<Casscf>>,
    hessian: &HessianOutput,
    total: &[f64],
) -> Result<[f64; 2]> {
    let response = cubic_response(view)?;
    let columns = view.read(CasscfHessianResponseStep);
    let tau = max_abs(columns.residuals()).max(max_abs(response.zx_residuals()));
    let g = view.read(CasscfStep).gradient_norm() + response.weights_residual();
    let point = (hessian.casscf().and_then(CasscfHessianRecord::z)).map_or(0.0, |z| z.0);
    // 1/ρ is under ‖A⁻¹‖: the worked value stays its floor.
    let inverse = A_INVERSE_NORM.max(1.0 / columns.rho());
    let first = 3.0 * (tau + g) * max_abs(hessian.total());
    let third = (point + g) * max_abs(total);
    Ok([tau, inverse * (2.0 + response.z_norm()) * (first + third)])
}

/// `casscf_cubic_response`, which `[cubic]` beside `[casscf]` alone
/// requests.
///
/// # Errors
/// `InvalidConfig` with a plan without it.
fn cubic_response<'v>(
    view: &'v View<'_, MainBus, Cubic<Casscf>>,
) -> Result<Read<'v, CasscfCubicResponseOutput>> {
    view.read_optional(CasscfCubicResponseStep).ok_or_else(|| {
        Error::config("the cubic step beside [casscf]: the plan holds no casscf_cubic_response")
    })
}

/// `[cubic]` beside `[casscf]`, at `at`, `[cubic]`'s line
/// (`docs/casscf_cubic.md`, "Config"): a `root` past the last root, or
/// other than a `[hessian] root` or `[gradient] root` beside it,
/// `InvalidConfig` at `[cubic]`'s line.
///
/// # Errors
/// Those refusals.
pub(crate) fn refused(table: &CubicTable, config: &Config, at: &str) -> Result<()> {
    let casscf = config.options::<CasscfStep>();
    let root = table.root.unwrap_or(0);
    if root >= casscf.nroots {
        return Err(Error::config(format!(
            "{at}: [cubic] root = {root}: past the last of [casscf]'s {} roots, 0-based",
            casscf.nroots
        )));
    }
    let beside = [
        (
            "hessian",
            config.written::<Hessian<Scf>>(),
            config.options::<Hessian<Scf>>().root,
        ),
        (
            "gradient",
            config.written::<Gradient<Scf>>(),
            config.options::<Gradient<Scf>>().root,
        ),
    ];
    for (table, written, other) in beside {
        let other = other.unwrap_or(0);
        if written && other != root {
            return Err(Error::config(format!(
                "{at}: [cubic] root = {root} beside [{table}] root = {other}: the cubic is of \
                 the Hessian's root, so the two are one root"
            )));
        }
    }
    Ok(())
}

/// `Cubic<Scf>`'s files and record, `root` in it.
impl Entry for Cubic<Casscf> {
    type Options = CubicTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    /// `casscf_cubic_response` and at dynamic weights
    /// `casscf_cubic_roots`, each root's D_xyz E_s and scalars for eq.
    /// dw's sum; beside `[nevpt2]` the NEVPT2 cubic's steps
    /// (`nevpt2::cubic::sum`'s `cubic_steps`).
    fn requests(shared: &Shared) -> Vec<&'static str> {
        if shared.config.written::<Nevpt2Step>() {
            return nevpt2_sum::cubic_steps(shared);
        }
        let casscf = shared.options::<CasscfStep>();
        let dynamic = casscf.nroots > 1 && casscf.dynamic_weights_beta.is_some();
        let mut steps = Vec::from([<CasscfCubicResponseStep as Step<MainBus>>::NAME]);
        steps.extend(dynamic.then_some(<CasscfCubicRootsStep as Step<MainBus>>::NAME));
        steps
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<CubicOutput>> {
        cubic_files(config, dims)
    }

    fn lines(out: &CubicOutput, _: &Shared) -> Vec<String> {
        cubic_lines(out)
    }
}
