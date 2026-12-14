//! `hessian` on gpu0 (`docs/derivatives.md`, "The Hessian's steps";
//! `docs/hessian.md`, "Steps"): [`Hessian<M>`], one blanket impl over
//! every method with a [`HessianHook`], the SCF's and MP2's. It forms the
//! metric's `Σ W d²(P|Q)` at the pass's W, sums the method's terms, takes
//! the sum's asymmetry, its symmetrized form and its sum rule, warns off a
//! stationary point, forms the method's moment or dipole derivatives and
//! runs the harmonic analysis with the IR intensities.
//!
//! **Its files** (the parent module's "Their files"), on by default:
//! `hessian.npy`, the symmetrized total, and `hessian.json`, whose
//! `asymmetry`, `sum_rule` and `gradient_max_abs` a load reads, the rest
//! a report's: a loaded step takes the rest from the steps before it, as a
//! run does, and forms the derivatives and the harmonic analysis again on
//! the total it read. A load beside `[hessian] terms` is refused at setup:
//! the terms are in no file a load reads.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease, LockId};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::{sum_rule, symmetrize};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::r_moment::components;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::densities::{Densities, DensitiesOutput};
use crate::steps::gradient::df::{DfGradient, DfGradientOutput};
use crate::steps::gradient::sum::{Gradient, GradientOutput};
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::mp2::hessian::amplitudes::Mp2HessianAmplitudesStep;
use crate::steps::mp2::hessian::response::Mp2HessianResponseStep;
use crate::steps::one_electron_hessian::OneElectronHessian;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, read_record};

use super::df::{DfHessian, DfHessianOutput, HessianSides};
use super::{HessianTable, harmonic_layout, response::ResponseHessianStep, rows};

mod hook;

pub use hook::HessianHook;

/// The `hessian` step of method `M`, on gpu0, one blanket impl over its
/// [`HessianHook`] (`docs/hessian.md`, "Steps", "Frequencies", "What a
/// run writes"; `docs/mp2_hessian.md`, "The Hessian"): `Σ W d²(P|Q)` at
/// each W of the gradient pass in the host pool, the method's terms
/// summed into H, H's asymmetry, its symmetrized form `(H + Hᵀ) / 2`,
/// exactly symmetric, and the translational sum rule over the first
/// index; the method's moment or dipole derivatives on the host; then the
/// harmonic analysis of that form with the IR intensities, its one
/// `3 n_atom` eigensolve gpu0's. The run warns when the gradient's
/// largest component is above 1e-4 hartree/bohr, since the frequencies
/// are then not those of a stationary point; they are written always.
#[derive(Clone, Copy)]
pub struct Hessian<M>(pub PhantomData<M>);

/// The gradient's largest component, hartree/bohr, above which the run
/// warns that the frequencies are not those of a stationary point.
const STATIONARY: f64 = 1e-4;

/// The Hessian on the host and what the run found of it: its terms under
/// `[hessian] terms`, its checks, the CPHF's record, the frequencies and
/// the method's hook's fields, each where the method has it.
pub struct HessianOutput {
    pub(crate) total: HeapSlab<f64>,
    pub(crate) terms: Option<HeapSlab<f64>>,
    /// The terms' names, in [`HessianOutput::terms`]' order, the hook's.
    names: &'static [&'static str],
    frequencies: HeapSlab<f64>,
    /// [`HessianOutput::moment_derivative`] of each order, 1 to 3, empty
    /// past `[scf.response] moment_derivatives`.
    pub(crate) derivatives: [HeapSlab<f64>; 3],
    intensities: HeapSlab<f64>,
    pub(crate) polarizability: [f64; 9],
    /// The method's heap ([`HessianHook::heap`]): MP2's relaxed density
    /// `D_rel = D + P_AO`, `n_ao²`; empty under the SCF.
    pub(crate) d_rel: HeapSlab<f64>,
    modes: usize,
    projected: f64,
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
    sweeps: usize,
    passes: usize,
    residual: f64,
    /// MP2's Z-vector's sweeps and true residual; none under the SCF.
    pub(crate) z_vector: Option<(usize, f64)>,
}

impl HessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the terms' sum symmetrized, exactly symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each term by its name, as summed, before
    /// symmetrizing: the SCF's `one_electron` (`Σ D d²(T + V) − Σ W d²S`),
    /// `nuclear_repulsion`, `coulomb` and `exchange` (each its
    /// three-center term, its cross term and its metric term, exchange's
    /// that of `−¼ tr(D K)`) and `response`; MP2's `explicit`,
    /// `amplitudes` and `response`; none without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        let names = self.names;
        self.terms
            .iter()
            .flat_map(move |t| names.iter().copied().zip(t.chunks_exact(len)))
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: `3 n_atom − 6`, `3 n_atom − 5` for a linear molecule.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The dipole moment's derivative by the nuclei, `∂μ_c/∂x` in e (e bohr
    /// per bohr), `3 n_atom × 3` at `3 x + c`, about the origin of the xyz
    /// frame: the electrons' charge −1, the nuclei's Z.
    #[must_use]
    pub fn dipole_derivative(&self) -> &[f64] {
        &self.derivatives[0]
    }

    /// The derivative by the nuclei of the moments of `order` about the
    /// origin of the xyz frame, `∂M_e/∂x` for each Cartesian power `e` of
    /// [`components`]`(order)`, raw Cartesian in atomic units (e
    /// bohr^(order − 1)), `3 n_atom × n_c` at `n_c x + c`, the electrons'
    /// charge −1 and the nuclei's Z: order 1 is
    /// [`Self::dipole_derivative`], 2 the quadrupole's (`n_c` = 6) and 3
    /// the octupole's (10), the SCF's alone. Empty for an order past
    /// `[scf.response] moment_derivatives` or outside 1 to 3.
    ///
    /// [`components`]: fb_integrals_host::r_moment::components
    #[must_use]
    pub fn moment_derivative(&self, order: usize) -> &[f64] {
        self.derivatives
            .get(order.wrapping_sub(1))
            .map_or(&[], |d| &d[..])
    }

    /// The static polarizability, `α_cd = ∂μ_c/∂F_d` in bohr³, `3 × 3` at
    /// `3 c + d`: the SCF's `hessian_response`'s, MP2's the relaxed
    /// dipole's response, each pair the mean of the part's two.
    #[must_use]
    pub fn polarizability(&self) -> &[f64] {
        &self.polarizability
    }

    /// The internal modes' IR intensities, km/mol, in
    /// [`Self::frequencies`]' order.
    #[must_use]
    pub fn intensities(&self) -> &[f64] {
        &self.intensities[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the terms' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// The gradient's largest component, hartree/bohr.
    #[must_use]
    pub fn gradient_max_abs(&self) -> f64 {
        self.gradient_max_abs
    }
}

/// `hessian.json`'s name.
const RECORD: &str = "hessian.json";
/// The Hessian's file, `3 n_atom × 3 n_atom`.
const FILE: &str = "hessian.npy";

/// The fields of `hessian.json` a load reads. Its `cphf`, `z_vector`,
/// `frequencies`, `intensities`, the moments' derivatives, the
/// polarizability and `terms` are a report's, never read back.
#[derive(Deserialize)]
struct Record {
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
}

impl<M: HessianHook + HessianSides> Step<MainBus> for Hessian<M>
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput, Request = crate::Terms>,
    Gradient<M>: Step<MainBus, Output = GradientOutput>,
    DfHessian<M>: Step<MainBus, Output = DfHessianOutput, Request = crate::Terms>,
{
    const NAME: &'static str = "hessian";
    type Output = HessianOutput;
    type Reads = (
        ScfStep,
        Gradient<M>,
        DfGradient<M>,
        OneElectronHessian<M>,
        DfHessian<M>,
        HessianResponseStep,
        Option<ResponseHessianStep>,
        Option<Mp2ResponseStep>,
        Option<Mp2HessianAmplitudesStep>,
        Option<Mp2HessianResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<HessianOutput> {
        &bus.hessian
    }

    /// Both passes' terms apart under `[hessian] terms` where the
    /// method's terms split them ([`HessianHook::SPLITS`]), and
    /// `df_gradient`'s cross sides.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let terms = crate::Terms::hessian(M::SPLITS && shared.options::<Self>().terms);
        on.request(DfGradient::<M>(PhantomData), terms);
        on.request(DfHessian::<M>(PhantomData), terms);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`), then the method's derivatives' ([`HessianHook::derivative_tenants`]),
    /// and gpu0's lock; the Hessian, the frequencies, the intensities,
    /// each formed order's moment derivative, the method's heap
    /// ([`HessianHook::heap`]) and, under `[hessian] terms`, the terms on
    /// the heap.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[hessian] terms` or a
    /// `hessian.json` that is not the record; syevd's size query's
    /// failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianOutput> {
        let options = shared.options::<Self>();
        if options.load {
            if options.terms {
                return Err(Error::config(
                    "[hessian] load = true: [hessian] terms = true splits terms no file a load \
                     reads holds; a load reads the total alone",
                ));
            }
            read_record::<Self, Record>(shared, RECORD)?;
        }
        let x = 3 * shared.dims.n_atom;
        let highest = crate::steps::hessian_response::highest(&shared.config);
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, mut pinned, _) = harmonic_layout(&shared.dims, lwork);
        M::derivative_tenants(&shared.dims, highest, &mut pinned);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(HessianOutput {
            total: budget.heap(x * x),
            terms: options.terms.then(|| budget.heap(M::TERMS.len() * x * x)),
            names: M::TERMS,
            frequencies: budget.heap(x),
            derivatives: std::array::from_fn(|i| {
                let order = i + 1;
                budget.heap(if order <= highest {
                    components(order).len() * x
                } else {
                    0
                })
            }),
            intensities: budget.heap(x),
            polarizability: [0.0; 9],
            d_rel: budget.heap(M::heap(&shared.dims)),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            gradient_max_abs: 0.0,
            sweeps: 0,
            passes: 0,
            residual: 0.0,
            z_vector: None,
        })
    }

    /// The metric's terms at the pass's W in the host pool, then the
    /// method's terms' sum ([`HessianHook::terms`]), its asymmetry, its
    /// symmetrized form, its sum rule and the gradient's largest
    /// component on the host; then the rest (`finish`).
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the hook's and `finish`'s; the
    /// wrapper names the step.
    fn compute(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let pass = view.read(DfGradient::<M>(PhantomData));
        let metric_scope = scope!("metric terms");
        let (metric, metric_k) = shared.host_pool().install(|| {
            (
                metric_hessian(aux, pass.w()),
                pass.exchange().map(|(_, w)| metric_hessian(aux, w)),
            )
        });
        drop(metric_scope);
        let sum_scope = scope!("sum and symmetrize");
        M::terms(out, view, (&metric, metric_k.as_deref()))?;
        let x = 3 * shared.dims.n_atom;
        out.asymmetry = symmetrize(&mut out.total, x);
        out.sum_rule = sum_rule(&out.total, x);
        out.gradient_max_abs = view
            .read(Gradient::<M>(PhantomData))
            .total()
            .iter()
            .fold(0.0_f64, |m, g| m.max(g.abs()));
        drop(sum_scope);
        finish(out, view, held, scratch)
    }

    /// The total and its checks read in place of the sum, then `finish`.
    fn load(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        finish(out, view, held, scratch)
    }

    fn write(
        out: &HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The `hessian` step's work after the total, summed or loaded: the
/// stationary warning, the CPHF's record and the hook's fields, the
/// method's derivatives and the harmonic analysis on gpu0.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
fn finish<M: HessianHook + HessianSides>(
    out: &mut HessianOutput,
    view: &View<'_, MainBus, Hessian<M>>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput, Request = crate::Terms>,
    Gradient<M>: Step<MainBus, Output = GradientOutput>,
    DfHessian<M>: Step<MainBus, Output = DfHessianOutput, Request = crate::Terms>,
{
    let shared = view.shared();
    let x = 3 * shared.dims.n_atom;
    if out.gradient_max_abs > STATIONARY {
        log::warn!(
            "step 'hessian': the gradient's largest component is {:.3e} hartree/bohr, above \
             {STATIONARY:e}: the frequencies are not those of a stationary point",
            out.gradient_max_abs
        );
    }
    let cphf = view.read(HessianResponseStep);
    (out.sweeps, out.passes) = (cphf.sweeps(), cphf.passes());
    out.residual = cphf.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
    drop(cphf);
    M::fields(out, view);
    let lwork = held.gpu(GPU0).syevd_lwork(x)?;
    let (_, mut pinned, harmonic) = harmonic_layout(&shared.dims, lwork);
    M::derivatives(out, view, scratch, &mut pinned);
    let _harmonic = scope!(info, "harmonic analysis");
    let vibrations = harmonic.analyse(
        held.gpu(GPU0),
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        &out.total,
        &mut out.frequencies,
        Some((&out.derivatives[0], &mut out.intensities)),
        None,
    )?;
    (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
    Ok(())
}

/// `hessian.json` and `hessian.npy` (the module doc's "Its files").
impl<M: HessianHook + HessianSides> Entry for Hessian<M>
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput, Request = crate::Terms>,
    Gradient<M>: Step<MainBus, Output = GradientOutput>,
    DfHessian<M>: Step<MainBus, Output = DfHessianOutput, Request = crate::Terms>,
{
    type Options = HessianTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(M::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<HessianOutput>> {
        let x = 3 * dims.n_atom;
        let total: HostArray<HessianOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<HessianOutput>::record(RECORD, record, |out, _, record| {
                let r: Record = read_back::<Self, _>(RECORD, record)?;
                (out.asymmetry, out.sum_rule, out.gradient_max_abs) =
                    (r.asymmetry, r.sum_rule, r.gradient_max_abs);
                Ok(())
            }),
            File::host(FILE, Vec::from([x, x]), false, total),
        ])
    }

    /// The method's steps its terms read ([`HessianHook::READS`]).
    fn requests(_: &Shared) -> Vec<&'static str> {
        M::READS.to_vec()
    }

    fn lines(out: &HessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "hessian: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, sum rule {:.2e}; \
             {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid motions' eigenvalues {:.1e} of the \
             largest",
            out.asymmetry,
            out.sum_rule,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}

/// `hessian.json` from the `Output` (`docs/step_files.md`, "Files"); the
/// symmetric `hessian.npy` beside it is in Fortran order, its rows'.
fn record(out: &HessianOutput, shared: &Shared) -> Value {
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "cphf": {
            "sweeps": out.sweeps,
            "passes": out.passes,
            "residual": out.residual,
        },
        "frequencies": out.frequencies(),
        "intensities": out.intensities(),
        "dipole_derivative": rows(out.dipole_derivative(), 3),
        "polarizability": rows(&out.polarizability, 3),
        "gradient_max_abs": out.gradient_max_abs,
    });
    if let Some((sweeps, residual)) = out.z_vector {
        record["z_vector"] = json!({ "sweeps": sweeps, "residual": residual });
    }
    for (order, key) in [(2, "quadrupole_derivative"), (3, "octupole_derivative")] {
        let derivative = out.moment_derivative(order);
        if !derivative.is_empty() {
            record[key] = rows(derivative, components(order).len());
        }
    }
    if out.terms.is_some() {
        record["terms"] = out
            .terms()
            .map(|(name, t)| (name.to_owned(), rows(t, 3 * shared.dims.n_atom)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    record
}
