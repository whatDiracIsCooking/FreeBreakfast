//! `gradient` (`docs/derivatives.md`, "The property steps";
//! `docs/gradient.md`, "Steps"), a host step: [`Gradient<M>`], one
//! blanket impl over every method with a [`GradientHook`], the SCF's, MP2's
//! and CCSD's. It sums the metric's `Σ W d(P|Q)/dR` at the pass's W with
//! `one_electron_gradient`'s terms and `df_gradient`'s three-center term,
//! each its method's, and the record's fields are the method's hook's.
//! Where the plan holds `hessian_shell`, an optional read, the metric's
//! term is its `M¹` contracted with W, and no integral is computed
//! (`docs/hessian.md`, "The one-electron store").
//!
//! **Its files** (the parent module's "Their files"), on by default:
//! `gradient.npy`, the total, and `gradient.json` ([`record`](super::record)),
//! whose `residual` (the SCF's) and the hook's fields, MP2's
//! `response_residual`, CCSD's `lambda_update` and `response_residual`, a
//! load reads, refusing a record without one of the run's method's
//! ([`GradientHook::FIELDS`]), and whose `sum_over_atoms`, `max_abs`,
//! `rms` and `terms` are a report's, never read back.

use std::marker::PhantomData;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Demands, Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_gradient::{sum, two_electron_term};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::gradient::sum::CasscfGradientRecord;
use crate::steps::ccsd::gradient::{CcsdLambdaStep, CcsdResponseStep};
use crate::steps::densities::{Ccsd, Densities, DensitiesOutput, Method, Mp2, Scf};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind, aux_basis};

use super::df::{DfGradient, DfGradientOutput};
use super::{
    FILE, GradientTable, RECORD, Record, TERMS, Terms, check_record, hook_fields, largest_and_rms,
    record,
};

/// The `gradient` step of method `M`: one blanket impl over every method
/// with a [`GradientHook`].
#[derive(Clone, Copy)]
pub struct Gradient<M>(pub PhantomData<M>);

/// The method's part of [`Gradient<M>`]'s body (`docs/derivatives.md`, "What
/// a method implements with its own body").
///
/// It is `gradient.json`'s fields past the SCF's `residual`, read from its
/// view, whose `Reads` holds each method's steps as optional reads. None by
/// default, the SCF's; MP2's is `mp2_response`'s residual, CCSD's
/// `ccsd_lambda`'s last update and `ccsd_response`'s residual, and their
/// names, which a load requires.
pub trait GradientHook: Method {
    /// The names of the fields [`GradientHook::fields`] fills, in the
    /// record's order: each one a load of `gradient.json` under the method
    /// requires, a record without it refused at setup as one without
    /// `residual` is. None by default, the SCF's.
    const FIELDS: &'static [&'static str] = &[];

    /// The method's fields into `out` from `view`, the sum's.
    fn fields<S>(_out: &mut GradientOutput, _view: &View<'_, MainBus, S>)
    where
        S: Step<
                MainBus,
                Reads = (
                    ScfStep,
                    OneElectronGradient<Self>,
                    DfGradient<Self>,
                    Option<HessianShellStep>,
                    Option<Mp2ResponseStep>,
                    Option<CcsdLambdaStep>,
                    Option<CcsdResponseStep>,
                ),
            >,
    {
    }
}

impl GradientHook for Scf {}

impl GradientHook for Mp2 {
    const FIELDS: &'static [&'static str] = &["response_residual"];

    /// `mp2_response`'s true residual.
    fn fields<S>(out: &mut GradientOutput, view: &View<'_, MainBus, S>)
    where
        S: Step<
                MainBus,
                Reads = (
                    ScfStep,
                    OneElectronGradient<Mp2>,
                    DfGradient<Mp2>,
                    Option<HessianShellStep>,
                    Option<Mp2ResponseStep>,
                    Option<CcsdLambdaStep>,
                    Option<CcsdResponseStep>,
                ),
            >,
    {
        out.response_residual = view.read_optional(Mp2ResponseStep).map(|r| r.residual());
    }
}

impl GradientHook for Ccsd {
    const FIELDS: &'static [&'static str] = &["lambda_update", "response_residual"];

    /// Λ's last Jacobi update, its largest element, and `ccsd_response`'s
    /// true residual.
    fn fields<S>(out: &mut GradientOutput, view: &View<'_, MainBus, S>)
    where
        S: Step<
                MainBus,
                Reads = (
                    ScfStep,
                    OneElectronGradient<Ccsd>,
                    DfGradient<Ccsd>,
                    Option<HessianShellStep>,
                    Option<Mp2ResponseStep>,
                    Option<CcsdLambdaStep>,
                    Option<CcsdResponseStep>,
                ),
            >,
    {
        out.lambda_update = view
            .read_optional(CcsdLambdaStep)
            .map(|l| l.convergence().0);
        out.response_residual = view.read_optional(CcsdResponseStep).map(|r| r.residual());
    }
}

/// The gradient on the host, `n_atom × 3` at `3 A + k`, hartree/bohr, with
/// its terms and the method's record.
///
/// Beside it are its terms under `[gradient] terms`; the SCF's final
/// commutator, which `gradient.json` records beside it; and the method's
/// hook's fields, each where the method has it; of `Gradient<Casscf>`, the
/// CASSCF's record in their place ([`CasscfGradientRecord`]).
pub struct GradientOutput {
    pub(crate) total: HeapBuf<f64>,
    pub(crate) terms: Option<HeapBuf<f64>>,
    pub(crate) residual: f64,
    pub(crate) lambda_update: Option<f64>,
    pub(crate) response_residual: Option<f64>,
    /// The terms' names, in [`GradientOutput::terms`]' order: the six of
    /// `fb_integrals_host::df_gradient`, or the CASSCF's five.
    pub(crate) names: &'static [&'static str],
    /// The CASSCF's record; none under the others.
    pub(crate) casscf: Option<CasscfGradientRecord>,
}

impl GradientOutput {
    /// `dE/dR`, the sum of the six terms.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[gradient] terms`, each term by its name: `kinetic`
    /// (`Σ D dT`), `potential` (`Σ D dV`), `overlap` (`−Σ W dS`),
    /// `coulomb` and `exchange` (each its three-center and its metric
    /// part: the SCF's exchange that of `−¼ tr(D K)`, MP2's the store's
    /// with its Γ, CCSD's the store's whole, its `coulomb` zero), the
    /// CASSCF's `two_electron` in their place (the pass's three-center
    /// term and `Σ W_PQ d(P|Q)`), `nuclear_repulsion`, at the method's D
    /// and W; none without, and none for a loaded step, whose load refuses
    /// the key.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        let names = self.names;
        self.terms
            .iter()
            .flat_map(move |t| names.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The SCF's final commutator, which `gradient.json` records beside
    /// the gradient.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// CCSD's: Λ's last Jacobi update, its largest element.
    #[must_use]
    pub fn lambda_update(&self) -> Option<f64> {
        self.lambda_update
    }

    /// MP2's and CCSD's: the Z-vector's true residual.
    #[must_use]
    pub fn response_residual(&self) -> Option<f64> {
        self.response_residual
    }

    /// The CASSCF's record, `Gradient<Casscf>`'s; none under the others.
    #[must_use]
    pub fn casscf(&self) -> Option<&CasscfGradientRecord> {
        self.casscf.as_ref()
    }
}

impl<M: Method> Step<MainBus> for Gradient<M>
where
    M: GradientHook,
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput, Request = Terms>,
{
    const NAME: &'static str = "gradient";
    type Output = GradientOutput;
    type Reads = (
        ScfStep,
        OneElectronGradient<M>,
        DfGradient<M>,
        Option<HessianShellStep>,
        Option<Mp2ResponseStep>,
        Option<CcsdLambdaStep>,
        Option<CcsdResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<GradientOutput> {
        &bus.gradient
    }

    /// The pass's terms apart under `[gradient] terms`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        on.request(
            DfGradient::<M>(PhantomData),
            Terms {
                terms: shared.options::<Self>().terms,
                cross_sides: false,
            },
        );
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`. No scratch: the metric's gradient writes only its
    /// `n_atom × 3`.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms` or a
    /// `gradient.json` that is not the record, or that lacks one of the
    /// method's [`GradientHook::FIELDS`].
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let options = shared.options::<Self>();
        if let Some(record) = check_record::<Self, Record>(shared, options.terms, RECORD)? {
            hook_fields::<Self, M>(&record)?;
        }
        let len = 3 * shared.dims.n_atom;
        Ok(GradientOutput {
            total: budget.heap(len),
            terms: options.terms.then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            lambda_update: None,
            response_residual: None,
            names: &TERMS,
            casscf: None,
        })
    }

    /// `fb_integrals_host::df_gradient`'s two-electron term at each W of
    /// the pass inside the host pool, from `hessian_shell`'s `M¹` where the
    /// plan holds it, then its sum of the six terms; then the hook's
    /// fields.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn compute(
        out: &mut GradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let one = view.read(OneElectronGradient::<M>(PhantomData));
        let pass = view.read(DfGradient::<M>(PhantomData));
        let store = view.read_optional(HessianShellStep);
        let first = store.as_ref().map(|store| store.metric_first());
        let stage = scope!("metric terms");
        let (coulomb, exchange) = shared.host_pool().install(|| {
            (
                two_electron_term(aux, first, pass.three_center(), pass.w()),
                pass.exchange()
                    .map(|(g, w)| two_electron_term(aux, first, g, w)),
            )
        });
        drop(stage);
        let terms = [
            Some(one.kinetic()),
            Some(one.potential()),
            Some(one.overlap()),
            Some(coulomb.as_slice()),
            exchange.as_deref(),
            Some(one.nuclear_repulsion()),
        ];
        sum(&terms, &mut out.total, out.terms.as_deref_mut());
        out.residual = view.read(ScfStep).residual();
        M::fields(out, view);
        Ok(())
    }

    fn load(
        out: &mut GradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &GradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Its files").
impl<M: Method> Entry for Gradient<M>
where
    M: GradientHook,
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput, Request = Terms>,
{
    type Options = GradientTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(M::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<GradientOutput>> {
        let total: HostArray<GradientOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<GradientOutput>::record(
                RECORD,
                |out, _| {
                    let fields = [
                        ("residual", Some(out.residual)),
                        ("lambda_update", out.lambda_update),
                        ("response_residual", out.response_residual),
                    ];
                    let fields: Vec<_> = (fields.into_iter())
                        .filter_map(|(name, value)| Some((name, value?)))
                        .collect();
                    record(out.total(), &fields, out.terms())
                },
                |out, _, record| {
                    let r: Record = read_back::<Self, _>(RECORD, record)?;
                    out.residual = r.residual;
                    (out.lambda_update, out.response_residual) = hook_fields::<Self, M>(&r)?;
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &GradientOutput, _: &Shared) -> Vec<String> {
        let (largest, rms) = largest_and_rms(out.total());
        Vec::from([format!(
            "gradient: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr"
        )])
    }
}
