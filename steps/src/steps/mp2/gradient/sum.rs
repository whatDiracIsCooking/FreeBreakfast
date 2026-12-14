//! The `mp2_gradient` step (`docs/mp2_gradient.md`, "Steps"), a host step:
//! the metric's `Σ W d(P|Q)/dR` and the sum, with
//! `one_electron_gradient`'s terms at the relaxed and the energy-weighted
//! densities (`docs/derivatives.md`, "The property steps").
//!
//! **Their files** (the parent's "Their files"), on by default where
//! planned: `gradient.npy`, `n_atom × 3` in C order, and
//! `gradient.json`, whose `residual` (the SCF's) and `response_residual`
//! (the Z-vector's) a load reads, and whose `sum_over_atoms`, `max_abs`,
//! `rms` and `terms` are a report's. A load beside `[gradient] terms` is
//! refused at setup.

use std::marker::PhantomData;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_gradient::{sum, two_electron_term};
use serde::Deserialize;

use super::{Mp2ResponseStep, refuse_beside_terms, terms};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::densities::Mp2;
use crate::steps::gradient::df::DfGradient;
use crate::steps::gradient::{FILE, RECORD, TERMS, record};
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind, aux_basis};

/// The `mp2_gradient` step: a host step with no lock.
#[derive(Clone, Copy)]
pub struct Mp2GradientStep;

/// The DF-MP2 gradient on the host (`docs/mp2_gradient.md`, "The
/// gradient"), `n_atom × 3` at `3 A + k`, hartree/bohr,
///
/// ```text
/// dE/dR = Σ D_rel dT + Σ D_rel dV − Σ W dS + Σ Γ d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
/// ```
///
/// D_rel the relaxed density and W the energy-weighted one, both whole;
/// its six terms under `[gradient] terms`; the SCF's final commutator and
/// the Z-vector's true residual, which `gradient.json` records beside it.
pub struct Mp2GradientOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    residual: f64,
    response_residual: f64,
}

impl Mp2GradientOutput {
    /// `dE/dR`, the sum of the six terms.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[gradient] terms`, each term by its name: `kinetic`
    /// (`Σ D_rel dT`), `potential` (`Σ D_rel dV`), `overlap` (`−Σ W dS`),
    /// `coulomb` (Γᴶ's three-center term and `Σ Wᴶ d(P|Q)`), `exchange`
    /// (the store's and `Σ Wᴷ d(P|Q)`, the MP2's Γ in it),
    /// `nuclear_repulsion`; none without, and none for a loaded step.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The SCF's final commutator.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The Z-vector's true residual, `mp2_response`'s.
    #[must_use]
    pub fn response_residual(&self) -> f64 {
        self.response_residual
    }
}

/// The fields of `gradient.json` a load reads.
#[derive(Deserialize)]
struct GradientRecord {
    residual: f64,
    response_residual: f64,
}

impl Step<MainBus> for Mp2GradientStep {
    const NAME: &'static str = "mp2_gradient";
    type Output = Mp2GradientOutput;
    type Reads = (
        ScfStep,
        Mp2ResponseStep,
        OneElectronGradient<Mp2>,
        DfGradient<Mp2>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2GradientOutput> {
        &bus.mp2_gradient
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`; no scratch.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2GradientOutput> {
        refuse_beside_terms::<Self>(&shared.config, false)?;
        let len = 3 * shared.dims.n_atom;
        Ok(Mp2GradientOutput {
            total: budget.heap(len),
            terms: terms(&shared.config).then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            response_residual: f64::NAN,
        })
    }

    /// Inside the host pool `fb_integrals_host::df_gradient`'s
    /// two-electron term at each W of the pass; then its sum with
    /// `one_electron_gradient`'s four terms.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn compute(
        out: &mut Mp2GradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let response = view.read(Mp2ResponseStep);
        let one = view.read(OneElectronGradient::<Mp2>(PhantomData));
        let pass = view.read(DfGradient::<Mp2>(PhantomData));
        let stage = scope!("metric terms");
        let (coulomb, exchange) = shared.host_pool().install(|| {
            (
                two_electron_term(aux, None, pass.three_center(), pass.w()),
                pass.exchange()
                    .map(|(g, w)| two_electron_term(aux, None, g, w)),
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
        out.residual = scf.residual();
        out.response_residual = response.residual();
        Ok(())
    }

    fn load(
        out: &mut Mp2GradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Mp2GradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Their files").
///
/// The gradient's largest component and its root mean square.
impl Entry for Mp2GradientStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<Mp2GradientOutput>> {
        let total: HostArray<Mp2GradientOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<Mp2GradientOutput>::record(
                RECORD,
                |out, _| {
                    let residuals = [
                        ("residual", out.residual),
                        ("response_residual", out.response_residual),
                    ];
                    record(out.total(), &residuals, out.terms())
                },
                |out, _, record| {
                    let r: GradientRecord = read_back::<Self, _>(RECORD, record)?;
                    (out.residual, out.response_residual) = (r.residual, r.response_residual);
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &Mp2GradientOutput, _: &Shared) -> Vec<String> {
        let g = out.total();
        let largest = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
        Vec::from([format!(
            "mp2_gradient: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr"
        )])
    }
}
