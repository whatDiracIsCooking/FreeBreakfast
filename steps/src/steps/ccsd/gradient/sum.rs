//! The `ccsd_gradient` step (`docs/ccsd_gradient.md`, "The gradient",
//! "Steps"), a host step: the one-electron terms at the relaxed and the
//! energy-weighted densities, the metric's `Σ W_PQ d(P|Q)/dR`, the
//! nuclear repulsion's and the sum.
//!
//! **Its files** (`docs/step_files.md`, "Files"), on by default where
//! planned: `gradient.npy`, `n_atom × 3` in C order, and
//! `gradient.json`, whose `residual` (the SCF's), `lambda_update` (Λ's
//! last update) and `response_residual` (the Z-vector's) a load reads,
//! and whose `sum_over_atoms`, `max_abs`, `rms` and `terms` are a
//! report's. A load beside `[gradient] terms` is refused at setup.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use serde::Deserialize;

use super::{CcsdDfGradientStep, CcsdLambdaStep, CcsdResponseStep};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::gradient::{FILE, RECORD, TERMS, record, terms};
use crate::steps::mp2::gradient::refuse_beside_terms;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind, aux_basis};

/// The `ccsd_gradient` step: a host step with no lock.
#[derive(Clone, Copy)]
pub struct CcsdGradientStep;

/// The DF-CCSD gradient on the host (`docs/ccsd_gradient.md`, "The
/// gradient"), `n_atom × 3` at `3 A + k`, hartree/bohr,
///
/// ```text
/// dE/dR = Σ D_rel,AO dT + Σ D_rel,AO dV − Σ W_AO dS + Σ Γ d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
/// ```
///
/// D_rel,AO and W_AO `ccsd_response`'s, Γ and W_PQ `ccsd_df_gradient`'s;
/// its six terms under `[gradient] terms`, `coulomb` zero and `exchange`
/// the store's whole; the SCF's final commutator, Λ's last update and the
/// Z-vector's true residual, which `gradient.json` records beside it.
pub struct CcsdGradientOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    residual: f64,
    lambda_update: f64,
    response_residual: f64,
}

impl CcsdGradientOutput {
    /// `dE/dR`, the sum of the six terms.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[gradient] terms`, each term by its name: `kinetic`
    /// (`Σ D_rel dT`), `potential` (`Σ D_rel dV`), `overlap` (`−Σ W dS`),
    /// `coulomb` (zero: the store has no Coulomb pair), `exchange` (the
    /// store's three-center term and `Σ W_PQ d(P|Q)`), `nuclear_repulsion`;
    /// none without, and none for a loaded step.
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

    /// Λ's last Jacobi update, its largest element: `ccsd_lambda`'s.
    #[must_use]
    pub fn lambda_update(&self) -> f64 {
        self.lambda_update
    }

    /// The Z-vector's true residual, `ccsd_response`'s.
    #[must_use]
    pub fn response_residual(&self) -> f64 {
        self.response_residual
    }
}

/// The fields of `gradient.json` a load reads.
#[derive(Deserialize)]
struct GradientRecord {
    residual: f64,
    lambda_update: f64,
    response_residual: f64,
}

impl Step<MainBus> for CcsdGradientStep {
    const NAME: &'static str = "ccsd_gradient";
    type Output = CcsdGradientOutput;
    type Reads = (
        ScfStep,
        CcsdLambdaStep,
        CcsdResponseStep,
        CcsdDfGradientStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdGradientOutput> {
        &bus.ccsd_gradient
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`; no scratch: the densities are `ccsd_response`'s.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdGradientOutput> {
        refuse_beside_terms::<Self>(&shared.config, false)?;
        let len = 3 * shared.dims.n_atom;
        Ok(CcsdGradientOutput {
            total: budget.heap(len),
            terms: terms(&shared.config).then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            lambda_update: f64::NAN,
            response_residual: f64::NAN,
        })
    }

    /// Inside the host pool `fb-integrals-host`'s kinetic and potential
    /// gradients at D_rel,AO, the overlap's at W_AO, and `Σ W_PQ
    /// d(P|Q)/dR` at each W of the pass; then each term and their sum.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn compute(
        out: &mut CcsdGradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let lambda = view.read(CcsdLambdaStep);
        let response = view.read(CcsdResponseStep);
        let pass = view.read(CcsdDfGradientStep);
        let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
        let (basis, d_rel) = (&shared.basis, response.d_ao());
        let stage = scope!("one-electron terms");
        let (kinetic, potential, overlap) = shared.host_pool().install(|| {
            (
                fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, d_rel),
                fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                    basis, &charges, d_rel,
                ),
                fb_integrals_host::s_overlap_gradient::overlap_gradient(basis, response.w_ao()),
            )
        });
        drop(stage);
        let stage = scope!("metric terms");
        let (metric, metric_k) = shared.host_pool().install(|| {
            (
                metric_gradient(aux, pass.w()),
                pass.exchange().map(|(_, w)| metric_gradient(aux, w)),
            )
        });
        drop(stage);
        let nuclear = fb_basis::molecule::nuclear_repulsion_gradient(&shared.molecule);
        let exchange = |i: usize| {
            pass.exchange()
                .zip(metric_k.as_deref())
                .map_or(0.0, |((g, _), m)| g[i] + m[i])
        };
        let term = |t: usize, i: usize| match t {
            0 => kinetic[i],
            1 => potential[i],
            2 => -overlap[i],
            3 => pass.three_center()[i] + metric[i],
            4 => exchange(i),
            _ => nuclear[i],
        };
        let len = out.total.len();
        for i in 0..len {
            out.total[i] = (0..TERMS.len()).map(|t| term(t, i)).sum();
        }
        if let Some(terms) = out.terms.as_mut() {
            for (t, row) in terms.chunks_exact_mut(len.max(1)).enumerate() {
                for (i, x) in row.iter_mut().enumerate() {
                    *x = term(t, i);
                }
            }
        }
        out.residual = scf.residual();
        out.lambda_update = lambda.convergence().0;
        out.response_residual = response.residual();
        Ok(())
    }

    fn load(
        out: &mut CcsdGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Its files").
///
/// The gradient's largest component and its root mean square.
impl Entry for CcsdGradientStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CcsdGradientOutput>> {
        let total: HostArray<CcsdGradientOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<CcsdGradientOutput>::record(
                RECORD,
                |out, _| {
                    let residuals = [
                        ("residual", out.residual),
                        ("lambda_update", out.lambda_update),
                        ("response_residual", out.response_residual),
                    ];
                    record(out.total(), &residuals, out.terms())
                },
                |out, _, record| {
                    let r: GradientRecord = read_back::<Self, _>(RECORD, record)?;
                    (out.residual, out.lambda_update, out.response_residual) =
                        (r.residual, r.lambda_update, r.response_residual);
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &CcsdGradientOutput, _: &Shared) -> Vec<String> {
        let g = out.total();
        let largest = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
        Vec::from([format!(
            "ccsd_gradient: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr"
        )])
    }
}
