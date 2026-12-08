//! The `mp2_gradient` step (`docs/mp2_gradient.md`, "Steps"), a host step:
//! the one-electron terms at the relaxed and the energy-weighted
//! densities, the metric's `Σ W d(P|Q)/dR`, the nuclear repulsion's and
//! the sum.
//!
//! **Their files** (the parent's "Their files"), on by default under the
//! calculation: `gradient.npy`, `n_atom × 3` in C order, and
//! `gradient.json`, whose `residual` (the SCF's) and `response_residual`
//! (the Z-vector's) a load reads, and whose `sum_over_atoms`, `max_abs`,
//! `rms` and `terms` are a report's. A load beside `[gradient] terms` is
//! refused at setup.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease, staging};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Mp2DfGradientStep, Mp2ResponseStep, refuse_beside_terms, terms};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::gradient::{FILE, RECORD, TERMS};
use crate::steps::mp2::read_back;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind, aux_basis};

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
    type Reads = (ScfStep, Mp2ResponseStep, Mp2DfGradientStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2GradientOutput> {
        &bus.mp2_gradient
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`; D_rel's `n_ao²` in the pinned scratch, the host's one
    /// scratch kind.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2GradientOutput> {
        refuse_beside_terms::<Self>(&shared.config, false)?;
        let n = shared.dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        let len = 3 * shared.dims.n_atom;
        Ok(Mp2GradientOutput {
            total: budget.heap(len),
            terms: terms(&shared.config).then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            response_residual: f64::NAN,
        })
    }

    /// D_rel = D + P_AO into the pinned scratch; inside the host pool
    /// `fb-integrals-host`'s kinetic and potential gradients at D_rel, the
    /// overlap's at W, and `Σ W_PQ d(P|Q)/dR` at each W of the pass; then
    /// each term and their sum.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn compute(
        out: &mut Mp2GradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let response = view.read(Mp2ResponseStep);
        let pass = view.read(Mp2DfGradientStep);
        let n = shared.dims.n_ao;
        let mut d_rel = scratch.pinned(GPU0, staging(n * n).1);
        for ((x, d), p) in d_rel.iter_mut().zip(scf.d()).zip(response.p_ao()) {
            *x = d + p;
        }
        let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
        let basis = &shared.basis;
        let stage = scope!("one-electron terms");
        let (kinetic, potential, overlap) = shared.host_pool().install(|| {
            (
                fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, &d_rel),
                fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                    basis, &charges, &d_rel,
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
                |out, shared| {
                    let g = out.total();
                    let largest = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                    let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
                    let n_atom = shared.dims.n_atom;
                    let sum: Vec<f64> = (0..3)
                        .map(|k| (0..n_atom).map(|a| g[3 * a + k]).sum())
                        .collect();
                    let mut record = json!({
                        "sum_over_atoms": sum,
                        "max_abs": largest,
                        "rms": rms,
                        "residual": out.residual,
                        "response_residual": out.response_residual,
                    });
                    if out.terms.is_some() {
                        let rows = |t: &[f64]| {
                            Value::from(
                                t.as_chunks::<3>()
                                    .0
                                    .iter()
                                    .map(|r| r.to_vec())
                                    .collect::<Vec<_>>(),
                            )
                        };
                        record["terms"] = (out.terms())
                            .map(|(name, t)| (name.to_owned(), rows(t)))
                            .collect::<serde_json::Map<_, _>>()
                            .into();
                    }
                    record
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
