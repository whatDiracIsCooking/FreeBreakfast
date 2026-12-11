//! The `casscf_gradient` step (`docs/casscf_gradient.md`, "Steps"), a
//! host step: the one-electron terms at `casscf_df_gradient`'s D and W,
//! the metric's `Σ W_PQ d(P|Q)/dR`, the nuclear repulsion's and the sum.
//!
//! **Its files** (the parent's "Their files"), on by default where
//! planned: `gradient.npy`, `n_atom × 3` in C order, and `gradient.json`
//! ([`record`]), whose `energy` (the root's), `gradient_norm` (the
//! CASSCF's ‖g‖), `root`, `weights` and, of a state average,
//! `response_residual` and `response_products` (the Z-vector's true
//! residual, the largest of the roots' with dynamic weights, and H̃'s
//! products, all of them) and with dynamic weights `dynamic_weights_beta`
//! (β), `mix` (v = e_I + u) and `response_residuals` (each root's solve's)
//! a load reads, and whose `sum_over_atoms`,
//! `max_abs`, `rms` and `terms` are a report's. A load beside `[gradient] terms` is
//! refused at setup.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use serde::Deserialize;

use super::TERMS;
use super::df::CasscfDfGradientStep;
use super::files::root;
use super::response::CasscfResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::registry::Table;
use crate::steps::casscf::CasscfStep;
use crate::steps::gradient::{FILE, RECORD, record, terms};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, StepKind, aux_basis};

/// The `casscf_gradient` step: a host step with no lock.
#[derive(Clone, Copy)]
pub struct CasscfGradientStep;

/// The gradient of the CASSCF's root `[gradient] root` on the host
/// (`docs/casscf_gradient.md`, "The gradient"), `n_atom × 3` at `3 A + k`,
/// hartree/bohr,
///
/// ```text
/// dE/dR = Σ D dT + Σ D dV − Σ W dS + Σ Γ_P,mn d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
/// ```
///
/// its five terms under `[gradient] terms`, and the root's energy, the
/// CASSCF's ‖g‖, the root and the weights (with dynamic weights the
/// converged ones), and of a state average the Z-vector's true residual
/// and products, with dynamic weights β, v and each root's residual, which
/// `gradient.json` records beside it: the gradient is first order in ‖g‖
/// and the residual.
pub struct CasscfGradientOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    energy: f64,
    gradient_norm: f64,
    root: usize,
    weights: HeapSlab<f64>,
    response: Option<(f64, usize)>,
    /// With dynamic weights β, and v and each root's residual, `nroots`
    /// each; empty at fixed weights.
    beta: Option<f64>,
    mix: HeapSlab<f64>,
    residuals: HeapSlab<f64>,
    /// Beside `[nevpt2]`, the NEVPT2 gradient's record: `nevpt2_response`'s
    /// scalars, which `gradient.json` holds beside the CASSCF's.
    nevpt2: Option<Nevpt2Record>,
}

/// What `gradient.json` holds of the NEVPT2 gradient beside `[nevpt2]`
/// (`docs/nevpt2_gradient.md`, "Config"): its `contraction`, the CASSCF's
/// root energy `e_casscf` and `e_corr` (their sum is the record's
/// `energy`), z^c's `max_zc` and `min_inactive_gap`, the gate's six
/// `asymmetry` blocks and PC's `dropped` counts; of a QD state its
/// `state`, H_eff's `eigenvalues`, `max_zeta`, `root_gap` and `heff_gap`,
/// `e_casscf` then Σ_M ρ_M E_M and `energy` the state's eigenvalue.
#[derive(Clone, Debug, Default, serde::Serialize, Deserialize)]
struct Nevpt2Record {
    contraction: String,
    e_casscf: f64,
    e_corr: f64,
    max_zc: f64,
    min_inactive_gap: f64,
    asymmetry: [f64; 6],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    dropped: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    state: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    eigenvalues: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_zeta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    root_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    heff_gap: Option<f64>,
}

impl CasscfGradientOutput {
    /// `dE/dR`, the sum of the five terms.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[gradient] terms`, each term by its name: `kinetic`
    /// (`Σ D dT`), `potential` (`Σ D dV`), `overlap` (`−Σ W dS`),
    /// `two_electron` (the pass's three-center term and `Σ W_PQ d(P|Q)`),
    /// `nuclear_repulsion`; none without, and none for a loaded step.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The root's energy, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// The CASSCF's ‖g‖ at its solution.
    #[must_use]
    pub fn gradient_norm(&self) -> f64 {
        self.gradient_norm
    }

    /// Of a state average, `casscf_response`'s true residual
    /// `‖H̃ z_o + g_I‖`, with dynamic weights the largest of the roots',
    /// and its products of H̃, all of them; none for one root.
    #[must_use]
    pub fn response(&self) -> Option<(f64, usize)> {
        self.response
    }
}

/// The fields of `gradient.json` a load reads.
#[derive(Deserialize)]
struct GradientRecord {
    energy: f64,
    gradient_norm: f64,
    root: usize,
    weights: Vec<f64>,
    response_residual: Option<f64>,
    response_products: Option<usize>,
    dynamic_weights_beta: Option<f64>,
    #[serde(default)]
    mix: Vec<f64>,
    #[serde(default)]
    response_residuals: Vec<f64>,
    #[serde(default, flatten)]
    nevpt2: Option<Nevpt2Record>,
}

impl Step<MainBus> for CasscfGradientStep {
    const NAME: &'static str = "casscf_gradient";
    type Output = CasscfGradientOutput;
    type Reads = (
        CasscfStep,
        Option<CasscfResponseStep>,
        CasscfDfGradientStep,
        Option<Nevpt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfGradientOutput> {
        &bus.casscf_gradient
    }

    /// The gradient on the heap, and the five terms under `[gradient]
    /// terms`. No scratch: D and W are `casscf_df_gradient`'s.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfGradientOutput> {
        let config = &shared.config;
        if terms(config) && config.options::<Self>().load() {
            return Err(Error::config(format!(
                "[{}] load beside [gradient] terms = true: its files hold the sum alone",
                Self::NAME
            )));
        }
        let len = 3 * shared.dims.n_atom;
        let casscf = config.options::<CasscfStep>();
        // At one root the key changes nothing: no response is planned.
        let beta = casscf.dynamic_weights_beta.filter(|_| casscf.nroots > 1);
        let dynamic = if beta.is_some() { casscf.nroots } else { 0 };
        Ok(CasscfGradientOutput {
            total: budget.heap(len),
            terms: terms(config).then(|| budget.heap(TERMS.len() * len)),
            energy: f64::NAN,
            gradient_norm: f64::NAN,
            root: root(config),
            weights: budget.heap(casscf.nroots),
            response: None,
            beta,
            mix: budget.heap(dynamic),
            residuals: budget.heap(dynamic),
            nevpt2: None,
        })
    }

    /// Inside the host pool `fb-integrals-host`'s kinetic and potential
    /// gradients at D, the overlap's at W and `Σ W_PQ d(P|Q)/dR`; then
    /// each term and their sum.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn compute(
        out: &mut CasscfGradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let casscf = view.read(CasscfStep);
        let pass = view.read(CasscfDfGradientStep);
        let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
        let basis = &shared.basis;
        let stage = scope!("one-electron terms");
        let (kinetic, potential, overlap, metric) = shared.host_pool().install(|| {
            (
                fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, pass.d()),
                fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                    basis,
                    &charges,
                    pass.d(),
                ),
                fb_integrals_host::s_overlap_gradient::overlap_gradient(
                    basis,
                    pass.energy_weighted(),
                ),
                metric_gradient(aux, pass.w()),
            )
        });
        drop(stage);
        let nuclear = fb_basis::molecule::nuclear_repulsion_gradient(&shared.molecule);
        let term = |t: usize, i: usize| match t {
            0 => kinetic[i],
            1 => potential[i],
            2 => -overlap[i],
            3 => pass.three_center()[i] + metric[i],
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
        out.energy = casscf.energies().get(out.root).copied().unwrap_or(f64::NAN);
        if let Some(nevpt2) = view.read_optional(Nevpt2ResponseStep) {
            let (e_casscf, e_corr, max_zc, min_inactive_gap, asymmetry, dropped) = nevpt2.report();
            out.energy = e_casscf + e_corr;
            let qd = nevpt2.state();
            let gaps = qd.map(|(_, _, gaps)| gaps);
            out.nevpt2 = Some(Nevpt2Record {
                contraction: format!("{:?}", nevpt2.contraction()).to_lowercase(),
                e_casscf,
                e_corr,
                max_zc,
                min_inactive_gap,
                asymmetry,
                dropped,
                state: qd.map(|(k, _, _)| k),
                eigenvalues: qd.map(|(_, e, _)| e.to_vec()).unwrap_or_default(),
                max_zeta: gaps.map(|g| g[0]),
                root_gap: gaps.map(|g| g[1]),
                heff_gap: gaps.map(|g| g[2]),
            });
        }
        out.gradient_norm = casscf.gradient_norm();
        out.weights.copy_from_slice(casscf.weights());
        let response = view.read_optional(CasscfResponseStep);
        out.response = response.as_ref().map(|r| r.report());
        if let Some(r) = response.filter(|_| out.beta.is_some()) {
            out.mix.copy_from_slice(r.mix());
            out.residuals.copy_from_slice(r.residuals());
        }
        Ok(())
    }

    fn load(
        out: &mut CasscfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Its files").
impl Entry for CasscfGradientStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CasscfGradientOutput>> {
        let total: HostArray<CasscfGradientOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<CasscfGradientOutput>::record(
                RECORD,
                |out, _| {
                    let residuals = [("energy", out.energy), ("gradient_norm", out.gradient_norm)];
                    let mut record = record(out.total(), &residuals, out.terms());
                    record["root"] = out.root.into();
                    record["weights"] = out.weights.to_vec().into();
                    if let Some((residual, products)) = out.response {
                        record["response_residual"] = residual.into();
                        record["response_products"] = products.into();
                    }
                    if let Some(nevpt2) = &out.nevpt2 {
                        let fields = serde_json::to_value(nevpt2).expect("plain numbers");
                        for (key, value) in fields.as_object().into_iter().flatten() {
                            record[key] = value.clone();
                        }
                    }
                    if let Some(beta) = out.beta {
                        record["dynamic_weights_beta"] = beta.into();
                        record["mix"] = out.mix.to_vec().into();
                        record["response_residuals"] = out.residuals.to_vec().into();
                    }
                    record
                },
                |out, _, record| {
                    let r: GradientRecord = read_back::<Self, _>(RECORD, record)?;
                    if r.root != out.root || r.weights.len() != out.weights.len() {
                        return Err(Error::config(format!(
                            "[{}] load = true: '{RECORD}' is root {} of {} roots, not \
                             [gradient] root = {} of [casscf]'s {}",
                            Self::NAME,
                            r.root,
                            r.weights.len(),
                            out.root,
                            out.weights.len()
                        )));
                    }
                    let dynamic = (r.mix.len(), r.response_residuals.len());
                    if r.dynamic_weights_beta != out.beta
                        || dynamic != (out.mix.len(), out.residuals.len())
                    {
                        return Err(Error::config(format!(
                            "[{}] load = true: '{RECORD}' is at dynamic_weights_beta = {:?}, \
                             not [casscf]'s {:?}",
                            Self::NAME,
                            r.dynamic_weights_beta,
                            out.beta
                        )));
                    }
                    out.mix.copy_from_slice(&r.mix);
                    out.residuals.copy_from_slice(&r.response_residuals);
                    (out.energy, out.gradient_norm) = (r.energy, r.gradient_norm);
                    out.weights.copy_from_slice(&r.weights);
                    out.response = r.response_residual.zip(r.response_products);
                    out.nevpt2 = r.nevpt2;
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &CasscfGradientOutput, _: &Shared) -> Vec<String> {
        let g = out.total();
        let largest = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
        Vec::from([format!(
            "casscf_gradient: root {}: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr, \
             at |g| = {:.1e}{}",
            out.root,
            out.gradient_norm,
            out.response.map_or(String::new(), |(r, _)| format!(
                ", Z-vector residual {r:.1e}"
            ))
        )])
    }
}
