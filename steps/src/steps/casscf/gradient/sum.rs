//! `Gradient<Casscf>`, the CASSCF's `gradient` (`docs/casscf_gradient.md`,
//! "Steps"; `docs/derivatives.md`, "What a method implements with its own
//! body"), a host step and an impl of its own beside the blanket one: the
//! one-electron terms of `OneElectronGradient<Casscf>`, at `densities`' D
//! and W, the metric's `Σ W_PQ d(P|Q)/dR` at `DfGradient<Casscf>`'s W_PQ,
//! its three-center term and the sum, with the root, the weights, a state
//! average's response, the dynamic weights and NEVPT2's record. NEVPT2's
//! gradient is this step behind `nevpt2_response`.
//!
//! **Its files** (the parent's "Their files"), on by default where
//! planned: `gradient.npy`, `n_atom × 3` in C order, and `gradient.json`
//! ([`record`]), whose `energy` (the root's), `gradient_norm` (the
//! CASSCF's ‖g‖), `root`, `weights` and, of a state average,
//! `response_residual` and `response_products` (the Z-vector's true
//! residual, the largest of the roots' with dynamic weights, and H̃'s
//! products, all of them) and with dynamic weights `dynamic_weights_beta`
//! (β), `mix` (v = e_I + u, beside `[nevpt2]` ρ + q + u) and
//! `response_residuals` (each root's solve's) a load reads, and whose
//! `sum_over_atoms`, `max_abs`, `rms` and `terms` are a report's. A load
//! beside `[gradient] terms` is refused at setup.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_gradient::{sum, two_electron_term};
use serde::Deserialize;

use super::TERMS;
use super::files::root;
use super::response::CasscfResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Casscf, Method};
use crate::steps::gradient::df::DfGradient;
use crate::steps::gradient::sum::{Gradient, GradientOutput};
use crate::steps::gradient::{FILE, GradientTable, RECORD, record};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::{Entry, StepKind, aux_basis};

/// The CASSCF's part of [`GradientOutput`], `Gradient<Casscf>`'s: the
/// gradient of the CASSCF's root `[gradient] root`
/// (`docs/casscf_gradient.md`, "The gradient"), `n_atom × 3` at `3 A + k`,
/// hartree/bohr,
///
/// ```text
/// dE/dR = Σ D dT + Σ D dV − Σ W dS + Σ Γ_P,mn d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
/// ```
///
/// is the output's total, its five terms under `[gradient] terms`; this is
/// the root's energy, the
/// CASSCF's ‖g‖, the root and the weights (with dynamic weights the
/// converged ones), and of a state average the Z-vector's true residual
/// and products, with dynamic weights β, v and each root's residual, which
/// `gradient.json` records beside it: the gradient is first order in ‖g‖
/// and the residual.
pub struct CasscfGradientRecord {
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

impl CasscfGradientRecord {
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

impl Step<MainBus> for Gradient<Casscf> {
    const NAME: &'static str = "gradient";
    type Output = GradientOutput;
    type Reads = (
        CasscfStep,
        Option<CasscfResponseStep>,
        OneElectronGradient<Casscf>,
        DfGradient<Casscf>,
        Option<Nevpt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<GradientOutput> {
        &bus.gradient
    }

    /// The gradient on the heap, and the five terms under `[gradient]
    /// terms`; the root's weights, and with dynamic weights v and each
    /// root's residual. No scratch: D and W are `densities`'.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let (config, options) = (&shared.config, shared.options::<Self>());
        if options.terms && options.load {
            return Err(Error::config(format!(
                "[{}] load beside [gradient] terms = true: its files hold the sum alone",
                Self::TABLE
            )));
        }
        let len = 3 * shared.dims.n_atom;
        let casscf = config.options::<CasscfStep>();
        // At one root the key changes nothing: no response is planned.
        let beta = casscf.dynamic_weights_beta.filter(|_| casscf.nroots > 1);
        let dynamic = if beta.is_some() { casscf.nroots } else { 0 };
        Ok(GradientOutput {
            total: budget.heap(len),
            terms: options.terms.then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            lambda_update: None,
            response_residual: None,
            names: &TERMS,
            casscf: Some(CasscfGradientRecord {
                energy: f64::NAN,
                gradient_norm: f64::NAN,
                root: root(config),
                weights: budget.heap(casscf.nroots),
                response: None,
                beta,
                mix: budget.heap(dynamic),
                residuals: budget.heap(dynamic),
                nevpt2: None,
            }),
        })
    }

    /// Inside the host pool `fb_integrals_host::df_gradient`'s
    /// two-electron term at the pass's W; then its sum of the five terms,
    /// the one-electron terms `one_electron_gradient`'s.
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
        let casscf = view.read(CasscfStep);
        let one = view.read(OneElectronGradient::<Casscf>(PhantomData));
        let pass = view.read(DfGradient::<Casscf>(PhantomData));
        let (_, _, w, three_center) = pass.pass(0);
        let stage = scope!("metric terms");
        let two_electron = shared
            .host_pool()
            .install(|| two_electron_term(aux, None, three_center, w));
        drop(stage);
        let terms = [
            Some(one.kinetic()),
            Some(one.potential()),
            Some(one.overlap()),
            Some(two_electron.as_slice()),
            Some(one.nuclear_repulsion()),
        ];
        sum(&terms, &mut out.total, out.terms.as_deref_mut());
        let Some(record) = out.casscf.as_mut() else {
            return Ok(());
        };
        record.energy = (casscf.energies().get(record.root).copied()).unwrap_or(f64::NAN);
        if let Some(nevpt2) = view.read_optional(Nevpt2ResponseStep) {
            let (e_casscf, e_corr, max_zc, min_inactive_gap, asymmetry, dropped) = nevpt2.report();
            record.energy = e_casscf + e_corr;
            let (qd, gaps) = (nevpt2.state(), nevpt2.state().map(|(_, _, gaps)| gaps));
            record.nevpt2 = Some(Nevpt2Record {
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
            record.residuals.copy_from_slice(nevpt2.residuals());
            (record.mix.iter_mut().zip(nevpt2.mix())).for_each(|(to, v)| *to = *v);
        }
        record.gradient_norm = casscf.gradient_norm();
        record.weights.copy_from_slice(casscf.weights());
        let response = view.read_optional(CasscfResponseStep);
        record.response = response.as_ref().map(|r| r.report());
        if let Some(r) = response.filter(|_| record.beta.is_some()) {
            record.mix.copy_from_slice(r.mix());
            record.residuals.copy_from_slice(r.residuals());
        }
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
impl Entry for Gradient<Casscf> {
    type Options = GradientTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<GradientOutput>> {
        let total: HostArray<GradientOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<GradientOutput>::record(
                RECORD,
                |out, _| {
                    let Some(c) = &out.casscf else {
                        return record(out.total(), &[], out.terms());
                    };
                    let residuals = [("energy", c.energy), ("gradient_norm", c.gradient_norm)];
                    let mut record = record(out.total(), &residuals, out.terms());
                    record["root"] = c.root.into();
                    record["weights"] = c.weights.to_vec().into();
                    if let Some((residual, products)) = c.response {
                        record["response_residual"] = residual.into();
                        record["response_products"] = products.into();
                    }
                    if let Some(nevpt2) = &c.nevpt2 {
                        let fields = serde_json::to_value(nevpt2).expect("plain numbers");
                        for (key, value) in fields.as_object().into_iter().flatten() {
                            record[key] = value.clone();
                        }
                    }
                    if let Some(beta) = c.beta {
                        record["dynamic_weights_beta"] = beta.into();
                        record["mix"] = c.mix.to_vec().into();
                        record["response_residuals"] = c.residuals.to_vec().into();
                    }
                    record
                },
                |out, _, record| {
                    let r: GradientRecord = read_back::<Self, _>(RECORD, record)?;
                    let Some(c) = out.casscf.as_mut() else {
                        return Ok(());
                    };
                    if r.root != c.root || r.weights.len() != c.weights.len() {
                        return Err(Error::config(format!(
                            "[{}] load = true: '{RECORD}' is root {} of {} roots, not \
                             [gradient] root = {} of [casscf]'s {}",
                            Self::TABLE,
                            r.root,
                            r.weights.len(),
                            c.root,
                            c.weights.len()
                        )));
                    }
                    let dynamic = (r.mix.len(), r.response_residuals.len());
                    if r.dynamic_weights_beta != c.beta
                        || dynamic != (c.mix.len(), c.residuals.len())
                    {
                        return Err(Error::config(format!(
                            "[{}] load = true: '{RECORD}' is at dynamic_weights_beta = {:?}, \
                             not [casscf]'s {:?}",
                            Self::TABLE,
                            r.dynamic_weights_beta,
                            c.beta
                        )));
                    }
                    c.mix.copy_from_slice(&r.mix);
                    c.residuals.copy_from_slice(&r.response_residuals);
                    (c.energy, c.gradient_norm) = (r.energy, r.gradient_norm);
                    c.weights.copy_from_slice(&r.weights);
                    c.response = r.response_residual.zip(r.response_products);
                    c.nevpt2 = r.nevpt2;
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &GradientOutput, _: &Shared) -> Vec<String> {
        let Some(c) = &out.casscf else {
            return Vec::new();
        };
        let g = out.total();
        let largest = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
        Vec::from([format!(
            "gradient: root {}: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr, at \
             |g| = {:.1e}{}",
            c.root,
            c.gradient_norm,
            c.response.map_or(String::new(), |(r, _)| format!(
                ", Z-vector residual {r:.1e}"
            ))
        )])
    }
}
