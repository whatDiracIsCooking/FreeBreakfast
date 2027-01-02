//! `Gradient<Casscf>`, the CASSCF's `gradient` (`docs/casscf_gradient.md`,
//! "Steps"; `docs/derivatives.md`, "What a method implements with its own
//! body"), a host step and an impl of its own beside the blanket one: the
//! one-electron terms of `OneElectronGradient<Casscf>`, at `densities`' D
//! and W, the metric's `Σ W_PQ d(P|Q)/dR` at `DfGradient<Casscf>`'s W_PQ,
//! its three-center term and the sum, with the root, the weights, a state
//! average's response, the dynamic weights and NEVPT2's or CASPT2's record.
//! NEVPT2's gradient is this step behind `nevpt2_response`, CASPT2's behind
//! `caspt2_response`.
//!
//! **Its files** (the parent's "Their files"), on by default where
//! planned: `gradient.npy`, `n_atom × 3` in C order, and `gradient.json`
//! ([`record`]), whose `energy` (the root's), `gradient_norm` (the
//! CASSCF's ‖g‖), `root`, `weights` and, of a state average,
//! `response_residual` and `response_products` (the Z-vector's true
//! residual, the largest of the roots' with dynamic weights, and H̃'s
//! products, all of them) and with dynamic weights `dynamic_weights_beta`
//! (β), `mix` (v = e_I + u, beside `[nevpt2]` ρ + q + u,
//! beside `[caspt2]` e_I + u) and
//! `response_residuals` (each root's solve's) a load reads, and whose
//! `sum_over_atoms`, `max_abs`, `rms` and `terms` are a report's. A load
//! requires the fields the run's plan writes, of a state average the
//! response's and beside `[nevpt2]` or `[caspt2]` its record's, a record without
//! one refused at setup ([`record::read`](super::record::read)); a load
//! beside `[gradient] terms` is refused there too. Of several `[gradient]
//! roots`, `gradient.npy` is `k × n_atom × 3`, the states leading in the
//! list's order, and `gradient.json` gains `roots` and holds each state's
//! field as a list in that order, `gradient_norm`, `weights`,
//! `contraction`, `eigenvalues` and CASPT2's settings once; a load of a record of other
//! states is refused naming the key and the file.

use std::marker::PhantomData;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::lt;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_integrals_host::df_gradient::{sum, two_electron_term};
use serde_json::Value;

use super::TERMS;
use super::files::root;
use super::record::{Caspt2Record, Nevpt2Record, read, record, set};
use super::response::CasscfResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::caspt2::response::Caspt2ResponseStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Casscf, Method};
use crate::steps::gradient::df::DfGradient;
use crate::steps::gradient::sum::{Gradient, GradientOutput};
use crate::steps::gradient::{FILE, GradientTable, RECORD, check_record};
use crate::steps::nevpt2::response::{Nevpt2ResponseOutput, Nevpt2ResponseStep};
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::{Entry, StepKind, aux_basis};

/// Holds the CASSCF's part of [`GradientOutput`], `Gradient<Casscf>`'s.
///
/// It is the gradient of the CASSCF's root `[gradient] root`, or of each
/// multistate state of `[gradient] roots`, one after another in the output's total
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
    /// One a state: the root, or `[gradient] roots`.
    pub(super) roots: Vec<usize>,
    pub(super) energies: Vec<f64>,
    pub(super) gradient_norm: f64,
    pub(super) weights: HeapBuf<f64>,
    pub(super) response: Option<(f64, usize)>,
    /// With dynamic weights β, and v and each root's residual, `nroots`
    /// each; empty at fixed weights.
    pub(super) beta: Option<f64>,
    pub(super) mix: HeapBuf<f64>,
    pub(super) residuals: HeapBuf<f64>,
    /// Beside `[nevpt2]`, the NEVPT2 gradient's record a state:
    /// `nevpt2_response`'s scalars, which `gradient.json` holds beside the
    /// CASSCF's; empty otherwise.
    pub(super) nevpt2: Vec<Nevpt2Record>,
    /// Beside `[caspt2]`, the CASPT2 gradient's a state,
    /// `caspt2_response`'s scalars; empty otherwise.
    pub(super) caspt2: Vec<Caspt2Record>,
}

impl CasscfGradientRecord {
    /// The states whose gradients the total holds, in its order: `[gradient]
    /// roots`, or the one root.
    #[must_use]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// The `k`-th state's energy, hartree.
    #[must_use]
    #[debug_requires(lt!(k, self.roots.len()), "k is a state")]
    pub fn energy(&self, k: usize) -> f64 {
        self.energies[k]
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

impl Step<MainBus> for Gradient<Casscf> {
    const NAME: &'static str = "gradient";
    type Output = GradientOutput;
    type Reads = (
        CasscfStep,
        Option<CasscfResponseStep>,
        OneElectronGradient<Casscf>,
        DfGradient<Casscf>,
        Option<Nevpt2ResponseStep>,
        Option<Caspt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<GradientOutput> {
        &bus.gradient
    }

    /// The gradient on the heap, a state's after another's, and the five
    /// terms under `[gradient] terms`; the root's weights, and with dynamic
    /// weights v and each root's residual. No scratch: D and W are
    /// `densities`'.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`, or of a
    /// `gradient.json` that is not the record, is of other states or
    /// lacks a field the plan writes (`record::read`); for `[gradient]
    /// terms` beside `roots`, naming both: a state's terms are one
    /// state's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let (config, options) = (&shared.config, shared.options::<Self>());
        let roots = (options.roots.clone()).unwrap_or_else(|| Vec::from([root(config)]));
        if options.terms && roots.len() > 1 {
            return Err(Error::config(format!(
                "[{}] terms = true beside roots = {roots:?}: the terms apart are one \
                 state's; set [gradient] root",
                Self::TABLE
            )));
        }
        if let Some(record) = check_record::<Self, Value>(shared, options.terms, RECORD)? {
            read::<Self>(shared, record)?;
        }
        let len = 3 * shared.dims.n_atom;
        let casscf = config.options::<CasscfStep>();
        // At one root the key changes nothing: no response is planned.
        let beta = casscf.dynamic_weights_beta.filter(|_| casscf.nroots > 1);
        let dynamic = if beta.is_some() { casscf.nroots } else { 0 };
        Ok(GradientOutput {
            total: budget.heap(roots.len() * len),
            terms: options.terms.then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            lambda_update: None,
            response_residual: None,
            names: &TERMS,
            casscf: Some(CasscfGradientRecord {
                energies: Vec::from_iter(roots.iter().map(|_| f64::NAN)),
                roots,
                gradient_norm: f64::NAN,
                weights: budget.heap(casscf.nroots),
                response: None,
                beta,
                mix: budget.heap(dynamic),
                residuals: budget.heap(dynamic),
                nevpt2: Vec::new(),
                caspt2: Vec::new(),
            }),
        })
    }

    /// Of each state, inside the host pool `fb_integrals_host::df_gradient`'s
    /// two-electron term at its pass's W; then its sum of the five terms,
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
        let len = one.nuclear_repulsion().len();
        let n = out.casscf.as_ref().map_or(1, |c| c.roots.len());
        for k in 0..n {
            let (_, _, w, three_center) = pass.pass(k);
            let stage = scope!("metric terms");
            let two_electron = shared
                .host_pool()
                .install(|| two_electron_term(aux, None, three_center, w));
            drop(stage);
            let at = k * len..(k + 1) * len;
            let terms = [
                Some(&one.kinetic()[at.clone()]),
                Some(&one.potential()[at.clone()]),
                Some(&one.overlap()[at.clone()]),
                Some(two_electron.as_slice()),
                Some(one.nuclear_repulsion()),
            ];
            sum(&terms, &mut out.total[at], out.terms.as_deref_mut());
        }
        let Some(record) = out.casscf.as_mut() else {
            return Ok(());
        };
        for (k, energy) in record.energies.iter_mut().enumerate() {
            *energy = (casscf.energies().get(record.roots[k]).copied()).unwrap_or(f64::NAN);
        }
        if let Some(nevpt2) = view.read_optional(Nevpt2ResponseStep) {
            record.nevpt2 = (0..n).map(|k| state(&nevpt2, k)).collect();
            for (energy, r) in record.energies.iter_mut().zip(&record.nevpt2) {
                *energy = r.e_casscf + r.e_corr;
            }
            record.residuals.copy_from_slice(nevpt2.residuals());
            (record.mix.iter_mut().zip(nevpt2.mix(0))).for_each(|(to, v)| *to = *v);
        }
        if let Some(caspt2) = view.read_optional(Caspt2ResponseStep) {
            record.caspt2 = (record.roots.iter().enumerate())
                .map(|(k, &root)| Caspt2Record::of(&caspt2, k, root))
                .collect();
            for (energy, r) in record.energies.iter_mut().zip(&record.caspt2) {
                *energy = r.e_casscf + r.e2;
            }
            record.residuals.copy_from_slice(caspt2.residuals());
            // Dynamic weights hold one state's.
            let passes = caspt2.passes();
            (record.mix.iter_mut().zip(passes[0].mix)).for_each(|(to, v)| *to = *v);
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
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// What `gradient.json` holds of `nevpt2`'s `k`-th state.
fn state(nevpt2: &Nevpt2ResponseOutput, k: usize) -> Nevpt2Record {
    let (e_casscf, e_corr, max_zc, min_inactive_gap, asymmetry, dropped) = nevpt2.report(k);
    let qd = nevpt2.state(k);
    Nevpt2Record {
        contraction: format!("{:?}", nevpt2.contraction()).to_lowercase(),
        e_casscf,
        e_corr,
        max_zc,
        min_inactive_gap,
        asymmetry,
        dropped,
        state: qd.map(|(k, _, _)| k),
        eigenvalues: qd.map(|(_, e, _)| e.to_vec()).unwrap_or_default(),
        max_zeta: qd.map(|(_, _, g)| g[0]),
        root_gap: qd.map(|(_, _, g)| g[1]),
        heff_gap: qd.map(|(_, _, g)| g[2]),
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Its files").
impl Entry for Gradient<Casscf> {
    type Options = GradientTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    fn files(config: &Config, dims: &Dims) -> Vec<File<GradientOutput>> {
        let total: HostArray<GradientOutput> = (|out| &out.total, |out| &mut out.total);
        let mut shape = Vec::from([dims.n_atom, 3]);
        if let Some(roots) = &config.options::<Self>().roots {
            shape.insert(0, roots.len());
        }
        Vec::from([
            File::<GradientOutput>::record(RECORD, |out, _| record(out), set::<Self>),
            File::host(FILE, shape, true, total),
        ])
    }

    fn lines(out: &GradientOutput, _: &Shared) -> Vec<String> {
        let Some(c) = &out.casscf else {
            return Vec::new();
        };
        let len = out.total().len() / c.roots.len();
        (c.roots.iter().enumerate())
            .map(|(k, root)| {
                let g = &out.total()[k * len..(k + 1) * len];
                let largest = max_abs(g);
                let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
                format!(
                    "gradient: root {root}: max |dE/dR| = {largest:.6e}, rms {rms:.6e} \
                     hartree/bohr, at |g| = {:.1e}{}",
                    c.gradient_norm,
                    c.response.map_or(String::new(), |(r, _)| format!(
                        ", Z-vector residual {r:.1e}"
                    ))
                )
            })
            .collect()
    }
}
