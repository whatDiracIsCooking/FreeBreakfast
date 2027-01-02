//! `Nac<Casscf>`, the CASSCF's `nac` (`docs/casscf_gradient.md`, "Steps",
//! "The coupling"; `docs/derivatives.md`, "What a method implements with
//! its own body"), a host step: the coupling ⟨I|∂J/∂R⟩ between the
//! CASSCF's roots `[nac] states = [I, J]`, bra and ket, from
//! `df_gradient`'s densities at the numerator's functional and its CSF
//! matrix. Its table is `[nac]`, beside `[casscf]`, which selects the
//! coupling's chain.
//!
//! **Its files** (the parent's "Their files"), on by default where
//! planned: `nac.npy`, the total d_IJ, `n_atom × 3` in C order, and
//! `nac.json`, whose `states`, `energies`, `gap`, `mult_ediff`,
//! `use_etfs`, `numerator` (h_IJ), `csf` (d^CSF), `response_residual` and
//! `response_products` (the Z-vector's true residual, the largest with
//! dynamic weights, and H̃'s products, all of them), `weights` (the
//! converged ones) and with dynamic weights `dynamic_weights_beta` (β)
//! and `mix` (u) a load reads; a record of another pair, other options or
//! another β is refused.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_mcscf::nac::{combine, csf_term, numerator};
use serde::{Deserialize, Serialize};

use super::coupling::{gap, pair};
use super::response::CasscfResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Casscf, Method};
use crate::steps::gradient::df::DfGradient;
use crate::steps::nac::{FILE, Nac, NacOutput, NacTable, RECORD, rows};
use crate::steps::{Entry, StepKind, aux_basis};

/// The CASSCF's part of [`NacOutput`], `Nac<Casscf>`'s: the coupling
/// ⟨I|∂J/∂R⟩ (`docs/casscf_gradient.md`, "The coupling"), `n_atom × 3` at
/// `3 A + k`, bohr⁻¹,
///
/// ```text
/// h_IJ = Σ D dT + Σ D dV − Σ W dS + Σ Γ_P,mn d(mn|P)/dR + Σ W_PQ d(P|Q)/dR
/// d^CSF_IJ = ½ G[Dᵀ − D]        d_IJ = h_IJ / (E_J − E_I) + d^CSF_IJ
/// ```
///
/// is the output's total by `[nac] mult_ediff` and `use_etfs`, h_IJ
/// (hartree/bohr) its numerator and d^CSF its CSF term; this is the pair,
/// its energies, the Z-vector's true residual and products, the weights
/// and with dynamic weights β and u, which `nac.json` records.
pub struct CasscfNacRecord {
    states: (usize, usize),
    energies: (f64, f64),
    options: (bool, bool),
    response: (f64, usize),
    /// The converged weights; with dynamic weights β and u, empty at fixed.
    weights: HeapBuf<f64>,
    beta: Option<f64>,
    mix: HeapBuf<f64>,
}

impl CasscfNacRecord {
    /// The bra's and the ket's energies, E_I and E_J, hartree.
    #[must_use]
    pub fn energies(&self) -> (f64, f64) {
        self.energies
    }

    /// `casscf_response`'s true residual `‖H̃ z_o + g^(IJ)‖` and its
    /// products of H̃.
    #[must_use]
    pub fn response(&self) -> (f64, usize) {
        self.response
    }
}

/// `nac.json`'s fields, every one a load's.
#[derive(Serialize, Deserialize)]
struct Record {
    states: [usize; 2],
    energies: [f64; 2],
    gap: f64,
    mult_ediff: bool,
    use_etfs: bool,
    numerator: Vec<[f64; 3]>,
    csf: Vec<[f64; 3]>,
    response_residual: f64,
    response_products: usize,
    #[serde(default)]
    weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic_weights_beta: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mix: Vec<f64>,
}

impl Step<MainBus> for Nac<Casscf> {
    const NAME: &'static str = "nac";
    type Output = NacOutput;
    type Reads = (CasscfStep, CasscfResponseStep, DfGradient<Casscf>);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<NacOutput> {
        &bus.nac
    }

    /// The total, the numerator and the CSF term on the heap, `3 n_atom`
    /// each, the weights and with dynamic weights u, `nroots` each. No
    /// scratch: D, W and the CSF matrix are
    /// `df_gradient`'s.
    ///
    /// # Errors
    /// None past setup's: the pair is `[nac]`'s, checked there.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<NacOutput> {
        let config = &shared.config;
        let nac = config.options::<Self>();
        let len = 3 * shared.dims.n_atom;
        let casscf = config.options::<CasscfStep>();
        let beta = casscf.dynamic_weights_beta;
        Ok(NacOutput {
            total: budget.heap(len),
            numerator: budget.heap(len),
            csf: budget.heap(len),
            casscf: Some(CasscfNacRecord {
                states: pair(config).unwrap_or_default(),
                energies: (f64::NAN, f64::NAN),
                options: (nac.mult_ediff, nac.use_etfs),
                response: (f64::NAN, 0),
                weights: budget.heap(casscf.nroots),
                beta,
                mix: budget.heap(if beta.is_some() { casscf.nroots } else { 0 }),
            }),
            nevpt2: None,
            caspt2: None,
        })
    }

    /// `fb_mcscf::nac`'s `numerator` at the pass, h_IJ, and `csf_term`
    /// at its CSF matrix, d^CSF, inside the host pool; then the total by
    /// the options (`combine`).
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the gap's refusal, `Unsupported`
    /// under 1e-10 hartree without `mult_ediff`.
    fn compute(
        out: &mut NacOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let casscf = view.read(CasscfStep);
        let pass = view.read(DfGradient::<Casscf>(PhantomData));
        let response = view.read(CasscfResponseStep);
        let Some(record) = out.casscf.as_mut() else {
            return Ok(());
        };
        let gap = gap(&shared.config, casscf.energies(), record.states)?;
        let stage = scope!("one-electron terms");
        let of = pass.pass(0);
        let (basis, molecule) = (&shared.basis, &shared.molecule);
        shared.host_pool().install(|| {
            numerator((basis, aux, molecule), of, &mut out.numerator);
            csf_term(basis, pass.csf_matrix(), &mut out.csf);
        });
        drop(stage);
        combine(
            &mut out.total,
            (&out.numerator, &out.csf),
            gap,
            record.options,
        );
        let (bra, ket) = record.states;
        record.energies = (casscf.energies()[bra], casscf.energies()[ket]);
        record.response = response.report();
        record.weights.copy_from_slice(casscf.weights());
        record.mix.copy_from_slice(response.mix());
        Ok(())
    }

    fn load(
        out: &mut NacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &NacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nac.json` and `nac.npy` (the module doc's "Its files").
impl Entry for Nac<Casscf> {
    type Options = NacTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<NacOutput>> {
        let total: HostArray<NacOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::record(RECORD, casscf_record, set_casscf_record),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &NacOutput, _: &Shared) -> Vec<String> {
        let Some(c) = &out.casscf else {
            return Vec::new();
        };
        let (bra, ket) = c.states;
        Vec::from([format!(
            "nac: <{bra}|d{ket}> at a gap of {:.6e} hartree: max |d| = {:.6e}, max |h| = {:.6e}, \
             max |d^CSF| = {:.6e}{}{}, Z-vector residual {:.1e}",
            c.energies.1 - c.energies.0,
            max_abs(&out.total),
            max_abs(&out.numerator),
            max_abs(&out.csf),
            if c.options.0 { ", times the gap" } else { "" },
            if c.options.1 { ", no CSF term" } else { "" },
            c.response.0
        )])
    }
}

/// `nac.json` from `out`.
fn casscf_record(out: &NacOutput, _: &Shared) -> serde_json::Value {
    let Some(c) = &out.casscf else {
        return serde_json::Value::Null;
    };
    let record = Record {
        states: [c.states.0, c.states.1],
        energies: [c.energies.0, c.energies.1],
        gap: c.energies.1 - c.energies.0,
        mult_ediff: c.options.0,
        use_etfs: c.options.1,
        numerator: rows(&out.numerator),
        csf: rows(&out.csf),
        response_residual: c.response.0,
        response_products: c.response.1,
        weights: c.weights.to_vec(),
        dynamic_weights_beta: c.beta,
        mix: c.mix.to_vec(),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nac.json` read back into `out`: refused, `InvalidConfig` naming the
/// table and the file, for another pair, options or β, over another count
/// of roots or atoms.
fn set_casscf_record(out: &mut NacOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = read_back::<Nac<Casscf>, _>(RECORD, value)?;
    let Some(c) = out.casscf.as_mut() else {
        return Ok(());
    };
    let options = (r.mult_ediff, r.use_etfs);
    let lengths = (r.weights.len(), r.mix.len());
    if (r.states[0], r.states[1]) != c.states
        || options != c.options
        || r.dynamic_weights_beta != c.beta
        || lengths != (c.weights.len(), c.mix.len())
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is states = {:?} at mult_ediff = {}, use_etfs = {}, \
             dynamic_weights_beta = {:?} over {} roots, not the run's {:?} at {}, {}, {:?} \
             over {}",
            Nac::<Casscf>::TABLE,
            r.states,
            r.mult_ediff,
            r.use_etfs,
            r.dynamic_weights_beta,
            r.weights.len(),
            [c.states.0, c.states.1],
            c.options.0,
            c.options.1,
            c.beta,
            c.weights.len()
        )));
    }
    let len = out.numerator.len();
    if r.numerator.len() * 3 != len || r.csf.len() * 3 != len {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' holds {} and {} atoms' rows, not {}",
            Nac::<Casscf>::TABLE,
            r.numerator.len(),
            r.csf.len(),
            len / 3
        )));
    }
    out.numerator.copy_from_slice(r.numerator.as_flattened());
    out.csf.copy_from_slice(r.csf.as_flattened());
    c.energies = (r.energies[0], r.energies[1]);
    c.response = (r.response_residual, r.response_products);
    c.weights.copy_from_slice(&r.weights);
    c.mix.copy_from_slice(&r.mix);
    Ok(())
}
