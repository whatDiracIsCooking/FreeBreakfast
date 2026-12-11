//! The `casscf_nac` step (`docs/casscf_gradient.md`, "Steps", "The
//! coupling"), a host step: the coupling ⟨I|∂J/∂R⟩ between the CASSCF's
//! roots `[nac] states = [I, J]`, bra and ket, from `casscf_df_gradient`'s
//! densities at the numerator's functional and its CSF matrix. Its table
//! is `[nac]`, beside `[casscf]`, which selects the coupling's chain.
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

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::s_overlap_gradient::{overlap_gradient, overlap_half_gradient};
use serde::{Deserialize, Serialize};

pub use super::coupling::NacTable;
use super::coupling::{gap, pair};
use super::df::CasscfDfGradientStep;
use super::response::CasscfResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::{Entry, StepKind, aux_basis};

/// The `casscf_nac` step: a host step with no lock.
#[derive(Clone, Copy)]
pub struct CasscfNacStep;

/// The coupling ⟨I|∂J/∂R⟩ on the host (`docs/casscf_gradient.md`, "The
/// coupling"), `n_atom × 3` at `3 A + k`, bohr⁻¹,
///
/// ```text
/// h_IJ = Σ D dT + Σ D dV − Σ W dS + Σ Γ_P,mn d(mn|P)/dR + Σ W_PQ d(P|Q)/dR
/// d^CSF_IJ = ½ G[Dᵀ − D]        d_IJ = h_IJ / (E_J − E_I) + d^CSF_IJ
/// ```
///
/// the total by `[nac] mult_ediff` and `use_etfs`; its numerator h_IJ
/// (hartree/bohr) and CSF term apart, the pair, its energies, the
/// Z-vector's true residual and products, the weights and with dynamic
/// weights β and u, which `nac.json` records.
pub struct CasscfNacOutput {
    total: HeapSlab<f64>,
    numerator: HeapSlab<f64>,
    csf: HeapSlab<f64>,
    states: (usize, usize),
    energies: (f64, f64),
    options: (bool, bool),
    response: (f64, usize),
    /// The converged weights; with dynamic weights β and u, empty at fixed.
    weights: HeapSlab<f64>,
    beta: Option<f64>,
    mix: HeapSlab<f64>,
}

impl CasscfNacOutput {
    /// d_IJ by the options, bohr⁻¹ (hartree/bohr under `mult_ediff`).
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// The numerator h_IJ, hartree/bohr: translation-invariant.
    #[must_use]
    pub fn numerator(&self) -> &[f64] {
        &self.numerator
    }

    /// The CSF term d^CSF_IJ, bohr⁻¹, whatever the options.
    #[must_use]
    pub fn csf(&self) -> &[f64] {
        &self.csf
    }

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

/// A derivative pass's numerator into `numerator` (`n_atom × 3`): inside
/// the host pool `fb-integrals-host`'s kinetic and potential gradients at
/// the pass's D, the overlap's at its W and `Σ W_PQ d(P|Q)/dR` at its
/// W_PQ, with its three-center term, `(d, energy_weighted, w_pq,
/// three_center)` as `casscf_df_gradient` leaves them; the QD-NEVPT2
/// coupling's `nevpt2_nac` sums each of its passes so.
pub(crate) fn terms(
    shared: &Shared,
    aux: &fb_basis::BasisSet,
    (d, energy_weighted, w_pq, three_center): (&[f64], &[f64], &[f64], &[f64]),
    numerator: &mut [f64],
) {
    let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
    let basis = &shared.basis;
    let (kinetic, potential, overlap, metric) = shared.host_pool().install(|| {
        (
            fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, d),
            fb_integrals_host::v_potential_en_gradient::potential_en_gradient(basis, &charges, d),
            overlap_gradient(basis, energy_weighted),
            metric_gradient(aux, w_pq),
        )
    });
    for (i, h) in numerator.iter_mut().enumerate() {
        *h = kinetic[i] + potential[i] - overlap[i] + three_center[i] + metric[i];
    }
}

/// The CSF term ½ G[M] into `csf` (`n_atom × 3`) of a basis-motion matrix
/// M, `n_ao²`, by the overlap's half derivative inside the host pool: the
/// CASSCF coupling's at `casscf_df_gradient`'s Dᵀ − D, and the QD-NEVPT2
/// coupling's at each piece's.
pub(crate) fn csf_term(shared: &Shared, matrix: &[f64], csf: &mut [f64]) {
    let half = (shared.host_pool()).install(|| overlap_half_gradient(&shared.basis, matrix));
    for (csf, g) in csf.iter_mut().zip(&half) {
        *csf = 0.5 * g;
    }
}

/// d_IJ from the numerator `h`, the CSF term `csf` and the gap E_J − E_I
/// by `(mult_ediff, use_etfs)`, into `total` (`docs/casscf_gradient.md`,
/// "The coupling", the options' table).
pub(crate) fn combine(
    total: &mut [f64],
    (h, csf): (&[f64], &[f64]),
    gap: f64,
    options: (bool, bool),
) {
    for ((d, h), csf) in total.iter_mut().zip(h).zip(csf) {
        *d = match options {
            (false, false) => h / gap + csf,
            (false, true) => h / gap,
            (true, false) => h + gap * csf,
            (true, true) => *h,
        };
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

/// `nac.json`.
const RECORD: &str = "nac.json";
/// d_IJ's file, `n_atom × 3`.
const FILE: &str = "nac.npy";

impl Step<MainBus> for CasscfNacStep {
    const NAME: &'static str = "casscf_nac";
    type Output = CasscfNacOutput;
    type Reads = (CasscfStep, CasscfResponseStep, CasscfDfGradientStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfNacOutput> {
        &bus.casscf_nac
    }

    /// The total, the numerator and the CSF term on the heap, `3 n_atom`
    /// each, the weights and with dynamic weights u, `nroots` each. No
    /// scratch: D, W and the CSF matrix are
    /// `casscf_df_gradient`'s.
    ///
    /// # Errors
    /// None past setup's: the pair is `[nac]`'s, checked there.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfNacOutput> {
        let config = &shared.config;
        let nac = config.options::<Self>();
        let len = 3 * shared.dims.n_atom;
        let casscf = config.options::<CasscfStep>();
        let beta = casscf.dynamic_weights_beta;
        Ok(CasscfNacOutput {
            total: budget.heap(len),
            numerator: budget.heap(len),
            csf: budget.heap(len),
            states: pair(config).unwrap_or_default(),
            energies: (f64::NAN, f64::NAN),
            options: (nac.mult_ediff, nac.use_etfs),
            response: (f64::NAN, 0),
            weights: budget.heap(casscf.nroots),
            beta,
            mix: budget.heap(if beta.is_some() { casscf.nroots } else { 0 }),
        })
    }

    /// `terms` at the pass, h_IJ, and `csf_term` at its CSF matrix,
    /// d^CSF; then the total by the options.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the gap's refusal, `Unsupported`
    /// under 1e-10 hartree without `mult_ediff`.
    fn compute(
        out: &mut CasscfNacOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let casscf = view.read(CasscfStep);
        let pass = view.read(CasscfDfGradientStep);
        let response = view.read(CasscfResponseStep);
        let gap = gap(&shared.config, casscf.energies(), out.states)?;
        let stage = scope!("one-electron terms");
        let of = (
            pass.d(),
            pass.energy_weighted(),
            pass.w(),
            pass.three_center(),
        );
        terms(shared, aux, of, &mut out.numerator);
        csf_term(shared, pass.csf_matrix(), &mut out.csf);
        drop(stage);
        combine(&mut out.total, (&out.numerator, &out.csf), gap, out.options);
        let (bra, ket) = out.states;
        out.energies = (casscf.energies()[bra], casscf.energies()[ket]);
        out.response = response.report();
        out.weights.copy_from_slice(casscf.weights());
        out.mix.copy_from_slice(response.mix());
        Ok(())
    }

    fn load(
        out: &mut CasscfNacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfNacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The rows of an `n_atom × 3` array at `3 A + k`.
fn rows(x: &[f64]) -> Vec<[f64; 3]> {
    x.as_chunks::<3>().0.to_vec()
}

/// `nac.json` and `nac.npy` (the module doc's "Its files").
impl Entry for CasscfNacStep {
    type Options = NacTable;
    const KIND: StepKind = StepKind::Property;
    const TABLE: &'static str = "nac";

    fn files(_: &Config, dims: &Dims) -> Vec<File<CasscfNacOutput>> {
        let total: HostArray<CasscfNacOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<CasscfNacOutput>::record(
                RECORD,
                |out, _| {
                    let record = Record {
                        states: [out.states.0, out.states.1],
                        energies: [out.energies.0, out.energies.1],
                        gap: out.energies.1 - out.energies.0,
                        mult_ediff: out.options.0,
                        use_etfs: out.options.1,
                        numerator: rows(&out.numerator),
                        csf: rows(&out.csf),
                        response_residual: out.response.0,
                        response_products: out.response.1,
                        weights: out.weights.to_vec(),
                        dynamic_weights_beta: out.beta,
                        mix: out.mix.to_vec(),
                    };
                    serde_json::to_value(record).expect("the record is plain numbers")
                },
                |out, _, value| {
                    let r: Record = read_back::<Self, _>(RECORD, value)?;
                    let options = (r.mult_ediff, r.use_etfs);
                    let lengths = (r.weights.len(), r.mix.len());
                    if (r.states[0], r.states[1]) != out.states
                        || options != out.options
                        || r.dynamic_weights_beta != out.beta
                        || lengths != (out.weights.len(), out.mix.len())
                    {
                        return Err(Error::config(format!(
                            "[{}] load = true: '{RECORD}' is states = {:?} at mult_ediff = {}, \
                             use_etfs = {}, dynamic_weights_beta = {:?} over {} roots, not the \
                             run's {:?} at {}, {}, {:?} over {}",
                            Self::TABLE,
                            r.states,
                            r.mult_ediff,
                            r.use_etfs,
                            r.dynamic_weights_beta,
                            r.weights.len(),
                            [out.states.0, out.states.1],
                            out.options.0,
                            out.options.1,
                            out.beta,
                            out.weights.len()
                        )));
                    }
                    let len = out.numerator.len();
                    if r.numerator.len() * 3 != len || r.csf.len() * 3 != len {
                        return Err(Error::config(format!(
                            "[{}] load = true: '{RECORD}' holds {} and {} atoms' rows, not {}",
                            Self::TABLE,
                            r.numerator.len(),
                            r.csf.len(),
                            len / 3
                        )));
                    }
                    out.numerator.copy_from_slice(r.numerator.as_flattened());
                    out.csf.copy_from_slice(r.csf.as_flattened());
                    out.energies = (r.energies[0], r.energies[1]);
                    out.response = (r.response_residual, r.response_products);
                    out.weights.copy_from_slice(&r.weights);
                    out.mix.copy_from_slice(&r.mix);
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &CasscfNacOutput, _: &Shared) -> Vec<String> {
        let largest = |x: &[f64]| x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let (bra, ket) = out.states;
        Vec::from([format!(
            "casscf_nac: <{bra}|d{ket}> at a gap of {:.6e} hartree: max |d| = {:.6e}, max |h| = \
             {:.6e}, max |d^CSF| = {:.6e}{}{}, Z-vector residual {:.1e}",
            out.energies.1 - out.energies.0,
            largest(&out.total),
            largest(&out.numerator),
            largest(&out.csf),
            if out.options.0 { ", times the gap" } else { "" },
            if out.options.1 { ", no CSF term" } else { "" },
            out.response.0
        )])
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::combine;

    /// The four combinations of `mult_ediff` and `use_etfs` at the skew
    /// H₂CO SA-3's (0, 1) against `fb-mcscf`'s `casscf_nac.json`, PySCF's
    /// `nac.sacasscf` (`docs/casscf_gradient.md`, "The coupling"): its
    /// `total` and `etf` from the file's `h` and `csf` at its gap, and each
    /// times the gap under `mult_ediff`, to 1e-12 of the total's largest:
    /// the same doubles, one division apart.
    #[test]
    fn the_options_combine_as_pyscfs() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/casscf_nac.json");
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let case = (doc["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == "h2co_skew_ccpvdz_sa3")
            .unwrap();
        let pair = (case["couplings"].as_array().unwrap().iter())
            .find(|c| c["bra"] == 0 && c["ket"] == 1)
            .unwrap();
        let rows = |key: &str| -> Vec<f64> {
            (pair[key].as_array().unwrap().iter())
                .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
                .collect()
        };
        let (h, csf, total, etf) = (rows("h"), rows("csf"), rows("total"), rows("etf"));
        let gap = pair["energy_gap"].as_f64().unwrap();
        let largest = total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (options, scale, want) in [
            ((false, false), 1.0, &total),
            ((false, true), 1.0, &etf),
            ((true, false), gap, &total),
            ((true, true), gap, &etf),
        ] {
            let mut got: Vec<f64> = h.iter().map(|_| f64::NAN).collect();
            combine(&mut got, (&h, &csf), gap, options);
            let off = (got.iter().zip(want.iter()))
                .fold(0.0_f64, |m, (g, w)| m.max((g - scale * w).abs()));
            assert!(
                off <= 1e-12 * largest * scale,
                "{options:?}: off by {off:e}"
            );
        }
    }
}
