//! The `nevpt2_nac` step (`docs/nevpt2_gradient.md`, "The coupling",
//! "Steps"), a host step: the QD-NEVPT2 derivative coupling ⟨P|∂Q/∂R⟩
//! between QD states `[nac] states = [P, Q]`, bra and ket, beside
//! `[nevpt2] quasi_degenerate`, from `casscf_df_gradient`'s passes and
//! `nevpt2_response`'s basis-motion matrices, by `fb_mcscf::nac`'s host
//! terms and combine, `casscf_nac`'s (no second copy). Its table is `[nevpt2_nac]`, its
//! `load` and `write` alone; the coupling's keys are `[nac]`'s.
//!
//! **Its files** (`docs/step_files.md`, "Files"), on by default where
//! planned: `nac.npy`, the total d_PQ, `n_atom × 3` in C order, and
//! `nac.json`, whose `states`, `contraction`, `mult_ediff`, `use_etfs`,
//! `pieces`, H_eff's `eigenvalues` and `eigenvectors` (R, column k at `k
//! n`), `ediff` (E_Q − E_P), `heff_gap`, `root_gap`, `max_zeta`, and h_PQ's,
//! d^CAS's and d^PT2's `residuals` and `products` a load reads; with
//! `pieces`, `numerator` (h_PQ), `cas` (d^CAS), `pt2` (d^PT2) and `csf`,
//! `n_atom` rows of 3 each; with `[casscf] dynamic_weights_beta`,
//! `dynamic_weights_beta`, the converged `weights` and `mix`, h_PQ's
//! ρ^PQ + q + u, then d^CAS's and d^PT2's u, a root each. A record of
//! another pair, contraction, options or β, or over another count of
//! roots, is refused.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_mcscf::nac::{combine, csf_term, numerator};
use serde::{Deserialize, Serialize};

use super::Nevpt2Step;
use super::options::Contraction;
use super::response::{Nevpt2ResponseStep, coupling_states};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::df::CasscfDfGradientStep;
use crate::steps::casscf::gradient::nac::CasscfNacStep;
use crate::steps::{Entry, StepKind, aux_basis};

/// The `nevpt2_nac` step: a host step with no lock.
#[derive(Clone, Copy)]
pub struct Nevpt2NacStep;

/// The QD-NEVPT2 coupling on the host (`docs/nevpt2_gradient.md`, "The
/// coupling"), `n_atom × 3` at `3 A + k`, bohr⁻¹,
///
/// ```text
/// d_PQ = h_PQ / (E_Q − E_P) + d^CAS + d^PT2
/// ```
///
/// each piece a derivative pass's one-electron, metric and three-center
/// terms (`fb_mcscf::nac::numerator`), d^CAS and d^PT2 with their basis
/// motion's CSF term
/// (`csf_term`); the total by `[nac] mult_ediff` and `use_etfs`
/// (`combine` over the pass's sum h_PQ + (E_Q − E_P) (d^CAS + d^PT2)
/// without their CSF terms, and the CSF terms' sum); with `[nac] pieces`
/// h_PQ, d^CAS, d^PT2 and the CSF terms apart; H_eff's spectrum, the gaps
/// and the three solves' residuals, which `nac.json` records.
pub struct Nevpt2NacOutput {
    total: HeapSlab<f64>,
    /// The one pass's numerator, h_PQ + (E_Q − E_P) (d^CAS + d^PT2) less
    /// their CSF terms.
    numerator: HeapSlab<f64>,
    /// d^CAS's CSF part plus d^PT2's basis motion.
    csf: HeapSlab<f64>,
    /// With `pieces` h_PQ, d^CAS and d^PT2, `3 n_atom` each; else empty.
    pieces: HeapSlab<f64>,
    eigenvalues: HeapSlab<f64>,
    eigenvectors: HeapSlab<f64>,
    /// With dynamic weights the converged weights, and h_PQ's mix then
    /// d^CAS's and d^PT2's u, a root each; else empty.
    weights: HeapSlab<f64>,
    mix: HeapSlab<f64>,
    record: Scalars,
}

/// What `nac.json` holds beside the arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Scalars {
    states: [usize; 2],
    contraction: Contraction,
    mult_ediff: bool,
    use_etfs: bool,
    pieces: bool,
    ediff: f64,
    heff_gap: f64,
    root_gap: f64,
    max_zeta: f64,
    residuals: [f64; 3],
    products: [usize; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic_weights_beta: Option<f64>,
}

impl Nevpt2NacOutput {
    /// d_PQ by the options, bohr⁻¹ (hartree/bohr under `mult_ediff`).
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// With `[nac] pieces`, h_PQ (hartree/bohr), d^CAS and d^PT2
    /// (bohr⁻¹), each with its CSF term; none otherwise.
    #[must_use]
    pub fn pieces(&self) -> Option<[&[f64]; 3]> {
        let len = self.total.len();
        (!self.pieces.is_empty()).then(|| [0, 1, 2].map(|k| &self.pieces[k * len..(k + 1) * len]))
    }

    /// The CSF terms, d^CAS's plus d^PT2's basis motion, bohr⁻¹.
    #[must_use]
    pub fn csf(&self) -> &[f64] {
        &self.csf
    }

    /// H_eff's eigenvalues, ascending, and R, column k at `k n`.
    #[must_use]
    pub fn spectrum(&self) -> (&[f64], &[f64]) {
        (&self.eigenvalues, &self.eigenvectors)
    }

    /// h_PQ's, d^CAS's and d^PT2's unreduced residuals.
    #[must_use]
    pub fn residuals(&self) -> [f64; 3] {
        self.record.residuals
    }
}

/// `nac.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    #[serde(flatten)]
    scalars: Scalars,
    eigenvalues: Vec<f64>,
    eigenvectors: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    numerator: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    cas: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pt2: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    csf: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mix: Vec<Vec<f64>>,
}

/// `nac.json`.
const RECORD: &str = "nac.json";
/// d_PQ's file, `n_atom × 3`.
const FILE: &str = "nac.npy";

impl Step<MainBus> for Nevpt2NacStep {
    const NAME: &'static str = "nevpt2_nac";
    type Output = Nevpt2NacOutput;
    type Reads = (CasscfStep, Nevpt2ResponseStep, CasscfDfGradientStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2NacOutput> {
        &bus.nevpt2_nac
    }

    /// The total, the numerator and the CSF terms on the heap, `3 n_atom`
    /// each, with `pieces` three more, H_eff's eigenvalues and R, with
    /// dynamic weights the weights and the three mixes. No
    /// scratch: the passes are `casscf_df_gradient`'s.
    ///
    /// # Errors
    /// None past setup's: the pair is `[nac]`'s, checked there.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2NacOutput> {
        let config = &shared.config;
        let nac = config.options::<CasscfNacStep>();
        let (len, r) = (
            3 * shared.dims.n_atom,
            config.options::<CasscfStep>().nroots,
        );
        let (p, q) = coupling_states(config).unwrap_or_default();
        let beta = config.options::<CasscfStep>().dynamic_weights_beta;
        let dynamic = beta.map_or(0, |_| r);
        Ok(Nevpt2NacOutput {
            total: budget.heap(len),
            numerator: budget.heap(len),
            csf: budget.heap(len),
            pieces: budget.heap(if nac.pieces { 3 * len } else { 0 }),
            eigenvalues: budget.heap(r),
            eigenvectors: budget.heap(r * r),
            weights: budget.heap(dynamic),
            mix: budget.heap(3 * dynamic),
            record: Scalars {
                states: [p, q],
                contraction: config.options::<Nevpt2Step>().contraction,
                mult_ediff: nac.mult_ediff,
                use_etfs: nac.use_etfs,
                pieces: nac.pieces,
                dynamic_weights_beta: beta,
                ..Scalars::default()
            },
        })
    }

    /// `fb_mcscf::nac`'s `numerator` at each of `casscf_df_gradient`'s
    /// passes and
    /// `csf_term` at each piece's basis motion, inside the host pool;
    /// then the pieces and the total by the options.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, or without `nevpt2_response`'s
    /// coupling.
    fn compute(
        out: &mut Nevpt2NacOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let (pass, response, casscf) = (
            view.read(CasscfDfGradientStep),
            view.read(Nevpt2ResponseStep),
            view.read(CasscfStep),
        );
        let (Some(k), Some((_, eigenvalues, _))) = (response.coupling(), response.state()) else {
            return Err(Error::config(
                "nevpt2_nac: nevpt2_response holds no QD coupling",
            ));
        };
        let len = out.total.len();
        let ediff = k.report.ediff;
        let stage = scope!("one-electron terms");
        let sets = (&shared.basis, aux, &shared.molecule);
        let (cas_motion, pt2_motion) = k.motion.split_at(k.motion.len() / 2);
        shared.host_pool().install(|| {
            numerator(sets, pass.pass(0), &mut out.numerator);
            csf_term(sets.0, cas_motion, &mut out.csf);
            csf_term(sets.0, pt2_motion, &mut out.total);
            if !out.pieces.is_empty() {
                let (h, rest) = out.pieces.split_at_mut(len);
                let (cas, pt2) = rest.split_at_mut(len);
                h.copy_from_slice(&out.numerator);
                numerator(sets, pass.pass(1), cas);
                numerator(sets, pass.pass(2), pt2);
                for i in 0..len {
                    out.numerator[i] += ediff * (cas[i] + pt2[i]);
                    cas[i] += out.csf[i];
                    pt2[i] += out.total[i];
                }
            }
        });
        drop(stage);
        for (csf, pt2) in out.csf.iter_mut().zip(&out.total[..]) {
            *csf += pt2;
        }
        let options = (out.record.mult_ediff, out.record.use_etfs);
        combine(&mut out.total, (&out.numerator, &out.csf), ediff, options);
        out.eigenvalues.copy_from_slice(eigenvalues);
        out.eigenvectors.copy_from_slice(&k.eigenvectors);
        if !out.weights.is_empty() {
            out.weights.copy_from_slice(casscf.weights());
            let mixes = out.mix.chunks_mut(out.weights.len());
            (mixes.zip([response.mix(), &k.u[0], &k.u[1]]))
                .for_each(|(to, u)| to.copy_from_slice(u));
        }
        let r = &k.report;
        out.record = Scalars {
            ediff,
            heff_gap: r.heff_gap,
            root_gap: r.root_gap,
            max_zeta: r.max_zeta,
            residuals: r.residuals,
            products: r.products,
            ..out.record
        };
        Ok(())
    }

    fn load(
        out: &mut Nevpt2NacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2NacOutput,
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

/// `nac.json` from `out`.
fn record(out: &Nevpt2NacOutput, _: &Shared) -> serde_json::Value {
    let pieces = out.pieces();
    let piece = |k: usize| pieces.map_or_else(Vec::new, |p| rows(p[k]));
    let record = Record {
        scalars: out.record,
        eigenvalues: out.eigenvalues.to_vec(),
        eigenvectors: out.eigenvectors.to_vec(),
        numerator: piece(0),
        cas: piece(1),
        pt2: piece(2),
        csf: if pieces.is_some() {
            rows(&out.csf)
        } else {
            Vec::new()
        },
        weights: out.weights.to_vec(),
        mix: (out.mix.chunks(out.weights.len().max(1)))
            .map(<[f64]>::to_vec)
            .collect(),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nac.json` read back into `out`: refused, `InvalidConfig` naming the
/// table and the file, for another pair, contraction, options or β, over
/// another count of roots or atoms.
fn set_record(out: &mut Nevpt2NacOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = read_back::<Nevpt2NacStep, _>(RECORD, value)?;
    let of = |s: &Scalars| {
        let options = (s.mult_ediff, s.use_etfs, s.pieces, s.dynamic_weights_beta);
        (s.states, s.contraction, options)
    };
    let len = out.total.len();
    let atoms = if out.record.pieces { len / 3 } else { 0 };
    let shapes = [r.numerator.len(), r.cas.len(), r.pt2.len(), r.csf.len()];
    if of(&r.scalars) != of(&out.record)
        || r.eigenvalues.len() != out.eigenvalues.len()
        || r.eigenvectors.len() != out.eigenvectors.len()
        || r.weights.len() != out.weights.len()
        || r.mix.len() * out.weights.len() != out.mix.len()
        || r.mix.iter().any(|m| m.len() != out.weights.len())
        || shapes.iter().any(|&n| n != atoms)
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {:?} (states, contraction, (mult_ediff, use_etfs, \
             pieces, dynamic_weights_beta)) over {} roots, not the run's {:?} over {}",
            Nevpt2NacStep::TABLE,
            of(&r.scalars),
            r.eigenvalues.len(),
            of(&out.record),
            out.eigenvalues.len()
        )));
    }
    out.record = r.scalars;
    out.eigenvalues.copy_from_slice(&r.eigenvalues);
    out.eigenvectors.copy_from_slice(&r.eigenvectors);
    out.weights.copy_from_slice(&r.weights);
    let mixes = out.mix.chunks_mut(out.weights.len().max(1)).zip(&r.mix);
    mixes.for_each(|(to, from)| to.copy_from_slice(from));
    if atoms > 0 {
        for (k, piece) in [&r.numerator, &r.cas, &r.pt2].into_iter().enumerate() {
            out.pieces[k * len..(k + 1) * len].copy_from_slice(piece.as_flattened());
        }
        out.csf.copy_from_slice(r.csf.as_flattened());
    }
    Ok(())
}

/// `nac.json` and `nac.npy` (the module doc's "Its files").
impl Entry for Nevpt2NacStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<Nevpt2NacOutput>> {
        let total: HostArray<Nevpt2NacOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::record(RECORD, record, set_record),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &Nevpt2NacOutput, _: &Shared) -> Vec<String> {
        let largest = |x: &[f64]| x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let r = &out.record;
        Vec::from([format!(
            "nevpt2_nac: {:?} <{}|d{}> at an H_eff gap of {:.6e} hartree: max |d| = {:.6e}, max \
             |csf| = {:.6e}{}{}; the Z-vectors' residuals {:.1e}, {:.1e}, {:.1e}",
            r.contraction,
            r.states[0],
            r.states[1],
            r.ediff,
            largest(&out.total),
            largest(&out.csf),
            if r.mult_ediff { ", times the gap" } else { "" },
            if r.use_etfs { ", no CSF term" } else { "" },
            r.residuals[0],
            r.residuals[1],
            r.residuals[2]
        )])
    }
}
