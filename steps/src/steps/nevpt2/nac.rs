//! `Nac<Nevpt2>`, NEVPT2's `nac` (`docs/nevpt2_gradient.md`, "The
//! coupling", "Steps"), a host step: the QD-NEVPT2 derivative coupling
//! ⟨P|∂Q/∂R⟩ between QD states `[nac] states = [P, Q]`, bra and ket,
//! beside `[nevpt2] quasi_degenerate`, from `df_gradient`'s passes and
//! `nevpt2_response`'s basis-motion matrices, by
//! [`fb_mrpt::coupling::coupling`] over `fb_mcscf::nac`'s host terms
//! and combine, `Nac<Casscf>`'s. With `[gradient]` beside it, the passes'
//! one-electron terms are `one_electron_gradient`'s, swept there with the
//! state's, an optional read; without, the step sweeps them. Its table is
//! `[nac]`.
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

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_mrpt::coupling::coupling;
use fb_mrpt::intermediates::Lowerings;
use serde::{Deserialize, Serialize};

use super::Nevpt2Step;
use super::options::Contraction;
use super::response::{Nevpt2ResponseStep, coupling_states};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Casscf, Method, Nevpt2};
use crate::steps::gradient::df::DfGradient;
use crate::steps::nac::{FILE, Nac, NacOutput, NacTable, RECORD, rows};
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::{Entry, StepKind, aux_basis};

/// NEVPT2's part of [`NacOutput`], `Nac<Nevpt2>`'s: the QD-NEVPT2 coupling
/// (`docs/nevpt2_gradient.md`, "The coupling"), `n_atom × 3` at `3 A + k`,
/// bohr⁻¹,
///
/// ```text
/// d_PQ = h_PQ / (E_Q − E_P) + d^CAS + d^PT2
/// ```
///
/// by [`fb_mrpt::coupling::coupling`]: each piece a derivative pass's
/// one-electron, metric and three-center terms, d^CAS and d^PT2 with their
/// basis motion's CSF term; the output's total by `[nac] mult_ediff` and
/// `use_etfs` over its numerator, the pass's sum
/// h_PQ + (E_Q − E_P) (d^CAS + d^PT2) without their CSF terms, and its CSF
/// term, theirs summed; this is, with `[nac] pieces`, h_PQ, d^CAS and d^PT2
/// apart, H_eff's spectrum, the gaps and the three solves' residuals, which
/// `nac.json` records.
pub struct Nevpt2NacRecord {
    /// With `pieces` h_PQ, d^CAS and d^PT2, `3 n_atom` each; else empty.
    pieces: HeapBuf<f64>,
    eigenvalues: HeapBuf<f64>,
    eigenvectors: HeapBuf<f64>,
    /// With dynamic weights the converged weights, and h_PQ's mix then
    /// d^CAS's and d^PT2's u, a root each; else empty.
    weights: HeapBuf<f64>,
    mix: HeapBuf<f64>,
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

impl Nevpt2NacRecord {
    /// With `[nac] pieces`, h_PQ (hartree/bohr), d^CAS and d^PT2
    /// (bohr⁻¹), each with its CSF term; none otherwise.
    #[must_use]
    pub fn pieces(&self) -> Option<[&[f64]; 3]> {
        let len = self.pieces.len() / 3;
        (len > 0).then(|| [0, 1, 2].map(|k| &self.pieces[k * len..(k + 1) * len]))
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

impl Step<MainBus> for Nac<Nevpt2> {
    const NAME: &'static str = "nac";
    type Output = NacOutput;
    type Reads = (
        CasscfStep,
        Nevpt2ResponseStep,
        DfGradient<Casscf>,
        Option<OneElectronGradient<Casscf>>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<NacOutput> {
        &bus.nac
    }

    /// The total, the numerator and the CSF terms on the heap, `3 n_atom`
    /// each, with `pieces` three more, H_eff's eigenvalues and R, with
    /// dynamic weights the weights and the three mixes. No
    /// scratch: the passes are `df_gradient`'s.
    ///
    /// # Errors
    /// None past setup's: the pair is `[nac]`'s, checked there.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<NacOutput> {
        let _lowerings = Lowerings::scope();
        let config = &shared.config;
        let nac = config.options::<Self>();
        let (len, r) = (
            3 * shared.dims.n_atom,
            config.options::<CasscfStep>().nroots,
        );
        let (p, q) = coupling_states(config).unwrap_or_default();
        let beta = config.options::<CasscfStep>().dynamic_weights_beta;
        let dynamic = beta.map_or(0, |_| r);
        Ok(NacOutput {
            total: budget.heap(len),
            numerator: budget.heap(len),
            csf: budget.heap(len),
            casscf: None,
            caspt2: None,
            nevpt2: Some(Nevpt2NacRecord {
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
            }),
        })
    }

    /// [`fb_mrpt::coupling::coupling`] over `df_gradient`'s
    /// passes, `one_electron_gradient`'s terms of them where it holds
    /// them, and each piece's basis motion, inside the host pool.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, or without `nevpt2_response`'s
    /// coupling.
    fn compute(
        out: &mut NacOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let (pass, response, casscf) = (
            view.read(DfGradient::<Casscf>(PhantomData)),
            view.read(Nevpt2ResponseStep),
            view.read(CasscfStep),
        );
        let (Some(k), Some((_, eigenvalues, _))) = (response.coupling(), response.state(0)) else {
            return Err(Error::config("nac: nevpt2_response holds no QD coupling"));
        };
        let Some(n) = out.nevpt2.as_mut() else {
            return Ok(());
        };
        let ediff = k.report.ediff;
        let stage = scope!("one-electron terms");
        // The coupling's passes are the last, after a state's beside it.
        let count = if n.pieces.is_empty() { 1 } else { 3 };
        let first = pass.passes() - count;
        let passes: Vec<_> = (first..first + count).map(|k| pass.pass(k)).collect();
        let swept = view.read_optional(OneElectronGradient::<Casscf>(PhantomData));
        let one_electron = swept.as_ref().map(|o| o.coupling());
        let one_electron = one_electron.as_deref().filter(|t| t.len() == count);
        let into = (&mut out.total[..], &mut out.numerator[..], &mut out.csf[..]);
        let options = (n.record.mult_ediff, n.record.use_etfs);
        shared.host_pool().install(|| {
            coupling(
                (&shared.basis, aux, &shared.molecule),
                &passes,
                one_electron,
                k.combined.motion.split_at(k.combined.motion.len() / 2),
                (ediff, options),
                (into.0, into.1, into.2, &mut n.pieces[..]),
            );
        });
        drop(stage);
        n.eigenvalues.copy_from_slice(eigenvalues);
        n.eigenvectors.copy_from_slice(&k.eigenvectors);
        if !n.weights.is_empty() {
            n.weights.copy_from_slice(casscf.weights());
            let mixes = n.mix.chunks_mut(n.weights.len());
            (mixes.zip([&k.h_pq.mix[..], &k.combined.u[0], &k.combined.u[1]]))
                .for_each(|(to, u)| to.copy_from_slice(u));
        }
        let r = &k.report;
        n.record = Scalars {
            ediff,
            heff_gap: r.heff_gap,
            root_gap: r.root_gap,
            max_zeta: r.max_zeta,
            residuals: r.residuals,
            products: r.products,
            ..n.record
        };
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

/// `nac.json` from `out`.
fn record(out: &NacOutput, _: &Shared) -> serde_json::Value {
    let Some(n) = &out.nevpt2 else {
        return serde_json::Value::Null;
    };
    let pieces = n.pieces();
    let piece = |k: usize| pieces.map_or_else(Vec::new, |p| rows(p[k]));
    let record = Record {
        scalars: n.record,
        eigenvalues: n.eigenvalues.to_vec(),
        eigenvectors: n.eigenvectors.to_vec(),
        numerator: piece(0),
        cas: piece(1),
        pt2: piece(2),
        csf: if pieces.is_some() {
            rows(&out.csf)
        } else {
            Vec::new()
        },
        weights: n.weights.to_vec(),
        mix: (n.mix.chunks(n.weights.len().max(1)))
            .map(<[f64]>::to_vec)
            .collect(),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nac.json` read back into `out`: refused, `InvalidConfig` naming the
/// table and the file, for another pair, contraction, options or β, over
/// another count of roots or atoms.
fn set_record(out: &mut NacOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = read_back::<Nac<Nevpt2>, _>(RECORD, value)?;
    let Some(n) = out.nevpt2.as_mut() else {
        return Ok(());
    };
    let of = |s: &Scalars| {
        let options = (s.mult_ediff, s.use_etfs, s.pieces, s.dynamic_weights_beta);
        (s.states, s.contraction, options)
    };
    let len = out.total.len();
    let atoms = if n.record.pieces { len / 3 } else { 0 };
    let shapes = [r.numerator.len(), r.cas.len(), r.pt2.len(), r.csf.len()];
    if of(&r.scalars) != of(&n.record)
        || r.eigenvalues.len() != n.eigenvalues.len()
        || r.eigenvectors.len() != n.eigenvectors.len()
        || r.weights.len() != n.weights.len()
        || r.mix.len() * n.weights.len() != n.mix.len()
        || r.mix.iter().any(|m| m.len() != n.weights.len())
        || shapes.iter().any(|&k| k != atoms)
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {:?} (states, contraction, (mult_ediff, use_etfs, \
             pieces, dynamic_weights_beta)) over {} roots, not the run's {:?} over {}",
            Nac::<Nevpt2>::TABLE,
            of(&r.scalars),
            r.eigenvalues.len(),
            of(&n.record),
            n.eigenvalues.len()
        )));
    }
    n.record = r.scalars;
    n.eigenvalues.copy_from_slice(&r.eigenvalues);
    n.eigenvectors.copy_from_slice(&r.eigenvectors);
    n.weights.copy_from_slice(&r.weights);
    let mixes = n.mix.chunks_mut(n.weights.len().max(1)).zip(&r.mix);
    mixes.for_each(|(to, from)| to.copy_from_slice(from));
    if atoms > 0 {
        for (k, piece) in [&r.numerator, &r.cas, &r.pt2].into_iter().enumerate() {
            n.pieces[k * len..(k + 1) * len].copy_from_slice(piece.as_flattened());
        }
        out.csf.copy_from_slice(r.csf.as_flattened());
    }
    Ok(())
}

/// `nac.json` and `nac.npy` (the module doc's "Its files").
impl Entry for Nac<Nevpt2> {
    type Options = NacTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Nevpt2::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<NacOutput>> {
        let total: HostArray<NacOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::record(RECORD, record, set_record),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &NacOutput, _: &Shared) -> Vec<String> {
        let Some(r) = out.nevpt2.as_ref().map(|n| &n.record) else {
            return Vec::new();
        };
        Vec::from([format!(
            "nac: {:?} <{}|d{}> at an H_eff gap of {:.6e} hartree: max |d| = {:.6e}, max |csf| = \
             {:.6e}{}{}; the Z-vectors' residuals {:.1e}, {:.1e}, {:.1e}",
            r.contraction,
            r.states[0],
            r.states[1],
            r.ediff,
            max_abs(&out.total),
            max_abs(&out.csf),
            if r.mult_ediff { ", times the gap" } else { "" },
            if r.use_etfs { ", no CSF term" } else { "" },
            r.residuals[0],
            r.residuals[1],
            r.residuals[2]
        )])
    }
}
