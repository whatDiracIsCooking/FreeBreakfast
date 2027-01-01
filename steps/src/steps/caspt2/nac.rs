//! `Nac<Caspt2>`, CASPT2's `nac` (`docs/caspt2_gradient.md`, "The
//! coupling", "Steps"), a host step: the XMS-CASPT2 derivative coupling
//! ⟨P|∂Q/∂R⟩ between the states `[nac] states = [P, Q]`, bra and ket,
//! beside `[caspt2] multistate = "xms"`, from `df_gradient`'s passes and
//! `caspt2_response`'s basis-motion matrices, by
//! [`fb_mrpt::caspt2::nac::coupling`], `Nac<Nevpt2>`'s with d^XMS's pass
//! between d^CAS's and d^PT2's. With `[gradient]` beside it, the passes'
//! one-electron terms are `one_electron_gradient`'s, swept there with the
//! states', an optional read; without, the step sweeps them. Its table is
//! `[nac]`.
//!
//! **Its files** (`docs/step_files.md`, "Files"), on by default where
//! planned: `nac.npy`, the total d_PQ, `n_atom × 3` in C order, and
//! `nac.json`, whose `states`, `multistate`, `shift`, `imaginary_shift`,
//! `mult_ediff`, `use_etfs`, `pieces`, H_eff's `eigenvalues` and
//! `eigenvectors` (R by rows, rotated state I of state P at `I n + P`),
//! `rotation` (U by rows, root J in rotated state I at `J n + I`), `ediff`
//! (E_Q − E_P), `heff_gap`, `root_gap` (null where no term divides by one),
//! `max_zeta`, and h_PQ's, d^CAS's, d^XMS's and d^PT2's `residuals` and
//! `products` a load reads; with `pieces`, `numerator` (h_PQ), `cas`,
//! `xms`, `pt2` and `csf`, `n_atom` rows of 3 each. A record of another
//! pair, form, shift or options, or over another count of roots, is
//! refused.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_mrpt::caspt2::nac::coupling;
use fb_mrpt::intermediates::Lowerings;
use serde::{Deserialize, Serialize};

use super::Caspt2Step;
use super::options::Multistate;
use super::response::{Caspt2ResponseStep, pair_states};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Caspt2, Casscf, Method};
use crate::steps::gradient::df::DfGradient;
use crate::steps::nac::{FILE, Nac, NacOutput, NacTable, RECORD, rows};
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::{Entry, StepKind, aux_basis};

/// [`coupling`]'s order, h_PQ, d^CAS, d^XMS and d^PT2, in `df_gradient`'s
/// with `[nac] pieces`, which takes the two with an extra MO adjoint first.
const APART: [usize; 4] = [0, 2, 1, 3];

/// CASPT2's part of [`NacOutput`], `Nac<Caspt2>`'s: the XMS-CASPT2 coupling
/// (`docs/caspt2_gradient.md`, "The coupling"), `n_atom × 3` at `3 A + k`,
/// bohr⁻¹,
///
/// ```text
/// d_PQ = h_PQ / (E_Q − E_P) + d^CAS + d^XMS + d^PT2
/// ```
///
/// by [`fb_mrpt::caspt2::nac::coupling`], d^CAS and d^PT2 with their
/// basis motion's CSF term. The output's total is by `[nac] mult_ediff` and
/// `use_etfs`; this is, with `[nac] pieces`, the four apart, H_eff's
/// spectrum, U, the gaps and the solves' residuals, which `nac.json`
/// records.
pub struct Caspt2NacRecord {
    /// With `pieces` h_PQ, d^CAS, d^XMS and d^PT2, `3 n_atom` each; else
    /// empty.
    pieces: HeapBuf<f64>,
    eigenvalues: HeapBuf<f64>,
    eigenvectors: HeapBuf<f64>,
    rotation: HeapBuf<f64>,
    record: Scalars,
}

/// What `nac.json` holds beside the arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Scalars {
    states: [usize; 2],
    multistate: Multistate,
    shift: f64,
    imaginary_shift: f64,
    mult_ediff: bool,
    use_etfs: bool,
    pieces: bool,
    ediff: f64,
    heff_gap: f64,
    root_gap: Option<f64>,
    max_zeta: f64,
    residuals: [f64; 4],
    products: [usize; 4],
}

impl Caspt2NacRecord {
    /// With `[nac] pieces`, h_PQ (hartree/bohr), d^CAS, d^XMS and d^PT2
    /// (bohr⁻¹), the second and the last with their CSF terms; none
    /// otherwise.
    #[must_use]
    pub fn pieces(&self) -> Option<[&[f64]; 4]> {
        let len = self.pieces.len() / 4;
        (len > 0).then(|| std::array::from_fn(|k| &self.pieces[k * len..(k + 1) * len]))
    }

    /// H_eff's eigenvalues, hartree, ascending.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// R, H_eff's eigenvectors over the rotated states, R_IP at `I n + P`.
    #[must_use]
    pub fn eigenvectors(&self) -> &[f64] {
        &self.eigenvectors
    }

    /// U, the rotated states over the CASSCF's roots, U_JI at `J n + I`.
    #[must_use]
    pub fn rotation(&self) -> &[f64] {
        &self.rotation
    }

    /// The smallest gap of two CASSCF roots a term divides by, hartree;
    /// none where no term does, the folded coupling at equal weights.
    #[must_use]
    pub fn root_gap(&self) -> Option<f64> {
        self.record.root_gap
    }

    /// h_PQ's, d^CAS's, d^XMS's and d^PT2's true residuals; without
    /// `pieces` the one solve's and zeros.
    #[must_use]
    pub fn residuals(&self) -> [f64; 4] {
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
    rotation: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    numerator: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    cas: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    xms: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pt2: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    csf: Vec<[f64; 3]>,
}

impl Step<MainBus> for Nac<Caspt2> {
    const NAME: &'static str = "nac";
    type Output = NacOutput;
    type Reads = (
        Caspt2ResponseStep,
        DfGradient<Casscf>,
        Option<OneElectronGradient<Casscf>>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<NacOutput> {
        &bus.nac
    }

    /// The total, the numerator and the CSF terms on the heap, `3 n_atom`
    /// each, with `pieces` four more, H_eff's eigenvalues, R and U. No
    /// scratch: the passes are `df_gradient`'s.
    ///
    /// # Errors
    /// None past setup's: the pair is `[nac]`'s, checked there.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<NacOutput> {
        let _lowerings = Lowerings::scope();
        let config = &shared.config;
        let (nac, caspt2) = (config.options::<Self>(), config.options::<Caspt2Step>());
        let (len, r) = (
            3 * shared.dims.n_atom,
            config.options::<CasscfStep>().nroots,
        );
        let (p, q) = pair_states(config).unwrap_or_default();
        Ok(NacOutput {
            total: budget.heap(len),
            numerator: budget.heap(len),
            csf: budget.heap(len),
            casscf: None,
            nevpt2: None,
            caspt2: Some(Caspt2NacRecord {
                pieces: budget.heap(if nac.pieces { 4 * len } else { 0 }),
                eigenvalues: budget.heap(r),
                eigenvectors: budget.heap(r * r),
                rotation: budget.heap(r * r),
                record: Scalars {
                    states: [p, q],
                    multistate: caspt2.multistate,
                    shift: caspt2.shift,
                    imaginary_shift: caspt2.imaginary_shift,
                    mult_ediff: nac.mult_ediff,
                    use_etfs: nac.use_etfs,
                    pieces: nac.pieces,
                    ..Scalars::default()
                },
            }),
        })
    }

    /// [`fb_mrpt::caspt2::nac::coupling`] over `df_gradient`'s passes,
    /// `one_electron_gradient`'s terms of them where it holds them, and the
    /// combinations' basis motions, inside the host pool.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, or without `caspt2_response`'s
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
        let (pass, response) = (
            view.read(DfGradient::<Casscf>(PhantomData)),
            view.read(Caspt2ResponseStep),
        );
        let (Some(k), Some(n)) = (response.coupling(), out.caspt2.as_mut()) else {
            return Err(Error::config("nac: caspt2_response holds no coupling"));
        };
        let stage = scope!("one-electron terms");
        // The coupling's passes are the last, after the states' beside it.
        let order = if n.pieces.is_empty() {
            &APART[..1]
        } else {
            &APART[..]
        };
        let first = pass.passes() - order.len();
        let passes: Vec<_> = order.iter().map(|k| pass.pass(first + k)).collect();
        let swept = view.read_optional(OneElectronGradient::<Casscf>(PhantomData));
        let swept = swept.as_ref().map(|o| o.coupling());
        let one_electron: Option<Vec<_>> = (swept.as_ref())
            .filter(|terms| terms.len() == order.len())
            .map(|terms| order.iter().map(|&k| terms[k]).collect());
        let (into, motion) = (
            (&mut out.total[..], &mut out.numerator[..], &mut out.csf[..]),
            &k.combined.motion,
        );
        let options = (n.record.mult_ediff, n.record.use_etfs);
        shared.host_pool().install(|| {
            coupling(
                (&shared.basis, aux, &shared.molecule),
                &passes,
                one_electron.as_deref(),
                motion.split_at(motion.len() / 2),
                (k.report.ediff, options),
                (into.0, into.1, into.2, &mut n.pieces[..]),
            );
        });
        drop(stage);
        n.eigenvalues.copy_from_slice(response.eigenvalues());
        n.eigenvectors.copy_from_slice(&k.eigenvectors);
        n.rotation.copy_from_slice(&k.rotation);
        let r = &k.report;
        n.record = Scalars {
            ediff: r.ediff,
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
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nac.json` from `out`.
fn coupling_record(out: &NacOutput, _: &Shared) -> serde_json::Value {
    let Some(n) = &out.caspt2 else {
        return serde_json::Value::Null;
    };
    let pieces = n.pieces();
    let piece = |k: usize| pieces.map_or_else(Vec::new, |p| rows(p[k]));
    let record = Record {
        scalars: n.record,
        eigenvalues: n.eigenvalues.to_vec(),
        eigenvectors: n.eigenvectors.to_vec(),
        rotation: n.rotation.to_vec(),
        numerator: piece(0),
        cas: piece(1),
        xms: piece(2),
        pt2: piece(3),
        csf: pieces.map_or_else(Vec::new, |_| rows(&out.csf)),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nac.json` read back into `out`: refused, `InvalidConfig` naming the
/// table and the file, for another pair, form, shift or options, over
/// another count of roots or atoms.
fn set_coupling_record(out: &mut NacOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = read_back::<Nac<Caspt2>, _>(RECORD, value)?;
    let Some(n) = out.caspt2.as_mut() else {
        return Ok(());
    };
    let of = |s: &Scalars| {
        let options = (s.mult_ediff, s.use_etfs, s.pieces);
        let shifts = (s.shift, s.imaginary_shift);
        (s.states, s.multistate, shifts, options)
    };
    let len = out.total.len();
    let atoms = if n.record.pieces { len / 3 } else { 0 };
    let pieces = [&r.numerator, &r.cas, &r.xms, &r.pt2];
    if of(&r.scalars) != of(&n.record)
        || r.eigenvalues.len() != n.eigenvalues.len()
        || r.eigenvectors.len() != n.eigenvectors.len()
        || r.rotation.len() != n.rotation.len()
        || pieces.iter().any(|piece| piece.len() != atoms)
        || r.csf.len() != atoms
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {:?} (states, multistate, (shift, imaginary_shift), \
             (mult_ediff, use_etfs, pieces)) over {} roots, not the run's {:?} over {}",
            Nac::<Caspt2>::TABLE,
            of(&r.scalars),
            r.eigenvalues.len(),
            of(&n.record),
            n.eigenvalues.len()
        )));
    }
    n.record = r.scalars;
    n.eigenvalues.copy_from_slice(&r.eigenvalues);
    n.eigenvectors.copy_from_slice(&r.eigenvectors);
    n.rotation.copy_from_slice(&r.rotation);
    if atoms > 0 {
        for (to, piece) in n.pieces.chunks_exact_mut(len).zip(pieces) {
            to.copy_from_slice(piece.as_flattened());
        }
        out.csf.copy_from_slice(r.csf.as_flattened());
    }
    Ok(())
}

/// `nac.json` and `nac.npy` (the module doc's "Its files").
impl Entry for Nac<Caspt2> {
    type Options = NacTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Caspt2::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<NacOutput>> {
        let total: HostArray<NacOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::record(RECORD, coupling_record, set_coupling_record),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &NacOutput, _: &Shared) -> Vec<String> {
        let Some(r) = out.caspt2.as_ref().map(|n| &n.record) else {
            return Vec::new();
        };
        Vec::from([format!(
            "nac: {:?} <{}|d{}> at an H_eff gap of {:.6e} hartree: max |d| = {:.6e}, max |csf| = \
             {:.6e}{}{}; the Z-vectors' residuals {:?}",
            r.multistate,
            r.states[0],
            r.states[1],
            r.ediff,
            max_abs(&out.total),
            max_abs(&out.csf),
            if r.mult_ediff { ", times the gap" } else { "" },
            if r.use_etfs { ", no CSF term" } else { "" },
            r.residuals
        )])
    }
}
