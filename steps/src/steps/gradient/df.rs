//! `df_gradient` (`docs/derivatives.md`, "The property steps", "Two
//! slots"): the density contract's fitted half and the three-center term,
//! [`DfGradient<M>`], one impl a method, each with its own `Reads` and
//! its own file list, all on one slot of one `Output`,
//! [`DfGradientOutput`], whose fields a method fills where it has them:
//!
//! - **`DfGradient<Scf>`** (here, `docs/gradient.md`, "Steps"): the
//!   [`EriManager`]'s gradient pass at the SCF's D and occupied C on gpu0,
//!   one exchange factor, A and u from the MO store's occupied block where
//!   `mo_store` built it.
//! - **`DfGradient<Mp2>`** (`mp2/gradient/df.rs`,
//!   `docs/mp2_gradient.md`, "Steps"): two transforms and Γ, then the
//!   stores-form twin.
//! - **`DfGradient<Ccsd>`** (`ccsd/gradient/df.rs`, `docs/ccsd_gradient.md`,
//!   "Steps"): one [`EriManager::gradient_stores`] call.
//!
//! **The SCF's files** (the parent module's "Their files"), off by
//! default: `three_center_gradient.npy`, `n_atom × 3`;
//! `metric_weight.npy`, W, `n_aux × n_aux`; `fitted_pairs.npy`,
//! `n_aux × n_occ × n_occ`, the pairs' store as it is; and
//! `df_gradient.json`, `aux_batch_width`, the pass's widest aux batch. A
//! write beside `[gradient] terms` is refused at setup: the first two
//! would hold Coulomb's alone, which a load would read as the fused ones.
//! Each other method's are listed in its module.
//!
//! [`EriManager`]: crate::EriManager

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Claim, DeviceBuf, HeapBuf, Kind, Lease};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::{CrossSide, DEFAULT_MEM_PER_GPU, EriManager, GradientAt, GradientInto};
use serde::Deserialize;
use serde_json::json;

use super::{Terms, check_record, report};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::cubic::Cubic;
use crate::steps::densities::{Method, Scf};
use crate::steps::eri::{EriStep, densities};
use crate::steps::hessian::sum::Hessian;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, aux_basis, lock_eri_and_every_gpu, log_widths};

/// The `df_gradient` step of method `M`, one impl a method.
#[derive(Clone, Copy)]
pub struct DfGradient<M>(pub PhantomData<M>);

/// Holds the fitted half of the gradient on the host, with the method's store
/// beside it.
///
/// The half is the three-center term `Σ Γ d(mn|P)/dR`, `n_atom × 3`, and the
/// metric's weight W_PQ, `n_aux × n_aux` column-major, fused or, under
/// `[gradient] terms`, Coulomb's with exchange's apart; and the method's
/// store, its partner and its fitted Coulomb vectors, each where the method
/// has one:
///
/// - the SCF's store is the fitted occupied pairs, `n_aux × n_occ²`, pair
///   `(i, j)` the column `i + n_occ j`, which the Hessian's explicit pass
///   reads; it has no partner and no vectors;
/// - MP2's (`docs/mp2_gradient.md`, "The store"): S⁰, then the fitted store S,
///   `n_aux × n_occ × n_mo`, and its partner T, and `d`, `d_rel`; past
///   them the cross sides where a reader requests them ([`Self::cross_sides`]);
/// - CCSD's: S⁰, then the fitted store, and its partner B, `n_aux n_mo²`
///   each, in no file; no vectors.
pub struct DfGradientOutput {
    pub(crate) three_center: HeapBuf<f64>,
    pub(crate) w: HeapBuf<f64>,
    pub(crate) exchange: Option<(HeapBuf<f64>, HeapBuf<f64>)>,
    /// The store, its first `len` doubles; past them MP2's kept sides.
    pub(crate) store: HeapBuf<f64>,
    /// The store's partner in the fit; past its first `len` MP2's
    /// `L⁻ᵀ T D̄`. Empty under the SCF.
    pub(crate) partner: HeapBuf<f64>,
    /// The store's length.
    pub(crate) len: usize,
    /// MP2's `d`, empty under the others.
    pub(crate) d: HeapBuf<f64>,
    /// MP2's `d_rel`, then `d_rel − d`, empty under the others.
    pub(crate) d_rel: HeapBuf<f64>,
    /// MP2's barred cross side's `[C D̄, D′]` on gpu0 and d′, where kept.
    pub(crate) barred: Option<([DeviceBuf<f64>; 2], HeapBuf<f64>)>,
    /// The CASSCF's stores' rows on gpu0 beside `nevpt2_response`: the claim, then its grant.
    pub(crate) resident: (Option<Claim>, Option<DeviceBuf<f64>>),
    pub(crate) width: usize,
    /// The CASSCF's D then W, `2 n_ao²` a pass; empty under the others.
    pub(crate) densities: HeapBuf<f64>,
    /// The CASSCF's coupling's Dᵀ − D, `n_ao²`; empty otherwise.
    pub(crate) csf_matrix: HeapBuf<f64>,
    /// The CASSCF's root's one-hot weights or its mix, one a root; empty
    /// under the others.
    pub(crate) mix: HeapBuf<f64>,
    /// The derivative passes, each array a pass's block after another: one,
    /// or of a multistate coupling with `[nac] pieces` one each, after a state's.
    pub(crate) passes: usize,
}

impl DfGradientOutput {
    /// The three-center term over `Γᴶ + Γᴷ`, or over `Γᴶ` alone under
    /// `[gradient] terms` (CCSD's zero, with no Coulomb pair).
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W_PQ: `Wᴶ + Wᴷ`, or `Wᴶ` alone under `[gradient] terms`.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w
    }

    /// Exchange's three-center term and `Wᴷ`, under `[gradient] terms`.
    pub(crate) fn exchange(&self) -> Option<(&[f64], &[f64])> {
        self.exchange.as_ref().map(|(g, w)| (&g[..], &w[..]))
    }

    /// The SCF's fitted occupied pairs, `n_aux × n_occ²`, pair `(i, j)`
    /// the column `i + n_occ j`: what the Hessian's explicit pass and the
    /// cubic read. The store, under the SCF.
    #[must_use]
    pub fn pairs(&self) -> &[f64] {
        self.store()
    }

    /// The fitted store, its first `len` doubles: MP2's S,
    /// `n_aux × n_occ × n_mo` column-major, element `(Q, i, p)` at
    /// `Q + n_aux (i + n_occ p)`, over every occupied orbital i, the
    /// frozen ones first; empty under a dry budget.
    #[must_use]
    pub fn store(&self) -> &[f64] {
        self.store.get(..self.len).unwrap_or_default()
    }

    /// MP2's cross sides `(L⁻ᵀ T, C_occ, C, (d, D))` and `(L⁻ᵀ T D̄, C_occ,
    /// C D̄, (d′, D + 2 P_AO))` at the SCF's C, C_occ and D on gpu0, where
    /// requested ([`Terms::cross_sides`]); `None` under the SCF ([`Self::pairs`]).
    pub fn cross_sides<'a>(
        &'a self,
        c: Part<'a, f64>,
        c_occ: Part<'a, f64>,
        d: Part<'a, f64>,
    ) -> Option<[CrossSide<'a>; 2]> {
        let len = self.len;
        let ([right, density], fit) = self.barred.as_ref()?;
        let (right, density) = (part(right, 0, right.len()), part(density, 0, density.len()));
        Some([
            CrossSide::new(&self.store[len..2 * len], c_occ, c, (&self.d, d)),
            CrossSide::new(&self.partner[..len], c_occ, right, (fit, density)),
        ])
    }

    /// MP2's fitted Coulomb vectors of pass two's pairs, `[d, d_rel − d]`,
    /// `n_aux` each.
    pub(crate) fn coulomb_vectors(&self) -> [&[f64]; 2] {
        [&self.d, &self.d_rel]
    }

    /// The pass's widest aux batch, in rows: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// The field of each method's record a load reads: the pass's widest aux
/// batch, in rows.
#[derive(Deserialize)]
pub(crate) struct DfRecord {
    pub(crate) aux_batch_width: usize,
}

/// The two arrays every method writes after its record, by their names
/// `[three_center, w]`: the three-center term, `n_atom × 3` in C order,
/// and W_PQ, `n_aux × n_aux`; a method's store's file follows them.
pub(crate) fn files_of(
    [three_center, w]: [&'static str; 2],
    dims: &Dims,
) -> [File<DfGradientOutput>; 2] {
    let q = dims.eri.n_aux;
    let term: HostArray<DfGradientOutput> = (|out| &out.three_center, |out| &mut out.three_center);
    let weight: HostArray<DfGradientOutput> = (|out| &out.w, |out| &mut out.w);
    [
        File::host(three_center, Vec::from([dims.n_atom, 3]), true, term),
        File::host(w, Vec::from([q, q]), false, weight),
    ]
}

/// `df_gradient.json`'s name.
const DF_RECORD: &str = "df_gradient.json";
/// The SCF's three-center term's and W's files.
const FILES: [&str; 2] = ["three_center_gradient.npy", "metric_weight.npy"];
/// The fitted pairs' file, `n_aux × n_occ × n_occ`.
const PAIRS: &str = "fitted_pairs.npy";

impl Step<MainBus> for DfGradient<Scf> {
    const NAME: &'static str = "df_gradient";
    type Output = DfGradientOutput;
    type Reads = (EriStep, ScfStep, Option<MoStoreStep>);
    type Request = Terms;

    fn slot(bus: &MainBus) -> &Slot<DfGradientOutput> {
        &bus.df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::gradient_scratch`]'s bytes on every GPU, at the start
    /// of each kind's region; the manager's lock and every GPU's, as any
    /// reader of the manager; the terms, W and the fitted pairs' store on
    /// the heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[gradient]` or no `[eri]`. `Unsupported`
    /// for a basis past the derivative kernels' momenta
    /// ([`EriManager::derivatives_reach`]: g orbitals, l = 8 aux), and
    /// when the ERI buffer `[eri] mem_per_gpu` gives holds no batch of one
    /// aux shell ([`EriManager::gradient_fits`]), so `--budget-only` and the
    /// plan refuse what the pass would refuse after the SCF. A write or a
    /// load beside `[gradient] terms`, and a `df_gradient.json` that is not
    /// the record, `InvalidConfig` naming `[df_gradient]`. The terms are
    /// apart where a reader requests them ([`Terms::terms`]); the fitted
    /// pairs, its cross sides, whatever the request: `df_cubic` reads them.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let terms = budget.request::<Terms>().terms;
        if terms && shared.config.writes(Self::NAME) {
            // Its files would hold Coulomb's parts alone, which a load
            // without the key would read as the fused ones.
            return Err(Error::config(format!(
                "[{}] write = true: [gradient] or [hessian] terms = true leaves Coulomb's \
                 parts alone in its files, which a load would read as the fused ones",
                Self::NAME
            )));
        }
        check_record::<Self, DfRecord>(shared, terms, DF_RECORD)?;
        let aux = aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
        let dims = &shared.dims;
        EriManager::derivatives_reach(&dims.eri)?;
        if !EriManager::gradient_fits(
            &dims.eri,
            aux,
            fb_integrals::df_eri::PassSize::new(densities(dims), eri.ring),
            eri.mem_per_gpu,
            &[dims.n_beta],
            budget.gpus(),
        ) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: no gradient batch of one aux shell fits the ERI \
                 buffer it gives; raise it",
                eri.mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU)
            )));
        }
        let records = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, records.device);
            budget.scratch(gpu, Kind::Pinned, records.pinned);
        }
        lock_eri_and_every_gpu(budget);
        let (exchange, terms) = (terms, 3 * dims.n_atom);
        let (q, n_occ) = (dims.eri.n_aux, dims.n_beta);
        Ok(DfGradientOutput {
            three_center: budget.heap(terms),
            w: budget.heap(q * q),
            exchange: exchange.then(|| (budget.heap(terms), budget.heap(q * q))),
            store: budget.heap(q * n_occ * n_occ),
            partner: budget.heap(0),
            len: q * n_occ * n_occ,
            d: budget.heap(0),
            d_rel: budget.heap(0),
            barred: None,
            resident: (None, None),
            width: 0,
            densities: budget.heap(0),
            csf_matrix: budget.heap(0),
            mix: budget.heap(0),
            passes: 1,
        })
    }

    /// The pass at the SCF's D and its occupied C, one exchange factor of
    /// scale −1, for `½ tr(D J) − ¼ tr(D K)`, with A and u from the MO
    /// store's occupied block where the plan holds `mo_store`, an optional
    /// read, and pass one where it does not (`docs/gradient.md`, "Steps").
    ///
    /// # Errors
    /// The pass's ([`EriManager::gradient`]), its `Unsupported` for a
    /// buffer that holds no batch refused already by `mem_budget`; the
    /// wrapper names the step.
    fn compute(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (dims, aux) = (&shared.dims, aux_basis::<Self>(shared)?);
        let (n, n_occ) = (dims.n_ao, dims.n_beta);
        let (scf, manager) = (view.read(ScfStep), view.read(EriStep));
        let manager = manager.fitted()?;
        // The store, where another step had it planned, is the closed
        // shell's at this C, whose D is `2 C Cᵀ`: its occupied block is
        // pass one's A. A plan made by hand may hold one that built
        // nothing, empty.
        let store = view.read_optional(MoStoreStep);
        let occupied = store.as_ref().map(|s| s.oo()).filter(|oo| !oo.is_empty());
        manager.gradient(
            &dims.eri,
            fb_integrals::df_eri::Bases::new(&shared.basis, aux),
            held,
            scratch,
            GradientAt {
                coulomb: part(scf.d_device(), 0, n * n),
                exchange: &[(part(scf.c_device(), 0, n * n_occ), n_occ, -1.0)],
                occupied,
                pairs: &mut out.store[..],
            },
            GradientInto {
                three_center: &mut out.three_center[..],
                w: &mut out.w[..],
                exchange: out.exchange.as_mut().map(|(g, w)| (&mut g[..], &mut w[..])),
            },
        )?;
        out.width = manager.gradient_width();
        let (w, q) = (out.width, dims.eri.n_aux);
        log_widths::<Self>(
            format_args!("one pass, its aux batches of at most {w} of the {q} rows"),
            w == 1 && w < q,
        );
        Ok(())
    }

    fn load(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `df_gradient.json`, `three_center_gradient.npy`, `metric_weight.npy`
/// and `fitted_pairs.npy` (the module doc's "The SCF's files").
impl Entry for DfGradient<Scf> {
    type Options = crate::StepTable;
    const METHOD: Option<&'static str> = Some(Scf::ENERGY);
    /// The SCF where a later step reads the fitted pairs or this one writes them.
    fn gauge(config: &Config) -> &'static [&'static str] {
        let read = config.written::<Hessian<Scf>>() || config.written::<Cubic<Scf>>();
        match read || config.writes(Self::NAME) {
            true => &[ScfStep::NAME],
            false => &[],
        }
    }

    fn files(_: &Config, dims: &Dims) -> Vec<File<DfGradientOutput>> {
        let (q, n_occ) = (dims.eri.n_aux, dims.n_beta);
        let pairs: HostArray<DfGradientOutput> = (|out| &out.store, |out| &mut out.store);
        let mut files = Vec::from([File::<DfGradientOutput>::record(
            DF_RECORD,
            |out, _| json!({ "aux_batch_width": out.width }),
            |out, _, record| {
                out.width = read_back::<Self, DfRecord>(DF_RECORD, record)?.aux_batch_width;
                Ok(())
            },
        )]);
        files.extend(files_of(FILES, dims));
        files.push(File::host(
            PAIRS,
            Vec::from([q, n_occ, n_occ]),
            false,
            pairs,
        ));
        files
    }

    fn lines(out: &DfGradientOutput, shared: &Shared) -> Vec<String> {
        report(out, shared)
    }
}
