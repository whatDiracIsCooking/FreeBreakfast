//! `df_hessian` (`docs/hessian.md`, "Steps"), the [`EriManager`]'s
//! explicit pass and cross terms at the SCF's occupied C and the gradient
//! pass's fitted pairs, and `M¹`, the metric's first derivative, gathered
//! from `hessian_shell`'s store.
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `three_center_hessian.npy`, the explicit pass's three-center term,
//! `coulomb_cross_hessian.npy` and `exchange_cross_hessian.npy`, the two
//! cross terms, each `3 n_atom × 3 n_atom` in C order as it is held. Under
//! `[hessian] terms` the three-center term holds Coulomb's alone, which no
//! file says, so a write or a load beside it is refused at setup.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriManager, HessianInto, Localized, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::DfGradientStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::scf::localization::block_layout;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu, log_widths};

use super::pieces::{Localizing, localize};
use super::sum::HessianStep;
use super::{cross_columns, eri_limit, read_square, write_square};

/// The three-center term's file.
const THREE_CENTER: &str = "three_center_hessian.npy";
/// The two cross terms' files, Coulomb's then exchange's.
const CROSS: [&str; 2] = ["coulomb_cross_hessian.npy", "exchange_cross_hessian.npy"];

/// The `df_hessian` step: the explicit pass and the cross terms of the
/// DF-RHF Hessian's two-electron explicit part (`docs/hessian.md`, "The
/// equations", "The passes", items 1 and 2), on every GPU under the
/// [`EriManager`]'s lock: [`EriManager::hessian`] at the SCF's occupied C
/// and the fitted occupied pairs `df_gradient` left, with M¹, the metric's
/// first derivative, gathered on the host pool from `hessian_shell`'s
/// store by aux shell pair into pinned scratch (bitwise the matrix
/// [`metric_derivative_into`] builds) and uploaded to gpu0 for the cross
/// terms. Under `[hessian] terms` the pass
/// is split into its Coulomb and exchange parts. The ERI buffer holds the
/// cross terms' batch of occupied columns: the `eri` step makes the
/// manager at the most columns `[eri] mem_per_gpu` holds. The pass and the cross terms span
/// every GPU of the run (`docs/hessian.md`, "Every GPU").
///
/// The store always holds M¹ where this step runs: `hessian_shell` drops
/// its second derivatives and then S's, T's and V's first past the host
/// cap, and refuses the plan when M¹ alone is past it.
///
/// [`EriManager`]: crate::EriManager
/// [`EriManager::hessian`]: crate::EriManager::hessian
/// [`metric_derivative_into`]: fb_integrals_host::df_metric_hessian::metric_derivative_into
#[derive(Clone, Copy)]
pub struct DfHessianStep;

/// The explicit pass's terms on the host, each `3 n_atom × 3 n_atom`: the
/// three-center term `Σ Γ d²(mn|P)` over `Γᴶ + Γᴷ`, or over `Γᴶ` with
/// exchange's apart under `[hessian] terms`; and the cross terms,
/// Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`.
pub struct DfHessianOutput {
    pub(super) three_center: HeapSlab<f64>,
    pub(super) exchange: Option<HeapSlab<f64>>,
    pub(super) cross: [HeapSlab<f64>; 2],
    pairs: usize,
}

impl DfHessianOutput {
    /// The three-center term `Σ Γ d²(mn|P)`: over `Γᴶ + Γᴷ`, or over `Γᴶ`
    /// alone under `[hessian] terms`.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// The cross terms, Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's
    /// `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`.
    #[must_use]
    pub fn cross(&self) -> [&[f64]; 2] {
        [&self.cross[0], &self.cross[1]]
    }

    /// The occupied pairs exchange's cross term was built over: `n_occ²`,
    /// or fewer under `[hessian] cross_pair_threshold`; 0 when loaded.
    #[must_use]
    pub fn cross_pairs(&self) -> usize {
        self.pairs
    }
}

/// `df_hessian`'s scratch on each GPU: [`EriManager::hessian_scratch`]'s
/// bytes at its one Coulomb pair at the start of each kind, then on gpu0
/// M¹, `3 n_aux²`, its pinned host end, and the pair's fitted vector d,
/// `n_aux` pinned; under `[hessian] cross_pair_threshold`, gpu0's
/// [`Localizing`] after them. One layout for `mem_budget`'s declaration
/// and `run`'s carving.
fn df_hessian_layout(
    shared: &Shared,
    gpu: usize,
) -> (Layout, Layout, Option<[Span<f64>; 3]>, Option<Localizing>) {
    let dims = &shared.dims;
    let (device_bytes, pinned_bytes) =
        EriManager::hessian_scratch(&dims.eri, dims.n_atom, 1, (0, 0));
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(device_bytes);
    let _: Span<u8> = pinned.span(pinned_bytes);
    let q = dims.eri.n_aux;
    let m1 = (gpu == GPU0).then(|| {
        [
            device.span(3 * q * q),
            pinned.span(3 * q * q),
            pinned.span(q),
        ]
    });
    let threshold = shared.options::<HessianStep>().cross_pair_threshold;
    let localizing = (gpu == GPU0 && threshold.is_some()).then(|| {
        let (n, o) = (dims.n_ao, dims.n_beta);
        Localizing {
            block: block_layout(&mut device, &mut pinned, n, dims.n_atom, o),
            c: device.span(n * o),
            w: device.span(n * o),
            u: device.span(o * o),
            h_c: pinned.span(n * o),
            h_w: pinned.span(n * o),
            h_u: pinned.span(o * o),
            h_sorted: pinned.span(o * o),
            h_centroids: pinned.span(4 * o),
            h_order: pinned.span(o),
        }
    });
    (device, pinned, m1, localizing)
}

impl Step<MainBus> for DfHessianStep {
    const NAME: &'static str = "df_hessian";
    type Output = DfHessianOutput;
    type Reads = (
        EriStep,
        ScfStep,
        DfGradientStep,
        HessianShellStep,
        OverlapStep,
    );
    type Request = crate::Terms;

    fn slot(bus: &MainBus) -> &Slot<DfHessianOutput> {
        &bus.df_hessian
    }

    /// The cross terms' least of the ERI buffer, a batch of
    /// `cross_columns`' columns ([`EriManager::hessian_least`]).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) else {
            return;
        };
        let columns = cross_columns(shared);
        if columns > 0 {
            let (device, pinned) = EriManager::hessian_least(&d.eri, aux, d.n_beta, columns);
            on.bytes(EriStep, device, pinned);
        }
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::hessian_scratch`]'s bytes on every GPU at one Coulomb
    /// pair, at the start of each kind's region, then M¹, its host end and
    /// the pair's fitted vector on gpu0; the
    /// manager's lock and every GPU's; the terms on the heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[hessian]` or no `[eri]`, and for a write
    /// or a load beside `[hessian] terms`, whose three-center term no file
    /// tells from the fused one. `Unsupported` for a basis past the
    /// derivative kernels' momenta ([`EriManager::derivatives_reach`]: g
    /// orbitals, l = 8 aux), and,
    /// naming `[eri] mem_per_gpu` and its value, when it holds no batch of
    /// one occupied column of the cross terms, so `--budget-only` and the
    /// plan refuse what the pass would refuse after the gradient.
    ///
    /// [`EriManager::hessian_scratch`]: crate::EriManager::hessian_scratch
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfHessianOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let (terms, config) = (budget.request::<crate::Terms>().0, &shared.config);
        if terms && (config.writes(Self::NAME) || config.loads(Self::NAME)) {
            let key = if config.loads(Self::NAME) {
                "load"
            } else {
                "write"
            };
            return Err(Error::config(format!(
                "[{}] {key} = true: [hessian] terms = true splits the three-center term, and \
                 its file holds the fused one",
                Self::NAME
            )));
        }
        aux_basis::<Self>(shared)?;
        EriManager::derivatives_reach(&shared.dims.eri)?;
        if cross_columns(shared) == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the ERI buffer it gives holds no batch of one occupied \
                 column of the {} cross terms; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        for gpu in 0..budget.gpus() {
            let (device, pinned, _, _) = df_hessian_layout(shared, gpu);
            budget.scratch(gpu, Kind::Device, device.bytes());
            budget.scratch(gpu, Kind::Pinned, pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        Ok(DfHessianOutput {
            three_center: budget.heap(x * x),
            exchange: terms.then(|| budget.heap(x * x)),
            cross: [budget.heap(x * x), budget.heap(x * x)],
            pairs: 0,
        })
    }

    /// M¹ gathered from `hessian_shell`'s store on the host pool, uploaded
    /// to gpu0 (a tenant nothing rewrites, so
    /// its `Pending` is dropped: the bytes stay carved to the step-end
    /// sync), the fitted Coulomb vector `d = 2 Σ_i c_ii` of the gradient
    /// pass's pairs, then the pass with the cross terms over the DF-RHF
    /// store: the pairs against C on both sides at s = −1, `k = n_occ`,
    /// and the one pair `(d, D)`, D the SCF's, the cross terms' store its
    /// own partner; or, loading, the step's files in their place.
    ///
    /// # Errors
    /// The upload's and the pass's ([`EriManager::hessian`]), its
    /// `Unsupported`s refused already by `mem_budget`; the wrapper names the
    /// step. A file's `Io`.
    ///
    /// [`EriManager::hessian`]: crate::EriManager::hessian
    fn compute(
        out: &mut DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if shared.loads(Self::NAME) {
            read_square::<Self>(shared, THREE_CENTER, &mut out.three_center)?;
            for (file, term) in CROSS.into_iter().zip(&mut out.cross) {
                read_square::<Self>(shared, file, term)?;
            }
            return write_df_files(out, shared);
        }
        let dims = &shared.dims;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let pass = view.read(DfGradientStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let (_, _, m1, localizing) = df_hessian_layout(shared, GPU0);
        let [m1, h_m1, h_d] = m1.ok_or_else(|| Error::config("df_hessian's M¹ is gpu0's"))?;
        let mut m1 = scratch.device(GPU0, m1);
        let mut h_m1 = scratch.pinned(GPU0, h_m1);
        let mut h_d = scratch.pinned(GPU0, h_d);
        let store = view.read(HessianShellStep);
        let metric = scope!("metric derivative");
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, store.metric_first(), &mut h_m1));
        drop(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?);
        drop(metric);
        let pairs = pass.pairs();
        for (row, v) in h_d.iter_mut().enumerate() {
            *v = 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>();
        }
        let c = part(scf.c_device(), 0, n * o);
        let pair = (&h_d[..], part(scf.d_device(), 0, n * n));
        // The cross terms' factors: C, or localized, C U.
        let threshold = shared.options::<HessianStep>().cross_pair_threshold;
        let localized = match (localizing, threshold) {
            (Some(spans), Some(tau)) => {
                let _stage = scope!(info, "localization");
                let overlap = view.read(OverlapStep);
                Some((
                    localize(held.gpu(GPU0), shared, scratch, spans, (&scf, overlap.s()))?,
                    tau,
                ))
            }
            _ => None,
        };
        let side = match &localized {
            Some(((c_loc, _), _)) => {
                let c_loc = part(c_loc, 0, n * o);
                fb_integrals::df_eri::CrossSide::new(pairs, c_loc, c_loc, pair)
            }
            None => fb_integrals::df_eri::CrossSide::new(pairs, c, c, pair),
        };
        out.pairs = o * o;
        let _terms = scope!(info, "three-center and cross terms");
        let [cross_j, cross_k] = &mut out.cross;
        manager.hessian(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            &[pair],
            fb_integrals::df_eri::Store::new(pairs, c, c, -1.0),
            HessianInto {
                three_center: &mut out.three_center[..],
                exchange: out.exchange.as_mut().map(|h| &mut h[..]),
                gradient: None,
                cross: Some((
                    part(&m1, 0, 3 * q * q),
                    [side, side],
                    [&mut cross_j[..], &mut cross_k[..]],
                )),
                localized: localized.as_ref().map(|((_, u), tau)| Localized {
                    rotation: &u[..],
                    threshold: *tau,
                    kept: &mut out.pairs,
                }),
            },
        )?;
        let columns = manager.hessian_columns();
        log_widths::<Self>(
            format_args!(
                "the cross terms in {} batches of at most {columns} of the {o} occupied columns",
                o.div_ceil(columns.max(1))
            ),
            columns == 1 && 1 < o,
        );
        if localized.is_some() {
            log::info!(
                "df_hessian: the cross terms kept {} of {} occupied pairs",
                out.pairs,
                o * o
            );
        }
        write_df_files(out, shared)
    }
}

/// `df_hessian`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"); setup refused a write beside
/// `[hessian] terms`.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_df_files(out: &DfHessianOutput, shared: &Shared) -> Status {
    write_square::<DfHessianStep>(shared, THREE_CENTER, &out.three_center)?;
    for (file, term) in CROSS.into_iter().zip(&out.cross) {
        write_square::<DfHessianStep>(shared, file, term)?;
    }
    Ok(())
}

/// Its three terms' files (the module doc's "Its files").
impl Entry for DfHessianStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        let x = 3 * dims.n_atom;
        let files = std::iter::once(THREE_CENTER).chain(CROSS);
        crate::files::own(files.map(|file| (file, Vec::from([x, x]))))
    }
}
