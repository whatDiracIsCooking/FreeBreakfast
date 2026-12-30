//! `df_hessian` (`docs/derivatives.md`, "The Hessian's steps";
//! `docs/hessian.md`, "Steps"): [`DfHessian<M>`], one blanket impl over
//! the method's hook, [`HessianSides`], which fills the Coulomb pairs, the
//! store and the two cross sides. The body gathers M¹, the metric's first
//! derivative, once from `hessian_shell`'s store and ends in one
//! [`EriManager::hessian`] call: the explicit pass and the cross terms.
//! The SCF's hook is here: its fitted occupied pairs twice, or localized
//! under `[df_hessian] cross_pair_threshold`. Beside it the CASSCF's,
//! `DfHessian<Casscf>`, an impl of its own on the same slot and `Output`
//! (`casscf/hessian/df.rs`, `docs/casscf_hessian.md`, "Steps").
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `three_center_hessian.npy`, the explicit pass's three-center term,
//! `coulomb_cross_hessian.npy` and `exchange_cross_hessian.npy`, the two
//! cross terms, each `3 n_atom × 3 n_atom` in C order as it is held. Under
//! `[hessian] terms` the three-center term holds Coulomb's alone, which no
//! file says, so a write or a load beside it is refused at setup.
//!
//! [`EriManager::hessian`]: crate::EriManager::hessian

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Bases, EriManager, HessianInto, Localized, Past, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;

use super::{cross_columns, eri_limit};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::densities::{Densities, DensitiesOutput};
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::{DfGradient, DfGradientOutput};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu, log_widths};

mod hook;

pub(crate) use hook::side_columns;
pub use hook::{HessianContract, HessianSides};

/// The three-center term's file.
const THREE_CENTER: &str = "three_center_hessian.npy";
/// The two cross terms' files, Coulomb's then exchange's.
const CROSS: [&str; 2] = ["coulomb_cross_hessian.npy", "exchange_cross_hessian.npy"];

/// The `df_hessian` step of method `M` is one blanket impl over its
/// [`HessianSides`].
///
/// It runs the explicit pass and the cross terms of the Hessian's
/// two-electron explicit part (`docs/hessian.md`, "The equations", "The
/// passes", items 1 and 2), on every GPU under the [`EriManager`]'s lock. M¹
/// is gathered on the host pool from `hessian_shell`'s store by aux shell
/// pair into pinned scratch (bitwise the matrix [`metric_derivative_into`]
/// builds) and uploaded to gpu0 for the cross terms; the hook then hands the
/// pairs, the store and the sides to [`EriManager::hessian`]. Under
/// `[hessian] terms` the pass is split into its Coulomb and exchange parts.
/// The ERI buffer holds the cross terms' batch of occupied columns: the `eri`
/// step makes the manager at the most columns `[eri] mem_per_gpu` holds. The
/// pass and the cross terms span every GPU of the run (`docs/hessian.md`,
/// "Every GPU").
///
/// The store always holds M¹ where this step runs: `hessian_shell` drops
/// its second derivatives and then S's, T's and V's first past the host
/// cap, and refuses the plan when M¹ alone is past it.
///
/// [`EriManager`]: crate::EriManager
/// [`EriManager::hessian`]: crate::EriManager::hessian
/// [`metric_derivative_into`]: fb_integrals_host::df_metric_hessian::metric_derivative_into
#[derive(Clone, Copy)]
pub struct DfHessian<M>(pub PhantomData<M>);

/// Holds the explicit pass's terms on the host, each `3 n_atom × 3 n_atom`.
///
/// The terms are the three-center term `Σ Γ d²(mn|P)` over `Γᴶ + Γᴷ`, or over
/// `Γᴶ` with exchange's apart under `[hessian] terms`; and the cross terms,
/// Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`.
/// `DfHessian<Casscf>` fills the CASSCF's fields past them, each empty under
/// the others: E_xy's pieces, W_PQ, D and W, the stacks, the field's
/// connection, beside a QD `[nevpt2]` ζ's shares and the coupling pairs', the
/// gradient's store and partner (`casscf::hessian` says each).
pub struct DfHessianOutput {
    pub(crate) three_center: HeapBuf<f64>,
    pub(crate) exchange: Option<HeapBuf<f64>>,
    pub(crate) cross: [HeapBuf<f64>; 2],
    pub(crate) pairs: usize,
    pub(crate) terms: HeapBuf<f64>,
    pub(crate) w_pq: HeapBuf<f64>,
    pub(crate) densities: HeapBuf<f64>,
    pub(crate) fock: HeapBuf<f64>,
    pub(crate) rhs_orbital: HeapBuf<f64>,
    pub(crate) rhs_ci: HeapBuf<f64>,
    pub(crate) rhs_theta: HeapBuf<f64>,
    pub(crate) hamiltonian: HeapBuf<f64>,
    pub(crate) root_rhs: [HeapBuf<f64>; 3],
    pub(crate) one_hot: HeapBuf<f64>,
    pub(crate) zeta: [HeapBuf<f64>; 2],
    pub(crate) roots: [HeapBuf<f64>; 4],
    pub(crate) walked: bool,
    pub(crate) z_g_x: HeapBuf<f64>,
    pub(crate) energy_x: HeapBuf<f64>,
    pub(crate) field_connection: HeapBuf<f64>,
    pub(crate) store: HeapBuf<f64>,
    pub(crate) partner: HeapBuf<f64>,
    pub(crate) atoms: usize,
    pub(crate) coupling: Option<crate::steps::casscf::hessian::Coupling>,
}

impl DfHessianOutput {
    /// The three-center term `Σ Γ d²(mn|P)`: over `Γᴶ + Γᴷ`, or over `Γᴶ`
    /// alone under `[hessian] terms`.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// The cross terms, Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's
    /// `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`; zero for a hook with no sides.
    #[must_use]
    pub fn cross(&self) -> [&[f64]; 2] {
        [&self.cross[0], &self.cross[1]]
    }

    /// The occupied pairs exchange's cross term was built over: `n_occ²`,
    /// or fewer under `[df_hessian] cross_pair_threshold`; 0 when loaded or with no sides.
    #[must_use]
    pub fn cross_pairs(&self) -> usize {
        self.pairs
    }
}

/// `df_hessian`'s scratch on each GPU: [`EriManager::hessian_scratch`]'s
/// bytes at the method's Coulomb pairs at the start of each kind, then on
/// gpu0 M¹, `3 n_aux²`, and its pinned host end, whose spans it returns,
/// the layouts left past them for the method's tenants. One layout for
/// `mem_budget`'s declaration and the body's carving.
///
/// [`EriManager::hessian_scratch`]: crate::EriManager::hessian_scratch
fn pass_layout(
    shared: &Shared,
    pairs: usize,
    gpu: usize,
) -> (Layout, Layout, Option<[Span<f64>; 2]>) {
    let dims = &shared.dims;
    let (device_bytes, pinned_bytes) =
        EriManager::hessian_scratch(&dims.eri, dims.n_atom, pairs, Past::NONE);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(device_bytes);
    let _: Span<u8> = pinned.span(pinned_bytes);
    let q = dims.eri.n_aux;
    let m1 = (gpu == GPU0).then(|| [device.span(3 * q * q), pinned.span(3 * q * q)]);
    (device, pinned, m1)
}

impl<M: HessianSides> Step<MainBus> for DfHessian<M>
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput>,
{
    const NAME: &'static str = "df_hessian";
    type Output = DfHessianOutput;
    type Reads = (
        EriStep,
        ScfStep,
        Densities<M>,
        DfGradient<M>,
        HessianShellStep,
        OverlapStep,
    );
    type Request = crate::Terms;

    fn slot(bus: &MainBus) -> &Slot<DfHessianOutput> {
        &bus.df_hessian
    }

    /// The cross terms' least of the ERI buffer, a batch of
    /// `cross_columns`' columns, each [`HessianSides::SIDE_COLUMNS`] of
    /// the store's ([`EriManager::hessian_least`]); none with no sides.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let reach = EriManager::derivatives_reach(&d.eri);
        let (Some(aux), Ok(()), 1..) = (&shared.aux, reach, M::SIDE_COLUMNS) else {
            return;
        };
        let columns = cross_columns(shared, M::SIDE_COLUMNS);
        if columns > 0 {
            let (device, pinned) =
                EriManager::hessian_least(&d.eri, aux, d.n_beta, M::SIDE_COLUMNS * columns);
            on.bytes(EriStep, device, pinned);
        }
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::hessian_scratch`]'s bytes on every GPU at the
    /// method's Coulomb pairs, at the start of each kind's region, then M¹
    /// and its host end on gpu0 and the method's tenants
    /// ([`HessianSides::tenants`]); the manager's lock and every GPU's;
    /// the terms on the heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[hessian]` or no `[eri]`, and for a write
    /// or a load beside `[hessian] terms`, whose three-center term no file
    /// tells from the fused one. `Unsupported` for a basis past the
    /// derivative kernels' momenta ([`EriManager::derivatives_reach`]: g
    /// orbitals, l = 8 aux), and,
    /// naming `[eri] mem_per_gpu` and its value, when it holds no batch of
    /// one occupied column of the cross terms (with sides), so
    /// `--budget-only` and the plan refuse what the pass would refuse.
    ///
    /// [`EriManager::hessian_scratch`]: crate::EriManager::hessian_scratch
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfHessianOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let (terms, load) = (
            budget.request::<crate::Terms>().terms,
            shared.options::<Self>().load,
        );
        if terms && (shared.config.writes(Self::NAME) || load) {
            let key = if load { "load" } else { "write" };
            return Err(Error::config(format!(
                "[{}] {key} = true: [hessian] terms = true splits the three-center term, and \
                 its file holds the fused one",
                Self::NAME
            )));
        }
        aux_basis::<Self>(shared)?;
        EriManager::derivatives_reach(&shared.dims.eri)?;
        if M::SIDE_COLUMNS > 0 && cross_columns(shared, M::SIDE_COLUMNS) == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the ERI buffer it gives holds no batch of one occupied \
                 column of the {} cross terms; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        for gpu in 0..budget.gpus() {
            let (mut device, mut pinned, m1) = pass_layout(shared, M::PAIRS, gpu);
            if m1.is_some() {
                M::tenants(shared, (&mut device, &mut pinned))?;
            }
            budget.scratch(gpu, Kind::Device, device.bytes());
            budget.scratch(gpu, Kind::Pinned, pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        Ok(DfHessianOutput {
            three_center: budget.heap(x * x),
            exchange: terms.then(|| budget.heap(x * x)),
            cross: [budget.heap(x * x), budget.heap(x * x)],
            ..DfHessianOutput::empty(budget)
        })
    }

    /// M¹ gathered from `hessian_shell`'s store on the host pool and
    /// uploaded to gpu0; then the method's hook ([`HessianSides::sides`])
    /// fills the pairs, the store and the sides, and hands them to
    /// [`EriManager::hessian`], into the carved M¹ and the terms. With no
    /// sides the pass skips the cross terms, which are zero, over no pair.
    ///
    /// # Errors
    /// The upload's, the hook's and the pass's ([`EriManager::hessian`]),
    /// its `Unsupported`s refused already by `mem_budget`; the wrapper
    /// names the step.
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
        let dims = &shared.dims;
        let (o, q) = (dims.n_beta, dims.eri.n_aux);
        let aux = aux_basis::<Self>(shared)?;
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let (mut device, mut pinned, m1) = pass_layout(shared, M::PAIRS, GPU0);
        let [m1, h_m1] = m1.ok_or_else(|| Error::config("df_hessian's M¹ is gpu0's"))?;
        let mut m1 = scratch.device(GPU0, m1);
        let mut h_m1 = scratch.pinned(GPU0, h_m1);
        let metric = scope!("metric derivative");
        let store = view.read(HessianShellStep);
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, store.metric_first(), &mut h_m1));
        // Its `Pending` dropped: nothing rewrites the host end, which stays
        // carved to the step-end sync.
        drop(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?);
        drop(metric);
        out.pairs = if M::SIDE_COLUMNS > 0 { o * o } else { 0 };
        let mut k = 0_usize;
        let mut pass = |held: &mut Held<'_>, contract: HessianContract<'_>| {
            k = contract.store.right.len() / dims.n_ao.max(1);
            let HessianContract {
                coulomb,
                store,
                sides,
                localized,
            } = contract;
            let [cross_j, cross_k] = &mut out.cross;
            if sides.is_none() {
                cross_j.fill(0.0);
                cross_k.fill(0.0);
            }
            let cross = sides
                .as_ref()
                .map(|s| (part(&m1, 0, 3 * q * q), std::slice::from_ref(s)));
            let _terms = scope!(info, "three-center and cross terms");
            manager.hessian(
                &dims.eri,
                Bases::new(&shared.basis, aux),
                held,
                &mut ResidentScratch::new(scratch, Past::NONE),
                coulomb,
                store,
                HessianInto {
                    three_center: &mut out.three_center[..],
                    exchange: out.exchange.as_mut().map(|h| &mut h[..]),
                    gradient: None,
                    cross: cross.map(|(m1, s)| (m1, s, [&mut cross_j[..], &mut cross_k[..]])),
                    localized: localized.map(|(rotation, threshold)| Localized {
                        rotation,
                        threshold,
                        kept: &mut out.pairs,
                    }),
                },
            )
        };
        M::sides(view, held, scratch, (&mut device, &mut pinned), &mut pass)?;
        if M::SIDE_COLUMNS > 0 {
            let columns = manager.hessian_columns();
            log_widths::<Self>(
                format_args!(
                    "the cross terms in {} batches of at most {columns} of the store's {k} columns",
                    k.div_ceil(columns.max(1))
                ),
                columns == 1 && 1 < k,
            );
        }
        if shared.options::<Self>().cross_pair_threshold.is_some() {
            log::info!(
                "df_hessian: the cross terms kept {} of {} occupied pairs",
                out.pairs,
                o * o
            );
        }
        Ok(())
    }

    fn load(
        out: &mut DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Its three terms' files (the module doc's "Its files").
impl<M: HessianSides> Entry for DfHessian<M>
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
    DfGradient<M>: Step<MainBus, Output = DfGradientOutput>,
{
    type Options = super::DfHessianTable;
    const METHOD: Option<&'static str> = Some(M::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DfHessianOutput>> {
        let x = 3 * dims.n_atom;
        let terms: [HostArray<DfHessianOutput>; 3] = [
            (|out| &out.three_center, |out| &mut out.three_center),
            (|out| &out.cross[0], |out| &mut out.cross[0]),
            (|out| &out.cross[1], |out| &mut out.cross[1]),
        ];
        let names = std::iter::once(THREE_CENTER).chain(CROSS);
        (names.zip(terms))
            .map(|(name, term)| File::host(name, Vec::from([x, x]), true, term))
            .collect()
    }
}
