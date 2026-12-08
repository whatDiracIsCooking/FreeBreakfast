//! `hessian_shell`, the one-electron second and first derivatives
//! uncontracted, by shell pair (`docs/hessian.md`, "The one-electron
//! store"): `∂²S`, `∂²T` and `∂²V`, and `∂S`, `∂T` and `∂V`, laid out by
//! `fb-integrals-host`'s [`HessianLayout`], V's pairs screened by its
//! bound at [`POTENTIAL_PAIR_BOUND`], and the metric's `M¹` by aux shell
//! pair ([`metric_first_into`]), on the host heap. They depend on the
//! basis and the geometry alone, so the step reads nothing and the
//! executor runs it beside the SCF; the `one_electron_hessian` step
//! contracts the second derivatives after it, and `hessian_response`
//! gathers the first into its derivative matrices and `M¹`. A host step:
//! no GPU, no library, no lock, no scratch.
//!
//! **The build in pieces.** It runs in the host pool one atom's pairs at
//! a time, each atom its own `install`, so another step's host integrals
//! (the chain to the SCF's) wait for one atom's pairs, not the store.
//! The store is bitwise the same on any thread count (the layout's
//! "The threads").
//!
//! **Past the host cap** (`docs/hessian.md`, "The one-electron store"),
//! or past `[hessian] one_electron_bytes` when it is set, the step holds
//! the first derivatives and `M¹` alone, what `hessian_response` gathers,
//! and builds no second derivative: `one_electron_hessian` builds and
//! contracts them a run of atoms at a time ([`second_derivative_runs`]),
//! to the same Hessian. When the first derivatives and `M¹` pass the cap
//! too, or S's, T's and V's first derivatives the key, the step holds
//! `M¹` alone and `hessian_response` builds each batch's S^x, T^x and
//! V^x itself ([`holds_first_derivatives`]). Only `M¹` past the cap
//! refuses the plan.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `hessian_shell_overlap.npy`, `hessian_shell_kinetic.npy` and
//! `hessian_shell_potential.npy`, then `hessian_shell_overlap_first.npy`,
//! `hessian_shell_kinetic_first.npy`, `hessian_shell_potential_first.npy`
//! and `hessian_shell_metric_first.npy`, each store as the layout lays it
//! out, one-dimensional, written at the step's end when it writes.
//! The layout is not written: a load lays it out again from the basis and
//! the geometry, at the same threshold, and reads the stores in place of
//! the build. A step that holds no second or no first derivative has no
//! files: its plan's `load` or `write` is refused.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_hessian::metric_first_into;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::{Entry, read_file, write_file};

/// The step.
#[derive(Clone, Copy)]
pub struct HessianShellStep;

/// The store on the host heap, with its layout: the second derivatives,
/// then the first.
pub struct HessianShellOutput {
    layout: HessianLayout,
    overlap: HeapSlab<f64>,
    kinetic: HeapSlab<f64>,
    potential: HeapSlab<f64>,
    overlap_first: HeapSlab<f64>,
    kinetic_first: HeapSlab<f64>,
    potential_first: HeapSlab<f64>,
    metric_first: HeapSlab<f64>,
}

impl HessianShellOutput {
    /// Where each shell pair's blocks sit, and V's kept pairs.
    #[must_use]
    pub fn layout(&self) -> &HessianLayout {
        &self.layout
    }

    /// S's store, [`HessianLayout::invariant_len`] long.
    #[must_use]
    pub fn overlap(&self) -> &[f64] {
        &self.overlap
    }

    /// T's store, laid out as S's.
    #[must_use]
    pub fn kinetic(&self) -> &[f64] {
        &self.kinetic
    }

    /// V's store, [`HessianLayout::potential_len`] long.
    #[must_use]
    pub fn potential(&self) -> &[f64] {
        &self.potential
    }

    /// S's first-derivative store, [`HessianLayout::first_len`] long.
    #[must_use]
    pub fn overlap_first(&self) -> &[f64] {
        &self.overlap_first
    }

    /// T's first-derivative store, laid out as S's.
    #[must_use]
    pub fn kinetic_first(&self) -> &[f64] {
        &self.kinetic_first
    }

    /// V's first-derivative store, [`HessianLayout::potential_first_len`]
    /// long.
    #[must_use]
    pub fn potential_first(&self) -> &[f64] {
        &self.potential_first
    }

    /// `M¹` by aux shell pair,
    /// [`metric_first_len`](fb_integrals_host::df_metric_hessian::metric_first_len)
    /// long.
    #[must_use]
    pub fn metric_first(&self) -> &[f64] {
        &self.metric_first
    }

    /// The stores in [`FILES`]' order.
    fn stores(&self) -> [&[f64]; 7] {
        [
            &self.overlap,
            &self.kinetic,
            &self.potential,
            &self.overlap_first,
            &self.kinetic_first,
            &self.potential_first,
            &self.metric_first,
        ]
    }

    /// The stores in [`FILES`]' order, to fill.
    fn stores_mut(&mut self) -> [&mut [f64]; 7] {
        [
            &mut self.overlap,
            &mut self.kinetic,
            &mut self.potential,
            &mut self.overlap_first,
            &mut self.kinetic_first,
            &mut self.potential_first,
            &mut self.metric_first,
        ]
    }
}

/// The stores' files: S's, T's and V's second derivatives, then their
/// first and `M¹`'s.
const FILES: [&str; 7] = [
    "hessian_shell_overlap.npy",
    "hessian_shell_kinetic.npy",
    "hessian_shell_potential.npy",
    "hessian_shell_overlap_first.npy",
    "hessian_shell_kinetic_first.npy",
    "hessian_shell_potential_first.npy",
    "hessian_shell_metric_first.npy",
];

/// The stores' lengths at `dims`, in [`FILES`]' order.
fn lengths(dims: &Dims) -> [usize; 7] {
    let [st, v] = dims.hessian_shell;
    let [st1, v1, m1] = dims.hessian_shell_first;
    [st, st, v, st1, st1, v1, m1]
}

/// The bytes of the stores of `lengths`, `None` past `u64`.
fn bytes(lengths: &[usize]) -> Option<u64> {
    lengths
        .iter()
        .try_fold(0_u64, |sum, &len| sum.checked_add(len as u64))
        .and_then(|len| len.checked_mul(size_of::<f64>() as u64))
}

/// The most a run of the second derivatives holds with `[hessian]
/// one_electron_bytes` absent, bytes: 256 MiB, under gly5's whole store
/// (335 MB) and about a tenth of gly10's.
pub(crate) const RUN_BYTES: u64 = 256 << 20;

/// The runs of atoms `one_electron_hessian` builds and contracts the
/// second derivatives in, `layout`'s at the run's limit
/// ([`HessianLayout::batches`]), or `None` when this step holds them
/// whole: every store fits the host cap, and the second derivatives
/// `[hessian] one_electron_bytes` when it is set (the module doc's "Past
/// the host cap").
pub(crate) fn second_derivative_runs(
    shared: &Shared,
    layout: &HessianLayout,
) -> Option<Vec<Range<usize>>> {
    let limit = shared
        .config
        .hessian
        .as_ref()
        .and_then(|h| h.one_electron_bytes);
    let lengths = lengths(&shared.dims);
    let whole = bytes(&lengths).is_some_and(|b| b <= shared.host_cap)
        && limit.is_none_or(|l| bytes(&lengths[..3]).is_some_and(|b| b <= l));
    if whole {
        return None;
    }
    let values = limit.unwrap_or(RUN_BYTES) / size_of::<f64>() as u64;
    Some(layout.batches(usize::try_from(values).unwrap_or(usize::MAX)))
}

/// Whether the step holds S's, T's and V's first derivatives, which
/// `hessian_response` gathers: they and `M¹` fit the host cap, and S's,
/// T's and V's `[hessian] one_electron_bytes` when it is set. Otherwise
/// the step holds `M¹` alone of the first derivatives and the response
/// builds each batch's S^x, T^x and V^x (the module doc's "Past the host
/// cap"). The second derivatives leave first ([`second_derivative_runs`]).
pub(crate) fn holds_first_derivatives(shared: &Shared) -> bool {
    let limit = shared
        .config
        .hessian
        .as_ref()
        .and_then(|h| h.one_electron_bytes);
    let lengths = lengths(&shared.dims);
    bytes(&lengths[3..]).is_some_and(|b| b <= shared.host_cap)
        && limit.is_none_or(|l| bytes(&lengths[3..6]).is_some_and(|b| b <= l))
}

impl Step<MainBus> for HessianShellStep {
    const NAME: &'static str = "hessian_shell";
    type Output = HessianShellOutput;
    type Reads = ();

    fn slot(bus: &MainBus) -> &Slot<HessianShellOutput> {
        &bus.hessian_shell
    }

    /// The seven stores on the heap, `2 invariant_len + potential_len`
    /// doubles of the second derivatives, `2 first_len +
    /// potential_first_len + metric_first_len` of the first, and the
    /// layout, laid out here from the basis and the geometry. No scratch.
    /// Past the host cap, or `[hessian] one_electron_bytes`, the second
    /// derivatives' three are empty, and further past it the first
    /// derivatives' three of S, T and V too (the module doc's "Past the
    /// host cap").
    ///
    /// With no `[eri]`, `M¹`'s store is empty: the Hessian's response,
    /// its one reader, takes `[eri]`.
    ///
    /// # Errors
    /// `Unsupported` for `M¹` past the host cap, naming its length and
    /// the cap's bytes, so `--budget-only` says so before the SCF, and for
    /// a `load` or `write` of a step that holds no second or no first
    /// derivative.
    /// The store holds no orbital, so an open shell is the one-electron
    /// Hessian's to refuse.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianShellOutput> {
        let layout = HessianLayout::new(
            &shared.basis,
            &point_charges(&shared.molecule),
            POTENTIAL_PAIR_BOUND,
        );
        let lengths = lengths(&shared.dims);
        let [st, _, v, st1, _, v1, m1] = lengths;
        let runs = second_derivative_runs(shared, &layout);
        let first = holds_first_derivatives(shared);
        if !bytes(&lengths[6..]).is_some_and(|b| b <= shared.host_cap) {
            return Err(Error::unsupported(format!(
                "the {} step's M¹, {m1} values of the metric's first derivatives, takes more of \
                 the host heap than the host cap's {} bytes",
                Self::NAME,
                shared.host_cap
            )));
        }
        if (runs.is_some() || !first)
            && (shared.config.loads(Self::NAME) || shared.config.writes(Self::NAME))
        {
            return Err(Error::unsupported(format!(
                "[{}] load or write: its store of {st} values of S and of T and {v} of V, and of \
                 {st1} and {v1} of their first derivatives, is past the host cap's {} bytes or \
                 [hessian] one_electron_bytes, so the step holds no whole store to read or write",
                Self::NAME,
                shared.host_cap
            )));
        }
        let second = |len: usize| if runs.is_some() { 0 } else { len };
        let first = |len: usize| if first { len } else { 0 };
        Ok(HessianShellOutput {
            layout,
            overlap: budget.heap(second(st)),
            kinetic: budget.heap(second(st)),
            potential: budget.heap(second(v)),
            overlap_first: budget.heap(first(st1)),
            kinetic_first: budget.heap(first(st1)),
            potential_first: budget.heap(first(v1)),
            metric_first: budget.heap(m1),
        })
    }

    /// The store, or, loading, the step's files in its place; then its
    /// files when it writes.
    ///
    /// # Errors
    /// A file's `Io`.
    fn compute(
        out: &mut HessianShellOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let lengths = lengths(&shared.dims);
        if shared.loads(Self::NAME) {
            for ((file, len), store) in FILES.iter().zip(lengths).zip(out.stores_mut()) {
                read_file::<Self>(shared, file, &[len], store)?;
            }
        } else {
            let _build = scope!(info, "one-electron store");
            let layout = &out.layout;
            let basis = &shared.basis;
            let charges = point_charges(&shared.molecule);
            let whole = second_derivative_runs(shared, layout).is_none();
            let first = holds_first_derivatives(shared);
            for atom in 0..shared.dims.n_atom {
                let atoms = atom..atom + 1;
                shared.host_pool().install(|| {
                    if whole {
                        let (st, v) = (
                            layout.invariant_run(atoms.clone()),
                            layout.potential_run(atoms.clone()),
                        );
                        layout.overlap_into(basis, atoms.clone(), &mut out.overlap[st.clone()]);
                        layout.kinetic_into(basis, atoms.clone(), &mut out.kinetic[st]);
                        layout.potential_en_into(
                            basis,
                            &charges,
                            atoms.clone(),
                            &mut out.potential[v],
                        );
                    }
                    if first {
                        layout.overlap_first_into(basis, atoms.clone(), &mut out.overlap_first);
                        layout.kinetic_first_into(basis, atoms.clone(), &mut out.kinetic_first);
                        layout.potential_en_first_into(
                            basis,
                            &charges,
                            atoms,
                            &mut out.potential_first,
                        );
                    }
                });
            }
            if let Some(aux) = &shared.aux {
                shared
                    .host_pool()
                    .install(|| metric_first_into(aux, &mut out.metric_first));
            }
            let held: usize = out.stores().iter().map(|s| s.len()).sum();
            log::info!(
                "step '{}': V keeps {} of {} shell pairs, dropped bound {:.3e}; {} bytes{}",
                Self::NAME,
                layout.kept_pairs(),
                layout.pairs(),
                layout.dropped_bound(),
                held * size_of::<f64>(),
                match (whole, first) {
                    (true, true) => "",
                    (true, false) => ", no first derivative but M¹: hessian_response builds them",
                    (false, true) => {
                        ", the first derivatives alone: one_electron_hessian builds the second"
                    }
                    (false, false) => {
                        ", M¹ alone: one_electron_hessian builds the second derivatives and \
                         hessian_response the first"
                    }
                }
            );
        }
        for ((file, len), store) in FILES.iter().zip(lengths).zip(out.stores()) {
            write_file::<Self>(shared, file, &[len], store)?;
        }
        Ok(())
    }
}

/// The stores' files (the module doc's "Its files").
impl Entry for HessianShellStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        FILES
            .into_iter()
            .zip(lengths(dims))
            .map(|(file, len)| (file, Vec::from([len])))
            .collect()
    }
}
