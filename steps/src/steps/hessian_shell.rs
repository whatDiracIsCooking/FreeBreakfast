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
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `hessian_shell_overlap.npy`, `hessian_shell_kinetic.npy` and
//! `hessian_shell_potential.npy`, then `hessian_shell_overlap_first.npy`,
//! `hessian_shell_kinetic_first.npy`, `hessian_shell_potential_first.npy`
//! and `hessian_shell_metric_first.npy`, each store as the layout lays it
//! out, one-dimensional, written at the step's end when it writes.
//! The layout is not written: a load lays it out again from the basis and
//! the geometry, at the same threshold, and reads the stores in place of
//! the build.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_hessian::metric_first_into;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::{Files, read_file, write_file};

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
    ///
    /// With no `[eri]`, `M¹`'s store is empty: the Hessian's response,
    /// its one reader, takes `[eri]`.
    ///
    /// # Errors
    /// `Unsupported` for a store past the host cap, naming its bytes and
    /// the cap's, so `--budget-only` says so before the SCF. The store
    /// holds no orbital, so an open shell is the one-electron Hessian's to
    /// refuse.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianShellOutput> {
        let layout = HessianLayout::new(
            &shared.basis,
            &point_charges(&shared.molecule),
            POTENTIAL_PAIR_BOUND,
        );
        let lengths = lengths(&shared.dims);
        let bytes = lengths
            .iter()
            .try_fold(0_usize, |sum, &len| sum.checked_add(len))
            .and_then(|len| len.checked_mul(size_of::<f64>()))
            .filter(|&bytes| bytes as u64 <= shared.host_cap);
        if bytes.is_none() {
            let [st, _, v, st1, _, v1, m1] = lengths;
            return Err(Error::unsupported(format!(
                "the {} step's store of {st} values of S and of T and {v} of V, and of their \
                 first derivatives {st1}, {st1} and {v1} and {m1} of the metric's, takes more \
                 of the host heap than the host cap's {} bytes",
                Self::NAME,
                shared.host_cap
            )));
        }
        let [st, _, v, st1, _, v1, m1] = lengths;
        Ok(HessianShellOutput {
            layout,
            overlap: budget.heap(st),
            kinetic: budget.heap(st),
            potential: budget.heap(v),
            overlap_first: budget.heap(st1),
            kinetic_first: budget.heap(st1),
            potential_first: budget.heap(v1),
            metric_first: budget.heap(m1),
        })
    }

    /// The store, or, loading, the step's files in its place; then its
    /// files when it writes.
    ///
    /// # Errors
    /// A file's `Io`.
    fn run(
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
            for atom in 0..shared.dims.n_atom {
                let atoms = atom..atom + 1;
                shared.host_pool().install(|| {
                    layout.overlap_into(basis, atoms.clone(), &mut out.overlap);
                    layout.kinetic_into(basis, atoms.clone(), &mut out.kinetic);
                    layout.potential_en_into(basis, &charges, atoms.clone(), &mut out.potential);
                    layout.overlap_first_into(basis, atoms.clone(), &mut out.overlap_first);
                    layout.kinetic_first_into(basis, atoms.clone(), &mut out.kinetic_first);
                    layout.potential_en_first_into(
                        basis,
                        &charges,
                        atoms,
                        &mut out.potential_first,
                    );
                });
            }
            if let Some(aux) = &shared.aux {
                shared
                    .host_pool()
                    .install(|| metric_first_into(aux, &mut out.metric_first));
            }
            log::info!(
                "step '{}': V keeps {} of {} shell pairs, dropped bound {:.3e}; {} bytes",
                Self::NAME,
                layout.kept_pairs(),
                layout.pairs(),
                layout.dropped_bound(),
                lengths.iter().sum::<usize>() * size_of::<f64>()
            );
        }
        for ((file, len), store) in FILES.iter().zip(lengths).zip(out.stores()) {
            write_file::<Self>(shared, file, &[len], store)?;
        }
        Ok(())
    }
}

/// The stores' files (the module doc's "Its files").
impl Files for HessianShellStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        FILES
            .into_iter()
            .zip(lengths(dims))
            .map(|(file, len)| (file, Vec::from([len])))
            .collect()
    }
}
