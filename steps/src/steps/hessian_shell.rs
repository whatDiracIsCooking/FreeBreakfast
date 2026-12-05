//! `hessian_shell`, the one-electron second derivatives uncontracted, by
//! shell pair (`docs/hessian.md`, "The one-electron store"): `∂²S`, `∂²T`
//! and `∂²V` laid out by `fb-integrals-host`'s [`HessianLayout`], V's
//! pairs screened by its bound at [`POTENTIAL_PAIR_BOUND`], on the host
//! heap. They depend on the basis and the geometry alone, so the step
//! reads nothing and the executor runs it beside the SCF; the
//! `one_electron_hessian` step contracts them after it. A host step: no
//! GPU, no library, no lock, no scratch.
//!
//! **The build in pieces.** It runs in the host pool one atom's pairs at
//! a time, each atom its own `install`, so another step's host integrals
//! (the chain to the SCF's) wait for one atom's pairs, not the store.
//! The store is bitwise the same on any thread count (the layout's
//! "The threads").
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `hessian_shell_overlap.npy`, `hessian_shell_kinetic.npy` and
//! `hessian_shell_potential.npy`, each operator's store as the layout
//! lays it out, one-dimensional, written at the step's end when it writes.
//! The layout is not written: a load lays it out again from the basis and
//! the geometry, at the same threshold, and reads the stores in place of
//! the build.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::{Files, read_file, write_file};

/// The step.
#[derive(Clone, Copy)]
pub struct HessianShellStep;

/// The store on the host heap, with its layout.
pub struct HessianShellOutput {
    layout: HessianLayout,
    overlap: HeapSlab<f64>,
    kinetic: HeapSlab<f64>,
    potential: HeapSlab<f64>,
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
}

/// The three stores' files, S's, T's and V's.
const FILES: [&str; 3] = [
    "hessian_shell_overlap.npy",
    "hessian_shell_kinetic.npy",
    "hessian_shell_potential.npy",
];

/// The three stores' shapes at `dims`.
fn shapes(dims: &Dims) -> [Vec<usize>; 3] {
    let [st, v] = dims.hessian_shell;
    [Vec::from([st]), Vec::from([st]), Vec::from([v])]
}

impl Step<MainBus> for HessianShellStep {
    const NAME: &'static str = "hessian_shell";
    type Output = HessianShellOutput;
    type Reads = ();

    fn slot(bus: &MainBus) -> &Slot<HessianShellOutput> {
        &bus.hessian_shell
    }

    /// The three stores on the heap, `2 invariant_len + potential_len`
    /// doubles, and the layout, laid out here from the basis and the
    /// geometry. No scratch.
    ///
    /// # Errors
    /// `Unsupported` for a store past the host cap, naming its bytes and
    /// the cap's, so `--budget-only` says so before the SCF. The store
    /// holds no orbital, so an open shell is the one-electron Hessian's to
    /// refuse.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianShellOutput> {
        let dims = &shared.dims;
        let layout = HessianLayout::new(
            &shared.basis,
            &point_charges(&shared.molecule),
            POTENTIAL_PAIR_BOUND,
        );
        let [st, v] = dims.hessian_shell;
        let bytes = st
            .checked_mul(2)
            .and_then(|len| len.checked_add(v))
            .and_then(|len| len.checked_mul(size_of::<f64>()))
            .filter(|&bytes| bytes as u64 <= shared.host_cap);
        if bytes.is_none() {
            return Err(Error::unsupported(format!(
                "the {} step's store of {st} values of S and of T and {v} of V takes more of \
                 the host heap than the host cap's {} bytes",
                Self::NAME,
                shared.host_cap
            )));
        }
        Ok(HessianShellOutput {
            layout,
            overlap: budget.heap(st),
            kinetic: budget.heap(st),
            potential: budget.heap(v),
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
        let shapes = shapes(&shared.dims);
        if shared.loads(Self::NAME) {
            for ((file, shape), store) in FILES.iter().zip(&shapes).zip([
                &mut out.overlap,
                &mut out.kinetic,
                &mut out.potential,
            ]) {
                read_file::<Self>(shared, file, shape, store)?;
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
                    layout.potential_en_into(basis, &charges, atoms, &mut out.potential);
                });
            }
            log::info!(
                "step '{}': V keeps {} of {} shell pairs, dropped bound {:.3e}; {} bytes",
                Self::NAME,
                layout.kept_pairs(),
                layout.pairs(),
                layout.dropped_bound(),
                (2 * out.overlap.len() + out.potential.len()) * size_of::<f64>()
            );
        }
        for ((file, shape), store) in
            FILES
                .iter()
                .zip(&shapes)
                .zip([out.overlap(), out.kinetic(), out.potential()])
        {
            write_file::<Self>(shared, file, shape, store)?;
        }
        Ok(())
    }
}

/// The three stores' files (the module doc's "Its files").
impl Files for HessianShellStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        FILES.into_iter().zip(shapes(dims)).collect()
    }
}
