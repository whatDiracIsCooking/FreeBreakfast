//! The one-electron part of the closed-shell Hessian, at the SCF's
//! converged orbitals: `Σ D d²T`, `Σ D d²V`, `−Σ W d²S` and the nuclear
//! repulsion's second derivative, each `3 n_atom × 3 n_atom` in
//! hartree/bohr² at `(3 A + k) 3 n_atom + 3 B + l`, in the atoms' order
//! (`docs/hessian.md`, "The equations", "Steps"). D is the SCF's host
//! copy; W = 2 C_occ diag(ε_occ) C_occᵀ is formed on the host into the
//! step's pinned scratch, as `one_electron_gradient` forms it. The three
//! second derivatives are `hessian_shell`'s store, built beside the SCF;
//! this step contracts each with its matrix inside the host integrals'
//! pool, a dot of each shell pair's block with the same block of D or W
//! ([`HessianLayout`](fb_integrals_host::hessian_store::HessianLayout)), and
//! computes no integral. A host step: no GPU, no library, no lock, so the
//! executor runs it beside the device work.
//!
//! **Past the host cap** (`hessian_shell`'s "Past the host cap"), where
//! `hessian_shell` holds no second derivative, the step builds them
//! itself, a run of atoms at a time
//! ([`second_derivative_runs`]), each of S, T and V in turn into one
//! run's space of its pinned scratch beside W, contracting each before
//! the next: the same Hessian, bitwise (the layout's "A run at a time"),
//! each run's integrals on its own `install`. It logs at `info` the runs
//! it took and their space.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `kinetic_hessian.npy`, `potential_hessian.npy`, `overlap_hessian.npy`
//! and `nuclear_repulsion_hessian.npy`, each term `3 n_atom × 3 n_atom` in
//! C order as it is held, written at the step's end when it writes, each
//! under a temporary name then renamed, by the generic write. The generic
//! load reads them in place of the integrals, and a loaded step writes the
//! bytes it read.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::hessian_shell::{HessianShellStep, second_derivative_runs};
use crate::steps::one_electron_gradient::energy_weighted_density;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, log_widths};

/// The step.
#[derive(Clone, Copy)]
pub struct OneElectronHessianStep;

/// The four terms on the host, each `3 n_atom × 3 n_atom` at
/// `(3 A + k) 3 n_atom + 3 B + l`, hartree/bohr², symmetric.
pub struct OneElectronHessianOutput {
    kinetic: HeapSlab<f64>,
    potential: HeapSlab<f64>,
    overlap: HeapSlab<f64>,
    nuclear_repulsion: HeapSlab<f64>,
}

impl OneElectronHessianOutput {
    /// `Σ_μν D_μν ∂²T_μν/∂R_Ak ∂R_Bl`.
    #[must_use]
    pub fn kinetic(&self) -> &[f64] {
        &self.kinetic
    }

    /// `Σ_μν D_μν ∂²V_μν/∂R_Ak ∂R_Bl`, the nuclei's own motion included.
    #[must_use]
    pub fn potential(&self) -> &[f64] {
        &self.potential
    }

    /// `−Σ_μν W_μν ∂²S_μν/∂R_Ak ∂R_Bl`, the sign included.
    #[must_use]
    pub fn overlap(&self) -> &[f64] {
        &self.overlap
    }

    /// `∂²V_nn/∂R_Ak ∂R_Bl`.
    #[must_use]
    pub fn nuclear_repulsion(&self) -> &[f64] {
        &self.nuclear_repulsion
    }
}

/// The step's pinned scratch: W, `n_ao²`, then, with `runs`, the largest
/// of their S and V runs ([`HessianLayout::invariant_run`],
/// [`HessianLayout::potential_run`]).
fn tenants(n: usize, layout: &HessianLayout, runs: &[Range<usize>]) -> (Layout, [Span<f64>; 2]) {
    let space = runs
        .iter()
        .map(|atoms| {
            let st = layout.invariant_run(atoms.clone()).len();
            st.max(layout.potential_run(atoms.clone()).len())
        })
        .max()
        .unwrap_or(0);
    let mut l = Layout::new();
    let w = l.span(n * n);
    let run = l.span(space);
    (l, [w, run])
}

/// The four terms' files, in the `Output`'s order, each
/// `3 n_atom × 3 n_atom`.
const FILES: [&str; 4] = [
    "kinetic_hessian.npy",
    "potential_hessian.npy",
    "overlap_hessian.npy",
    "nuclear_repulsion_hessian.npy",
];

impl Step<MainBus> for OneElectronHessianStep {
    const NAME: &'static str = "one_electron_hessian";
    type Output = OneElectronHessianOutput;
    type Reads = (ScfStep, HessianShellStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<OneElectronHessianOutput> {
        &bus.one_electron_hessian
    }

    /// The four terms on the heap, `(3 n_atom)²` doubles each, and W's
    /// `n_ao²` in the pinned scratch, the host's one scratch kind; where
    /// `hessian_shell` holds no second derivative, a run's space beside
    /// it (the module doc's "Past the host cap").
    ///
    /// # Errors
    /// `Unsupported` for an open shell: W is the closed shell's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronHessianOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let layout = HessianLayout::new(
            &shared.basis,
            &point_charges(&shared.molecule),
            POTENTIAL_PAIR_BOUND,
        );
        let runs = second_derivative_runs(shared, &layout).unwrap_or_default();
        let (pinned, _) = tenants(dims.n_ao, &layout, &runs);
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        let coordinates = 3 * dims.n_atom;
        let terms = coordinates * coordinates;
        Ok(OneElectronHessianOutput {
            kinetic: budget.heap(terms),
            potential: budget.heap(terms),
            overlap: budget.heap(terms),
            nuclear_repulsion: budget.heap(terms),
        })
    }

    fn compute(
        out: &mut OneElectronHessianOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let scf = view.read(ScfStep);
        let n = shared.dims.n_ao;
        let store = view.read(HessianShellStep);
        let layout = store.layout();
        let runs = second_derivative_runs(shared, layout);
        let (_, [w, space]) = tenants(n, layout, runs.as_deref().unwrap_or_default());
        let mut w = scratch.pinned(GPU0, w);
        let mut space = scratch.pinned(GPU0, space);
        let _terms = scope!(info, "one-electron terms");
        energy_weighted_density(n, shared.dims.n_beta, scf.c(), scf.epsilon(), &mut w);
        for term in [&mut out.kinetic, &mut out.potential, &mut out.overlap] {
            term.fill(0.0);
        }
        let every = 0..shared.dims.n_atom;
        let pool = shared.host_pool();
        if let Some(runs) = &runs {
            let widest = runs.iter().map(ExactSizeIterator::len).max().unwrap_or(0);
            log_widths::<Self>(
                format_args!(
                    "the second derivatives in {} runs of at most {widest} of the {} atoms, each \
                     in {} bytes",
                    runs.len(),
                    shared.dims.n_atom,
                    space.len() * size_of::<f64>()
                ),
                widest == 1 && 1 < shared.dims.n_atom,
            );
            let (basis, charges) = (&shared.basis, point_charges(&shared.molecule));
            let _built = scope!("second-derivative builds and contractions");
            for atoms in runs {
                let (st, v) = (
                    layout.invariant_run(atoms.clone()).len(),
                    layout.potential_run(atoms.clone()).len(),
                );
                pool.install(|| {
                    let x = &mut space[..st];
                    layout.kinetic_into(basis, atoms.clone(), x);
                    layout.contract_invariant(x, atoms.clone(), scf.d(), &mut out.kinetic);
                    layout.overlap_into(basis, atoms.clone(), x);
                    layout.contract_invariant(x, atoms.clone(), &w, &mut out.overlap);
                    let x = &mut space[..v];
                    layout.potential_en_into(basis, &charges, atoms.clone(), x);
                    layout.contract_potential_en(x, atoms.clone(), scf.d(), &mut out.potential);
                });
            }
        } else {
            let _contractions = scope!("second-derivative contractions");
            pool.install(|| {
                let d = scf.d();
                layout.contract_invariant(store.kinetic(), every.clone(), d, &mut out.kinetic);
                layout.contract_potential_en(
                    store.potential(),
                    every.clone(),
                    d,
                    &mut out.potential,
                );
                layout.contract_invariant(store.overlap(), every, &w, &mut out.overlap);
            });
        }
        for o in out.overlap.iter_mut() {
            *o = -*o;
        }
        out.nuclear_repulsion
            .copy_from_slice(&fb_basis::molecule::nuclear_repulsion_hessian(
                &shared.molecule,
            ));
        Ok(())
    }

    fn load(
        out: &mut OneElectronHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &OneElectronHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The four terms' files (the module doc's "Its files"), each in C order.
impl Entry for OneElectronHessianStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<OneElectronHessianOutput>> {
        let shape = Vec::from([3 * dims.n_atom, 3 * dims.n_atom]);
        let terms: [HostArray<OneElectronHessianOutput>; 4] = [
            (|o| &o.kinetic, |o| &mut o.kinetic),
            (|o| &o.potential, |o| &mut o.potential),
            (|o| &o.overlap, |o| &mut o.overlap),
            (|o| &o.nuclear_repulsion, |o| &mut o.nuclear_repulsion),
        ];
        (FILES.into_iter().zip(terms))
            .map(|(file, access)| File::host(file, shape.clone(), true, access))
            .collect()
    }
}
