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
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `kinetic_hessian.npy`, `potential_hessian.npy`, `overlap_hessian.npy`
//! and `nuclear_repulsion_hessian.npy`, each term `3 n_atom × 3 n_atom` in
//! C order as it is held, written at the step's end when it writes, each
//! under a temporary name then renamed. A load reads them in place of the
//! integrals and writes the bytes it read.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::hessian::{read_square, write_square};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::one_electron_gradient::energy_weighted_density;
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, staging};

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

    fn slot(bus: &MainBus) -> &Slot<OneElectronHessianOutput> {
        &bus.one_electron_hessian
    }

    /// The four terms on the heap, `(3 n_atom)²` doubles each, and W's
    /// `n_ao²` in the pinned scratch, the host's one scratch kind.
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
        let n = dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        let coordinates = 3 * dims.n_atom;
        let terms = coordinates * coordinates;
        Ok(OneElectronHessianOutput {
            kinetic: budget.heap(terms),
            potential: budget.heap(terms),
            overlap: budget.heap(terms),
            nuclear_repulsion: budget.heap(terms),
        })
    }

    fn run(
        out: &mut OneElectronHessianOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if shared.loads(Self::NAME) {
            let terms = [
                &mut out.kinetic,
                &mut out.potential,
                &mut out.overlap,
                &mut out.nuclear_repulsion,
            ];
            for (file, term) in FILES.into_iter().zip(terms) {
                read_square::<Self>(shared, file, term)?;
            }
            return write_files(out, shared);
        }
        let scf = view.read(ScfStep);
        let n = shared.dims.n_ao;
        let mut w = scratch.pinned(GPU0, staging(n * n).1);
        let _terms = scope!(info, "one-electron terms");
        energy_weighted_density(n, shared.dims.n_beta, scf.c(), scf.epsilon(), &mut w);
        let store = view.read(HessianShellStep);
        let layout = store.layout();
        let integrals = scope!("second-derivative contractions");
        let (kinetic, potential, overlap) = shared.host_pool().install(|| {
            (
                layout.contract_invariant(store.kinetic(), scf.d()),
                layout.contract_potential_en(store.potential(), scf.d()),
                layout.contract_invariant(store.overlap(), &w),
            )
        });
        drop(integrals);
        out.kinetic.copy_from_slice(&kinetic);
        out.potential.copy_from_slice(&potential);
        for (o, s) in out.overlap.iter_mut().zip(&overlap) {
            *o = -s;
        }
        out.nuclear_repulsion
            .copy_from_slice(&fb_basis::molecule::nuclear_repulsion_hessian(
                &shared.molecule,
            ));
        write_files(out, shared)
    }
}

/// The four terms' files into `output` when the step writes, at its end
/// (`docs/step_files.md`, "Writing").
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_files(out: &OneElectronHessianOutput, shared: &Shared) -> Status {
    let terms = [
        out.kinetic(),
        out.potential(),
        out.overlap(),
        out.nuclear_repulsion(),
    ];
    for (file, term) in FILES.into_iter().zip(terms) {
        write_square::<OneElectronHessianStep>(shared, file, term)?;
    }
    Ok(())
}

/// The four terms' files (the module doc's "Its files").
impl Files for OneElectronHessianStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let x = 3 * dims.n_atom;
        FILES
            .into_iter()
            .map(|file| (file, Vec::from([x, x])))
            .collect()
    }
}
