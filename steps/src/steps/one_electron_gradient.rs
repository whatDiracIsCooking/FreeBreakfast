//! The one-electron part of the closed-shell gradient, at the SCF's
//! converged orbitals: `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear
//! repulsion's derivative, each `n_atom × 3` in hartree/bohr at `3 A + k`,
//! in the atoms' order (`docs/gradient.md`, "The equations"). D is the
//! SCF's host copy; W = 2 C_occ diag(ε_occ) C_occᵀ is formed on the host
//! into the step's pinned scratch from the SCF's host orbitals and
//! energies. The three derivatives are `fb-integrals-host`'s, each
//! contracted with its matrix inside the host integrals' pool, and write
//! nothing but their `n_atom × 3`. Where the plan holds `hessian_shell`
//! with its first derivatives (a Hessian's), an optional read, the three
//! are its stores contracted with D and W instead, and no integral is
//! computed (`docs/hessian.md`, "The one-electron store"); a gradient
//! alone plans no store. A host step: no GPU, no library, no lock, so the
//! executor runs it beside the device work.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `kinetic_gradient.npy`, `potential_gradient.npy`, `overlap_gradient.npy`
//! and `nuclear_repulsion_gradient.npy`, each term `n_atom × 3` in C
//! order as it is held, written at the step's end when it writes, each
//! under a temporary name then renamed, by the generic write. The generic
//! load reads them in place of the integrals, and a loaded step writes the
//! bytes it read.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease, staging};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0};

/// The step.
#[derive(Clone, Copy)]
pub struct OneElectronGradientStep;

/// The four terms on the host, each `n_atom × 3` at `3 A + k`, hartree/bohr.
pub struct OneElectronGradientOutput {
    kinetic: HeapSlab<f64>,
    potential: HeapSlab<f64>,
    overlap: HeapSlab<f64>,
    nuclear_repulsion: HeapSlab<f64>,
}

impl OneElectronGradientOutput {
    /// `Σ_μν D_μν ∂T_μν/∂R_Ak`.
    #[must_use]
    pub fn kinetic(&self) -> &[f64] {
        &self.kinetic
    }

    /// `Σ_μν D_μν ∂V_μν/∂R_Ak`, the nuclei's own motion included.
    #[must_use]
    pub fn potential(&self) -> &[f64] {
        &self.potential
    }

    /// `−Σ_μν W_μν ∂S_μν/∂R_Ak`, the sign included.
    #[must_use]
    pub fn overlap(&self) -> &[f64] {
        &self.overlap
    }

    /// `∂V_nn/∂R_Ak`.
    #[must_use]
    pub fn nuclear_repulsion(&self) -> &[f64] {
        &self.nuclear_repulsion
    }
}

/// The four terms' files, in the `Output`'s order, each `n_atom × 3`.
const FILES: [&str; 4] = [
    "kinetic_gradient.npy",
    "potential_gradient.npy",
    "overlap_gradient.npy",
    "nuclear_repulsion_gradient.npy",
];

/// W = 2 C_occ diag(ε_occ) C_occᵀ into `w`, `n × n` column-major, from
/// `c`, `n × n` column-major, its first `n_occ` columns the occupied
/// orbitals, and their energies `epsilon`: the lower triangle summed, the
/// upper its mirror.
pub(crate) fn energy_weighted_density(
    n: usize,
    n_occ: usize,
    c: &[f64],
    epsilon: &[f64],
    w: &mut [f64],
) {
    for q in 0..n {
        for p in q..n {
            let v = (0..n_occ)
                .map(|i| epsilon[i] * c[p + n * i] * c[q + n * i])
                .sum::<f64>();
            w[p + n * q] = 2.0 * v;
            w[q + n * p] = 2.0 * v;
        }
    }
}

impl Step<MainBus> for OneElectronGradientStep {
    const NAME: &'static str = "one_electron_gradient";
    type Output = OneElectronGradientOutput;
    type Reads = (ScfStep, Option<HessianShellStep>);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<OneElectronGradientOutput> {
        &bus.one_electron_gradient
    }

    /// The four terms on the heap, `3 n_atom` doubles each, and W's
    /// `n_ao²` in the pinned scratch, the host's one scratch kind.
    ///
    /// # Errors
    /// `Unsupported` for an open shell: W is the closed shell's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronGradientOutput> {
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
        let terms = 3 * dims.n_atom;
        Ok(OneElectronGradientOutput {
            kinetic: budget.heap(terms),
            potential: budget.heap(terms),
            overlap: budget.heap(terms),
            nuclear_repulsion: budget.heap(terms),
        })
    }

    fn compute(
        out: &mut OneElectronGradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let scf = view.read(ScfStep);
        let n = shared.dims.n_ao;
        let mut w = scratch.pinned(GPU0, staging(n * n).1);
        energy_weighted_density(n, shared.dims.n_beta, scf.c(), scf.epsilon(), &mut w);
        let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
        let basis = &shared.basis;
        // The store, where the plan holds it with its first derivatives.
        let store = view
            .read_optional(HessianShellStep)
            .filter(|_| holds_first_derivatives(shared));
        let (kinetic, potential, overlap) = shared.host_pool().install(|| match &store {
            Some(store) => {
                let layout = store.layout();
                (
                    layout.contract_invariant_first(store.kinetic_first(), scf.d()),
                    layout.contract_potential_en_first(store.potential_first(), scf.d()),
                    layout.contract_invariant_first(store.overlap_first(), &w),
                )
            }
            None => (
                fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, scf.d()),
                fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                    basis,
                    &charges,
                    scf.d(),
                ),
                fb_integrals_host::s_overlap_gradient::overlap_gradient(basis, &w),
            ),
        });
        out.kinetic.copy_from_slice(&kinetic);
        out.potential.copy_from_slice(&potential);
        for (o, s) in out.overlap.iter_mut().zip(&overlap) {
            *o = -s;
        }
        out.nuclear_repulsion
            .copy_from_slice(&fb_basis::molecule::nuclear_repulsion_gradient(
                &shared.molecule,
            ));
        Ok(())
    }

    fn load(
        out: &mut OneElectronGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &OneElectronGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The four terms' files (the module doc's "Its files"), each in C order.
impl Entry for OneElectronGradientStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<OneElectronGradientOutput>> {
        let shape = Vec::from([dims.n_atom, 3]);
        let terms: [HostArray<OneElectronGradientOutput>; 4] = [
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
