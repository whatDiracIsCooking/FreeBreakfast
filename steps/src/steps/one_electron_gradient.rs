//! `one_electron_gradient` (`docs/derivatives.md`, "The property steps"),
//! one body over every method: the one-electron part of the gradient at
//! its method's D and W, `densities`', which it reads alone:
//! `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear repulsion's derivative,
//! each `n_atom × 3` in hartree/bohr at `3 A + k`, in the atoms' order
//! (`docs/gradient.md`, "The equations"), by
//! `fb_integrals_host::df_gradient`'s `one_electron_terms` inside the host
//! integrals' pool, which write nothing but their `n_atom × 3`. Where the
//! plan holds `hessian_shell` with its first derivatives (a Hessian's), an
//! optional read, the three are its stores contracted with D and W
//! instead, and no integral is computed (`docs/hessian.md`, "The
//! one-electron store"); a gradient alone plans no store. Where
//! `densities` also carries the QD-NEVPT2 coupling's passes' D and W
//! (`[gradient]` beside `[nac]`), one sweep of the integrals' derivatives
//! takes the state's and theirs, and the coupling's kinetic, potential and
//! overlap terms wait here for `nac` (on the store's path, a sweep of
//! their own). A host step: no
//! GPU, no library, no lock, no scratch, so the executor runs it beside
//! the device work.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `kinetic_gradient.npy`, `potential_gradient.npy`, `overlap_gradient.npy`
//! and `nuclear_repulsion_gradient.npy`, each term `n_atom × 3` in C
//! order as it is held, and beside the coupling
//! `coupling_one_electron_gradient.npy`, its passes' kinetic, potential
//! and overlap terms, `passes × 3 × n_atom × 3` in C order, written at the
//! step's end when it writes, each under a temporary name then renamed,
//! by the generic write. The generic
//! load reads them in place of the integrals, and a loaded step writes the
//! bytes it read.

use std::marker::PhantomData;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_integrals_host::df_gradient::one_electron_sweep;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::Entry;
use crate::steps::casscf::gradient::passes::after_state;
use crate::steps::densities::{Densities, DensitiesOutput, Method};
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};

/// The `one_electron_gradient` step of method `M`, one blanket impl.
#[derive(Clone, Copy)]
pub struct OneElectronGradient<M>(pub PhantomData<M>);

/// The four terms on the host, each `n_atom × 3` at `3 A + k`, hartree/bohr.
pub struct OneElectronGradientOutput {
    kinetic: HeapBuf<f64>,
    potential: HeapBuf<f64>,
    overlap: HeapBuf<f64>,
    nuclear_repulsion: HeapBuf<f64>,
    /// Beside the coupling its passes' kinetic, potential and overlap
    /// terms, a pass's three after another's; else empty.
    coupling: HeapBuf<f64>,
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

    /// The coupling's passes' kinetic, potential and overlap terms, as
    /// [`Self::kinetic`], [`Self::potential`] and [`Self::overlap`] are the
    /// state's, a pass each, where `densities` carries its D and W; none
    /// otherwise.
    #[must_use]
    pub fn coupling(&self) -> Vec<[&[f64]; 3]> {
        let len = self.kinetic.len();
        (self.coupling.chunks_exact(3 * len.max(1)))
            .map(|pass| [0, 1, 2].map(|t| &pass[t * len..(t + 1) * len]))
            .collect()
    }
}

/// The coupling's terms' file, `passes × 3 × n_atom × 3`.
const COUPLING: &str = "coupling_one_electron_gradient.npy";

/// The four terms' files, in the `Output`'s order, each `n_atom × 3`.
const FILES: [&str; 4] = [
    "kinetic_gradient.npy",
    "potential_gradient.npy",
    "overlap_gradient.npy",
    "nuclear_repulsion_gradient.npy",
];

impl<M: Method> Step<MainBus> for OneElectronGradient<M>
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
{
    const NAME: &'static str = "one_electron_gradient";
    type Output = OneElectronGradientOutput;
    type Reads = (Densities<M>, Option<HessianShellStep>);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<OneElectronGradientOutput> {
        &bus.one_electron_gradient
    }

    /// The four terms on the heap, `3 n_atom` doubles each, and three a
    /// coupling's pass.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronGradientOutput> {
        let terms = 3 * shared.dims.n_atom;
        Ok(OneElectronGradientOutput {
            kinetic: budget.heap(terms),
            potential: budget.heap(terms),
            overlap: budget.heap(terms),
            nuclear_repulsion: budget.heap(terms),
            coupling: budget.heap(3 * terms * after_state(&shared.config)),
        })
    }

    fn compute(
        out: &mut OneElectronGradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let densities = view.read(Densities::<M>(PhantomData));
        let (d, w) = (densities.d(), densities.w());
        let (basis, molecule) = (&shared.basis, &shared.molecule);
        // The store, where the plan holds it with its first derivatives.
        let store = view
            .read_optional(HessianShellStep)
            .filter(|_| holds_first_derivatives(shared));
        let coupling: Vec<_> = densities.coupling().collect();
        let (state, swept) = shared.host_pool().install(|| match &store {
            Some(store) => {
                let layout = store.layout();
                let mut overlap = layout.contract_invariant_first(store.overlap_first(), w);
                for x in &mut overlap {
                    *x = -*x;
                }
                let state = [
                    layout.contract_invariant_first(store.kinetic_first(), d),
                    layout.contract_potential_en_first(store.potential_first(), d),
                    overlap,
                    fb_basis::molecule::nuclear_repulsion_gradient(molecule),
                ];
                let swept =
                    (!coupling.is_empty()).then(|| one_electron_sweep(basis, molecule, &coupling));
                (state, swept.unwrap_or_default())
            }
            None => {
                let every: Vec<_> = std::iter::once((d, w)).chain(coupling).collect();
                let mut swept = one_electron_sweep(basis, molecule, &every);
                (swept.remove(0), swept)
            }
        });
        let [kinetic, potential, overlap, nuclear] = state;
        for (to, terms) in out.coupling.chunks_exact_mut(3 * kinetic.len()).zip(&swept) {
            for (to, term) in to.chunks_exact_mut(kinetic.len()).zip(terms) {
                to.copy_from_slice(term);
            }
        }
        out.kinetic.copy_from_slice(&kinetic);
        out.potential.copy_from_slice(&potential);
        out.overlap.copy_from_slice(&overlap);
        out.nuclear_repulsion.copy_from_slice(&nuclear);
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
impl<M: Method> Entry for OneElectronGradient<M>
where
    Densities<M>: Step<MainBus, Output = DensitiesOutput>,
{
    const METHOD: Option<&'static str> = Some(M::ENERGY);
    type Options = crate::StepTable;
    fn files(config: &Config, dims: &Dims) -> Vec<File<OneElectronGradientOutput>> {
        let shape = Vec::from([dims.n_atom, 3]);
        let terms: [HostArray<OneElectronGradientOutput>; 4] = [
            (|o| &o.kinetic, |o| &mut o.kinetic),
            (|o| &o.potential, |o| &mut o.potential),
            (|o| &o.overlap, |o| &mut o.overlap),
            (|o| &o.nuclear_repulsion, |o| &mut o.nuclear_repulsion),
        ];
        let mut files: Vec<_> = (FILES.into_iter().zip(terms))
            .map(|(file, access)| File::host(file, shape.clone(), true, access))
            .collect();
        let passes = after_state(config);
        if passes > 0 {
            let coupling: HostArray<OneElectronGradientOutput> =
                (|o| &o.coupling, |o| &mut o.coupling);
            let shape = Vec::from([passes, 3, dims.n_atom, 3]);
            files.push(File::host(COUPLING, shape, true, coupling));
        }
        files
    }
}
