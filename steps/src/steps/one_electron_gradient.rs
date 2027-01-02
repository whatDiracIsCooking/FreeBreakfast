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
//! `densities` also carries a multistate coupling's passes' D and W
//! (`[gradient]` beside `[nac]`), one sweep of the integrals' derivatives
//! takes the state's and theirs, and the coupling's kinetic, potential and
//! overlap terms wait here for `nac` (on the store's path, a sweep of
//! their own). Of several QD states (`[gradient] roots`) the same sweep
//! takes every state's D and W, each state's three terms apart, a state's
//! after another's. A host step: no
//! GPU, no library, no lock, no scratch, so the executor runs it beside
//! the device work.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `kinetic_gradient.npy`, `potential_gradient.npy`, `overlap_gradient.npy`
//! and `nuclear_repulsion_gradient.npy`, each term `n_atom × 3` in C
//! order as it is held (of several states the first three `states ×
//! n_atom × 3`, the state axis first), and beside the coupling
//! `coupling_one_electron_gradient.npy`, its passes' kinetic, potential
//! and overlap terms, `passes × 3 × n_atom × 3` in C order, written at the
//! step's end when it writes, each under a temporary name then renamed,
//! by the generic write. The generic
//! load reads them in place of the integrals, and a loaded step writes the
//! bytes it read.

use std::marker::PhantomData;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals_host::df_gradient::one_electron_sweep;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::passes::{after_state, states};
use crate::steps::densities::{Densities, DensitiesOutput, Method};
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};

/// The `one_electron_gradient` step of method `M`, one blanket impl.
#[derive(Clone, Copy)]
pub struct OneElectronGradient<M>(pub PhantomData<M>);

/// The four terms on the host, each `n_atom × 3` at `3 A + k`, hartree/bohr,
/// the first three one a QD state of `[gradient] roots` side by side.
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
    /// `Σ_μν D_μν ∂T_μν/∂R_Ak`, of several QD states (`[gradient] roots`)
    /// each state's after another's in the list's order.
    #[must_use]
    pub fn kinetic(&self) -> &[f64] {
        &self.kinetic
    }

    /// `Σ_μν D_μν ∂V_μν/∂R_Ak`, the nuclei's own motion included, a
    /// state's after another's as [`Self::kinetic`].
    #[must_use]
    pub fn potential(&self) -> &[f64] {
        &self.potential
    }

    /// `−Σ_μν W_μν ∂S_μν/∂R_Ak`, the sign included, a state's after
    /// another's as [`Self::kinetic`].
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
    /// states', a pass each, where `densities` carries its D and W; none
    /// otherwise.
    #[must_use]
    pub fn coupling(&self) -> Vec<[&[f64]; 3]> {
        let len = self.nuclear_repulsion.len();
        (self.coupling.chunks_exact(3 * len.max(1)))
            .map(|pass| [0, 1, 2].map(|t| &pass[t * len..(t + 1) * len]))
            .collect()
    }
}

/// The coupling's terms' file, `passes × 3 × n_atom × 3`.
const COUPLING: &str = "coupling_one_electron_gradient.npy";

/// The four terms' files, in the `Output`'s order, each `n_atom × 3`, the
/// first three `states × n_atom × 3` of several states.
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

    /// The four terms on the heap, `3 n_atom` doubles each and the first
    /// three as many a state, and three a coupling's pass.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronGradientOutput> {
        let terms = 3 * shared.dims.n_atom;
        let each = terms * states(&shared.config);
        Ok(OneElectronGradientOutput {
            kinetic: budget.heap(each),
            potential: budget.heap(each),
            overlap: budget.heap(each),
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
        let (basis, molecule) = (&shared.basis, &shared.molecule);
        // The store, where the plan holds it with its first derivatives.
        let store = view
            .read_optional(HessianShellStep)
            .filter(|_| holds_first_derivatives(shared));
        let len = out.nuclear_repulsion.len();
        // Every state's D and W, the first's then the others', then the
        // coupling's.
        let every: Vec<_> = std::iter::once((densities.d(), densities.w()))
            .chain(densities.coupling())
            .collect();
        let (states, coupling) = every.split_at(out.kinetic.len() / len.max(1));
        let (state, swept) = shared.host_pool().install(|| {
            if let Some(store) = &store {
                let layout = store.layout();
                let state: Vec<_> = (states.iter())
                    .map(|(d, w)| {
                        let mut overlap = layout.contract_invariant_first(store.overlap_first(), w);
                        for x in &mut overlap {
                            *x = -*x;
                        }
                        [
                            layout.contract_invariant_first(store.kinetic_first(), d),
                            layout.contract_potential_en_first(store.potential_first(), d),
                            overlap,
                        ]
                    })
                    .collect();
                let swept =
                    (!coupling.is_empty()).then(|| one_electron_sweep(basis, molecule, coupling));
                (state, swept.unwrap_or_default())
            } else {
                let mut swept = one_electron_sweep(basis, molecule, &every);
                let coupling = swept.split_off(states.len());
                let state = (swept.into_iter()).map(|[t, v, s, _]| [t, v, s]);
                (state.collect(), coupling)
            }
        });
        let terms = [&mut out.kinetic, &mut out.potential, &mut out.overlap];
        for (t, to) in terms.into_iter().enumerate() {
            for (to, of) in to.chunks_exact_mut(len).zip(&state) {
                to.copy_from_slice(&of[t]);
            }
        }
        for (to, terms) in out.coupling.chunks_exact_mut(3 * len).zip(&swept) {
            for (to, term) in to.chunks_exact_mut(len).zip(terms) {
                to.copy_from_slice(term);
            }
        }
        let nuclear = fb_basis::molecule::nuclear_repulsion_gradient(molecule);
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
        scratch: &WriteScratch<'_>,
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
    /// The CASSCF where the coupling's passes are swept here.
    fn gauge(config: &Config) -> &'static [&'static str] {
        match after_state(config) > 0 {
            true => &[CasscfStep::NAME],
            false => &[],
        }
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<OneElectronGradientOutput>> {
        let shape = Vec::from([dims.n_atom, 3]);
        let k = states(config);
        let each = if k > 1 {
            Vec::from([k, dims.n_atom, 3])
        } else {
            shape.clone()
        };
        let terms: [HostArray<OneElectronGradientOutput>; 4] = [
            (|o| &o.kinetic, |o| &mut o.kinetic),
            (|o| &o.potential, |o| &mut o.potential),
            (|o| &o.overlap, |o| &mut o.overlap),
            (|o| &o.nuclear_repulsion, |o| &mut o.nuclear_repulsion),
        ];
        let shapes = [&each, &each, &each, &shape];
        let mut files: Vec<_> = (FILES.into_iter().zip(terms).zip(shapes))
            .map(|((file, access), shape)| File::host(file, shape.clone(), true, access))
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
