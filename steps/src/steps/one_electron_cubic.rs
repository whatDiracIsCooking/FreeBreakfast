//! The one-electron part of the closed-shell DF-RHF cubic force constants
//! (`docs/cubic.md`, "The four groups", "The passes", "Steps"): E3's
//! `Σ D d³T`, `Σ D d³V`, `−Σ W d³S` and the nuclear repulsion's third
//! derivative, and E2's `Σ D^z d²T`, `Σ D^z d²V` and `−Σ W^z d²S`, each
//! `(3 n_atom)³` in hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom + z`,
//! `x = 3 A + k`, in the atoms' order. A host step: no GPU, no library,
//! no lock, so the executor runs it beside the device work.
//!
//! The body is [`fb_scf::cubic::one_electron`]: its module doc has E3 and
//! E2, their weights and the store's walk. This step is its wrapper: the
//! run of weights, the budget, the runs of atoms past the host cap and
//! their line, and the files.
//!
//! **The run of weights** is the widest whose two weights fit
//! `[hessian_shell] one_electron_bytes`, or 256 MiB without it, one
//! coordinate at the least ([`weight_run`]).
//!
//! **Past the host cap** (`hessian_shell`'s "Past the host cap"), where
//! `hessian_shell` holds no second derivative, the body builds each run
//! of atoms' S, T and V in turn into one run's space of its pinned
//! scratch, the runs `one_electron_hessian`'s
//! ([`second_derivative_runs`]). The step logs at `info` the runs it
//! took and their space.
//!
//! **Its files** (`docs/step_files.md`, "Files"), each a term
//! `(3 n_atom)³` in C order as held, E3's then E2's ([`cube_files`]),
//! written by the generic write under `[one_electron_cubic] write` and
//! read into the terms by the generic load.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, rows_under};
use fb_core_gpu::flow::{Demands, Held, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::v_potential_en::point_charges;
use fb_scf::cubic::{
    FirstOrder, Host, Scf, SecondDerivatives, Terms, one_electron, one_electron_tenants,
};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::cubes::cube_files;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::{HessianShellStep, RUN_BYTES, second_derivative_runs};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0};

/// The step.
#[derive(Clone, Copy)]
pub struct OneElectronCubicStep;

/// The seven terms on the host, each `(3 n_atom)³` at
/// `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³, symmetric under every
/// permutation of its indices.
pub struct OneElectronCubicOutput {
    /// E3's kinetic, potential, overlap and nuclear-repulsion terms.
    third: [HeapBuf<f64>; 4],
    /// E2's kinetic, potential and overlap terms.
    second: [HeapBuf<f64>; 3],
}

impl OneElectronCubicOutput {
    /// E3's terms: `Σ D d³T`, `Σ D d³V` (the nuclei's own motion
    /// included), `−Σ W d³S` (the sign included) and `d³V_nn`.
    #[must_use]
    pub fn third(&self) -> [&[f64]; 4] {
        self.third.each_ref().map(|s| &s[..])
    }

    /// E2's terms, each summed over the three splits of `(x, y, z)`:
    /// `Σ_(xy|z) ⟨D^z, T^xy⟩`, `Σ_(xy|z) ⟨D^z, V^xy⟩` and
    /// `−Σ_(xy|z) ⟨W^z, S^xy⟩` (the sign included), D^z and W^z the
    /// first-order weights of `docs/cubic.md`, "The first-order
    /// quantities".
    #[must_use]
    pub fn second(&self) -> [&[f64]; 3] {
        self.second.each_ref().map(|s| &s[..])
    }
}

/// The coordinates a run of weights holds: the most whose two weights,
/// `n_ao²` doubles each, fit `[hessian_shell] one_electron_bytes`, or
/// [`RUN_BYTES`] without it, one at the least and `3 n_atom` at the most.
fn weight_run(shared: &Shared) -> usize {
    let n = shared.dims.n_ao;
    let bytes = (shared.options::<HessianShellStep>().one_electron_bytes).unwrap_or(RUN_BYTES);
    let cap = usize::try_from(bytes).unwrap_or(usize::MAX);
    rows_under(cap, 2 * n * n * size_of::<f64>(), 3 * shared.dims.n_atom)
}

impl Step<MainBus> for OneElectronCubicStep {
    const NAME: &'static str = "one_electron_cubic";
    type Output = OneElectronCubicOutput;
    type Reads = (ScfStep, HessianShellStep, HessianResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<OneElectronCubicOutput> {
        &bus.one_electron_cubic
    }

    /// S^x and `F^[x]` kept, and the CPHF's tolerance tightened.
    fn demands(_: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        on.request(HessianResponseStep, crate::steps::cubes::REQUEST);
    }

    /// The seven terms on the heap, `(3 n_atom)³` doubles each, and the
    /// pinned scratch, the host's one scratch kind: W, a run of
    /// coordinates' weights and their four `n_ao n_occ` factors, and,
    /// where `hessian_shell` holds no second derivative, a run's space
    /// (the module doc's "Past the host cap").
    ///
    /// # Errors
    /// `Unsupported` for an open shell: the weights are the closed
    /// shell's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronCubicOutput> {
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
        let n = fb_scf::Dims {
            n: dims.n_ao,
            o: dims.n_beta,
        };
        let (pinned, _) = one_electron_tenants(n, weight_run(shared), &layout, &runs);
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        let x = 3 * dims.n_atom;
        let terms = x * x * x;
        Ok(OneElectronCubicOutput {
            third: std::array::from_fn(|_| budget.heap(terms)),
            second: std::array::from_fn(|_| budget.heap(terms)),
        })
    }

    /// The runs' line past the host cap, then
    /// [`fb_scf::cubic::one_electron`] at the SCF's orbitals and
    /// `hessian_response`'s first-order quantities, over `hessian_shell`'s
    /// store or its runs of atoms.
    fn compute(
        out: &mut OneElectronCubicOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (scf, store, response) = (
            view.read(ScfStep),
            view.read(HessianShellStep),
            view.read(HessianResponseStep),
        );
        let dims = &shared.dims;
        let orbitals = fb_scf::Dims {
            n: dims.n_ao,
            o: dims.n_beta,
        };
        let layout = store.layout();
        let runs = second_derivative_runs(shared, layout);
        let width = weight_run(shared);
        if let Some(runs) = &runs {
            let (_, spans) = one_electron_tenants(orbitals, width, layout, runs);
            log::info!(
                "step '{}': {} runs of coordinates, the second derivatives {} runs of atoms at a \
                 time each, in {} bytes",
                Self::NAME,
                (3 * dims.n_atom).div_ceil(width),
                runs.len(),
                spans[7].len() * size_of::<f64>()
            );
        }
        let [s_x, f_x] = response.first_order();
        let (third, second) = (&mut out.third, &mut out.second);
        one_electron(
            scratch,
            width,
            Host {
                basis: &shared.basis,
                molecule: &shared.molecule,
                n_atom: dims.n_atom,
                pool: shared.host_pool(),
            },
            Scf {
                dims: orbitals,
                c: scf.c(),
                epsilon: scf.epsilon(),
                d: scf.d(),
            },
            FirstOrder {
                u_x: response.u(),
                s_x,
                f_x,
            },
            SecondDerivatives {
                layout,
                runs: runs.as_deref(),
                store: [store.kinetic(), store.potential(), store.overlap()],
            },
            Terms {
                third: &mut third.each_mut().map(|t| &mut t[..]),
                second: &mut second.each_mut().map(|t| &mut t[..]),
            },
        );
        Ok(())
    }

    fn load(
        out: &mut OneElectronCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &OneElectronCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Its seven terms' files (the module doc's "Its files").
impl Entry for OneElectronCubicStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<OneElectronCubicOutput>> {
        let terms: [(&str, HostArray<OneElectronCubicOutput>); 7] = [
            ("kinetic_cubic.npy", (|o| &o.third[0], |o| &mut o.third[0])),
            (
                "potential_cubic.npy",
                (|o| &o.third[1], |o| &mut o.third[1]),
            ),
            ("overlap_cubic.npy", (|o| &o.third[2], |o| &mut o.third[2])),
            (
                "nuclear_repulsion_cubic.npy",
                (|o| &o.third[3], |o| &mut o.third[3]),
            ),
            (
                "kinetic_cubic_first_order.npy",
                (|o| &o.second[0], |o| &mut o.second[0]),
            ),
            (
                "potential_cubic_first_order.npy",
                (|o| &o.second[1], |o| &mut o.second[1]),
            ),
            (
                "overlap_cubic_first_order.npy",
                (|o| &o.second[2], |o| &mut o.second[2]),
            ),
        ];
        cube_files(dims, terms)
    }
}
