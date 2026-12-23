//! The DF-CCSD Hessian's response part (`docs/ccsd_hessian.md`, "The
//! Hessian", "Steps"): `ccsd_hessian_response`, every term with U^x as
//! traces of `n_mo²` stacks, over every pair of nuclear coordinates. This
//! module is private, so rustdoc publishes no page for this header; the
//! spec is on [`CcsdHessianResponseStep`]'s page.
//!
//! It requests `hessian_response`'s whole stacks at the CPHF's ceiling
//! of 1e-10, as the amplitudes' step does, and demands its one call's
//! least of the `eri` step, the relaxed store against the derivative
//! integrals. No config plans it yet: `[ccsd]` with `[hessian]` is
//! refused until its sum lands.
//!
//! **Its file** (`docs/step_files.md`, "Files"), off by default:
//! `ccsd_hessian_response.npy`, the terms, `6 × 3 n_atom × 3 n_atom` in C
//! order, which a load reads.

use fb_cc::ccsd::hessian::response::TERMS;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;

use super::amplitudes::{CcsdHessianAmplitudesStep, REQUEST};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::ccsd::gradient::CcsdResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Ccsd;
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::DfGradient;
use crate::steps::hessian_response::{HessianResponseStep, atom_batch};
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod body;

use body::tenants;

/// The step's file, the terms `6 × 3 n_atom × 3 n_atom` in C order.
const RESPONSE_FILE: &str = "ccsd_hessian_response.npy";

/// The `ccsd_hessian_response` step: all-GPU under the manager's lock,
/// its work on gpu0, reading the manager, the SCF, the overlap, the core
/// Hamiltonian, `hessian_response`'s U and whole stacks, `ccsd_response`'s
/// D_rel and W, CCSD's `df_gradient` store `L⁻ᵀ S⁰` (`S⁰ = −½ Γ3_rel`)
/// and `ccsd_hessian_amplitudes`' stacks Y^(x) and K^x. It solves no
/// linear system.
///
/// With x and y nuclear coordinates `3 A + k`, U^x over every orbital pair
/// (`docs/mp2_hessian.md`, "The first-order response", the frozen-active
/// block `hessian_response`'s), h, D_rel and W in the SCF's orbitals, the
/// part is the page's trace form (`docs/ccsd_hessian.md`, "The Hessian"),
/// its terms [`fb_cc::ccsd::hessian::response::TERMS`]:
///
/// ```text
/// H_response = 2 [U^x·F^[y] + U^y·F^[x] + U^x·(h U^y D_rel) − U^x·(S^[y] W) − U^y·(S^[x] W)
///                 − U^x·(U^y W) + U^y·K^x + U^y·Y^(x) + U^x·Y^(y)]
/// F^[x] = h^[x] D_rel + Z^x       Z^x_rp = Σ_Q,q (L⁻¹ T^[x])_Q,rq Γ3_rel,Q,pq
/// ```
///
/// `S^[x]` `hessian_response`'s stack, `h^[x] = Cᵀ (T^x + V^x) C`. The part
/// is symmetric alone, each term by its form.
///
/// The step, on gpu0:
///
/// 1. `S C`, then `W = (S C)ᵀ W_AO (S C)` and `h = Cᵀ h_AO C`;
/// 2. `h^[x] D_rel`, a run of atoms at a time: `T^x + V^x` on the host
///    pool, up, `h^[x] = Cᵀ (T^x + V^x) C` and its product with D_rel;
/// 3. Z^x into `F^[x]`: one [`EriManager::lambda_derivative`] over the
///    store `(L⁻ᵀ S⁰, C, C, −1)` with one Coulomb pair of zeros, each
///    run's matrices carried to the orbitals, `Cᵀ Z (S C)`, the store's
///    index a density's;
/// 4. on the host, U^x from the stacks
///    ([`fb_mp2::hessian::orbital_response`]) and the products and traces
///    of [`fb_cc::ccsd::hessian::response::part`].
#[derive(Clone, Copy)]
pub struct CcsdHessianResponseStep;

/// The response part's terms and their sum on the host, each `3 n_atom ×
/// 3 n_atom`, element `(x, y)` at `x 3 n_atom + y`; and the stacks the
/// traces read.
pub struct CcsdHessianResponseOutput {
    /// U^x and `F^[x]`, `n_mo² × 3 n_atom` each, row-major a coordinate.
    stacks: [HeapBuf<f64>; 2],
    /// `h U^x D_rel` and `U^x W`, the traces' products.
    products: [HeapBuf<f64>; 2],
    /// h and W in the orbitals, and a working square: `n_mo²` each.
    squares: [HeapBuf<f64>; 3],
    /// A run's T^x and V^x, `3 s n_ao²` each.
    one: [HeapBuf<f64>; 2],
    /// The Coulomb pair's vector of zeros, `n_aux`.
    zeros: HeapBuf<f64>,
    terms: HeapBuf<f64>,
    total: HeapBuf<f64>,
    /// The run width of the call and of `h^[x]`.
    atoms: usize,
}

impl CcsdHessianResponseOutput {
    /// The response part, the terms' sum, symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Each term by name, as [`fb_cc::ccsd::hessian::response::TERMS`]
    /// orders them.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }

    /// The atoms a run.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }
}

impl Step<MainBus> for CcsdHessianResponseStep {
    const NAME: &'static str = "ccsd_hessian_response";
    type Output = CcsdHessianResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        OverlapStep,
        CoreHamiltonianStep,
        HessianResponseStep,
        CcsdResponseStep,
        DfGradient<Ccsd>,
        CcsdHessianAmplitudesStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdHessianResponseOutput> {
        &bus.ccsd_hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its call's least of the ERI buffer, the relaxed store of every
    /// orbital pair against the derivative integrals; and of
    /// `hessian_response` its whole stacks and a tighter tolerance
    /// (the amplitudes' step's request).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) else {
            return;
        };
        let (device, pinned) =
            EriManager::lambda_derivative_least(&d.eri, aux, (d.n_ao, d.n_ao), 1);
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, REQUEST);
    }

    /// On the heap the terms and their sum, `7 (3 n_atom)²` doubles, the
    /// stacks and their products, `4 n_mo² 3 n_atom`, three squares, a
    /// run's T^x and V^x, `6 s n_ao²`, and the pair's zeros, `n_aux`; on
    /// gpu0, past the call's records, `S C`, D_rel, a working square, a run's
    /// slab and its image in the orbitals, `3 s n_mo²` each, and the host
    /// ends of the two, the run `s` `hessian_response`'s atom batch. The
    /// manager's lock and every GPU's; the call's batches are tenants of
    /// the ERI buffer, which the `eri` step makes at the least this step
    /// demands of it.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, and with `[df_gradient] load`
    /// under `[ccsd]` beside no load of this step, the store being in no
    /// file. `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu`
    /// under the call's least ([`EriManager::lambda_derivative_fits`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdHessianResponseOutput> {
        let dims = &shared.dims;
        let aux = aux_basis::<Self>(shared)?;
        if shared.options::<DfGradient<Ccsd>>().load && !shared.options::<Self>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside [{}]: the store the response part's call takes is in \
                 no file",
                <DfGradient<Ccsd> as Step<MainBus>>::NAME,
                Self::NAME
            )));
        }
        let (n, q, x) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        let eri = shared.options::<EriStep>();
        EriManager::lambda_derivative_fits(&dims.eri, aux, (n, n), 1, eri.mem_per_gpu)?;
        let s = atom_batch(shared, &REQUEST, budget.gpus()).max(1);
        let t = tenants(&dims.eri, dims.n_atom, s);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(CcsdHessianResponseOutput {
            stacks: [(); 2].map(|()| budget.heap(n * n * x)),
            products: [(); 2].map(|()| budget.heap(n * n * x)),
            squares: [(); 3].map(|()| budget.heap(n * n)),
            one: [(); 2].map(|()| budget.heap(3 * s * n * n)),
            zeros: budget.heap(q),
            terms: budget.heap(TERMS.len() * x * x),
            total: budget.heap(x * x),
            atoms: s,
        })
    }

    /// The steps of the struct's doc, then the terms' sum.
    ///
    /// # Errors
    /// The manager's, a gemm's or a copy's failure.
    fn compute(
        out: &mut CcsdHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, scratch)?;
        sum(out);
        Ok(())
    }

    fn load(
        out: &mut CcsdHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        sum(out);
        Ok(())
    }

    fn write(
        out: &CcsdHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The terms' sum, the part: the run's last work, and a load's, which
/// reads the terms alone.
fn sum(out: &mut CcsdHessianResponseOutput) {
    let len = out.total.len().max(1);
    out.total.fill(0.0);
    for term in out.terms.chunks_exact(len) {
        out.total.iter_mut().zip(term).for_each(|(s, t)| *s += t);
    }
}

/// `ccsd_hessian_response.npy`, the terms (the module doc's "Its file").
///
/// The run width and the part's largest element.
impl Entry for CcsdHessianResponseStep {
    type Options = crate::StepTable;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CcsdHessianResponseOutput>> {
        let x = 3 * dims.n_atom;
        Vec::from([File::<CcsdHessianResponseOutput>::host(
            RESPONSE_FILE,
            Vec::from([TERMS.len(), x, x]),
            true,
            (|out| &out.terms, |out| &mut out.terms),
        )])
    }

    fn lines(out: &CcsdHessianResponseOutput, shared: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "ccsd_hessian_response: derivative runs of {} of {} atoms; max |response part| = \
             {largest:.6e} hartree/bohr²",
            out.atoms, shared.dims.n_atom
        )])
    }
}
