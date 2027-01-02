//! `DfGradient<Casscf>`, the CASSCF's `df_gradient`, an impl of its own
//! (`docs/casscf_gradient.md`, "Steps"): at the CASSCF's solution, the
//! active-space integrals, the root's RDMs and its generalized Fock on
//! gpu0, then [`fb_mcscf::gradient::build`]'s D, W, store, pairs and one
//! [`EriManager::gradient_stores`] pass; of a state average's root,
//! [`fb_mcscf::gradient::Tenants::lagrangian`]'s at `casscf_response`'s
//! multipliers and the root's one-hot mix in their place (v = e_I + u with
//! dynamic weights, "Dynamic weights"), the store `n_occ × n_mo`; beside
//! `[caspt2]` `caspt2_response`'s, of a multistate state at its diag V, ζ and
//! Θ, of a coupling at h_PQ's and d^XMS's, and beside `[nevpt2]`
//! `nevpt2_response`'s, of a QD state at its ρ, ζ and Θ, of a QD coupling at
//! h_PQ's (its `Coupling::h_pq`); a state each of
//! `[gradient] roots`, in its order, at the state's multipliers, adjoint
//! and mix; with `[gradient]` beside the coupling the states' first and
//! the coupling's after them, every one of these in one shared
//! [`gradient::Tenants::with_adjoints`] pass and the pieces' after it
//! (`shared::adjoint_passes`); of a CASSCF
//! coupling (`[nac] states`), [`fb_mcscf::gradient::Tenants::coupling`]'s
//! at the pair and u (zero at fixed weights), then the CSF term's matrix
//! ([`fb_mcscf::nac::csf_matrix`]).
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `casscf_three_center_gradient.npy`, `n_atom × 3`;
//! `casscf_metric_weight.npy`, W_PQ, `n_aux × n_aux`; and
//! `casscf_densities.npy`, D then W, `2 × n_ao × n_ao`, what `densities`
//! copies; of a coupling `casscf_csf_matrix.npy`, Dᵀ − D at
//! `trans_rdm1(I, J)`, `n_ao × n_ao`, what `Nac<Casscf>` contracts the
//! overlap's half derivative with. The store and its partner are in no
//! file.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
#[cfg(doc)]
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use super::coupling::pair;
use super::files::{df_files, root, roots};
use super::passes;
use super::response::CasscfResponseStep;
use super::shared::{Solution, adjoint_passes};
use super::tenants::{df_least, extra, layout, multipliers, pass_store_len, space_of};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::caspt2::response::Caspt2ResponseStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::{Casscf, Method};
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::{DfGradient, DfGradientOutput};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod pass;
use pass::{By, functional_mix, host_rdms, state_pass, stores};

/// The CASSCF's `df_gradient`: all-GPU under the manager's lock and every
/// GPU's, reading the manager, H and the CASSCF's solution, and the
/// multipliers of `casscf_response`, `nevpt2_response` or `caspt2_response`,
/// each an optional read it asks for.
impl Step<MainBus> for DfGradient<Casscf> {
    const NAME: &'static str = "df_gradient";
    type Output = DfGradientOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
        Option<CasscfResponseStep>,
        Option<Nevpt2ResponseStep>,
        Option<Caspt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DfGradientOutput> {
        &bus.df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer, the `tenants` module's: the
    /// active-space integrals', the Fock's pass and the gradient's
    /// ([`gradient::least`], of a state average
    /// [`gradient::lagrangian_least`]).
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let Some((device, pinned)) = df_least(shared, gpus) {
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap the terms, W_PQ, D and W, the store and its partner;
    /// beside an extra MO adjoint the claim on gpu0 of their leading orbital
    /// rows (`shared::claim`).
    /// Its scratch on gpu0 (the `tenants` module's layout, the strings and
    /// [`EriManager::active_space`](fb_integrals::df_eri::EriManager::active_space)'s among it), the manager's tenants
    /// on every other GPU ([`gradient::Spans::others`]), and the files'
    /// staging; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[eri]`, and `[casscf]`'s refusals.
    /// `Unsupported`: [`gradient::fits`]'s (of a state average
    /// [`gradient::lagrangian_fits`]'s), a basis past the derivative
    /// kernels and a set `[eri] mem_per_gpu` under its calls' least,
    /// naming the key; and the store and its partner past the host cap.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let dims = &shared.dims;
        let (n, q, o) = (dims.n_ao, dims.eri.n_aux, space.n_core + space.n_act);
        let (r, len) = (
            roots(shared),
            pass_store_len(shared, aux, (o, extra(shared)), budget.gpus())?,
        );
        let (coupling, passes) = (
            pair(&shared.config).is_some(),
            passes::passes(&shared.config),
        );
        let k = adjoints(shared);
        let t = layout(dims, &space, &sets, (r, coupling, extra(shared), k))?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        let (device, pinned) = t.body.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        Ok(DfGradientOutput {
            three_center: budget.heap(3 * dims.n_atom * passes),
            w: budget.heap(q * q * passes),
            exchange: None,
            store: budget.heap(k * len),
            partner: budget.heap(len),
            len,
            d: budget.heap(0),
            d_rel: budget.heap(0),
            barred: None,
            resident: (super::shared::claim(shared, budget, k, q, n), None),
            width: 0,
            densities: budget.heap(2 * n * n * passes),
            csf_matrix: budget.heap(if coupling { n * n } else { 0 }),
            mix: budget.heap(r),
            passes,
        })
    }

    /// The module doc's sequence at the CASSCF's canonical C and its root's
    /// CI vector, [`gradient::build`] at ω = 1 of one root, its
    /// [`gradient::Tenants`] otherwise. Its scopes `integrals` and `pass`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, and the manager calls'.
    fn compute(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (space, sets) = space_of(shared)?;
        let (r, pair) = (out.mix.len(), pair(&shared.config));
        let t = layout(
            dims,
            &space,
            &sets,
            (r, pair.is_some(), extra(shared), adjoints(shared)),
        )?;
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let dim = sets.0.count() * sets.1.count();
        let root = root(&shared.config);
        Pairs::new(m, nc, a)?;
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let (eri, nevpt2) = (view.read(EriStep), view.read_optional(Nevpt2ResponseStep));
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));

        let integrals = scope!(info, "integrals");
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let passes::Prelude {
            inactive,
            generalized,
            ppaa,
            papa,
            gamma,
            gamma2,
        } = passes::prelude(
            (manager, (&dims.eri, &shared.basis)),
            held,
            (t.prelude, scratch),
            ((h, c, m), (nc, a), shared.e_nuc),
            (sets, part(casscf.vectors(), root * dim, dim)),
        )?;
        let response = view.read_optional(CasscfResponseStep);
        let caspt2 = view.read_optional(Caspt2ResponseStep);
        let given = match (&nevpt2, &caspt2) {
            (Some(o), _) => o.passes(),
            (None, Some(o)) => o.passes(),
            (None, None) => Vec::new(),
        };
        functional_mix(&mut out.mix, response.as_deref(), given.first(), pair, root);
        let gammas = if response.is_some() || !given.is_empty() {
            None
        } else {
            let ends = [t.h_gamma, t.h_gamma2];
            Some(host_rdms(held, scratch, ends, &gamma, &gamma2)?)
        };
        drop(integrals);
        let pass = scope!(info, "pass");
        let ends = [scratch.pinned(GPU0, t.h_d), scratch.pinned(GPU0, t.h_w)];
        let (mut d, mut w) = (scratch.device(GPU0, t.d), scratch.device(GPU0, t.w));
        let at = Solution {
            manager,
            dims: &dims.eri,
            basis: &shared.basis,
            aux,
            c,
            m,
            nc,
            a,
            alpha: sets.0,
            beta: sets.1,
            vectors: part(casscf.vectors(), 0, r * dim),
            weights: casscf.weights(),
            inactive: part(&inactive, 0, m * m),
            ppaa: part(&ppaa, 0, m * m * a * a),
            papa: part(&papa, 0, m * m * a * a),
        };
        // Every with-adjoint pass in one call, then the pieces'.
        if response.is_none() && !given.is_empty() {
            let mut body = t.body.carve(scratch)?;
            let qd = nevpt2.as_ref().and_then(|o| o.coupling());
            let combined = (qd.filter(|k| k.pieces).map(|k| &k.combined))
                .or(caspt2.as_ref().and_then(|o| o.combined()));
            let (into, _) = stores(out, &mut d, &mut w, ends, true);
            adjoint_passes(&at, &mut body, held, &given, combined, into)?;
            drop(pass);
            return Ok(());
        }
        let by = By::new(
            response.as_deref(),
            pair,
            gammas,
            part(&generalized, 0, m * m),
        );
        let (into, mix) = stores(out, &mut d, &mut w, ends, false);
        let (h_d, _) = state_pass(&at, held, scratch, t.body, by, mix, into)?;
        drop(pass);
        if let (Some(pair), Some(csf)) = (pair, t.csf) {
            let at = (casscf.vectors(), casscf.c(), (n, nc, a, dim));
            let into = (&mut scratch.device(GPU0, csf), &mut d);
            passes::csf(held, sets, (at, pair), into, h_d, &mut out.csf_matrix)?;
        }
        Ok(())
    }

    fn load(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The adjoints `DfGradient<Casscf>`'s one shared pass takes: beside an
/// extra MO adjoint ([`extra`]) every pass but the pieces'
/// ([`passes::adjoints`]), else one.
fn adjoints(shared: &Shared) -> usize {
    match extra(shared) {
        true => passes::adjoints(&shared.config),
        false => 1,
    }
}

/// `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy` and
/// `casscf_densities.npy` (the module doc's "Its files").
impl Entry for DfGradient<Casscf> {
    type Options = crate::StepTable;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    /// The step whose multipliers the pass takes, `casscf_response`, `nevpt2_response` or
    /// `caspt2_response`.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        Vec::from_iter(multipliers(shared))
    }

    /// The CASSCF beside a multistate coupling, whose `nac` adds the response's
    /// basis motion to the passes.
    fn gauge(config: &Config) -> &'static [&'static str] {
        match passes::has_coupling(config) {
            true => &[CasscfStep::NAME],
            false => &[],
        }
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<DfGradientOutput>> {
        df_files(config, dims)
    }
}
