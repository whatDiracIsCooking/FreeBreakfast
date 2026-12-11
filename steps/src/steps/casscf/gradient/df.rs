//! `casscf_df_gradient` (`docs/casscf_gradient.md`, "Steps"): at the
//! CASSCF's solution, the active-space integrals, the root's RDMs and its
//! generalized Fock on gpu0, then [`fb_mcscf::gradient::build`]'s D, W,
//! store, pairs and one [`EriManager::gradient_stores`] pass; of a state
//! average's root, [`fb_mcscf::gradient::Tenants::lagrangian`]'s at
//! `casscf_response`'s multipliers and the root's one-hot mix in their
//! place (v = e_I + u with dynamic weights, "Dynamic weights"), the store
//! `n_occ × n_mo`; beside `[nevpt2]` `nevpt2_response`'s, of a QD state at
//! its ρ, ζ and Θ; of a coupling (`[nac] states`), [`fb_mcscf::gradient::Tenants::coupling`]'s
//! at the pair and u (zero at fixed weights), then the CSF term's matrix
//! ([`fb_mcscf::nac::csf_matrix`]).
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `casscf_three_center_gradient.npy`, `n_atom × 3`;
//! `casscf_metric_weight.npy`, W_PQ, `n_aux × n_aux`; and
//! `casscf_densities.npy`, D then W, `2 × n_ao × n_ao`, what
//! `casscf_gradient` contracts the one-electron derivatives with; of a
//! coupling `casscf_csf_matrix.npy`, Dᵀ − D at `trans_rdm1(I, J)`, `n_ao ×
//! n_ao`, what `casscf_nac` contracts the overlap's half derivative with.
//!
//! [`EriManager`]: crate::EriManager

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, GradientInto};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

use super::coupling::pair;
pub use super::files::CasscfDfGradientOutput;
use super::files::{df_files, root, roots};
use super::passes;
use super::response::CasscfResponseStep;
use super::tenants::{df_least, extra, layout, multipliers, pass_store_len, space_of};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;

/// The `casscf_df_gradient` step: all-GPU under the manager's lock and
/// every GPU's, reading the manager, H and the CASSCF's solution, and the
/// multipliers of `casscf_response` or `nevpt2_response`, each an optional
/// read it asks for.
#[derive(Clone, Copy)]
pub struct CasscfDfGradientStep;

impl Step<MainBus> for CasscfDfGradientStep {
    const NAME: &'static str = "casscf_df_gradient";
    type Output = CasscfDfGradientOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
        Option<CasscfResponseStep>,
        Option<Nevpt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfDfGradientOutput> {
        &bus.casscf_df_gradient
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

    /// On the heap the terms, W_PQ, D and W, the store and its partner.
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
    /// naming the key; the store and its partner past the host cap.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfDfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let dims = &shared.dims;
        let (n, q, o) = (dims.n_ao, dims.eri.n_aux, space.n_core + space.n_act);
        let (r, len) = (
            roots(shared),
            pass_store_len(shared, aux, o, budget.gpus())?,
        );
        let (coupling, passes) = (
            pair(&shared.config).is_some(),
            passes::passes(&shared.config),
        );
        let t = layout(dims, &space, &sets, (r, coupling, extra(shared)))?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        let (device, pinned) = t.body.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        Ok(CasscfDfGradientOutput {
            three_center: budget.heap(3 * dims.n_atom * passes),
            w_pq: budget.heap(q * q * passes),
            densities: budget.heap(2 * n * n * passes),
            passes,
            store: budget.heap(len),
            partner: budget.heap(len),
            mix: budget.heap(r),
            csf_matrix: budget.heap(if coupling { n * n } else { 0 }),
            sets,
        })
    }

    /// At the CASSCF's canonical C and its root's CI vector: the
    /// active-space integrals ([`EriManager::active_space`](fb_integrals::df_eri::EriManager::active_space)), γ and Γ
    /// ([`rdm::rdm12`]), the generalized Fock ([`fock::build`]), then γ
    /// and Γ read to the host and [`gradient::build`] at ω = 1, D and W
    /// read back; of a state average's root,
    /// [`gradient::Tenants::lagrangian`] at its one-hot mix (with dynamic
    /// weights `casscf_response`'s v) and `casscf_response`'s multipliers in
    /// [`gradient::build`]'s place; beside `[nevpt2]`,
    /// [`gradient::Tenants::with_adjoint`] at `nevpt2_response`'s
    /// multipliers and extra MO adjoint (of a QD state its ρ, ζ and Θ). Its
    /// scopes `integrals` and `pass`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, and the manager calls'.
    #[allow(
        clippy::too_many_lines,
        reason = "the solution's pieces, then the pass"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn compute(
        out: &mut CasscfDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (space, _) = space_of(shared)?;
        let (r, pair) = (out.mix.len(), pair(&shared.config));
        let t = layout(dims, &space, &out.sets, (r, pair.is_some(), extra(shared)))?;
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let dim = out.sets.0.count() * out.sets.1.count();
        let (root, count) = (root(&shared.config), Pairs::new(m, nc, a)?.count());
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let (eri, nevpt2) = (view.read(EriStep), view.read_optional(Nevpt2ResponseStep));
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));

        let integrals = scope!(info, "integrals");
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &out.sets, scratch)?;
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
        let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut h_eff, 0, a * a),
            eri: part_mut(&mut eri_act, 0, a.pow(4)),
            ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
            papa: part_mut(&mut papa, 0, m * m * a * a),
        };
        let mut slab = scratch.pinned(GPU0, t.h_slab);
        let e_core = manager.active_space(
            &dims.eri,
            &shared.basis,
            held,
            (h, c, m),
            (nc, a),
            shared.e_nuc,
            (&mut t.active_space.carve(scratch), &mut slab),
            &mut into,
        )?;
        let (mut gamma, mut gamma2) = (
            scratch.device(GPU0, t.gamma),
            scratch.device(GPU0, t.gamma2),
        );
        rdm::rdm12(
            held.gpu(GPU0),
            sets,
            CiLayout::Full,
            &[1.0],
            &part(casscf.vectors(), root * dim, dim),
            &mut gamma,
            &mut gamma2,
            &mut scratch.device(GPU0, t.rdm),
        )?;
        let [inactive, active, generalized, g_packed] = t.matrices;
        let (mut inactive, mut generalized) = (
            scratch.device(GPU0, inactive),
            scratch.device(GPU0, generalized),
        );
        {
            let mut active = scratch.device(GPU0, active);
            let mut g_packed = scratch.device(GPU0, g_packed);
            let mut matrices = Matrices {
                inactive: part_mut(&mut inactive, 0, m * m),
                active: part_mut(&mut active, 0, m * m),
                generalized: part_mut(&mut generalized, 0, m * m),
                gradient: part_mut(&mut g_packed, 0, count),
            };
            fock::build(
                manager,
                (&dims.eri, &shared.basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
                (
                    &mut scratch.device(GPU0, t.fock),
                    scratch.pinned(GPU0, t.h_energy),
                ),
                &mut matrices,
            )?;
        }
        let response = view.read_optional(CasscfResponseStep);
        // Root I's one-hot mix, a coupling's u (zero at fixed weights), v, or ρ.
        out.mix.fill(0.0);
        let rho = nevpt2.as_ref().map(|o| o.mix());
        match (response.as_ref().map(|r| r.mix()).filter(|v| !v.is_empty())).or(rho) {
            Some(v) => out.mix.copy_from_slice(v),
            None if pair.is_none() => out.mix[root] = 1.0,
            None => (),
        }
        let gammas = if response.is_some() || nevpt2.is_some() {
            None
        } else {
            let on = held.gpu(GPU0).stream();
            let reads = on
                .download(scratch.pinned(GPU0, t.h_gamma), &gamma)?
                .join(on.download(scratch.pinned(GPU0, t.h_gamma2), &gamma2)?)?;
            Some(turn_read!(reads)?)
        };
        drop(integrals);
        let pass = scope!(info, "pass");
        let (atoms, q) = (out.three_center.len() / out.passes, dims.eri.n_aux);
        let (three_center, rest_t) = out.three_center.split_at_mut(atoms);
        let (w_pq, rest_w) = out.w_pq.split_at_mut(q * q);
        let (densities, rest_d) = out.densities.split_at_mut(2 * n * n);
        let into_pass = GradientInto {
            three_center,
            w: w_pq,
            exchange: None,
        };
        let mut ends = (scratch.pinned(GPU0, t.h_d), scratch.pinned(GPU0, t.h_w));
        let (mut d, mut w) = (scratch.device(GPU0, t.d), scratch.device(GPU0, t.w));
        let fock = (
            part(&inactive, 0, m * m),
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        );
        let solution = (sets, part(casscf.vectors(), 0, r * dim), casscf.weights());
        if let Some(response) = &response {
            let ((z_o, z_c), mut body) = (response.z(), t.body.carve(scratch)?);
            let z = (part(z_o, 0, count), part(z_c, 0, r * dim), response.theta());
            match pair {
                None => body.lagrangian(
                    manager,
                    (&dims.eri, (&shared.basis, aux)),
                    held,
                    (c, m),
                    (nc, a),
                    solution,
                    &out.mix,
                    z,
                    fock,
                    (&mut out.store[..], &mut out.partner[..]),
                    (&mut d, &mut w),
                    into_pass,
                ),
                Some(pair) => body.coupling(
                    manager,
                    (&dims.eri, (&shared.basis, aux)),
                    held,
                    (c, m),
                    (nc, a),
                    solution,
                    (pair, &out.mix),
                    z,
                    fock,
                    (&mut out.store[..], &mut out.partner[..]),
                    (&mut d, &mut w),
                    into_pass,
                ),
            }?;
        } else if let Some(nevpt2) = &nevpt2 {
            let ((z_o, z_c), mut body) = (nevpt2.multipliers(), t.body.carve(scratch)?);
            if let Some(k) = nevpt2.coupling().filter(|k| k.pieces) {
                ends = passes::pieces(
                    (&mut body, manager, (&dims.eri, (&shared.basis, aux)), held),
                    (((c, m), (nc, a)), solution, fock, k),
                    ((&mut out.store[..], &mut out.partner[..]), (&mut d, &mut w)),
                    (ends, (rest_t, rest_w, rest_d)),
                )?;
            }
            body.with_adjoint(
                manager,
                (&dims.eri, (&shared.basis, aux)),
                held,
                (c, m),
                (nc, a),
                solution,
                (&out.mix, nevpt2.pairs()),
                (part(z_o, 0, count), part(z_c, 0, r * dim), nevpt2.theta()),
                fock,
                &nevpt2.adjoint(),
                (&mut out.store[..], &mut out.partner[..]),
                (&mut d, &mut w),
                into_pass,
            )?;
        } else if let Some((h_gamma, h_gamma2)) = gammas {
            gradient::build(
                manager,
                (&dims.eri, (&shared.basis, aux)),
                held,
                (scratch, t.body),
                (c, m),
                (nc, a),
                (&h_gamma, &h_gamma2, 1.0),
                part(&generalized, 0, m * m),
                (&mut out.store, &mut out.partner),
                (&mut d, &mut w),
                into_pass,
            )?;
        }
        let (h_d, _) = passes::download(held, (&d, &w), ends, densities)?;
        drop(pass);
        if let (Some(pair), Some(csf)) = (pair, t.csf) {
            let at = (casscf.vectors(), casscf.c(), (n, nc, a, dim));
            let into = (&mut scratch.device(GPU0, csf), &mut d);
            passes::csf(held, sets, (at, pair), into, h_d, &mut out.csf_matrix)?;
        }
        Ok(())
    }

    fn load(
        out: &mut CasscfDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy` and
/// `casscf_densities.npy` (the module doc's "Its files").
impl Entry for CasscfDfGradientStep {
    type Options = crate::StepTable;

    /// The step whose multipliers the pass takes, `casscf_response` or `nevpt2_response`.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        Vec::from_iter(multipliers(shared))
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfGradientOutput>> {
        df_files(config, dims)
    }
}
