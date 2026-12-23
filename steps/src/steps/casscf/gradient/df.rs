//! `DfGradient<Casscf>`, the CASSCF's `df_gradient`, an impl of its own
//! (`docs/casscf_gradient.md`, "Steps"): at the CASSCF's solution, the
//! active-space integrals, the root's RDMs and its generalized Fock on
//! gpu0, then [`fb_mcscf::gradient::build`]'s D, W, store, pairs and one
//! [`EriManager::gradient_stores`] pass; of a state average's root,
//! [`fb_mcscf::gradient::Tenants::lagrangian`]'s at `casscf_response`'s
//! multipliers and the root's one-hot mix in their place (v = e_I + u with
//! dynamic weights, "Dynamic weights"), the store `n_occ × n_mo`; beside
//! `[nevpt2]` `nevpt2_response`'s, of a QD state at its ρ, ζ and Θ, of a
//! QD coupling at h_PQ's (its `Coupling::h_pq`), with `[gradient]` beside
//! the coupling the state's pass first and the coupling's after it; of a CASSCF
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
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::GradientInto;
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::{Casscf, Method};
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::{DfGradient, DfGradientOutput};
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

use super::coupling::pair;
use super::files::{df_files, root, roots};
use super::passes;
use super::response::CasscfResponseStep;
use super::tenants::{df_least, extra, layout, multipliers, pass_store_len, space_of};
use crate::steps::nevpt2::response::{Nevpt2ResponseStep, solves_state};

/// The CASSCF's `df_gradient`: all-GPU under the manager's lock and every
/// GPU's, reading the manager, H and the CASSCF's solution, and the
/// multipliers of `casscf_response` or `nevpt2_response`, each an optional
/// read it asks for.
impl Step<MainBus> for DfGradient<Casscf> {
    const NAME: &'static str = "df_gradient";
    type Output = DfGradientOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
        Option<CasscfResponseStep>,
        Option<Nevpt2ResponseStep>,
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
    /// naming the key; the store and its partner past the host cap; and
    /// `[gradient] roots`, naming it: one pass a state is not built.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        crate::steps::gradient::refuse_roots(&shared.config, Self::NAME)?;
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
        Ok(DfGradientOutput {
            three_center: budget.heap(3 * dims.n_atom * passes),
            w: budget.heap(q * q * passes),
            exchange: None,
            store: budget.heap(len),
            partner: budget.heap(len),
            len,
            d: budget.heap(0),
            d_rel: budget.heap(0),
            barred: None,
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
    #[allow(
        clippy::too_many_lines,
        reason = "the solution's pieces, then the pass"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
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
        let t = layout(dims, &space, &sets, (r, pair.is_some(), extra(shared)))?;
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let dim = sets.0.count() * sets.1.count();
        let (root, count) = (root(&shared.config), Pairs::new(m, nc, a)?.count());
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
        // Root I's one-hot mix, a coupling's u (zero at fixed weights), v, or ρ.
        out.mix.fill(0.0);
        // Of a NEVPT2 coupling alone h_PQ's, else the state's.
        let state = solves_state(&shared.config);
        let rho = (nevpt2.as_ref()).map(|o| match o.coupling().filter(|_| !state) {
            Some(k) => &k.h_pq.mix[..],
            None => o.mix(0),
        });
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
        let (w_pq, rest_w) = out.w.split_at_mut(q * q);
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
            part(&ppaa, 0, m * m * a * a),
            part(&papa, 0, m * m * a * a),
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
            let mut body = t.body.carve(scratch)?;
            let at = (&dims.eri, (&shared.basis, aux));
            // A coupling's passes past the first block: beside the state's
            // h_PQ's first, then the pieces'.
            if let Some(k) = nevpt2.coupling() {
                let (mut rest_t, mut rest_w, mut rest_d) = (rest_t, rest_w, rest_d);
                if state {
                    let h = &k.h_pq;
                    let (t_pq, t_rest) = rest_t.split_at_mut(atoms);
                    let (w_pq, w_rest) = rest_w.split_at_mut(q * q);
                    let (d_pq, d_rest) = rest_d.split_at_mut(2 * n * n);
                    body.with_adjoint(
                        manager,
                        at,
                        held,
                        (c, m),
                        (nc, a),
                        solution,
                        (&h.mix, Some(&h.pairs[..])),
                        (part(&h.z_o, 0, count), part(&h.z_c, 0, r * dim), &h.theta),
                        fock,
                        &h.adjoint(),
                        (&mut out.store[..], &mut out.partner[..]),
                        (&mut d, &mut w),
                        GradientInto {
                            three_center: t_pq,
                            w: w_pq,
                            exchange: None,
                        },
                    )?;
                    ends = passes::download(held, (&d, &w), ends, d_pq)?;
                    (rest_t, rest_w, rest_d) = (t_rest, w_rest, d_rest);
                }
                if k.pieces {
                    ends = passes::pieces(
                        (&mut body, manager, at, held),
                        (((c, m), (nc, a)), solution, fock, k),
                        ((&mut out.store[..], &mut out.partner[..]), (&mut d, &mut w)),
                        (ends, (rest_t, rest_w, rest_d)),
                    )?;
                }
            }
            // The first block's: of a coupling alone h_PQ's, else the state's.
            let (z_o, z_c, pairs, theta, adjoint) = match nevpt2.coupling().filter(|_| !state) {
                Some(k) => {
                    let h = &k.h_pq;
                    let z = (&h.z_o, &h.z_c);
                    (z.0, z.1, Some(&h.pairs[..]), &h.theta[..], h.adjoint())
                }
                None => {
                    let (z_o, z_c) = nevpt2.multipliers();
                    let (pairs, theta) = (nevpt2.pairs(0), nevpt2.theta(0));
                    (z_o, z_c, pairs, theta, nevpt2.adjoint(0))
                }
            };
            body.with_adjoint(
                manager,
                (&dims.eri, (&shared.basis, aux)),
                held,
                (c, m),
                (nc, a),
                solution,
                (&out.mix, pairs),
                (part(z_o, 0, count), part(z_c, 0, r * dim), theta),
                fock,
                &adjoint,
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
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy` and
/// `casscf_densities.npy` (the module doc's "Its files").
impl Entry for DfGradient<Casscf> {
    type Options = crate::StepTable;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    /// The step whose multipliers the pass takes, `casscf_response` or `nevpt2_response`.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        Vec::from_iter(multipliers(shared))
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<DfGradientOutput>> {
        df_files(config, dims)
    }
}
