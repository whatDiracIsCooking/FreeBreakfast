//! `casscf_df_hessian` (`docs/casscf_hessian.md`, "Steps"): at the
//! CASSCF's solution, the active-space integrals, the root's RDMs and its
//! Fock matrices on gpu0, then [`derivative`]'s walk over the atoms a run
//! at a time, [`hessian_explicit`]'s pass and cross terms and [`exy`]'s
//! connection terms, under the manager's lock and every GPU's.
//!
//! [`derivative`]: fb_mcscf::derivative
//! [`hessian_explicit`]: fb_mcscf::hessian_explicit
//! [`exy`]: fb_mcscf::exy

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::orbital_pairs::Pairs;

use super::tenants::{atoms, core_first, hessian_least, layout};
use super::{CasscfDfHessianOutput, TERMS, hessian_files};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::{pass_store_len, space_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `casscf_df_hessian` step: all-GPU under the manager's lock and
/// every GPU's, reading the manager and the metric, H, the CASSCF's
/// solution and `hessian_shell`'s first derivatives, which bring it into
/// the plan before this step.
///
/// The derivative's walk takes the widest run of atoms whose derivative
/// J/K the ERI buffer holds at `[eri] mem_per_gpu` (its default unset),
/// one atom at the least; two runs give the stacks and the pieces one run
/// of both gives, but for the J/K's summation order. The step demands
/// every call's least of the `eri` step, so `--budget-only` refuses a
/// `[eri] mem_per_gpu` under it, naming the key, before the SCF runs.
#[derive(Clone, Copy)]
pub struct CasscfDfHessianStep;

impl Step<MainBus> for CasscfDfHessianStep {
    const NAME: &'static str = "casscf_df_hessian";
    type Output = CasscfDfHessianOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfDfHessianOutput> {
        &bus.casscf_df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer, the `tenants` module's.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let Some((device, pinned)) = hessian_least(shared, gpus) {
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap the pieces, W_PQ, D and W, the stacks, the store and
    /// its partner. Its scratch on gpu0 (the `tenants` module's layout),
    /// the explicit pass's resident scratch on every other GPU
    /// ([`hessian_explicit::Spans::others`]), and the files' staging; the
    /// manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first, and for
    /// a `[casscf]` of more than one root: a state average's root is not
    /// built. `InvalidConfig` with no `[eri]`, and `[casscf]`'s refusals.
    /// `Unsupported`: [`derivative::fits`]', [`hessian_explicit::fits`]'
    /// and [`exy::fits`]' (a basis past the derivative kernels and a set
    /// `[eri] mem_per_gpu` under a call's least, naming the key); the
    /// store and its partner past the host cap.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfDfHessianOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let roots = shared.options::<CasscfStep>().nroots;
        if roots != 1 {
            return Err(Error::unsupported(format!(
                "the {} step: [casscf] nroots = {roots}: a state average's root has no \
                 Hessian yet, only a single root's",
                Self::NAME
            )));
        }
        let dims = &shared.dims;
        let (n, q, n3) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        let (nc, a) = (space.n_core, space.n_act);
        let limit = shared.options::<EriStep>().mem_per_gpu;
        derivative::fits(&dims.eri, aux, (n, nc, a), limit)?;
        hessian_explicit::fits(&dims.eri, aux, (nc, a), budget.gpus(), limit)?;
        exy::fits(&dims.eri, n, limit)?;
        let len = pass_store_len(shared, aux, nc + a, budget.gpus())?;
        let most = atoms(shared);
        let t = layout(dims, &space, &sets, most)?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        let (device, pinned) = t.explicit.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let count = Pairs::new(n, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        Ok(CasscfDfHessianOutput {
            terms: budget.heap(TERMS.len() * n3 * n3),
            w_pq: budget.heap(q * q),
            densities: budget.heap(2 * n * n),
            fock: budget.heap(n3 * n * n),
            rhs_orbital: budget.heap(n3 * count),
            rhs_ci: budget.heap(n3 * dim),
            hamiltonian: budget.heap(n3),
            store: budget.heap(len),
            partner: budget.heap(len),
            atoms: most,
            sets,
        })
    }

    /// At the CASSCF's canonical C and its root's CI vector: the
    /// active-space integrals, γ and Γ ([`rdm::rdm12`]) and the Fock
    /// matrices ([`fock::build`]), γ and Γ read to the host; M¹ and S^x
    /// from `hessian_shell`'s store (built here past its host cap); then
    /// [`derivative::Tenants::run`] a run of atoms at a time, h^x a run's,
    /// into the stacks; [`hessian_explicit::Tenants::build`] at ω = 1; and
    /// [`exy::Tenants::build`] at the stacks' F^\[x\]. Its scopes
    /// `integrals`, `derivative`, `explicit` and `connection`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, and the manager calls'.
    #[allow(
        clippy::too_many_lines,
        reason = "the solution's pieces, then the three calls"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn compute(
        out: &mut CasscfDfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let (dims, basis) = (&shared.dims, &shared.basis);
        let (space, _) = space_of(shared)?;
        let t = layout(dims, &space, &out.sets, out.atoms)?;
        let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
        let (m, n2, n_atom) = (n, n * n, dims.n_atom);
        let dim = out.sets.0.count() * out.sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n2), part(casscf.c(), 0, n * m));
        let roots = part(casscf.vectors(), 0, dim);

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
            basis,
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
        let weights = [1.0];
        rdm::rdm12(
            held.gpu(GPU0),
            sets,
            CiLayout::Full,
            &weights,
            &roots,
            &mut gamma,
            &mut gamma2,
            &mut scratch.device(GPU0, t.rdm),
        )?;
        let [inactive, active, generalized, g_packed] =
            t.matrices.map(|span| scratch.device(GPU0, span));
        let (mut inactive, mut active, mut generalized, mut g_packed) =
            (inactive, active, generalized, g_packed);
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        fock::build(
            manager,
            (&dims.eri, basis),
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
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(scratch.pinned(GPU0, t.h_gamma), &gamma)?
            .join(on.download(scratch.pinned(GPU0, t.h_gamma2), &gamma2)?)?;
        let (h_gamma, h_gamma2) = turn_read!(reads)?;
        // M¹ and every coordinate's S^x: hessian_shell's store, or built
        // here past its host cap, where it holds M¹ alone.
        let store = view.read(HessianShellStep);
        let layout = store.layout();
        let charges = (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule));
        let pool = shared.host_pool();
        let (mut h_m1, mut h_sx) = (scratch.pinned(GPU0, t.h_m1), scratch.pinned(GPU0, t.h_sx));
        pool.install(|| {
            metric_first_gather(aux, store.metric_first(), &mut h_m1);
            match &charges {
                Some(_) => overlap_derivative_into(basis, 0..n_atom, &mut h_sx),
                None => layout.gather_invariant(store.overlap_first(), 0..n_atom, &mut h_sx),
            }
        });
        let mut m1 = scratch.device(GPU0, t.m1);
        drop(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?);
        drop(integrals);

        let walk = scope!(info, "derivative");
        let point = Point {
            c,
            h,
            fock: &matrices,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            roots,
            weights: &weights,
        };
        let (mut h_hx, mut h_vx) = (scratch.pinned(GPU0, t.h_hx), scratch.pinned(GPU0, t.h_vx));
        let mut sigma = t.sigma.carve(scratch, GPU0);
        let mut run = t.derivative.carve(scratch);
        for first in (0..n_atom).step_by(out.atoms) {
            let atoms = first..(first + out.atoms).min(n_atom);
            let (x0, x1) = (3 * atoms.start, 3 * atoms.end);
            let (hx, vx) = (&mut h_hx[..(x1 - x0) * n2], &mut h_vx[..(x1 - x0) * n2]);
            pool.install(|| core_first(shared, (&store, charges.as_deref()), &atoms, (hx, vx)));
            run.run(
                manager,
                (&dims.eri, (basis, aux)),
                held,
                (&mut sigma, sets),
                atoms,
                (&h_sx[x0 * n2..x1 * n2], hx),
                part(&m1, 0, 3 * q * q),
                &point,
                &mut Stacks {
                    fock: &mut out.fock[x0 * m * m..x1 * m * m],
                    rhs_orbital: &mut out.rhs_orbital[x0 * count..x1 * count],
                    rhs_ci: &mut out.rhs_ci[x0 * dim..x1 * dim],
                    rhs_theta: &mut [],
                    hamiltonian: &mut out.hamiltonian[x0..x1],
                },
            )?;
        }
        drop(walk);

        let explicit = scope!(info, "explicit");
        let x2 = 9 * n_atom * n_atom;
        let mut terms = out.terms.chunks_exact_mut(x2);
        let mut piece = || terms.next().unwrap_or_default();
        let (three_center, cross_coulomb, cross_exchange, cross_active) =
            (piece(), piece(), piece(), piece());
        let rdms = (&h_gamma[..], &h_gamma2[..], 1.0);
        t.explicit.carve(scratch).build(
            manager,
            (&dims.eri, (basis, aux)),
            held,
            (c, m),
            (nc, a),
            rdms,
            (
                part(&metric.gpus()[GPU0], 0, q * q),
                part(&m1, 0, 3 * q * q),
            ),
            (&mut out.store, &mut out.partner),
            Pieces {
                three_center,
                cross_coulomb,
                cross_exchange,
                cross_active,
                w: &mut out.w_pq,
            },
        )?;
        drop(explicit);

        let _connection = scope!(info, "connection");
        let (density, weight) = out.densities.split_at_mut(n2);
        let (second, fock_term, twice) = (piece(), piece(), piece());
        t.connection.carve(scratch).build(
            manager,
            (&dims.eri, basis),
            held,
            (c, m),
            (nc, a),
            rdms,
            h,
            (&h_sx, &out.fock),
            Connection {
                second,
                fock: fock_term,
                twice,
                density,
                weight,
            },
        )
    }

    fn load(
        out: &mut CasscfDfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfDfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The module doc's "Its files", and the run's width and the pieces'
/// largest element.
impl Entry for CasscfDfHessianStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfHessianOutput>> {
        hessian_files(config, dims)
    }

    fn lines(out: &CasscfDfHessianOutput, shared: &Shared) -> Vec<String> {
        let largest =
            (out.terms().flat_map(|(_, t)| t.iter())).fold(0.0_f64, |l, x| l.max(x.abs()));
        Vec::from([format!(
            "{}: the derivative in runs of {} of the {} atoms; max |E_xy device piece| = \
             {largest:.6e} hartree/bohr²",
            Self::NAME,
            out.atoms,
            shared.dims.n_atom
        )])
    }
}
