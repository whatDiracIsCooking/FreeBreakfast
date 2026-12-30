//! `nevpt2_hessian_response` (`docs/nevpt2_hessian.md`, "Steps"): every
//! NEVPT2 part of the one-root SC or PC Hessian but the skeleton, on gpu0 under
//! the manager's lock and every GPU's. The step's spec is on
//! [`Nevpt2HessianResponseStep`]'s page.

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms};
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_pool, qd_pc_uniform_hessian_product_pool, qd_sc_hessian_product_pool,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use serde_json::json;

use super::coordinates::coordinates;
use super::eigenvector::Nevpt2EigenvectorResponseStep;
pub use super::files::Nevpt2HessianResponseOutput;
use super::files::{PARTS, Report};
pub use super::request::Nevpt2HessianRequest;
use super::skeleton::Nevpt2HessianSkeletonStep;
use super::tenants::layout;
use super::{body, hab, pairs_dw, qd_pairs, request, rho_zeta, z_terms};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `nevpt2_hessian_response` step runs on gpu0 under the manager's lock
/// and every GPU's (`docs/nevpt2_hessian.md`, "Steps", "The single-state
/// assembly").
///
/// It runs at the CASSCF's canonical C and root and
/// `casscf_hessian_response`'s CP columns λ^x (the Cartesians', the field's
/// three past them left),
///
/// 1. the point as `nevpt2_response` builds it: h and B over every
///    orbital, the active-space integrals, γ and Γ and the Fock matrices;
///    M¹, S^x and h^x from `hessian_shell`'s store;
/// 2. t_i in the coordinates (the parent module's "The coordinates"), a
///    run of atoms at a time: [`derivative::Tenants::integrals`]' (h^x,
///    τ^x, W^x), then
///    [`tangents`](fb_mrpt::nevpt2::hessian_tangents::tangents) at λ^x,
///    into the Cartesian ḣ, Ḃ and κ of the run, which
///    [`accumulate`](fb_mrpt::nevpt2::hessian::accumulate) takes into the
///    coordinates' stacks; ċ and κ_nr from the CP columns in the
///    coordinates; under PC the tangents take its degenerate-pair rule,
///    each pair it records left unrotated;
/// 3. under SC the mixing refusal,
///    [`mixing_step`](fb_mrpt::nevpt2::hessian::mixing_step) at the
///    CASSCF's canonical orbital energies (f's core and virtual blocks are
///    the CASSCF's at one root); PC, invariant to an inactive rotation,
///    has none;
/// 4. Σ ⟨t_A, HVP t_B⟩ at `nevpt2_response`'s z^c: under SC with its
///    partnered pairs,
///    [`sc_product_terms`](fb_mrpt::nevpt2::hessian::sc_product_terms);
///    under PC every coordinate's
///    [`pc_hessian_product`](fb_mrpt::nevpt2::hessian_product::pc_hessian_product)
///    at `[hessian] pc_floor`, no partners, paired with the stacks by
///    three gemms, and each class's kept eigenvalue and smallest lift
///    step reported, every coordinate and class whose lift step is under
///    1e-3 bohr refused in one error (a class kept under 1e-10 is
///    `nevpt2_response`'s to refuse, before its Lagrangian); then the recorded pairs' own terms,
///    [`degenerate_terms`](fb_mrpt::nevpt2::hessian::degenerate_terms),
///    each read by the product at z = 0 in bases turned within the pairs,
///    with the pairs and the largest shift of E_corr in a turned basis
///    reported;
/// 5. τκ, κκ and the κ_oo rows,
///    [`rotation_terms`](fb_mrpt::nevpt2::hessian::rotation_terms) at its
///    adjoint (h̄, Λ);
/// 6. the Z terms at its (Z, z) (`docs/nevpt2_hessian.md`, "The Z terms"):
///    the operator at Z of one root of weight 1, I^x Z by
///    [`sa_terms::Tenants::lxl`] with no right-hand side, against λ^y in
///    both orders; Λᵀ (Z·∂²g) Λ by its action; and L_AB by
///    [`sa_terms::Tenants::lxy`] at the point.
///
/// **A QD state** (`docs/nevpt2_hessian.md`, "The QD Hessian")
/// takes every root of the average at its weights: γ, Γ and f at the
/// average's RDMs; stage 2 by
/// [`qd_tangents`](fb_mrpt::nevpt2::hessian_tangents::qd_tangents) at the
/// CP columns' ξ and Θ, κ_oo at f^SA and θ every pair's, ċ_r the run's,
/// taken into the coordinates as ḣ is; stage 3 at the CASSCF's canonical
/// orbital energies, f^SA's; stage 4 by
/// [`qd_sc_hessian_product`](fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product)
/// at W = R_P R_Pᵀ, R_P `nevpt2_eigenvector_response`'s H_eff eigenvector,
/// paired with the stacks by three gemms, every pair of coordinates both
/// breaking a ket's symmetry taken again as each other's partners; stage 6
/// at (Z, {z_r}, Θ) with every pair's rotation a parameter
/// ([`Rotations::Every`](fb_mcscf::third_derivative::Rotations::Every)), x
/// every pair's θ, and no L_AB (`z_lxy` zero: `DfHessian<Casscf>` folds it
/// into E_ρ's explicit pass); then ζ's three shares, the
/// skeleton and mixed ones `DfHessian<Casscf>`'s, the mixed against x in
/// both orders, and the xx share over the same columns
/// ([`zeta_terms::xx`](fb_mcscf::zeta_terms::xx)) at ζ's folded
/// transition RDMs, half the difference of the polarized roots' averaged
/// RDMs, max |θ| reported; and E_ρ's L_Ax and L_xx
/// ([`hessian_share::share`](fb_mrpt::nevpt2::hessian_share::share)
/// over H̃ at ρ's RDMs and Fock, one column at a time), the right-hand
/// side at ρ `DfHessian<Casscf>`'s, x the CP columns with every pair's θ.
///
/// **At dynamic weights** (`docs/nevpt2_hessian.md`, "Dynamic weights")
/// a QD state's roots are at the CASSCF's converged weights; each
/// root's dE_s/dx is `DfHessian<Casscf>`'s E_s^(x) + V_nn^x plus
/// `casscf_hessian_response`'s g_s·λ^x, and ẇ^x = W′ dE/dx
/// ([`weight_tangents`](fb_mrpt::nevpt2::hessian_tangents::weight_tangents),
/// a weight under 1e-6 refused naming β) is a slot of t_x: stage 2's κ_oo
/// takes it and stage 4's product its coordinates' (each partner its
/// coordinate's), answering with ṗ; E_ρ's L_xx is Σ_s v_s of each root's
/// one-hot piece at the mix v, its L_Ax v's right-hand side; and past the
/// rest H′ and H″ in the coordinates,
/// [`dynamic_first`](fb_mrpt::nevpt2::hessian::dynamic_first) from ẇ,
/// `casscf_hessian_response`'s D_x a_r and ṗ (a partnered pair's element
/// at its partnered ṗ), and
/// [`dynamic_second`](fb_mrpt::nevpt2::hessian::dynamic_second) at
/// `nevpt2_response`'s a + p.
///
/// Stages 3 to 5 and H′ and H″ are along the coordinates, and their parts
/// come back to Cartesians as Qᵀ P Q (with fewer than 3 n_atom rows, in the
/// rows' span). Its `Output` is the thirteen parts
/// by name, `3 n_atom × 3 n_atom` each in Cartesians (a QD state's three,
/// `cp`, `root_hessian` and `zeta`, zero at one root, and the two
/// corrections zero at fixed weights), and the report, whose coordinates
/// are Q's rows.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the CP columns and the Lagrangian, so it runs after both |
/// | Host compute beside its device work | declined: the host work is the pairing of the columns, each reading what was just computed |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's passes span every GPU; the products are gpu0's (`docs/nevpt2_hessian.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the Hessian it feeds |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2HessianResponseStep;

impl Step<MainBus> for Nevpt2HessianResponseStep {
    const NAME: &'static str = "nevpt2_hessian_response";
    type Output = Nevpt2HessianResponseOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        Nevpt2ResponseStep,
        DfHessian<Casscf>,
        CasscfHessianResponseStep,
        Option<Nevpt2EigenvectorResponseStep>,
        Option<Nevpt2HessianSkeletonStep>,
    );
    type Request = Nevpt2HessianRequest;

    fn slot(bus: &MainBus) -> &Slot<Nevpt2HessianResponseOutput> {
        &bus.nevpt2_hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least: the derivative's walk, `sa_terms`' operator, the
    /// connection's transform, the rotated explicit pass, the active-space
    /// integrals, the Fock's pass and B's transform; under
    /// [`Nevpt2HessianRequest::coupling_pairs`] the eigenvector response's
    /// pairs kept.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        request::demands(shared, on);
        let (Ok((space, _)), Some(aux)) = (space(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
        let calls = [
            derivative::least(d, aux, (m, nc, a)),
            sa_terms::least(d, aux, m),
            exy::least(d, m),
            hessian_explicit::rotated_least(d, aux, (m, nc, a), gpus.max(1)),
            EriManager::active_space_least(d, (m, a), eri.ring),
            EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, eri.ring)),
            EriManager::transform_least(d, (m, m)),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// The parts on the heap; its scratch on gpu0 (the `tenants` module's
    /// layout, the product's batch at
    /// [`directions`](Nevpt2HessianResponseOutput::directions), SC's
    /// partners two sets of it, PC's every product and their pairing, and
    /// the rotation terms' four `k n_mo²` stacks), the explicit pass's on
    /// every other GPU, the manager's lock and every GPU's; under PC, the
    /// product's base walks' U, V, M and M_Δ on the heap, a slab each
    /// (`pc_hessian_product_pool`'s at the roots, one or a QD state's;
    /// under the uniform perturber space `qd_pc_uniform_hessian_product_pool`'s);
    /// under SC-QD, the pair walks' rows, a slab each
    /// (`qd_sc_hessian_product_pool`'s at the QD state's roots); under
    /// [`Nevpt2HessianRequest::kept_tangents`] the kept stacks and Q on the
    /// heap, and under its `coupling_pairs` each pair's Z terms.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent, where not one direction of the product (under SC and its
    /// partner) fit
    /// `[eri] mem_per_gpu` (unset, `DEFAULT_MEM_PER_GPU`), and the calls'
    /// `fits` (a basis past the derivative kernels, a set `[eri]
    /// mem_per_gpu` under a call's least), and under its
    /// `coupling_pairs` beside no QD `[nevpt2]`; `InvalidConfig` with no `[eri]` and the
    /// layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2HessianResponseOutput> {
        let _lowerings = Lowerings::scope();
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space(shared)?;
        let (d, limit) = (&shared.dims.eri, shared.options::<EriStep>().mem_per_gpu);
        let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
        derivative::fits(d, aux, (m, nc, a), limit)?;
        sa_terms::fits(d, aux, m, limit)?;
        exy::fits(d, m, limit)?;
        hessian_explicit::fits(d, aux, (nc, a), budget.gpus(), limit)?;
        let f = functional(shared, &space);
        let t = layout(shared, &space, &sets, &f, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (device, pinned) = t.explicit.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        let roots = t.qd.as_ref().map_or(1, |q| q.weights.len());
        let lens: Vec<usize> = match (&t.pc, &t.qd) {
            (Some(pc), _) if pc.uniform => {
                qd_pc_uniform_hessian_product_pool(&f.counts, roots).collect()
            }
            (Some(_), _) => pc_hessian_product_pool(&f.counts, roots).collect(),
            (None, Some(_)) => qd_sc_hessian_product_pool(&f.counts, roots).collect(),
            (None, None) => Vec::new(),
        };
        let slabs = lens.into_iter().map(|len| budget.heap(len)).collect();
        let kept = budget.request::<Self::Request>().kept_tangents.then(|| {
            let (k, rd) = (
                coordinates(shared)?.0.k(),
                roots * sets.0.count() * sets.1.count(),
            );
            let column = [m * m, d.n_aux * m * m, rd, m * m, m * m];
            Ok((column.map(|l| budget.heap(k * l)), budget.heap(k * x)))
        });
        Ok(Nevpt2HessianResponseOutput {
            parts: budget.heap(PARTS.len() * x * x),
            report: Report::default(),
            directions: t.directions,
            pool: HeldPool::new(slabs),
            kept: kept.transpose()?,
            degenerate: Vec::new(),
            z_pairs: z_terms::pairs(shared, budget)?,
            rho_pairs: request::pairs(shared, budget, rho_zeta::PARTS),
            product_pairs: request::pairs(shared, budget, qd_pairs::BLOCKS),
            couplings: request::pairs(shared, budget, 1),
            dynamic: pairs_dw::budget(shared, budget)?,
        })
    }

    /// The class doc's stages; its scopes `point`, `tangents`, `product`,
    /// `rotation terms` and `z terms`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', the
    /// coordinates' (`InvalidConfig` for rows not orthonormal), the
    /// tangents' (`Numerical` for a degenerate inactive pair SC refuses),
    /// a PC-QD state's degenerate pair at dynamic weights (`Unsupported`,
    /// not built), the mixing refusal's
    /// (`Numerical`, "use PC-NEVPT2"), and the product's (SC's
    /// `Numerical` naming every refused pair; PC's as `pc_hessian_product`
    /// raises them, a pole `Numerical` unchanged, and a Schur lift within
    /// 1e-3 bohr, `Numerical` naming every coordinate, class and t*).
    fn compute(
        out: &mut Nevpt2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        body::compute(out, view, held, scratch)?;
        hab::couplings(out, view)
    }

    /// # Errors
    /// `Unsupported` under [`Nevpt2HessianRequest::kept_tangents`], whose
    /// stacks are in no file;
    /// a file's.
    fn load(
        out: &mut Nevpt2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        if out.kept.is_some() {
            return Err(Error::unsupported(format!(
                "{}: its tangents' stacks, which the NEVPT2 cubic reads, are in no file; run it",
                Self::NAME
            )));
        }
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nevpt2_hessian_response.json` and `nevpt2_hessian_parts.npy` (the
/// parent module's "Its files").
impl Entry for Nevpt2HessianResponseStep {
    type Options = crate::StepTable;

    /// A QD state's `nevpt2_eigenvector_response`, whose H_eff eigenvector
    /// R_P gives the product's W = R_P R_Pᵀ.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        let qd = shared.options::<crate::Nevpt2Step>().quasi_degenerate;
        Vec::from_iter(qd.then_some(Nevpt2EigenvectorResponseStep::NAME))
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2HessianResponseOutput>> {
        let r = config.options::<CasscfStep>().nroots;
        (response_files(dims).into_iter())
            .chain(request::files(dims, r))
            .chain(pairs_dw::files(config, dims))
            .collect()
    }

    fn lines(out: &Nevpt2HessianResponseOutput, _: &Shared) -> Vec<String> {
        let r = &out.report;
        let parts: Vec<String> = (out.parts())
            .map(|(name, p)| format!("{name} {:.3e}", max_abs(p)))
            .collect();
        let rounding: Vec<String> = (r.rounding.iter().flatten())
            .map(|r| format!("root {} {} {:.1e}", r.root, r.class, r.rho))
            .collect();
        Vec::from([format!(
            "{}: max |part| {}; max |κ_oo| {:.3e}, t_mix {:?} bohr, {} partnered pairs, defect \
             {:.1e}, ρ_t [{}]; the product {} directions a chunk",
            Self::NAME,
            parts.join(", "),
            r.max_kappa_oo,
            r.mix_step,
            r.pairs,
            r.defect,
            rounding.join(", "),
            out.directions
        )])
    }
}

/// `nevpt2_hessian_response.json`'s name.
const RESPONSE_RECORD: &str = "nevpt2_hessian_response.json";

/// `nevpt2_hessian_response.json` and `nevpt2_hessian_parts.npy`, the
/// parts `13 × 3 n_atom × 3 n_atom` in C order.
pub(super) fn response_files(dims: &Dims) -> Vec<File<Nevpt2HessianResponseOutput>> {
    let x = 3 * dims.n_atom;
    let parts: HostArray<Nevpt2HessianResponseOutput> = (|o| &o.parts, |o| &mut o.parts);
    Vec::from([
        File::record(
            RESPONSE_RECORD,
            |out: &Nevpt2HessianResponseOutput, _| json!(out.report),
            |out: &mut Nevpt2HessianResponseOutput, _, record| {
                out.report = read_back::<Nevpt2HessianResponseStep, _>(RESPONSE_RECORD, record)?;
                Ok(())
            },
        ),
        File::host(
            "nevpt2_hessian_parts.npy",
            Vec::from([PARTS.len(), x, x]),
            true,
            parts,
        ),
    ])
}
