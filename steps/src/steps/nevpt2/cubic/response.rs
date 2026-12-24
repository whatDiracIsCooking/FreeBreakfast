//! `nevpt2_cubic_response` (`docs/nevpt2_cubic.md`, "Steps", "The 2n+1
//! form"): b^A, the multiplier responses z^c,A and (Z, z)^A and the eight
//! parts past k = 3 of the one-root SC or PC cubic, on gpu0 under the manager's
//! lock and every GPU's.
//! The step's spec is on [`Nevpt2CubicResponseStep`]'s page.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::nevpt2::cubic_product::pc_cubic_product_pool;
use fb_mcscf::nevpt2::intermediates::Lowerings;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{adjoint_xy, derivative, df_cubic, exy, hessian_explicit, sa_terms};
use serde_json::json;

use super::tenants::layout;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubes::cube_files;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::response::{KeptTangents, Nevpt2HessianResponseStep};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod body;
pub(super) mod cartesian;
mod output;
mod parts;
mod product;
mod refusal;

pub use output::Nevpt2CubicResponseOutput;
use output::{PARTS, Report};

/// The step's record.
const RECORD: &str = "nevpt2_cubic_response.json";

/// The `nevpt2_cubic_response` step, through the multiplier responses
/// (`docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. bx, zcx and zx): on gpu0
/// under the manager's lock and every GPU's, at the CASSCF's canonical C
/// and root, along `nevpt2_hessian_response`'s coordinates and the
/// tangents it keeps under the step's request ([`KeptTangents`]),
///
/// 1. under SC the mixing refusal at the kept κ and κ_nr,
///    [`mixing_step`](fb_mcscf::nevpt2::hessian::mixing_step), as the
///    Hessian's;
/// 2. M¹, S^x and h^x from `hessian_shell`'s store, then the coordinates'
///    (h^A, τ^A, W^A), an atom at a time
///    ([`derivative::Tenants::integrals`]) taken into the coordinates by
///    [`accumulate`](fb_mcscf::nevpt2::hessian::accumulate) at Q;
/// 3. the point as `nevpt2_response` builds it, H̃ over H at the root of
///    weight 1 among it;
/// 4. the Hessian's first-order product along the kept t_A at
///    `nevpt2_response`'s z^c, partner-free
///    ([`sc_hessian_product`](fb_mcscf::nevpt2::hessian_product::sc_hessian_product),
///    under PC [`pc_hessian_product`](fb_mcscf::nevpt2::hessian_product::pc_hessian_product)
///    at `[hessian] pc_floor`, one floor for every part, over the heap
///    pool), a run of coordinates at a time, each run's N share
///    ([`n_share`](fb_mcscf::nevpt2::cubic_response::n_share::n_share));
/// 5. under SC the refusal of a coordinate that populates a perturber empty by
///    symmetry (`docs/nevpt2_cubic.md`, "Where there is no cubic"), past
///    [`POPULATED`](fb_mcscf::nevpt2::sc_hvp::POPULATED) of the
///    coordinates' largest population scale, every such coordinate named;
/// 6. Z's share at `nevpt2_response`'s (Z, z)
///    ([`z_share`](fb_mcscf::nevpt2::cubic_response::z_share::z_share)),
///    the operator along it, and b^A
///    ([`source`](fb_mcscf::nevpt2::cubic_response::source::source)),
///    E_cas's share the CP residual, zero;
/// 7. z^c,A and (Z, z)^A
///    ([`solve`](fb_mcscf::nevpt2::cubic_response::solve::solve)), the
///    gap refusal of a degenerate inactive pair first (under PC past the
///    Hessian's degenerate-pair records, each Cartesian's taken into the
///    coordinates as Σ_x Q_ix), each column's
///    unreduced residual under `[casscf] response_tolerance`;
/// 8. every first-order stack taken onto the Cartesians projected onto
///    the coordinates' span, P e_x with P = QᵀQ: a coordinates' stack s as
///    Σ_i Q_ix s_i, 𝔞^C (stage 4's product) among them, and
///    `casscf_hessian_response`'s CP columns λ^x as Σ_y P_xy λ_y, as the
///    parts' integral derivatives are the Cartesians';
/// 9. N's adjoint at the point, the contraction's walk then Φ's at z^c
///    onto it
///    ([`zc::adjoint`](fb_mcscf::nevpt2::zc::adjoint));
/// 10. the eight parts ([`one_root`](fb_mcscf::nevpt2::cubic::one_root::one_root)),
///     the cubic product along each line
///     ([`sc_cubic_product`](fb_mcscf::nevpt2::cubic_product::sc_cubic_product),
///     under PC [`pc_cubic_product`](fb_mcscf::nevpt2::cubic_product::pc_cubic_product)
///     over the pool),
///     b^A's shares Z's share's and E_cas's zero, k = 3 passed as zeros
///     and the total dropped, each part then projected by P on every
///     index.
///
/// The Hessian's refusals stand before it: its product walks the same
/// tangents, and under PC its kept floor and Schur lift are read in its
/// own steps, the lift along each t_A's CI part u; the lifts of stage
/// 10's lines are not read. Its `Output` is b^A, z^c,A and (Z, z)^A, every
/// coordinate's, and the eight parts, the cubic over the
/// coordinates' span in Cartesians (all of it under no `[hessian]
/// coordinates`; [`Nevpt2CubicResponseOutput::parts`]), on the heap, with each column's residual and products,
/// max |z^c,A| and the product's raw asymmetry.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the Hessian's tangents and the Lagrangian, so it runs after both |
/// | Host compute beside its device work | declined: each stage reads what the last computed |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's passes and the parts' skeleton span every GPU; the products and the solves are gpu0's |
/// | Lower precision | declined: fp64 alone, as the cubic it feeds |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2CubicResponseStep;

impl Step<MainBus> for Nevpt2CubicResponseStep {
    const NAME: &'static str = "nevpt2_cubic_response";
    type Output = Nevpt2CubicResponseOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        CasscfHessianResponseStep,
        Nevpt2ResponseStep,
        Nevpt2HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2CubicResponseOutput> {
        &bus.nevpt2_cubic_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`KeptTangents`] of `nevpt2_hessian_response`; its calls' least:
    /// the derivative's walk, the operator's transform, the active-space
    /// integrals, the Fock's pass, B's transform, and the parts' skeleton,
    /// CP response, explicit Hessian and E^xy.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        on.request(Nevpt2HessianResponseStep, KeptTangents(true));
        let (Ok((space, _)), Some(aux)) = (space(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
        let calls = [
            derivative::least(d, aux, (m, nc, a)),
            sa_terms::least(d, aux, m),
            EriManager::active_space_least(d, (m, a), eri.ring),
            EriManager::jk_least(d, (Some(nc + a), 1), (2, eri.ring)),
            EriManager::transform_least(d, (m, m)),
            adjoint_xy::least(d, aux, m, gpus.max(1)),
            df_cubic::response_least(d, aux, (m, nc, a), 1),
            hessian_explicit::least(d, aux, (nc, a), 1),
            exy::least(d, m),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// b^A, z^c,A, (Z, z)^A and the parts on the heap, the host work and
    /// the parts' host arrays beside them; its scratch on gpu0 (the
    /// `tenants` module's layout, the product's run of coordinates and the
    /// parts' lines the widest within `[eri] mem_per_gpu`), the parts'
    /// skeleton's and CASSCF side's on every other GPU, under PC the
    /// products' heap pool (`pc_cubic_product_pool`'s, which holds the
    /// Hessian's product's too), the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and the calls'
    /// `fits`; `InvalidConfig` with no
    /// `[eri]` and the layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2CubicResponseOutput> {
        let _lowerings = Lowerings::scope();
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space(shared)?;
        let (d, limit) = (&shared.dims.eri, shared.options::<EriStep>().mem_per_gpu);
        let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
        derivative::fits(d, aux, (m, nc, a), limit)?;
        sa_terms::fits(d, aux, m, limit)?;
        let f = functional(shared, &space);
        let (k, count, dim) = shape(&shared.config, &shared.dims);
        let t = layout(shared, (&space, &sets), (&f, k), |w| {
            shared.syevd_lwork(budget, w)
        })?;
        budget.scratch(GPU0, Kind::Device, t.point.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.point.pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (device, pinned) = t.parts.body.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let (x, q) = (3 * shared.dims.n_atom, d.n_aux);
        Ok(Nevpt2CubicResponseOutput {
            b: budget.heap(k * (count + dim + m * m)),
            zc: budget.heap(k * m * m),
            z: budget.heap(k * (count + dim)),
            parts: std::array::from_fn(|_| budget.heap(x.pow(3))),
            report: Report::default(),
            work: budget.heap(t.host_work.max(1)),
            host: cartesian::Host::new(budget, (k, x), (d.n_ao, q, m, a), (count, dim)),
            pool: HeldPool::new(match t.pc {
                Some(_) => (pc_cubic_product_pool(&f.counts))
                    .map(|len| budget.heap(len))
                    .collect(),
                None => Vec::new(),
            }),
        })
    }

    /// The class doc's stages; its scopes `integrals`, `point`, `product`,
    /// `z share`, `solve` and `parts`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls',
    /// the mixing refusal's (`Numerical`, "use PC-NEVPT2"), the product's,
    /// the symmetry-empty perturber's (`Numerical` naming every refused
    /// coordinate), Z's share's and the solve's (a degenerate inactive
    /// pair, a column past its tolerance), N's adjoint's and the parts'.
    fn compute(
        out: &mut Nevpt2CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        body::compute(out, view, held, scratch)
    }

    fn load(
        out: &mut Nevpt2CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The k coordinates, the pairs' count and the root's determinants of the
/// run's `[casscf]`, for the files' shapes before setup's space.
fn shape(config: &Config, dims: &Dims) -> (usize, usize, usize) {
    let k = (config.options::<Hessian<crate::Scf>>().coordinates.as_ref())
        .map_or(3 * dims.n_atom, Vec::len);
    let space = config.options::<CasscfStep>().space(config, dims).ok();
    let count = (space.as_ref())
        .and_then(|s| Pairs::new(dims.n_ao, s.n_core, s.n_act).ok())
        .map_or(0, |p| p.count());
    let dim = space.as_ref().map_or(0, |s| {
        let set = |e: usize| StringSet::new(s.n_act, e).map_or(0, |set| set.count());
        set(s.electrons.0) * set(s.electrons.1)
    });
    (k, count, dim)
}

/// `nevpt2_cubic_response.json`, the three arrays, each `k × rows` in C
/// order as held, and the eight parts, a cube's file each
/// ([`cube_files`]) by its name in `PARTS` (the parent module's "Its
/// files").
impl Entry for Nevpt2CubicResponseStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2CubicResponseOutput>> {
        let (k, count, dim) = shape(config, dims);
        let m2 = dims.n_ao * dims.n_ao;
        let b: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.b, |o| &mut o.b);
        let zc: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.zc, |o| &mut o.zc);
        let z: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.z, |o| &mut o.z);
        let parts: [(&str, HostArray<Nevpt2CubicResponseOutput>); 8] = [
            (
                "nevpt2_cubic_response_cas.npy",
                (|o| &o.parts[0], |o| &mut o.parts[0]),
            ),
            (
                "nevpt2_cubic_response_z_terms.npy",
                (|o| &o.parts[1], |o| &mut o.parts[1]),
            ),
            (
                "nevpt2_cubic_response_skeleton_second.npy",
                (|o| &o.parts[2], |o| &mut o.parts[2]),
            ),
            (
                "nevpt2_cubic_response_rotation.npy",
                (|o| &o.parts[3], |o| &mut o.parts[3]),
            ),
            (
                "nevpt2_cubic_response_product.npy",
                (|o| &o.parts[4], |o| &mut o.parts[4]),
            ),
            (
                "nevpt2_cubic_response_koo_rows.npy",
                (|o| &o.parts[5], |o| &mut o.parts[5]),
            ),
            (
                "nevpt2_cubic_response_multiplier_z.npy",
                (|o| &o.parts[6], |o| &mut o.parts[6]),
            ),
            (
                "nevpt2_cubic_response_multiplier_zc.npy",
                (|o| &o.parts[7], |o| &mut o.parts[7]),
            ),
        ];
        let mut files = Vec::from([
            File::record(
                RECORD,
                |out: &Nevpt2CubicResponseOutput, _| json!(out.report),
                |out: &mut Nevpt2CubicResponseOutput, _, record| {
                    out.report = read_back::<Nevpt2CubicResponseStep, _>(RECORD, record)?;
                    Ok(())
                },
            ),
            File::host(
                "nevpt2_cubic_response_b.npy",
                Vec::from([k, count + dim + m2]),
                true,
                b,
            ),
            File::host("nevpt2_cubic_response_zc.npy", Vec::from([k, m2]), true, zc),
            File::host(
                "nevpt2_cubic_response_z.npy",
                Vec::from([k, count + dim]),
                true,
                z,
            ),
        ]);
        files.extend(cube_files(dims, parts));
        files
    }

    fn lines(out: &Nevpt2CubicResponseOutput, _: &Shared) -> Vec<String> {
        let largest = |p: &[f64]| p.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let residual = largest(&out.report.residuals);
        let products: usize = out.report.products.iter().sum();
        let parts: Vec<String> = (PARTS.iter().zip(&out.parts))
            .map(|(name, p)| format!("{name} {:.3e}", largest(p)))
            .collect();
        Vec::from([
            format!(
                "{}: max |b^A| {:.3e}, max |z^c,A| {:.3e}, max |(Z, z)^A| {:.3e}; the solves' \
                 largest residual {residual:.1e} after {products} products",
                Self::NAME,
                largest(&out.b),
                out.report.max_zc,
                largest(&out.z)
            ),
            format!(
                "{}: the parts' max |T|: {}; the product's raw asymmetry {:.1e}",
                Self::NAME,
                parts.join(", "),
                out.report.asymmetry
            ),
        ])
    }
}
