//! `nevpt2_cubic_response` (`docs/nevpt2_cubic.md`, "Steps", "The 2n+1
//! form"): b^A, the multiplier responses z^c,A and (Z, z)^A and the parts
//! past k = 3 of the one-root SC or PC cubic or of a QD state's, on gpu0 under the manager's lock and every GPU's.
//! The step's spec is on [`Nevpt2CubicResponseStep`]'s page.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{adjoint_xy, derivative, df_cubic, exy, hessian_explicit, sa_terms};
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::cubic::{qd_response, response};
use fb_mrpt::nevpt2::cubic_product::{pc_cubic_product_pool, qd_pc_cubic_product_pool};
use fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product_pool;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use serde_json::json;

use super::tenants::{Bodies, layout};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::roots::CasscfCubicRootsStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubes::cube_files;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::hessian::response::{Nevpt2HessianRequest, Nevpt2HessianResponseStep};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod body;
mod dynamic;
mod output;
mod refusal;

pub use output::Nevpt2CubicResponseOutput;
use output::{Host, PARTS, QD_DYNAMIC_PARTS, QD_PARTS, Report, part_files};

/// The step's record.
const RECORD: &str = "nevpt2_cubic_response.json";

/// The `nevpt2_cubic_response` step runs through the multiplier responses
/// (`docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. bx, zcx and zx).
///
/// It runs on gpu0 under the manager's lock and every GPU's, at the CASSCF's
/// canonical C and root, along `nevpt2_hessian_response`'s coordinates and
/// the tangents it keeps under the step's request
/// ([`Nevpt2HessianRequest::kept_tangents`]),
///
/// 1. under SC the mixing refusal at the kept κ and κ_nr,
///    [`mixing_step`](fb_mrpt::nevpt2::hessian::mixing_step), as the
///    Hessian's;
/// 2. M¹, S^x and h^x from `hessian_shell`'s store;
/// 3. the point as `nevpt2_response` builds it, H̃ over H at the root of
///    weight 1 among it;
/// 4. the body at it,
///    [`response`](fb_mrpt::nevpt2::cubic::response::response): the
///    coordinates' integrals, the Hessian's first-order product along the
///    kept t_A at `nevpt2_response`'s z^c (under PC at `[hessian]
///    pc_floor`, one floor for every part, over the heap pool), b^A, z^c,A
///    and (Z, z)^A, each column's unreduced residual under `[casscf]
///    response_tolerance`, and the eight parts over the Cartesians
///    projected onto the coordinates' span, `casscf_hessian_response`'s
///    CP columns λ^x among their inputs;
///    under SC it refuses a coordinate that populates a perturber empty
///    by symmetry (`docs/nevpt2_cubic.md`, "Where there is no cubic"),
///    past [`POPULATED`](fb_mrpt::nevpt2::sc_hvp::POPULATED) of the
///    coordinates' largest population scale, every such coordinate named
///    by its Cartesian or its index in `[hessian] coordinates`.
///
/// At a QD state the body is
/// [`qd_response`](fb_mrpt::nevpt2::cubic::qd_response::qd_response()), and
/// with `[casscf] dynamic_weights_beta` it takes `casscf_cubic_roots`'
/// D_x E_s, D_xy E_s and D_xy a_r and `nevpt2_response`'s a_r, p_r and g_r
/// too (the `dynamic` module; `docs/nevpt2_cubic.md`, "Dynamic weights"),
/// refusing two converged weights that agree and one under the floor
/// before its own device work.
///
/// The Hessian's refusals stand before it: its product walks the same
/// tangents, and under PC its kept floor and Schur lift are read in its
/// own steps, the lift along each t_A's CI part u; the lifts of the
/// parts' lines are not read. Its `Output` is b^A, z^c,A and (Z, z)^A, every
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
        Option<Nevpt2EigenvectorResponseStep>,
        Option<CasscfCubicRootsStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2CubicResponseOutput> {
        &bus.nevpt2_cubic_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`Nevpt2HessianRequest::kept_tangents`] of `nevpt2_hessian_response`; its calls' least:
    /// the derivative's walk, the operator's transform, the active-space
    /// integrals, the Fock's pass, B's transform, and the parts' skeleton,
    /// CP response, explicit Hessian and E^xy.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        on.request(
            Nevpt2HessianResponseStep,
            Nevpt2HessianRequest {
                kept_tangents: true,
                coupling_pairs: false,
            },
        );
        let (Ok((space, _)), Some(aux)) = (space(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
        let calls = [
            derivative::least(d, aux, (m, nc, a)),
            sa_terms::least(d, aux, m),
            EriManager::active_space_least(d, (m, a), eri.ring),
            EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, eri.ring)),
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
    /// products' heap pool (`pc_cubic_product_pool`'s or a QD state's
    /// `qd_pc_cubic_product_pool`'s, each the Hessian's product's too), the manager's lock and every GPU's.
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
        let (k, count, rows) = shape(&shared.config, &shared.dims);
        let t = layout(shared, (&space, &sets), (&f, k), None, |w| {
            shared.syevd_lwork(budget, w)
        })?;
        budget.scratch(GPU0, Kind::Device, t.point.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.point.pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (device, pinned) = t.spans.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let (x, q) = (3 * shared.dims.n_atom, d.n_aux);
        let (r, dim) = (
            shared.options::<CasscfStep>().nroots,
            sets.0.count() * sets.1.count(),
        );
        let heap = |len| budget.heap(len);
        let (host, names, slabs): (_, &[_], Vec<usize>) = match (&t.spans, t.pc) {
            (Bodies::One(..), pc) => (
                Host::One(response::Host::new(
                    heap,
                    (k, x),
                    (d.n_ao, q, m, a),
                    (count, dim),
                )),
                &PARTS,
                pc.map_or_else(Vec::new, |_| pc_cubic_product_pool(&f.counts).collect()),
            ),
            (Bodies::Qd(..), pc) => (
                Host::Qd(qd_response::Host::new(
                    heap,
                    (k, x),
                    (d.n_ao, &f),
                    (count, r, dim),
                    dynamic(&shared.config),
                )),
                match dynamic(&shared.config) {
                    true => &QD_DYNAMIC_PARTS,
                    false => &QD_PARTS,
                },
                match pc {
                    None => qd_sc_hessian_product_pool(&f.counts, r).collect(),
                    Some(_) => qd_pc_cubic_product_pool(&f.counts, r).collect(),
                },
            ),
        };
        Ok(Nevpt2CubicResponseOutput {
            b: budget.heap(k * (rows + m * m)),
            zc: budget.heap(k * m * m),
            z: budget.heap(k * rows),
            parts: std::array::from_fn(|i| budget.heap(if i < names.len() { x.pow(3) } else { 0 })),
            names,
            report: Report::default(),
            work: budget.heap(t.spans.host_work().max(1)),
            host,
            pool: HeldPool::new(slabs.into_iter().map(heap).collect()),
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
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Whether the run's is a state average at dynamic weights.
fn dynamic(config: &Config) -> bool {
    let casscf = config.options::<CasscfStep>();
    casscf.nroots > 1 && casscf.dynamic_weights_beta.is_some()
}

/// The k coordinates, the pairs' count and the (Z, z) rows, the count,
/// every root's determinants and the pairs of roots, of the run's
/// `[casscf]`, for the files' shapes before setup's space.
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
    let r = config.options::<CasscfStep>().nroots;
    (k, count, count + r * dim + r * (r - 1) / 2)
}

/// `nevpt2_cubic_response.json`, the three arrays, each `k × rows` in C
/// order as held, and the parts, a cube's file each
/// ([`cube_files`]) by its name in `PARTS`, `QD_PARTS` or `QD_DYNAMIC_PARTS` (the parent module's "Its
/// files").
impl Entry for Nevpt2CubicResponseStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2CubicResponseOutput>> {
        let (k, _, rows) = shape(config, dims);
        let m2 = dims.n_ao * dims.n_ao;
        let b: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.b, |o| &mut o.b);
        let zc: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.zc, |o| &mut o.zc);
        let z: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.z, |o| &mut o.z);
        let mut files = Vec::from([
            File::record(
                RECORD,
                |out: &Nevpt2CubicResponseOutput, _| json!(out.report),
                |out: &mut Nevpt2CubicResponseOutput, _, record| {
                    out.report = read_back::<Self, _>(RECORD, record)?;
                    Ok(())
                },
            ),
            File::host(
                "nevpt2_cubic_response_b.npy",
                Vec::from([k, rows + m2]),
                true,
                b,
            ),
            File::host("nevpt2_cubic_response_zc.npy", Vec::from([k, m2]), true, zc),
            File::host("nevpt2_cubic_response_z.npy", Vec::from([k, rows]), true, z),
        ]);
        let quasi = config.options::<CasscfStep>().nroots > 1;
        files.extend(cube_files(dims, part_files((quasi, dynamic(config)))));
        files
    }

    fn lines(out: &Nevpt2CubicResponseOutput, _: &Shared) -> Vec<String> {
        let residual = max_abs(&out.report.residuals);
        let products: usize = out.report.products.iter().sum();
        let parts: Vec<String> = (out.parts())
            .map(|(name, p)| format!("{name} {:.3e}", max_abs(p)))
            .collect();
        Vec::from([
            format!(
                "{}: max |b^A| {:.3e}, max |z^c,A| {:.3e}, max |(Z, z)^A| {:.3e}; the solves' \
                 largest residual {residual:.1e} after {products} products",
                Self::NAME,
                max_abs(&out.b),
                out.report.max_zc,
                max_abs(&out.z)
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
