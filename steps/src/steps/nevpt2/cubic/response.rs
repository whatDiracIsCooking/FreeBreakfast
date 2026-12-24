//! `nevpt2_cubic_response` (`docs/nevpt2_cubic.md`, "Steps", "The 2n+1
//! form"): b^A and the multiplier responses z^c,A and (Z, z)^A of the
//! one-root SC cubic, on gpu0 under the manager's lock and every GPU's.
//! The step's spec is on [`Nevpt2CubicResponseStep`]'s page.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::nevpt2::intermediates::Lowerings;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{derivative, sa_terms};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::tenants::layout;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::nevpt2::hessian::response::{KeptTangents, Nevpt2HessianResponseStep};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};
use crate::{Contraction, Nevpt2Step};

mod body;

/// The step's record.
const RECORD: &str = "nevpt2_cubic_response.json";

/// The `nevpt2_cubic_response` step, through the multiplier responses
/// (`docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. bx, zcx and zx): on gpu0
/// under the manager's lock and every GPU's, at the CASSCF's canonical C
/// and root, along `nevpt2_hessian_response`'s coordinates and the
/// tangents it keeps under the step's request ([`KeptTangents`]),
///
/// 1. SC's mixing refusal at the kept κ and κ_nr,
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
///    ([`sc_hessian_product`](fb_mcscf::nevpt2::hessian_product::sc_hessian_product)),
///    a run of coordinates at a time, each run's N share
///    ([`n_share`](fb_mcscf::nevpt2::cubic_response::n_share::n_share));
/// 5. SC's refusal of a coordinate that populates a perturber empty by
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
///    gap refusal of a degenerate inactive pair first, each column's
///    unreduced residual under `[casscf] response_tolerance`.
///
/// The Hessian's conditioning refusal stands before it: its product walks
/// the same tangents. Its `Output` is b^A, z^c,A and (Z, z)^A, every
/// coordinate's, on the heap, with each column's residual and products
/// and max |z^c,A|.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the Hessian's tangents and the Lagrangian, so it runs after both |
/// | Host compute beside its device work | declined: each stage reads what the last computed |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's passes span every GPU; the products and the solves are gpu0's |
/// | Lower precision | declined: fp64 alone, as the cubic it feeds |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2CubicResponseStep;

/// b^A, z^c,A and (Z, z)^A over the k coordinates of
/// `nevpt2_hessian_response`, a coordinate's column after another.
pub struct Nevpt2CubicResponseOutput {
    b: HeapBuf<f64>,
    zc: HeapBuf<f64>,
    z: HeapBuf<f64>,
    report: Report,
    /// The product's and the solve's host work.
    work: HeapBuf<f64>,
}

/// The solves' scalars, the record's.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Report {
    /// The largest |z^c,A|.
    max_zc: f64,
    /// Each column's unreduced residual and products of H̃.
    residuals: Vec<f64>,
    products: Vec<usize>,
}

impl Nevpt2CubicResponseOutput {
    /// b^A, `count + n_det + n_mo²` a coordinate: the (κ_nr, c) rows,
    /// `Pairs`' packed order then the root's full layout, and the κ_oo
    /// rows, `n_mo²` column-major (`Source`'s).
    #[must_use]
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    /// z^c,A, `n_mo²` column-major a coordinate.
    #[must_use]
    pub fn zc(&self) -> &[f64] {
        &self.zc
    }

    /// (Z, z)^A, `count + n_det` a coordinate: Z over `Pairs`' packed
    /// order, then z over the root's full layout.
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// Each column's unreduced residual and its products of H̃.
    #[must_use]
    pub fn residuals(&self) -> (&[f64], &[usize]) {
        (&self.report.residuals, &self.report.products)
    }

    /// The largest |z^c,A|.
    #[must_use]
    pub fn max_zc(&self) -> f64 {
        self.report.max_zc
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

impl Step<MainBus> for Nevpt2CubicResponseStep {
    const NAME: &'static str = "nevpt2_cubic_response";
    type Output = Nevpt2CubicResponseOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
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
    /// integrals, the Fock's pass and B's transform.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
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
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// b^A, z^c,A and (Z, z)^A on the heap, the product's and the solve's
    /// host work beside them; its scratch on gpu0 (the `tenants` module's
    /// layout, the product's run of coordinates the widest within `[eri]
    /// mem_per_gpu`), the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` under PC (not built) and beside `[eri] mode =
    /// "conventional"`, and the calls' `fits`; `InvalidConfig` with no
    /// `[eri]` and the layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2CubicResponseOutput> {
        let _lowerings = Lowerings::scope();
        shared.config.refuse_conventional(Self::NAME)?;
        if shared.options::<Nevpt2Step>().contraction == Contraction::Pc {
            return Err(Error::unsupported(format!(
                "{}: PC-NEVPT2's cubic response is not built; use SC",
                Self::NAME
            )));
        }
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
        lock_eri_and_every_gpu(budget);
        Ok(Nevpt2CubicResponseOutput {
            b: budget.heap(k * (count + dim + m * m)),
            zc: budget.heap(k * m * m),
            z: budget.heap(k * (count + dim)),
            report: Report::default(),
            work: budget.heap(t.host_work.max(1)),
        })
    }

    /// The class doc's stages; its scopes `integrals`, `point`, `product`,
    /// `z share` and `solve`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls',
    /// the mixing refusal's (`Numerical`, "use PC-NEVPT2"), the product's,
    /// the symmetry-empty perturber's (`Numerical` naming every refused
    /// coordinate), Z's share's and the solve's (a degenerate inactive
    /// pair, a column past its tolerance).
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

/// `nevpt2_cubic_response.json` and the three arrays, each `k × rows` in
/// C order as held (the parent module's "Its files").
impl Entry for Nevpt2CubicResponseStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2CubicResponseOutput>> {
        let (k, count, dim) = shape(config, dims);
        let m2 = dims.n_ao * dims.n_ao;
        let b: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.b, |o| &mut o.b);
        let zc: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.zc, |o| &mut o.zc);
        let z: HostArray<Nevpt2CubicResponseOutput> = (|o| &o.z, |o| &mut o.z);
        Vec::from([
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
        ])
    }

    fn lines(out: &Nevpt2CubicResponseOutput, _: &Shared) -> Vec<String> {
        let largest = |p: &[f64]| p.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let residual = largest(&out.report.residuals);
        let products: usize = out.report.products.iter().sum();
        Vec::from([format!(
            "{}: max |b^A| {:.3e}, max |z^c,A| {:.3e}, max |(Z, z)^A| {:.3e}; the solves' \
             largest residual {residual:.1e} after {products} products",
            Self::NAME,
            largest(&out.b),
            out.report.max_zc,
            largest(&out.z)
        )])
    }
}
