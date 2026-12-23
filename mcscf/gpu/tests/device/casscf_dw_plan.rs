//! The DW CASSCF fixed-point plan both λ₀-control files run
//! (`casscf_dw_hessian_device.rs`, `casscf_dw_qd_nevpt2_device.rs`): the
//! DF-CASSCF Hessian's pieces at a dynamically weighted root, composed from
//! `fb_mcscf`'s functions as `fb-steps`' `casscf_response`,
//! `casscf_df_hessian` and `casscf_hessian_response` call them, at a
//! committed fixed point (C in the tree's AO order and the roots, read by
//! [`fixed_point`]), no CASSCF re-converged.
//!
//! The plan is four steps over the bus [`Run`]: [`EriS`] builds the
//! manager's B; [`ZS`] re-solves the CI at the committed orbitals (to
//! 1e-13, from the file's roots), sets the weights from its energies, and
//! as `casscf_response` does with dynamic weights solves every root's
//! Z-vector at its own g_r ([`dynamic_response::Tenants::solve`]) on H̃ at
//! those weights, then each root I's correction u for b = g_I and the mix
//! v = e_I + u's multipliers ([`dynamic_response::Tenants::mix`]); and
//! [`BodyS`] runs [`body`] with dynamic weights at root 0's one-hot weights
//! and mix: every root's E_s^(x) + V_nn^x and the average's right-hand
//! sides with the W′ term; and [`CpS`] runs [`cp_response_with`] with the
//! dynamic weights there, λ^x by the block solve's Woodbury path over the
//! roots' z and G, each root's g_s·λ^x among its outputs; at a harness's
//! point ([`fixed_point`]'s `harness`, the dynamic cubic's) [`cp_columns`]
//! instead, with each root's D_x a_r, and then [`ZxS`] runs
//! `fb_mcscf::cubic::response::solve` over its λ^x; with each root's path
//! ([`paths_at`]) [`CpS`] instead runs the whole response, and
//! [`RootBodyS`] then [`RootPathS`] each root's `df_hessian` and response
//! terms at its one-hot weights over [Λ, Z^x].

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::response::{self as cubic_response, Response as CubicResponse};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, CpInputs, CpOutput, CpStacks, CpTenants, CpZ, DYNAMIC_TERMS,
    FIELD_TERMS, FirstDerivatives, HessianStacks, ResponseZ, body, cp_columns, cp_layout,
    cp_response_with, root_path, stack_columns, total,
};
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::{Lambda, Solved, response_tolerance_for, rotating_pairs};
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms};

use crate::common;

/// `[casscf] response_tolerance`'s default, the Z-vectors' on their true
/// residuals.
pub(crate) const TOLERANCE: f64 = 1e-10;
/// The CI's relative residual and Davidson iterations.
const CI_TOLERANCE: f64 = 1e-13;
const CI_ITERATIONS: usize = 200;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The origin of the dipole integrals.
const ORIGIN: [f64; 3] = [0.0; 3];
/// The root whose one-hot weights and mix the body runs at: E_s^(x) and
/// the average's right-hand sides are every root's.
const BODY_ROOT: usize = 0;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
}

/// The file `name`'s case at `beta`, and the file.
pub(crate) fn case_of(name: &str, beta: f64) -> (serde_json::Value, serde_json::Value) {
    let file = json(name);
    let case = (file["cases"].as_array().expect("cases").iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .expect("the case at beta")
        .clone();
    (file, case)
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The rows of `value`, flattened.
pub(crate) fn rows(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().expect("rows").iter())
        .flat_map(floats)
        .collect()
}

/// What every step of the plan reads.
pub(crate) struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    molecule: Molecule,
    /// `(n_mo, n_core, n_act)`.
    pub(crate) orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    beta: f64,
    /// The committed C, `n_ao × n_mo` in the tree's AO order, and roots,
    /// full layout, side by side.
    c: Vec<f64>,
    ci: Vec<f64>,
    /// The file's weights, which lay out the body's spans (every pair
    /// rotates at them, as at the converged ones).
    weights: Vec<f64>,
    /// syevd's work at n_mo, the CI's subspace's.
    lwork: usize,
    pool: HostPool,
    /// Whether [`CpS`] solves the CP columns alone.
    columns_only: bool,
    /// How [`ZxS`] takes the cubic's z^x, at a harness's point.
    cubic: Option<Weighting>,
}

/// How [`ZxS`] takes `casscf_cubic_response`'s b^x and z^x.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Weighting {
    /// At the dynamic weights, eq. bdw and Woodbury's z^x.
    Dynamic,
    /// At the dynamic weights with the corrections off: W′ = W″ = 0, the
    /// mix e_I, and z^x_0.
    Control,
    /// At the converged weights held fixed, eq. zx.
    Fixed,
}

impl Shared {
    pub(crate) fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
    fn dim(&self) -> usize {
        self.sets.0.count() * self.sets.1.count()
    }
    pub(crate) fn count(&self) -> usize {
        let (n, nc, a) = self.orbitals;
        Pairs::new(n, nc, a).expect("the space fits").count()
    }
    pub(crate) fn roots(&self) -> usize {
        self.weights.len()
    }
}

pub(crate) struct Run {
    ledger: Ledger,
    locks: Locks,
    pub(crate) shared: Shared,
    eri: Slot<Eri>,
    z: Slot<Roots>,
    body: Slot<Body>,
    cp: Slot<Cp>,
    zx: Slot<Zx>,
    /// [`RootBodyS`]' runs, root s's without z at `2 s` and with it at
    /// `2 s + 1`.
    root_bodies: [Slot<RootBody>; 4],
    root_paths: [Slot<RootPath>; 2],
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// Upload `host` into the head of `device` through `staging`.
fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), staging)?
        .sync()
}

/// Download the head `len` of `device` through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = held
        .gpu(0)
        .stream()
        .download(staging, &part(device, 0, len))?
        .sync()?;
    Ok((staging[..len].to_vec(), staging))
}

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    () => {
        fn load(
            _: &mut Self::Output,
            _: &View<'_, Run, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            unreachable!("the bus never loads {}", Self::NAME)
        }
        fn write(
            _: &Self::Output,
            _: &View<'_, Run, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            Ok(())
        }
    };
}

/// The manager and the metric it is built from, on gpu0.
pub(crate) struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

#[derive(Clone, Copy)]
pub(crate) struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (0.0, false, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let staging = out.staging.take().expect("the staging is home");
        out.staging = Some(upload(held, &s.metric, &mut out.metric, staging)?);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

/// The calls' least of the ERI buffer, as `casscf_response` and
/// `casscf_df_hessian` demand it.
fn least(s: &Shared, gpus: usize) -> (usize, usize) {
    let (d, (n, nc, a)) = (&s.dims, s.orbitals);
    let nx = stack_columns(s.n_atom());
    let calls = [
        EriManager::active_space_least(d, (n, a), RING),
        EriManager::jk_least(d, (Some(nc + a), 1), (2, RING)),
        derivative::least(d, &s.aux, (n, nc, a)),
        EriManager::jk_derivative_least(d, &s.aux, 2, s.n_atom()),
        hessian_explicit::least(d, &s.aux, (nc, a), gpus),
        hessian_explicit::rotated_least(d, &s.aux, (n, nc, a), gpus),
        exy::least(d, n),
        EriManager::jk_least(d, (Some(nc + a), 1), (2 * nx, RING)),
        sa_terms::least(d, &s.aux, n),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// What [`ZS`] read back: the roots at the committed orbitals and every
/// root's response, `casscf_response`'s with dynamic weights.
#[derive(Default)]
pub(crate) struct Got {
    /// The roots' energies, and the weights the function sets from them.
    pub(crate) energies: Vec<f64>,
    pub(crate) weights: Vec<f64>,
    /// G, the roots' orbital gradients g_r side by side, `count` a root.
    pub(crate) gradients: Vec<f64>,
    /// Every root's z_o (`count` a root), z_c (`dim · nroots` a root) and
    /// Θ (a rotation a pair of roots a root), at its own g_r.
    pub(crate) z: [Vec<f64>; 3],
    /// Each root's solve.
    pub(crate) solved: Vec<Solved>,
    /// Each root I's mix v = e_I + u and its multipliers Σ_s v_s of the
    /// roots': z_o, z_c and Θ, `casscf_response`'s z of root I.
    pub(crate) mixes: Vec<(Vec<f64>, [Vec<f64>; 3])>,
}

/// The layouts of [`ZS`]'s tenants.
struct Layouts {
    ci: CiSolver,
    response: Response,
    dynamic: dynamic_response::Spans,
}

/// The roots and their Z-vectors on gpu0 (the body reads C, h, the roots
/// and [`BODY_ROOT`]'s mix there), the scratch's layouts, and what it read
/// back.
pub(crate) struct Roots {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    gradients: DeviceBuf<f64>,
    /// Every root's z_o and z_c, side by side.
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    /// [`BODY_ROOT`]'s mix's z_o and z_c.
    mix_o: DeviceBuf<f64>,
    mix_c: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Option<Layouts>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    pub(crate) got: Got,
}

#[derive(Clone, Copy)]
pub(crate) struct ZS;

impl Roots {
    /// The weighted RDMs at `weights` over the roots, then F into
    /// `matrices` at the active-space integrals `integrals`; the staging
    /// back.
    fn fock_at(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        t: &common::Carved<'_>,
        (weights, e_core): (&[f64], f64),
        staging: PinnedBuf<f64>,
    ) -> Result<PinnedBuf<f64>> {
        let (n, nc, a) = s.orbitals;
        let block = s.dim() * s.roots();
        let len = self.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            weights,
            &part(&self.roots, 0, block),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut self.rdm_scratch, 0, len),
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, n * n),
            active: part_mut(active, 0, n * n),
            generalized: part_mut(generalized, 0, n * n),
            gradient: part_mut(gradient, 0, s.count()),
        };
        let integrals = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut self.ppaa, 0, n * n * a * a),
            papa: part_mut(&mut self.papa, 0, n * n * a * a),
        };
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * n), n),
            (nc, a),
            (e_core, &integrals),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        Ok(staging)
    }
}

impl Step<Run> for ZS {
    const NAME: &'static str = "casscf_response";
    type Output = Roots;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Roots> {
        &bus.z
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Roots> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (count, dim, roots) = (s.count(), s.dim(), s.roots());
        let block = dim * roots;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.sets.0, &s.sets.1)?;
        let lwork = |order| match order <= m {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        };
        let layouts = Layouts {
            ci: CiSolver::new(
                &mut device,
                &mut pinned,
                &sizing,
                (&s.sets.0, &s.sets.1),
                roots,
                lwork,
            )?,
            response: Response::new(
                &mut device,
                &mut pinned,
                &sizing,
                (&s.sets.0, &s.sets.1),
                (m, nc, a),
                (roots, 1),
            ),
            dynamic: dynamic_response::Spans::new(&mut device, &mut pinned, count, roots),
        };
        let tables = common::Tables::new(&mut device, &s.dims, (&s.sets.0, &s.sets.1), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.sets.0).max(DeviceStringSet::staging_len(&s.sets.1));
        lock_eri_and_every_gpu(budget);
        Ok(Roots {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            gradients: budget.device(0, count * roots),
            z_o: budget.device(0, count * roots),
            z_c: budget.device(0, block * roots),
            mix_o: budget.device(0, count),
            mix_c: budget.device(0, block),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, nc, a)),
            roots: budget.device(0, block),
            start: budget.device(0, block),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, nc, a),
                        sizing.staging_len(),
                        block * roots,
                        count * roots,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts: Some(layouts),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Got::default(),
            tables: Some(tables),
        })
    }

    /// At the committed orbitals: the active-space integrals, the CI's
    /// roots from the file's, the weights at their energies, each root's
    /// g_r at its own RDMs, H and H̃ at the weights, every root's
    /// Z-vector, then each root's correction and mix.
    #[allow(
        clippy::too_many_lines,
        reason = "casscf_response's solve, step by step"
    )]
    fn compute(
        out: &mut Roots,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t =
            (out.tables.take().expect("laid out once")).carve(lease, (&s.sets.0, &s.sets.1));
        let (n, nc, a) = s.orbitals;
        let (count, nroots) = (s.count(), s.roots());
        let block = s.dim() * nroots;
        let pairs = nroots * (nroots - 1) / 2;
        let manager = &view.read(EriS).manager;
        let dw = DynamicWeights::new(s.beta)?;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.sets.0), (&mut t.sets.1, &s.sets.1)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.start, staging)?;
        let layouts = out.layouts.take().expect("the layouts are home");
        let mut solving: Solving<'_> = layouts.ci.carve(lease);
        let mut responding = layouts.response.carve(lease);
        let mut dynamic = layouts.dynamic.carve(lease);
        let mut got = Got::default();

        // The active space, H₀ into the sigma, and the roots from the
        // file's.
        let integrals = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, n * n * a * a),
            papa: part_mut(&mut out.papa, 0, n * n * a * a),
        };
        let mut into = integrals;
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * n), n),
            (nc, a),
            nuclear_repulsion_energy(&s.molecule),
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        // H₀ from the integrals: (tu|vw) column-major is its row-major
        // order, by its 8-fold symmetry, and h_eff is symmetric.
        let (h_eff, staging_back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, staging_back) = download(held, &into.eri, a.pow(4), staging_back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging_back)?
            .sync()?;
        let solved = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            Some(part(&out.start, 0, block)),
            &mut part_mut(&mut out.roots, 0, block),
        )?;
        got.energies = solved.energies;
        got.weights = dw.weights(&got.energies);

        // Each root's g_r at its own RDMs.
        for root in 0..nroots {
            let mut one_hot = vec![0.0; nroots];
            one_hot[root] = 1.0;
            staging = out.fock_at(s, manager, held, &t, (&one_hot, e_core), staging)?;
            held.gpu(0).stream().copy_device(
                &mut part_mut(&mut out.gradients, root * count, count),
                &part(&out.matrices[3], 0, count),
            )?;
        }
        (got.gradients, staging) = download(held, &out.gradients, count * nroots, staging)?;

        // H and H̃ at the weights' RDMs and F.
        let weights = got.weights.clone();
        staging = out.fock_at(s, manager, held, &t, (&weights, e_core), staging)?;
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, n * n),
            active: part_mut(active, 0, n * n),
            generalized: part_mut(generalized, 0, n * n),
            gradient: part_mut(gradient, 0, count),
        };
        let integrals = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, n * n * a * a),
            papa: part_mut(&mut out.papa, 0, n * n * a * a),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * n), n),
            (nc, a),
            &integrals,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&got.energies, &got.weights, part(&out.roots, 0, block)),
            (
                part(&matrices.inactive, 0, n * n),
                part(&integrals.ppaa, 0, n * n * a * a),
                part(&integrals.papa, 0, n * n * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(TOLERANCE));

        // Every root's Z-vector, then each root's correction and mix,
        // BODY_ROOT's last so that its mix stays on the device.
        let mut theta = vec![0.0; nroots * pairs];
        got.solved = dynamic.solve(
            held,
            &mut relaxed,
            (&out.gradients, &diagonal),
            TOLERANCE,
            (&mut out.z_o, &mut out.z_c),
            &mut theta,
        )?;
        let (z_o, z_c);
        (z_o, staging) = download(held, &out.z_o, count * nroots, staging)?;
        (z_c, staging) = download(held, &out.z_c, block * nroots, staging)?;
        got.z = [z_o, z_c, theta.clone()];
        let order = (0..nroots).filter(|&r| r != BODY_ROOT).chain([BODY_ROOT]);
        got.mixes = (0..nroots).map(|_| Default::default()).collect();
        for root in order {
            let u = dynamic.correction(
                held,
                (dw, &got.energies),
                (&out.gradients, &out.z_o),
                &part(&out.gradients, root * count, count),
            )?;
            let mut v = u;
            v[root] += 1.0;
            let mut mix_theta = vec![0.0; pairs];
            dynamic.mix(
                held,
                &v,
                (
                    part(&out.z_o, 0, count * nroots),
                    part(&out.z_c, 0, block * nroots),
                    &theta,
                ),
                (&mut out.mix_o, &mut out.mix_c, &mut mix_theta),
            )?;
            let (mix_o, mix_c);
            (mix_o, staging) = download(held, &out.mix_o, count, staging)?;
            (mix_c, staging) = download(held, &out.mix_c, block, staging)?;
            got.mixes[root] = (v, [mix_o, mix_c, mix_theta]);
        }
        out.got = got;
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The host's first derivatives, built over every atom as `fb-steps`
/// builds them past its store's host cap.
struct Built<'a>(&'a Shared);

impl FirstDerivatives for Built<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let s = self.0;
        metric_derivative_into(&s.aux, m1);
        overlap_derivative_into(&s.basis, 0..s.n_atom(), s_x);
    }

    fn core(&self, atoms: &std::ops::Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let s = self.0;
        kinetic_derivative_into(&s.basis, atoms.clone(), hx);
        let charges = point_charges(&s.molecule);
        potential_en_derivative_into(&s.basis, &charges, atoms.clone(), vx);
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// `casscf_df_hessian`'s `Output` with dynamic weights, as its step lays
/// it out with every root's stacks resident.
pub(crate) struct Body {
    /// F^\[x\], the average's orbital, CI and Θ right-hand sides (the
    /// orbital ones with the W′ term), the root's own three.
    pub(crate) stacks: [Vec<f64>; 7],
    hamiltonian: Vec<f64>,
    /// Every root's one-hot F^\[x\], orbital, CI and Θ rows.
    roots: [Vec<f64>; 4],
    /// z·G_s^x and E_s^(x) + V_nn^x, `nroots` a column.
    pub(crate) z_g_x: Vec<f64>,
    pub(crate) energy_x: Vec<f64>,
    field_connection: Vec<f64>,
    /// The seven pieces, W_PQ, and D and W.
    pub(crate) pieces: Vec<f64>,
    pub(crate) w_pq: Vec<f64>,
    pub(crate) densities: Vec<f64>,
    spans: Option<BodySpans>,
}

#[derive(Clone, Copy)]
pub(crate) struct BodyS;

impl Step<Run> for BodyS {
    const NAME: &'static str = "casscf_df_hessian";
    type Output = Body;
    type Reads = (EriS, ZS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Body> {
        &bus.body
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Body> {
        let (n, nc, a) = s.orbitals;
        let n_atom = s.n_atom();
        let spans = BodySpans::new(
            (&s.dims, n_atom),
            (nc, a),
            &s.sets,
            n_atom,
            (&s.weights, true),
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let (nx, n3, r) = (stack_columns(n_atom), 3 * n_atom, s.roots());
        let (count, dim) = (s.count(), s.dim());
        let theta = rotating_pairs(&s.weights).filter(|&p| p).count();
        Ok(Body {
            stacks: [
                nx * n * n,
                nx * count,
                nx * dim * r,
                nx * theta,
                nx * count,
                nx * dim * r,
                nx * theta,
            ]
            .map(|len| vec![0.0; len]),
            hamiltonian: vec![0.0; nx * r * r],
            roots: [n * n, count, dim * r, r - 1].map(|len| vec![0.0; r * nx * len]),
            z_g_x: vec![0.0; r * nx],
            energy_x: vec![0.0; r * nx],
            field_connection: vec![0.0; 3 * n3],
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; s.dims.n_aux * s.dims.n_aux],
            densities: vec![0.0; 2 * n * n],
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut Body,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z) = (view.read(EriS), view.read(ZS));
        let (n, nc, a) = s.orbitals;
        let (n_atom, r) = (s.n_atom(), s.roots());
        let mut one_hot = vec![0.0; r];
        one_hot[BODY_ROOT] = 1.0;
        let (v, [_, _, theta]) = &z.got.mixes[BODY_ROOT];
        let Body {
            stacks,
            hamiltonian,
            roots,
            z_g_x,
            energy_x,
            field_connection,
            pieces,
            w_pq,
            densities,
            spans,
        } = out;
        let [fock, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = stacks;
        let [f, o, c, t] = roots;
        let into = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: rhs_t,
                hamiltonian,
                root_rhs: [root_o, root_c, root_t],
                roots: [f, o, c, t],
                n_roots: r,
                walked: false,
                z_g_x,
                energy_x,
                field_connection,
            },
            terms: pieces,
            w_pq,
            densities,
            store: (&mut [], &mut []),
        };
        let input = BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            space: (nc, a),
            sets: &s.sets,
            most: n_atom,
            h_c: (part(&z.h, 0, n * n), part(&z.c, 0, n * n)),
            roots: (
                part(&z.roots, 0, s.dim() * r),
                &z.got.weights,
                &z.got.energies,
            ),
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            origin: ORIGIN,
            metric: part(&eri.metric, 0, s.dims.n_aux * s.dims.n_aux),
            one_hot: &one_hot,
            dynamic: true,
            z: Some(ResponseZ {
                device: (&z.mix_o, &z.mix_c),
                theta,
            }),
            mix: Some((v.as_slice(), Some(DynamicWeights::new(s.beta)?))),
        };
        let spans = spans.take().expect("the spans are home");
        body(
            &eri.manager,
            (&s.dims, n_atom),
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            into,
        )
    }

    no_files!();
}

/// `casscf_hessian_response`'s `Output` with dynamic weights, every CP
/// column in one batch.
pub(crate) struct Cp {
    /// λ_o, λ_c, λ_Θ.
    pub(crate) lambda: [Vec<f64>; 3],
    /// The response and its terms by name, [`RESPONSE_TERMS`] then
    /// [`DYNAMIC_TERMS`].
    pub(crate) response: Vec<f64>,
    field: Vec<f64>,
    field_terms: Vec<f64>,
    pub(crate) terms: Vec<f64>,
    pub(crate) products: Vec<usize>,
    /// Each CP column's unreduced residual, `G W′ Gᵀ λ_o` in.
    pub(crate) residuals: Vec<f64>,
    /// g_s·λ^x, a root and column, the field's three past the
    /// coordinates.
    pub(crate) g_lambda: Vec<f64>,
    /// With the columns alone each root's D_x a_r = z·g_r^(x) + z·H_r·λ^x,
    /// laid out as `g_lambda`; empty otherwise.
    pub(crate) d_a: Vec<f64>,
    pub(crate) rho: f64,
    spans: Option<CpTenants>,
}

#[derive(Clone, Copy)]
pub(crate) struct CpS;

impl Step<Run> for CpS {
    const NAME: &'static str = "casscf_hessian_response";
    type Output = Cp;
    type Reads = (EriS, ZS, BodyS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Cp> {
        &bus.cp
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    /// Every CP column in one batch, every atom in one run, the block
    /// solve's Woodbury path laid out.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Cp> {
        let n_atom = s.n_atom();
        let (nx, n3, r) = (stack_columns(n_atom), 3 * n_atom, s.roots());
        let spans = cp_layout(
            &s.dims,
            s.orbitals,
            &s.sets,
            (&s.weights, true),
            (nx, (n_atom, n_atom), n_atom),
        )?;
        budget.scratch(0, Kind::Device, spans.device.bytes());
        budget.scratch(0, Kind::Pinned, spans.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let theta = rotating_pairs(&s.weights).filter(|&p| p).count();
        Ok(Cp {
            lambda: [nx * s.count(), nx * s.dim() * r, nx * theta].map(|len| vec![0.0; len]),
            response: vec![0.0; n3 * n3],
            field: vec![0.0; 3 * n3],
            field_terms: vec![0.0; (FIELD_TERMS.len() + DYNAMIC_TERMS.len()) * 3 * n3],
            terms: vec![0.0; (RESPONSE_TERMS.len() + DYNAMIC_TERMS.len()) * n3 * n3],
            products: vec![0; nx],
            residuals: vec![0.0; nx],
            g_lambda: vec![0.0; r * nx],
            d_a: vec![0.0; if s.columns_only { r * nx } else { 0 }],
            rho: 0.0,
            spans: Some(spans),
        })
    }

    /// [`cp_response_with`] at [`BODY_ROOT`] with the dynamic weights:
    /// λ^x by the block solve's Woodbury path over the roots' z and G
    /// from [`ZS`], and each root's g_s·λ^x; with the columns alone
    /// [`cp_columns`], each root's D_x a_r too.
    fn compute(
        out: &mut Cp,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z, stacks) = (view.read(EriS), view.read(ZS), view.read(BodyS));
        let (n, n_atom, r) = (s.dims.n_ao, s.n_atom(), s.roots());
        let (count, block) = (s.count(), s.dim() * r);
        let mut one_hot = vec![0.0; r];
        one_hot[BODY_ROOT] = 1.0;
        let (v, [_, _, theta]) = &z.got.mixes[BODY_ROOT];
        let [_, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &stacks.stacks;
        let [z_o, z_c, z_theta] = &z.got.z;
        let x = CpInputs {
            basis: &s.basis,
            aux: &s.aux,
            dims: &s.dims,
            manager: &eri.manager,
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            pool: &s.pool,
            origin: ORIGIN,
            n_atom,
            orbitals: s.orbitals,
            sets: &s.sets,
            h: part(&z.h, 0, n * n),
            c: part(&z.c, 0, n * n),
            vectors: part(&z.roots, 0, block),
            energies: &z.got.energies,
            weights: &z.got.weights,
            one_hot: &one_hot,
            tolerance: TOLERANCE,
            dynamic: Some(DynamicWeights::new(s.beta)?),
            corrections: true,
            stacks: CpStacks {
                rhs: [rhs_o, rhs_c, rhs_t],
                root_rhs: [root_o, root_c, root_t],
                hamiltonian: &stacks.hamiltonian,
                energy_x: &stacks.energy_x,
                z_g_x: &stacks.z_g_x,
            },
            z: Some(CpZ {
                z_o: part(&z.mix_o, 0, count),
                z_c: part(&z.mix_c, 0, block),
                theta,
                mix: v,
                roots: [z_o, z_c, z_theta, &z.got.gradients],
            }),
        };
        let Cp {
            lambda: [lambda_o, lambda_c, lambda_t],
            response,
            field,
            field_terms,
            terms,
            products,
            residuals,
            g_lambda,
            d_a,
            rho,
            spans,
        } = out;
        let mut into = CpOutput {
            lambda_orbital: lambda_o,
            lambda_ci: lambda_c,
            lambda_theta: lambda_t,
            response,
            field,
            field_terms,
            terms,
            products,
            residuals,
            g_lambda,
            d_a,
            rho,
            columns: stack_columns(n_atom),
        };
        let first = |(m1, s_x, hx, vx): (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
            let built = Built(s);
            s.pool.install(|| {
                built.metric_and_overlap(m1, s_x);
                built.core(&(0..n_atom), hx, vx);
            });
        };
        let spans = spans.take().expect("the spans are home");
        if s.columns_only {
            return cp_columns(x, held, (spans, lease), &mut into);
        }
        cp_response_with(x, held, (spans, lease), first, &mut into, None)
    }

    no_files!();
}

/// `casscf_cubic_response`'s b^x and z^x over the coordinates' columns,
/// each root's g_s·λ^x and D_x a_s, each column's products and residual,
/// and the probe's ρ.
pub(crate) struct Zx {
    pub(crate) b: [Vec<f64>; 3],
    pub(crate) zx: [Vec<f64>; 3],
    block: [Vec<f64>; 2],
    pub(crate) scalars: [Vec<f64>; 2],
    pub(crate) products: Vec<usize>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) rho: f64,
    spans: Option<CpTenants>,
}

#[derive(Clone, Copy)]
pub(crate) struct ZxS;

impl Step<Run> for ZxS {
    const NAME: &'static str = "casscf_cubic_response";
    type Output = Zx;
    type Reads = (EriS, ZS, BodyS, CpS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Zx> {
        &bus.zx
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    /// Every coordinate's column in one batch, every atom in one run, laid
    /// out dynamic unless the weighting is fixed.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Zx> {
        let n_atom = s.n_atom();
        let (n3, r) = (3 * n_atom, s.roots());
        let dynamic = s.cubic != Some(Weighting::Fixed);
        let spans = cp_layout(
            &s.dims,
            s.orbitals,
            &s.sets,
            (&s.weights, dynamic),
            (n3, (n_atom, n_atom), n_atom),
        )?;
        budget.scratch(0, Kind::Device, spans.device.bytes());
        budget.scratch(0, Kind::Pinned, spans.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let theta = rotating_pairs(&s.weights).filter(|&p| p).count();
        let lens = [n3 * s.count(), n3 * s.dim() * r, n3 * theta];
        Ok(Zx {
            b: lens.map(|len| vec![0.0; len]),
            zx: lens.map(|len| vec![0.0; len]),
            block: [(); 2].map(|()| vec![0.0; n3 * r * r]),
            scalars: [(); 2].map(|()| vec![0.0; n3 * r]),
            products: vec![0; n3],
            residuals: vec![0.0; n3],
            rho: 0.0,
            spans: Some(spans),
        })
    }

    /// `fb_mcscf::cubic::response::solve` at [`BODY_ROOT`] over [`CpS`]'s
    /// λ^x and [`ZS`]'s z, mix and roots, as [`Shared`]'s weighting asks.
    fn compute(
        out: &mut Zx,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z, stacks) = (view.read(EriS), view.read(ZS), view.read(BodyS));
        let cp = view.read(CpS);
        let (n, n_atom, r) = (s.dims.n_ao, s.n_atom(), s.roots());
        let (count, block, n3) = (s.count(), s.dim() * r, 3 * n_atom);
        let mut one_hot = vec![0.0; r];
        one_hot[BODY_ROOT] = 1.0;
        let weighting = s.cubic.expect("a harness's point");
        let (v, [_, _, theta]) = &z.got.mixes[BODY_ROOT];
        let [_, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &stacks.stacks;
        let [z_o, z_c, z_theta] = &z.got.z;
        let dynamic = match weighting {
            Weighting::Fixed => None,
            _ => Some(DynamicWeights::new(s.beta)?),
        };
        let x = CpInputs {
            basis: &s.basis,
            aux: &s.aux,
            dims: &s.dims,
            manager: &eri.manager,
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            pool: &s.pool,
            origin: ORIGIN,
            n_atom,
            orbitals: s.orbitals,
            sets: &s.sets,
            h: part(&z.h, 0, n * n),
            c: part(&z.c, 0, n * n),
            vectors: part(&z.roots, 0, block),
            energies: &z.got.energies,
            weights: &z.got.weights,
            one_hot: &one_hot,
            tolerance: TOLERANCE,
            dynamic,
            corrections: weighting == Weighting::Dynamic,
            stacks: CpStacks {
                rhs: [rhs_o, rhs_c, rhs_t],
                root_rhs: [root_o, root_c, root_t],
                hamiltonian: &stacks.hamiltonian,
                energy_x: &stacks.energy_x,
                z_g_x: &stacks.z_g_x,
            },
            z: Some(CpZ {
                z_o: part(&z.mix_o, 0, count),
                z_c: part(&z.mix_c, 0, block),
                theta,
                mix: v,
                roots: [z_o, z_c, z_theta, &z.got.gradients],
            }),
        };
        let first = |(m1, s_x, hx, vx): (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
            let built = Built(s);
            s.pool.install(|| {
                built.metric_and_overlap(m1, s_x);
                built.core(&(0..n_atom), hx, vx);
            });
        };
        let Zx {
            b: [b_o, b_c, b_t],
            zx: [x_o, x_c, x_t],
            block: [coupling, phi],
            scalars: [g_lambda, moved],
            products,
            residuals,
            rho,
            spans,
        } = out;
        let mut into = CubicResponse {
            b: [b_o, b_c, b_t],
            zx: Lambda {
                orbital: x_o,
                ci: x_c,
                theta: x_t,
                products,
                residuals,
            },
            coupling,
            phi,
            g_lambda,
            moved,
        };
        // λ^x's coordinates' columns, the field's past them left out.
        let [l_o, l_c, l_t] = &cp.lambda;
        let lambda = [
            &l_o[..n3 * count],
            &l_c[..n3 * block],
            &l_t[..n3 * (l_t.len() / stack_columns(n_atom))],
        ];
        let spans = spans.take().expect("the spans are home");
        *rho = cubic_response::solve(x, (lambda, n3), held, (spans, lease), first, &mut into)?;
        Ok(())
    }

    no_files!();
}

/// One run of [`RootBodyS`]: root s's `df_hessian` at its one-hot
/// weights e_s, fixed, and z's zero where the run is without it.
pub(crate) struct RootBody {
    pub(crate) body: Body,
    zero: [DeviceBuf<f64>; 2],
}

/// `df_hessian` at root `RUN / 2`'s one-hot weights, both the average's
/// and the root's, fixed and laid out over every pair the converged weights
/// rotate; with `RUN` odd at [`BODY_ROOT`]'s mix's z, else at z = 0.
#[derive(Clone, Copy)]
pub(crate) struct RootBodyS<const RUN: usize>;

impl<const RUN: usize> Step<Run> for RootBodyS<RUN> {
    const NAME: &'static str = ["root_body_0", "root_body_0z", "root_body_1", "root_body_1z"][RUN];
    type Output = RootBody;
    type Reads = (EriS, ZS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<RootBody> {
        &bus.root_bodies[RUN]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<RootBody> {
        let (n, nc, a) = s.orbitals;
        let n_atom = s.n_atom();
        let spans = BodySpans::new(
            (&s.dims, n_atom),
            (nc, a),
            &s.sets,
            n_atom,
            (&s.weights, false),
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let (nx, n3, r) = (stack_columns(n_atom), 3 * n_atom, s.roots());
        let (count, dim) = (s.count(), s.dim());
        let theta = rotating_pairs(&s.weights).filter(|&p| p).count();
        let body = Body {
            stacks: [
                nx * n * n,
                nx * count,
                nx * dim * r,
                nx * theta,
                nx * count,
                nx * dim * r,
                nx * theta,
            ]
            .map(|len| vec![0.0; len]),
            hamiltonian: vec![0.0; nx * r * r],
            roots: [n * n, count, dim * r, r - 1].map(|len| vec![0.0; r * nx * len]),
            z_g_x: vec![0.0; r * nx],
            energy_x: vec![0.0; r * nx],
            field_connection: vec![0.0; 3 * n3],
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; s.dims.n_aux * s.dims.n_aux],
            densities: vec![0.0; 2 * n * n],
            spans: Some(spans),
        };
        Ok(RootBody {
            body,
            zero: [count, dim * r].map(|len| budget.device(0, len)),
        })
    }

    fn compute(
        out: &mut RootBody,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z) = (view.read(EriS), view.read(ZS));
        let (n, nc, a) = s.orbitals;
        let (n_atom, r) = (s.n_atom(), s.roots());
        let mut one_hot = vec![0.0; r];
        one_hot[RUN / 2] = 1.0;
        let (_, [_, _, theta]) = &z.got.mixes[BODY_ROOT];
        let zeros = vec![0.0; theta.len()];
        let RootBody { body: out, zero } = out;
        for buf in zero.iter_mut() {
            held.gpu(0).stream().zero(buf)?;
        }
        let response = match RUN % 2 {
            1 => ResponseZ {
                device: (&z.mix_o, &z.mix_c),
                theta,
            },
            _ => ResponseZ {
                device: (&zero[0], &zero[1]),
                theta: &zeros,
            },
        };
        let Body {
            stacks,
            hamiltonian,
            roots,
            z_g_x,
            energy_x,
            field_connection,
            pieces,
            w_pq,
            densities,
            spans,
        } = out;
        let [fock, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = stacks;
        let [f, o, c, t] = roots;
        let into = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: rhs_t,
                hamiltonian,
                root_rhs: [root_o, root_c, root_t],
                roots: [f, o, c, t],
                n_roots: r,
                walked: false,
                z_g_x,
                energy_x,
                field_connection,
            },
            terms: pieces,
            w_pq,
            densities,
            store: (&mut [], &mut []),
        };
        let input = BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            space: (nc, a),
            sets: &s.sets,
            most: n_atom,
            h_c: (part(&z.h, 0, n * n), part(&z.c, 0, n * n)),
            roots: (part(&z.roots, 0, s.dim() * r), &one_hot, &z.got.energies),
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            origin: ORIGIN,
            metric: part(&eri.metric, 0, s.dims.n_aux * s.dims.n_aux),
            one_hot: &one_hot,
            dynamic: false,
            z: Some(response),
            mix: None,
        };
        let spans = spans.take().expect("the spans are home");
        body(
            &eri.manager,
            (&s.dims, n_atom),
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            into,
        )
    }

    no_files!();
}

/// [`RootPathS`]' terms of root `S` over Y = [Λ, Z^x]: G_S^x·Y, L_xλ Λ,
/// λ^x · T_S(·, λ^y, z) and Yᵀ ∇²E_S Y (`fb_mcscf::df_hessian::root_path`).
pub(crate) struct RootPath {
    pub(crate) terms: [Vec<f64>; 4],
    spans: Option<CpTenants>,
}

/// `casscf_hessian_response`'s root terms of root `S` at its one-hot
/// weights over [`CpS`]'s Λ and [`ZxS`]'s Z^x, at [`BODY_ROOT`]'s mix's z,
/// G_S^x [`RootBodyS`]' run of root `S` with z.
#[derive(Clone, Copy)]
pub(crate) struct RootPathS<const S: usize>;

impl<const S: usize> Step<Run> for RootPathS<S> {
    const NAME: &'static str = ["root_path_0", "root_path_1"][S];
    type Output = RootPath;
    type Reads = (EriS, ZS, CpS, ZxS, RootBodyS<1>, RootBodyS<3>);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<RootPath> {
        &bus.root_paths[S]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    /// Every column of Y in one batch, every atom in one run.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<RootPath> {
        let n_atom = s.n_atom();
        let n3 = 3 * n_atom;
        let spans = cp_layout(
            &s.dims,
            s.orbitals,
            &s.sets,
            (&s.weights, false),
            (2 * n3, (n_atom, n_atom), n_atom),
        )?;
        budget.scratch(0, Kind::Device, spans.device.bytes());
        budget.scratch(0, Kind::Pinned, spans.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let x2 = n3 * n3;
        Ok(RootPath {
            terms: [2 * x2, x2, x2, 4 * x2].map(|len| vec![0.0; len]),
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut RootPath,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z, cp, zx) = (
            view.read(EriS),
            view.read(ZS),
            view.read(CpS),
            view.read(ZxS),
        );
        let root = match S {
            0 => &view.read(RootBodyS::<1>).body,
            _ => &view.read(RootBodyS::<3>).body,
        };
        let (n, n_atom, r) = (s.dims.n_ao, s.n_atom(), s.roots());
        let (count, block, n3) = (s.count(), s.dim() * r, 3 * n_atom);
        let mut one_hot = vec![0.0; r];
        one_hot[S] = 1.0;
        let (v, [_, _, theta]) = &z.got.mixes[BODY_ROOT];
        let [_, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &root.stacks;
        let [z_o, z_c, z_theta] = &z.got.z;
        // Y = [Λ, Z^x], λ^x's coordinates' columns then z^x's.
        let [l_o, l_c, l_t] = &cp.lambda;
        let pairs = l_t.len() / stack_columns(n_atom);
        let joined = |l: &[f64], x: &[f64], len: usize| -> Vec<f64> {
            l[..n3 * len]
                .iter()
                .chain(&x[..n3 * len])
                .copied()
                .collect()
        };
        let y = [
            joined(l_o, &zx.zx[0], count),
            joined(l_c, &zx.zx[1], block),
            joined(l_t, &zx.zx[2], pairs),
        ];
        let x = CpInputs {
            basis: &s.basis,
            aux: &s.aux,
            dims: &s.dims,
            manager: &eri.manager,
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            pool: &s.pool,
            origin: ORIGIN,
            n_atom,
            orbitals: s.orbitals,
            sets: &s.sets,
            h: part(&z.h, 0, n * n),
            c: part(&z.c, 0, n * n),
            vectors: part(&z.roots, 0, block),
            energies: &z.got.energies,
            weights: &z.got.weights,
            one_hot: &one_hot,
            tolerance: TOLERANCE,
            dynamic: None,
            corrections: false,
            stacks: CpStacks {
                rhs: [rhs_o, rhs_c, rhs_t],
                root_rhs: [root_o, root_c, root_t],
                hamiltonian: &root.hamiltonian,
                energy_x: &root.energy_x,
                z_g_x: &root.z_g_x,
            },
            z: Some(CpZ {
                z_o: part(&z.mix_o, 0, count),
                z_c: part(&z.mix_c, 0, block),
                theta,
                mix: v,
                roots: [z_o, z_c, z_theta, &z.got.gradients],
            }),
        };
        let first = |(m1, s_x, hx, vx): (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
            let built = Built(s);
            s.pool.install(|| {
                built.metric_and_overlap(m1, s_x);
                built.core(&(0..n_atom), hx, vx);
            });
        };
        let RootPath { terms, spans } = out;
        let [g, lxl, third, square] = terms;
        let spans = spans.take().expect("the spans are home");
        root_path(
            x,
            held,
            (spans, lease),
            first,
            [&y[0], &y[1], &y[2]],
            [g, lxl, third, square],
        )
    }

    no_files!();
}

/// The plan at the committed fixed point of `name`'s case at `beta`,
/// budgeted and run, over the orbital set `basis` and cc-pVDZ-JKFIT: the
/// atoms from `name`, and from its case or, given a `harness`, from that
/// file's case at `beta` the sizes, the weights, the orbitals at
/// `arrays.c` or `point.c` beside the file, n_ao × n_mo in the tree's AO
/// order, and the roots at `arrays.ci` or `point.ci` there, else the
/// case's inline `ci`, one root's rows after another. At a harness's
/// point [`CpS`] solves the CP columns alone, each root's D_x a_r among
/// its outputs, and [`ZxS`] the cubic's z^x at the harness's
/// [`Weighting`].
pub(crate) fn fixed_point(
    name: &str,
    beta: f64,
    (basis, harness): (&str, Option<(&str, Weighting)>),
) -> Plan<Run> {
    plan(name, beta, (basis, harness), false)
}

/// [`fixed_point`] at the harness `harness`'s point at the dynamic
/// weights with each root's path: [`CpS`] the whole response, then
/// [`RootBodyS`] and [`RootPathS`] at each of the two roots.
pub(crate) fn paths_at(name: &str, beta: f64, (basis, harness): (&str, &str)) -> Plan<Run> {
    plan(
        name,
        beta,
        (basis, Some((harness, Weighting::Dynamic))),
        true,
    )
}

/// [`fixed_point`], and with `paths` [`paths_at`].
fn plan(
    name: &str,
    beta: f64,
    (basis, harness): (&str, Option<(&str, Weighting)>),
    paths: bool,
) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let (file, case) = case_of(name, beta);
    let atoms = (file["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at = floats(&a["coord"]);
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect();
    let molecule = Molecule::new(atoms, 0, 1);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    // The sizes and the point: the harness's case's, else the file's.
    let (sized, case, arrays, from) = match harness {
        Some((harness, _)) => {
            let (_, case) = case_of(harness, beta);
            (case.clone(), case, "point", harness)
        }
        None => (file, case, "arrays", name),
    };
    let size = |key: &str| sized[key].as_u64().expect("a size") as usize;
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    // A singlet: half the active electrons of each spin, given as their
    // count or one count a spin.
    let electrons = match sized["nelecas"].as_u64() {
        Some(both) => both as usize / 2,
        None => floats(&sized["nelecas"])[0] as usize,
    };
    let sets = (
        StringSet::new(orbitals.2, electrons).unwrap(),
        StringSet::new(orbitals.2, electrons).unwrap(),
    );
    let beside = data()
        .join(from)
        .parent()
        .expect("the file's directory")
        .to_path_buf();
    let array = |key: &str| {
        let name = case[arrays][key].as_str().expect("a file");
        fb_io::npy::read_npy(&beside.join(name)).expect(name).data
    };
    let c = array("c");
    let ci: Vec<f64> = match case[arrays].get("ci") {
        Some(_) => array("ci"),
        None => (case["ci"].as_array().expect("roots").iter())
            .flat_map(rows)
            .collect(),
    };
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(c.len(), n * orbitals.0, "C is n_ao × n_mo");
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, row p's columns `q <= p` at
    // `p (p + 1) / 2 + q`, as the metric's.
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        fb_core_gpu::device::syevd_lwork(std::iter::once(orbitals.0), |k| gpu.syevd_lwork(k))
            .unwrap()
    };
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            molecule,
            orbitals,
            sets,
            beta,
            c,
            ci,
            weights: floats(&case["weights"]),
            lwork,
            pool: HostPool::new(2).unwrap(),
            columns_only: harness.is_some() && !paths,
            cubic: harness.map(|(_, weighting)| weighting),
        },
        eri: Slot::new(),
        z: Slot::new(),
        body: Slot::new(),
        cp: Slot::new(),
        zx: Slot::new(),
        root_bodies: std::array::from_fn(|_| Slot::new()),
        root_paths: std::array::from_fn(|_| Slot::new()),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ZS).add(BodyS).add(CpS);
    if harness.is_some() {
        dag.add(ZxS);
    }
    if paths {
        dag.add(RootBodyS::<0>).add(RootBodyS::<1>);
        dag.add(RootBodyS::<2>).add(RootBodyS::<3>);
        dag.add(RootPathS::<0>).add(RootPathS::<1>);
    }
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// Every root's dE_s/dx through λ, `E_s^(x) + V_nn^x + g_s·λ^x` over the
/// coordinates, and the λ₀ control's, `E_s^(x) + V_nn^x + g_s·λ₀^x`: by
/// Woodbury's own identity g_s·λ₀^x is `((1 + M W′) Gᵀλ^x)_s`, M = −Gᵀ Z_o
/// over the roots' solves and W′ the weights' Jacobian at the roots'
/// energies (`DynamicWeights::jacobian`). Each `nroots` rows of `3 n_atom`.
pub(crate) fn gradients_through_lambda(plan: &Plan<Run>) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let s = &plan.bus().shared;
    let (z, body, cp) = (&plan.output(ZS).got, plan.output(BodyS), plan.output(CpS));
    let (n3, nr, count) = (3 * s.n_atom(), s.roots(), s.count());
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    // M = GᵀY = −Gᵀ Z_o, column-major, and W′ at the roots' energies.
    let (g, z_o) = (&z.gradients, &z.z[0]);
    let m: Vec<f64> = (0..nr * nr)
        .map(|at| {
            let (row, col) = (at % nr, at / nr);
            -dot(&g[row * count..][..count], &z_o[col * count..][..count])
        })
        .collect();
    let w_prime = DynamicWeights::new(s.beta)
        .expect("a positive β")
        .jacobian(&z.energies);
    let (mut through, mut control) = (vec![vec![0.0; n3]; nr], vec![vec![0.0; n3]; nr]);
    for x in 0..n3 {
        let b = &cp.g_lambda[x * nr..(x + 1) * nr];
        let wb: Vec<f64> = (0..nr)
            .map(|q| (0..nr).map(|t| w_prime[q + nr * t] * b[t]).sum())
            .collect();
        for root in 0..nr {
            let e = body.energy_x[root + nr * x];
            let b0 = b[root] + (0..nr).map(|q| m[root + nr * q] * wb[q]).sum::<f64>();
            through[root][x] = e + b[root];
            control[root][x] = e + b0;
        }
    }
    (through, control)
}

/// The Hessian of `body`'s explicit pieces with `response`, `3 n_atom`
/// squared, symmetrized: `fb_mcscf::df_hessian::total` over
/// [`whole_terms`]' host terms at the body's D, W and W_PQ.
pub(crate) fn hessian(plan: &Plan<Run>, body: &Body, response: &[f64]) -> Vec<f64> {
    let s = &plan.bus().shared;
    let (n, n3) = (s.dims.n_ao, 3 * s.n_atom());
    let x2 = n3 * n3;
    let mut host = vec![0.0; 5 * x2];
    {
        let mut terms = host.chunks_exact_mut(x2);
        let terms = std::array::from_fn(|_| terms.next().expect("a term"));
        let (d, w) = body.densities.split_at(n * n);
        whole_terms(
            (&s.basis, &s.aux, &s.molecule),
            &s.pool,
            (d, w),
            &[&body.w_pq],
            terms,
        );
    }
    let mut host = host.chunks_exact(x2);
    let host = std::array::from_fn(|_| host.next().expect("a term"));
    let mut pieces = body.pieces.chunks_exact(x2);
    let pieces = std::array::from_fn(|_| pieces.next().expect("a piece"));
    let mut sum = vec![0.0; x2];
    let _ = total(n3, host, pieces, (response, &[]), &mut sum, None);
    sum
}
