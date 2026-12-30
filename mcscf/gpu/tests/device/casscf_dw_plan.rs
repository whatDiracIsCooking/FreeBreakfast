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
//! terms at its one-hot weights over [Λ, Z^x]. With roots' third
//! derivatives ([`thirds_at`]) the CP columns alone (at [`Thirds::Whole`]
//! the whole response and each root's path too), then at
//! a root s at z = 0 [`RootCubicS`] runs `casscf_cubic_response`'s
//! groups k = 2, 1 and 0 at s's one-hot weights over the average's λ^x,
//! [`RootStoreS`] the state-specific `df_hessian` body at root s alone for
//! its store, and [`RootThirdS`] the `df_cubic` step's k = 3 by `k3` and,
//! at [`AVERAGED_ROOT`], by `k3_averaged` too, each run its own step;
//! root I's with z, [`ZxS`]'s z^x and [`ZS`]'s z of the mix, by
//! [`ZCubicS`] and [`ZThirdS`] (`k3_average`, then `k3_averaged`). At
//! [`Thirds::Rho`], beside every root's, [`ERhoS`] runs E_ρ's groups by
//! `mixture` at [`rho`]'s seeded ρ. [`one_coordinate`] is the plan the
//! dynamic cubic's cases share, built once for the binary.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::testing::Seeded;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Read, Slot, Step, StepStreams, View,
};
use fb_core_gpu::testing::{self, download_at, upload_at};
use fb_integrals::df_eri::{ActiveSpaceInto, Bases, EriDims, EriManager, PassSize};
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::response::{self as cubic_response, Response as CubicResponse};
use fb_mcscf::derivative::Point;
use fb_mcscf::df_cubic::{
    K2Average, K2Inputs, K2Spans, K3Average, K3AverageInputs, K3AverageInto, K3AverageSpans,
    K3Inputs, K3Spans, K10Inputs, K10Spans, ResponseSpans, k0, k1, k2_averaged, k3, k3_average,
    k3_averaged, k3_least, mixture, response_least,
};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, CpInputs, CpOutput, CpStacks, CpTenants, CpZ, DYNAMIC_TERMS,
    FIELD_TERMS, FirstDerivatives, HessianStacks, ResponseZ, body, cp_columns, cp_layout,
    cp_response_with, path_hessian, root_path, stack_columns, total,
};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::zvector::{Lambda, Solved, response_tolerance_for, rotating_pairs};
use fb_mcscf::{derivative, dynamic_response, exy, hessian_explicit, sa_terms};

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
pub(crate) const BODY_ROOT: usize = 0;
/// The root whose k = 3 [`RootThirdS`] also runs by `k3_averaged` at
/// z = 0: the root s ≠ [`BODY_ROOT`], whose D_xyz E_s the mix reads.
pub(crate) const AVERAGED_ROOT: usize = 1;

fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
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
    pub(crate) beta: f64,
    /// The committed C, `n_ao × n_mo` in the tree's AO order, and roots,
    /// full layout, side by side.
    c: Vec<f64>,
    ci: Vec<f64>,
    /// The file's weights, which lay out the body's spans (every pair
    /// rotates at them, as at the converged ones).
    weights: Vec<f64>,
    /// [`At`]'s z, planted phase and mix.
    z: Option<[Vec<f64>; 3]>,
    flipped: Option<usize>,
    mix: Option<Vec<f64>>,
    /// syevd's work at n_mo, the CI's subspace's.
    lwork: usize,
    pool: HostPool,
    /// Whether [`CpS`] solves the CP columns alone.
    columns_only: bool,
    /// How [`ZxS`] takes the cubic's z^x, at a harness's point.
    cubic: Option<Weighting>,
    /// The coordinates [`RootCubicS`] runs k = 2 over, one at a time, and
    /// k = 0 over as a set.
    pub(crate) coordinates: Vec<usize>,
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
    /// `2 s + 1`, of up to three roots.
    root_bodies: [Slot<RootBody>; 6],
    root_paths: [Slot<RootPath>; 3],
    root_cubics: [Slot<RootCubic>; 2],
    root_stores: [Slot<RootStore>; 2],
    /// [`RootThirdS`]' runs, root s's by `k3` at `s` and by
    /// `k3_averaged` at `2 + s`.
    root_thirds: [Slot<RootThird>; 4],
    /// [`ZCubicS`]' and [`ZThirdS`]' runs, root I's with z.
    z_cubic: Slot<RootCubic>,
    z_third: Slot<ZThird>,
    /// [`MixThirdS`]' run.
    mix_third: Slot<ZThird>,
    /// [`ERhoS`]' run.
    e_rho: Slot<ERho>,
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
        out.staging = Some(upload_at(
            held.gpu(0).stream(),
            &s.metric,
            &mut out.metric,
            0,
            staging,
        )?);
        out.manager.build(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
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
        EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, RING)),
        derivative::least(d, &s.aux, (n, nc, a)),
        EriManager::jk_derivative_least(d, &s.aux, 2, s.n_atom()),
        hessian_explicit::least(d, &s.aux, (nc, a), gpus),
        hessian_explicit::rotated_least(d, &s.aux, (n, nc, a), gpus),
        exy::least(d, n),
        EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2 * nx, RING)),
        sa_terms::least(d, &s.aux, n),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// What [`ZS`] read back: the roots at the committed orbitals and every
/// root's response, `casscf_response`'s with dynamic weights.
#[derive(Clone, Default)]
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
    #[expect(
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
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.c, &mut out.c, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.ci, &mut out.start, 0, staging)?;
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
        let (h_eff, staging_back) =
            download_at(held.gpu(0).stream(), &into.h_eff, (0, a * a), staging)?;
        let (eri, staging_back) =
            download_at(held.gpu(0).stream(), &into.eri, (0, a.pow(4)), staging_back)?;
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
        if let Some(root) = s.flipped {
            let at = root * s.dim();
            let on_gpu = part(&out.roots, at, s.dim());
            let (mut c, back) = download_at(held.gpu(0).stream(), &on_gpu, (0, s.dim()), staging)?;
            if c.iter().zip(&s.ci[at..]).map(|(u, v)| u * v).sum::<f64>() > 0.0 {
                c.iter_mut().for_each(|x| *x = -*x);
            }
            staging = upload_at(held.gpu(0).stream(), &c, &mut out.roots, at, back)?;
        }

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
        (got.gradients, staging) = download_at(
            held.gpu(0).stream(),
            &out.gradients,
            (0, count * nroots),
            staging,
        )?;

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
        (z_o, staging) = download_at(held.gpu(0).stream(), &out.z_o, (0, count * nroots), staging)?;
        (z_c, staging) = download_at(held.gpu(0).stream(), &out.z_c, (0, block * nroots), staging)?;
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
            (mix_o, staging) = download_at(held.gpu(0).stream(), &out.mix_o, (0, count), staging)?;
            (mix_c, staging) = download_at(held.gpu(0).stream(), &out.mix_c, (0, block), staging)?;
            got.mixes[root] = (v, [mix_o, mix_c, mix_theta]);
        }
        if let Some(z) = &s.z {
            // z_r and Θ_sr are the caller's roots', each odd in its phase,
            // and this solve's c_r may be −1 times it.
            let (roots, end) = download_at(held.gpu(0).stream(), &out.roots, (0, block), staging)?;
            staging = end;
            let phases: Vec<f64> = (roots.chunks(block / nroots))
                .zip(s.ci.chunks(block / nroots))
                .map(|(mine, theirs)| {
                    let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
                    assert!(
                        (overlap.abs() - 1.0).abs() < 1e-8,
                        "the caller's root is not the plan's: overlap {overlap}"
                    );
                    overlap.signum()
                })
                .collect();
            let mut z = z.clone();
            for (rows, phase) in z[1].chunks_mut(block / nroots).zip(&phases) {
                rows.iter_mut().for_each(|x| *x *= phase);
            }
            let ordered = (0..nroots).flat_map(|r| (r + 1..nroots).map(move |s| (r, s)));
            for (x, (r, s)) in z[2].iter_mut().zip(ordered) {
                *x *= phases[r] * phases[s];
            }
            staging = upload_at(held.gpu(0).stream(), &z[0], &mut out.mix_o, 0, staging)?;
            staging = upload_at(held.gpu(0).stream(), &z[1], &mut out.mix_c, 0, staging)?;
            got.mixes[BODY_ROOT].1 = z.clone();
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
            (&mut Layout::new(), &mut Layout::new()),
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
            (&mut Layout::new(), &mut Layout::new()),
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
            (&mut Layout::new(), &mut Layout::new()),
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
    const NAME: &'static str = [
        "root_body_0",
        "root_body_0z",
        "root_body_1",
        "root_body_1z",
        "root_body_2",
        "root_body_2z",
    ][RUN];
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
            (&mut Layout::new(), &mut Layout::new()),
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
/// G_S^x [`RootBodyS`]' run `RUN`, root `S`'s with z (`2 S + 1`).
#[derive(Clone, Copy)]
pub(crate) struct RootPathS<const S: usize, const RUN: usize>;

impl<const S: usize, const RUN: usize> Step<Run> for RootPathS<S, RUN> {
    const NAME: &'static str = ["root_path_0", "root_path_1", "root_path_2"][S];
    type Output = RootPath;
    type Reads = (EriS, ZS, CpS, ZxS, RootBodyS<RUN>);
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
            (&mut Layout::new(), &mut Layout::new()),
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
        let root = &view.read(RootBodyS::<RUN>).body;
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

/// The ERI buffer's least for [`RootCubicS`], [`RootStoreS`] and
/// [`RootThirdS`]: [`least`]'s and the cubic's bodies'.
fn third_least(s: &Shared, gpus: usize) -> (usize, usize) {
    let (n, _, a) = s.orbitals;
    let calls = [
        least(s, gpus),
        response_least(&s.dims, &s.aux, s.orbitals, gpus),
        k3_least(&s.dims, &s.aux, s.orbitals, gpus),
        EriManager::active_space_least(&s.dims, (n, a), RING),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// λ^x's coordinates' columns from [`CpS`]'s, each in the operator's
/// layout at the weights: the packed pairs, every root's CI part, then Θ.
fn lambda_columns(s: &Shared, cp: &Cp) -> Vec<f64> {
    let (count, block, n3) = (s.count(), s.dim() * s.roots(), 3 * s.n_atom());
    let [l_o, l_c, l_t] = &cp.lambda;
    let theta = l_t.len() / stack_columns(s.n_atom());
    (0..n3)
        .flat_map(|x| {
            let o = &l_o[x * count..][..count];
            let c = &l_c[x * block..][..block];
            let t = &l_t[x * theta..][..theta];
            o.iter().chain(c).chain(t).copied()
        })
        .collect()
}

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.n_atom();
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}

/// [`RootCubicS`]' groups and the RDMs it read back.
pub(crate) struct RootCubic {
    /// e2, e1 and e0, `(3 n_atom)³` each at `(x 3 n_atom + y) 3 n_atom + z`;
    /// k = 2 and k = 0 over [`Shared`]'s coordinates alone.
    pub(crate) got: [Vec<f64>; 3],
    /// The root's γ and Γ, then the average's at the converged weights.
    rdms: [(Vec<f64>, Vec<f64>); 2],
    /// Each group's seconds, k = 2 first.
    pub(crate) seconds: [f64; 3],
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at the root, then at the average.
    matrices: [[DeviceBuf<f64>; 4]; 2],
    gamma: [DeviceBuf<f64>; 2],
    gamma2: [DeviceBuf<f64>; 2],
    m1: DeviceBuf<f64>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(K2Spans, K10Spans, common::Tables)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

/// [`RootCubicS`]' and [`ZCubicS`]' `mem_budget` at root `root`: K2Spans,
/// K10Spans past it and the tables past both, in one lease.
fn cubic_budget(s: &Shared, budget: &Budget<'_>, root: usize) -> Result<RootCubic> {
    let n = s.dims.n_ao;
    let (m, _, a) = s.orbitals;
    let (q, atoms) = (s.dims.n_aux, s.n_atom());
    let average = (&s.weights[..], root);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let k2 = K2Spans::averaged(
        (&mut device, &mut pinned),
        (&s.dims, atoms),
        s.orbitals,
        (&s.sets.0, &s.sets.1),
        average,
        atoms,
    )?;
    let k10 = K10Spans::new(
        (&mut device, &mut pinned),
        (&s.dims, atoms),
        s.orbitals,
        &s.sets,
        atoms,
        Some(average),
    )?;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(k10.bytes().0);
    let _: Span<u8> = pinned.span(k10.bytes().1);
    let tables = common::Tables::new(&mut device, &s.dims, (&s.sets.0, &s.sets.1), (m, a))?;
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    lock_eri_and_every_gpu(budget);
    let strings =
        DeviceStringSet::staging_len(&s.sets.0).max(DeviceStringSet::staging_len(&s.sets.1));
    let dev = |len: usize| budget.device(0, len);
    Ok(RootCubic {
        got: [0; 3].map(|_| Vec::new()),
        rdms: [0; 2].map(|_| (Vec::new(), Vec::new())),
        seconds: [0.0; 3],
        integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
        matrices: [0, 1].map(|_| [m * m, m * m, m * m, s.count()].map(dev)),
        gamma: [a * a; 2].map(dev),
        gamma2: [a.pow(4); 2].map(dev),
        m1: dev(3 * q * q),
        fock_scratch: dev(fock::scratch_len(n, m, a)),
        rdm_scratch: dev(rdm::scratch_len(a, s.dim())),
        slab: vec![f64::NAN; q * a * m],
        spans: Some((k2, k10, tables)),
        staging: Some(
            budget.pinned(
                0,
                [n * m, n * n, 3 * q * q, a.pow(4)]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
            ),
        ),
        strings_staging: Some(budget.pinned(0, strings)),
    })
}

/// [`RootCubicS`]' and [`ZCubicS`]' `compute` at root `root`, z and z^x
/// `multipliers` (z one column and z^x one a coordinate, in the
/// operator's layout at the weights), else zero.
#[expect(clippy::too_many_lines, reason = "the two points, then the calls")]
fn cubic_groups(
    out: &mut RootCubic,
    (s, eri, z, cp): (&Shared, &Eri, &Roots, &Cp),
    held: &mut Held<'_>,
    lease: &Lease<'_>,
    root: usize,
    multipliers: Option<[&[f64]; 2]>,
) -> Status {
    let (k2, k10, tables) = out.spans.take().expect("laid out once");
    let (mut k2, mut k10) = (k2.carve(lease), k10.carve(lease));
    let tables = tables.carve(lease, (&s.sets.0, &s.sets.1));
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let (m, nc, a) = s.orbitals;
    let (r, block, n3) = (s.roots(), s.dim() * s.roots(), 3 * s.n_atom());
    let manager = &eri.manager;
    let mut m1 = vec![0.0; 3 * q * q];
    metric_derivative_into(&s.aux, &mut m1);
    let mut staging = out.staging.take().expect("the staging is home");
    staging = upload_at(held.gpu(0).stream(), &m1, &mut out.m1, 0, staging)?;
    let fit = (part(&eri.metric, 0, q * q), part(&out.m1, 0, 3 * q * q));
    let (sx, hx) = one_electron(s);
    let charges = point_charges(&s.molecule);
    let mut sets = tables.sets;
    let mut sigma = tables.response;
    let mut work = tables.work;
    let mut strings = out.strings_staging.take().expect("the staging is home");
    for (device, set) in [(&mut sets.0, &s.sets.0), (&mut sets.1, &s.sets.1)] {
        strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
    }
    out.strings_staging = Some(strings);
    let (h, c) = (part(&z.h, 0, n * n), part(&z.c, 0, n * m));
    let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(h_eff, 0, a * a),
        eri: part_mut(eri_aa, 0, a.pow(4)),
        ppaa: part_mut(ppaa, 0, m * m * a * a),
        papa: part_mut(papa, 0, m * m * a * a),
    };
    let e_core = manager.active_space(
        &s.dims,
        &s.basis,
        held,
        (h, c, m),
        (nc, a),
        nuclear_repulsion_energy(&s.molecule),
        (&mut work, &mut out.slab),
        &mut into,
    )?;
    // The root's RDMs and F at its one-hot weights, then the average's.
    let mut one_hot = vec![0.0; r];
    one_hot[root] = 1.0;
    let mut built = Vec::new();
    for (k, ((weights, matrices), (gamma, gamma2))) in [&one_hot, &z.got.weights]
        .into_iter()
        .zip(&mut out.matrices)
        .zip(out.gamma.iter_mut().zip(&mut out.gamma2))
        .enumerate()
    {
        rdm::rdm12(
            held.gpu(0),
            (&sets.0, &sets.1),
            CiLayout::Full,
            weights,
            &part(&z.roots, 0, block),
            &mut part_mut(gamma, 0, a * a),
            &mut part_mut(gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        let [inactive, active, generalized, gradient] = matrices;
        let mut fock_at = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, s.count()),
        };
        let (_, back) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut fock_at,
        )?;
        let (g1, back) = download_at(held.gpu(0).stream(), gamma, (0, a * a), back)?;
        let (g2, back) = download_at(held.gpu(0).stream(), gamma2, (0, a.pow(4)), back)?;
        staging = back;
        out.rdms[k] = (g1, g2);
        built.push((fock_at, (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4)))));
    }
    out.staging = Some(staging);
    let point_at = |k: usize, weights| Point {
        c,
        h,
        fock: &built[k].0,
        integrals: (
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        rdms: built[k].1,
        roots: part(&z.roots, 0, block),
        weights,
    };
    let (point, average) = (point_at(0, &one_hot), point_at(1, &z.got.weights));
    let lambda = lambda_columns(s, cp);
    let zeros = (vec![0.0; lambda.len() / n3], vec![0.0; lambda.len()]);
    let [z_column, zx] = multipliers.unwrap_or([&zeros.0, &zeros.1]);
    let input = K2Inputs {
        basis: (&s.basis, &s.aux),
        charges: &charges,
        point: &point,
        active: (e_core, &into),
        rdms: (&out.rdms[0].0, &out.rdms[0].1),
        fit,
        first: (&sx, &hx),
        lambda: &lambda,
    };
    let average = K2Average {
        point: &average,
        rdms: (&out.rdms[1].0, &out.rdms[1].1),
        z: z_column,
        zx,
    };
    let mut got = [0; 3].map(|_| vec![0.0; n3.pow(3)]);
    let [e2, e1, e0] = &mut got;
    let started = Instant::now();
    let sets = (&sets.0, &sets.1);
    for &x in &s.coordinates {
        k2_averaged(
            manager,
            &s.dims,
            held,
            (&mut k2, &mut sigma, sets),
            &input,
            &average,
            x..x + 1,
            e2,
        )?;
    }
    let operators = K10Inputs {
        basis: input.basis,
        h_c: (h, c),
        roots: part(&z.roots, 0, block),
        first: input.first,
        m1: fit.1,
        lambda: &lambda,
        z: Some((z_column, zx)),
    };
    out.seconds[0] = started.elapsed().as_secs_f64();
    let started = Instant::now();
    k1(
        manager,
        &s.dims,
        held,
        (&mut k10, sets),
        &operators,
        s.coordinates.iter().copied(),
        e1,
    )?;
    out.seconds[1] = started.elapsed().as_secs_f64();
    let started = Instant::now();
    k0(
        manager,
        &s.dims,
        held,
        (&mut k10, sets),
        &operators,
        s.coordinates.iter().copied(),
        e0,
    )?;
    out.seconds[2] = started.elapsed().as_secs_f64();
    out.got = got;
    Ok(())
}

/// `casscf_cubic_response`'s groups k = 2, 1 and 0 of root `S` of the
/// average at z = z^x = 0, D_xyz E_S's share past k = 3: `k2_averaged`
/// and `k0` over [`Shared`]'s coordinates and `k1`, laid out at root `S` of
/// the file's weights, one past the other, the points at its one-hot
/// weights and at the converged weights, over [`CpS`]'s λ^x.
#[derive(Clone, Copy)]
pub(crate) struct RootCubicS<const S: usize>;

impl<const S: usize> Step<Run> for RootCubicS<S> {
    const NAME: &'static str = ["root_cubic_0", "root_cubic_1"][S];
    type Output = RootCubic;
    type Reads = (EriS, ZS, CpS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<RootCubic> {
        &bus.root_cubics[S]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<RootCubic> {
        cubic_budget(s, budget, S)
    }

    fn compute(
        out: &mut RootCubic,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z, cp) = (view.read(EriS), view.read(ZS), view.read(CpS));
        cubic_groups(out, (s, &eri, &z, &cp), held, lease, S, None)
    }

    no_files!();
}

/// [`ERhoS`]' groups at its ρ.
pub(crate) struct ERho {
    /// ρ, [`rho`]'s over the roots.
    pub(crate) rho: Vec<f64>,
    /// e2, e1 and e0 of E_ρ, `(3 n_atom)³` each at `(x 3 n_atom + y)
    /// 3 n_atom + z`; k = 2 and k = 0 over [`Shared`]'s coordinates alone.
    pub(crate) got: [Vec<f64>; 3],
    pub(crate) seconds: f64,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at each root's one-hot weights.
    matrices: Vec<[DeviceBuf<f64>; 4]>,
    /// Each root's γ and Γ.
    gamma: Vec<[DeviceBuf<f64>; 2]>,
    m1: DeviceBuf<f64>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(ResponseSpans, common::Tables)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

/// [`ERhoS`]' seeded ρ over `roots` roots, entries of alternating sign
/// and magnitudes in [0.25, 1): no mixture.
pub(crate) fn rho(roots: usize) -> Vec<f64> {
    let mut state = Seeded::lcg64(5219);
    (0..roots)
        .map(|s| {
            let u = 0.5 * (state.next_f64() + 1.0);
            let sign = if s % 2 == 0 { 1.0 } else { -1.0 };
            sign * (0.25 + 0.75 * u)
        })
        .collect()
}

/// E_ρ's groups k = 2, 1 and 0 at z = 0 by `fb_mcscf::df_cubic::mixture`
/// at [`rho`]'s ρ over [`CpS`]' λ^x, every pair's rotation a parameter
/// (at the dynamic weights every pair rotates, so the operator's layout
/// is [`Rotations::Every`]'s), each root's point and RDMs at its one-hot
/// weights; k = 2 and k = 0 over [`Shared`]'s coordinates.
#[derive(Clone, Copy)]
pub(crate) struct ERhoS;

impl Step<Run> for ERhoS {
    const NAME: &'static str = "e_rho";
    type Output = ERho;
    type Reads = (EriS, ZS, CpS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ERho> {
        &bus.e_rho
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ERho> {
        let n = s.dims.n_ao;
        let (m, _, a) = s.orbitals;
        let (q, atoms, r) = (s.dims.n_aux, s.n_atom(), s.roots());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let spans = ResponseSpans::mixture(
            (&mut device, &mut pinned),
            (&s.dims, atoms),
            s.orbitals,
            &s.sets,
            r,
            atoms,
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.sets.0, &s.sets.1), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let strings =
            DeviceStringSet::staging_len(&s.sets.0).max(DeviceStringSet::staging_len(&s.sets.1));
        let dev = |len: usize| budget.device(0, len);
        Ok(ERho {
            rho: rho(r),
            got: [0; 3].map(|_| Vec::new()),
            seconds: 0.0,
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: (0..r)
                .map(|_| [m * m, m * m, m * m, s.count()].map(dev))
                .collect(),
            gamma: (0..r).map(|_| [a * a, a.pow(4)].map(dev)).collect(),
            m1: dev(3 * q * q),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, s.dim())),
            slab: vec![f64::NAN; q * a * m],
            spans: Some((spans, tables)),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, 3 * q * q, a.pow(4)]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[expect(clippy::too_many_lines, reason = "each root's point, then the call")]
    fn compute(
        out: &mut ERho,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z, cp) = (view.read(EriS), view.read(ZS), view.read(CpS));
        let (spans, tables) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let tables = tables.carve(lease, (&s.sets.0, &s.sets.1));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (r, block, n3) = (s.roots(), s.dim() * s.roots(), 3 * s.n_atom());
        assert_eq!(
            Rotations::Unequal.slots(&z.got.weights),
            Rotations::Every.slots(&z.got.weights),
            "every pair rotates at the dynamic weights"
        );
        let manager = &eri.manager;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &m1, &mut out.m1, 0, staging)?;
        let fit = (part(&eri.metric, 0, q * q), part(&out.m1, 0, 3 * q * q));
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.molecule);
        let mut sets = tables.sets;
        let mut sigma = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.sets.0), (&mut sets.1, &s.sets.1)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let (h, c) = (part(&z.h, 0, n * n), part(&z.c, 0, n * m));
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (h, c, m),
            (nc, a),
            nuclear_repulsion_energy(&s.molecule),
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        // Each root's RDMs and F at its one-hot weights.
        let one_hot: Vec<Vec<f64>> = (0..r)
            .map(|root| (0..r).map(|k| f64::from(u8::from(k == root))).collect())
            .collect();
        let (mut built, mut rdms) = (Vec::new(), Vec::new());
        for ((weights, matrices), [gamma, gamma2]) in
            one_hot.iter().zip(&mut out.matrices).zip(&mut out.gamma)
        {
            rdm::rdm12(
                held.gpu(0),
                (&sets.0, &sets.1),
                CiLayout::Full,
                weights,
                &part(&z.roots, 0, block),
                &mut part_mut(gamma, 0, a * a),
                &mut part_mut(gamma2, 0, a.pow(4)),
                &mut out.rdm_scratch,
            )?;
            let [inactive, active, generalized, gradient] = matrices;
            let mut fock_at = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, s.count()),
            };
            let (_, back) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut fock_at,
            )?;
            let (g1, back) = download_at(held.gpu(0).stream(), gamma, (0, a * a), back)?;
            let (g2, back) = download_at(held.gpu(0).stream(), gamma2, (0, a.pow(4)), back)?;
            staging = back;
            rdms.push((g1, g2));
            built.push((fock_at, (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4)))));
        }
        out.staging = Some(staging);
        let points: Vec<Point<'_>> = (built.iter().zip(&one_hot))
            .map(|(built, weights)| Point {
                c,
                h,
                fock: &built.0,
                integrals: (
                    part(&into.ppaa, 0, m * m * a * a),
                    part(&into.papa, 0, m * m * a * a),
                ),
                rdms: built.1,
                roots: part(&z.roots, 0, block),
                weights,
            })
            .collect();
        let lambda = lambda_columns(s, &cp);
        let inputs: Vec<K2Inputs<'_>> = (points.iter().zip(&rdms))
            .map(|(point, (g1, g2))| K2Inputs {
                basis: (&s.basis, &s.aux),
                charges: &charges,
                point,
                active: (e_core, &into),
                rdms: (g1, g2),
                fit,
                first: (&sx, &hx),
                lambda: &lambda,
            })
            .collect();
        let mut got = [0; 3].map(|_| vec![0.0; n3.pow(3)]);
        let [e2, e1, e0] = &mut got;
        let started = Instant::now();
        mixture(
            manager,
            &s.dims,
            held,
            (&mut tenants, &mut sigma, (&sets.0, &sets.1)),
            (&inputs, &out.rho),
            s.coordinates.iter().copied(),
            [e2, e1, e0],
        )?;
        out.seconds = started.elapsed().as_secs_f64();
        out.got = got;
        Ok(())
    }

    no_files!();
}

/// [`RootStoreS`]' state-specific body at one root: its F\[I^(x)\] stack
/// at the head, the store and its partner, W_PQ, D and W.
pub(crate) struct RootStore {
    stacks: [Vec<f64>; 4],
    hamiltonian: Vec<f64>,
    field_connection: Vec<f64>,
    pieces: Vec<f64>,
    w_pq: Vec<f64>,
    densities: Vec<f64>,
    store: [Vec<f64>; 2],
    spans: Option<BodySpans>,
}

/// `df_hessian`'s state-specific body at root `S` alone, weight 1 over
/// its one CI vector: the gradient's store `k3` reads at the root's
/// density, which an average's body does not keep.
#[derive(Clone, Copy)]
pub(crate) struct RootStoreS<const S: usize>;

impl<const S: usize> Step<Run> for RootStoreS<S> {
    const NAME: &'static str = ["root_store_0", "root_store_1"][S];
    type Output = RootStore;
    type Reads = (EriS, ZS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<RootStore> {
        &bus.root_stores[S]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<RootStore> {
        let (m, nc, a) = s.orbitals;
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.n_atom());
        let spans = BodySpans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            (nc, a),
            &s.sets,
            n_atom,
            (&[1.0], false),
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let (nx, n3) = (stack_columns(n_atom), 3 * n_atom);
        Ok(RootStore {
            stacks: [nx * m * m, nx * s.count(), nx * s.dim(), 0].map(|len| vec![0.0; len]),
            hamiltonian: vec![0.0; nx],
            field_connection: vec![0.0; 3 * n3],
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; q * q],
            densities: vec![0.0; 2 * n * n],
            store: [(); 2].map(|()| vec![0.0; q * (nc + a).pow(2)]),
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut RootStore,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z) = (view.read(EriS), view.read(ZS));
        let (m, nc, a) = s.orbitals;
        let (n, n_atom, dim) = (s.dims.n_ao, s.n_atom(), s.dim());
        let RootStore {
            stacks: [fock, rhs_o, rhs_c, rhs_t],
            hamiltonian,
            field_connection,
            pieces,
            w_pq,
            densities,
            store: [store, partner],
            spans,
        } = out;
        let into = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: rhs_t,
                hamiltonian,
                root_rhs: [&mut [], &mut [], &mut []],
                roots: [&mut [], &mut [], &mut [], &mut []],
                n_roots: 1,
                walked: false,
                z_g_x: &mut [],
                energy_x: &mut [],
                field_connection,
            },
            terms: pieces,
            w_pq,
            densities,
            store: (store, partner),
        };
        let input = BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            space: (nc, a),
            sets: &s.sets,
            most: n_atom,
            h_c: (part(&z.h, 0, n * n), part(&z.c, 0, n * m)),
            roots: (part(&z.roots, S * dim, dim), &[1.0], &z.got.energies[S..=S]),
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            origin: ORIGIN,
            metric: part(&eri.metric, 0, s.dims.n_aux * s.dims.n_aux),
            one_hot: &[1.0],
            dynamic: false,
            z: None,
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

/// [`RootThirdS`]' group k = 3 of one root and its seconds.
pub(crate) struct RootThird {
    /// `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`.
    pub(crate) e3: Vec<f64>,
    pub(crate) seconds: f64,
    /// The layout and, by `k3_averaged`, K's span past it.
    spans: Option<(K3Spans, Option<Span<f64>>)>,
}

/// The `df_cubic` step's group k = 3 of root `S` at z = 0, D_xyz E_S's
/// share, at [`RootCubicS`]' RDMs of the root and [`RootStoreS`]'
/// F\[I^(x)\]: by `k3` over that body's store, W_PQ, D and W, or with
/// `AVERAGED` by `k3_averaged` with z's share zero, no transition and
/// K = 0, so F\[I^(x)\] at the average and its derivative along K are
/// never moved and are passed as the root's and zero. Each run is its own
/// step: a lease's carves are never freed.
#[derive(Clone, Copy)]
pub(crate) struct RootThirdS<const S: usize, const AVERAGED: bool>;

impl<const S: usize, const AVERAGED: bool> Step<Run> for RootThirdS<S, AVERAGED> {
    const NAME: &'static str = [
        ["root_third_0", "root_third_1"],
        ["root_third_averaged_0", "root_third_averaged_1"],
    ][AVERAGED as usize][S];
    type Output = RootThird;
    type Reads = (EriS, ZS, RootStoreS<S>, RootCubicS<S>);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<RootThird> {
        &bus.root_thirds[2 * usize::from(AVERAGED) + S]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<RootThird> {
        let n_atom = s.n_atom();
        let (spans, kappa) = if AVERAGED {
            let spans = K3Spans::averaged(
                (&mut Layout::new(), &mut Layout::new()),
                (&s.dims, n_atom),
                s.orbitals,
                &s.sets,
                n_atom,
            )?;
            let mut device = Layout::new();
            let _: Span<u8> = device.span(spans.bytes().0);
            let kappa = device.span(s.orbitals.0 * s.orbitals.0);
            budget.scratch(0, Kind::Device, device.bytes());
            (spans, Some(kappa))
        } else {
            let spans = K3Spans::new(
                (&mut Layout::new(), &mut Layout::new()),
                (&s.dims, n_atom),
                s.orbitals,
                &s.sets,
                n_atom,
            )?;
            budget.scratch(0, Kind::Device, spans.bytes().0);
            (spans, None)
        };
        budget.scratch(0, Kind::Pinned, spans.bytes().1);
        lock_eri_and_every_gpu(budget);
        Ok(RootThird {
            e3: vec![f64::NAN; (3 * n_atom).pow(3)],
            seconds: 0.0,
            spans: Some((spans, kappa)),
        })
    }

    fn compute(
        out: &mut RootThird,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z) = (view.read(EriS), view.read(ZS));
        let (products, cubic) = (view.read(RootStoreS::<S>), view.read(RootCubicS::<S>));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, _, a) = s.orbitals;
        let (gamma, gamma2) = &cubic.rdms[0];
        let fock_x = &products.stacks[0][..3 * s.n_atom() * m * m];
        let input = K3Inputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            h_c: (part(&z.h, 0, n * n), part(&z.c, 0, n * m)),
            metric: part(&eri.metric, 0, q * q),
            rdms: (gamma, gamma2, 1.0),
            store: (&products.store[0], &products.store[1]),
            w_pq: &products.w_pq,
            densities: &products.densities,
            fock_x,
        };
        let (spans, kappa) = out.spans.take().expect("the spans are home");
        let first = (&s.pool, &Built(s) as &dyn FirstDerivatives);
        let start = Instant::now();
        match kappa {
            None => k3(
                &eri.manager,
                &s.dims,
                held,
                (spans, lease),
                first,
                &input,
                s.coordinates.iter().copied(),
                &mut out.e3,
            )?,
            Some(kappa) => {
                let mut kappa = lease.device(0, kappa);
                held.gpu(0).stream().zero(&mut kappa)?;
                let zeros = vec![0.0; fock_x.len()];
                let (gamma_t, gamma2_t) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
                let (average_g, average_g2) = &cubic.rdms[1];
                let average = K3Average {
                    transition: (&gamma_t, &gamma2_t),
                    fock_x_transition: &zeros,
                    rdms: (average_g, average_g2),
                    kappa: part(&kappa, 0, m * m),
                    fock_x: (fock_x, &zeros),
                };
                k3_averaged(
                    &eri.manager,
                    &s.dims,
                    held,
                    (spans, lease),
                    first,
                    &input,
                    &average,
                    s.coordinates.iter().copied(),
                    &mut out.e3,
                )?;
            }
        }
        out.seconds = start.elapsed().as_secs_f64();
        Ok(())
    }

    no_files!();
}

/// Root I's z, one column, and z^x, one a coordinate, in the operator's
/// layout at the weights: [`ZS`]'s multipliers of [`BODY_ROOT`]'s mix and
/// [`ZxS`]'s columns.
fn multipliers(s: &Shared, z: &Roots, zx: &Zx) -> [Vec<f64>; 2] {
    let (count, block, n3) = (s.count(), s.dim() * s.roots(), 3 * s.n_atom());
    let (_, [z_o, z_c, theta]) = &z.got.mixes[BODY_ROOT];
    let column: Vec<f64> = z_o.iter().chain(z_c).chain(theta).copied().collect();
    let [x_o, x_c, x_t] = &zx.zx;
    let pairs = x_t.len() / n3;
    let columns = (0..n3)
        .flat_map(|x| {
            let o = &x_o[x * count..][..count];
            let c = &x_c[x * block..][..block];
            let t = &x_t[x * pairs..][..pairs];
            o.iter().chain(c).chain(t).copied()
        })
        .collect();
    [column, columns]
}

/// [`RootCubicS`] at [`BODY_ROOT`] with z and z^x: root I's groups
/// k = 2, 1 and 0, D_xyz E_I + Σ_r w_r a_{r,xyz}'s share past k = 3, z of
/// [`ZS`]'s mix and z^x [`ZxS`]'s.
#[derive(Clone, Copy)]
pub(crate) struct ZCubicS;

impl Step<Run> for ZCubicS {
    const NAME: &'static str = "root_cubic_z";
    type Output = RootCubic;
    type Reads = (EriS, ZS, CpS, ZxS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<RootCubic> {
        &bus.z_cubic
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<RootCubic> {
        cubic_budget(s, budget, BODY_ROOT)
    }

    fn compute(
        out: &mut RootCubic,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, z, cp) = (view.read(EriS), view.read(ZS), view.read(CpS));
        let [column, columns] = multipliers(s, &z, &view.read(ZxS));
        let z_terms = Some([&column[..], &columns[..]]);
        cubic_groups(out, (s, &eri, &z, &cp), held, lease, BODY_ROOT, z_terms)
    }

    no_files!();
}

/// [`ZThirdS`]' group k = 3 of root I with z's share, and the share's
/// seconds and k = 3's.
pub(crate) struct ZThird {
    /// `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`.
    pub(crate) e3: Vec<f64>,
    pub(crate) seconds: [f64; 2],
    kappa: DeviceBuf<f64>,
    /// `k3_average`'s layout and `k3_averaged`'s past it.
    spans: Option<(K3AverageSpans, K3Spans)>,
    /// The strings' copies, past both.
    sets: Option<(Span<u64>, Span<u64>)>,
    strings: Option<PinnedBuf<u64>>,
    /// The mix's γ and Γ, `rdm12`'s work and their host end.
    mixed: Option<Mixed>,
}

/// The `df_cubic` step's group k = 3 at [`BODY_ROOT`] with z: z's share
/// by `k3_average` from [`ZS`]'s z of the mix at the converged weights,
/// then `k3_averaged` at root I's RDMs with [`RootStoreS`]' F\[I^(x)\] of
/// the root, the two laid one past the other in one lease.
#[derive(Clone, Copy)]
pub(crate) struct ZThirdS;

impl Step<Run> for ZThirdS {
    const NAME: &'static str = "root_third_z";
    type Output = ZThird;
    type Reads = (EriS, ZS, RootStoreS<BODY_ROOT>);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ZThird> {
        &bus.z_third
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ZThird> {
        third_budget(s, budget)
    }

    fn compute(
        out: &mut ZThird,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let products = view.read(RootStoreS::<BODY_ROOT>);
        let fock_x = &products.stacks[0][..3 * s.n_atom() * s.orbitals.0.pow(2)];
        z_third(
            out,
            (s, &view.read(EriS), &view.read(ZS)),
            held,
            lease,
            (None, fock_x),
        )
    }

    no_files!();
}

/// γ and Γ at a mix and `rdm12`'s work, then their host end.
type Mixed = ([DeviceBuf<f64>; 3], Option<PinnedBuf<f64>>);

/// [`ZThirdS`]' and [`MixThirdS`]' layouts.
fn third_budget(s: &Shared, budget: &Budget<'_>) -> Result<ZThird> {
    let (n_atom, m) = (s.n_atom(), s.orbitals.0);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let former = K3AverageSpans::new(
        (&mut device, &mut pinned),
        (&s.dims, n_atom),
        s.orbitals,
        &s.sets,
        &s.weights,
        n_atom,
    )?;
    let spans = K3Spans::averaged(
        (&mut device, &mut pinned),
        (&s.dims, n_atom),
        s.orbitals,
        &s.sets,
        n_atom,
    )?;
    let (alpha, beta) = &s.sets;
    let sets = (
        device.span(DeviceStringSet::staging_len(alpha)),
        device.span(DeviceStringSet::staging_len(beta)),
    );
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    lock_eri_and_every_gpu(budget);
    let strings = DeviceStringSet::staging_len(alpha).max(DeviceStringSet::staging_len(beta));
    Ok(ZThird {
        e3: vec![f64::NAN; (3 * n_atom).pow(3)],
        seconds: [0.0; 2],
        kappa: budget.device(0, m * m),
        spans: Some((former, spans)),
        sets: Some(sets),
        strings: Some(budget.pinned(0, strings)),
        mixed: s.mix.as_ref().map(|_| {
            let a = s.orbitals.2;
            let device = [a * a, a.pow(4), rdm::scratch_len(a, s.dim())];
            (
                device.map(|len| budget.device(0, len)),
                Some(budget.pinned(0, a.pow(4))),
            )
        }),
    })
}

/// Group k = 3 with [`ZS`]'s z of [`BODY_ROOT`]'s mix at the converged
/// weights: at root I's density or, given `rho`, at the roots' at those
/// weights, F\[I^(x)\] of it `moved`.
#[expect(
    clippy::too_many_lines,
    reason = "the call's operands and its tenants, named once for the two densities it runs at"
)]
fn z_third(
    out: &mut ZThird,
    (s, eri, z): (&Shared, &Eri, &Roots),
    held: &mut Held<'_>,
    lease: &Lease<'_>,
    (rho, moved): (Option<&[f64]>, &[f64]),
) -> Status {
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let (m, _, a) = s.orbitals;
    let (former, spans) = out.spans.take().expect("laid out once");
    let sets = out.sets.take().expect("laid out once");
    let (alpha, beta) = &s.sets;
    let mut device_sets = (
        DeviceStringSet::new(lease.device(0, sets.0), alpha),
        DeviceStringSet::new(lease.device(0, sets.1), beta),
    );
    let mut strings = out.strings.take().expect("the staging is home");
    for (device, set) in [(&mut device_sets.0, alpha), (&mut device_sets.1, beta)] {
        strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
    }
    out.strings = Some(strings);
    let (_, [z_o, z_c, theta]) = &z.got.mixes[BODY_ROOT];
    let column: Vec<f64> = z_o.iter().chain(z_c).chain(theta).copied().collect();
    let h_c = (part(&z.h, 0, n * n), part(&z.c, 0, n * m));
    let input = K3AverageInputs {
        basis: (&s.basis, &s.aux),
        h_c,
        e_nuc: nuclear_repulsion_energy(&s.molecule),
        sets: (&device_sets.0, &device_sets.1),
        roots: part(&z.roots, 0, s.dim() * s.roots()),
        weights: &z.got.weights,
        root: BODY_ROOT,
        z: &column,
        zeta: &[],
    };
    let stack = 3 * s.n_atom() * m * m;
    let pair = || (vec![f64::NAN; a * a], vec![f64::NAN; a.pow(4)]);
    let (mut root, mut transition, mut average) = (pair(), pair(), pair());
    let mut fock_x_transition = vec![f64::NAN; stack];
    let mut fock_x = (vec![f64::NAN; stack], vec![f64::NAN; stack]);
    let first = (&s.pool, &Built(s) as &dyn FirstDerivatives);
    let start = Instant::now();
    k3_average(
        &eri.manager,
        &s.dims,
        held,
        (former, lease),
        first,
        &input,
        K3AverageInto {
            root: (&mut root.0, &mut root.1),
            transition: (&mut transition.0, &mut transition.1),
            fock_x_transition: &mut fock_x_transition,
            average: (&mut average.0, &mut average.1),
            fock_x: (&mut fock_x.0, &mut fock_x.1),
            kappa: part_mut(&mut out.kappa, 0, m * m),
        },
    )?;
    out.seconds[0] = start.elapsed().as_secs_f64();
    // The mix's density in root I's place.
    if let Some(rho) = rho {
        let ([gamma, gamma2, work], end) = out.mixed.as_mut().expect("laid out for a mix");
        rdm::rdm12(
            held.gpu(0),
            (&device_sets.0, &device_sets.1),
            CiLayout::Full,
            rho,
            &part(&z.roots, 0, s.dim() * s.roots()),
            &mut part_mut(gamma, 0, a * a),
            &mut part_mut(gamma2, 0, a.pow(4)),
            work,
        )?;
        for (from, to) in [(&*gamma, &mut root.0), (&*gamma2, &mut root.1)] {
            let staging = end.take().expect("the staging is home");
            let (got, back) = download_at(held.gpu(0).stream(), from, (0, to.len()), staging)?;
            (*to, *end) = (got, Some(back));
        }
    }
    let input = K3Inputs {
        basis: (&s.basis, &s.aux),
        molecule: &s.molecule,
        h_c,
        metric: part(&eri.metric, 0, q * q),
        rdms: (&root.0, &root.1, 1.0),
        store: (&[], &[]),
        w_pq: &[],
        densities: &[],
        fock_x: moved,
    };
    let average = K3Average {
        transition: (&transition.0, &transition.1),
        fock_x_transition: &fock_x_transition,
        rdms: (&average.0, &average.1),
        kappa: part(&out.kappa, 0, m * m),
        fock_x: (&fock_x.0, &fock_x.1),
    };
    let start = Instant::now();
    k3_averaged(
        &eri.manager,
        &s.dims,
        held,
        (spans, lease),
        first,
        &input,
        &average,
        s.coordinates.iter().copied(),
        &mut out.e3,
    )?;
    out.seconds[1] = start.elapsed().as_secs_f64();
    Ok(())
}

/// [`ZThirdS`] at [`At`]'s mix in root I's place: the k = 3 of the
/// Lagrangian's relaxed density that a QD state's `df_cubic` takes, linear
/// in the mix and z, F\[I^(x)\] the mix of [`BodyS`]'s roots' own.
#[derive(Clone, Copy)]
pub(crate) struct MixThirdS;

impl Step<Run> for MixThirdS {
    const NAME: &'static str = "mix_third";
    type Output = ZThird;
    type Reads = (EriS, ZS, BodyS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ZThird> {
        &bus.mix_third
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = third_least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ZThird> {
        third_budget(s, budget)
    }

    fn compute(
        out: &mut ZThird,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let rho = s.mix.as_deref().expect("a plan with a mix");
        let body = view.read(BodyS);
        let stack = 3 * s.n_atom() * s.orbitals.0.pow(2);
        let per_root = body.roots[0].len() / s.roots();
        let mut fock_x = vec![0.0; stack];
        for (v, of) in rho.iter().zip(body.roots[0].chunks(per_root)) {
            fock_x.iter_mut().zip(of).for_each(|(o, x)| *o += v * x);
        }
        z_third(
            out,
            (s, &view.read(EriS), &view.read(ZS)),
            held,
            lease,
            (Some(rho), &fock_x),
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
    plan(name, beta, (basis, harness), Past::Columns)
}

/// [`fixed_point`] at the harness `harness`'s point at the dynamic
/// weights with each root's path: [`CpS`] the whole response, then
/// [`RootBodyS`] and [`RootPathS`] at each of the two roots.
pub(crate) fn paths_at(name: &str, beta: f64, (basis, harness): (&str, &str)) -> Plan<Run> {
    plan(
        name,
        beta,
        (basis, Some((harness, Weighting::Dynamic))),
        Past::Paths,
    )
}

/// [`fixed_point`] at the harness `harness`'s point at the dynamic
/// weights with roots' third derivatives, k = 2 and k = 0 over
/// `coordinates`:
/// [`CpS`] the CP columns alone, then the roots `which` names; at
/// [`Thirds::Whole`] as [`paths_at`] too.
pub(crate) fn thirds_at(
    name: &str,
    beta: f64,
    (basis, harness): (&str, &str),
    (coordinates, which): (&[usize], Thirds),
) -> Plan<Run> {
    plan(
        name,
        beta,
        (basis, Some((harness, Weighting::Dynamic))),
        Past::Thirds(coordinates.to_vec(), which),
    )
}

/// Which third derivatives [`thirds_at`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Thirds {
    /// [`AVERAGED_ROOT`]'s at z = 0: [`RootCubicS`], [`RootStoreS`] and
    /// [`RootThirdS`] by `k3` and by `k3_averaged`.
    One,
    /// [`Self::One`]'s and [`BODY_ROOT`]'s at z = 0 by `k3`.
    Every,
    /// Root I's with z: [`ZxS`], [`ZCubicS`], [`RootStoreS`] at
    /// [`BODY_ROOT`] and [`ZThirdS`].
    WithZ,
    /// Eq. dw's whole: [`Self::WithZ`]'s, every root's at z = 0 by `k3`
    /// alone, and [`paths_at`]'s, with [`CpS`] the whole response.
    Whole,
    /// E_ρ's: [`Self::Every`]'s and [`ERhoS`].
    Rho,
    /// Every one of them: [`Self::Whole`]'s, [`ERhoS`] and [`RootThirdS`]
    /// at [`AVERAGED_ROOT`] by `k3_averaged`.
    All,
}

/// [`thirds_at`] at `dw_casscf_cubic.json`'s point at β = 10 over
/// coordinate 2, the carbon's z, at [`Thirds::All`], run once for the
/// binary and kept on the host: the plan the dynamic cubic's cases share.
pub(crate) fn one_coordinate() -> &'static Kept {
    static KEPT: OnceLock<Kept> = OnceLock::new();
    KEPT.get_or_init(|| {
        let start = Instant::now();
        let plan = thirds_at(
            "dw_casscf_derivatives.json",
            10.0,
            ("sto-3g", "dw_casscf_cubic.json"),
            (&[2], Thirds::All),
        );
        println!("the shared plan in {:.2} s", start.elapsed().as_secs_f64());
        Kept::of(plan)
    })
}

/// What [`plan`] runs past [`CpS`].
enum Past {
    /// [`fixed_point`]'s: [`ZxS`] at a harness's point.
    Columns,
    /// [`paths_at`]'s.
    Paths,
    /// [`thirds_at`]'s, k = 2 and k = 0 over the coordinates, at the roots
    /// named.
    Thirds(Vec<usize>, Thirds),
}

/// [`fixed_point`], [`paths_at`] or [`thirds_at`], by `past`.
fn plan(
    name: &str,
    beta: f64,
    (basis, harness): (&str, Option<(&str, Weighting)>),
    past: Past,
) -> Plan<Run> {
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
    let at = At {
        molecule,
        basis,
        orbitals,
        electrons,
        c,
        ci,
        weights: floats(&case["weights"]),
        z: None,
        flipped: None,
        mix: None,
    };
    let cubic = harness.map(|(_, weighting)| weighting);
    run(at, beta, (cubic, harness.is_some()), past)
}

/// A plan's point: the molecule, the orbital set's name (cc-pVDZ-JKFIT
/// fits it), `(n_mo, n_core, n_act)`, the active electrons of each spin
/// of a singlet, C (`n_ao × n_mo` in the tree's AO order, column-major),
/// the roots (full layout, one root's after another), the weights, which
/// lay out the spans, and with `z` another Lagrangian's (z_o, z_c, Θ) in
/// the mix's place for every step past [`ZS`].
pub(crate) struct At<'a> {
    pub(crate) molecule: Molecule,
    pub(crate) basis: &'a str,
    pub(crate) orbitals: (usize, usize, usize),
    pub(crate) electrons: usize,
    pub(crate) c: Vec<f64>,
    pub(crate) ci: Vec<f64>,
    pub(crate) weights: Vec<f64>,
    pub(crate) z: Option<[Vec<f64>; 3]>,
    /// A root [`ZS`] leaves at −1 times `ci`'s, as its solve may.
    pub(crate) flipped: Option<usize>,
    /// With z, the weights of the roots at which [`MixThirdS`] runs.
    pub(crate) mix: Option<Vec<f64>>,
}

/// [`paths_at`] at the point `at` and the dynamic weights at `beta`, with
/// no harness: [`ZxS`]'s z^x at [`Weighting::Dynamic`].
pub(crate) fn paths_on(at: At<'_>, beta: f64) -> Plan<Run> {
    run(at, beta, (Some(Weighting::Dynamic), false), Past::Paths)
}

/// The plan at `at` and `beta`, [`ZxS`] at `cubic`'s weighting, at a
/// harness's point when `harness` is set, then `past`'s steps.
#[expect(
    clippy::too_many_lines,
    reason = "one plan's inputs, each read into the bus the steps after share"
)]
fn run(
    at: At<'_>,
    beta: f64,
    (cubic, harness): (Option<Weighting>, bool),
    past: Past,
) -> Plan<Run> {
    let paths = matches!(
        past,
        Past::Paths | Past::Thirds(_, Thirds::Whole | Thirds::All)
    );
    fb_core_gpu::check_library().unwrap();
    let At {
        molecule,
        basis,
        orbitals,
        electrons,
        c,
        ci,
        weights,
        z,
        flipped,
        mix,
    } = at;
    let (mixed, every) = (mix.is_some(), 3 * molecule.natoms() as usize);
    let roots = weights.len();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let sets = (
        StringSet::new(orbitals.2, electrons).unwrap(),
        StringSet::new(orbitals.2, electrons).unwrap(),
    );
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(c.len(), n * orbitals.0, "C is n_ao × n_mo");
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = packed;
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, row p's columns `q <= p` at
    // `p (p + 1) / 2 + q`, as the metric's.
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        fb_core_gpu::device::syevd_lwork(std::iter::once(orbitals.0), |k| gpu.syevd_lwork(k))
            .unwrap()
    };
    let devices = [0];
    let bus = Arc::new(Run {
        ledger: testing::ledger(&devices).unwrap(),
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
            weights,
            z,
            flipped,
            mix,
            lwork,
            pool: HostPool::new(2).unwrap(),
            columns_only: harness && !paths,
            cubic,
            coordinates: match &past {
                Past::Thirds(coordinates, _) => coordinates.clone(),
                _ if mixed => (0..every).collect(),
                _ => Vec::new(),
            },
        },
        eri: Slot::new(),
        z: Slot::new(),
        body: Slot::new(),
        cp: Slot::new(),
        zx: Slot::new(),
        root_bodies: std::array::from_fn(|_| Slot::new()),
        root_paths: std::array::from_fn(|_| Slot::new()),
        root_cubics: std::array::from_fn(|_| Slot::new()),
        root_stores: std::array::from_fn(|_| Slot::new()),
        root_thirds: std::array::from_fn(|_| Slot::new()),
        z_cubic: Slot::new(),
        z_third: Slot::new(),
        mix_third: Slot::new(),
        e_rho: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ZS).add(BodyS).add(CpS);
    let zx = !matches!(
        past,
        Past::Thirds(_, Thirds::One | Thirds::Every | Thirds::Rho)
    );
    if cubic.is_some() && zx {
        dag.add(ZxS);
    }
    match past {
        Past::Thirds(_, Thirds::WithZ) => {
            dag.add(ZCubicS).add(RootStoreS::<BODY_ROOT>).add(ZThirdS);
        }
        Past::Thirds(_, which @ (Thirds::Whole | Thirds::All)) => {
            dag.add(ZCubicS).add(RootStoreS::<BODY_ROOT>).add(ZThirdS);
            dag.add(RootCubicS::<BODY_ROOT>)
                .add(RootThirdS::<BODY_ROOT, false>);
            dag.add(RootCubicS::<AVERAGED_ROOT>)
                .add(RootStoreS::<AVERAGED_ROOT>);
            dag.add(RootThirdS::<AVERAGED_ROOT, false>);
            if which == Thirds::All {
                dag.add(ERhoS).add(RootThirdS::<AVERAGED_ROOT, true>);
            }
        }
        Past::Thirds(_, which) => {
            if which == Thirds::Rho {
                dag.add(ERhoS);
            }
            if matches!(which, Thirds::Every | Thirds::Rho) {
                dag.add(RootCubicS::<BODY_ROOT>)
                    .add(RootStoreS::<BODY_ROOT>);
                dag.add(RootThirdS::<BODY_ROOT, false>);
            }
            dag.add(RootCubicS::<AVERAGED_ROOT>);
            dag.add(RootStoreS::<AVERAGED_ROOT>);
            dag.add(RootThirdS::<AVERAGED_ROOT, false>);
            dag.add(RootThirdS::<AVERAGED_ROOT, true>);
        }
        _ => {}
    }
    if mixed {
        dag.add(MixThirdS);
    }
    if paths {
        dag.add(RootBodyS::<0>).add(RootBodyS::<1>);
        dag.add(RootBodyS::<2>).add(RootBodyS::<3>);
        dag.add(RootPathS::<0, 1>).add(RootPathS::<1, 3>);
        if roots == 3 {
            dag.add(RootBodyS::<4>).add(RootBodyS::<5>);
            dag.add(RootPathS::<2, 5>);
        }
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

/// Each root's scalars eq. dw's products read, from a plan with each
/// root's path ([`paths_at`], or [`thirds_at`] at [`Thirds::Whole`]), in
/// `fb_mcscf::cubic::dynamic::Roots`' layouts: D_x E_s through λ^x
/// ([`gradients_through_lambda`]), D_xy E_s, a_s = z·g_s over the mix's
/// z_o, a_{s,x} and a_{s,xy} (`fb_mcscf::df_hessian::path_hessian`).
pub(crate) struct Scalars {
    pub(crate) energy_x: Vec<f64>,
    pub(crate) energy_xy: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) a_x: Vec<f64>,
    pub(crate) a_xy: Vec<f64>,
}

/// A group's e2, e1 and e0 ([`RootCubic`]'s) and each one's seconds.
pub(crate) struct Groups {
    pub(crate) got: [Vec<f64>; 3],
    pub(crate) seconds: [f64; 3],
}

/// A run's host side: what the dynamic cubic's cases read of it, the plan
/// and its device memory dropped. A step the plan did not run is `None`,
/// and its roots' bodies and paths empty.
pub(crate) struct Kept {
    pub(crate) shared: Shared,
    pub(crate) z: Got,
    pub(crate) body: Body,
    pub(crate) cp: Cp,
    zx: Option<Zx>,
    /// [`gradients_through_lambda`]'s first.
    through: Vec<Vec<f64>>,
    /// [`RootBodyS`]' bodies, root s's without z at `2 s` and with it at
    /// `2 s + 1`, and [`RootPathS`]' terms a root.
    pub(crate) root_bodies: Vec<Body>,
    pub(crate) root_paths: Vec<[Vec<f64>; 4]>,
    /// [`RootCubicS`]' at each root.
    root_cubics: [Option<Groups>; 2],
    /// [`RootThirdS`]' runs, root s's by `k3` at `s` and by `k3_averaged`
    /// at `2 + s`.
    root_thirds: [Option<RootThird>; 4],
    pub(crate) z_cubic: Option<Groups>,
    /// [`ZThirdS`]' e3 and seconds.
    pub(crate) z_third: Option<(Vec<f64>, [f64; 2])>,
    /// [`ERhoS`]' ρ, groups and seconds.
    pub(crate) e_rho: Option<(Vec<f64>, [Vec<f64>; 3], f64)>,
}

/// `read` of `step`'s `Output`, where `plan` ran the step.
fn ran<S: Step<Run>, T>(
    plan: &Plan<Run>,
    step: S,
    read: impl FnOnce(&S::Output) -> T,
) -> Option<T> {
    let planned = plan.edges().iter().any(|(name, _)| *name == S::NAME);
    planned.then(|| read(&plan.output(step)))
}

impl Body {
    /// The host arrays, copied.
    fn host(&self) -> Self {
        Self {
            stacks: self.stacks.clone(),
            hamiltonian: self.hamiltonian.clone(),
            roots: self.roots.clone(),
            z_g_x: self.z_g_x.clone(),
            energy_x: self.energy_x.clone(),
            field_connection: self.field_connection.clone(),
            pieces: self.pieces.clone(),
            w_pq: self.w_pq.clone(),
            densities: self.densities.clone(),
            spans: None,
        }
    }
}

impl Kept {
    /// # Panics
    /// If the bus outlives `plan`.
    pub(crate) fn of(plan: Plan<Run>) -> Self {
        let (through, _) = gradients_through_lambda(&plan);
        let z = plan.output(ZS).got.clone();
        let body = plan.output(BodyS).host();
        let cp = {
            let cp = plan.output(CpS);
            Cp {
                lambda: cp.lambda.clone(),
                response: cp.response.clone(),
                field: cp.field.clone(),
                field_terms: cp.field_terms.clone(),
                terms: cp.terms.clone(),
                products: cp.products.clone(),
                residuals: cp.residuals.clone(),
                g_lambda: cp.g_lambda.clone(),
                d_a: cp.d_a.clone(),
                rho: cp.rho,
                spans: None,
            }
        };
        let zx = ran(&plan, ZxS, |zx| Zx {
            b: zx.b.clone(),
            zx: zx.zx.clone(),
            block: zx.block.clone(),
            scalars: zx.scalars.clone(),
            products: zx.products.clone(),
            residuals: zx.residuals.clone(),
            rho: zx.rho,
            spans: None,
        });
        let root_bodies = [
            ran(&plan, RootBodyS::<0>, |run| run.body.host()),
            ran(&plan, RootBodyS::<1>, |run| run.body.host()),
            ran(&plan, RootBodyS::<2>, |run| run.body.host()),
            ran(&plan, RootBodyS::<3>, |run| run.body.host()),
            ran(&plan, RootBodyS::<4>, |run| run.body.host()),
            ran(&plan, RootBodyS::<5>, |run| run.body.host()),
        ];
        let root_paths = [
            ran(&plan, RootPathS::<0, 1>, |path| path.terms.clone()),
            ran(&plan, RootPathS::<1, 3>, |path| path.terms.clone()),
            ran(&plan, RootPathS::<2, 5>, |path| path.terms.clone()),
        ];
        let groups = |cubic: &RootCubic| Groups {
            got: cubic.got.clone(),
            seconds: cubic.seconds,
        };
        let third = |third: &RootThird| RootThird {
            e3: third.e3.clone(),
            seconds: third.seconds,
            spans: None,
        };
        let root_cubics = [
            ran(&plan, RootCubicS::<BODY_ROOT>, groups),
            ran(&plan, RootCubicS::<AVERAGED_ROOT>, groups),
        ];
        let root_thirds = [
            ran(&plan, RootThirdS::<0, false>, third),
            ran(&plan, RootThirdS::<1, false>, third),
            ran(&plan, RootThirdS::<0, true>, third),
            ran(&plan, RootThirdS::<1, true>, third),
        ];
        let z_cubic = ran(&plan, ZCubicS, groups);
        let z_third = ran(&plan, ZThirdS, |third| (third.e3.clone(), third.seconds));
        let e_rho = ran(&plan, ERhoS, |e| (e.rho.clone(), e.got.clone(), e.seconds));
        let bus = Arc::clone(plan.bus());
        drop(plan);
        let run = Arc::into_inner(bus).expect("the plan held the bus's other counts");
        Self {
            shared: run.shared,
            z,
            body,
            cp,
            zx,
            through,
            root_bodies: root_bodies.into_iter().flatten().collect(),
            root_paths: root_paths.into_iter().flatten().collect(),
            root_cubics,
            root_thirds,
            z_cubic,
            z_third,
            e_rho,
        }
    }

    /// [`RootThirdS`]' run at root `root`, by `k3_averaged` with
    /// `averaged`.
    ///
    /// # Panics
    /// If the plan did not run it.
    pub(crate) fn root_third(&self, root: usize, averaged: bool) -> &RootThird {
        let third = &self.root_thirds[root + 2 * usize::from(averaged)];
        third.as_ref().expect("the plan ran the root's k = 3")
    }

    /// [`RootCubicS`]' run at root `root`.
    ///
    /// # Panics
    /// If the plan did not run it.
    pub(crate) fn root_cubic(&self, root: usize) -> &Groups {
        let cubic = &self.root_cubics[root];
        cubic.as_ref().expect("the plan ran the root's groups")
    }

    /// [`ZxS`]' run.
    ///
    /// # Panics
    /// If the plan did not run it.
    pub(crate) fn zx(&self) -> &Zx {
        self.zx.as_ref().expect("the plan ran the cubic's response")
    }
}

/// [`Scalars`] of `kept`'s roots.
pub(crate) fn scalars(kept: &Kept) -> Scalars {
    let s = &kept.shared;
    let (z, zx) = (&kept.z, kept.zx());
    let (n3, r, count) = (3 * s.n_atom(), s.roots(), s.count());
    let x2 = n3 * n3;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let zero = vec![0.0; x2];
    let (bodies, paths) = (&kept.root_bodies, &kept.root_paths);
    let (mut energy_xy, mut a_xy, mut a_x) =
        (vec![0.0; r * x2], vec![0.0; r * x2], vec![0.0; r * n3]);
    let z_o = &z.mixes[BODY_ROOT].1[0];
    let mut a = vec![0.0; r];
    for root in 0..r {
        let g_s = &z.gradients[root * count..][..count];
        a[root] = dot(z_o, g_s);
        let e0 = s.hessian(&bodies[2 * root], &zero);
        let ez = s.hessian(&bodies[2 * root + 1], &zero);
        let zx_g: Vec<f64> = (0..n3)
            .map(|x| dot(&zx.zx[0][x * count..][..count], g_s))
            .collect();
        let [g, lxl, third, square] = &paths[root];
        path_hessian(
            root,
            (&e0, &ez),
            [g, lxl, third, square],
            (&zx.scalars[1], &zx_g),
            [&mut energy_xy, &mut a_xy, &mut a_x],
        );
    }
    let through = &kept.through;
    let energy_x = (0..r * n3).map(|at| through[at % r][at / r]).collect();
    Scalars {
        energy_x,
        energy_xy,
        a,
        a_x,
        a_xy,
    }
}

/// Each root's [`RootBodyS`] runs, root s's without z at `2 s` and with
/// it at `2 s + 1`, from a plan with each root's path.
pub(crate) fn root_bodies(plan: &Plan<Run>) -> Vec<Read<'_, RootBody>> {
    let mut bodies = Vec::from([
        plan.output(RootBodyS::<0>),
        plan.output(RootBodyS::<1>),
        plan.output(RootBodyS::<2>),
        plan.output(RootBodyS::<3>),
    ]);
    if plan.bus().shared.roots() == 3 {
        bodies.push(plan.output(RootBodyS::<4>));
        bodies.push(plan.output(RootBodyS::<5>));
    }
    bodies
}

/// Each root's [`RootPathS`] terms, from a plan with each root's path.
pub(crate) fn root_paths(plan: &Plan<Run>) -> Vec<Read<'_, RootPath>> {
    let mut paths = Vec::from([
        plan.output(RootPathS::<0, 1>),
        plan.output(RootPathS::<1, 3>),
    ]);
    if plan.bus().shared.roots() == 3 {
        paths.push(plan.output(RootPathS::<2, 5>));
    }
    paths
}

/// The Hessian of `body`'s explicit pieces with `response`, `3 n_atom`
/// squared, symmetrized: `fb_mcscf::df_hessian::total` over
/// [`whole_terms`]' host terms at the body's D, W and W_PQ.
pub(crate) fn hessian(plan: &Plan<Run>, body: &Body, response: &[f64]) -> Vec<f64> {
    plan.bus().shared.hessian(body, response)
}

impl Shared {
    /// [`hessian`] at the plan's point.
    pub(crate) fn hessian(&self, body: &Body, response: &[f64]) -> Vec<f64> {
        let s = self;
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
}
