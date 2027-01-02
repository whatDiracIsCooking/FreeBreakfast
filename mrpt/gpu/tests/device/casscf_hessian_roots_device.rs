//! The DF-CASSCF Hessian of a state average's root (tier 4,
//! `docs/casscf_hessian.md`, "The state-averaged Hessian", "Root
//! rotations", "The dipole derivative", "The bars"), composed from
//! `fb_mcscf::df_hessian`'s functions as `fb-steps`' three steps call
//! them: [`body`] (the CASSCF's `df_hessian`), [`cp_response`]
//! (`casscf_hessian_response`), then on the host
//! `fb_integrals_host::df_hessian::whole_terms`, [`total`] and
//! [`dipole_derivative`] (`Hessian<Casscf>`). On `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals
//! (`tools/emit/casscf_stretched_reference.py --part hessian`), at each
//! case's committed orbitals, roots and z (rows into the tree's AO order,
//! `pyscf_rows`; loaded, not solved: every MO- and CI-basis array in the
//! fixture's own gauge, no turn and no sign to fix), the CP columns in one
//! batch over every atom in one run.
//!
//! - **E_xy at the Lagrangian** (the table's `exy`, z's part folded into
//!   the explicit pass) against `exy + exy_z` within 1e-7 hartree/bohr².
//! - **The stacks**: F^\[x\] at the root's one-hot weights, the
//!   right-hand sides at the average's (`rhs_orb`, `rhs_ci`, `rhs_theta`)
//!   and at the root's one-hot weights (`root_rhs_*`), each within 1e-9 of
//!   its largest element (`derivative`'s bar, no solve in them), the CI
//!   rows by their singlet parts, as `derivative_device` reads them.
//! - **The response**: λ^x, Θ among it, against `lambda_*` within 1e-7 of
//!   each block's largest (λ_c's singlet parts); every CP column's unreduced residual under the
//!   response tolerance 1e-10, the field's three columns last; the four
//!   terms against `lxl_lambda`, `root_hessian_lambda`, `third` and `rot`
//!   (zero where no pair holding the root has equal weights) within 1e-7
//!   hartree/bohr².
//! - **The total and its parts** (`exy`, `lxlambda_lambda`,
//!   `root_hessian`, `third`, `rotation`) against the fixture's within
//!   1e-7 hartree/bohr², the total against `relaxed_fd` within 1e-6, the
//!   asymmetry under 1e-8 and the sum rule under 1e-7.
//! - **The dipole derivative**: the field block the sum of its five terms
//!   by name, `rotation` zero at distinct weights; where
//!   `casscf_dipole_relaxed.json` has the case, every root's relaxed
//!   dipole at the body's D within twice its estimate plus 1e-7 e; where
//!   `casscf_dipole_derivative.json` has it, the dipole derivative within
//!   twice each element's estimate plus 1e-7 e, its sum over the atoms
//!   per axis under 1e-7 e.
//! - **The controls at three equal weights**: the total less the
//!   eliminated pairs' term misses `relaxed_fd` by more than 1e-2, and the
//!   dipole derivative less the field's misses the reference by more than
//!   1e-6 e.
//!
//! - **A totals-only case**: (0.4, 0.4, 0.2)'s, the partly equal average
//!   (0, 1) eliminated and (0, 2), (1, 2) rotating, carries its z, its
//!   `hessian` and `relaxed_fd` alone, so it takes the checks
//!   above that read nothing else: every CP column's residual, the total
//!   against `hessian` within 1e-7 and against `relaxed_fd` within 1e-6
//!   hartree/bohr² (every case's), the asymmetry, the sum rule, the field
//!   block and the dipole derivative against
//!   `casscf_dipole_derivative.json`'s `h2o_631g_sa3_mixed`.
//!
//! (0.5, 0.3, 0.2)'s root 2 and three equal's root 1 are fast, the rest slow.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use common::{pyscf_rows, singlet};
use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::testing::fast_tests;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, upload_at};
use fb_integrals::df_eri::{Bases, EriDims, EriManager, PassSize};
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, CpInputs, CpOutput, CpRun, CpStacks, CpTenants, CpZ,
    FIELD_TERMS, FirstDerivatives, HessianStacks, ResponseZ, ZetaOut, body, body_with_zeta,
    cp_columns, cp_layout, cp_response_with, dipole_derivative, stack_columns, total,
};
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::hessian_share::{every_pair, share};

use crate::common;

/// E_xy with its z part against `exy + exy_z`, hartree/bohr².
const SA_EXY_BAR: f64 = 1e-7;
/// The right-hand sides and F^\[x\], of each array's largest element.
const RHS_BAR: f64 = 1e-9;
/// λ^x, of each block's largest element.
const LAMBDA_BAR: f64 = 1e-7;
/// The response terms, hartree/bohr².
const TERMS_BAR: f64 = 1e-7;
/// The total and its parts, hartree/bohr².
const TOTAL_BAR: f64 = 1e-7;
/// The total against `relaxed_fd`, hartree/bohr²: the fixture's analytic
/// Hessian meets it within 1e-7 (the generator's `TOL_RELAXED_FD`), and
/// the total meets that within `TOTAL_BAR`.
const FD_BAR: f64 = 1e-6;
/// The asymmetry before symmetrizing, hartree/bohr².
const ASYMMETRY_BAR: f64 = 1e-8;
/// The sum over the atoms per axis, hartree/bohr².
const SUM_RULE_BAR: f64 = 1e-7;
/// `[casscf] response_tolerance`'s default.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// The dipole derivative beside twice each element's estimate, e.
const DIPOLE_BAR: f64 = 1e-7;
/// The dipole derivative's sum over the atoms per axis, e.
const DIPOLE_SUM_BAR: f64 = 1e-7;
/// The total less the eliminated pairs' term against `relaxed_fd` at
/// three equal weights: more than this, hartree/bohr².
const CONTROL_BAR: f64 = 1e-2;
/// The dipole derivative less the field's eliminated pairs' term: more
/// than ten times [`DIPOLE_BAR`], e.
const DIPOLE_CONTROL_BAR: f64 = 10.0 * DIPOLE_BAR;
/// E_ρ's share at one-hot ρ against the root's response places at z = 0,
/// of their largest element.
const SHARE_BAR: f64 = 1e-9;
/// E_ρ's share at ρ = ½ (e₀ + e₁) against the one-hot shares' average, of
/// its largest element.
const LINEAR_BAR: f64 = 1e-10;
/// ζ's shares from the body against `zeta_terms.json`'s differences,
/// hartree/bohr² absolute: `zeta_terms_device`'s bar for the standalone
/// shares (`docs/nevpt2_hessian.md`, "The bars").
const ZETA_BAR: f64 = 1e-7;
/// ζ's shares at ζ = 0, absolute: `zeta_terms_device`'s line (a).
const EXACT: f64 = 1e-12;
/// Two plans of the same path in one process, each array of the body's
/// and λ^x against the other's largest element: the run-to-run floor of
/// the J/K calls' and the CP solve's summation order, measured on the
/// gfx1200 at up to 1e-11 for the body's arrays and 7e-11 for λ^x (a solve
/// stopped at a 1e-10 residual), with a hundredfold room under
/// [`LAMBDA_BAR`]'s 1e-7.
const FLOOR_BAR: f64 = 1e-9;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The origin of the dipole integrals.
const ORIGIN: [f64; 3] = [0.0; 3];
/// A state average's root's parts by name, `Hessian<Casscf>`'s.
const SA_TERMS: [&str; 5] = [
    "exy",
    "lxlambda_lambda",
    "root_hessian",
    "third",
    "rotation",
];

fn data() -> PathBuf {
    common::mcscf_data_dir()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the file"))
        .expect("the file")
}

/// The fixture's `arrays[key]`, None where the case has none (Θ's at a
/// pair of equal weights, `rot` at distinct ones).
fn optional(arrays: &serde_json::Value, key: &str) -> Option<Vec<f64>> {
    arrays[key].as_str().map(read)
}

fn array(arrays: &serde_json::Value, key: &str) -> Vec<f64> {
    optional(arrays, key).unwrap_or_else(|| panic!("{key}"))
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// One job: the case's name, weights and energies, its C (in the tree's
/// AO order) and CI, the root, and root `root`'s z in `casscf_response`'s
/// layout: the packed pairs, `dim × nroots`, and every pair's Θ.
pub(crate) struct Job {
    name: String,
    case: serde_json::Value,
    pub(crate) weights: Vec<f64>,
    energies: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    root: usize,
    z: (Vec<f64>, Vec<f64>, Vec<f64>),
    /// E_ρ's ρ in place of the root's one-hot weights, z zero, and its
    /// share taken ([`run_at`]).
    rho: Option<Vec<f64>>,
    /// ζ, a value a pair, which the body's shares take
    /// ([`body_with_zeta`]); none, [`body`] alone.
    pub(crate) zeta: Option<Vec<f64>>,
    /// The CP columns alone ([`cp_columns`]).
    columns_only: bool,
    /// The derivative's runs of at most this many atoms; none, every
    /// atom in one run.
    most: Option<usize>,
    /// One carve run three times, at the root's weights, at these, and
    /// at the root's again ([`Body::snapshots`]); none, one call.
    pub(crate) rerun: Option<Vec<f64>>,
}

pub(crate) struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    molecule: Molecule,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    job: Job,
    pool: HostPool,
}

impl Shared {
    fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
    fn dim(&self) -> usize {
        self.sets.0.count() * self.sets.1.count()
    }
    fn count(&self) -> usize {
        let (n, nc, a) = self.orbitals;
        Pairs::new(n, nc, a).expect("the space fits").count()
    }
    fn one_hot(&self) -> Vec<f64> {
        if let Some(rho) = &self.job.rho {
            return rho.clone();
        }
        let mut one_hot = vec![0.0; self.job.weights.len()];
        one_hot[self.job.root] = 1.0;
        one_hot
    }
}

pub(crate) struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    body: Slot<Body>,
    cp: Slot<Cp>,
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
            _: &WriteScratch<'_>,
        ) -> Status {
            Ok(())
        }
    };
}

/// The manager and what the CASSCF's steps would hold on gpu0: the
/// metric, h, C, the roots and z_o and z_c.
pub(crate) struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: [DeviceBuf<f64>; 2],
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
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let (dim, r) = (s.dim(), s.job.weights.len());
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
            h: budget.device(0, n * n),
            c: budget.device(0, n * n),
            roots: budget.device(0, dim * r),
            z: [budget.device(0, s.count()), budget.device(0, dim * r)],
            staging: Some(budget.pinned(0, (q * q).max(n * n).max(dim * r).max(s.count()))),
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
        let j = &s.job;
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.metric, &mut out.metric, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &j.c, &mut out.c, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &j.ci, &mut out.roots, 0, staging)?;
        let [z_o, z_c] = &mut out.z;
        staging = upload_at(held.gpu(0).stream(), &j.z.0, z_o, 0, staging)?;
        out.staging = Some(upload_at(held.gpu(0).stream(), &j.z.1, z_c, 0, staging)?);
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

/// The calls' least of the ERI buffer, as the CASSCF's `df_hessian` and
/// `casscf_hessian_response` demand it.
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

/// The CASSCF's `df_hessian`'s `Output`, as its step lays it out at a state
/// average with fixed weights.
pub(crate) struct Body {
    /// F^\[x\], the average's orbital, CI and Θ right-hand sides, the
    /// root's own three.
    stacks: [Vec<f64>; 7],
    hamiltonian: Vec<f64>,
    field_connection: Vec<f64>,
    pieces: Vec<f64>,
    w_pq: Vec<f64>,
    densities: Vec<f64>,
    /// ζ's skeleton and mixed shares, empty without ζ.
    zeta: [Vec<f64>; 2],
    spans: Option<BodySpans>,
    /// Under [`Job::rerun`] the first two runs' [`Body::parts`].
    pub(crate) snapshots: Vec<Vec<Vec<f64>>>,
}

impl Body {
    /// Where a run of `r` roots writes, and ζ's shares where sized.
    fn into(&mut self, r: usize) -> (BodyOut<'_>, Option<ZetaOut<'_>>) {
        let [fock, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &mut self.stacks;
        let [skeleton, mixed] = &mut self.zeta;
        let shares = (!skeleton.is_empty()).then(|| ZetaOut { skeleton, mixed });
        let into = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: rhs_t,
                hamiltonian: &mut self.hamiltonian,
                root_rhs: [root_o, root_c, root_t],
                roots: [&mut [], &mut [], &mut [], &mut []],
                n_roots: r,
                walked: false,
                z_g_x: &mut [],
                energy_x: &mut [],
                field_connection: &mut self.field_connection,
            },
            terms: &mut self.pieces,
            w_pq: &mut self.w_pq,
            densities: &mut self.densities,
            store: (&mut [], &mut []),
        };
        (into, shares)
    }

    /// Every output, the stacks, H̃^x, the field's connection, the pieces,
    /// W_PQ, D and W, and ζ's shares.
    pub(crate) fn parts(&self) -> Vec<Vec<f64>> {
        (self.stacks.iter())
            .chain([
                &self.hamiltonian,
                &self.field_connection,
                &self.pieces,
                &self.w_pq,
                &self.densities,
            ])
            .chain(&self.zeta)
            .cloned()
            .collect()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BodyS;

impl Step<Run> for BodyS {
    const NAME: &'static str = "df_hessian";
    type Output = Body;
    type Reads = (EriS,);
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
        let (n_atom, j) = (s.n_atom(), &s.job);
        let most = j.most.unwrap_or(n_atom);
        let spans = BodySpans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            (nc, a),
            &s.sets,
            most,
            (&j.weights, false),
        )?;
        let r = j.weights.len();
        let spans = match &j.zeta {
            Some(_) => spans.with_zeta((&s.dims, n_atom), (nc, a), (s.dim(), r), most)?,
            None => spans,
        };
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let (nx, n3) = (stack_columns(n_atom), 3 * n_atom);
        let (count, dim) = (s.count(), s.dim());
        let theta = rotating_pairs(&j.weights).filter(|&p| p).count();
        let zeta = match &j.zeta {
            Some(_) => [n3 * n3, n3 * (count + dim * r + r * (r - 1) / 2)],
            None => [0, 0],
        };
        Ok(Body {
            zeta: zeta.map(|len| vec![0.0; len]),
            stacks: [
                nx * n * n,
                nx * count,
                nx * dim * r,
                nx * theta,
                nx * count,
                nx * dim * r,
                nx * rotating_pairs(&s.one_hot()).filter(|&p| p).count(),
            ]
            .map(|len| vec![0.0; len]),
            hamiltonian: vec![0.0; nx * r * r],
            field_connection: vec![0.0; 3 * n3],
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; s.dims.n_aux * s.dims.n_aux],
            densities: vec![0.0; 2 * n * n],
            spans: Some(spans),
            snapshots: Vec::new(),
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
        let (eri, j) = (view.read(EriS), &s.job);
        let (n, nc, a) = s.orbitals;
        let (n_atom, dim, r) = (s.n_atom(), s.dim(), j.weights.len());
        let one_hot = s.one_hot();
        let input = |one_hot| BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            space: (nc, a),
            sets: &s.sets,
            most: j.most.unwrap_or(n_atom),
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * n)),
            roots: (part(&eri.roots, 0, dim * r), &j.weights, &j.energies),
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            origin: ORIGIN,
            metric: part(&eri.metric, 0, s.dims.n_aux * s.dims.n_aux),
            one_hot,
            dynamic: false,
            z: Some(ResponseZ {
                device: (&eri.z[0], &eri.z[1]),
                theta: &j.z.2,
            }),
            mix: None,
        };
        let spans = out.spans.take().expect("the spans are home");
        let Some(between) = &j.rerun else {
            let (into, shares) = out.into(r);
            let Some(zeta) = &j.zeta else {
                return body(
                    &eri.manager,
                    (&s.dims, n_atom),
                    held,
                    (spans, lease),
                    (&s.pool, &Built(s)),
                    &input(&one_hot),
                    into,
                );
            };
            return body_with_zeta(
                &eri.manager,
                (&s.dims, n_atom),
                held,
                (spans, lease),
                (&s.pool, &Built(s)),
                &input(&one_hot),
                (into, shares.map(|shares| (&zeta[..], shares))),
            );
        };
        // One carve, run at the root's weights, at `between`, then at the
        // root's again: the snapshots the first two, the outputs the last.
        let mut tenants = spans.carve(lease, held, &s.sets)?;
        for at in [&one_hot[..], &between[..], &one_hot[..]] {
            let (into, shares) = out.into(r);
            let zeta = j.zeta.as_deref().zip(shares);
            let first = (&s.pool, &Built(s) as &dyn FirstDerivatives);
            tenants.run(
                &eri.manager,
                (&s.dims, n_atom),
                held,
                first,
                &input(at),
                (into, zeta),
            )?;
            if out.snapshots.len() < 2 {
                let parts = out.parts();
                out.snapshots.push(parts);
            }
        }
        Ok(())
    }

    no_files!();
}

/// `casscf_hessian_response`'s `Output`.
pub(crate) struct Cp {
    /// λ_o, λ_c, λ_Θ.
    lambda: [Vec<f64>; 3],
    response: Vec<f64>,
    field: Vec<f64>,
    /// The field block's five terms, [`FIELD_TERMS`]' order.
    field_terms: Vec<f64>,
    /// The four response terms, [`RESPONSE_TERMS`]' order.
    terms: Vec<f64>,
    products: Vec<usize>,
    residuals: Vec<f64>,
    rho: f64,
    spans: Option<CpTenants>,
    /// E_ρ's share over the coordinates' CP columns, `n3²`, under
    /// [`run_at`]; its v, y and host end.
    share: Vec<f64>,
    share_bufs: Option<ShareBufs>,
}

/// E_ρ's share's v and y on gpu0 and its host end.
type ShareBufs = (DeviceBuf<f64>, DeviceBuf<f64>, Option<PinnedBuf<f64>>);

#[derive(Clone, Copy)]
pub(crate) struct CpS;

impl Step<Run> for CpS {
    const NAME: &'static str = "casscf_hessian_response";
    type Output = Cp;
    type Reads = (EriS, BodyS);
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

    /// Every CP column in one batch, every atom in one run.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Cp> {
        let (n_atom, j, r) = (s.n_atom(), &s.job, s.job.weights.len());
        let (nx, n3) = (stack_columns(n_atom), 3 * n_atom);
        let run = [CpRun::Terms, CpRun::Columns][usize::from(j.columns_only)];
        let spans = cp_layout(
            (&mut Layout::new(), &mut Layout::new()),
            &s.dims,
            s.orbitals,
            &s.sets,
            (&j.weights, false, run),
            (nx, (n_atom, n_atom), n_atom),
        )?;
        budget.scratch(0, Kind::Device, spans.device.bytes());
        budget.scratch(0, Kind::Pinned, spans.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let theta = rotating_pairs(&j.weights).filter(|&p| p).count();
        Ok(Cp {
            lambda: [nx * s.count(), nx * s.dim() * r, nx * theta].map(|len| vec![0.0; len]),
            response: vec![0.0; n3 * n3],
            field: vec![0.0; 3 * n3],
            field_terms: vec![0.0; FIELD_TERMS.len() * 3 * n3],
            terms: vec![0.0; RESPONSE_TERMS.len() * n3 * n3],
            products: vec![0; nx],
            residuals: vec![0.0; nx],
            rho: 0.0,
            spans: Some(spans),
            share: vec![0.0; n3 * n3],
            share_bufs: j.rho.as_ref().map(|_| {
                let len = n3 * (s.count() + s.dim() * r);
                (
                    budget.device(0, len),
                    budget.device(0, len),
                    Some(budget.pinned(0, len)),
                )
            }),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's CP solve and its share, in the order its buffers are written"
    )]
    fn compute(
        out: &mut Cp,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, stacks, j) = (view.read(EriS), view.read(BodyS), &s.job);
        let (n, n_atom) = (s.dims.n_ao, s.n_atom());
        let (dim, r) = (s.dim(), j.weights.len());
        let one_hot = s.one_hot();
        let [_, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &stacks.stacks;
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
            h: part(&eri.h, 0, n * n),
            c: part(&eri.c, 0, n * n),
            vectors: part(&eri.roots, 0, dim * r),
            energies: &j.energies,
            weights: &j.weights,
            one_hot: &one_hot,
            tolerance: RESPONSE_TOLERANCE,
            dynamic: None,
            corrections: true,
            stacks: CpStacks {
                rhs: [rhs_o, rhs_c, rhs_t],
                root_rhs: [root_o, root_c, root_t],
                hamiltonian: &stacks.hamiltonian,
                energy_x: &[],
                z_g_x: &[],
            },
            z: Some(CpZ {
                z_o: part(&eri.z[0], 0, s.count()),
                z_c: part(&eri.z[1], 0, dim * r),
                theta: &j.z.2,
                mix: &[],
                roots: [&[], &[], &[], &[]],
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
            rho,
            spans,
            share: share_into,
            share_bufs,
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
            g_lambda: &mut [],
            d_a: &mut [],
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
        if j.columns_only {
            return cp_columns(x, held, (spans, lease), &mut into);
        }
        // E_ρ's share at the plan's ρ over the coordinates' CP columns,
        // their Θ in x's layout, the root's right-hand sides at ρ.
        let (count, rows, n3) = (s.count(), dim * r, 3 * n_atom);
        let mut take = |held: &mut Held<'_>,
                        relaxed: &mut RelaxedHessian<'_, '_>,
                        (l_o, l_c, l_t): (&[f64], &[f64], &[f64])|
         -> Status {
            let rho = j.rho.as_deref().expect("a share's ρ");
            let (v, y, io) = share_bufs.as_mut().expect("a share's buffers");
            let rotating = rotating_pairs(rho).filter(|&p| p).count();
            let rhs = sa_terms::Rhs {
                orbital: &root_o[..n3 * count],
                ci: &root_c[..n3 * rows],
                theta: &root_t[..n3 * rotating],
                weights: rho,
            };
            share_into.fill(0.0);
            share(
                held,
                relaxed,
                rho,
                (
                    &l_o[..n3 * count],
                    &l_c[..n3 * rows],
                    &every_pair(&j.weights, l_t, n3),
                ),
                (count, rows),
                &rhs,
                n3,
                (v, y),
                io,
                share_into,
            )
        };
        let hook = j.rho.is_some().then_some(&mut take as &mut _);
        cp_response_with(x, held, (spans, lease), first, &mut into, hook)
    }

    no_files!();
}

/// `Hessian<Casscf>` on the host over the two steps' `Output`s: the total
/// and its parts by [`total`] over `whole_terms`' host terms, its checks,
/// and the dipole derivative.
struct Hessian {
    total: Vec<f64>,
    /// The parts, [`SA_TERMS`]' order.
    parts: Vec<f64>,
    asymmetry: f64,
    sum_rule: f64,
    dipole_derivative: Vec<f64>,
}

fn hessian(s: &Shared, body: &Body, cp: &Cp) -> Hessian {
    let (n, n3) = (s.dims.n_ao, 3 * s.n_atom());
    let mut host = vec![0.0; 5 * n3 * n3];
    {
        let mut parts = host.chunks_exact_mut(n3 * n3);
        let terms = std::array::from_fn(|_| parts.next().expect("a term"));
        let (d, w) = body.densities.split_at(n * n);
        whole_terms(
            (&s.basis, &s.aux, &s.molecule),
            &s.pool,
            (d, w),
            &[&body.w_pq],
            terms,
        );
    }
    let mut host = host.chunks_exact(n3 * n3);
    let host = std::array::from_fn(|_| host.next().expect("a term"));
    let mut pieces = body.pieces.chunks_exact(n3 * n3);
    let pieces = std::array::from_fn(|_| pieces.next().expect("a piece"));
    let named: Vec<(&str, &[f64])> = (RESPONSE_TERMS.into_iter())
        .zip(cp.terms.chunks_exact(n3 * n3))
        .collect();
    let mut out = Hessian {
        total: vec![0.0; n3 * n3],
        parts: vec![0.0; SA_TERMS.len() * n3 * n3],
        asymmetry: 0.0,
        sum_rule: 0.0,
        dipole_derivative: vec![0.0; 3 * n3],
    };
    (out.asymmetry, out.sum_rule) = total(
        n3,
        host,
        pieces,
        (&cp.response, &named),
        &mut out.total,
        Some((&SA_TERMS, &mut out.parts)),
    );
    dipole_derivative(
        (&s.basis, &s.molecule),
        &s.pool,
        (&body.densities[..n * n], ORIGIN),
        (&body.field_connection, &cp.field),
        &mut out.dipole_derivative,
    );
    out
}

/// `casscf_hessian.json`'s case `name`'s root `root` as a job, its z
/// packed into `casscf_response`'s layout.
fn job(doc: &serde_json::Value, order: &[usize], name: &str, root: usize) -> Job {
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let o = nc + a;
    let weights = floats(&case["weights"]);
    let r = weights.len();
    let arrays = &case["arrays"];
    let pyscf = array(arrays, "c");
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + m * i] = pyscf[from + m * i];
        }
    }
    let ra = &case["roots"][root]["arrays"];
    let kappa = array(ra, "z_orb");
    let mut z_o = Vec::new();
    for q in 0..o {
        for p in (if q < nc { nc } else { o })..m {
            z_o.push(kappa[p + m * q]);
        }
    }
    let theta = optional(ra, "z_theta").unwrap_or_else(|| vec![0.0; r * r]);
    let z_theta = (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .map(|(low, high)| theta[high + r * low])
        .collect();
    Job {
        name: name.to_owned(),
        weights,
        energies: floats(&case["energies"]),
        c,
        ci: array(arrays, "ci"),
        root,
        z: (z_o, array(ra, "z_ci"), z_theta),
        rho: None,
        zeta: None,
        columns_only: false,
        most: None,
        rerun: None,
        case,
    }
}

/// The plan of one job, `(case, root)`, budgeted and run.
fn run(job: (&str, usize)) -> Plan<Run> {
    run_at(job, None)
}

/// [`run`] at E_ρ's `rho` in place of the root's one-hot weights, z zero,
/// with its share taken, or as [`run`] with `None`.
fn run_at(job: (&str, usize), rho: Option<Vec<f64>>) -> Plan<Run> {
    run_with(job, |job| {
        if rho.is_some() {
            job.z = (
                vec![0.0; job.z.0.len()],
                vec![0.0; job.z.1.len()],
                vec![0.0; job.z.2.len()],
            );
            job.rho = rho;
        }
    })
}

/// The plan of one job, `(case, root)`, as `edit` leaves it, budgeted and
/// run.
pub(crate) fn run_with((name, root): (&str, usize), edit: impl FnOnce(&mut Job)) -> Plan<Run> {
    let doc = json("casscf_hessian.json");
    let first = &doc["cases"][0];
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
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
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let electrons = floats(&first["nelecas"]);
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let mut job = job(&doc, &order, name, root);
    edit(&mut job);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let sets = (
        StringSet::new(orbitals.2, electrons[0] as usize).unwrap(),
        StringSet::new(orbitals.2, electrons[1] as usize).unwrap(),
    );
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
            job,
            pool: HostPool::new(2).unwrap(),
        },
        eri: Slot::new(),
        body: Slot::new(),
        cp: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(BodyS).add(CpS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// The rows of `value`, flattened.
fn flat_rows(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().expect("rows").iter())
        .flat_map(|r| {
            r.as_array()
                .expect("a row")
                .iter()
                .map(|x| x.as_f64().expect("a number"))
        })
        .collect()
}

/// `file`'s case `name`, if it holds one.
fn dipole_case(file: &str, name: &str) -> Option<serde_json::Value> {
    (json(file)["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .cloned()
}

/// Every check of the module's list on one job.
#[expect(
    clippy::too_many_lines,
    reason = "the module's list, one check a block"
)]
fn check(s: &Shared, body: &Body, cp: &Cp, got: &Hessian) {
    let j = &s.job;
    let (name, root) = (&j.name, j.root);
    let (m, nc, a) = s.orbitals;
    let o = nc + a;
    let n3 = 3 * s.n_atom();
    let r = j.weights.len();
    let arrays = &j.case["arrays"];
    let ra = &j.case["roots"][root]["arrays"];
    // The fixture's (x, y) at x + n3 y; ours at x n3 + y.
    let square =
        |f: &[f64]| -> Vec<f64> { (0..n3 * n3).map(|at| f[at / n3 + n3 * (at % n3)]).collect() };
    let square_or_zero =
        |key: &str| optional(ra, key).map_or_else(|| vec![0.0; n3 * n3], |f| square(&f));
    // The orbital rows' packed order, a coordinate's pairs q outer.
    let packed = |full: &[f64]| -> Vec<f64> {
        let mut out = Vec::new();
        for x in 0..n3 {
            for q in 0..o {
                for p in (if q < nc { nc } else { o })..m {
                    out.push(full[p + m * (q + m * x)]);
                }
            }
        }
        out
    };
    // Θ holds the pairs of distinct `at`, a coordinate's in pair order.
    let thetas = |theta: &[f64], at: &[f64]| -> Vec<f64> {
        let rotating: Vec<(usize, usize)> = (0..r)
            .flat_map(|p| (p + 1..r).map(move |q| (p, q)))
            .filter(|&(p, q)| at[p] != at[q])
            .collect();
        (0..n3)
            .flat_map(|x| (rotating.iter()).map(move |&(p, q)| theta[q + r * (p + r * x)]))
            .collect()
    };
    let mut one_hot = vec![0.0; r];
    one_hot[root] = 1.0;
    // The pieces, where the case carries them: a totals-only case
    // (`h2o_631g_sa3_mixed`) has its z and totals alone.
    let full = optional(ra, "exy").is_some();
    if full {
        let f_x = array(ra, "fock_x");
        // (x, p, q) at x + n3 (p + m q), into a coordinate a block.
        let fock_want: Vec<f64> = (0..n3 * m * m)
            .map(|at| f_x[at / (m * m) + n3 * (at % (m * m))])
            .collect();
        let [fock, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &body.stacks;
        let theta_of = |arrays: &serde_json::Value, key: &str, at: &[f64]| {
            optional(arrays, key).map_or_else(Vec::new, |f| thetas(&f, at))
        };
        let mut relative: Vec<(&str, &[f64], Vec<f64>, f64)> = Vec::from([
            ("fock_x", &fock[..], fock_want, RHS_BAR),
            ("rhs_orb", rhs_o, packed(&array(arrays, "rhs_orb")), RHS_BAR),
            ("rhs_ci", rhs_c, array(arrays, "rhs_ci"), RHS_BAR),
            (
                "rhs_theta",
                rhs_t,
                theta_of(arrays, "rhs_theta", &j.weights),
                RHS_BAR,
            ),
            (
                "root_rhs_orb",
                root_o,
                packed(&array(ra, "root_rhs_orb")),
                RHS_BAR,
            ),
            ("root_rhs_ci", root_c, array(ra, "root_rhs_ci"), RHS_BAR),
        ]);
        if optional(ra, "root_rhs_theta").is_some() {
            relative.push((
                "root_rhs_theta",
                root_t,
                theta_of(ra, "root_rhs_theta", &one_hot),
                RHS_BAR,
            ));
        }
        let [lambda_o, lambda_c, lambda_t] = &cp.lambda;
        relative.extend([
            (
                "lambda_orb",
                &lambda_o[..],
                packed(&array(arrays, "lambda_orb")),
                LAMBDA_BAR,
            ),
            (
                "lambda_ci",
                lambda_c,
                array(arrays, "lambda_ci"),
                LAMBDA_BAR,
            ),
            (
                "lambda_theta",
                lambda_t,
                theta_of(arrays, "lambda_theta", &j.weights),
                LAMBDA_BAR,
            ),
        ]);
        // The coordinates' columns, ahead of the field's.
        // The CI rows by their singlet parts: the fixture's roots carry a
        // quintet part of under 1e-6 that its singlet-space covectors leave
        // out, as `derivative_device` and `zvectors_device` read them.
        let spin = |x: &[f64]| singlet(&s.sets.0, &s.sets.1, x);
        for (what, got, want, bar) in &relative {
            let got = &got[..want.len().min(got.len())];
            let (got, want) = if what.ends_with("_ci") {
                (spin(got), spin(want))
            } else {
                (got.to_vec(), want.clone())
            };
            let (off, top) = (gap(&got, &want), max_abs(&want));
            println!(
                "{name} root {root}: {what} {off:.3e} of max {top:.4e} (bar {bar:.0e} relative)"
            );
            assert!(
                off <= bar * top,
                "{name} root {root}: {what} is off by {off:e}"
            );
        }
    }
    let residual = (cp.residuals.iter()).fold(0.0_f64, |l, r| l.max(*r));
    println!("{name} root {root}: the largest unreduced residual {residual:.2e}");
    assert_eq!(
        cp.residuals.len(),
        n3 + 3,
        "the CP columns, the field's last"
    );
    for (x, r) in cp.residuals.iter().enumerate() {
        assert!(
            *r < RESPONSE_TOLERANCE,
            "{name} root {root}: column {x}: residual {r:e}"
        );
    }
    if full {
        // The response's four terms.
        for ((term, got), key) in (RESPONSE_TERMS.iter())
            .zip(cp.terms.chunks_exact(n3 * n3))
            .zip(["lxl_lambda", "root_hessian_lambda", "third", "rot"])
        {
            let want = square_or_zero(key);
            let off = gap(got, &want);
            println!(
                "{name} root {root}: {term} against `{key}` {off:.3e} of max {:.4e} (bar \
                 {TERMS_BAR:.0e})",
                max_abs(&want)
            );
            assert!(
                off <= TERMS_BAR,
                "{name} root {root}: {term} is off by {off:e}"
            );
        }
    }
    // The total against the fixture's `hessian` and its `relaxed_fd`.
    let total_want = square(&array(ra, "hessian"));
    let fd = square(&array(ra, "relaxed_fd"));
    let (off, off_fd) = (gap(&got.total, &total_want), gap(&got.total, &fd));
    println!(
        "{name} root {root}: total {off:.3e} of max {:.4e} (bar {TOTAL_BAR:.0e}), against \
         `relaxed_fd` {off_fd:.3e} (bar {FD_BAR:.0e})",
        max_abs(&total_want)
    );
    assert!(
        off <= TOTAL_BAR,
        "{name} root {root}: total is off by {off:e}"
    );
    assert!(
        off_fd <= FD_BAR,
        "{name} root {root}: the total is off `relaxed_fd` by {off_fd:e}"
    );
    let rotation_part = got
        .parts
        .chunks_exact(n3 * n3)
        .nth(4)
        .expect("the rotation part");
    // E_xy at the Lagrangian and the parts, where the case carries them.
    if full {
        let (f_exy, f_z) = (array(ra, "exy"), array(ra, "exy_z"));
        let exy: Vec<f64> = (square(&f_exy).iter())
            .zip(square(&f_z))
            .map(|(e, z)| e + z)
            .collect();
        let mut parts = got.parts.chunks_exact(n3 * n3);
        let got_exy = parts.next().expect("exy");
        let off = gap(got_exy, &exy);
        println!(
            "{name} root {root}: E_xy + its z part {off:.3e} of max {:.4e} (bar {SA_EXY_BAR:.0e})",
            max_abs(&exy)
        );
        assert!(
            off <= SA_EXY_BAR,
            "{name} root {root}: E_xy + its z part is off by {off:e}"
        );
        let wants = [
            (
                "lxlambda_lambda",
                parts.next().expect("a part"),
                square(&array(ra, "lxl_lambda")),
            ),
            (
                "root_hessian",
                parts.next().expect("a part"),
                square(&array(ra, "root_hessian_lambda")),
            ),
            (
                "third",
                parts.next().expect("a part"),
                square(&array(ra, "third")),
            ),
            (
                "rotation",
                parts.next().expect("a part"),
                square_or_zero("rot"),
            ),
        ];
        for (what, got, want) in &wants {
            let off = gap(got, want);
            println!(
                "{name} root {root}: {what} {off:.3e} of max {:.4e} (bar {TOTAL_BAR:.0e})",
                max_abs(want)
            );
            assert!(
                off <= TOTAL_BAR,
                "{name} root {root}: {what} is off by {off:e}"
            );
        }
    }
    let (asymmetry, sum_rule) = (got.asymmetry, got.sum_rule);
    println!("{name} root {root}: asymmetry {asymmetry:.3e}, sum rule {sum_rule:.3e}");
    assert!(
        asymmetry < ASYMMETRY_BAR,
        "{name} root {root}: asymmetry {asymmetry:e}"
    );
    assert!(
        sum_rule < SUM_RULE_BAR,
        "{name} root {root}: sum rule {sum_rule:e}"
    );
    // The field block, the sum of its five terms; `rotation` zero at
    // distinct weights.
    let sum: Vec<f64> = (0..3 * n3)
        .map(|at| (cp.field_terms.chunks_exact(3 * n3)).map(|t| t[at]).sum())
        .collect();
    assert_eq!(
        gap(&sum, &cp.field),
        0.0,
        "{name} root {root}: the field block's terms"
    );
    let rotation = cp
        .field_terms
        .chunks_exact(3 * n3)
        .last()
        .expect("rotation");
    let distinct = (0..r).all(|p| j.weights[p + 1..].iter().all(|w| *w != j.weights[p]));
    if distinct {
        assert!(
            rotation.iter().all(|v| *v == 0.0),
            "{name} root {root}: no pair is equal"
        );
    }
    // The relaxed dipole at the body's D.
    if let Some(case) = dipole_case("casscf_dipole_relaxed.json", name) {
        let n2 = m * m;
        let mut moments = vec![0.0; 3 * n2];
        fb_integrals_host::r_moment::moment_into(&s.basis, ORIGIN, 1, &mut moments);
        let nuclear = floats(&case["nuclear"]);
        let at = &case["roots"][root];
        assert_eq!(at["root"], root, "the case's roots in order");
        for k in 0..3 {
            let electrons: f64 = (body.densities[..m * m].iter())
                .zip(&moments[k * n2..][..n2])
                .map(|(d, r)| d * r)
                .sum();
            let mu = nuclear[k] - electrons;
            let want = at["dipole"][k].as_f64().expect("a dipole");
            let bar = 2.0 * at["error_estimate"][k].as_f64().expect("an estimate") + DIPOLE_BAR;
            println!("{name} root {root}: μ_{k} at D {mu:.12} against {want:.12} (bar {bar:.2e})");
            assert!(
                (mu - want).abs() <= bar,
                "{name} root {root}: μ_{k} at D off by {:e}",
                mu - want
            );
        }
    }
    // The dipole derivative.
    let reference = dipole_case("casscf_dipole_derivative.json", name).map(|case| {
        let at = case["roots"][root].clone();
        assert_eq!(at["root"], root, "the case's roots in order");
        at
    });
    if let Some(want) = &reference {
        let (reference, estimate) = (
            flat_rows(&want["dipole_derivative"]),
            flat_rows(&want["error_estimate"]),
        );
        let d = &got.dipole_derivative;
        assert_eq!(d.len(), reference.len(), "3 n_atom rows of three");
        let mut worst = 0.0_f64;
        for (at, ((g, w), e)) in d.iter().zip(&reference).zip(&estimate).enumerate() {
            let (off, bar) = ((g - w).abs(), 2.0 * e + DIPOLE_BAR);
            assert!(
                off <= bar,
                "{name} root {root}: dμ element {at} off by {off:e}, bar {bar:e}"
            );
            worst = worst.max(off);
        }
        let atoms = d.len() / 9;
        let sum = (0..9)
            .map(|kc| (0..atoms).map(|a| d[9 * a + kc]).sum::<f64>().abs())
            .fold(0.0_f64, f64::max);
        println!(
            "{name} root {root}: dμ/dx off by {worst:.3e} at most; sum over atoms {sum:.2e} e"
        );
        assert!(
            sum < DIPOLE_SUM_BAR,
            "{name} root {root}: the sum over atoms {sum:e}"
        );
    }
    // The controls at three equal weights.
    if name == "h2o_631g_sa3" {
        let want = reference.expect("the dipole reference");
        let less: Vec<f64> = (got.dipole_derivative.iter())
            .zip(rotation)
            .map(|(d, r)| d + r)
            .collect();
        let off = gap(&less, &flat_rows(&want["dipole_derivative"]));
        println!("{name} root {root}: dμ/dx without the field's rotation term {off:.3e} off");
        assert!(
            off > DIPOLE_CONTROL_BAR,
            "the dipole control misses by only {off:e}"
        );
        let less: Vec<f64> = (got.total.iter())
            .zip(rotation_part)
            .map(|(t, r)| t - r)
            .collect();
        let off = gap(&less, &fd);
        println!("{name} root {root}: without the rotation term {off:.3e} off `relaxed_fd`");
        assert!(off > CONTROL_BAR, "the control misses by only {off:e}");
    }
}

/// Each of `jobs` through a plan of its own, checked.
fn roots_match(jobs: &[(&str, usize)]) {
    for &job in jobs {
        matches(&run(job));
    }
}

/// `plan`'s root against the fixture.
fn matches(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let (body, cp) = (plan.output(BodyS), plan.output(CpS));
    check(s, &body, &cp, &hessian(s, &body, &cp));
}

/// The job of [`third_root`].
const THIRD_ROOT: (&str, usize) = ("h2o_631g_sa3_unequal", 2);

/// A run's host side: what a case reads of it, the plan and its device
/// memory dropped.
struct Kept {
    shared: Shared,
    body: Body,
    cp: Cp,
}

impl Kept {
    /// # Panics
    /// If the bus outlives `plan`.
    fn of(plan: Plan<Run>) -> Self {
        let (body, cp) = {
            let (body, cp) = (plan.output(BodyS), plan.output(CpS));
            let body = Body {
                stacks: body.stacks.clone(),
                hamiltonian: body.hamiltonian.clone(),
                field_connection: body.field_connection.clone(),
                pieces: body.pieces.clone(),
                w_pq: body.w_pq.clone(),
                densities: body.densities.clone(),
                zeta: body.zeta.clone(),
                spans: None,
                snapshots: body.snapshots.clone(),
            };
            let cp = Cp {
                lambda: cp.lambda.clone(),
                response: cp.response.clone(),
                field: cp.field.clone(),
                field_terms: cp.field_terms.clone(),
                terms: cp.terms.clone(),
                products: cp.products.clone(),
                residuals: cp.residuals.clone(),
                rho: cp.rho,
                spans: None,
                share: cp.share.clone(),
                share_bufs: None,
            };
            (body, cp)
        };
        let bus = Arc::clone(plan.bus());
        drop(plan);
        let run = Arc::into_inner(bus).expect("the plan held the bus's other counts");
        let shared = run.shared;
        Self { shared, body, cp }
    }
}

/// (0.5, 0.3, 0.2)'s third root, run once for the binary.
fn third_root() -> &'static Kept {
    static KEPT: OnceLock<Kept> = OnceLock::new();
    KEPT.get_or_init(|| Kept::of(run(THIRD_ROOT)))
}

/// (0.5, 0.3, 0.2)'s third root: the fast tier's (the module's list).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_state_averages_root_matches_the_fixture() {
    let Kept { shared, body, cp } = third_root();
    check(shared, body, cp, &hessian(shared, body, cp));
}

/// Three equal weights' second root, with the controls: the fast tier's
/// (the module's list).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_equal_pairs_root_matches_the_fixture() {
    roots_match(&[("h2o_631g_sa3", 1)]);
}

/// (0.4, 0.4, 0.2)'s roots, the partly equal average, whose case carries
/// its z and totals alone (the module's list), slow: its root 0 through
/// the steps is `fb-steps`' state-averaged chain run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_partly_equal_averages_total_matches_the_fixture() {
    if fast_tests() {
        return;
    }
    roots_match(&[
        ("h2o_631g_sa3_mixed", 0),
        ("h2o_631g_sa3_mixed", 1),
        ("h2o_631g_sa3_mixed", 2),
    ]);
}

/// The equal pairs' averages' other roots, slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_equal_pairs_root_matches_the_fixture() {
    if fast_tests() {
        return;
    }
    roots_match(&[
        ("h2o_631g_sa2", 0),
        ("h2o_631g_sa2", 1),
        ("h2o_631g_sa3", 0),
        ("h2o_631g_sa3", 2),
    ]);
}

/// The averages' other roots, slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_state_averages_root_matches_the_fixture() {
    if fast_tests() {
        return;
    }
    roots_match(&[
        ("h2o_631g_sa2_unequal", 0),
        ("h2o_631g_sa2_unequal", 1),
        ("h2o_631g_sa3_unequal", 0),
        ("h2o_631g_sa3_unequal", 1),
    ]);
}

/// E_ρ's share (`fb_mrpt::nevpt2::hessian_share::share`, the QD
/// Hessian's, `docs/nevpt2_hessian.md`, "The QD Hessian") on (0.5, 0.5)'s
/// point, x its coordinates' CP columns with the equal pair's Θ a slot at
/// 0: at ρ one-hot on each root the root's `lxlambda_lambda`, its
/// transpose and `root_hessian` run in the same plan at z = 0 (its `exy` the share's
/// first place itself, its `third` zero there and its `rotation` the
/// eliminated pair's, which x carries instead) within 1e-9 of their
/// largest element; and at ρ = ½ (e₀ + e₁) the two one-hot shares'
/// average within 1e-10 of the one-hot shares' largest, the share linear
/// in ρ (½ (e₀ + e₁) is the average's own weights, where G_ρ · λ and
/// λ · H̃_ρ λ cancel to the CP residual, so the share's own largest is no
/// scale). Each is one plan's, so nothing is committed.
///
/// Slow: `the_cp_columns_alone_are_the_responses_columns` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_e_rho_share_is_the_roots_response_at_one_hot_and_linear_in_rho() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let mut shares = Vec::new();
    for (root, rho) in [(0, [1.0, 0.0]), (1, [0.0, 1.0]), (0, [0.5, 0.5])] {
        let plan = run_at(("h2o_631g_sa2", root), Some(rho.to_vec()));
        let s = &plan.bus().shared;
        let (body, cp) = (plan.output(BodyS), plan.output(CpS));
        if rho[root] == 1.0 {
            let got = hessian(s, &body, &cp);
            let x2 = cp.share.len();
            let part = |name: &str| {
                let at = SA_TERMS.iter().position(|t| *t == name).expect("a part");
                &got.parts[at * x2..(at + 1) * x2]
            };
            // L_xλ Λ, its transpose and Λᵀ ∇²E_I Λ, as the response sums them.
            let (lxl, n3) = (part("lxlambda_lambda"), 3 * s.n_atom());
            let want: Vec<f64> = (part("root_hessian").iter().enumerate())
                .map(|(at, root)| lxl[at] + lxl[(at % n3) * n3 + at / n3] + root)
                .collect();
            let off = gap(&cp.share, &want) / max_abs(&want);
            println!("ρ = e_{root}: the share {off:.1e} off the root's response at z = 0");
            assert!(off <= SHARE_BAR, "ρ = e_{root}: {off:e} past {SHARE_BAR:e}");
        }
        shares.push(cp.share.clone());
    }
    let average: Vec<f64> = (shares[0].iter())
        .zip(&shares[1])
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    // ½ (e₀ + e₁) is the average's own weights, where the share cancels to
    // the CP solve's residual (λ = −H̃⁻¹ G at those weights): the scale is
    // the one-hot shares'.
    let scale = max_abs(&shares[0]).max(max_abs(&shares[1]));
    let off = gap(&shares[2], &average) / scale;
    println!("ρ = ½ (e₀ + e₁): {off:.1e} off the one-hot shares' average");
    assert!(
        off <= LINEAR_BAR,
        "linear in ρ: {off:e} past {LINEAR_BAR:e}"
    );
}

/// The fixture's `(x, y)` at `x + n3 y`, ours at `x n3 + y`.
fn transposed(f: &[f64], n3: usize) -> Vec<f64> {
    (0..n3 * n3).map(|at| f[at / n3 + n3 * (at % n3)]).collect()
}

/// E_xy of one plan whose CP step took the columns alone: `Hessian<Casscf>`'s
/// `exy` part, the body's pieces and the host's terms at its D, W and W_PQ.
fn exy_of(plan: &Plan<Run>) -> Vec<f64> {
    let s = &plan.bus().shared;
    let (body, cp) = (plan.output(BodyS), plan.output(CpS));
    let got = hessian(s, &body, &cp);
    got.parts[..9 * s.n_atom() * s.n_atom()].to_vec()
}

/// `fb_mcscf::df_hessian::body` at a QD state's ρ in place of the root's
/// one-hot weights (`docs/nevpt2_hessian.md`, "The QD Hessian": E_ρ's
/// first place, E_xy at ρ, with the Z terms' L_AB folded in), on (0.5,
/// 0.5)'s point, the CP step taking its columns alone: at z = 0 and ρ =
/// e_0 root 0's E_xy, the fixture's `exy`, and at root 0's z and ρ = e_0
/// its `exy + exy_z`, each within [`SA_EXY_BAR`]; and at root 0's z and ρ
/// = (0.3, 0.7) the one-hot E_xy's ρ-weighted sum, `hessian_share`'s
/// identity (E_xy is linear in the RDMs at fixed parameters, z's part
/// affine in them through its base, and ρ sums to 1), within
/// [`LINEAR_BAR`] of the one-hot ones' largest, a sum's round-off. Each
/// one plan's, so nothing is committed.
///
/// Slow: `the_cp_columns_alone_are_the_responses_columns` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_body_at_rho_is_the_roots_exy_and_affine_in_rho() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let case = ("h2o_631g_sa2", 0);
    let plan = run_with(case, |job| {
        job.z = (
            vec![0.0; job.z.0.len()],
            vec![0.0; job.z.1.len()],
            vec![0.0; job.z.2.len()],
        );
        job.rho = Some(vec![1.0, 0.0]);
        job.columns_only = true;
    });
    let s = &plan.bus().shared;
    let (n3, ra) = (3 * s.n_atom(), &s.job.case["roots"][0]["arrays"]);
    let (want, got) = (transposed(&array(ra, "exy"), n3), exy_of(&plan));
    let off = gap(&got, &want);
    println!(
        "ρ = e_0, z = 0: E_xy {off:.2e} off the root's `exy`, max {:.3e}",
        max_abs(&want)
    );
    assert!(off <= SA_EXY_BAR, "ρ = e_0, z = 0: off by {off:e}");
    let with_z: Vec<Vec<f64>> = [[1.0, 0.0], [0.0, 1.0], [0.3, 0.7]]
        .into_iter()
        .map(|rho| {
            exy_of(&run_with(case, |job| {
                job.rho = Some(rho.to_vec());
                job.columns_only = true;
            }))
        })
        .collect();
    let want: Vec<f64> = (transposed(&array(ra, "exy"), n3).iter())
        .zip(transposed(&array(ra, "exy_z"), n3))
        .map(|(e, z)| e + z)
        .collect();
    let off = gap(&with_z[0], &want);
    println!(
        "ρ = e_0 at root 0's z: {off:.2e} off `exy + exy_z`, max {:.3e}",
        max_abs(&want)
    );
    assert!(off <= SA_EXY_BAR, "ρ = e_0 at z: off by {off:e}");
    let sum: Vec<f64> = (with_z[0].iter())
        .zip(&with_z[1])
        .map(|(a, b)| 0.3 * a + 0.7 * b)
        .collect();
    let scale = max_abs(&with_z[0]).max(max_abs(&with_z[1]));
    let off = gap(&with_z[2], &sum) / scale;
    println!("ρ = (0.3, 0.7) at root 0's z: {off:.2e} off the one-hot E_xy's sum, of {scale:.3e}");
    assert!(
        off <= LINEAR_BAR,
        "affine in ρ: {off:e} past {LINEAR_BAR:e}"
    );
}

/// Each array of `got` within `bar` of `want`'s largest element, by name.
fn same(what: &str, got: &[Vec<f64>], want: &[Vec<f64>], bar: f64) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let off = gap(g, w) / max_abs(w).max(f64::MIN_POSITIVE);
        assert!(
            off <= bar,
            "{what} {i}: {off:e} of its largest past {bar:e}"
        );
    }
}

/// ζ's shares from `body_with_zeta`'s one pass on `h2o_631g_sa3`'s root
/// 1 at `zeta_terms.json`'s ζ against its committed differences:
/// ∂²T/∂R∂R, and ∂²T/∂R∂λ contracted with each of its columns, at
/// [`ZETA_BAR`], the bar `zeta_terms_device` holds the standalone shares
/// to. ζ enters nothing else: the body's other outputs, and the CP step's
/// λ^x after them, against a plan of [`body`] alone within [`FLOOR_BAR`]
/// of each array's largest (two plans in one process are not bitwise
/// alike on every card, [`FLOOR_BAR`]'s doc); and at ζ = 0 both shares
/// within [`EXACT`] of zero.
///
/// Slow: `the_cp_columns_alone_are_the_responses_columns` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_body_takes_zetas_shares_and_nothing_else_sees_zeta() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (name, job) = ("h2o_631g_sa3", ("h2o_631g_sa3", 1));
    let case = json("zeta_terms.json")["cases"][name].clone();
    let zeta = floats(&case["zeta"]);
    let with = run_with(job, |job| job.zeta = Some(zeta));
    let body = with.output(BodyS);
    let [skeleton, mixed] = &body.zeta;
    let want = flat_rows(&case["lxy"]["value"]);
    let off = gap(skeleton, &want);
    println!(
        "{name}: ∂²T/∂R∂R from the body {off:.2e} off the difference, max {:.3e}",
        max_abs(&want)
    );
    assert!(
        max_abs(&want) > 0.0 && off <= ZETA_BAR,
        "∂²T/∂R∂R: off by {off:e}"
    );
    let columns: Vec<Vec<f64>> = (case["columns"].as_array().expect("columns").iter())
        .map(floats)
        .collect();
    let (size, k) = (columns[0].len(), columns.len());
    let n3 = mixed.len() / size;
    assert_eq!(n3 * size, mixed.len(), "a column a coordinate");
    let mut got = vec![0.0; n3 * k];
    for x in 0..n3 {
        for (j, column) in columns.iter().enumerate() {
            got[x * k + j] = (mixed[x * size..][..size].iter())
                .zip(column)
                .map(|(u, v)| u * v)
                .sum();
        }
    }
    let want = flat_rows(&case["lxl"]["value"]);
    let off = gap(&got, &want);
    println!(
        "{name}: ∂²T/∂R∂λ from the body {off:.2e} off the difference, max {:.3e}",
        max_abs(&want)
    );
    assert!(
        max_abs(&want) > 0.0 && off <= ZETA_BAR,
        "∂²T/∂R∂λ: off by {off:e}"
    );
    let bare = run(job);
    let others = |o: &Body| -> Vec<Vec<f64>> {
        let mut all = o.stacks.to_vec();
        let more = [
            &o.hamiltonian,
            &o.field_connection,
            &o.pieces,
            &o.w_pq,
            &o.densities,
        ];
        all.extend(more.map(Clone::clone));
        all
    };
    let (b, w) = (others(&bare.output(BodyS)), others(&body));
    same("the body's output", &w, &b, FLOOR_BAR);
    let (cb, cw) = (bare.output(CpS), with.output(CpS));
    same("λ^x", &cw.lambda, &cb.lambda, FLOOR_BAR);
    println!("ζ: every other output within {FLOOR_BAR:e} of the bare body's");
    let zero = run_with(job, |job| job.zeta = Some(vec![0.0; 3]));
    for (what, share) in ["∂²T/∂R∂R", "∂²T/∂R∂λ"]
        .iter()
        .zip(&zero.output(BodyS).zeta)
    {
        println!("ζ = 0: {what} largest {:.1e}", max_abs(share));
        assert!(
            !share.is_empty() && max_abs(share) <= EXACT,
            "ζ = 0: {what} not zero"
        );
    }
}

/// `cp_columns` at a state average, (0.5, 0.3, 0.2)'s root 2 where every
/// pair rotates: λ^x within [`FLOOR_BAR`] of each block's largest of
/// `cp_response_with`'s, each column's residual under the response
/// tolerance, and its response and terms left untouched.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cp_columns_alone_are_the_responses_columns() {
    let whole = third_root();
    let alone = run_with(THIRD_ROOT, |job| job.columns_only = true);
    let (w, a) = (&whole.cp, alone.output(CpS));
    same("λ^x", &a.lambda, &w.lambda, FLOOR_BAR);
    let worst = a.residuals.iter().fold(0.0_f64, |l, r| l.max(*r));
    println!("cp_columns: λ^x within {FLOOR_BAR:e} of cp_response's, worst residual {worst:.1e}");
    assert!(worst <= RESPONSE_TOLERANCE, "a column's residual {worst:e}");
    assert!(
        max_abs(&a.response) == 0.0 && max_abs(&a.terms) == 0.0,
        "the columns alone summed terms"
    );
}

/// The derivative's runs within this of each array's largest element: the
/// J/K derivative's summation order is all that differs between widths.
const RUNS_BAR: f64 = 1e-10;

/// The body at (0.5, 0.3, 0.2)'s root 2 in runs of one atom against one
/// run of every atom: every stack, the seven pieces, the field's
/// connection, the Hamiltonian's tangents, W_PQ and D and W within
/// [`RUNS_BAR`] of each one's largest element. Slow:
/// `a_state_averages_root_matches_the_fixture` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_body_in_runs_of_one_atom_is_one_run_of_every_atom() {
    if fast_tests() {
        return;
    }
    let job = ("h2o_631g_sa3_unequal", 2);
    let arrays = |plan: &Plan<Run>| -> Vec<(String, Vec<f64>)> {
        let body = plan.output(BodyS);
        let mut out: Vec<(String, Vec<f64>)> = (body.stacks.iter().enumerate())
            .map(|(k, x)| (format!("stack {k}"), x.clone()))
            .collect();
        out.extend([
            ("pieces".to_owned(), body.pieces.clone()),
            ("field_connection".to_owned(), body.field_connection.clone()),
            ("hamiltonian".to_owned(), body.hamiltonian.clone()),
            ("w_pq".to_owned(), body.w_pq.clone()),
            ("densities".to_owned(), body.densities.clone()),
        ]);
        out
    };
    let whole = arrays(&run(job));
    let ones = arrays(&run_with(job, |j| j.most = Some(1)));
    for ((what, a), (_, b)) in whole.iter().zip(&ones) {
        let (off, top) = (gap(a, b), max_abs(a));
        println!("{what}: runs of one off by {off:.3e} of max {top:.4e}");
        assert!(off <= RUNS_BAR * top, "{what}: runs of one off by {off:e}");
    }
}
