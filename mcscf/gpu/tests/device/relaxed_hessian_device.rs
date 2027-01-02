//! `fb_mcscf::relaxed_hessian::RelaxedHessian` (tier 4) on
//! `casscf_stretched.json`'s water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3
//! core orbitals, at two of its converged state averages: `h2o_631g_sa3`,
//! equal weights, and `h2o_631g_sa2_unequal`, (0.7, 0.3)
//! (`tools/emit/casscf_stretched_reference.py`). The plan is
//! `hessian_device.rs`'s: a step that builds the manager's B, and a probe
//! that, at each case's committed orbitals, takes the active-space
//! integrals, solves the CI from the committed roots, forms the weighted
//! RDMs and the Fock, builds H and then H̃, and applies H̃ to a block of
//! two unit directions and every unit vector; in the generator alone it
//! then takes the gradient at `C exp(±h κ(x))` along each direction with
//! the CI re-solved there.
//!
//! - **The roots are the fixture's** (its guard): each energy within 1e-8
//!   hartree of the committed one, the CASCI bar of `docs/casscf.md`, "The
//!   bars", since the fixture is PySCF's DF over the same aux set.
//! - **H̃ is positive definite at the minimum** (`cpp-final:test/gtest/
//!   response_zvector_gpu.cpp`'s
//!   `ResponseRelaxedHessianRoundoff.WaterSa2IsSymmetricPositiveDefinite`,
//!   its check of `RelaxedHessian::apply`): H̃ over every unit vector,
//!   symmetrized, has a Cholesky factor. Each case is a minimum of the
//!   state-averaged energy with the CI relaxed (the fixture's `descent`,
//!   its least eigenvalue positive), and H̃ is the Schur complement of
//!   that Hessian over the CI, so it is positive definite too. Its
//!   asymmetry is printed, not gated (the issue's: it is implied by H̃
//!   being the difference of the relaxed gradient, below). The C++ test's
//!   other checks of `apply` are not ported: the response cap
//!   (`response_max_iterations`, `ResponseZvectorTuning`) is fixed here,
//!   and the `pcg_ci_response` and block paths are one path.
//! - **H̃ x is the derivative of the relaxed gradient** (the issue's bar):
//!   along two pseudo-random unit x (`fd::direction`), against the
//!   central difference of the corrected gradient `G + t [κ, G] / 2`
//!   (`hessian_device.rs`'s) at `C exp(±h κ(x))` with the CI re-solved
//!   there to `CI_TOLERANCE` and the RDMs re-formed, which
//!   `writes_the_difference_references` takes once and commits to
//!   `tests/data/relaxed_hessian_device_fd.json` with g at the minimum
//!   beside it; the check holds this run's g to that copy first, within
//!   twice F's rounding. The bar is the sum of the difference's
//!   truncation `h² |G‴| / 6 ≤ h² (2√2)³ max |diag H| / 6`
//!   (`hessian_device.rs`'s argument; H̃'s diagonal is under H's), F's
//!   rounding `1e-12 max |F|` over h, the CI's at the displaced points,
//!   estimated as a residual of `CI_TOLERANCE max |H₀_ii|` over the least
//!   gap between the averaged roots moving the RDMs by that and g by
//!   `max |F|` times that, over h, and the CI response's 1e-8 of the
//!   product.
//!
//! The plan, the probe and the checks are shared with
//! `relaxed_hessian_ras_device.rs`, the same over a restricted space: a
//! [`Reference`] carries its active subspaces and, for a RAS, its limits,
//! and the probe lays its CI out over the space either way (a CAS is the
//! space of one block).

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;

use common::{corrected, fd, kappa_of, pyscf_rows, rotated};
use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, download_at, upload_at};
use fb_integrals::df_eri::{
    ActiveSpaceInto, ActiveSpaceScratch, Bases, EriDims, EriManager, PassSize,
};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len_with_subspaces, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_recipes::LinearOperator;

use crate::common;

/// The roots against the fixture's, in hartree.
pub(crate) const ENERGY_BAR: f64 = 1e-8;
/// The CI's relative residual, at the minimum and at the displaced points.
const CI_TOLERANCE: f64 = 1e-13;
/// The CI's Davidson iterations at most.
const CI_ITERATIONS: usize = 200;
/// The difference's step, F's relative rounding and the CI response's
/// tolerance.
pub(crate) const STEP: f64 = 1e-4;
const F_ROUNDING: f64 = 1e-12;
const RESPONSE: f64 = 1e-8;
/// The seeds of the difference's two directions.
const DIRECTIONS: [u64; 2] = [0x3065_0001, 0x3065_0002];
/// This file's references, and what they were taken at.
const TEST: &str = "relaxed_hessian_device";
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};
/// The cases: equal weights, then unequal.
const CASES: [&str; 2] = ["h2o_631g_sa3", "h2o_631g_sa2_unequal"];
/// The ring of the manager's passes.
const RING: usize = 2;

pub(crate) fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// One state average of the fixture.
pub(crate) struct Case {
    pub(crate) name: String,
    pub(crate) weights: Vec<f64>,
    pub(crate) energies: Vec<f64>,
    /// The orbitals, in the tree's AO order.
    pub(crate) c: Vec<f64>,
    /// The committed roots, full layout over the space, side by side.
    pub(crate) ci: Vec<f64>,
    /// The gap to the CI's first root past the averaged ones, in hartree,
    /// when the fixture records it; infinite otherwise.
    pub(crate) next_gap: f64,
    /// The two unit directions of the difference, packed over the pairs.
    pub(crate) directions: Vec<Vec<f64>>,
}

/// The fixture's molecule, sizes and cases.
pub(crate) struct Reference {
    pub(crate) molecule: Molecule,
    pub(crate) n_mo: usize,
    pub(crate) n_core: usize,
    pub(crate) n_act: usize,
    /// The active subspaces' sizes in order: `[n_act]` for a CAS.
    pub(crate) active: Vec<usize>,
    /// A RAS's `min_holes`, `max_holes` and `max_electrons`; `None` for a
    /// CAS.
    pub(crate) limits: Option<(usize, usize, usize)>,
    /// Whether RAS1's pairs are left out.
    pub(crate) hold_ras1: bool,
    pub(crate) n_alpha: usize,
    pub(crate) n_beta: usize,
    pub(crate) cases: Vec<Case>,
}

impl Reference {
    /// The pairs over the core and the active subspaces.
    pub(crate) fn pairs(&self) -> Pairs {
        let pairs = Pairs::with_subspaces(self.n_mo, self.n_core, &self.active).expect("the pairs");
        match self.hold_ras1 {
            true => pairs.holding_ras1(),
            false => pairs,
        }
    }

    /// The α and β sets, at one more hole and electron than the limits
    /// for a RAS (the extended space's classes), and the space and its
    /// extended space: a CAS's one block, twice.
    fn sets(&self) -> (StringSet, StringSet, (Space, Space)) {
        let a = self.n_act;
        match self.limits {
            None => {
                let (alpha, beta) = (
                    StringSet::new(a, self.n_alpha).unwrap(),
                    StringSet::new(a, self.n_beta).unwrap(),
                );
                let one = || Space::new(&alpha, &beta, 0, 0, 0).unwrap();
                let spaces = (one(), one());
                (alpha, beta, spaces)
            }
            Some((least, holes, electrons)) => {
                let (n1, n3) = (self.active[0], self.active[2]);
                let set =
                    |e| StringSet::restricted(a, e, n1, n3, holes + 1, electrons + 1).unwrap();
                let (alpha, beta) = (set(self.n_alpha), set(self.n_beta));
                let space = Space::new(&alpha, &beta, least, holes, electrons).unwrap();
                let below = least.saturating_sub(1);
                let extended = Space::new(&alpha, &beta, below, holes + 1, electrons + 1).unwrap();
                (alpha, beta, (space, extended))
            }
        }
    }
}

/// `casscf_stretched.json`'s two state averages.
fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_stretched.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let atoms = first["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
                .map(|v| v.as_f64().expect("a number"))
                .collect();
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
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let electrons = floats(&first["nelecas"]);
    let molecule = Molecule::new(atoms, 0, 1);
    let basis = fb_io::basis::resolve_basis("6-31g")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    // The fixture's C is in PySCF's AO order.
    let order = pyscf_rows(&basis);
    let tree = |c: Vec<f64>| {
        let rows = order.len();
        let mut out = c.clone();
        for (to, &from) in order.iter().enumerate() {
            for i in 0..c.len() / rows {
                out[to + rows * i] = c[from + rows * i];
            }
        }
        out
    };
    let (n_mo, n_core, n_act) = (size("nmo"), size("ncore"), size("ncas"));
    let count = Pairs::new(n_mo, n_core, n_act).unwrap().count();
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let array = |key: &str| read(case["arrays"][key].as_str().expect("a file"));
            Case {
                name: (*name).to_owned(),
                weights: floats(&case["weights"]),
                energies: floats(&case["energies"]),
                c: tree(array("c")),
                ci: array("ci"),
                next_gap: f64::INFINITY,
                directions: DIRECTIONS
                    .iter()
                    .map(|&seed| fd::direction(seed, count))
                    .collect(),
            }
        })
        .collect();
    Reference {
        molecule,
        n_mo,
        n_core,
        n_act,
        active: vec![n_act],
        limits: None,
        hold_ras1: false,
        n_alpha: electrons[0] as usize,
        n_beta: electrons[1] as usize,
        cases,
    }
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
    e_nuc: f64,
    pub(crate) reference: Reference,
    alpha: StringSet,
    beta: StringSet,
    /// The space and its extended space.
    spaces: (Space, Space),
    /// The displaced points the probe takes.
    displace: Displace,
}

/// The displaced points of a generator's run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Displace {
    /// None: a check's run.
    No,
    /// The corrected gradient at `±STEP` along each direction.
    Directions,
    /// The weighted energy at `±h` along every pair, h in thousandths.
    Pairs(u32),
}

pub(crate) struct Run {
    ledger: Ledger,
    locks: Locks,
    pub(crate) shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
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

/// The manager and the metric it is built from.
pub(crate) struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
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
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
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
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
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
}

/// What the probe read back for one case.
#[derive(Default)]
pub(crate) struct Got {
    /// The roots' energies at the minimum.
    pub(crate) energies: Vec<f64>,
    /// g at the minimum, packed.
    pub(crate) gradient: Vec<f64>,
    /// H's diagonal, packed.
    pub(crate) diagonal: Vec<f64>,
    /// The directions x, unit, each packed.
    directions: Vec<Vec<f64>>,
    /// H̃ x for each direction.
    pub(crate) products: Vec<Vec<f64>>,
    /// H̃, column-major, from the block of unit vectors.
    pub(crate) full: Vec<f64>,
    /// Along each direction, the corrected gradient at `+h` and at `−h`,
    /// in the generator's run alone.
    displaced: Vec<[Vec<f64>; 2]>,
    /// The weighted energy's central difference along every pair, under
    /// [`Displace::Pairs`] alone.
    pub(crate) slopes: Vec<f64>,
    /// max |F| and max |H₀_ii| at the minimum.
    f_scale: f64,
    ci_scale: f64,
}

/// The probe's device tables on gpu0 over the space: the two sets' copies,
/// H₀'s and the response's sigmas, and `EriManager::active_space`'s
/// scratch (`common::Tables`' over a restricted space too).
struct Tables {
    sets: (Span<u64>, Span<u64>),
    sigmas: (SigmaSpans, SigmaSpans),
    work: ActiveSpaceScratch<Span<f64>>,
}

/// The probe's device buffers on gpu0, its scratch's layouts, and what it
/// read back.
pub(crate) struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    tables: Option<Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    input: DeviceBuf<f64>,
    output: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    ci_diagonal: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    /// Per case, the CI solver's and the response's layouts.
    layouts: Vec<(Option<CiSolver>, Option<Response>)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    pub(crate) got: Vec<Got>,
}

/// The columns of the probe's block: the directions, every unit vector.
fn block_columns(count: usize) -> usize {
    DIRECTIONS.len() + count
}

/// The full layout's length of the probe's CI: the space's dimension.
fn ci_dim(s: &Shared) -> usize {
    s.spaces.0.dimension()
}

#[derive(Clone, Copy)]
pub(crate) struct Probe;

impl ProbeOutput {
    /// At the orbitals in `c`: the active-space integrals, H₀ into the
    /// sigma, the CI's roots from `start` (the committed ones, or the
    /// minimum's) into `roots`, the weighted RDMs and the Fock; the roots'
    /// energies and the staging back.
    fn point(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        t: &mut common::Carved<'_>,
        (solving, weights): (&mut Solving<'_>, &[f64]),
        staging: PinnedBuf<f64>,
    ) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            s.e_nuc,
            (&mut t.work, &mut self.slab),
            &mut into,
        )?;
        // H₀ from the integrals: (tu|vw) column-major is its row-major
        // order, by its 8-fold symmetry, and h_eff is symmetric.
        let (h_eff, staging) = download_at(held.gpu(0).stream(), &into.h_eff, (0, a * a), staging)?;
        let (eri, staging) = download_at(held.gpu(0).stream(), &into.eri, (0, a.pow(4)), staging)?;
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging)?
            .sync()?;
        let dim = ci_dim(s);
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            Some(part(&self.start, 0, dim * weights.len())),
            &mut part_mut(&mut self.roots, 0, dim * weights.len()),
        )?;
        let len = self.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            weights,
            &part(&self.roots, 0, dim * weights.len()),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut self.rdm_scratch, 0, len),
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, gradient.len()),
        };
        let (_, staging) = fock::build_with_subspaces(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            &r.pairs(),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        Ok((roots.energies, staging))
    }
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let integrals = EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING);
        let pass = EriManager::jk_least(
            &s.dims,
            (Some(r.n_core + r.n_act), 1),
            PassSize::new(2, RING),
        );
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        let count = r.pairs().count();
        let columns = block_columns(count);
        let block = count * columns;
        let dim = ci_dim(s);
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let spaces = (&s.spaces.0, &s.spaces.1);
        let sizing = SigmaSpans::restricted(&mut Layout::new(), &s.alpha, &s.beta, spaces)?;
        let sigma = &sizing;
        let mut layouts = Vec::new();
        for case in &r.cases {
            let roots = case.weights.len();
            let solver = CiSolver::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                roots,
                |order| Err(Error::config(format!("no syevd at order {order}"))),
            )?;
            let relaxed = match r.limits {
                None => Response::new(
                    &mut device,
                    &mut pinned,
                    sigma,
                    (&s.alpha, &s.beta),
                    (m, r.n_core, a),
                    (roots, columns),
                ),
                Some(_) => Response::restricted(
                    &mut device,
                    &mut pinned,
                    sigma,
                    (&s.alpha, &s.beta),
                    spaces,
                    &r.pairs(),
                    (roots, columns),
                ),
            };
            layouts.push((Some(solver), Some(relaxed)));
        }
        let tables = Tables {
            sets: (
                device.span(DeviceStringSet::staging_len(&s.alpha)),
                device.span(DeviceStringSet::staging_len(&s.beta)),
            ),
            sigmas: (
                SigmaSpans::restricted(&mut device, &s.alpha, &s.beta, spaces)?,
                SigmaSpans::restricted(&mut device, &s.alpha, &s.beta, spaces)?,
            ),
            work: EriManager::active_space_scratch(&mut device, &s.dims, (m, a)),
        };
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            input: budget.device(0, block),
            output: budget.device(0, block),
            roots: budget.device(0, dim * most),
            start: budget.device(0, dim * most),
            ci_diagonal: budget.device(0, dim),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, s.spaces.1.dimension())),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        block,
                        host_len_with_subspaces(&r.pairs()),
                        sigma.staging_len(),
                        dim * most,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts,
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Vec::new(),
            tables: Some(tables),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, check by check")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let laid = out.tables.take().expect("laid out once");
        let mut tables = common::Carved {
            sets: (
                DeviceStringSet::new(lease.device(0, laid.sets.0), &s.alpha),
                DeviceStringSet::new(lease.device(0, laid.sets.1), &s.beta),
            ),
            sigma: laid.sigmas.0.carve(lease, 0),
            response: laid.sigmas.1.carve(lease, 0),
            work: laid.work.carve(lease),
        };
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let pairs = r.pairs();
        let count = pairs.count();
        let dim = ci_dim(s);
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        // A RAS's α copy carries the space's tables (`DeviceStringSet::upload_space`).
        strings = match r.limits {
            None => tables
                .sets
                .0
                .upload(held.gpu(0).stream(), &s.alpha, strings)?,
            Some(_) => tables.sets.0.upload_space(
                held.gpu(0).stream(),
                &s.alpha,
                (&s.spaces.0, &s.spaces.1),
                strings,
            )?,
        }
        .sync()?;
        strings = tables
            .sets
            .1
            .upload(held.gpu(0).stream(), &s.beta, strings)?
            .sync()?;
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let (solver, response) = &mut out.layouts[index];
            let mut solving = solver.take().expect("the layout is home").carve(lease);
            let mut response = response.take().expect("the layout is home").carve(lease);
            let mut got = Got::default();
            staging = upload_at(held.gpu(0).stream(), &case.c, &mut out.c, 0, staging)?;
            staging = upload_at(held.gpu(0).stream(), &case.ci, &mut out.start, 0, staging)?;
            (got.energies, staging) = out.point(
                s,
                manager,
                held,
                &mut tables,
                (&mut solving, &case.weights),
                staging,
            )?;
            (got.gradient, staging) =
                download_at(held.gpu(0).stream(), &out.matrices[3], (0, count), staging)?;
            let f;
            (f, staging) =
                download_at(held.gpu(0).stream(), &out.matrices[2], (0, m * m), staging)?;
            got.f_scale = max_abs(&f);
            tables.sigma.diagonal(
                held.gpu(0),
                &tables.sets.0,
                &tables.sets.1,
                &mut part_mut(&mut out.ci_diagonal, 0, dim),
            )?;
            let diagonal;
            (diagonal, staging) =
                download_at(held.gpu(0).stream(), &out.ci_diagonal, (0, dim), staging)?;
            got.ci_scale = max_abs(&diagonal);
            got.directions.clone_from(&case.directions);

            // The block: the directions, then every unit vector.
            let columns = block_columns(count);
            let mut block = vec![0.0; count * columns];
            for (j, x) in got.directions.iter().enumerate() {
                block[count * j..][..count].copy_from_slice(x);
            }
            let units = got.directions.len();
            for i in 0..count {
                block[count * (units + i) + i] = 1.0;
            }
            staging = upload_at(held.gpu(0).stream(), &block, &mut out.input, 0, staging)?;
            {
                let [inactive, active, generalized, gradient] = &mut out.matrices;
                let matrices = Matrices {
                    inactive: part_mut(inactive, 0, m * m),
                    active: part_mut(active, 0, m * m),
                    generalized: part_mut(generalized, 0, m * m),
                    gradient: part_mut(gradient, 0, count),
                };
                let integrals = ActiveSpaceInto {
                    h_eff: part_mut(&mut out.h_eff, 0, a * a),
                    eri: part_mut(&mut out.eri, 0, a * a * a * a),
                    ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                    papa: part_mut(&mut out.papa, 0, m * m * a * a),
                };
                let (hessian, host) = Hessian::with_subspaces(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    &r.pairs(),
                    &integrals,
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    &matrices,
                    (&mut out.store, staging),
                )?;
                got.diagonal = host[..count].to_vec();
                staging = host;
                let mut relaxed = RelaxedHessian::new(
                    hessian,
                    held,
                    (&tables.sigma, &mut tables.response),
                    (&tables.sets.0, &tables.sets.1),
                    (
                        &got.energies,
                        &case.weights,
                        part(&out.roots, 0, dim * nroots),
                    ),
                    (
                        part(&matrices.inactive, 0, m * m),
                        part(&integrals.ppaa, 0, m * m * a * a),
                        part(&integrals.papa, 0, m * m * a * a),
                    ),
                    &mut response,
                )?;
                let all: Vec<usize> = (0..columns).collect();
                relaxed.apply(
                    held,
                    &all,
                    &part(&out.input, 0, count * columns),
                    &mut part_mut(&mut out.output, 0, count * columns),
                    false,
                )?;
            }
            let products;
            (products, staging) = download_at(
                held.gpu(0).stream(),
                &out.output,
                (0, count * columns),
                staging,
            )?;
            got.products = (0..units)
                .map(|j| products[count * j..][..count].to_vec())
                .collect();
            got.full = products[count * units..].to_vec();

            // The corrected gradient at C exp(±h κ), the CI re-solved from
            // the minimum's roots.
            if s.displace == Displace::Directions {
                let (roots, held_staging) =
                    download_at(held.gpu(0).stream(), &out.roots, (0, dim * nroots), staging)?;
                staging = held_staging;
                for x in got.directions.clone() {
                    let kappa = kappa_of(&pairs, m, &x);
                    let mut pair = [Vec::new(), Vec::new()];
                    for (side, t) in [STEP, -STEP].into_iter().enumerate() {
                        staging = upload_at(
                            held.gpu(0).stream(),
                            &rotated(&case.c, n, m, &kappa, t),
                            &mut out.c,
                            0,
                            staging,
                        )?;
                        staging =
                            upload_at(held.gpu(0).stream(), &roots, &mut out.start, 0, staging)?;
                        (_, staging) = out.point(
                            s,
                            manager,
                            held,
                            &mut tables,
                            (&mut solving, &case.weights),
                            staging,
                        )?;
                        let f;
                        (f, staging) = download_at(
                            held.gpu(0).stream(),
                            &out.matrices[2],
                            (0, m * m),
                            staging,
                        )?;
                        pair[side] = corrected(&pairs, m, &f, &kappa, t);
                    }
                    got.displaced.push(pair);
                }
            }
            // The weighted energy at C exp(±h κ) along every pair.
            if let Displace::Pairs(thousandths) = s.displace {
                let h = f64::from(thousandths) * 1e-3;
                let (roots, held_staging) =
                    download_at(held.gpu(0).stream(), &out.roots, (0, dim * nroots), staging)?;
                staging = held_staging;
                for pair in 0..count {
                    let mut x = vec![0.0; count];
                    x[pair] = 1.0;
                    let kappa = kappa_of(&pairs, m, &x);
                    let mut slope = 0.0;
                    for t in [h, -h] {
                        let c = rotated(&case.c, n, m, &kappa, t);
                        let at = held.gpu(0).stream();
                        staging = upload_at(at, &c, &mut out.c, 0, staging)?;
                        staging = upload_at(at, &roots, &mut out.start, 0, staging)?;
                        let energies;
                        (energies, staging) = out.point(
                            s,
                            manager,
                            held,
                            &mut tables,
                            (&mut solving, &case.weights),
                            staging,
                        )?;
                        let e: f64 = (energies.iter().zip(&case.weights))
                            .map(|(e, w)| e * w)
                            .sum();
                        slope += e / (2.0 * t);
                    }
                    got.slopes.push(slope);
                }
            }
            out.got.push(got);
        }
        out.staging = Some(staging);
        Ok(())
    }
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
}

/// The plan on gpu0 at `reference`, budgeted and run.
pub(crate) fn run(reference: Reference, displace: Displace) -> Plan<Run> {
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = packed;
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, row p's columns `q <= p` at
    // `p (p + 1) / 2 + q`, as the metric's.
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let (alpha, beta, spaces) = reference.sets();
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
            e_nuc,
            reference,
            alpha,
            beta,
            spaces,
            displace,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// Whether the symmetric `a` (`n × n`) has a Cholesky factor, by the host's
/// plain recurrence.
fn positive_definite(a: &[f64], n: usize) -> bool {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let d = a[j + n * j] - (0..j).map(|k| l[j + n * k] * l[j + n * k]).sum::<f64>();
        if d <= 0.0 {
            return false;
        }
        l[j + n * j] = d.sqrt();
        for i in j + 1..n {
            let s = a[i + n * j] - (0..j).map(|k| l[i + n * k] * l[j + n * k]).sum::<f64>();
            l[i + n * j] = s / l[j + n * j];
        }
    }
    true
}

/// Every check of one run against `test`'s references, each case's by
/// `read` (the module's bars), case by case.
pub(crate) fn check(plan: &Plan<Run>, test: &str, read: impl Fn(&str) -> fd::Case) {
    let r = &plan.bus().shared.reference;
    let count = r.pairs().count();
    for (case, got) in r.cases.iter().zip(&plan.output(Probe).got) {
        let name = &case.name;
        assert!(
            got.full.iter().all(|x| x.is_finite()),
            "{name}: every element of H̃"
        );
        // The roots against the fixture's.
        for (root, (e, want)) in got.energies.iter().zip(&case.energies).enumerate() {
            let off = (e - want).abs();
            println!("{name} root {root}: E {e:.12}, off the fixture {off:.2e}");
            assert!(off <= ENERGY_BAR, "{name} root {root} is off by {off:e}");
        }

        // Positive definite, its symmetric part; the asymmetry printed.
        let full = |i: usize, j: usize| got.full[i + count * j];
        let mut asymmetry = 0.0_f64;
        let mut symmetric = vec![0.0; count * count];
        for j in 0..count {
            for i in 0..count {
                asymmetry = asymmetry.max((full(i, j) - full(j, i)).abs());
                symmetric[i + count * j] = 0.5 * (full(i, j) + full(j, i));
            }
        }
        let scale = max_abs(&got.diagonal);
        println!(
            "{name}: {count} pairs, max |diag H| {scale:.4e}, max |H̃ - H̃ᵀ| {asymmetry:.2e} \
             (not gated)"
        );
        assert!(
            positive_definite(&symmetric, count),
            "{name}: H̃ is not positive definite at the minimum"
        );

        // H̃ x against the committed difference, behind its guard.
        let reference = read(name);
        let moved = fd::guard(
            test,
            &reference,
            &got.gradient,
            2.0 * F_ROUNDING * got.f_scale,
        );
        println!("{name}: the guard: g moved by {moved:.2e} since the reference");
        for (j, (hx, difference)) in got.products.iter().zip(&reference.difference).enumerate() {
            let truncation = STEP * STEP / 6.0 * 8.0_f64.sqrt().powi(3) * scale;
            let rounding = F_ROUNDING * got.f_scale / STEP;
            let gap = (got.energies.windows(2))
                .map(|e| (e[1] - e[0]).abs())
                .fold(case.next_gap, f64::min);
            let ci = CI_TOLERANCE * got.ci_scale / gap * got.f_scale / STEP;
            let response = RESPONSE * max_abs(hx);
            let bar = truncation + rounding + ci + response;
            let off = hx
                .iter()
                .zip(difference)
                .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
            println!(
                "{name} direction {j}: max |H̃x| {:.4e}, off the difference {off:.2e} (bar \
                 {bar:.2e}: truncation {truncation:.1e}, rounding {rounding:.1e}, CI {ci:.1e}, \
                 response {response:.1e})",
                max_abs(hx)
            );
            assert!(
                off <= bar,
                "{name} direction {j}: H̃ x is off the difference by {off:e}"
            );
        }
    }
}

/// A generator's run's references by case: g at the minimum and, along
/// each direction, `difference` of the corrected gradient at `+h` and at
/// `−h`.
pub(crate) fn references(
    plan: &Plan<Run>,
    difference: impl Fn(&f64, &f64) -> f64,
) -> std::collections::BTreeMap<String, fd::Case> {
    let r = &plan.bus().shared.reference;
    r.cases
        .iter()
        .zip(&plan.output(Probe).got)
        .map(|(case, got)| {
            let along = got
                .displaced
                .iter()
                .map(|[plus, minus]| {
                    plus.iter()
                        .zip(minus)
                        .map(|(p, m)| difference(p, m))
                        .collect()
                })
                .collect();
            (
                case.name.clone(),
                fd::Case {
                    value: got.gradient.clone(),
                    difference: along,
                },
            )
        })
        .collect()
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_relaxed_hessian_is_positive_and_the_relaxed_gradients_derivative() {
    check(&run(reference(), Displace::No), TEST, |name| {
        fd::read(TEST, &TAKEN, name)
    });
}

/// The central difference of the corrected gradient along each direction,
/// the CI re-solved at each point, committed with g at the minimum: under
/// `FB_WRITE_FD_REFERENCES=1` alone, by `fd::command`'s line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let started = std::time::Instant::now();
    let plan = run(reference(), Displace::Directions);
    println!("the run took {:.1} s", started.elapsed().as_secs_f64());
    fd::write(
        TEST,
        &TAKEN,
        &references(&plan, |p, m| (p - m) / (2.0 * STEP)),
    );
}
