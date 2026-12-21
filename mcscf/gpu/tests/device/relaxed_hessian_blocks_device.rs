//! `fb_mcscf::hessian::Hessian::block` and
//! `fb_mcscf::relaxed_hessian::RelaxedHessian::apply_coupled` (tier 4) on
//! `casscf_stretched.json`'s water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3
//! core orbitals, at two of its converged three-root averages:
//! `h2o_631g_sa3_unequal`, (0.5, 0.3, 0.2), whose three pairs rotate, and
//! `h2o_631g_sa3`, equal weights, where none does
//! (`tools/emit/casscf_stretched_reference.py`). The plan is
//! `relaxed_hessian_device.rs`'s: a step that builds the manager's B, and
//! a probe that, at each case's committed orbitals, solves the CI from the
//! committed roots, forms the RDMs and the Fock, builds H and H̃ and
//! applies them; in the generator alone it then takes root I's gradient at
//! `C exp(±h κ(x))`, the CI fixed.
//!
//! - **The roots are the fixture's** (its guard): each energy within 1e-8
//!   hartree of the committed one, `relaxed_hessian_device.rs`'s bar.
//! - **The block is the columns' products**: H over a block of three
//!   pseudo-random unit columns (`fd::direction`) in one J/K pass of six
//!   densities, against the same three columns each alone in its own pass,
//!   within 1e-12 of the largest element: the same sums, the pass's batch
//!   order aside.
//! - **The coupled product eliminates to H̃** (`cpp-final:test/gtest/
//!   response_zvector_rotations_gpu.cpp`'s bar for the same elimination,
//!   1e-9 of the largest element): H̃ with its CI response at 1e-12 on two
//!   of the columns, then its response read back as x_c
//!   ([`RelaxedHessian::delta`]) and its part along the roots as Θ over the
//!   rotating pairs, as the Z-vector reads them; `apply_coupled` on (x, x_c,
//!   Θ) has orbital rows H̃ x. Its CI and rotation rows, which the
//!   elimination zeroes to the response's tolerance, are printed, not
//!   gated, as is its symmetry (the issue's: implied by the elimination).
//!   That product's CI response is one solve over its columns' vectors of
//!   all three roots ([`RelaxedHessian::counts`]' `solves`, 1, and the
//!   sigmas of the solve every sweep's active vectors of every root), not
//!   a solve a root: `docs/rules/mcscf.md`'s row for the batched
//!   response.
//! - **At x_o = 0 the coupled product makes no J/K pass** (#3593, the
//!   block solve's w and gaps): on (0, x_c, Θ) the manager's passes do not
//!   move, and its orbital rows are (x, x_c, Θ)'s less each column's H x
//!   alone within the block's 1e-12 of the larger's largest element.
//! - **The one-hot product is root I's own Hessian** (each root of the
//!   unequal case): H at root I's RDMs and Fock, H̃ at the average's
//!   weights moved to e_I (`at_weights`), its coupled product at (x, 0, 0)
//!   against the central difference of root I's corrected gradient
//!   `G + t [κ, G] / 2` (`hessian_device.rs`'s) at `C exp(±h κ(x))`, its
//!   RDMs fixed, along the two columns. `writes_the_difference_references`
//!   takes the difference once and commits it to
//!   `tests/data/relaxed_hessian_blocks_device_fd.json` with g_I at the
//!   orbitals beside it, which the check holds this run's to first, within
//!   twice F's rounding. The orbitals are not stationary for root I, so
//!   this is H at a point with a gradient, which the corrected gradient's
//!   difference is the derivative of. The bar is `hessian_device.rs`'s:
//!   the truncation `h² (2√2)³ max |diag H| / 6` plus F's rounding
//!   `1e-12 max |F|` over h.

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
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Block, Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::zvector::rotating_pairs;
use fb_recipes::LinearOperator;

use crate::common;
use common::{corrected, fd, kappa_of, pyscf_rows, rotated};

/// The roots against the fixture's, in hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The CI's relative residual at the minimum.
const CI_TOLERANCE: f64 = 1e-13;
/// The CI's Davidson iterations at most.
const CI_ITERATIONS: usize = 200;
/// The block against the columns alone, and the coupled product's orbital
/// rows against H̃, each relative to the largest element.
const BLOCK_BAR: f64 = 1e-12;
const ELIMINATION_BAR: f64 = 1e-9;
/// H̃'s CI response for the elimination.
const RESPONSE: f64 = 1e-12;
/// The difference's step and F's relative rounding.
const STEP: f64 = 1e-4;
const F_ROUNDING: f64 = 1e-12;
/// The seeds of the block's three columns, the first two the difference's
/// directions and the coupled product's columns.
const COLUMNS: [u64; 3] = [0x3096_0001, 0x3096_0002, 0x3096_0003];
const DIRECTIONS: [u64; 2] = [COLUMNS[0], COLUMNS[1]];
/// The coupled product's columns.
const COUPLED: usize = DIRECTIONS.len();
/// This file's references, and what they were taken at.
const TEST: &str = "relaxed_hessian_blocks_device";
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};
/// The cases: unequal weights, every pair rotating, then equal; the first
/// is the one-hot product's.
const CASES: [&str; 2] = ["h2o_631g_sa3_unequal", "h2o_631g_sa3"];
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// One state average of the fixture.
struct Case {
    name: String,
    weights: Vec<f64>,
    energies: Vec<f64>,
    c: Vec<f64>,
    /// The committed roots, full layout, side by side.
    ci: Vec<f64>,
}

/// The fixture's molecule, sizes and cases.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    n_alpha: usize,
    n_beta: usize,
    cases: Vec<Case>,
}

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
                c: array("c"),
                ci: array("ci"),
            }
        })
        .collect();
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        n_alpha: electrons[0] as usize,
        n_beta: electrons[1] as usize,
        cases,
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    e_nuc: f64,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
    /// Whether the probe takes the displaced points, the generator's run.
    displace: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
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
struct Eri {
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
struct EriS;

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
            (&s.basis, &s.aux),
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Root I's one-hot product at the unequal case.
#[derive(Default)]
struct OneHot {
    /// g_I at the orbitals, packed.
    gradient: Vec<f64>,
    /// max |diag H_I| and max |F_I|.
    scale: f64,
    f_scale: f64,
    /// The coupled product's orbital rows at (x, 0, 0), a column each.
    products: Vec<Vec<f64>>,
    /// Along each direction, root I's corrected gradient at `+h` and
    /// `−h`, the RDMs fixed, in the generator's run alone.
    displaced: Vec<[Vec<f64>; 2]>,
}

/// What the probe read back for one case.
#[derive(Default)]
struct Got {
    /// The roots' energies at the minimum.
    energies: Vec<f64>,
    /// H over the block of three, and each column alone.
    block: Vec<f64>,
    single: Vec<f64>,
    /// H̃ x on the coupled columns, and the coupled product's three blocks
    /// of rows at their eliminated (x, x_c, Θ).
    relaxed: Vec<f64>,
    y_o: Vec<f64>,
    y_c: Vec<f64>,
    y_theta: Vec<f64>,
    /// The coupled product's orbital rows at (0, x_c, Θ), and the J/K
    /// passes it made.
    zero_y_o: Vec<f64>,
    zero_passes: usize,
    /// Root I's, at the unequal case.
    one_hot: Vec<OneHot>,
    /// What H̃'s product on the coupled columns cost its CI response.
    counts: ResponseCounts,
}

/// The probe's device buffers on gpu0, its scratch's layouts, and what it
/// read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    input: DeviceBuf<f64>,
    output: DeviceBuf<f64>,
    y_o: DeviceBuf<f64>,
    x_c: DeviceBuf<f64>,
    y_c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    /// Per case, the CI solver's and the response's layouts; the block's.
    layouts: Vec<(Option<CiSolver>, Option<Response>)>,
    block: Option<Block>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Vec<Got>,
}

/// The full layout's length of the probe's CI.
fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

#[derive(Clone, Copy)]
struct Probe;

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

impl ProbeOutput {
    /// At the orbitals in `c`: the active-space integrals, and with
    /// `solving` H₀ into the sigma and the CI's roots from `start` into
    /// `roots`, else the roots already there; the RDMs at `weights` and the
    /// Fock; the roots' energies (none unsolved) and the staging back.
    fn point(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        t: &mut common::Carved<'_>,
        (solving, weights): (Option<&mut Solving<'_>>, &[f64]),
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
        let dim = ci_dim(s);
        let mut staging = staging;
        let mut energies = Vec::new();
        if let Some(solving) = solving {
            // H₀ from the integrals: (tu|vw) column-major is its row-major
            // order, by its 8-fold symmetry, and h_eff is symmetric.
            let h_eff;
            (h_eff, staging) = download(held, &into.h_eff, a * a, staging)?;
            let eri;
            (eri, staging) = download(held, &into.eri, a.pow(4), staging)?;
            staging = t
                .sigma
                .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging)?
                .sync()?;
            energies = solving
                .solve(
                    held,
                    &t.sigma,
                    (&t.sets.0, &t.sets.1),
                    (CI_TOLERANCE, CI_ITERATIONS),
                    Some(part(&self.start, 0, dim * weights.len())),
                    &mut part_mut(&mut self.roots, 0, dim * weights.len()),
                )?
                .energies;
        }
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
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        Ok((energies, staging))
    }
}

/// The Θ_sr of each rotating pair r < s at `weights`, from `along`, the
/// response's part along the roots, `c_s · δ_r` at `s + R r`: the
/// Z-vector's reading.
fn rotations(weights: &[f64], along: &[f64]) -> Vec<f64> {
    let r = weights.len();
    (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .zip(rotating_pairs(weights))
        .filter(|(_, rotates)| *rotates)
        .map(|((low, high), _)| 0.5 * (along[high + r * low] - along[low + r * high]))
        .collect()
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
        // The block's pass: two densities a column.
        let pass = EriManager::jk_least(
            &s.dims,
            (Some(r.n_core + r.n_act), 1),
            (2 * COLUMNS.len(), RING),
        );
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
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
            let relaxed = Response::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                (m, r.n_core, a),
                (roots, COUPLED),
            );
            layouts.push((Some(solver), Some(relaxed)));
        }
        let block = Block::new(&mut device, (n, m, r.n_core, a), COLUMNS.len());
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let ci = dim * most * COUPLED;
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
            input: budget.device(0, count * COLUMNS.len()),
            output: budget.device(0, 2 * count * COLUMNS.len()),
            y_o: budget.device(0, count * COUPLED),
            x_c: budget.device(0, ci),
            y_c: budget.device(0, ci),
            roots: budget.device(0, dim * most),
            start: budget.device(0, dim * most),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        2 * count * COLUMNS.len(),
                        host_len(m, r.n_core, a),
                        sigma.staging_len(),
                        ci,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts,
            block: Some(block),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Vec::new(),
            tables: Some(tables),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, check by check")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut tables =
            (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let pairs = Pairs::new(m, r.n_core, a)?;
        let count = pairs.count();
        let dim = ci_dim(s);
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [
            (&mut tables.sets.0, &s.alpha),
            (&mut tables.sets.1, &s.beta),
        ] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut blocking = out.block.take().expect("the layout is home").carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let columns: Vec<f64> = COLUMNS
            .iter()
            .flat_map(|&seed| fd::direction(seed, count))
            .collect();
        staging = upload(held, &columns, &mut out.input, staging)?;
        let wide = COLUMNS.len() * count;
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let ci = dim * nroots * COUPLED;
            let (solver, response) = &mut out.layouts[index];
            let mut solving = solver.take().expect("the layout is home").carve(lease);
            let mut responding = response.take().expect("the layout is home").carve(lease);
            let mut got = Got::default();
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.start, staging)?;
            let energies;
            (energies, staging) = out.point(
                s,
                manager,
                held,
                &mut tables,
                (Some(&mut solving), &case.weights),
                staging,
            )?;
            got.energies.clone_from(&energies);
            let n_theta = rotating_pairs(&case.weights).filter(|&p| p).count();
            let mut theta = vec![0.0; COUPLED * n_theta];
            let mut y_theta = vec![0.0; COUPLED * n_theta];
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
                let (hessian, host) = Hessian::new(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (r.n_core, a),
                    &integrals,
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    &matrices,
                    (&mut out.store, staging),
                )?;
                staging = host;
                let mut hessian = hessian.block(&mut blocking);
                // The block in one pass, then each column alone.
                let all: Vec<usize> = (0..COLUMNS.len()).collect();
                hessian.apply(
                    held,
                    &all,
                    &part(&out.input, 0, wide),
                    &mut part_mut(&mut out.output, 0, wide),
                    false,
                )?;
                for j in 0..COLUMNS.len() {
                    hessian.apply(
                        held,
                        &[0],
                        &part(&out.input, j * count, count),
                        &mut part_mut(&mut out.output, wide + j * count, count),
                        false,
                    )?;
                }
                let both;
                (both, staging) = download(held, &out.output, 2 * wide, staging)?;
                got.block = both[..wide].to_vec();
                got.single = both[wide..].to_vec();

                // H̃ on the coupled columns, its response read back as x_c
                // and Θ, and the coupled product there.
                let mut relaxed = RelaxedHessian::new(
                    hessian,
                    held,
                    (&tables.sigma, &mut tables.response),
                    (&tables.sets.0, &tables.sets.1),
                    (&energies, &case.weights, part(&out.roots, 0, dim * nroots)),
                    (
                        part(&matrices.inactive, 0, m * m),
                        part(&integrals.ppaa, 0, m * m * a * a),
                        part(&integrals.papa, 0, m * m * a * a),
                    ),
                    &mut responding,
                )?
                .response_tolerance(RESPONSE);
                let coupled: Vec<usize> = (0..COUPLED).collect();
                relaxed.apply(
                    held,
                    &coupled,
                    &part(&out.input, 0, COUPLED * count),
                    &mut part_mut(&mut out.output, 0, COUPLED * count),
                    false,
                )?;
                got.counts = relaxed.counts();
                let mut along = vec![0.0; nroots * nroots];
                for j in 0..COUPLED {
                    let per = nroots * dim;
                    relaxed.delta(
                        held,
                        j,
                        &mut part_mut(&mut out.x_c, j * per, per),
                        &mut along,
                    )?;
                    theta[j * n_theta..][..n_theta]
                        .copy_from_slice(&rotations(&case.weights, &along));
                }
                relaxed.apply_coupled(
                    held,
                    COUPLED,
                    (
                        &part(&out.input, 0, COUPLED * count),
                        &part(&out.x_c, 0, ci),
                        &theta,
                    ),
                    (
                        &mut part_mut(&mut out.y_o, 0, COUPLED * count),
                        &mut part_mut(&mut out.y_c, 0, ci),
                        &mut y_theta,
                    ),
                )?;
                (got.y_o, staging) = download(held, &out.y_o, COUPLED * count, staging)?;
                (got.y_c, staging) = download(held, &out.y_c, ci, staging)?;

                // The same product at x_o = 0, past the block's columns in
                // `output`: its orbital rows H_oc x_c, with no J/K pass.
                let mut zero = part_mut(&mut out.output, wide, COUPLED * count);
                held.gpu(0).stream().zero(&mut zero)?;
                let mut rows = vec![0.0; COUPLED * n_theta];
                let passes = manager.passes();
                relaxed.apply_coupled(
                    held,
                    COUPLED,
                    (
                        &part(&zero, 0, COUPLED * count),
                        &part(&out.x_c, 0, ci),
                        &theta,
                    ),
                    (
                        &mut part_mut(&mut out.y_o, 0, COUPLED * count),
                        &mut part_mut(&mut out.y_c, 0, ci),
                        &mut rows,
                    ),
                )?;
                got.zero_passes = manager.passes() - passes;
                (got.zero_y_o, staging) = download(held, &out.y_o, COUPLED * count, staging)?;
            }
            (got.relaxed, staging) = download(held, &out.output, COUPLED * count, staging)?;
            got.y_theta = y_theta;

            // Root I's own: at the first case, each root at one-hot
            // weights, its RDMs from the same roots.
            for root in (0..nroots).filter(|_| index == 0) {
                let one: Vec<f64> = (0..nroots)
                    .map(|i| f64::from(u8::from(i == root)))
                    .collect();
                let mut oh = OneHot::default();
                staging = upload(held, &case.c, &mut out.c, staging)?;
                (_, staging) = out.point(s, manager, held, &mut tables, (None, &one), staging)?;
                (oh.gradient, staging) = download(held, &out.matrices[3], count, staging)?;
                let f;
                (f, staging) = download(held, &out.matrices[2], m * m, staging)?;
                oh.f_scale = largest(&f);
                held.gpu(0)
                    .stream()
                    .zero(&mut part_mut(&mut out.x_c, 0, ci))?;
                let zeros = vec![0.0; COUPLED * n_theta];
                let mut rows = vec![0.0; COUPLED * n_theta];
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
                    let (hessian, host) = Hessian::new(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                        (r.n_core, a),
                        &integrals,
                        (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                        &matrices,
                        (&mut out.store, staging),
                    )?;
                    oh.scale = largest(&host[..count]);
                    staging = host;
                    let mut relaxed = RelaxedHessian::new(
                        hessian.block(&mut blocking),
                        held,
                        (&tables.sigma, &mut tables.response),
                        (&tables.sets.0, &tables.sets.1),
                        (&energies, &case.weights, part(&out.roots, 0, dim * nroots)),
                        (
                            part(&matrices.inactive, 0, m * m),
                            part(&integrals.ppaa, 0, m * m * a * a),
                            part(&integrals.papa, 0, m * m * a * a),
                        ),
                        &mut responding,
                    )?
                    .at_weights(&one);
                    relaxed.apply_coupled(
                        held,
                        COUPLED,
                        (
                            &part(&out.input, 0, COUPLED * count),
                            &part(&out.x_c, 0, ci),
                            &zeros,
                        ),
                        (
                            &mut part_mut(&mut out.y_o, 0, COUPLED * count),
                            &mut part_mut(&mut out.y_c, 0, ci),
                            &mut rows,
                        ),
                    )?;
                }
                let products;
                (products, staging) = download(held, &out.y_o, COUPLED * count, staging)?;
                oh.products = products.chunks(count).map(<[f64]>::to_vec).collect();

                // Root I's corrected gradient at C exp(±h κ), the RDMs fixed.
                if s.displace {
                    for x in DIRECTIONS.map(|seed| fd::direction(seed, count)) {
                        let kappa = kappa_of(&pairs, m, &x);
                        let mut pair = [Vec::new(), Vec::new()];
                        for (side, t) in [STEP, -STEP].into_iter().enumerate() {
                            staging = upload(
                                held,
                                &rotated(&case.c, n, m, &kappa, t),
                                &mut out.c,
                                staging,
                            )?;
                            (_, staging) =
                                out.point(s, manager, held, &mut tables, (None, &one), staging)?;
                            let f;
                            (f, staging) = download(held, &out.matrices[2], m * m, staging)?;
                            pair[side] = corrected(&pairs, m, &f, &kappa, t);
                        }
                        oh.displaced.push(pair);
                    }
                }
                got.one_hot.push(oh);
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan on gpu0, budgeted and run.
fn run(displace: bool) -> Plan<Run> {
    let reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let mut reference = reference;
    let order = pyscf_rows(&basis);
    for case in &mut reference.cases {
        let rows = order.len();
        let c = case.c.clone();
        for (to, &from) in order.iter().enumerate() {
            for i in 0..c.len() / rows {
                case.c[to + rows * i] = c[from + rows * i];
            }
        }
    }
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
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
    let charges = fb_integrals_host::v_potential_en::point_charges(&reference.molecule);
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
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let alpha = StringSet::new(reference.n_act, reference.n_alpha).unwrap();
    let beta = StringSet::new(reference.n_act, reference.n_beta).unwrap();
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
            e_nuc,
            reference,
            alpha,
            beta,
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

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}
/// The largest `|a_i − b_i|`.
fn off(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// Root I's key in the reference: the case's name and the root.
fn key(name: &str, root: usize) -> String {
    format!("{name}_root{root}")
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_block_and_the_coupled_product_are_the_relaxed_hessians() {
    let plan = run(false);
    let r = &plan.bus().shared.reference;
    let count = Pairs::new(r.n_mo, r.n_core, r.n_act).unwrap().count();
    for (case, got) in r.cases.iter().zip(&plan.output(Probe).got) {
        let name = &case.name;
        // The roots against the fixture's.
        for (root, (e, want)) in got.energies.iter().zip(&case.energies).enumerate() {
            let moved = (e - want).abs();
            println!("{name} root {root}: E {e:.12}, off the fixture {moved:.2e}");
            assert!(
                moved <= ENERGY_BAR,
                "{name} root {root} is off by {moved:e}"
            );
        }

        // The block against the columns alone.
        let scale = largest(&got.single);
        let gap = off(&got.block, &got.single);
        println!(
            "{name}: H over a block of {} against each column alone: {gap:.2e} of max |Hx| \
             {scale:.4e} (bar {:.1e} relative)",
            COLUMNS.len(),
            BLOCK_BAR
        );
        assert!(
            gap <= BLOCK_BAR * scale,
            "{name}: the block is off the single columns by {gap:e}"
        );

        // H̃'s product on the coupled columns: one solve over every
        // root's vectors.
        let c = got.counts;
        println!("{name}: H̃ on {COUPLED} columns: {c:?}");
        assert_eq!(c.solves, 1, "{name}: one solve over the roots, {c:?}");
        assert!(
            c.solve_sigmas > c.sweeps,
            "{name}: a sweep takes the vectors of more than one root, {c:?}"
        );

        // The coupled product at the eliminated (x, x_c, Θ): its orbital
        // rows against H̃ x.
        let per = got.y_c.len() / COUPLED;
        let n_theta = got.y_theta.len() / COUPLED;
        for j in 0..COUPLED {
            let relaxed = &got.relaxed[j * count..][..count];
            let y_o = &got.y_o[j * count..][..count];
            let scale = largest(relaxed);
            let gap = off(y_o, relaxed);
            println!(
                "{name} column {j}: orbital rows off H̃x {gap:.2e} of max |H̃x| {scale:.4e} \
                 (bar {ELIMINATION_BAR:.0e} relative); CI rows max {:.2e}, rotation rows max \
                 {:.2e} over {n_theta} rotating pairs (not gated)",
                largest(&got.y_c[j * per..][..per]),
                largest(&got.y_theta[j * n_theta..][..n_theta]),
            );
            assert!(
                gap <= ELIMINATION_BAR * scale,
                "{name} column {j}: the coupled product's orbital rows are off H̃x by {gap:e}"
            );

            // At x_o = 0 the orbital rows lose H x and nothing else.
            let hx = &got.single[j * count..][..count];
            let zero = &got.zero_y_o[j * count..][..count];
            let lost: Vec<f64> = y_o.iter().zip(zero).map(|(y, z)| y - z).collect();
            let scale = largest(y_o).max(largest(hx));
            let gap = off(&lost, hx);
            println!(
                "{name} column {j}: the orbital rows at x_o = 0 off (x, x_c, Θ)'s less Hx \
                 {gap:.2e} of {scale:.4e} (bar {BLOCK_BAR:.0e} relative)"
            );
            assert!(
                gap <= BLOCK_BAR * scale,
                "{name} column {j}: the orbital rows at x_o = 0 are off by {gap:e}"
            );
        }
        assert_eq!(
            got.zero_passes, 0,
            "{name}: the coupled product at x_o = 0 made J/K passes"
        );

        // Root I's one-hot product against the committed difference.
        for (root, oh) in got.one_hot.iter().enumerate() {
            let at = key(name, root);
            let reference = fd::read(TEST, &TAKEN, &at);
            let moved = fd::guard(
                TEST,
                &reference,
                &oh.gradient,
                2.0 * F_ROUNDING * oh.f_scale,
            );
            println!("{at}: the guard: g_I moved by {moved:.2e} since the reference");
            let truncation = STEP * STEP / 6.0 * 8.0_f64.sqrt().powi(3) * oh.scale;
            let rounding = F_ROUNDING * oh.f_scale / STEP;
            let bar = truncation + rounding;
            for (j, (hx, difference)) in oh.products.iter().zip(&reference.difference).enumerate() {
                let gap = off(hx, difference);
                println!(
                    "{at} direction {j}: max |H_I x| {:.4e}, off the difference {gap:.2e} (bar \
                     {bar:.2e}: truncation {truncation:.1e}, rounding {rounding:.1e})",
                    largest(hx)
                );
                assert!(
                    gap <= bar,
                    "{at} direction {j}: the one-hot product is off the difference by {gap:e}"
                );
            }
        }
    }
}

/// The central difference of root I's corrected gradient along each
/// direction, the RDMs fixed, committed with g_I beside it: under
/// `FB_WRITE_FD_REFERENCES=1` alone, by `fd::command`'s line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let started = std::time::Instant::now();
    let plan = run(true);
    println!("the run took {:.1} s", started.elapsed().as_secs_f64());
    let r = &plan.bus().shared.reference;
    let cases = r
        .cases
        .iter()
        .zip(&plan.output(Probe).got)
        .flat_map(|(case, got)| {
            got.one_hot.iter().enumerate().map(|(root, oh)| {
                let difference = oh
                    .displaced
                    .iter()
                    .map(|[plus, minus]| {
                        plus.iter()
                            .zip(minus)
                            .map(|(p, m)| (p - m) / (2.0 * STEP))
                            .collect()
                    })
                    .collect();
                (
                    key(&case.name, root),
                    fd::Case {
                        value: oh.gradient.clone(),
                        difference,
                    },
                )
            })
        })
        .collect();
    fd::write(TEST, &TAKEN, &cases);
}
