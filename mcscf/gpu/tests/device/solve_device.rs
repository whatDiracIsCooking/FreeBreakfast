//! `fb_mcscf::solve` (tier 4): the state-averaged DF-CASSCF of each
//! case of `casscf_df.json` (carried from
//! `cpp-final:test/gtest/data/casscf/`), over the tree's cc-pVDZ-JKFIT:
//! the closed-shell ones from the start orbitals
//! `tools/emit/casscf_reference.py` commits (the exact RHF's, picked by
//! index, as frontier orbitals or by AVAS; `casscf_start.json`), the ROHF
//! starts and the open-shell state averages of `casscf_open_shell.json`
//! from the tree's own DF-ROHF (`scf.json`'s rows,
//! `tests/data/scf_reference.py`, held to the tree by `casci_device.rs`'
//! guard). The converged DF-CASSCF does not depend on the start, only on
//! which stationary point it reaches. The plan is `relaxed_hessian_device.rs`'s: a step
//! that builds the manager's B, and a step that runs the loop and then,
//! at the solution's orbitals and with its CI, rebuilds the integrals, the
//! weighted RDMs and the Fock from scratch.
//!
//! - **The weighted energy against PySCF's DF-CASSCF at 1e-8 hartree**
//!   (`docs/casscf.md`, "The bars"): `cpp-final:test/gtest/
//!   mcscf_solve_gpu.cpp`'s bar, over PySCF's own 1e-9 agreement of
//!   `mc1step` and `mc2step`; the energy is quadratic in the orbitals'
//!   error, so at ‖g‖ under `CONV_TOL_GRAD` it is off by about ‖g‖² over
//!   H̃'s least eigenvalue, far under it.
//! - **Each root's energy at 1e-8 too**: first order in the orbitals'
//!   error, ‖g‖ over H̃'s least eigenvalue, so the solve runs at
//!   `conv_tol_grad` 1e-9 (`docs/casscf.md`, "Config"); each ⟨S²⟩ S(S+1)
//!   within the CI's own 1e-6.
//! - **‖g‖ under `conv_tol_grad`, recomputed over the final CI**: the
//!   integrals, `rdm12` of the solution's roots and the Fock at its C,
//!   nothing of the loop's, and the energy with it at 1e-10, the CI's
//!   floor's second-order part.
//! - **The record**: each root's γ sums at the weights to the weighted γ
//!   (1e-10), no accepted iteration rises past the loop's 1e-11, and every
//!   rejected one did. The macro iterations, the products and the passes
//!   are printed beside the C++ tree's, not gated
//!   (`docs/measured/casscf.md`, "Measured").
//!
//! The plan and the checks take a restricted space too, a [`Case`] with a
//! spec, and a case with no reference energies, held to convergence, ‖g‖
//! rebuilt and ⟨S²⟩ alone, which `solve_ras_device.rs` runs over `rasscf_df.json`'s RASSCF
//! minima: the CI over the restricted sets, the pairs over the spec's
//! subspaces, and the solution canonicalized before the rebuild, so the
//! rebuilt energy and ‖g‖ also hold that canonicalization leaves the
//! active orbitals alone.
//!
//! `h2o_631g`, the ROHF starts and the open-shell averages are fast cases;
//! the rest are slow ones,
//! which return at once under `FREE_BREAKFAST_FAST_TESTS`
//! (`docs/testing.md`, "Slow cases").

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::testing::max_abs_diff;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, download_at, upload_at};
use fb_integrals::df_eri::{
    ActiveSpaceInto, ActiveSpaceScratch, Bases, EriDims, EriManager, PassSize,
};
use fb_mcscf::casci::determinants;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::ras;
use fb_mcscf::solve::{Options, Solution, Spans};

/// The weighted energy and each root's against PySCF's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The loop's convergence: at 1e-9 a root's energy is good to ~1e-8.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The recomputed energy against the loop's, and γ's sum against the
/// weighted γ.
const REBUILT_BAR: f64 = 1e-10;
/// A held RAS1's orbitals against the start's (`docs/rasscf.md`, "The
/// bars").
const HELD_BAR: f64 = 1e-10;
/// ⟨S²⟩ against S(S+1): the CI's own slack.
const SPIN_BAR: f64 = 1e-6;
/// Dynamic weights against the reference's: a weight moves by at most β
/// times a root energy's error, 1e-7 at β = 10, with a decade over it.
const WEIGHTS_BAR: f64 = 1e-6;
/// The final dynamic weights against the function of the final energies:
/// the loop's convergence condition's own bound.
const FUNCTION_BAR: f64 = 1e-8;
/// The loop's own: a rise under it is noise, not a rejection.
const ENERGY_RISE: f64 = 1e-11;
/// The ring of the manager's passes.
const RING: usize = 2;

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
pub(crate) fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

pub(crate) fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
}

pub(crate) fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The ROHF starts' cases, each from its row of `scf.json`
/// (`tests/data/scf_reference.py`, the tree's own DF-ROHF) where the rest
/// start from `casscf_start.json`.
const ROHF_STARTS: [(&str, &str); 2] = [
    ("nh2_ccpvdz_rohf", "nh2_ccpvdz"),
    ("ch2_ccpvdz_rohf", "ch2_ccpvdz"),
];

/// One case: the fixture's record and the committed start.
pub(crate) struct Case {
    pub(crate) molecule: Molecule,
    pub(crate) basis: String,
    /// The roots' weights: fixed ones, or with `dynamic` the reference's
    /// final ones, which the solve does not take.
    pub(crate) weights: Vec<f64>,
    /// The dynamic weights, `None` for fixed ones.
    pub(crate) dynamic: Option<DynamicWeights>,
    /// The reference's weighted energy and each root's, `None` for a case
    /// held to convergence alone.
    pub(crate) energies: Option<(f64, Vec<f64>)>,
    /// The start orbitals, `n_ao × n_mo` column-major in the tree's AO
    /// order.
    pub(crate) c: Vec<f64>,
    pub(crate) n_mo: usize,
    pub(crate) n_core: usize,
    pub(crate) n_act: usize,
    pub(crate) electrons: (usize, usize),
    /// The restricted space, `None` for a CAS.
    pub(crate) ras: Option<ras::Spec>,
    /// Whether RAS1's orbitals are held at the start's.
    pub(crate) hold_ras1: bool,
}

impl Case {
    /// The pairs the solve is over.
    fn pairs(&self) -> Result<Pairs> {
        let Some(spec) = self.ras else {
            return Pairs::new(self.n_mo, self.n_core, self.n_act);
        };
        let pairs = Pairs::with_subspaces(self.n_mo, self.n_core, &spec.ras())?;
        Ok(match self.hold_ras1 {
            true => pairs.holding_ras1(),
            false => pairs,
        })
    }
}

fn case(name: &str) -> Case {
    let find = |file: &str| {
        (json(file)["cases"].as_array().expect("cases").iter())
            .find(|c| c["name"] == name)
            .cloned()
    };
    // An open-shell state average's record (`casscf_open_shell.json`)
    // names the `scf.json` row it starts from.
    let entry = &find("casscf_df.json")
        .or_else(|| find("casscf_open_shell.json"))
        .expect("the case");
    let row = (ROHF_STARTS.iter().find(|s| s.0 == name).map(|s| s.1))
        .or_else(|| entry["scf_row"].as_str());
    assert_eq!(entry["aux_basis"]["name"], "cc-pVDZ-JKFIT");
    let atoms = (entry["atoms"].as_array().expect("atoms").iter())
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
    let size = |of: &serde_json::Value, key: &str| of[key].as_u64().expect("a size") as usize;
    let multiplicity = entry["multiplicity"].as_i64().unwrap_or(1);
    let (start, (n_mo, n_core, n_act), electrons) = if let Some(row) = row {
        // The tree's DF-ROHF, `scf.json`'s row: the frontier space over all
        // its orbitals, the core the lowest.
        let start = json("scf.json")["rows"][row].clone();
        let n_core = size(entry, "ncore");
        let electrons = (
            size(&start, "n_alpha") - n_core,
            size(&start, "n_beta") - n_core,
        );
        let sizes = (size(&start, "nao"), n_core, size(entry, "ncas"));
        (start, sizes, electrons)
    } else {
        let start = json("casscf_start.json")["cases"][name].clone();
        let nelec = floats(&start["nelec"]);
        let sizes = (
            size(&start, "nmo"),
            size(&start, "ncore"),
            size(&start, "ncas"),
        );
        (start, sizes, (nelec[0] as usize, nelec[1] as usize))
    };
    let c = fb_io::npy::read_npy(&data().join(start["c"].as_str().expect("a file")))
        .expect("the orbitals")
        .data;
    let charge = entry["charge"].as_i64().expect("a charge");
    Case {
        molecule: Molecule::new(atoms, charge as i32, multiplicity as i32),
        basis: entry["basis"].as_str().expect("a basis").to_owned(),
        weights: floats(&entry["weights"]),
        dynamic: None,
        energies: Some((
            entry["casscf"]["energy"].as_f64().expect("the energy"),
            floats(&entry["casscf"]["energies"]),
        )),
        c,
        n_mo,
        n_core,
        n_act,
        electrons,
        ras: None,
        hold_ras1: false,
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
    case: Case,
    alpha: StringSet,
    beta: StringSet,
    /// Over a restricted space, the space and its extended space.
    spaces: Option<(Space, Space)>,
    /// syevd's work at n_mo, the rotation's, queried on gpu0 before the
    /// plan.
    lwork: usize,
    /// The CI response's share of ‖g‖, `Tenants::response_per_gradient`'s,
    /// or the loop's own.
    share: Option<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    solve: Slot<SolveOutput>,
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

/// The solve's device tables on gpu0, laid out in its scratch: the two
/// sets' copies, H₀'s and the response's sigma tables, over the space when
/// there is one, and `EriManager::active_space`'s scratch.
struct Tables {
    sets: (Span<u64>, Span<u64>),
    sigmas: (SigmaSpans, SigmaSpans),
    work: ActiveSpaceScratch<Span<f64>>,
}

/// A sigma's tables over the case's sets, the next tenants of `device`.
fn sigma_spans(s: &Shared, device: &mut Layout) -> Result<SigmaSpans> {
    match &s.spaces {
        None => SigmaSpans::new(device, &s.alpha, &s.beta),
        Some((space, extended)) => {
            SigmaSpans::restricted(device, &s.alpha, &s.beta, (space, extended))
        }
    }
}

impl Tables {
    fn new(s: &Shared, device: &mut Layout) -> Result<Self> {
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        let sigmas = (sigma_spans(s, device)?, sigma_spans(s, device)?);
        let work = EriManager::active_space_scratch(device, &s.dims, (s.case.n_mo, s.case.n_act));
        Ok(Self { sets, sigmas, work })
    }
}

/// The solve's buffers on gpu0, its scratch's layout, the rebuild's
/// buffers, and what it read back.
struct SolveOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    tables: Option<Tables>,
    spans: Option<Spans>,
    // The rebuild at the solution.
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    solution: Option<Solution>,
    /// The orbitals the solve returned, canonicalized over a space.
    end: Vec<f64>,
    /// The rebuild's energy and ‖g‖, and the solve's seconds.
    rebuilt: (f64, f64),
    seconds: f64,
}

#[derive(Clone, Copy)]
struct SolveS;

impl SolveS {
    fn spans(
        s: &Shared,
        sigma: &SigmaSpans,
        (device, pinned): (&mut Layout, &mut Layout),
    ) -> Spans {
        let r = &s.case;
        // The loop's order or a canonical space's, under it: `lwork` is
        // the largest over them.
        let lwork = |order| match order <= r.n_mo {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        };
        let sets = (sigma, &s.alpha, &s.beta);
        let roots = r.weights.len();
        match &r.ras {
            None => Spans::new(
                device,
                pinned,
                &s.dims,
                sets,
                (r.n_mo, r.n_core, r.n_act),
                roots,
                lwork,
            ),
            Some(spec) => Spans::restricted(
                device,
                pinned,
                &s.dims,
                sets,
                (r.n_mo, r.n_core, spec, r.hold_ras1),
                roots,
                lwork,
            ),
        }
        .expect("the layout")
    }
}

impl Step<Run> for SolveS {
    const NAME: &'static str = "solve";
    type Output = SolveOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<SolveOutput> {
        &bus.solve
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.case;
        let integrals = EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING);
        let pass = EriManager::jk_least(
            &s.dims,
            (Some(r.n_core + r.n_act), 1),
            PassSize::new(2, RING),
        );
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<SolveOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.case;
        let (m, a, roots) = (r.n_mo, r.n_act, r.weights.len());
        let count = r.pairs()?.count();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = sigma_spans(s, &mut Layout::new())?;
        let sigma = &sizing;
        let dim = sigma.dim(CiLayout::Full);
        // D's rows: a vector's, or over a space its extended space's.
        let rows = s.spaces.as_ref().map_or(dim, |(_, e)| e.dimension());
        let spans = Self::spans(s, sigma, (&mut device, &mut pinned));
        let tables = Tables::new(s, &mut device)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(SolveOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            vectors: budget.device(0, dim * roots),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, rows)),
            staging: Some(budget.pinned(0, [n * m, n * n, count, 2].into_iter().max().unwrap())),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            spans: Some(spans),
            solution: None,
            end: Vec::new(),
            rebuilt: (f64::NAN, f64::NAN),
            seconds: 0.0,
            tables: Some(tables),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the solve and the rebuild that checks it, over the same tenants"
    )]
    fn compute(
        out: &mut SolveOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let tables = out.tables.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, tables.sets.0), &s.alpha),
            DeviceStringSet::new(lease.device(0, tables.sets.1), &s.beta),
        );
        let mut sigma = tables.sigmas.0.carve(lease, 0);
        let mut response = tables.sigmas.1.carve(lease, 0);
        let mut work = tables.work.carve(lease);
        let r = &s.case;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let pairs = r.pairs()?;
        let count = pairs.count();
        let dim = sigma.dim(CiLayout::Full);
        let block = dim * r.weights.len();
        let manager = &view.read(EriS).manager;
        // The α copy holds the space's tables, the β copy its strings alone.
        let mut strings = out.strings_staging.take().expect("the staging is home");
        let stream = held.gpu(0).stream();
        strings = match &s.spaces {
            None => sets.0.upload(stream, &s.alpha, strings)?.sync()?,
            Some(spaces) => {
                let spaces = (&spaces.0, &spaces.1);
                sets.0
                    .upload_space(stream, &s.alpha, spaces, strings)?
                    .sync()?
            }
        };
        strings = sets.1.upload(stream, &s.beta, strings)?.sync()?;
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &r.c, &mut out.c, 0, staging)?;

        let mut tenants = out.spans.take().expect("the layout is home").carve(lease);
        if let Some(share) = s.share {
            tenants.response_per_gradient(share);
        }
        let options = Options {
            conv_tol_grad: CONV_TOL_GRAD,
            dynamic_weights: r.dynamic,
            ..Options::default()
        };
        // Dynamic weights take none: they start equal.
        let weights = if r.dynamic.is_some() {
            &[][..]
        } else {
            &r.weights[..]
        };
        let started = Instant::now();
        let solution = tenants.solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), s.e_nuc),
            (&mut sigma, &mut response),
            (&sets.0, &sets.1),
            (weights, &options),
            None,
            (&mut out.c, &mut out.vectors),
        )?;
        out.seconds = started.elapsed().as_secs_f64();
        // Over a space, the core and the virtuals canonicalized first: the
        // rebuild then also holds that the active orbitals were left alone.
        if r.ras.is_some() {
            tenants.canonicalize(held, &mut out.c, &mut vec![0.0; m])?;
        }
        (out.end, staging) = download_at(held.gpu(0).stream(), &out.c, (0, n * m), staging)?;

        // The rebuild at the solution's C with its CI, nothing of the loop's.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (r.n_core, a),
            s.e_nuc,
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        let len = out.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&sets.0, &sets.1),
            CiLayout::Full,
            &solution.weights,
            &part(&out.vectors, 0, block),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut out.rdm_scratch, 0, len),
        )?;
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let energy;
        (energy, staging) = fock::build_with_subspaces(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            &pairs,
            (e_core, &into),
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        let g;
        (g, staging) = download_at(held.gpu(0).stream(), &out.matrices[3], (0, count), staging)?;
        out.rebuilt = (energy, g.iter().map(|x| x * x).sum::<f64>().sqrt());
        out.staging = Some(staging);
        out.solution = Some(solution);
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

/// The plan of `name`'s `case` on gpu0, its response at `share` of ‖g‖ or
/// the loop's own, budgeted and run.
fn run(name: &str, case: Case, share: Option<f64>) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&case.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(&case.basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(n * case.n_mo, case.c.len(), "{name}: C is n_ao × n_mo");
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = packed;
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&case.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, row p's columns `q <= p` at
    // `p (p + 1) / 2 + q`, as the metric's.
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let e_nuc = nuclear_repulsion_energy(&case.molecule);
    let ((alpha, beta), spaces) =
        determinants(case.n_act, case.electrons, case.ras.as_ref()).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        // The loop's order, and the canonical core's and virtuals'.
        let virtuals = case.n_mo - case.n_core - case.n_act;
        let orders = [case.n_mo, case.n_core, virtuals].into_iter();
        let orders = orders.filter(|&k| k > 0);
        fb_core_gpu::device::syevd_lwork(orders, |k| gpu.syevd_lwork(k)).unwrap()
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
            e_nuc,
            case,
            alpha,
            beta,
            spaces,
            lwork,
            share,
        },
        eri: Slot::new(),
        solve: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(SolveS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// Every check of one case's solve (the module's list), and its table row.
fn check(name: &str) {
    check_at(name, None);
}

/// [`check`] with the response at `share` of ‖g‖ or the loop's own.
fn check_at(name: &str, share: Option<f64>) {
    check_case(name, case(name), share);
}

/// Every check of `case`'s solve, named `name`, its response at `share`
/// of ‖g‖ or the loop's own.
#[expect(
    clippy::too_many_lines,
    reason = "every check of one solve's outputs, under the bars read once from its case"
)]
pub(crate) fn check_case(name: &str, case: Case, share: Option<f64>) {
    let plan = run(name, case, share);
    let r = &plan.bus().shared.case;
    let out = plan.output(SolveS);
    let sol = out.solution.as_ref().expect("the solution");
    let macro_iterations = sol.iterations.len();
    let products: usize = sol.iterations.iter().map(|i| i.hessian_products).sum();
    let passes: usize = sol.iterations.iter().map(|i| i.jk_passes).sum();
    println!(
        "{name}: {macro_iterations} macro iterations, {products} Hessian products, {passes} J/K \
         passes, {:.2} s",
        out.seconds
    );
    for (k, it) in sol.iterations.iter().enumerate() {
        println!(
            "{name}   {:2} E {:.12} dE {:+.3e} |g| {:.3e} radius {:.3e} ci {:3} micro {:2} Hx \
             {:3} jk {:3}{}",
            k + 1,
            it.energy,
            it.energy_change,
            it.gradient_norm,
            it.trust_radius,
            it.ci_iterations,
            it.micro_iterations,
            it.hessian_products,
            it.jk_passes,
            if it.accepted { "" } else { " rejected" }
        );
    }

    // The weighted energy and each root's against the reference's, when
    // the case has one.
    if let Some((energy, _)) = &r.energies {
        let off = (sol.energy - energy).abs();
        println!(
            "{name}: E {:.12} against {energy:.12}, off {off:.2e}",
            sol.energy
        );
        assert!(
            off <= ENERGY_BAR,
            "{name}: the weighted energy is off by {off:e}"
        );
    }
    let (na, nb) = r.electrons;
    let two_s = (na - nb) as f64;
    let target = 0.25 * two_s * (two_s + 2.0);
    let mut weighted = 0.0;
    for (root, e) in sol.roots.energies.iter().enumerate() {
        match r.energies.as_ref().map(|(_, roots)| roots[root]) {
            Some(want) => {
                let off = (e - want).abs();
                println!("{name} root {root}: E {e:.12}, off {off:.2e}");
                assert!(off <= ENERGY_BAR, "{name} root {root} is off by {off:e}");
            }
            None => println!("{name} root {root}: E {e:.12}"),
        }
        let s2 = sol.roots.spin_squares[root];
        assert!(
            (s2 - target).abs() <= SPIN_BAR,
            "{name} root {root}: <S^2> {s2}"
        );
        weighted += sol.weights[root] * e;
    }
    // Dynamic weights: the reference's, and the function of the roots'.
    if let Some(d) = r.dynamic {
        let function = d.weights(&sol.roots.energies);
        for (k, w) in sol.weights.iter().enumerate() {
            let (off, from) = ((w - r.weights[k]).abs(), (w - function[k]).abs());
            println!("{name} weight {k}: {w:.12}, off {off:.2e}, from the function {from:.2e}");
            assert!(off <= WEIGHTS_BAR, "{name}: weight {k} is off by {off:e}");
            assert!(
                from <= FUNCTION_BAR,
                "{name}: weight {k} is {from:e} from the function"
            );
        }
    }
    assert!(
        (weighted - sol.energy).abs() <= REBUILT_BAR,
        "{name}: the weighted sum"
    );

    // ‖g‖ over the final CI, rebuilt, and the energy with it.
    let (energy, norm) = out.rebuilt;
    println!(
        "{name}: |g| {:.3e}, rebuilt {norm:.3e}; E rebuilt off {:.2e}",
        sol.gradient_norm,
        (energy - sol.energy).abs()
    );
    assert!(
        sol.gradient_norm < CONV_TOL_GRAD,
        "{name}: |g| {}",
        sol.gradient_norm
    );
    assert!(norm < CONV_TOL_GRAD, "{name}: the rebuilt |g| {norm:e}");
    assert!(
        (energy - sol.energy).abs() <= REBUILT_BAR,
        "{name}: the rebuilt energy"
    );

    // A held RAS1's orbitals are the start's.
    if let Some(spec) = r.ras.filter(|_| r.hold_ras1) {
        let n = r.c.len() / r.n_mo;
        let held = n * r.n_core..n * (r.n_core + spec.ras()[0]);
        let off = max_abs_diff(&out.end[held.clone()], &r.c[held]);
        println!("{name}: RAS1's orbitals moved by {off:.2e}");
        assert!(off <= HELD_BAR, "{name}: RAS1 moved by {off:e}");
    }

    // Each root's γ sums at the weights to the weighted one.
    let a2 = r.n_act * r.n_act;
    for i in 0..a2 {
        let sum: f64 = (0..r.weights.len())
            .map(|k| sol.weights[k] * sol.root_gammas[k * a2 + i])
            .sum();
        assert!(
            (sum - sol.gamma[i]).abs() <= REBUILT_BAR,
            "{name}: γ element {i}"
        );
    }

    // No accepted iteration rises, and every rejected one did.
    for (k, it) in sol.iterations.iter().enumerate().skip(1) {
        match it.accepted {
            true => assert!(
                it.energy_change <= ENERGY_RISE,
                "{name}: iteration {} rose",
                k + 1
            ),
            false => assert!(
                it.energy_change > ENERGY_RISE,
                "{name}: iteration {}",
                k + 1
            ),
        }
    }
    assert!(sol.iterations.last().is_some_and(|i| i.accepted));
}

/// The fast case: H₂O 6-31G CAS(4,4).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2o_631g_reaches_pyscfs_df_casscf() {
    check("h2o_631g");
}

/// The fast case with the CI response stopped at 1e-2 ‖g‖ between 1e-8
/// and 1e-4 in each step (`docs/casscf.md`, "The response's stop"), the
/// share measured against the loop's fixed 1e-8: the same solution, at
/// the same bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2o_631g_at_a_response_stop_of_the_gradient_reaches_pyscfs_df_casscf() {
    check_at("h2o_631g", Some(1e-2));
}

/// The slow cases, each in turn: H₂O CAS(4,4), N₂ CAS(6,6), H₂CO SA2 at
/// equal and at (0.7, 0.3) weights, the N₂ triplet and H₂O by AVAS, all
/// cc-pVDZ. Slow: `h2o_631g_reaches_pyscfs_df_casscf` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cc_pvdz_cases_reach_pyscfs_df_casscf() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for name in [
        "h2o_ccpvdz",
        "n2_ccpvdz",
        "h2co_ccpvdz_sa2",
        "h2co_ccpvdz_sa2_weighted",
        "n2_ccpvdz_triplet",
        "h2o_ccpvdz_avas",
    ] {
        check(name);
    }
}

/// NH₂'s doublet CAS(5,5) in cc-pVDZ at two roots, equal weights, from
/// the tree's DF-ROHF (`scf.json`'s row), against `casscf_open_shell.json`
/// (`tools/emit/casscf_reference.py --open-shell`). Every root's
/// ⟨S²⟩ at S(S+1) is what holds the spin penalty: no root of another spin
/// among the lowest two (none lies below them in the sector here, nor in
/// the two cases after it, the record's `other_spin_below`). The loop
/// passes through the saddle PySCF's mc1step and mc2step stop at, 0.95 mEh
/// above the minimum, and leaves it; the reference is that minimum.
///
/// Slow (`docs/testing.md`, "Slow cases"): a cc-pVDZ open-shell solve;
/// `the_ch2_triplet_average_reaches_pyscfs_df_casscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_nh2_doublet_average_reaches_pyscfs_df_casscf() {
    if fast_tests() {
        return;
    }
    check("nh2_ccpvdz_rohf_sa2");
}

/// NH₂'s doublet average at (0.7, 0.3), as the equal one.
///
/// Slow (`docs/testing.md`, "Slow cases"): a cc-pVDZ open-shell solve;
/// `the_ch2_triplet_average_reaches_pyscfs_df_casscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_nh2_doublet_average_at_unequal_weights_reaches_pyscfs_df_casscf() {
    if fast_tests() {
        return;
    }
    check("nh2_ccpvdz_rohf_sa2_weighted");
}

/// CH₂'s triplet CAS(4,4) over two core orbitals, cc-pVDZ, two roots at
/// equal weights, as NH₂'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ch2_triplet_average_reaches_pyscfs_df_casscf() {
    check("ch2_ccpvdz_rohf_sa2");
}

/// The ROHF starts: NH₂'s doublet CAS(5,5) and CH₂'s triplet CAS(6,6) in
/// cc-pVDZ, frontier, from the tree's DF-ROHF at the molecule's
/// multiplicity (`scf.json`'s rows), about a second together on an RTX
/// 3080.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rohf_starts_reach_pyscfs_df_casscf() {
    for (name, _) in ROHF_STARTS {
        check(name);
    }
}
