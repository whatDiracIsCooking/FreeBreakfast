//! `fb_mrpt::nevpt2::qd_adjoint` (tier 4): QD-NEVPT2's functional E[W] =
//! Σ_MN W_MN H_MN over a state average and its adjoint, SC's and PC's,
//! over a real `EriManager`, on `casscf_fock.json`'s water, cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4), at its converged orbitals with the correlated
//! core (orbitals 1 and 2) and the virtuals each mixed by a fixed random
//! rotation (`MIXED_SEEDS`, `nevpt2_adjoint_device.rs`'s), the lowest core
//! orbital left as it is, all-electron and with it frozen. The roots are
//! the CASCI's two lowest singlets there by `fb_ci`'s solver, at the
//! weights `WEIGHTS`, and W a fixed random symmetric 2 × 2.
//!
//! **The case.** The issue names `h6_631g_sa2` and
//! `h2co_ccpvdz_sa2_weighted`, whose goldens commit MO blocks alone, no C,
//! h_AO or AO B, so E(h, B, c) cannot be built on them; this water's
//! mixing keeps every perturber's norm off rounding. The run is a plan of two steps,
//! as `nevpt2_adjoint_device.rs`'s: one builds the manager's B, and a
//! probe carries B and h to the orbitals on the host, solves the roots
//! there, and runs the functional and its adjoint.
//!
//! - **SC: ⟨h̄, ḣ⟩ + ⟨Λ, Ḃ⟩ + Σ_r ȳ_r·ċ_r against the five-point
//!   difference of E[W]** along two random directions (`TAKEN`'s), each
//!   moving h by a symmetric `n_mo²` direction, every B_L by a symmetric
//!   one over every orbital and every root's vector by a random one,
//!   unprojected, γ_SA and ε rebuilt at every point, against the committed
//!   difference (`tests/data/nevpt2_qd_functional_device_fd.json`, the
//!   generator below), within 1e-7 of the largest of the three terms.
//! - **PC: the same along the first direction's h and B with the roots
//!   held, and along each root's vector alone** on the curve `(c_r + t
//!   d_r) / ‖c_r + t d_r‖`, d_r a random singlet direction orthogonal to
//!   every root, whose tangent at 0 is d_r: PC's restricted inverse is
//!   differentiated at its kept span, exact where the dropped modes
//!   annihilate the state, so a raw direction of c would test what the
//!   derivative does not claim (`pc_adjoint`'s, the C++ README's "The
//!   dropped rank-projector terms"); ȳ_r·d_r against the difference.
//! - **∂E[W]/∂w_r = ⟨γ̄_SA, γ_r⟩** at fixed (h, B, c) against the
//!   five-point difference of E[W] in w_r alone, SC and PC, within 1e-8
//!   of the larger of the two roots' values.
//! - **The returned elements** are the forward walk's
//!   (`sc_effective_hamiltonian`'s, `pc_effective_hamiltonian`'s over
//!   `builders`' pairs) within 1e-12 hartree, and they are the guard: the
//!   E[W] elements at the undisplaced point within 1e-11 hartree of the
//!   stored ones (the roots are the solver's at a 1e-12 residual in each
//!   process).
//! - **At one root of weight 1, W = 1**, h̄, Λ, ȳ and ε are
//!   `adjoint::sc_adjoint`'s within 1e-12 of the largest element of each,
//!   over SC's `class_energies_adjoint` and over PC's, and γ̄_SA's
//!   ⟨γ̄_SA, γ⟩ is the one weight bar.
//! - **At two seeds**, `qd_adjoint_seeds` and `qd_adjoint_rows_seeds` over
//!   the SC and PC seeds walks at W and a fixed random traceless W are two
//!   one-seed `qd_adjoint` calls: each seed's h̄, Λ, ȳ, weight bars and
//!   elements within 1e-10 of the largest of each, all-electron and frozen. The walk runs each seed's own
//!   operations on the same inputs but SC's Sijrs orbital-energy sums,
//!   formed once and scaled per seed, and the host Λ's own sums and
//!   symmetrization: a few roundings; 1e-10 is the split's bar.
//!   `qd_adjoint_streamed_seeds` the same against two one-seed
//!   `qd_adjoint_streamed` calls, under a tile cap at which each seed's bar
//!   sub-slot holds one of B_cv's 2–3 rows and 5–8 of B_vc's 17, so the bars
//!   move and flush, the one-seed calls' copies beside the gemms; and, the
//!   seeds' beside them, against `qd_adjoint`, all-electron.
//!   Measured on the H100: 2.4e-16 of the largest element at worst.
//! - **The step and the bar**: 3.90625e-6, `nevpt2_adjoint_device.rs`'s;
//!   the bar, 1e-7 of the largest term, is the difference's truncation `h⁴
//!   E⁽⁵⁾ / 30` and its rounding `~ ε |E| / h`, measured in the generator's
//!   doc. E[W] is linear in w at fixed (h, B, c) but for the walks'
//!   denominators, so its difference in w is near exact, and 1e-8 holds it.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use common::fd;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_ci::solver::Solver as CiSolver;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{max_abs, symmetrize, unpack_lower};
use fb_core::stencil::FIRST_5;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals::df_eri::{Bases, EriDims, EriManager, pair_columns};
use fb_mrpt::class::Batch;
use fb_mrpt::class_solve;
use fb_mrpt::functional::Functional;
use fb_mrpt::inputs::EnergyInputs;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::adjoint::{WalkStage, sc_adjoint};
use fb_mrpt::nevpt2::pc;
use fb_mrpt::nevpt2::pc_adjoint::{
    self, pc_effective_hamiltonian_adjoint, pc_effective_hamiltonian_adjoint_scratch,
    pc_effective_hamiltonian_adjoint_seeds, pc_effective_hamiltonian_adjoint_seeds_scratch,
};
use fb_mrpt::nevpt2::qd::{pc_effective_hamiltonian, sc_effective_hamiltonian};
use fb_mrpt::nevpt2::qd_adjoint::{
    QdAdjoint, adjoint_scratch, arrays_len, builders, qd_adjoint, qd_adjoint_rows_seeds,
    qd_adjoint_seeds, qd_adjoint_streamed, qd_adjoint_streamed_seeds, streamed_lens,
    streamed_scratch,
};
use fb_mrpt::nevpt2::sc::{ClassEnergies, ClassEnergy, class_energies_scratch};
use fb_mrpt::nevpt2::sc_adjoint::{
    class_energies_adjoint, class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint,
    sc_effective_hamiltonian_adjoint_scratch, sc_effective_hamiltonian_adjoint_seeds,
    sc_effective_hamiltonian_adjoint_seeds_host, sc_effective_hamiltonian_adjoint_seeds_scratch,
};

use crate::common;

/// The roots and their weights.
const ROOTS: usize = 2;
const WEIGHTS: [f64; ROOTS] = [0.6, 0.4];
/// The frozen orbitals of each run.
const FROZEN: [usize; 2] = [0, 1];
/// The seeds of the correlated core's and the virtuals' rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The CASCI's relative residual and its iterations.
const CI_TOLERANCE: f64 = 1e-12;
const CI_ITERATIONS: usize = 200;
/// The active electrons of each spin.
const ELECTRONS: (usize, usize) = (2, 2);
/// PC's floor, of S's largest eigenvalue. At the round-off cut a mode of S that
/// a root's own metric annihilates is lifted by moving the root off its
/// eigenvector, quadratically, past the cut at the stencil's points, where its
/// amplitude is O(1): root 1's difference was 0.8 against an adjoint of 8e-3.
/// 1e-8 keeps every such mode dropped over the stencil, the dropped counts the
/// guard's and constant over it (the generator asserts it).
const FLOOR: f64 = 1e-8;
/// Every walk at its whole extent.
const BATCH: Batch = Batch::Width(0);

const TEST: &str = "nevpt2_qd_functional_device";
/// The step, W's seed and the directions' the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.90625e-6,
    seed: 33_280,
    directions: [33_281, 33_282],
};
/// ⟨adjoints, direction⟩ against the difference, relative to the largest
/// term.
const DIFFERENCE: f64 = 1e-7;
/// ⟨γ̄_SA, γ_r⟩ against the difference in w_r, relative to the larger.
const WEIGHT_DIFFERENCE: f64 = 1e-8;
/// The adjoint's elements against the forward's, hartree.
const SAME: f64 = 1e-12;
/// One root against `sc_adjoint`, of each output's largest element.
const ONE_ROOT: f64 = 1e-12;
/// The elements at the undisplaced point against the stored ones, hartree.
const GUARD: f64 = 1e-11;
/// Two seeds in one walk against two one-seed calls, relative to the
/// largest element of each output.
const SEEDS: f64 = 1e-10;

/// Where two seeds' Λ is taken: whole on gpu0 (`qd_adjoint_seeds`), on
/// the host (`qd_adjoint_rows_seeds`), or on the host with B_cv and B_vc
/// streamed from B's host end (`qd_adjoint_streamed_seeds`), its copies
/// waited for where they are made or beside its gemms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Gpu0,
    Rows,
    Streamed,
    Beside,
}

impl Target {
    const ALL: [Self; 4] = [Self::Gpu0, Self::Rows, Self::Streamed, Self::Beside];

    /// The tile cap its two seeds stream under: [`streamed_cap`], or
    /// beside, stage slots of two and a half rows, so that the source's
    /// two in thirds and the bars' two in fifths each hold a row.
    fn cap(self, f: &Functional) -> usize {
        let c = &f.counts;
        match self {
            Self::Beside => (5 * c.core.max(c.virt)).div_ceil(2) * 2 * c.aux * size_of::<f64>(),
            _ => streamed_cap(f),
        }
    }
}

/// The tile cap, bytes, the streamed seeds run under: the stage's slots
/// two rows of the longer of B_cv's and B_vc's, so each of two seeds' bar
/// sub-slots holds one, fewer than the block, and its runs move and flush.
fn streamed_cap(f: &Functional) -> usize {
    let c = &f.counts;
    2 * c.core.max(c.virt) * 2 * c.aux * size_of::<f64>()
}

/// The two walks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Walk {
    Sc,
    Pc,
}

impl Walk {
    const ALL: [Self; 2] = [Self::Sc, Self::Pc];

    fn name(self) -> &'static str {
        match self {
            Self::Sc => "sc",
            Self::Pc => "pc",
        }
    }
}

/// W: `TAKEN.seed`'s random symmetric `ROOTS × ROOTS`, row-major.
fn w() -> Vec<f64> {
    let n = ROOTS;
    let raw = fd::direction(TAKEN.seed, n * n);
    (0..n * n)
        .map(|k| raw[k] + raw[(k % n) * n + k / n])
        .collect()
}

/// A direction of (h, B, c): h symmetric `n_mo²`, each B_L symmetric over
/// its orbital pair in B_MO's `[p][q][Q]` layout, and every root's vector.
struct Direction {
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

/// `seed`'s direction over `m` orbitals, `q` aux functions and `len`
/// doubles of vectors.
fn direction(seed: u64, m: usize, q: usize, len: usize) -> Direction {
    let mut h = fd::direction(seed * 100, m * m);
    symmetrize(&mut h, m);
    let b = fd::direction(seed * 100 + 1, m * m * q);
    // Over the trailing aux axis, which `symmetrize` does not take.
    let b = (0..m * m * q)
        .map(|k| {
            let (p, r, l) = (k / (m * q), (k / q) % m, k % q);
            0.5 * (b[k] + b[(r * m + p) * q + l])
        })
        .collect();
    Direction {
        h,
        b,
        c: fd::direction(seed * 100 + 2, len),
    }
}

/// Root `r`'s direction for PC: a random singlet direction orthogonal to
/// every root of `roots` (`ROOTS × dim`), unit.
fn root_direction(s: &Shared, roots: &[f64], r: usize) -> Vec<f64> {
    let dim = s.dim();
    let raw = fd::direction(TAKEN.directions[0] * 100 + 10 + r as u64, dim);
    let mut d = common::singlet(&s.alpha, &s.beta, &raw);
    for c in roots.chunks(dim) {
        let dot: f64 = c.iter().zip(&d).map(|(x, y)| x * y).sum();
        for (x, y) in d.iter_mut().zip(c) {
            *x -= dot * y;
        }
    }
    let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    d.iter().map(|x| x / norm).collect()
}

/// The reference's key: the walk's and the frozen orbitals'.
fn key(walk: Walk, frozen: usize) -> String {
    format!("{}/frozen{frozen}", walk.name())
}

/// The weights' reference's key.
fn weights_key(walk: Walk, frozen: usize) -> String {
    format!("weights/{}/frozen{frozen}", walk.name())
}

fn data() -> PathBuf {
    common::mcscf_data_dir()
}

/// The case's molecule, sizes, mixed orbitals (column-major, `n_ao ×
/// n_mo`) and AO core Hamiltonian.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Vec<f64>,
    h: Vec<f64>,
}

/// A random orthogonal `n × n` matrix, row-major: `seed`'s rows by
/// Gram–Schmidt.
fn rotation(seed: u64, n: usize) -> Vec<f64> {
    let mut u = fd::direction(seed, n * n);
    for i in 0..n {
        for j in 0..i {
            let dot: f64 = (0..n).map(|k| u[i * n + k] * u[j * n + k]).sum();
            for k in 0..n {
                u[i * n + k] -= dot * u[j * n + k];
            }
        }
        let norm = (0..n).map(|k| u[i * n + k].powi(2)).sum::<f64>().sqrt();
        for k in 0..n {
            u[i * n + k] /= norm;
        }
    }
    u
}

/// `c`'s columns `[p0, p0 + len)` replaced by `u` (row-major `len²`)
/// times them.
fn mix(c: &mut [f64], n: usize, p0: usize, u: &[f64], len: usize) {
    let old = c[n * p0..n * (p0 + len)].to_vec();
    for i in 0..len {
        for mu in 0..n {
            c[mu + n * (p0 + i)] = (0..len).map(|k| u[i * len + k] * old[mu + n * k]).sum();
        }
    }
}

fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_fock.json")).expect("casscf_fock.json"),
    )
    .expect("casscf_fock.json");
    let atoms = doc["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = a["coord"]
                .as_array()
                .expect("a coordinate")
                .iter()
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
    let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
    let npy = |file: &str| {
        fb_io::npy::read_npy(&data().join(file))
            .expect("a committed array")
            .data
    };
    let (n_mo, n_core, n_act) = (size("nmo"), size("ncore"), size("ncas"));
    let n_ao = size("nao");
    let mut c = npy(doc["points"]["converged"]["c"].as_str().expect("a file"));
    let n_virt = n_mo - n_core - n_act;
    mix(
        &mut c,
        n_ao,
        1,
        &rotation(MIXED_SEEDS[0], n_core - 1),
        n_core - 1,
    );
    let v0 = n_core + n_act;
    mix(&mut c, n_ao, v0, &rotation(MIXED_SEEDS[1], n_virt), n_virt);
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo,
        n_core,
        n_act,
        c,
        h: npy(doc["h"].as_str().expect("a file")),
    }
}

/// The functional with `frozen` core orbitals left out of the walk.
fn functional(dims: &EriDims, r: &Reference, frozen: usize) -> Functional {
    Functional {
        counts: Counts {
            aux: dims.n_aux,
            core: r.n_core - frozen,
            act: r.n_act,
            virt: r.n_mo - r.n_core - r.n_act,
        },
        frozen,
        electrons: ELECTRONS.0 + ELECTRONS.1,
        tile_bytes: TILE_BYTES,
    }
}

struct Shared {
    basis: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    aux: BasisSet,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
    /// syevd's work at every order the CI's and PC's solves take.
    lwork: usize,
    /// The largest order `lwork` covers.
    order: usize,
    /// The stencil's step, when the probe takes its energies too.
    step: Option<f64>,
    /// Whether the probe runs two seeds against two one-seed calls too.
    seeds: bool,
}

impl Shared {
    fn dim(&self) -> usize {
        self.alpha.count() * self.beta.count()
    }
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
            2,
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

/// What one run of the adjoint read back.
struct Adjoint {
    walk: Walk,
    frozen: usize,
    /// The adjoint's elements' totals, and the forward's, n² row-major.
    totals: Vec<f64>,
    forward: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    weight_bars: Vec<f64>,
}

/// One root at weight 1 and W = 1 against `sc_adjoint` over the walk's
/// one-root reverse: h̄, Λ, y, ε each, and the weight bar against ⟨γ̄, γ⟩.
struct OneRoot {
    walk: Walk,
    frozen: usize,
    got: [Vec<f64>; 4],
    want: [Vec<f64>; 4],
    totals: (f64, f64),
}

/// E[W]'s elements at the undisplaced point, and E[W] at `TAKEN`'s
/// stencil, at −2h, −h, h and 2h, by direction; and in each weight.
struct Stencil {
    walk: Walk,
    frozen: usize,
    value: Vec<f64>,
    /// Whether every point's dropped counts were the undisplaced one's.
    steady: bool,
    energies: Vec<[f64; 4]>,
    weights: Vec<[f64; 4]>,
}

/// The probe's buffers on gpu0, and what it read back.
struct ProbeOutput {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    /// The second seed's h̄, Λ and ȳ.
    second: (DeviceBuf<f64>, DeviceBuf<f64>, DeviceBuf<f64>),
    /// The streamed walk's four stage slots, under [`streamed_cap`], and
    /// their two host ends.
    stage: DeviceBuf<f64>,
    ends: [Option<PinnedBuf<f64>>; 2],
    /// The displaced h_MO, B_MO and vectors of the stencil.
    moved: (DeviceBuf<f64>, DeviceBuf<f64>, DeviceBuf<f64>),
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    tables: Option<common::Tables>,
    ci: Option<CiSolver>,
    staging: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    strings: Option<PinnedBuf<u64>>,
    /// The host's h_MO and B_MO, `[p][q]` and `[p][q][Q]`, and the roots.
    host_h: Vec<f64>,
    host_b: Vec<f64>,
    /// B's pinned host end, `host_b`'s doubles, which the streamed walks'
    /// fetches take by value.
    b_end: Option<PinnedBuf<f64>>,
    roots: Vec<f64>,
    adjoints: Vec<Adjoint>,
    one_root: Vec<OneRoot>,
    stencils: Vec<Stencil>,
    seeded: Vec<Seeded>,
}

/// Two seeds in one walk against two one-seed calls: each seed's h̄, Λ,
/// ȳ, weight bars and elements' totals, got and wanted.
struct Seeded {
    walk: Walk,
    frozen: usize,
    target: Target,
    got: Vec<[Vec<f64>; 5]>,
    want: Vec<[Vec<f64>; 5]>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The head `len` of `device` down through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

/// `host` up into the head of `device` through `staging`.
fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let end = staging.take().expect("the staging is home");
    *staging = Some(upload_at(held.gpu(0).stream(), host, device, 0, end)?);
    Ok(())
}

/// B over the orbitals `c` (`n_ao × m`) on the host from B's packed rows
/// `b`, `[p][q][Q]`.
fn host_b_mo(dims: &EriDims, basis: &BasisSet, b: &[f64], c: &[f64], m: usize) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize);
    });
    let mut bmo = vec![0.0; q * m * m];
    let mut square = vec![0.0; n * n];
    let mut half = vec![0.0; n * m];
    for row in 0..q {
        for (&(mu, nu), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
            square[mu + n * nu] = x;
            square[nu + n * mu] = x;
        }
        for p in 0..m {
            for mu in 0..n {
                half[mu + n * p] = (0..n).map(|nu| square[mu + n * nu] * c[nu + n * p]).sum();
            }
        }
        for p in 0..m {
            for qq in 0..m {
                bmo[(p * m + qq) * q + row] =
                    (0..n).map(|mu| c[mu + n * p] * half[mu + n * qq]).sum();
            }
        }
    }
    bmo
}

/// `Cᵀ h C` over the orbitals `c` (`n_ao × m`), `[p][q]`.
fn host_h_mo(n: usize, r: &Reference, c: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..m {
            out[p * m + qq] = (0..n)
                .map(|mu| {
                    c[mu + n * p]
                        * (0..n)
                            .map(|nu| r.h[mu + n * nu] * c[nu + n * qq])
                            .sum::<f64>()
                })
                .sum();
        }
    }
    out
}

/// `(pq|rs)` and F^I over the whole core from the host's integrals.
struct Host<'a> {
    h: &'a [f64],
    b: &'a [f64],
    m: usize,
    q: usize,
    n_core: usize,
}

impl Host<'_> {
    fn eri(&self, p: usize, qq: usize, r: usize, s: usize) -> f64 {
        let at = |x: usize, y: usize, l: usize| self.b[(x * self.m + y) * self.q + l];
        (0..self.q).map(|l| at(p, qq, l) * at(r, s, l)).sum()
    }

    fn fock(&self, p: usize, qq: usize) -> f64 {
        self.h[p * self.m + qq]
            + (0..self.n_core)
                .map(|j| 2.0 * self.eri(p, qq, j, j) - self.eri(p, j, j, qq))
                .sum::<f64>()
    }
}

/// The SC elements' totals.
fn sc_totals(e: &[ClassEnergies]) -> Vec<f64> {
    e.iter().map(|e| e.total).collect()
}

/// The PC elements' totals.
fn pc_totals(e: &[class_solve::ClassEnergies]) -> Vec<f64> {
    e.iter().map(|e| e.total).collect()
}

/// Σ_MN W_MN H_MN of the elements' totals.
fn functional_of(totals: &[f64]) -> f64 {
    w().iter().zip(totals).map(|(w, t)| w * t).sum()
}

/// PC's elements as SC's, their energies and totals alone, for
/// `sc_adjoint`'s walk.
fn as_sc(e: &class_solve::ClassEnergies) -> ClassEnergies {
    let classes = e.classes.clone().map(|c| ClassEnergy {
        norm: 0.0,
        energy: c.energy,
        amplitudes: Vec::new(),
    });
    ClassEnergies {
        classes,
        total: e.total,
    }
}

/// The run's two string sets on gpu0.
type Sets<'s, 'a> = (&'s DeviceStringSet<'a>, &'s DeviceStringSet<'a>);

/// E[W]'s elements' totals, n² row-major, then PC's dropped counts,
/// eight an element, by `builders` and the forward walk at `weights` over the point's integrals and roots, or `moved`'s.
#[expect(
    clippy::too_many_arguments,
    reason = "the functional, its walk, its weights and where its inputs lie"
)]
fn forward(
    gpu: &GpuResources,
    s: &Shared,
    f: &Functional,
    sets: Sets<'_, '_>,
    walk: Walk,
    weights: &[f64],
    moved: bool,
    out: &mut ProbeOutput,
) -> Result<Vec<f64>> {
    let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
    let (qa, _) = arrays_len(f, weights.len());
    let (h, b, v) = match moved {
        true => (&out.moved.0, &out.moved.1, &out.moved.2),
        false => (&out.h_mo, &out.b_mo, &out.vectors),
    };
    let mut arrays = part_mut(&mut out.arrays, 0, qa);
    let qd = builders(
        gpu,
        f,
        weights,
        (part(h, 0, m * m), part(b, 0, m * m * q)),
        sets,
        (&part(v, 0, weights.len() * dim), Parity::None),
        &mut arrays,
        &mut out.staging,
        &mut out.scratch,
    )?;
    let pairs: Vec<Option<EnergyInputs<'_>>> = qd.pairs().into_iter().map(Some).collect();
    let given = "every entry is given";
    Ok(match walk {
        Walk::Sc => sc_effective_hamiltonian(
            gpu,
            &f.counts,
            &qd.blocks(),
            &pairs,
            &[],
            BATCH,
            &mut out.staging,
            &mut out.scratch,
        )?
        .into_iter()
        .map(|e| e.expect(given).total)
        .collect(),
        Walk::Pc => {
            let elements: Vec<class_solve::ClassEnergies> = pc_effective_hamiltonian(
                gpu,
                &f.counts,
                &qd.blocks(),
                &pairs,
                &[],
                BATCH,
                FLOOR,
                &mut out.staging,
                &mut out.host_info,
                &mut out.scratch,
                &mut out.info,
            )?
            .into_iter()
            .map(|e| e.expect(given))
            .collect();
            let dropped = elements
                .iter()
                .flat_map(|e| e.classes.iter().map(|c| c.dropped as f64));
            elements.iter().map(|e| e.total).chain(dropped).collect()
        }
    })
}

/// E[W] at `(h, b, v)` on the host, the integrals and the roots, at
/// `weights`, and the forward's elements and PC's dropped counts.
#[expect(
    clippy::too_many_arguments,
    reason = "the functional, its walk, its weights and its inputs"
)]
fn energy_at(
    held: &mut Held<'_>,
    s: &Shared,
    f: &Functional,
    sets: Sets<'_, '_>,
    walk: Walk,
    weights: &[f64],
    (h, b, v): (&[f64], &[f64], &[f64]),
    out: &mut ProbeOutput,
) -> Result<(f64, Vec<f64>)> {
    upload(held, h, &mut out.moved.0, &mut out.staging)?;
    upload(held, b, &mut out.moved.1, &mut out.staging)?;
    upload(held, v, &mut out.moved.2, &mut out.staging)?;
    let totals = forward(held.gpu(0), s, f, sets, walk, weights, true, out)?;
    Ok((functional_of(&totals), totals))
}

/// `qd_adjoint` over the first `roots` roots at `weights` and `w`, its
/// h̄, Λ and ȳ left in the probe's buffers: the elements' totals and the
/// weight bars.
#[expect(
    clippy::too_many_arguments,
    reason = "the functional, its walk, its weights and W, and the buffers"
)]
fn adjoint(
    gpu: &GpuResources,
    s: &Shared,
    f: &Functional,
    sets: Sets<'_, '_>,
    walk: Walk,
    (weights, w): (&[f64], &[f64]),
    roots: usize,
    out: &mut ProbeOutput,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
    let (qa, qb) = arrays_len(f, roots);
    let counts = f.counts;
    let integrals = (part(&out.h_mo, 0, m * m), part(&out.b_mo, 0, m * m * q));
    let vectors = part(&out.vectors, 0, roots * dim);
    let buffers = (
        &mut part_mut(&mut out.arrays, 0, qa),
        &mut part_mut(&mut out.bars, 0, qb),
    );
    let outputs = (
        &mut part_mut(&mut out.h_bar, 0, m * m),
        &mut part_mut(&mut out.lambda, 0, m * m * q),
        &mut part_mut(&mut out.y, 0, roots * dim),
    );
    let (host_info, info) = (&mut out.host_info, &mut out.info);
    Ok(match walk {
        Walk::Sc => {
            let got = qd_adjoint(
                gpu,
                f,
                weights,
                integrals,
                sets,
                (&vectors, Parity::None),
                |qd, bars, lambda, transition, host, scratch| {
                    sc_effective_hamiltonian_adjoint(
                        gpu,
                        &counts,
                        &qd.blocks(),
                        &qd.pairs(),
                        w,
                        BATCH,
                        bars,
                        lambda,
                        transition,
                        host,
                        scratch,
                    )
                },
                buffers,
                outputs,
                &mut out.staging,
                &mut out.scratch,
            )?;
            (sc_totals(&got.walked), got.weight_bars)
        }
        Walk::Pc => {
            let got = qd_adjoint(
                gpu,
                f,
                weights,
                integrals,
                sets,
                (&vectors, Parity::None),
                |qd, bars, lambda, transition, host, scratch| {
                    pc_effective_hamiltonian_adjoint(
                        gpu,
                        &counts,
                        &qd.blocks(),
                        &qd.pairs(),
                        w,
                        BATCH,
                        FLOOR,
                        bars,
                        lambda,
                        transition,
                        (host, host_info),
                        scratch,
                        info,
                    )
                },
                buffers,
                outputs,
                &mut out.staging,
                &mut out.scratch,
            )?;
            (pc_totals(&got.walked), got.weight_bars)
        }
    })
}

/// A fixed random symmetric `ROOTS × ROOTS` of trace zero, row-major: a
/// second seed, whose Sijrs bars are skipped.
fn traceless() -> Vec<f64> {
    let n = ROOTS;
    let raw = fd::direction(TAKEN.seed + 1, n * n);
    let mut w: Vec<f64> = (0..n * n)
        .map(|k| raw[k] + raw[(k % n) * n + k / n])
        .collect();
    let trace: f64 = (0..n).map(|j| w[j * n + j]).sum();
    for j in 0..n {
        w[j * n + j] -= trace / n as f64;
    }
    w
}

/// `qd_adjoint_seeds`, `qd_adjoint_rows_seeds` or, under
/// [`Target::cap`], `qd_adjoint_streamed_seeds`, by `target`, over every
/// root at `WEIGHTS` and the seeds `ws`, two: each seed's h̄, Λ, ȳ,
/// weight bars and elements' totals.
#[expect(
    clippy::too_many_arguments,
    reason = "the functional, its walk, its seeds and the buffers"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the buffers, the walk over either source, and the three targets' calls"
)]
fn seeded(
    held: &mut Held<'_>,
    s: &Shared,
    f: &Functional,
    sets: Sets<'_, '_>,
    walk: Walk,
    ws: &[Vec<f64>],
    target: Target,
    out: &mut ProbeOutput,
) -> Result<Vec<[Vec<f64>; 5]>> {
    let gpu = held.gpu(0);
    let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
    let (m2, bq, vl) = (m * m, m * m * q, ROOTS * dim);
    let (qa, qb) = match target {
        Target::Streamed | Target::Beside => streamed_lens(f, ROOTS),
        _ => arrays_len(f, ROOTS),
    };
    let counts = f.counts;
    let integrals = (part(&out.h_mo, 0, m2), part(&out.b_mo, 0, bq));
    let vectors = part(&out.vectors, 0, vl);
    let w_bars: Vec<&[f64]> = ws.iter().map(Vec::as_slice).collect();
    let mut hosts = vec![vec![0.0; bq]; ws.len()];
    let (host_info, info) = (&mut out.host_info, &mut out.info);
    let (h2, l2, y2) = &mut out.second;
    let buffers = (
        &mut part_mut(&mut out.arrays, 0, qa),
        &mut part_mut(&mut out.bars, 0, 2 * qb),
    );
    let lambdas = [part_mut(&mut out.lambda, 0, bq), part_mut(l2, 0, bq)];
    let firsts = [
        (part_mut(&mut out.h_bar, 0, m2), part_mut(&mut out.y, 0, vl)),
        (part_mut(h2, 0, m2), part_mut(y2, 0, vl)),
    ];
    // The walk over both seeds, SC's or PC's, over either source onto
    // any Λ target.
    macro_rules! walked {
        ($blocks:expr, $qd:expr, $sets:expr, $targets:expr, $handoff:expr, $host:expr, $scratch:expr) => {
            match walk {
                Walk::Sc => sc_effective_hamiltonian_adjoint_seeds(
                    gpu,
                    &counts,
                    $blocks,
                    &$qd.pairs(),
                    &w_bars,
                    BATCH,
                    $sets,
                    $targets,
                    &mut *$handoff,
                    &mut vec![
                        0.0;
                        sc_effective_hamiltonian_adjoint_seeds_host(
                            &counts,
                            ROOTS,
                            w_bars.len()
                        )
                    ],
                    $host,
                    $scratch,
                )
                .map(|e| sc_totals(&e)),
                Walk::Pc => pc_effective_hamiltonian_adjoint_seeds(
                    gpu,
                    &counts,
                    $blocks,
                    &$qd.pairs(),
                    &w_bars,
                    BATCH,
                    FLOOR,
                    $sets,
                    $targets,
                    &mut *$handoff,
                    ($host, &mut *host_info),
                    $scratch,
                    &mut *info,
                )
                .map(|e| pc_totals(&e)),
            }
        };
    }
    let got: Vec<QdAdjoint<Vec<f64>>> = match target {
        Target::Gpu0 => {
            let mut outs: Vec<_> = firsts
                .into_iter()
                .zip(lambdas)
                .map(|((h, y), l)| (h, l, y))
                .collect();
            qd_adjoint_seeds(
                gpu,
                f,
                &WEIGHTS,
                integrals,
                sets,
                (&vectors, Parity::None),
                |qd, bars, targets, handoff, host, scratch| {
                    walked!(&qd.blocks(), qd, bars, targets, handoff, host, scratch)
                },
                buffers,
                &mut outs,
                &mut out.staging,
                &mut out.scratch,
            )?
        }
        Target::Rows => {
            let mut outs: Vec<_> = firsts
                .into_iter()
                .zip(hosts.iter_mut())
                .map(|((h, y), l)| (h, l.as_mut_slice(), y))
                .collect();
            qd_adjoint_rows_seeds(
                gpu,
                f,
                &WEIGHTS,
                integrals,
                sets,
                (&vectors, Parity::None),
                |qd, bars, targets, handoff, host, scratch| {
                    walked!(&qd.blocks(), qd, bars, targets, handoff, host, scratch)
                },
                buffers,
                &mut outs,
                &mut out.staging,
                &mut out.scratch,
            )?
        }
        Target::Streamed | Target::Beside => {
            let mut outs: Vec<_> = firsts
                .into_iter()
                .zip(hosts.iter_mut())
                .map(|((h, y), l)| (h, l.as_mut_slice(), y))
                .collect();
            let slot = fb_mrpt::integrals::streamed_scratch(&counts, target.cap(f));
            let streams = [ForkStream::new(0), ForkStream::new(0)];
            let beside = (target == Target::Beside).then(|| streams.each_ref());
            // Each seed's bar sub-slot, half a slot, or a fifth of the two
            // slots with one spare, holds a row and fewer than B_cv or
            // B_vc has, so the bars' runs move and flush.
            let sub = 2 * slot / (2 * ws.len() + usize::from(beside.is_some()));
            let (nc, nv) = (counts.core, counts.virt);
            let (cv, vc) = (sub / (nv * q), sub / (nc * q));
            println!(
                "{walk:?} frozen {} {target:?}: a seed's bar sub-slot holds {cv} of B_cv's {nc} rows \
                 ({} runs) and {vc} of B_vc's {nv} ({} runs)",
                f.frozen,
                nc.div_ceil(cv.max(1)),
                nv.div_ceil(vc.max(1))
            );
            if cv.min(vc) == 0 || (cv >= nc && vc >= nv) {
                return Err(Error::config(
                    "the streamed seeds' bar sub-slots hold no row, or B_cv and B_vc whole",
                ));
            }
            let [end, bars_end] = &mut out.ends;
            let f = &Functional {
                tile_bytes: target.cap(f),
                ..*f
            };
            qd_adjoint_streamed_seeds(
                gpu,
                f,
                &WEIGHTS,
                (integrals.0, &mut out.b_end),
                sets,
                (&vectors, Parity::None),
                |qd, source, bars, targets, handoff, host, scratch| {
                    walked!(source, qd, bars, targets, handoff, host, scratch)
                },
                buffers,
                &mut outs,
                &mut out.staging,
                WalkStage {
                    slots: &mut part_mut(&mut out.stage, 0, 4 * slot),
                    ends: [end, bars_end],
                    beside,
                },
                &mut out.scratch,
            )?
        }
    };
    let mut each = Vec::new();
    for (k, seed) in got.into_iter().enumerate() {
        let (h, l, y) = match k {
            0 => (&out.h_bar, &out.lambda, &out.y),
            _ => (&out.second.0, &out.second.1, &out.second.2),
        };
        let lambda = match target {
            Target::Gpu0 => download(held, l, bq, &mut out.staging)?,
            _ => hosts[k].clone(),
        };
        each.push([
            download(held, h, m2, &mut out.staging)?,
            lambda,
            download(held, y, vl, &mut out.staging)?,
            seed.weight_bars,
            seed.walked,
        ]);
    }
    Ok(each)
}

/// `qd_adjoint_streamed` at one seed `w` over every root at `WEIGHTS`,
/// under [`streamed_cap`]: its h̄, Λ, ȳ, weight bars and elements' totals,
/// the streamed seeds' reference, its copies beside its gemms.
fn streamed_one(
    held: &mut Held<'_>,
    s: &Shared,
    f: &Functional,
    sets: Sets<'_, '_>,
    walk: Walk,
    w: &[f64],
    out: &mut ProbeOutput,
) -> Result<[Vec<f64>; 5]> {
    let gpu = held.gpu(0);
    let f = &Functional {
        tile_bytes: streamed_cap(f),
        ..*f
    };
    let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
    let (m2, bq, vl) = (m * m, m * m * q, ROOTS * dim);
    let ((qa, qb), counts) = (streamed_lens(f, ROOTS), f.counts);
    let vectors = part(&out.vectors, 0, vl);
    let mut lambda = vec![0.0; bq];
    let (host_info, info) = (&mut out.host_info, &mut out.info);
    let slot = fb_mrpt::integrals::streamed_scratch(&counts, f.tile_bytes);
    let beside = [ForkStream::new(0), ForkStream::new(0)];
    let [end, bars_end] = &mut out.ends;
    let got = qd_adjoint_streamed(
        gpu,
        f,
        &WEIGHTS,
        (part(&out.h_mo, 0, m2), &mut out.b_end),
        sets,
        (&vectors, Parity::None),
        |qd, source, bars, target, transition, host, scratch| match walk {
            Walk::Sc => sc_effective_hamiltonian_adjoint(
                gpu,
                &counts,
                source,
                &qd.pairs(),
                w,
                BATCH,
                bars,
                target,
                transition,
                host,
                scratch,
            )
            .map(|e| sc_totals(&e)),
            Walk::Pc => pc_effective_hamiltonian_adjoint(
                gpu,
                &counts,
                source,
                &qd.pairs(),
                w,
                BATCH,
                FLOOR,
                bars,
                target,
                transition,
                (host, host_info),
                scratch,
                info,
            )
            .map(|e| pc_totals(&e)),
        },
        (
            &mut part_mut(&mut out.arrays, 0, qa),
            &mut part_mut(&mut out.bars, 0, qb),
        ),
        (
            &mut part_mut(&mut out.h_bar, 0, m2),
            &mut lambda[..],
            &mut part_mut(&mut out.y, 0, vl),
        ),
        &mut out.staging,
        WalkStage {
            slots: &mut part_mut(&mut out.stage, 0, 4 * slot),
            ends: [end, bars_end],
            beside: Some(beside.each_ref()),
        },
        &mut out.scratch,
    )?;
    Ok([
        download(held, &out.h_bar, m2, &mut out.staging)?,
        lambda,
        download(held, &out.y, vl, &mut out.staging)?,
        got.weight_bars,
        got.walked,
    ])
}

/// `sc_adjoint` over root 0 alone with the walk's one-root reverse, its
/// h̄, Λ and y left in the probe's buffers: the energy and ε.
fn one_root(
    gpu: &GpuResources,
    s: &Shared,
    f: &Functional,
    sets: Sets<'_, '_>,
    walk: Walk,
    out: &mut ProbeOutput,
) -> Result<(f64, Vec<f64>)> {
    let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
    let (len, counts) = (f.arrays_len(), f.counts);
    let (host_info, info) = (&mut out.host_info, &mut out.info);
    let (energies, epsilon) = sc_adjoint(
        gpu,
        f,
        (part(&out.h_mo, 0, m * m), part(&out.b_mo, 0, m * m * q)),
        sets,
        (&part(&out.vectors, 0, dim), Parity::None),
        |built, bars, lambda, host, scratch| match walk {
            Walk::Sc => class_energies_adjoint(
                gpu,
                &counts,
                &built.blocks(),
                &built.inputs(),
                BATCH,
                bars,
                lambda,
                host,
                scratch,
            ),
            Walk::Pc => pc_adjoint::class_energies_adjoint(
                gpu,
                &counts,
                &built.blocks(),
                &built.inputs(),
                BATCH,
                FLOOR,
                bars,
                lambda,
                host,
                host_info,
                scratch,
                info,
            )
            .map(|e| as_sc(&e)),
        },
        (
            &mut part_mut(&mut out.arrays, 0, len),
            &mut part_mut(&mut out.bars, 0, len),
        ),
        (
            &mut part_mut(&mut out.h_bar, 0, m * m),
            &mut part_mut(&mut out.lambda, 0, m * m * q),
            &mut part_mut(&mut out.y, 0, dim),
        ),
        &mut out.staging,
        &mut out.scratch,
    )?;
    Ok((energies.total, epsilon))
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

    #[expect(
        clippy::too_many_lines,
        reason = "one layout: each call's scratch is the largest of the arms sized before it"
    )]
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let dim = s.dim();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let order = s.order;
        let lwork = |o| match o <= order {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {o}"))),
        };
        let ci = CiSolver::new(
            &mut device,
            &mut pinned,
            &sizing,
            (&s.alpha, &s.beta),
            ROOTS,
            lwork,
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let (mut need, mut arrays, mut bars, mut slot) = ((0, 0), 0, 0, 0);
        let mut more = |(d, p): (usize, usize)| need = (need.0.max(d), need.1.max(p));
        for frozen in FROZEN {
            let f = functional(&s.dims, r, frozen);
            let c = &f.counts;
            let sc_walk = sc_effective_hamiltonian_adjoint_scratch(c, BATCH)?;
            let pc_walk = pc_effective_hamiltonian_adjoint_scratch(c, ROOTS, BATCH, s.lwork)?;
            more(adjoint_scratch(&f, dim, sc_walk)?);
            more(adjoint_scratch(&f, dim, pc_walk)?);
            more(f.builders_scratch(dim)?);
            more(class_energies_scratch(c, BATCH)?);
            more(pc::class_energies_scratch(c, BATCH, s.lwork)?);
            more(f.adjoint_scratch(dim)?);
            more(class_energies_adjoint_scratch(c, BATCH)?);
            more(pc_adjoint::class_energies_adjoint_scratch(
                c, BATCH, s.lwork,
            )?);
            more(adjoint_scratch(
                &f,
                dim,
                sc_effective_hamiltonian_adjoint_seeds_scratch(c, BATCH, 2)?,
            )?);
            more(adjoint_scratch(
                &f,
                dim,
                pc_effective_hamiltonian_adjoint_seeds_scratch(c, ROOTS, BATCH, s.lwork, 2)?,
            )?);
            // Λ on the host: one row of it through the scratch and the end.
            more((m * q, m * q));
            let (qa, qb) = arrays_len(&f, ROOTS);
            arrays = arrays.max(qa).max(f.arrays_len());
            bars = bars.max(2 * qb).max(f.arrays_len());
            // Streamed under each cap, one seed and two.
            for target in [Target::Streamed, Target::Beside] {
                let f = Functional {
                    tile_bytes: target.cap(&f),
                    ..f
                };
                for seeds in [1, 2] {
                    let sc = sc_effective_hamiltonian_adjoint_seeds_scratch(c, BATCH, seeds)?;
                    let pc = pc_effective_hamiltonian_adjoint_seeds_scratch(
                        c, ROOTS, BATCH, s.lwork, seeds,
                    )?;
                    for walk in [sc, pc] {
                        let with = (dim, Parity::None);
                        more(streamed_scratch(&f, ROOTS, seeds, with, walk)?);
                    }
                }
                slot = slot.max(fb_mrpt::integrals::streamed_scratch(c, f.tile_bytes));
            }
            let (sa, sb) = streamed_lens(&f, ROOTS);
            arrays = arrays.max(sa);
            bars = bars.max(2 * sb);
        }
        let staging = [n * m, m * m * q, sizing.staging_len(), need.1, ROOTS * dim]
            .into_iter()
            .max()
            .unwrap_or(0);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            h_mo: dev(m * m),
            b_mo: dev(m * m * q),
            vectors: dev(ROOTS * dim),
            arrays: dev(arrays),
            bars: dev(bars),
            h_bar: dev(m * m),
            lambda: dev(m * m * q),
            y: dev(ROOTS * dim),
            second: (dev(m * m), dev(m * m * q), dev(ROOTS * dim)),
            stage: dev(4 * slot),
            ends: [Some(budget.pinned(0, slot)), Some(budget.pinned(0, slot))],
            moved: (dev(m * m), dev(m * m * q), dev(ROOTS * dim)),
            scratch: dev(need.0),
            info: budget.device::<i32>(0, 1),
            tables: Some(tables),
            ci: Some(ci),
            staging: Some(budget.pinned(0, staging)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
            strings: Some(budget.pinned(0, strings)),
            host_h: Vec::new(),
            host_b: Vec::new(),
            b_end: Some(budget.pinned(0, m * m * q)),
            roots: Vec::new(),
            adjoints: Vec::new(),
            one_root: Vec::new(),
            stencils: Vec::new(),
            seeded: Vec::new(),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let dim = s.dim();
        let (m2, bq, vl) = (m * m, m * m * q, ROOTS * dim);
        let manager = &view.read(EriS).manager;
        let mut t = out
            .tables
            .take()
            .expect("laid out once")
            .carve(lease, (&s.alpha, &s.beta));
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);

        // The integrals at the orbitals, on the host and up.
        let (b_rows, _) = manager.b_whole()?;
        out.host_b = host_b_mo(&s.dims, &s.basis, &b_rows, &r.c, m);
        (out.b_end.as_mut().expect("made")).copy_from_slice(&out.host_b);
        out.host_h = host_h_mo(n, r, &r.c, m);
        upload(held, &out.host_h, &mut out.h_mo, &mut out.staging)?;
        upload(held, &out.host_b, &mut out.b_mo, &mut out.staging)?;

        // The CASCI's two lowest singlets.
        let host = Host {
            h: &out.host_h,
            b: &out.host_b,
            m,
            q,
            n_core: r.n_core,
        };
        let a0 = r.n_core;
        let h_eff: Vec<f64> = (0..a * a)
            .map(|k| host.fock(a0 + k / a, a0 + k % a))
            .collect();
        let eri: Vec<f64> = (0..a.pow(4))
            .map(|k| {
                let (tt, u, v, x) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
                host.eri(a0 + tt, a0 + u, a0 + v, a0 + x)
            })
            .collect();
        let staging = out.staging.take().expect("the staging is home");
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), 0.0, &h_eff, &eri, staging)?
            .sync()?;
        out.staging = Some(staging);
        let mut solving = out.ci.take().expect("laid out once").carve(lease);
        let solved = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut out.vectors, 0, vl),
        )?;
        println!(
            "the CASCI's roots: {:?} (E_core aside), ⟨S²⟩ {:?}, {} iterations",
            solved.energies, solved.spin_squares, solved.iterations
        );
        out.roots = download(held, &out.vectors, vl, &mut out.staging)?;
        let wm = w();

        for frozen in FROZEN {
            let f = functional(&s.dims, r, frozen);
            let sets = (&t.sets.0, &t.sets.1);
            for walk in Walk::ALL {
                let forward_totals = forward(held.gpu(0), s, &f, sets, walk, &WEIGHTS, false, out)?;
                let (totals, weight_bars) =
                    adjoint(held.gpu(0), s, &f, sets, walk, (&WEIGHTS, &wm), ROOTS, out)?;
                out.adjoints.push(Adjoint {
                    walk,
                    frozen,
                    totals,
                    forward: forward_totals.clone(),
                    h_bar: download(held, &out.h_bar, m2, &mut out.staging)?,
                    lambda: download(held, &out.lambda, bq, &mut out.staging)?,
                    y: download(held, &out.y, vl, &mut out.staging)?,
                    weight_bars,
                });

                // One root at weight 1 and W = 1 against sc_adjoint.
                let (got_totals, _) =
                    adjoint(held.gpu(0), s, &f, sets, walk, (&[1.0], &[1.0]), 1, out)?;
                let got_eps = {
                    // ε at one root: the builders' own, re-read.
                    let (oa, _) = arrays_len(&f, 1);
                    let mut arrays = part_mut(&mut out.arrays, 0, oa);
                    let qd = builders(
                        held.gpu(0),
                        &f,
                        &[1.0],
                        (part(&out.h_mo, 0, m2), part(&out.b_mo, 0, bq)),
                        sets,
                        (&part(&out.vectors, 0, dim), Parity::None),
                        &mut arrays,
                        &mut out.staging,
                        &mut out.scratch,
                    )?;
                    qd.epsilon().to_vec()
                };
                let got = [
                    download(held, &out.h_bar, m2, &mut out.staging)?,
                    download(held, &out.lambda, bq, &mut out.staging)?,
                    download(held, &out.y, dim, &mut out.staging)?,
                    got_eps,
                ];
                let (want_total, want_eps) = one_root(held.gpu(0), s, &f, sets, walk, out)?;
                let want = [
                    download(held, &out.h_bar, m2, &mut out.staging)?,
                    download(held, &out.lambda, bq, &mut out.staging)?,
                    download(held, &out.y, dim, &mut out.staging)?,
                    want_eps,
                ];
                out.one_root.push(OneRoot {
                    walk,
                    frozen,
                    got,
                    want,
                    totals: (got_totals[0], want_total),
                });

                // Two seeds, W and a traceless W, against two one-seed
                // calls, Λ on gpu0, on the host, and on the host streamed
                // (against two streamed one-seed calls, and beside its
                // gemms against the resident ones).
                if s.seeds {
                    let ws = [wm.clone(), traceless()];
                    let mut want = Vec::new();
                    for w in &ws {
                        let (totals, weight_bars) =
                            adjoint(held.gpu(0), s, &f, sets, walk, (&WEIGHTS, w), ROOTS, out)?;
                        want.push([
                            download(held, &out.h_bar, m2, &mut out.staging)?,
                            download(held, &out.lambda, bq, &mut out.staging)?,
                            download(held, &out.y, vl, &mut out.staging)?,
                            weight_bars,
                            totals,
                        ]);
                    }
                    let mut streamed = Vec::new();
                    for w in &ws {
                        streamed.push(streamed_one(held, s, &f, sets, walk, w, out)?);
                    }
                    // Beside, the bars' two slots hold five rows, and a slot
                    // is never past B_cv's: a core of three.
                    let over = |t: &Target| *t != Target::Beside || f.counts.core > 2;
                    for target in Target::ALL.into_iter().filter(over) {
                        let got = seeded(held, s, &f, sets, walk, &ws, target, out)?;
                        let want = match target {
                            Target::Streamed => streamed.clone(),
                            _ => want.clone(),
                        };
                        out.seeded.push(Seeded {
                            walk,
                            frozen,
                            target,
                            got,
                            want,
                        });
                    }
                }

                // Under the generator, E[W] at the stencil's points.
                let Some(step) = s.step else {
                    continue;
                };
                let points = [-2.0, -1.0, 1.0, 2.0];
                let roots = out.roots.clone();
                let moved = |base: &[f64], by: &[f64], x: f64| -> Vec<f64> {
                    base.iter().zip(by).map(|(v, w)| v + x * w).collect()
                };
                let mut energies = Vec::new();
                let mut steady = true;
                let mut directions: Vec<(Option<Direction>, Option<usize>)> = match walk {
                    Walk::Sc => TAKEN
                        .directions
                        .iter()
                        .map(|&seed| (Some(direction(seed, m, q, vl)), None))
                        .collect(),
                    Walk::Pc => {
                        let mut d = direction(TAKEN.directions[0], m, q, vl);
                        d.c.iter_mut().for_each(|x| *x = 0.0);
                        std::iter::once((Some(d), None))
                            .chain((0..ROOTS).map(|root| (None, Some(root))))
                            .collect()
                    }
                };
                for (d, root) in directions.drain(..) {
                    let mut e = [0.0; 4];
                    for (slot, x) in e.iter_mut().zip(points) {
                        let x = x * step;
                        let (h, b, mut v) = match &d {
                            Some(d) => (
                                moved(&out.host_h, &d.h, x),
                                moved(&out.host_b, &d.b, x),
                                moved(&roots, &d.c, x),
                            ),
                            None => (out.host_h.clone(), out.host_b.clone(), roots.clone()),
                        };
                        if let Some(root) = root {
                            let d = root_direction(s, &roots, root);
                            let c = &mut v[root * dim..(root + 1) * dim];
                            for (ci, di) in c.iter_mut().zip(&d) {
                                *ci += x * di;
                            }
                            let norm = c.iter().map(|z| z * z).sum::<f64>().sqrt();
                            c.iter_mut().for_each(|z| *z /= norm);
                        }
                        let (e, got) =
                            energy_at(held, s, &f, sets, walk, &WEIGHTS, (&h, &b, &v), out)?;
                        steady &= got[ROOTS * ROOTS..] == forward_totals[ROOTS * ROOTS..];
                        *slot = e;
                    }
                    energies.push(e);
                }
                let mut weights = Vec::new();
                for root in 0..ROOTS {
                    let mut e = [0.0; 4];
                    for (slot, x) in e.iter_mut().zip(points) {
                        let mut wt = WEIGHTS;
                        wt[root] += x * step;
                        let (h, b) = (out.host_h.clone(), out.host_b.clone());
                        let (e, got) =
                            energy_at(held, s, &f, sets, walk, &wt, (&h, &b, &roots), out)?;
                        steady &= got[ROOTS * ROOTS..] == forward_totals[ROOTS * ROOTS..];
                        *slot = e;
                    }
                    weights.push(e);
                }
                out.stencils.push(Stencil {
                    walk,
                    frozen,
                    value: forward_totals,
                    steady,
                    energies,
                    weights,
                });
            }
        }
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

/// The plan on gpu0, budgeted and run; with a `step`, the stencil's
/// energies at it too.
fn run(step: Option<f64>) -> Plan<Run> {
    run_with(step, false)
}

/// [`run`], the probe running two seeds against two one-seed calls where
/// `seeds`.
fn run_with(step: Option<f64>, seeds: bool) -> Plan<Run> {
    let reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let alpha = StringSet::new(reference.n_act, ELECTRONS.0).unwrap();
    let beta = StringSet::new(reference.n_act, ELECTRONS.1).unwrap();
    let a = reference.n_act;
    let order = (alpha.count() * beta.count()).max(a.pow(3)).max(2 * a * a);
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap()
    };
    let devices = [0];
    let bus = Arc::new(Run {
        ledger: fb_core_gpu::testing::ledger(&devices).unwrap(),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            dims,
            metric,
            aux,
            reference,
            alpha,
            beta,
            lwork,
            order,
            step,
            seeds,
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `adj`'s elements against the forward's, and the guard.
fn guarded(adj: &Adjoint, reference: &fd::Case) {
    let (walk, fr) = (adj.walk, adj.frozen);
    let off = adj
        .totals
        .iter()
        .zip(&adj.forward)
        .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    assert!(
        off <= SAME,
        "{walk:?} frozen {fr}: the adjoint's elements are {off:e} off the forward's"
    );
    let moved = fd::guard(TEST, reference, &adj.forward, GUARD);
    println!("{walk:?} frozen {fr}: E[W]'s elements moved by {moved:.1e} since the reference");
}

/// `got` (the adjoints' terms along a direction) against `diff`.
fn against(what: &str, terms: &[f64], diff: f64) {
    let sum: f64 = terms.iter().sum();
    let big = max_abs(terms);
    let off = (sum - diff).abs();
    println!(
        "{what}: terms {terms:?}; sum {sum:.12e}, difference {diff:.12e}, off {off:.1e} of \
         the largest term {big:.1e}"
    );
    assert!(big > 0.0, "{what}: no adjoint");
    assert!(
        off <= DIFFERENCE * big,
        "{what}: {off:e} off the difference, past {DIFFERENCE:e} of {big:e}"
    );
}

/// Slow: `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_bars_match_the_difference_of_e_w_with_and_without_a_frozen_core() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let (m, q, vl) = (r.n_mo, s.dims.n_aux, ROOTS * s.dim());
    let mut seen = 0;
    for adj in probe.adjoints.iter().filter(|a| a.walk == Walk::Sc) {
        let fr = adj.frozen;
        let reference = fd::read(TEST, &TAKEN, &key(Walk::Sc, fr));
        guarded(adj, &reference);
        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let d = direction(seed, m, q, vl);
            let terms = [
                dot(&adj.h_bar, &d.h),
                dot(&adj.lambda, &d.b),
                dot(&adj.y, &d.c),
            ];
            against(
                &format!("SC frozen {fr} direction {u}"),
                &terms,
                reference.difference[u][0],
            );
        }
        seen += 1;
    }
    assert_eq!(seen, FROZEN.len());
}

/// Slow: `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_bars_match_the_difference_of_e_w_along_the_integrals_and_each_root() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let (m, q, dim) = (r.n_mo, s.dims.n_aux, s.dim());
    let mut seen = 0;
    for adj in probe.adjoints.iter().filter(|a| a.walk == Walk::Pc) {
        let fr = adj.frozen;
        let reference = fd::read(TEST, &TAKEN, &key(Walk::Pc, fr));
        guarded(adj, &reference);
        let d = direction(TAKEN.directions[0], m, q, ROOTS * dim);
        let terms = [dot(&adj.h_bar, &d.h), dot(&adj.lambda, &d.b)];
        against(
            &format!("PC frozen {fr} along h and B"),
            &terms,
            reference.difference[0][0],
        );
        for root in 0..ROOTS {
            let d = root_direction(s, &probe.roots, root);
            let y = &adj.y[root * dim..(root + 1) * dim];
            against(
                &format!("PC frozen {fr} along root {root}"),
                &[dot(y, &d)],
                reference.difference[1 + root][0],
            );
        }
        seen += 1;
    }
    assert_eq!(seen, FROZEN.len());
}

/// Slow: `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_weight_bar_is_the_difference_of_e_w_in_that_weight() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run(None);
    let probe = plan.output(Probe);
    assert_eq!(probe.adjoints.len(), Walk::ALL.len() * FROZEN.len());
    for adj in &probe.adjoints {
        let (walk, fr) = (adj.walk, adj.frozen);
        let reference = fd::read(TEST, &TAKEN, &weights_key(walk, fr));
        guarded(adj, &reference);
        let big = max_abs(&adj.weight_bars);
        assert!(
            big > 1e-6,
            "{walk:?} frozen {fr}: the weight bars are empty"
        );
        for (root, (&got, diff)) in adj
            .weight_bars
            .iter()
            .zip(&reference.difference)
            .enumerate()
        {
            let off = (got - diff[0]).abs();
            println!(
                "{walk:?} frozen {fr} w_{root}: ⟨γ̄_SA, γ_r⟩ {got:.12e}, difference {:.12e}, off \
                 {off:.1e} of {big:.1e}",
                diff[0]
            );
            assert!(
                off <= WEIGHT_DIFFERENCE * big,
                "{walk:?} frozen {fr} w_{root}: {off:e} off the difference, past \
                 {WEIGHT_DIFFERENCE:e} of {big:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk() {
    let plan = run(None);
    let probe = plan.output(Probe);
    assert_eq!(probe.one_root.len(), Walk::ALL.len() * FROZEN.len());
    for one in &probe.one_root {
        let (walk, fr) = (one.walk, one.frozen);
        let (got, want) = one.totals;
        assert!(
            (got - want).abs() <= SAME,
            "{walk:?} frozen {fr}: the energy {got:e} is not sc_adjoint's {want:e}"
        );
        for (what, (got, want)) in ["h̄", "Λ", "y", "ε"]
            .into_iter()
            .zip(one.got.iter().zip(&one.want))
        {
            assert_eq!(got.len(), want.len(), "{what}'s length");
            let of = max_abs(want);
            let off = got
                .iter()
                .zip(want)
                .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
            println!("{walk:?} frozen {fr}: {what} off by {off:.1e} of {of:.3e}");
            assert!(of > 1e-6, "{walk:?} frozen {fr}: {what} is empty");
            assert!(
                off <= ONE_ROOT * of,
                "{walk:?} frozen {fr}: {what} is {off:e} off sc_adjoint's, of {of:e}"
            );
        }
    }
}

/// SC-QD's E[W] backwards over two seeds in one walk against two one-seed
/// calls.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_two_seeds_it_is_two_one_seed_calls() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run_with(None, true);
    let probe = plan.output(Probe);
    assert_eq!(
        probe.seeded.len(),
        Walk::ALL.len() * (3 * FROZEN.len() + 1),
        "every walk, frozen core and Λ target, beside the gemms all-electron"
    );
    for one in &probe.seeded {
        let (walk, fr, rows) = (one.walk, one.frozen, one.target);
        assert_eq!(one.got.len(), 2, "two seeds");
        for (k, (got, want)) in one.got.iter().zip(&one.want).enumerate() {
            for (what, (got, want)) in ["h̄", "Λ", "ȳ", "the weight bars", "the elements"]
                .into_iter()
                .zip(got.iter().zip(want))
            {
                assert_eq!(got.len(), want.len(), "{what}'s length");
                let of = max_abs(want);
                let off = got
                    .iter()
                    .zip(want)
                    .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
                println!(
                    "{walk:?} frozen {fr} {rows:?} seed {k}: {what} off by {off:.1e} of {of:.3e}"
                );
                assert!(of > 0.0, "{walk:?} frozen {fr} seed {k}: {what} is empty");
                assert!(
                    off <= SEEDS * of,
                    "{walk:?} frozen {fr} {rows:?} seed {k}: {what} is {off:e} off the \
                     one-seed call's, of {of:e}"
                );
            }
        }
    }
}

/// The five-point differences of E[W] (`Σ_MN W_MN H_MN`, W `TAKEN.seed`'s)
/// at `WEIGHTS`: SC's along `TAKEN`'s two directions of (h, B, every
/// root), PC's along the first's (h, B) with the roots held and along each
/// root's normalized curve, and each walk's in each weight alone, all
/// all-electron and frozen; and E[W]'s elements at the undisplaced point,
/// their guard (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed").
///
/// **The step.** At 3.90625e-6 the differences were measured against the
/// adjoints at most 1.1e-10 off along SC's directions (2.4e-9 of the
/// largest term, about 5e-2), 6.1e-11 along PC's (4.3e-9 of about 1.4e-2)
/// and 1.8e-11 in a weight (3e-10 of about 6e-2): the truncation and
/// rounding `nevpt2_adjoint_device.rs`'s generator measured at this step,
/// under the bars of 1e-7 and 1e-8 by a factor of 30 at least. Every
/// stencil's PC dropped counts are the point's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let plan = run(Some(TAKEN.h));
    let probe = plan.output(Probe);
    let h = TAKEN.h;
    // `f` at -2, -1, 1 and 2 steps.
    let five = |f: &[f64; 4]| {
        FIRST_5.accumulate(h, |k| {
            [f[match k {
                -2 => 0,
                -1 => 1,
                1 => 2,
                _ => 3,
            }]]
        })
    };
    let mut cases = BTreeMap::new();
    for st in &probe.stencils {
        assert!(
            st.steady,
            "{:?} frozen {}: a dropped count moved over the stencil",
            st.walk, st.frozen
        );
        cases.insert(
            key(st.walk, st.frozen),
            fd::Case {
                value: st.value.clone(),
                difference: st.energies.iter().map(five).collect(),
            },
        );
        cases.insert(
            weights_key(st.walk, st.frozen),
            fd::Case {
                value: st.value.clone(),
                difference: st.weights.iter().map(five).collect(),
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
