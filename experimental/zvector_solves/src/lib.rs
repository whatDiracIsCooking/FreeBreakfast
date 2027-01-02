//! The harness the Z-vector solve prototypes run in (milestone 90).
//!
//! - **The points** ([`Spec`]): a state-averaged CASSCF converged through
//!   `fb-steps` ([`converge`]), its `casscf_orbitals.npy` and
//!   `casscf_ci.npy` read back, then a bus of two steps of its own
//!   ([`run`]): `eri` builds the manager's B, `point` forms the
//!   active-space integrals at the point's orbitals, H₀, the weighted RDMs
//!   and the Fock, H and H̃ (`RelaxedHessian`, its CI response at
//!   `response_tolerance_for` the solve's tolerance) and H's diagonal, as
//!   `mcscf/gpu/tests/device/zvectors_device.rs`'s probe builds them.
//! - **Three right-hand sides a point** ([`Column`]), in the energy's rows
//!   (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"): root
//!   1's g_1 with seeded random CI rows a root, projected off every root
//!   and scaled to ‖g_1‖; the CASSCF coupling's g^(01) of `fb_mcscf::nac`,
//!   no CI rows, at `nac::tolerance`'s gap-scaled tolerance; and a second
//!   seeded column of both kinds.
//! - **The baseline** ([`baseline`]): `BlockTenants::solve`, one call a
//!   column, and its counts ([`Solved`]).
//! - **The check** ([`unreduced`]): each column's unreduced residual from
//!   one `apply_coupled` at λ, written here and not read off the solve.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a harness's own plans and host arrays; it reads its results back"
)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Lease, Ledger, LockId,
    ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{
    ActiveSpaceInto, ActiveSpaceScratch, Bases, EriDims, EriManager, PassSize,
};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::zvector::{BlockSpans, BlockTenants, Lambda, response_tolerance_for};

pub mod averaged;
pub mod batched;
pub mod carried;
pub mod casscf_start;
pub mod configurations;
pub mod coupled;
pub mod coupled_carried;
pub mod extrapolated;
pub mod fp32_jk;
pub mod inner_block;
pub mod path;
pub mod shared_probe;

/// Every column's tolerance but the coupling's, the default
/// `response_tolerance`.
pub const TOLERANCE: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The seeds of the random rows: column 1's CI rows, column 3's orbital
/// and CI rows.
const SEEDS: [u64; 3] = [4797, 4798, 4799];

/// A point: its name and the `fb-steps` config that converges it, the
/// geometry and the `[casscf]` table, with an `input` directory where the
/// CASSCF starts from one.
pub struct Spec {
    /// The table's row.
    pub name: String,
    /// The xyz file, absolute.
    pub xyz: PathBuf,
    /// `[molecule]`'s charge.
    pub charge: i32,
    /// The `[casscf]` table's lines.
    pub casscf: String,
    /// The run whose orbitals and CI the CASSCF starts from.
    pub input: Option<PathBuf>,
}

impl Spec {
    /// Skew water (`examples/water_cs.xyz`), CAS(4,4) frontier, three
    /// roots at equal weights, `conv_tol_grad` 1e-8.
    #[must_use]
    pub fn water(root: &Path) -> Spec {
        Spec {
            name: "skew water SA(3)-CAS(4,4)".into(),
            xyz: root.join("examples/water_cs.xyz"),
            charge: 0,
            casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nconv_tol_grad = 1e-8\n".into(),
            input: None,
        }
    }

    /// Decapentaene (`tests/data/decapentaene.xyz`), its π CAS(10,10),
    /// two roots at equal weights.
    #[must_use]
    pub fn decapentaene(root: &Path) -> Spec {
        Spec {
            name: "decapentaene SA(2)-CAS(10,10)".into(),
            xyz: root.join("tests/data/decapentaene.xyz"),
            charge: 0,
            casscf: "ncas = 10\nnelecas = 10\nnroots = 2\n\
                     active = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n"
                .into(),
            input: None,
        }
    }

    /// L-RSB SA(2)-CAS(12,12) carried one MD step: `dir` holds
    /// `lrsb_md.xyz` and `lrsb_carried.toml`, whose `input` names the
    /// converged run's directory (the workstation's
    /// `.temp/nevpt2/rsb/sim/md_step`).
    ///
    /// # Errors
    /// `InvalidConfig` for a missing file or no `input` line.
    pub fn lrsb(dir: &Path) -> Result<Spec> {
        let carried = dir.join("lrsb_carried.toml");
        let text = std::fs::read_to_string(&carried)
            .map_err(|e| Error::config(format!("{}: {e}", carried.display())))?;
        let input = text
            .lines()
            .find_map(|l| {
                let (k, v) = l.split_once('=')?;
                (k.trim() == "input").then(|| v.trim().trim_matches('"').to_owned())
            })
            .ok_or_else(|| Error::config(format!("{}: no input line", carried.display())))?;
        Ok(Spec {
            name: "L-RSB SA(2)-CAS(12,12), one MD step".into(),
            xyz: dir.join("lrsb_md.xyz"),
            charge: 1,
            casscf: "ncas = 12\nnelecas = 12\nnroots = 2\nstart = \"input\"\n\
                     conv_tol_grad = 1e-7\nmax_cycle = 100\n"
                .into(),
            input: Some(dir.join(input)),
        })
    }
}

/// A converged point on the host: what [`converge`] read back.
#[derive(Clone)]
pub struct Point {
    /// The spec's name.
    pub name: String,
    /// The placed molecule's geometry, and the bases' names.
    pub molecule: Molecule,
    /// C, `n_ao × n_mo` column-major.
    pub c: Vec<f64>,
    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the full layout.
    pub ci: Vec<f64>,
    /// Each root's total energy, and the weights.
    pub energies: Vec<f64>,
    pub weights: Vec<f64>,
    /// `(n_mo, n_core, n_act)` and the active electrons `(N_α, N_β)`.
    pub space: (usize, usize, usize),
    pub electrons: (usize, usize),
    /// The CASSCF's macro iterations, ‖g‖ and seconds.
    pub iterations: usize,
    pub gradient_norm: f64,
    pub seconds: f64,
}

/// The point `spec` names, converged through `fb_steps::run` with
/// `sync_stages = true` into `scratch/<name>` (which must not exist), its
/// files read back. The run is dropped before this returns, so the card is
/// free for [`run`]'s ledger.
///
/// # Errors
/// The run's, and a file's read.
pub fn converge(spec: &Spec, scratch: &Path) -> Result<Point> {
    let out = scratch.join(spec.name.split(' ').next().unwrap_or("point"));
    let input = spec
        .input
        .as_ref()
        .map(|i| format!("input = \"{}\"\n", i.display()))
        .unwrap_or_default();
    let text = format!(
        "sync_stages = true\noutput = \"{}\"\n{input}\n[molecule]\nxyz = \"{}\"\ncharge = {}\n\
         multiplicity = 1\n\n[basis]\nname = \"cc-pvdz\"\n\n[eri]\naux_basis = \
         \"cc-pvdz-jkfit\"\n\n[casscf]\n{}",
        out.display(),
        spec.xyz.display(),
        spec.charge,
        spec.casscf
    );
    let config = fb_steps::Config::parse(&text, scratch)?;
    let start = Instant::now();
    let run = fb_steps::run(config, Backing::Real)?;
    let seconds = start.elapsed().as_secs_f64();
    let (molecule, n_mo) = {
        let s = run.plan.bus().shared();
        (s.molecule.clone(), s.dims.n_ao)
    };
    let (energies, weights, split, sets, iterations, gradient_norm) = {
        let casscf = run.plan.output(fb_steps::CasscfStep);
        let (a, b) = casscf.sets();
        (
            casscf.energies().to_vec(),
            casscf.weights().to_vec(),
            casscf.split(),
            (a.n_electrons(), b.n_electrons()),
            casscf.macro_iterations(),
            casscf.gradient_norm(),
        )
    };
    drop(run);
    let read = |file: &str| fb_io::npy::read_npy(&out.join(file)).map(|a| a.data);
    let c = read("casscf_orbitals.npy")?;
    let ci = read("casscf_ci.npy")?;
    if c.len() != n_mo * n_mo || ci.len() % weights.len() != 0 {
        return Err(Error::numerical(format!(
            "{}: C holds {} for {n_mo}², the CI {} over {} roots",
            spec.name,
            c.len(),
            ci.len(),
            weights.len()
        )));
    }
    Ok(Point {
        name: spec.name.clone(),
        molecule,
        c,
        ci,
        energies,
        weights,
        space: (n_mo, split.0, split.1),
        electrons: sets,
        iterations,
        gradient_norm,
        seconds,
    })
}

/// splitmix64's numbers in [−1, 1) into `into`, from `seed`.
fn random(seed: u64, into: &mut [f64]) {
    let mut state = seed;
    for v in into.iter_mut() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        *v = 2.0 * ((z >> 11) as f64 / (1_u64 << 53) as f64) - 1.0;
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Seeded CI rows a root, each root's block symmetrized under the swap
/// of its α and β strings when `swap` holds their count (N_α = N_β: the
/// response is over that symmetric space, as `2 w_r Q H^x c_r` of
/// singlet roots is), then projected off every root, the whole scaled to
/// `size`.
fn ci_rows(seed: u64, roots: &[f64], (dim, swap): (usize, Option<usize>), size: f64) -> Vec<f64> {
    let r = roots.len() / dim;
    let mut rows = vec![0.0; r * dim];
    random(seed, &mut rows);
    for block in rows.chunks_mut(dim) {
        if let Some(ns) = swap {
            for ia in 0..ns {
                for ib in 0..ia {
                    let mean = 0.5 * (block[ia * ns + ib] + block[ib * ns + ia]);
                    block[ia * ns + ib] = mean;
                    block[ib * ns + ia] = mean;
                }
            }
        }
        for c in roots.chunks(dim) {
            let along: f64 = block.iter().zip(c).map(|(x, y)| x * y).sum();
            for (x, y) in block.iter_mut().zip(c) {
                *x -= along * y;
            }
        }
    }
    let scale = size / norm(&rows);
    rows.iter_mut().for_each(|v| *v *= scale);
    rows
}

/// One right-hand side in the energy's rows: over the pairs, and each
/// root's CI rows in the full layout (no rotation rows: the weights are
/// equal), with the tolerance it is solved to.
#[derive(Clone)]
pub struct Column {
    /// The table's row.
    pub name: &'static str,
    pub orbital: Vec<f64>,
    pub ci: Vec<f64>,
    pub tolerance: f64,
}

/// What one call of the block solve cost, and its λ.
#[derive(Clone, Debug, Default)]
pub struct Solved {
    /// λ_o over the pairs, λ_c a root's full layout a root.
    pub orbital: Vec<f64>,
    pub ci: Vec<f64>,
    /// The column's products of H̃, its true residual's among them, and
    /// the probe column's, read off its debug line.
    pub products: usize,
    pub probe: usize,
    /// The probe's Rayleigh quotient.
    pub rho: f64,
    /// The solve's own unreduced residual.
    pub reported: f64,
    /// What the call cost H̃'s CI response (`most_sweeps` the whole run's
    /// so far).
    pub counts: ResponseCounts,
    /// The J/K passes, the host waits and the seconds the call took.
    pub passes: usize,
    pub waits: u64,
    pub seconds: f64,
}

/// One column's unreduced residual by the harness, its rows' parts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Residual {
    pub total: f64,
    pub orbital: f64,
    pub ci: f64,
}

/// A point's results: a column's three.
pub struct Results {
    pub n_pairs: usize,
    pub dim: usize,
    /// H̃'s build: the J/K passes and seconds from the manager's B to H̃.
    pub build: (usize, f64),
    pub columns: Vec<Column>,
    pub solved: Vec<Solved>,
    pub residuals: Vec<Residual>,
}

// The probe column's debug lines, `fb_mcscf::zvector`'s.

static PROBE_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Warnings and up to stderr, and `fb_mcscf::zvector`'s debug lines into
/// [`PROBE_LINES`].
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Warn || m.target() == "fb_mcscf::zvector"
    }
    fn log(&self, record: &log::Record<'_>) {
        if record.target() == "fb_mcscf::zvector" {
            let line = record.args().to_string();
            if line.starts_with("H̃'s probe column") {
                PROBE_LINES.lock().unwrap().push(line);
            }
        } else if record.level() <= log::Level::Warn {
            eprintln!("{}: {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

/// Install the harness's logger, once, first thing.
///
/// # Panics
/// If another logger is installed.
pub fn install_logger() {
    log::set_boxed_logger(Box::new(Capture)).expect("one logger");
    log::set_max_level(log::LevelFilter::Debug);
}

/// The products of the last probe column said since the last call.
fn probe_products() -> Result<usize> {
    let lines = std::mem::take(&mut *PROBE_LINES.lock().unwrap());
    let line = lines
        .last()
        .ok_or_else(|| Error::numerical("no probe column's line"))?;
    let after = line
        .split("after ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse().ok());
    after.ok_or_else(|| Error::numerical(format!("no products in '{line}'")))
}

// The bus.

/// What both steps read.
pub struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    point: Point,
    alpha: StringSet,
    beta: StringSet,
}

/// The harness's bus: the manager, and the point's results.
pub struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    point: Slot<PointOutput>,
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
pub struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The Ledger hands out empty buffers past its cap: every buffer's length
/// is checked.
fn checked<B: DeviceSlice<f64>>(what: &str, buf: B, len: usize) -> Result<B> {
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} doubles of {len}: past the ledger's cap",
            buf.len()
        )));
    }
    Ok(buf)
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
        let metric = (0..budget.gpus())
            .map(|g| checked("the metric", budget.device(g, q * q), q * q))
            .collect::<Result<_>>()?;
        let staging = budget.pinned(0, q * q);
        if staging.len() < q * q {
            return Err(Error::allocation("the metric's staging: past the cap"));
        }
        Ok(Eri {
            manager,
            metric,
            staging: Some(staging),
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
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point step's device tables on gpu0, laid out in its scratch:
/// the two sets' copies, H₀'s and the response's sigma tables, and
/// `EriManager::active_space`'s scratch (`fb-mcscf`'s tests' `Tables`).
struct Tables {
    sets: (Span<u64>, Span<u64>),
    sigmas: (SigmaSpans, SigmaSpans),
    work: ActiveSpaceScratch<Span<f64>>,
}

struct Carved<'a> {
    sets: (DeviceStringSet<'a>, DeviceStringSet<'a>),
    sigma: Sigma<'a>,
    response: Sigma<'a>,
    work: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
}

impl Tables {
    fn new(device: &mut Layout, s: &Shared) -> Result<Tables> {
        let (m, _, a) = s.point.space;
        Ok(Tables {
            sets: (
                device.span(DeviceStringSet::staging_len(&s.alpha)),
                device.span(DeviceStringSet::staging_len(&s.beta)),
            ),
            sigmas: (
                SigmaSpans::new(device, &s.alpha, &s.beta)?,
                SigmaSpans::new(device, &s.alpha, &s.beta)?,
            ),
            work: EriManager::active_space_scratch(device, &s.dims, (m, a)),
        })
    }

    fn carve<'a>(self, lease: &'a Lease<'_>, s: &Shared) -> Carved<'a> {
        Carved {
            sets: (
                DeviceStringSet::new(lease.device(0, self.sets.0), &s.alpha),
                DeviceStringSet::new(lease.device(0, self.sets.1), &s.beta),
            ),
            sigma: self.sigmas.0.carve(lease, 0),
            response: self.sigmas.1.carve(lease, 0),
            work: self.work.carve(lease),
        }
    }
}

/// The point step's layouts and buffers, and its results.
pub struct PointOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    /// g_1 and g^(01), side by side.
    gradients: DeviceBuf<f64>,
    /// λ_o, λ_c and the coupled product's rows for the check.
    check: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Option<(Tables, Response, BlockSpans)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    /// H̃'s build's J/K passes and seconds.
    pub build: (usize, f64),
    pub columns: Vec<Column>,
    pub solved: Vec<Solved>,
    pub residuals: Vec<Residual>,
}

#[derive(Clone, Copy)]
struct PointS;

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

impl Step<Run> for PointS {
    const NAME: &'static str = "point";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.point.space;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = s.point.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let tables = Tables::new(&mut device, s)?;
        let response = Response::new(
            &mut device,
            &mut pinned,
            &tables.sigmas.0,
            (&s.alpha, &s.beta),
            (m, nc, a),
            (roots, 1),
        )
        .deflating(&mut device, &mut pinned);
        let block = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |what: &str, len: usize| checked(what, budget.device(0, len), len);
        let staging_len = [
            n * m,
            n * n,
            host_len(m, nc, a),
            tables.sigmas.0.staging_len(),
            dim * roots,
            2 * count,
            a.pow(4),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let staging = budget.pinned(0, staging_len);
        let strings_staging = budget.pinned(0, strings);
        if staging.len() < staging_len || strings_staging.len() < strings {
            return Err(Error::allocation("the point's staging: past the cap"));
        }
        let rows = dim * roots;
        Ok(PointOutput {
            c: dev("C", n * m)?,
            h: dev("h", n * n)?,
            gamma: dev("γ", a * a)?,
            gamma2: dev("Γ", a.pow(4))?,
            h_eff: dev("h_eff", a * a)?,
            eri: dev("(tu|vw)", a.pow(4))?,
            ppaa: dev("ppaa", m * m * a * a)?,
            papa: dev("papa", m * m * a * a)?,
            matrices: [
                dev("F^I", m * m)?,
                dev("F^A", m * m)?,
                dev("F", m * m)?,
                dev("g", count)?,
            ],
            gradients: dev("g_1, g^(01)", 2 * count)?,
            check: [
                dev("λ_o", count)?,
                dev("λ_c", rows)?,
                dev("y_o", count)?,
                dev("y_c", rows)?,
            ],
            fock_scratch: dev("the Fock's scratch", fock::scratch_len(n, m, a))?,
            store: dev("H's store", store_len(n, m, nc, a))?,
            roots: dev("the roots", rows)?,
            rdm_scratch: dev("the RDMs' scratch", rdm::scratch_len(a, dim))?,
            layouts: Some((tables, response, block)),
            staging: Some(staging),
            strings_staging: Some(strings_staging),
            slab: vec![f64::NAN; q * a * m],
            build: (0, 0.0),
            columns: Vec::new(),
            solved: Vec::new(),
            residuals: Vec::new(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the point, step by step")]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block) = out.layouts.take().expect("laid out once");
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = p.weights.len();
        let rows = dim * roots;
        let manager = &view.read(EriS).manager;
        let (passes0, start) = (manager.passes(), Instant::now());
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        // H₀ at the point's orbitals.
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
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // g_1 at root 1's RDMs, g^(01) at the pair's symmetrized transition
        // RDMs, then the Fock at the weighted RDMs, H's.
        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        // The three columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let size = norm(g1);
        let mut random_orbital = vec![0.0; count];
        random(SEEDS[1], &mut random_orbital);
        let scale = size / norm(&random_orbital);
        random_orbital.iter_mut().for_each(|v| *v *= scale);
        let gap = p.energies[1] - p.energies[0];
        let swap = (p.electrons.0 == p.electrons.1).then(|| s.alpha.count());
        out.columns = vec![
            Column {
                name: "g_1 + random CI rows",
                orbital: g1.to_vec(),
                ci: ci_rows(SEEDS[0], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
            },
            Column {
                name: "random, both kinds",
                orbital: random_orbital,
                ci: ci_rows(SEEDS[2], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
        ];
        let tightest = out.columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);

        // H, H̃ and H's diagonal.
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tightest));
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());

        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = baseline(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
            out.solved.push(solved);
        }
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        for (column, solved) in out.columns.iter().zip(&out.solved) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            out.residuals.push(residual);
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Today's solve of one column: one `BlockTenants::solve` call at the
/// column's tolerance, and what it cost.
///
/// # Errors
/// The solve's, and a probe column with no debug line.
pub fn baseline(
    block: &mut BlockTenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    column: &Column,
    diagonal: &[f64],
) -> Result<Solved> {
    let mut solved = Solved {
        orbital: vec![0.0; column.orbital.len()],
        ci: vec![0.0; column.ci.len()],
        ..Solved::default()
    };
    let (mut products, mut reported) = ([0], [0.0]);
    let before = (relaxed.counts(), manager.passes());
    let waits = fb_core_gpu::device::sync_meter().0;
    PROBE_LINES.lock().unwrap().clear();
    let start = Instant::now();
    solved.rho = block.solve(
        held,
        relaxed,
        (&column.orbital, &column.ci, &[]),
        diagonal,
        column.tolerance,
        None,
        None,
        &mut Lambda {
            orbital: &mut solved.orbital,
            ci: &mut solved.ci,
            theta: &mut [],
            products: &mut products,
            residuals: &mut reported,
        },
    )?;
    solved.seconds = start.elapsed().as_secs_f64();
    solved.waits = fb_core_gpu::device::sync_meter().0 - waits;
    solved.passes = manager.passes() - before.1;
    let (now, was) = (relaxed.counts(), before.0);
    solved.counts = ResponseCounts {
        columns: now.columns - was.columns,
        solves: now.solves - was.solves,
        sweeps: now.sweeps - was.sweeps,
        most_sweeps: now.most_sweeps,
        solve_sigmas: now.solve_sigmas - was.solve_sigmas,
        derivative_sigmas: now.derivative_sigmas - was.derivative_sigmas,
    };
    solved.probe = probe_products()?;
    solved.products = products[0];
    solved.reported = reported[0];
    Ok(solved)
}

/// A column's unreduced residual at λ: one `apply_coupled` at (λ_o, λ_c),
/// no rotation rows, then `‖A λ + b‖` in the solve's coordinates, the
/// orbital rows `y_o + b_o` and root r's CI rows `y_c,r + b_c,r / (2 w_r)`
/// (`fb_mcscf::zvector`, "The block solve").
///
/// # Errors
/// The product's, an upload's or a download's.
pub fn unreduced(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    (column, weights): (&Column, &[f64]),
    (orbital, ci): (&[f64], &[f64]),
    [x_o, x_c, y_o, y_c]: [&mut DeviceBuf<f64>; 4],
    mut staging: PinnedBuf<f64>,
) -> Result<(Residual, PinnedBuf<f64>)> {
    let (count, rows) = (orbital.len(), ci.len());
    staging = upload(held, orbital, x_o, staging)?;
    staging = upload(held, ci, x_c, staging)?;
    relaxed.apply_coupled(
        held,
        1,
        (&part(x_o, 0, count), &part(x_c, 0, rows), &[]),
        (
            &mut part_mut(y_o, 0, count),
            &mut part_mut(y_c, 0, rows),
            &mut [],
        ),
    )?;
    let (yo, back) = download(held, y_o, count, staging)?;
    let (yc, back) = download(held, y_c, rows, back)?;
    let dim = rows / weights.len();
    let orbital_rows: f64 = yo
        .iter()
        .zip(&column.orbital)
        .map(|(y, b)| (y + b).powi(2))
        .sum();
    let ci_rows: f64 = (yc.iter().zip(&column.ci).enumerate())
        .map(|(at, (y, b))| (y + b / (2.0 * weights[at / dim])).powi(2))
        .sum();
    let residual = Residual {
        total: (orbital_rows + ci_rows).sqrt(),
        orbital: orbital_rows.sqrt(),
        ci: ci_rows.sqrt(),
    };
    Ok((residual, back))
}

/// `point`'s H̃ built on gpu0 and its three columns solved and checked,
/// in one plan (the module's).
///
/// # Errors
/// The bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(point: &Point) -> Result<Results> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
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
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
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
            point: point.clone(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(PointS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let s = &plan.bus().shared;
    let (m, nc, a) = s.point.space;
    let (n_pairs, dim) = (
        Pairs::new(m, nc, a)?.count(),
        s.alpha.count() * s.beta.count(),
    );
    let o = plan.output(PointS);
    Ok(Results {
        n_pairs,
        dim,
        build: o.build,
        columns: o.columns.clone(),
        solved: o.solved.clone(),
        residuals: o.residuals.clone(),
    })
}
