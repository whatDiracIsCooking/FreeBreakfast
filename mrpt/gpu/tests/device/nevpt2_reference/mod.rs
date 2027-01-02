//! The NEVPT2 energies' plan, shared by `nevpt2_device.rs` and
//! `nevpt2_qd_device.rs`: a reference's roots from committed
//! orbitals and `fb_mrpt::nevpt2::state` over them, with no SCF in the
//! plan (`docs/step.md`, "What the steps crate tests").
//!
//! A [`System`] is a molecule, its sets and its start C in the space's
//! order (core, active, the rest): `casscf_start.json`'s for a
//! `casscf_df.json` case, or a row of `scf.json` (`tests/data/
//! scf_reference.py`, the tree's own converged DF-SCF, held to the tree by
//! `casci_device.rs`' guard) with its frontier space, PySCF's `sort_mo`'s
//! with no index named. The plan is two steps: [`EriS`] builds the
//! manager's B over the tree's cc-pVDZ-JKFIT at `[eri]`'s defaults (the
//! Schwarz screen at 1e-12), and [`Nevpt2S`] lays out and runs the
//! reference as the `[casscf]` step does (`fb_mcscf::solve` at
//! `conv_tol = 1e-12`, `conv_tol_grad = 1e-9`, then its canonicalization)
//! or as `[casci]` does (`fb_mcscf::casci` at the start's orbitals), and
//! then each [`Variant`] of the `[nevpt2]` step's body over that one
//! reference, the same bits: `state::Tenants::roots`, or
//! `quasi_degenerate` at the reference's weights and energies, by
//! [`run_uniform`] over the uniform perturber space's tenants, each
//! variant again over two roots turned.
//!
//! [`gradient`] runs the NEVPT2 nuclear gradient over the same reference.

#![expect(
    dead_code,
    reason = "each test binary uses its own part of the shared plan"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{Bases, EriDims, EriManager, PassSize};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::{casci, solve};
use fb_mrpt::integrals::{Counts, TILE_BYTES, mo_blocks_least};
use fb_mrpt::nevpt2::state::{self, QdResults, Results};

use crate::common::{Tables, fd};

pub(crate) mod gradient;

/// The ring of the manager's passes.
const RING: usize = 2;
/// The CASSCF's stop (`docs/nevpt2.md`, "The bars": the orbitals within
/// ~1e-8 of the goldens' polished ones).
const CONV_TOL: f64 = 1e-12;
const CONV_TOL_GRAD: f64 = 1e-9;
const MAX_CYCLE: usize = 200;

/// The CASSCFs' committed starts, under `tests/data/`: each
/// reference's `<stem>_c.npy`, the solve's C before the canonicalization
/// (`n_ao × n_ao`), and `<stem>_ci.npy`, its roots (`dim × roots`), the
/// stem [`Ask::point`]'s. A case's CASSCF starts from them and is solved
/// again to [`CONV_TOL`] and [`CONV_TOL_GRAD`], so a stale point shows in
/// its iterations or fails the solve. Each is written by the case that
/// reads it, run under `common::fd`'s guard: solved from the system's
/// start to [`POINT_TOL_GRAD`] ([`POINTS_COMMAND`]).
const POINTS: &str = "nevpt2_points";

/// The committed points' gradient tolerance: a hundred times under
/// [`CONV_TOL_GRAD`], so a case's solve from one stops at once.
const POINT_TOL_GRAD: f64 = 1e-11;

/// The command that writes every point: the harness's cases, slow ones
/// included, under `common::fd`'s guard.
const POINTS_COMMAND: &str = "FB_WRITE_FD_REFERENCES=1 FREE_BREAKFAST_FAST_TESTS=0 cargo test \
     --locked -p fb-mrpt --test device -- --include-ignored nevpt2_device:: \
     nevpt2_qd_device:: nevpt2_coupling_device:: nevpt2_gradient_device:: \
     nevpt2_open_shell_device:: --test-threads=1";

fn data() -> PathBuf {
    crate::common::mcscf_data_dir()
}

/// `tests/data/<file>` ([`crate::common::fixture`]), parsed.
pub(crate) fn json(file: &str) -> serde_json::Value {
    let path = crate::common::fixture(file);
    serde_json::from_str(&std::fs::read_to_string(path).expect(file)).expect(file)
}

/// The array `name.npy` under `tests/data/<dir>` ([`crate::common::fixture`]).
pub(crate) fn npy(dir: &str, name: &str) -> Vec<f64> {
    let path = crate::common::fixture(dir).join(format!("{name}.npy"));
    fb_io::npy::read_npy(&path).expect("a committed array").data
}

/// A molecule, its sets, and the start C, `n × n` column-major in the
/// space's order: core, active, the rest.
pub(crate) struct System {
    /// Where it came from, `start_<case>` or `scf_<row>`: the first part
    /// of its committed points' names ([`Ask::point`]).
    name: String,
    /// The orbitals [`System::active`] named, empty when it named none.
    active: Vec<usize>,
    /// Whether a CASSCF over it starts from the start C, set by
    /// [`System::full_solve`], in place of its committed point.
    full_solve: bool,
    molecule: Molecule,
    basis: String,
    c: Vec<f64>,
    n_core: usize,
    n_act: usize,
    /// The active electrons of each spin.
    electrons: (usize, usize),
}

impl System {
    /// `casscf_df.json`'s case `name` from its start in
    /// `casscf_start.json`, already in the space's order.
    pub(crate) fn start(name: &str) -> Self {
        let (atoms, basis) = case_atoms(name);
        let start = &json("casscf_start.json")["cases"][name];
        let size = |key: &str| start[key].as_u64().expect("a size") as usize;
        assert_eq!(size("nao"), size("nmo"), "{name}: every AO an orbital");
        let nelec: Vec<usize> = (start["nelec"].as_array().expect("nelec").iter())
            .map(|x| x.as_f64().expect("a count") as usize)
            .collect();
        let c = fb_io::npy::read_npy(&data().join(start["c"].as_str().expect("a file")))
            .expect("the start")
            .data;
        Self {
            name: format!("start_{name}"),
            active: Vec::new(),
            full_solve: false,
            molecule: Molecule::new(atoms, 0, 1),
            basis,
            c,
            n_core: size("ncore"),
            n_act: size("ncas"),
            electrons: (nelec[0], nelec[1]),
        }
    }

    /// `scf.json`'s row `row` with the frontier space of `n_act`
    /// orbitals and `nelecas` electrons: the core the lowest. Its
    /// geometry is the row's `.xyz`, or its `casscf_df.json` case's.
    pub(crate) fn scf(row: &str, (n_act, nelecas): (usize, usize)) -> Self {
        let r = &json("scf.json")["rows"][row];
        let int = |key: &str| r[key].as_i64().expect("an integer");
        let (charge, multiplicity) = (int("charge") as i32, int("multiplicity") as i32);
        let molecule = if let Some(xyz) = r["xyz"].as_str() {
            fb_io::xyz::read_xyz(&data().join(xyz), charge, multiplicity).unwrap()
        } else {
            let (atoms, _) = case_atoms(r["case"].as_str().expect("a geometry"));
            Molecule::new(atoms, charge, multiplicity)
        };
        let n = int("nao") as usize;
        let mut c = vec![0.0; n * n];
        let file = data().join(r["c"].as_str().expect("a file"));
        fb_io::npy::read_npy_into(&file, &[n, n], &mut c).unwrap_or_else(|e| {
            panic!("{row}: {e}; write it again with mcscf/gpu/tests/data/scf_reference.py")
        });
        let (na, nb) = (int("n_alpha") as usize, int("n_beta") as usize);
        let n_core = (na + nb - nelecas) / 2;
        Self {
            name: format!("scf_{row}"),
            active: Vec::new(),
            full_solve: false,
            molecule,
            basis: r["basis"].as_str().expect("a basis").to_owned(),
            c,
            n_core,
            n_act,
            electrons: (na - n_core, nb - n_core),
        }
    }

    /// The system with its active space the orbitals `active` of the
    /// start (0-based, as `[casscf] active` names them): the core the
    /// lowest `n_core` of the rest, then `active` in its order, then the
    /// rest, as the `[casscf]` step orders its start.
    #[must_use]
    pub(crate) fn active(mut self, active: &[usize]) -> Self {
        assert_eq!(active.len(), self.n_act, "one index an active orbital");
        let n = self.c.len().isqrt();
        let rest = (0..n).filter(|i| !active.contains(i));
        let order = (rest.clone().take(self.n_core))
            .chain(active.iter().copied())
            .chain(rest.skip(self.n_core));
        self.c = order
            .flat_map(|j| self.c[n * j..n * (j + 1)].to_vec())
            .collect();
        self.active = active.to_vec();
        self
    }

    /// The system with a CASSCF over it solved from its start C and the
    /// CI solver's own guesses, in place of its committed point: the full
    /// solve.
    #[must_use]
    pub(crate) fn full_solve(mut self) -> Self {
        self.full_solve = true;
        self
    }
}

/// `casscf_df.json`'s case `name`: its atoms, in bohr, and its basis.
fn case_atoms(name: &str) -> (Vec<Atom>, String) {
    let fixture = json("casscf_df.json");
    let case = (fixture["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
                .map(|x| x.as_f64().expect("a number"))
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
    (atoms, case["basis"].as_str().expect("a basis").to_owned())
}

/// The reference the classes are over.
pub(crate) enum Reference {
    /// `[casci]`'s one root at the start's orbitals.
    Casci,
    /// `[casscf]`'s state average of `roots` roots at `weights`, or at
    /// `dynamic_weights_beta` where `beta` is given (`weights` then empty).
    Casscf {
        roots: usize,
        weights: Vec<f64>,
        beta: Option<f64>,
    },
}

/// One `[nevpt2]` over the reference: PC's walks or SC's, its lowest
/// `frozen` core orbitals frozen.
#[derive(Clone, Copy)]
pub(crate) struct Variant {
    pub pc: bool,
    pub frozen: usize,
}

/// What a run asks: the system, its reference, the variants, and whether
/// each is QD-NEVPT2.
pub(crate) struct Ask {
    pub system: System,
    pub reference: Reference,
    pub variants: Vec<Variant>,
    pub qd: bool,
}

/// One variant's answer, root r's class k at `8 r + k`.
#[derive(Clone, Default)]
pub(crate) struct Got {
    pub correlation: Vec<f64>,
    pub classes: Vec<f64>,
    pub norms: Vec<f64>,
    pub dropped: Vec<u64>,
    /// QD's eigenvalues and eigenvectors (column k at `k n`).
    pub qd: Option<(Vec<f64>, Vec<f64>)>,
}

/// The reference's roots and weights, and each variant's answer.
#[derive(Clone)]
pub(crate) struct Answer {
    pub energies: Vec<f64>,
    pub weights: Vec<f64>,
    pub got: Vec<Got>,
    /// The roots' parity as `[nevpt2]` declares it
    /// (`state::Reference::parity_of`), and its miss over them, [`swap_miss`]'s.
    pub parity: (Parity, f64),
}

/// A declared parity's bar (`docs/rules/nevpt2.md`): the solver's
/// converged roots are symmetric to their rounding, which a symmetric
/// layout's unpack leaves exact.
const PARITY_BAR: f64 = 1e-12;

/// `max |c − σ cᵀ| / max |c|` over the roots side by side in `roots`, each
/// `m × m` over one set for both spins (`c(I_α, I_β)` at `I_α m + I_β`),
/// σ the declared `parity`'s sign; 0 for [`Parity::None`], which declares
/// nothing.
fn swap_miss(roots: &[f64], m: usize, parity: Parity) -> f64 {
    let sigma = match parity {
        Parity::Even => 1.0,
        Parity::Odd => -1.0,
        Parity::None => return 0.0,
    };
    let mut worst: f64 = 0.0;
    for c in roots.chunks_exact(m * m) {
        let largest = c.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let off = (0..m)
            .flat_map(|a| (0..m).map(move |b| (a, b)))
            .map(|(a, b)| (c[a * m + b] - sigma * c[b * m + a]).abs())
            .fold(0.0_f64, f64::max);
        worst = worst.max(off / largest);
    }
    worst
}

impl Ask {
    fn roots(&self) -> usize {
        match &self.reference {
            Reference::Casci => 1,
            Reference::Casscf { roots, .. } => *roots,
        }
    }

    /// The stem of a [`Reference::Casscf`]'s committed point under
    /// [`POINTS`]: the system's name, its core, active orbitals
    /// and electrons of each spin, the orbitals [`System::active`] named,
    /// and the weights to four places, or the roots and β.
    fn point(&self) -> String {
        let y = &self.system;
        let short = |x: f64| {
            let x = format!("{x:.4}");
            x.trim_end_matches('0').trim_end_matches('.').to_owned()
        };
        let joined = |xs: Vec<String>| xs.join("-");
        let mut stem = format!(
            "{}_core{}_cas{}_{}a{}b",
            y.name, y.n_core, y.n_act, y.electrons.0, y.electrons.1
        );
        if !y.active.is_empty() {
            let active = y.active.iter().map(usize::to_string).collect();
            stem += &format!("_orbitals{}", joined(active));
        }
        match &self.reference {
            Reference::Casscf {
                roots,
                beta: Some(beta),
                ..
            } => stem += &format!("_roots{roots}_beta{}", short(*beta)),
            Reference::Casscf { weights, .. } => {
                stem += &format!("_w{}", joined(weights.iter().map(|&w| short(w)).collect()));
            }
            Reference::Casci => unreachable!("a CASCI solves no orbitals"),
        }
        stem
    }
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    e_nuc: f64,
    ask: Ask,
    roots: usize,
    alpha: StringSet,
    beta: StringSet,
    /// syevd's work at every order to `order`.
    lwork: usize,
    order: usize,
    /// [`run_uniform`]'s: the uniform perturber space, and the roots
    /// `(i, j)` it turns by θ radians for each variant's second run.
    uniform: Option<Option<(usize, usize, f64)>>,
}

impl Shared {
    fn lwork(&self, order: usize) -> Result<usize> {
        match order <= self.order {
            true => Ok(self.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        }
    }

    fn dim(&self) -> usize {
        self.alpha.count() * self.beta.count()
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    nevpt2: Slot<Out>,
    gradient: Slot<gradient::Out>,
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
            (1e-12, false, false),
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

/// The reference's tenants.
enum Body {
    Casscf(Box<solve::Spans>),
    Casci(Box<casci::Spans>),
}

/// The step's buffers, its layouts and its answer.
struct Out {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    /// A CASSCF's CI guess, its committed point's roots.
    guess: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    tables: Option<Tables>,
    body: Option<Body>,
    variants: Vec<Option<state::Spans>>,
    answer: Option<Answer>,
}

#[derive(Clone, Copy)]
struct Nevpt2S;

impl Step<Run> for Nevpt2S {
    const NAME: &'static str = "nevpt2";
    type Output = Out;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Out> {
        &bus.nevpt2
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (d, y) = (&s.dims, &s.ask.system);
        let (n, nc, a) = (d.n_ao, y.n_core, y.n_act);
        let mut calls = vec![
            EriManager::active_space_least(d, (n, a), RING),
            EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, RING)),
        ];
        for v in &s.ask.variants {
            let counts = Counts {
                aux: d.n_aux,
                core: nc - v.frozen,
                act: a,
                virt: n - nc - a,
            };
            calls.push(mo_blocks_least(d, &counts));
        }
        let least = (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Out> {
        let y = &s.ask.system;
        let (n, nc, a, roots) = (s.dims.n_ao, y.n_core, y.n_act, s.roots);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let tables = Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (n, a))?;
        let sigma: &SigmaSpans = &tables.sigmas.0;
        let sets = (sigma, &s.alpha, &s.beta);
        let body = match s.ask.reference {
            Reference::Casscf { .. } => Body::Casscf(Box::new(solve::Spans::new(
                &mut device,
                &mut pinned,
                &s.dims,
                sets,
                (n, nc, a),
                roots,
                |o| s.lwork(o),
            )?)),
            Reference::Casci => Body::Casci(Box::new(casci::Spans::new(
                &mut device,
                &mut pinned,
                &s.dims,
                sets,
                (n, nc, a),
                roots,
                |o| s.lwork(o),
            )?)),
        };
        let dim = sigma.dim(CiLayout::Full);
        let mut variants = Vec::new();
        let runs = match s.uniform {
            Some(Some(_)) => 2,
            _ => 1,
        };
        for v in (0..runs).flat_map(|_| &s.ask.variants) {
            let spans = state::Spans::new(
                &mut device,
                &mut pinned,
                &s.dims,
                (v.frozen, nc, a),
                (dim, roots, TILE_BYTES),
                v.pc,
                |o| s.lwork(o),
            )?;
            let spans = match s.ask.qd {
                true => spans.quasi_degenerate(&mut device, &mut pinned, |o| s.lwork(o))?,
                false => spans,
            };
            variants.push(Some(match s.uniform {
                Some(_) => spans.uniform(&mut device, &mut pinned, |o| s.lwork(o))?,
                None => spans,
            }));
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(Out {
            c: budget.device(0, n * n),
            h: budget.device(0, n * n),
            vectors: budget.device(0, dim * roots),
            guess: budget.device(0, dim * roots),
            staging: Some(budget.pinned(0, (n * n).max(dim * roots))),
            strings: Some(budget.pinned(0, strings)),
            tables: Some(tables),
            body: Some(body),
            variants,
            answer: None,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's builders and energies in the order its buffers are written"
    )]
    fn compute(
        out: &mut Out,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let y = &s.ask.system;
        let (n, a, roots, dim) = (s.dims.n_ao, y.n_act, s.roots, s.dim());
        let manager = &view.read(EriS).manager;
        let sets = (&s.alpha, &s.beta);
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, sets);
        let ends = (&mut out.strings, &mut out.staging);
        start(s, held, &mut t, ends, (&mut out.h, &mut out.c))?;

        let (energies, weights) = match out.body.take().expect("laid out once") {
            Body::Casscf(spans) => {
                let at = (
                    &mut out.c,
                    &mut out.vectors,
                    &mut out.guess,
                    &mut out.staging,
                );
                casscf(
                    s,
                    manager,
                    held,
                    (*spans, lease),
                    &mut t,
                    part(&out.h, 0, n * n),
                    at,
                )?
            }
            Body::Casci(spans) => {
                let mut tenants = spans.carve(lease);
                let (mut rdm1, mut occupations) = (vec![0.0; roots * a * a], vec![0.0; roots * a]);
                let (_, solved) = tenants.solve(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * n), s.e_nuc),
                    &mut t.sigma,
                    (&t.sets.0, &t.sets.1),
                    (&mut rdm1, &mut occupations),
                )?;
                (held.gpu(0).stream()).copy_device(&mut out.vectors, &tenants.vectors())?;
                (solved.energies, vec![1.0])
            }
        };

        // The parity the step declares of these roots, held against them
        // on the host.
        let parity = state::Reference::parity_of((&s.alpha, &s.beta));
        let mut end = out.staging.take().expect("the staging is home");
        end = (held.gpu(0).stream())
            .download(end, &part(&out.vectors, 0, dim * roots))?
            .sync()?;
        let mut miss = swap_miss(&end[..dim * roots], s.alpha.count(), parity);
        out.staging = Some(end);

        let mut got = Vec::new();
        let unturned = s.ask.variants.len();
        for (k, spans) in out.variants.iter_mut().enumerate() {
            if let (true, Some(Some((i, j, theta)))) = (k == unturned, s.uniform) {
                let mut end = out.staging.take().expect("the staging is home");
                end = (held.gpu(0).stream())
                    .download(end, &part(&out.vectors, 0, dim * roots))?
                    .sync()?;
                let (cos, sin) = (theta.cos(), theta.sin());
                for d in 0..dim {
                    let (x, y) = (end[i * dim + d], end[j * dim + d]);
                    end[i * dim + d] = cos * x + sin * y;
                    end[j * dim + d] = cos * y - sin * x;
                }
                miss = miss.max(swap_miss(&end[..dim * roots], s.alpha.count(), parity));
                let mut to = part_mut(&mut out.vectors, 0, dim * roots);
                end = (held.gpu(0).stream()).upload(&mut to, end)?.sync()?;
                out.staging = Some(end);
            }
            let tenants = spans.take().expect("laid out once").carve(lease);
            let reference = state::Reference {
                manager,
                dims: &s.dims,
                basis: &s.basis,
                h: part(&out.h, 0, n * n),
                c: part(&out.c, 0, n * n),
                vectors: part(&out.vectors, 0, dim * roots),
                parity,
                e_nuc: s.e_nuc,
            };
            let mut g = Got {
                correlation: vec![0.0; roots],
                classes: vec![0.0; 8 * roots],
                norms: vec![0.0; 8 * roots],
                dropped: vec![0; 8 * roots],
                qd: None,
            };
            let mut results = Results {
                correlation: &mut g.correlation,
                classes: &mut g.classes,
                norms: &mut g.norms,
                dropped: &mut g.dropped,
            };
            let sets = (&t.sets.0, &t.sets.1);
            if s.ask.qd {
                let (mut heff, mut values, mut vectors) = (
                    vec![0.0; roots * roots],
                    vec![0.0; roots],
                    vec![0.0; roots * roots],
                );
                tenants.quasi_degenerate(
                    &reference,
                    held,
                    sets,
                    (&weights, &energies),
                    &mut results,
                    &mut QdResults {
                        heff: &mut heff,
                        eigenvalues: &mut values,
                        eigenvectors: &mut vectors,
                    },
                )?;
                g.qd = Some((values, vectors));
            } else {
                tenants.roots(&reference, held, sets, &mut results)?;
            }
            got.push(g);
        }
        out.answer = Some(Answer {
            energies,
            weights,
            got,
            parity: (parity, miss),
        });
        Ok(())
    }
    fn load(
        _: &mut Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The run's start on gpu0: both sets' tables into `t`, through the
/// `strings` end, and h and the system's start C into `h` and `c`, `n_ao²`
/// each, through `staging`, at least that long.
fn start(
    s: &Shared,
    held: &mut Held<'_>,
    t: &mut crate::common::Carved<'_>,
    (strings, staging): (&mut Option<PinnedBuf<u64>>, &mut Option<PinnedBuf<f64>>),
    (h, c): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
) -> Status {
    let n = s.dims.n_ao;
    let mut end = strings.take().expect("the staging is home");
    for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
        end = device.upload(held.gpu(0).stream(), set, end)?.sync()?;
    }
    *strings = Some(end);
    let mut end = staging.take().expect("the staging is home");
    for (host, device) in [(&s.h, h), (&s.ask.system.c, c)] {
        end[..n * n].copy_from_slice(host);
        end = (held.gpu(0).stream())
            .upload(&mut part_mut(device, 0, n * n), end)?
            .sync()?;
    }
    *staging = Some(end);
    Ok(())
}

/// [`Reference::Casscf`] as the `[casscf]` step runs it: `fb_mcscf::solve`
/// at the reference's weights (or β) from its committed point ([`POINTS`]:
/// C into `c`, the roots into `guess` as the CI's guess), or, under
/// `common::fd`'s guard or [`System::full_solve`], from the start already
/// in `c`, its roots into `vectors`, then its canonicalization of `c`; the
/// roots' energies and the weights. Under the guard it solves to
/// [`POINT_TOL_GRAD`] and writes the point. `staging` holds `n_ao²` and the
/// roots.
fn casscf<'a, 'l: 'a>(
    s: &Shared,
    manager: &EriManager,
    held: &mut Held<'_>,
    (spans, lease): (solve::Spans, &'a Lease<'l>),
    t: &mut crate::common::Carved<'a>,
    h: fb_core_gpu::device::Part<'_, f64>,
    (c, vectors, guess, staging): Buffers<'_>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let Reference::Casscf { weights, beta, .. } = &s.ask.reference else {
        unreachable!("a CASSCF's tenants for a CASSCF")
    };
    let (n, roots_len) = (s.dims.n_ao, s.dim() * s.roots);
    let writing = fd::writing();
    let stem = s.ask.point();
    let path = |suffix: &str| data().join(POINTS).join(format!("{stem}_{suffix}.npy"));
    let committed = !(writing || s.ask.system.full_solve);
    if committed {
        let mut end = staging.take().expect("the staging is home");
        for (suffix, len, device) in [("c", n * n, &mut *c), ("ci", roots_len, &mut *guess)] {
            let host = fb_io::npy::read_npy(&path(suffix)).unwrap_or_else(|e| {
                panic!("{stem}: {e}; write the harness's points with `{POINTS_COMMAND}`")
            });
            assert_eq!(
                host.data.len(),
                len,
                "{stem}_{suffix}.npy holds the point's extent"
            );
            end[..len].copy_from_slice(&host.data);
            end = (held.gpu(0).stream())
                .upload(&mut part_mut(device, 0, len), end)?
                .sync()?;
        }
        *staging = Some(end);
    }
    let options = solve::Options {
        conv_tol: CONV_TOL,
        conv_tol_grad: if writing {
            POINT_TOL_GRAD
        } else {
            CONV_TOL_GRAD
        },
        max_cycle: MAX_CYCLE,
        dynamic_weights: beta.map(DynamicWeights::new).transpose()?,
    };
    let mut tenants = spans.carve(lease);
    let started = std::time::Instant::now();
    let solution = tenants.solve(
        manager,
        (&s.dims, &s.basis),
        held,
        (h, s.e_nuc),
        (&mut t.sigma, &mut t.response),
        (&t.sets.0, &t.sets.1),
        (weights, &options),
        committed.then(|| part(guess, 0, roots_len)),
        (c, vectors),
    )?;
    println!(
        "the CASSCF solve: {:.2} s, {stem} from {}, |g| {:.1e} in {} macro iterations",
        started.elapsed().as_secs_f64(),
        if committed { "its point" } else { "the start" },
        solution.gradient_norm,
        solution.iterations.len()
    );
    if writing {
        std::fs::create_dir_all(data().join(POINTS)).expect("the points' directory");
        let mut end = staging.take().expect("the staging is home");
        for (suffix, shape, device) in [("c", [n, n], &*c), ("ci", [s.dim(), s.roots], &*vectors)] {
            let len = shape[0] * shape[1];
            end = (held.gpu(0).stream())
                .download(end, &part(device, 0, len))?
                .sync()?;
            fb_io::npy::write_npy(&path(suffix), &shape, &end[..len]).unwrap();
            println!("wrote {}", path(suffix).display());
        }
        *staging = Some(end);
    }
    let mut orbital_energies = vec![0.0; n];
    tenants.canonicalize(held, c, &mut orbital_energies)?;
    Ok((solution.roots.energies, solution.weights))
}

/// [`casscf`]'s buffers on gpu0: C, the roots, the CI's guess (each root's
/// block) and the staging.
type Buffers<'b> = (
    &'b mut DeviceBuf<f64>,
    &'b mut DeviceBuf<f64>,
    &'b mut DeviceBuf<f64>,
    &'b mut Option<PinnedBuf<f64>>,
);

/// `ask`'s plan on gpu0, budgeted and run: the reference's roots and
/// weights and each variant's answer.
///
/// # Panics
/// If the declared parity misses the roots past [`PARITY_BAR`].
pub(crate) fn run(ask: Ask) -> Answer {
    answered(planned(ask, Nevpt2S, None))
}

/// [`run`] of a QD `ask` with every variant over the uniform perturber
/// space (`state::Spans::uniform`); with `turn`, each variant then again
/// over roots `(i, j)` turned by θ radians, `|i′⟩ = cos θ |i⟩ + sin θ |j⟩`
/// and `|j′⟩ = cos θ |j⟩ − sin θ |i⟩`, its answer after every unturned one.
///
/// # Panics
/// [`run`]'s, and if a turn's roots are not two of the reference's.
pub(crate) fn run_uniform(ask: Ask, turn: Option<(usize, usize, f64)>) -> Answer {
    assert!(ask.qd, "the uniform perturber space is QD's");
    if let Some((i, j, _)) = turn {
        assert!(
            i != j && i.max(j) < ask.roots(),
            "a turn of two of the reference's roots"
        );
    }
    answered(planned(ask, Nevpt2S, Some(turn)))
}

/// The plan's answer, its declared parity held against the roots.
fn answered(plan: Plan<Run>) -> Answer {
    let answer = plan.output(Nevpt2S).answer.clone();
    let answer = answer.expect("the run's answer");
    let (parity, miss) = answer.parity;
    println!("the roots declared {parity:?}: max |c - s c^T| / max |c| = {miss:.1e}");
    assert!(
        miss <= PARITY_BAR,
        "the roots declared {parity:?} miss it by {miss:e}"
    );
    answer
}

/// `ask`'s bus on gpu0, the manager's step and `step` beside it, budgeted
/// and run.
fn plan<S: Step<Run> + Copy>(ask: Ask, step: S) -> Plan<Run> {
    planned(ask, step, None)
}

/// [`plan`] with [`Shared`]'s `uniform`.
fn planned<S: Step<Run> + Copy>(
    ask: Ask,
    step: S,
    uniform: Option<Option<(usize, usize, f64)>>,
) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let y = &ask.system;
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&y.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(&y.basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(n * n, y.c.len(), "C is n_ao × n_ao");
    let full = |m: usize, packed: &[f64]| {
        let mut out = packed.to_vec();
        out.resize(m * m, 0.0);
        unpack_lower(m, &mut out);
        out
    };
    let metric = full(q, &fb_integrals_host::df_metric::metric(&aux));
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&y.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let packed: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    let h = full(n, &packed);
    let e_nuc = nuclear_repulsion_energy(&y.molecule);
    let alpha = StringSet::new(y.n_act, y.electrons.0).unwrap();
    let beta = StringSet::new(y.n_act, y.electrons.1).unwrap();
    let a = y.n_act;
    // The uniform space's pencils are of order n d, d at most a³.
    let order = (alpha.count() * beta.count())
        .max(ask.roots() * a.pow(3))
        .max(2 * a * a)
        .max(n);
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap()
    };
    let roots = ask.roots();
    let devices = [0];
    let bus = Arc::new(Run {
        ledger: fb_core_gpu::testing::ledger(&devices).unwrap(),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            ask,
            roots,
            alpha,
            beta,
            lwork,
            order,
            uniform,
        },
        eri: Slot::new(),
        nevpt2: Slot::new(),
        gradient: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(step);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}
