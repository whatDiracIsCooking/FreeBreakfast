//! `EriManager::coulomb_vector`, the fitted Coulomb vector of a caller's
//! density, and `EriManager::fit` then `EriManager::three_center` in one
//! step's scratch (tier 4), on the skew water of
//! `data/jk_derivative.json` in cc-pVDZ / cc-pVDZ-JKFIT, unscreened. Each
//! run is a plan as the steps run them: one step that builds the manager's
//! B from the host's metric, with the vector's least handed to it
//! (`EriManager::coulomb_vector_least`), and probes that read the manager.
//!
//! **The vector** (`docs/mp2_gradient.md`, "The store"). A probe calls
//! `coulomb_vector` twice, at `D = 2 C Cᵀ`, C a fixed `n_ao × 5` of mixed
//! sign, and at a seeded symmetric density of mixed sign, as the DF-MP2
//! gradient calls it at D and at D_rel:
//!
//! - **Against the host's `L⁻ᵀ B vec D`**, both vectors: u summed on the
//!   host from the same run's B, every element of the density read, then a
//!   back substitution against the host's Cholesky factor of the case's
//!   metric. Within `n_aux n_ao² ε κ(L)` times the vector's largest
//!   element: u's sum over `n_ao²` terms, carried through the solve's
//!   conditioning, κ(L) read from the metric in the 1-norm.
//! - **Against the DF-RHF gradient's own d**, at D: the gradient pass run
//!   in the same plan, its Coulomb and exchange terms apart, leaves
//!   `Wᴶ = −½ d dᵀ`, from which d is read back (its sign from the largest
//!   element), at the same bar. So the vector is the one the gradient's
//!   Coulomb term uses, with no factor and no weight on `vec D`, and
//!   `(d, D)` is a pair `EriManager::three_center` takes.
//! - **At each placement,** one case each, the same bar against the host
//!   and against the widest one-GPU run (the key unset, every row
//!   resident): batches of a few aux rows (the least `[eri] mem_per_gpu`);
//!   every row streamed, at a limit a byte under its first resident row's;
//!   half the rows resident; every row resident; and two logical GPUs of
//!   one card, each with half its share resident, so the density crosses
//!   through the host, the fill runs and the host adds two GPUs' rows of
//!   u. Each limit is found from a dry budget, and each run asserts the
//!   placement it got.
//!
//! Both vectors start as NaN, so an element the call did not write fails
//! the case.
//!
//! **One step's scratch, each call twice**. `fit` over a seeded
//! store and partner of `5 × n_ao` columns, then `three_center` over the
//! fitted store with two seeded Coulomb pairs, each made twice in one step
//! whose scratch is the fit's and, past it, the pass's
//! (`EriManager::three_center_scratch` past `EriManager::fit_scratch`),
//! each call's `ResidentScratch` carved by its first call and reused by
//! the second, against the two calls made once in a step each: the fitted
//! store and the weight bitwise, the same gemms and solves in the same
//! order on one card, and the three-center term within 1e-11
//! hartree/bohr, `√N ε` of the kernels' atomic adds, whose order is the
//! one thing that moves; and each second call against the step's first,
//! at the same bars. On one GPU and on two logical GPUs of one card. The
//! calls and their inputs are the same, so nothing moves but the place of
//! the pass's scratch.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::testing::max_abs_diff;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing;
use fb_integrals::df_eri::{
    Bases, Columns, EriDims, EriManager, FitOf, GradientAt, GradientInto, Past, ResidentScratch,
    RunDensity, Store, ThreeCenterInto, pair_columns,
};

/// The occupied columns of C.
const N_OCC: usize = 5;
/// The bar of the one-step run against the calls in a step each,
/// hartree/bohr.
const SAME_BAR: f64 = 1e-11;

/// The skew water of `jk_derivative.json`.
fn water() -> Molecule {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jk_derivative.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data).expect("the manifest"))
            .expect("the manifest is JSON");
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == "h2o")
        .expect("the case");
    let atoms = case["atoms"]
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
    Molecule::new(atoms, 0, 1)
}

/// Water's bases and dimensions.
fn bases() -> (BasisSet, BasisSet, EriDims) {
    let molecule = water();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    (basis, aux, dims)
}

/// The metric (P|Q) of `aux`, square, column-major.
fn metric_of(aux: &BasisSet, q: usize) -> Vec<f64> {
    let mut metric = fb_integrals_host::df_metric::metric(aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    metric
}

/// `rows × cols` of mixed sign, column-major, seeded.
fn seeded(rows: usize, cols: usize, seed: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|i| (((i + seed) * 6007 % 1009) as f64 / 1009.0 - 0.5) * 0.6)
        .collect()
}

/// C, a fixed `n × k` of mixed sign.
fn c_of(n: usize, k: usize) -> Vec<f64> {
    (0..n * k)
        .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
        .collect()
}

/// `D = 2 C Cᵀ` over C's first `N_OCC` columns, `n × n` on the host.
fn hf_density(n: usize) -> Vec<f64> {
    let c = c_of(n, N_OCC);
    (0..n * n)
        .map(|i| {
            (0..N_OCC)
                .map(|o| 2.0 * c[i % n + n * o] * c[i / n + n * o])
                .sum()
        })
        .collect()
}

/// A seeded symmetric density of mixed sign, `n × n`: not a projector, as
/// the relaxed density is none.
fn seeded_density(n: usize) -> Vec<f64> {
    let a = seeded(n, n, 11);
    (0..n * n)
        .map(|i| 0.5 * (a[i] + a[i / n + n * (i % n)]))
        .collect()
}

/// A second density of mixed sign, `n × n`, not symmetric: Γ need not be.
fn skew_density(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| ((i * 4999 % 997) as f64 / 997.0 - 0.5) * 0.3)
        .collect()
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `[eri] mem_per_gpu`, unset the default.
    mem_per_gpu: Option<u64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    vector: Slot<VectorOutput>,
    hf: Slot<HfOutput>,
    fit: Slot<StoreOutput>,
    three: Slot<StoreOutput>,
    both: Slot<StoreOutput>,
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

/// `(device, pinned)` scratch bytes declared on every GPU of the run.
fn declare(budget: &Budget<'_>, Past { device, pinned }: Past) {
    for gpu in 0..budget.gpus() {
        budget.scratch(gpu, Kind::Device, device);
        budget.scratch(gpu, Kind::Pinned, pinned);
    }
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
        // Room for the vector's batch of one row, and the readers'
        // declared demands: pass two's where a probe makes it.
        let (cv, demand) = (EriManager::coulomb_vector_least(&s.dims), budget.demand());
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            (cv.0.max(demand.device), cv.1.max(demand.pinned)),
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

/// `n × n` matrices on gpu0 and the one staging they go up through.
struct OnGpu0 {
    matrices: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

impl OnGpu0 {
    fn new(budget: &Budget<'_>, n: usize, count: usize) -> Self {
        Self {
            matrices: (0..count).map(|_| budget.device(0, n * n)).collect(),
            staging: Some(budget.pinned(0, n * n)),
        }
    }

    /// Each of `host` up into its matrix, on gpu0's stream.
    fn upload(&mut self, held: &mut Held<'_>, host: &[Vec<f64>]) -> Status {
        let mut staging = self.staging.take().expect("the staging is home");
        for (matrix, from) in self.matrices.iter_mut().zip(host) {
            staging.copy_from_slice(from);
            staging = held.gpu(0).stream().upload(matrix, staging)?.sync()?;
        }
        self.staging = Some(staging);
        Ok(())
    }
}

/// The vector's probe: its two densities on gpu0 and, on the host, each
/// one's fitted vector, NaN until written, and the batch width it ran at.
struct VectorOutput {
    on: OnGpu0,
    d: [Vec<f64>; 2],
    widths: [usize; 2],
}

#[derive(Clone, Copy)]
struct VectorProbe;

impl Step<Run> for VectorProbe {
    const NAME: &'static str = "vector";
    type Output = VectorOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<VectorOutput> {
        &bus.vector
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<VectorOutput> {
        EriManager::coulomb_vector_fits(&s.dims, s.mem_per_gpu)?;
        lock_eri_and_every_gpu(budget);
        let nan = || vec![f64::NAN; s.dims.n_aux];
        Ok(VectorOutput {
            on: OnGpu0::new(budget, s.dims.n_ao, 2),
            d: [nan(), nan()],
            widths: [0; 2],
        })
    }

    fn compute(
        out: &mut VectorOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        out.on.upload(held, &[hf_density(n), seeded_density(n)])?;
        let manager = &view.read(EriS).manager;
        for k in 0..2 {
            out.widths[k] = manager.coulomb_vector(
                &s.dims,
                &s.basis,
                held,
                part(&out.on.matrices[k], 0, n * n),
                &mut out.d[k],
            )?;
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

/// The DF-RHF gradient pass's probe: C and D on gpu0 and, on the host,
/// Coulomb's weight `Wᴶ = −½ d dᵀ`.
struct HfOutput {
    c: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    on: OnGpu0,
    pairs: Vec<f64>,
    three_center: [Vec<f64>; 2],
    w: [Vec<f64>; 2],
}

#[derive(Clone, Copy)]
struct HfProbe;

impl Step<Run> for HfProbe {
    const NAME: &'static str = "hf";
    type Output = HfOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<HfOutput> {
        &bus.hf
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<HfOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        declare(budget, EriManager::gradient_scratch(&s.dims, n_atom));
        lock_eri_and_every_gpu(budget);
        Ok(HfOutput {
            c: budget.device(0, n * N_OCC),
            h_c: Some(budget.pinned(0, n * N_OCC)),
            on: OnGpu0::new(budget, n, 1),
            pairs: vec![0.0; q * N_OCC * N_OCC],
            three_center: [vec![0.0; 3 * n_atom], vec![0.0; 3 * n_atom]],
            w: [vec![0.0; q * q], vec![0.0; q * q]],
        })
    }

    fn compute(
        out: &mut HfOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&c_of(n, N_OCC));
        out.h_c = Some(held.gpu(0).stream().upload(&mut out.c, h_c)?.sync()?);
        out.on.upload(held, &[hf_density(n)])?;
        let [three_center, g_k] = &mut out.three_center;
        let [w, w_k] = &mut out.w;
        view.read(EriS).manager.gradient(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            held,
            scratch,
            GradientAt {
                coulomb: part(&out.on.matrices[0], 0, n * n),
                exchange: &[(part(&out.c, 0, n * N_OCC), N_OCC, -1.0)],
                occupied: None,
                pairs: &mut out.pairs,
            },
            GradientInto {
                three_center,
                w,
                exchange: Some((g_k.as_mut_slice(), w_k.as_mut_slice())),
            },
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

/// Each GPU's resident rows at `limit` over `n_gpus` GPUs, from a dry
/// budget: the plan's manager, no device.
fn resident_at(dims: &EriDims, n_gpus: usize, limit: u64) -> Vec<usize> {
    let devices = vec![0; n_gpus];
    let caps = Caps::read(&devices, &vec![None; n_gpus], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, devices, false);
    EriManager::new(
        dims,
        1,
        2,
        Some(limit),
        (0.0, false, false),
        EriManager::coulomb_vector_least(dims),
        &ledger.budget("eri"),
    )
    .resident_rows()
    .to_vec()
}

/// The least `[eri] mem_per_gpu` of the plan: the SCF's, and the vector's
/// batch of one row.
fn least_limit(dims: &EriDims) -> u64 {
    EriManager::least_mem_per_gpu(dims, 1, 2).max(EriManager::coulomb_vector_least(dims).0 as u64)
}

/// A limit at which gpu0 holds `rows` resident rows or more over `n_gpus`
/// GPUs, and a byte less fewer, by bisection over dry budgets.
fn limit_holding(dims: &EriDims, n_gpus: usize, rows: usize) -> u64 {
    let holds = |limit| resident_at(dims, n_gpus, limit)[0] >= rows;
    let (mut lo, mut hi) = (least_limit(dims), 1u64 << 36);
    assert!(!holds(lo) && holds(hi), "the least holds none, 64 GiB all");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// A bus of the plan on a GPU on each device of `devices`.
fn bus_on(devices: &[i32], mem_per_gpu: Option<u64>) -> Arc<Run> {
    let (basis, aux, dims) = bases();
    let metric = metric_of(&aux, dims.n_aux);
    Arc::new(Run {
        ledger: testing::ledger(devices).unwrap(),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            mem_per_gpu,
        },
        eri: Slot::new(),
        vector: Slot::new(),
        hf: Slot::new(),
        fit: Slot::new(),
        three: Slot::new(),
        both: Slot::new(),
    })
}

/// What a plan of the vector's probe left.
struct Found {
    /// d at `D = 2 C Cᵀ` and at the seeded density.
    d: [Vec<f64>; 2],
    /// The same run's two vectors from the host: `L⁻ᵀ B vec D`.
    host: [Vec<f64>; 2],
    /// The DF-RHF gradient's own d at `D = 2 C Cᵀ`, where its pass ran.
    hf: Option<Vec<f64>>,
    widths: [usize; 2],
    /// Each GPU's resident rows, and whether B's host copy is whole.
    resident: Vec<usize>,
    on_host: bool,
    /// κ₁(L) of the case's metric.
    kappa: f64,
    n_aux: usize,
    n_ao: usize,
}

/// The host's Cholesky factor of `metric`, lower, column-major, and
/// `κ₁(L) = ‖L‖₁ ‖L⁻¹‖₁`.
fn factor_and_kappa(metric: &[f64], q: usize) -> (Vec<f64>, f64) {
    let mut l = metric.to_vec();
    for j in 0..q {
        for k in 0..j {
            let ljk = l[j + q * k];
            for i in j..q {
                l[i + q * j] -= l[i + q * k] * ljk;
            }
        }
        let d = l[j + q * j].sqrt();
        assert!(d.is_finite() && d > 0.0, "the metric is positive definite");
        for i in j..q {
            l[i + q * j] /= d;
        }
        for i in 0..j {
            l[i + q * j] = 0.0;
        }
    }
    // L⁻ᵀ's rows are L⁻¹'s columns, so ‖L⁻¹‖₁ is L⁻ᵀ's largest row sum.
    let mut inverse = vec![0.0; q * q];
    (0..q).for_each(|i| inverse[i + q * i] = 1.0);
    inverse.chunks_mut(q).for_each(|x| solve(&l, x));
    let norm = (0..q)
        .map(|j| (0..q).map(|i| l[i + q * j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let inverse_norm = (0..q)
        .map(|i| (0..q).map(|j| inverse[i + q * j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    (l, norm * inverse_norm)
}

/// `x := L⁻ᵀ x`, a back substitution over one column.
fn solve(l: &[f64], x: &mut [f64]) {
    let q = x.len();
    for i in (0..q).rev() {
        let s: f64 = (i + 1..q).map(|k| l[k + q * i] * x[k]).sum();
        x[i] = (x[i] - s) / l[i + q * i];
    }
}

/// `L⁻ᵀ B vec D` on the host from B's packed rows `b`: each row spread
/// into its square by the columns' AO pairs, both orders of a pair, as
/// the gather spreads it (a column of a shell with itself names a pair the
/// square already holds), the square against every element of `density`,
/// `n × n`, then the back substitution against `l`.
fn host_vector(
    dims: &EriDims,
    basis: &BasisSet,
    b: &[f64],
    l: &[f64],
    density: &[f64],
) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |c, m, nn, _| {
        pair[c] = (m as usize, nn as usize);
    });
    let mut square = vec![f64::NAN; n * n];
    let mut u: Vec<f64> = (0..q)
        .map(|row| {
            for (&(m, nn), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
                square[m + n * nn] = x;
                square[nn + n * m] = x;
            }
            square.iter().zip(density).map(|(x, d)| x * d).sum()
        })
        .collect();
    solve(l, &mut u);
    u
}

/// d read back from `Wᴶ = −½ d dᵀ`, `q × q`: its largest element's
/// magnitude from the diagonal, the rest from that element's column, the
/// sign `like`'s at that element.
fn d_of_weight(w: &[f64], q: usize, like: &[f64]) -> Vec<f64> {
    let at = (0..q)
        .max_by(|&a, &b| w[a + q * a].abs().total_cmp(&w[b + q * b].abs()))
        .expect("an aux function");
    let pivot = (-2.0 * w[at + q * at]).sqrt().copysign(like[at]);
    (0..q).map(|row| -2.0 * w[row + q * at] / pivot).collect()
}

/// The vector's plan on a GPU on each device of `devices` at `[eri]
/// mem_per_gpu`, with the DF-RHF gradient pass beside it or not.
fn run_on(devices: &[i32], mem_per_gpu: Option<u64>, with_hf: bool) -> Found {
    let bus = bus_on(devices, mem_per_gpu);
    let mut dag = Dag::new();
    dag.add(EriS).add(VectorProbe);
    if with_hf {
        dag.add(HfProbe);
    }
    let plan = dag.build(bus.clone()).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let probe = plan.output(VectorProbe);
    let eri = plan.output(EriS);
    let s = &bus.shared;
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let on_host = eri.manager.b().is_some();
    let (b, _) = eri.manager.b_whole().expect("B is read back");
    let (l, kappa) = factor_and_kappa(&s.metric, q);
    let host = |density: &[f64]| host_vector(&s.dims, &s.basis, &b, &l, density);
    Found {
        d: probe.d.clone(),
        host: [host(&hf_density(n)), host(&seeded_density(n))],
        hf: with_hf.then(|| d_of_weight(&plan.output(HfProbe).w[0], q, &probe.d[0])),
        widths: probe.widths,
        resident: eri.manager.resident_rows().to_vec(),
        on_host,
        kappa,
        n_aux: q,
        n_ao: n,
    }
}

/// The widest one-GPU run: the key unset, every row resident, the DF-RHF
/// gradient pass beside the probe. Run once.
fn widest() -> &'static Found {
    static RUN: OnceLock<Found> = OnceLock::new();
    RUN.get_or_init(|| run_on(&[0], None, true))
}

/// Both vectors of `found` against the host's and against the widest
/// one-GPU run's, at the bar: `n_aux n_ao² ε κ(L)` of each one's largest
/// element.
fn check(what: &str, found: &Found) {
    let bar = (found.n_aux * found.n_ao * found.n_ao) as f64 * f64::EPSILON * found.kappa;
    let wide = widest();
    for (k, which) in ["D = 2 C Cᵀ", "the seeded density"].iter().enumerate() {
        let (d, host) = (&found.d[k], &found.host[k]);
        assert!(
            d.iter().all(|x| x.is_finite()),
            "{what}, {which}: every element is written"
        );
        let size = max_abs(host);
        let (of_host, of_wide) = (max_abs_diff(d, host), max_abs_diff(d, &wide.d[k]));
        println!(
            "{what}, {which}: batches of {} rows, resident {:?} of {}, max |d| = {size:.3e}, \
             against the host {:.2e} of it, against the widest run {:.2e} of it, bar {bar:.2e} \
             at κ₁(L) = {:.3e}",
            found.widths[k],
            found.resident,
            found.n_aux,
            of_host / size,
            of_wide / size,
            found.kappa,
        );
        assert!(size > 1e-2, "{what}, {which}: d is not empty");
        assert!(
            of_host <= bar * size,
            "{what}, {which}: {of_host:e} of {size:e} against the host"
        );
        assert!(
            of_wide <= bar * size,
            "{what}, {which}: {of_wide:e} of {size:e} against the widest run"
        );
    }
}

/// Every row resident, the widest one-GPU run itself: against the host's
/// `L⁻ᵀ B vec D` at both densities, and at `D = 2 C Cᵀ` against the
/// DF-RHF gradient pass's own d, read back from its `Wᴶ = −½ d dᵀ`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_vector_is_the_hosts_and_the_gradient_passs_own_d() {
    let found = widest();
    check("every row resident", found);
    assert_eq!(found.resident, [found.n_aux], "every row is resident");
    assert!(!found.on_host, "the host holds no resident row");
    let hf = found.hf.as_ref().expect("the gradient pass ran");
    let (size, off) = (max_abs(hf), max_abs_diff(&found.d[0], hf));
    let bar = (found.n_aux * found.n_ao * found.n_ao) as f64 * f64::EPSILON * found.kappa;
    println!(
        "against the gradient pass's own d: max |d| = {size:.3e}, {:.2e} of it, bar {bar:.2e}",
        off / size
    );
    assert!(size > 1e-2, "the gradient pass's d is not empty");
    assert!(
        off <= bar * size,
        "{off:e} of {size:e} against the gradient pass's own d"
    );
}

/// At the least `[eri] mem_per_gpu`: batches of a few aux rows.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn batches_of_a_few_aux_rows_give_the_hosts_vector() {
    let (_, _, dims) = bases();
    let found = run_on(&[0], Some(least_limit(&dims)), false);
    check("the least limit", &found);
    for width in found.widths {
        assert!(
            4 * width <= found.n_aux,
            "batches of a few rows: {width} of {}",
            found.n_aux
        );
    }
}

/// Every row streamed from the host copy, at a limit a byte under one
/// that holds a resident row.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_row_streamed_gives_the_hosts_vector() {
    let (_, _, dims) = bases();
    let found = run_on(&[0], Some(limit_holding(&dims, 1, 1) - 1), false);
    check("every row streamed", &found);
    assert_eq!(found.resident, [0], "no row is resident");
    assert!(
        found.on_host,
        "the host copy is whole: the reference is b()"
    );
}

/// Half the rows resident, the rest streamed.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn half_the_rows_resident_give_the_hosts_vector() {
    let (_, _, dims) = bases();
    let half = dims.n_aux / 2;
    let found = run_on(&[0], Some(limit_holding(&dims, 1, half)), false);
    check("half the rows resident", &found);
    assert_eq!(found.resident, [half], "half the rows are resident");
}

/// Two logical GPUs of one card, each with half its share resident: the
/// density crosses through the host, the fill runs, and the host adds the
/// two GPUs' rows of u before gpu0's solve.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_the_hosts_vector() {
    let (_, _, dims) = bases();
    let half = dims.n_aux / 4;
    let found = run_on(&[0, 0], Some(limit_holding(&dims, 2, half)), false);
    check("two logical GPUs", &found);
    assert_eq!(found.resident, [half, half], "half of each share");
}

/// What a store step leaves: the right factor and the two densities on
/// gpu0, and on the host the fitted store, the weight and the
/// three-center term, each NaN until its call writes it.
struct StoreOutput {
    on: OnGpu0,
    store: Vec<f64>,
    w: Vec<f64>,
    three_center: Vec<f64>,
    /// A step that makes each call twice: the first calls' store, weight
    /// and term.
    first: Option<[Vec<f64>; 3]>,
}

impl StoreOutput {
    fn new(s: &Shared, budget: &Budget<'_>) -> Self {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        Self {
            on: OnGpu0::new(budget, n, 3),
            store: store_and_partner(q, N_OCC * n).0,
            w: vec![f64::NAN; q * q],
            three_center: vec![f64::NAN; 3 * n_atom],
            first: None,
        }
    }
}

/// The fit's partner, and its store, the partner plus a correction seeded
/// apart, `q × m`, as the MP2 gradient's `S⁰` is T plus one.
fn store_and_partner(q: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let partner = seeded(q, m, 17);
    let store = (partner.iter().zip(seeded(q, m, 0)))
        .map(|(b, r)| b + 0.5 * r)
        .collect();
    (store, partner)
}

/// `EriManager::fit` over `out`'s store against the seeded partner.
fn fit_into(
    out: &mut StoreOutput,
    manager: &EriManager,
    s: &Shared,
    held: &mut Held<'_>,
    scratch: &mut ResidentScratch<'_>,
) -> Status {
    let partner = store_and_partner(s.dims.n_aux, N_OCC * s.dims.n_ao).1;
    manager.fit(
        &s.dims,
        held,
        scratch,
        usize::MAX,
        FitOf::host(&mut out.store, &partner),
        &mut out.w,
    )
}

/// Pass two's least batch at [`three_center_into`]'s store and two
/// Coulomb pairs: what its caller demands of the manager.
fn three_center_least(s: &Shared) -> (usize, usize) {
    EriManager::three_center_least(&s.dims, &s.aux, Columns::new(N_OCC, s.dims.n_ao), 2, 1)
}

/// `EriManager::three_center` over the fitted `store`, `n_aux × n_occ ×
/// n_ao`, with the seeded right factor, its first `N_OCC` columns the
/// left one, and two seeded Coulomb pairs, in `scratch`.
fn three_center_into(
    out: &mut StoreOutput,
    store: &[f64],
    manager: &EriManager,
    s: &Shared,
    held: &mut Held<'_>,
    scratch: &mut ResidentScratch<'_>,
) -> Status {
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    out.on
        .upload(held, &[c_of(n, n), seeded_density(n), skew_density(n)])?;
    let (d1, d2) = (seeded(q, 1, 3), seeded(q, 1, 29));
    let [r, first, second] = &out.on.matrices[..] else {
        unreachable!("three matrices")
    };
    manager.three_center(
        &s.dims,
        Bases::new(&s.basis, &s.aux),
        held,
        scratch,
        RunDensity {
            coulomb: &[
                (&d1[..], part(first, 0, n * n)),
                (&d2[..], part(second, 0, n * n)),
            ],
            store: Store {
                slab: store,
                left: part(r, 0, n * N_OCC),
                right: part(r, 0, n * n),
                scale: -1.0,
            },
        },
        ThreeCenterInto {
            three_center: &mut out.three_center,
            exchange: None,
        },
    )
}

/// The fit alone, in a step of its own.
#[derive(Clone, Copy)]
struct FitStep;

impl Step<Run> for FitStep {
    const NAME: &'static str = "fit_alone";
    type Output = StoreOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<StoreOutput> {
        &bus.fit
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<StoreOutput> {
        declare(budget, EriManager::fit_scratch(&s.dims, Past::NONE));
        lock_eri_and_every_gpu(budget);
        Ok(StoreOutput::new(s, budget))
    }

    fn compute(
        out: &mut StoreOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let manager = &view.read(EriS).manager;
        let mut fit = ResidentScratch::new(scratch, Past::NONE);
        fit_into(out, manager, view.shared(), held, &mut fit)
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

/// Pass two alone, in a step of its own, over the store [`FitStep`]
/// fitted: its scratch starts its regions.
#[derive(Clone, Copy)]
struct ThreeCenterStep;

impl Step<Run> for ThreeCenterStep {
    const NAME: &'static str = "three_center_alone";
    type Output = StoreOutput;
    type Reads = (EriS, FitStep);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<StoreOutput> {
        &bus.three
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = three_center_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<StoreOutput> {
        let n_atom = s.basis.natoms() as usize;
        declare(
            budget,
            EriManager::three_center_scratch(&s.dims, n_atom, 2, Past::NONE),
        );
        lock_eri_and_every_gpu(budget);
        Ok(StoreOutput::new(s, budget))
    }

    fn compute(
        out: &mut StoreOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let fitted = &view.read(FitStep).store;
        let manager = &view.read(EriS).manager;
        let mut pass = ResidentScratch::new(scratch, Past::NONE);
        three_center_into(out, fitted, manager, view.shared(), held, &mut pass)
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

/// The fit, then pass two over the store it fitted, each twice, in one
/// step: the fit's scratch at the start of its regions and the pass's past
/// it, each carved by its first call and reused by its second.
#[derive(Clone, Copy)]
struct BothStep;

impl Step<Run> for BothStep {
    const NAME: &'static str = "fit_then_three_center";
    type Output = StoreOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<StoreOutput> {
        &bus.both
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = three_center_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<StoreOutput> {
        let n_atom = s.basis.natoms() as usize;
        let fit = EriManager::fit_scratch(&s.dims, Past::NONE);
        declare(
            budget,
            EriManager::three_center_scratch(&s.dims, n_atom, 2, fit),
        );
        lock_eri_and_every_gpu(budget);
        Ok(StoreOutput::new(s, budget))
    }

    fn compute(
        out: &mut StoreOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let past = EriManager::fit_scratch(&s.dims, Past::NONE);
        let (mut fit, mut pass) = (
            ResidentScratch::new(scratch, Past::NONE),
            ResidentScratch::new(scratch, past),
        );
        let raw = out.store.clone();
        fit_into(out, manager, s, held, &mut fit)?;
        let (first_store, first_w) = (out.store.clone(), out.w.clone());
        out.store.copy_from_slice(&raw);
        fit_into(out, manager, s, held, &mut fit)?;
        let fitted = std::mem::take(&mut out.store);
        three_center_into(out, &fitted, manager, s, held, &mut pass)?;
        let first_term = out.three_center.clone();
        let done = three_center_into(out, &fitted, manager, s, held, &mut pass);
        out.store = fitted;
        out.first = Some([first_store, first_w, first_term]);
        done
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

/// `fit` then `three_center` in one step against the two calls in a step
/// each, on a GPU on each device of `devices`.
fn one_step_against_two(what: &str, devices: &[i32]) {
    let bus = bus_on(devices, None);
    let mut dag = Dag::new();
    dag.add(EriS)
        .add(FitStep)
        .add(ThreeCenterStep)
        .add(BothStep);
    let plan = dag.build(bus.clone()).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let (fit, three, both) = (
        plan.output(FitStep),
        plan.output(ThreeCenterStep),
        plan.output(BothStep),
    );
    let m = (N_OCC * bus.shared.dims.n_ao) as f64;
    let raw = store_and_partner(bus.shared.dims.n_aux, N_OCC * bus.shared.dims.n_ao).0;
    assert!(
        max_abs_diff(&fit.store, &raw) > 1e-3,
        "{what}: the fit moved the store"
    );
    let term = max_abs(&three.three_center);
    assert!(
        three.three_center.iter().all(|x| x.is_finite()) && term > 1e-2,
        "{what}: the term is written and not empty: {:?}",
        three.three_center
    );
    let off = max_abs_diff(&both.three_center, &three.three_center);
    let (off_store, off_w) = (
        max_abs_diff(&both.store, &fit.store),
        max_abs_diff(&both.w, &fit.w),
    );
    let (bar_store, bar_w) = (
        m * f64::EPSILON * max_abs(&fit.store),
        m * f64::EPSILON * max_abs(&fit.w),
    );
    println!(
        "{what}: max |term| = {term:.3e}, one step against two {off:.2e} (bar {SAME_BAR:.0e}); \
         the fitted store {off_store:.2e} (bar {bar_store:.2e}), the weight {off_w:.2e} (bar \
         {bar_w:.2e})"
    );
    assert!(off <= SAME_BAR, "{what}: the term is off by {off:e}");
    assert!(
        off_store <= bar_store,
        "{what}: the fitted store is off by {off_store:e}"
    );
    assert!(off_w <= bar_w, "{what}: the weight is off by {off_w:e}");
    // Each call made again in one step, its tenants reused: the fit
    // bitwise against its first call and the step of its own, the term
    // within the atomic adds' bar of its first.
    let [first_store, first_w, first_term] = both.first.as_ref().expect("the first calls");
    let again = max_abs_diff(&both.three_center, first_term);
    println!("{what}: the pass again against its first {again:.2e} (bar {SAME_BAR:.0e})");
    assert!(
        again <= SAME_BAR,
        "{what}: the pass again is off by {again:e}"
    );
    assert!(
        both.store == *first_store && both.w == *first_w,
        "{what}: the fit again is not its first, bit for bit"
    );
    assert!(
        both.store == fit.store && both.w == fit.w,
        "{what}: the fit in one step is not the fit in a step of its own, bit for bit"
    );
}

/// One step that declares the fit's scratch and, past it, pass two's, and
/// calls `fit` then `three_center`, each twice, against the two calls in a
/// step each:
/// on one GPU, and on two logical GPUs of one card, whose regions are
/// each laid out the same.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_step_fits_its_store_then_runs_pass_two_over_it() {
    one_step_against_two("one GPU", &[0]);
    one_step_against_two("two logical GPUs", &[0, 0]);
}
