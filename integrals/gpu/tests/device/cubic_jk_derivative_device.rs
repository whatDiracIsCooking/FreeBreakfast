//! `EriManager::jk_derivative_first_order`, the derivative integrals'
//! half-transforms at several left factors against one right factor with
//! the fit held fixed, `V^x_y = Σ_P T^x_P L_y (d_P I − c_P)` (tier 4), on
//! water over cc-pVDZ-JKFIT, unscreened, at a seeded right factor R and
//! seeded left factors, the first of them R itself. The gate runs it in
//! STO-3G; in cc-pVDZ, O's d shell among its shells, it is slow
//! (`docs/testing.md`, "Slow cases"). Each run is a plan of two steps on
//! GPU 0, as the steps run them: one that builds the manager's B from the
//! host's metric, and a probe that makes one kind of manager's call (the
//! records are carved once a plan).
//!
//! - **Against the gradient pass.** At `L = R`, `2 ⟨R, V^x⟩` is the
//!   gradient pass's three-centre term `Σ_P ⟨Γ_P, T^x_P⟩` at `D = 2 R Rᵀ`
//!   and the exchange factor `(R, k, −1)`, `Γ_P = d_P D − 2 R c_P Rᵀ`: the
//!   same derivative integrals, the same fit, contracted in another order
//!   (`ssgeri3` at Γ against `ssxeri3`'s X by gemms), so they differ by
//!   rounding alone. Each side sums the `n_aux n_ao²` products of every
//!   coordinate in some order, `√N ε` of the largest of them apart; at
//!   `N ≈ 6e4` that is about 1e-13 of the J and K halves, which do not
//!   cancel by more than a decade here, so 1e-10 of the largest element
//!   of either half is a margin of hundreds and a sign or a dropped centre
//!   (an O(1) part of an element) is past it. "Either half" is taken as
//!   the larger of the largest `|g|` and the largest element of V.
//! - **Symmetry.** `⟨L_x, V^z_y⟩ = Σ_P (d_P tr(L_xᵀ T^z_P L_y) − tr(L_xᵀ
//!   T^z_P L_y c_P))` is symmetric in x and y, as `T_P` and `c_P` are; a
//!   left factor and R swapped in K's terms is not. Within 1e-10 of the
//!   largest element, the same rounding argument.
//! - **Blocks and runs.** The call at the least ERI buffer that holds a
//!   run of one atom at one left factor, which takes the left factors in
//!   blocks and the atoms one a run, against the call with room for every
//!   atom and every left factor in one: each left factor's terms are the
//!   same products, but for the order of the sums over the runs' joined
//!   aux blocks. Within 1e-10 of the largest element (the issue's bar for
//!   two orders of the same sums; observed far below it).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto, ResidentScratch};

/// The bar against the gradient pass, relative to the largest half.
const GRADIENT_BAR: f64 = 1e-10;
/// The bar of the symmetry, relative to the largest element.
const SYMMETRY_BAR: f64 = 1e-10;
/// The bar of blocks and runs against one of each, relative.
const BLOCKS_BAR: f64 = 1e-10;

/// R's columns, and the left factors (R first): more than the least
/// buffer's block holds, 275 at R's five columns with R folded into K's
/// right side, so the least run takes them in two blocks.
const K: usize = 5;
const LEFTS: usize = 300;

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    /// The left factors side by side, `n_ao × K LEFTS`, R the first.
    lefts: Vec<f64>,
    job: Job,
    /// `[eri] mem_per_gpu`, and the run of atoms and the columns the
    /// manager is made with room for (`jk_derivative_least`).
    mem_per_gpu: Option<u64>,
    least_atoms: usize,
    least_cols: usize,
}

#[derive(Clone, Copy)]
enum Job {
    /// The first-order call, every atom.
    FirstOrder,
    /// The gradient pass at `D = 2 R Rᵀ` and `(R, K, −1)`.
    Gradient,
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
        // The first-order call at one left factor holds the derivative
        // J/K's run at R's K columns; the wide plan asks for more columns,
        // whose room holds every left factor's stacks besides.
        let least = EriManager::jk_derivative_least(&s.dims, &s.aux, s.least_cols, s.least_atoms);
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            least,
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

struct ProbeOutput {
    r: DeviceBuf<f64>,
    lefts: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    h_lefts: Option<PinnedBuf<f64>>,
    h_v: Option<PinnedBuf<f64>>,
    pairs: Vec<f64>,
    /// `(run, left factors)` as `carry` was handed them.
    blocks: Vec<(Range<usize>, Range<usize>)>,
    /// V, `n_ao K` at `(x + 3 n_atom y)`.
    v: Vec<f64>,
    three_center: Vec<f64>,
    w: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Probe;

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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let n_atom = s.basis.natoms() as usize;
        let (device, pinned) = EriManager::gradient_scratch(&s.dims, n_atom);
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        assert!(
            EriManager::jk_derivative_fits(&s.dims, &s.aux, s.mem_per_gpu, K, budget.gpus()),
            "the plan holds a run of one atom at one left factor"
        );
        let v = 3 * n_atom * LEFTS * n * K;
        Ok(ProbeOutput {
            r: budget.device(0, n * K),
            lefts: budget.device(0, n * K * LEFTS),
            d: budget.device(0, n * n),
            h_lefts: Some(budget.pinned(0, n * K * LEFTS)),
            h_v: Some(budget.pinned(0, v)),
            pairs: vec![0.0; q * K * K],
            blocks: Vec::new(),
            v: vec![0.0; v],
            three_center: vec![0.0; 3 * n_atom],
            w: vec![0.0; q * q],
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let nk = n * K;
        let n_atom = s.basis.natoms() as usize;
        let gpu = held.gpu(0);
        let mut h = out.h_lefts.take().expect("the staging is home");
        h.copy_from_slice(&s.lefts);
        let h = gpu.stream().upload(&mut out.lefts, h)?.sync()?;
        // R is the first left factor.
        gpu.stream()
            .copy_device(&mut out.r, &part(&out.lefts, 0, nk))?;
        out.h_lefts = Some(h);
        let eri = view.read(EriS);
        match s.job {
            Job::Gradient => {
                let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
                let op_t = wwr_blas_operation::WWR_BLAS_OP_T;
                let ni = n as i32;
                held.gpu(0).gemm(
                    op_n, op_t, ni, ni, K as i32, 2.0, &out.r, ni, &out.r, ni, 0.0, &mut out.d, ni,
                )?;
                eri.manager.gradient(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    scratch,
                    part(&out.d, 0, n * n),
                    &[(part(&out.r, 0, nk), K, -1.0)],
                    None,
                    &mut out.pairs,
                    GradientInto {
                        three_center: &mut out.three_center,
                        w: &mut out.w,
                        exchange: None,
                    },
                )
            }
            Job::FirstOrder => {
                let (v, h_v, blocks) = (&mut out.v, &mut out.h_v, &mut out.blocks);
                let mut records = ResidentScratch::new(scratch, (0, 0));
                eri.manager.jk_derivative_first_order(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    &mut records,
                    0..n_atom,
                    (part(&out.lefts, 0, nk * LEFTS), part(&out.r, 0, nk), K),
                    n_atom,
                    |gpu, atoms, lefts, got| {
                        blocks.push((atoms.clone(), lefts.clone()));
                        let h = h_v.take().expect("V's staging is home");
                        let h = gpu.stream().download(h, &got)?.sync()?;
                        let s = atoms.len();
                        for (yl, y) in lefts.enumerate() {
                            for xl in 0..3 * s {
                                let x = 3 * atoms.start + xl;
                                let at = nk * (x + 3 * n_atom * y);
                                v[at..at + nk].copy_from_slice(&h[nk * (xl + 3 * s * yl)..][..nk]);
                            }
                        }
                        *h_v = Some(h);
                        Ok(())
                    },
                )
            }
        }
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

/// What a plan left.
struct Found {
    blocks: Vec<(Range<usize>, Range<usize>)>,
    v: Vec<f64>,
    three_center: Vec<f64>,
}

/// A seeded value in `[-½, ½)`.
fn seeded(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// The water in an orbital set, its fit and the seeded left factors.
struct Water {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    lefts: Vec<f64>,
}

/// The water in the carried orbital set `orbital` over cc-pVDZ-JKFIT.
fn water(orbital: &str) -> Water {
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
    let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(orbital).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let nk = dims.n_ao * K;
    let mut state = 2800;
    let lefts: Vec<f64> = (0..nk * LEFTS).map(|_| seeded(&mut state)).collect();
    Water {
        basis,
        aux,
        dims,
        metric,
        lefts,
    }
}

fn run(
    w: &Water,
    job: Job,
    (mem_per_gpu, least_atoms, least_cols): (Option<u64>, usize, usize),
) -> Found {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: Shared {
            basis: w.basis.clone(),
            aux: w.aux.clone(),
            dims: w.dims.clone(),
            metric: w.metric.clone(),
            lefts: w.lefts.clone(),
            job,
            mem_per_gpu,
            least_atoms,
            least_cols,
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
    let probe = plan.output(Probe);
    Found {
        blocks: probe.blocks.clone(),
        v: probe.v.clone(),
        three_center: probe.three_center.clone(),
    }
}

/// The largest difference of `a` from `b`, and the largest `|b|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert!(a.iter().all(|v| v.is_finite()), "not finite");
    let off = (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (off, b.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

/// The water in STO-3G: every check of the module's list, the family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn first_order_derivative_jk_matches_the_gradient_its_symmetry_and_itself_in_blocks() {
    check(&water("sto-3g"));
}

/// The water in cc-pVDZ, slow ("Slow cases"): the gate runs STO-3G's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn first_order_derivative_jk_matches_the_gradient_its_symmetry_and_itself_in_blocks_in_cc_pvdz() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&water("cc-pvdz"));
}

/// Every check of the module's list on `w`.
fn check(w: &Water) {
    let (n, n_atom) = (w.dims.n_ao, w.basis.natoms() as usize);
    let (nk, n3) = (n * K, 3 * n_atom);
    let wide = run(w, Job::FirstOrder, (None, n_atom, K * LEFTS));
    assert_eq!(
        wide.blocks,
        [(0..n_atom, 0..LEFTS)],
        "every atom and left factor in one block"
    );
    let g = run(w, Job::Gradient, (None, n_atom, K)).three_center;

    // ⟨L_x, V^z_y⟩ for every left factor pair and coordinate.
    let dot = |x: usize, y: usize, z: usize| -> f64 {
        let lx = &w.lefts[nk * x..][..nk];
        let v = &wide.v[nk * (z + n3 * y)..][..nk];
        lx.iter().zip(v).map(|(a, b)| a * b).sum()
    };
    let traced: Vec<f64> = (0..n3).map(|z| 2.0 * dot(0, 0, z)).collect();
    let (off, largest) = worst(&traced, &g);
    let half = wide.v.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!("against the gradient: max |g| = {largest:.3e}, max |V| = {half:.3e}, off {off:.2e}");
    assert!(largest > 1e-2, "the gradient is not empty");
    assert!(
        off <= GRADIENT_BAR * largest.max(half),
        "{traced:?} against {g:?}"
    );

    let (mut asym, mut big) = (0.0_f64, 0.0_f64);
    for z in 0..n3 {
        for x in 0..LEFTS {
            for y in 0..x {
                let (a, b) = (dot(x, y, z), dot(y, x, z));
                asym = asym.max((a - b).abs());
                big = big.max(a.abs()).max(b.abs());
            }
        }
    }
    println!("symmetry: max |⟨L_x, V_y⟩| = {big:.3e}, max asymmetry {asym:.2e}");
    assert!(big > 1e-2, "the products are not empty");
    assert!(asym <= SYMMETRY_BAR * big, "asymmetry {asym:e} of {big:e}");

    // The least buffer that holds a run of one atom at one left factor.
    let one = EriManager::jk_derivative_least(&w.dims, &w.aux, K, 1).0 as u64;
    let least = EriManager::least_mem_per_gpu(&w.dims, 1, 2).max(one);
    let narrow = run(w, Job::FirstOrder, (Some(least), 1, K));
    println!("at {least} bytes: blocks {:?}", narrow.blocks);
    assert!(
        narrow.blocks.iter().all(|(atoms, _)| atoms.len() == 1),
        "one atom a run"
    );
    assert!(
        narrow.blocks.len() > n_atom,
        "the left factors in more than one block"
    );
    let (off, largest) = worst(&narrow.v, &wide.v);
    println!("blocks and runs: {off:.2e} of {largest:.3e}");
    assert!(largest > 1e-2, "V is not empty");
    assert!(off <= BLOCKS_BAR * largest, "{off:e} of {largest:e}");
}
