//! The CPHF's system on its own (tier 4), with no `hessian_response` and
//! no SCF in the graph. The orbitals are the committed ones, the tree's
//! own converged DF-RHF, written by `tests/data/orbitals_reference.py`
//! (one row a case, `orbitals.json`), the manager is built here from
//! `fb-integrals` over the case's sets and the metric of
//! `fb-integrals-host`, and a probe step declares its scratch with
//! [`Cphf::new`] at the case's columns and solves its right-hand sides
//! from zero.
//!
//! - **One right-hand side on water** (`tests/data/h2o.xyz`, the
//!   orbitals `cphf_h2o_{c,epsilon}.npy`, in cc-pVDZ / cc-pVDZ-JKFIT,
//!   `[eri]` at its defaults): a fixed vector of norm 1, at one column.
//! - **The nuclear coordinates' U^x against PySCF's**, the skew water and
//!   the skew formaldehyde in cc-pVDZ / cc-pVDZ-JKFIT (no symmetry to
//!   hide a sign; `tests/data/{h2o,h2co}_skew_ccpvdz.xyz`, fb-steps' run
//!   directories' geometries and orbitals, unscreened as they ran): every
//!   coordinate's B^x at the committed orbitals, PySCF's
//!   (`tests/data/hessian_response_reference.py`,
//!   `hessian_response_<m>_b.npy`), solved as one block of `3 n_atom`
//!   columns, and U against PySCF's U at its own converged orbitals
//!   (`hessian_response_<m>_u.npy`), element by element, each orbital's
//!   sign aligned to PySCF's (`hessian_response_<m>_c.npy`).
//! - **The DF-CCSD gradient's Z-vector** (#3783), the water of fb-steps'
//!   run directory `h2o_ccpvdz` with its 1s frozen (`tests/data/
//!   h2o_ccpvdz.xyz`, its orbitals and the frozen-core chain's ℓ³ and x,
//!   `orbitals_reference.py`'s `h2o_ccpvdz` row): ℓ's two-electron part
//!   added by one J/K pass of the system, z solved from zero, and z's block
//!   in the AO basis against `tests/data/ccsd_response.json` within 1e-8.
//! - **The inner-outer solve against the plain store solve** (#4499),
//!   the skew water and formaldehyde after the response part below (its
//!   MO store, its B^x and its U on the store's products, at 1e-8): a
//!   step builds the kept exchange's blocks from that store at a seeded
//!   random orthogonal U, at τ = 1e-4, at τ = 0 and at the median pair
//!   norm (which drops pairs; at 1e-4 these molecules keep them all),
//!   and solves B^x from
//!   zero by `System::solve_inner_outer` at the same tolerance. Each
//!   column's true residual is within the tolerance plus the recurrence's
//!   drift (the bound below, at `‖B^x‖`); U is the plain solve's within
//!   the two solves' residuals over λ_min(M), floored by the stability
//!   check's lowest singlet eigenvalue less its residual, `2 τ_cphf /
//!   λ_min` with the drift; and both levels ran, the outer's products
//!   fp64 alone and the inner's fp32 alone. The solve's result does not
//!   hang on U or τ, which only move the inner's sweeps.
//! - **The kept exchange's screening on gly5** (#4501, slow): the
//!   committed gly5 orbitals in cc-pVDZ / cc-pVDZ-JKFIT (`orbitals.json`'s
//!   `gly5` row) and their Pipek-Mezey localization (the row's
//!   `gly5_c_local.npy`, the localization step's maximum at its defaults;
//!   any orthogonal U is admissible), U = C_oᵀ S C_local; the MO store
//!   from the manager; the kept exchange at τ = 1e-4 applied to four of the
//!   response's own right-hand sides, the moments' `C_vᵀ M_e C_o` of the
//!   dipole's three components and the quadrupole's xx, against the
//!   store's exact product `M b`. Its bar a column, set by analysis from
//!   the run's own blocks: the dropped pairs' exchange, `Σ_dropped
//!   ‖K_ij‖_F (‖x̃_j‖ + ‖x̃_i‖)` with `x̃ = b U` (the triangle inequality;
//!   every block from one τ = 0 build), plus the `f32` rounding of the
//!   kept two-electron part, its dot lengths times `u_f32` on the norms of
//!   its terms, plus the fp64 product's own at `u_f64`, all over `‖M b‖`.
//!   #3190's harness measured 1.1e-5 to 2.1e-5 on B's first four columns.
//! - **The response part's three phases and its closing products**
//!   (`fb_scf::hessian_response`, the functions `fb-steps`'
//!   `hessian_response` and `response_hessian` call), on the same two
//!   molecules at the committed orbitals: a probe step lays out
//!   `ResponseSpans`, carves it and runs `stacks` (S^x, T^x and V^x built
//!   a batch at a time over the point charges), `moments` and `solve`, the
//!   MO store and the triangle from the manager where its products take
//!   them; a second, on gpu0, lays out `ProductSpans` at the same batch
//!   and runs the closing products over the first's stacks. H_resp against PySCF's
//!   (`hessian_response_<m>_response.npy`) within 1e-7 hartree/bohr² and
//!   its asymmetry within 1e-13 of its largest element; one atom a batch
//!   and the fitted passes against the plain run within 1e-10 of max |H|,
//!   the fitted passes one J/K pass for G(D_S^x), one a sweep and one for
//!   the true residuals; fp32 early sweeps on each product, U and H_resp
//!   at PySCF's bars and each true residual within ten times the
//!   tolerance; and the whole stacks with the oxygen's 1s frozen, their
//!   `(p, o)` blocks against S_po and F_po, G(D^x)'s symmetry, the
//!   first-order Brillouin condition and U's frozen-active block. The bars
//!   are fb-steps' `hessian_response_device`'s, unchanged (#3671): H_resp's
//!   the two CPHF tolerances through B over the orbital gap, and the SCF's
//!   commutator through the derivative integrals; a batch width or a
//!   product moves only the solver's path, which stops within the
//!   tolerance; the stacks' blocks are the same sums one gemm further.
//! - **The CPHF's default tolerance against a tight solve** (fb-steps'
//!   `hessian_device`'s case, moved, #3807): the skew water's H_resp and
//!   dipole derivative, the latter composed by
//!   `fb_integrals_host::df_hessian::moment_derivative` from the
//!   response's `d^x`, at 1e-6 against 1e-10, within the two runs'
//!   residuals' second-order bound over λ_min(M), floored by
//!   `fb_scf::stability::check`'s lowest singlet eigenvalue less its
//!   residual, plus the two runs' rounding: the case's bar, unchanged.
//! - **The skew water's quadrupole and octupole derivatives** (fb-steps'
//!   `hessian_device`'s case, moved, #4398): the solve taking the moments'
//!   columns through the octupole at 1e-10, each order's derivative
//!   composed as the dipole's, against PySCF's
//!   (`tests/data/dipole_derivative.json`) at the dipole's 1e-8 e scaled
//!   by the order's `‖M_e,vo‖` plus U's first-order error, and their
//!   translational sum rule against the order below's moment: the case's
//!   bars, unchanged.
//!
//! **The bars, by analysis, one run.** For the vector of norm 1, the
//! true residual `‖M x − b‖` is
//! the recurrence's stopping `‖r‖ ≤ TOL` plus its drift and the final
//! product's rounding, at most `n_vo ε κ ‖b‖` (`fb_recipes::pcg`'s cases'
//! bound): M's largest eigenvalue is about the largest `ε_a − ε_i`, 25
//! hartree here (the oxygen 1s to the highest virtual), its smallest about
//! the smallest, 0.5 or more, so `κ ≤ 100` with room, and the drift is
//! `95 × 2.2e-16 × 100`, 2e-12 beside the 1e-10 asked for. For U^x,
//! within 1e-8 of PySCF's (`hessian_response`'s bar, fb-steps'
//! `hessian_response_device`): both solves stop at a residual of 1e-10
//! (PySCF's 1e-12), and an error in U is at most its residual over M's
//! smallest eigenvalue, about the smallest `ε_a − ε_i` (0.5 to 0.6
//! hartree here), so 2e-10; the committed orbitals' commutator of 1e-10
//! against PySCF's moves B, and so U, at first order by about as much.
//!
//! **The staleness guard.** Before each case's solve, one J/K pass at the
//! committed C builds `G = J − K/2` of `D = 2 C_o C_oᵀ`, and with the
//! host's `H = T + V` and S, `max |F C − S C ε|`, `F = H + G`, is held
//! under 1e-8, the generator's own check of the arrays: the SCF stopped at
//! a commutator of 1e-10, times about `‖C⁻¹‖ < 1e2`. A tree whose
//! integrals, normalization or AO order moved fails it, naming the
//! command that writes the arrays again.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::lower_index;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum, KeptExchange};
use fb_integrals_host::df_metric_hessian::{metric_first_into, metric_first_len};
use fb_integrals_host::pool::HostPool;
use fb_recipes::pcg::FlexibleCounts;
use fb_scf::hessian_response::{
    DIPOLE, FirstDerivatives, ProductSpans, ResponseHeap, ResponseSpans, columns,
};
use fb_scf::{Cphf, OrbitalHessian, Product, stability};

/// The absolute tolerance on the column's residual norm.
const TOL: f64 = 1e-10;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// A bound on M's condition number on water (the module's bar).
const KAPPA: f64 = 100.0;
/// The sweeps allowed.
const MAX_ITERATIONS: usize = 100;
/// The staleness guard's bar on `max |F C − S C ε|`.
const ROOTHAAN_BAR: f64 = 1e-8;
/// U^x against PySCF's.
const U_BAR: f64 = 1e-8;
/// The command that writes the committed orbitals again.
const REGENERATE: &str = "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group \
                          tools python scf/gpu/tests/data/orbitals_reference.py";

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    /// The committed C, `n × n` column-major, and ε.
    c: Vec<f64>,
    eps: Vec<f64>,
    /// The doubly occupied orbitals.
    nocc: usize,
    /// The Schwarz screen the orbitals' run had.
    schwarz: f64,
    /// The right-hand sides, `k` columns of `n_vir n_occ`.
    b: Vec<f64>,
    k: usize,
    /// A CCSD right-hand side's frozen orbitals and its frozen-active
    /// block x (`n_frz × n_act`), whose two-electron part the probe adds
    /// to `b` before the solve, where the case has one.
    frozen: Option<(usize, Vec<f64>)>,
    /// The host's core Hamiltonian and overlap, `n × n` column-major.
    h: Vec<f64>,
    s: Vec<f64>,
    /// The molecule, M¹'s store (`metric_first_into`) and the host pool
    /// the response part's host integrals run on.
    molecule: Molecule,
    metric_first: Vec<f64>,
    pool: HostPool,
    /// The response part's run, where the case has one.
    response: Option<Setup>,
}

/// Where each CPHF product of the response part comes from, as
/// `[scf.response]`'s keys pick it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Products {
    /// One J/K pass a sweep (`mo_store_product = false`).
    Fitted,
    /// The MO store's blocks (`mo_store_product`, the default).
    Store,
    /// The explicit orbital Hessian's triangle (`explicit_orbital_hessian`).
    Triangle,
}

/// A response part's run: the atoms a batch, the products, `[eri]
/// fp32_copy`, the frozen orbitals of the whole stacks, `None` where
/// none are kept, the CPHF's tolerance, the moments' highest order the
/// solve takes columns for (`[scf.response] moment_derivatives`), and
/// whether the singlet's stability check runs after it ([`Stable`]),
/// and whether the inner-outer solve runs after it ([`InnerOuter`]).
#[derive(Clone, Copy)]
struct Setup {
    atoms: usize,
    products: Products,
    fp32: bool,
    stacks: Option<usize>,
    tolerance: f64,
    highest: usize,
    stability: bool,
    inner_outer: bool,
}

impl Setup {
    /// Whether a batch makes fitted J/K passes: the fitted products, or
    /// the whole stacks' G(D^x).
    fn fitted(&self) -> bool {
        self.products == Products::Fitted || self.stacks.is_some()
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Solved>,
    responder: Slot<Responded>,
    producer: Slot<Vec<f64>>,
    stable: Slot<Floor>,
    outer: Slot<Outer>,
    screened: Slot<Screened>,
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
        // `[eri]` as the run that wrote the orbitals had it: its Schwarz
        // screen, a ring of two.
        let fp32 = s.response.is_some_and(|r| r.fp32);
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (s.schwarz, fp32, false),
            least(s),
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

/// The ring of the manager's passes, `[eri] ring`'s default.
const RING: usize = 2;

/// The `(device, pinned)` least of the ERI buffer the case's calls take,
/// as `hessian_response` and `mo_store` demand it of the `eri` step: the
/// derivative J/K run of a batch, its pass of response densities where it
/// makes fitted passes, the MO store and its products, the triangle, and
/// the stability check's pass where it runs.
fn least(s: &Shared) -> (usize, usize) {
    let Some(r) = s.response else {
        return (0, 0);
    };
    let (o, v) = (s.nocc, s.dims.n_ao - s.nocc);
    let mut calls = vec![EriManager::jk_derivative_least(&s.dims, &s.aux, o, r.atoms)];
    if r.fitted() {
        let k = 3 * r.atoms + columns(r.highest);
        calls.push(EriManager::jk_least(&s.dims, (Some(o), 1), (k, RING)));
    }
    if r.products != Products::Fitted {
        calls.push(EriManager::mo_store_least(&s.dims, (o, v)));
        calls.push(EriManager::mo_product_least((o, v)));
    }
    if r.products == Products::Triangle {
        calls.push(EriManager::orbital_hessian_least((o, v), RING));
    }
    if r.stability {
        // The check's passes, one density a column at one root.
        calls.push(EriManager::jk_least(&s.dims, (Some(o), 1), (1, RING)));
    }
    if r.inner_outer {
        calls.push(EriManager::kept_exchange_least(s.dims.n_aux, (o, v)));
    }
    calls
        .into_iter()
        .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// The probe's buffers and what the solve left.
struct Solved {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    /// A CCSD right-hand side's frozen-active block and `G(D^x) C_occ`.
    frozen: Option<(DeviceBuf<f64>, DeviceBuf<f64>)>,
    staging: Option<PinnedBuf<f64>>,
    /// The guard's `max |F C − S C ε|`.
    roothaan: f64,
    /// Each column's true residual, and the solutions on the host.
    residuals: Vec<f64>,
    u: Vec<f64>,
    sweeps: usize,
    /// The J/K passes the solve made.
    passes: usize,
    /// The smallest and the largest `ε_a − ε_i`.
    gaps: (f64, f64),
}

#[derive(Clone, Copy)]
struct Probe;

/// The probe's layouts: the system's at `k` columns, then b's staging.
fn layouts((n, o): (usize, usize), k: usize) -> (Layout, Layout, Cphf, Span<f64>) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let cphf = Cphf::new(&mut device, &mut pinned, (n, o), k);
    let staged = pinned.span((n - o) * o * k);
    (device, pinned, cphf, staged)
}

/// The right-hand side: a fixed vector of mixed sign, of norm 1.
fn right_hand_side(len: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..len)
        .map(|i| (3.1 + 1.618 * i as f64).sin() + 0.5 * (0.37 * i as f64).cos())
        .collect();
    let norm = b.iter().map(|e| e * e).sum::<f64>().sqrt();
    b.iter().map(|e| e / norm).collect()
}

/// `a b`, both `n × n` column-major.
fn product(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..n * n)
        .map(|at| {
            let (i, j) = (at % n, at / n);
            (0..n).map(|k| a[i + n * k] * b[k + n * j]).sum()
        })
        .collect()
}

/// `max |F C − S C ε|`, `F = H + G`, all `n × n` column-major.
fn roothaan(s: &Shared, g: &[f64]) -> f64 {
    let n = s.dims.n_ao;
    let f: Vec<f64> = s.h.iter().zip(g).map(|(h, g)| h + g).collect();
    let fc = product(n, &f, &s.c);
    let sc = product(n, &s.s, &s.c);
    (0..n * n)
        .map(|at| (fc[at] - sc[at] * s.eps[at / n]).abs())
        .fold(0.0, f64::max)
}

impl Step<Run> for Probe {
    const NAME: &'static str = "cphf probe";
    type Output = Solved;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Solved> {
        let (n, o, k) = (s.dims.n_ao, s.nocc, s.k);
        let vo = (n - o) * o;
        let (device, pinned, _, _) = layouts((n, o), k);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Solved {
            c: budget.device(0, n * n),
            d: budget.device(0, n * n),
            g: budget.device(0, n * n),
            b: budget.device(0, vo * k),
            x: budget.device(0, vo * k),
            frozen: (s.frozen.as_ref())
                .map(|(f, x)| (budget.device(0, x.len().max(*f)), budget.device(0, n * o))),
            staging: Some(budget.pinned(0, (n * n).max(vo * k))),
            roothaan: f64::NAN,
            residuals: vec![f64::NAN; k],
            u: Vec::new(),
            sweeps: 0,
            passes: 0,
            gaps: (f64::NAN, f64::NAN),
        })
    }

    fn compute(
        out: &mut Solved,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, o, k) = (s.dims.n_ao, s.nocc, s.k);
        let v = n - o;
        let manager = &view.read(EriS).manager;
        out.gaps = (s.eps[o] - s.eps[o - 1], s.eps[n - 1] - s.eps[0]);

        // The guard: G of the committed orbitals' density, one pass.
        let density: Vec<f64> = (0..n * n)
            .map(|at| {
                let (a, b) = (at % n, at / n);
                2.0 * (0..o).map(|i| s.c[a + n * i] * s.c[b + n * i]).sum::<f64>()
            })
            .collect();
        let mut staging = out.staging.take().expect("the staging is home");
        staging[..n * n].copy_from_slice(&s.c);
        staging = (held.gpu(0).stream()).upload(&mut out.c, staging)?.sync()?;
        staging[..n * n].copy_from_slice(&density);
        staging = (held.gpu(0).stream()).upload(&mut out.d, staging)?.sync()?;
        let (j_weight, k_weight) = ([1.0], [-0.5]);
        let mut sums = [JkSum {
            j: &j_weight,
            k: &k_weight,
            into: part_mut(&mut out.g, 0, n * n),
        }];
        let d = [Density::Dense(part(&out.d, 0, n * n))];
        manager.build_jk(&s.dims, &s.basis, held, (&d, false), &mut sums)?;
        staging = held.gpu(0).stream().download(staging, &out.g)?.sync()?;
        out.roothaan = roothaan(s, &staging[..n * n]);

        // The solve.
        let c_o = part(&out.c, 0, n * o);
        let c_v = part(&out.c, n * o, n * v);
        let (_, _, cphf, staged) = layouts((n, o), k);
        let mut staged = scratch.pinned(0, staged);
        staged.copy_from_slice(&s.b);
        let gpu = held.gpu(0);
        drop(gpu.stream().upload(&mut out.b, staged)?);
        let mut system = cphf.carve(scratch, gpu, &s.eps)?;
        let mut weights = vec![0.0; 2 * k * k];
        OrbitalHessian::weights(&mut weights, k);
        if let (Some((f, x)), Some((x_dev, c_g))) = (&s.frozen, &mut out.frozen) {
            // ℓ's two-electron part, `−2 C_virᵀ G(D^x) C_occ`, added to
            // ℓ³: the left factor `C_frz x` against C_occ, one J/K pass of
            // the system's, and two gemms, as the `ccsd_response` step
            // runs them over `fb_cc::ccsd::relaxation`'s (no fb-cc edge).
            let (f, act) = (*f, o - *f);
            // In range: water's n² fits i32.
            let (dn, d_o, d_v, d_f, d_a) = (n as i32, o as i32, v as i32, f as i32, act as i32);
            staging[..x.len()].copy_from_slice(x);
            staging = held.gpu(0).stream().upload(x_dev, staging)?.sync()?;
            let gpu = held.gpu(0);
            gpu.stream().zero(&mut system.left)?;
            let c_f = part(&out.c, 0, n * f);
            let mut left = part_mut(&mut system.left, n * f, n * act);
            gpu.gemm(
                OP_N, OP_N, dn, d_a, d_f, 1.0, &c_f, dn, &*x_dev, d_f, 0.0, &mut left, dn,
            )?;
            system.two_electron(held, (manager, &s.dims, &s.basis), (c_o, c_v, &weights), 1)?;
            let gpu = held.gpu(0);
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                d_o,
                dn,
                1.0,
                &system.sums[0],
                dn,
                &c_o,
                dn,
                0.0,
                c_g,
                dn,
            )?;
            gpu.gemm(
                OP_T, OP_N, d_v, d_o, dn, -2.0, &c_v, dn, &*c_g, dn, 1.0, &mut out.b, d_v,
            )?;
        }
        let passes = manager.passes();
        (out.sweeps, _) = system.solve(
            held,
            Self::NAME,
            (manager, &s.dims, &s.basis),
            (c_o, c_v, &weights),
            (&out.b, &mut part_mut(&mut out.x, 0, v * o * k)),
            (TOL, MAX_ITERATIONS, false),
            &mut out.residuals,
        )?;
        out.passes = manager.passes() - passes;
        staging = (held.gpu(0).stream()).download(staging, &out.x)?.sync()?;
        out.u = staging[..v * o * k].to_vec();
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

/// The checkout root's or this crate's test data.
fn data(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
}

/// A packed lower triangle `n (n + 1) / 2` as the full `n × n`.
fn unpack(n: usize, packed: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = packed[lower_index(p, r)];
            full[p + n * r] = v;
            full[r + n * p] = v;
        }
    }
    full
}

/// `name` under this crate's `tests/data`, of `shape`, or a panic naming
/// `regenerate`, the command that writes it again.
fn read(name: &str, shape: &[usize], regenerate: &str) -> Vec<f64> {
    let path = data(&format!("tests/data/{name}"));
    let mut out = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_into(&path, shape, &mut out)
        .unwrap_or_else(|e| panic!("{e}; write it again with {regenerate}"));
    out
}

/// A case: the geometry (under this crate's directory), the committed
/// orbitals' stem, the closed shell's occupied orbitals, the Schwarz
/// screen their run had, and the right-hand sides, `k` columns, from the
/// orbitals' count.
struct Case {
    xyz: String,
    stem: String,
    nocc: usize,
    schwarz: f64,
    /// A CCSD right-hand side's frozen orbitals, its x read from
    /// `<stem>_fc<frozen>_ccsd_x.npy`.
    frozen: Option<usize>,
    b: Box<dyn Fn(usize, usize) -> (Vec<f64>, usize)>,
}

/// The bus over the case in cc-pVDZ / cc-pVDZ-JKFIT on GPU 0, with the
/// committed orbitals.
fn bus(case: &Case, response: Option<Setup>) -> Arc<Run> {
    let m = fb_io::xyz::read_xyz(&data(&case.xyz), 0, 1).unwrap();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let metric = unpack(q, &fb_integrals_host::df_metric::metric(&aux));
    let charges = fb_integrals_host::v_potential_en::point_charges(&m);
    let t = fb_integrals_host::t_kinetic::kinetic(&basis);
    let v = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let h = unpack(n, &t.iter().zip(&v).map(|(t, v)| t + v).collect::<Vec<_>>());
    let s = unpack(n, &fb_integrals_host::s_overlap::overlap(&basis));
    let c = read(&format!("{}_c.npy", case.stem), &[n, n], REGENERATE);
    let eps = read(&format!("{}_epsilon.npy", case.stem), &[n], REGENERATE);
    let (b, k) = (case.b)(n, m.atoms().len());
    let frozen = case.frozen.map(|f| {
        let name = format!("{}_fc{f}_ccsd_x.npy", case.stem);
        (f, read(&name, &[f, case.nocc - f], REGENERATE))
    });
    let mut metric_first = vec![0.0; metric_first_len(&aux)];
    metric_first_into(&aux, &mut metric_first);
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            c,
            eps,
            nocc: case.nocc,
            schwarz: case.schwarz,
            b,
            k,
            frozen,
            h,
            s,
            molecule: m,
            metric_first,
            pool: HostPool::new(4).unwrap(),
            response,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        responder: Slot::new(),
        producer: Slot::new(),
        stable: Slot::new(),
        outer: Slot::new(),
        screened: Slot::new(),
    })
}

/// One right-hand side of norm 1 on water, from zero, through the
/// shared system with no `hessian_response` step in the graph: the
/// true residual `‖M x − b‖` within the tolerance asked for, 1e-10,
/// plus the recurrence's drift and the final product's rounding (the
/// module's bar), in at least one sweep, each sweep's product and the
/// true residual's one J/K pass. Catches a system only
/// `hessian_response` can drive: scratch its layout does not declare,
/// a diagonal it does not upload, a product that is not one `build_jk`.
/// The committed orbitals are first held to the tree (the module's
/// guard). Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_right_hand_side_on_water_solves_with_no_hessian_response() {
    let case = Case {
        xyz: "../../tests/data/h2o.xyz".into(),
        stem: "cphf_h2o".into(),
        nocc: 5,
        // `[eri]` at its defaults.
        schwarz: 1e-12,
        frozen: None,
        b: Box::new(|n, _| (right_hand_side((n - 5) * 5), 1)),
    };
    let plan = solved(&case, "water");
    let out = plan.output(Probe);
    let n = plan.bus().shared().dims.n_ao;
    let vo = (n - case.nocc) * case.nocc;
    let bar = TOL + vo as f64 * f64::EPSILON * KAPPA;
    println!(
        "water: {vo} unknowns, gaps {:.3} to {:.3} hartree, {} sweeps, {} J/K passes, true \
         |M x - b| {:.3e} against {bar:.3e}",
        out.gaps.0, out.gaps.1, out.sweeps, out.passes, out.residuals[0]
    );
    assert!(out.gaps.1 / out.gaps.0 <= KAPPA, "the bar's κ holds");
    assert!(out.sweeps >= 1, "a right-hand side of norm 1 takes a sweep");
    let residual = out.residuals[0];
    assert!(residual <= bar, "true |M x - b| {residual:e}");
    assert_eq!(
        out.passes,
        out.sweeps + 1,
        "one J/K pass a sweep, and one for the true residual"
    );
}

/// The case's plan, built, budgeted and run, its committed orbitals held
/// to the tree first (the module's guard), `what` naming it.
fn solved(case: &Case, what: &str) -> fb_core_gpu::flow::Plan<Run> {
    fb_recipes::check_library().unwrap();
    let _card = fb_core_gpu::device::hold_the_card();
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus(case, None)).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).expect("the probe's solve runs");
    let roothaan = plan.output(Probe).roothaan;
    println!(
        "{what}: max |F C - S C eps| {roothaan:.3e} at the committed orbitals against \
         {ROOTHAAN_BAR:.0e}"
    );
    assert!(
        roothaan <= ROOTHAAN_BAR,
        "the committed orbitals are stale against the tree: max |F C - S C eps| {roothaan:e}; \
         write them again with {REGENERATE}"
    );
    plan
}

/// The command that writes the CPHF's references again.
const RESPONSE: &str = "OMP_NUM_THREADS=6 uv run --frozen --group tools python \
     scf/gpu/tests/data/hessian_response_reference.py";

/// The skew molecule `m` (`h2o`, `h2co`) of `nocc` occupied orbitals:
/// every nuclear coordinate's B^x at the committed orbitals solved as one
/// block, U against PySCF's within [`U_BAR`], each orbital's sign aligned
/// to PySCF's (the module's second case).
fn against_pyscf(m: &'static str, nocc: usize) {
    let case = Case {
        xyz: format!("tests/data/{m}_skew_ccpvdz.xyz"),
        stem: format!("{m}_skew_ccpvdz"),
        nocc,
        // Unscreened, as the run directory's SCF.
        schwarz: 0.0,
        frozen: None,
        b: Box::new(move |n, n_atom| {
            let shape = [(n - nocc) * nocc, 3 * n_atom];
            let b = read(&format!("hessian_response_{m}_b.npy"), &shape, RESPONSE);
            (b, 3 * n_atom)
        }),
    };
    let plan = solved(&case, m);
    let out = plan.output(Probe);
    let s = plan.bus().shared();
    let (n, o, x) = (s.dims.n_ao, nocc, s.k);
    let v = n - o;
    let u_ref = read(
        &format!("hessian_response_{m}_u.npy"),
        &[v * o, x],
        RESPONSE,
    );
    let c_ref = read(&format!("hessian_response_{m}_c.npy"), &[n, n], RESPONSE);
    // Each orbital's sign, against PySCF's.
    let sign: Vec<f64> = (0..n)
        .map(|p| {
            let dot: f64 = (0..n).map(|r| s.c[r + n * p] * c_ref[r + n * p]).sum();
            dot.signum()
        })
        .collect();
    let mut u_err = 0.0_f64;
    for col in 0..x {
        for i in 0..o {
            for a in 0..v {
                let at = a + v * i + v * o * col;
                let aligned = sign[o + a] * sign[i] * out.u[at];
                u_err = u_err.max((aligned - u_ref[at]).abs());
            }
        }
    }
    let worst = out.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    println!(
        "{m}: {x} columns, {} sweeps, {} J/K passes, largest true |M x - b| {worst:.1e}; \
         |U - U_pyscf| {u_err:.1e}",
        out.sweeps, out.passes
    );
    assert!(u_err <= U_BAR, "{m}: U off by {u_err:e}");
}

/// The skew water's U^x against PySCF's: nine coordinates, one block.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_cphf_solutions_match_pyscf() {
    against_pyscf("h2o", 5);
}

/// The skew formaldehyde's U^x against PySCF's: two heavy atoms, twelve
/// coordinates, one block.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehydes_cphf_solutions_match_pyscf() {
    against_pyscf("h2co", 8);
}

/// The command that writes `ccsd_response.json` again.
const CCSD_RESPONSE: &str = "OMP_NUM_THREADS=12 uv run --frozen --group tools python \
     scf/gpu/tests/data/ccsd_response_reference.py";

/// The CCSD z's bar against the dense relaxation, in the AO basis: the
/// unrelaxed density's (`docs/ccsd_gradient.md`, "The bars").
const CCSD_Z_BAR: f64 = 1e-8;

/// The water of fb-steps' run directory `h2o_ccpvdz` in cc-pVDZ /
/// cc-pVDZ-JKFIT, oxygen's 1s frozen: the DF-CCSD gradient's Z-vector,
/// `M z = ℓ` one column from zero at the system's tolerance, 1e-10, over
/// the committed orbitals (`orbitals_reference.py`'s `h2o_ccpvdz` row),
/// ℓ the committed ℓ³ plus ℓ's two-electron part from the committed x
/// (the row's `ccsd_density` arrays, the chain's own), and z's block in
/// the AO basis, `C_vir z C_occᵀ + C_occ zᵀ C_virᵀ`, against
/// `ccsd_response.json`'s, `ccsd_gradient_dense.py`'s equations by a dense
/// solve, within 1e-8 in the largest element: ℓ is linear in `F^g`, which
/// is in D and Γ3, the unrelaxed density's bar, and M is the SCF's
/// well-conditioned orbital Hessian, the solve's 1e-10 under it. Moved
/// from fb-steps' `ccsd_response_device` under its name there, z's part
/// of it (W4, #3783); D_rel and W are fb-mp2's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_the_dense_relaxation() {
    let (nocc, frozen) = (5, 1);
    let case = Case {
        xyz: "tests/data/h2o_ccpvdz.xyz".into(),
        stem: "h2o_ccpvdz".into(),
        nocc,
        // Unscreened, as the run directory's SCF.
        schwarz: 0.0,
        frozen: Some(frozen),
        b: Box::new(move |n, _| {
            let name = format!("h2o_ccpvdz_fc{frozen}_ccsd_rhs.npy");
            (read(&name, &[n - nocc, nocc], REGENERATE), 1)
        }),
    };
    let plan = solved(&case, "the CCSD water");
    let out = plan.output(Probe);
    let s = plan.bus().shared();
    let (n, o) = (s.dims.n_ao, nocc);
    let v = n - o;
    let mut zz = vec![0.0; n * n];
    for i in 0..o {
        for a in 0..v {
            zz[(o + a) * n + i] = out.u[a + v * i];
            zz[i * n + o + a] = out.u[a + v * i];
        }
    }
    // `C X Cᵀ`, row-major, X symmetric, C column-major.
    let cx: Vec<f64> = (0..n * n)
        .map(|at| {
            let (mu, q) = (at / n, at % n);
            (0..n).map(|r| s.c[mu + n * r] * zz[r * n + q]).sum()
        })
        .collect();
    let found: Vec<f64> = (0..n * n)
        .map(|at| {
            let (mu, nu) = (at / n, at % n);
            (0..n).map(|q| cx[mu * n + q] * s.c[nu + n * q]).sum()
        })
        .collect();
    let text = std::fs::read_to_string(data("tests/data/ccsd_response.json"))
        .unwrap_or_else(|e| panic!("{e}; write it again with {CCSD_RESPONSE}"));
    let all: serde_json::Value = serde_json::from_str(&text).unwrap();
    let reference = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz_fc")
        .expect("the frozen-core water");
    assert_eq!(reference["frozen"].as_u64(), Some(frozen as u64));
    let want: Vec<f64> = (reference["z"].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let miss = max_abs_difference(&found, &want);
    println!(
        "the CCSD water: {} sweeps, true |M z - l| {:.1e}; max |dz_AO| {miss:.1e} from the dense \
         relaxation",
        out.sweeps, out.residuals[0]
    );
    assert!(miss <= CCSD_Z_BAR, "z {miss:e}");
}

/// What the response part's probe left on the host: the heap's stacks
/// (`ResponseHeap`'s), H_resp, and the solve's record.
struct Responded {
    c: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    weights: Vec<f64>,
    s_po: Vec<f64>,
    f_po: Vec<f64>,
    g_po: Vec<f64>,
    b: Vec<f64>,
    u: Vec<f64>,
    stationary: Vec<f64>,
    residuals: Vec<f64>,
    moment_response: Vec<f64>,
    polarizability: [f64; DIPOLE * DIPOLE],
    whole: [Vec<f64>; 3],
    frozen_active: Vec<f64>,
    field: [Vec<f64>; 3],
    first_order: [Vec<f64>; 2],
    /// The MO store's blocks, its chunk and the triangle, where the
    /// products take them.
    mo: [Vec<f64>; 4],
    triangle: Vec<f64>,
    sweeps: usize,
    fp32_sweeps: usize,
    passes: usize,
}

#[derive(Clone, Copy)]
struct Responder;

/// The response part's layout at the case's setup.
fn spans(s: &Shared, r: &Setup) -> ResponseSpans {
    let n_atom = s.molecule.atoms().len();
    ResponseSpans::new(
        &s.dims,
        (n_atom, s.nocc),
        (r.atoms, 3 * r.atoms, r.highest),
        r.fitted(),
    )
}

impl Step<Run> for Responder {
    const NAME: &'static str = "hessian_response probe";
    type Output = Responded;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Responded> {
        &bus.responder
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Responded> {
        let r = s.response.expect("a response case");
        let (n, o) = (s.dims.n_ao, s.nocc);
        let (vo, x, m) = (
            (n - o) * o,
            3 * s.molecule.atoms().len(),
            columns(r.highest),
        );
        let layout = spans(s, &r);
        budget.scratch(0, Kind::Device, layout.device_bytes());
        budget.scratch(0, Kind::Pinned, layout.pinned_bytes());
        lock_eri_and_every_gpu(budget);
        let (whole, nf) = r.stacks.map_or((0, 0), |nf| (n * n * x, nf));
        let mo = if r.products == Products::Fitted {
            [0; 4]
        } else {
            EriManager::mo_store_lens(s.dims.n_aux, (o, n - o)).unwrap()
        };
        let triangle = if r.products == Products::Triangle {
            vo * (vo + 1) / 2
        } else {
            0
        };
        let k = 3 * r.atoms + m;
        Ok(Responded {
            c: budget.device(0, n * n),
            staging: Some(budget.pinned(0, n * n)),
            weights: vec![0.0; 2 * k * k],
            s_po: vec![f64::NAN; n * o * x],
            f_po: vec![f64::NAN; n * o * x],
            g_po: vec![f64::NAN; n * o * x],
            b: vec![f64::NAN; vo * x],
            u: vec![f64::NAN; vo * x],
            stationary: vec![f64::NAN; vo * x],
            residuals: vec![f64::NAN; x + m],
            moment_response: vec![f64::NAN; m * x],
            polarizability: [f64::NAN; DIPOLE * DIPOLE],
            whole: std::array::from_fn(|_| vec![f64::NAN; whole]),
            frozen_active: vec![f64::NAN; nf * o.saturating_sub(nf) * x],
            field: std::array::from_fn(|_| vec![f64::NAN; whole.min(n * n * DIPOLE)]),
            first_order: [Vec::new(), Vec::new()],
            mo: mo.map(|len| vec![f64::NAN; len]),
            triangle: vec![f64::NAN; triangle],
            sweeps: 0,
            fp32_sweeps: 0,
            passes: 0,
        })
    }

    fn compute(
        out: &mut Responded,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = s.response.expect("a response case");
        let (n, o) = (s.dims.n_ao, s.nocc);
        let n_atom = s.molecule.atoms().len();
        let manager = &view.read(EriS).manager;
        let side = streams
            .gpus()
            .iter()
            .find(|g| g.gpu() == 0)
            .and_then(|g| g.streams().first())
            .expect("the probe's stream on gpu0");
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.c);
        staging = (held.gpu(0).stream()).upload(&mut out.c, staging)?.sync()?;
        out.staging = Some(staging);
        let c = part(&out.c, 0, n * n);
        OrbitalHessian::weights(&mut out.weights, 3 * r.atoms + columns(r.highest));
        let mut t = spans(s, &r).carve(
            scratch,
            held.gpu(0),
            &s.eps,
            (&s.aux, &s.metric_first, &s.pool),
        )?;
        let [s_whole, f_whole, g_whole] = &mut out.whole;
        let [s_first, f_first] = &mut out.first_order;
        t.stacks(
            held,
            side,
            (manager, &s.dims, scratch),
            (&s.basis, &s.aux, &s.pool),
            FirstDerivatives::Built(&s.molecule),
            (c, n_atom),
            (&mut out.s_po, &mut out.f_po),
            [
                [&mut *s_whole, &mut *f_whole],
                [&mut *s_first, &mut *f_first],
            ],
            |_| {},
        )?;
        t.moments(
            held,
            side,
            (&s.basis, &s.pool),
            (c, [0.0; 3]),
            &mut out.field[1],
        )?;
        let [oo, vo, vv, chunk] = &mut out.mo;
        if r.products != Products::Fitted {
            manager.mo_store(
                (&s.dims, &s.basis),
                held,
                (c, o, n - o),
                chunk,
                (oo, vo, vv),
            )?;
        }
        if r.products == Products::Triangle {
            manager.orbital_hessian(&s.dims, held, (o, n - o), (oo, vo, vv), &mut out.triangle)?;
        }
        let product = match r.products {
            Products::Fitted => Product::Fitted,
            Products::Store => Product::MoStore((oo, vo, vv)),
            Products::Triangle => Product::Triangle(&out.triangle),
        };
        let blocks = (r.products != Products::Fitted).then_some((&oo[..], &vo[..]));
        let passes = manager.passes();
        let heap = ResponseHeap {
            s_po: &mut out.s_po,
            f_po: &mut out.f_po,
            g_po: &mut out.g_po,
            b: &mut out.b,
            u: &mut out.u,
            stationary: &mut out.stationary,
            residuals: &mut out.residuals,
            moment_response: &mut out.moment_response,
            polarizability: &mut out.polarizability,
            whole: [s_whole, f_whole, g_whole].map(|w| &mut w[..]),
            frozen_active: &mut out.frozen_active,
            field: out.field.each_mut().map(|f| &mut f[..]),
            first_order: [s_first, f_first].map(|f| &mut f[..]),
        };
        (out.sweeps, out.fp32_sweeps, _) = t.solve(
            held,
            side,
            (manager, &s.dims, &s.basis),
            product,
            blocks,
            (c, &s.eps, &out.weights),
            (n_atom, r.stacks.unwrap_or(0)),
            (Self::NAME, (r.tolerance, MAX_ITERATIONS, r.fp32)),
            heap,
            |_, _, _| {},
        )?;
        out.passes = manager.passes() - passes;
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

/// The closing products, the SCF's own step's body, over the responder's
/// stacks: H_resp, `3 n_atom × 3 n_atom`, on gpu0 in scratch of its own at
/// the responder's batch.
#[derive(Clone, Copy)]
struct Producer;

/// The closing products' layout at the case's setup.
fn product_spans(s: &Shared, r: &Setup) -> ProductSpans {
    let n_atom = s.molecule.atoms().len();
    ProductSpans::new((s.dims.n_ao, s.nocc), (n_atom, r.atoms))
}

impl Step<Run> for Producer {
    const NAME: &'static str = "response_hessian probe";
    type Output = Vec<f64>;
    type Reads = (Responder,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Vec<f64>> {
        &bus.producer
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Vec<f64>> {
        let r = s.response.expect("a response case");
        let layout = product_spans(s, &r);
        budget.scratch(0, Kind::Device, layout.device_bytes());
        budget.scratch(0, Kind::Pinned, layout.pinned_bytes());
        budget.locks([LockId::Gpu(0)]);
        let x = 3 * s.molecule.atoms().len();
        Ok(vec![f64::NAN; x * x])
    }

    fn compute(
        out: &mut Vec<f64>,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = s.response.expect("a response case");
        let stacks = view.read(Responder);
        let side = streams
            .gpus()
            .iter()
            .find(|g| g.gpu() == 0)
            .and_then(|g| g.streams().first())
            .expect("the probe's stream on gpu0");
        product_spans(s, &r).run(
            (held, side, scratch),
            &s.eps,
            (&stacks.s_po, &stacks.f_po, &stacks.g_po),
            (&stacks.u, &stacks.stationary),
            out,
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

/// The singlet's lowest eigenvalue of M and its Davidson residual, from
/// the stability check over the responder's orbitals, and the check's
/// J/K weights.
struct Floor {
    eigenvalue: [f64; 1],
    residual: [f64; 1],
    weights: [f64; 2],
}

/// The SCF's stability check, the `stability` step's body
/// (`fb_scf::stability`), at `[scf.stability]`'s defaults: the singlet,
/// one root, a residual of 1e-5, a pass of one density.
#[derive(Clone, Copy)]
struct Stable;

/// The check's options, `[scf.stability]`'s defaults.
const STABILITY: stability::Options = stability::Options {
    roots: 1,
    tolerance: 1e-5,
    max_iterations: 100,
};

/// The check's layout on the case's closed shell, one root and a pass of
/// one density; `lwork` syevd's work at a subspace past 64, which water's
/// 24 never asks.
fn stability_layout(
    s: &Shared,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<stability::Layout> {
    let (n, o) = (s.dims.n_ao, s.nocc);
    stability::layout((n, o, o), (true, false), STABILITY.roots, 1, lwork)
}

impl Step<Run> for Stable {
    const NAME: &'static str = "stability probe";
    type Output = Floor;
    type Reads = (EriS, Responder);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Floor> {
        &bus.stable
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Floor> {
        let layout = stability_layout(s, |k| {
            Err(Error::unsupported(format!(
                "the probe's budget queries no syevd work, asked at a subspace of {k}"
            )))
        })?;
        budget.scratch(0, Kind::Device, layout.device.bytes());
        budget.scratch(0, Kind::Pinned, layout.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Floor {
            eigenvalue: [f64::NAN],
            residual: [f64::NAN],
            weights: [0.0; 2],
        })
    }

    fn compute(
        out: &mut Floor,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, o) = (s.dims.n_ao, s.nocc);
        let manager = &view.read(EriS).manager;
        let c = &view.read(Responder).c;
        let carved = stability_layout(s, |k| held.gpu(0).syevd_lwork(k))?.carve(scratch);
        stability::check(
            held,
            (manager, &s.dims, &s.basis),
            (n, o, o),
            (&s.eps, c, None::<&DeviceBuf<f64>>),
            carved,
            &mut out.weights,
            &STABILITY,
            (Some((&mut out.eigenvalue, &mut out.residual)), None),
        )?;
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

/// H_resp against PySCF's, hartree/bohr².
const H_BAR: f64 = 1e-7;
/// H_resp's asymmetry, of its largest element.
const SYMMETRY_BAR: f64 = 1e-13;
/// Another batch width or another product against the plain run, of max
/// |H|.
const BATCH_BAR: f64 = 1e-10;
/// The first-order Brillouin condition's norm a coordinate, and a true
/// residual under fp32 early sweeps: ten times [`TOL`], the tolerance the
/// CPHF stops at.
const BRILLOUIN_BAR: f64 = 1e-9;

/// The skew molecule `m` (`h2o`, `h2co`) of `nocc` occupied orbitals at
/// the committed orbitals: the response part's four phases at `setup`,
/// and the stability check where it asks one, built, budgeted and run,
/// the orbitals held to the tree first.
fn responded(m: &str, nocc: usize, setup: Setup) -> fb_core_gpu::flow::Plan<Run> {
    fb_recipes::check_library().unwrap();
    let _card = fb_core_gpu::device::hold_the_card();
    let case = Case {
        xyz: format!("tests/data/{m}_skew_ccpvdz.xyz"),
        stem: format!("{m}_skew_ccpvdz"),
        nocc,
        // Unscreened, as the run directory's SCF.
        schwarz: 0.0,
        frozen: None,
        b: Box::new(|_, _| (Vec::new(), 1)),
    };
    let mut dag = Dag::new();
    dag.add(EriS).add(Responder).add(Producer);
    if setup.stability {
        dag.add(Stable);
    }
    if setup.inner_outer {
        dag.add(InnerOuter);
    }
    let plan = dag.build(bus(&case, Some(setup))).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor)
        .expect("the response part's phases run");
    plan
}

/// The atoms of the skew molecule `m`.
fn atoms(m: &str) -> usize {
    match m {
        "h2o" => 3,
        _ => 4,
    }
}

/// `plan`'s H_resp against PySCF's (`hessian_response_<m>_response.npy`)
/// within [`H_BAR`], and its asymmetry within [`SYMMETRY_BAR`] of its
/// largest element.
fn h_against_pyscf(what: &str, m: &str, plan: &fb_core_gpu::flow::Plan<Run>) {
    let x = 3 * atoms(m);
    let (out, response) = (plan.output(Responder), plan.output(Producer));
    let h_ref = read(
        &format!("hessian_response_{m}_response.npy"),
        &[x, x],
        RESPONSE,
    );
    let h_err = max_abs_difference(&response, &h_ref);
    let largest = max_abs(&response);
    let asymmetry = (0..x)
        .flat_map(|r| (0..x).map(move |c| (r, c)))
        .map(|(r, c)| (response[r * x + c] - response[c * x + r]).abs())
        .fold(0.0, f64::max);
    println!(
        "{what}: {} sweeps ({} fp32), {} J/K passes; |H - H_pyscf| {h_err:.1e} of max \
         {largest:.3}, asymmetry {asymmetry:.1e}",
        out.sweeps, out.fp32_sweeps, out.passes
    );
    assert!(h_err <= H_BAR, "{what}: H_resp off by {h_err:e}");
    assert!(
        asymmetry <= SYMMETRY_BAR * largest,
        "{what}: asymmetry {asymmetry:e}"
    );
}

/// `out`'s U against PySCF's within [`U_BAR`], each orbital's sign
/// aligned to PySCF's, at the committed orbitals `c`.
fn u_against_pyscf(what: &str, m: &str, (n, o): (usize, usize), c: &[f64], out: &Responded) {
    let (v, x) = (n - o, 3 * atoms(m));
    let u_ref = read(
        &format!("hessian_response_{m}_u.npy"),
        &[v * o, x],
        RESPONSE,
    );
    let c_ref = read(&format!("hessian_response_{m}_c.npy"), &[n, n], RESPONSE);
    let sign: Vec<f64> = (0..n)
        .map(|p| {
            let dot: f64 = (0..n).map(|r| c[r + n * p] * c_ref[r + n * p]).sum();
            dot.signum()
        })
        .collect();
    let mut u_err = 0.0_f64;
    for col in 0..x {
        for i in 0..o {
            for a in 0..v {
                let at = a + v * i + v * o * col;
                let aligned = sign[o + a] * sign[i] * out.u[at];
                u_err = u_err.max((aligned - u_ref[at]).abs());
            }
        }
    }
    println!("{what}: |U - U_pyscf| {u_err:.1e}");
    assert!(u_err <= U_BAR, "{what}: U off by {u_err:e}");
}

/// The largest absolute element.
fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The largest absolute elementwise difference.
fn max_abs_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
}

/// One batch of every atom, the products the MO store's.
fn plain(m: &str) -> Setup {
    Setup {
        atoms: atoms(m),
        products: Products::Store,
        fp32: false,
        stacks: None,
        tolerance: TOL,
        highest: 1,
        stability: false,
        inner_outer: false,
    }
}

/// The skew formaldehyde's H_resp against PySCF's, at the committed
/// orbitals: two heavy atoms, twelve coordinates, one batch, the MO
/// store's products, so no J/K pass.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehydes_response_matches_pyscf() {
    let plan = responded("h2co", 8, plain("h2co"));
    let out = plan.output(Responder);
    h_against_pyscf("h2co", "h2co", &plan);
    assert_eq!(out.passes, 0, "the products are the MO store's");
}

/// The skew water: H_resp against PySCF's at one batch; then one atom a
/// batch, and the fitted passes (`[scf.response] mo_store_product =
/// false`), each against the plain run within [`BATCH_BAR`] of max |H|:
/// the batches and the products change only the solver's path, which
/// stops within the tolerance, so they differ by the tolerance through B.
/// On the fitted passes, with one batch, one J/K pass for G(D_S^x), one a
/// sweep and one for the true residuals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_matches_pyscf_and_one_atom_a_batch() {
    let plan = responded("h2o", 5, plain("h2o"));
    let plain_out = plan.output(Responder);
    h_against_pyscf("h2o", "h2o", &plan);
    assert_eq!(plain_out.passes, 0, "the products are the MO store's");
    let plain_h = plan.output(Producer);
    let largest = max_abs(&plain_h);
    let one = responded(
        "h2o",
        5,
        Setup {
            atoms: 1,
            ..plain("h2o")
        },
    );
    let off = max_abs_difference(&one.output(Producer), &plain_h);
    println!("h2o at one atom a batch: |H - H_plain| {off:.1e}");
    assert!(
        off <= BATCH_BAR * largest,
        "one atom a batch off by {off:e}"
    );
    let fitted = responded(
        "h2o",
        5,
        Setup {
            products: Products::Fitted,
            ..plain("h2o")
        },
    );
    let off = max_abs_difference(&fitted.output(Producer), &plain_h);
    let fitted = fitted.output(Responder);
    println!(
        "h2o on the fitted passes: {} sweeps, {} passes; |H - H_store| {off:.1e}",
        fitted.sweeps, fitted.passes
    );
    assert_eq!(
        fitted.passes,
        fitted.sweeps + 2,
        "one pass for G, one a sweep, one for the residuals"
    );
    assert!(
        off <= BATCH_BAR * largest,
        "the fitted passes off by {off:e}"
    );
}

/// The skew water with `[eri] fp32_copy`, on the fitted passes, on the MO
/// store's products and on the explicit orbital Hessian's: the CPHF's
/// early sweeps' products are fp32, then the solve restarts from U with
/// one fp64 product and finishes in fp64 (`docs/hessian.md`, "The
/// solver"), so U and H_resp keep PySCF's bars, [`U_BAR`] and [`H_BAR`],
/// and each column's true residual, an fp64 product's, is within
/// [`BRILLOUIN_BAR`], ten times the tolerance. The check of
/// `docs/rules/scf.md`'s row for the Hessian's fp32 sweeps.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_with_fp32_early_sweeps_matches_pyscf() {
    for products in [Products::Fitted, Products::Store, Products::Triangle] {
        let plan = responded(
            "h2o",
            5,
            Setup {
                products,
                fp32: true,
                ..plain("h2o")
            },
        );
        let out = plan.output(Responder);
        let s = plan.bus().shared();
        let what = format!("h2o with fp32 early sweeps, {products:?}");
        let largest = max_abs(&out.residuals);
        println!("{what}: largest true residual {largest:.1e}");
        assert!(out.fp32_sweeps >= 1, "{what}: the first sweeps are fp32");
        assert!(
            largest <= BRILLOUIN_BAR,
            "{what}: a true residual of {largest:e}"
        );
        u_against_pyscf(&what, "h2o", (s.dims.n_ao, s.nocc), &s.c, &out);
        h_against_pyscf(&what, "h2o", &plan);
    }
}

/// The skew water keeping the whole stacks, as the DF-MP2 Hessian's
/// request does, its oxygen's 1s frozen: S^x's and F^(x)'s `(p, o)`
/// blocks against the `C_o` stacks S_po and F_po within `n_ao ε` of the
/// stack's largest element, the same sums carried one gemm further;
/// G(D^x) symmetric at that bar, the MO block of a symmetric AO matrix.
/// The first-order Brillouin condition on every coordinate, `‖F^(x)_ai +
/// G(D^x)_ai − ε_i S^x_ai + (ε_a − ε_i) U^x_ai‖ ≤ 1e-9`: it is minus the
/// CPHF's true residual, which the solve stops at [`TOL`] up to the
/// recurrence's drift, so the bar is ten times it. U's frozen-active
/// block against the formula of `docs/mp2_hessian.md`, "The first-order
/// response", from the stacks, within `n_ao ε` of its largest element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_whole_stacks_keep_the_blocks_and_the_brillouin_condition() {
    let nf = 1;
    let plan = responded(
        "h2o",
        5,
        Setup {
            stacks: Some(nf),
            ..plain("h2o")
        },
    );
    let out = plan.output(Responder);
    let sh = plan.bus().shared();
    let (n, o, x) = (sh.dims.n_ao, sh.nocc, 3 * atoms("h2o"));
    let (v, n2, eps) = (n - o, n * n, &sh.eps);
    let [s, f, g] = &out.whole;
    let bar = |stack: &[f64]| n as f64 * f64::EPSILON * max_abs(stack);

    // The (p, o) blocks against the C_o stacks.
    for (what, whole, po) in [("S^x", s, &out.s_po), ("F^(x)", f, &out.f_po)] {
        let off = (0..x)
            .flat_map(|c| (0..n * o).map(move |e| (c, e)))
            .map(|(c, e)| (whole[c * n2 + e] - po[c * n * o + e]).abs())
            .fold(0.0, f64::max);
        println!(
            "{what}: (p, o) block off the C_o stack by {off:.1e} (bar {:.1e})",
            bar(whole)
        );
        assert!(off <= bar(whole), "{what}'s (p, o) block off by {off:e}");
    }
    let asymmetry = (0..x)
        .flat_map(|c| (0..n).flat_map(move |p| (0..n).map(move |q| (c, p, q))))
        .map(|(c, p, q)| (g[c * n2 + p + n * q] - g[c * n2 + q + n * p]).abs())
        .fold(0.0, f64::max);
    println!("G(D^x): asymmetry {asymmetry:.1e} (bar {:.1e})", bar(g));
    assert!(asymmetry <= bar(g), "G(D^x) asymmetric by {asymmetry:e}");

    // F̃^x's virtual-occupied block, F_ai + G_ai − ε_i S_ai + (ε_a − ε_i) U_ai.
    let mut worst = 0.0_f64;
    for c in 0..x {
        let norm = (0..o)
            .flat_map(|i| (0..v).map(move |a| (i, a)))
            .map(|(i, a)| {
                let at = c * n2 + (o + a) + n * i;
                let b = f[at] + g[at] - eps[i] * s[at]
                    + (eps[o + a] - eps[i]) * out.u[a + v * i + v * o * c];
                b * b
            })
            .sum::<f64>()
            .sqrt();
        worst = worst.max(norm);
    }
    println!(
        "the first-order Brillouin condition: largest norm {worst:.1e} (bar {BRILLOUIN_BAR:e})"
    );
    assert!(worst <= BRILLOUIN_BAR, "Brillouin off by {worst:e}");

    // U's frozen-active block against its formula.
    let found = &out.frozen_active;
    assert_eq!(found.len(), nf * (o - nf) * x);
    let mut want = vec![0.0; found.len()];
    for c in 0..x {
        for j in nf..o {
            for k in 0..nf {
                let at = c * n2 + k + n * j;
                want[k + nf * (j - nf) + nf * (o - nf) * c] =
                    (f[at] + g[at] - eps[j] * s[at]) / (eps[j] - eps[k]);
            }
        }
    }
    let off = max_abs_difference(found, &want);
    let largest = max_abs(&want);
    println!("U's frozen-active block: off by {off:.1e} of max {largest:.2e}");
    assert!(
        off <= n as f64 * f64::EPSILON * largest,
        "the frozen-active block off by {off:e}"
    );
}

/// `[scf.response] tolerance`'s default, fb-steps' (`docs/hessian.md`,
/// "The bars"): the one a Hessian alone asks.
const DEFAULT_TOLERANCE: f64 = 1e-6;

/// What a response calculation of the skew water left for the CPHF's
/// default against a tight solve: H_resp, the dipole derivative, the
/// largest coordinate residual and the dipole's columns' largest, the
/// sweeps, and the singlet's floor under λ_min(M), the stability check's
/// lowest eigenvalue less its residual, where it ran. And what the bar's
/// rounding reads: `√(n_aux n_ao²)`, the length of the J/K pass's sums
/// behind each element of `M U`; `n_vir n_occ`, a column's; the largest
/// `‖U^x‖`; the largest `ε_a − ε_i`, M's diagonal, which estimates
/// `‖M‖`; and the largest `‖M_e,vo‖` of the dipole's components.
struct Pair {
    tolerance: f64,
    response: Vec<f64>,
    dipole: Vec<f64>,
    residual: f64,
    dipole_residual: f64,
    sweeps: usize,
    floor: Option<f64>,
    sums: f64,
    vo: f64,
    u: f64,
    lambda_max: f64,
    mu: f64,
}

/// The skew water's response part at `tolerance` on the explicit orbital
/// Hessian's products (`[scf]` with `[hessian]` takes them where the
/// triangle fits the host cap, as it does for this water), the
/// stability check after it when `stability`; its dipole derivative
/// composed on the host from the response's `d^x` and the committed
/// orbitals by [`fb_integrals_host::df_hessian::moment_derivative`], as
/// the `hessian` step forms it, about the xyz frame's origin.
fn pair(tolerance: f64, stability: bool) -> Pair {
    let plan = responded(
        "h2o",
        5,
        Setup {
            products: Products::Triangle,
            tolerance,
            stability,
            ..plain("h2o")
        },
    );
    let s = plan.bus().shared();
    let out = plan.output(Responder);
    let (n, o, x) = (s.dims.n_ao, s.nocc, 3 * atoms("h2o"));
    let (vo, n2) = ((n - o) * o, n * n);
    let c = &s.c;
    let dipole = moment_derivatives(&plan, 1).remove(0);
    let mut moments = vec![0.0; 3 * n2];
    // ‖M_e,vo‖ = ‖C_vᵀ M_e C_o‖_F, the largest of the three components.
    fb_integrals_host::r_moment::moment_into(&s.basis, [0.0; 3], 1, &mut moments);
    let mu = moments
        .chunks_exact(n2)
        .map(|m| {
            let mut sum = 0.0;
            for i in 0..o {
                let t: Vec<f64> = (0..n)
                    .map(|p| (0..n).map(|q| m[p + n * q] * c[q + n * i]).sum())
                    .collect();
                for a in o..n {
                    let v: f64 = (0..n).map(|p| c[p + n * a] * t[p]).sum();
                    sum += v * v;
                }
            }
            sum.sqrt()
        })
        .fold(0.0, f64::max);
    let u = out
        .u
        .chunks(vo)
        .map(|col| col.iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0, f64::max);
    let floor = stability.then(|| {
        let floor = plan.output(Stable);
        floor.eigenvalue[0] - floor.residual[0]
    });
    Pair {
        tolerance,
        response: plan.output(Producer).clone(),
        dipole,
        residual: max_abs(&out.residuals[..x]),
        dipole_residual: max_abs(&out.residuals[x..]),
        sweeps: out.sweeps,
        floor,
        sums: ((s.dims.n_aux * n2) as f64).sqrt(),
        vo: vo as f64,
        u,
        lambda_max: s.eps[n - 1] - s.eps[0],
        mu,
    }
}

/// The moments' derivatives of orders 1 to `highest` of `plan`'s run, each
/// `3 n_atom` rows of the order's [`components`], composed on the host by
/// [`fb_integrals_host::df_hessian::moment_derivative`] from the
/// response's `d^x` of the order and the committed orbitals and their
/// `D = 2 C_o C_oᵀ`, about the xyz frame's origin, as the `hessian` step
/// forms them.
///
/// [`components`]: fb_integrals_host::r_moment::components
fn moment_derivatives(plan: &fb_core_gpu::flow::Plan<Run>, highest: usize) -> Vec<Vec<f64>> {
    let s = plan.bus().shared();
    let out = plan.output(Responder);
    let (n, o, x) = (s.dims.n_ao, s.nocc, 3 * s.molecule.atoms().len());
    let (n2, c) = (n * n, &s.c);
    let mut d = vec![0.0; n2];
    for q in 0..n {
        for p in 0..n {
            d[p + n * q] = 2.0 * (0..o).map(|i| c[p + n * i] * c[q + n * i]).sum::<f64>();
        }
    }
    let count = |order: usize| fb_integrals_host::r_moment::components(order).len();
    let (mut moments, mut t, mut mu_po, mut w) = (
        vec![0.0; count(highest) * n2],
        vec![0.0; n * o],
        vec![0.0; n * o],
        vec![0.0; n2],
    );
    (1..=highest)
        .map(|order| {
            let (start, nc) = ((1..order).map(count).sum::<usize>(), count(order));
            let mut derivative = vec![f64::NAN; x * nc];
            fb_integrals_host::df_hessian::moment_derivative(
                (&s.basis, &s.molecule),
                &s.pool,
                (c, &d, o),
                (order, [0.0; 3]),
                &out.moment_response[x * start..x * (start + nc)],
                (&mut moments, &mut t, &mut mu_po, &mut w),
                &mut derivative,
            );
            derivative
        })
        .collect()
}

/// **The CPHF at its default tolerance against a tight solve** (#2484,
/// #2662, `docs/hessian.md`, "The bars"; fb-steps' `hessian_device`'s
/// case, moved here, #3807): the skew water's response part H_resp and
/// dipole derivative with the CPHF at its default, 1e-6, against the
/// same at [`TOL`], 1e-10, one run each, at the committed orbitals. They
/// are what reads the tolerance: the other four terms of the Hessian and
/// the dipole derivative's host terms take no U. The bar is two parts.
///
/// - **The solves' error.** A solution off by `e = −M⁻¹ r`, r its true
///   residual (each column's absolute Euclidean norm, which the stop and
///   the bound both take), moves the response term
///   `−2 (B̃^x·U^y + B̃^y·U^x)` by `4 r^x·M⁻¹ r^y`, at most
///   `4 ‖r^x‖ ‖r^y‖ / λ_min(M)`, and the dipole derivative's `−4 d^x_c` by
///   `4 r_Z^c·M⁻¹ r^x`; both runs' errors add. λ_min is floored by the
///   stability check's lowest singlet eigenvalue of the same M less its
///   residual.
/// - **Each run's rounding**, which the difference of two whole response
///   calculations carries twice. The stationary form reads the computed
///   `r = B − M U` at first order (`B̃ = B + r`), so the rounding of `M U`
///   and of B enters unreduced: each element sums `√(n_aux n_ao²)` terms'
///   worth through the J/K passes, each about `‖M‖ ‖U‖`, so
///   `‖δr‖ ≈ 2 √(n_aux n_ao²) ε λ_max ‖U‖`, through `4 ‖U‖` into H_resp;
///   the closing product `B̃ᵀ U` adds `4 √(n_vir n_occ) ε λ_max ‖U‖²`. The
///   dipole's `Z·r` takes the same δr through `4 ‖Z‖ ≤ 4 ‖μ_vo‖ / λ_min`,
///   and `μ·U` adds `4 √(n_vir n_occ) ε ‖μ_vo‖ ‖U‖`. `‖M‖` is estimated by
///   M's largest diagonal element, the largest `ε_a − ε_i`.
///
/// A first-order form would miss by `‖B‖ ‖r‖ / λ_min`, a few 1e-6 here,
/// orders over the bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_cphf_tolerance_keeps_a_tight_solves_hessian_and_dipole_derivative() {
    let loose = pair(DEFAULT_TOLERANCE, true);
    let tight = pair(TOL, false);
    let lambda = loose.floor.unwrap();
    assert!(lambda > 0.0, "M is positive definite: floor {lambda:e}");
    let eps = f64::EPSILON;
    let (sums, vo, u, lambda_max, mu) = (tight.sums, tight.vo, tight.u, tight.lambda_max, tight.mu);
    let (loose_dipole, tight_dipole) = (loose.dipole_residual, tight.dipole_residual);
    let solves_h = 4.0 * (loose.residual.powi(2) + tight.residual.powi(2)) / lambda;
    let rounding_h = 2.0 * 4.0 * eps * lambda_max * u * u * (2.0 * sums + vo.sqrt());
    let h_bar = solves_h + rounding_h;
    let solves_d = 4.0 * (loose_dipole * loose.residual + tight_dipole * tight.residual) / lambda;
    let rounding_d = 2.0 * 4.0 * eps * mu * u * (2.0 * sums * lambda_max / lambda + vo.sqrt());
    let d_bar = solves_d + rounding_d;
    let h_off = max_abs_difference(&loose.response, &tight.response);
    let d_off = max_abs_difference(&loose.dipole, &tight.dipole);
    let report = format!(
        "skew water: CPHF at {:e}, {} sweeps, residuals {:.1e} (dipole {:.1e}); at \
         {:e}, {} sweeps, residuals {:.1e} (dipole {:.1e}); λ_min(M) ≥ {lambda:.3}, \
         λ_max ≈ {lambda_max:.1}, max ‖U‖ {u:.2}, max ‖μ_vo‖ {mu:.2}; max |ΔH_resp| {h_off:.1e} \
         against {h_bar:.1e} ({solves_h:.1e} solves + {rounding_h:.1e} rounding) \
         hartree/bohr²; max |Δ∂μ/∂x| {d_off:.1e} against {d_bar:.1e} ({solves_d:.1e} + \
         {rounding_d:.1e}) e",
        loose.tolerance,
        loose.sweeps,
        loose.residual,
        loose_dipole,
        tight.tolerance,
        tight.sweeps,
        tight.residual,
        tight_dipole,
    );
    println!("{report}");
    assert!(!h_off.is_nan() && h_off <= h_bar, "{report}");
    assert!(!d_off.is_nan() && d_off <= d_bar, "{report}");
}

/// The bar on each element of the dipole derivative against PySCF's, e.
const DIPOLE_BAR: f64 = 1e-8;
/// The bar on the translational sum rule, of `Σ_A ∂M_e/∂R_Ak` against the
/// order below's moment.
const SUM_RULE_BAR: f64 = 1e-8;

/// The case `name` of `tests/data/dipole_derivative.json`
/// (`dipole_derivative_reference.py`).
fn dipole_case(name: &str) -> serde_json::Value {
    let path = data("tests/data/dipole_derivative.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the dipole reference"))
        .clone()
}

/// The floats of a JSON array, its rows' flattened.
fn flattened(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|x| match x.as_array() {
            Some(row) => row.iter().map(|e| e.as_f64().unwrap()).collect(),
            None => Vec::from([x.as_f64().unwrap()]),
        })
        .collect()
}

/// The skew water's quadrupole and octupole derivatives, the solve taking
/// the moments' columns through the octupole (`[scf.response]
/// moment_derivatives = 3`) at the committed orbitals and the CPHF at
/// [`TOL`], 1e-10, against PySCF's (`tests/data/dipole_derivative.json`,
/// `dipole_derivative_reference.py`), and their translational sum rule
/// (`docs/hessian.md`, "Intensities", "The bars"; fb-steps'
/// `hessian_device`'s case, moved here, #4398). By analysis, one run:
/// past the dipole the response term reads U at first order, off by
/// `4 ‖M_e,vo‖ ‖r^x‖ / λ_min(M)`, at the CPHF's tolerance and the
/// reference's `moment_vo_norms` and `lambda_min` (its M's, the same
/// approximation's) 2.7e-9 e bohr and 7.3e-9 e bohr²; beside it the
/// dipole's own [`DIPOLE_BAR`], whose terms (the orbitals' at the SCF's
/// commutator, the explicit integrals' and the fit's rounding) each go
/// through the moment integrals and so scale by the order's `‖M_e,vo‖`
/// over the dipole's: 1.7e-8 and 4.7e-8. The sum `Σ_A ∂M_e/∂R_Ak` is
/// `e_k M_(e − 1_k)`, the order below's moment, PySCF's, within
/// [`SUM_RULE_BAR`] plus U's first-order error summed over the atoms, `4
/// ‖M_e,vo‖ √n_atom τ / λ_min`. The dipole derivative is held at its own
/// bar beside them, and the key leaves it the dipole's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_waters_quadrupole_and_octupole_derivatives_match_pyscf() {
    let plan = responded(
        "h2o",
        5,
        Setup {
            products: Products::Triangle,
            highest: 3,
            ..plain("h2o")
        },
    );
    let found = moment_derivatives(&plan, 3);
    let reference = dipole_case("h2o");
    let n_atom = atoms("h2o");
    let norms = flattened(&reference["moment_vo_norms"]);
    let lambda = reference["lambda_min"].as_f64().unwrap();
    let first_order = |order: usize| 4.0 * norms[order - 1] * TOL / lambda;
    let dipole = max_abs_difference(&found[0], &flattened(&reference["dipole_derivative"]));
    let mut report = format!("h2o: ∂μ/∂x {dipole:.1e} off PySCF's");
    let mut over = Vec::new();
    if dipole > DIPOLE_BAR {
        over.push("dipole".to_owned());
    }
    // The order below's moments, PySCF's: the dipole, the quadrupole.
    let below = [
        flattened(&reference["dipole"]),
        flattened(&reference["quadrupole"]),
    ];
    let powers = |order: usize| fb_integrals_host::r_moment::components(order);
    for (order, key) in [(2, "quadrupole_derivative"), (3, "octupole_derivative")] {
        let got = &found[order - 1];
        let want = flattened(&reference[key]);
        let nc = powers(order).len();
        assert_eq!(got.len(), 3 * n_atom * nc, "{key}: 3 n_atom × {nc}");
        let worst = max_abs_difference(got, &want);
        let bar = DIPOLE_BAR * (norms[order - 1] / norms[0]).max(1.0) + first_order(order);
        // Σ_A ∂M_e/∂R_Ak against e_k M_(e − 1_k).
        let lower = powers(order - 1);
        let mut drift = 0.0_f64;
        for k in 0..3 {
            for (c, e) in powers(order).into_iter().enumerate() {
                let sum: f64 = (0..n_atom).map(|a| got[nc * (3 * a + k) + c]).sum();
                let want = if e[k] == 0 {
                    0.0
                } else {
                    let mut lowered = e;
                    lowered[k] -= 1;
                    let at = lower.iter().position(|p| *p == lowered).unwrap();
                    e[k] as f64 * below[order - 2][at]
                };
                drift = drift.max((sum - want).abs());
            }
        }
        let sum_bar = SUM_RULE_BAR + first_order(order) * (n_atom as f64).sqrt();
        report += &format!(
            ", {key} {worst:.1e} (bar {bar:.1e}), sum rule {drift:.1e} (bar {sum_bar:.1e})"
        );
        if worst > bar || drift > sum_bar {
            over.push(key.to_owned());
        }
    }
    println!("{report}");
    assert!(over.is_empty(), "{over:?}: {report}");
}

/// The kept-pair thresholds the inner-outer case solves at: the
/// prototype's, and every pair kept. A third solve follows at the median
/// pair norm, which drops pairs whatever the molecule's size (at 1e-4 a
/// small molecule keeps them all).
const TAUS: [f64; 2] = [1e-4, 0.0];
/// The inner-outer case's CPHF tolerance, both solves'.
const INNER_OUTER_TOL: f64 = 1e-8;
/// The seed of the case's random orthogonal U.
const ROTATION_SEED: u64 = 0x4499;

/// What the inner-outer solve left at each of [`TAUS`] and the median
/// pair norm: the threshold, U on the host, each column's true residual,
/// the counts, and the kept pairs.
struct Outer {
    blocks: Vec<DeviceBuf<f32>>,
    b: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    solves: Vec<InnerSolve>,
}

/// One inner-outer solve of [`Outer`].
struct InnerSolve {
    tau: f64,
    u: Vec<f64>,
    residuals: Vec<f64>,
    counts: FlexibleCounts,
    kept: usize,
}

/// The inner-outer solve over the response part's MO store and B^x
/// (`fb_scf::System::solve_inner_outer`), the kept exchange's blocks
/// built first at a seeded orthogonal U.
#[derive(Clone, Copy)]
struct InnerOuter;

/// The system's layout for `x` columns at once, the store's with the
/// flexible solve's tenants: device, pinned and the system.
fn inner_outer_layout((n, o): (usize, usize), x: usize) -> (Layout, Layout, Cphf) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let cphf = Cphf::for_store(&mut device, &mut pinned, (n, o), (1, x)).flexible(&mut device);
    (device, pinned, cphf)
}

/// A random orthogonal `o × o`, column-major, from `seed`: splitmix64's
/// uniforms on [−1, 1) orthonormalized by modified Gram-Schmidt.
fn random_rotation(o: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut u: Vec<f64> = (0..o * o).map(|_| next()).collect();
    for j in 0..o {
        for k in 0..j {
            let dot: f64 = (0..o).map(|r| u[r + o * j] * u[r + o * k]).sum();
            for r in 0..o {
                u[r + o * j] -= dot * u[r + o * k];
            }
        }
        let norm = (0..o).map(|r| u[r + o * j].powi(2)).sum::<f64>().sqrt();
        for r in 0..o {
            u[r + o * j] /= norm;
        }
    }
    u
}

impl Step<Run> for InnerOuter {
    const NAME: &'static str = "inner-outer probe";
    type Output = Outer;
    type Reads = (EriS, Responder);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Outer> {
        &bus.outer
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The system's scratch on gpu0, B and U, and on each GPU the kept
    /// blocks' buffer at the all-pairs bound.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Outer> {
        let (n, o, x) = (s.dims.n_ao, s.nocc, 3 * s.molecule.atoms().len());
        let vo = (n - o) * o;
        let (device, pinned, _) = inner_outer_layout((n, o), x);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let len =
            EriManager::kept_exchange_len(s.dims.n_aux, (o, n - o), o * (o + 1) / 2, budget.gpus())
                .expect("the case's blocks fit a usize");
        Ok(Outer {
            blocks: (0..budget.gpus())
                .map(|g| budget.device::<f32>(g, len))
                .collect(),
            b: budget.device(0, vo * x),
            x: budget.device(0, vo * x),
            staging: Some(budget.pinned(0, vo * x)),
            solves: Vec::new(),
        })
    }

    fn compute(
        out: &mut Outer,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = s.response.expect("a response case");
        let (n, o, x, q) = (
            s.dims.n_ao,
            s.nocc,
            3 * s.molecule.atoms().len(),
            s.dims.n_aux,
        );
        let (v, len) = (n - o, (n - o) * o * x);
        let manager = &view.read(EriS).manager;
        let responded = view.read(Responder);
        let [oo, vo, vv, _] = &responded.mo;
        let store = (&oo[..], &vo[..], &vv[..]);
        let rotation = random_rotation(o, ROTATION_SEED);
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&responded.b[..len]);
        staging = held.gpu(0).stream().upload(&mut out.b, staging)?.sync()?;
        let (_, _, cphf) = inner_outer_layout((n, o), x);
        let mut system = cphf.carve(scratch, held.gpu(0), &s.eps)?;
        let mut taus = Vec::from(TAUS);
        let mut at = 0;
        while let Some(&tau) = taus.get(at) {
            at += 1;
            let kept: KeptExchange = {
                let mut parts: Vec<_> = (out.blocks.iter_mut())
                    .map(|b| {
                        let l = b.len();
                        part_mut(b, 0, l)
                    })
                    .collect();
                manager.kept_exchange_blocks(held, (o, v, q), store, &rotation, tau, &mut parts)?
            };
            let blocks: Vec<_> = out.blocks.iter().map(|b| part(b, 0, b.len())).collect();
            let mut residuals = vec![f64::NAN; x];
            let counts = system.solve_inner_outer(
                held,
                Self::NAME,
                (manager, q),
                store,
                (&kept, &blocks),
                (&out.b, &mut out.x),
                (r.tolerance, MAX_ITERATIONS),
                &mut residuals,
            )?;
            staging = held.gpu(0).stream().download(staging, &out.x)?.sync()?;
            out.solves.push(InnerSolve {
                tau,
                u: staging.to_vec(),
                residuals,
                counts,
                kept: kept.pairs.len(),
            });
            if taus.len() == TAUS.len() && at == TAUS.len() {
                // The median pair norm, a τ that drops about half.
                let mut norms = kept.norms.clone();
                norms.sort_by(f64::total_cmp);
                taus.push(norms[norms.len() / 2]);
            }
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

/// The skew molecule `m` of `nocc` occupied orbitals: the response part
/// on the store's products at [`INNER_OUTER_TOL`], the stability check,
/// and the inner-outer solve at each of [`TAUS`] and the median pair norm
/// against the plain solve (the module's "inner-outer" case), the last
/// dropping pairs.
fn inner_outer_against_the_store(m: &str, nocc: usize) {
    let plan = responded(
        m,
        nocc,
        Setup {
            tolerance: INNER_OUTER_TOL,
            stability: true,
            inner_outer: true,
            ..plain(m)
        },
    );
    let s = plan.bus().shared();
    let (plain, outer) = (plan.output(Responder), plan.output(InnerOuter));
    let (n, o, x) = (s.dims.n_ao, nocc, 3 * atoms(m));
    let vo = (n - o) * o;
    let floor = plan.output(Stable);
    let lambda_min = floor.eigenvalue[0] - floor.residual[0];
    assert!(lambda_min > 0.0, "{m}: the singlet's floor {lambda_min:e}");
    // The recurrence's drift and the closing product's rounding, as the
    // module's bound: n_vo ε κ ‖B^x‖, κ the gaps' spread over the floor.
    let kappa = (s.eps[n - 1] - s.eps[0]) / lambda_min;
    let norm = |c: &[f64]| c.iter().map(|e| e * e).sum::<f64>().sqrt();
    assert_eq!(outer.solves.len(), TAUS.len() + 1, "{m}: a solve a tau");
    let pairs = o * (o + 1) / 2;
    for solve in &outer.solves {
        let (tau, u, counts, kept) = (solve.tau, &solve.u, solve.counts, solve.kept);
        let residuals = &solve.residuals;
        let mut worst = (0.0_f64, 0.0_f64);
        for (col, (residual, plain_residual)) in
            residuals.iter().zip(&plain.residuals[..x]).enumerate()
        {
            let at = col * vo..(col + 1) * vo;
            let drift = vo as f64 * f64::EPSILON * kappa * norm(&plain.b[at.clone()]);
            let residual_bar = INNER_OUTER_TOL + drift;
            assert!(
                *residual <= residual_bar && *plain_residual <= residual_bar,
                "{m} at tau {tau:e}: column {col}'s true residuals {residual:e} and \
                 {plain_residual:e}, bar {residual_bar:e}"
            );
            let off: Vec<f64> = (u[at.clone()].iter().zip(&plain.u[at]))
                .map(|(a, b)| a - b)
                .collect();
            let off = norm(&off);
            let bar = 2.0 * residual_bar / lambda_min;
            assert!(
                off <= bar,
                "{m} at tau {tau:e}: column {col}'s U off the plain solve's by {off:e}, bar \
                 {bar:e}"
            );
            worst = (worst.0.max(*residual), worst.1.max(off / bar));
        }
        println!(
            "{m} at tau {tau:e}: {kept} of {} pairs kept, {counts:?}, largest true residual \
             {:.1e}, |U - U_store| at most {:.2} of its bar (lambda_min >= {lambda_min:.3})",
            pairs, worst.0, worst.1
        );
        assert!(
            counts.sweeps >= 1 && counts.exact >= x && counts.inner_sweeps >= 1,
            "{m} at tau {tau:e}: both levels ran: {counts:?}"
        );
        assert!(
            counts.inner_fp32 >= 1 && counts.inner_fp64 == 0,
            "{m} at tau {tau:e}: the inner's products fp32 alone: {counts:?}"
        );
    }
    let kept = outer.solves[TAUS.len()].kept;
    assert!(
        kept < pairs,
        "{m}: the median's tau drops pairs: {kept} of {pairs}"
    );
}

/// The skew water's B^x by the inner-outer solve, at τ = 1e-4 and 0,
/// against the plain store solve (#4499).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_inner_outer_solve_is_the_store_solves() {
    inner_outer_against_the_store("h2o", 5);
}

/// The skew formaldehyde's, likewise.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehydes_inner_outer_solve_is_the_store_solves() {
    inner_outer_against_the_store("h2co", 8);
}

/// The kept exchange's threshold on gly5 (#4501), #3190's.
const SCREEN_TAU: f64 = 1e-4;
/// The screening case's columns: the dipole's three, then the
/// quadrupole's xx.
const SCREEN_COLUMNS: usize = 4;
/// The unit roundoff of `f32` and of `f64`.
const U_F32: f64 = f32::EPSILON as f64 / 2.0;
const U_F64: f64 = f64::EPSILON / 2.0;

/// What the screening case measured: each column's `‖Ã b − M b‖ / ‖M b‖`
/// and its bar, and the kept pairs of all.
struct Screened {
    c: DeviceBuf<f64>,
    blocks: Vec<DeviceBuf<f32>>,
    gap: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    exact: DeviceBuf<f64>,
    kept_y: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    block: Option<PinnedBuf<f32>>,
    /// The MO store's `(ij|Q)`, `(ai|Q)`, `(ab|Q)` and the build's chunk.
    mo: [Vec<f64>; 4],
    /// A column's ratio, its bar, and the bar's three parts over `‖M b‖`.
    columns: Vec<(f64, f64, [f64; 3])>,
    kept: usize,
    pairs: usize,
}

/// The screening case's probe (the module's "kept exchange's screening").
#[derive(Clone, Copy)]
struct Screening;

/// `aᵀ b` of the column-major `a` (`r × p`) and `b` (`r × q`): `p × q`.
fn at_b(a: &[f64], b: &[f64], (r, p, q): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; p * q];
    for j in 0..q {
        for i in 0..p {
            out[i + p * j] = (0..r).map(|k| a[k + r * i] * b[k + r * j]).sum();
        }
    }
    out
}

impl Step<Run> for Screening {
    const NAME: &'static str = "screening probe";
    type Output = Screened;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Screened> {
        &bus.screened
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// C, the blocks at the all-pairs bound on each GPU, the gaps, the
    /// columns and both products on gpu0; the store on the heap.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Screened> {
        let (n, o, q) = (s.dims.n_ao, s.nocc, s.dims.n_aux);
        let v = n - o;
        let vo = v * o;
        lock_eri_and_every_gpu(budget);
        let len = EriManager::kept_exchange_len(q, (o, v), o * (o + 1) / 2, budget.gpus())
            .expect("gly5's blocks fit a usize");
        let lens = EriManager::mo_store_lens(q, (o, v)).expect("gly5's store fits a usize");
        Ok(Screened {
            c: budget.device(0, n * n),
            blocks: (0..budget.gpus())
                .map(|g| budget.device::<f32>(g, len))
                .collect(),
            gap: budget.device(0, vo),
            b: budget.device(0, vo * SCREEN_COLUMNS),
            exact: budget.device(0, vo * SCREEN_COLUMNS),
            kept_y: budget.device(0, vo * SCREEN_COLUMNS),
            staging: Some(budget.pinned(0, (n * n).max(vo * SCREEN_COLUMNS))),
            block: Some(budget.pinned::<f32>(0, v * v)),
            mo: lens.map(|l| vec![f64::NAN; l]),
            columns: Vec::new(),
            kept: 0,
            pairs: 0,
        })
    }

    #[allow(clippy::too_many_lines, reason = "the case's steps, in order")]
    fn compute(
        out: &mut Screened,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, o, q) = (s.dims.n_ao, s.nocc, s.dims.n_aux);
        let (v, m) = (n - o, SCREEN_COLUMNS);
        let vo = v * o;
        let manager = &view.read(EriS).manager;
        let mut staging = out.staging.take().expect("the staging is home");

        // C up, and the MO store from it.
        staging[..n * n].copy_from_slice(&s.c);
        staging = (held.gpu(0).stream()).upload(&mut out.c, staging)?.sync()?;
        let [oo, vo_b, vv, chunk] = &mut out.mo;
        let c = part(&out.c, 0, n * n);
        manager.mo_store((&s.dims, &s.basis), held, (c, o, v), chunk, (oo, vo_b, vv))?;
        let store = (&oo[..], &vo_b[..], &vv[..]);

        // U = C_oᵀ S C_local, the localization step's Pipek-Mezey.
        let local = read("gly5_c_local.npy", &[n, o], REGENERATE);
        let sc = product_rect(n, &s.s, &local, o);
        let u = at_b(&s.c[..n * o], &sc, (n, o, o));

        // The gaps ε_a − ε_i at a + n_vir i, and the moments' columns.
        for i in 0..o {
            for a in 0..v {
                staging[a + v * i] = s.eps[o + a] - s.eps[i];
            }
        }
        staging = (held.gpu(0).stream())
            .upload(&mut part_mut(&mut out.gap, 0, vo), staging)?
            .sync()?;
        let mut dipole = vec![0.0; 3 * n * n];
        fb_integrals_host::r_moment::moment_into(&s.basis, [0.0; 3], 1, &mut dipole);
        let mut quadrupole = vec![0.0; 6 * n * n];
        fb_integrals_host::r_moment::moment_into(&s.basis, [0.0; 3], 2, &mut quadrupole);
        let moments = [
            &dipole[..n * n],
            &dipole[n * n..2 * n * n],
            &dipole[2 * n * n..],
            &quadrupole[..n * n],
        ];
        let mut b = vec![0.0; vo * m];
        for (col, moment) in moments.iter().enumerate() {
            let mc = product_rect(n, moment, &s.c[..n * o], o);
            let block = at_b(&s.c[n * o..], &mc, (n, v, o));
            b[col * vo..(col + 1) * vo].copy_from_slice(&block);
        }
        staging[..vo * m].copy_from_slice(&b);
        staging = (held.gpu(0).stream())
            .upload(&mut part_mut(&mut out.b, 0, vo * m), staging)?
            .sync()?;

        // M b, the store's exact product, and Ã b at τ.
        let (gap, input) = (part(&out.gap, 0, vo), part(&out.b, 0, vo * m));
        manager.mo_rotation_product(
            held,
            (o, v, q),
            store,
            &gap,
            (&input, m, false),
            &mut part_mut(&mut out.exact, 0, vo * m),
        )?;
        let mut parts: Vec<_> = (out.blocks.iter_mut())
            .map(|b| {
                let l = b.len();
                part_mut(b, 0, l)
            })
            .collect();
        let kept =
            manager.kept_exchange_blocks(held, (o, v, q), store, &u, SCREEN_TAU, &mut parts)?;
        drop(parts);
        let blocks: Vec<_> = out.blocks.iter().map(|b| part(b, 0, b.len())).collect();
        manager.kept_exchange_product(
            held,
            (o, v, q),
            (&kept, &blocks),
            &gap,
            (&input, m),
            &mut part_mut(&mut out.kept_y, 0, vo * m),
        )?;
        drop(blocks);
        staging = held.gpu(0).stream().download(staging, &out.exact)?.sync()?;
        let exact = staging[..vo * m].to_vec();
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &out.kept_y)?
            .sync()?;
        let screened = staging[..vo * m].to_vec();
        out.staging = Some(staging);

        // Every pair's block, one τ = 0 build, its Frobenius norm a pair.
        let mut parts: Vec<_> = (out.blocks.iter_mut())
            .map(|b| {
                let l = b.len();
                part_mut(b, 0, l)
            })
            .collect();
        let all = manager.kept_exchange_blocks(held, (o, v, q), store, &u, 0.0, &mut parts)?;
        drop(parts);
        assert_eq!(out.blocks.len(), 1, "the case runs on one GPU");
        let head = o * o + q * vo;
        let mut host = out.block.take().expect("the block's staging is home");
        let mut norm = vec![0.0; o * o];
        for (at, &(i, j)) in all.pairs.iter().enumerate() {
            let one = part(&out.blocks[0], head + at * v * v, v * v);
            host = held.gpu(0).stream().download(host, &one)?.sync()?;
            let f = host
                .iter()
                .map(|&e| f64::from(e).powi(2))
                .sum::<f64>()
                .sqrt();
            (norm[i + o * j], norm[j + o * i]) = (f, f);
        }
        out.block = Some(host);
        let kept_set: std::collections::BTreeSet<_> = kept.pairs.iter().copied().collect();

        // Each column's ratio and its bar.
        let frob = |x: &[f64]| x.iter().map(|e| e * e).sum::<f64>().sqrt();
        let b_frob2 = vo_b.iter().map(|e| e * e).sum::<f64>();
        for col in 0..m {
            let at = col * vo..(col + 1) * vo;
            let x = &b[at.clone()];
            // x̃ = x U, its column j the localized orbital j's block.
            let xt: Vec<f64> = (0..v * o)
                .map(|e| {
                    let (a, j) = (e % v, e / v);
                    (0..o).map(|k| x[a + v * k] * u[k + o * j]).sum()
                })
                .collect();
            let col_norm: Vec<f64> = (0..o).map(|j| frob(&xt[v * j..v * (j + 1)])).collect();
            let (mut dropped, mut kept_sum) = (0.0, 0.0);
            for i in 0..o {
                for j in 0..=i {
                    let w =
                        norm[i + o * j] * (col_norm[j] + if i == j { 0.0 } else { col_norm[i] });
                    if kept_set.contains(&(i, j)) {
                        kept_sum += w;
                    } else {
                        dropped += w;
                    }
                }
            }
            let x_norm = frob(x);
            // f32: the exchange's dot lengths (v, then the o pairs and the
            // turn by U, the cast), the Coulomb's (v o, then n_aux).
            let exchange = (v + 2 * o + 4) as f64 * U_F32 * kept_sum;
            let coulomb = (vo + q + 4) as f64 * U_F32 * 4.0 * b_frob2 * x_norm;
            let fp64 = (vo + q + v + 2 * o + 4) as f64
                * U_F64
                * (kept_sum + dropped + 4.0 * b_frob2 * x_norm);
            let mb = frob(&exact[at.clone()]);
            let off: Vec<f64> = (exact[at.clone()].iter().zip(&screened[at]))
                .map(|(a, b)| a - b)
                .collect();
            let parts = [dropped / mb, (exchange + coulomb) / mb, fp64 / mb];
            out.columns
                .push((frob(&off) / mb, parts.iter().sum(), parts));
        }
        (out.kept, out.pairs) = (kept.pairs.len(), o * (o + 1) / 2);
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

/// `a b` of the column-major `a` (`n × n`) and `b` (`n × p`): `n × p`.
fn product_rect(n: usize, a: &[f64], b: &[f64], p: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * p];
    for j in 0..p {
        for k in 0..n {
            let bk = b[k + n * j];
            for i in 0..n {
                out[i + n * j] += a[i + n * k] * bk;
            }
        }
    }
    out
}

/// gly5's kept exchange at τ = 1e-4 against the MO store's exact product
/// on four of the response's right-hand sides, each within its bar by
/// analysis (the module's "kept exchange's screening"; #4501, the check of
/// `docs/rules/scf.md`'s gly5 row). Slow: the nightly's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gly5s_kept_exchange_is_the_stores_product_within_its_screening() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    fb_recipes::check_library().unwrap();
    let _card = fb_core_gpu::device::hold_the_card();
    let case = Case {
        xyz: "../../tests/data/gly5.xyz".into(),
        stem: "gly5".into(),
        nocc: 80,
        // `[eri]` at its defaults, as the row's run.
        schwarz: 1e-12,
        frozen: None,
        b: Box::new(|_, _| (Vec::new(), 1)),
    };
    let setup = Setup {
        atoms: 1,
        products: Products::Store,
        fp32: false,
        stacks: None,
        tolerance: TOL,
        highest: 1,
        stability: false,
        inner_outer: true,
    };
    let mut dag = Dag::new();
    dag.add(EriS).add(Screening);
    let plan = dag.build(bus(&case, Some(setup))).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).expect("the screening runs");
    let out = plan.output(Screening);
    println!(
        "gly5: {} of {} pairs kept at tau {SCREEN_TAU:e} (#3190's harness: 2125)",
        out.kept, out.pairs
    );
    for (col, (ratio, bar, [dropped, rounding, fp64])) in out.columns.iter().enumerate() {
        println!(
            "gly5 column {col}: |A~ b - M b| / |M b| {ratio:.2e} against its bar {bar:.2e} \
             (dropped {dropped:.2e}, f32 {rounding:.2e}, fp64 {fp64:.1e})"
        );
        assert!(ratio <= bar, "gly5 column {col}: {ratio:e} past {bar:e}");
    }
}
