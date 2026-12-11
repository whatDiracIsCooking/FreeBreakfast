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
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::lower_index;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};
use fb_scf::{Cphf, OrbitalHessian};

/// The absolute tolerance on the column's residual norm.
const TOL: f64 = 1e-10;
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
    /// The host's core Hamiltonian and overlap, `n × n` column-major.
    h: Vec<f64>,
    s: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Solved>,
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
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            None,
            (s.schwarz, false, false),
            (0, 0),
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

/// The probe's buffers and what the solve left.
struct Solved {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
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
    b: Box<dyn Fn(usize, usize) -> (Vec<f64>, usize)>,
}

/// The bus over the case in cc-pVDZ / cc-pVDZ-JKFIT on GPU 0, with the
/// committed orbitals.
fn bus(case: &Case) -> Arc<Run> {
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
            h,
            s,
        },
        eri: Slot::new(),
        probe: Slot::new(),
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
    let plan = dag.build(bus(case)).unwrap();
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
