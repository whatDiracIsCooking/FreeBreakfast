//! `EriManager::hessian`, the Hessian's explicit pass and its cross terms
//! (tier 4), on a skew water and a skew formaldehyde (no symmetry to hide a
//! sign) in cc-pVDZ / cc-pVDZ-JKFIT, unscreened (`schwarz_threshold = 0`).
//! The pass's own cases are at a fixed `C`, a fixed `n_ao × 5` of mixed
//! sign, and the fitted pairs the gradient pass leaves at it on the
//! undisplaced water; the explicit part's cases are at PySCF's converged
//! DF-RHF occupied orbitals (`data/df_hessian_reference.py`) and the pairs
//! and W the gradient pass leaves at them. Each run is a plan of two steps
//! on one GPU, or on every GPU of a list, as the steps run them: one that
//! builds the manager's B from the host's metric, and a probe that calls
//! the gradient pass (for the pairs and W) or the explicit pass. A lease's
//! records are carved once a run, so each plan's probe makes one manager's
//! call.
//!
//! - **Against the gradient's difference.** The pass's term,
//!   `Σ Γ d²(mn|P)/dR_x dR_y`, against a central difference (h = 1e-4
//!   bohr) of the gradient's three-center term `Σ Γ d(mn|P)/dR` at the
//!   same fixed Γ inputs (C and the pairs), which the pass leaves beside
//!   its own (`HessianInto::gradient`), the manager built again at each
//!   displaced geometry, along two seeded random unit directions v of all
//!   the atoms at once, `H v` against the difference of the gradient along
//!   v: within 1e-7 hartree/bohr². The second-order difference's
//!   truncation is `h² g‴(v, v) / 6`, about 2e-9 at an O(10) third
//!   derivative of the gradient along a unit direction (the gradient's own
//!   case measured its energy's at this C and found the second-order
//!   difference within 1.6e-9); its rounding, about `ε |g| / h`, is 1e-11,
//!   and the analytic side's far below. So the bar holds the second-order
//!   difference with room: no truncation to remove. Measured per
//!   coordinate (RTX 3080): 4.1e-9. The difference is not taken here:
//!   `writes_the_difference_references` takes it once and commits it,
//!   with the gradient's term at the undisplaced geometry beside it, to
//!   `tests/data/df_hessian_device_fd.json` (`docs/testing.md`,
//!   "Finite-difference references are generated, not recomputed"). The
//!   check holds that term to the copy first, the guard, within 1e-11 of
//!   its largest element: the same arithmetic but for the order of the
//!   kernel's atomic adds, `√N ε`, as below.
//! - **Narrowest and split against widest and fused.** The same pass at
//!   the narrowest aux batches a limit gives, the least `[eri]
//!   mem_per_gpu` (a J/K width of a few rows, which caps the pass's), and
//!   split into its Coulomb and exchange terms (summed on the host), at
//!   the narrowest and at the default limit, each against the fused pass
//!   at the default limit, within 1e-11 of its largest element: the same
//!   arithmetic but for the order of the kernel's atomic adds into the
//!   accumulator, about `√N ε` over N of them, and of the aux sum across
//!   batches.
//! - **Two GPUs of one card against one.** The pass over two logical GPUs
//!   of one card, each GPU over its run of the batches, D and C crossing
//!   through the host and the terms summed on the host, against the same
//!   plan on one GPU, fused and split at the narrowest batches, within
//!   1e-11 of the largest element, for the same reason.
//! - **The explicit part against PySCF.** Coulomb's and exchange's
//!   explicit two-electron terms, each the pass's three-center term at its
//!   own Γ, its cross term, and the host's `Σ W d²(P|Q)` at its own W
//!   (`fb_integrals_host`'s `metric_hessian`), against PySCF's
//!   `df.hessian.rhf._partial_hess_ejk`'s `ej` and `−ek` within 1e-9
//!   hartree/bohr², and the cross terms alone against the reference's own
//!   (`g^xᵀ M⁻¹ g^y` and `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij` over libcint's
//!   derivatives) at the same bar: the two codes' fits differ by the
//!   rounding of their solves, which the JKFIT metric's conditioning
//!   (about 1e5 to 1e6 here) carries from ε to about 1e-10 of elements of
//!   a few units to tens. Each term's asymmetry is within 1e-12 of its
//!   largest element: every piece is symmetric but for rounding.
//! - **One occupied column a batch against one walk.** The cross terms
//!   with the ERI buffer sized for one column (`EriManager::hessian_least`
//!   at one, the limit no wider), so each column j is a batch of its own
//!   and walks the aux atoms again, against every column in one walk,
//!   within 1e-10 of each term's largest element: the same arithmetic but
//!   for the order of the sums (the trsm's and the Gram product's columns,
//!   exchange's Gram matrix and t summed over the batches).
//! - **Every GPU against one.** The explicit pass and the cross terms at
//!   PySCF's C on the water over two and three logical GPUs of one card
//!   (tier 4) and two devices (tier 5), split at the widest batches (at
//!   least one a GPU) and fused at one column a batch, against the same
//!   plan on one GPU, within 1e-10 of each term's largest element. The
//!   explicit pass is the two-GPU case above; each GPU builds its batches
//!   against its own L, C and `M¹` (copies, bitwise gpu0's), and their
//!   Gram matrix and t are summed onto gpu0, so a term differs from one
//!   GPU's only by the kernel's atomic adds into X and the order of the
//!   sums: `√N ε` relative, far under the bar the page's "The bars" sets
//!   for the order of the sums.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

// The references alone, not `common`: its allocation record would watch
// the probes' `run`, which stage on the heap as a test's may.
#[path = "common/fd.rs"]
mod fd;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto, HessianInto};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/df_hessian_device_fd.json`.
const TEST: &str = "df_hessian_device";
/// What the reference was taken at: no random Γ, the C is [`c_of`]'s and
/// the pairs the gradient pass leaves at it.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: 0,
    directions: DIRECTIONS,
};
/// The reference's one case.
const KEY: &str = "h2o/cc-pvdz/cc-pvdz-jkfit";
/// The bar against the difference, hartree/bohr².
const BAR: f64 = 1e-7;
/// The bar of the narrowest, split and two-GPU passes against the widest
/// fused one on one GPU, relative to its largest element.
const SAME_BAR: f64 = 1e-11;
/// The occupied columns of the fixed C.
const N_OCC: usize = 5;
/// The bar of the explicit part's terms against PySCF, hartree/bohr².
const PYSCF_BAR: f64 = 1e-9;
/// The bar of each term's asymmetry, relative to its largest element.
const ASYMMETRY_BAR: f64 = 1e-12;
/// The bar of one occupied column a batch against one walk, relative.
const BATCH_BAR: f64 = 1e-10;
/// The bar of several GPUs against one, explicit and cross terms,
/// relative to each term's largest element.
const GPUS_BAR: f64 = 1e-10;

/// What a plan's probe calls.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    /// The gradient pass, split, which leaves the fitted pairs and W.
    Gradient,
    /// The explicit pass at the shared pairs, fused or split, and the
    /// gradient's term at the same Γ beside it; with `cross`, the cross
    /// terms too, the ERI buffer sized for that many occupied columns a
    /// batch.
    Hessian { split: bool, cross: Option<usize> },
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
    /// C, `n_ao × n_occ`, and `n_occ`.
    c: Vec<f64>,
    n_occ: usize,
    job: Job,
    /// The fitted pairs the explicit pass reads: empty for the gradient.
    pairs: Vec<f64>,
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

/// The manager and the metric it is built from, on every GPU.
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

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let least = match s.job {
            Job::Hessian {
                cross: Some(columns),
                ..
            } => EriManager::hessian_least(&s.dims, &s.aux, s.n_occ, columns),
            _ => (0, 0),
        };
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

    fn run(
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
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_m1: Option<PinnedBuf<f64>>,
    /// The gradient pass's pairs, and its three-center terms and W,
    /// Coulomb's then exchange's.
    pairs: Vec<f64>,
    three_center: [Vec<f64>; 2],
    w: [Vec<f64>; 2],
    /// The explicit pass's terms: fused, the first; split, Coulomb's then
    /// exchange's; the gradient's term at the same Γ; and the cross terms,
    /// Coulomb's then exchange's.
    hessian: [Vec<f64>; 2],
    gradient: Vec<f64>,
    cross: [Vec<f64>; 2],
    jk_width: usize,
}

#[derive(Clone, Copy)]
struct Probe;

/// C, a fixed `n × n_occ` of mixed sign.
fn c_of(n: usize, n_occ: usize) -> Vec<f64> {
    (0..n * n_occ)
        .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
        .collect()
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let (device, pinned) = match s.job {
            Job::Gradient => EriManager::gradient_scratch(&s.dims, n_atom),
            Job::Hessian { .. } => EriManager::hessian_scratch(&s.dims, n_atom),
        };
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let (n3, o) = (3 * n_atom, s.n_occ);
        Ok(ProbeOutput {
            c: budget.device(0, n * o),
            d: budget.device(0, n * n),
            m1: budget.device(0, 3 * q * q),
            h_c: Some(budget.pinned(0, n * o)),
            h_m1: Some(budget.pinned(0, 3 * q * q)),
            pairs: vec![0.0; q * o * o],
            three_center: [vec![0.0; n3], vec![0.0; n3]],
            w: [vec![0.0; q * q], vec![0.0; q * q]],
            hessian: [vec![0.0; n3 * n3], vec![0.0; n3 * n3]],
            gradient: vec![0.0; n3],
            cross: [vec![0.0; n3 * n3], vec![0.0; n3 * n3]],
            jk_width: 0,
        })
    }

    fn run(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, s.n_occ);
        let ni = n as i32;
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&s.c);
        let gpu = held.gpu(0);
        out.h_c = Some(gpu.stream().upload(&mut out.c, h_c)?.sync()?);
        let eri = view.read(EriS);
        out.jk_width = eri.manager.jk_width();
        let c = part(&out.c, 0, n * o);
        match s.job {
            Job::Gradient => {
                let (op_n, op_t) = (
                    wwr_blas_operation::WWR_BLAS_OP_N,
                    wwr_blas_operation::WWR_BLAS_OP_T,
                );
                gpu.gemm(
                    op_n, op_t, ni, ni, o as i32, 2.0, &out.c, ni, &out.c, ni, 0.0, &mut out.d, ni,
                )?;
                eri.manager.gradient(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    scratch,
                    part(&out.d, 0, n * n),
                    &[(c, o, -1.0)],
                    &mut out.pairs,
                    {
                        let ([gj, gk], [wj, wk]) = (&mut out.three_center, &mut out.w);
                        GradientInto {
                            three_center: gj,
                            w: wj,
                            exchange: Some((gk, wk)),
                        }
                    },
                )
            }
            Job::Hessian { split, cross } => {
                if cross.is_some() {
                    let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
                    metric_derivative_into(&s.aux, &mut h_m1);
                    out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
                }
                let [three_center, h_k] = &mut out.hessian;
                let [cj, ck] = &mut out.cross;
                eri.manager.hessian(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    scratch,
                    (c, o),
                    &s.pairs,
                    HessianInto {
                        three_center,
                        exchange: split.then_some(h_k.as_mut_slice()),
                        gradient: Some(&mut out.gradient),
                        cross: cross
                            .map(|_| (part(&out.m1, 0, 3 * q * q), [&mut cj[..], &mut ck[..]])),
                    },
                )
            }
        }
    }
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0` (`docs/testing.md`, "Slow cases").
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// A water with no symmetry, bohr: `fb-integrals-host`'s gradients' own.
fn water() -> Molecule {
    let at = |element, [x, y, z]: [f64; 3]| Atom {
        position: Double3 { x, y, z },
        element,
    };
    Molecule::new(
        Vec::from([
            at(Element::O, [0.0, 0.0, 0.0]),
            at(Element::H, [1.43, 0.21, -1.07]),
            at(Element::H, [-1.38, 0.35, -1.12]),
        ]),
        0,
        1,
    )
}

/// The atoms of `m` moved by `by` along `v`, `3 A + k`, bohr.
fn displaced(m: &Molecule, by: f64, v: &[f64]) -> Molecule {
    let mut atoms = m.atoms().to_vec();
    for (a, atom) in atoms.iter_mut().enumerate() {
        let p = &mut atom.position;
        p.x += by * v[3 * a];
        p.y += by * v[3 * a + 1];
        p.z += by * v[3 * a + 2];
    }
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// What a plan left: the probe's results, outside the plan.
struct Found {
    pairs: Vec<f64>,
    /// The gradient pass's W, Coulomb's then exchange's.
    w: [Vec<f64>; 2],
    /// The explicit pass's term, split summed on the host, and its two
    /// terms as the probe left them.
    hessian: Vec<f64>,
    terms: [Vec<f64>; 2],
    gradient: Vec<f64>,
    cross: [Vec<f64>; 2],
    jk_width: usize,
}

/// The plan of `job` on `m` at `mem_per_gpu` and C (`c`, the fixed C of
/// [`c_of`] when `None`) with the explicit pass's `pairs`, on a GPU on
/// each device of `devices`.
fn run_on(
    devices: &[i32],
    m: &Molecule,
    c: Option<&[f64]>,
    mem_per_gpu: Option<u64>,
    job: Job,
    pairs: &[f64],
) -> Found {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let c = c.map_or_else(|| c_of(n, N_OCC), <[f64]>::to_vec);
    let n_occ = c.len() / n;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            mem_per_gpu,
            c,
            n_occ,
            job,
            pairs: pairs.to_vec(),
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
        pairs: probe.pairs.clone(),
        w: probe.w.clone(),
        hessian: (probe.hessian[0].iter().zip(&probe.hessian[1]))
            .map(|(a, b)| a + b)
            .collect(),
        terms: probe.hessian.clone(),
        gradient: probe.gradient.clone(),
        cross: probe.cross.clone(),
        jk_width: probe.jk_width,
    }
}

/// The plan on GPU 0 at the fixed C.
fn run(m: &Molecule, mem_per_gpu: Option<u64>, job: Job, pairs: &[f64]) -> Found {
    run_on(&[0], m, None, mem_per_gpu, job, pairs)
}

/// The fitted pairs the gradient pass leaves at C on `m`.
fn pairs_of(m: &Molecule) -> Vec<f64> {
    run(m, None, Job::Gradient, &[]).pairs
}

/// The largest difference of `a` from `b`, and the largest `|b|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert!(a.iter().all(|v| v.is_finite()), "not finite: {a:?}");
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (off, b.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

/// The least `[eri] mem_per_gpu` of water's plan.
fn least(m: &Molecule) -> u64 {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2)
}

/// The explicit pass alone, fused, at the pairs `pairs` on `m`.
const EXPLICIT: Job = Job::Hessian {
    split: false,
    cross: None,
};

/// The pass's term along each direction against the committed central
/// difference of the gradient's three-center term at the same C and
/// pairs, within 1e-7 hartree/bohr², after that term's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_matches_the_gradients_difference_on_a_skew_water() {
    let reference = fd::read(TEST, &TAKEN, KEY);
    let m = water();
    let pairs = pairs_of(&m);
    let plain = run(&m, None, EXPLICIT, &pairs);
    let guard_bar = SAME_BAR * worst(&plain.gradient, &plain.gradient).1;
    let moved_by = fd::guard(TEST, &reference, &plain.gradient, guard_bar);
    let mut off = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, plain.gradient.len());
        off = off.max(worst(&fd::along(&plain.hessian, &v), want).0);
    }
    let largest = worst(&plain.hessian, &plain.hessian).1;
    println!(
        "directions {DIRECTIONS:#x?}: guard moved {moved_by:.2e} of {guard_bar:.2e}; max |H| = \
         {largest:.3e}, max |H v − difference| = {off:.2e}"
    );
    assert!(largest > 1e-1, "the term is not empty");
    assert!(
        off <= BAR,
        "H v misses the difference by {off:e}: {:?}",
        plain.hessian
    );
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): the gradient's three-center term at the
/// skew water, the guard's value, and its central difference along each
/// direction at the undisplaced geometry's pairs,
/// `(g(+h v) - g(-h v)) / 2h`, written to
/// `tests/data/df_hessian_device_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let m = water();
    let pairs = pairs_of(&m);
    let g = |by: f64, v: &[f64]| run(&displaced(&m, by, v), None, EXPLICIT, &pairs).gradient;
    let value = run(&m, None, EXPLICIT, &pairs).gradient;
    let difference = DIRECTIONS
        .iter()
        .map(|&seed| {
            let v = fd::direction(seed, value.len());
            let (up, down) = (g(H, &v), g(-H, &v));
            up.iter()
                .zip(&down)
                .map(|(u, d)| (u - d) / (2.0 * H))
                .collect()
        })
        .collect();
    let cases =
        std::collections::BTreeMap::from([(KEY.to_owned(), fd::Case { value, difference })]);
    fd::write(TEST, &TAKEN, &cases);
}

/// The pass at the narrowest batches the ERI buffer admits, and split into
/// its two terms there and at the widest, against the widest fused pass,
/// within 1e-11 of its largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): three more passes at the narrowest
/// batches; `the_pass_matches_the_gradients_difference_on_a_skew_water` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn narrowest_and_split_passes_agree_with_the_widest_fused_one() {
    if fast_tests() {
        return;
    }
    let m = water();
    let pairs = pairs_of(&m);
    let fused = run(
        &m,
        None,
        Job::Hessian {
            split: false,
            cross: None,
        },
        &pairs,
    );
    let least = least(&m);
    for (what, mem, split) in [
        ("narrowest", Some(least), false),
        ("split", None, true),
        ("narrowest split", Some(least), true),
    ] {
        let out = run(&m, mem, Job::Hessian { split, cross: None }, &pairs);
        println!(
            "{what}: mem_per_gpu {mem:?}, aux batches of at most {} rows (the J/K width)",
            out.jk_width
        );
        if mem.is_some() {
            assert!(out.jk_width <= 3, "{what}: the J/K width caps the batches");
        }
        let (off, largest) = worst(&out.hessian, &fused.hessian);
        println!(
            "{what}: max |against widest fused| = {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {:?} against {:?}",
            out.hessian,
            fused.hessian
        );
    }
}

/// Two logical GPUs of one card against one GPU: each GPU over its run of
/// the batches, the terms summed on the host.
///
/// Slow (`docs/testing.md`, "Slow cases"): the pass on two GPUs and one, fused
/// and split; `the_pass_matches_the_gradients_difference_on_a_skew_water` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_hessian() {
    if fast_tests() {
        return;
    }
    let m = water();
    let pairs = pairs_of(&m);
    let least = least(&m);
    for (what, mem, split) in [
        ("fused", None, false),
        ("narrowest split", Some(least), true),
    ] {
        let job = Job::Hessian { split, cross: None };
        let one = run(&m, mem, job, &pairs);
        let many = run_on(&[0, 0], &m, None, mem, job, &pairs);
        let (off, largest) = worst(&many.hessian, &one.hessian);
        println!(
            "{what} on two GPUs: max |against one GPU| = {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {:?} against {:?}",
            many.hessian,
            one.hessian
        );
    }
}

/// One case of the PySCF reference (`data/df_hessian_reference.py`).
struct Case {
    molecule: Molecule,
    /// The occupied orbitals, `n_ao × n_occ`, in the tree's normalization.
    c: Vec<f64>,
    /// `ej` and `−ek`, then the cross terms alone, each `3 n_atom × 3
    /// n_atom` at `x 3 n_atom + y`.
    coulomb: Vec<f64>,
    exchange: Vec<f64>,
    cross_coulomb: Vec<f64>,
    cross_exchange: Vec<f64>,
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The case `name` of `df_hessian.json`.
fn case(name: &str) -> Case {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("df_hessian.json")).expect("the manifest"),
    )
    .expect("the manifest is JSON");
    let c = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name)
        .expect("the case");
    let atoms = c["atoms"]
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
    let read = |key: &str| {
        fb_io::npy::read_npy(&data().join(c[key].as_str().expect("a file")))
            .expect("the array")
            .data
    };
    Case {
        molecule: Molecule::new(atoms, 0, 1),
        c: read("c"),
        coulomb: read("coulomb"),
        exchange: read("exchange"),
        cross_coulomb: read("cross_coulomb"),
        cross_exchange: read("cross_exchange"),
    }
}

/// The aux basis on `m`.
fn aux_of(m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap()
}

/// The largest `|a − aᵀ|` of a square `n × n`.
fn asymmetry(a: &[f64], n: usize) -> f64 {
    (0..n)
        .flat_map(|x| (0..n).map(move |y| (x, y)))
        .fold(0.0_f64, |m, (x, y)| {
            m.max((a[x * n + y] - a[y * n + x]).abs())
        })
}

/// Coulomb's and exchange's explicit two-electron terms against PySCF's,
/// and the cross terms alone against the reference's, within 1e-9
/// hartree/bohr²; each term's asymmetry within 1e-12 of its largest
/// element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde() {
    for name in ["h2o", "h2co"] {
        let case = case(name);
        let m = &case.molecule;
        let n_atom = m.atoms().len();
        let n3 = 3 * n_atom;
        let fit = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]);
        let aux = aux_of(m);
        // Every occupied column in one walk.
        let o = (fit.pairs.len() / aux.nao_sphe() as usize).isqrt();
        let job = Job::Hessian {
            split: true,
            cross: Some(o),
        };
        let out = run_on(&[0], m, Some(&case.c), None, job, &fit.pairs);
        for (k, what, want, cross_want) in [
            (0, "coulomb", &case.coulomb, &case.cross_coulomb),
            (1, "exchange", &case.exchange, &case.cross_exchange),
        ] {
            let metric = metric_hessian(&aux, &fit.w[k]);
            let term: Vec<f64> = (0..n3 * n3)
                .map(|i| out.terms[k][i] + out.cross[k][i] + metric[i])
                .collect();
            let (off, largest) = worst(&term, want);
            let (cross_off, cross_largest) = worst(&out.cross[k], cross_want);
            let asym = asymmetry(&term, n3);
            println!(
                "{name} {what}: max |term| {largest:.3e}, against PySCF {off:.2e}; max |cross| \
                 {cross_largest:.3e}, against the reference {cross_off:.2e}; asymmetry \
                 {:.2e} of the largest",
                asym / largest
            );
            assert!(
                largest > 1e-1 && cross_largest > 1e-2,
                "{name} {what}: not empty"
            );
            assert!(off <= PYSCF_BAR, "{name} {what}: {term:?} against {want:?}");
            assert!(
                cross_off <= PYSCF_BAR,
                "{name} {what}'s cross term: {:?} against {cross_want:?}",
                out.cross[k]
            );
            assert!(
                asym <= ASYMMETRY_BAR * largest,
                "{name} {what}: asymmetry {asym:.2e}"
            );
        }
    }
}

/// The cross terms with the ERI buffer sized for one occupied column, one
/// column a batch, against every column in one walk, within 1e-10 of each
/// term's largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): a batch for each occupied column;
/// `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_occupied_column_a_batch_matches_one_walk() {
    if fast_tests() {
        return;
    }
    for name in ["h2o", "h2co"] {
        let case = case(name);
        let m = &case.molecule;
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(m)
            .unwrap();
        let aux = aux_of(m);
        let dims = EriDims::count(&basis, Some(&aux));
        let o = case.c.len() / dims.n_ao;
        // A limit that holds one column and no second: the buffer is no
        // wider than the limit or the least, so each batch is one column.
        let one = EriManager::hessian_least(&dims, &aux, o, 1).0 as u64;
        let two = EriManager::hessian_least(&dims, &aux, o, 2).0 as u64;
        let mem = EriManager::least_mem_per_gpu(&dims, 1, 2).max(one);
        assert!(
            two > mem,
            "{name}: a second column fits {mem} bytes ({two})"
        );
        let pairs = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]).pairs;
        let walk = run_on(
            &[0],
            m,
            Some(&case.c),
            None,
            Job::Hessian {
                split: false,
                cross: Some(o),
            },
            &pairs,
        );
        let batched = run_on(
            &[0],
            m,
            Some(&case.c),
            Some(mem),
            Job::Hessian {
                split: false,
                cross: Some(1),
            },
            &pairs,
        );
        for (k, what) in [(0, "coulomb"), (1, "exchange")] {
            let (off, largest) = worst(&batched.cross[k], &walk.cross[k]);
            println!(
                "{name} {what}'s cross term, one column a batch ({mem} bytes): {off:.2e} of \
                 {largest:.3e}, {:.2e}",
                off / largest
            );
            assert!(largest > 1e-2, "{name} {what}: not empty");
            assert!(
                off <= BATCH_BAR * largest,
                "{name} {what}: {:?} against {:?}",
                batched.cross[k],
                walk.cross[k]
            );
        }
    }
}

/// The explicit pass and the cross terms on a GPU on each of `devices`
/// against the same plan on one GPU, at PySCF's C on the skew water, within
/// 1e-10 of each term's largest element: split at the widest batches (one
/// walk on one GPU, at least one batch a GPU on several), and fused with
/// the ERI buffer sized for one occupied column (one column a batch, so
/// the water's five batches dealt to the GPUs).
fn across_gpus_against_one(devices: &[i32]) {
    let case = case("h2o");
    let m = &case.molecule;
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = aux_of(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.c.len() / dims.n_ao;
    let one = EriManager::hessian_least(&dims, &aux, o, 1).0 as u64;
    let narrow = EriManager::least_mem_per_gpu(&dims, 1, 2).max(one);
    let pairs = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]).pairs;
    for (what, mem, split, columns) in [
        ("widest batches, split", None, true, o),
        ("one column a batch, fused", Some(narrow), false, 1),
    ] {
        let job = Job::Hessian {
            split,
            cross: Some(columns),
        };
        let one = run_on(&[0], m, Some(&case.c), mem, job, &pairs);
        let many = run_on(devices, m, Some(&case.c), mem, job, &pairs);
        let terms = [
            ("three-center", &many.hessian, &one.hessian),
            ("cross coulomb", &many.cross[0], &one.cross[0]),
            ("cross exchange", &many.cross[1], &one.cross[1]),
        ];
        for (term, got, want) in terms {
            let (off, largest) = worst(got, want);
            println!(
                "{what}, {term} on {devices:?}: max |against one GPU| = {off:.2e} of \
                 {largest:.3e}, {:.2e}",
                off / largest
            );
            assert!(largest > 1e-2, "{what} {term}: not empty");
            assert!(
                off <= GPUS_BAR * largest,
                "{what} {term}: {got:?} against {want:?}"
            );
        }
    }
}

/// Two and three logical GPUs of one card against one GPU: the explicit
/// pass's batches and the cross terms' batches of occupied columns dealt
/// to the GPUs, the explicit terms summed on the host and the cross
/// terms' Gram matrix and t onto gpu0.
///
/// Slow (`docs/testing.md`, "Slow cases"): the explicit pass and the cross
/// terms on two and three GPUs and one;
/// `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gpus_of_one_card_give_one_gpus_explicit_and_cross_terms() {
    if fast_tests() {
        return;
    }
    across_gpus_against_one(&[0, 0]);
    across_gpus_against_one(&[0, 0, 0]);
}

/// And two devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_explicit_and_cross_terms() {
    across_gpus_against_one(&[0, 1]);
}
