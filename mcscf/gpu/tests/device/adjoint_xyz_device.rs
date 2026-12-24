//! `fb_mcscf::adjoint_xyz::Tenants::build` (tier 4): Φ_xyz = Σ h̄ h^xyz +
//! Σ Λ B^xyz, the DF third derivative at an MO adjoint.
//!
//! **Against the third difference of its functional**: on a skew water in
//! STO-3G over cc-pVDZ-JKFIT, at orthonormal orbitals C₀ = S₀^−½ U, U a
//! seeded random rotation, and a seeded random symmetric (h̄, Λ), whose
//! G_QP = ⟨Λ_Q, B_P⟩ is far from symmetric (the gauge's third order is
//! what the case tests; its asymmetry is held over a tenth), Φ contracted
//! with two seeded unit directions u and v, `Σ_xy u_x v_y Φ[x, y, z]` for
//! every z, against the committed mixed third difference of
//! `adjoint_xy_device.rs`'s f(R) = ⟨h̄, h_MO(R)⟩ + ⟨Λ, B_MO(R)⟩ along u, v
//! and the coordinate z, C₀ carried by Löwdin to each displaced geometry
//! and the manager's B turned into the reference's symmetric-square-root
//! gauge (`tests/data/adjoint_xyz_device_fd.json`, written by
//! `writes_the_difference_references`, `common::fd::command`). Not a
//! difference of `adjoint_xy` itself: at a displaced geometry it is the
//! Hessian of the functional whose connection starts there, which differs
//! from f's by a rotation of the orbitals that moves with the geometry.
//!
//! The reference holds f at the undisplaced geometry, the guard's value;
//! the Richardson value `R(h) = (4 T(h) − T(2h)) / 3` of the eight-point
//! central difference `T(s) = Σ_abc a b c f(s (a u + b v + c e_z)) / 8 s³`
//! over a, b, c = ±1 at [`TAKEN`]'s h; and each element's error bar,
//! `|R(h) − R(2h)|` (`docs/nevpt2_cubic.md`, "The bars": the ladder's
//! spread, R(2h) from the third step 4h) plus R(h)'s rounding
//! `1.375 ε_f / h³` (R(h) carries `(4 + 1/8) / 3` of one evaluation's
//! `ε_f / s³` in T(s)), ε_f = 64 ε |f| as for the second difference. The
//! generator's ratio check: wherever `T(h) − T(2h)` is over a hundred
//! times its rounding, `(T(2h) − T(4h)) / (T(h) − T(2h))` is 4 within an
//! eighth of it, so the s² term rules and the spread bounds the rest. The
//! check holds each element within twice its error bar; it prints the sum
//! over atoms of each axis of Φ, translational invariance's zero, and Φ's
//! asymmetry under its index permutations, neither gated.
//!
//! Taken on the GH200 (debug, 2.7 s the evaluation): every element within
//! 0.035 of its bar (1.0e-2 at 2.8e-1 at worst, of |Φ(u, v, z)| up to
//! 6.1e3), the misses falling sixteenfold from h = 1e-3, the h⁴ rate; the
//! largest sum over atoms 1.4e-9 of max|Φ| 3.8e4, the asymmetry 2.9e-11,
//! G's asymmetry 1.0 of its largest.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xyz;
use fb_mcscf::gradient::MoAdjoint;
use fb_recipes::davidson::jacobi;

use crate::common::fd;

/// The test file, whose references are `tests/data/adjoint_xyz_device_fd.json`.
const TEST: &str = "adjoint_xyz_device";
/// The one case of the reference file.
const CASE: &str = "h2o_skew_sto3g";
/// The Richardson step, bohr (the differences at h, 2h and 4h), the
/// adjoint's and the orbitals' seed and the two directions'.
const TAKEN: fd::Taken = fd::Taken {
    h: 5e-4,
    seed: 5204,
    directions: [52041, 52042],
};
/// The ratio check's tolerance about 4.
const RATIO: f64 = 0.5;
/// G's asymmetry `max|G − Gᵀ| / max|G|` the case needs, at the least.
const GAUGE: f64 = 0.1;
/// f at the skew water against the reference's, hartree: the transform's
/// and the gauge's rounding over `n_aux n_mo²` terms of order one.
const GUARD_BAR: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The skew water's coordinates, bohr, `3 A + k`.
const SKEW_WATER: [f64; 9] = [0.0, 0.0, 0.0, 1.43, 0.21, -1.07, -1.38, 0.35, -1.12];

/// The lower triangle of a symmetric matrix, packed by rows, square.
fn square(packed: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            out[p + n * r] = v;
            out[r + n * p] = v;
        }
    }
    out
}

/// `op(A) B` for column-major A (`a_rows × a_cols` stored) and B
/// (`inner × cols`), A transposed when `t`.
fn mul(a: &[f64], (a_rows, a_cols): (usize, usize), t: bool, b: &[f64], cols: usize) -> Vec<f64> {
    let (rows, inner) = if t {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let mut out = vec![0.0; rows * cols];
    for j in 0..cols {
        for k in 0..inner {
            let bkj = b[k + inner * j];
            for i in 0..rows {
                let aik = if t {
                    a[k + a_rows * i]
                } else {
                    a[i + a_rows * k]
                };
                out[i + rows * j] += aik * bkj;
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[at / n + n * (at % n)]).collect()
}

/// `a^{-1/2}` of the symmetric positive `n × n` `a`.
fn inverse_sqrt(a: &[f64], n: usize) -> Vec<f64> {
    let mut d = a.to_vec();
    let mut u = vec![0.0; n * n];
    jacobi(&mut d, &mut u, n);
    let mut scaled = u.clone();
    for j in 0..n {
        let f = d[j + n * j].sqrt().recip();
        scaled[n * j..n * (j + 1)].iter_mut().for_each(|v| *v *= f);
    }
    mul(&scaled, (n, n), false, &transpose(&u, n), n)
}

/// The lower Cholesky factor of the symmetric positive `n × n` `a`.
fn cholesky(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let d = a[j + n * j] - (0..j).map(|k| l[j + n * k].powi(2)).sum::<f64>();
        l[j + n * j] = d.sqrt();
        for i in j + 1..n {
            let s = a[i + n * j] - (0..j).map(|k| l[i + n * k] * l[j + n * k]).sum::<f64>();
            l[i + n * j] = s / l[j + n * j];
        }
    }
    l
}

/// `L⁻¹` of the lower `n × n` `l`, by forward substitution.
fn lower_inverse(l: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for c in 0..n {
        for i in c..n {
            let rhs = f64::from(u8::from(i == c));
            let s = rhs - (c..i).map(|k| l[i + n * k] * out[k + n * c]).sum::<f64>();
            out[i + n * c] = s / l[i + n * i];
        }
    }
    out
}

/// `n` uniform numbers in [-1, 1) from `seed`.
fn uniform(seed: u64, n: usize) -> Vec<f64> {
    fd::direction(seed, n)
        .into_iter()
        .map(|v| v * (n as f64).sqrt())
        .collect()
}

/// `count` symmetric `m × m` blocks from `seed`, block k's `(p, r)` at
/// `k + count (p + m r)`, each exactly symmetric.
fn symmetric_blocks(seed: u64, count: usize, m: usize) -> Vec<f64> {
    let a = uniform(seed, count * m * m);
    let mut out = vec![0.0; count * m * m];
    for r in 0..m {
        for p in 0..m {
            let (low, high) = (p.min(r), p.max(r));
            for k in 0..count {
                out[k + count * (p + m * r)] =
                    0.5 * (a[k + count * (low + m * high)] + a[k + count * (high + m * low)]);
            }
        }
    }
    out
}

/// A random rotation of `m` from `seed`: Gram–Schmidt over uniform columns.
fn rotation(seed: u64, m: usize) -> Vec<f64> {
    let mut u = uniform(seed, m * m);
    for j in 0..m {
        for k in 0..j {
            let dot: f64 = (0..m).map(|i| u[i + m * k] * u[i + m * j]).sum();
            for i in 0..m {
                u[i + m * j] -= dot * u[i + m * k];
            }
        }
        let norm = (0..m).map(|i| u[i + m * j].powi(2)).sum::<f64>().sqrt();
        (0..m).for_each(|i| u[i + m * j] /= norm);
    }
    u
}

/// The water at `at`, bohr.
fn water(at: &[f64]) -> Molecule {
    let atoms = [Element::O, Element::H, Element::H]
        .into_iter()
        .enumerate()
        .map(|(i, element)| Atom {
            position: Double3 {
                x: at[3 * i],
                y: at[3 * i + 1],
                z: at[3 * i + 2],
            },
            element,
        })
        .collect();
    Molecule::new(atoms, 0, 1)
}

/// The orbital and aux sets placed on `molecule`.
fn bases(molecule: &Molecule, orbital: &str) -> (BasisSet, BasisSet) {
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(molecule).unwrap();
    (
        place(fb_io::basis::resolve_basis(orbital).unwrap()),
        place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap()),
    )
}

/// What a plan's step computes.
enum Job {
    /// f at the orbitals, with O turning the manager's B into the
    /// reference's gauge.
    Value { gauge: Vec<f64> },
    /// Φ at the random adjoint.
    Random,
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    molecule: Molecule,
    metric: Vec<f64>,
    h: Vec<f64>,
    c: Vec<f64>,
    n_mo: usize,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    job: Job,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    work: Slot<Work>,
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
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    () => {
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
    };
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
            metric: budget.device(0, q * q),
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
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.metric, staging)?
            .sync()?;
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

/// What the work step leaves.
struct Work {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    layout: Option<adjoint_xyz::Spans>,
    /// f, the Value job's.
    value: f64,
    /// Φ, `(x 3 n_atom + y) 3 n_atom + z`, and G's asymmetry, the Random
    /// job's.
    phi: Vec<f64>,
    asymmetry: f64,
}

#[derive(Clone, Copy)]
struct WorkS;

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.molecule.natoms() as usize;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}

/// X = 2 h_MO h̄ + 2 Σ_Q B_Q Λ_Q, every block symmetric.
fn x_of(
    h_mo: &[f64],
    h_bar: &[f64],
    b: &[f64],
    lambda: &[f64],
    (q, m): (usize, usize),
) -> Vec<f64> {
    let mut x = mul(h_mo, (m, m), false, h_bar, m);
    for col in 0..m {
        for row in 0..m {
            let mut sum = 0.0;
            for z in 0..m {
                let (rz, zc) = (q * (row + m * z), q * (z + m * col));
                sum += (0..q).map(|k| b[rz + k] * lambda[zc + k]).sum::<f64>();
            }
            x[row + m * col] = 2.0 * (x[row + m * col] + sum);
        }
    }
    x
}

impl Step<Run> for WorkS {
    const NAME: &'static str = "work";
    type Output = Work;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Work> {
        &bus.work
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let least = match s.job {
            Job::Value { .. } => EriManager::transform_least(&s.dims, (s.n_mo, s.n_mo)),
            Job::Random => adjoint_xyz::Spans::least(&s.dims, &s.aux, s.n_mo, gpus),
        };
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Work> {
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, s.n_mo);
        let atoms = s.molecule.natoms() as usize;
        let layout = if let Job::Value { .. } = s.job {
            None
        } else {
            adjoint_xyz::Spans::fits(&s.dims, &s.aux, m, budget.gpus(), None)?;
            let spans = adjoint_xyz::Spans::new(&s.dims, atoms, m);
            let (d, p) = spans.gpu0();
            budget.scratch(0, Kind::Device, d);
            budget.scratch(0, Kind::Pinned, p);
            for gpu in 1..budget.gpus() {
                let (d, p) = spans.others();
                budget.scratch(gpu, Kind::Device, d);
                budget.scratch(gpu, Kind::Pinned, p);
            }
            Some(spans)
        };
        lock_eri_and_every_gpu(budget);
        Ok(Work {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, (n * m).max(n * n).max(3 * q * q))),
            layout,
            value: f64::NAN,
            phi: Vec::new(),
            asymmetry: f64::NAN,
        })
    }

    fn compute(
        out: &mut Work,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, s.n_mo);
        let (mm, qmm) = (m * m, q * m * m);
        let n3 = 3 * s.molecule.natoms() as usize;
        let mut staging = out.staging.take().expect("the staging is home");
        for (host, device) in [(&s.c, &mut out.c), (&s.h, &mut out.h)] {
            staging[..host.len()].copy_from_slice(host);
            staging = held.gpu(0).stream().upload(device, staging)?.sync()?;
        }
        let c = part(&out.c, 0, n * m);
        let mut b = vec![f64::NAN; qmm];
        manager.transform(&s.dims, &s.basis, held, (c, m), (c, m), (None, &mut b))?;
        let h_mo = mul(&s.c, (n, m), true, &mul(&s.h, (n, n), false, &s.c, m), m);

        // f: ⟨h̄, h_MO⟩ + ⟨Λ, O B⟩.
        if let Job::Value { gauge } = &s.job {
            let turned = mul(gauge, (q, q), false, &b, mm);
            out.value = (s.h_bar.iter().zip(&h_mo)).map(|(x, y)| x * y).sum::<f64>()
                + s.lambda
                    .iter()
                    .zip(&turned)
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
            out.staging = Some(staging);
            return Ok(());
        }

        // G = Λ Bᵀ over the pairs, and its asymmetry.
        let g: Vec<f64> = (0..q * q)
            .map(|at| {
                let (k, p) = (at % q, at / q);
                (0..mm).map(|r| s.lambda[k + q * r] * b[p + q * r]).sum()
            })
            .collect();
        out.asymmetry = (0..q * q)
            .map(|at| (g[at] - g[(at % q) * q + at / q]).abs())
            .fold(0.0_f64, f64::max)
            / largest(&g);

        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        staging[..m1.len()].copy_from_slice(&m1);
        staging = held.gpu(0).stream().upload(&mut out.m1, staging)?.sync()?;
        out.staging = Some(staging);
        let spans = out.layout.take().expect("laid out once");
        let x = x_of(&h_mo, &s.h_bar, &b, &s.lambda, (q, m));
        let (sx, hx) = one_electron(s);
        let mut work = vec![f64::NAN; spans.host()];
        out.phi = vec![f64::NAN; n3 * n3 * n3];
        let mut tenants = spans.carve(lease);
        tenants.build(
            manager,
            (&s.dims, (&s.basis, &s.aux), &s.molecule),
            held,
            c,
            part(&out.h, 0, n * n),
            (
                part(&view.read(EriS).metric, 0, q * q),
                part(&out.m1, 0, 3 * q * q),
            ),
            (&sx, &hx),
            &MoAdjoint {
                h_bar: &s.h_bar,
                lambda: ([None, None], &s.lambda),
                x: &x,
            },
            (&mut out.phi, &mut work),
        )
    }

    no_files!();
}

/// The plan of `shared` on gpu0, budgeted and run.
fn plan(shared: Shared) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        work: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(WorkS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The shared data at `molecule` in STO-3G over cc-pVDZ-JKFIT, its
/// orbitals `c` (`n_ao × n_mo`) and `job`; the random adjoint from
/// [`TAKEN`]'s seed.
fn shared(molecule: Molecule, c: Vec<f64>, n_mo: usize, job: Job) -> Shared {
    let (basis, aux) = bases(&molecule, "sto-3g");
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let metric = square(&fb_integrals_host::df_metric::metric(&aux), q);
    let charges = point_charges(&molecule);
    let h: Vec<f64> = (square(&fb_integrals_host::t_kinetic::kinetic(&basis), n).iter())
        .zip(square(
            &fb_integrals_host::v_potential_en::potential_en(&basis, &charges),
            n,
        ))
        .map(|(t, v)| t + v)
        .collect();
    Shared {
        h_bar: symmetric_blocks(TAKEN.seed + 1, 1, n_mo),
        lambda: symmetric_blocks(TAKEN.seed + 2, q, n_mo),
        basis,
        aux,
        dims,
        molecule,
        metric,
        h,
        c,
        n_mo,
        job,
    }
}

/// The reference orbitals C₀ = S₀^−½ U at the skew water in STO-3G.
fn reference_orbitals() -> (Vec<f64>, usize) {
    let (basis, _) = bases(&water(&SKEW_WATER), "sto-3g");
    let n = basis.nao_sphe() as usize;
    let s = square(&fb_integrals_host::s_overlap::overlap(&basis), n);
    (
        mul(
            &inverse_sqrt(&s, n),
            (n, n),
            false,
            &rotation(TAKEN.seed, n),
            n,
        ),
        n,
    )
}

/// f at `at`: C₀ carried there by Löwdin, B turned into the reference's
/// gauge.
fn value_at(at: &[f64]) -> f64 {
    let (c0, n) = reference_orbitals();
    let molecule = water(at);
    let (basis, aux) = bases(&molecule, "sto-3g");
    let q = aux.nao_sphe() as usize;
    let s = square(&fb_integrals_host::s_overlap::overlap(&basis), n);
    let carried = mul(&c0, (n, n), true, &mul(&s, (n, n), false, &c0, n), n);
    let c = mul(&c0, (n, n), false, &inverse_sqrt(&carried, n), n);
    let (_, aux0) = bases(&water(&SKEW_WATER), "sto-3g");
    let l0_inv = lower_inverse(
        &cholesky(&square(&fb_integrals_host::df_metric::metric(&aux0), q), q),
        q,
    );
    let metric = square(&fb_integrals_host::df_metric::metric(&aux), q);
    // m = L₀⁻¹ M L₀⁻ᵀ, then O = m^−½ L₀⁻¹ L.
    let l0_inv_t = transpose(&l0_inv, q);
    let m = mul(
        &l0_inv,
        (q, q),
        false,
        &mul(&metric, (q, q), false, &l0_inv_t, q),
        q,
    );
    let gauge = mul(
        &inverse_sqrt(&m, q),
        (q, q),
        false,
        &mul(&l0_inv, (q, q), false, &cholesky(&metric, q), q),
        q,
    );
    plan(shared(molecule, c, n, Job::Value { gauge }))
        .output(WorkS)
        .value
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// One evaluation's rounding, ε_f = 64 ε |f| (module docs).
fn rounding(f: f64) -> f64 {
    64.0 * f64::EPSILON * f.abs()
}

/// The two directions, unit, in the water's nine coordinates.
fn directions() -> [Vec<f64>; 2] {
    TAKEN
        .directions
        .map(|seed| fd::direction(seed, SKEW_WATER.len()))
}

/// Φ contracted with u and v on its first two indices against the
/// committed Richardson value, each element within twice its error bar;
/// f at the skew water is its guard (module docs).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_third_derivative_is_the_third_difference_of_its_functional() {
    let reference = fd::read(TEST, &TAKEN, CASE);
    let moved = fd::guard(TEST, &reference, &[value_at(&SKEW_WATER)], GUARD_BAR);
    let (c0, n) = reference_orbitals();
    let start = std::time::Instant::now();
    let plan = plan(shared(water(&SKEW_WATER), c0, n, Job::Random));
    let out = plan.output(WorkS);
    println!("the evaluation: {:.2} s", start.elapsed().as_secs_f64());
    let phi = &out.phi;
    let n3 = SKEW_WATER.len();
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    let [u, v] = directions();
    let along: Vec<f64> = (0..n3)
        .map(|z| {
            (0..n3)
                .flat_map(|x| (0..n3).map(move |y| (x, y)))
                .map(|(x, y)| u[x] * v[y] * phi[at(x, y, z)])
                .sum()
        })
        .collect();
    let (want, bar) = (&reference.difference[0], &reference.difference[1]);
    let mut asymmetry = 0.0_f64;
    let mut sum_rule = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let e = phi[at(x, y, z)];
                for p in [
                    at(x, z, y),
                    at(y, x, z),
                    at(y, z, x),
                    at(z, x, y),
                    at(z, y, x),
                ] {
                    asymmetry = asymmetry.max((e - phi[p]).abs());
                }
            }
            for k in 0..3 {
                let s: f64 = (0..n3 / 3).map(|a| phi[at(x, y, 3 * a + k)]).sum();
                sum_rule = sum_rule.max(s.abs());
            }
        }
    }
    let (mut worst, mut worst_at) = (0.0_f64, 0);
    for z in 0..n3 {
        let ratio = (along[z] - want[z]).abs() / (2.0 * bar[z]);
        println!(
            "z {z}: Φ(u, v, z) {:+.9e}, difference {:+.9e}, off {:.2e}, bar {:.2e}",
            along[z],
            want[z],
            (along[z] - want[z]).abs(),
            2.0 * bar[z]
        );
        if ratio > worst {
            (worst, worst_at) = (ratio, z);
        }
    }
    println!(
        "f moved {moved:.2e} since the reference; G's asymmetry {:.3e} of its largest; max|Φ|          {:.6e}, asymmetry {asymmetry:.2e}, largest sum over atoms {sum_rule:.2e}; worst          {worst:.3} of its bar at z {worst_at}",
        out.asymmetry,
        largest(phi),
    );
    assert!(
        out.asymmetry >= GAUGE,
        "G is too near symmetric ({:e}) to test the gauge",
        out.asymmetry
    );
    assert!(
        worst <= 1.0,
        "Φ(u, v, {worst_at}) is {:e} off the third difference, over twice its error bar {:e}",
        (along[worst_at] - want[worst_at]).abs(),
        bar[worst_at]
    );
}

/// Writes `adjoint_xyz_device_fd.json`: f at the skew water, and for every
/// coordinate z the Richardson value of the mixed third difference along
/// u, v and z, its error bar and the ratio (module docs), after the noise
/// and ratio checks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let h = TAKEN.h;
    let n3 = SKEW_WATER.len();
    let [u, v] = directions();
    let start = std::time::Instant::now();
    let f0 = value_at(&SKEW_WATER);
    let again = value_at(&SKEW_WATER);
    println!(
        "one evaluation: {:.2} s",
        start.elapsed().as_secs_f64() / 2.0
    );
    let epsilon = rounding(f0);
    assert!(
        (f0 - again).abs() <= epsilon,
        "two evaluations differ by {:e}, over ε_f {epsilon:e}",
        (f0 - again).abs()
    );
    let third = |s: f64, z: usize| -> f64 {
        let mut sum = 0.0;
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                for c in [-1.0, 1.0] {
                    let mut at = SKEW_WATER.to_vec();
                    for (i, x) in at.iter_mut().enumerate() {
                        *x += s * (a * u[i] + b * v[i]);
                    }
                    at[z] += s * c;
                    sum += a * b * c * value_at(&at);
                }
            }
        }
        sum / (8.0 * s * s * s)
    };
    let (mut value, mut bar, mut ratio) = (vec![0.0; n3], vec![0.0; n3], vec![0.0; n3]);
    let floor = 100.0 * (1.0 + 0.125) * epsilon / (h * h * h);
    let (mut checked, mut worst) = (0, 4.0_f64);
    for z in 0..n3 {
        let (t1, t2, t4) = (third(h, z), third(2.0 * h, z), third(4.0 * h, z));
        let (r1, r2) = ((4.0 * t1 - t2) / 3.0, (4.0 * t2 - t4) / 3.0);
        value[z] = r1;
        bar[z] = (r1 - r2).abs() + 1.375 * epsilon / (h * h * h);
        ratio[z] = (t2 - t4) / (t1 - t2);
        if (t1 - t2).abs() > floor {
            checked += 1;
            if (ratio[z] - 4.0).abs() > (worst - 4.0).abs() {
                worst = ratio[z];
            }
        }
        println!(
            "z {z}: T {t1:+.9e} {t2:+.9e} {t4:+.9e}, R {r1:+.9e}, bar {:.2e}, ratio {:.4}",
            bar[z], ratio[z]
        );
    }
    println!("ε_f {epsilon:.2e}; ratio {worst:.4} at worst over {checked} elements");
    assert!(checked > 0, "no element is over the ratio check's floor");
    assert!(
        (worst - 4.0).abs() <= RATIO,
        "the ratio {worst} is not 4 within {RATIO}: the step is not in the s² regime"
    );
    let cases = BTreeMap::from([(
        CASE.to_owned(),
        fd::Case {
            value: vec![f0],
            difference: vec![value, bar, ratio],
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}
