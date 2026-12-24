//! `fb_mcscf::adjoint_xy::Tenants::build` (tier 4): Φ_xy = Σ h̄ h^xy +
//! Σ Λ B^xy, its device part plus the host's four second-derivative
//! integrals at its AO forms.
//!
//! - **Against the second difference of its functional**: on a skew water
//!   in STO-3G over cc-pVDZ-JKFIT, at orthonormal orbitals C₀ = S₀^−½ U, U
//!   a seeded random rotation, and a seeded random symmetric (h̄, Λ), every
//!   element within 1e-7 of the reference's largest of the committed
//!   second difference of f(R) = ⟨h̄, h_MO(R)⟩ + ⟨Λ, B_MO(R)⟩ along the
//!   stated path, the test's own and dense: at each displaced geometry
//!   C(R) = C₀ (C₀ᵀ S(R) C₀)^−½, h_MO = C(R)ᵀ h(R) C(R), and B_MO the
//!   manager's fitted rows over C(R) turned into the reference's
//!   symmetric-square-root gauge, O B, O = (L₀⁻¹ M(R) L₀⁻ᵀ)^−½ L₀⁻¹ L(R)
//!   with L(R) the factor of M(R) and L₀ the reference's. The difference
//!   is fourth order: the diagonal's five-point stencil and the mixed
//!   elements' Richardson of the four-point stencil at h and 2h, at
//!   h = 2.5e-4 bohr. The fit's metric makes f's higher derivatives large
//!   (the ladder's worst element missed Φ by 4.4 at h = 5e-3 and by 0.33 at
//!   2.5e-3, the h⁴ rate), so the step is small: its truncation, about
//!   3e-5 hartree/bohr² by that rate, and its rounding, about 64 ε |f| /
//!   12 h² with |f| ≈ 60 over evaluations each summing `n_aux n_mo²`
//!   terms, are each under the bar, 1e-7 of a largest element near 1e3
//!   (`docs/nevpt2_hessian.md`, "The bars"). f at the skew water is the
//!   reference's guard.
//! - **Symmetric**: Φ against its transpose within 1e-10 of its largest
//!   element: the Gram matrices are symmetric by construction but for
//!   rounding, the kernels' Hessians to their summation order.
//! - **At the CASSCF energy's own adjoint** it is E_xy less its integral
//!   curvature: on `casscf_hessian.json`'s `h2o_631g` (6-31G /
//!   cc-pVDZ-JKFIT CAS(4,4) over three core orbitals, at its committed
//!   orbitals and root), with h̄ = D and Λ_Q = Σ_rs Γ_pqrs B_Q,rs over the
//!   occupied orbitals, Φ plus the curvature Σ Γ B^x B^y (B^x the total
//!   first derivative, `transform_derivative`'s W^x plus the connection's
//!   τ^x B + B τ^x, on the host) and V_nn's is the fixture's E_xy within
//!   1e-8 hartree/bohr², `exy_device.rs`'s bar for the same quantity
//!   (`docs/casscf_hessian.md`, "The bars").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_hessian};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::gradient::MoAdjoint;
use fb_recipes::davidson::jacobi;

use crate::common;
use common::{fd, pyscf_rows};

/// The test file, whose references are `tests/data/adjoint_xy_device_fd.json`.
const TEST: &str = "adjoint_xy_device";
/// The one case of the reference file.
const CASE: &str = "h2o_skew_sto3g";
/// The step, bohr, the data's seed and no direction: the reference is
/// every coordinate pair's element.
const TAKEN: fd::Taken = fd::Taken {
    h: 2.5e-4,
    seed: 3346,
    directions: [0, 0],
};
/// Every element against the second difference, relative to its largest.
const DIFFERENCE_BAR: f64 = 1e-7;
/// Φ against its transpose, relative to its largest element.
const SYMMETRY_BAR: f64 = 1e-10;
/// f at the skew water against the reference's, hartree: the transform's
/// and the gauge's rounding over `n_aux n_mo²` terms of order one.
const GUARD_BAR: f64 = 1e-10;
/// At the CASSCF adjoint, against the fixture's E_xy, hartree/bohr².
const CASSCF_BAR: f64 = 1e-8;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The skew water's coordinates, bohr, `3 A + k`.
const SKEW_WATER: [f64; 9] = [0.0, 0.0, 0.0, 1.43, 0.21, -1.07, -1.38, 0.35, -1.12];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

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

/// The CASSCF point: its core and active orbitals and its root's strings
/// and vector.
struct Casscf {
    n_core: usize,
    n_act: usize,
    alpha: StringSet,
    beta: StringSet,
    ci: Vec<f64>,
}

/// What a plan's step computes.
enum Job {
    /// f at the orbitals, with O turning the manager's B into the
    /// reference's gauge.
    Value { gauge: Vec<f64> },
    /// Φ at the random adjoint.
    Random,
    /// Φ and the curvature at the CASSCF energy's adjoint.
    Casscf(Box<Casscf>),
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
    /// The random adjoint, h̄ and Λ (unused by the CASSCF job).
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

/// The two string sets' tenants on gpu0.
type StringSpans = (Span<u64>, Span<u64>);

/// What the work step leaves.
struct Work {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    /// The skeleton's tenants, then the CASSCF job's records' start and
    /// its two string sets'.
    layout: Option<(adjoint_xy::Spans, (usize, usize), StringSpans)>,
    /// f, the Value job's.
    value: f64,
    /// Φ whole (the device part and the host's four terms), the CASSCF
    /// job's curvature, each at `x 3 n_atom + y`.
    phi: Vec<f64>,
    curvature: Vec<f64>,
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

/// D over every orbital and Γ over the occupied ones, `(p, q, r, s)` at
/// `p + o (q + o (r + o s))`, from the active γ and Γ: the closed core's
/// part, its exchange with γ, and Γ.
fn occupied(cas: &Casscf, m: usize, gamma: &[f64], gamma2: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (nc, a) = (cas.n_core, cas.n_act);
    let o = nc + a;
    let at = |p: usize, q: usize, r: usize, s: usize| p + o * (q + o * (r + o * s));
    let mut d = vec![0.0; m * m];
    let mut g = vec![0.0; o.pow(4)];
    for i in 0..nc {
        d[i + m * i] = 2.0;
        for j in 0..nc {
            g[at(i, i, j, j)] += 4.0;
            g[at(i, j, j, i)] -= 2.0;
        }
        for t in 0..a {
            for u in 0..a {
                let (tt, uu, v) = (nc + t, nc + u, gamma[t + a * u]);
                g[at(i, i, tt, uu)] += 2.0 * v;
                g[at(tt, uu, i, i)] += 2.0 * v;
                g[at(i, tt, uu, i)] -= v;
                g[at(tt, i, i, uu)] -= v;
            }
        }
    }
    for t in 0..a {
        for u in 0..a {
            d[nc + t + m * (nc + u)] = gamma[t + a * u];
            for v in 0..a {
                for w in 0..a {
                    g[at(nc + t, nc + u, nc + v, nc + w)] = gamma2[t + a * (u + a * (v + a * w))];
                }
            }
        }
    }
    (d, g)
}

/// `Σ_rs Γ_pqrs B_Q,rs` over the occupied p, q of `o`, for B over `m`
/// orbitals in [`EriManager::transform`]'s layout, zero elsewhere.
fn contract(g: &[f64], b: &[f64], (q, m, o): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; q * m * m];
    for qq in 0..o {
        for p in 0..o {
            for s in 0..o {
                for r in 0..o {
                    let v = g[p + o * (qq + o * (r + o * s))];
                    if v == 0.0 {
                        continue;
                    }
                    let (to, from) = (q * (p + m * qq), q * (r + m * s));
                    for k in 0..q {
                        out[to + k] += v * b[from + k];
                    }
                }
            }
        }
    }
    out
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
            _ => adjoint_xy::least(&s.dims, &s.aux, s.n_mo, gpus),
        };
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Work> {
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, s.n_mo);
        let atoms = s.molecule.natoms() as usize;
        let (a, dim) = match &s.job {
            Job::Casscf(cas) => (cas.n_act, cas.alpha.count() * cas.beta.count()),
            _ => (1, 1),
        };
        let layout = if let Job::Value { .. } = s.job {
            None
        } else {
            adjoint_xy::fits(&s.dims, &s.aux, m, budget.gpus(), None)?;
            let spans = adjoint_xy::Spans::new(&s.dims, atoms, m, atoms);
            let past = spans.gpu0();
            let records = EriManager::transform_derivative_scratch(&s.dims, past);
            let (mut device, mut pinned) = (Layout::new(), Layout::new());
            let _: Span<u8> = device.span(records.0);
            let _: Span<u8> = pinned.span(records.1);
            let sets = match &s.job {
                Job::Casscf(cas) => (
                    device.span(DeviceStringSet::staging_len(&cas.alpha)),
                    device.span(DeviceStringSet::staging_len(&cas.beta)),
                ),
                _ => (device.span(0), device.span(0)),
            };
            budget.scratch(0, Kind::Device, device.bytes());
            budget.scratch(0, Kind::Pinned, pinned.bytes());
            for gpu in 1..budget.gpus() {
                let (d, p) = spans.others();
                budget.scratch(gpu, Kind::Device, d);
                budget.scratch(gpu, Kind::Pinned, p);
            }
            Some((spans, past, sets))
        };
        let strings = match &s.job {
            Job::Casscf(cas) => DeviceStringSet::staging_len(&cas.alpha)
                .max(DeviceStringSet::staging_len(&cas.beta)),
            _ => 1,
        };
        lock_eri_and_every_gpu(budget);
        let casscf = matches!(s.job, Job::Casscf(_));
        Ok(Work {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            m1: budget.device(0, 3 * q * q),
            roots: budget.device(0, dim),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            slab: budget.device(0, if casscf { 3 * atoms * q * m * m } else { 1 }),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        3 * q * q,
                        dim,
                        a.pow(4),
                        3 * atoms * q * m * m,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(1),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
            layout,
            value: f64::NAN,
            phi: Vec::new(),
            curvature: Vec::new(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "each job, piece by piece")]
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

        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        staging[..m1.len()].copy_from_slice(&m1);
        staging = held.gpu(0).stream().upload(&mut out.m1, staging)?.sync()?;
        let (spans, past, sets) = out.layout.take().expect("laid out once");

        // The adjoint: the random one, or the CASSCF energy's.
        let (h_bar, lambda, gamma_occ) = match &s.job {
            Job::Casscf(cas) => {
                let (a, dim) = (cas.n_act, cas.alpha.count() * cas.beta.count());
                let mut device = (
                    DeviceStringSet::new(lease.device(0, sets.0), &cas.alpha),
                    DeviceStringSet::new(lease.device(0, sets.1), &cas.beta),
                );
                let mut strings = out.strings_staging.take().expect("the staging is home");
                for (set, host) in [(&mut device.0, &cas.alpha), (&mut device.1, &cas.beta)] {
                    strings = set.upload(held.gpu(0).stream(), host, strings)?.sync()?;
                }
                out.strings_staging = Some(strings);
                staging[..dim].copy_from_slice(&cas.ci[..dim]);
                staging = held
                    .gpu(0)
                    .stream()
                    .upload(&mut out.roots, staging)?
                    .sync()?;
                rdm::rdm12(
                    held.gpu(0),
                    (&device.0, &device.1),
                    CiLayout::Full,
                    &[1.0],
                    &part(&out.roots, 0, dim),
                    &mut part_mut(&mut out.gamma, 0, a * a),
                    &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                    &mut out.rdm_scratch,
                )?;
                let gpu = held.gpu(0);
                staging = gpu.stream().download(staging, &out.gamma)?.sync()?;
                let gamma = staging[..a * a].to_vec();
                staging = gpu.stream().download(staging, &out.gamma2)?.sync()?;
                let gamma2 = staging[..a.pow(4)].to_vec();
                let (d, g) = occupied(cas, m, &gamma, &gamma2);
                let raw = contract(&g, &b, (q, m, cas.n_core + a));
                // Λ_Q symmetric to rounding; made exactly so.
                let mut lambda = raw.clone();
                for r in 0..m {
                    for p in 0..m {
                        for k in 0..q {
                            lambda[k + q * (p + m * r)] =
                                0.5 * (raw[k + q * (p + m * r)] + raw[k + q * (r + m * p)]);
                        }
                    }
                }
                (d, lambda, Some(g))
            }
            _ => (s.h_bar.clone(), s.lambda.clone(), None),
        };
        let x = x_of(&h_mo, &h_bar, &b, &lambda, (q, m));

        let (sx, hx) = one_electron(s);
        let mut skeleton = (
            vec![f64::NAN; n3 * n3],
            vec![f64::NAN; n * n],
            vec![f64::NAN; n * n],
            vec![f64::NAN; q * q],
        );
        let mut tenants = spans.carve(lease);
        tenants.build(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            c,
            part(&out.h, 0, n * n),
            (
                part(&view.read(EriS).metric, 0, q * q),
                part(&out.m1, 0, 3 * q * q),
            ),
            (&sx, &hx),
            &MoAdjoint {
                h_bar: &h_bar,
                lambda: ([None, None], &lambda),
                x: &x,
            },
            Skeleton {
                phi: &mut skeleton.0,
                density: &mut skeleton.1,
                weight: &mut skeleton.2,
                w: &mut skeleton.3,
            },
        )?;
        let charges = point_charges(&s.molecule);
        let terms = [
            kinetic_hessian(&s.basis, &skeleton.1),
            potential_en_hessian(&s.basis, &charges, &skeleton.1),
            overlap_hessian(&s.basis, &skeleton.2),
            metric_hessian(&s.aux, &skeleton.3),
        ];
        out.phi = (0..n3 * n3)
            .map(|at| skeleton.0[at] + terms.iter().map(|t| t[at]).sum::<f64>())
            .collect();

        // The curvature Σ Γ B^x B^y, B^x = W^x + τ^x B + B τ^x.
        if let (Job::Casscf(cas), Some(g)) = (&s.job, gamma_occ) {
            let atoms = s.molecule.natoms() as usize;
            let mut records = ResidentScratch::new(lease, past);
            manager.transform_derivative(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut records,
                0..atoms,
                (c, m),
                (c, m),
                part(&out.m1, 0, 3 * q * q),
                (&mut out.slab, atoms),
                |_, _, _| Ok(()),
            )?;
            staging = held.gpu(0).stream().download(staging, &out.slab)?.sync()?;
            let o = cas.n_core + cas.n_act;
            let n2 = n * n;
            let totals: Vec<Vec<f64>> = (0..n3)
                .map(|x| {
                    let s_mo = mul(
                        &s.c,
                        (n, m),
                        true,
                        &mul(&sx[x * n2..(x + 1) * n2], (n, n), false, &s.c, m),
                        m,
                    );
                    let mut t = staging[x * qmm..(x + 1) * qmm].to_vec();
                    for r in 0..m {
                        for p in 0..m {
                            for z in 0..m {
                                let (tau_pz, tau_zr) =
                                    (-0.5 * s_mo[p + m * z], -0.5 * s_mo[z + m * r]);
                                for k in 0..q {
                                    t[k + q * (p + m * r)] += tau_pz * b[k + q * (z + m * r)]
                                        + b[k + q * (p + m * z)] * tau_zr;
                                }
                            }
                        }
                    }
                    t
                })
                .collect();
            let contracted: Vec<Vec<f64>> =
                totals.iter().map(|t| contract(&g, t, (q, m, o))).collect();
            out.curvature = (0..n3 * n3)
                .map(|at| {
                    let (x, y) = (at / n3, at % n3);
                    totals[x]
                        .iter()
                        .zip(&contracted[y])
                        .map(|(u, v)| u * v)
                        .sum()
                })
                .collect();
        }
        out.staging = Some(staging);
        Ok(())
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

/// The shared data at `molecule` in `orbital` over cc-pVDZ-JKFIT, its
/// orbitals `c` (`n_ao × n_mo`) and `job`; the random adjoint from
/// [`TAKEN`]'s seed.
fn shared(molecule: Molecule, orbital: &str, c: Vec<f64>, n_mo: usize, job: Job) -> Shared {
    let (basis, aux) = bases(&molecule, orbital);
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
    plan(shared(molecule, "sto-3g", c, n, Job::Value { gauge }))
        .output(WorkS)
        .value
}

/// Φ at the skew water and the random adjoint.
fn random_phi() -> Vec<f64> {
    let (c0, n) = reference_orbitals();
    plan(shared(water(&SKEW_WATER), "sto-3g", c0, n, Job::Random))
        .output(WorkS)
        .phi
        .clone()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// Every element of Φ against the committed second difference, within
/// 1e-7 of the reference's largest; f at the skew water is its guard.
///
/// Slow: `at_the_casscf_adjoint_the_skeleton_is_e_xy_less_its_curvature` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skeleton_is_the_second_difference_of_its_functional() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = fd::read(TEST, &TAKEN, CASE);
    let moved = fd::guard(TEST, &reference, &[value_at(&SKEW_WATER)], GUARD_BAR);
    let phi = random_phi();
    let n3 = SKEW_WATER.len();
    let want: Vec<f64> = reference.difference.concat();
    let scale = largest(&want);
    let worst = (0..n3 * n3).fold((0.0_f64, 0), |(w, at), i| {
        let off = (phi[i] - want[i]).abs();
        if off > w { (off, i) } else { (w, at) }
    });
    println!(
        "f moved {moved:.2e} since the reference; max |Φ| {scale:.6e}, worst miss {:.3e} at ({}, {}), \
         {:.3e} of it",
        worst.0,
        worst.1 / n3,
        worst.1 % n3,
        worst.0 / scale
    );
    assert!(
        worst.0 <= DIFFERENCE_BAR * scale,
        "Φ misses the second difference by {:e} of its largest element",
        worst.0 / scale
    );
}

/// Φ against its transpose, within 1e-10 of its largest element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skeleton_is_symmetric() {
    let phi = random_phi();
    let n3 = SKEW_WATER.len();
    let asymmetry = (0..n3 * n3).fold(0.0_f64, |w, at| {
        w.max((phi[at] - phi[(at % n3) * n3 + at / n3]).abs())
    });
    let scale = largest(&phi);
    println!("max |Φ| {scale:.6e}, asymmetry {asymmetry:.3e}");
    assert!(
        asymmetry <= SYMMETRY_BAR * scale,
        "Φ's asymmetry is {:e} of its largest element",
        asymmetry / scale
    );
}

/// At the CASSCF energy's own adjoint, Φ plus the integral curvature and
/// V_nn's is the fixture's E_xy within 1e-8 hartree/bohr².
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_the_casscf_adjoint_the_skeleton_is_e_xy_less_its_curvature() {
    let read = |file: &str| {
        fb_io::npy::read_npy(&data().join(file))
            .expect("the array")
            .data
    };
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2o_631g")
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
        .flat_map(|a| {
            (a["coord"].as_array().expect("a coordinate").iter())
                .map(|v| v.as_f64().expect("a number"))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<f64>>();
    let molecule = water(&atoms);
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (m, n_core, n_act) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = case["nelecas"].as_array().expect("nelecas")[0]
        .as_u64()
        .expect("a count") as usize;
    let array = |arrays: &serde_json::Value, key: &str| {
        read(arrays[key].as_str().expect("the array's file"))
    };
    let raw = array(&case["arrays"], "c");
    let (basis, _) = bases(&molecule, "6-31g");
    let order = pyscf_rows(&basis);
    let rows = order.len();
    let mut c = raw.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..raw.len() / rows {
            c[to + rows * i] = raw[from + rows * i];
        }
    }
    let root = &case["roots"][0]["arrays"];
    let exy = array(root, "exy");
    let cas = Casscf {
        n_core,
        n_act,
        alpha: StringSet::new(n_act, electrons).unwrap(),
        beta: StringSet::new(n_act, electrons).unwrap(),
        ci: array(&case["arrays"], "ci"),
    };
    let plan = plan(shared(
        molecule.clone(),
        "6-31g",
        c,
        m,
        Job::Casscf(Box::new(cas)),
    ));
    let out = plan.output(WorkS);
    let n3 = 3 * molecule.natoms() as usize;
    let nuclear = nuclear_repulsion_hessian(&molecule);
    let mut worst = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            let at = x * n3 + y;
            let got = out.phi[at] + out.curvature[at] + nuclear[at];
            worst = worst.max((got - exy[x + n3 * y]).abs());
        }
    }
    println!(
        "max |E_xy| {:.6e}, max |Φ| {:.6e}, worst miss {worst:.3e}",
        largest(&exy),
        largest(&out.phi)
    );
    assert!(worst <= CASSCF_BAR, "E_xy is missed by {worst:e}");
}

/// Writes `adjoint_xy_device_fd.json`: every element of f's Hessian at the
/// skew water by a fourth-order second difference at [`TAKEN`]'s step (the
/// diagonal's five-point stencil, the mixed elements' Richardson of the
/// four-point stencil at h and 2h), C₀ carried by Löwdin to each displaced
/// geometry and B turned into the reference's gauge; and f there, its
/// guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let h = TAKEN.h;
    let n3 = SKEW_WATER.len();
    let f = |steps: &[(usize, f64)]| {
        let mut at = SKEW_WATER.to_vec();
        for &(x, t) in steps {
            at[x] += t * h;
        }
        value_at(&at)
    };
    let f0 = f(&[]);
    let mut hessian = vec![0.0; n3 * n3];
    for x in 0..n3 {
        let e: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
            .iter()
            .map(|&t| f(&[(x, t)]))
            .collect();
        hessian[x * n3 + x] =
            (-e[0] + 16.0 * e[1] - 30.0 * f0 + 16.0 * e[2] - e[3]) / (12.0 * h * h);
        for y in 0..x {
            let mixed = |k: f64| {
                (f(&[(x, k), (y, k)]) - f(&[(x, k), (y, -k)]) - f(&[(x, -k), (y, k)])
                    + f(&[(x, -k), (y, -k)]))
                    / (4.0 * k * k * h * h)
            };
            let v = (4.0 * mixed(1.0) - mixed(2.0)) / 3.0;
            hessian[x * n3 + y] = v;
            hessian[y * n3 + x] = v;
        }
    }
    let cases = BTreeMap::from([(
        CASE.to_owned(),
        fd::Case {
            value: vec![f0],
            difference: hessian.chunks(n3).map(<[f64]>::to_vec).collect(),
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}
