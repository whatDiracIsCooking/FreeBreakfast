//! `fb_mcscf::gradient` (tier 4): the state-specific DF-CASSCF gradient
//! of `casscf_gradient.json`'s H₂O and skew H₂O, CAS(4,4), cc-pVDZ /
//! cc-pVDZ-JKFIT, from this tree's `solve` converged to ‖g‖ < 1e-9, against
//! PySCF's `df.grad.casscf` (`docs/casscf_gradient.md`, "The bars"). The
//! plan is `solve_device.rs`'s: a step that builds the manager's B, and a
//! step that solves the CASSCF, rebuilds the integrals, the RDMs and the
//! Fock at the solution, and runs [`gradient::build`] at ω = 1.
//!
//! - **Every term and the total to 1e-8 hartree/bohr**
//!   (`cpp-final:test/gtest/mcscf_gradient_gpu.cpp`'s bar): the gradient
//!   is first order in the two solves' residuals, the CASSCF's ‖g‖ under
//!   1e-9 and the CI's floor. The kinetic, potential and overlap terms are
//!   the host's `fb-integrals-host` derivatives at the D and W read back,
//!   as the gradient steps contract them; the two-electron term is the
//!   pass's three-center term plus `metric_gradient` at its W_PQ; the
//!   nuclear repulsion's is ω times its derivative.
//! - **The total's sum over atoms under 1e-9 per component**: translation
//!   invariance, up to the same residuals.
//!
//! H₂O starts from `casscf_start.json`'s committed orbitals. The skew
//! water has none, so it starts from a plain Roothaan DF-RHF over the same
//! manager, its active space PySCF's `sort_mo([2, 3, 5, 6])` as
//! `tools/emit/casscf_gradient_reference.py` picks it; the CASSCF's
//! minimum does not depend on the start's own convergence. Neither case is
//! a slow one: each runs in about a second, under `docs/testing.md`'s
//! 1.5 s ("Slow cases").
//!
//! **A caller's extra MO adjoint** (`docs/nevpt2_gradient.md`, "The
//! derivative pass"; the section above [`AdjointS`]): its part of the
//! Lagrangian's gradient, [`gradient::Tenants::with_adjoint`]'s less
//! [`gradient::Tenants::lagrangian`]'s, against the committed five-point
//! difference of its closed form at 1e-7 hartree/bohr, and at a zero
//! adjoint the Lagrangian's own at 1e-12.
//!
//! **The root pairs** (`docs/nevpt2_gradient.md`, "The QD functional and
//! its Lagrangian"; the section above [`PairsS`]): τ and ζ of
//! [`gradient::Tenants::root_pairs`] held to the stationarity of a model
//! Lagrangian along each equal pair's rotation, and the symmetric
//! combination of transition functionals to the coupling at a one-hot pair
//! and to the sum of the calls at two.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, Density, EriDims, EriManager, GradientInto, JkSum};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::{Options, Solution, Spans};
use fb_recipes::davidson::{ascending, jacobi};

use common::fd;

/// Every term and the total against PySCF's, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The total's sum over atoms, each component.
const TRANSLATION_BAR: f64 = 1e-9;
/// The CASSCF's convergence, the issue's: the gradient is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The solve's energy against the reference's, a sanity check of the
/// minimum: second order in ‖g‖.
const ENERGY_BAR: f64 = 1e-8;
/// The skew start's Roothaan loop stops at this change of its energy.
const START_TOL: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The core weight of a root's functional.
const OMEGA: f64 = 1.0;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("rows").iter())
        .flat_map(floats)
        .collect()
}

/// The terms the test compares, in the reference's names.
const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];

/// One case: the reference's record and, where committed, the start.
struct Case {
    name: String,
    molecule: Molecule,
    energy: f64,
    /// The reference's terms in [`TERMS`]' order, then the total.
    reference: Vec<Vec<f64>>,
    start: Option<Vec<f64>>,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    /// PySCF's `sort_mo` indices of the active orbitals in the start.
    active: Vec<usize>,
}

fn case(name: &str) -> Case {
    let fixture = json("casscf_gradient.json");
    let entry = (fixture["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    assert_eq!(entry["aux_basis"]["name"], "cc-pVDZ-JKFIT");
    assert_eq!(entry["basis"], "cc-pvdz");
    assert_eq!(floats(&entry["weights"]), [1.0]);
    let atoms = (entry["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at = floats(&a["coord"]);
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
    let size = |key: &str| entry[key].as_u64().expect("a size") as usize;
    let root = &entry["roots"][0];
    let mut reference: Vec<Vec<f64>> = TERMS.iter().map(|t| rows(&root["parts"][t])).collect();
    reference.push(rows(&root["total"]));
    let start = entry["from"].as_str().map(|from| {
        let start = &json("casscf_start.json")["cases"][from];
        fb_io::npy::read_npy(&data().join(start["c"].as_str().expect("a file")))
            .expect("the orbitals")
            .data
    });
    Case {
        name: name.to_owned(),
        molecule: Molecule::new(atoms, 0, 1),
        energy: entry["energy"].as_f64().expect("the energy"),
        reference,
        start,
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        active: (floats(&entry["active"]).into_iter())
            .map(|x| x as usize)
            .collect(),
    }
}

/// A packed lower triangle, row p's columns `q <= p` at `p (p + 1) / 2 +
/// q`, as a full square column-major matrix.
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
/// (`b_rows × cols`), A transposed when `t`.
fn mul(a: &[f64], (a_rows, a_cols): (usize, usize), t: bool, b: &[f64], cols: usize) -> Vec<f64> {
    let (rows, inner) = if t {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let at = |i: usize, k: usize| {
        if t {
            a[k + a_rows * i]
        } else {
            a[i + a_rows * k]
        }
    };
    let mut out = vec![0.0; rows * cols];
    for j in 0..cols {
        for k in 0..inner {
            let bkj = b[k + inner * j];
            for i in 0..rows {
                out[i + rows * j] += at(i, k) * bkj;
            }
        }
    }
    out
}

/// The orbitals of `f` over the orthogonalizer `x` (`n × n`): `C = X V`,
/// V the eigenvectors of `Xᵀ F X` in ascending order of energy.
fn roothaan(f: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let mut fx = mul(x, (n, n), true, &mul(f, (n, n), false, x, n), n);
    let mut v = vec![0.0; n * n];
    jacobi(&mut fx, &mut v, n);
    let order = ascending(&fx, n);
    let sorted: Vec<f64> = order
        .iter()
        .flat_map(|&j| v[n * j..n * (j + 1)].to_vec())
        .collect();
    mul(x, (n, n), false, &sorted, n)
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    /// `S^{-1/2}`, square: the skew start's orthogonalizer.
    x: Vec<f64>,
    e_nuc: f64,
    case: Case,
    alpha: StringSet,
    beta: StringSet,
    lwork: usize,
    /// The extra adjoint's step runs the Lagrangian, not E_x alone.
    lagrangian: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    gradient: Slot<GradientOutput>,
    adjoint: Slot<AdjointOutput>,
    pairs: Slot<PairsOutput>,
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

/// The solve's and the gradient's buffers, the layouts of their scratch,
/// and what the step read back.
struct GradientOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    spans: Option<(Spans, gradient::Spans)>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    /// The skew start's G, then D and W.
    g: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    store: Vec<f64>,
    partner: Vec<f64>,
    three_center: Vec<f64>,
    w_pq: Vec<f64>,
    solution: Option<Solution>,
    /// D and W read back, and ‖g‖ at the solution, rebuilt.
    d_host: Vec<f64>,
    w_host: Vec<f64>,
    rebuilt_norm: f64,
}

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

#[derive(Clone, Copy)]
struct GradientS;

impl GradientS {
    /// The gradient's tenants first, where its manager call takes them,
    /// then the solve's.
    fn spans(
        s: &Shared,
        sigma: &SigmaSpans,
        (device, pinned): (&mut Layout, &mut Layout),
    ) -> (Spans, gradient::Spans) {
        let r = &s.case;
        let grad = gradient::Spans::new(&s.dims, s.basis.natoms() as usize, (r.n_mo, r.n_act));
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let solve = Spans::new(
            device,
            pinned,
            &s.dims,
            (sigma, &s.alpha, &s.beta),
            (r.n_mo, r.n_core, r.n_act),
            1,
            // The loop's order or a canonical space's, under it: `lwork`
            // is the largest over them.
            |order| match order <= r.n_mo {
                true => Ok(s.lwork),
                false => Err(Error::config(format!("no syevd at order {order}"))),
            },
        )
        .expect("the layout");
        (solve, grad)
    }

    /// The skew start: a plain Roothaan DF-RHF from the core Hamiltonian,
    /// its J/K the manager's, then PySCF's `sort_mo(active)` order.
    fn start(
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        out: &mut GradientOutput,
        mut staging: PinnedBuf<f64>,
    ) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
        let r = &s.case;
        let n = s.dims.n_ao;
        let occ = r.n_core + r.n_act / 2;
        let mut c = roothaan(&s.h, &s.x, n);
        let mut last = f64::INFINITY;
        let mut converged = false;
        for _ in 0..200 {
            staging = upload(held, &c, &mut out.c, staging)?;
            manager.build_jk(
                &s.dims,
                &s.basis,
                held,
                (&[Density::Occupied(part(&out.c, 0, n * occ), occ)], false),
                &mut [JkSum {
                    j: &[1.0],
                    k: &[-0.5],
                    into: part_mut(&mut out.g, 0, n * n),
                }],
            )?;
            let g;
            (g, staging) = download(held, &out.g, n * n, staging)?;
            let f: Vec<f64> = s.h.iter().zip(&g).map(|(h, g)| h + g).collect();
            let energy: f64 = (0..n * n)
                .map(|at| {
                    let (p, q) = (at % n, at / n);
                    let d: f64 = (0..occ).map(|i| 2.0 * c[p + n * i] * c[q + n * i]).sum();
                    0.5 * d * (s.h[at] + f[at])
                })
                .sum();
            c = roothaan(&f, &s.x, n);
            if (energy - last).abs() < START_TOL {
                converged = true;
                break;
            }
            last = energy;
        }
        assert!(converged, "{}: the start's Roothaan loop", r.name);
        let core = (0..r.n_mo).filter(|i| !r.active.contains(i)).take(r.n_core);
        let rest = (0..r.n_mo).filter(|i| !r.active.contains(i)).skip(r.n_core);
        let order: Vec<usize> = core.chain(r.active.iter().copied()).chain(rest).collect();
        let sorted = order
            .iter()
            .flat_map(|&j| c[n * j..n * (j + 1)].to_vec())
            .collect();
        Ok((sorted, staging))
    }
}

impl Step<Run> for GradientS {
    const NAME: &'static str = "gradient";
    type Output = GradientOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<GradientOutput> {
        &bus.gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.case;
        let o = r.n_core + r.n_act;
        let calls = [
            EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING),
            EriManager::jk_least(&s.dims, (Some(o), 1), (2, RING)),
            gradient::least(&s.dims, &s.aux, o, gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.case;
        let (m, a, o) = (r.n_mo, r.n_act, r.n_core + r.n_act);
        gradient::fits(&s.dims, &s.aux, o, budget.gpus(), None)?;
        let count = Pairs::new(m, r.n_core, a)?.count();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The gradient's tenants first: the manager's sit at the start of
        // gpu0's region; the tables after them, sized by a sigma laid out
        // apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let dim = sizing.dim(CiLayout::Full);
        let spans = Self::spans(s, &sizing, (&mut device, &mut pinned));
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (d, p) = spans.1.others();
            budget.scratch(gpu, Kind::Device, d);
            budget.scratch(gpu, Kind::Pinned, p);
        }
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let n_atom = s.basis.natoms() as usize;
        Ok(GradientOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            vectors: budget.device(0, dim),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            g: budget.device(0, n * n),
            d: budget.device(0, n * n),
            w: budget.device(0, n * n),
            staging: Some(budget.pinned(0, [n * m, n * n, count, 2].into_iter().max().unwrap())),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            store: vec![f64::NAN; q * o * o],
            partner: vec![f64::NAN; q * o * o],
            three_center: vec![f64::NAN; 3 * n_atom],
            w_pq: vec![f64::NAN; q * q],
            spans: Some(spans),
            solution: None,
            d_host: Vec::new(),
            w_host: Vec::new(),
            rebuilt_norm: f64::NAN,
            tables: Some(tables),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the solve, the rebuild and the gradient"
    )]
    fn compute(
        out: &mut GradientOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.case;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = t.sigma.dim(CiLayout::Full);
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let c = match &r.start {
            Some(c) => c.clone(),
            None => {
                let c;
                (c, staging) = Self::start(s, manager, held, out, staging)?;
                c
            }
        };
        staging = upload(held, &c, &mut out.c, staging)?;

        let (spans, grad_spans) = out.spans.take().expect("the layout is home");
        let mut tenants = spans.carve(lease);
        let options = Options {
            conv_tol_grad: CONV_TOL_GRAD,
            ..Options::default()
        };
        let solution = tenants.solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), s.e_nuc),
            (&mut t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&[1.0], &options),
            None,
            (&mut out.c, &mut out.vectors),
        )?;

        // The integrals, the RDMs and F at the solution, nothing of the
        // loop's.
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
            (r.n_core, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let len = out.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &[1.0],
            &part(&out.vectors, 0, dim),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut out.rdm_scratch, 0, len),
        )?;
        let [inactive, active, generalized, g_packed] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(g_packed, 0, count),
        };
        (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (r.n_core, a),
            (e_core, &into),
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        let g;
        (g, staging) = download(held, &out.matrices[3], count, staging)?;
        out.rebuilt_norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();

        // The gradient's densities and pass, at the solution's own RDMs.
        gradient::build(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (lease, grad_spans),
            (part(&out.c, 0, n * m), m),
            (r.n_core, a),
            (&solution.gamma, &solution.gamma2, OMEGA),
            part(&out.matrices[2], 0, m * m),
            (&mut out.store, &mut out.partner),
            (&mut out.d, &mut out.w),
            GradientInto {
                three_center: &mut out.three_center,
                w: &mut out.w_pq,
                exchange: None,
            },
        )?;
        (out.d_host, staging) = download(held, &out.d, n * n, staging)?;
        (out.w_host, staging) = download(held, &out.w, n * n, staging)?;
        out.staging = Some(staging);
        out.solution = Some(solution);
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

/// The plan of `name` on gpu0, budgeted and run.
fn run(name: &str) -> Plan<Run> {
    plan(case(name), "cc-pvdz", Which::Gradient)
}

/// Which step a plan runs beside the manager's.
#[derive(Clone, Copy, PartialEq)]
enum Which {
    /// The state-specific gradient's.
    Gradient,
    /// The extra adjoint's, running the Lagrangian when it is true.
    Adjoint(bool),
    /// The root pairs' and the symmetric combination's.
    Pairs,
}

/// The plan of `case` in the orbital basis `orbital` on gpu0, budgeted and
/// run: `which`'s step beside the manager's.
fn plan(case: Case, orbital: &str, which: Which) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let name = case.name.clone();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&case.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(orbital).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(n, case.n_mo, "{name}: C is square");
    let metric = square(&fb_integrals_host::df_metric::metric(&aux), q);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&case.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let h: Vec<f64> = (square(&kinetic, n).iter())
        .zip(square(&potential, n))
        .map(|(t, v)| t + v)
        .collect();
    // S^{-1/2} = U s^{-1/2} Uᵀ.
    let mut overlap = square(&fb_integrals_host::s_overlap::overlap(&basis), n);
    let mut u = vec![0.0; n * n];
    jacobi(&mut overlap, &mut u, n);
    let mut scaled = u.clone();
    for j in 0..n {
        let f = overlap[j + n * j].sqrt().recip();
        scaled[n * j..n * (j + 1)].iter_mut().for_each(|v| *v *= f);
    }
    let x = mul(&scaled, (n, n), false, &transpose(&u, n), n);
    let e_nuc = nuclear_repulsion_energy(&case.molecule);
    let electrons = case.n_act / 2;
    let alpha = StringSet::new(case.n_act, electrons).unwrap();
    let beta = StringSet::new(case.n_act, electrons).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        // The loop's order, and the canonical core's and virtuals'.
        let virtuals = case.n_mo - case.n_core - case.n_act;
        let orders = [case.n_mo, case.n_core, virtuals].into_iter();
        let orders = orders.filter(|&k| k > 0);
        fb_core_gpu::device::syevd_lwork(orders, |k| gpu.syevd_lwork(k)).unwrap()
    };
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            x,
            e_nuc,
            case,
            alpha,
            beta,
            lwork,
            lagrangian: which == Which::Adjoint(true),
        },
        eri: Slot::new(),
        gradient: Slot::new(),
        adjoint: Slot::new(),
        pairs: Slot::new(),
    });
    let mut dag = Dag::new();
    match which {
        Which::Gradient => dag.add(EriS).add(GradientS),
        Which::Adjoint(_) => dag.add(EriS).add(AdjointS),
        Which::Pairs => dag.add(EriS).add(PairsS),
    };
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[at / n + n * (at % n)]).collect()
}

/// Every check of one case (the module's list).
fn check(name: &str) {
    let plan = run(name);
    let s = &plan.bus().shared;
    let r = &s.case;
    let out = plan.output(GradientS);
    let sol = out.solution.as_ref().expect("the solution");
    let off = (sol.energy - r.energy).abs();
    println!(
        "{name}: E {:.12} against {:.12}, off {off:.2e}; |g| {:.3e}, rebuilt {:.3e}",
        sol.energy, r.energy, sol.gradient_norm, out.rebuilt_norm
    );
    assert!(off <= ENERGY_BAR, "{name}: the energy is off by {off:e}");
    assert!(
        out.rebuilt_norm < CONV_TOL_GRAD,
        "{name}: |g| {}",
        out.rebuilt_norm
    );

    // The terms, contracted on the host as the gradient steps do.
    let basis = &s.basis;
    let charges = fb_integrals_host::v_potential_en::point_charges(&r.molecule);
    let metric = fb_integrals_host::df_metric_gradient::metric_gradient(&s.aux, &out.w_pq);
    let overlap = fb_integrals_host::s_overlap_gradient::overlap_gradient(basis, &out.w_host);
    let terms: [Vec<f64>; 5] = [
        fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, &out.d_host),
        fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
            basis,
            &charges,
            &out.d_host,
        ),
        overlap.iter().map(|v| -v).collect(),
        (out.three_center.iter().zip(&metric))
            .map(|(g, m)| g + m)
            .collect(),
        (nuclear_repulsion_gradient(&r.molecule).iter())
            .map(|v| OMEGA * v)
            .collect(),
    ];
    let total: Vec<f64> = (0..terms[0].len())
        .map(|i| terms.iter().map(|t| t[i]).sum())
        .collect();
    let named = TERMS.iter().copied().chain(["total"]);
    for ((term, got), want) in named.zip(terms.iter().chain([&total])).zip(&r.reference) {
        let worst = (got.iter().zip(want))
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f64, f64::max);
        let size = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!("{name}: {term:17} off {worst:.2e} (max |g| {size:.2e})");
        assert!(worst <= TERM_BAR, "{name}: {term} is off by {worst:e}");
    }
    for k in 0..3 {
        let sum: f64 = total.iter().skip(k).step_by(3).sum();
        println!("{name}: the total's sum over atoms, component {k}: {sum:.2e}");
        assert!(sum.abs() <= TRANSLATION_BAR, "{name}: translation {k}");
    }
}

/// H₂O CAS(4,4) cc-pVDZ from its committed start.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2o_gradient_matches_pyscfs_df_casscf() {
    check("h2o_ccpvdz");
}

/// The skew H₂O, off symmetry, from its own DF-RHF start.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_h2o_gradient_matches_pyscfs_df_casscf() {
    check("h2o_skew_ccpvdz");
}

// ---------------------------------------------------------------------
// A caller's extra MO adjoint (`docs/nevpt2_gradient.md`, "The derivative
// pass"), on the skew water in 6-31G over cc-pVDZ-JKFIT, CAS(4,4), at the
// Löwdin orbitals C₀ = S^{-1/2} and one root, the functional
//
//     E_x = ⟨h̄, Cᵀ h C⟩ + ½ Σ_k g_k Σ_Q (Σ_xy v_k,xy B_Q,xy)²
//
// of random symmetric h̄ and v_k, B the manager's fitted rows over C on
// both sides: a fitted Coulomb energy of the densities C v_k Cᵀ, so
// invariant to a rotation of the aux index. Its adjoint is h̄, Λ_Q =
// Σ_k g_k (Σ_xy v_k,xy B_Q,xy) v_k and X = 2 h h̄ + 2 Σ_Q B_Q Λ_Q. Along a
// displacement C is carried by Löwdin, C = C₀ (C₀ᵀ S C₀)^{-1/2}, so the
// gradient of E_x is the extra adjoint's part of the Lagrangian's: the
// gradient with it less the gradient without.

/// The test file, whose references are `tests/data/gradient_device_fd.json`.
const TEST: &str = "gradient_device";
/// The one case of the reference file.
const ADJOINT_CASE: &str = "h2o_skew_631g";
/// The difference's step, bohr, the issue's.
const ADJOINT_STEP: f64 = 5e-3;
/// The step, the data's seed and the directions' the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: ADJOINT_STEP,
    seed: 3316,
    directions: [33_161, 33_162],
};
/// The extra adjoint's part against the five-point difference, hartree/bohr:
/// the difference's truncation, `h⁴ E⁽⁵⁾ / 30` at h = 5e-3, and its
/// rounding, `1.5 ε |E_x| / h`, each well under it for an E_x of order 10²
/// (`docs/nevpt2_gradient.md`, "The bars").
const DIFFERENCE_BAR: f64 = 1e-7;
/// The zero adjoint's gradient against the Lagrangian's: the same sums but
/// for the fit's and the pass's order over the widened store, hartree/bohr.
const ZERO_BAR: f64 = 1e-12;
/// E_x at the undisplaced geometry against the reference's, hartree: the
/// transform's rounding over `n_ao²` terms a row at an E_x of order 10².
const GUARD_BAR: f64 = 1e-10;
/// The weights g_k of the two quadratic terms.
const QUADRATIC: [f64; 2] = [1.0, -0.5];

/// The skew water of `casscf_gradient.json`, bohr, CAS(4,4) over one core
/// orbital in 6-31G (13 orbitals), its atoms at `at`.
fn adjoint_case(at: &[f64]) -> Case {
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
    Case {
        name: ADJOINT_CASE.to_owned(),
        molecule: Molecule::new(atoms, 0, 1),
        energy: f64::NAN,
        reference: Vec::new(),
        start: None,
        n_mo: 13,
        n_core: 1,
        n_act: 4,
        active: Vec::new(),
    }
}

/// The skew water's coordinates, `3 A + k`.
const SKEW_WATER: [f64; 9] = [0.0, 0.0, 0.0, 1.43, 0.21, -1.07, -1.38, 0.35, -1.12];

/// The overlap of `case`'s 6-31G, square.
fn overlap_of(case: &Case) -> Vec<f64> {
    let basis = fb_io::basis::resolve_basis("6-31g")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    square(
        &fb_integrals_host::s_overlap::overlap(&basis),
        basis.nao_sphe() as usize,
    )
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

/// The adjoint case at `at` with its orbitals C₀ carried there by Löwdin,
/// C₀ the Löwdin orbitals at the skew water.
fn carried(at: &[f64]) -> Case {
    let n = 13;
    let c0 = inverse_sqrt(&overlap_of(&adjoint_case(&SKEW_WATER)), n);
    let mut case = adjoint_case(at);
    let s = overlap_of(&case);
    let m = mul(&c0, (n, n), true, &mul(&s, (n, n), false, &c0, n), n);
    case.start = Some(mul(&c0, (n, n), false, &inverse_sqrt(&m, n), n));
    case
}

/// `n` uniform numbers in [-1, 1) from `seed`, `fd::direction`'s, scaled
/// back from its unit norm.
fn uniform(seed: u64, n: usize) -> Vec<f64> {
    fd::direction(seed, n)
        .into_iter()
        .map(|v| v * (n as f64).sqrt())
        .collect()
}

/// The symmetric part of `n_mo²` numbers from `seed`, exactly symmetric.
fn symmetric(seed: u64, m: usize) -> Vec<f64> {
    let a = uniform(seed, m * m);
    (0..m * m)
        .map(|at| {
            let (p, q) = (at % m, at / m);
            let (low, high) = (p.min(q), p.max(q));
            0.5 * (a[low + m * high] + a[high + m * low])
        })
        .collect()
}

/// The functional's data from [`TAKEN`]'s seed: h̄ and the v_k.
fn functional_data(m: usize) -> (Vec<f64>, [Vec<f64>; 2]) {
    let seed = TAKEN.seed;
    (
        symmetric(seed, m),
        [symmetric(seed + 1, m), symmetric(seed + 2, m)],
    )
}

/// What the extra adjoint's step leaves: E_x, and with the Lagrangian the
/// gradient (less V_nn's) without the adjoint, with a zero one and with it.
struct AdjointOutput {
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    inactive: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    /// The Lagrangian's tenants, then the two string sets'.
    layout: Option<(gradient::Spans, StringSpans)>,
    b: Vec<f64>,
    energy: f64,
    /// Each gradient's D, W, three-center term and W_PQ: none, zero, extra.
    gradients: Vec<Contracted>,
}

/// The two string sets' tenants on gpu0.
type StringSpans = (Span<u64>, Span<u64>);

/// One Lagrangian's D and W read back, its three-center term and W_PQ.
struct Contracted {
    d: Vec<f64>,
    w: Vec<f64>,
    three_center: Vec<f64>,
    w_pq: Vec<f64>,
}

#[derive(Clone, Copy)]
struct AdjointS;

impl Step<Run> for AdjointS {
    const NAME: &'static str = "adjoint";
    type Output = AdjointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<AdjointOutput> {
        &bus.adjoint
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.case;
        let o = r.n_core + r.n_act;
        let (device, pinned) = gradient::adjoint_least(&s.dims, &s.aux, (o, r.n_mo), gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<AdjointOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.case;
        let (m, a, o) = (r.n_mo, r.n_act, r.n_core + r.n_act);
        gradient::adjoint_fits(&s.dims, &s.aux, (o, m), budget.gpus(), (None, u64::MAX))?;
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let grad = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, r.n_core, a),
            (1, dim),
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (d, p) = grad.others();
            budget.scratch(gpu, Kind::Device, d);
            budget.scratch(gpu, Kind::Pinned, p);
        }
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let staging = [n * m, n * n, count, dim, m * m * a * a]
            .into_iter()
            .max()
            .unwrap();
        Ok(AdjointOutput {
            c: budget.device(0, n * m),
            roots: budget.device(0, dim),
            z_o: budget.device(0, count),
            z_c: budget.device(0, dim),
            inactive: budget.device(0, m * m),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            d: budget.device(0, n * n),
            w: budget.device(0, n * n),
            staging: Some(budget.pinned(0, staging)),
            strings_staging: Some(budget.pinned(0, strings)),
            layout: Some((grad, sets)),
            b: vec![f64::NAN; q * m * m],
            energy: f64::NAN,
            gradients: Vec::new(),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "E_x, its adjoint and three Lagrangians"
    )]
    fn compute(
        out: &mut AdjointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.case;
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = (r.n_mo, r.n_core, r.n_act);
        let o = nc + a;
        let manager = &view.read(EriS).manager;
        let c = r.start.as_ref().expect("the carried orbitals");
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, c, &mut out.c, staging)?;
        let c_part = part(&out.c, 0, n * m);
        manager.transform(
            &s.dims,
            &s.basis,
            held,
            (c_part, m),
            (c_part, m),
            &mut out.b,
        )?;

        // E_x at C: ⟨h̄, Cᵀ h C⟩ + ½ Σ_k g_k Σ_Q u_k,Q², u_k,Q = ⟨v_k, B_Q⟩.
        let (h_bar, v) = functional_data(m);
        let h_mo = mul(c, (n, m), true, &mul(&s.h, (n, n), false, c, m), m);
        let u: Vec<Vec<f64>> = (v.iter())
            .map(|v| {
                (0..q)
                    .map(|k| (0..m * m).map(|xy| v[xy] * out.b[k + q * xy]).sum())
                    .collect()
            })
            .collect();
        out.energy = h_bar.iter().zip(&h_mo).map(|(x, y)| x * y).sum::<f64>()
            + 0.5
                * (QUADRATIC.iter().zip(&u))
                    .map(|(g, u)| g * u.iter().map(|x| x * x).sum::<f64>())
                    .sum::<f64>();
        if !s.lagrangian {
            out.staging = Some(staging);
            return Ok(());
        }

        // Λ_Q = Σ_k g_k u_k,Q v_k and X = 2 h h̄ + 2 Σ_Q B_Q Λ_Q.
        let mut lambda = vec![0.0; q * m * m];
        for ((g, u), v) in QUADRATIC.iter().zip(&u).zip(&v) {
            for xy in 0..m * m {
                for k in 0..q {
                    lambda[k + q * xy] += g * u[k] * v[xy];
                }
            }
        }
        let mut x = mul(&h_mo, (m, m), false, &h_bar, m);
        for y in 0..m {
            for xx in 0..m {
                let mut sum = 0.0;
                for z in 0..m {
                    let (xz, zy) = (q * (xx + m * z), q * (z + m * y));
                    sum += (0..q).map(|k| out.b[xz + k] * lambda[zy + k]).sum::<f64>();
                }
                x[xx + m * y] = 2.0 * (x[xx + m * y] + sum);
            }
        }

        // The solution the Lagrangian is taken at: one root, a unit vector
        // from the seed, and random multipliers. F^I, ppaa and papa are
        // zero: they reach D and W alone, which the widened store does not
        // change, so any values compare.
        let (grad_spans, sets) = out.layout.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, sets.0), &s.alpha),
            DeviceStringSet::new(lease.device(0, sets.1), &s.beta),
        );
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let dim = s.alpha.count() * s.beta.count();
        let count = Pairs::new(m, nc, a)?.count();
        let seed = TAKEN.seed;
        let z_o: Vec<f64> = (fd::direction(seed + 3, count).iter())
            .map(|v| 0.1 * v)
            .collect();
        let z_c: Vec<f64> = (fd::direction(seed + 4, dim).iter())
            .map(|v| 0.1 * v)
            .collect();
        staging = upload(held, &fd::direction(seed + 5, dim), &mut out.roots, staging)?;
        staging = upload(held, &z_o, &mut out.z_o, staging)?;
        staging = upload(held, &z_c, &mut out.z_c, staging)?;
        for zero in [&mut out.inactive, &mut out.ppaa, &mut out.papa] {
            held.gpu(0).stream().zero(zero)?;
        }
        let mut lagrange = grad_spans.carve(lease)?;
        let zeros = (vec![0.0; m * m], vec![0.0; q * m * m]);
        let adjoints = [
            None,
            Some(gradient::MoAdjoint {
                h_bar: &zeros.0,
                lambda: &zeros.1,
                x: &zeros.0,
            }),
            Some(gradient::MoAdjoint {
                h_bar: &h_bar,
                lambda: &lambda,
                x: &x,
            }),
        ];
        let n_atom = s.basis.natoms() as usize;
        for extra in &adjoints {
            let mut three_center = vec![f64::NAN; 3 * n_atom];
            let mut w_pq = vec![f64::NAN; q * q];
            let rows = if extra.is_some() { m } else { o };
            let mut store = vec![f64::NAN; q * rows * m];
            let mut partner = vec![f64::NAN; q * rows * m];
            let sets = (&sets.0, &sets.1);
            let solution = (sets, part(&out.roots, 0, dim), &[1.0][..]);
            let multipliers = (part(&out.z_o, 0, count), part(&out.z_c, 0, dim), &[][..]);
            let integrals = (
                part(&out.inactive, 0, m * m),
                part(&out.ppaa, 0, m * m * a * a),
                part(&out.papa, 0, m * m * a * a),
            );
            let into = GradientInto {
                three_center: &mut three_center,
                w: &mut w_pq,
                exchange: None,
            };
            let bases = (&s.dims, (&s.basis, &s.aux));
            let c = (part(&out.c, 0, n * m), m);
            match extra {
                None => lagrange.lagrangian(
                    manager,
                    bases,
                    held,
                    c,
                    (nc, a),
                    solution,
                    &[1.0],
                    multipliers,
                    integrals,
                    (&mut store, &mut partner),
                    (&mut out.d, &mut out.w),
                    into,
                )?,
                Some(extra) => lagrange.with_adjoint(
                    manager,
                    bases,
                    held,
                    c,
                    (nc, a),
                    solution,
                    (&[1.0], None),
                    multipliers,
                    integrals,
                    extra,
                    (&mut store, &mut partner),
                    (&mut out.d, &mut out.w),
                    into,
                )?,
            }
            let (d, w);
            (d, staging) = download(held, &out.d, n * n, staging)?;
            (w, staging) = download(held, &out.w, n * n, staging)?;
            out.gradients.push(Contracted {
                d,
                w,
                three_center,
                w_pq,
            });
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

/// One Lagrangian's gradient less V_nn's, `n_atom × 3`: its D and W
/// contracted on the host as the gradient steps do, its three-center term
/// and `metric_gradient` at its W_PQ.
fn contracted(s: &Shared, g: &Contracted) -> Vec<f64> {
    let charges = fb_integrals_host::v_potential_en::point_charges(&s.case.molecule);
    let terms = [
        fb_integrals_host::t_kinetic_gradient::kinetic_gradient(&s.basis, &g.d),
        fb_integrals_host::v_potential_en_gradient::potential_en_gradient(&s.basis, &charges, &g.d),
        (fb_integrals_host::s_overlap_gradient::overlap_gradient(&s.basis, &g.w).iter())
            .map(|v| -v)
            .collect(),
        g.three_center.clone(),
        fb_integrals_host::df_metric_gradient::metric_gradient(&s.aux, &g.w_pq),
    ];
    (0..terms[0].len())
        .map(|i| terms.iter().map(|t| t[i]).sum())
        .collect()
}

/// The largest `|a_i − b_i|`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// The extra adjoint's part of the Lagrangian's gradient, the gradient with
/// it less the gradient without, against the committed five-point
/// difference of its closed form E_x along two unit directions, at 1e-7
/// hartree/bohr; E_x at the skew water is the reference's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_extra_adjoints_part_matches_the_difference_of_its_closed_form() {
    let plan = plan(carried(&SKEW_WATER), "6-31g", Which::Adjoint(true));
    let s = &plan.bus().shared;
    let out = plan.output(AdjointS);
    let reference = fd::read(TEST, &TAKEN, ADJOINT_CASE);
    let moved = fd::guard(TEST, &reference, &[out.energy], GUARD_BAR);
    println!(
        "E_x {:.12}, moved {moved:.2e} since the reference",
        out.energy
    );
    let without = contracted(s, &out.gradients[0]);
    let with = contracted(s, &out.gradients[2]);
    let part: Vec<f64> = with.iter().zip(&without).map(|(a, b)| a - b).collect();
    for (seed, difference) in TAKEN.directions.iter().zip(&reference.difference) {
        let v = fd::direction(*seed, part.len());
        let along: f64 = part.iter().zip(&v).map(|(g, v)| g * v).sum();
        let off = (along - difference[0]).abs();
        println!(
            "direction {seed}: analytic {along:.12}, difference {:.12}, off {off:.2e}",
            difference[0]
        );
        assert!(off <= DIFFERENCE_BAR, "direction {seed}: off by {off:e}");
    }
}

/// With a zero extra adjoint the widened store over every orbital pair
/// gives the Lagrangian's gradient, D and W at 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_zero_extra_adjoint_leaves_the_lagrangian() {
    let plan = plan(carried(&SKEW_WATER), "6-31g", Which::Adjoint(true));
    let s = &plan.bus().shared;
    let out = plan.output(AdjointS);
    let (none, zero) = (&out.gradients[0], &out.gradients[1]);
    let off = worst(&contracted(s, zero), &contracted(s, none));
    let densities = worst(&zero.d, &none.d).max(worst(&zero.w, &none.w));
    println!("the gradient off by {off:.2e}, D and W by {densities:.2e}");
    assert!(off <= ZERO_BAR, "the gradient is off by {off:e}");
    assert!(densities <= ZERO_BAR, "D or W is off by {densities:e}");
}

/// Writes `gradient_device_fd.json`: E_x's five-point difference along each
/// of [`TAKEN`]'s directions, C carried by Löwdin to each displaced
/// geometry, and E_x at the skew water, its guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let energy = |at: &[f64]| {
        plan(carried(at), "6-31g", Which::Adjoint(false))
            .output(AdjointS)
            .energy
    };
    let h = TAKEN.h;
    let difference = (TAKEN.directions.iter())
        .map(|&seed| {
            let v = fd::direction(seed, SKEW_WATER.len());
            let e: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                .iter()
                .map(|t| {
                    let at: Vec<f64> = (SKEW_WATER.iter().zip(&v))
                        .map(|(x, v)| x + t * h * v)
                        .collect();
                    energy(&at)
                })
                .collect();
            vec![(e[0] - 8.0 * e[1] + 8.0 * e[2] - e[3]) / (12.0 * h)]
        })
        .collect();
    let cases = std::collections::BTreeMap::from([(
        ADJOINT_CASE.to_owned(),
        fd::Case {
            value: vec![energy(&SKEW_WATER)],
            difference,
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}

// The root pairs (`docs/nevpt2_gradient.md`, "The QD functional and its
// Lagrangian"): three orthonormal roots, the lowest eigenvectors of a
// random symmetric H over the CI space, and a model functional F(c) =
// ½ Σ_r c_rᵀ A_r c_r of A_r random symmetric, whose raw CI adjoint is
// ȳ_r = A_r c_r. Along a pair's rotation c_r → c_r + θ c_s, c_s → c_s −
// θ c_r both F and ⟨c_s|H|c_r⟩ are quadratics in θ, so the Lagrangian
// L(θ) = F + ζ_sr ⟨c_s|H|c_r⟩ is one, and its derivative at 0 vanishes
// exactly when L(θ) = L(−θ): an identity, no finite difference. The
// symmetric combination is held to the coupling at its one-hot pair, and
// beside a root's mix at two pairs to the sum of the three calls.

/// The root pairs' seed.
const PAIRS_SEED: u64 = 3320;
/// The weights τ and ζ are taken at: three equal pairs, one, none.
const PAIR_WEIGHTS: [[f64; 3]; 3] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.4, 0.4, 0.2],
    [0.5, 0.3, 0.2],
];
/// The rotation angle L is taken at, ±θ.
const ANGLE: f64 = 0.1;
/// L′(0) along an equal pair's rotation, the issue's bar: τ + ζ (E_s −
/// E_r) is ζ's quotient's rounding, about ε |τ|.
const STATIONARY_BAR: f64 = 1e-8;
/// τ against the host's dot products of the roots and ȳ, of order 1 over
/// 36 determinants: the gemm's rounding.
const TAU_BAR: f64 = 1e-13;
/// The combination's fold against the host's sum of the pairs'
/// `trans_rdm12`: the same reads summed in another order.
const FOLD_BAR: f64 = 1e-14;
/// The combination at a one-hot pair against the coupling, the issue's:
/// the same sums but for the widened store's order.
const ONE_HOT_BAR: f64 = 1e-12;
/// The combination at two pairs beside a root's mix against the three
/// calls' sum, the issue's: three passes' rounding against one.
const LINEAR_BAR: f64 = 1e-10;
/// The combination's two pairs: (0, 1) at 0.7 and (2, 1) at −1.3, the
/// second in the other triangle.
const TWO_PAIRS: [(usize, usize, f64); 2] = [(0, 1, 0.7), (2, 1, -1.3)];

/// What the root pairs' step leaves.
struct PairsOutput {
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    y_bar: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    inactive: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    layout: Option<(gradient::Spans, StringSpans)>,
    /// H's three lowest eigenvalues and eigenvectors, H, and the A_r.
    energies: Vec<f64>,
    vectors: Vec<f64>,
    hamiltonian: Vec<f64>,
    models: Vec<Vec<f64>>,
    /// τ and ζ at each of [`PAIR_WEIGHTS`].
    split: Vec<(Vec<f64>, Vec<f64>)>,
    /// The fold of [`TWO_PAIRS`] by `pair_rdms` and by the host, γ then Γ.
    folded: [Vec<f64>; 2],
    summed: [Vec<f64>; 2],
    /// The coupling (0, 1) and the one-hot combination at random z, then
    /// at zero z root 0's Lagrangian, the couplings of [`TWO_PAIRS`] and
    /// their combination beside root 0's mix.
    gradients: Vec<Contracted>,
}

/// The P matrix of `pairs` over three roots, `P_rs` at `r + 3 s`.
fn pair_matrix(pairs: &[(usize, usize, f64)]) -> Vec<f64> {
    let mut p = vec![0.0; 9];
    for &(r, s, v) in pairs {
        p[r + 3 * s] += v;
    }
    p
}

#[derive(Clone, Copy)]
struct PairsS;

impl Step<Run> for PairsS {
    const NAME: &'static str = "pairs";
    type Output = PairsOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PairsOutput> {
        &bus.pairs
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.case;
        let o = r.n_core + r.n_act;
        let (device, pinned) = gradient::adjoint_least(&s.dims, &s.aux, (o, r.n_mo), gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PairsOutput> {
        let n = s.dims.n_ao;
        let r = &s.case;
        let (m, a, o) = (r.n_mo, r.n_act, r.n_core + r.n_act);
        gradient::adjoint_fits(&s.dims, &s.aux, (o, m), budget.gpus(), (None, u64::MAX))?;
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let grad = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, r.n_core, a),
            (3, dim),
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (d, p) = grad.others();
            budget.scratch(gpu, Kind::Device, d);
            budget.scratch(gpu, Kind::Pinned, p);
        }
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let staging = [n * m, n * n, count, 3 * dim, m * m * a * a]
            .into_iter()
            .max()
            .unwrap();
        Ok(PairsOutput {
            c: budget.device(0, n * m),
            roots: budget.device(0, 3 * dim),
            y_bar: budget.device(0, 3 * dim),
            z_o: budget.device(0, count),
            z_c: budget.device(0, 3 * dim),
            inactive: budget.device(0, m * m),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            d: budget.device(0, n * n),
            w: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(budget.pinned(0, staging)),
            strings_staging: Some(budget.pinned(0, strings)),
            layout: Some((grad, sets)),
            energies: Vec::new(),
            vectors: Vec::new(),
            hamiltonian: Vec::new(),
            models: Vec::new(),
            split: Vec::new(),
            folded: [Vec::new(), Vec::new()],
            summed: [Vec::new(), Vec::new()],
            gradients: Vec::new(),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the roots, τ and ζ, the fold and six Lagrangians"
    )]
    fn compute(
        out: &mut PairsOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.case;
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = (r.n_mo, r.n_core, r.n_act);
        let manager = &view.read(EriS).manager;
        let c = r.start.as_ref().expect("the carried orbitals");
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, c, &mut out.c, staging)?;
        let (grad_spans, sets) = out.layout.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, sets.0), &s.alpha),
            DeviceStringSet::new(lease.device(0, sets.1), &s.beta),
        );
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let sets = (&sets.0, &sets.1);
        let dim = s.alpha.count() * s.beta.count();
        let count = Pairs::new(m, nc, a)?.count();

        // The roots: H's three lowest eigenvectors; ȳ_r = A_r c_r.
        out.hamiltonian = symmetric(PAIRS_SEED, dim);
        let mut eigen = out.hamiltonian.clone();
        let mut u = vec![0.0; dim * dim];
        jacobi(&mut eigen, &mut u, dim);
        let order = ascending(&eigen, dim);
        out.energies = order[..3].iter().map(|&k| eigen[k + dim * k]).collect();
        out.vectors = (order[..3].iter())
            .flat_map(|&k| u[dim * k..dim * (k + 1)].to_vec())
            .collect();
        out.models = (0..3u64)
            .map(|k| symmetric(PAIRS_SEED + 1 + k, dim))
            .collect();
        let y: Vec<f64> = (0..3)
            .flat_map(|k| {
                let c_k = &out.vectors[dim * k..dim * (k + 1)];
                mul(&out.models[k], (dim, dim), false, c_k, 1)
            })
            .collect();
        staging = upload(held, &out.vectors, &mut out.roots, staging)?;
        staging = upload(held, &y, &mut out.y_bar, staging)?;
        let mut lagrange = grad_spans.carve(lease)?;
        for weights in &PAIR_WEIGHTS {
            let (mut tau, mut zeta) = (vec![f64::NAN; 3], vec![f64::NAN; 3]);
            lagrange.root_pairs(
                held,
                (part(&out.roots, 0, 3 * dim), part(&out.y_bar, 0, 3 * dim)),
                (weights, &out.energies),
                (&mut tau, &mut zeta),
            )?;
            out.split.push((tau, zeta));
        }

        // The fold of the two pairs, by `pair_rdms` and by the host.
        let roots = part(&out.roots, 0, 3 * dim);
        lagrange.pair_rdms(
            held,
            (sets, roots),
            &pair_matrix(&TWO_PAIRS),
            (&mut out.gamma, &mut out.gamma2),
        )?;
        let (g1, g2);
        (g1, staging) = download(held, &out.gamma, a * a, staging)?;
        (g2, staging) = download(held, &out.gamma2, a.pow(4), staging)?;
        out.folded = [g1, g2];
        out.summed = [vec![0.0; a * a], vec![0.0; a.pow(4)]];
        for (low, high, p) in TWO_PAIRS {
            rdm::trans_rdm12(
                held.gpu(0),
                sets,
                CiLayout::Full,
                &part(&out.roots, low * dim, dim),
                &part(&out.roots, high * dim, dim),
                &mut out.gamma,
                &mut out.gamma2,
                &mut out.rdm_scratch,
            )?;
            for (k, (buf, len)) in [(&out.gamma, a * a), (&out.gamma2, a.pow(4))]
                .into_iter()
                .enumerate()
            {
                let got;
                (got, staging) = download(held, buf, len, staging)?;
                for (to, from) in out.summed[k].iter_mut().zip(&got) {
                    *to += p * from;
                }
            }
        }

        // Random F^I, ppaa and papa, and multipliers; then the Lagrangians.
        let seed = PAIRS_SEED + 10;
        staging = upload(held, &symmetric(seed, m), &mut out.inactive, staging)?;
        staging = upload(
            held,
            &uniform(seed + 1, m * m * a * a),
            &mut out.ppaa,
            staging,
        )?;
        staging = upload(
            held,
            &uniform(seed + 2, m * m * a * a),
            &mut out.papa,
            staging,
        )?;
        let z_o: Vec<f64> = (fd::direction(seed + 3, count).iter())
            .map(|v| 0.1 * v)
            .collect();
        let z_c: Vec<f64> = (fd::direction(seed + 4, 3 * dim).iter())
            .map(|v| 0.1 * v)
            .collect();
        let theta = fd::direction(seed + 5, 3);
        staging = upload(held, &z_o, &mut out.z_o, staging)?;
        staging = upload(held, &z_c, &mut out.z_c, staging)?;
        let zeros = (vec![0.0; m * m], vec![0.0; q * m * m]);
        let zero = gradient::MoAdjoint {
            h_bar: &zeros.0,
            lambda: &zeros.1,
            x: &zeros.0,
        };
        let weights = &PAIR_WEIGHTS[0][..];
        let one_hot = pair_matrix(&[(0, 1, 1.0)]);
        let both = pair_matrix(&TWO_PAIRS);
        let root0 = [1.0, 0.0, 0.0];
        let none = [0.0; 3];
        // (mix, combination: None a coupling's pair, extra adjoint or not,
        // the multipliers random).
        enum Call<'p> {
            Lagrangian(&'p [f64]),
            Coupling((usize, usize), f64),
            Combination(&'p [f64], &'p [f64]),
        }
        let calls = [
            (Call::Coupling((0, 1), 1.0), true),
            (Call::Combination(&none, &one_hot), true),
            (Call::Lagrangian(&root0), false),
            (
                Call::Coupling((TWO_PAIRS[0].0, TWO_PAIRS[0].1), TWO_PAIRS[0].2),
                false,
            ),
            (
                Call::Coupling((TWO_PAIRS[1].0, TWO_PAIRS[1].1), TWO_PAIRS[1].2),
                false,
            ),
            (Call::Combination(&root0, &both), false),
        ];
        let n_atom = s.basis.natoms() as usize;
        for (call, random) in &calls {
            if !random {
                held.gpu(0).stream().zero(&mut out.z_o)?;
                held.gpu(0).stream().zero(&mut out.z_c)?;
            }
            let theta = if *random { &theta[..] } else { &[0.0; 3][..] };
            let mut three_center = vec![f64::NAN; 3 * n_atom];
            let mut w_pq = vec![f64::NAN; q * q];
            let rows = if matches!(call, Call::Combination(..)) {
                m
            } else {
                nc + a
            };
            let mut store = vec![f64::NAN; q * rows * m];
            let mut partner = vec![f64::NAN; q * rows * m];
            let solution = (sets, part(&out.roots, 0, 3 * dim), weights);
            let multipliers = (part(&out.z_o, 0, count), part(&out.z_c, 0, 3 * dim), theta);
            let integrals = (
                part(&out.inactive, 0, m * m),
                part(&out.ppaa, 0, m * m * a * a),
                part(&out.papa, 0, m * m * a * a),
            );
            let into = GradientInto {
                three_center: &mut three_center,
                w: &mut w_pq,
                exchange: None,
            };
            let bases = (&s.dims, (&s.basis, &s.aux));
            let c = (part(&out.c, 0, n * m), m);
            let scale = match call {
                Call::Lagrangian(mix) => {
                    lagrange.lagrangian(
                        manager,
                        bases,
                        held,
                        c,
                        (nc, a),
                        solution,
                        mix,
                        multipliers,
                        integrals,
                        (&mut store, &mut partner),
                        (&mut out.d, &mut out.w),
                        into,
                    )?;
                    1.0
                }
                Call::Coupling(pair, scale) => {
                    lagrange.coupling(
                        manager,
                        bases,
                        held,
                        c,
                        (nc, a),
                        solution,
                        (*pair, &none),
                        multipliers,
                        integrals,
                        (&mut store, &mut partner),
                        (&mut out.d, &mut out.w),
                        into,
                    )?;
                    *scale
                }
                Call::Combination(mix, pairs) => {
                    lagrange.with_adjoint(
                        manager,
                        bases,
                        held,
                        c,
                        (nc, a),
                        solution,
                        (*mix, Some(*pairs)),
                        multipliers,
                        integrals,
                        &zero,
                        (&mut store, &mut partner),
                        (&mut out.d, &mut out.w),
                        into,
                    )?;
                    1.0
                }
            };
            let (d, w);
            (d, staging) = download(held, &out.d, n * n, staging)?;
            (w, staging) = download(held, &out.w, n * n, staging)?;
            let scaled = |v: Vec<f64>| v.into_iter().map(|x| scale * x).collect();
            out.gradients.push(Contracted {
                d: scaled(d),
                w: scaled(w),
                three_center: scaled(three_center),
                w_pq: scaled(w_pq),
            });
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

/// `xᵀ a y` of the symmetric `n × n` `a`.
fn form(x: &[f64], a: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    (0..n)
        .map(|j| y[j] * (0..n).map(|i| x[i] * a[i + n * j]).sum::<f64>())
        .sum()
}

/// τ against the host's dot products at every weight, ζ its quotient at
/// the equal pairs and zero at the rest; along each equal pair's rotation
/// the Lagrangian F + ζ_sr ⟨c_s|H|c_r⟩ is even in θ, its derivative at 0
/// under 1e-8, and with ζ's sign flipped it is not.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_root_pair_multipliers_hold_the_lagrangian_stationary() {
    let plan = plan(carried(&SKEW_WATER), "6-31g", Which::Pairs);
    let out = plan.output(PairsS);
    let dim = out.vectors.len() / 3;
    let root = |v: &[f64], k: usize| v[dim * k..dim * (k + 1)].to_vec();
    let y: Vec<Vec<f64>> = (0..3)
        .map(|k| mul(&out.models[k], (dim, dim), false, &root(&out.vectors, k), 1))
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let pairs = [(0, 1), (0, 2), (1, 2)];
    for (weights, (tau, zeta)) in PAIR_WEIGHTS.iter().zip(&out.split) {
        for (at, (rotates, &(r, s))) in fb_mcscf::zvector::rotating_pairs(weights)
            .zip(&pairs)
            .enumerate()
        {
            let host = dot(&root(&out.vectors, s), &y[r]) - dot(&root(&out.vectors, r), &y[s]);
            let off = (tau[at] - host).abs();
            assert!(off <= TAU_BAR, "{weights:?} ({r}, {s}): τ off by {off:e}");
            let gap = out.energies[s] - out.energies[r];
            let want = if rotates { 0.0 } else { -tau[at] / gap };
            assert_eq!(zeta[at], want, "{weights:?} ({r}, {s}): ζ");
            if rotates {
                continue;
            }
            // L along c_r → c_r + θ c_s, c_s → c_s − θ c_r.
            let lagrangian = |theta: f64, z: f64| {
                let mut c: Vec<Vec<f64>> = (0..3).map(|k| root(&out.vectors, k)).collect();
                let (cr, cs) = (c[r].clone(), c[s].clone());
                c[r] = cr.iter().zip(&cs).map(|(a, b)| a + theta * b).collect();
                c[s] = cs.iter().zip(&cr).map(|(a, b)| a - theta * b).collect();
                let f: f64 = (0..3)
                    .map(|k| 0.5 * form(&c[k], &out.models[k], &c[k]))
                    .sum();
                f + z * form(&c[s], &out.hamiltonian, &c[r])
            };
            let odd = |z: f64| (lagrangian(ANGLE, z) - lagrangian(-ANGLE, z)).abs();
            let slope = odd(zeta[at]) / 2.0 / ANGLE;
            println!(
                "{weights:?} ({r}, {s}): τ {:.6e}, ζ {:.6e}, L′(0) {slope:.2e}",
                tau[at], zeta[at]
            );
            assert!(slope <= STATIONARY_BAR, "({r}, {s}): L′(0) is {slope:e}");
            assert!(
                odd(-zeta[at]) / 2.0 / ANGLE > 1e3 * STATIONARY_BAR,
                "({r}, {s}): the wrong sign of ζ is stationary too"
            );
        }
    }
}

/// `pair_rdms`' fold against the host's sum of the pairs' `trans_rdm12`,
/// and the symmetric combination at a one-hot pair against the coupling's
/// gradient at 1e-12, at two pairs beside root 0's mix against the sum of
/// root 0's Lagrangian and the two couplings at 1e-10.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_combination_of_transition_functionals_is_linear_in_its_pairs() {
    let plan = plan(carried(&SKEW_WATER), "6-31g", Which::Pairs);
    let s = &plan.bus().shared;
    let out = plan.output(PairsS);
    let fold = worst(&out.folded[0], &out.summed[0]).max(worst(&out.folded[1], &out.summed[1]));
    let g: Vec<Vec<f64>> = out.gradients.iter().map(|g| contracted(s, g)).collect();
    let one_hot = worst(&g[1], &g[0]);
    let sum: Vec<f64> = (0..g[2].len())
        .map(|i| g[2][i] + g[3][i] + g[4][i])
        .collect();
    let linear = worst(&g[5], &sum);
    println!(
        "fold off {fold:.2e}; one-hot off {one_hot:.2e} (largest {:.3e}); two pairs off \
         {linear:.2e} (largest {:.3e})",
        largest(&g[0]),
        largest(&sum)
    );
    assert!(fold <= FOLD_BAR, "the fold is off by {fold:e}");
    assert!(
        one_hot <= ONE_HOT_BAR,
        "the one-hot combination is off by {one_hot:e}"
    );
    assert!(linear <= LINEAR_BAR, "the two pairs are off by {linear:e}");
}

/// The largest `|x_i|`.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}
