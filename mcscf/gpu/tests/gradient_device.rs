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

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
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
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    gradient: Slot<GradientOutput>,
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
    work: DeviceBuf<u8>,
    sets: (DeviceStringSet, DeviceStringSet),
    sigma: Sigma,
    response: Sigma,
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
        sigma: &Sigma,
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
        let sigma = Sigma::new(budget, 0, &s.alpha, &s.beta)?;
        let response = Sigma::new(budget, 0, &s.alpha, &s.beta)?;
        let dim = sigma.dim(CiLayout::Full);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let spans = Self::spans(s, &sigma, (&mut device, &mut pinned));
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
            work: budget.device(0, EriManager::active_space_scratch(&s.dims, (m, a))),
            sets: (
                DeviceStringSet::new(budget, 0, &s.alpha),
                DeviceStringSet::new(budget, 0, &s.beta),
            ),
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
            sigma,
            response,
            spans: Some(spans),
            solution: None,
            d_host: Vec::new(),
            w_host: Vec::new(),
            rebuilt_norm: f64::NAN,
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
        let r = &s.case;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = out.sigma.dim(CiLayout::Full);
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut out.sets.0, &s.alpha), (&mut out.sets.1, &s.beta)] {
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
            (part(&out.h, 0, n * n), s.e_nuc, &mut out.work),
            (&mut out.sigma, &mut out.response),
            (&out.sets.0, &out.sets.1),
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
            (&mut out.work, &mut out.slab),
            &mut into,
        )?;
        let len = out.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&out.sets.0, &out.sets.1),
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
    fb_core_gpu::check_library().unwrap();
    let case = case(name);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&case.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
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
        },
        eri: Slot::new(),
        gradient: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(GradientS);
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
