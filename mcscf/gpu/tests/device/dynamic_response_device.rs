//! `fb_mcscf::dynamic_response` (tier 4): the dynamic weights' correction
//! on the stretched water (`casscf_stretched.json`'s `h2o_631g_sa3_unequal`,
//! 6-31G / cc-pVDZ-JKFIT CAS(4,4), three roots), its orbitals and roots
//! loaded from the fixture, the CI re-solved there to 1e-13 and its
//! energies held to the fixture's at 1e-8 (its guard), the weights set by
//! the sech² function at β = 3 from those energies, H̃ at them with its CI
//! response at 1e-12, and every root's Z-vector solved to 1e-10. For each
//! root I, u for b = g_I and v = e_I + u; then:
//!
//! - **u sums to 0** at 1e-12 (W′'s rows sum to 0 at 1e-14, and a's size
//!   is M's conditioning).
//! - **The mix's multipliers**, `Tenants::mix` of the roots' solves at v,
//!   against one direct solve at right-hand side Σ_s v_s g_s: z_o, z_c and
//!   Θ, each block to 1e-9 of its largest element (two routes, each
//!   solved to 1e-10).
//! - **The operator identity**: `(H̃ + G W′ᵀ Gᵀ) z_o + g_I` at the mix's
//!   z_o, from one H̃ product and dots on the host, under 1e-8 in norm (the
//!   solves' 1e-10 through M's conditioning, with two decades).
//!
//! The orbitals are the fixture's at (0.5, 0.3, 0.2), not stationary at the
//! dynamic weights: every check is an identity of the linear algebra at
//! one point, which holds at any orbitals. Not gated here (the step's
//! issue holds it against a finite difference): the gradient itself. It
//! runs in a few seconds in debug.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::{self, Solved};
use fb_recipes::LinearOperator;

use crate::common;
use common::pyscf_rows;

/// The Z-vectors' tolerance on their true residuals, the default.
const TOLERANCE: f64 = 1e-10;
/// H̃'s CI response, the Z-vector test's on this fixture.
const RESPONSE: f64 = 1e-12;
/// β of the weights, Eh⁻¹.
const BETA: f64 = 3.0;
/// The mix against the direct solve, each block of its largest element.
const MIX_BAR: f64 = 1e-9;
/// u's sum.
const SUM_BAR: f64 = 1e-12;
/// The operator identity's norm.
const IDENTITY_BAR: f64 = 1e-8;
/// The roots against the fixture's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The CI's relative residual and Davidson iterations.
const CI_TOLERANCE: f64 = 1e-13;
const CI_ITERATIONS: usize = 200;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The fixture's case.
const CASE: &str = "h2o_631g_sa3_unequal";

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn atoms(v: &serde_json::Value) -> Vec<Atom> {
    (v.as_array().expect("atoms").iter())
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
        .collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// The stretched water's three-root case.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    electrons: (usize, usize),
    /// The fixture's roots' energies.
    energies: Vec<f64>,
    /// The orbitals, PySCF's AO order until [`run`] puts them in the
    /// tree's.
    c: Vec<f64>,
    /// The fixture's roots, full layout, side by side.
    ci: Vec<f64>,
}

fn stretched() -> Reference {
    let doc = json("casscf_stretched.json");
    let all = doc["cases"].as_array().expect("cases");
    let case = all.iter().find(|c| c["name"] == CASE).expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let size = |key: &str| all[0][key].as_u64().expect("a size") as usize;
    let electrons = floats(&all[0]["nelecas"]);
    let array = |key: &str| read(case["arrays"][key].as_str().expect("a file"));
    Reference {
        molecule: Molecule::new(atoms(&all[0]["atoms"]), 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        electrons: (electrons[0] as usize, electrons[1] as usize),
        energies: floats(&case["energies"]),
        c: array("c"),
        ci: array("ci"),
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    e_nuc: f64,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
    /// syevd's work at n_mo, the CASSCF's rotation's.
    lwork: usize,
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

/// What the probe read back for one root I's functional, b = g_I.
struct Functional {
    /// u and v = e_I + u.
    u: Vec<f64>,
    v: Vec<f64>,
    /// The mix's z_o, z_c and Θ, and the direct solve's at Σ_s v_s g_s.
    mix: (Vec<f64>, Vec<f64>, Vec<f64>),
    direct: (Vec<f64>, Vec<f64>, Vec<f64>),
    direct_solved: Solved,
    /// H̃ times the mix's z_o.
    product: Vec<f64>,
}

/// What the probe read back.
#[derive(Default)]
struct Got {
    /// The roots' energies at the fixture's orbitals, and the weights the
    /// function sets from them.
    energies: Vec<f64>,
    weights: Vec<f64>,
    /// The roots, full layout, side by side.
    roots: Vec<f64>,
    /// G, the roots' gradients side by side.
    gradients: Vec<f64>,
    /// Each root's solve.
    solved: Vec<Solved>,
    functionals: Vec<Functional>,
}

/// The layouts of the probe's tenants.
struct Layouts {
    ci: CiSolver,
    response: Response,
    dynamic: dynamic_response::Spans,
    direct: zvector::Spans,
}

/// The probe's device buffers on gpu0, its scratch's layouts, and what it
/// read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    root_matrices: [DeviceBuf<f64>; 4],
    gradients: DeviceBuf<f64>,
    /// The roots' z_o and z_c, side by side.
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    /// The mix's z_o and z_c, the direct solve's, its right-hand side and
    /// H̃'s product.
    mix_o: DeviceBuf<f64>,
    mix_c: DeviceBuf<f64>,
    direct_o: DeviceBuf<f64>,
    direct_c: DeviceBuf<f64>,
    rhs: DeviceBuf<f64>,
    v: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Option<Layouts>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// Upload `host` into the head of `device` through `staging`.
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

/// Download the head `len` of `device` through `staging`.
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

impl ProbeOutput {
    /// At the orbitals in `c`: the active-space integrals, H₀ into the
    /// sigma, the CI's roots, from `start`, into `roots`, the
    /// weighted RDMs and the Fock; the roots' energies, E_core and the
    /// staging back.
    fn point(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        t: &mut common::Carved<'_>,
        (solving, weights): (&mut Solving<'_>, &[f64]),
        staging: PinnedBuf<f64>,
    ) -> Result<(Vec<f64>, f64, PinnedBuf<f64>)> {
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            s.e_nuc,
            (&mut t.work, &mut self.slab),
            &mut into,
        )?;
        // H₀ from the integrals: (tu|vw) column-major is its row-major
        // order, by its 8-fold symmetry, and h_eff is symmetric.
        let (h_eff, staging) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, staging) = download(held, &into.eri, a.pow(4), staging)?;
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging)?
            .sync()?;
        let block = ci_dim(s) * weights.len();
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            Some(part(&self.start, 0, block)),
            &mut part_mut(&mut self.roots, 0, block),
        )?;
        let len = self.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            weights,
            &part(&self.roots, 0, block),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut self.rdm_scratch, 0, len),
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, gradient.len()),
        };
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        Ok((roots.energies, e_core, staging))
    }
}

/// The full layout's length of the probe's CI.
fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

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

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let integrals = EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(r.n_core + r.n_act), 1), (2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let roots = r.energies.len();
        let block = dim * roots;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        let lwork = |order| match order <= m {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        };
        let layouts = Layouts {
            ci: CiSolver::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                roots,
                lwork,
            )?,
            response: Response::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                (m, r.n_core, a),
                (roots, 1),
            ),
            dynamic: dynamic_response::Spans::new(&mut device, &mut pinned, count, roots),
            direct: zvector::Spans::new(&mut device, &mut pinned, count, roots),
        };
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            root_matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            gradients: budget.device(0, count * roots),
            z_o: budget.device(0, count * roots),
            z_c: budget.device(0, block * roots),
            mix_o: budget.device(0, count),
            mix_c: budget.device(0, block),
            direct_o: budget.device(0, count),
            direct_c: budget.device(0, block),
            rhs: budget.device(0, count),
            v: budget.device(0, roots),
            product: budget.device(0, count),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            roots: budget.device(0, block),
            start: budget.device(0, block),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, r.n_core, a),
                        sigma.staging_len(),
                        block * roots,
                        count * roots,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts: Some(layouts),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Got::default(),
            tables: Some(tables),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let nroots = r.energies.len();
        let block = dim * nroots;
        let pairs = nroots * (nroots - 1) / 2;
        let manager = &view.read(EriS).manager;
        let dw = DynamicWeights::new(BETA)?;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let layouts = out.layouts.take().expect("the layouts are home");
        let mut solving = layouts.ci.carve(lease);
        let mut responding = layouts.response.carve(lease);
        let mut dynamic = layouts.dynamic.carve(lease);
        let mut direct = layouts.direct.carve(lease);
        let mut got = Got::default();
        staging = upload(held, &r.c, &mut out.c, staging)?;
        staging = upload(held, &r.ci, &mut out.start, staging)?;
        // The roots at the fixture's orbitals; the weights the function
        // sets from their energies.
        let e_core;
        let first = dw.weights(&r.energies);
        (got.energies, e_core, staging) =
            out.point(s, manager, held, &mut t, (&mut solving, &first), staging)?;
        got.weights = dw.weights(&got.energies);
        (got.roots, staging) = download(held, &out.roots, block, staging)?;

        // Each root's g_r at its own RDMs and the averaged orbitals.
        for root in 0..nroots {
            let mut one_hot = vec![0.0; nroots];
            one_hot[root] = 1.0;
            let len = out.rdm_scratch.len();
            rdm::rdm12(
                held.gpu(0),
                (&t.sets.0, &t.sets.1),
                CiLayout::Full,
                &one_hot,
                &part(&out.roots, 0, block),
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                &mut part_mut(&mut out.rdm_scratch, 0, len),
            )?;
            let [inactive, active, generalized, gradient] = &mut out.root_matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let integrals = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a * a * a * a),
                ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut out.papa, 0, m * m * a * a),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, a),
                (e_core, &integrals),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            held.gpu(0).stream().copy_device(
                &mut part_mut(&mut out.gradients, root * count, count),
                &matrices.gradient,
            )?;
        }
        (got.gradients, staging) = download(held, &out.gradients, count * nroots, staging)?;
        // The weighted RDMs at the dynamic weights, for H.
        let len = out.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &got.weights,
            &part(&out.roots, 0, block),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut out.rdm_scratch, 0, len),
        )?;

        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let integrals = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        // F at the dynamic weights' RDMs, H's input.
        (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (r.n_core, a),
            (e_core, &integrals),
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (r.n_core, a),
            &integrals,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&got.energies, &got.weights, part(&out.roots, 0, block)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&integrals.ppaa, 0, m * m * a * a),
                part(&integrals.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(RESPONSE);

        // Every root's solve, then each root's functional.
        let mut theta = vec![0.0; nroots * pairs];
        got.solved = dynamic.solve(
            held,
            &mut relaxed,
            (&out.gradients, &diagonal),
            TOLERANCE,
            (&mut out.z_o, &mut out.z_c),
            &mut theta,
        )?;
        for root in 0..nroots {
            let u = dynamic.correction(
                held,
                (dw, &got.energies),
                (&out.gradients, &out.z_o),
                &part(&out.gradients, root * count, count),
            )?;
            let mut v = u.clone();
            v[root] += 1.0;
            let mut mix_theta = vec![0.0; pairs];
            dynamic.mix(
                held,
                &v,
                (
                    part(&out.z_o, 0, count * nroots),
                    part(&out.z_c, 0, block * nroots),
                    &theta,
                ),
                (&mut out.mix_o, &mut out.mix_c, &mut mix_theta),
            )?;
            // The direct route: Σ_s v_s g_s, one solve.
            staging = upload(held, &v, &mut out.v, staging)?;
            let ci = i32::try_from(count).expect("a 32-bit extent");
            let ri = i32::try_from(nroots).expect("a 32-bit extent");
            held.gpu(0).gemv(
                wwr_blas_operation::WWR_BLAS_OP_N,
                ci,
                ri,
                1.0,
                &part(&out.gradients, 0, count * nroots),
                ci,
                &out.v,
                0.0,
                &mut out.rhs,
            )?;
            let mut direct_theta = vec![0.0; pairs];
            let direct_solved = direct.solve(
                held,
                &mut relaxed,
                (&part(&out.rhs, 0, count), &diagonal),
                TOLERANCE,
                (
                    &mut part_mut(&mut out.direct_o, 0, count),
                    &mut part_mut(&mut out.direct_c, 0, block),
                ),
                &mut direct_theta,
            )?;
            // H̃ times the mix's z_o, for the operator identity.
            relaxed.apply(
                held,
                &[0],
                &part(&out.mix_o, 0, count),
                &mut part_mut(&mut out.product, 0, count),
                false,
            )?;
            let (mix_o, mix_c, direct_o, direct_c, product);
            (mix_o, staging) = download(held, &out.mix_o, count, staging)?;
            (mix_c, staging) = download(held, &out.mix_c, block, staging)?;
            (direct_o, staging) = download(held, &out.direct_o, count, staging)?;
            (direct_c, staging) = download(held, &out.direct_c, block, staging)?;
            (product, staging) = download(held, &out.product, count, staging)?;
            got.functionals.push(Functional {
                u,
                v,
                mix: (mix_o, mix_c, mix_theta),
                direct: (direct_o, direct_c, direct_theta),
                direct_solved,
                product,
            });
        }
        out.got = got;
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

/// The plan over `reference` on gpu0, budgeted and run, its orbitals
/// in the tree's AO order first.
fn run(mut reference: Reference) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    // The fixture's rows are PySCF's.
    let order = pyscf_rows(&basis);
    let rows = order.len();
    let c = reference.c.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..c.len() / rows {
            reference.c[to + rows * i] = c[from + rows * i];
        }
    }
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, row p's columns `q <= p` at
    // `p (p + 1) / 2 + q`, as the metric's.
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let alpha = StringSet::new(reference.n_act, reference.electrons.0).unwrap();
    let beta = StringSet::new(reference.n_act, reference.electrons.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        // The CI's subspace, within n_mo.
        let orders = std::iter::once(reference.n_mo);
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
            e_nuc,
            reference,
            alpha,
            beta,
            lwork,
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
    plan
}

/// The largest |a_i − b_i|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// The module's checks.
fn check(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let r = &s.reference;
    let got = &plan.output(Probe).got;
    let nroots = r.energies.len();
    let count = Pairs::new(r.n_mo, r.n_core, r.n_act).unwrap().count();
    for (root, (e, want)) in got.energies.iter().zip(&r.energies).enumerate() {
        let missed = (e - want).abs();
        println!("root {root}: E {e:.12}, off the fixture {missed:.2e}");
        assert!(missed <= ENERGY_BAR, "root {root}'s energy");
    }
    println!("the weights at β = {BETA}: {:?}", got.weights);
    for (root, solved) in got.solved.iter().enumerate() {
        println!(
            "root {root}'s solve: {} products, true residual {:.2e}",
            solved.products, solved.residual
        );
        assert!(solved.residual <= TOLERANCE, "root {root}'s residual");
    }
    let w = DynamicWeights::new(BETA).unwrap().jacobian(&got.energies);
    let g = |s: usize| &got.gradients[s * count..][..count];
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    for (root, f) in got.functionals.iter().enumerate() {
        let sum: f64 = f.u.iter().sum();
        println!("root {root}: u {:?}, v {:?}, Σ u {sum:.2e}", f.u, f.v);
        assert!(sum.abs() <= SUM_BAR, "root {root}: u sums to 0");
        println!(
            "root {root}'s direct solve: {} products, true residual {:.2e}",
            f.direct_solved.products, f.direct_solved.residual
        );
        assert!(
            f.direct_solved.residual <= TOLERANCE,
            "root {root}: the direct solve's residual"
        );
        for (what, mine, theirs) in [
            ("z_o", &f.mix.0, &f.direct.0),
            ("z_c", &f.mix.1, &f.direct.1),
            ("Θ", &f.mix.2, &f.direct.2),
        ] {
            let bar = MIX_BAR * largest(theirs);
            let missed = off(mine, theirs);
            println!(
                "root {root}: the mix's {what} off the direct solve's by {missed:.2e} (bar \
                 {bar:.1e}, largest {:.3e})",
                largest(theirs)
            );
            assert!(missed <= bar, "root {root}: the mix's {what}");
        }
        // (H̃ + G W′ᵀ Gᵀ) z + g_I: a = Gᵀz, W′ᵀ a, then G times it.
        let z = &f.mix.0;
        let a: Vec<f64> = (0..nroots).map(|s| dot(g(s), z)).collect();
        let wa: Vec<f64> = (0..nroots)
            .map(|s| (0..nroots).map(|t| w[t + nroots * s] * a[t]).sum())
            .collect();
        let identity = (0..count)
            .map(|p| {
                let gw: f64 = (0..nroots).map(|s| g(s)[p] * wa[s]).sum();
                (f.product[p] + gw + g(root)[p]).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        println!("root {root}: ‖(H̃ + G W′ᵀ Gᵀ) z_o + g_I‖ = {identity:.2e}");
        assert!(
            identity <= IDENTITY_BAR,
            "root {root}: the operator identity"
        );
    }
}

/// The stretched water at three roots, the weights the function's at
/// β = 3: u, the mix against a direct solve and the operator identity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_water_dynamic_weights_correction() {
    check(&run(stretched()));
}
