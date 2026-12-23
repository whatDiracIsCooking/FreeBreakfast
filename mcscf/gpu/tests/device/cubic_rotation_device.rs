//! `fb_mcscf::cubic::rotation::second` (tier 4), eq. elim's second-order
//! term `Σ_(xy|z) 2 Σ_s φ^z_Is ℍ^xy_Is`, on `casscf_cubic.json`'s two
//! equal-weight cases, (0.5, 0.5) root 1 and (0.4, 0.4, 0.2) root 0, pair
//! (0, 1): `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT
//! CAS(4,4) over 3 core orbitals, its orbitals (rows into the tree's AO
//! order, `pyscf_rows`) and converged roots, and the harness's λ^x
//! (`lambda_orb`, `lambda_ci`, `lambda_theta`, a zero Θ at each pair the
//! average leaves out) and φ^x (`phi_x`), loaded, never solved. The
//! device's φ^x is held to `phi_x` by
//! `cubic_response_device::the_block_b_and_zx_match_the_harness_at_equal_weights`.
//!
//! One step builds the manager's B; a second forms root I's point at its
//! one-hot weights over every root and runs `second` once, then
//! `coupling` once.
//!
//! - **Check (a)**: against the harness's `elim_second`, within twice its
//!   committed `error_bar` plus the fit's rounding ε κ(M) max|term|,
//!   κ(M) = 2e6 for the JKFIT metric (`docs/casscf_cubic.md`, "The
//!   bars").
//! - **Check (a) of ℍ^xy_Is**: `coupling`'s row at the pair against the
//!   harness's `block_h_xy`, its Richardson-extrapolated central difference
//!   of the block's ℍ along the λ path, that is of `root_rotation`'s ℍ^x
//!   along y, within the same bar at its own error bar.
//! - **Symmetry** in (x, y, z), printed, not gated: the term's largest
//!   departure from its mean over the six orderings.
//!
//! Measured on the A100 (CUDA): (0.5, 0.5) within 8.3e-11 of 0.10 (bar
//! 1.5e-8), (0.4, 0.4, 0.2) within 3.3e-10 of 0.11 (bar 2.5e-8), both
//! symmetric to 2e-14; 1.6 s and 1.3 s a run of `second`, 3.3 s the case.
//! ℍ^xy_Is on the GH200 (CUDA): (0.5, 0.5) within 4.6e-11 of 0.057 (bar
//! 2.2e-9), (0.4, 0.4, 0.2) within 2.0e-10 of 0.054 (bar 7.3e-9), 0.2 s
//! a run of `coupling`.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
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
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::rotation;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{df_cubic, exy, hessian_explicit, sa_terms};

use crate::common;
use common::pyscf_rows;

/// κ(M), the JKFIT metric's condition number the fit's rounding carries.
const METRIC_CONDITION: f64 = 2e6;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The equal-weight cases.
const CASES: [&str; 2] = ["h2o_631g_sa2", "h2o_631g_sa3_mixed"];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    molecule: Molecule,
    orbitals: (usize, usize, usize),
    alpha: StringSet,
    beta: StringSet,
    /// C, the tree's AO rows.
    c: Vec<f64>,
    /// Every root, side by side.
    ci: Vec<f64>,
    /// Root I's one-hot weights, and I; the average's weights.
    weights: Vec<f64>,
    root: usize,
    average: Vec<f64>,
    /// λ^x in the operator's layout at the one-hot weights and every
    /// pair's Θ, a column a coordinate.
    lambda: Vec<f64>,
    /// φ^x in `Block`'s layout, R² a coordinate.
    phi: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Probe>,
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
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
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
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, 3 * q * q)),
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
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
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

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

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

struct Probe {
    /// The term, `(3 n_atom)³`.
    term: Vec<f64>,
    /// ℍ^xy_Is, `(3 n_atom)²` a root.
    coupling: Vec<f64>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at root I.
    matrices: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(rotation::Spans, common::Tables)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct ProbeS;

impl Step<Run> for ProbeS {
    const NAME: &'static str = "probe";
    type Output = Probe;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Probe> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, _, a) = s.orbitals;
        let calls = [
            df_cubic::k2_least(&s.dims, &s.aux, s.orbitals, 1),
            EriManager::active_space_least(&s.dims, (m, a), RING),
            EriManager::transform_least(&s.dims, (m, m)),
            EriManager::transform_derivative_least(&s.dims, &s.aux, (m, m)),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        sa_terms::fits(&s.dims, &s.aux, m, None)?;
        exy::fits(&s.dims, m, None)?;
        hessian_explicit::fits(&s.dims, &s.aux, (nc, a), 1, None)?;
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        EriManager::transform_derivative_fits(&s.dims, &s.aux, (m, m), None)?;
        let (q, count) = (s.dims.n_aux, Pairs::new(m, nc, a)?.count());
        let (dim, r) = (ci_dim(s), s.weights.len());
        let atoms = s.molecule.natoms() as usize;
        let spans = rotation::Spans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, atoms),
            (m, nc, a),
            (&s.alpha, &s.beta),
            &s.weights,
            atoms,
        )?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(spans.bytes().0);
        let _: Span<u8> = pinned.span(spans.bytes().1);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            term: Vec::new(),
            coupling: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; q * a * m],
            spans: Some((spans, tables)),
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(dim * r),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, dim * r, a.pow(4)]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the point, then the term")]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (spans, tables) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let tables = tables.carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (dim, r) = (ci_dim(s), s.weights.len());
        let n3 = 3 * s.molecule.natoms() as usize;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let fit = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.molecule);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        // Root I's point: the active space, its RDMs and Fock.
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        rdm::rdm12(
            held.gpu(0),
            (&sets.0, &sets.1),
            CiLayout::Full,
            &s.weights,
            &part(&out.roots, 0, dim * r),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        let count = Pairs::new(m, nc, a)?.count();
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (_, back) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        staging = back;
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(&out.gamma, 0, a * a))?
            .sync()?;
        let gamma = staging[..a * a].to_vec();
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(&out.gamma2, 0, a.pow(4)))?
            .sync()?;
        let gamma2 = staging[..a.pow(4)].to_vec();
        out.staging = Some(staging);
        let point = Point {
            c: part(&out.c, 0, n * m),
            h: part(&out.h, 0, n * n),
            fock: &matrices,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            rdms: (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            roots: part(&out.roots, 0, dim * r),
            weights: &s.weights,
        };
        let input = rotation::Inputs {
            basis: (&s.basis, &s.aux),
            charges: &charges,
            point: &point,
            root: s.root,
            active: (e_core, &into),
            rdms: (&gamma, &gamma2),
            fit,
            first: (&sx, &hx),
            lambda: &s.lambda,
            phi: &s.phi,
        };
        let mut term = vec![0.0; n3.pow(3)];
        let started = Instant::now();
        rotation::second(
            manager,
            &s.dims,
            held,
            (&mut tenants, &mut response, (&sets.0, &sets.1)),
            &input,
            &mut term,
        )?;
        println!(
            "second over {n3} coordinates: {:.1} s",
            started.elapsed().as_secs_f64()
        );
        out.term = term;
        let mut coupling = vec![0.0; r * n3 * n3];
        let started = Instant::now();
        rotation::coupling(
            manager,
            &s.dims,
            held,
            (&mut tenants, &mut response, (&sets.0, &sets.1)),
            (&input, &s.average),
            &mut coupling,
        )?;
        println!(
            "coupling over {n3} coordinates: {:.1} s",
            started.elapsed().as_secs_f64()
        );
        out.coupling = coupling;
        Ok(())
    }

    no_files!();
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the fixture"))
        .expect("the fixture")
}

/// The harness's case `name`, then the point's.
fn cases(name: &str) -> (serde_json::Value, serde_json::Value) {
    let harness = json("casscf_cubic.json");
    let case = (harness["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    let doc = json("casscf_hessian.json");
    let point = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == case["point"]["case"])
        .expect("the point")
        .clone();
    (case, point)
}

/// The plan on gpu0, budgeted and run.
#[allow(
    clippy::too_many_lines,
    reason = "the point, the columns, then the plan"
)]
fn run(case: &serde_json::Value, point: &serde_json::Value) -> Plan<Run> {
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (point["atoms"].as_array().expect("atoms").iter())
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
    let molecule = Molecule::new(atoms, 0, 1);
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&point["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let file = |key: &str| read(point["arrays"][key].as_str().expect("an array"));
    let pyscf = file("c");
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let dim = size("na") * size("nb");
    let r = floats(&case["weights"]).len();
    let root = case["root"].as_u64().expect("the root") as usize;
    let mut weights = vec![0.0; r];
    weights[root] = 1.0;
    // λ^x: each coordinate's K, its lower pairs packed, its CI rows, then
    // every pair's Θ (r < s at `theta[s + R r]`), zero where the average
    // has none.
    let n3 = 3 * molecule.natoms() as usize;
    let vector = |key: &str| case["vectors"][key].as_str().map(read);
    let orb = vector("lambda_orb").expect("λ^x's pairs");
    let ci = vector("lambda_ci").expect("λ^x's CI rows");
    let theta = vector("lambda_theta").unwrap_or_else(|| vec![0.0; n3 * r * r]);
    let mut lambda = Vec::new();
    let o = nc + a;
    for z in 0..n3 {
        let k = &orb[z * m * m..][..m * m];
        for col in 0..o {
            for row in (if col < nc { nc } else { o })..m {
                lambda.push(k[row + m * col]);
            }
        }
        lambda.extend_from_slice(&ci[z * dim * r..][..dim * r]);
        for low in 0..r {
            for high in low + 1..r {
                lambda.push(theta[high + r * (low + r * z)]);
            }
        }
    }
    assert_eq!(
        lambda.len(),
        n3 * (Pairs::new(m, nc, a).unwrap().count() + dim * r + r * (r - 1) / 2)
    );
    // φ^x, the harness's [s][x] over the block's other roots, into
    // `Block`'s φ^x_Is at `s + R (I + R x)`.
    let block: Vec<usize> = (case["block"].as_array().expect("the block").iter())
        .map(|s| s.as_u64().expect("a root") as usize)
        .collect();
    let others: Vec<usize> = block.iter().copied().filter(|&s| s != root).collect();
    let angles = read(case["arrays"]["phi_x"]["file"].as_str().expect("φ^x"));
    let mut phi = vec![0.0; n3 * r * r];
    for x in 0..n3 {
        for (k, &s) in others.iter().enumerate() {
            phi[s + r * (root + r * x)] = angles[k + others.len() * x];
        }
    }
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for t in 0..=p {
            let v = packed[p * (p + 1) / 2 + t];
            metric[p + q * t] = v;
            metric[t + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for t in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + t] + potential[p * (p + 1) / 2 + t];
            h[p + n * t] = v;
            h[t + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let alpha = StringSet::new(a, electrons[0] as usize).unwrap();
    let beta = StringSet::new(a, electrons[1] as usize).unwrap();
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
            molecule,
            orbitals: (m, nc, a),
            alpha,
            beta,
            c,
            ci: file("ci")[..dim * r].to_vec(),
            weights,
            root,
            average: floats(&case["weights"]),
            lambda,
            phi,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ProbeS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// Check (a) of the term and of ℍ^xy_Is at both cases, and the
/// symmetry, printed.
///
/// Slow (`docs/testing.md`, "Slow cases"): two equal-weight cases' points and
/// terms; `the_equal_weight_blocks_cubic_records_its_phi_and_products` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_order_term_is_the_harnesss_elim_second() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    for name in CASES {
        let (case, point) = cases(name);
        let plan = run(&case, &point);
        let got = &plan.output(ProbeS).term;
        let n = (1..)
            .find(|n: &usize| n.pow(3) >= got.len())
            .expect("a cube");
        let entry = &case["arrays"]["elim_second"];
        let file = read(entry["file"].as_str().expect("the array's file"));
        // The array is [x][y][z] in Fortran order, x + n (y + n z).
        let at = |x: usize, y: usize, z: usize| (x * n + y) * n + z;
        let (mut off, mut asymmetry) = (0.0_f64, 0.0_f64);
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let g = got[at(x, y, z)];
                    off = off.max((g - file[x + n * (y + n * z)]).abs());
                    let mean = [
                        at(x, z, y),
                        at(y, x, z),
                        at(y, z, x),
                        at(z, x, y),
                        at(z, y, x),
                    ]
                    .iter()
                    .fold(g, |t, &i| t + got[i])
                        / 6.0;
                    asymmetry = asymmetry.max((g - mean).abs());
                }
            }
        }
        let top = largest(&file);
        let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar")
            + f64::EPSILON * METRIC_CONDITION * top;
        println!(
            "{name} elim_second: off {off:.2e} of max {top:.3e} (bar {bar:.2e}), \
             asymmetry {asymmetry:.2e}"
        );
        assert!(top > 0.0 && off <= bar, "{name} check (a): off by {off:e}");
        let couplings = &plan.output(ProbeS).coupling;
        let root = case["root"].as_u64().expect("the root") as usize;
        let others: Vec<usize> = (case["block"].as_array().expect("the block").iter())
            .map(|s| s.as_u64().expect("a root") as usize)
            .filter(|&s| s != root)
            .collect();
        let r = couplings.len() / (n * n);
        // ℍ^xy_Is against the harness's block_h_xy.
        let entry = &case["arrays"]["block_h_xy"];
        let file = read(entry["file"].as_str().expect("the array's file"));
        // The array is [s][x][y] over the block's other roots, Fortran
        // order, k + others (x + n y).
        let k = others.len();
        let mut off = 0.0_f64;
        for s in 0..r {
            for x in 0..n {
                for y in 0..n {
                    let want = (others.iter().position(|&t| t == s))
                        .map_or(0.0, |i| file[i + k * (x + n * y)]);
                    off = off.max((couplings[(s * n + x) * n + y] - want).abs());
                }
            }
        }
        let top = largest(&file);
        let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar")
            + f64::EPSILON * METRIC_CONDITION * top;
        println!("{name} block_h_xy: off {off:.2e} of max {top:.3e} (bar {bar:.2e})");
        assert!(
            top > 0.0 && off <= bar,
            "{name} ℍ^xy check (a): off by {off:e}"
        );
    }
}
