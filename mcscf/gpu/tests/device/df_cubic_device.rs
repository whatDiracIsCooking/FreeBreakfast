//! The state-specific DF-CASSCF cubic composed (tier 4,
//! `docs/casscf_cubic.md`, "Steps", "The bars"): `fb_mcscf::df_cubic::k3`
//! (the `df_cubic` step's body) and `df_cubic::response`
//! (`casscf_cubic_response`'s, k = 2, 1 and 0), on the CASSCF cubic's
//! harness (`casscf_cubic.json`, `tools/emit/casscf_cubic_prototype.py`)
//! case `h2o_631g`: `casscf_hessian.json`'s stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, root 0 at its committed
//! orbitals and CI (rows into the tree's AO order, `pyscf_rows`) and the
//! harness's converged `lambda_orb` and `lambda_ci`, loaded and never
//! solved. One plan of five steps on GPU 0, as the steps would run it: the
//! manager's B, the CASSCF's `df_hessian` body at the root, the root's γ
//! and Γ, `k3` over the body's products, then `response`.
//!
//! - **Check (a)**: each group against the harness's `e3` to `e0`, and
//!   their sum against its `cubic`, within twice the array's recorded
//!   error bar plus the device side's rounding `ε κ(M) max|e|`, κ(M) = 2e6
//!   the JKFIT set's metric conditioning (the page's "The bars").
//! - **Not gated**, printed: the total's largest asymmetry and its largest
//!   sum over the atoms on an index (translational invariance).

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
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::df_cubic::{
    K2Inputs, K3Inputs, K3Spans, ResponseSpans, k3, k3_least, response, response_least,
};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, FirstDerivatives, HessianStacks, body, stack_columns,
};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;
use common::pyscf_rows;

/// The ring of the manager's passes.
const RING: usize = 2;
/// The JKFIT set's metric conditioning, which a fitted term's rounding carries.
const KAPPA: f64 = 2e6;
/// The harness's case.
const CASE: &str = "h2o_631g";
/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// The harness's arrays, the four groups then their sum.
const ARRAYS: [&str; 5] = ["e3", "e2", "e1", "e0", "cubic"];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the file"))
        .expect("the file")
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    molecule: Molecule,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    /// C in the tree's AO order, the root, its energy.
    c: Vec<f64>,
    ci: Vec<f64>,
    energies: Vec<f64>,
    /// λ^x in the operator's layout, a column a coordinate: the packed
    /// pairs, then the CI row.
    lambda: Vec<f64>,
    /// [`ARRAYS`], each `[x, y, z]` at `x + n3 (y + n3 z)`, and its error bar.
    want: Vec<(Vec<f64>, f64)>,
    pool: HostPool,
}

impl Shared {
    fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
    fn dim(&self) -> usize {
        self.sets.0.count() * self.sets.1.count()
    }
    fn count(&self) -> usize {
        let (n, nc, a) = self.orbitals;
        Pairs::new(n, nc, a).expect("the space fits").count()
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    body: Slot<Body>,
    rdms: Slot<Rdms>,
    k3: Slot<K3>,
    response: Slot<Response>,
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

/// The calls' least of the ERI buffer: the body's, k3's, the point's and
/// the response's.
fn least(s: &Shared, gpus: usize) -> (usize, usize) {
    let (d, (n, nc, a)) = (&s.dims, s.orbitals);
    let nx = stack_columns(s.n_atom());
    let calls = [
        EriManager::active_space_least(d, (n, a), RING),
        EriManager::jk_least(d, (Some(nc + a), 1), (2, RING)),
        derivative::least(d, &s.aux, (n, nc, a)),
        EriManager::jk_derivative_least(d, &s.aux, 2, s.n_atom()),
        hessian_explicit::least(d, &s.aux, (nc, a), gpus),
        exy::least(d, n),
        EriManager::jk_least(d, (Some(nc + a), 1), (2 * nx, RING)),
        k3_least(d, &s.aux, (n, nc, a), gpus),
        response_least(d, &s.aux, (n, nc, a), gpus),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// The manager and, on gpu0, the metric, M¹, h, C and the root.
struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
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
        let (q, n, dim) = (s.dims.n_aux, s.dims.n_ao, s.dim());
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
            h: budget.device(0, n * n),
            c: budget.device(0, n * n),
            roots: budget.device(0, dim),
            staging: Some(budget.pinned(0, (3 * q * q).max(n * n).max(dim))),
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
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        out.staging = Some(upload(held, &s.ci, &mut out.roots, staging)?);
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

/// The host's first derivatives over every atom.
struct Built<'a>(&'a Shared);

impl FirstDerivatives for Built<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let s = self.0;
        metric_derivative_into(&s.aux, m1);
        overlap_derivative_into(&s.basis, 0..s.n_atom(), s_x);
    }

    fn core(&self, atoms: &std::ops::Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let s = self.0;
        kinetic_derivative_into(&s.basis, atoms.clone(), hx);
        let charges = point_charges(&s.molecule);
        potential_en_derivative_into(&s.basis, &charges, atoms.clone(), vx);
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// The CASSCF's `df_hessian`'s products at the root: F^\[x\], W_PQ, D and
/// W, the gradient's store and its partner.
struct Body {
    stacks: [Vec<f64>; 4],
    hamiltonian: Vec<f64>,
    field_connection: Vec<f64>,
    pieces: Vec<f64>,
    w_pq: Vec<f64>,
    densities: Vec<f64>,
    store: [Vec<f64>; 2],
    spans: Option<BodySpans>,
}

#[derive(Clone, Copy)]
struct BodyS;

impl Step<Run> for BodyS {
    const NAME: &'static str = "df_hessian";
    type Output = Body;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Body> {
        &bus.body
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Body> {
        let (n, nc, a) = s.orbitals;
        let n_atom = s.n_atom();
        let spans = BodySpans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            (nc, a),
            &s.sets,
            n_atom,
            (&[1.0], false),
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let (nx, n3) = (stack_columns(n_atom), 3 * n_atom);
        let (count, dim) = (s.count(), s.dim());
        Ok(Body {
            stacks: [nx * n * n, nx * count, nx * dim, 0].map(|len| vec![0.0; len]),
            hamiltonian: vec![0.0; nx],
            field_connection: vec![0.0; 3 * n3],
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; s.dims.n_aux * s.dims.n_aux],
            densities: vec![0.0; 2 * n * n],
            store: [(); 2].map(|()| vec![0.0; s.dims.n_aux * (nc + a) * (nc + a)]),
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut Body,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let eri = view.read(EriS);
        let (n, nc, a) = s.orbitals;
        let (n_atom, dim) = (s.n_atom(), s.dim());
        let Body {
            stacks: [fock, rhs_o, rhs_c, rhs_t],
            hamiltonian,
            field_connection,
            pieces,
            w_pq,
            densities,
            store: [store, partner],
            spans,
        } = out;
        let into = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: rhs_t,
                hamiltonian,
                root_rhs: [&mut [], &mut [], &mut []],
                roots: [&mut [], &mut [], &mut [], &mut []],
                n_roots: 1,
                walked: false,
                z_g_x: &mut [],
                energy_x: &mut [],
                field_connection,
            },
            terms: pieces,
            w_pq,
            densities,
            store: (store, partner),
        };
        let input = BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            space: (nc, a),
            sets: &s.sets,
            most: n_atom,
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * n)),
            roots: (part(&eri.roots, 0, dim), &[1.0], &s.energies),
            e_nuc: s.e_nuc,
            origin: [0.0; 3],
            metric: part(&eri.metric, 0, s.dims.n_aux * s.dims.n_aux),
            one_hot: &[1.0],
            dynamic: false,
            z: None,
            mix: None,
        };
        let spans = spans.take().expect("the spans are home");
        body(
            &eri.manager,
            (&s.dims, n_atom),
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            into,
        )
    }

    no_files!();
}

/// The root's γ and Γ on gpu0 and on the host.
struct Rdms {
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
    sets: Option<(Span<u64>, Span<u64>)>,
    device: [DeviceBuf<f64>; 3],
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct RdmS;

impl Step<Run> for RdmS {
    const NAME: &'static str = "rdms";
    type Output = Rdms;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Rdms> {
        &bus.rdms
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Rdms> {
        let (a, dim) = (s.orbitals.2, s.dim());
        let (alpha, beta) = &s.sets;
        let mut device = Layout::new();
        let sets = (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        lock_eri_and_every_gpu(budget);
        let strings = DeviceStringSet::staging_len(alpha).max(DeviceStringSet::staging_len(beta));
        Ok(Rdms {
            gamma: Vec::new(),
            gamma2: Vec::new(),
            sets: Some(sets),
            device: [a * a, a.pow(4), rdm::scratch_len(a, dim)].map(|len| budget.device(0, len)),
            staging: Some(budget.pinned(0, a.pow(4))),
            strings: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Rdms,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let eri = view.read(EriS);
        let (a, dim) = (s.orbitals.2, s.dim());
        let (alpha, beta) = &s.sets;
        let spans = out.sets.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, spans.0), alpha),
            DeviceStringSet::new(lease.device(0, spans.1), beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, alpha), (&mut sets.1, beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let [gamma, gamma2, scratch] = &mut out.device;
        let gpu = held.gpu(0);
        rdm::rdm12(
            gpu,
            (&sets.0, &sets.1),
            CiLayout::Full,
            &WEIGHTS,
            &part(&eri.roots, 0, dim),
            &mut part_mut(gamma, 0, a * a),
            &mut part_mut(gamma2, 0, a.pow(4)),
            scratch,
        )?;
        let mut staging = out.staging.take().expect("the staging is home");
        staging = gpu
            .stream()
            .download(staging, &part(gamma, 0, a * a))?
            .sync()?;
        out.gamma = staging[..a * a].to_vec();
        staging = gpu
            .stream()
            .download(staging, &part(gamma2, 0, a.pow(4)))?
            .sync()?;
        out.gamma2 = staging[..a.pow(4)].to_vec();
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The group k = 3, `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, and
/// the body's seconds.
struct K3 {
    e3: Vec<f64>,
    seconds: f64,
    spans: Option<K3Spans>,
}

#[derive(Clone, Copy)]
struct K3S;

impl Step<Run> for K3S {
    const NAME: &'static str = "df_cubic";
    type Output = K3;
    type Reads = (EriS, BodyS, RdmS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<K3> {
        &bus.k3
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<K3> {
        let n_atom = s.n_atom();
        let spans = K3Spans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            s.orbitals,
            &s.sets,
            n_atom,
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        Ok(K3 {
            e3: vec![f64::NAN; (3 * n_atom).pow(3)],
            seconds: 0.0,
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut K3,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, products, rdms) = (view.read(EriS), view.read(BodyS), view.read(RdmS));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let m = s.orbitals.0;
        let input = K3Inputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * m)),
            metric: part(&eri.metric, 0, q * q),
            rdms: (&rdms.gamma, &rdms.gamma2, 1.0),
            store: (&products.store[0], &products.store[1]),
            w_pq: &products.w_pq,
            densities: &products.densities,
            fock_x: &products.stacks[0][..3 * s.n_atom() * m * m],
        };
        let spans = out.spans.take().expect("the spans are home");
        let start = Instant::now();
        k3(
            &eri.manager,
            &s.dims,
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            0..3 * s.n_atom(),
            &mut out.e3,
        )?;
        out.seconds = start.elapsed().as_secs_f64();
        Ok(())
    }

    no_files!();
}

/// The groups k = 2, 1 and 0, each `(3 n_atom)³`, and the body's seconds.
struct Response {
    groups: [Vec<f64>; 3],
    seconds: f64,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at the root.
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(ResponseSpans, common::Tables)>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct ResponseS;

impl Step<Run> for ResponseS {
    const NAME: &'static str = "casscf_cubic_response";
    type Output = Response;
    type Reads = (EriS, RdmS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Response> {
        &bus.response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Response> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        sa_terms::fits(&s.dims, &s.aux, m, None)?;
        exy::fits(&s.dims, m, None)?;
        hessian_explicit::fits(&s.dims, &s.aux, (nc, a), 1, None)?;
        let n_atom = s.n_atom();
        let spans = ResponseSpans::new((&s.dims, n_atom), s.orbitals, &s.sets, n_atom)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(spans.bytes().0);
        let _: Span<u8> = pinned.span(spans.bytes().1);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.sets.0, &s.sets.1), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let strings =
            DeviceStringSet::staging_len(&s.sets.0).max(DeviceStringSet::staging_len(&s.sets.1));
        let dev = |len: usize| budget.device(0, len);
        Ok(Response {
            groups: [(); 3].map(|()| vec![0.0; (3 * n_atom).pow(3)]),
            seconds: 0.0,
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, s.count()].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            spans: Some((spans, tables)),
            staging: Some(budget.pinned(0, (n * m).max(n * n).max(a.pow(4)))),
            strings: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Response,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, rdms) = (view.read(EriS), view.read(RdmS));
        let (spans, tables) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let tables = tables.carve(lease, (&s.sets.0, &s.sets.1));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let manager = &eri.manager;
        let mut sets = tables.sets;
        let mut sigma = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.sets.0), (&mut sets.1, &s.sets.1)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        // The root's point: its active space and Fock.
        let (h, c) = (part(&eri.h, 0, n * n), part(&eri.c, 0, n * m));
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
            (h, c, m),
            (nc, a),
            s.e_nuc,
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        let [gamma, gamma2, _] = &rdms.device;
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, s.count()),
        };
        let staging = out.staging.take().expect("the staging is home");
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        out.staging = Some(staging);
        let point = Point {
            c,
            h,
            fock: &matrices,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            rdms: (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
            roots: part(&eri.roots, 0, s.dim()),
            weights: &WEIGHTS,
        };
        let first = {
            let atoms = 0..s.n_atom();
            let len = 3 * atoms.len() * n * n;
            let (mut sx, mut hx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
            overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
            kinetic_derivative_into(&s.basis, atoms.clone(), &mut hx);
            potential_en_derivative_into(&s.basis, &point_charges(&s.molecule), atoms, &mut vx);
            hx.iter_mut().zip(&vx).for_each(|(t, v)| *t += v);
            (sx, hx)
        };
        let charges = point_charges(&s.molecule);
        let input = K2Inputs {
            basis: (&s.basis, &s.aux),
            charges: &charges,
            point: &point,
            active: (e_core, &into),
            rdms: (&rdms.gamma, &rdms.gamma2),
            fit: (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q)),
            first: (&first.0, &first.1),
            lambda: &s.lambda,
        };
        let [e2, e1, e0] = &mut out.groups;
        let start = Instant::now();
        response(
            manager,
            &s.dims,
            held,
            (&mut tenants, &mut sigma, (&sets.0, &sets.1)),
            &input,
            [e2, e1, e0],
        )?;
        out.seconds = start.elapsed().as_secs_f64();
        Ok(())
    }

    no_files!();
}

/// The harness's case as a plan, budgeted and run.
#[allow(clippy::too_many_lines, reason = "the case's inputs, then the plan")]
fn run() -> Plan<Run> {
    let hessian = json("casscf_hessian.json");
    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == CASE)
        .expect("the case");
    assert_eq!(harness["root"], 0);
    assert_eq!(floats(&harness["weights"]), WEIGHTS);
    let point = (hessian["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == harness["point"]["case"])
        .expect("the point");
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
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let electrons = floats(&point["nelecas"]);
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let pyscf = read(point["arrays"]["c"].as_str().expect("C"));
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let sets = (
        StringSet::new(a, electrons[0] as usize).unwrap(),
        StringSet::new(a, electrons[1] as usize).unwrap(),
    );
    let dim = sets.0.count() * sets.1.count();
    // λ^x: each coordinate's K, its lower pairs packed, then its CI row.
    let n3 = 3 * molecule.natoms() as usize;
    let vector = |key: &str| read(harness["vectors"][key].as_str().expect("a vector"));
    let (orb, ci) = (vector("lambda_orb"), vector("lambda_ci"));
    assert_eq!(ci.len(), n3 * dim);
    let o = nc + a;
    let mut lambda = Vec::new();
    for z in 0..n3 {
        let k = &orb[z * m * m..][..m * m];
        for col in 0..o {
            for row in (if col < nc { nc } else { o })..m {
                lambda.push(k[row + m * col]);
            }
        }
        lambda.extend_from_slice(&ci[z * dim..][..dim]);
    }
    assert_eq!(
        lambda.len(),
        n3 * (Pairs::new(m, nc, a).unwrap().count() + dim)
    );
    let want = ARRAYS
        .iter()
        .map(|key| {
            let entry = &harness["arrays"][*key];
            (
                read(entry["file"].as_str().expect("the array's file")),
                entry["error_bar"].as_f64().expect("an error bar"),
            )
        })
        .collect();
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
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let shared = Shared {
        e_nuc: nuclear_repulsion_energy(&molecule),
        sets,
        basis,
        aux,
        dims,
        metric,
        h,
        molecule,
        orbitals: (m, nc, a),
        c,
        ci: read(point["arrays"]["ci"].as_str().expect("the roots"))[..dim].to_vec(),
        energies: floats(&harness["energies"]),
        lambda,
        want,
        pool: HostPool::new(2).unwrap(),
    };

    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        body: Slot::new(),
        rdms: Slot::new(),
        k3: Slot::new(),
        response: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(BodyS).add(RdmS).add(K3S).add(ResponseS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// Check (a): the four groups and their sum against the harness's.
///
/// Slow (`docs/testing.md`, "Slow cases"): every group composed over five
/// steps; `the_k3_group_is_the_harness_e3` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_groups_and_the_cubic_are_the_harness() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let plan = run();
    let s = &plan.bus().shared;
    let (k3, groups) = (plan.output(K3S), plan.output(ResponseS));
    let n3 = 3 * s.n_atom();
    let total: Vec<f64> = (0..n3.pow(3))
        .map(|i| k3.e3[i] + groups.groups.iter().map(|g| g[i]).sum::<f64>())
        .collect();
    let got = [
        &k3.e3,
        &groups.groups[0],
        &groups.groups[1],
        &groups.groups[2],
        &total,
    ];
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    let mut failed = Vec::new();
    for ((key, ours), (want, error_bar)) in ARRAYS.iter().zip(got).zip(&s.want) {
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * largest;
        let mut gap = 0.0_f64;
        for x in 0..n3 {
            for y in 0..n3 {
                for z in 0..n3 {
                    gap = gap.max((ours[at(x, y, z)] - want[x + n3 * (y + n3 * z)]).abs());
                }
            }
        }
        println!(
            "{CASE} {key}: {gap:.2e} of max {largest:.3e} (bar {bar:.2e}, error bar {error_bar:.1e})"
        );
        if !(largest > 0.0 && gap <= bar) {
            failed.push(format!("{key} off by {gap:e} (bar {bar:e})"));
        }
    }
    let (mut asymmetry, mut translation) = (0.0_f64, 0.0_f64);
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let ours = total[at(x, y, z)];
                for other in [at(y, x, z), at(x, z, y), at(z, y, x)] {
                    asymmetry = asymmetry.max((ours - total[other]).abs());
                }
            }
        }
    }
    for axis in 0..3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let sum: f64 = (0..s.n_atom())
                    .map(|atom| total[at(3 * atom + axis, y, z)])
                    .sum();
                translation = translation.max(sum.abs());
            }
        }
    }
    println!(
        "{CASE} cubic: asymmetry {asymmetry:.2e}, largest sum over the atoms {translation:.2e}; \
         k3 {:.2} s, response {:.2} s",
        k3.seconds, groups.seconds
    );
    assert!(failed.is_empty(), "check (a): {}", failed.join("; "));
}
