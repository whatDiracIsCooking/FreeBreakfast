//! `fb_mcscf::df_cubic::k3_averaged` (tier 4, `docs/casscf_cubic.md`,
//! "A state average's root"): path agreement. At `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals,
//! the CASSCF cubic's harness case `h2o_631g` (root 0 at weight 1, its
//! committed orbitals and CI, rows into the tree's AO order,
//! `pyscf_rows`), the one root's average with z = 0 (no transition RDMs,
//! K = 0, F[I^(x)] at the average the root's) is the state-specific
//! `k3` over the `df_hessian` body's store, W_PQ, D and W, to 1e-10 of
//! the largest element (`docs/testing.md`, "Acceptance criteria"): the
//! averaged path forms its store, its partner, W_PQ, D and F again at C.
//! One plan of five steps on GPU 0: the manager's B, the CASSCF's
//! `df_hessian` body at the root, the root's γ and Γ, then each body.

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
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_cubic::{K3Average, K3Inputs, K3Spans, k3, k3_averaged, k3_least};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, FirstDerivatives, HessianStacks, body, stack_columns,
};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{derivative, exy, hessian_explicit};

use crate::common;
use common::pyscf_rows;

/// The ring of the manager's passes.
const RING: usize = 2;
/// Path agreement's bar, relative to the largest element.
const AGREEMENT: f64 = 1e-10;
/// The harness's case.
const CASE: &str = "h2o_631g";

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
    molecule: Molecule,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    /// C in the tree's AO order, the root, its energy.
    c: Vec<f64>,
    ci: Vec<f64>,
    energies: Vec<f64>,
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
    averaged: Slot<K3>,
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

/// The calls' least of the ERI buffer: the body's and k3's.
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
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// The manager and, on gpu0, the metric, h, C and the root.
struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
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
            h: budget.device(0, n * n),
            c: budget.device(0, n * n),
            roots: budget.device(0, dim),
            staging: Some(budget.pinned(0, (q * q).max(n * n).max(dim))),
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
            e_nuc: nuclear_repulsion_energy(&s.molecule),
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

/// The root's γ and Γ on the host.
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
            &[1.0],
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

/// K's span past the spans' `device` bytes, at `n_mo` orbitals, and the
/// bytes of both.
fn kappa_span(device: usize, n_mo: usize) -> (usize, Span<f64>) {
    let mut layout = Layout::new();
    let _: Span<u8> = layout.span(device);
    let kappa = layout.span(n_mo * n_mo);
    (layout.bytes(), kappa)
}

/// The one root's average at z = 0 by `k3_averaged`.
#[derive(Clone, Copy)]
struct AveragedS;

impl Step<Run> for AveragedS {
    const NAME: &'static str = "df_cubic_averaged";
    type Output = K3;
    type Reads = (EriS, BodyS, RdmS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<K3> {
        &bus.averaged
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
        let spans = K3Spans::averaged(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            s.orbitals,
            &s.sets,
            n_atom,
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, kappa_span(device, s.orbitals.0).0);
        budget.scratch(0, Kind::Pinned, pinned);
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, spans.others().0);
            budget.scratch(gpu, Kind::Pinned, spans.others().1);
        }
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
        let (m, _, a) = s.orbitals;
        let spans = out.spans.take().expect("the spans are home");
        let mut kappa = lease.device(0, kappa_span(spans.bytes().0, m).1);
        held.gpu(0).stream().zero(&mut kappa)?;
        let fock_x = &products.stacks[0][..3 * s.n_atom() * m * m];
        let zeros = vec![0.0; fock_x.len()];
        let (gamma_t, gamma2_t) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
        let input = K3Inputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * m)),
            metric: part(&eri.metric, 0, q * q),
            rdms: (&rdms.gamma, &rdms.gamma2, 1.0),
            store: (&[], &[]),
            w_pq: &[],
            densities: &[],
            fock_x,
        };
        let average = K3Average {
            transition: (&gamma_t, &gamma2_t),
            fock_x_transition: &zeros,
            rdms: (&rdms.gamma, &rdms.gamma2),
            kappa: part(&kappa, 0, m * m),
            fock_x: (fock_x, &zeros),
        };
        let start = Instant::now();
        k3_averaged(
            &eri.manager,
            &s.dims,
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            &average,
            0..3 * s.n_atom(),
            &mut out.e3,
        )?;
        out.seconds = start.elapsed().as_secs_f64();
        Ok(())
    }

    no_files!();
}

/// The harness's case as a plan, budgeted and run.
fn run() -> Plan<Run> {
    let hessian = json("casscf_hessian.json");
    let first = &hessian["cases"][0];
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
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
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let electrons = floats(&first["nelecas"]);
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let m = orbitals.0;

    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == CASE)
        .expect("the case");
    assert_eq!(harness["root"], 0);
    assert_eq!(floats(&harness["weights"]), [1.0]);
    let point = (hessian["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == harness["point"]["case"])
        .expect("the point");
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let pyscf = read(point["arrays"]["c"].as_str().expect("C"));
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + m * i] = pyscf[from + m * i];
        }
    }

    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for s in 0..=p {
            let v = packed[p * (p + 1) / 2 + s];
            metric[p + q * s] = v;
            metric[s + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for s in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + s] + potential[p * (p + 1) / 2 + s];
            h[p + n * s] = v;
            h[s + n * p] = v;
        }
    }
    let shared = Shared {
        sets: (
            StringSet::new(orbitals.2, electrons[0] as usize).unwrap(),
            StringSet::new(orbitals.2, electrons[1] as usize).unwrap(),
        ),
        basis,
        aux,
        dims,
        metric,
        h,
        molecule,
        orbitals,
        c,
        ci: read(point["arrays"]["ci"].as_str().expect("the roots")),
        energies: floats(&harness["energies"]),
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
        averaged: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(BodyS).add(RdmS).add(K3S).add(AveragedS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The one root's average at z = 0 is the state-specific group.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k3_at_one_root_is_the_state_specific() {
    let plan = run();
    let (ours, theirs) = (plan.output(AveragedS), plan.output(K3S));
    let largest = theirs.e3.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let gap = (ours.e3.iter().zip(&theirs.e3)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    let bar = AGREEMENT * largest;
    println!(
        "{CASE} path agreement: {gap:.2e} of max {largest:.3e} (bar {bar:.2e}); k3 {:.2} s, \
         k3_averaged {:.2} s",
        theirs.seconds, ours.seconds
    );
    assert!(gap <= bar, "the averaged path is off by {gap:e}");
}
