//! `fb_mcscf::df_cubic::k3_averaged` (tier 4, `docs/casscf_cubic.md`,
//! "A state average's root", "The bars") against the CASSCF cubic's
//! harness (`casscf_cubic.json`) at three of its points, each
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals: `h2o_631g_sa2_unequal`, two roots at weights
//! (0.7, 0.3), root 1; `h2o_631g_sa2`, the equal pair (0.5, 0.5), root 1,
//! no pair rotating; `h2o_631g_sa3_mixed`, (0.4, 0.4, 0.2), root 0, an
//! equal-weight block beside a rotating root. Each with its orbitals (rows
//! into the tree's AO order, `pyscf_rows`), roots and multipliers z
//! loaded, never solved.
//!
//! One plan of five steps on GPU 0. The first builds the manager's B; the
//! second forms z's share as the step hands it over, `k3_average`: root
//! I's and the average's RDMs, z_c's transition, K, F\[I^(x)\] at the
//! average and its derivative along K. The third forms what the step
//! takes from elsewhere and the composed pieces read: root I's
//! F\[I^(x)\], the derivative walk at the one-hot point, L, h^(z) and W^z,
//! and F at the base and at the average and its F′ along K, apart from
//! `k3_averaged`'s own: `fock::build`'s generalized Fock at C (1 + t K),
//! by the five-point stencil, exact at F's degree four in t. The fourth
//! is `k3_averaged` over them; the fifth composes its pieces on the same
//! inputs, `explicit::{build, fit, rotated}` and `exyz::{build,
//! rotated}`.
//!
//! - **Check (a), the group**: `k3_averaged`'s accumulator against the
//!   harness's `e3`.
//! - **Check (a), the pieces**: the plain explicit pass and fit at the
//!   base `(γ_I + γ_T, Γ_I + Γ_T)` plus the rotated pair at the average's
//!   RDMs against `relaxed_exyz_skeleton`, and each of `exyz::build`'s
//!   five pieces at the base plus `rotated`'s at the average against its
//!   `relaxed_exyz_*` (`relaxed_exyz_third` among them).
//!
//! Each within twice the array's committed error bar plus ε κ(M)
//! max|term|, κ(M) = [`KAPPA`] the JKFIT metric's conditioning
//! (`df_cubic_k3_device.rs`). The first check with K ≠ 0 through `exyz`'s
//! rotation, so one rotated share must be over ten times its bar.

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
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::explicit;
use fb_mcscf::cubic::exyz::{self, Connection};
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::df_cubic::{
    K3Average, K3AverageInputs, K3AverageInto, K3AverageSpans, K3Inputs, K3Spans, k3_average,
    k3_averaged, k3_least,
};
use fb_mcscf::df_hessian::FirstDerivatives;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::sa_terms;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, gradient};

use crate::common;
use common::pyscf_rows;

/// The JKFIT set's metric conditioning a fitted term's rounding carries.
const KAPPA: f64 = 2e6;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The Coulomb pairs of the plain explicit pass, and of the rotated one.
const PAIRS: usize = 2;
const ROTATED_PAIRS: usize = 4;
/// `exyz`'s pieces, in `Connection`'s order.
const PIECES: [&str; 5] = [
    "third",
    "fock_first",
    "twice_first",
    "twice_second",
    "thrice",
];
/// The five-point stencil's offsets and weights, times `1 / h`: exact
/// through degree four.
const FIVE: [(f64, f64); 4] = [
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
];
/// The stencil's step at `‖K‖_F = 1`.
const H: f64 = 0.2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the fixture"))
        .expect("the fixture")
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
    /// C in the tree's AO order, the roots side by side, the weights and
    /// the root.
    c: Vec<f64>,
    ci: Vec<f64>,
    weights: Vec<f64>,
    root: usize,
    /// z, one column in the operator's layout.
    z: Vec<f64>,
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
        let (m, nc, a) = self.orbitals;
        Pairs::new(m, nc, a).expect("the space fits").count()
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    form: Slot<Form>,
    inputs: Slot<InputsOut>,
    k3: Slot<K3>,
    pieces: Slot<Composed>,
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

/// `host` up into the head of `device` through `staging`, waited on.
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

/// `from` down through `staging` into a vector.
fn download(
    held: &mut Held<'_>,
    from: &Part<'_, f64>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let home = staging.take().expect("the staging is home");
    let home = held.gpu(0).stream().download(home, from)?.sync()?;
    let v = home[..from.len()].to_vec();
    *staging = Some(home);
    Ok(v)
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

/// The calls' least of the ERI buffer.
fn least(s: &Shared, gpus: usize) -> (usize, usize) {
    let (d, aux) = (&s.dims, &s.aux);
    let (m, nc, a) = s.orbitals;
    let o = nc + a;
    let calls = [
        EriManager::active_space_least(d, (m, a), RING),
        EriManager::jk_least(d, (Some(o), 1), (2, RING)),
        derivative::least(d, aux, (m, nc, a)),
        sa_terms::least(d, aux, m),
        exy::least(d, m),
        hessian_explicit::least(d, aux, (nc, a), gpus),
        gradient::least(d, aux, o, gpus),
        EriManager::transform_least(d, (m, m)),
        EriManager::transform_derivative_least(d, aux, (m, m)),
        EriManager::three_center_least(d, aux, (o, m), ROTATED_PAIRS, gpus),
        k3_least(d, aux, (m, nc, a), gpus),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// The manager and, on gpu0, the metric, M¹, h, C and the roots.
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
        let (q, n, m) = (s.dims.n_aux, s.dims.n_ao, s.orbitals.0);
        let roots = s.ci.len();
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
            c: budget.device(0, n * m),
            roots: budget.device(0, roots),
            staging: Some(budget.pinned(0, (3 * q * q).max(n * n).max(roots))),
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
        let q = s.dims.n_aux;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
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

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.n_atom();
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut hx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut hx);
    potential_en_derivative_into(&s.basis, &point_charges(&s.molecule), atoms, &mut vx);
    hx.iter_mut().zip(&vx).for_each(|(t, v)| *t += v);
    (sx, hx)
}

/// `C (1 + t K)` on the host, `c` `n × m`.
fn moved(c: &[f64], (n, m): (usize, usize), kappa: &[f64], t: f64) -> Vec<f64> {
    let mut out = c.to_vec();
    for y in 0..m {
        for mu in 0..n {
            out[mu + n * y] += t
                * (0..m)
                    .map(|r| c[mu + n * r] * kappa[r + m * y])
                    .sum::<f64>();
        }
    }
    out
}

/// The two string sets' device spans.
type Sets = (Span<u64>, Span<u64>);

/// z's share from `k3_average`, on the host, and K on gpu0.
struct Form {
    root: (Vec<f64>, Vec<f64>),
    average: (Vec<f64>, Vec<f64>),
    transition: (Vec<f64>, Vec<f64>),
    fock_x_transition: Vec<f64>,
    fock_x: (Vec<f64>, Vec<f64>),
    kappa: Vec<f64>,
    on_device: DeviceBuf<f64>,
    spans: Option<(K3AverageSpans, Sets)>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct FormS;

impl Step<Run> for FormS {
    const NAME: &'static str = "k3_average";
    type Output = Form;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Form> {
        &bus.form
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Form> {
        let (m, _, a) = s.orbitals;
        let n_atom = s.n_atom();
        let spans = K3AverageSpans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            s.orbitals,
            &s.sets,
            &s.weights,
            n_atom,
        )?;
        let (alpha, beta) = &s.sets;
        let mut device = Layout::new();
        let _: Span<u8> = device.span(spans.bytes().0);
        let sets = (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, spans.bytes().1);
        lock_eri_and_every_gpu(budget);
        let strings = DeviceStringSet::staging_len(alpha).max(DeviceStringSet::staging_len(beta));
        let stack = 3 * n_atom * m * m;
        Ok(Form {
            root: (vec![f64::NAN; a * a], vec![f64::NAN; a.pow(4)]),
            average: (vec![f64::NAN; a * a], vec![f64::NAN; a.pow(4)]),
            transition: (vec![f64::NAN; a * a], vec![f64::NAN; a.pow(4)]),
            fock_x_transition: vec![f64::NAN; stack],
            fock_x: (vec![f64::NAN; stack], vec![f64::NAN; stack]),
            kappa: Vec::new(),
            on_device: budget.device(0, m * m),
            spans: Some((spans, sets)),
            staging: Some(budget.pinned(0, m * m)),
            strings: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Form,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let eri = view.read(EriS);
        let (n, m) = (s.dims.n_ao, s.orbitals.0);
        let (spans, sets) = out.spans.take().expect("laid out once");
        let (alpha, beta) = &s.sets;
        let mut device_sets = (
            DeviceStringSet::new(lease.device(0, sets.0), alpha),
            DeviceStringSet::new(lease.device(0, sets.1), beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut device_sets.0, alpha), (&mut device_sets.1, beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let input = K3AverageInputs {
            basis: (&s.basis, &s.aux),
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * m)),
            e_nuc: s.e_nuc,
            sets: (&device_sets.0, &device_sets.1),
            roots: part(&eri.roots, 0, s.ci.len()),
            weights: &s.weights,
            root: s.root,
            z: &s.z,
        };
        let Form {
            root,
            average,
            transition,
            fock_x_transition,
            fock_x,
            on_device,
            ..
        } = out;
        k3_average(
            &eri.manager,
            &s.dims,
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            K3AverageInto {
                root: (&mut root.0, &mut root.1),
                transition: (&mut transition.0, &mut transition.1),
                fock_x_transition,
                average: (&mut average.0, &mut average.1),
                fock_x: (&mut fock_x.0, &mut fock_x.1),
                kappa: part_mut(on_device, 0, m * m),
            },
        )?;
        out.kappa = download(held, &part(&out.on_device, 0, m * m), &mut out.staging)?;
        Ok(())
    }

    no_files!();
}

/// What the steps hand `k3_averaged` and the composed pieces, on the host:
/// each F\[I^(x)\] stack `3 n_atom n_mo²`, each F `n_mo²`.
#[derive(Default)]
struct Inputs {
    /// γ and Γ: root I's, the average's and the base `γ_I + γ_T`.
    root: (Vec<f64>, Vec<f64>),
    average: (Vec<f64>, Vec<f64>),
    base: (Vec<f64>, Vec<f64>),
    /// z_c's transition γ_T and Γ_T.
    transition: (Vec<f64>, Vec<f64>),
    /// F\[I^(x)\]: root I's, the transition's, the average's and its
    /// derivative along K.
    fock_x_root: Vec<f64>,
    fock_x_transition: Vec<f64>,
    fock_x_average: (Vec<f64>, Vec<f64>),
    /// K, z_orb's pairs unpacked, `n_mo²`.
    kappa: Vec<f64>,
    /// F at the base, at the average, and the average's derivative along K.
    fock_base: Vec<f64>,
    fock_average: (Vec<f64>, Vec<f64>),
    /// L over (C, C), h^(z) and W^z of every coordinate.
    factor: Vec<f64>,
    h_x: Vec<f64>,
    w_x: Vec<f64>,
}

/// [`Inputs`]' step and its buffers on gpu0.
struct InputsOut {
    got: Inputs,
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the gradient at root I, at the average and at a
    /// moved point.
    matrices: [[DeviceBuf<f64>; 4]; 3],
    /// γ and Γ at root I, at the average and at the base.
    gamma: [DeviceBuf<f64>; 3],
    gamma2: [DeviceBuf<f64>; 3],
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    moved: DeviceBuf<f64>,
    h_x: DeviceBuf<f64>,
    tau_x: DeviceBuf<f64>,
    w_x: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(derivative::Spans, common::Tables)>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct InputsS;

impl Step<Run> for InputsS {
    const NAME: &'static str = "inputs";
    type Output = InputsOut;
    type Reads = (EriS, FormS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<InputsOut> {
        &bus.inputs
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<InputsOut> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        let (count, dim, atoms) = (s.count(), s.dim(), s.n_atom());
        let (n3, r) = (3 * atoms, s.weights.len());
        let (alpha, beta) = &s.sets;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), alpha, beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (r, atoms),
        );
        let tables = common::Tables::new(&mut device, &s.dims, (alpha, beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let strings = DeviceStringSet::staging_len(alpha).max(DeviceStringSet::staging_len(beta));
        let most = [n * m, n * n, a.pow(4), count, m * m, n3 * q * m * m];
        Ok(InputsOut {
            got: Inputs::default(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [0; 3].map(|_| [m * m, m * m, m * m, count].map(dev)),
            gamma: [a * a; 3].map(dev),
            gamma2: [a.pow(4); 3].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            moved: dev(n * m),
            h_x: dev(n3 * m * m),
            tau_x: dev(n3 * m * m),
            w_x: dev(n3 * q * m * m),
            slab: vec![f64::NAN; q * a * m],
            spans: Some((walk, tables)),
            staging: Some(budget.pinned(0, most.into_iter().max().unwrap_or(0))),
            strings: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the point, its two RDMs and the walk, then F′"
    )]
    fn compute(
        out: &mut InputsOut,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, form) = (view.read(EriS), view.read(FormS));
        let manager = &eri.manager;
        let (walk, tables) = out.spans.take().expect("laid out once");
        let mut walk = walk.carve(lease);
        let tables = tables.carve(lease, (&s.sets.0, &s.sets.1));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (mm, n_atom, count) = (m * m, s.n_atom(), s.count());
        let n3 = 3 * n_atom;
        let lr = s.ci.len();
        let bases = (&s.dims, (&s.basis, &s.aux));
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let (sx, hx) = one_electron(s);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.sets.0), (&mut sets.1, &s.sets.1)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let (h, c) = (part(&eri.h, 0, n * n), part(&eri.c, 0, n * m));
        let roots = part(&eri.roots, 0, lr);
        let got = &mut out.got;

        // The active space at C, then root I's RDMs and Fock at its one-hot
        // weights and the average's.
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, mm * a * a),
            papa: part_mut(papa, 0, mm * a * a),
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
        let mut one_hot = vec![0.0; s.weights.len()];
        one_hot[s.root] = 1.0;
        let [m_root, m_average, m_moved] = &mut out.matrices;
        let [g_root, g_average, g_base] = &mut out.gamma;
        let [g2_root, g2_average, g2_base] = &mut out.gamma2;
        let mut staging = out.staging.take();
        let mut built = Vec::new();
        for (weights, matrices, gamma, gamma2) in [
            (&one_hot, m_root, &mut *g_root, &mut *g2_root),
            (&s.weights, m_average, &mut *g_average, &mut *g2_average),
        ] {
            rdm::rdm12(
                held.gpu(0),
                (&sets.0, &sets.1),
                CiLayout::Full,
                weights,
                &roots,
                &mut part_mut(gamma, 0, a * a),
                &mut part_mut(gamma2, 0, a.pow(4)),
                &mut out.rdm_scratch,
            )?;
            let [inactive, active, generalized, gradient] = matrices;
            let mut at = Matrices {
                inactive: part_mut(inactive, 0, mm),
                active: part_mut(active, 0, mm),
                generalized: part_mut(generalized, 0, mm),
                gradient: part_mut(gradient, 0, count),
            };
            let (_, back) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging.take().expect("home")),
                &mut at,
            )?;
            staging = Some(back);
            built.push(at);
        }
        let [root_fock, average_fock] =
            <[_; 2]>::try_from(built).unwrap_or_else(|_| unreachable!("two points"));
        got.fock_average.0 = download(held, &part(&average_fock.generalized, 0, mm), &mut staging)?;
        let integrals_at = (
            part(&into.ppaa, 0, mm * a * a),
            part(&into.papa, 0, mm * a * a),
        );
        let root_point = Point {
            c,
            h,
            fock: &root_fock,
            integrals: integrals_at,
            rdms: (part(g_root, 0, a * a), part(g2_root, 0, a.pow(4))),
            roots,
            weights: &one_hot,
        };

        // F[I^(x)] at root I, a walk at the one-hot point: the K3Inputs'
        // stack, its Θ rows the pairs rotating at those weights.
        let n_theta = rotating_pairs(&one_hot).filter(|&p| p).count();
        let r = s.weights.len();
        let per = [mm, count, s.dim() * r, n_theta, r * r];
        let [mut fock_x, mut orb, mut ci, mut theta, mut ham] = per.map(|p| vec![f64::NAN; n3 * p]);
        walk.run(
            manager,
            bases,
            held,
            (&mut response, (&sets.0, &sets.1)),
            0..n_atom,
            (&sx, &hx),
            m1,
            &root_point,
            &mut Stacks {
                fock: &mut fock_x,
                rhs_orbital: &mut orb,
                rhs_ci: &mut ci,
                rhs_theta: &mut theta,
                hamiltonian: &mut ham,
            },
        )?;
        got.fock_x_root = fock_x;
        let kappa = form.kappa.clone();

        // L, h^(z) and W^z at C.
        walk.integrals(
            manager,
            bases,
            held,
            0..n_atom,
            (&sx, &hx),
            m1,
            c,
            (&mut out.h_x, &mut out.tau_x, &mut out.w_x),
        )?;
        got.h_x = download(held, &part(&out.h_x, 0, n3 * mm), &mut staging)?;
        got.w_x = download(held, &part(&out.w_x, 0, n3 * q * mm), &mut staging)?;
        got.factor = vec![f64::NAN; q * mm];
        manager.transform(
            &s.dims,
            &s.basis,
            held,
            (c, m),
            (c, m),
            (None, &mut got.factor),
        )?;

        // F at the base, then F at the average at C (1 + t K) for the
        // stencil, the active space formed again at each.
        let base: (Vec<f64>, Vec<f64>) = (
            form.root
                .0
                .iter()
                .zip(&form.transition.0)
                .map(|(x, y)| x + y)
                .collect(),
            form.root
                .1
                .iter()
                .zip(&form.transition.1)
                .map(|(x, y)| x + y)
                .collect(),
        );
        let mut home = staging.take().expect("home");
        home = upload(held, &base.0, g_base, home)?;
        home = upload(held, &base.1, g2_base, home)?;
        staging = Some(home);
        let norm = kappa.iter().map(|k| k * k).sum::<f64>().sqrt();
        let step = H / norm;
        let mut fock_k = vec![0.0; mm];
        let jobs = std::iter::once((0.0, None)).chain(FIVE.map(|(t, w)| (t * step, Some(w))));
        for (t, weight) in jobs {
            let (rdms, at_c) = match weight {
                None => ((part(g_base, 0, a * a), part(g2_base, 0, a.pow(4))), c),
                Some(_) => {
                    let mut home = staging.take().expect("home");
                    home = upload(held, &moved(&s.c, (n, m), &kappa, t), &mut out.moved, home)?;
                    staging = Some(home);
                    let gammas = (part(g_average, 0, a * a), part(g2_average, 0, a.pow(4)));
                    (gammas, part(&out.moved, 0, n * m))
                }
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (h, at_c, m),
                (nc, a),
                s.e_nuc,
                (&mut work, &mut out.slab),
                &mut into,
            )?;
            let [inactive, active, generalized, gradient] = &mut *m_moved;
            let mut at = Matrices {
                inactive: part_mut(inactive, 0, mm),
                active: part_mut(active, 0, mm),
                generalized: part_mut(generalized, 0, mm),
                gradient: part_mut(gradient, 0, count),
            };
            let (_, back) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (h, at_c, m),
                (nc, a),
                (e_core, &into),
                rdms,
                (&mut out.fock_scratch, staging.take().expect("home")),
                &mut at,
            )?;
            staging = Some(back);
            let f = download(held, &part(&at.generalized, 0, mm), &mut staging)?;
            match weight {
                None => got.fock_base = f,
                Some(w) => {
                    for (d, v) in fock_k.iter_mut().zip(&f) {
                        *d += w / step * v;
                    }
                }
            }
        }
        got.fock_average.1 = fock_k;
        got.root = form.root.clone();
        got.average = form.average.clone();
        got.base = base;
        got.transition = form.transition.clone();
        got.fock_x_transition = form.fock_x_transition.clone();
        got.fock_x_average = form.fock_x.clone();
        got.kappa = kappa;
        out.staging = staging;
        Ok(())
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

/// The group k = 3, `(3 n_atom)³`, and the body's seconds.
struct K3 {
    e3: Vec<f64>,
    seconds: f64,
    kappa: DeviceBuf<f64>,
    spans: Option<K3Spans>,
    staging: Option<PinnedBuf<f64>>,
}

#[derive(Clone, Copy)]
struct K3S;

impl Step<Run> for K3S {
    const NAME: &'static str = "df_cubic";
    type Output = K3;
    type Reads = (EriS, InputsS);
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
        let (n_atom, m) = (s.n_atom(), s.orbitals.0);
        let spans = K3Spans::averaged(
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
            kappa: budget.device(0, m * m),
            spans: Some(spans),
            staging: Some(budget.pinned(0, m * m)),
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
        let (eri, inputs) = (view.read(EriS), view.read(InputsS));
        let got = &inputs.got;
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let m = s.orbitals.0;
        let staging = out.staging.take().expect("the staging is home");
        out.staging = Some(upload(held, &got.kappa, &mut out.kappa, staging)?);
        let input = K3Inputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * m)),
            metric: part(&eri.metric, 0, q * q),
            rdms: (&got.root.0, &got.root.1, 1.0),
            store: (&[], &[]),
            w_pq: &[],
            densities: &[],
            fock_x: &got.fock_x_root,
        };
        let average = K3Average {
            transition: (&got.transition.0, &got.transition.1),
            fock_x_transition: &got.fock_x_transition,
            rdms: (&got.average.0, &got.average.1),
            kappa: part(&out.kappa, 0, m * m),
            fock_x: (&got.fock_x_average.0, &got.fock_x_average.1),
        };
        let spans = out.spans.take().expect("the spans are home");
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

/// The composed pieces, each `(3 n_atom)³`: the skeleton's plain pass
/// and fit and its rotated pair, then each `exyz` piece at the base and
/// its rotated share.
struct Composed {
    skeleton: [Vec<f64>; 4],
    connection: [[Vec<f64>; 2]; 5],
    /// The step's buffers on gpu0.
    c: DeviceBuf<f64>,
    d_core: DeviceBuf<f64>,
    d_act: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    fock: [DeviceBuf<f64>; 3],
    factor: DeviceBuf<f64>,
    h_x: DeviceBuf<f64>,
    w_x: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    spans: Option<(hessian_explicit::Spans, explicit::Spans, exyz::Spans)>,
    /// Where the plain cubic pass's, the rotated one's, the fit's, the
    /// run's pass's and the records' resident scratch start.
    pasts: [(usize, usize); 5],
}

#[derive(Clone, Copy)]
struct PiecesS;

/// `D_c = 2 C_core C_coreᵀ` and `D_a = C_act γ C_actᵀ` of `c`, `n_ao²` each.
fn densities(c: &[f64], n: usize, (nc, a): (usize, usize), gamma: &[f64]) -> [Vec<f64>; 2] {
    let mut d_core = vec![0.0; n * n];
    let mut d_act = vec![0.0; n * n];
    for nu in 0..n {
        for mu in 0..n {
            d_core[mu + n * nu] = 2.0 * (0..nc).map(|i| c[mu + n * i] * c[nu + n * i]).sum::<f64>();
            d_act[mu + n * nu] = (0..a * a)
                .map(|tu| {
                    let (t, u) = (tu % a, tu / a);
                    c[mu + n * (nc + t)] * gamma[tu] * c[nu + n * (nc + u)]
                })
                .sum();
        }
    }
    [d_core, d_act]
}

impl Step<Run> for PiecesS {
    const NAME: &'static str = "pieces";
    type Output = Composed;
    type Reads = (EriS, InputsS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Composed> {
        &bus.pieces
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Composed> {
        let d = &s.dims;
        let (n, q) = (d.n_ao, d.n_aux);
        let (m, nc, a) = s.orbitals;
        let n_atom = s.n_atom();
        let (n3, n33) = (3 * n_atom, (3 * n_atom).pow(3));
        let hessian = hessian_explicit::Spans::new(d, n_atom, (m, nc, a), n_atom);
        let plain = hessian.gpu0();
        let rotated = EriManager::cubic_scratch(d, n_atom, PAIRS, plain);
        let fit = EriManager::cubic_scratch(d, n_atom, ROTATED_PAIRS, rotated);
        let run = EriManager::fit_scratch(d, fit);
        let records = EriManager::hessian_scratch(d, n_atom, PAIRS, run);
        let own = EriManager::transform_derivative_scratch(d, records);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(own.0);
        let _: Span<u8> = pinned.span(own.1);
        let explicit = explicit::Spans::new((&mut device, &mut pinned), d, n_atom, (nc, a), n_atom)
            .with_rotation((&mut device, &mut pinned), m);
        let connection = exyz::Spans::new((&mut device, &mut pinned), d, n_atom, (m, nc, a))
            .with_rotation((&mut device, &mut pinned));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let most = [n * n, n * m, q * m * m, n3 * q * m * m];
        Ok(Composed {
            skeleton: [(); 4].map(|()| vec![0.0; n33]),
            connection: [(); 5].map(|()| [(); 2].map(|()| vec![0.0; n33])),
            c: dev(n * m),
            d_core: dev(n * n),
            d_act: dev(n * n),
            kappa: dev(m * m),
            fock: [m * m; 3].map(dev),
            factor: dev(q * m * m),
            h_x: dev(n3 * m * m),
            w_x: dev(n3 * q * m * m),
            staging: Some(budget.pinned(0, most.into_iter().max().unwrap_or(0))),
            spans: Some((hessian, explicit, connection)),
            pasts: [plain, rotated, fit, run, records],
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the skeleton's two shares, then the connection's"
    )]
    fn compute(
        out: &mut Composed,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, inputs) = (view.read(EriS), view.read(InputsS));
        let got = &inputs.got;
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (o, mm) = (nc + a, m * m);
        let n3 = 3 * s.n_atom();
        let pool = &s.pool;
        let (hessian, explicit_spans, connection) = out.spans.take().expect("laid out once");
        let mut hessian = hessian.carve(lease);
        let mut explicit_t = explicit_spans.carve(lease);
        let mut connection = connection.carve(lease);
        let [
            mut cubic,
            mut rotated,
            mut fit_scratch,
            mut run,
            mut records,
        ] = out.pasts.map(|past| ResidentScratch::new(lease, past));
        let (metric, m1) = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let [d_core, d_act] = densities(&s.c, n, (nc, a), &got.base.0);
        let mut staging = out.staging.take().expect("the staging is home");
        let [f_base, f_average, f_average_k] = &mut out.fock;
        for (host, device) in [
            (&s.c, &mut out.c),
            (&d_core, &mut out.d_core),
            (&d_act, &mut out.d_act),
            (&got.kappa, &mut out.kappa),
            (&got.fock_base, f_base),
            (&got.fock_average.0, f_average),
            (&got.fock_average.1, f_average_k),
            (&got.factor, &mut out.factor),
            (&got.h_x, &mut out.h_x),
            (&got.w_x, &mut out.w_x),
        ] {
            staging = upload(held, host, device, staging)?;
        }
        out.staging = Some(staging);
        let c = part(&out.c, 0, n * m);
        let kappa = part(&out.kappa, 0, mm);

        // The skeleton at the base: the Hessian's store, partner and W, the
        // pairs', the plain pass and the fit.
        let (gamma, gamma2) = (&got.base.0[..], &got.base.1[..]);
        let mut store = vec![0.0; q * o * o];
        let mut partner = vec![0.0; q * o * o];
        let mut w = vec![0.0; q * q];
        {
            let mut parts = [(); 4].map(|()| vec![0.0; n3 * n3]);
            let [three_center, cross_coulomb, cross_exchange, cross_active] = &mut parts;
            hessian.build(
                &eri.manager,
                (dims, b),
                held,
                (c, m),
                (nc, a),
                (gamma, gamma2, 1.0),
                (metric, m1),
                (&mut store, &mut partner),
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: &mut w,
                },
            )?;
        }
        let (dc, da) = (part(&out.d_core, 0, n * n), part(&out.d_act, 0, n * n));
        let (mut d_c, mut d_a) = (vec![0.0; q], vec![0.0; q]);
        eri.manager
            .coulomb_vector(dims, &s.basis, held, dc, &mut d_c)?;
        eri.manager
            .coulomb_vector(dims, &s.basis, held, da, &mut d_a)?;
        let v: Vec<f64> = d_c.iter().zip(&d_a).map(|(c, a)| c + a).collect();
        let coulomb = [(&v[..], dc), (&d_c[..], da)];
        let c_occ = part(&out.c, 0, n * o);
        let dd: Vec<f64> = d_core.iter().zip(&d_act).map(|(c, a)| c + a).collect();
        let mut term = vec![0.0; n3.pow(3)];
        let [pass, fit, pass_k, fit_k] = &mut out.skeleton;
        explicit::build(
            &eri.manager,
            (dims, b, &s.molecule),
            (held, pool),
            &mut cubic,
            (Store::new(&store[..], c_occ, c_occ, -1.0), &coulomb),
            (&dd, &w, 1.0),
            (pass, &mut term),
        )?;
        explicit_t.fit(
            &eri.manager,
            (dims, b),
            (held, pool),
            (&mut run, &mut records),
            (c_occ, nc),
            (dc, da),
            (gamma, gamma2, 1.0),
            (metric, m1),
            &partner,
            fit,
        )?;
        // z_o's share of it, along K at the average's RDMs.
        explicit_t.rotated(
            &eri.manager,
            (dims, b, &s.molecule),
            (held, pool),
            (&mut rotated, &mut fit_scratch, &mut run, &mut records),
            (c, m),
            nc,
            (&got.average.0, &got.average.1),
            (metric, m1),
            kappa,
            (pass_k, fit_k),
        )?;

        // The connection pieces at the base, then along K at the average.
        let (sx, _) = one_electron(s);
        let fock_x_base: Vec<f64> = (got.fock_x_root.iter())
            .zip(&got.fock_x_transition)
            .map(|(x, y)| x + y)
            .collect();
        let integrals = (
            part(&out.factor, 0, q * mm),
            part(&eri.h, 0, n * n),
            part(&out.h_x, 0, n3 * mm),
            part(&out.w_x, 0, n3 * q * mm),
        );
        let [third, fock_first, twice_first, twice_second, thrice] = &mut out.connection;
        connection.build(
            &s.basis,
            held,
            (c, part(&out.fock[0], 0, mm)),
            (gamma, gamma2, 1.0),
            (&sx, &fock_x_base),
            integrals,
            0..n3,
            Connection {
                third: &mut third[0],
                fock_first: &mut fock_first[0],
                twice_first: &mut twice_first[0],
                twice_second: &mut twice_second[0],
                thrice: &mut thrice[0],
            },
        )?;
        connection.rotated(
            &s.basis,
            held,
            (c, kappa),
            (part(&out.fock[1], 0, mm), part(&out.fock[2], 0, mm)),
            (&got.average.0, &got.average.1, 1.0),
            (&sx, &got.fock_x_average.0, &got.fock_x_average.1),
            integrals,
            0..n3,
            Connection {
                third: &mut third[1],
                fock_first: &mut fock_first[1],
                twice_first: &mut twice_first[1],
                twice_second: &mut twice_second[1],
                thrice: &mut thrice[1],
            },
        )?;
        Ok(())
    }

    no_files!();
}

/// The harness's (orb, ci, theta) of one vector in the operator's layout
/// at `weights`: the packed pairs, each root's d, then Θ_sr for each pair
/// r < s rotating at `weights` (`df_cubic_k2_sa_device.rs`).
fn pack(
    (orb, ci, theta): (&[f64], &[f64], &[f64]),
    (m, nc, a): (usize, usize, usize),
    weights: &[f64],
) -> Vec<f64> {
    let o = nc + a;
    let r = weights.len();
    let mut out = Vec::new();
    for q in 0..o {
        for p in (if q < nc { nc } else { o })..m {
            out.push(orb[p + m * q]);
        }
    }
    out.extend_from_slice(ci);
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotating_pairs(weights)) {
        if rotates {
            out.push(theta[high + r * low]);
        }
    }
    out
}

/// The harness's case at its point, budgeted and run.
fn run(case: &str) -> (Plan<Run>, serde_json::Value) {
    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == case)
        .expect("the case")
        .clone();
    let hessian = json("casscf_hessian.json");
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
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let electrons = floats(&point["nelecas"]);
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let m = orbitals.0;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let order = pyscf_rows(&basis);
    let pyscf = read(point["arrays"]["c"].as_str().expect("C"));
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let weights = floats(&harness["weights"]);
    let dim = size("na") * size("nb");
    // An equal pair has no Θ, and no file for it.
    let vector = |key: &str| {
        (harness["vectors"][key].as_str())
            .map(read)
            .unwrap_or_default()
    };
    let z = pack(
        (&vector("z_orb"), &vector("z_ci"), &vector("z_theta")),
        orbitals,
        &weights,
    );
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
        sets: (
            StringSet::new(orbitals.2, electrons[0] as usize).unwrap(),
            StringSet::new(orbitals.2, electrons[1] as usize).unwrap(),
        ),
        e_nuc: nuclear_repulsion_energy(&molecule),
        basis,
        aux,
        dims,
        metric,
        h,
        molecule,
        orbitals,
        c,
        ci: read(point["arrays"]["ci"].as_str().expect("the roots"))[..dim * weights.len()]
            .to_vec(),
        root: harness["root"].as_u64().expect("the root") as usize,
        weights,
        z,
        pool: HostPool::new(2).unwrap(),
    };
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        form: Slot::new(),
        inputs: Slot::new(),
        k3: Slot::new(),
        pieces: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(FormS).add(InputsS).add(K3S).add(PiecesS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    (plan, harness)
}

fn largest(x: &[f64]) -> f64 {
    assert!(x.iter().all(|v| v.is_finite()), "not finite");
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn off(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()))
}

/// `got` against the harness's array `key`: its gap and bar.
fn against(harness: &serde_json::Value, key: &str, got: &[f64]) -> (f64, f64) {
    let entry = &harness["arrays"][key];
    let want = read(entry["file"].as_str().expect("the array's file"));
    let error_bar = entry["error_bar"].as_f64().expect("an error bar");
    let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * largest(got);
    (off(got, &want), bar)
}

/// `k3_averaged` against `e3`, and its composed pieces against the
/// relaxed exyz's (module docs).
///
/// Slow (`docs/testing.md`, "Slow cases"): z's share and each piece at one of
/// three points; `k3_at_one_root_is_the_state_specific` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k3_averaged_and_its_pieces_are_the_harness_at_the_state_average() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    check("h2o_631g_sa2_unequal");
}

/// As at the state average, at the equal pair: no Θ in z, z_o alone.
///
/// Slow (`docs/testing.md`, "Slow cases"): z's share and each piece at one of
/// three points; `k3_at_one_root_is_the_state_specific` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k3_averaged_and_its_pieces_are_the_harness_at_an_equal_pair() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    check("h2o_631g_sa2");
}

/// As at the state average, at an equal-weight block beside a rotating
/// root: Θ only for the pairs `rotating_pairs` keeps.
///
/// Slow (`docs/testing.md`, "Slow cases"): z's share and each piece at one of
/// three points; `k3_at_one_root_is_the_state_specific` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k3_averaged_and_its_pieces_are_the_harness_at_an_equal_block() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    check("h2o_631g_sa3_mixed");
}

/// `case`'s checks (module docs).
fn check(case: &str) {
    let start = Instant::now();
    let (plan, harness) = run(case);
    let (k3, composed) = (plan.output(K3S), plan.output(PiecesS));
    println!(
        "{case}: the plan {:.2} s, k3_averaged {:.2} s",
        start.elapsed().as_secs_f64(),
        k3.seconds
    );
    let mut failed: Vec<String> = Vec::new();
    let (gap, bar) = against(&harness, "e3", &k3.e3);
    println!(
        "e3: {gap:.2e} of max {:.3e} (bar {bar:.2e})",
        largest(&k3.e3)
    );
    if gap > bar {
        failed.push("e3".into());
    }
    let skeleton: Vec<f64> = (0..k3.e3.len())
        .map(|e| composed.skeleton.iter().map(|t| t[e]).sum())
        .collect();
    let mut checks = vec![("skeleton", skeleton, composed.skeleton[2..].to_vec())];
    for (key, [at_base, share]) in PIECES.iter().zip(&composed.connection) {
        let sum = at_base.iter().zip(share).map(|(x, y)| x + y).collect();
        checks.push((*key, sum, vec![share.clone()]));
    }
    let mut held = 0;
    for (key, got, shares) in &checks {
        let name = format!("relaxed_exyz_{key}");
        let (gap, bar) = against(&harness, &name, got);
        let share: Vec<f64> = (0..got.len())
            .map(|e| shares.iter().map(|s| s[e]).sum())
            .collect();
        let over = share.iter().filter(|x| x.abs() > 10.0 * bar).count();
        println!(
            "{name}: {gap:.2e} of max {:.3e} (bar {bar:.2e}); z_o's share max {:.3e}, over ten \
             times the bar at {over} elements",
            largest(got),
            largest(&share),
        );
        if *key != "skeleton" {
            held += over;
        }
        if gap > bar {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "off the harness: {failed:?}");
    assert!(
        held > 0,
        "no rotated connection share is over ten times its bar"
    );
}
