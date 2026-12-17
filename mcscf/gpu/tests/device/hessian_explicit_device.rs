//! `fb_mcscf::hessian_explicit::build` (tier 4) on `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals
//! (`tools/emit/casscf_stretched_reference.py --part hessian`), at each
//! case's committed orbitals and roots (loaded, not solved), state-specific
//! and each root of the four state averages, one step a call.
//!
//! The repeated call, root after root in one body, is `exy_device.rs`'s.
//!
//! - **The pieces against the fixture**: `df2_three_center`, `df2_metric`
//!   (the host's `metric_hessian` at the returned W_PQ), `df2_cross_j`,
//!   `df2_cross_k` and `df2_cross_active` at each root's one-hot RDMs, each
//!   within 1e-9 of its largest element (`docs/casscf_hessian.md`, "The
//!   bars": no CASSCF solve is in them, the fit's solves at the JKFIT
//!   set's conditioning).
//! - **The DF-RHF's cross terms**: with n_core = n_occ = 5, one active
//!   orbital and γ = Γ = 0, the J and exchange pieces against
//!   `EriManager::hessian`'s own cross terms over the DF-RHF store (the
//!   fitted core pairs, their own partner, and the pair `(d, 2 C Cᵀ)`) on
//!   the same orbitals, within 1e-12 of each term's largest element: the
//!   same call at the same sides, the stores fitted by two factorizations
//!   of one metric.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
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
use fb_integrals::df_eri::{CrossSide, EriDims, EriManager, HessianInto, ResidentScratch, Store};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_mcscf::hessian_explicit::{self, Pieces, Spans};

use crate::common;
use common::pyscf_rows;

/// The pieces against the fixture, relative to each one's largest element.
const FIXTURE_BAR: f64 = 1e-9;
/// The J and exchange pieces against the DF-RHF's cross terms, relative.
const RHF_BAR: f64 = 1e-12;
const CASES: [&str; 5] = [
    "h2o_631g",
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
/// Each fixture step's (case, root); the last step is the DF-RHF's.
const JOBS: [(usize, usize); 11] = [
    (0, 0),
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (3, 2),
    (4, 0),
    (4, 1),
    (4, 2),
];
const RHF: usize = JOBS.len();
const NAMES: [&str; RHF + 1] = [
    "probe0", "probe1", "probe2", "probe3", "probe4", "probe5", "probe6", "probe7", "probe8",
    "probe9", "probe10", "rhf",
];
/// The DF-RHF check's occupied orbitals, all core, and its one active.
const RHF_CORE: usize = 5;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The fixture's pieces, in [`Got`]'s order.
const KEYS: [&str; 5] = [
    "df2_three_center",
    "df2_metric",
    "df2_cross_j",
    "df2_cross_k",
    "df2_cross_active",
];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

struct Case {
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// Per root, [`KEYS`]' arrays.
    roots: Vec<[Vec<f64>; 5]>,
}

struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    electrons: (usize, usize),
    cases: Vec<Case>,
}

fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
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
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let electrons = floats(&first["nelecas"]);
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let array = |arrays: &serde_json::Value, key: &str| {
                read(
                    arrays[key]
                        .as_str()
                        .unwrap_or_else(|| panic!("{name}'s {key}")),
                )
            };
            let arrays = &case["arrays"];
            Case {
                weights: floats(&case["weights"]),
                c: array(arrays, "c"),
                ci: array(arrays, "ci"),
                roots: (case["roots"].as_array().expect("roots").iter())
                    .map(|root| KEYS.map(|key| array(&root["arrays"], key)))
                    .collect(),
            }
        })
        .collect();
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        electrons: (electrons[0] as usize, electrons[1] as usize),
        cases,
    }
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    rdms: Slot<Rdms>,
    probes: [Slot<Got>; RHF + 1],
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

/// Each job's one-hot RDMs on the host: γ and Γ.
struct Rdms {
    rdms: Vec<(Vec<f64>, Vec<f64>)>,
    sets: Option<(Span<u64>, Span<u64>)>,
    roots: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct RdmS;

impl Step<Run> for RdmS {
    const NAME: &'static str = "rdms";
    type Output = Rdms;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Rdms> {
        &bus.rdms
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Rdms> {
        let a = s.reference.n_act;
        let dim = s.alpha.count() * s.beta.count();
        let mut device = Layout::new();
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Rdms {
            rdms: Vec::new(),
            sets: Some(sets),
            roots: budget.device(0, 3 * dim),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(budget.pinned(0, (3 * dim).max(a.pow(4)))),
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
        let r = &s.reference;
        let a = r.n_act;
        let dim = s.alpha.count() * s.beta.count();
        let (span_a, span_b) = out.sets.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, span_a), &s.alpha),
            DeviceStringSet::new(lease.device(0, span_b), &s.beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        strings = (sets.0)
            .upload(held.gpu(0).stream(), &s.alpha, strings)?
            .sync()?;
        strings = (sets.1)
            .upload(held.gpu(0).stream(), &s.beta, strings)?
            .sync()?;
        out.strings = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        for &(case, root) in &JOBS {
            let case = &r.cases[case];
            let nroots = case.weights.len();
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            let weights: Vec<f64> = (0..nroots)
                .map(|i| f64::from(u8::from(i == root)))
                .collect();
            let gpu = held.gpu(0);
            rdm::rdm12(
                gpu,
                (&sets.0, &sets.1),
                CiLayout::Full,
                &weights,
                &part(&out.roots, 0, dim * nroots),
                &mut out.gamma,
                &mut out.gamma2,
                &mut out.scratch,
            )?;
            staging = gpu.stream().download(staging, &out.gamma)?.sync()?;
            let gamma = staging[..a * a].to_vec();
            staging = gpu.stream().download(staging, &out.gamma2)?.sync()?;
            out.rdms.push((gamma, staging[..a.pow(4)].to_vec()));
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// One call's pieces, [`KEYS`]' order (the metric's contracted on the
/// host), and on the DF-RHF step the manager's own J and exchange.
#[derive(Default)]
struct Got {
    pieces: Vec<Vec<f64>>,
    rhf: Vec<Vec<f64>>,
    store: Vec<f64>,
    partner: Vec<f64>,
    spans: Option<Spans>,
    rhf_past: (usize, usize),
    c: Option<DeviceBuf<f64>>,
    d: Option<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

#[derive(Clone, Copy)]
struct Probe<const K: usize>;

/// The job's `(n_core, n_act)`.
fn spaces(r: &Reference, k: usize) -> (usize, usize) {
    if k == RHF {
        (RHF_CORE, 1)
    } else {
        (r.n_core, r.n_act)
    }
}

/// `b = L⁻ᵀ b` for each `q`-column of `b`, L the lower Cholesky factor of
/// the `q × q` `m`, on the host.
fn fit_on_host(m: &[f64], q: usize, b: &mut [f64]) {
    let mut l = vec![0.0; q * q];
    for j in 0..q {
        let mut d = m[j + q * j];
        for k in 0..j {
            d -= l[j + q * k] * l[j + q * k];
        }
        let d = d.sqrt();
        l[j + q * j] = d;
        for i in j + 1..q {
            let mut v = m[i + q * j];
            for k in 0..j {
                v -= l[i + q * k] * l[j + q * k];
            }
            l[i + q * j] = v / d;
        }
    }
    for col in b.chunks_mut(q) {
        for i in (0..q).rev() {
            let mut v = col[i];
            for k in i + 1..q {
                v -= l[k + q * i] * col[k];
            }
            col[i] = v / l[i + q * i];
        }
    }
}

impl<const K: usize> Step<Run> for Probe<K> {
    const NAME: &'static str = NAMES[K];
    type Output = Got;
    type Reads = (EriS, RdmS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Got> {
        &bus.probes[K]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (nc, a) = spaces(&s.reference, K);
        let call = hessian_explicit::least(&s.dims, &s.aux, (nc, a), 1);
        let rhf = EriManager::hessian_least(&s.dims, &s.aux, RHF_CORE, 1);
        on.bytes(EriS, call.0.max(rhf.0), call.1.max(rhf.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Got> {
        let r = &s.reference;
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (nc, a) = spaces(r, K);
        let o = nc + a;
        hessian_explicit::fits(&s.dims, &s.aux, (nc, a), 1, None)?;
        let n_atom = r.molecule.natoms() as usize;
        let spans = Spans::new(&s.dims, n_atom, (r.n_mo, nc, a), 1);
        let (mut device, mut pinned) = spans.gpu0();
        if K == RHF {
            (device, pinned) = EriManager::hessian_scratch(&s.dims, n_atom, 1, (device, pinned));
        }
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        Ok(Got {
            store: vec![0.0; q * o * o],
            partner: vec![0.0; q * o * o],
            rhf_past: spans.gpu0(),
            spans: Some(spans),
            c: Some(budget.device(0, n * r.n_mo)),
            d: Some(budget.device(0, n * n)),
            staging: Some(budget.pinned(0, n * r.n_mo.max(n))),
            ..Got::default()
        })
    }

    fn compute(
        out: &mut Got,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, r.n_mo);
        let (nc, a) = spaces(r, K);
        let n3 = 3 * r.molecule.natoms() as usize;
        let eri = view.read(EriS);
        let (case, (gamma, gamma2)) = if K == RHF {
            (&r.cases[0], (vec![0.0; 1], vec![0.0; 1]))
        } else {
            (&r.cases[JOBS[K].0], view.read(RdmS).rdms[K].clone())
        };
        let mut c = out.c.take().expect("C is home");
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &case.c, &mut c, staging)?;
        let mut pieces = vec![vec![f64::NAN; n3 * n3]; 4];
        let mut w = vec![f64::NAN; q * q];
        {
            let [three_center, cross_coulomb, cross_exchange, cross_active] = &mut pieces[..]
            else {
                unreachable!("four pieces")
            };
            let mut tenants = (out.spans.take().expect("laid out once")).carve(lease);
            tenants.build(
                &eri.manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (part(&c, 0, n * m), m),
                (nc, a),
                (&gamma, &gamma2, 1.0),
                (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q)),
                (&mut out.store, &mut out.partner),
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: &mut w,
                },
            )?;
        }
        let metric = metric_hessian(&s.aux, &w);
        out.pieces = vec![
            pieces[0].clone(),
            metric,
            pieces[1].clone(),
            pieces[2].clone(),
            pieces[3].clone(),
        ];
        if K == RHF {
            // The DF-RHF store: the fitted core pairs from the partner T.
            let o = nc + a;
            let mut pairs = vec![0.0; q * nc * nc];
            for j in 0..nc {
                for i in 0..nc {
                    let (from, to) = (q * (i + o * j), q * (i + nc * j));
                    pairs[to..to + q].copy_from_slice(&out.partner[from..from + q]);
                }
            }
            fit_on_host(&s.metric, q, &mut pairs);
            // D = 2 C_core C_coreᵀ, and d its fit.
            let mut density = vec![0.0; n * n];
            for k in 0..nc {
                for j in 0..n {
                    for i in 0..n {
                        density[i + n * j] += 2.0 * case.c[i + n * k] * case.c[j + n * k];
                    }
                }
            }
            let mut d = out.d.take().expect("D is home");
            staging = upload(held, &density, &mut d, staging)?;
            let mut fitted = vec![0.0; q];
            eri.manager
                .coulomb_vector(&s.dims, &s.basis, held, part(&d, 0, n * n), &mut fitted)?;
            let c_core = part(&c, 0, n * nc);
            let pair = (&fitted[..], part(&d, 0, n * n));
            let side = CrossSide::new(&pairs, c_core, c_core, pair);
            let mut three_center = vec![0.0; n3 * n3];
            let (mut j, mut k) = (vec![f64::NAN; n3 * n3], vec![f64::NAN; n3 * n3]);
            eri.manager.hessian(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut ResidentScratch::new(lease, out.rhf_past),
                &[pair],
                Store::new(&pairs[..], c_core, c_core, -1.0),
                HessianInto {
                    three_center: &mut three_center,
                    exchange: None,
                    gradient: None,
                    cross: Some((
                        part(&eri.m1, 0, 3 * q * q),
                        &[[side, side]],
                        [&mut j[..], &mut k[..]],
                    )),
                    localized: None,
                },
            )?;
            out.rhf = vec![j, k];
            out.d = Some(d);
        }
        out.c = Some(c);
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let mut reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    for case in &mut reference.cases {
        let rows = order.len();
        let c = case.c.clone();
        for (to, &from) in order.iter().enumerate() {
            for i in 0..c.len() / rows {
                case.c[to + rows * i] = c[from + rows * i];
            }
        }
    }
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let alpha = StringSet::new(reference.n_act, reference.electrons.0).unwrap();
    let beta = StringSet::new(reference.n_act, reference.electrons.1).unwrap();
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
            reference,
            alpha,
            beta,
        },
        eri: Slot::new(),
        rdms: Slot::new(),
        probes: std::array::from_fn(|_| Slot::new()),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(RdmS);
    dag.add(Probe::<0>)
        .add(Probe::<1>)
        .add(Probe::<2>)
        .add(Probe::<3>);
    dag.add(Probe::<4>)
        .add(Probe::<5>)
        .add(Probe::<6>)
        .add(Probe::<7>);
    dag.add(Probe::<8>)
        .add(Probe::<9>)
        .add(Probe::<10>)
        .add(Probe::<11>);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// `got` against `want` within `bar` of `want`'s largest element.
fn check(what: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = largest(want);
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    println!("{what}: {gap:.2e} of max {scale:.4e} (bar {bar:.0e} relative)");
    assert!(gap <= bar * scale, "{what} is off by {gap:e}");
}

/// Every check, over one run.
///
/// Slow (#4103): `casscf_hessian_roots_device.rs`' `a_state_averages_root_matches_the_fixture` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_explicit_pieces_are_the_fixtures() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run();
    let r = &plan.bus().shared.reference;
    let n3 = 3 * r.molecule.natoms() as usize;
    let outputs = [
        plan.output(Probe::<0>),
        plan.output(Probe::<1>),
        plan.output(Probe::<2>),
        plan.output(Probe::<3>),
        plan.output(Probe::<4>),
        plan.output(Probe::<5>),
        plan.output(Probe::<6>),
        plan.output(Probe::<7>),
        plan.output(Probe::<8>),
        plan.output(Probe::<9>),
        plan.output(Probe::<10>),
        plan.output(Probe::<11>),
    ];
    for (&(case, root), got) in JOBS.iter().zip(&outputs) {
        let want = &r.cases[case].roots[root];
        for ((key, mine), want) in KEYS.iter().zip(&got.pieces).zip(want) {
            // The fixture's (x, y) at x + n3 y; ours at x n3 + y.
            let want: Vec<f64> = (0..n3 * n3)
                .map(|at| want[at / n3 + n3 * (at % n3)])
                .collect();
            check(
                &format!("{} root {root} {key}", CASES[case]),
                mine,
                &want,
                FIXTURE_BAR,
            );
        }
    }
    let rhf = &outputs[RHF];
    for (what, mine, theirs) in [
        ("J", &rhf.pieces[2], &rhf.rhf[0]),
        ("exchange", &rhf.pieces[3], &rhf.rhf[1]),
    ] {
        check(
            &format!("the DF-RHF cross terms' {what}"),
            mine,
            theirs,
            RHF_BAR,
        );
    }
}
