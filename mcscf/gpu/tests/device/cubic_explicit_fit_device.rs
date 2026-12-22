//! `fb_mcscf::cubic::explicit`'s `build` and `Tenants::fit` together
//! (tier 4), the whole explicit third derivative `½ Σ Γ (pq|kl)^(xyz)`
//! and its one-electron terms at fixed orbitals and MO densities, against
//! the Richardson difference of the Hessian's explicit pass and its cross
//! terms: `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT
//! CAS(4,4) over 3 core orbitals, at its committed orbitals C. Each
//! evaluation is a plan of two steps on GPU 0: one that builds the
//! manager's B from the host's metric, unscreened, so no shell pair enters
//! or leaves between displacements, and a probe.
//!
//! **The densities**: γ symmetric and Γ with a 2-RDM's symmetries
//! (`Γ_tuvw = Γ_vwtu = Γ_utwv`), each entry seeded in ±½, at ω = 1, held
//! in the MO basis as the atoms move, C with them. Unlike
//! `cubic_explicit_device.rs`, nothing of the gradient's is seeded: the
//! store, its Coulomb pairs and W are the fit's at each geometry, so the
//! difference carries the store along the fit that `Tenants::fit` adds.
//!
//! **The difference.** f is `hessian_explicit::Tenants::build`'s five
//! pieces summed, the host's `metric_hessian` at its W, and
//! `kinetic_hessian` and `potential_en_hessian` at `D = ω D_c + D_a` and
//! `ω nuclear_repulsion_hessian`, each at the displaced geometry. The
//! reference (`tests/data/cubic_explicit_fit_device_fd.json`, written by
//! `writes_the_difference_references`, `common::fd::command`) holds, for
//! each of two seeded unit directions v, f at the undisplaced geometry,
//! the guard's value; the Richardson value `R(h) = (4 D(h) − D(2h)) / 3`
//! of the central differences `D(s) = (f(s v) − f(−s v)) / 2s` at h =
//! 5e-3 bohr; and each element's error bar, the truncation `|R(h) −
//! R(2h)| / 15` from the third step 4h plus the rounding `1.5 ε_f / h`
//! (`cubic_explicit_device.rs`, "The difference").
//!
//! **One evaluation's rounding** ε_f is the three-centre pass's, `ε √N κ
//! ρ max|f|` as `cubic_explicit_device.rs` bounds it, plus the fit's: the
//! metric's factor moves every fitted coefficient by about `ε κ(M)` of
//! itself, κ(M) = [`KAPPA_M`] the JKFIT set's on this water (`fb-integrals`'
//! `cubic_explicit_device.rs`, "Why c is not fitted"), so `ε (√N κ ρ +
//! κ(M)) max|f|`, a bound the solves' rounding rarely nears. The generator
//! holds it against a measure, `max |½ (f(δ v) + f(−δ v)) − f(0)|` at δ =
//! [`HAIR`], whose smooth part `½ δ² f''` is far under the rounding, and
//! the ratio check against the difference's own form: wherever `D(h) −
//! D(2h)` is over a hundred times its rounding at the measure, `(D(2h) −
//! D(4h)) / (D(h) − D(2h))` is 4 within an eighth of it.
//!
//! **The check**: `build` and `Tenants::fit` into one tensor, contracted
//! with v on its last index, `Σ_z T[x, y, z] v_z`, against R(h) at twice
//! the element's error bar plus the analytic side's rounding, the same
//! unit times `max|T| Σ |v_z|`. It names how many elements lie over ten
//! times their bar and fails if none does, and prints the fit's share,
//! `Tenants::fit`'s tensor along v against the whole's. The guard is f at
//! the undisplaced geometry against the reference's within two
//! evaluations' roundings. Each of the fit's three terms apart is implied
//! by the whole's difference and is not gated.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_hessian};
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::cubic::explicit;
use fb_mcscf::hessian_explicit::{self, Pieces};

use crate::common::{fd, pyscf_rows};

/// The test's name, its reference's file.
const TEST: &str = "cubic_explicit_fit_device";
/// The Richardson step, bohr: the differences are taken at h, 2h and 4h.
const H: f64 = 5e-3;
/// The seed of γ and Γ, and of the two directions.
const SEED: u64 = 0x4732;
const DIRECTIONS: [u64; 2] = [0x4732_0001, 0x4732_0002];
/// The largest centres' term an element's atomic adds carry over the
/// largest element (`cubic_explicit_device.rs`' `RHO`).
const RHO: f64 = 16.0;
/// The metric's condition number on this water and aux set, 2.4e6
/// (`fb-integrals`' `cubic_explicit_device.rs`), and a quarter again.
const KAPPA_M: f64 = 3e6;
/// The measured rounding's step either side, bohr.
const HAIR: f64 = 1e-7;
/// ω: a root's functional.
const OMEGA: f64 = 1.0;
/// The ratio check's window about 4.
const RATIO: f64 = 0.5;
/// The gradient's Coulomb pairs, which every pass takes.
const PAIRS: usize = 2;

/// The fixture's water, its spaces and its orbitals C in the tree's AO order.
struct Fixture {
    molecule: Molecule,
    n_core: usize,
    n_act: usize,
    n_mo: usize,
    c: Vec<f64>,
}

fn fixture() -> Fixture {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data.join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2o_631g")
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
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
    let molecule = Molecule::new(atoms, 0, 1);
    let file = case["arrays"]["c"].as_str().expect("C's file");
    let pyscf = fb_io::npy::read_npy(&data.join(file)).expect("C").data;
    let basis = bases(&molecule).0;
    let order = pyscf_rows(&basis);
    let rows = order.len();
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..pyscf.len() / rows {
            c[to + rows * i] = pyscf[from + rows * i];
        }
    }
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    Fixture {
        molecule,
        n_core: size("ncore"),
        n_act: size("ncas"),
        n_mo: c.len() / rows,
        c,
    }
}

fn bases(m: &Molecule) -> (BasisSet, BasisSet) {
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(m).unwrap();
    (
        place(fb_io::basis::resolve_basis("6-31g").unwrap()),
        place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap()),
    )
}

/// `m` moved by `s v`, bohr.
fn displaced(m: &Molecule, v: &[f64], s: f64) -> Molecule {
    let atoms = (m.atoms().iter().enumerate())
        .map(|(a, atom)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: atom.position.x + s * v[3 * a],
                y: atom.position.y + s * v[3 * a + 1],
                z: atom.position.z + s * v[3 * a + 2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// `len` numbers in ±½ from `seed` (splitmix64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// The seeded γ and Γ, and the densities `D_c = 2 C_core C_coreᵀ` and
/// `D_a = C_act γ C_actᵀ`.
struct Density {
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
    d_core: Vec<f64>,
    d_act: Vec<f64>,
}

fn density(f: &Fixture, n: usize) -> Density {
    let (nc, a) = (f.n_core, f.n_act);
    let raw = seeded(SEED, a * a);
    let gamma: Vec<f64> = (0..a * a)
        .map(|e| 0.5 * (raw[e] + raw[e % a * a + e / a]))
        .collect();
    let raw = seeded(SEED + 1, a.pow(4));
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    let mut gamma2 = vec![0.0; a.pow(4)];
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    gamma2[at(t, u, v, w)] = 0.25
                        * (raw[at(t, u, v, w)]
                            + raw[at(v, w, t, u)]
                            + raw[at(u, t, w, v)]
                            + raw[at(w, v, u, t)]);
                }
            }
        }
    }
    let c = &f.c;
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
    Density {
        gamma,
        gamma2,
        d_core,
        d_act,
    }
}

/// What every step of a plan reads.
struct Shared {
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    fixture: Arc<Fixture>,
    density: Arc<Density>,
    /// Whether the probe takes the cubic beside the Hessian's pieces.
    cubic: bool,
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

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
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
        let f = &s.fixture;
        let o = f.n_core + f.n_act;
        let least = [
            hessian_explicit::least(&s.dims, &s.aux, (f.n_core, f.n_act), 1),
            EriManager::transform_derivative_least(&s.dims, &s.aux, (o, o)),
            EriManager::three_center_least(&s.dims, &s.aux, (o, o), PAIRS, 1),
        ]
        .into_iter()
        .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), least, budget);
        lock_eri_and_gpu0(budget);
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
        let q = s.dims.n_aux;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let gpu = held.gpu(0);
        let mut staging = out.staging.take().expect("the staging is home");
        staging[..q * q].copy_from_slice(&s.metric);
        staging = gpu.stream().upload(&mut out.metric, staging)?.sync()?;
        staging.copy_from_slice(&m1);
        out.staging = Some(gpu.stream().upload(&mut out.m1, staging)?.sync()?);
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

/// The probe's buffers on gpu0, each with its staging, its layouts, and
/// what it leaves on the host: f and, with the cubic, the whole tensor and
/// the fit's part of it.
struct ProbeOutput {
    c: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_core: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_act: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    spans: Option<(hessian_explicit::Spans, explicit::Spans)>,
    /// Where the cubic pass's, the fit's pass's and its records' resident
    /// scratch start.
    pasts: [(usize, usize); 3],
    value: Vec<f64>,
    cubic: Vec<f64>,
    fit: Vec<f64>,
}

/// `data` up into `to` through its staging, waited on.
fn up(
    gpu: &GpuResources,
    (to, staging): &mut (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    data: &[f64],
) -> Status {
    let mut h = staging.take().expect("the staging is home");
    h.copy_from_slice(data);
    *staging = Some(gpu.stream().upload(to, h)?.sync()?);
    Ok(())
}

#[derive(Clone, Copy)]
struct Probe;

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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = &s.fixture;
        let (n, m, nc, a) = (s.dims.n_ao, f.n_mo, f.n_core, f.n_act);
        let n_atom = s.basis.natoms() as usize;
        let hessian = hessian_explicit::Spans::new(&s.dims, n_atom, (m, nc, a), n_atom);
        let cubic = hessian.gpu0();
        let pass = EriManager::cubic_scratch(&s.dims, n_atom, PAIRS, cubic);
        let records = EriManager::hessian_scratch(&s.dims, n_atom, PAIRS, pass);
        let own = EriManager::transform_derivative_scratch(&s.dims, records);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(own.0);
        let _: Span<u8> = pinned.span(own.1);
        let fit =
            explicit::Spans::new((&mut device, &mut pinned), &s.dims, n_atom, (nc, a), n_atom);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c: staged(n * m),
            d_core: staged(n * n),
            d_act: staged(n * n),
            spans: Some((hessian, fit)),
            pasts: [cubic, pass, records],
            value: Vec::new(),
            cubic: Vec::new(),
            fit: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let f = &s.fixture;
        let (n, q, m, nc, a) = (dims.n_ao, dims.n_aux, f.n_mo, f.n_core, f.n_act);
        let o = nc + a;
        let n3 = 3 * s.basis.natoms() as usize;
        let d = &*s.density;
        let eri = view.read(EriS);
        up(held.gpu(0), &mut out.c, &f.c)?;
        up(held.gpu(0), &mut out.d_core, &d.d_core)?;
        up(held.gpu(0), &mut out.d_act, &d.d_act)?;
        let (hessian, fit) = out.spans.take().expect("laid out once");
        let (metric, m1) = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let c = part(&out.c.0, 0, n * m);
        let mut store = vec![0.0; q * o * o];
        let mut partner = vec![0.0; q * o * o];
        let mut pieces = vec![vec![0.0; n3 * n3]; 4];
        let mut w = vec![0.0; q * q];
        {
            let [three_center, cross_coulomb, cross_exchange, cross_active] = &mut pieces[..]
            else {
                unreachable!("four pieces")
            };
            hessian.carve(scratch).build(
                &eri.manager,
                (dims, b),
                held,
                (c, m),
                (nc, a),
                (&d.gamma, &d.gamma2, OMEGA),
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
        let dd: Vec<f64> = (d.d_core.iter().zip(&d.d_act))
            .map(|(c, a)| OMEGA * c + a)
            .collect();
        let host = [
            metric_hessian(&s.aux, &w),
            kinetic_hessian(&s.basis, &dd),
            potential_en_hessian(&s.basis, &point_charges(&s.molecule), &dd),
            nuclear_repulsion_hessian(&s.molecule)
                .into_iter()
                .map(|x| OMEGA * x)
                .collect(),
        ];
        out.value = vec![0.0; n3 * n3];
        for term in pieces.iter().chain(&host) {
            for (v, t) in out.value.iter_mut().zip(term) {
                *v += t;
            }
        }
        if !s.cubic {
            return Ok(());
        }
        let (dc, da) = (part(&out.d_core.0, 0, n * n), part(&out.d_act.0, 0, n * n));
        let (mut d_c, mut d_a) = (vec![0.0; q], vec![0.0; q]);
        eri.manager
            .coulomb_vector(dims, &s.basis, held, dc, &mut d_c)?;
        eri.manager
            .coulomb_vector(dims, &s.basis, held, da, &mut d_a)?;
        let v: Vec<f64> = d_c.iter().zip(&d_a).map(|(c, a)| OMEGA * c + a).collect();
        let coulomb = [(&v[..], dc), (&d_c[..], da)];
        let c_occ = part(&out.c.0, 0, n * o);
        let pool = HostPool::new(4).expect("the host pool");
        let n33 = n3 * n3 * n3;
        out.cubic = vec![0.0; n33];
        let mut term = vec![0.0; n33];
        explicit::build(
            &eri.manager,
            (dims, b, &s.molecule),
            (held, &pool),
            &mut ResidentScratch::new(scratch, out.pasts[0]),
            (Store::new(&store[..], c_occ, c_occ, -1.0), &coulomb),
            (&dd, &w, OMEGA),
            (&mut out.cubic, &mut term),
        )?;
        out.fit = vec![0.0; n33];
        fit.carve(scratch).fit(
            &eri.manager,
            (dims, b),
            (held, &pool),
            (
                &mut ResidentScratch::new(scratch, out.pasts[1]),
                &mut ResidentScratch::new(scratch, out.pasts[2]),
            ),
            (c_occ, nc),
            (dc, da),
            (&d.gamma, &d.gamma2, OMEGA),
            (metric, m1),
            &partner,
            &mut out.fit,
        )?;
        for (t, x) in out.cubic.iter_mut().zip(&out.fit) {
            *t += x;
        }
        Ok(())
    }

    no_files!();
}

/// What one evaluation at `m` leaves: f and, with `cubic`, the whole
/// tensor and the fit's part.
fn evaluate(
    f: &Arc<Fixture>,
    m: &Molecule,
    density: &Arc<Density>,
    cubic: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (basis, aux) = bases(m);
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
    let bus = Arc::new(Run {
        ledger: Ledger::new(
            Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
            Backing::Real,
            vec![0],
            false,
        ),
        locks: Locks::new(&[0]),
        shared: Shared {
            molecule: m.clone(),
            basis,
            aux,
            dims,
            metric,
            fixture: Arc::clone(f),
            density: Arc::clone(density),
            cubic,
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
    let out = plan.output(Probe);
    (out.value.clone(), out.cubic.clone(), out.fit.clone())
}

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`.
fn kappa(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// `ε (√N κ ρ + κ(M))`, one evaluation's rounding per unit of the largest
/// element (module docs).
fn rounding_unit(basis: &BasisSet, aux: &BasisSet) -> f64 {
    let highest = |b: &BasisSet| {
        (b.shells().iter())
            .map(|s| s.angular_momentum())
            .max()
            .unwrap_or(0)
    };
    let (n, q) = (basis.nao_sphe() as f64, aux.nao_sphe() as f64);
    let k = kappa(highest(basis)).powi(2) * kappa(highest(aux));
    f64::EPSILON * ((n * n * q).sqrt() * k * RHO + KAPPA_M)
}

fn largest(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// What the reference is taken at.
fn taken() -> fd::Taken {
    fd::Taken {
        h: H,
        seed: SEED,
        directions: DIRECTIONS,
    }
}

/// The case's key in the reference: each direction's index.
fn key(k: usize) -> String {
    format!("direction{k}")
}

/// The water, its bases' dimensions and the densities.
fn setup() -> (Arc<Fixture>, BasisSet, BasisSet, Arc<Density>) {
    let f = Arc::new(fixture());
    let (basis, aux) = bases(&f.molecule);
    let density = Arc::new(density(&f, basis.nao_sphe() as usize));
    (f, basis, aux, density)
}

/// The generator: for each direction, f at the undisplaced geometry, the
/// Richardson value R(h) and each element's error bar (module docs),
/// after the noise and ratio checks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (f, basis, aux, density) = setup();
    let m = &f.molecule;
    let n3 = 3 * m.atoms().len();
    let start = std::time::Instant::now();
    let (value, ..) = evaluate(&f, m, &density, false);
    println!("one evaluation: {:.2} s", start.elapsed().as_secs_f64());
    let epsilon = rounding_unit(&basis, &aux) * largest(&value);
    // The rounding measured: f a hair either side of the geometry against
    // f there, whose smooth part `½ δ² f''` is far under it.
    let v = fd::direction(DIRECTIONS[0], n3);
    let hair = |s: f64| evaluate(&f, &displaced(m, &v, s), &density, false).0;
    let (plus, minus) = (hair(HAIR), hair(-HAIR));
    let noise = (0..n3 * n3)
        .map(|e| (0.5 * (plus[e] + minus[e]) - value[e]).abs())
        .fold(0.0_f64, f64::max);
    println!("ε_f {epsilon:.2e}, the rounding measured {noise:.2e}");
    assert!(
        noise <= epsilon,
        "the measured rounding {noise:e} is over ε_f {epsilon:e}"
    );
    let mut cases = BTreeMap::new();
    for (k, &seed) in DIRECTIONS.iter().enumerate() {
        let v = fd::direction(seed, n3);
        let slope = |s: f64| -> Vec<f64> {
            let plus = evaluate(&f, &displaced(m, &v, s), &density, false).0;
            let minus = evaluate(&f, &displaced(m, &v, -s), &density, false).0;
            (plus.iter().zip(&minus))
                .map(|(p, q)| (p - q) / (2.0 * s))
                .collect()
        };
        let (d1, d2, d4) = (slope(H), slope(2.0 * H), slope(4.0 * H));
        let r1: Vec<f64> = (0..n3 * n3).map(|e| (4.0 * d1[e] - d2[e]) / 3.0).collect();
        let r2: Vec<f64> = (0..n3 * n3).map(|e| (4.0 * d2[e] - d4[e]) / 3.0).collect();
        let rounding = 1.5 * epsilon / H;
        let bar: Vec<f64> = (0..n3 * n3)
            .map(|e| (r1[e] - r2[e]).abs() / 15.0 + rounding)
            .collect();
        // The ratio check, where the s² term is over a hundred times the
        // differences' rounding, `2 ε / h` and `ε / h` summed at the
        // rounding measured: the bound ε_f leaves no element over it.
        let floor = 100.0 * 3.0 * noise / H;
        let (mut checked, mut worst) = (0, 4.0_f64);
        for e in 0..n3 * n3 {
            let near = d1[e] - d2[e];
            if near.abs() > floor {
                let ratio = (d2[e] - d4[e]) / near;
                checked += 1;
                if (ratio - 4.0).abs() > (worst - 4.0).abs() {
                    worst = ratio;
                }
            }
        }
        println!(
            "direction {k}: max|R| {:.3e}, largest bar {:.2e} (rounding {rounding:.2e}); ratio \
             {worst:.4} at worst over {checked} elements",
            largest(&r1),
            largest(&bar),
        );
        assert!(checked > 0, "no element is over the ratio check's floor");
        assert!(
            (worst - 4.0).abs() <= RATIO,
            "direction {k}: the ratio {worst} is not 4 within {RATIO}: the step is not in the \
             s² regime"
        );
        cases.insert(
            key(k),
            fd::Case {
                value: value.clone(),
                difference: vec![r1, bar],
            },
        );
    }
    fd::write(TEST, &taken(), &cases);
}

/// The whole tensor contracted with each direction against the
/// reference's Richardson value, after the guard (module docs).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cubic_with_its_fit_is_the_difference_of_the_hessians_explicit_pass() {
    let (f, basis, aux, density) = setup();
    let m = &f.molecule;
    let start = std::time::Instant::now();
    let (value, cubic, fit) = evaluate(&f, m, &density, true);
    println!("the evaluation: {:.2} s", start.elapsed().as_secs_f64());
    let unit = rounding_unit(&basis, &aux);
    let epsilon = unit * largest(&value);
    let n3 = 3 * m.atoms().len();
    for (k, &seed) in DIRECTIONS.iter().enumerate() {
        let reference = fd::read(TEST, &taken(), &key(k));
        let moved = fd::guard(TEST, &reference, &value, 2.0 * epsilon);
        println!(
            "direction {k}: the guard moved by {moved:.2e} (bar {:.2e})",
            2.0 * epsilon
        );
        let v = fd::direction(seed, n3);
        let contract = |t: &[f64]| -> Vec<f64> {
            (0..n3 * n3)
                .map(|e| (0..n3).map(|z| t[e * n3 + z] * v[z]).sum())
                .collect()
        };
        let (along, fit_along) = (contract(&cubic), contract(&fit));
        let analytic = unit * largest(&cubic) * v.iter().map(|x| x.abs()).sum::<f64>();
        let (want, bar) = (&reference.difference[0], &reference.difference[1]);
        let bars: Vec<f64> = bar.iter().map(|b| 2.0 * (b + analytic)).collect();
        let (mut worst, mut at) = (0.0_f64, 0);
        for e in 0..n3 * n3 {
            let ratio = (along[e] - want[e]).abs() / bars[e];
            if ratio > worst {
                (worst, at) = (ratio, e);
            }
        }
        let held = (0..n3 * n3)
            .filter(|&e| along[e].abs() > 10.0 * bars[e])
            .count();
        println!(
            "direction {k}: max|T v| {:.3e}, the fit's max {:.3e}; worst {:.2e} of its bar, \
             {:.2e} at a bar of {:.2e}; {held} of {} elements over ten times their bar",
            largest(&along),
            largest(&fit_along),
            worst,
            (along[at] - want[at]).abs(),
            bars[at],
            n3 * n3,
        );
        assert!(
            worst <= 1.0,
            "direction {k}: element {at} is {:e} off the difference, over its bar {:e}",
            (along[at] - want[at]).abs(),
            bars[at]
        );
        assert!(held > 0, "no element is over ten times its bar");
    }
}
