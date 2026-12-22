//! `fb_mcscf::cubic::explicit::build` (tier 4), `⟨I^(xyz), d⟩` at a
//! fixed CASSCF density, against the Richardson difference of the
//! Hessian's direct pass at the same d: `casscf_hessian.json`'s stretched
//! water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, at its
//! committed orbitals C. Each evaluation is a plan of two steps on GPU 0:
//! one that builds the manager's B from the host's metric, unscreened, so
//! no shell pair enters or leaves between displacements, and a probe.
//!
//! **The density d**, every number of it seeded and the same doubles in
//! the generator and the check, at ω = 1:
//!
//! - γ symmetric and Γ with a 2-RDM's symmetries (`Γ_tuvw = Γ_vwtu =
//!   Γ_utwv`), each entry in ±½;
//! - the fitted pairs c (`n_aux × n_occ × n_occ`, symmetric in the two
//!   orbitals) standing in for the gradient's fitted T, and the store from
//!   them by the gradient's table (`fb_mcscf::gradient`, "The store"): core
//!   row i `Σ_p c_ip G_py`, `G = diag(ω 1_core, γ)`, active rows t, u
//!   `−½ Σ_vw Γ_tuvw c_vw`, active rows against core columns zero, at
//!   scale −1 against `L = R = C_occ`;
//! - the pairs `(ω d_c + d_a, D_c)` and `(d_c, D_a)`, `D_c = 2 C_core
//!   C_coreᵀ`, `D_a = C_act γ C_actᵀ`, `d_c` and `d_a` seeded; D = ω D_c +
//!   D_a; and a seeded symmetric W_PQ.
//!
//! **Why nothing is fitted.** Fitted objects are formed again by every
//! run, so a check against a committed reference would carry the fit's
//! rounding, `ε κ(M)` of the terms at the JKFIT set's κ(M) of about 2e6,
//! orders over every other term here (`fb-integrals`'
//! `cubic_explicit_device.rs`, "Why c is not fitted"). Every term is linear
//! in d, so a seeded d of the gradient's form checks the pass as the
//! gradient's own would.
//!
//! **The difference.** f is the Hessian's direct pass at d, its cross
//! terms apart: `EriManager::hessian`'s three-centre term over the same
//! store and pairs, `kinetic_hessian` and `potential_en_hessian` at D,
//! `nuclear_repulsion_hessian` at ω and `metric_hessian` at W, every
//! number of d held as the atoms move by s along a seeded unit direction
//! v, its basis functions with them. The reference
//! (`tests/data/cubic_explicit_device_fd.json`, written by
//! `writes_the_difference_references`, `common::fd::command`) holds, for
//! each of two directions, f at the undisplaced geometry, the guard's
//! value; the Richardson value `R(h) = (4 D(h) − D(2h)) / 3` of the
//! central differences `D(s) = (f(s v) − f(−s v)) / 2s` at h = 5e-3 bohr;
//! and each element's error bar:
//!
//! - **Truncation** `|R(h) − R(2h)| / 15`, the h⁴ term measured from the
//!   third step 4h, `D(s) = E + a s² + b s⁴`, so `R(h) = E − 4 b h⁴` and
//!   `R(2h) = E − 64 b h⁴`.
//! - **Rounding** `1.5 ε_f / h`: R(h) is `(8 (f₊ₕ − f₋ₕ) − (f₊₂ₕ −
//!   f₋₂ₕ)) / 12h`, so one evaluation's rounding ε_f reaches it at most
//!   `18 ε_f / 12h`.
//!
//! **One evaluation's rounding** is the three-centre pass's, the host's
//! terms an exact sum of far fewer products: `ε √N κ ρ max|f|`, N = `n_ao²
//! n_aux` products an element sums in atomic adds, κ the product of the
//! solid harmonics' largest column norms at the orbital set's highest l
//! twice and the aux set's highest, and ρ = [`RHO`] the largest centres'
//! term an element's adds carry over the largest element, which
//! translational invariance cancels after they are added (11 on the
//! water in cc-pVDZ, `fb-steps`' `cubic_device.rs`). The generator holds
//! it against a measure, the same evaluation made twice at the undisplaced
//! geometry, and the ratio check against the difference's own form:
//! wherever `D(h) − D(2h)` is over a hundred times its rounding,
//! `(D(2h) − D(4h)) / (D(h) − D(2h))` is 4 within an eighth of it, so the
//! s² term rules and the truncation estimate is the h⁴ term's.
//!
//! **The check**: the tensor contracted with v on its last index, `Σ_z
//! T[x, y, z] v_z`, against R(h) at twice the element's error bar plus the
//! analytic side's rounding, `ε √N κ ρ max|T| Σ |v_z|`. It names how many
//! elements lie over ten times their bar and fails if none does. The guard
//! is f at the undisplaced geometry against the reference's within two
//! evaluations' roundings, `2 ε_f`. The tensor's symmetry in (x, y, z) is
//! implied by the difference along two directions and is not gated.
//!
//! Taken on the A100 (debug): each direction's contraction within 0.23 of
//! its bar (3.0e-9 at 1.3e-8), every one of the 81 elements over ten times
//! its bar, the guard 1.6e-12 against 4.2e-11; the generator's ratios 4
//! within 2e-3 and its two evaluations 1.1e-12 apart against ε_f 2.1e-11.
//! One evaluation is 0.2 s in release, the generator's 14 a few seconds.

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
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, HessianInto, ResidentScratch, Store};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::cubic::explicit;

use crate::common::{fd, pyscf_rows};

/// The test's name, its reference's file.
const TEST: &str = "cubic_explicit_device";
/// The Richardson step, bohr: the differences are taken at h, 2h and 4h.
const H: f64 = 5e-3;
/// The seed of d's numbers, and of the two directions.
const SEED: u64 = 0x4728;
const DIRECTIONS: [u64; 2] = [0x4728_0001, 0x4728_0002];
/// The largest centres' term an element's atomic adds carry over the
/// largest element (module docs): the cc-pVDZ water's 11 and half again.
const RHO: f64 = 16.0;
/// ω: a root's functional.
const OMEGA: f64 = 1.0;
/// The ratio check's window about 4.
const RATIO: f64 = 0.5;

/// The fixture's water, its spaces and its orbitals C in the tree's AO order.
struct Fixture {
    molecule: Molecule,
    n_core: usize,
    n_act: usize,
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

/// The seeded density d (module docs), every number on the host.
struct Density {
    /// C_occ, `n_ao × n_occ`.
    c_occ: Vec<f64>,
    store: Vec<f64>,
    /// `ω d_c + d_a`, `d_c`, `d_a`.
    vectors: [Vec<f64>; 3],
    d_core: Vec<f64>,
    d_act: Vec<f64>,
    /// D = ω D_c + D_a.
    d: Vec<f64>,
    w: Vec<f64>,
}

fn density(f: &Fixture, dims: &EriDims) -> Density {
    let (n, q, nc, a) = (dims.n_ao, dims.n_aux, f.n_core, f.n_act);
    let o = nc + a;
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
    let raw = seeded(SEED + 2, q * o * o);
    let pair = |p: usize, x: usize, y: usize| q * (x + o * y) + p;
    let mut c = vec![0.0; q * o * o];
    for y in 0..o {
        for x in 0..o {
            for p in 0..q {
                c[pair(p, x, y)] = 0.5 * (raw[pair(p, x, y)] + raw[pair(p, y, x)]);
            }
        }
    }
    // The gradient's store at scale −1 (module docs).
    let g = |r: usize, y: usize| {
        if r < nc {
            if r == y { OMEGA } else { 0.0 }
        } else if y < nc {
            0.0
        } else {
            gamma[(r - nc) + a * (y - nc)]
        }
    };
    let mut store = vec![0.0; q * o * o];
    for y in 0..o {
        for x in 0..o {
            for p in 0..q {
                store[pair(p, x, y)] = if x < nc {
                    (0..o).map(|r| c[pair(p, x, r)] * g(r, y)).sum()
                } else if y < nc {
                    0.0
                } else {
                    let (t, u) = (x - nc, y - nc);
                    -0.5 * (0..a * a)
                        .map(|vw| {
                            gamma2[at(t, u, vw % a, vw / a)] * c[pair(p, nc + vw % a, nc + vw / a)]
                        })
                        .sum::<f64>()
                };
            }
        }
    }
    let c_occ = f.c[..n * o].to_vec();
    let mut d_core = vec![0.0; n * n];
    let mut d_act = vec![0.0; n * n];
    for nu in 0..n {
        for mu in 0..n {
            d_core[mu + n * nu] = 2.0
                * (0..nc)
                    .map(|i| c_occ[mu + n * i] * c_occ[nu + n * i])
                    .sum::<f64>();
            d_act[mu + n * nu] = (0..a * a)
                .map(|tu| {
                    let (t, u) = (tu % a, tu / a);
                    c_occ[mu + n * (nc + t)] * gamma[tu] * c_occ[nu + n * (nc + u)]
                })
                .sum();
        }
    }
    let d: Vec<f64> = d_core
        .iter()
        .zip(&d_act)
        .map(|(c, a)| OMEGA * c + a)
        .collect();
    let d_c = seeded(SEED + 3, q);
    let d_a = seeded(SEED + 4, q);
    let v: Vec<f64> = d_c.iter().zip(&d_a).map(|(c, a)| OMEGA * c + a).collect();
    let raw = seeded(SEED + 5, q * q);
    let w = (0..q * q)
        .map(|e| 0.5 * (raw[e] + raw[e % q * q + e / q]))
        .collect();
    Density {
        c_occ,
        store,
        vectors: [v, d_c, d_a],
        d_core,
        d_act,
        d,
        w,
    }
}

/// What every step of a plan reads.
struct Shared {
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    density: Arc<Density>,
    n_occ: usize,
    /// Whether the probe calls the cubic beside the Hessian's pass.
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
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
}

/// The Coulomb pairs a pass takes.
const PAIRS: usize = 2;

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
        let o = s.n_occ;
        let least = EriManager::three_center_least(&s.dims, &s.aux, (o, o), PAIRS, 1);
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), least, budget);
        lock_eri_and_gpu0(budget);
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
        out.staging = Some(
            held.gpu(0)
                .stream()
                .upload(&mut out.metric, staging)?
                .sync()?,
        );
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

/// The probe's buffers on gpu0, each with its staging, and what it leaves
/// on the host: the Hessian pass's three-centre term and, with the cubic,
/// the tensor.
struct ProbeOutput {
    c_occ: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_core: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_act: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    three_center: Vec<f64>,
    cubic: Vec<f64>,
}

/// The probe's scratch: the Hessian's at two pairs, the cubic's past it.
fn pasts(s: &Shared) -> [(usize, usize); 2] {
    let n_atom = s.basis.natoms() as usize;
    let h = EriManager::hessian_scratch(&s.dims, n_atom, PAIRS, (0, 0));
    [h, EriManager::cubic_scratch(&s.dims, n_atom, PAIRS, h)]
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
        let (n, o) = (s.dims.n_ao, s.n_occ);
        let [_, end] = pasts(s);
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c_occ: staged(n * o),
            d_core: staged(n * n),
            d_act: staged(n * n),
            three_center: Vec::new(),
            cubic: Vec::new(),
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
        let (n, o) = (dims.n_ao, s.n_occ);
        let n3 = 3 * s.basis.natoms() as usize;
        let d = &*s.density;
        let eri = &view.read(EriS).manager;
        let [h_end, _] = pasts(s);
        up(held.gpu(0), &mut out.c_occ, &d.c_occ)?;
        up(held.gpu(0), &mut out.d_core, &d.d_core)?;
        up(held.gpu(0), &mut out.d_act, &d.d_act)?;
        let c = part(&out.c_occ.0, 0, n * o);
        let (dc, da) = (part(&out.d_core.0, 0, n * n), part(&out.d_act.0, 0, n * n));
        let [v, d_c, _] = &d.vectors;
        let coulomb = [(&v[..], dc), (&d_c[..], da)];
        let store = Store::new(&d.store[..], c, c, -1.0);

        out.three_center = vec![0.0; n3 * n3];
        eri.hessian(
            dims,
            b,
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            &coulomb,
            store,
            HessianInto {
                three_center: &mut out.three_center,
                exchange: None,
                gradient: None,
                cross: None,
                localized: None,
            },
        )?;
        if !s.cubic {
            return Ok(());
        }
        let pool = HostPool::new(4).expect("the host pool");
        out.cubic = vec![0.0; n3 * n3 * n3];
        let mut term = vec![0.0; n3 * n3 * n3];
        explicit::build(
            eri,
            (dims, b, &s.molecule),
            (held, &pool),
            &mut ResidentScratch::new(scratch, h_end),
            (store, &coulomb),
            (&d.d, &d.w, OMEGA),
            (&mut out.cubic, &mut term),
        )
    }

    no_files!();
}

/// What one evaluation at `m` leaves: f, the Hessian's direct pass at d,
/// and with `cubic` the tensor.
fn evaluate(
    f: &Fixture,
    m: &Molecule,
    density: &Arc<Density>,
    cubic: bool,
) -> (Vec<f64>, Vec<f64>) {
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
    let host = [
        kinetic_hessian(&basis, &density.d),
        potential_en_hessian(&basis, &point_charges(m), &density.d),
        nuclear_repulsion_hessian(m)
            .into_iter()
            .map(|x| OMEGA * x)
            .collect(),
        metric_hessian(&aux, &density.w),
    ];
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
            density: Arc::clone(density),
            n_occ: f.n_core + f.n_act,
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
    let mut value = out.three_center.clone();
    for term in &host {
        for (v, t) in value.iter_mut().zip(term) {
            *v += t;
        }
    }
    (value, out.cubic.clone())
}

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`.
fn kappa(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// `ε √N κ ρ`, one evaluation's rounding per unit of the largest element
/// (module docs).
fn rounding_unit(basis: &BasisSet, aux: &BasisSet) -> f64 {
    let highest = |b: &BasisSet| {
        (b.shells().iter())
            .map(|s| s.angular_momentum())
            .max()
            .unwrap_or(0)
    };
    let (n, q) = (basis.nao_sphe() as f64, aux.nao_sphe() as f64);
    let k = kappa(highest(basis)).powi(2) * kappa(highest(aux));
    f64::EPSILON * (n * n * q).sqrt() * k * RHO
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

/// The generator: for each direction, f at the undisplaced geometry, the
/// Richardson value R(h) and each element's error bar (module docs),
/// after the noise and ratio checks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let f = fixture();
    let m = &f.molecule;
    let (basis, aux) = bases(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let density = Arc::new(density(&f, &dims));
    let start = std::time::Instant::now();
    let (value, _) = evaluate(&f, m, &density, false);
    let (again, _) = evaluate(&f, m, &density, false);
    println!(
        "one evaluation: {:.2} s",
        start.elapsed().as_secs_f64() / 2.0
    );
    let epsilon = rounding_unit(&basis, &aux) * largest(&value);
    let noise = (value.iter().zip(&again))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("ε_f {epsilon:.2e}, two evaluations differ by {noise:.2e}");
    assert!(
        noise <= epsilon,
        "the noise {noise:e} is over ε_f {epsilon:e}"
    );
    let n3 = 3 * m.atoms().len();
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
        // differences' rounding, `2 ε_f / h` and `ε_f / h` summed.
        let floor = 100.0 * 3.0 * epsilon / H;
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

/// The tensor contracted with each direction against the reference's
/// Richardson value, after the guard (module docs).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cubic_is_the_difference_of_the_hessians_direct_pass() {
    let f = fixture();
    let m = &f.molecule;
    let (basis, aux) = bases(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let density = Arc::new(density(&f, &dims));
    let start = std::time::Instant::now();
    let (value, cubic) = evaluate(&f, m, &density, true);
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
        let along: Vec<f64> = (0..n3 * n3)
            .map(|e| (0..n3).map(|z| cubic[e * n3 + z] * v[z]).sum())
            .collect();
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
            "direction {k}: max|T v| {:.3e}; worst {:.2e} of its bar, {:.2e} at a bar of \
             {:.2e}; {held} of {} elements over ten times their bar",
            largest(&along),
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
