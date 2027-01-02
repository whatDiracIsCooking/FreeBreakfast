//! `fb_mcscf::zvector::BlockTenants::solve` (tier 4), the CP-CASSCF's
//! block solve, against `casscf_hessian.json`
//! (`tools/emit/casscf_stretched_reference.py --part hessian`) and on the
//! two inputs it must refuse. A step builds the manager's B; a probe, per
//! case, forms the active-space integrals at the case's orbitals, H₀, the
//! weighted RDMs and the Fock, H and H̃ (its CI response at
//! `response_tolerance_for(1e-10)`), and solves the case's columns at the
//! tolerance 1e-10 in batches of four.
//!
//! - **The stretched water** (6-31G / cc-pVDZ-JKFIT CAS(4,4)),
//!   state-specific and at the four state averages, the fixture's
//!   orbitals and roots loaded, not solved (every MO- and CI-basis array
//!   in the fixture's own gauge, as `derivative_device.rs` has them), with
//!   the fixture's `rhs_orb`, `rhs_ci` and `rhs_theta` over the nine
//!   coordinates: λ_o against `lambda_orb`, λ_c's singlet parts against
//!   `lambda_ci`'s and Θ against `lambda_theta`, each block to 1e-7 of its
//!   largest element (`df_sacasscf_hessian_gpu.cpp`'s bar, the fixture's
//!   own solve tolerance; λ_c through the projector `(S² − 2)(S² − 6) /
//!   12`, the fixture's roots carrying a quintet part under 1e-6 its
//!   singlet-space λ leaves out), every unreduced residual under the
//!   tolerance (the unequal weights' too, Θ's part along the roots
//!   entering the CI rows at exact roots), and
//!   the probe's ρ above 1e-3 (`cpp-final` measured 4.9e-3 at least,
//!   against a bar near 1e-6).
//! - **A large column**: three equal weights' right-hand sides
//!   scaled thirty times, λ against the fixture's thirty times at the
//!   same bars, and every unreduced residual under the tolerance itself:
//!   the inner CI responses' error grows with the column unless H̃'s
//!   products bound it at the column's size (`docs/casscf_hessian.md`,
//!   "The bound on the response tolerance"). Thirty times puts λ_o's
//!   largest at 12, a field column's size (13.5); unbounded, the
//!   first column's residual was 1.34e-10.
//! - **The Θ rows at (0.5, 0.3, 0.2) by hand**: `Θ_sr = −(t_sr + c_s ·
//!   H′(λ_o) c_r) / (E_s − E_r)`, t the fixture's `rhs_theta` over
//!   `2 (w_r − w_s)`, the coupling from one coupled product at (λ_o, 0,
//!   0), against the solve's to 1e-9 of their largest: the two eliminate
//!   the same row, one through δ's part along the roots and one through
//!   the product.
//! - **One probe an H̃**: each case that solves, solved again on the
//!   same H̃ (`fb_mcscf::zvector`, "The block solve", 2.): ρ the first
//!   solve's to the bit, every unreduced residual under the tolerance, λ
//!   the first's within 1e-7 of each block's largest, and the second's
//!   products of H̃ (`ResponseCounts::columns`) its columns' alone, the
//!   first's probe's fewer, counted. The three unequal weights' has a
//!   case alone.
//! - **A state-specific excited root is refused** (`Divergence`): the
//!   second root of the equal-weight pair at its orbitals, alone. Its CI
//!   block `H₀ − E_1`, off that root alone, has the first root below it,
//!   so A is a saddle, and every conjugate gradient over it that resolves
//!   a right-hand side with a part along the first root meets a negative
//!   pivot `p·Ap` (the pivots' signs are the inertia of the Lanczos
//!   matrix, which takes the negative eigenvalue on once it resolves that
//!   part); the probe's H′(s) c_1 has one, the transition gradient along
//!   a generic s.
//! - **HF CAS(4,3) at two roots and equal weights is refused as
//!   singular** (`Divergence`): this tree's CASSCF from
//!   `casscf_start.json`'s `hf_ccpvdz_sa2`, cc-pVDZ / cc-pVDZ-JKFIT, 3σ,
//!   one 1π orbital and σ* active and the other 1π core:
//!   rotating every orbital about the bond, the roots following, leaves
//!   E_SA unchanged and is no rotation within the active space, so H̃ has
//!   a null direction the probe's s has an O(1) part along, and its
//!   solve's ρ falls to that eigenvalue, under the bar, or it meets
//!   negative curvature or the cap.
//!
//! Not gated (implied by λ against the fixture): the batch width leaving
//! λ unchanged. Printed, not gated: each case's `ResponseCounts`, the
//! sigmas H̃'s CI response took over the solve.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;

use common::pyscf_rows;
use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, download_at, upload_at};
use fb_integrals::df_eri::{ActiveSpaceInto, Bases, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::solve::{self, Options};
use fb_mcscf::zvector::{BlockSpans, Lambda, response_tolerance_for, rotating_pairs};

use crate::common;

/// Each column's tolerance, the default, and every unreduced residual's bar.
const TOLERANCE: f64 = 1e-10;
/// λ against the fixture, of each block's largest element.
const FIXTURE_BAR: f64 = 1e-7;
/// The probe's ρ on the water at least.
const RHO_FLOOR: f64 = 1e-3;
/// Θ by hand, of its largest element.
const HAND_BAR: f64 = 1e-9;
/// The columns a batch.
const K: usize = 4;
/// HF's CASSCF convergence, `cpp-final`'s.
const CONV_TOL_GRAD: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The fixture's cases with λ.
const CASES: [&str; 5] = [
    "h2o_631g",
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
/// The case whose Θ is eliminated by hand.
const BY_HAND: &str = "h2o_631g_sa3_unequal";
/// The case whose columns are scaled, and by how much.
const SCALED: (&str, f64) = ("h2o_631g_sa3", 30.0);

fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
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

/// What a case is held to.
enum Want {
    /// The fixture's `lambda_orb` (`n_mo² n`), `lambda_ci` (`dim R n`) and
    /// at unequal weights `lambda_theta`, its rotating pairs a column.
    Fixture {
        orbital: Vec<f64>,
        ci: Vec<f64>,
        theta: Option<Vec<f64>>,
    },
    /// A `Divergence`.
    Refused,
}

/// One solve: the orbitals, the roots (none for a case the CASSCF solves
/// first) and their energies, the weights, the right-hand sides over the
/// packed pairs, the CI rows and the rotating pairs, a column after
/// another, and what it is held to.
struct Case {
    name: String,
    weights: Vec<f64>,
    energies: Vec<f64>,
    c: Vec<f64>,
    ci: Option<Vec<f64>>,
    rhs: (Vec<f64>, Vec<f64>, Vec<f64>),
    want: Want,
}

/// One molecule's cases.
struct Reference {
    molecule: Molecule,
    basis: String,
    /// Whether the orbitals' rows are PySCF's.
    pyscf: bool,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    electrons: (usize, usize),
    /// Each column's tolerance and every unreduced residual's bar.
    tolerance: f64,
    cases: Vec<Case>,
}

/// The fixture's full `(p, q, x)` orbital stack at `p + m (q + m x)`,
/// packed a column.
fn packed(pairs: &Pairs, m: usize, full: &[f64]) -> Vec<f64> {
    let n = full.len() / (m * m);
    let mut out = vec![0.0; n * pairs.count()];
    for x in 0..n {
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    out[x * pairs.count() + at] = full[p + m * (q + m * x)];
                }
            }
        }
    }
    out
}

/// The fixture's `(s, r, x)` stack at `s + R (r + R x)`, the rotating
/// pairs r < s a column.
fn rotating(weights: &[f64], full: &[f64]) -> Vec<f64> {
    let nr = weights.len();
    let n = full.len() / (nr * nr);
    let pairs: Vec<(usize, usize)> = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .zip(rotating_pairs(weights))
        .filter_map(|(pair, rotates)| rotates.then_some(pair))
        .collect();
    (0..n)
        .flat_map(|x| pairs.iter().map(move |&(r, s)| full[s + nr * (r + nr * x)]))
        .collect()
}

/// The stretched water's five cases, and the excited root.
fn water() -> Reference {
    let doc = json("casscf_hessian.json");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let pairs = Pairs::new(m, nc, a).unwrap();
    let electrons = floats(&first["nelecas"]);
    let find = |name: &str| all.iter().find(|c| c["name"] == name).expect("the case");
    let mut cases: Vec<Case> = CASES
        .iter()
        .map(|name| {
            let case = find(name);
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let array = |key: &str| case["arrays"][key].as_str().map(read);
            let weights = floats(&case["weights"]);
            let theta = |key: &str| array(key).map(|t| rotating(&weights, &t));
            Case {
                name: (*name).to_owned(),
                energies: floats(&case["energies"]),
                c: array("c").expect("c"),
                ci: array("ci"),
                rhs: (
                    packed(&pairs, m, &array("rhs_orb").expect("rhs_orb")),
                    array("rhs_ci").expect("rhs_ci"),
                    theta("rhs_theta").unwrap_or_default(),
                ),
                want: Want::Fixture {
                    orbital: array("lambda_orb").expect("lambda_orb"),
                    ci: array("lambda_ci").expect("lambda_ci"),
                    theta: theta("lambda_theta"),
                },
                weights,
            }
        })
        .collect();
    // The large columns: SCALED's.
    let (name, scale) = SCALED;
    let scaled_from = cases.iter().find(|c| c.name == name).expect("the case");
    let times = |x: &Vec<f64>| x.iter().map(|v| scale * v).collect::<Vec<f64>>();
    let Want::Fixture { orbital, ci, theta } = &scaled_from.want else {
        unreachable!("a fixture case")
    };
    let scaled = Case {
        name: format!("{name} ×{scale}"),
        weights: scaled_from.weights.clone(),
        energies: scaled_from.energies.clone(),
        c: scaled_from.c.clone(),
        ci: scaled_from.ci.clone(),
        rhs: (
            times(&scaled_from.rhs.0),
            times(&scaled_from.rhs.1),
            times(&scaled_from.rhs.2),
        ),
        want: Want::Fixture {
            orbital: times(orbital),
            ci: times(ci),
            theta: theta.as_ref().map(times),
        },
    };
    cases.push(scaled);
    // The equal-weight pair's second root alone, at its orbitals, with the
    // first column of its orbital right-hand side.
    let pair = &cases[1];
    let dim = pair.ci.as_ref().expect("the roots").len() / 2;
    let excited = Case {
        name: "h2o_631g_sa2 root 1 alone".to_owned(),
        weights: vec![1.0],
        energies: vec![pair.energies[1]],
        c: pair.c.clone(),
        ci: Some(pair.ci.as_ref().expect("the roots")[dim..].to_vec()),
        rhs: (
            pair.rhs.0[..pairs.count()].to_vec(),
            vec![0.0; dim],
            Vec::new(),
        ),
        want: Want::Refused,
    };
    cases.push(excited);
    Reference {
        molecule: Molecule::new(atoms(&first["atoms"]), 0, 1),
        basis: "6-31g".to_owned(),
        pyscf: true,
        n_mo: m,
        n_core: nc,
        n_act: a,
        electrons: (electrons[0] as usize, electrons[1] as usize),
        tolerance: TOLERANCE,
        cases,
    }
}

/// HF CAS(4,3) SA-2 from `casscf_start.json`'s orbitals: one column, the
/// probe refusing before it.
fn family() -> Reference {
    let start = &json("casscf_start.json")["cases"]["hf_ccpvdz_sa2"];
    let size = |key: &str| start[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&start["nelec"]);
    let count = Pairs::new(m, nc, a).unwrap().count();
    let bohr = 0.917 / 0.529_177_210_903;
    let atom = |symbol: &str, z: f64| Atom {
        position: Double3 { x: 0.0, y: 0.0, z },
        element: Element::from_symbol(symbol),
    };
    let half = (electrons[0] as usize, electrons[1] as usize);
    let dim = |n: usize| -> usize { (1..=n).product::<usize>() };
    let strings = dim(a) / (dim(half.0) * dim(a - half.0));
    Reference {
        molecule: Molecule::new(vec![atom("H", 0.0), atom("F", bohr)], 0, 1),
        basis: "cc-pvdz".to_owned(),
        pyscf: false,
        n_mo: m,
        n_core: nc,
        n_act: a,
        electrons: half,
        tolerance: TOLERANCE,
        cases: vec![Case {
            name: "hf_ccpvdz_sa2".to_owned(),
            weights: vec![0.5, 0.5],
            energies: Vec::new(),
            c: read(start["c"].as_str().expect("a file")),
            ci: None,
            rhs: (
                vec![1.0 / (count as f64).sqrt(); count],
                vec![0.0; 2 * strings * strings],
                Vec::new(),
            ),
            want: Want::Refused,
        }],
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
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
            Bases::new(&s.basis, &s.aux),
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What the probe got for one case.
#[derive(Default)]
struct Got {
    /// The roots, full layout, side by side, and their energies.
    roots: Vec<f64>,
    energies: Vec<f64>,
    /// λ_o, λ_c and Θ, a column after another.
    orbital: Vec<f64>,
    ci: Vec<f64>,
    theta: Vec<f64>,
    products: Vec<usize>,
    residuals: Vec<f64>,
    rho: f64,
    /// What the solve cost H̃'s CI response.
    counts: ResponseCounts,
    /// The products of H̃ the first solve took, its probe's among them.
    applied: usize,
    /// The same columns solved again on the same H̃, after a first solve
    /// that passed.
    again: Option<Again>,
    /// The host waits the block solve made, by the process's meter.
    syncs: u64,
    /// `c_s · H′(λ_o) c_r` a rotating pair a column, where eliminated by
    /// hand.
    coupling: Option<Vec<f64>>,
    /// The solve's error, where it refused.
    refused: Option<Error>,
}

/// A second block solve on the first's H̃: its ρ, λ, each column's
/// products and unreduced residual, and the products of H̃ it took.
struct Again {
    rho: f64,
    orbital: Vec<f64>,
    ci: Vec<f64>,
    theta: Vec<f64>,
    products: Vec<usize>,
    residuals: Vec<f64>,
    applied: usize,
}

/// The layouts of one case's tenants.
struct Layouts {
    casscf: Option<solve::Spans>,
    response: Response,
    block: BlockSpans,
}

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
    /// λ_o, zeros and a product's rows for the hand elimination.
    hand: [DeviceBuf<f64>; 4],
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Vec<Option<Layouts>>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Vec<Got>,
}

#[derive(Clone, Copy)]
struct Probe;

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
        let pass = EriManager::jk_least(
            &s.dims,
            (Some(r.n_core + r.n_act), 1),
            PassSize::new(2, RING),
        );
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        let mut layouts = Vec::new();
        for case in &r.cases {
            let roots = case.weights.len();
            let lwork = |order| match order <= m {
                true => Ok(s.lwork),
                false => Err(Error::config(format!("no syevd at order {order}"))),
            };
            let casscf = match case.ci {
                Some(_) => None,
                None => Some(solve::Spans::new(
                    &mut device,
                    &mut pinned,
                    &s.dims,
                    (sigma, &s.alpha, &s.beta),
                    (m, r.n_core, a),
                    roots,
                    lwork,
                )?),
            };
            let response = Response::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                (m, r.n_core, a),
                (roots, K),
            )
            .deflating(&mut device, &mut pinned);
            let block = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), K);
            layouts.push(Some(Layouts {
                casscf,
                response,
                block,
            }));
        }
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
            hand: [count * K, dim * most * K, count * K, dim * most * K]
                .map(|len| budget.device(0, len)),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            roots: budget.device(0, dim * most),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, r.n_core, a),
                        sigma.staging_len(),
                        dim * most * K,
                        count * K,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts,
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Vec::new(),
            tables: Some(tables),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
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
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let block = dim * nroots;
            let layouts = out.layouts[index].take().expect("the layouts are home");
            let mut got = Got::default();
            staging = upload_at(held.gpu(0).stream(), &case.c, &mut out.c, 0, staging)?;
            if let Some(ci) = &case.ci {
                staging = upload_at(held.gpu(0).stream(), ci, &mut out.roots, 0, staging)?;
                got.energies.clone_from(&case.energies);
            } else {
                let options = Options {
                    conv_tol_grad: CONV_TOL_GRAD,
                    ..Options::default()
                };
                let solution = layouts
                    .casscf
                    .expect("a solve's layout")
                    .carve(lease)
                    .solve(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        (part(&out.h, 0, n * n), s.e_nuc),
                        (&mut t.sigma, &mut t.response),
                        (&t.sets.0, &t.sets.1),
                        (&case.weights, &options),
                        None,
                        (&mut out.c, &mut out.roots),
                    )?;
                println!(
                    "{}: E {:?}, |g| {:.1e} in {} macro iterations",
                    case.name,
                    solution.roots.energies,
                    solution.gradient_norm,
                    solution.iterations.len()
                );
                got.energies.clone_from(&solution.roots.energies);
            }
            (got.roots, staging) =
                download_at(held.gpu(0).stream(), &out.roots, (0, block), staging)?;

            // H₀, the weighted RDMs and the Fock at the case's orbitals.
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a * a * a * a),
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
            let (h_eff, back) =
                download_at(held.gpu(0).stream(), &into.h_eff, (0, a * a), staging)?;
            let (eri, back) = download_at(held.gpu(0).stream(), &into.eri, (0, a.pow(4)), back)?;
            staging = t
                .sigma
                .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
                .sync()?;
            let len = out.rdm_scratch.len();
            rdm::rdm12(
                held.gpu(0),
                (&t.sets.0, &t.sets.1),
                CiLayout::Full,
                &case.weights,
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

            // H, H̃ and the block solve.
            let (hessian, host) = Hessian::new(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, a),
                &into,
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                &matrices,
                (&mut out.store, staging),
            )?;
            let diagonal = host[..count].to_vec();
            staging = host;
            let mut responding = layouts.response.carve(lease);
            let mut relaxed = RelaxedHessian::new(
                hessian,
                held,
                (&t.sigma, &mut t.response),
                (&t.sets.0, &t.sets.1),
                (&got.energies, &case.weights, part(&out.roots, 0, block)),
                (
                    part(&matrices.inactive, 0, m * m),
                    part(&into.ppaa, 0, m * m * a * a),
                    part(&into.papa, 0, m * m * a * a),
                ),
                &mut responding,
            )?
            .response_tolerance(response_tolerance_for(r.tolerance));
            let columns = case.rhs.0.len() / count;
            got.orbital = vec![0.0; case.rhs.0.len()];
            got.ci = vec![0.0; case.rhs.1.len()];
            got.theta = vec![0.0; case.rhs.2.len()];
            got.products = vec![0; columns];
            got.residuals = vec![0.0; columns];
            let mut lambda = Lambda {
                orbital: &mut got.orbital,
                ci: &mut got.ci,
                theta: &mut got.theta,
                products: &mut got.products,
                residuals: &mut got.residuals,
            };
            let before = fb_core_gpu::device::sync_meter().0;
            let applied = relaxed.counts().columns;
            let mut block_tenants = layouts.block.carve(lease);
            let solved = block_tenants.solve(
                held,
                &mut relaxed,
                (&case.rhs.0, &case.rhs.1, &case.rhs.2),
                &diagonal,
                r.tolerance,
                None,
                None,
                &mut lambda,
            );
            match solved {
                Ok(rho) => got.rho = rho,
                Err(e) => got.refused = Some(e),
            }
            got.syncs = fb_core_gpu::device::sync_meter().0 - before;
            got.counts = relaxed.counts();
            got.applied = got.counts.columns - applied;

            // The same columns again on the same H̃, which reuses the ρ
            // the first solve's probe left on it.
            if got.refused.is_none() {
                let applied = relaxed.counts().columns;
                let mut again = Again {
                    rho: 0.0,
                    orbital: vec![0.0; case.rhs.0.len()],
                    ci: vec![0.0; case.rhs.1.len()],
                    theta: vec![0.0; case.rhs.2.len()],
                    products: vec![0; columns],
                    residuals: vec![0.0; columns],
                    applied: 0,
                };
                again.rho = block_tenants.solve(
                    held,
                    &mut relaxed,
                    (&case.rhs.0, &case.rhs.1, &case.rhs.2),
                    &diagonal,
                    r.tolerance,
                    None,
                    None,
                    &mut Lambda {
                        orbital: &mut again.orbital,
                        ci: &mut again.ci,
                        theta: &mut again.theta,
                        products: &mut again.products,
                        residuals: &mut again.residuals,
                    },
                )?;
                again.applied = relaxed.counts().columns - applied;
                got.again = Some(again);
            }

            // c_s · H′(λ_o) c_r by one coupled product at (λ_o, 0, 0).
            if case.name == BY_HAND && got.refused.is_none() {
                let p = case.rhs.2.len() / columns;
                let mut coupling = vec![0.0; case.rhs.2.len()];
                let [x_o, x_c, y_o, y_c] = &mut out.hand;
                for start in (0..columns).step_by(K) {
                    let kb = K.min(columns - start);
                    staging = upload_at(
                        held.gpu(0).stream(),
                        &got.orbital[start * count..][..kb * count],
                        x_o,
                        0,
                        staging,
                    )?;
                    held.gpu(0)
                        .stream()
                        .zero(&mut part_mut(x_c, 0, kb * block))?;
                    let zeros = vec![0.0; p * kb];
                    relaxed.apply_coupled(
                        held,
                        kb,
                        (&part(x_o, 0, kb * count), &part(x_c, 0, kb * block), &zeros),
                        (
                            &mut part_mut(y_o, 0, kb * count),
                            &mut part_mut(y_c, 0, kb * block),
                            &mut coupling[start * p..][..kb * p],
                        ),
                    )?;
                }
                got.coupling = Some(coupling);
            }
            out.got.push(got);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan over `reference` on gpu0, budgeted and run, its orbitals in
/// the tree's AO order first.
fn run(mut reference: Reference) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis(&reference.basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    if reference.pyscf {
        let order = pyscf_rows(&basis);
        let rows = order.len();
        for case in &mut reference.cases {
            let c = case.c.clone();
            for (to, &from) in order.iter().enumerate() {
                for i in 0..c.len() / rows {
                    case.c[to + rows * i] = c[from + rows * i];
                }
            }
        }
    }
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let alpha = StringSet::new(reference.n_act, reference.electrons.0).unwrap();
    let beta = StringSet::new(reference.n_act, reference.electrons.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let virtuals = reference.n_mo - reference.n_core - reference.n_act;
        let orders = [reference.n_mo, reference.n_core, virtuals].into_iter();
        let orders = orders.filter(|&k| k > 0);
        fb_core_gpu::device::syevd_lwork(orders, |k| gpu.syevd_lwork(k)).unwrap()
    };
    let devices = [0];
    let bus = Arc::new(Run {
        ledger: testing::ledger(&devices).unwrap(),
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

/// `S² x` over the full layout's determinants, `I_α n_β + I_β`:
/// `S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq`, at `S_z = 0`.
fn spin_square(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let nb = beta.count();
    let mut y: Vec<f64> = x.iter().map(|v| beta.n_electrons() as f64 * v).collect();
    for ia in 0..alpha.count() {
        for ra in alpha.replacements(ia) {
            for ib in 0..nb {
                let value = x[ia * nb + ib];
                for rb in beta.replacements(ib) {
                    if rb.p == ra.q && rb.q == ra.p {
                        let to = ra.target as usize * nb + rb.target as usize;
                        y[to] -= f64::from(ra.sign) * f64::from(rb.sign) * value;
                    }
                }
            }
        }
    }
    y
}

/// The singlet part of every `dim` column of `x`: `(S² − 2)(S² − 6) / 12`,
/// the projector onto S = 0 where S is 0, 1 or 2 (four electrons, S_z =
/// 0).
fn singlet(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let dim = alpha.count() * beta.count();
    x.chunks(dim)
        .flat_map(|col| {
            let s1 = spin_square(alpha, beta, col);
            let t: Vec<f64> = s1.iter().zip(col).map(|(s, c)| s - 2.0 * c).collect();
            let s2 = spin_square(alpha, beta, &t);
            s2.iter()
                .zip(&t)
                .map(|(s, t)| (s - 6.0 * t) / 12.0)
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// `got` against `want` within `bar` of `want`'s largest element.
fn check(what: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = max_abs(want);
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    println!("{what}: {gap:.2e} of max {scale:.4e} (bar {bar:.0e} relative)");
    assert!(gap <= bar * scale, "{what} is off by {gap:e}");
}

/// A second solve on one H̃ (the module's list): ρ the first's, each
/// column's unreduced residual under the tolerance, and its products of
/// H̃ only its columns', the first's probe's fewer.
fn check_again(name: &str, got: &Got, tolerance: f64) {
    let again = got.again.as_ref().expect("a second solve");
    let columns = |products: &[usize]| products.iter().sum::<usize>();
    let probe = got.applied - columns(&got.products);
    println!(
        "{name}, again: ρ {:.3e}; products {:?} ({} of H̃, the first's {} with its probe's {probe}); \
         unreduced residuals {:?}",
        again.rho, again.products, again.applied, got.applied, again.residuals
    );
    assert_eq!(again.rho.to_bits(), got.rho.to_bits(), "{name}: ρ reused");
    assert!(probe > 0, "{name}: the first solve probed");
    assert_eq!(
        again.applied,
        columns(&again.products),
        "{name}: no probe again"
    );
    for (x, residual) in again.residuals.iter().enumerate() {
        assert!(
            *residual < tolerance,
            "{name} again, column {x}: {residual:e}"
        );
    }
    let bar = |what: &str, x: &[f64], y: &[f64]| {
        check(&format!("{name} again, {what}"), x, y, FIXTURE_BAR);
    };
    bar("λ_o", &again.orbital, &got.orbital);
    bar("λ_c", &again.ci, &got.ci);
    bar("Θ", &again.theta, &got.theta);
}

/// Every case's checks (the module's list).
fn check_all(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let r = &s.reference;
    let m = r.n_mo;
    let pairs = Pairs::new(m, r.n_core, r.n_act).unwrap();
    for (case, got) in r.cases.iter().zip(&plan.output(Probe).got) {
        let name = &case.name;
        let (orbital, ci, theta) = match &case.want {
            Want::Refused => {
                let e = got.refused.as_ref().expect("refused");
                println!(
                    "{name}: refused, {e}; {:?}; {} host waits",
                    got.counts, got.syncs
                );
                assert_eq!(e.kind, ErrorKind::Divergence, "{name}: {e}");
                if case.ci.is_none() {
                    assert!(e.message.contains("singular"), "{name}: {e}");
                }
                continue;
            }
            Want::Fixture { orbital, ci, theta } => (orbital, ci, theta),
        };
        if let Some(e) = &got.refused {
            panic!("{name}: the solve failed: {e}");
        }
        println!(
            "{name}: ρ {:.3e}; products {:?}; unreduced residuals {:?}; {:?}; {} host waits",
            got.rho, got.products, got.residuals, got.counts, got.syncs
        );
        assert!(got.rho > RHO_FLOOR, "{name}: ρ {:e}", got.rho);
        for (x, residual) in got.residuals.iter().enumerate() {
            assert!(*residual < r.tolerance, "{name} column {x}: {residual:e}");
        }
        // The fixture's bars are the default tolerance's.
        if r.tolerance > TOLERANCE {
            continue;
        }
        check(
            &format!("{name} λ_o"),
            &got.orbital,
            &packed(&pairs, m, orbital),
            FIXTURE_BAR,
        );
        let spin = |x: &[f64]| singlet(&s.alpha, &s.beta, x);
        check(
            &format!("{name} λ_c, singlet parts"),
            &spin(&got.ci),
            &spin(ci),
            FIXTURE_BAR,
        );
        if let Some(theta) = theta {
            check(&format!("{name} Θ"), &got.theta, theta, FIXTURE_BAR);
        }
        check_again(name, got, r.tolerance);
        if let Some(coupling) = &got.coupling {
            // Θ_sr = −(t_sr + c_s · H′(λ_o) c_r) / (E_s − E_r).
            let (w, e) = (&case.weights, &got.energies);
            let nr = w.len();
            let rot: Vec<(usize, usize)> = (0..nr)
                .flat_map(|low| (low + 1..nr).map(move |high| (low, high)))
                .zip(rotating_pairs(w))
                .filter_map(|(pair, rotates)| rotates.then_some(pair))
                .collect();
            let hand: Vec<f64> = (0..coupling.len())
                .map(|at| {
                    let (low, high) = rot[at % rot.len()];
                    let t = case.rhs.2[at] / (2.0 * (w[low] - w[high]));
                    -(t + coupling[at]) / (e[high] - e[low])
                })
                .collect();
            check(&format!("{name} Θ by hand"), &got.theta, &hand, HAND_BAR);
        }
    }
}

/// The stretched water's λ against the fixture, its Θ by hand, and the
/// excited root refused.
///
/// Slow: `casscf_hessian_roots_device.rs`' `a_state_averages_root_matches_the_fixture` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_water_lambda_matches_the_fixture() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check_all(&run(water()));
}

/// Two block solves on one H̃, the second reusing the first's ρ
/// ([`check_again`]), at the three unequal weights, whose columns carry
/// all three kinds of rows.
///
/// Slow (`docs/testing.md`, "Slow cases"): two block solves;
/// `a_step_on_the_carried_rho_and_lambda_runs_no_probe_and_fewer_products` and
/// `the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors` are its
/// family's representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_second_solve_on_one_h_reuses_the_probe() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let mut reference = water();
    reference.cases.retain(|c| c.name == BY_HAND);
    check_all(&run(reference));
}

/// HF CAS(4,3) SA-2, this tree's CASSCF: refused as singular.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hf_continuous_family_is_refused_as_singular() {
    check_all(&run(family()));
}

/// At a tolerance past the fixed ceiling, 1e-5 and 1e-4
/// (`docs/casscf_hessian.md`, "The bound on the response tolerance"), the
/// three unequal weights' columns solve under it, some column above 1e-6,
/// and the excited root and HF's family are refused as at the default, by
/// the probe, whose stop and bar no tolerance that loose reaches.
///
/// Slow (`docs/testing.md`, "Slow cases"): four plans;
/// `hf_continuous_family_is_refused_as_singular` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_tolerance_past_the_ceiling_solves_under_it_and_the_refusals_stand() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for tolerance in [1e-5, 1e-4] {
        let mut reference = water();
        reference.tolerance = tolerance;
        reference
            .cases
            .retain(|c| c.name == BY_HAND || matches!(c.want, Want::Refused));
        let plan = run(reference);
        check_all(&plan);
        let largest = plan.output(Probe).got[0]
            .residuals
            .iter()
            .fold(0.0_f64, |a, r| a.max(*r));
        println!("tolerance {tolerance:e}: the largest unreduced residual {largest:.3e}");
        assert!(
            largest > 1e-6,
            "tolerance {tolerance:e}: no column stands above the fixed ceiling, {largest:e}"
        );
        let mut reference = family();
        reference.tolerance = tolerance;
        check_all(&run(reference));
    }
}
