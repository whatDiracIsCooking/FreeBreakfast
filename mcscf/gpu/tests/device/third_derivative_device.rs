//! `fb_mcscf::third_derivative::ThirdDerivative` (tier 4), the action
//! T(·, v, z) of a state average's parameter third derivative, on
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals (`tools/emit/casscf_stretched_reference.py --part
//! hessian`), at the four state averages, (0.5, 0.5), (0.7, 0.3), three
//! equal and (0.5, 0.3, 0.2), every root's z: the fixture's orbitals
//! (rows into the tree's AO order, `pyscf_rows`), roots, z and λ^x
//! loaded, not solved. One step builds the manager's B; a second, in one
//! body, makes the operator at each root's z over tenants carved once a
//! case and applies it.
//!
//! - **Λᵀ T(·, Λ, z) against `third`** to 1e-7 hartree/bohr² absolute
//!   (`df_sacasscf_hessian_gpu.cpp`'s bar; `cpp-final` measured 5.2e-10 at
//!   worst, of max |third| 5e-3 to 5e-2). `third` is the generator's mixed
//!   fourth-order difference of the exact gradient of E_SA in this
//!   parametrization, at step 1e-2, held by it to 1e-8 against the same
//!   difference at half the step: the bar is ten times that estimate.
//! - **u₀ᵀ T(·, u₁, z) against `third_random`**, the fixture's two random
//!   vectors (singlet CI parts) and the same generated difference of the
//!   exact gradient along them, to 1e-7 absolute (|value| 0.4 to 3.4): the
//!   difference along (u₁, z) at that step, truncated at h⁴ = 1e-8 times
//!   the fifth derivatives (`cpp-final` saw 9e-9). It is the issue's
//!   central difference of `aᵀ (z · ∂g_SA/∂λ)` along v, taken of the exact
//!   gradient in this parametrization, committed by its generator
//!   (`docs/testing.md`, "Finite-difference references are generated, not
//!   recomputed"), not through `apply_coupled` at displaced parameters:
//!   that product re-centres the rotation at the point it is applied at,
//!   so away from the solution it is another parametrization's Hessian,
//!   E_λλ only where g = 0, and its difference picks up E_λλ times the
//!   re-centring's curvature (the retired tree's third-derivative README
//!   at `cpp-final:src/mcscf/third_derivative/README.md` says why).
//!
//! Not gated (implied by the difference): T's symmetry in (a, v), printed.
//!
//! **Every pair's rotation** ([`Rotations::Every`], #4001), its own plan:
//!
//! - **Uᵀ T(·, U, z) against `third_every`** at the two cases with an equal
//!   pair, three equal weights and (0.4, 0.4, 0.2), the fixture's seeded
//!   unit z and three unit columns U with every pair's Θ drawn (the
//!   `every` part of the same generator: `third`'s construction and step,
//!   held to 1e-8 against half the step), to the same 1e-7 absolute.
//! - **Every against Unequal at (0.5, 0.3, 0.2)**, where every pair
//!   rotates already: the same size, and T(·, λ^x, z) over the nine λ^x
//!   at root 0's z the same to 1e-12 absolute, the one code path over the
//!   one layout.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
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
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{Rotations, Spans, ThirdDerivative};
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// Λᵀ T Λ against `third` and u₀ᵀ T u₁ against `third_random`,
/// hartree/bohr² absolute.
const BAR: f64 = 1e-7;
/// The fixture's state averages.
const CASES: [&str; 4] = [
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
/// The ring of the manager's passes.
const RING: usize = 2;
/// The cases with an equal pair, at every pair's rotation.
const EVERY_CASES: [&str; 2] = ["h2o_631g_sa3", "h2o_631g_sa3_mixed"];
/// The case Every and Unequal agree at, its index in [`CASES`].
const ALL_ROTATE: usize = 3;
/// Every against Unequal where they are one layout: the same code path.
const SAME_BAR: f64 = 1e-12;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// One root's z, the fixture's `third` and its random vectors and value,
/// each vector already in the operator's layout.
struct Root {
    z: Vec<f64>,
    third: Vec<f64>,
    random: Vec<f64>,
    third_random: f64,
}

struct Case {
    name: String,
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// λ^x, every coordinate's column in the operator's layout.
    lambda: Vec<f64>,
    roots: Vec<Root>,
}

/// A case at every pair's rotation: its point, the fixture's z and columns
/// U in the operator's layout at [`Rotations::Every`], and `third_every`
/// at `x + 3 y`.
struct EveryCase {
    name: String,
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    z: Vec<f64>,
    u: Vec<f64>,
    third: Vec<f64>,
}

struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    n_alpha: usize,
    n_beta: usize,
    cases: Vec<Case>,
    every: Vec<EveryCase>,
}

/// The fixture's (orb, ci, theta) of `columns` vectors in the operator's
/// layout: the packed pairs, each root's d, then Θ_sr for each rotating
/// pair r < s, or with `every` each pair.
#[allow(clippy::too_many_arguments, reason = "the three parts and the shape")]
fn pack(
    (orb, ci, theta): (&[f64], &[f64], &[f64]),
    (m, nc, a): (usize, usize, usize),
    dim: usize,
    (weights, every): (&[f64], bool),
    columns: usize,
) -> Vec<f64> {
    let o = nc + a;
    let r = weights.len();
    let mut out = Vec::new();
    for col in 0..columns {
        let k = &orb[col * m * m..][..m * m];
        for q in 0..o {
            for p in (if q < nc { nc } else { o })..m {
                out.push(k[p + m * q]);
            }
        }
        out.extend_from_slice(&ci[col * dim * r..][..dim * r]);
        let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
        for ((low, high), rotates) in pairs.zip(rotating_pairs(weights)) {
            if rotates || every {
                out.push(theta[col * r * r + high + r * low]);
            }
        }
    }
    out
}

fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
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
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let dim = size("na") * size("nb");
    let electrons = floats(&first["nelecas"]);
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let weights = floats(&case["weights"]);
            let rotating = rotating_pairs(&weights).filter(|&p| p).count();
            assert_eq!(
                case["rotating_pairs"].as_array().expect("pairs").len(),
                rotating,
                "{name}: the fixture's rotating pairs are the rule's"
            );
            let array = |arrays: &serde_json::Value, key: &str| -> Vec<f64> {
                match arrays[key].as_str() {
                    Some(file) => read(file),
                    // No Θ where no pair rotates.
                    None => Vec::new(),
                }
            };
            let arrays = &case["arrays"];
            let n3 = 9;
            let shape = (m, nc, a);
            let lambda = pack(
                (
                    &array(arrays, "lambda_orb"),
                    &array(arrays, "lambda_ci"),
                    &array(arrays, "lambda_theta"),
                ),
                shape,
                dim,
                (&weights, false),
                n3,
            );
            let roots = (case["roots"].as_array().expect("roots").iter())
                .map(|root| {
                    let ra = &root["arrays"];
                    Root {
                        z: pack(
                            (
                                &array(ra, "z_orb"),
                                &array(ra, "z_ci"),
                                &array(ra, "z_theta"),
                            ),
                            shape,
                            dim,
                            (&weights, false),
                            1,
                        ),
                        third: array(ra, "third"),
                        random: pack(
                            (
                                &array(ra, "random_orb"),
                                &array(ra, "random_ci"),
                                &array(ra, "random_theta"),
                            ),
                            shape,
                            dim,
                            (&weights, false),
                            2,
                        ),
                        third_random: root["third_random"].as_f64().expect("third_random"),
                    }
                })
                .collect();
            Case {
                name: (*name).to_owned(),
                weights,
                c: array(arrays, "c"),
                ci: array(arrays, "ci"),
                lambda,
                roots,
            }
        })
        .collect();
    let every = EVERY_CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            let weights = floats(&case["weights"]);
            let arrays = &case["arrays"];
            let file = |key: &str| read(arrays[key].as_str().expect(key));
            let vector = |prefix: &str, columns| {
                pack(
                    (
                        &file(&format!("{prefix}orb")),
                        &file(&format!("{prefix}ci")),
                        &file(&format!("{prefix}theta")),
                    ),
                    (m, nc, a),
                    dim,
                    (&weights, true),
                    columns,
                )
            };
            EveryCase {
                name: (*name).to_owned(),
                c: file("c"),
                ci: file("ci"),
                z: vector("every_z_", 1),
                u: vector("every_u_", 3),
                third: file("third_every"),
                weights,
            }
        })
        .collect();
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: m,
        n_core: nc,
        n_act: a,
        n_alpha: electrons[0] as usize,
        n_beta: electrons[1] as usize,
        cases,
        every,
    }
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    third: Slot<Third>,
    every: Slot<Every>,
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
        let staging = out.staging.take().expect("the staging is home");
        out.staging = Some(upload(held, &s.metric, &mut out.metric, staging)?);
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

/// One (case, root)'s results: Λᵀ T Λ at `x + 9 y`, u₀ᵀ T u₁, and the
/// operator's seconds.
struct Got {
    third: Vec<f64>,
    random: f64,
    seconds: f64,
}

/// Every (case, root)'s action, one body.
struct Third {
    got: Vec<(usize, usize, Got)>,
    layouts: Vec<Option<Spans>>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    v: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The largest column of any case: the pairs, its roots' d and a Θ each
/// pair.
fn widest(s: &Shared) -> usize {
    let r = &s.reference;
    let count = Pairs::new(r.n_mo, r.n_core, r.n_act).unwrap().count();
    (r.cases.iter())
        .map(|c| {
            let n = c.weights.len();
            count + ci_dim(s) * n + n * (n - 1) / 2
        })
        .max()
        .unwrap_or(0)
}

#[derive(Clone, Copy)]
struct ThirdS;

impl Step<Run> for ThirdS {
    const NAME: &'static str = "third";
    type Output = Third;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Third> {
        &bus.third
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let m = s.reference.n_mo;
        let least = EriManager::transform_least(&s.dims, (m, m));
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Third> {
        let r = &s.reference;
        let (n, m) = (s.dims.n_ao, r.n_mo);
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let layouts = (r.cases.iter())
            .map(|case| {
                Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    (&s.alpha, &s.beta),
                    (m, r.n_core, r.n_act),
                    case.weights.len(),
                )
                .map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let (dim, size) = (ci_dim(s), widest(s));
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Third {
            got: Vec::new(),
            layouts,
            sets: Some(sets),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * 3),
            z: budget.device(0, size),
            v: budget.device(0, 9 * size),
            y: budget.device(0, 9 * size),
            staging: Some(budget.pinned(0, (9 * size).max(n * n).max(n * m))),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the cases, root by root")]
    fn compute(
        out: &mut Third,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, m) = (s.dims.n_ao, r.n_mo);
        let dim = ci_dim(s);
        let eri = view.read(EriS);
        let (alpha_span, beta_span) = out.sets.take().expect("laid out once");
        let mut alpha = DeviceStringSet::new(lease.device(0, alpha_span), &s.alpha);
        let mut beta = DeviceStringSet::new(lease.device(0, beta_span), &s.beta);
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut alpha, &s.alpha), (&mut beta, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let mut tenants = (out.layouts[index].take().expect("the layout is home")).carve(lease);
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            let size = case.lambda.len() / 9;
            staging = upload(held, &case.lambda, &mut out.v, staging)?;
            for (root, want) in case.roots.iter().enumerate() {
                assert_eq!(want.z.len(), size, "{} root {root}: z's size", case.name);
                staging = upload(held, &want.z, &mut out.z, staging)?;
                let begin = Instant::now();
                let mut op = ThirdDerivative::new(
                    &eri.manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                    (&alpha, &beta),
                    (part(&out.roots, 0, dim * nroots), &case.weights),
                    part(&out.z, 0, size),
                    &mut tenants,
                )?;
                assert_eq!(op.size(), size, "{} root {root}: the layout", case.name);
                op.apply(
                    held,
                    9,
                    &part(&out.v, 0, 9 * size),
                    &mut part_mut(&mut out.y, 0, 9 * size),
                )?;
                staging = held
                    .gpu(0)
                    .stream()
                    .download(staging, &part(&out.y, 0, 9 * size))?
                    .sync()?;
                let seconds = begin.elapsed().as_secs_f64();
                let mut third = vec![0.0; 81];
                for y in 0..9 {
                    for x in 0..9 {
                        third[x + 9 * y] = (0..size)
                            .map(|i| case.lambda[i + size * x] * staging[i + size * y])
                            .sum();
                    }
                }
                // u₀ᵀ T(·, u₁, z): u₁ through the λ's room, after them.
                staging[..size].copy_from_slice(&want.random[size..2 * size]);
                staging = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(&mut out.v, 0, size), staging)?
                    .sync()?;
                op.apply(
                    held,
                    1,
                    &part(&out.v, 0, size),
                    &mut part_mut(&mut out.y, 0, size),
                )?;
                staging = held
                    .gpu(0)
                    .stream()
                    .download(staging, &part(&out.y, 0, size))?
                    .sync()?;
                let random = (0..size).map(|i| want.random[i] * staging[i]).sum();
                // The λ's back for the next root.
                staging = upload(held, &case.lambda, &mut out.v, staging)?;
                out.got.push((
                    index,
                    root,
                    Got {
                        third,
                        random,
                        seconds,
                    },
                ));
            }
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The plan on gpu0, budgeted and run.
fn run(every: bool) -> Plan<Run> {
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
    let rows = |c: &mut Vec<f64>| {
        let n = order.len();
        let from_c = c.clone();
        for (to, &from) in order.iter().enumerate() {
            for i in 0..from_c.len() / n {
                c[to + n * i] = from_c[from + n * i];
            }
        }
    };
    for case in &mut reference.cases {
        rows(&mut case.c);
    }
    for case in &mut reference.every {
        rows(&mut case.c);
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
    let charges = point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let alpha = StringSet::new(reference.n_act, reference.n_alpha).unwrap();
    let beta = StringSet::new(reference.n_act, reference.n_beta).unwrap();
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
            reference,
            alpha,
            beta,
        },
        eri: Slot::new(),
        third: Slot::new(),
        every: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS);
    if every {
        dag.add(EveryS);
    } else {
        dag.add(ThirdS);
    }
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_action_is_the_fixtures_difference() {
    let plan = run(false);
    let s = &plan.bus().shared;
    let got = &plan.output(ThirdS).got;
    assert_eq!(
        got.len(),
        (s.reference.cases.iter())
            .map(|c| c.weights.len())
            .sum::<usize>(),
        "every root ran"
    );
    for (case, root, got) in got {
        let case = &s.reference.cases[*case];
        let want = &case.roots[*root];
        let largest = want.third.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let off = (got.third.iter())
            .zip(&want.third)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let asymmetry = (0..81).fold(0.0_f64, |l, at| {
            l.max((got.third[at] - got.third[at / 9 + 9 * (at % 9)]).abs())
        });
        let random_off = (got.random - want.third_random).abs();
        println!(
            "{} root {root}: {:.3} s; Λᵀ T Λ off `third` by {off:.2e} of max {largest:.3e}, \
             asymmetry {asymmetry:.1e}; u₀ᵀ T u₁ {:.10} against {:.10}, off by {random_off:.2e} \
             (bar {BAR:.0e})",
            case.name, got.seconds, got.random, want.third_random
        );
        assert!(
            off <= BAR,
            "{} root {root}: Λᵀ T Λ off by {off:e}",
            case.name
        );
        assert!(
            random_off <= BAR,
            "{} root {root}: u₀ᵀ T u₁ off by {random_off:e}",
            case.name
        );
    }
}

/// The Every runs' results: each equal-pair case's Uᵀ T U at `x + 3 y`,
/// and at [`ALL_ROTATE`] Unequal's and Every's sizes and T(·, λ^x, z).
struct Every {
    third: Vec<Vec<f64>>,
    sizes: (usize, usize),
    same: [Vec<f64>; 2],
    spans: Option<Spans>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    v: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct EveryS;

impl Step<Run> for EveryS {
    const NAME: &'static str = "every";
    type Output = Every;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Every> {
        &bus.every
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let m = s.reference.n_mo;
        let least = EriManager::transform_least(&s.dims, (m, m));
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Every> {
        let r = &s.reference;
        let (n, m) = (s.dims.n_ao, r.n_mo);
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // Every case here is three roots: one layout, carved once.
        let spans = Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            (m, r.n_core, r.n_act),
            3,
        )?;
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let (dim, size) = (ci_dim(s), widest(s));
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Every {
            third: Vec::new(),
            sizes: (0, 0),
            same: [Vec::new(), Vec::new()],
            spans: Some(spans),
            sets: Some(sets),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * 3),
            z: budget.device(0, size),
            v: budget.device(0, 9 * size),
            y: budget.device(0, 9 * size),
            staging: Some(budget.pinned(0, (9 * size).max(n * n).max(n * m))),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the two checks, op by op")]
    fn compute(
        out: &mut Every,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, m) = (s.dims.n_ao, r.n_mo);
        let dim = ci_dim(s);
        let eri = view.read(EriS);
        let (alpha_span, beta_span) = out.sets.take().expect("laid out once");
        let mut alpha = DeviceStringSet::new(lease.device(0, alpha_span), &s.alpha);
        let mut beta = DeviceStringSet::new(lease.device(0, beta_span), &s.beta);
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut alpha, &s.alpha), (&mut beta, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut tenants = (out.spans.take().expect("laid out once")).carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        // Uᵀ T(·, U, z) at every pair's rotation.
        for case in &r.every {
            let size = case.z.len();
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            staging = upload(held, &case.z, &mut out.z, staging)?;
            staging = upload(held, &case.u, &mut out.v, staging)?;
            let mut op = ThirdDerivative::with_rotations(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                (&alpha, &beta),
                (part(&out.roots, 0, dim * 3), &case.weights),
                part(&out.z, 0, size),
                &mut tenants,
                Rotations::Every,
            )?;
            assert_eq!(op.size(), size, "{}: the layout", case.name);
            op.apply(
                held,
                3,
                &part(&out.v, 0, 3 * size),
                &mut part_mut(&mut out.y, 0, 3 * size),
            )?;
            staging = held
                .gpu(0)
                .stream()
                .download(staging, &part(&out.y, 0, 3 * size))?
                .sync()?;
            let mut third = vec![0.0; 9];
            for y in 0..3 {
                for x in 0..3 {
                    third[x + 3 * y] = (0..size)
                        .map(|i| case.u[i + size * x] * staging[i + size * y])
                        .sum();
                }
            }
            out.third.push(third);
        }
        // Every against Unequal where every pair rotates already.
        let case = &r.cases[ALL_ROTATE];
        let size = case.lambda.len() / 9;
        staging = upload(held, &case.c, &mut out.c, staging)?;
        staging = upload(held, &case.ci, &mut out.roots, staging)?;
        staging = upload(held, &case.roots[0].z, &mut out.z, staging)?;
        staging = upload(held, &case.lambda, &mut out.v, staging)?;
        let mut sizes = [0; 2];
        for (k, rotations) in [Rotations::Unequal, Rotations::Every]
            .into_iter()
            .enumerate()
        {
            let mut op = ThirdDerivative::with_rotations(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                (&alpha, &beta),
                (part(&out.roots, 0, dim * 3), &case.weights),
                part(&out.z, 0, size),
                &mut tenants,
                rotations,
            )?;
            sizes[k] = op.size();
            op.apply(
                held,
                9,
                &part(&out.v, 0, 9 * size),
                &mut part_mut(&mut out.y, 0, 9 * size),
            )?;
            staging = held
                .gpu(0)
                .stream()
                .download(staging, &part(&out.y, 0, 9 * size))?
                .sync()?;
            out.same[k] = staging[..9 * size].to_vec();
        }
        out.sizes = (sizes[0], sizes[1]);
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// Every pair's rotation, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_pairs_rotation_is_the_fixtures_difference() {
    let plan = run(true);
    let s = &plan.bus().shared;
    let got = plan.output(EveryS);
    assert_eq!(got.third.len(), s.reference.every.len(), "every case ran");
    for (case, third) in s.reference.every.iter().zip(&got.third) {
        let largest = case.third.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let off = (third.iter())
            .zip(&case.third)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "{}: Uᵀ T U at every pair off `third_every` by {off:.2e} of max {largest:.3e} \
             (bar {BAR:.0e})",
            case.name
        );
        assert!(largest > 0.0 && off <= BAR, "{}: off by {off:e}", case.name);
    }
    let name = &s.reference.cases[ALL_ROTATE].name;
    assert_eq!(got.sizes.0, got.sizes.1, "{name}: one layout");
    let [unequal, every] = &got.same;
    let gap = (unequal.iter())
        .zip(every)
        .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    let largest = unequal.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!("{name}: Every against Unequal {gap:.1e} of max {largest:.3e} (bar {SAME_BAR:.0e})");
    assert!(largest > 0.0 && gap <= SAME_BAR, "{name}: off by {gap:e}");
}
