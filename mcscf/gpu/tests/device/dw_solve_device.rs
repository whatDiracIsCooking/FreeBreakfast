//! `fb_mcscf::solve` with dynamic weights (tier 4, `docs/casscf.md`,
//! "Dynamic weights"): H₂CO CAS(4,3), the two lowest singlets, cc-pVDZ
//! over the tree's cc-pVDZ-JKFIT, from `casscf_df.json`'s
//! `h2co_ccpvdz_sa2` start (`casscf_start.json`), at β = 3 and 10 Eh⁻¹,
//! against `dw_casscf.json` (`tools/emit/dw_casscf_reference.py`: PySCF's
//! fixed-weight DF state average in an outer loop that resets the weights
//! from its roots, the same fixed point by other code). The plan is
//! `solve_device.rs`'s: a step that builds the manager's B, and a step
//! that runs the loop.
//!
//! - **Each root's energy at 1e-8 hartree**, the loop's bar
//!   (`docs/casscf.md`, "The bars"): first order in the orbitals' error,
//!   so the solve runs at `conv_tol_grad` 1e-9, as `solve_device.rs`'s.
//! - **The weights at 1e-6**: a weight moves by at most β times a root
//!   energy's error, 1e-7 at β = 10, with a decade over it.
//! - **The final weights the weight function of the final energies at
//!   1e-8**, the loop's convergence condition's own bound.
//! - **The weighted energy the weights' sum of the roots'** at 1e-10.
//!
//! And CH₂'s triplet CAS(4,4) over two core orbitals at β = 3 Eh⁻¹, from
//! the tree's DF-ROHF (`scf.json`'s row), against `casscf_open_shell.json`
//! (`tools/emit/casscf_reference.py --open-shell`, the same outer loop), at
//! the same bars, each root's ⟨S²⟩ at S(S+1) within the CI's 1e-6 (#3288).
//!
//! The macro iterations, the products and the passes are printed beside
//! the fixed-weight case's at equal weights, not gated. The H₂CO case is
//! a slow one, which returns at once under `FREE_BREAKFAST_FAST_TESTS`
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::solve::{Options, Solution, Spans};

/// Each root's energy against the reference, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The weights against the reference's.
const WEIGHTS_BAR: f64 = 1e-6;
/// The final weights against the function of the final energies.
const FUNCTION_BAR: f64 = 1e-8;
/// The weighted energy against the weights' sum of the roots'.
const SUM_BAR: f64 = 1e-10;
/// The loop's convergence: at 1e-9 a root's energy is good to ~1e-8.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The H₂CO case, and every case's roots.
const CASE: &str = "h2co_ccpvdz_sa2";
const ROOTS: usize = 2;
/// The open-shell case (#3288): CH₂'s triplet CAS(4,4), two roots.
const OPEN_SHELL: &str = "ch2_ccpvdz_rohf_sa2_dw";
/// ⟨S²⟩ against S(S+1): the CI's own slack.
const SPIN_BAR: f64 = 1e-6;

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The case's molecule, basis and committed start.
struct Case {
    molecule: Molecule,
    basis: String,
    c: Vec<f64>,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    electrons: (usize, usize),
}

/// The case `name`: `casscf_df.json`'s H₂CO from its `casscf_start.json`
/// start, or an open-shell one of `casscf_open_shell.json` from the
/// tree's DF-ROHF, its `scf.json` row.
fn case(name: &str) -> Case {
    let find = |file: &str| {
        (json(file)["cases"].as_array().expect("cases").iter())
            .find(|c| c["name"] == name)
            .cloned()
    };
    let open_shell = find("casscf_open_shell.json");
    let entry = &open_shell
        .clone()
        .or_else(|| find("casscf_df.json"))
        .expect("the case");
    assert_eq!(entry["aux_basis"]["name"], "cc-pVDZ-JKFIT");
    let atoms = (entry["atoms"].as_array().expect("atoms").iter())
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
    let size = |of: &serde_json::Value, key: &str| of[key].as_u64().expect("a size") as usize;
    let (start, n_mo, nelec) = match open_shell {
        Some(_) => {
            let row = entry["scf_row"].as_str().expect("a row");
            let start = json("scf.json")["rows"][row].clone();
            let n_mo = size(&start, "nao");
            (start, n_mo, floats(&entry["nelec"]))
        }
        None => {
            let start = json("casscf_start.json")["cases"][name].clone();
            let (n_mo, nelec) = (size(&start, "nmo"), floats(&start["nelec"]));
            (start, n_mo, nelec)
        }
    };
    let c = fb_io::npy::read_npy(&data().join(start["c"].as_str().expect("a file")))
        .expect("the orbitals")
        .data;
    let integer = |key: &str| entry[key].as_i64().unwrap_or(0) as i32;
    Case {
        molecule: Molecule::new(atoms, integer("charge"), integer("multiplicity").max(1)),
        basis: entry["basis"].as_str().expect("a basis").to_owned(),
        c,
        n_mo,
        n_core: size(entry, "ncore"),
        n_act: size(entry, "ncas"),
        electrons: (nelec[0] as usize, nelec[1] as usize),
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
    case: Case,
    alpha: StringSet,
    beta: StringSet,
    /// syevd's work at the loop's and the canonical orders, queried on
    /// gpu0 before the plan.
    lwork: usize,
    /// The weights, fixed (empty for equal ones) or dynamic.
    weights: Vec<f64>,
    dynamic: Option<DynamicWeights>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    solve: Slot<SolveOutput>,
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

/// The solve's buffers on gpu0, its scratch's layout, and its solution.
struct SolveOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    spans: Option<Spans>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    solution: Option<Solution>,
    seconds: f64,
}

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

#[derive(Clone, Copy)]
struct SolveS;

impl Step<Run> for SolveS {
    const NAME: &'static str = "solve";
    type Output = SolveOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<SolveOutput> {
        &bus.solve
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.case;
        let integrals = EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(r.n_core + r.n_act), 1), (2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<SolveOutput> {
        let n = s.dims.n_ao;
        let r = &s.case;
        let (m, a) = (r.n_mo, r.n_act);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        let dim = sigma.dim(CiLayout::Full);
        let spans = Spans::new(
            &mut device,
            &mut pinned,
            &s.dims,
            (sigma, &s.alpha, &s.beta),
            (m, r.n_core, a),
            ROOTS,
            // The loop's order or a canonical space's, under it: `lwork`
            // is the largest over them.
            |order| match order <= m {
                true => Ok(s.lwork),
                false => Err(Error::config(format!("no syevd at order {order}"))),
            },
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(SolveOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            vectors: budget.device(0, dim * ROOTS),
            staging: Some(budget.pinned(0, (n * m).max(n * n))),
            strings_staging: Some(budget.pinned(0, strings)),
            spans: Some(spans),
            solution: None,
            seconds: 0.0,
            tables: Some(tables),
        })
    }

    fn compute(
        out: &mut SolveOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.case;
        let n = s.dims.n_ao;
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &r.c, &mut out.c, staging)?;
        out.staging = Some(staging);

        let mut tenants = out.spans.take().expect("the layout is home").carve(lease);
        let options = Options {
            conv_tol_grad: CONV_TOL_GRAD,
            dynamic_weights: s.dynamic,
            ..Options::default()
        };
        let started = Instant::now();
        let solution = tenants.solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), s.e_nuc),
            (&mut t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&s.weights, &options),
            None,
            (&mut out.c, &mut out.vectors),
        )?;
        out.seconds = started.elapsed().as_secs_f64();
        out.solution = Some(solution);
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

/// The plan of the case `name` on gpu0 at `dynamic` weights, budgeted and
/// run.
fn run(name: &str, weights: &[f64], dynamic: Option<DynamicWeights>) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let case = case(name);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&case.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(&case.basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(n * case.n_mo, case.c.len(), "C is n_ao × n_mo");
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
    let charges = fb_integrals_host::v_potential_en::point_charges(&case.molecule);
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
    let e_nuc = nuclear_repulsion_energy(&case.molecule);
    let alpha = StringSet::new(case.n_act, case.electrons.0).unwrap();
    let beta = StringSet::new(case.n_act, case.electrons.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        // The loop's order, and the canonical core's and virtuals'.
        let virtuals = case.n_mo - case.n_core - case.n_act;
        let orders = [case.n_mo, case.n_core, virtuals].into_iter();
        let orders = orders.filter(|&k| k > 0);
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
            case,
            alpha,
            beta,
            lwork,
            weights: weights.to_vec(),
            dynamic,
        },
        eri: Slot::new(),
        solve: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(SolveS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The solve of `case` at `dynamic` weights, its record printed as the
/// table's row under `name`.
fn solved(case: &str, name: &str, weights: &[f64], dynamic: Option<DynamicWeights>) -> Solution {
    let plan = run(case, weights, dynamic);
    let out = plan.output(SolveS);
    let sol = out.solution.clone().expect("the solution");
    let products: usize = sol.iterations.iter().map(|i| i.hessian_products).sum();
    let passes: usize = sol.iterations.iter().map(|i| i.jk_passes).sum();
    println!(
        "{name}: {} macro iterations, {products} Hessian products, {passes} J/K passes, {:.2} s",
        sol.iterations.len(),
        out.seconds
    );
    for (k, it) in sol.iterations.iter().enumerate() {
        println!(
            "{name}   {:2} E {:.12} dE {:+.3e} |g| {:.3e} dw {:.1e} radius {:.3e} ci {:3} \
             micro {:2} Hx {:3} jk {:3}{}",
            k + 1,
            it.energy,
            it.energy_change,
            it.gradient_norm,
            it.weights_change,
            it.trust_radius,
            it.ci_iterations,
            it.micro_iterations,
            it.hessian_products,
            it.jk_passes,
            if it.accepted { "" } else { " rejected" }
        );
    }
    let weighted: f64 = (sol.weights.iter().zip(&sol.roots.energies))
        .map(|(w, e)| w * e)
        .sum();
    assert!(
        (weighted - sol.energy).abs() <= SUM_BAR,
        "{name}: the weighted sum"
    );
    assert!(sol.gradient_norm < CONV_TOL_GRAD, "{name}: |g|");
    sol
}

/// A dynamically weighted solve against its reference's `energies` and
/// `weights`, and its weights against the function of its own energies.
fn check(
    name: &str,
    sol: &Solution,
    dynamic: DynamicWeights,
    (energies, weights): (&[f64], &[f64]),
) {
    for (root, (e, want)) in sol.roots.energies.iter().zip(energies).enumerate() {
        let off = (e - want).abs();
        println!("{name} root {root}: E {e:.12} against {want:.12}, off {off:.2e}");
        assert!(off <= ENERGY_BAR, "{name} root {root} is off by {off:e}");
    }
    let function = dynamic.weights(&sol.roots.energies);
    for (root, ((w, want), f)) in sol.weights.iter().zip(weights).zip(&function).enumerate() {
        let (off, from) = ((w - want).abs(), (w - f).abs());
        println!(
            "{name} root {root}: w {w:.12} against {want:.12}, off {off:.2e}; the function's \
             off {from:.2e}"
        );
        assert!(
            off <= WEIGHTS_BAR,
            "{name} root {root}'s weight is off by {off:e}"
        );
        assert!(
            from <= FUNCTION_BAR,
            "{name} root {root}'s weight is off its energies' by {from:e}"
        );
    }
}

/// Both βs against the reference (the module's list), beside the
/// fixed-weight case at equal weights, printed. Slow: H₂CO in cc-pVDZ,
/// three solves.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_dynamic_weights_reach_the_reference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    solved(CASE, "fixed [0.5, 0.5]", &[], None);
    let reference = json("dw_casscf.json");
    assert_eq!(reference["case"], CASE);
    for entry in reference["cases"].as_array().expect("cases") {
        let beta = entry["beta"].as_f64().expect("beta");
        let name = format!("beta {beta}");
        let dynamic = DynamicWeights::new(beta).unwrap();
        let sol = solved(CASE, &name, &[], Some(dynamic));
        let (energies, weights) = (floats(&entry["energies"]), floats(&entry["weights"]));
        check(&name, &sol, dynamic, (&energies, &weights));
    }
}

/// The open-shell case of `casscf_open_shell.json` (#3288): CH₂'s triplet
/// CAS(4,4) over two core orbitals, cc-pVDZ, from the tree's DF-ROHF, two
/// triplets at its β (3 Eh⁻¹), against PySCF's fixed-weight state average
/// at the converged weights (the module's list), and each root's ⟨S²⟩ at
/// S(S+1) within the CI's 1e-6. A fast case: one solve, under half a
/// second on an RTX A6000.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_open_shell_triplet_under_dynamic_weights_reaches_the_reference() {
    let reference = json("casscf_open_shell.json");
    let entry = (reference["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == OPEN_SHELL)
        .expect("the case");
    let beta = entry["beta"].as_f64().expect("beta");
    let dynamic = DynamicWeights::new(beta).unwrap();
    let sol = solved(OPEN_SHELL, OPEN_SHELL, &[], Some(dynamic));
    let energies = floats(&entry["casscf"]["energies"]);
    check(
        OPEN_SHELL,
        &sol,
        dynamic,
        (&energies, &floats(&entry["weights"])),
    );
    let two_s = (entry["multiplicity"].as_i64().expect("a multiplicity") - 1) as f64;
    let target = 0.25 * two_s * (two_s + 2.0);
    for (root, s2) in sol.roots.spin_squares.iter().enumerate() {
        println!("{OPEN_SHELL} root {root}: <S^2> {s2:.12}");
        assert!(
            (s2 - target).abs() <= SPIN_BAR,
            "{OPEN_SHELL} root {root}: <S^2> {s2}"
        );
    }
}
