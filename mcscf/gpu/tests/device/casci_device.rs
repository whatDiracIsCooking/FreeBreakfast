//! `fb_mcscf::casci` (tier 4): each case of `tests/data/casci.json`
//! (`tools/emit/casci_reference.py`: PySCF's density-fitted CASCI over its
//! own DF-SCF, the aux set and the geometries of `examples/`, whose copies
//! are `tests/data/water.xyz` and `water_cation.xyz`) at the tree's own
//! converged DF-SCF orbitals, the committed rows of `tests/data/scf.json`
//! (`tests/data/scf_reference.py`), with no SCF in the plan: the manager
//! is built here over the same sets and the metric of
//! `fb-integrals-host`, and a step lays out and runs the CASCI as the
//! `[casci]` step does.
//!
//! **The bars, by analysis, one run** (`docs/casscf.md`, "The bars").
//! Each root's energy: `|E - E_ref| <= 1e-8` hartree. The orbitals are
//! the tree's SCF, converged to `energy_tolerance` 1e-12 and
//! `commutator_tolerance` 1e-10, and a CASCI energy is first order in the
//! orbitals' error, a rotation of about 1e-10 over a gap of a few tenths of
//! a hartree; the fitted integrals agree with PySCF's to about 1e-10
//! (`fb-scf`'s `rohf_device.rs`), and the CI's residual of 1e-12 relative
//! to its largest diagonal, about 1e-10 hartree, enters the energy at
//! second order. Each natural occupation: the same 1e-8, first order in
//! the same orbitals' error and in the CI vector's, the residual over the
//! gap to the next root, above 0.07 hartree in each case. The committed
//! SCF's energy against the reference's at 1e-9, `fb-steps`' DF-RHF bar,
//! and each ⟨S²⟩ at the solver's own 1e-6.
//!
//! **The staleness guard** (`the_committed_scf_orbitals_are_the_trees_scf`):
//! at every row of `scf.json`, one J/K pass at the committed C builds
//! F^α and F^β, `H + J(D^α + D^β) − K(D^σ)`, with the host's `H = T + V`
//! and S, and holds them to the generator's own checks: a closed shell's
//! `max |F C − S C ε|`, an open shell's Brillouin blocks of `Cᵀ F C`
//! (core-virtual `(F^α + F^β)/2`, core-open `F^β`, open-virtual `F^α`),
//! each under 1e-8: the SCF stopped at a commutator of 1e-10, times about
//! `‖C‖ < 1e2` on each side. A tree whose integrals, normalization or AO
//! order moved fails it, naming the command that writes the arrays again.
//!
//! Every run is well under a second on an RTX 3080.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part, part_mut, split_at_mut, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};
use fb_mcscf::casci;

/// The roots' and the occupations' bar, hartree and electrons.
const BAR: f64 = 1e-8;
/// ⟨S²⟩'s slack, the solver's.
const SPIN_BAR: f64 = 1e-6;
/// The committed SCF's energy against the reference's: `fb-steps`'
/// DF-RHF bar.
const SCF_BAR: f64 = 1e-9;
/// The staleness guard's bar on the SCF's stationarity.
const STATIONARY_BAR: f64 = 1e-8;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The command that writes the committed orbitals again.
const REGENERATE: &str = "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group \
                          tools python mcscf/gpu/tests/data/scf_reference.py";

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

/// A packed lower triangle `n (n + 1) / 2` as the full `n × n`.
fn unpack(n: usize, packed: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = packed[lower_index(p, r)];
            full[p + n * r] = v;
            full[r + n * p] = v;
        }
    }
    full
}

/// `aᵀ b` (`transpose`) or `a b`, all `n × n` column-major.
fn product(n: usize, a: &[f64], b: &[f64], transpose: bool) -> Vec<f64> {
    let at = |i: usize, k: usize| {
        if transpose {
            a[k + n * i]
        } else {
            a[i + n * k]
        }
    };
    (0..n * n)
        .map(|e| {
            let (i, j) = (e % n, e / n);
            (0..n).map(|k| at(i, k) * b[k + n * j]).sum()
        })
        .collect()
}

/// A row of `scf.json`: its molecule, sets, and the committed C and ε.
struct Row {
    molecule: Molecule,
    basis: String,
    aux: String,
    c: Vec<f64>,
    eps: Vec<f64>,
    electrons: (usize, usize),
    energy: f64,
}

/// `scf.json`'s row `name`.
fn row(name: &str) -> Row {
    let row = &json("scf.json")["rows"][name];
    let int = |key: &str| row[key].as_i64().expect("an integer");
    let (charge, multiplicity) = (int("charge") as i32, int("multiplicity") as i32);
    let molecule = match row["xyz"].as_str() {
        Some(xyz) => fb_io::xyz::read_xyz(&data().join(xyz), charge, multiplicity).unwrap(),
        None => {
            let fixture = json("casscf_df.json");
            let case = (fixture["cases"].as_array().expect("cases").iter())
                .find(|c| c["name"] == row["case"])
                .expect("the case");
            let atoms = (case["atoms"].as_array().expect("atoms").iter())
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
            Molecule::new(atoms, charge, multiplicity)
        }
    };
    let n = int("nao") as usize;
    let read = |key: &str, shape: &[usize]| {
        let path = data().join(row[key].as_str().expect("a file"));
        let mut out = vec![0.0; shape.iter().product()];
        fb_io::npy::read_npy_into(&path, shape, &mut out)
            .unwrap_or_else(|e| panic!("{name}: {e}; write it again with {REGENERATE}"));
        out
    };
    Row {
        molecule,
        basis: row["basis"].as_str().expect("a basis").to_owned(),
        aux: row["aux_basis"].as_str().expect("an aux set").to_owned(),
        c: read("c", &[n, n]),
        eps: read("epsilon", &[n]),
        electrons: (int("n_alpha") as usize, int("n_beta") as usize),
        energy: row["scf"]["energy"].as_f64().expect("the energy"),
    }
}

/// A CASCI over a row's orbitals: its space and roots, and C with the
/// core, then the active orbitals, then the rest.
struct Space {
    n_core: usize,
    n_act: usize,
    roots: usize,
    c: Vec<f64>,
    alpha: StringSet,
    beta: StringSet,
    lwork: usize,
    /// The largest order `lwork` covers.
    order: usize,
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    /// The host's core Hamiltonian and overlap, `n × n` column-major.
    h: Vec<f64>,
    s: Vec<f64>,
    e_nuc: f64,
    row: Row,
    space: Option<Space>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    casci: Slot<Casci>,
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
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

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
        // `[eri]` at its defaults, as the run that wrote the orbitals: the
        // Schwarz screen at 1e-12; a pass of the two spins' densities.
        let manager = EriManager::new(
            &s.dims,
            2,
            RING,
            None,
            (1e-12, false, false),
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

/// The guard's buffers and residual, and the CASCI's results.
struct Casci {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    /// G^α then G^β, the pass's.
    g: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    /// The guard's largest residual.
    stationary: f64,
    energies: Vec<f64>,
    spin_squares: Vec<f64>,
    occupations: Vec<f64>,
}

#[derive(Clone, Copy)]
struct CasciS;

/// The CASCI's layouts: the test's device tables, then the body's.
fn layouts(s: &Shared, space: &Space) -> Result<(Layout, Layout, common::Tables, casci::Spans)> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let n = s.dims.n_ao;
    let sets = (&space.alpha, &space.beta);
    let tables = common::Tables::new(&mut device, &s.dims, sets, (n, space.n_act))?;
    let body = casci::Spans::new(
        &mut device,
        &mut pinned,
        &s.dims,
        (&tables.sigmas.0, &space.alpha, &space.beta),
        (n, space.n_core, space.n_act),
        space.roots,
        |order| match order <= space.order {
            true => Ok(space.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        },
    )?;
    Ok((device, pinned, tables, body))
}

/// The guard's largest residual (the module's list) from the pass's
/// `G^α` and `G^β`, `F^σ = H + G^σ`.
fn stationary(s: &Shared, g: &[f64]) -> f64 {
    let (n, r) = (s.dims.n_ao, &s.row);
    let (na, nb) = r.electrons;
    let fock: Vec<f64> = (s.h.iter().chain(&s.h).zip(g))
        .map(|(h, g)| h + g)
        .collect();
    let (fa, fb) = fock.split_at(n * n);
    if na == nb {
        let fc = product(n, fa, &r.c, false);
        let sc = product(n, &s.s, &r.c, false);
        return (0..n * n)
            .map(|at| (fc[at] - sc[at] * r.eps[at / n]).abs())
            .fold(0.0, f64::max);
    }
    let mo = |f: &[f64]| product(n, &r.c, &product(n, f, &r.c, false), true);
    let (fa, fb) = (mo(fa), mo(fb));
    let mut worst = 0.0_f64;
    for j in nb..n {
        for i in 0..j.min(na) {
            let at = i + n * j;
            let g = match (i < nb, j < na) {
                (true, false) => 0.5 * (fa[at] + fb[at]),
                (true, true) => fb[at],
                (false, false) => fa[at],
                (false, true) => continue,
            };
            worst = worst.max(g.abs());
        }
    }
    worst
}

impl Step<Run> for CasciS {
    const NAME: &'static str = "casci";
    type Output = Casci;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Casci> {
        &bus.casci
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let n = s.dims.n_ao;
        let pass = EriManager::jk_least(&s.dims, (None, 1), (2, RING));
        let least = match &s.space {
            Some(space) => {
                let integrals = EriManager::active_space_least(&s.dims, (n, space.n_act), RING);
                (integrals.0.max(pass.0), integrals.1.max(pass.1))
            }
            None => pass,
        };
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Casci> {
        let n = s.dims.n_ao;
        let mut strings = 0;
        if let Some(space) = &s.space {
            let (device, pinned, _, _) = layouts(s, space)?;
            budget.scratch(0, Kind::Device, device.bytes());
            budget.scratch(0, Kind::Pinned, pinned.bytes());
            strings = fb_ci::strings::DeviceStringSet::staging_len(&space.alpha)
                .max(fb_ci::strings::DeviceStringSet::staging_len(&space.beta));
        }
        lock_eri_and_every_gpu(budget);
        Ok(Casci {
            c: budget.device(0, n * n),
            h: budget.device(0, n * n),
            g: budget.device(0, 2 * n * n),
            staging: Some(budget.pinned(0, 2 * n * n)),
            strings: (strings > 0).then(|| budget.pinned(0, strings)),
            stationary: f64::NAN,
            energies: Vec::new(),
            spin_squares: Vec::new(),
            occupations: Vec::new(),
        })
    }

    fn compute(
        out: &mut Casci,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, r) = (s.dims.n_ao, &s.row);
        let (na, nb) = r.electrons;
        let manager = &view.read(EriS).manager;

        // The guard: F^α and F^β of the committed orbitals, one pass.
        let mut staging = out.staging.take().expect("the staging is home");
        staging[..n * n].copy_from_slice(&r.c);
        staging = (held.gpu(0).stream())
            .upload(&mut part_mut(&mut out.c, 0, n * n), staging)?
            .sync()?;
        {
            // Each density is `2 C_σ C_σᵀ`: half its J and K is the spin's.
            let (j, ka, kb) = ([0.5, 0.5], [-0.5, 0.0], [0.0, -0.5]);
            let d = [
                Density::Occupied(part(&out.c, 0, n * na), na),
                Density::Occupied(part(&out.c, 0, n * nb), nb),
            ];
            let (fa, fb) = split_at_mut(&mut out.g, n * n);
            let mut sums = [
                JkSum {
                    j: &j,
                    k: &ka,
                    into: fa,
                },
                JkSum {
                    j: &j,
                    k: &kb,
                    into: fb,
                },
            ];
            manager.build_jk(&s.dims, &s.basis, held, (&d, false), &mut sums)?;
        }
        staging = held.gpu(0).stream().download(staging, &out.g)?.sync()?;
        out.stationary = stationary(s, &staging);

        let Some(space) = &s.space else {
            out.staging = Some(staging);
            return Ok(());
        };
        let (a, roots) = (space.n_act, space.roots);
        staging[..n * n].copy_from_slice(&space.c);
        staging = (held.gpu(0).stream())
            .upload(&mut part_mut(&mut out.c, 0, n * n), staging)?
            .sync()?;
        staging[..n * n].copy_from_slice(&s.h);
        staging = (held.gpu(0).stream())
            .upload(&mut part_mut(&mut out.h, 0, n * n), staging)?
            .sync()?;
        out.staging = Some(staging);
        let (_, _, tables, body) = layouts(s, space)?;
        let mut t = tables.carve(lease, (&space.alpha, &space.beta));
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &space.alpha), (&mut t.sets.1, &space.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let mut body = body.carve(lease);
        let (mut rdm1, mut occupations) = (vec![0.0; roots * a * a], vec![0.0; roots * a]);
        let (_, solved) = body.solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * n), s.e_nuc),
            &mut t.sigma,
            (&t.sets.0, &t.sets.1),
            (&mut rdm1, &mut occupations),
        )?;
        out.energies = solved.energies;
        out.spin_squares = solved.spin_squares;
        out.occupations = occupations;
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

/// `case`'s space over `row`'s orbitals: `ncas` and `nelecas`, and its
/// `active` indices (0-based) put in place as PySCF's `sort_mo` does, the
/// core the lowest of the rest; else the frontier orbitals.
fn space(case: &serde_json::Value, row: &Row, n: usize) -> Space {
    let int = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (n_act, nelecas, roots) = (int("ncas"), int("nelecas"), int("nroots"));
    let (na, nb) = row.electrons;
    let n_core = (na + nb - nelecas) / 2;
    let active: Vec<usize> = match case["active"].as_array() {
        Some(list) => list.iter().map(|i| i.as_u64().unwrap() as usize).collect(),
        None => (n_core..n_core + n_act).collect(),
    };
    let rest = (0..n).filter(|k| !active.contains(k));
    let core: Vec<usize> = rest.clone().take(n_core).collect();
    let order = core.iter().chain(&active).copied().chain(rest.skip(n_core));
    let c = order
        .flat_map(|k| row.c[k * n..(k + 1) * n].iter().copied())
        .collect();
    let alpha = StringSet::new(n_act, na - n_core).unwrap();
    let beta = StringSet::new(n_act, nb - n_core).unwrap();
    let order = (alpha.count() * beta.count())
        .max(n_act.pow(3))
        .max(2 * n_act * n_act);
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap()
    };
    Space {
        n_core,
        n_act,
        roots,
        c,
        alpha,
        beta,
        lwork,
        order,
    }
}

/// The plan over `scf.json`'s row `name` on gpu0, with `case`'s CASCI
/// when given, budgeted and run.
fn run(name: &str, case: Option<&serde_json::Value>) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let row = row(name);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&row.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(&row.basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis(&row.aux).unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let metric = unpack(q, &fb_integrals_host::df_metric::metric(&aux));
    let charges = fb_integrals_host::v_potential_en::point_charges(&row.molecule);
    let t = fb_integrals_host::t_kinetic::kinetic(&basis);
    let v = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let h = unpack(n, &t.iter().zip(&v).map(|(t, v)| t + v).collect::<Vec<_>>());
    let s = unpack(n, &fb_integrals_host::s_overlap::overlap(&basis));
    let e_nuc = nuclear_repulsion_energy(&row.molecule);
    let space = case.map(|case| space(case, &row, n));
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
            s,
            e_nuc,
            row,
            space,
        },
        eri: Slot::new(),
        casci: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(CasciS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The guard's verdict on `plan`'s row `name`.
fn guard(name: &str, plan: &Plan<Run>) {
    let worst = plan.output(CasciS).stationary;
    println!("{name}: the SCF's stationarity {worst:.3e} at the committed orbitals");
    assert!(
        worst <= STATIONARY_BAR,
        "{name}: the committed orbitals are stale against the tree: {worst:e} over \
         {STATIONARY_BAR:e}; write them again with {REGENERATE}"
    );
}

/// Every row of `scf.json` is the tree's converged SCF in the tree's own
/// integrals (the module's guard).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_committed_scf_orbitals_are_the_trees_scf() {
    let rows = json("scf.json")["rows"].as_object().expect("rows").clone();
    for name in rows.keys() {
        guard(name, &run(name, None));
    }
}

/// `casci.json`'s cases' rows of `scf.json`, by the case's name.
const ROWS: [(&str, &str); 2] = [
    ("h2o_ccpvdz", "water_ccpvdz"),
    ("h2o_cation_ccpvdz", "water_cation_ccpvdz"),
];

/// Each case's roots, their ⟨S²⟩ and natural occupations, and its SCF's
/// energy, at the bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_are_pyscfs_density_fitted_casci() {
    let reference = json("casci.json");
    let cases = reference["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), ROWS.len(), "a row a case");
    for case in cases {
        let name = case["name"].as_str().expect("a name");
        let row = ROWS.iter().find(|(c, _)| *c == name).expect("the row").1;
        let plan = run(row, Some(case));
        let (r, out) = (&plan.bus().shared, plan.output(CasciS));
        let scf_miss = (r.row.energy - case["scf_energy"].as_f64().unwrap()).abs();
        let roots = case["roots"].as_array().expect("roots");
        assert_eq!(out.energies.len(), roots.len(), "{name}: the roots");
        let a = r.space.as_ref().expect("the space").n_act;
        let (mut miss, mut occupation_miss) = (0.0_f64, 0.0_f64);
        for (k, root) in roots.iter().enumerate() {
            miss = miss.max((out.energies[k] - root["energy"].as_f64().unwrap()).abs());
            let want = floats(&root["natural_occupations"]);
            for (got, want) in out.occupations[k * a..(k + 1) * a].iter().zip(&want) {
                occupation_miss = occupation_miss.max((got - want).abs());
            }
            let s2 = root["spin_square"].as_f64().unwrap();
            assert!(
                (out.spin_squares[k] - s2).abs() <= SPIN_BAR,
                "{name}: root {k}'s <S^2> {} against {s2}",
                out.spin_squares[k]
            );
        }
        println!(
            "{name}: SCF |dE| = {scf_miss:.1e}; roots {:?}, max |dE| = {miss:.1e}; max |dn| = \
             {occupation_miss:.1e}",
            out.energies
        );
        assert!(scf_miss <= SCF_BAR, "{name}: the SCF's |dE| = {scf_miss:e}");
        assert!(miss <= BAR, "{name}: max |dE| = {miss:e} over {BAR:e}");
        assert!(
            occupation_miss <= BAR,
            "{name}: max |dn| = {occupation_miss:e} over {BAR:e}"
        );
    }
}
