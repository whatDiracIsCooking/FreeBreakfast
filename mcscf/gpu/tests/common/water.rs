//! The NEVPT2 Lagrangian's test point, shared by its tests (#3326, #3507,
//! #3508, #3329): `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,4), 3 core and 17 virtual orbitals, at its converged one-root
//! CASSCF's orbitals with the correlated core (orbitals 1 and 2) and the
//! virtuals each mixed by a fixed random rotation ([`MIXED_SEEDS`], as
//! `nevpt2_adjoint_device.rs`'s). The mixings are redundant rotations, so
//! the CASSCF stays converged, but SC and PC are not invariant to them, so
//! z^c and A's inactive blocks are not zero there. [`Cas::run`] then
//! canonicalizes the core and the virtuals over f = F^I + F^A at the root's
//! γ (`fb_mcscf::canonical`), as the step's orbitals are
//! (`docs/nevpt2_gradient.md`, "The inactive multipliers z^c"): z^c's
//! division is stationarity only where f is diagonal over each inactive
//! space, so the Lagrangian, its gate and its stationarity hold there and
//! not at the mixed orbitals.
//!
//! The plan is two steps over the bus [`Run`]: [`EriS`] builds the
//! manager's B, and the test's own probe, whose body [`Cas::run`] takes to
//! the point: the integrals in the MO basis on the host (B read back whole
//! by `EriManager::b_whole`) and up, the active space by the manager, the
//! CASCI's lowest root by `fb_ci`'s solver over it (the CASSCF's root at
//! its orbitals), its RDMs, the Fock by `fock::build`, the canonical
//! orbitals and the integrals again at them, the orbital gradient, H and H̃ at them (`zvector_device.rs`'s and
//! `lagrangian_device.rs`'s construction) with the response at
//! `response_tolerance_for(TOLERANCE)`, handed to the test's closure as a
//! [`Point`].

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
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::solver::Solver as CiSolver;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, pair_columns};
use fb_mcscf::canonical;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::response_tolerance_for;
use fb_recipes::einsum::{Block, permute};

use super::{Carved, Tables, fd};

/// The seeds of the correlated core's and the virtuals' rotations.
pub const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The active electrons of each spin.
pub const ELECTRONS: (usize, usize) = (2, 2);
/// The CASCI's relative residual and its iterations.
const CI_TOLERANCE: f64 = 1e-12;
const CI_ITERATIONS: usize = 200;
/// `[casscf] response_tolerance`'s default, H̃'s response built for it.
pub const TOLERANCE: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The case's molecule, sizes, mixed orbitals (column-major, `n_ao ×
/// n_mo`), AO core Hamiltonian (`n_ao²`) and nuclear repulsion.
pub struct Water {
    pub molecule: Molecule,
    pub n_mo: usize,
    pub n_core: usize,
    pub n_act: usize,
    pub c: Vec<f64>,
    pub h: Vec<f64>,
    pub e_nuc: f64,
}

/// A random orthogonal `n × n` matrix, row-major: `seed`'s rows by
/// Gram–Schmidt.
pub fn rotation(seed: u64, n: usize) -> Vec<f64> {
    let mut u = fd::direction(seed, n * n);
    for i in 0..n {
        for j in 0..i {
            let dot: f64 = (0..n).map(|k| u[i * n + k] * u[j * n + k]).sum();
            for k in 0..n {
                u[i * n + k] -= dot * u[j * n + k];
            }
        }
        let norm = (0..n).map(|k| u[i * n + k].powi(2)).sum::<f64>().sqrt();
        for k in 0..n {
            u[i * n + k] /= norm;
        }
    }
    u
}

/// `c`'s columns `[p0, p0 + len)` replaced by `u` (row-major `len²`)
/// times them.
fn mix(c: &mut [f64], n: usize, p0: usize, u: &[f64], len: usize) {
    let old = c[n * p0..n * (p0 + len)].to_vec();
    for i in 0..len {
        for mu in 0..n {
            c[mu + n * (p0 + i)] = (0..len).map(|k| u[i * len + k] * old[mu + n * k]).sum();
        }
    }
}

impl Water {
    /// The point, read from `casscf_fock.json` and mixed.
    pub fn load() -> Water {
        let doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(data().join("casscf_fock.json")).expect("casscf_fock.json"),
        )
        .expect("casscf_fock.json");
        let atoms = doc["atoms"]
            .as_array()
            .expect("atoms")
            .iter()
            .map(|a| {
                let at: Vec<f64> = a["coord"]
                    .as_array()
                    .expect("a coordinate")
                    .iter()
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
        let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
        let npy = |file: &str| {
            fb_io::npy::read_npy(&data().join(file))
                .expect("a committed array")
                .data
        };
        let (n_mo, n_core, n_act) = (size("nmo"), size("ncore"), size("ncas"));
        let n_ao = size("nao");
        let mut c = npy(doc["points"]["converged"]["c"].as_str().expect("a file"));
        let n_virt = n_mo - n_core - n_act;
        mix(
            &mut c,
            n_ao,
            1,
            &rotation(MIXED_SEEDS[0], n_core - 1),
            n_core - 1,
        );
        let v0 = n_core + n_act;
        mix(&mut c, n_ao, v0, &rotation(MIXED_SEEDS[1], n_virt), n_virt);
        Water {
            molecule: Molecule::new(atoms, 0, 1),
            n_mo,
            n_core,
            n_act,
            c,
            h: npy(doc["h"].as_str().expect("a file")),
            e_nuc: doc["e_nuc"].as_f64().expect("e_nuc"),
        }
    }
}

/// What every step reads: the bases, the manager's dimensions and metric,
/// the point, the strings, syevd's work, and the test's own `extra`.
pub struct Shared<E> {
    pub basis: BasisSet,
    pub aux: BasisSet,
    pub dims: EriDims,
    /// The metric (P|Q), square, column-major.
    pub metric: Vec<f64>,
    pub water: Water,
    pub alpha: StringSet,
    pub beta: StringSet,
    /// syevd's work at every order to [`Shared::order`].
    pub lwork: usize,
    /// The largest order `lwork` covers: the CI's, PC's and H̃'s.
    pub order: usize,
    pub extra: E,
}

impl<E> Shared<E> {
    /// The CI's dimension in the full layout.
    pub fn dim(&self) -> usize {
        self.alpha.count() * self.beta.count()
    }

    /// The functional's shape, all-electron.
    pub fn functional(&self) -> Functional {
        let w = &self.water;
        Functional {
            counts: Counts {
                aux: self.dims.n_aux,
                core: w.n_core,
                act: w.n_act,
                virt: w.n_mo - w.n_core - w.n_act,
            },
            frozen: 0,
            electrons: ELECTRONS.0 + ELECTRONS.1,
        }
    }

    /// The packed pairs' count.
    pub fn count(&self) -> usize {
        let w = &self.water;
        Pairs::new(w.n_mo, w.n_core, w.n_act)
            .expect("the water's pairs")
            .count()
    }

    /// syevd's work as a solver takes it, to [`Shared::order`].
    pub fn lwork(&self, order: usize) -> Result<usize> {
        match order <= self.order {
            true => Ok(self.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        }
    }
}

/// The bus: the manager's step and the test's probe, whose output is `P`.
pub struct Run<P, E> {
    ledger: Ledger,
    locks: Locks,
    pub shared: Shared<E>,
    eri: Slot<Eri>,
    pub probe: Slot<P>,
}

impl<P: Send + Sync + 'static, E: Send + Sync + 'static> Bus for Run<P, E> {
    type Shared = Shared<E>;
    fn shared(&self) -> &Shared<E> {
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
pub struct Eri {
    pub manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
pub fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The step that builds the manager's B.
#[derive(Clone, Copy)]
pub struct EriS;

impl<P: Send + Sync + 'static, E: Send + Sync + 'static> Step<Run<P, E>> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run<P, E>) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared<E>) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared<E>, budget: &Budget<'_>) -> Result<Eri> {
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
        view: &View<'_, Run<P, E>, Self>,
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
        _: &mut Eri,
        _: &View<'_, Run<P, E>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", <Self as Step<Run<P, E>>>::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run<P, E>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan over the water with `extra`, the test's `probe` after
/// [`EriS`], budgeted and run on gpu0.
pub fn run<P, E, S>(probe: S, extra: E) -> Plan<Run<P, E>>
where
    P: Send + Sync + 'static,
    E: Send + Sync + 'static,
    S: Step<Run<P, E>, Output = P>,
{
    fb_core_gpu::check_library().unwrap();
    let water = Water::load();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&water.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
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
    let alpha = StringSet::new(water.n_act, ELECTRONS.0).unwrap();
    let beta = StringSet::new(water.n_act, ELECTRONS.1).unwrap();
    let a = water.n_act;
    let order = (alpha.count() * beta.count())
        .max(a.pow(3))
        .max(2 * a * a)
        .max(water.n_mo);
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap()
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
            water,
            alpha,
            beta,
            lwork,
            order,
            extra,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// B over the orbitals `c` (`n_ao × m`) on the host from B's packed rows
/// `b`, `[p][q][Q]`.
pub fn host_b_mo(dims: &EriDims, basis: &BasisSet, b: &[f64], c: &[f64], m: usize) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize)
    });
    let mut bmo = vec![0.0; q * m * m];
    let mut square = vec![0.0; n * n];
    let mut half = vec![0.0; n * m];
    for row in 0..q {
        for (&(mu, nu), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
            square[mu + n * nu] = x;
            square[nu + n * mu] = x;
        }
        for p in 0..m {
            for mu in 0..n {
                half[mu + n * p] = (0..n).map(|nu| square[mu + n * nu] * c[nu + n * p]).sum();
            }
        }
        for p in 0..m {
            for qq in 0..m {
                bmo[(p * m + qq) * q + row] =
                    (0..n).map(|mu| c[mu + n * p] * half[mu + n * qq]).sum();
            }
        }
    }
    bmo
}

/// `Cᵀ h C` over the orbitals `c` (`n × m`), `h` `n²`, `[p][q]`.
pub fn host_h_mo(n: usize, h: &[f64], c: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..m {
            out[p * m + qq] = (0..n)
                .map(|mu| {
                    c[mu + n * p]
                        * (0..n)
                            .map(|nu| h[mu + n * nu] * c[nu + n * qq])
                            .sum::<f64>()
                })
                .sum();
        }
    }
    out
}

/// The head `len` of `from` down through `end`, and the end back.
fn read(
    held: &mut Held<'_>,
    from: &impl DeviceSlice<f64>,
    len: usize,
    end: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let end = held
        .gpu(0)
        .stream()
        .download(end, &part(from, 0, len))?
        .sync()?;
    Ok((end[..len].to_vec(), end))
}

/// The point's buffers on gpu0 and the tenants it carves: the
/// probe's `mem_budget` makes it ([`Cas::new`]) and its body runs it
/// ([`Cas::run`]).
pub struct Cas {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    /// f = F^I + F^A, R and the canonicalization's scratch and flags.
    fsum: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
    canonical: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    staging_info: Option<PinnedBuf<i32>>,
    /// The host end of every read, the point's own and the test's.
    pub staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    layouts: Option<(Tables, CiSolver, Response, SigmaSpans)>,
}

/// The point [`Cas::run`] hands the test: on gpu0 the canonical orbitals C
/// (`n_ao × n_mo`), h and B over every orbital (`[p][q]` and
/// `[p][q][Q]`) and the AO core Hamiltonian, the root, unit, and its strings; the root's energy (E_core
/// included), the CASSCF's orbital gradient and H's diagonal over the
/// packed pairs on the host; H̃ at the root's RDMs; a spare sigma over the
/// strings, the test's own; the integrals on the host; and the staging.
pub struct Point<'p, 'a, 't> {
    pub c: Part<'p, f64>,
    pub h_mo: Part<'p, f64>,
    pub b_mo: Part<'p, f64>,
    /// The core Hamiltonian in the AO basis, `n_ao²`, on gpu0.
    pub h_ao: Part<'p, f64>,
    pub vector: Part<'p, f64>,
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub diagonal: Vec<f64>,
    pub relaxed: &'p mut RelaxedHessian<'a, 't>,
    pub spare: &'p mut Sigma<'a>,
    pub host_h: &'p [f64],
    pub host_b: &'p [f64],
    /// The canonical C on the host, `n_ao × n_mo` column-major.
    pub host_c: &'p [f64],
    pub staging: &'p mut Option<PinnedBuf<f64>>,
}

impl Cas {
    /// The point's tenants after what `device` and `pinned` already hold,
    /// and its buffers from `budget`. The caller declares the layouts'
    /// bytes after its own.
    pub fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        (device, pinned): (&mut Layout, &mut Layout),
    ) -> Result<Cas> {
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let ci = CiSolver::new(device, pinned, &sizing, (&s.alpha, &s.beta), 1, |o| {
            s.lwork(o)
        })?;
        let response = Response::new(
            device,
            pinned,
            &sizing,
            (&s.alpha, &s.beta),
            (m, nc, a),
            (1, 1),
        );
        let spare = SigmaSpans::new(device, &s.alpha, &s.beta)?;
        let tables = Tables::new(device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        let staging = [
            n * m,
            n * n,
            m * m * q,
            host_len(m, nc, a),
            sizing.staging_len(),
            dim,
            count,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(Cas {
            c: dev(n * m),
            h: dev(n * n),
            h_mo: dev(m * m),
            b_mo: dev(m * m * q),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            h_eff: dev(a * a),
            eri: dev(a.pow(4)),
            ppaa: dev(m * m * a * a),
            papa: dev(m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            store: dev(store_len(n, m, nc, a)),
            vector: dev(dim),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            fsum: dev(m * m),
            r: dev(m * m),
            canonical: dev(canonical::scratch_len(n, (m, nc, a), |o| s.lwork(o))?),
            info: budget.device::<i32>(0, 2),
            staging_info: Some(budget.pinned::<i32>(0, 2)),
            staging: Some(budget.pinned(0, staging)),
            strings: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            layouts: Some((tables, ci, response, spare)),
        })
    }

    /// The manager's `(device, pinned)` bytes the point takes beside
    /// `lambda_least` at every orbital: its active space's and its J/K
    /// passes'.
    pub fn demands<E>(s: &Shared<E>) -> (usize, usize) {
        let w = &s.water;
        let (m, a) = (w.n_mo, w.n_act);
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(w.n_core + a), 1), (2, RING));
        let lambda = EriManager::lambda_least(&s.dims, (m, m));
        (
            integrals.0.max(pass.0).max(lambda.0),
            integrals.1.max(pass.1).max(lambda.1),
        )
    }

    /// The point (the module's doc), then `then` over it.
    #[allow(clippy::too_many_lines, reason = "the point, step by step")]
    pub fn run<E, T>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        then: impl FnOnce(&mut Held<'_>, Point<'_, '_, '_>) -> Result<T>,
    ) -> Result<T> {
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let (tables, ci, response, spare) = self.layouts.take().expect("laid out once");
        let mut t: Carved<'_> = tables.carve(lease, (&s.alpha, &s.beta));
        let mut spare = spare.carve(lease, 0);
        let mut strings = self.strings.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        self.strings = Some(strings);

        // The mixed C and h up.
        let mut staging = self.staging.take().expect("the staging is home");
        for (host, device) in [(&w.c[..], &mut self.c), (&w.h[..], &mut self.h)] {
            staging[..host.len()].copy_from_slice(host);
            staging = held
                .gpu(0)
                .stream()
                .upload(&mut part_mut(device, 0, host.len()), staging)?
                .sync()?;
        }

        // The active space, H₀ and its lowest root.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (nc, a),
            w.e_nuc,
            (&mut t.work, &mut self.slab),
            &mut into,
        )?;
        let (h_eff, back) = read(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = read(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;
        let mut solving = ci.carve(lease);
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut self.vector, 0, dim),
        )?;
        let energies = roots.energies.clone();

        // Its RDMs, the Fock and g, and H.
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &[1.0],
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.rdm_scratch,
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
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
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;

        // The core and the virtuals canonical over f = F^I + F^A.
        {
            let gpu = held.gpu(0);
            let square = Block::whole(&[m * m]);
            permute(
                gpu,
                1.0,
                (&part(&matrices.inactive, 0, m * m), &square),
                0.0,
                (&mut self.fsum, &square),
            )?;
            permute(
                gpu,
                1.0,
                (&part(&matrices.active, 0, m * m), &square),
                1.0,
                (&mut self.fsum, &square),
            )?;
            let mut orbital = vec![0.0; m];
            let (up, host_info) = canonical::canonicalize(
                gpu,
                n,
                (m, nc, a),
                &part(&self.fsum, 0, m * m),
                &mut part_mut(&mut self.c, 0, n * m),
                &mut part_mut(&mut self.r, 0, m * m),
                &mut self.canonical,
                &mut self.info,
                staging,
                self.staging_info.take().expect("the staging is home"),
                &mut orbital,
            )?;
            staging = up.sync()?;
            self.staging_info = Some(host_info);
        }

        // h and B over every orbital at the canonical C on the host, and up;
        // the active space and the Fock again there.
        let (host_c, back) = read(held, &self.c, n * m, staging)?;
        staging = back;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = host_b_mo(&s.dims, &s.basis, &b_rows, &host_c, m);
        let host_h = host_h_mo(n, &w.h, &host_c, m);
        for (host, device) in [(&host_h[..], &mut self.h_mo), (&host_b[..], &mut self.b_mo)] {
            staging[..host.len()].copy_from_slice(host);
            staging = held
                .gpu(0)
                .stream()
                .upload(&mut part_mut(device, 0, host.len()), staging)?
                .sync()?;
        }
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (nc, a),
            w.e_nuc,
            (&mut t.work, &mut self.slab),
            &mut into,
        )?;
        (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        let (g, back) = read(held, &matrices.gradient, count, staging)?;
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut self.store, back),
        )?;
        let diagonal = host[..count].to_vec();
        self.staging = Some(host);
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&energies, &[1.0], part(&self.vector, 0, dim)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(TOLERANCE));
        println!(
            "the water's root: E {:.12} in {} iterations, |g| {:.1e}",
            energies[0],
            roots.iterations,
            g.iter().map(|v| v * v).sum::<f64>().sqrt()
        );
        then(
            held,
            Point {
                c: part(&self.c, 0, n * m),
                h_mo: part(&self.h_mo, 0, m * m),
                b_mo: part(&self.b_mo, 0, m * m * q),
                h_ao: part(&self.h, 0, n * n),
                vector: part(&self.vector, 0, dim),
                sets: (&t.sets.0, &t.sets.1),
                energy: energies[0],
                gradient: g,
                diagonal,
                relaxed: &mut relaxed,
                spare: &mut spare,
                host_h: &host_h,
                host_b: &host_b,
                host_c: &host_c,
                staging: &mut self.staging,
            },
        )
    }
}
