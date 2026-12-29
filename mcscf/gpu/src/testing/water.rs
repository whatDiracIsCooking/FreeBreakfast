//! The NEVPT2 Lagrangian's test point, shared by its tests:
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT,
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

use std::sync::Arc;

use crate::canonical;
use crate::dynamic_weights::DynamicWeights;
use crate::fock::{self, Matrices};
use crate::hessian::{Hessian, host_len, store_len};
use crate::nevpt2::adjoint::{Functional, TILE_BYTES};
use crate::nevpt2::integrals::Counts;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Response};
use crate::zvector::response_tolerance_for;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::rdm;
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::solver::Solver as CiSolver;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, DeviceScratch, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_core_gpu::testing::upload_at;
use fb_integrals::df_eri::{
    ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager, pair_columns,
};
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

/// The case's molecule, sizes, mixed orbitals (column-major, `n_ao ×
/// n_mo`), AO core Hamiltonian (`n_ao²`) and nuclear repulsion.
pub struct Water {
    /// The geometry.
    pub molecule: Molecule,
    /// The orbitals' count.
    pub n_mo: usize,
    /// The core orbitals' count.
    pub n_core: usize,
    /// The active orbitals' count.
    pub n_act: usize,
    /// The mixed orbitals, `n_ao × n_mo` column-major.
    pub c: Vec<f64>,
    /// The AO core Hamiltonian, `n_ao²`.
    pub h: Vec<f64>,
    /// The nuclear repulsion.
    pub e_nuc: f64,
    /// The active electrons, α and β.
    pub electrons: (usize, usize),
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
    ///
    /// # Panics
    /// If `casscf_fock.json` or an array it names cannot be read.
    pub fn load() -> Water {
        let doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(super::data_dir().join("casscf_fock.json"))
                .expect("casscf_fock.json"),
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
            fb_io::npy::read_npy(&super::data_dir().join(file))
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
            electrons: ELECTRONS,
        }
    }
}

/// What every step reads: the bases, the manager's dimensions and metric,
/// the point, the strings, syevd's work, and the test's own `extra`.
pub struct Shared<E> {
    /// The orbital basis.
    pub basis: BasisSet,
    /// The fitting basis.
    pub aux: BasisSet,
    /// The manager's dimensions.
    pub dims: EriDims,
    /// The metric (P|Q), square, column-major.
    pub metric: Vec<f64>,
    /// The point.
    pub water: Water,
    /// The α strings.
    pub alpha: StringSet,
    /// The β strings.
    pub beta: StringSet,
    /// syevd's work at every order to [`Shared::order`].
    pub lwork: usize,
    /// The largest order `lwork` covers: the CI's, PC's and H̃'s.
    pub order: usize,
    /// The test's own.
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
            electrons: w.electrons.0 + w.electrons.1,
            tile_bytes: TILE_BYTES,
        }
    }

    /// The packed pairs' count.
    ///
    /// # Panics
    /// If the point's spaces make no pairs.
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
    /// What every step reads.
    pub shared: Shared<E>,
    eri: Slot<Eri>,
    /// The probe's output.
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
    /// The manager, built.
    pub manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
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
        // The manager's lock and every GPU's.
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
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
    run_on(Water::load(), ("cc-pvdz", "cc-pvdz-jkfit"), probe, extra)
}

/// [`run`] over another point, `water`, in the bases named `(basis,
/// aux)`: a carried golden's ([`super::reference_point`]).
///
/// # Panics
/// If the library's load check, a basis's name, the point's strings or
/// the machine's reading fails.
pub fn run_on<P, E, S>(
    water: Water,
    (basis, aux): (&str, &str),
    probe: S,
    extra: E,
) -> Plan<Run<P, E>>
where
    P: Send + Sync + 'static,
    E: Send + Sync + 'static,
    S: Step<Run<P, E>, Output = P>,
{
    fb_core_gpu::check_library().unwrap();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&water.molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis(basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis(aux).unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let alpha = StringSet::new(water.n_act, water.electrons.0).unwrap();
    let beta = StringSet::new(water.n_act, water.electrons.1).unwrap();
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
    let bus = Arc::new(Run {
        ledger: fb_core_gpu::testing::ledger(&devices).unwrap(),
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

/// The least projection a gauge's sign is read from: rounding moves one
/// by about 1e-13, so a projection past this cannot change sign between
/// cards.
pub const GAUGE_MARGIN: f64 = 1e-6;

/// The sign of `v`'s projection on the fixed random vector of `seed`
/// ([`fd::direction`]), a gauge's choice.
///
/// # Panics
/// If the projection is under [`GAUGE_MARGIN`], where it reads no sign.
pub fn gauge_sign(seed: u64, v: &[f64]) -> f64 {
    let along: f64 = fd::direction(seed, v.len())
        .iter()
        .zip(v)
        .map(|(r, x)| r * x)
        .sum();
    assert!(
        along.abs() >= GAUGE_MARGIN,
        "a projection of {along:e} reads no sign"
    );
    along.signum()
}

/// The active orbitals of `flipped` (bit i the active orbital i)
/// negated in the `nr` roots and the RDMs, where [`Sa::gauged`] negated their
/// columns of C: a determinant's coefficient by the parity of its
/// flipped occupations, α's and β's (`CiLayout::Full`), each root then
/// in its gauge of `roots` again, and γ_pq and Γ_pqrs by the product of
/// their indices' signs. The energy, F and g are then those of the
/// solve, in the new orbitals.
fn flip_active<E>(
    s: &Shared<E>,
    held: &mut Held<'_>,
    (flipped, roots, nr): (u64, u64, usize),
    [ci, gamma_dev, gamma2_dev]: [&mut DeviceBuf<f64>; 3],
    staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    let (a, dim) = (s.water.n_act, s.dim());
    let parity = |set: &StringSet| -> Vec<f64> {
        (set.strings().iter())
            .map(|&i| {
                if (i & flipped).count_ones() % 2 == 1 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect()
    };
    let (alpha, beta) = (parity(&s.alpha), parity(&s.beta));
    assert_eq!(
        alpha.len() * beta.len(),
        dim,
        "the roots are CiLayout::Full"
    );
    let sign = |p: usize| if flipped >> p & 1 == 1 { -1.0 } else { 1.0 };
    let (mut host, mut staging) = read(held, &*ci, nr * dim, staging)?;
    for root in host.chunks_exact_mut(dim) {
        for (i, v) in root.iter_mut().enumerate() {
            *v *= alpha[i / beta.len()] * beta[i % beta.len()];
        }
        if gauge_sign(roots, root) < 0.0 {
            root.iter_mut().for_each(|v| *v = -*v);
        }
    }
    let (mut gamma, back) = read(held, &*gamma_dev, a * a, staging)?;
    let (mut gamma2, back) = read(held, &*gamma2_dev, a.pow(4), back)?;
    staging = back;
    for (i, v) in gamma.iter_mut().enumerate() {
        *v *= sign(i / a) * sign(i % a);
    }
    for (i, v) in gamma2.iter_mut().enumerate() {
        *v *= sign(i / a.pow(3)) * sign(i / (a * a) % a) * sign(i / a % a) * sign(i % a);
    }
    for (from, to) in [
        (&host[..nr * dim], ci),
        (&gamma[..], gamma_dev),
        (&gamma2[..], gamma2_dev),
    ] {
        staging = upload_at(held.gpu(0).stream(), from, to, 0, staging)?;
    }
    Ok(staging)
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
    /// The canonical C, the water's own canonicalized at this run's root:
    /// at a C already canonical, its core and virtual columns' signs are
    /// the eigensolver's and change from run to run, so a quantity in the
    /// water's own orbitals (an adjoint computed at them) takes them, not
    /// these.
    pub c: Part<'p, f64>,
    /// h over every orbital, `[p][q]`.
    pub h_mo: Part<'p, f64>,
    /// B over every orbital, `[p][q][Q]`.
    pub b_mo: Part<'p, f64>,
    /// The core Hamiltonian in the AO basis, `n_ao²`, on gpu0.
    pub h_ao: Part<'p, f64>,
    /// The root, unit.
    pub vector: Part<'p, f64>,
    /// The root's strings, α's and β's.
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The root's energy, E_core included.
    pub energy: f64,
    /// The CASSCF's orbital gradient over the packed pairs.
    pub gradient: Vec<f64>,
    /// H's diagonal over the packed pairs.
    pub diagonal: Vec<f64>,
    /// H̃ at the root's RDMs.
    pub relaxed: &'p mut RelaxedHessian<'a, 't>,
    /// A spare sigma over the strings, the test's own.
    pub spare: &'p mut Sigma<'a>,
    /// h on the host.
    pub host_h: &'p [f64],
    /// B on the host.
    pub host_b: &'p [f64],
    /// The canonical C on the host, `n_ao × n_mo` column-major.
    pub host_c: &'p [f64],
    /// The host end of every read.
    pub staging: &'p mut Option<PinnedBuf<f64>>,
    /// The active space's scratch and host slab, for [`Moved::lagrangian`].
    pub work: &'p mut ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    /// The active space's host slab.
    pub slab: &'p mut [f64],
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
    /// calls'.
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
    ///
    /// # Panics
    /// If called a second time: the point's tenants are carved once.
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
            staging = upload_at(held.gpu(0).stream(), host, device, 0, staging)?;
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
        let started = std::time::Instant::now();
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut self.vector, 0, dim),
        )?;
        println!("the CASCI solve: {:.2} s", started.elapsed().as_secs_f64());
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
            staging = upload_at(held.gpu(0).stream(), host, device, 0, staging)?;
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
                work: &mut t.work,
                slab: &mut self.slab,
            },
        )
    }
}

/// The correlation energy's contraction, the class walk [`Moved`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contraction {
    /// Strongly contracted.
    Sc,
    /// Partially contracted.
    Pc,
}

/// Every walk at its whole extent.
pub const BATCH: crate::nevpt2::sc::Batch = crate::nevpt2::sc::Batch::Width(0);
/// PC's floor at this point, of S's largest eigenvalue: 1e-5, not the
/// energy's round-off cut. Three classes' metrics carry near-null modes,
/// 1e-7 to 2e-6 of their largest, which a move of the root lifts linearly:
/// at the round-off cut they are kept and E_corr is near a pole along the
/// CI (a stencil's derivative 0.23 against the adjoint's 7e-3); at 1e-5
/// they are dropped at every point a stencil reaches, the dropped counts
/// constant ([44, 44, 0, 0, 0, 2, 2, 3]), and the next kept mode, 1.3e-4,
/// is an order clear of the floor.
pub const PC_FLOOR: f64 = 1e-5;

/// The single-state Lagrangian's multipliers, held over a moved point:
/// Z over the packed pairs, z in the root's full layout and z^c (`n_mo²`
/// column-major), as `lagrangian::Tenants::lagrangian` leaves them.
pub struct Multipliers<'m> {
    /// Z over the packed pairs.
    pub z_o: &'m [f64],
    /// z in the root's full layout.
    pub z_c: &'m [f64],
    /// z^c, `n_mo²` column-major.
    pub zc: &'m [f64],
}

/// L's terms at a point (`docs/nevpt2_gradient.md`, "The single-state
/// Lagrangian"): `L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩`.
#[derive(Clone, Copy, Debug)]
pub struct Terms {
    /// E_cas.
    pub e_cas: f64,
    /// E_corr.
    pub e_corr: f64,
    /// Z · g_orb.
    pub orbital: f64,
    /// z · g_ci.
    pub ci: f64,
    /// ⟨z^c, f⟩.
    pub phi: f64,
}

impl Terms {
    /// L, then each term in the doc's order.
    pub fn all(&self) -> [f64; 6] {
        let l = self.e_cas + self.e_corr + self.orbital + self.ci + self.phi;
        [l, self.e_cas, self.e_corr, self.orbital, self.ci, self.phi]
    }
}

/// L's evaluation at a moved point, the multipliers held (the QD
/// stationarity extends it): at orbitals C′ and a unit root c′, every
/// term rebuilt there. h and B over C′ on the host and up; E_corr by the
/// builders and the class walk, ε rebuilt; the active space at C′, the
/// Fock by `fock::build` at c′'s RDMs, so E_cas, g_orb and f = F^I + F^A;
/// and H₀ c′ by the spare sigma over C′'s active space, so
/// `g_ci = 2 (H₀ − E) c′`.
pub struct Moved {
    c: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

impl Moved {
    /// The evaluation's buffers from `budget` at the water's shape.
    pub fn new<E>(s: &Shared<E>, budget: &Budget<'_>) -> Result<Moved> {
        let f = s.functional();
        let (n, m, a, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (sd, sp) = f.sc_energy_scratch(dim, BATCH)?;
        let (pd, pp) = crate::nevpt2::pc::class_energies_scratch(&f.counts, BATCH, s.lwork)?;
        let (bd, bp) = f.builders_scratch(dim)?;
        let scratch = [
            sd,
            pd,
            bd,
            rdm::scratch_len(a, dim),
            sizing.scratch_len(CiLayout::Full),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let host = [
            sp,
            pp,
            bp,
            n * m,
            q * m * m,
            m * m,
            dim,
            count,
            a.pow(4),
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(Moved {
            c: dev(n * m),
            vector: dev(dim),
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            arrays: dev(f.arrays_len()),
            scratch: dev(scratch),
            info: budget.device::<i32>(0, 1),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            sigma: dev(dim),
            host: Some(budget.pinned(0, host)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
        })
    }

    /// L's terms at the orbitals `c` (`n_ao × n_mo` column-major) and the
    /// unit root `vector`, both on the host, `held` the multipliers held,
    /// over `p`'s strings, AO core Hamiltonian, spare sigma and active-space
    /// scratch, `b_rows` the manager's B read back whole.
    ///
    /// # Panics
    /// If the host end is out, left so by a read that failed.
    #[allow(
        clippy::too_many_arguments,
        reason = "the point, its walk and the multipliers"
    )]
    #[allow(clippy::too_many_lines, reason = "L, term by term")]
    pub fn lagrangian<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut Point<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, vector): (&[f64], &[f64]),
        mult: &Multipliers<'_>,
    ) -> Result<Terms> {
        let f = s.functional();
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, w.n_core, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let host_h = host_h_mo(n, &w.h, c, m);
        let host_b = host_b_mo(&s.dims, &s.basis, b_rows, c, m);
        let mut end = self.host.take().expect("the host end is home");
        for (host, device) in [
            (c, &mut self.c),
            (vector, &mut self.vector),
            (&host_h[..], &mut self.h_mo),
            (&host_b[..], &mut self.b_mo),
        ] {
            end = upload_at(held.gpu(0).stream(), host, device, 0, end)?;
        }
        self.host = Some(end);

        // E_corr over E(h, B, c), ε rebuilt.
        let e_corr = {
            let gpu = held.gpu(0);
            let integrals = (part(&self.h_mo, 0, m * m), part(&self.b_mo, 0, q * m * m));
            let vector = part(&self.vector, 0, dim);
            match contraction {
                Contraction::Sc => {
                    crate::nevpt2::adjoint::sc_energy(
                        gpu,
                        &f,
                        integrals,
                        p.sets,
                        (&vector, Parity::None),
                        BATCH,
                        &mut self.arrays,
                        &mut self.host,
                        &mut self.scratch,
                    )?
                    .total
                }
                Contraction::Pc => {
                    let built = crate::nevpt2::adjoint::builders(
                        gpu,
                        &f,
                        integrals,
                        p.sets,
                        (&vector, Parity::None),
                        &mut self.arrays,
                        &mut self.host,
                        &mut self.scratch,
                    )?;
                    crate::nevpt2::pc::class_energies(
                        gpu,
                        &f.counts,
                        &built.blocks(),
                        &built.inputs(),
                        BATCH,
                        PC_FLOOR,
                        &mut self.host,
                        &mut self.host_info,
                        &mut self.scratch,
                        &mut self.info,
                    )?
                    .total
                }
            }
        };

        // The active space and the Fock at C′ and c′'s RDMs.
        rdm::rdm12(
            held.gpu(0),
            p.sets,
            CiLayout::Full,
            &[1.0],
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.scratch,
        )?;
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (p.h_ao, part(&self.c, 0, n * m), m),
            (nc, a),
            w.e_nuc,
            (&mut *p.work, &mut *p.slab),
            &mut into,
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let end = self.host.take().expect("the host end is home");
        let (e_cas, end) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.h_ao, part(&self.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, end),
            &mut matrices,
        )?;
        let (g, end) = read(held, &matrices.gradient, count, end)?;
        let (f_i, end) = read(held, &matrices.inactive, m * m, end)?;
        let (f_a, end) = read(held, &matrices.active, m * m, end)?;
        let orbital: f64 = g.iter().zip(mult.z_o).map(|(g, z)| g * z).sum();
        let phi: f64 = f_i
            .iter()
            .zip(&f_a)
            .zip(mult.zc)
            .map(|((i, a), z)| (i + a) * z)
            .sum();

        // g_ci = 2 (H₀ − E) c′, H₀ over C′'s active space.
        let (h_eff, end) = read(held, &into.h_eff, a * a, end)?;
        let (eri, end) = read(held, &into.eri, a.pow(4), end)?;
        let end = p
            .spare
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, end)?
            .sync()?;
        p.spare.apply(
            held.gpu(0),
            p.sets.0,
            p.sets.1,
            CiLayout::Full,
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.sigma, 0, dim),
            &mut self.scratch,
        )?;
        let (h_c, end) = read(held, &self.sigma, dim, end)?;
        self.host = Some(end);
        let energy: f64 = h_c.iter().zip(vector).map(|(h, c)| h * c).sum();
        let ci: f64 = h_c
            .iter()
            .zip(vector)
            .zip(mult.z_c)
            .map(|((h, c), z)| 2.0 * (h - energy * c) * z)
            .sum();
        Ok(Terms {
            e_cas,
            e_corr,
            orbital,
            ci,
            phi,
        })
    }
}

/// `contraction`'s class walk backwards over the builders' `built`, as
/// `lagrangian::Tenants::lagrangian` takes it, PC's at [`PC_FLOOR`]:
/// [`walk_at`]'s.
#[allow(clippy::too_many_arguments, reason = "sc_adjoint's walk and PC's ends")]
pub fn walk<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    built: &crate::nevpt2::adjoint::Built<'_>,
    bars: &mut crate::nevpt2::sc_adjoint::EnergyBars<'_>,
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    info: (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<crate::nevpt2::sc::ClassEnergies>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let walked = (built, bars, lambda, host, scratch);
    walk_at((contraction, PC_FLOOR), gpu, f, walked, info)
}

/// `contraction`'s class walk backwards over the builders' `built`, as
/// `lagrangian::Tenants::lagrangian` takes it, PC's at `floor` (0 is the
/// energy's, the `[nevpt2]` step's); PC's class energies as SC's, the
/// norms and amplitudes empty.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub fn walk_at<H>(
    (contraction, floor): (Contraction, f64),
    gpu: &GpuResources,
    f: &Functional,
    (built, bars, lambda, host, scratch): (
        &crate::nevpt2::adjoint::Built<'_>,
        &mut crate::nevpt2::sc_adjoint::EnergyBars<'_>,
        (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut fb_core_gpu::device::PartMut<'_, f64>,
    ),
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<crate::nevpt2::sc::ClassEnergies>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    use crate::nevpt2::sc::{ClassEnergies, ClassEnergy};
    let counts = f.counts;
    match contraction {
        Contraction::Sc => crate::nevpt2::sc_adjoint::class_energies_adjoint(
            gpu,
            &counts,
            &built.blocks(),
            &built.inputs(),
            BATCH,
            bars,
            lambda,
            host,
            scratch,
        ),
        Contraction::Pc => crate::nevpt2::pc_adjoint::class_energies_adjoint(
            gpu,
            &counts,
            &built.blocks(),
            &built.inputs(),
            BATCH,
            floor,
            bars,
            lambda,
            host,
            host_info,
            scratch,
            info,
        )
        .map(|e| ClassEnergies {
            classes: e.classes.map(|c| ClassEnergy {
                norm: 0.0,
                energy: c.energy,
                amplitudes: Vec::new(),
            }),
            total: e.total,
        }),
    }
}

/// The scratch either walk backwards takes, `(device, pinned)`.
pub fn walks_scratch<E>(s: &Shared<E>) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let sc = crate::nevpt2::sc_adjoint::class_energies_adjoint_scratch(&c, BATCH)?;
    let pc = crate::nevpt2::pc_adjoint::class_energies_adjoint_scratch(&c, BATCH, s.lwork)?;
    Ok((sc.0.max(pc.0), sc.1.max(pc.1)))
}

/// The state-averaged water: at
/// `casscf_fock.json`'s geometry, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
/// all-electron, a state average over `weights` converged in the test by
/// `fb_mcscf::solve` to ‖g‖ < 1e-8, the roots `fb_ci`'s solver's, from
/// the committed point [`SA_POINTS`] names for the weights, or
/// from [`Water`]'s mixed orbitals ([`Sa::full_solve`]); then the core
/// and the virtuals canonicalized over f^SA = F^I + F^A(γ_SA) by `fb_mcscf::canonical`, explicitly, as
/// the inactive multipliers need; then h, B, the active space,
/// the Fock at γ_SA, its gradient, H and H̃ at the weights there, handed
/// to the test's closure as an [`SaPoint`].
pub struct Sa {
    weights: Vec<f64>,
    /// The SA solve's gradient tolerance, [`SA_CONV_TOL_GRAD`] unless
    /// [`Sa::converged_to`] sets it.
    conv_tol_grad: f64,
    /// The dynamic weights the solve sets the weights by, when
    /// [`Sa::dynamic`] gives them.
    dynamic: Option<DynamicWeights>,
    /// Whether the solve starts from [`Water`]'s mixed orbitals, set by
    /// [`Sa::full_solve`], in place of the committed point.
    from_one_root: bool,
    /// The solve's start in place of the committed point, set by
    /// [`Sa::started_at`]: C alone, the CI the solver's own guesses.
    start: Option<Vec<f64>>,
    /// The gauge's seeds, set by [`Sa::gauged`]: the orbitals' and the
    /// roots' reference vectors.
    gauge: Option<[u64; 2]>,
    /// The committed point's roots, the solve's CI guess.
    guess: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    fsum: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
    canonical: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    staging_info: Option<PinnedBuf<i32>>,
    /// The host end of every read, the point's own and the test's.
    pub staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    layouts: Option<(Tables, crate::solve::Spans, Response, SigmaSpans)>,
}

/// The state-averaged point [`Sa::run`] hands the test: on gpu0 the
/// canonical C, h and B over every orbital, the AO core Hamiltonian and
/// the roots side by side, with their strings; on the host the weights,
/// the roots' energies (E_core included), γ_SA (`n_act²`), f^SA (`n_mo²`,
/// column-major), the SA gradient and H's diagonal over the packed pairs,
/// and C, h and B, and the solve's C; H̃ at the weights; a spare sigma,
/// the staging and the active space's scratch.
pub struct SaPoint<'p, 'a, 't> {
    /// The canonical C, `n_ao × n_mo`.
    pub c: Part<'p, f64>,
    /// h over every orbital, `[p][q]`.
    pub h_mo: Part<'p, f64>,
    /// B over every orbital, `[p][q][Q]`.
    pub b_mo: Part<'p, f64>,
    /// The AO core Hamiltonian, `n_ao²`.
    pub h_ao: Part<'p, f64>,
    /// The roots, side by side.
    pub roots: Part<'p, f64>,
    /// The roots' strings, α's and β's.
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The state average's weights.
    pub weights: &'p [f64],
    /// The roots' energies, E_core included.
    pub energies: Vec<f64>,
    /// The solve's C before the canonicalization (`n_ao × n_mo`), what
    /// [`SA_POINTS`]' files hold.
    pub c_solved: Vec<f64>,
    /// γ_SA, `n_act²`.
    pub gamma_sa: Vec<f64>,
    /// f^SA, `n_mo²` column-major.
    pub f_sa: Vec<f64>,
    /// The SA gradient over the packed pairs.
    pub gradient: Vec<f64>,
    /// H's diagonal over the packed pairs.
    pub diagonal: Vec<f64>,
    /// H̃ at the weights.
    pub relaxed: &'p mut RelaxedHessian<'a, 't>,
    /// A spare sigma over the strings, the test's own.
    pub spare: &'p mut Sigma<'a>,
    /// The canonical C on the host.
    pub host_c: &'p [f64],
    /// h on the host.
    pub host_h: &'p [f64],
    /// B on the host.
    pub host_b: &'p [f64],
    /// The host end of every read.
    pub staging: &'p mut Option<PinnedBuf<f64>>,
    /// The active space's scratch.
    pub work: &'p mut ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    /// The active space's host slab.
    pub slab: &'p mut [f64],
    /// F^I, F^A, F and the gradient at the canonical C, γ_SA's.
    pub fock: &'p Matrices<'p>,
    /// ppaa and papa at the canonical C, `n_mo² n_act²` each.
    pub ppaa_papa: (Part<'p, f64>, Part<'p, f64>),
    /// γ_SA (`n_act²`) and Γ_SA (`n_act⁴`) on gpu0.
    pub rdms: (Part<'p, f64>, Part<'p, f64>),
}

/// The SA solve's gradient tolerance, and its macro iterations. SA3 from
/// the one-root orbitals is at |g| 1.5e-7 after the default 50; the point
/// is taken at 1e-8: the Lagrangian's multipliers are solved for whatever
/// g_SA is, and its residual enters a gradient only as g_SA · Z.
///
/// The bar against the solve's floor: the SA solve converges
/// linearly here, every step at TRAH's micro-iteration cap, |g| falling
/// by about 0.885 a macro iteration (the equal-weight SA3's, 1.8e-7 at 86
/// to 1.3e-11 at 164). Its stall near 1e-8 (7.9e-9 to 2.0e-8 at 200,
/// varying run to run) was no floor: below |g| ~1e-7 the step's model
/// change is under 1e-13, the energy's change is its noise (ulps of 1.4e-14
/// at E −76), and the trust radius set from their ratio collapsed from 1
/// to 3e-6, after which each step was the radius's. `fb_mcscf::solve` now
/// leaves the radius at a trial the model changes by under 1e-11, and the
/// equal-weight SA3 went on to 1.0e-11 in 166 macro iterations in a
/// diagnosis run at a 1e-11 tolerance, so no floor sits above 1e-11. 1e-8
/// is reached near 115, and 200 leaves 85 iterations, a factor of 3e4 in
/// |g| at that rate, for a run-to-run spread of where a run stands.
///
/// From its committed start ([`SA_POINTS`]) a solve is at |g| near
/// [`SA_POINT_TOL_GRAD`] at once, and runs a macro iteration or two.
pub const SA_CONV_TOL_GRAD: f64 = 1e-8;
const SA_MAX_CYCLE: usize = 200;

/// The SA solve's committed starts: each point's file stem under
/// `tests/data/`, its weights and its dynamic weights' β (Eh⁻¹, 0 for
/// fixed weights). `<stem>_c.npy` is the solve's C before the
/// canonicalization (`n_ao × n_mo`), `<stem>_ci.npy` its roots (`dim ×
/// roots`), each solved from [`Water`]'s mixed orbitals to
/// [`SA_POINT_TOL_GRAD`] by `sa_points_device.rs`'s generator, under
/// [`fd`]'s guard. The solve is still run from them, to its own
/// tolerance, so a stale file shows in its iterations or fails its assert.
pub const SA_POINTS: [(&str, &[f64], f64); 4] = [
    ("sa_water_sa2", &[0.5, 0.5], 0.0),
    ("sa_water_sa3", &[1.0 / 3.0; 3], 0.0),
    ("sa_water_sa3_unequal", &[0.5, 0.3, 0.2], 0.0),
    ("sa_water_sa3_beta3", &[1.0 / 3.0; 3], 3.0),
];

/// The committed points' gradient tolerance, which [`SA_CONV_TOL_GRAD`]'s
/// note puts above the solve's floor: a thousand times under the cases'
/// 1e-8, so they stop inheriting the solve's run-to-run spread.
pub const SA_POINT_TOL_GRAD: f64 = 1e-11;

impl Sa {
    /// The point's tenants at `weights` after what `device` and `pinned`
    /// already hold, and its buffers from `budget`; the manager's demands
    /// are [`Cas::demands`].
    pub fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        (device, pinned): (&mut Layout, &mut Layout),
        weights: &[f64],
    ) -> Result<Sa> {
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count, nr) = (s.dim(), s.count(), weights.len());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let solve = crate::solve::Spans::new(
            device,
            pinned,
            &s.dims,
            (&sizing, &s.alpha, &s.beta),
            (m, nc, a),
            nr,
            |o| s.lwork(o),
        )?;
        let response = Response::new(
            device,
            pinned,
            &sizing,
            (&s.alpha, &s.beta),
            (m, nc, a),
            (nr, 1),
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
            nr * dim,
            count,
            m * m,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(Sa {
            weights: weights.to_vec(),
            conv_tol_grad: SA_CONV_TOL_GRAD,
            dynamic: None,
            from_one_root: false,
            start: None,
            gauge: None,
            guess: dev(nr * dim),
            c: dev(n * m),
            h: dev(n * n),
            h_mo: dev(m * m),
            b_mo: dev(m * m * q),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            store: dev(store_len(n, m, nc, a)),
            roots: dev(nr * dim),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            fsum: dev(m * m),
            r: dev(m * m),
            canonical: dev(canonical::scratch_len(n, (m, nc, a), |o| s.lwork(o))?),
            info: budget.device::<i32>(0, 2),
            staging_info: Some(budget.pinned::<i32>(0, 2)),
            staging: Some(budget.pinned(0, staging)),
            strings: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            layouts: Some((tables, solve, response, spare)),
        })
    }

    /// The point taken at the SA solve's gradient tolerance `tolerance`
    /// in place of [`SA_CONV_TOL_GRAD`].
    #[must_use]
    pub fn converged_to(mut self, tolerance: f64) -> Sa {
        self.conv_tol_grad = tolerance;
        self
    }

    /// The point converged at its own dynamic weights: the SA
    /// solve run with `Options::dynamic_weights` at `dynamic` and no
    /// weights, [`Sa::new`]'s then counting the roots alone, and the
    /// point's weights w(E) of the solve's roots' energies, which the
    /// solve's own, the last iteration's, are within 1e-8 of; everything
    /// after the solve is taken at them.
    #[must_use]
    pub fn dynamic(mut self, dynamic: DynamicWeights) -> Sa {
        self.dynamic = Some(dynamic);
        self
    }

    /// The solve started from [`Water`]'s mixed one-root orbitals and the
    /// CI solver's own guesses, in place of the committed point: the full
    /// solve, a hundred-odd macro iterations at the equal-weight SA3.
    #[must_use]
    pub fn full_solve(mut self) -> Sa {
        self.from_one_root = true;
        self
    }

    /// The solve started from `c` (`n_ao × n_mo`, the tree's AO order)
    /// and the CI solver's own guesses, in place of the committed point.
    #[must_use]
    pub fn started_at(mut self, c: Vec<f64>) -> Sa {
        self.start = Some(c);
        self
    }

    /// The point in a fixed gauge: each canonical orbital's sign
    /// that of its projection on the fixed random AO vector of `seeds[0]`,
    /// and each root's that of its projection on the fixed random vector
    /// of `seeds[1]` over its determinants ([`gauge_sign`]), so what a
    /// test reads off it is the same on every card. The signs are set
    /// before the integrals at the canonical orbitals are taken; an
    /// active orbital's sign is carried into the roots and the RDMs, so
    /// the point is the solve's.
    #[must_use]
    pub fn gauged(mut self, seeds: [u64; 2]) -> Sa {
        self.gauge = Some(seeds);
        self
    }

    /// The committed start at the weights and β ([`SA_POINTS`]): its C
    /// (`c_len`) and its roots (`roots_len`).
    fn committed(&self, (c_len, roots_len): (usize, usize)) -> (Vec<f64>, Vec<f64>) {
        let beta = self.dynamic.map_or(0.0, DynamicWeights::beta);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
        let (stem, ..) = SA_POINTS
            .iter()
            .find(|(_, w, b)| {
                w.len() == self.weights.len()
                    && w.iter().zip(&self.weights).all(|(&x, &y)| near(x, y))
                    && near(*b, beta)
            })
            .unwrap_or_else(|| {
                panic!(
                    "no committed SA point at weights {:?} and β {beta}: add its row to \
                     SA_POINTS and write it with `{}=1 cargo test --locked -p fb-mcscf \
                     --test device -- --include-ignored --exact \
                     sa_points_device::writes_the_sa_points --test-threads=1`",
                    self.weights,
                    fd::WRITE
                )
            });
        let read = |suffix: &str, len: usize| {
            let path = super::data_dir().join(format!("{stem}_{suffix}.npy"));
            let array = fb_io::npy::read_npy(&path).expect("a committed SA point");
            assert_eq!(
                array.data.len(),
                len,
                "{} holds the point's extent",
                path.display()
            );
            array.data
        };
        (read("c", c_len), read("ci", roots_len))
    }

    /// The state-averaged point (the type's doc), then `then` over it.
    ///
    /// # Panics
    /// If called a second time: the point's tenants are carved once.
    #[allow(clippy::too_many_lines, reason = "the point, step by step")]
    pub fn run<E, T>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        then: impl FnOnce(&mut Held<'_>, SaPoint<'_, '_, '_>) -> Result<T>,
    ) -> Result<T> {
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let nr = self.weights.len();
        let given = match self.dynamic {
            Some(_) => Vec::new(),
            None => self.weights.clone(),
        };
        let (tables, solve, response, spare) = self.layouts.take().expect("laid out once");
        let mut t: Carved<'_> = tables.carve(lease, (&s.alpha, &s.beta));
        let mut spare = spare.carve(lease, 0);
        let mut strings = self.strings.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        self.strings = Some(strings);
        let mut staging = self.staging.take().expect("the staging is home");
        let committed = (!self.from_one_root && self.start.is_none())
            .then(|| self.committed((n * m, nr * dim)));
        let (c0, ci0) = match (&committed, &self.start) {
            (Some((c, ci)), _) => (&c[..], &ci[..]),
            (None, Some(c)) => (&c[..], &[][..]),
            (None, None) => (&w.c[..], &[][..]),
        };
        for (host, device) in [
            (c0, &mut self.c),
            (&w.h[..], &mut self.h),
            (ci0, &mut self.guess),
        ] {
            if host.is_empty() {
                continue;
            }
            staging = upload_at(held.gpu(0).stream(), host, device, 0, staging)?;
        }
        let guess = committed.is_some().then(|| part(&self.guess, 0, nr * dim));

        // The state average, converged from the committed point or the
        // mixed orbitals.
        let options = crate::solve::Options {
            conv_tol_grad: self.conv_tol_grad,
            max_cycle: SA_MAX_CYCLE,
            dynamic_weights: self.dynamic,
            ..crate::solve::Options::default()
        };
        let started = std::time::Instant::now();
        let solution = solve.carve(lease).solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), w.e_nuc),
            (&mut t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&given, &options),
            guess,
            (&mut self.c, &mut self.roots),
        )?;
        println!("the CASSCF solve: {:.2} s", started.elapsed().as_secs_f64());
        let (c_solved, back) = read(held, &self.c, n * m, staging)?;
        staging = back;
        // The roots' signs in the gauge.
        if let Some([_, roots]) = self.gauge {
            let (mut host, back) = read(held, &self.roots, nr * dim, staging)?;
            for root in host.chunks_exact_mut(dim) {
                if gauge_sign(roots, root) < 0.0 {
                    root.iter_mut().for_each(|v| *v = -*v);
                }
            }
            staging = back;
            staging[..nr * dim].copy_from_slice(&host);
            staging = held
                .gpu(0)
                .stream()
                .upload(&mut part_mut(&mut self.roots, 0, nr * dim), staging)?
                .sync()?;
        }
        let energies = solution.roots.energies.clone();
        if let Some(dynamic) = self.dynamic {
            self.weights = dynamic.weights(&energies);
            let off = self
                .weights
                .iter()
                .zip(&solution.weights)
                .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
            println!(
                "the dynamic weights at β {}: w(E) {:?}, the solve's off by {off:.1e}",
                dynamic.beta(),
                self.weights
            );
        }
        let weights = self.weights.clone();
        println!(
            "the SA solve at {weights:?}: E {energies:?}, |g| {:.1e} in {} macro iterations",
            solution.gradient_norm,
            solution.iterations.len()
        );
        assert!(
            solution.gradient_norm < self.conv_tol_grad,
            "the SA solve stopped at |g| {:.1e}",
            solution.gradient_norm
        );

        // γ_SA, the active space and the Fock at the solve's C, f^SA, and
        // the core and the virtuals canonical over it.
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &weights,
            &part(&self.roots, 0, nr * dim),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.rdm_scratch,
        )?;
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let mut e_core = 0.0;
        for pass in 0..2 {
            e_core = manager.active_space(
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
            if pass == 1 {
                break;
            }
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
            // The orbitals' signs in the gauge, and an active orbital's
            // carried into the roots and γ_SA, Γ_SA (#4060).
            if let Some([orbitals, roots]) = self.gauge {
                let (mut host, back) = read(held, &self.c, n * m, staging)?;
                let mut flipped = 0_u64;
                for (i, column) in host.chunks_exact_mut(n).enumerate() {
                    if gauge_sign(orbitals, column) < 0.0 {
                        column.iter_mut().for_each(|v| *v = -*v);
                        if (nc..nc + a).contains(&i) {
                            flipped |= 1 << (i - nc);
                        }
                    }
                }
                staging = back;
                staging[..n * m].copy_from_slice(&host);
                staging = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(&mut self.c, 0, n * m), staging)?
                    .sync()?;
                if flipped != 0 {
                    staging = flip_active(
                        s,
                        held,
                        (flipped, roots, nr),
                        [&mut self.roots, &mut self.gamma, &mut self.gamma2],
                        staging,
                    )?;
                }
            }
        }

        // h and B at the canonical C, H₀ there, g_SA and H, then H̃.
        let (host_c, back) = read(held, &self.c, n * m, staging)?;
        let (gamma_sa, back) = read(held, &self.gamma, a * a, back)?;
        let (f_sa, back) = read(held, &self.fsum, m * m, back)?;
        let (h_eff, back) = read(held, &into.h_eff, a * a, back)?;
        let (eri, back) = read(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = host_b_mo(&s.dims, &s.basis, &b_rows, &host_c, m);
        let host_h = host_h_mo(n, &w.h, &host_c, m);
        for (host, device) in [(&host_h[..], &mut self.h_mo), (&host_b[..], &mut self.b_mo)] {
            staging = upload_at(held.gpu(0).stream(), host, device, 0, staging)?;
        }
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
            (&energies, &weights, part(&self.roots, 0, nr * dim)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(TOLERANCE));
        println!(
            "the canonical SA point: |g_SA| {:.1e}",
            g.iter().map(|v| v * v).sum::<f64>().sqrt()
        );
        then(
            held,
            SaPoint {
                c: part(&self.c, 0, n * m),
                h_mo: part(&self.h_mo, 0, m * m),
                b_mo: part(&self.b_mo, 0, m * m * q),
                h_ao: part(&self.h, 0, n * n),
                roots: part(&self.roots, 0, nr * dim),
                sets: (&t.sets.0, &t.sets.1),
                weights: &self.weights,
                energies: energies.clone(),
                c_solved,
                gamma_sa,
                f_sa,
                gradient: g,
                diagonal,
                relaxed: &mut relaxed,
                spare: &mut spare,
                host_c: &host_c,
                host_h: &host_h,
                host_b: &host_b,
                staging: &mut self.staging,
                work: &mut t.work,
                slab: &mut self.slab,
                fock: &matrices,
                ppaa_papa: (
                    part(&into.ppaa, 0, m * m * a * a),
                    part(&into.papa, 0, m * m * a * a),
                ),
                rdms: (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            },
        )
    }
}

/// `contraction`'s QD walk backwards at W over `qd`'s pair inputs, as
/// `lagrangian::Tenants::qd_lagrangian` takes it (`qd_adjoint`'s walk):
/// SC-QD's couplings at H̄ = W, or PC-QD's at [`PC_FLOOR`].
#[allow(clippy::too_many_arguments, reason = "qd_adjoint's walk and PC's ends")]
pub fn qd_walk<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    w: &[f64],
    qd: &crate::nevpt2::qd_adjoint::QdBuilt<'_>,
    bars: &mut [crate::nevpt2::sc_adjoint::EnergyBars<'_>],
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    handoff: &mut crate::nevpt2::qd_adjoint::Handoff<'_>,
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<()>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let blocks = qd.blocks();
    let pairs = qd.pairs();
    match contraction {
        Contraction::Sc => {
            crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                w,
                BATCH,
                bars,
                lambda,
                &mut *handoff,
                host,
                scratch,
            )?;
        }
        Contraction::Pc => {
            crate::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                w,
                BATCH,
                PC_FLOOR,
                bars,
                lambda,
                &mut *handoff,
                (host, host_info),
                scratch,
                info,
            )?;
        }
    }
    Ok(())
}

/// The scratch either QD walk backwards takes over `roots`, `(device,
/// pinned)`.
pub fn qd_walks_scratch<E>(s: &Shared<E>, roots: usize) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let sc = crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&c, BATCH)?;
    let pc = crate::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(
        &c, roots, BATCH, s.lwork,
    )?;
    Ok((sc.0.max(pc.0), sc.1.max(pc.1)))
}

/// [`qd_walk`] returning the couplings' totals C_MN, `n²` row-major as the
/// walk's pair inputs (`C_MN` at `M n + N`): H_eff = E δ + ½ (C + Cᵀ).
#[allow(clippy::too_many_arguments, reason = "qd_adjoint's walk and PC's ends")]
pub fn qd_walk_totals<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    w: &[f64],
    qd: &crate::nevpt2::qd_adjoint::QdBuilt<'_>,
    bars: &mut [crate::nevpt2::sc_adjoint::EnergyBars<'_>],
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    handoff: &mut crate::nevpt2::qd_adjoint::Handoff<'_>,
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<Vec<f64>>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let blocks = qd.blocks();
    let pairs = qd.pairs();
    Ok(match contraction {
        Contraction::Sc => crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint(
            gpu,
            &f.counts,
            &blocks,
            &pairs,
            w,
            BATCH,
            bars,
            lambda,
            &mut *handoff,
            host,
            scratch,
        )?
        .iter()
        .map(|e| e.total)
        .collect(),
        Contraction::Pc => crate::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint(
            gpu,
            &f.counts,
            &blocks,
            &pairs,
            w,
            BATCH,
            PC_FLOOR,
            bars,
            lambda,
            &mut *handoff,
            (host, host_info),
            scratch,
            info,
        )?
        .iter()
        .map(|e| e.total)
        .collect(),
    })
}

/// The QD Lagrangian's multipliers, held over a moved point, as
/// `lagrangian::Tenants::qd_lagrangian` leaves them: Z over the packed
/// pairs, z every root's in the full layout side by side, z^c (`n_mo²`
/// column-major), Θ a rotating pair each and ζ every pair r < s.
pub struct QdMultipliers<'m> {
    /// Z over the packed pairs.
    pub z_o: &'m [f64],
    /// z, every root's in the full layout, side by side.
    pub z_c: &'m [f64],
    /// z^c, `n_mo²` column-major.
    pub zc: &'m [f64],
    /// Θ, a rotating pair each.
    pub theta: &'m [f64],
    /// ζ, every pair r < s.
    pub zeta: &'m [f64],
}

/// L_QD's terms at a point (`docs/nevpt2_gradient.md`, "The QD functional
/// and its Lagrangian"): `L = Σ_M ρ_M E_M + Σ_MN W_MN C_MN + Z · g_SA +
/// Σ_r 2 w_r z_r · (H − E_r) c_r + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr)
/// ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩`, `E[W]` its first two.
#[derive(Clone, Copy, Debug)]
pub struct QdTerms {
    /// Σ_M ρ_M E_M.
    pub e_cas: f64,
    /// Σ_MN W_MN C_MN.
    pub e_corr: f64,
    /// Z · g_SA.
    pub orbital: f64,
    /// Σ_r 2 w_r z_r · (H − E_r) c_r.
    pub ci: f64,
    /// Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩.
    pub pairs: f64,
    /// ⟨z^c, f^SA⟩.
    pub phi: f64,
}

impl QdTerms {
    /// L, then each term in the doc's order.
    pub fn all(&self) -> [f64; 7] {
        let l = self.e_cas + self.e_corr + self.orbital + self.ci + self.pairs + self.phi;
        [
            l,
            self.e_cas,
            self.e_corr,
            self.orbital,
            self.ci,
            self.pairs,
            self.phi,
        ]
    }

    /// `E[W] = Σ_M ρ_M E_M + Σ_MN W_MN C_MN`.
    pub fn energy(&self) -> f64 {
        self.e_cas + self.e_corr
    }
}

/// L_QD's evaluation at a moved point, the multipliers held (the
/// QD sibling of [`Moved`]): at orbitals C′ and unit roots c′_r, every term
/// rebuilt there. h and B over C′ on the host and up; the couplings C_MN by
/// `qd_adjoint::builders` (each root's own dm3 and f3s, each ordered
/// pair's transition dm3, ε at γ_SA rebuilt from the roots) and the QD walk
/// forward, `qd::sc_effective_hamiltonian` or `qd::pc_effective_hamiltonian`
/// at its floor; the active space at C′ and the Fock by `fock::build` at
/// γ_SA's RDMs, so g_SA and f^SA = F^I + F^A; and H₀ c′_r by the spare sigma
/// over C′'s active space, so E_r, each root's CI term and each pair's
/// ⟨c_s|H|c_r⟩.
pub struct QdMoved {
    roots: usize,
    floor: f64,
    c: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

impl QdMoved {
    /// The evaluation's buffers from `budget` at the water's shape over
    /// `roots` roots, PC's walk at `floor` ([`SA_PC_FLOOR`] at [`Sa`]'s
    /// points).
    pub fn new<E>(s: &Shared<E>, budget: &Budget<'_>, roots: usize, floor: f64) -> Result<QdMoved> {
        use crate::nevpt2::{pc, qd_adjoint, sc};
        let f = s.functional();
        let (n, m, a, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (bd, bp) = f.builders_scratch(dim)?;
        let (sd, sp) = sc::class_energies_scratch(&f.counts, BATCH)?;
        let (pd, pp) = pc::class_energies_scratch(&f.counts, BATCH, s.lwork)?;
        let scratch = [
            bd,
            sd,
            pd,
            rdm::scratch_len(a, dim),
            sizing.scratch_len(CiLayout::Full),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let host = [
            bp,
            sp,
            pp,
            n * m,
            q * m * m,
            m * m,
            roots * dim,
            count,
            a.pow(4),
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(QdMoved {
            roots,
            floor,
            c: dev(n * m),
            vectors: dev(roots * dim),
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            arrays: dev(qd_adjoint::arrays_len(&f, roots).0),
            scratch: dev(scratch),
            info: budget.device::<i32>(0, 1),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            sigma: dev(dim),
            host: Some(budget.pinned(0, host)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
        })
    }

    /// C′ and the roots up, and h and B over C′ on the host and up.
    fn upload<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        b_rows: &[f64],
        c: &[f64],
        roots: &[f64],
    ) -> Status {
        let (n, m) = (s.dims.n_ao, s.water.n_mo);
        let host_h = host_h_mo(n, &s.water.h, c, m);
        let host_b = host_b_mo(&s.dims, &s.basis, b_rows, c, m);
        let mut end = self.host.take().expect("the host end is home");
        for (host, device) in [
            (c, &mut self.c),
            (roots, &mut self.vectors),
            (&host_h[..], &mut self.h_mo),
            (&host_b[..], &mut self.b_mo),
        ] {
            end = upload_at(held.gpu(0).stream(), host, device, 0, end)?;
        }
        self.host = Some(end);
        Ok(())
    }

    /// The active space at the uploaded C′ into `self.integrals`, and the
    /// Fock there at `self.gamma` and `self.gamma2`: E_core, the energy and
    /// the orbital gradient, F^I and F^A on the host.
    #[allow(clippy::type_complexity, reason = "the Fock's three host reads")]
    fn fock<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let count = s.count();
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (p.h_ao, part(&self.c, 0, n * m), m),
            (nc, a),
            w.e_nuc,
            (&mut *p.work, &mut *p.slab),
            &mut into,
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let end = self.host.take().expect("the host end is home");
        let (_, end) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.h_ao, part(&self.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, end),
            &mut matrices,
        )?;
        let (g, end) = read(held, &matrices.gradient, count, end)?;
        let (f_i, end) = read(held, &matrices.inactive, m * m, end)?;
        let (f_a, end) = read(held, &matrices.active, m * m, end)?;
        self.host = Some(end);
        Ok((e_core, g, f_i, f_a))
    }

    /// The orbital gradient of `Σ_M mix_M E_M + Σ_{r<s} zeta_sr ⟨c_s|H|c_r⟩`
    /// at the orbitals `c` and the unit `roots` (host, side by side): g^ρ +
    /// Σ ζ_sr g^(sr), the CAS part of the Z-vector's b_o, by one
    /// `fock::build` at Σ_M mix_M γ_M plus each pair's symmetrized
    /// transition RDMs times ζ (`trans_rdm12`), the core once, as tr W = 1
    /// takes it.
    ///
    /// # Panics
    /// If the host end is out, left so by a read that failed.
    #[allow(clippy::too_many_arguments, reason = "the point, the mix and ζ")]
    pub fn cas_gradient<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        (c, roots): (&[f64], &[f64]),
        (mix, zeta): (&[f64], &[f64]),
    ) -> Result<Vec<f64>> {
        let a = s.water.n_act;
        let (dim, nr) = (s.dim(), self.roots);
        self.upload(s, held, b_rows, c, roots)?;
        let (mut gamma, mut gamma2) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
        let mut add = |held: &mut Held<'_>, this: &mut QdMoved, scale: f64| -> Status {
            let end = this.host.take().expect("the host end is home");
            let (g1, end) = read(held, &this.gamma, a * a, end)?;
            let (g2, end) = read(held, &this.gamma2, a.pow(4), end)?;
            this.host = Some(end);
            for (x, y) in gamma.iter_mut().zip(&g1) {
                *x += scale * y;
            }
            for (x, y) in gamma2.iter_mut().zip(&g2) {
                *x += scale * y;
            }
            Ok(())
        };
        for (r, &rho) in mix.iter().enumerate() {
            rdm::rdm12(
                held.gpu(0),
                p.sets,
                CiLayout::Full,
                &[1.0],
                &part(&self.vectors, r * dim, dim),
                &mut part_mut(&mut self.gamma, 0, a * a),
                &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
                &mut self.scratch,
            )?;
            add(held, self, rho)?;
        }
        let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s_| (r, s_)));
        for ((r, s_), &z) in pairs.zip(zeta) {
            if z == 0.0 {
                continue;
            }
            rdm::trans_rdm12(
                held.gpu(0),
                p.sets,
                CiLayout::Full,
                &part(&self.vectors, s_ * dim, dim),
                &part(&self.vectors, r * dim, dim),
                &mut part_mut(&mut self.gamma, 0, a * a),
                &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
                &mut self.scratch,
            )?;
            add(held, self, z)?;
        }
        let mut end = self.host.take().expect("the host end is home");
        for (host, device) in [
            (&gamma[..], &mut self.gamma),
            (&gamma2[..], &mut self.gamma2),
        ] {
            end = upload_at(held.gpu(0).stream(), host, device, 0, end)?;
        }
        self.host = Some(end);
        let (_, g, _, _) = self.fock(s, manager, held, p)?;
        Ok(g)
    }

    /// L_QD's terms at the orbitals `c` (`n_ao × n_mo` column-major) and the
    /// unit `roots` side by side, both on the host, at the symmetric `w`
    /// (`n²`, `W_MN` at `M + n N`), `mult` the multipliers held, over `p`'s
    /// strings, weights, AO core Hamiltonian, spare sigma and active-space
    /// scratch, `b_rows` the manager's B read back whole; and, for PC, the
    /// cut's dropped modes of each root's eight classes, root after root
    /// (empty for SC).
    #[allow(
        clippy::too_many_arguments,
        reason = "the point, its walk, W and the multipliers"
    )]
    pub fn lagrangian<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, roots): (&[f64], &[f64]),
        w: &[f64],
        mult: &QdMultipliers<'_>,
    ) -> Result<(QdTerms, Vec<usize>)> {
        self.lagrangian_at(
            s,
            manager,
            held,
            p,
            b_rows,
            contraction,
            (c, roots),
            w,
            mult,
            None,
        )
    }

    /// Each root's own SC norms N_k at `(c, roots)` (as
    /// [`QdMoved::lagrangian`] takes them): the root's own entry of
    /// `qd_adjoint::builders` walked as a transition (`sc::transition_norms`),
    /// every class's packed norms in `Class::ALL`'s order, root after root.
    pub fn own_norms<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        (c, roots): (&[f64], &[f64]),
    ) -> Result<Vec<f64>> {
        use crate::nevpt2::qd_adjoint;
        use crate::nevpt2::sc::{Class, perturbers, transition_norms};
        let f = s.functional();
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (dim, nr) = (s.dim(), self.roots);
        self.upload(s, held, b_rows, c, roots)?;
        let gpu = held.gpu(0);
        let built = qd_adjoint::builders(
            gpu,
            &f,
            p.weights,
            (part(&self.h_mo, 0, m * m), part(&self.b_mo, 0, q * m * m)),
            p.sets,
            (&part(&self.vectors, 0, nr * dim), Parity::None),
            &mut self.arrays,
            &mut self.host,
            &mut self.scratch,
        )?;
        let (blocks, pairs) = (built.blocks(), built.pairs());
        let mut out = Vec::new();
        for r in 0..nr {
            for class in Class::ALL {
                let mut into = vec![0.0; perturbers(class, &f.counts)];
                transition_norms(
                    gpu,
                    class,
                    &f.counts,
                    &blocks,
                    &pairs[r * nr + r],
                    BATCH,
                    &mut into,
                    &mut self.host,
                    &mut self.scratch,
                )?;
                out.extend(into);
            }
        }
        Ok(out)
    }

    /// [`QdMoved::lagrangian`] with the weights moving with the roots
    /// (`docs/nevpt2_gradient.md`, "Dynamic weights"): the roots'
    /// energies E_r at C′ first, then w(E) by `dynamic`, then every term
    /// that reads a weight at it (ε and γ_SA in the builders, g_SA and
    /// f^SA, the CI and pair terms); which pairs rotate, Θ's order, is the
    /// point's.
    #[allow(
        clippy::too_many_arguments,
        reason = "the point, its walk, W, the multipliers and the weights' function"
    )]
    pub fn lagrangian_dynamic<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, roots): (&[f64], &[f64]),
        w: &[f64],
        mult: &QdMultipliers<'_>,
        dynamic: DynamicWeights,
    ) -> Result<(QdTerms, Vec<usize>)> {
        self.lagrangian_at(
            s,
            manager,
            held,
            p,
            b_rows,
            contraction,
            (c, roots),
            w,
            mult,
            Some(dynamic),
        )
    }

    /// L_QD's terms at `p`'s weights, or at w(E) of the roots' energies at
    /// C′ under `dynamic`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the point, its walk, W, the multipliers and the weights' function"
    )]
    #[allow(clippy::too_many_lines, reason = "L, term by term")]
    fn lagrangian_at<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, roots): (&[f64], &[f64]),
        w: &[f64],
        mult: &QdMultipliers<'_>,
        dynamic: Option<DynamicWeights>,
    ) -> Result<(QdTerms, Vec<usize>)> {
        use crate::nevpt2::{qd, qd_adjoint};
        let f = s.functional();
        let (m, a, q) = (f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, nr) = (s.dim(), self.roots);
        let mut weights = p.weights.to_vec();
        self.upload(s, held, b_rows, c, roots)?;
        let root = |r: usize| &roots[r * dim..(r + 1) * dim];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();

        // γ_SA at `weights` into `self.gamma` and `self.gamma2`, then the
        // active space and the Fock at C′ there: g_SA and f^SA.
        let fock_at = |this: &mut QdMoved,
                       held: &mut Held<'_>,
                       p: &mut SaPoint<'_, '_, '_>,
                       weights: &[f64]|
         -> Result<_> {
            rdm::rdm12(
                held.gpu(0),
                p.sets,
                CiLayout::Full,
                weights,
                &part(&this.vectors, 0, nr * dim),
                &mut part_mut(&mut this.gamma, 0, a * a),
                &mut part_mut(&mut this.gamma2, 0, a.pow(4)),
                &mut this.scratch,
            )?;
            this.fock(s, manager, held, p)
        };
        let (e_core, mut g, mut f_i, mut f_a) = fock_at(self, held, p, &weights)?;

        // H₀ c′_r over C′'s active space: E_r, the CI terms and the pairs'.
        let end = self.host.take().expect("the host end is home");
        let (h_eff, end) = read(held, &self.integrals[0], a * a, end)?;
        let (eri, end) = read(held, &self.integrals[1], a.pow(4), end)?;
        let mut end = p
            .spare
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, end)?
            .sync()?;
        let mut h_c = Vec::with_capacity(nr * dim);
        for r in 0..nr {
            p.spare.apply(
                held.gpu(0),
                p.sets.0,
                p.sets.1,
                CiLayout::Full,
                &part(&self.vectors, r * dim, dim),
                &mut part_mut(&mut self.sigma, 0, dim),
                &mut self.scratch,
            )?;
            let (hc, back) = read(held, &self.sigma, dim, end)?;
            end = back;
            h_c.extend(hc);
        }
        self.host = Some(end);
        let hc = |r: usize| &h_c[r * dim..(r + 1) * dim];
        let energies: Vec<f64> = (0..nr).map(|r| dot(root(r), hc(r))).collect();

        // The weights moving with the roots: w(E) at C′, and γ_SA, g_SA and
        // f^SA again at them.
        if let Some(dynamic) = dynamic {
            weights = dynamic.weights(&energies);
            (_, g, f_i, f_a) = fock_at(self, held, p, &weights)?;
        }
        let orbital: f64 = g.iter().zip(mult.z_o).map(|(g, z)| g * z).sum();
        let phi: f64 = f_i
            .iter()
            .zip(&f_a)
            .zip(mult.zc)
            .map(|((i, a), z)| (i + a) * z)
            .sum();

        // Σ_MN W_MN C_MN over E(h, B, c_1 … c_n), ε at γ_SA rebuilt.
        let (couplings, dropped) = {
            let gpu = held.gpu(0);
            let built = qd_adjoint::builders(
                gpu,
                &f,
                &weights,
                (part(&self.h_mo, 0, m * m), part(&self.b_mo, 0, q * m * m)),
                p.sets,
                (&part(&self.vectors, 0, nr * dim), Parity::None),
                &mut self.arrays,
                &mut self.host,
                &mut self.scratch,
            )?;
            let blocks = built.blocks();
            let pairs: Vec<_> = built.pairs().into_iter().map(Some).collect();
            match contraction {
                Contraction::Sc => (
                    qd::sc_effective_hamiltonian(
                        gpu,
                        &f.counts,
                        &blocks,
                        &pairs,
                        &[],
                        BATCH,
                        &mut self.host,
                        &mut self.scratch,
                    )?
                    .iter()
                    .map(|e| e.as_ref().map_or(0.0, |e| e.total))
                    .collect::<Vec<f64>>(),
                    Vec::new(),
                ),
                Contraction::Pc => {
                    let got = qd::pc_effective_hamiltonian(
                        gpu,
                        &f.counts,
                        &blocks,
                        &pairs,
                        &[],
                        BATCH,
                        self.floor,
                        &mut self.host,
                        &mut self.host_info,
                        &mut self.scratch,
                        &mut self.info,
                    )?;
                    let dropped = (0..nr)
                        .flat_map(|r| {
                            got[r * nr + r]
                                .as_ref()
                                .map(|e| e.classes.iter().map(|c| c.dropped).collect::<Vec<_>>())
                                .unwrap_or_default()
                        })
                        .collect();
                    (
                        got.iter()
                            .map(|e| e.as_ref().map_or(0.0, |e| e.total))
                            .collect(),
                        dropped,
                    )
                }
            }
        };
        let e_corr: f64 = (0..nr)
            .flat_map(|i| (0..nr).map(move |j| (i, j)))
            .map(|(i, j)| w[i + nr * j] * couplings[i * nr + j])
            .sum();

        let e_cas: f64 = (0..nr).map(|r| w[r + nr * r] * energies[r]).sum();
        let ci: f64 = (0..nr)
            .map(|r| {
                let z = &mult.z_c[r * dim..(r + 1) * dim];
                2.0 * weights[r]
                    * hc(r)
                        .iter()
                        .zip(root(r))
                        .zip(z)
                        .map(|((h, c), z)| (h - energies[r] * c) * z)
                        .sum::<f64>()
            })
            .sum();
        let mut pairs = 0.0;
        let mut rotating = crate::zvector::rotating_pairs(p.weights);
        let mut theta = mult.theta.iter();
        let mut k = 0;
        for r in 0..nr {
            for s_ in r + 1..nr {
                let mut coefficient = mult.zeta[k];
                if rotating.next() == Some(true) {
                    let t = theta.next().expect("a Θ a rotating pair");
                    coefficient += 2.0 * (weights[r] - weights[s_]) * t;
                }
                pairs += coefficient * dot(root(s_), hc(r));
                k += 1;
            }
        }
        Ok((
            QdTerms {
                e_cas,
                e_corr,
                orbital,
                ci,
                pairs,
                phi,
            },
            dropped,
        ))
    }
}

/// PC's floor at [`Sa`]'s points, of S's largest eigenvalue: 2e-2, not
/// [`PC_FLOOR`]. Over the five roots' (SA2's two, SA3's three) eight
/// classes S's spectra together are dense from 1e-7 to 1e-1: at every floor
/// scanned from 1e-7 to 1e-1 some class's largest dropped mode or smallest
/// kept one is within 1.3× of it, but at 2e-2, where the nearest are
/// 1.9× under it and 2.7× over it. At 1e-5 root 2 of SA3 drops a Sir mode
/// at 0.94 of the floor and keeps one at 1.09, and a step of 2⁻¹¹ along its
/// CI lifts the first over it. So no floor here is an order clear of the
/// next mode, and the counts' constancy over every stencil, which the
/// stationarity's generator asserts, is what holds it. A
/// stationarity check differentiates the functional at its floor, so any
/// floor the counts hold still at serves.
pub const SA_PC_FLOOR: f64 = 2e-2;

/// [`qd_walk`] at PC's `floor` in place of [`PC_FLOOR`].
#[allow(
    clippy::too_many_arguments,
    reason = "qd_adjoint's walk, PC's ends and the floor"
)]
pub fn qd_walk_at<H>(
    floor: f64,
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    w: &[f64],
    qd: &crate::nevpt2::qd_adjoint::QdBuilt<'_>,
    bars: &mut [crate::nevpt2::sc_adjoint::EnergyBars<'_>],
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    handoff: &mut crate::nevpt2::qd_adjoint::Handoff<'_>,
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<()>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let (blocks, pairs) = (qd.blocks(), qd.pairs());
    match contraction {
        Contraction::Sc => {
            crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint(
                gpu, &f.counts, &blocks, &pairs, w, BATCH, bars, lambda, handoff, host, scratch,
            )?;
        }
        Contraction::Pc => {
            crate::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                w,
                BATCH,
                floor,
                bars,
                lambda,
                handoff,
                (host, host_info),
                scratch,
                info,
            )?;
        }
    }
    Ok(())
}
