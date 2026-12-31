//! Builds the NEVPT2 Lagrangian's test point, shared by its tests.
//!
//! It is `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), 3
//! core and 17 virtual orbitals, at its converged one-root CASSCF's orbitals
//! with the correlated core (orbitals 1 and 2) and the virtuals each mixed
//! by a fixed random rotation ([`MIXED_SEEDS`], as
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

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::rdm;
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
    ActiveSpaceInto, ActiveSpaceScratch, Bases, EriDims, EriManager, PassSize, pair_columns,
};
use fb_recipes::einsum::{Block, permute};

use super::{Carved, Tables, fd};
use crate::canonical;
use crate::dynamic_weights::DynamicWeights;
use crate::fock::{self, Matrices};
use crate::hessian::{Hessian, host_len, store_len};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Response};
use crate::zvector::response_tolerance_for;

/// The seeds of the correlated core's and the virtuals' rotations.
pub const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The active electrons of each spin.
pub const ELECTRONS: (usize, usize) = (2, 2);
/// The CASCI's relative residual and its iterations.
const CI_TOLERANCE: f64 = 1e-12;
const CI_ITERATIONS: usize = 200;
/// [`Cas::tight`]'s relative residual, 6.9e-13 Eh: about 900 roundings of
/// the active space's H, which is at most 6.9 Eh with the core's −69 Eh out.
const TIGHT_CI_TOLERANCE: f64 = 1e-13;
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
    pub fn load() -> Self {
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
        let size = |key: &str| usize::try_from(doc[key].as_u64().expect("a size")).expect("a size");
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
        Self {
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
            Bases::new(&s.basis, &s.aux),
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
    #[expect(
        clippy::cast_sign_loss,
        reason = "test code: an AO index is not negative"
    )]
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize);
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
///
/// # Errors
/// The download's.
pub fn read(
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

/// f = F^I + F^A, `m²`, into `into`.
fn fock_sum(
    gpu: &GpuResources,
    m: usize,
    matrices: &Matrices<'_>,
    into: &mut DeviceBuf<f64>,
) -> Status {
    let square = Block::whole(&[m * m]);
    for (from, kept) in [(&matrices.inactive, 0.0), (&matrices.active, 1.0)] {
        let from = part(from, 0, m * m);
        permute(gpu, 1.0, (&from, &square), kept, (&mut *into, &square))?;
    }
    Ok(())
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
    tight: bool,
    layouts: Option<(Tables, CiSolver, Response, SigmaSpans)>,
}

/// Holds the point [`Cas::run`] hands the test.
///
/// It has on gpu0 the canonical orbitals C (`n_ao × n_mo`), h and B over
/// every orbital (`[p][q]` and `[p][q][Q]`) and the AO core Hamiltonian, the
/// root, unit, and its strings; the root's energy (E_core included), the
/// CASSCF's orbital gradient and H's diagonal over the packed pairs on the
/// host; H̃ at the root's RDMs; a spare sigma over the strings, the test's
/// own; the integrals on the host; and the staging.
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
    /// The active space's scratch and host slab, for the NEVPT2 tests'
    /// `Moved::lagrangian`.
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
    ) -> Result<Self> {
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
        Ok(Self {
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
            tight: false,
            layouts: Some((tables, ci, response, spare)),
        })
    }

    /// The point with its root solved to [`TIGHT_CI_TOLERANCE`] over H
    /// without E_core, whose rounding is then the active space's alone: for
    /// a guard that divides the root's error by a small gap.
    #[must_use]
    pub fn tight(mut self) -> Self {
        self.tight = true;
        self
    }

    /// The manager's `(device, pinned)` bytes the point takes beside
    /// `lambda_least` at every orbital: its active space's and its J/K
    /// calls'.
    pub fn demands<E>(s: &Shared<E>) -> (usize, usize) {
        let w = &s.water;
        let (m, a) = (w.n_mo, w.n_act);
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(w.n_core + a), 1), PassSize::new(2, RING));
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
    #[expect(clippy::too_many_lines, reason = "the point, step by step")]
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
        let (constant, tolerance) = if self.tight {
            (0.0, TIGHT_CI_TOLERANCE)
        } else {
            (e_core, CI_TOLERANCE)
        };
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), constant, &h_eff, &eri, back)?
            .sync()?;
        let mut solving = ci.carve(lease);
        let started = std::time::Instant::now();
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (tolerance, CI_ITERATIONS),
            None,
            &mut part_mut(&mut self.vector, 0, dim),
        )?;
        println!("the CASCI solve: {:.2} s", started.elapsed().as_secs_f64());
        let energies = [roots.energies[0] + (e_core - constant)];
        if self.tight {
            staging = t
                .sigma
                .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging)?
                .sync()?;
        }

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
            fock_sum(gpu, m, &matrices, &mut self.fsum)?;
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

/// Sets up the state-averaged water.
///
/// It is taken at `casscf_fock.json`'s geometry, cc-pVDZ / cc-pVDZ-JKFIT,
/// CAS(4,4), all-electron, a state average over `weights` converged in the
/// test by `fb_mcscf::solve` to ‖g‖ < 1e-8, the roots `fb_ci`'s solver's,
/// from the committed point [`SA_POINTS`] names for the weights, or from
/// [`Water`]'s mixed orbitals ([`Sa::full_solve`]); then the core and the
/// virtuals canonicalized over f^SA = F^I + F^A(γ_SA) by
/// `fb_mcscf::canonical`, explicitly, as the inactive multipliers need; then
/// h, B, the active space, the Fock at γ_SA, its gradient, H and H̃ at the
/// weights there, handed to the test's closure as an [`SaPoint`].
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

/// Holds the state-averaged point [`Sa::run`] hands the test.
///
/// It has on gpu0 the canonical C, h and B over every orbital, the AO core
/// Hamiltonian and the roots side by side, with their strings; on the host
/// the weights, the roots' energies (E_core included), γ_SA (`n_act²`), f^SA
/// (`n_mo²`, column-major), the SA gradient and H's diagonal over the packed
/// pairs, and C, h and B, and the solve's C; H̃ at the weights; a spare
/// sigma, the staging and the active space's scratch.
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

/// Sets the gradient tolerance of the SA solve, and its macro iterations.
///
/// SA3 from the one-root orbitals is at |g| 1.5e-7 after the default 50; the
/// point is taken at 1e-8: the Lagrangian's multipliers are solved for
/// whatever g_SA is, and its residual enters a gradient only as g_SA · Z.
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

/// Lists the SA solve's committed starts: each point's file stem under
/// `tests/data/`, its weights and its dynamic weights' β (Eh⁻¹, 0 for fixed
/// weights).
///
/// `<stem>_c.npy` is the solve's C before the canonicalization (`n_ao ×
/// n_mo`), `<stem>_ci.npy` its roots (`dim × roots`), each solved from
/// [`Water`]'s mixed orbitals to [`SA_POINT_TOL_GRAD`] by
/// `sa_points_device.rs`'s generator, under [`fd`]'s guard. The solve is
/// still run from them, to its own tolerance, so a stale file shows in its
/// iterations or fails its assert.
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
    ) -> Result<Self> {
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
        Ok(Self {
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
    pub fn converged_to(mut self, tolerance: f64) -> Self {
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
    pub fn dynamic(mut self, dynamic: DynamicWeights) -> Self {
        self.dynamic = Some(dynamic);
        self
    }

    /// The solve started from [`Water`]'s mixed one-root orbitals and the
    /// CI solver's own guesses, in place of the committed point: the full
    /// solve, a hundred-odd macro iterations at the equal-weight SA3.
    #[must_use]
    pub fn full_solve(mut self) -> Self {
        self.from_one_root = true;
        self
    }

    /// The solve started from `c` (`n_ao × n_mo`, the tree's AO order)
    /// and the CI solver's own guesses, in place of the committed point.
    #[must_use]
    pub fn started_at(mut self, c: Vec<f64>) -> Self {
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
    pub fn gauged(mut self, seeds: [u64; 2]) -> Self {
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
    #[expect(clippy::too_many_lines, reason = "the point, step by step")]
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
            staging = upload_at(held.gpu(0).stream(), &host, &mut self.roots, 0, back)?;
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
            fock_sum(gpu, m, &matrices, &mut self.fsum)?;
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
            // carried into the roots and γ_SA, Γ_SA.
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
                staging = upload_at(held.gpu(0).stream(), &host, &mut self.c, 0, back)?;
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
