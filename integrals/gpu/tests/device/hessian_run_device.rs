//! `EriManager::hessian_run`, the Hessian's explicit pass over a run of
//! general stores (tier 4), on a skew water in cc-pVDZ / cc-pVDZ-JKFIT.
//! A plan of two steps on GPU 0, as the steps run them: one that builds
//! the manager's B from the host's metric, and a probe.
//!
//! **The run is its stores' calls.** The pass is linear in each store, and
//! each density of a run is its own Γ, so a run of seven seeded random
//! stores, each its own left and right factors, shape, scale and two
//! Coulomb pairs, gives each store's slice the one `EriManager::hessian`
//! gives at that store and pairs alone, Coulomb's and exchange's terms
//! apart. Seven crosses `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES` (six), so
//! the run takes a launch of six densities and one of one. The two differ
//! by the order of the kernels' adds alone (FelizJueves's `kernel_d2eri3`,
//! SEVERAL DENSITIES, against its one-density form), so the bar is path
//! agreement, 1e-10 of each slice's largest element (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). The ERI buffer
//! is the unset key's, 2 GiB, which holds six of these densities a batch.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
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

/// The seed of the stores.
const SEED: u64 = 0x4727;
/// The run's stores: each one's left and right columns and scale.
const STORES: [(usize, usize, f64); 7] = [
    (5, 5, -1.0),
    (5, 10, -1.0),
    (3, 7, 0.5),
    (4, 4, 2.0),
    (5, 10, -1.0),
    (2, 9, -0.25),
    (5, 6, 1.0),
];
/// The Coulomb pairs a store takes.
const PAIRS: usize = 2;
/// The bar, of each slice's largest element.
const BAR: f64 = 1e-10;

/// A water with no symmetry, bohr: `fb-integrals`' kernel tests' own.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    let at = [[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]];
    let atoms = (m.atoms().iter().zip(at))
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

fn bases(m: &Molecule) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    (basis, aux)
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let packed = fb_integrals_host::df_metric::metric(aux);
    let q = aux.nao_sphe() as usize;
    let mut m = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            m[p + q * r] = v;
            m[r + q * p] = v;
        }
    }
    m
}

/// `len` seeded numbers in ±½.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// Every store's host data: the slab, its factors `[L | R]` one after the
/// other, and each pair's fitted vector and symmetric density.
struct Seeded {
    slab: Vec<f64>,
    factors: Vec<f64>,
    fitted: Vec<Vec<f64>>,
    densities: Vec<Vec<f64>>,
}

fn seeded_stores(n: usize, q: usize) -> Vec<Seeded> {
    (STORES.iter().enumerate())
        .map(|(z, &(l, k, _))| {
            let seed = SEED + 16 * z as u64;
            let symmetric = |seed| {
                let a = seeded(seed, n * n);
                (0..n * n)
                    .map(|e| a[e] + a[e / n + n * (e % n)])
                    .collect::<Vec<f64>>()
            };
            Seeded {
                slab: seeded(seed, q * l * k),
                factors: seeded(seed + 1, n * (l + k)),
                fitted: (0..PAIRS).map(|i| seeded(seed + 2 + i as u64, q)).collect(),
                densities: (0..PAIRS).map(|i| symmetric(seed + 8 + i as u64)).collect(),
            }
        })
        .collect()
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    least: (usize, usize),
    stores: Vec<Seeded>,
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
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), s.least, budget);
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

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    /// Every store's factors, then every pair's density, on gpu0, each
    /// with its staging.
    factors: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    densities: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    /// The run's terms, Coulomb's and exchange's, a slice a store.
    run: [Vec<f64>; 2],
    /// Each store's own call's terms, laid out as the run's.
    singles: [Vec<f64>; 2],
}

#[derive(Clone, Copy)]
struct Probe;

/// `data` up into `to` through its staging, of its length, waited on.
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
        let n = s.dims.n_ao;
        let n_atom = s.basis.natoms() as usize;
        let end = EriManager::hessian_scratch(&s.dims, n_atom, PAIRS, (0, 0));
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let columns: usize = STORES.iter().map(|(l, k, _)| l + k).sum();
        let densities = STORES.len() * PAIRS * n * n;
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        let terms = STORES.len() * (3 * n_atom).pow(2);
        Ok(ProbeOutput {
            factors: staged(n * columns),
            densities: staged(densities),
            run: [vec![0.0; terms], vec![0.0; terms]],
            singles: [vec![0.0; terms], vec![0.0; terms]],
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
        let n = dims.n_ao;
        let slice = (3 * s.basis.natoms() as usize).pow(2);
        let eri = &view.read(EriS).manager;
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let factors: Vec<f64> = s.stores.iter().flat_map(|x| x.factors.clone()).collect();
        let densities: Vec<f64> = (s.stores.iter())
            .flat_map(|x| x.densities.concat())
            .collect();
        up(held.gpu(0), &mut out.factors, &factors)?;
        up(held.gpu(0), &mut out.densities, &densities)?;
        let (f_dev, d_dev) = (&out.factors.0, &out.densities.0);
        let mut at = 0;
        let stores: Vec<Store<'_>> = (STORES.iter().zip(&s.stores))
            .map(|(&(l, k, scale), x)| {
                let store = Store::new(
                    &x.slab[..],
                    part(f_dev, at, n * l),
                    part(f_dev, at + n * l, n * k),
                    scale,
                );
                at += n * (l + k);
                store
            })
            .collect();
        let pairs: Vec<Vec<_>> = (s.stores.iter().enumerate())
            .map(|(z, x)| {
                (0..PAIRS)
                    .map(|i| {
                        let density = part(d_dev, n * n * (PAIRS * z + i), n * n);
                        (&x.fitted[i][..], density)
                    })
                    .collect()
            })
            .collect();

        // The run, in one call.
        let run: Vec<_> = stores
            .iter()
            .zip(&pairs)
            .map(|(s, p)| (*s, &p[..]))
            .collect();
        let [j, k] = &mut out.run;
        eri.hessian_run(dims, b, held, &mut h_scratch, &run, (j, Some(k)))?;

        // Each store's own call.
        let [j, k] = &mut out.singles;
        for (z, (store, pairs)) in run.iter().enumerate() {
            eri.hessian(
                dims,
                b,
                held,
                &mut h_scratch,
                pairs,
                *store,
                HessianInto {
                    three_center: &mut j[slice * z..slice * (z + 1)],
                    exchange: Some(&mut k[slice * z..slice * (z + 1)]),
                    gradient: None,
                    cross: None,
                    localized: None,
                },
            )?;
        }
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

fn largest(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// A run of seven general stores against each store's own
/// `EriManager::hessian` call, Coulomb's and exchange's terms apart (the
/// module docs).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_run_of_general_stores_is_each_stores_own_hessian() {
    let m = water();
    let (basis, aux) = bases(&m);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let widest = (
        STORES.iter().map(|s| s.0).max().unwrap(),
        STORES.iter().map(|s| s.1).max().unwrap(),
    );
    let least = EriManager::three_center_least(&dims, &aux, widest, PAIRS, 1);
    let slice = (3 * basis.natoms() as usize).pow(2);
    let bus = Arc::new(Run {
        ledger: Ledger::new(
            Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
            Backing::Real,
            vec![0],
            false,
        ),
        locks: Locks::new(&[0]),
        shared: Shared {
            metric: metric(&aux),
            stores: seeded_stores(n, q),
            basis,
            aux,
            dims,
            least,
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
    let probe = plan.output(Probe);
    for (t, name) in ["coulomb", "exchange"].iter().enumerate() {
        for z in 0..STORES.len() {
            let (run, single) = (
                &probe.run[t][slice * z..slice * (z + 1)],
                &probe.singles[t][slice * z..slice * (z + 1)],
            );
            let scale = largest(single);
            let worst = largest(
                &run.iter()
                    .zip(single)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            );
            println!("{name} store {z}: {:.1e} of {scale:.2e}", worst / scale);
            assert!(
                scale > 0.0,
                "{name} store {z}: the single call's term is zero"
            );
            assert!(
                worst <= BAR * scale,
                "{name} store {z}: the run is off its own call by {worst:.3e}, past {:.3e}",
                BAR * scale
            );
        }
    }
}
