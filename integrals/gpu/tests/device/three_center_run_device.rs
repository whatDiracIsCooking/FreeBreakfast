//! `EriManager::three_center_run` and `EriManager::fit` over several
//! stores against one partner, the derivative pass of several adjoints at
//! once (tier 4), against each adjoint's own pass: on water and on
//! decapentaene in cc-pVDZ / cc-pVDZ-JKFIT, and on ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6, g
//! shells on the zinc and l = 7 and 8 in its fitting set. A plan of two
//! steps on every GPU, as the steps run them: one that builds the
//! manager's B from the host's metric, and a probe.
//!
//! **The adjoints** are three, a QD state's, its coupling's and one more,
//! at the same orbitals: each a seeded unfitted store of `n_occ × n_mo`
//! columns against the same factors, the store its one partner T plus a
//! seeded correction (the MP2 and CASSCF stores are T plus one), and four
//! seeded Coulomb pairs of its own, as the CASSCF Lagrangian's are. The
//! shared pass fits the three stores in one call, T's chunks solved once,
//! and runs one `three_center_run` over them, `ssgeri3`'s several-density
//! form contracting the derivative integrals once with the three Γ. Each
//! adjoint's own pass is a fit of its store against T and a
//! `three_center`.
//!
//! **The bar, one run, 1e-12 of each quantity's largest element.** The two
//! paths form the same fp64 products: the fit's chunks are the same
//! triangular solves of the same columns, its weight a sum over the same
//! columns, Γ the same gemms, and the kernels' terms the same integrals
//! times the same Γ, summed in another order by the atomic adds and the
//! several-density form's loop. The difference is rounding, a few ε times
//! the sums' magnitudes over their largest element, which the seeded
//! inputs keep of order one (`docs/testing.md`, "Acceptance criteria: one
//! run, a bar from analysis").
//!
//! **A store's two parts.** On water at the least `[eri] mem_per_gpu`,
//! many aux batches, two of the adjoints' fitted stores run with device
//! parts of no rows p, a leading third of them and every row, against
//! the run of none, the slabs on the host: on one GPU, and on two logical
//! GPUs of one card, where the other GPU's device rows cross through
//! gpu0. A copy changes no double, so the terms differ by the kernels'
//! atomic adds' order alone, a few ε of the term's largest element, well
//! inside the bar of `‖Δg‖_∞ ≤ 1e-10 ‖g‖_∞` the device store's
//! prototype set.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::testing::{Seeded, fast_tests};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_core_gpu::testing;
use fb_integrals::df_eri::{
    Bases, Columns, EriDims, EriManager, FitOf, Past, ResidentScratch, RunDensity, Store,
    ThreeCenterInto,
};

/// The seed of the inputs.
const SEED: u64 = 0x4846;
/// The adjoints.
const ADJOINTS: usize = 3;
/// The occupied columns of the stores' left factor.
const N_OCC: usize = 6;
/// The Coulomb pairs an adjoint takes.
const PAIRS: usize = 4;
/// The bar, of each quantity's largest element.
const BAR: f64 = 1e-12;
/// The densities of a run over two-part stores.
const TWO: usize = 2;
/// The bar of a run over two-part stores, of its term's largest element.
const PARTS_BAR: f64 = 1e-10;

/// The orbital and aux bases of `xyz` (under `tests/data/`) in `basis` /
/// `aux`.
fn bases(xyz: &str, basis: &str, aux: &str) -> (BasisSet, BasisSet) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(xyz);
    let m = fb_io::xyz::read_xyz(&path, 0, 1).expect("an XYZ");
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
    (
        place(fb_io::basis::resolve_basis(basis).unwrap()),
        place(fb_io::basis::resolve_aux_basis(aux).unwrap()),
    )
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let q = aux.nao_sphe() as usize;
    let mut m = fb_integrals_host::df_metric::metric(aux);
    m.resize(q * q, 0.0);
    unpack_lower(q, &mut m);
    m
}

/// `len` seeded numbers in ±½ (xorshift64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut stream = Seeded::xorshift64(seed);
    (0..len).map(|_| 0.5 * stream.next_f64()).collect()
}

/// The host's inputs: the partner T, every adjoint's unfitted store one
/// after the other, the factors `[L | R]`, and each adjoint's pairs'
/// fitted vectors and symmetric densities, adjoint by adjoint.
struct Inputs {
    partner: Vec<f64>,
    stores: Vec<f64>,
    factors: Vec<f64>,
    fitted: Vec<Vec<f64>>,
    densities: Vec<f64>,
}

fn inputs(n: usize, q: usize) -> Inputs {
    let m = q * N_OCC * n;
    let partner = seeded(SEED, m);
    let stores = (0..ADJOINTS)
        .flat_map(|z| {
            let r = seeded(SEED + 1 + z as u64, m);
            partner
                .iter()
                .zip(r)
                .map(|(t, r)| t + 0.5 * r)
                .collect::<Vec<_>>()
        })
        .collect();
    let symmetric = |seed| {
        let a = seeded(seed, n * n);
        (0..n * n)
            .map(|e| a[e] + a[e / n + n * (e % n)])
            .collect::<Vec<f64>>()
    };
    Inputs {
        partner,
        stores,
        factors: seeded(SEED + 16, n * (N_OCC + n)),
        fitted: (0..ADJOINTS * PAIRS)
            .map(|i| seeded(SEED + 32 + i as u64, q))
            .collect(),
        densities: (0..ADJOINTS * PAIRS)
            .flat_map(|i| symmetric(SEED + 64 + i as u64))
            .collect(),
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    least: (usize, usize),
    inputs: Inputs,
    mem_per_gpu: Option<u64>,
    /// Whether the probe runs the two-part stores' runs alone.
    parts: bool,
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
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            s.least,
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// One path's results on the host: the fitted stores, the weights and the
/// three-center terms, adjoint after adjoint.
#[derive(Default)]
struct Path {
    stores: Vec<f64>,
    w: Vec<f64>,
    three_center: Vec<f64>,
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    factors: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    densities: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    /// The shared pass's and each adjoint's own.
    shared: Path,
    alone: Path,
    /// With `parts`, the fitted stores of [`TWO`] adjoints on gpu0, and
    /// the run's terms at each of [`cuts`]' device parts.
    slabs: Option<(DeviceBuf<f64>, Option<PinnedBuf<f64>>)>,
    terms: Vec<Vec<f64>>,
    /// The pass's batch width.
    width: usize,
}

/// The device parts of the two-part runs, in rows p of `n`: none, a
/// leading third and every row.
fn cuts(n: usize) -> [usize; 3] {
    [0, n / 3, n]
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

/// The probe's three scratches, at their starts: the fit's, then one
/// adjoint's pass at its pairs, then the shared pass at every adjoint's.
fn scratches(dims: &EriDims, n_atom: usize) -> [(usize, usize); 3] {
    let fit = EriManager::fit_scratch(dims, Past::NONE);
    let one = EriManager::three_center_scratch(dims, n_atom, PAIRS, fit.into());
    [
        fit,
        one,
        EriManager::three_center_scratch(dims, n_atom, ADJOINTS * PAIRS, one.into()),
    ]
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
        let end = scratches(&s.dims, n_atom)[2];
        for g in 0..budget.gpus() {
            budget.scratch(g, Kind::Device, end.0);
            budget.scratch(g, Kind::Pinned, end.1);
        }
        lock_eri_and_every_gpu(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            factors: staged(n * (N_OCC + n)),
            densities: staged(ADJOINTS * PAIRS * n * n),
            shared: Path::default(),
            alone: Path::default(),
            slabs: s.parts.then(|| staged(TWO * s.dims.n_aux * N_OCC * n)),
            terms: Vec::new(),
            width: 0,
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
        let (dims, b) = (&s.dims, Bases::new(&s.basis, &s.aux));
        let (n, q) = (dims.n_ao, dims.n_aux);
        let len = 3 * s.basis.natoms() as usize;
        let at = scratches(dims, s.basis.natoms() as usize);
        let x = &s.inputs;
        let eri = &view.read(EriS).manager;
        up(held.gpu(0), &mut out.factors, &x.factors)?;
        up(held.gpu(0), &mut out.densities, &x.densities)?;
        let (f_dev, d_dev) = (&out.factors.0, &out.densities.0);
        let (left, right) = (part(f_dev, 0, n * N_OCC), part(f_dev, n * N_OCC, n * n));
        let pairs: Vec<Vec<_>> = (0..ADJOINTS)
            .map(|z| {
                (0..PAIRS)
                    .map(|i| {
                        let p = PAIRS * z + i;
                        (&x.fitted[p][..], part(d_dev, n * n * p, n * n))
                    })
                    .collect()
            })
            .collect();
        let mut fit = ResidentScratch::new(scratch, Past::NONE);
        let per = q * N_OCC * n;

        if let Some(slabs) = out.slabs.as_mut() {
            // Two adjoints' fitted stores, on the host and up on gpu0.
            let mut stores = x.stores[..TWO * per].to_vec();
            let mut w = vec![0.0; TWO * q * q];
            eri.fit(
                dims,
                held,
                &mut fit,
                usize::MAX,
                FitOf::host(&mut stores, &x.partner),
                &mut w,
            )?;
            up(held.gpu(0), slabs, &stores)?;
            let dev = &slabs.0;
            // A run at each device part, its leading `m` rows p on gpu0, in
            // one scratch at the run's pairs.
            let mut all = ResidentScratch::new(scratch, at[1].into());
            for m in cuts(n) {
                let row = q * N_OCC;
                let run: Vec<_> = (0..TWO)
                    .map(|z| {
                        let device = (m > 0).then(|| part(dev, per * z, row * m));
                        let host = &stores[per * z + row * m..per * (z + 1)];
                        RunDensity {
                            store: Store::new((device, host), left, right, -1.0),
                            coulomb: &pairs[z][..],
                        }
                    })
                    .collect();
                let mut term = vec![0.0; TWO * len];
                eri.three_center_run(dims, b, held, &mut all, &run, &mut term)?;
                out.terms.push(term);
            }
            out.width = eri.gradient_width();
            return Ok(());
        }

        // Each adjoint's own pass.
        let alone = &mut out.alone;
        alone.stores.clone_from(&x.stores);
        alone.w = vec![0.0; ADJOINTS * q * q];
        alone.three_center = vec![0.0; ADJOINTS * len];
        let mut one = ResidentScratch::new(scratch, at[0].into());
        for (z, ((slab, w), term)) in (alone.stores.chunks_exact_mut(per))
            .zip(alone.w.chunks_exact_mut(q * q))
            .zip(alone.three_center.chunks_exact_mut(len))
            .enumerate()
        {
            eri.fit(
                dims,
                held,
                &mut fit,
                usize::MAX,
                FitOf::host(slab, &x.partner),
                w,
            )?;
            let at = RunDensity::new(Store::new(&*slab, left, right, -1.0), &pairs[z]);
            eri.three_center(dims, b, held, &mut one, at, ThreeCenterInto::whole(term))?;
        }

        // The shared pass: one fit of the three stores against T, one run.
        let shared = &mut out.shared;
        shared.stores.clone_from(&x.stores);
        shared.w = vec![0.0; ADJOINTS * q * q];
        shared.three_center = vec![0.0; ADJOINTS * len];
        eri.fit(
            dims,
            held,
            &mut fit,
            usize::MAX,
            FitOf::host(&mut shared.stores, &x.partner),
            &mut shared.w,
        )?;
        let run: Vec<_> = (shared.stores.chunks_exact(per).zip(&pairs))
            .map(|(slab, p)| RunDensity {
                store: Store::new((None, slab), left, right, -1.0),
                coulomb: &p[..],
            })
            .collect();
        let mut all = ResidentScratch::new(scratch, at[1].into());
        eri.three_center_run(dims, b, held, &mut all, &run, &mut shared.three_center)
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
    fb_core::primitives::max_abs(v)
}

/// The shared pass against each adjoint's own on `xyz` in `basis` / `aux`
/// (the module docs).
/// `check` of the probe's output and `n_aux` on `xyz` in `basis` / `aux`,
/// on a GPU on each device of `devices`, at `[eri] mem_per_gpu`, the
/// two-part runs alone with `parts`.
fn probe_on(
    (xyz, basis, aux): (&str, &str, &str),
    devices: &[i32],
    (mem_per_gpu, parts): (impl FnOnce(&EriDims) -> Option<u64>, bool),
    check: impl FnOnce(&ProbeOutput, usize),
) {
    let (basis, aux) = bases(xyz, basis, aux);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let least = EriManager::three_center_least(&dims, &aux, Columns::new(N_OCC, n), PAIRS, 1);
    let bus = Arc::new(Run {
        ledger: testing::ledger(devices).unwrap(),
        locks: Locks::new(devices),
        shared: Shared {
            metric: metric(&aux),
            inputs: inputs(n, q),
            mem_per_gpu: mem_per_gpu(&dims),
            parts,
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
    check(&plan.output(Probe), q);
}

/// The shared pass against each adjoint's own on `xyz` in `basis` / `aux`
/// (the module docs).
fn shared_pass_is_each_adjoints_own(xyz: &str, basis: &str, aux: &str) {
    probe_on((xyz, basis, aux), &[0], (|_| None, false), |probe, _| {
        shared_pass_checks(probe);
    });
}

/// The two-part runs against the run of none on water, on a GPU on each
/// device of `devices`, at `times` the least `[eri] mem_per_gpu` (the
/// module docs).
fn parts_are_the_all_host_run(devices: &[i32], times: u64) {
    let least = |d: &EriDims| Some(times * EriManager::least_mem_per_gpu(d, 1, 2));
    let water = ("h2o.xyz", "cc-pvdz", "cc-pvdz-jkfit");
    probe_on(water, devices, (least, true), |probe, q| {
        println!(
            "{} GPU(s): aux batches of at most {} rows of {q}",
            devices.len(),
            probe.width
        );
        assert!(
            0 < probe.width && 4 * probe.width < q,
            "many aux batches, so a batch's rows start past the first"
        );
        let host = &probe.terms[0];
        let len = host.len() / TWO;
        for (m, term) in ["a third of the rows", "every row"]
            .iter()
            .zip(&probe.terms[1..])
        {
            for z in 0..TWO {
                let (got, want) = (&term[len * z..][..len], &host[len * z..][..len]);
                let scale = largest(want);
                let worst = largest(&got.iter().zip(want).map(|(x, y)| x - y).collect::<Vec<_>>());
                println!(
                    "{m} on gpu0, density {z}: {:.1e} of {scale:.2e}",
                    worst / scale
                );
                assert!(scale > 0.0, "density {z}: the host run's term is zero");
                assert!(
                    worst <= PARTS_BAR * scale,
                    "{m} on gpu0, density {z}: off the host run by {worst:.3e}, past {:.3e}",
                    PARTS_BAR * scale
                );
            }
        }
    });
}

/// The shared pass's results against each adjoint's own.
fn shared_pass_checks(probe: &ProbeOutput) {
    let (a, s) = (&probe.alone, &probe.shared);
    for (what, got, want) in [
        ("fitted store", &s.stores, &a.stores),
        ("weight", &s.w, &a.w),
        ("three-center term", &s.three_center, &a.three_center),
    ] {
        let per = want.len() / ADJOINTS;
        for (z, (got, want)) in got
            .chunks_exact(per)
            .zip(want.chunks_exact(per))
            .enumerate()
        {
            let scale = largest(want);
            let worst = largest(&got.iter().zip(want).map(|(x, y)| x - y).collect::<Vec<_>>());
            println!("{what}, adjoint {z}: {:.1e} of {scale:.2e}", worst / scale);
            assert!(scale > 0.0, "{what}, adjoint {z}: its own pass's is zero");
            assert!(
                worst <= BAR * scale,
                "{what}, adjoint {z}: the shared pass is off its own by {worst:.3e}, past {:.3e}",
                BAR * scale
            );
        }
    }
    let len = s.three_center.len() / ADJOINTS;
    assert!(
        largest(
            &(s.three_center[..len].iter())
                .zip(&s.three_center[len..2 * len])
                .map(|(x, y)| x - y)
                .collect::<Vec<_>>()
        ) > 1e-3 * largest(&s.three_center[..len]),
        "the adjoints' terms differ"
    );
}

/// Water in cc-pVDZ / cc-pVDZ-JKFIT (the module docs): the gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_shared_pass_on_water_is_each_adjoints_own() {
    shared_pass_is_each_adjoints_own("h2o.xyz", "cc-pvdz", "cc-pvdz-jkfit");
}

/// Decapentaene in cc-pVDZ / cc-pVDZ-JKFIT (the module docs). Slow
/// (`docs/testing.md`, "Slow cases"): twelve atoms' passes;
/// `the_shared_pass_on_water_is_each_adjoints_own` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_shared_pass_on_decapentaene_is_each_adjoints_own() {
    if fast_tests() {
        return;
    }
    shared_pass_is_each_adjoints_own("decapentaene.xyz", "cc-pvdz", "cc-pvdz-jkfit");
}

/// ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6, g shells on the zinc and l = 7 and
/// 8 in its fitting set, through the several-density kernels' top classes
/// (the module docs). Slow (`docs/testing.md`, "Slow cases"): about 30 s
/// on an H100, the two passes over the larger sets;
/// `the_shared_pass_on_water_is_each_adjoints_own` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_shared_pass_at_g_and_l_8_is_each_adjoints_own() {
    if fast_tests() {
        return;
    }
    shared_pass_is_each_adjoints_own("znh2.xyz", "cc-pvtz", "cc-pvtz-accd-6-6");
}

/// Two adjoints' stores with device parts of none, a leading third of the
/// rows p and every row, on one GPU, against the run of none (the module
/// docs).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_run_over_two_part_stores_is_the_all_host_run() {
    parts_are_the_all_host_run(&[0], 1);
}

/// The same on two logical GPUs of one card: the second GPU's batches
/// take their device rows through gpu0 (the module docs), at four times
/// the least limit, which the copies of the densities and factors on the
/// second GPU need beside a batch.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_run_over_two_part_stores_on_two_gpus_of_one_card_is_the_all_host_run() {
    parts_are_the_all_host_run(&[0, 0], 4);
}
