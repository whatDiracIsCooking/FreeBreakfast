//! `EriManager::transform_derivative`, the fitted derivative of B's orbital
//! block in the half gauge, and `EriManager::transform_derivative_response`,
//! in the fit's whole response (tier 4), on a skew water (no symmetry to
//! hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT, unscreened, at seeded factors
//! of three and five columns (`data/transform_derivative_reference.py`)
//! and at a seeded orthonormal C over every MO
//! (`data/transform_derivative_response_reference.py`). Each run
//! is a plan of two steps on GPU 0, or on every GPU of a list, as the
//! steps run them: one that builds the manager's B from the host's metric,
//! and a probe that calls the transform, carrying each run's blocks out.
//!
//! **The bar** is `n_aux n_ao ε κ(L)` of the largest element, κ(L) the
//! tree's metric's Cholesky factor's condition number (1.56e3 here, from
//! the reference): each element of `T^[x] − ½ M^x c` is two gemms' sums of
//! at most `n_ao` and `n_aux` terms, which the triangular solve carries
//! through `L⁻¹`, amplifying their rounding by at most κ(L), and both
//! sides of each comparison round so. It is 9.6e-10 of the largest
//! element, 27.8.
//!
//! - **Against PySCF.** Every coordinate's block against the reference's,
//!   libcint's derivative integrals carried by the same factors and solved
//!   on the host in the same gauge: the same approximation, the integrals
//!   from another code.
//! - **The sum over the atoms per axis** is zero: the integrals and the
//!   metric are translationally invariant, and so is c, so the sum is zero
//!   by the arithmetic alone and holds the walk's centres and signs.
//! - **One atom a run at the narrowest buffer** against every atom in one
//!   run with the buffer unset: the least `[eri] mem_per_gpu` that holds
//!   the call (a batch of one aux row), so each run's aux atoms outside
//!   it build only the cells with a shell on its atom.
//! - **Every GPU against one.** Over two logical GPUs of one card (tier
//!   4) and two devices (tier 5), each GPU summing its share of B's rows
//!   into c, against the same plan on one GPU.
//! - **A batch of atoms a call, and a call again.** Two calls in one step,
//!   over two runs of atoms that partition the molecule, against one call
//!   over every atom; and the call made twice over every atom in one step,
//!   its records formed once, against itself. The kernels add their
//!   sub-cells by atomics, so a call agrees with another to the order of
//!   those adds, within the bar.
//! - **The whole response against the central differences.** `r^x` at
//!   both factors C along the reference's two coordinates against
//!   `L⁻¹ (ΔT − ΔM c)`, the Richardson differences of the unfitted
//!   integrals at fixed C and of the metric, not of the fitted B, which is
//!   in the Cholesky factor's gauge.
//! - **The narrowest batch and two GPUs** give the plain call's `r^x`.
//! - **The whole block's ov block is the ov call's**, in either gauge: C's
//!   first five columns against the rest.
//! - **On the derivative J/K's walk** (`jk_derivative_and_transform`) the
//!   half gauge is the transform alone's, with a joined aux block wider
//!   than W's scratch takes, so W runs over its functions a run at a time.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;

/// A reference's case.
#[derive(Clone)]
struct Case {
    molecule: Molecule,
    blocks: (usize, usize),
    /// κ(L) of the tree's metric.
    kappa: f64,
    /// The factors, `n_ao × n_left` and `n_ao × n_right`, and the blocks,
    /// `n_aux × n_right × n_left` a coordinate, those of `coords`.
    left: Vec<f64>,
    right: Vec<f64>,
    bx: Vec<f64>,
    coords: Vec<usize>,
    /// The fit's whole response, `transform_derivative_response`'s gauge,
    /// rather than the half gauge.
    response: bool,
    /// The half gauge on the derivative J/K's walk
    /// (`EriManager::jk_derivative_and_transform`, at [`JK_FACTORS`] of
    /// the left block's columns), rather than the transform alone.
    rider: bool,
}

/// The rider's derivative J/K's factor: the left block's first columns.
const JK_FACTORS: usize = 5;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// A manifest and its molecule.
fn manifest(name: &str) -> (serde_json::Value, Molecule) {
    let c: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join(name)).expect("the manifest"))
            .expect("the manifest is JSON");
    let atoms = c["atoms"]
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
    (c, Molecule::new(atoms, 0, 1))
}

/// The array a manifest names under `key`.
fn read(c: &serde_json::Value, key: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(c[key].as_str().expect("a file")))
        .expect("the array")
        .data
}

/// `c[key]` as a count.
fn count(c: &serde_json::Value, key: &str) -> usize {
    c[key].as_u64().expect("a count") as usize
}

/// `transform_derivative.json`'s case, every coordinate.
fn case() -> Case {
    let (c, molecule) = manifest("transform_derivative.json");
    let n_atom = molecule.atoms().len();
    Case {
        molecule,
        blocks: (count(&c, "n_left"), count(&c, "n_right")),
        kappa: c["kappa_l"].as_f64().expect("κ(L)"),
        left: read(&c, "left"),
        right: read(&c, "right"),
        bx: read(&c, "bx"),
        coords: (0..3 * n_atom).collect(),
        response: false,
        rider: false,
    }
}

/// `transform_derivative_response.json`'s case: both factors its C, and
/// its two coordinates' blocks.
fn response_case() -> Case {
    let (c, molecule) = manifest("transform_derivative_response.json");
    let n_mo = count(&c, "n_mo");
    let mo = read(&c, "c");
    Case {
        molecule,
        blocks: (n_mo, n_mo),
        kappa: c["kappa_l"].as_f64().expect("κ(L)"),
        left: mo.clone(),
        right: mo,
        bx: read(&c, "rx"),
        coords: (c["coordinates"].as_array().expect("the coordinates").iter())
            .map(|x| x.as_u64().expect("a coordinate") as usize)
            .collect(),
        response: true,
        rider: false,
    }
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    blocks: (usize, usize),
    left: Vec<f64>,
    right: Vec<f64>,
    /// The fit's whole response rather than the half gauge.
    response: bool,
    /// The half gauge on the derivative J/K's walk ([`Case::rider`]).
    rider: bool,
    /// `[eri] mem_per_gpu`, unset the default, and the atoms a run.
    mem_per_gpu: Option<u64>,
    most: usize,
    /// The atoms of each call, in order, one resident scratch for all.
    calls: Vec<Range<usize>>,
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
        let least = if s.rider {
            let both = EriManager::jk_derivative_and_transform_least(&s.dims, &s.aux, 1, s.blocks);
            let b = EriManager::transform_least(&s.dims, s.blocks);
            (both.0.max(b.0), both.1.max(b.1))
        } else {
            EriManager::transform_derivative_least(&s.dims, &s.aux, s.blocks)
        };
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            least,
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

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    left: DeviceBuf<f64>,
    right: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    slab: DeviceBuf<f64>,
    h_left: Option<PinnedBuf<f64>>,
    h_right: Option<PinnedBuf<f64>>,
    h_m1: Option<PinnedBuf<f64>>,
    h_slab: Option<PinnedBuf<f64>>,
    /// The rider's B over the blocks, and its staging: none without it.
    b: Option<DeviceBuf<f64>>,
    h_b: Option<PinnedBuf<f64>>,
    /// The runs `carry` was handed, in order.
    runs: Vec<Range<usize>>,
    /// Every coordinate's block, `3 n_atom` of them.
    bx: Vec<f64>,
    /// `bx` after each call.
    after: Vec<Vec<f64>>,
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
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (nl, nr) = s.blocks;
        let n_atom = s.basis.natoms() as usize;
        let (device, pinned) = EriManager::transform_derivative_scratch(&s.dims, (0, 0));
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        EriManager::transform_derivative_fits(&s.dims, &s.aux, s.blocks, s.mem_per_gpu)?;
        let slab = 3 * s.most * q * nl * nr;
        Ok(ProbeOutput {
            left: budget.device(0, n * nl),
            right: budget.device(0, n * nr),
            m1: budget.device(0, 3 * q * q),
            slab: budget.device(0, slab),
            h_left: Some(budget.pinned(0, n * nl)),
            h_right: Some(budget.pinned(0, n * nr)),
            h_m1: Some(budget.pinned(0, 3 * q * q)),
            h_slab: Some(budget.pinned(0, slab)),
            b: s.rider.then(|| budget.device(0, q * nl * nr)),
            h_b: s.rider.then(|| budget.pinned(0, q * nl * nr)),
            runs: Vec::new(),
            bx: vec![0.0; 3 * n_atom * q * nl * nr],
            after: Vec::new(),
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
        let q = s.dims.n_aux;
        let (nl, nr) = s.blocks;
        let blk = q * nl * nr;
        let gpu = held.gpu(0);
        for (h, from, to) in [
            (&mut out.h_left, &s.left, &mut out.left),
            (&mut out.h_right, &s.right, &mut out.right),
        ] {
            let mut staged = h.take().expect("the staging is home");
            staged.copy_from_slice(from);
            *h = Some(gpu.stream().upload(to, staged)?.sync()?);
        }
        let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
        metric_derivative_into(&s.aux, &mut h_m1);
        out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
        let eri = view.read(EriS);
        let mut resident = ResidentScratch::new(scratch, (0, 0));
        for atoms in &s.calls {
            let (bx, h_slab, runs) = (&mut out.bx, &mut out.h_slab, &mut out.runs);
            let mut carry = |gpu: &GpuResources, atoms: Range<usize>, blocks: Part<'_, f64>| {
                runs.push(atoms.clone());
                let h = h_slab.take().expect("the slab's staging is home");
                let h = gpu.stream().download(h, &blocks)?.sync()?;
                let (at, len) = (3 * atoms.start * blk, 3 * atoms.len() * blk);
                bx[at..at + len].copy_from_slice(&h[..len]);
                *h_slab = Some(h);
                Ok(())
            };
            let (bases, slab) = ((&s.basis, &s.aux), (&mut out.slab, s.most));
            let left = (part(&out.left, 0, out.left.len()), nl);
            let right = (part(&out.right, 0, out.right.len()), nr);
            let m1 = part(&out.m1, 0, 3 * q * q);
            let m = &eri.manager;
            if let Some(b) = out.b.as_mut() {
                // B over the blocks from the transform, then the transform
                // on the derivative J/K's walk at the left block's first
                // columns, whose J and K are not read.
                let n = s.dims.n_ao;
                let mut host = out.h_b.take().expect("B's staging is home");
                m.transform(&s.dims, &s.basis, held, left, right, (None, &mut host))?;
                out.h_b = Some(held.gpu(0).stream().upload(b, host)?.sync()?);
                m.jk_derivative_and_transform(
                    &s.dims,
                    bases,
                    held,
                    &mut resident,
                    atoms.clone(),
                    (
                        (part(&out.left, 0, n * JK_FACTORS), None, JK_FACTORS),
                        m1,
                        s.most,
                    ),
                    |_, _, _, _| Ok(()),
                    (left, right),
                    part(&*b, 0, b.len()),
                    slab.0,
                    &mut carry,
                )?;
            } else if s.response {
                m.transform_derivative_response(
                    &s.dims,
                    bases,
                    held,
                    &mut resident,
                    atoms.clone(),
                    left,
                    right,
                    m1,
                    slab,
                    &mut carry,
                )?;
            } else {
                m.transform_derivative(
                    &s.dims,
                    bases,
                    held,
                    &mut resident,
                    atoms.clone(),
                    left,
                    right,
                    m1,
                    slab,
                    &mut carry,
                )?;
            }
            out.after.push(out.bx.clone());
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

/// The plan on a GPU on each device of `devices` at `case`, at `[eri]
/// mem_per_gpu` and `most` atoms a run, one call over every atom: the runs
/// `carry` saw and every coordinate's block.
fn run_on(
    devices: &[i32],
    case: &Case,
    (mem_per_gpu, most): (Option<u64>, usize),
) -> (Vec<Range<usize>>, Vec<f64>) {
    let every = 0..case.molecule.atoms().len();
    let (runs, mut after) = calls_on(devices, case, (mem_per_gpu, most), &[every]);
    (runs, after.pop().expect("one call"))
}

/// The plan as [`run_on`]'s with a call over each of `calls` in one step:
/// the runs `carry` saw and every coordinate's block after each call.
fn calls_on(
    devices: &[i32],
    case: &Case,
    (mem_per_gpu, most): (Option<u64>, usize),
    calls: &[Range<usize>],
) -> (Vec<Range<usize>>, Vec<Vec<f64>>) {
    let (basis, aux) = bases(case);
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
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            blocks: case.blocks,
            left: case.left.clone(),
            right: case.right.clone(),
            response: case.response,
            rider: case.rider,
            mem_per_gpu,
            most,
            calls: calls.to_vec(),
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
    (probe.runs.clone(), probe.after.clone())
}

/// The case's orbital and aux sets, primitive-normalized as the steps
/// place them.
fn bases(case: &Case) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    (basis, aux)
}

/// The bar's unit, `n_aux n_ao ε κ(L)` (module docs).
fn unit(case: &Case) -> f64 {
    let (basis, aux) = bases(case);
    let dims = EriDims::count(&basis, Some(&aux));
    (dims.n_aux * dims.n_ao) as f64 * f64::EPSILON * case.kappa
}

/// The largest `|v|` of `values`.
fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// The bar, `n_aux n_ao ε κ(L)` of the reference's largest element, and
/// that element (module docs).
fn bar(case: &Case) -> (f64, f64) {
    let largest = largest(&case.bx);
    (unit(case) * largest, largest)
}

/// The largest difference of `a` from `b`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().all(|v| v.is_finite()), "not finite");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Against PySCF, the sum over the atoms per axis, and one atom a run at
/// the narrowest buffer against every atom in one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn fitted_derivative_block_matches_pyscf_sums_to_zero_and_one_atom_a_run() {
    let case = case();
    let n_atom = case.molecule.atoms().len();
    let (bar, largest) = bar(&case);
    let (runs, all) = run_on(&[0], &case, (None, n_atom));
    assert_eq!(runs, vec![0..n_atom], "every atom in one run");
    let off = worst(&all, &case.bx);
    println!(
        "max |B^[x]| = {largest:.3e}, max |against PySCF| = {off:.2e}, bar {bar:.2e}, {:.2e} of it",
        off / largest
    );
    assert!(largest > 1.0, "the blocks are not empty");
    assert!(off <= bar, "against PySCF: {off:e} over {bar:e}");

    let blk = all.len() / (3 * n_atom);
    for k in 0..3 {
        let drift = (0..blk)
            .map(|i| (0..n_atom).map(|a| all[(3 * a + k) * blk + i]).sum::<f64>())
            .fold(0.0_f64, |m, v: f64| m.max(v.abs()));
        println!("axis {k}: max |Σ_A B^[3A+k]| = {drift:.2e}");
        assert!(drift <= bar, "axis {k}: {drift:e} over {bar:e}");
    }

    let (basis, aux) = bases(&case);
    let dims = EriDims::count(&basis, Some(&aux));
    let least = EriManager::transform_derivative_least(&dims, &aux, case.blocks).0 as u64;
    let narrowest = EriManager::least_mem_per_gpu(&dims, 1, 2).max(least);
    let (runs, one) = run_on(&[0], &case, (Some(narrowest), 1));
    let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
    assert_eq!(runs, singles, "one atom a run");
    let off = worst(&one, &all);
    println!("one atom a run at {narrowest} bytes against one run: {off:.2e}");
    assert!(off <= bar, "one atom a run: {off:e} over {bar:e}");
}

/// The transform on a GPU on each of `devices` against one GPU, every
/// atom in one run.
fn across_gpus_against_one(devices: &[i32]) {
    let case = case();
    let n_atom = case.molecule.atoms().len();
    let (bar, _) = bar(&case);
    let (_, one) = run_on(&[0], &case, (None, n_atom));
    let (runs, many) = run_on(devices, &case, (None, n_atom));
    assert_eq!(runs, vec![0..n_atom], "every atom in one run");
    let off = worst(&many, &one);
    println!("{devices:?} against one GPU: {off:.2e}");
    assert!(off <= bar, "{devices:?}: {off:e} over {bar:e}");
}

/// Two logical GPUs of one card against one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_fitted_derivative_block() {
    across_gpus_against_one(&[0, 0]);
}

/// And two devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_fitted_derivative_block() {
    across_gpus_against_one(&[0, 1]);
}

/// Two calls in one step over two runs of atoms that partition the
/// molecule, against one call over every atom; and the call twice over
/// every atom in one step, its records formed by the first, the second
/// against the first. One GPU, every atom of a call in one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_call_a_batch_of_atoms_and_a_call_again_give_one_calls_blocks() {
    let case = case();
    let n_atom = case.molecule.atoms().len();
    let (bar, _) = bar(&case);
    let (_, one) = run_on(&[0], &case, (None, n_atom));
    let halves = [0..1, 1..n_atom];
    let (runs, after) = calls_on(&[0], &case, (None, n_atom), &halves);
    assert_eq!(runs, halves.to_vec(), "each call its own atoms");
    let blk = one.len() / (3 * n_atom);
    let first = &after[0][..3 * blk];
    assert!(
        after[0][3 * blk..].iter().all(|&v| v == 0.0),
        "the first call wrote its own atom's blocks alone"
    );
    let off = worst(&after[1], &one);
    println!(
        "two batches of atoms against one call: {off:.2e}, the first's {:.2e}",
        worst(first, &one[..3 * blk])
    );
    assert!(off <= bar, "two batches: {off:e} over {bar:e}");

    let every = 0..n_atom;
    let (runs, after) = calls_on(&[0], &case, (None, n_atom), &[every.clone(), every.clone()]);
    assert_eq!(
        runs,
        vec![every.clone(), every],
        "two calls, every atom each"
    );
    let again = worst(&after[1], &after[0]);
    let off = worst(&after[0], &one);
    println!(
        "the call again against itself: {again:.2e}; the first against a step's one: {off:.2e}"
    );
    assert!(
        again <= bar && off <= bar,
        "a call again: {again:e}, {off:e} over {bar:e}"
    );
}

/// The bar against the central differences: their truncation at h = 1e-3
/// bohr under Richardson, 1e-10 (the reference's own check against the
/// analytic integrals, 1.5e-10), and the fit's solves at the JKFIT set's
/// conditioning, `n_aux n_ao ε κ(L)` of the largest element, 1e-10 here.
const DIFFERENCE_BAR: f64 = 1e-8;

/// The bar between two plans of one call, `n_aux n_ao ε κ(L)` of the
/// compared blocks' largest element: the plans differ only in the order
/// of two sums in each element of `L⁻¹ (T^x − M^x c)`, the `n_ao`-term
/// contraction into `T^x`, whose sub-cells the kernels add by atomics in
/// the order their cells land, and the `n_aux`-term sum of c over B's
/// rows, which a plan over several GPUs sums by its shares. Reordering a
/// sum of `N` terms moves it by at most `N ε` of its largest partial sum,
/// here `n_aux n_ao` summands through both, each partial sum bounded by
/// the largest element as in the module's bar, and the triangular solve
/// carries the difference through `L⁻¹`, amplifying it by at most κ(L).
/// It is 9.6e-10 of the largest element, the module's bar.
fn plan_bar(case: &Case, compared: &[f64]) -> f64 {
    unit(case) * largest(compared)
}

/// `blocks`' coordinates `coords`, `blk` elements a block.
fn picked(blocks: &[f64], blk: usize, coords: &[usize]) -> Vec<f64> {
    (coords.iter())
        .flat_map(|&x| blocks[x * blk..(x + 1) * blk].iter().copied())
        .collect()
}

/// The fit's whole response at a seeded orthonormal C over every MO, along
/// two seeded coordinates, against `L⁻¹ (ΔT − ΔM c)`, the central
/// differences of the unfitted integrals and of the metric.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_responses_blocks_are_the_central_difference() {
    let case = response_case();
    let n_atom = case.molecule.atoms().len();
    let (runs, all) = run_on(&[0], &case, (None, n_atom));
    assert_eq!(runs, vec![0..n_atom], "every atom in one run");
    let blk = all.len() / (3 * n_atom);
    let got = picked(&all, blk, &case.coords);
    let largest = case.bx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let off = worst(&got, &case.bx);
    println!(
        "coordinates {:?}: max |r^x| = {largest:.3e}, max |against the difference| = {off:.2e}, \
         bar {DIFFERENCE_BAR:.0e}",
        case.coords
    );
    assert!(largest > 0.1, "the blocks are not empty");
    assert!(
        off <= DIFFERENCE_BAR,
        "against the difference: {off:e} over {DIFFERENCE_BAR:e}"
    );
}

/// The fit's whole response one atom a run at the narrowest buffer, and
/// over two logical GPUs of one card, against the plain call.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batch_and_two_gpus_give_the_plain_responses_blocks() {
    let case = response_case();
    let n_atom = case.molecule.atoms().len();
    let (_, plain) = run_on(&[0], &case, (None, n_atom));
    let (basis, aux) = bases(&case);
    let dims = EriDims::count(&basis, Some(&aux));
    let least = EriManager::transform_derivative_least(&dims, &aux, case.blocks).0 as u64;
    let narrowest = EriManager::least_mem_per_gpu(&dims, 1, 2).max(least);
    let (runs, one) = run_on(&[0], &case, (Some(narrowest), 1));
    let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
    assert_eq!(runs, singles, "one atom a run");
    let (_, two) = run_on(&[0, 0], &case, (None, n_atom));
    let (narrow, gpus) = (worst(&one, &plain), worst(&two, &plain));
    let bar = plan_bar(&case, &plain);
    println!(
        "one atom a run at {narrowest} bytes: {narrow:.2e}; two GPUs: {gpus:.2e}; bar {bar:.2e}, \
         {:.2e} of the largest {:.3e}",
        unit(&case),
        largest(&plain)
    );
    assert!(largest(&plain) > 0.1, "the blocks are not empty");
    assert!(
        narrow <= bar && gpus <= bar,
        "{narrow:e}, {gpus:e} over {bar:e}"
    );
}

/// Each atom's functions in `basis`.
fn atom_functions(basis: &BasisSet) -> Vec<usize> {
    let off = |s: u32| {
        if s == basis.nshells() {
            basis.nao_sphe()
        } else {
            basis.ao_offset_sphe(s)
        }
    };
    (0..basis.natoms())
        .map(|a| {
            let first = basis.atom_shell_offset(a);
            (off(first + basis.atom_shell_count(a)) - off(first)) as usize
        })
        .collect()
}

/// The half gauge on the derivative J/K's walk against the transform
/// alone, at the response case's C on both sides and one atom a run,
/// within [`plan_bar`]: the same sums, the rider's X the derivative J/K's
/// and its c fitted from the transform's B. On the walk, Z's region is W's
/// scratch, `nb n_ao²` doubles at the largest aux atom's `nb` functions, so
/// W takes `nb n_ao / min(n_left, n_right)` functions at a time, here `nb`;
/// the run of the last hydrogen joins the oxygen's and the first
/// hydrogen's blocks, outside it and consecutive, into one wider than
/// that, which W takes a run of its functions at a time. The transform
/// alone walks each atom's block whole, its W's scratch `n_ao n_left` times
/// it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transform_on_the_jk_walk_a_run_of_functions_at_a_time_is_the_transform_alone() {
    let alone = Case {
        response: false,
        ..response_case()
    };
    let rider = Case {
        rider: true,
        ..alone.clone()
    };
    let n_atom = alone.molecule.atoms().len();
    let (basis, aux) = bases(&alone);
    let (funcs, n) = (atom_functions(&aux), basis.nao_sphe() as usize);
    let nb = funcs.iter().copied().max().expect("an aux atom");
    let at_a_time = nb * n / alone.blocks.0.min(alone.blocks.1);
    let joined = funcs[0] + funcs[1];
    println!(
        "aux atoms' functions {funcs:?}: W takes {at_a_time} at a time on the walk, the last \
         hydrogen's run's joined block {joined}"
    );
    assert!(
        joined > at_a_time,
        "the joined block of {joined} functions is a run of W's {at_a_time}"
    );
    let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
    let (runs, want) = run_on(&[0], &alone, (None, 1));
    assert_eq!(runs, singles, "one atom a run");
    let (runs, got) = run_on(&[0], &rider, (None, 1));
    assert_eq!(runs, singles, "one atom a run on the walk");
    let (off, bar) = (worst(&got, &want), plan_bar(&alone, &want));
    println!(
        "on the walk against alone: {off:.2e}, bar {bar:.2e} ({:.2e} of the largest {:.3e})",
        unit(&alone),
        largest(&want)
    );
    assert!(largest(&want) > 0.1, "the blocks are not empty");
    assert!(off <= bar, "on the walk: {off:e} over {bar:e}");
}

/// In either gauge, the whole MO block's occupied-virtual block, `o` the
/// first five columns of C (water's occupied count), against the call over
/// those columns and the rest.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_blocks_occupied_virtual_block_is_the_ov_calls() {
    let whole = response_case();
    let n_atom = whole.molecule.atoms().len();
    let (n_mo, o) = (whole.blocks.0, 5);
    let v = n_mo - o;
    let n = whole.left.len() / n_mo;
    for response in [false, true] {
        let whole = Case {
            response,
            ..whole.clone()
        };
        let ov = Case {
            blocks: (o, v),
            left: whole.left[..n * o].to_vec(),
            right: whole.left[n * o..].to_vec(),
            ..whole.clone()
        };
        let (_, all) = run_on(&[0], &whole, (None, n_atom));
        let (_, got) = run_on(&[0], &ov, (None, n_atom));
        let q = all.len() / (3 * n_atom * n_mo * n_mo);
        let (whole_ov, ov_call): (Vec<f64>, Vec<f64>) = (0..3 * n_atom)
            .flat_map(|x| (0..o).flat_map(move |i| (0..v).map(move |a| (x, i, a))))
            .flat_map(|(x, i, a)| {
                let w = q * ((o + a) + n_mo * (i + n_mo * x));
                let b = q * (a + v * (i + o * x));
                (0..q).map(move |r| (w + r, b + r))
            })
            .map(|(w, b)| (all[w], got[b]))
            .unzip();
        let off = worst(&ov_call, &whole_ov);
        let bar = plan_bar(&whole, &whole_ov);
        println!(
            "response {response}: the whole block's ov against the ov call's: {off:.2e}, bar \
             {bar:.2e}"
        );
        assert!(largest(&whole_ov) > 0.1, "response {response}: not empty");
        assert!(off <= bar, "response {response}: {off:e} over {bar:e}");
    }
}
