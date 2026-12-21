//! `fb_mcscf::hessian::Hessian` (tier 4) on `casscf_df.json`'s water,
//! cc-pVDZ / cc-pVDZ-JKFIT CAS(4,4) from `active` [2, 3, 5, 6], at its
//! recorded start, the CASCI over the exact RHF's sorted orbitals, with
//! the orbitals and weighted RDMs of `casscf_fock.json`
//! (`tools/emit/casscf_fock_reference.py`). The plan is `fock_device.rs`'s:
//! a step that builds the manager's B, and a probe that takes the
//! active-space integrals and the Fock at the point, builds H, applies it
//! to a block of every unit vector beside the gradient and three unit
//! directions, and, in the generator alone, rebuilds the Fock at
//! `C exp(±h κ)` along each direction. The plan takes the reference's
//! active subspaces, one here, through `fock::build_with_subspaces` and
//! `Hessian::with_subspaces`, and is `hessian_ras_device.rs`'s too.
//!
//! The checks of `cpp-final:test/gtest/response_hessian_gpu.cpp` that a
//! density-fitted operator over one manager has, at its bars:
//!
//! - **Against the fixture** (its `kDiagonalTolerance` and
//!   `kInvariantTolerance`): the diagonal against the recorded `h_diag`
//!   per pair within 1e-7, and gᵀHg and |Hg| within 1e-7 relative. The
//!   fixture is PySCF's `mc1step.gen_g_hop`, doubled, over the same aux
//!   set, so what parts the two is the tree's B against PySCF's fitted
//!   factor, 1e-10 relative in the integrals (`fb-integrals`'
//!   `active_space_device`), about 1e-8 in a diagonal of 95.
//! - **The diagonal is H's** (its STO-3G "H e_i for every unit vector
//!   against the diagonal", here on the water): H applied to every unit
//!   vector in one block, its diagonal against the operator's within 1e-7
//!   of max |diag H|. The two are the same sums by different routes, the
//!   host's `h_diag` against the product's gemms and passes, so rounding
//!   alone parts them; the bar is the C++ one.
//! - **H x is the derivative of the gradient** (the issue's bar): along
//!   two pseudo-random unit x (`fd::direction`), against the central
//!   difference of [`fock::build`]'s gradient at `C exp(±h κ(x))`, the
//!   RDMs fixed, which `writes_the_difference_references` takes once and
//!   commits to `tests/data/hessian_device_fd.json` with g at the start
//!   beside it (`docs/testing.md`, "Finite-difference references are
//!   generated, not recomputed"); the check holds this run's g to that
//!   copy first, the guard, within twice F's rounding, `2e-12 max |F|`. The gradient there is the derivative after the
//!   rotation, so the difference is taken of `G + t [κ, G] / 2` packed,
//!   `G = 2 (F − Fᵀ)` over every pair: `exp(tκ + δ) = exp(tκ) exp(δ −
//!   t [κ, δ] / 2 + …)`, whose adjoint is that term. The bar is the
//!   difference's own: its truncation `h² |G‴| / 6`, each t derivative a
//!   commutator with κ of norm at most `2 ‖κ‖_F = 2√2` at a unit x, so
//!   `|G‴| ≤ (2√2)³ max |diag H|`, plus its rounding, F's 1e-12 relative
//!   (`fock_device.rs`'s bar) over `h`. At `h = 1e-4` and this water's
//!   diagonal that is about 5e-6.
//!
//! Not ported: the integral-direct operator and its comparison, the block
//! J and K against one column at a time (one path here), the refusals
//! (contracts and `Pairs::new`'s) and `n_cas = 0` (the Fock takes an
//! active space). xᵀHy = yᵀHx is printed over the full H, not gated: it is
//! implied by H being the derivative of a gradient.
//!
//! [`fock::build`]: fb_mcscf::fock::build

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
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Lease, Ledger, LockId,
    ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len_with_subspaces, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_recipes::LinearOperator;

use crate::common;
use common::{corrected, fd, kappa_of, rotated};

/// The bars against the fixture: the diagonal's, absolute, and gᵀHg's
/// and |Hg|'s, relative.
pub(crate) const DIAGONAL_BAR: f64 = 1e-7;
pub(crate) const INVARIANT_BAR: f64 = 1e-7;
/// The block's diagonal against the operator's, of max |diag H|.
const BLOCK_BAR: f64 = 1e-7;
/// The difference's step, and F's relative rounding.
pub(crate) const STEP: f64 = 1e-4;
const F_ROUNDING: f64 = 1e-12;
/// The seeds of the difference's two directions.
const DIRECTIONS: [u64; 2] = [0x3063_0001, 0x3063_0002];
/// This file's references, and what they were taken at.
const TEST: &str = "hessian_device";
/// The reference's one case, the water at its CASCI start.
const CASE: &str = "h2o_ccpvdz_start";
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};
/// The ring of the manager's passes.
const RING: usize = 2;

pub(crate) fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

pub(crate) fn json(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(name)).expect(name)).expect(name)
}

/// The start's sizes, orbitals and weighted RDMs, in the tree's
/// normalization, and its orbital basis.
pub(crate) struct Reference {
    pub(crate) molecule: Molecule,
    pub(crate) orbital: &'static str,
    pub(crate) n_mo: usize,
    pub(crate) n_core: usize,
    pub(crate) n_act: usize,
    /// The active subspaces' sizes, `[n_act]` for a CASSCF.
    pub(crate) active: Vec<usize>,
    pub(crate) e_nuc: f64,
    pub(crate) h: Vec<f64>,
    pub(crate) c: Vec<f64>,
    pub(crate) gamma: Vec<f64>,
    pub(crate) gamma2: Vec<f64>,
}

impl Reference {
    /// The pairs over the start's subspaces.
    pub(crate) fn pairs(&self) -> Pairs {
        Pairs::with_subspaces(self.n_mo, self.n_core, &self.active).unwrap()
    }
}

fn reference() -> Reference {
    let doc = json("casscf_fock.json");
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
    let read = |file: &serde_json::Value| {
        fb_io::npy::read_npy(&data().join(file.as_str().expect("a file")))
            .expect("the array")
            .data
    };
    let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
    let start = &doc["points"]["start"];
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        orbital: "cc-pvdz",
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        active: vec![size("ncas")],
        e_nuc: doc["e_nuc"].as_f64().expect("E_nuc"),
        h: read(&doc["h"]),
        c: read(&start["c"]),
        gamma: read(&start["gamma"]),
        gamma2: read(&start["gamma2"]),
    }
}

/// What every step of the plan reads.
pub(crate) struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    pub(crate) reference: Reference,
    /// The unit directions x of the difference, each packed.
    directions: Vec<Vec<f64>>,
    /// Whether the probe takes the displaced points, the generator's run.
    displace: bool,
}

pub(crate) struct Run {
    ledger: Ledger,
    locks: Locks,
    pub(crate) shared: Shared,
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
pub(crate) struct Eri {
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
pub(crate) struct EriS;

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

/// What the probe read back.
#[derive(Default)]
pub(crate) struct Got {
    /// g, packed.
    pub(crate) gradient: Vec<f64>,
    /// The operator's diagonal, packed.
    pub(crate) diagonal: Vec<f64>,
    /// The directions x, unit, each packed.
    directions: Vec<Vec<f64>>,
    /// H g, then H x for each direction.
    pub(crate) products: Vec<Vec<f64>>,
    /// H, column-major, from the block of unit vectors.
    full: Vec<f64>,
    /// Along each direction, the corrected gradient at `+h` and at `−h`,
    /// in the generator's run alone.
    pub(crate) displaced: Vec<[Vec<f64>; 2]>,
    /// max |F| at the start.
    f_scale: f64,
    /// The energy at the start.
    pub(crate) energy: f64,
}

/// The probe's device buffers on gpu0, and what it read back.
pub(crate) struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    /// The active-space call's scratch, laid out in the step's.
    scratch: Option<ActiveSpaceScratch<Span<f64>>>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    input: DeviceBuf<f64>,
    output: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    slab: Vec<f64>,
    pub(crate) got: Got,
}

/// The columns of the probe's block: g, the directions, every unit vector.
fn block_columns(count: usize) -> usize {
    1 + DIRECTIONS.len() + count
}

#[derive(Clone, Copy)]
pub(crate) struct Probe;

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

/// Download the head `len` of `device` through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &DeviceBuf<f64>,
    len: usize,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = held
        .gpu(0)
        .stream()
        .download(staging, &part(device, 0, len))?
        .sync()?;
    Ok((staging[..len].to_vec(), staging))
}

impl ProbeOutput {
    /// The active-space integrals and the Fock at the orbitals in `c`, the
    /// RDMs the start's; the energy and the staging back.
    fn fock(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        work: &mut ActiveSpaceScratch<DeviceScratch<'_, f64>>,
        staging: PinnedBuf<f64>,
    ) -> Result<(f64, PinnedBuf<f64>)> {
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            r.e_nuc,
            (work, &mut self.slab),
            &mut into,
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, gradient.len()),
        };
        fock::build_with_subspaces(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, &r.active),
            (e_core, &into),
            (
                part(&self.gamma, 0, a * a),
                part(&self.gamma2, 0, a * a * a * a),
            ),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )
    }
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
        let pass = EriManager::jk_least(&s.dims, (Some(r.n_core + r.n_act), 1), (2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        let count = r.pairs().count();
        let block = count * block_columns(count);
        let mut device = Layout::new();
        let scratch = EriManager::active_space_scratch(&mut device, &s.dims, (m, a));
        budget.scratch(0, Kind::Device, device.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a * a * a * a),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a * a * a * a),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            scratch: Some(scratch),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            input: budget.device(0, block),
            output: budget.device(0, block),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        block,
                        host_len_with_subspaces(m, r.n_core, &r.active),
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            slab: vec![f64::NAN; q * a * m],
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, check by check")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut work = (out.scratch.take().expect("laid out once")).carve(lease);
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let pairs = r.pairs();
        let count = pairs.count();
        let manager = &view.read(EriS).manager;
        let mut staging = out.staging.take().expect("the staging is home");
        for (host, device) in [
            (&r.c, &mut out.c),
            (&r.h, &mut out.h),
            (&r.gamma, &mut out.gamma),
            (&r.gamma2, &mut out.gamma2),
        ] {
            staging = upload(held, host, device, staging)?;
        }
        let mut got = Got::default();
        (got.energy, staging) = out.fock(s, manager, held, &mut work, staging)?;
        let f;
        (got.gradient, staging) = download(held, &out.matrices[3], count, staging)?;
        (f, staging) = download(held, &out.matrices[2], m * m, staging)?;
        got.f_scale = f.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        got.directions.clone_from(&s.directions);

        // The block: g, the directions, then every unit vector.
        let columns = block_columns(count);
        let mut block = vec![0.0; count * columns];
        block[..count].copy_from_slice(&got.gradient);
        for (j, x) in got.directions.iter().enumerate() {
            block[count * (1 + j)..][..count].copy_from_slice(x);
        }
        let units = 1 + got.directions.len();
        for i in 0..count {
            block[count * (units + i) + i] = 1.0;
        }
        staging = upload(held, &block, &mut out.input, staging)?;
        {
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let integrals = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a * a * a * a),
                ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut out.papa, 0, m * m * a * a),
            };
            let (mut hessian, host) = Hessian::with_subspaces(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, &r.active),
                &integrals,
                (
                    part(&out.gamma, 0, a * a),
                    part(&out.gamma2, 0, a * a * a * a),
                ),
                &matrices,
                (&mut out.store, staging),
            )?;
            got.diagonal = host[..count].to_vec();
            staging = host;
            let all: Vec<usize> = (0..columns).collect();
            hessian.apply(
                held,
                &all,
                &part(&out.input, 0, count * columns),
                &mut part_mut(&mut out.output, 0, count * columns),
                false,
            )?;
        }
        let products;
        (products, staging) = download(held, &out.output, count * columns, staging)?;
        got.products = (0..units)
            .map(|j| products[count * j..][..count].to_vec())
            .collect();
        got.full = products[count * units..].to_vec();

        // The corrected gradient at C exp(±h κ) along each direction.
        for x in got.directions.clone().into_iter().filter(|_| s.displace) {
            let kappa = kappa_of(&pairs, m, &x);
            let mut pair = [Vec::new(), Vec::new()];
            for (side, t) in [STEP, -STEP].into_iter().enumerate() {
                staging = upload(held, &rotated(&r.c, n, m, &kappa, t), &mut out.c, staging)?;
                (_, staging) = out.fock(s, manager, held, &mut work, staging)?;
                let f;
                (f, staging) = download(held, &out.matrices[2], m * m, staging)?;
                pair[side] = corrected(&pairs, m, &f, &kappa, t);
            }
            got.displaced.push(pair);
        }
        out.got = got;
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan on gpu0 at `reference` along `directions`, budgeted and run.
pub(crate) fn run(reference: Reference, directions: Vec<Vec<f64>>, displace: bool) -> Plan<Run> {
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis(reference.orbital).unwrap());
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
            reference,
            directions,
            displace,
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

pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub(crate) fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// The CASSCF's two pseudo-random unit directions over its `count` pairs.
fn seeded(count: usize) -> Vec<Vec<f64>> {
    DIRECTIONS
        .iter()
        .map(|&seed| fd::direction(seed, count))
        .collect()
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_hessian_is_gen_g_hops_and_the_gradients_derivative() {
    let reference = reference();
    let count = reference.pairs().count();
    let plan = run(reference, seeded(count), false);
    let r = &plan.bus().shared.reference;
    let got = &plan.output(Probe).got;
    let pairs = r.pairs();
    let scale = finite_and_scale(&plan);

    // Against the fixture's gen_g_hop, doubled.
    let doc = json("casscf_df.json");
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == json("casscf_fock.json")["case"])
        .expect("the case");
    let recorded = &case["casci"];
    let index = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("indices")
            .iter()
            .map(|i| i.as_u64().expect("an index") as usize)
            .collect()
    };
    let mut worst = 0.0_f64;
    for set in recorded["pairs"].as_array().expect("pairs") {
        let mut sum = 0.0;
        for &p in &index(&set["p"]) {
            for &q in &index(&set["q"]) {
                sum += got.diagonal[pairs.position(p, q).expect("a non-redundant pair")];
            }
        }
        worst = worst.max((sum - set["hessian_diagonal"].as_f64().expect("h_diag")).abs());
    }
    println!("diagonal against the fixture: max off {worst:.2e}");
    assert!(worst <= DIAGONAL_BAR, "the diagonal is off by {worst:e}");
    invariants(got, recorded);
    let difference = fd::read(TEST, &TAKEN, CASE);
    block_and_difference(&plan, (TEST, &difference), scale);
}

/// Every element of the diagonal and the block's H finite; max |diag H|,
/// printed beside max |F|.
pub(crate) fn finite_and_scale(plan: &Plan<Run>) -> f64 {
    let got = &plan.output(Probe).got;
    for (what, v) in [("diagonal", &got.diagonal), ("H", &got.full)] {
        assert!(v.iter().all(|x| x.is_finite()), "every element of {what}");
    }
    let scale = largest(&got.diagonal);
    println!("max |diag H| {scale:.6e}, max |F| {:.3e}", got.f_scale);
    scale
}

/// gᵀHg and |Hg| against the fixture's `recorded` within
/// [`INVARIANT_BAR`], relative.
pub(crate) fn invariants(got: &Got, recorded: &serde_json::Value) {
    let hg = &got.products[0];
    for (what, value, key) in [
        ("gᵀHg", dot(&got.gradient, hg), "g_hessian_g"),
        ("|Hg|", dot(hg, hg).sqrt(), "hessian_g_norm"),
    ] {
        let want = recorded[key].as_f64().expect(key);
        let off = (value - want).abs() / want.abs();
        println!("{what} {value:.10e}, relative off {off:.2e}");
        assert!(off <= INVARIANT_BAR, "{what} is off by {off:e}");
    }
}

/// The block's diagonal against the operator's at `scale`, max |diag H|,
/// and H x along each direction against `test`'s committed difference
/// `reference`, behind its guard.
pub(crate) fn block_and_difference(
    plan: &Plan<Run>,
    (test, reference): (&str, &fd::Case),
    scale: f64,
) {
    let got = &plan.output(Probe).got;
    let count = plan.bus().shared.reference.pairs().count();
    // The block's diagonal against the operator's, and its symmetry.
    let full = |i: usize, j: usize| got.full[i + count * j];
    let block_off = (0..count)
        .map(|i| (full(i, i) - got.diagonal[i]).abs())
        .fold(0.0_f64, f64::max);
    let asymmetry = (0..count)
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .map(|(i, j)| (full(i, j) - full(j, i)).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "H e_i's diagonal: max off {block_off:.2e}, {:.2e} of max |diag H|; max |H - Hᵀ| \
         {asymmetry:.2e} (not gated)",
        block_off / scale
    );
    assert!(
        block_off <= BLOCK_BAR * scale,
        "H e_i's diagonal is off by {block_off:e}"
    );

    // H x against the committed difference, behind its guard.
    let moved = fd::guard(
        test,
        reference,
        &got.gradient,
        2.0 * F_ROUNDING * got.f_scale,
    );
    let truncation = STEP * STEP / 6.0 * 8.0_f64.sqrt().powi(3) * scale;
    let rounding = F_ROUNDING * got.f_scale / STEP;
    let bar = truncation + rounding;
    println!("the guard: g moved by {moved:.2e} since the reference");
    for (j, ((x, hx), difference)) in got
        .directions
        .iter()
        .zip(&got.products[1..])
        .zip(&reference.difference)
        .enumerate()
    {
        let column: Vec<f64> = (0..count)
            .map(|i| (0..count).map(|k| full(i, k) * x[k]).sum())
            .collect();
        let off = hx
            .iter()
            .zip(difference)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let paths = hx
            .iter()
            .zip(&column)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "direction {j}: |Hx| {:.4e}, max off the difference {off:.2e} (bar {bar:.2e}), \
             off the block's H x {paths:.2e}",
            dot(hx, hx).sqrt()
        );
        assert!(
            off <= bar,
            "direction {j}: H x is off the difference by {off:e}"
        );
    }
}

/// The central difference of the corrected gradient along each direction,
/// committed with g at the start: under `FB_WRITE_FD_REFERENCES=1` alone,
/// by `fd::command`'s line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let reference = reference();
    let count = reference.pairs().count();
    let plan = run(reference, seeded(count), true);
    let got = &plan.output(Probe).got;
    let difference = got
        .displaced
        .iter()
        .map(|[plus, minus]| {
            plus.iter()
                .zip(minus)
                .map(|(p, m)| (p - m) / (2.0 * STEP))
                .collect()
        })
        .collect();
    let cases = std::collections::BTreeMap::from([(
        CASE.to_owned(),
        fd::Case {
            value: got.gradient.clone(),
            difference,
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}
