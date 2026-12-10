//! `fb_mcscf::nevpt2::integrals::mo_blocks` (tier 4) over a real
//! `EriManager`: `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, at
//! its converged orbitals, 3 core, 4 active and 17 virtual. The run is a
//! plan of two steps, as `fock_device`'s: one builds the manager's B, and
//! a probe declares `mo_blocks_least` and calls `mo_blocks` twice, over
//! every orbital and with the lowest one frozen (its column left out of
//! `C`, the frozen core as the caller's column range).
//!
//! - **Every block against B carried to the orbitals on the host** from
//!   the run's own B read back whole (`EriManager::b_whole`), `B_Q,pq =
//!   (Cᵀ B_Q C)_pq`, at the absolute orbitals each block's pair names,
//!   within 1e-12 of the block's largest element: the same double sum
//!   over `n_ao² = 576` terms in another order (`fock_device`'s bar), and
//!   B_vc the same doubles as B_cv, its pair swapped.
//!
//! The blocks start as NaN, so an element the call did not write fails.
//!
//! Measured on the RTX A6000 (CUDA): every block within 3.4e-16 of a
//! largest element of 0.15 to 0.37, with and without the frozen orbital.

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
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
    staging,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, pair_columns};
use fb_mcscf::nevpt2::integrals::{
    Counts, MoBlocks, mo_blocks, mo_blocks_least, mo_blocks_scratch,
};

/// The bar against the host's transform, of each block's largest element.
const BAR: f64 = 1e-12;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The frozen orbitals each call leaves out.
const FROZEN: [usize; 2] = [0, 1];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The case's molecule, sizes and converged orbitals.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Vec<f64>,
}

fn reference() -> Reference {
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
    let file = doc["points"]["converged"]["c"].as_str().expect("a file");
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        c: fb_io::npy::read_npy(&data().join(file)).expect("C").data,
    }
}

/// The counts with `frozen` core orbitals left out.
fn counts(dims: &EriDims, r: &Reference, frozen: usize) -> Counts {
    Counts {
        aux: dims.n_aux,
        core: r.n_core - frozen,
        act: r.n_act,
        virt: r.n_mo - r.n_core - r.n_act,
    }
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    reference: Reference,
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

/// The probe's device buffers on gpu0, and the blocks it read back, one
/// set per entry of [`FROZEN`].
struct ProbeOutput {
    c: DeviceBuf<f64>,
    blocks: MoBlocks<DeviceBuf<f64>>,
    scratch: DeviceBuf<f64>,
    host: Option<Span<f64>>,
    got: Vec<MoBlocks<Vec<f64>>>,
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

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = mo_blocks_least(&s.dims, &counts(&s.dims, &s.reference, 0));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let r = &s.reference;
        let all = counts(&s.dims, r, 0);
        let lens = all.lens();
        let (device, pinned) = mo_blocks_scratch(&all);
        let (layout, host) = staging(pinned.max(s.dims.n_ao * r.n_mo));
        budget.scratch(0, Kind::Pinned, layout.bytes());
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(ProbeOutput {
            c: dev(s.dims.n_ao * r.n_mo),
            blocks: MoBlocks {
                aa: dev(lens.aa),
                ca: dev(lens.ca),
                va: dev(lens.va),
                cv: dev(lens.cv),
                vc: dev(lens.vc),
            },
            scratch: dev(device),
            host: Some(host),
            got: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, m) = (s.dims.n_ao, r.n_mo);
        let eri = view.read(EriS);
        let mut host = lease.pinned(0, out.host.take().expect("carved once"));
        host[..n * m].copy_from_slice(&r.c);
        let mut host = Some(
            held.gpu(0)
                .stream()
                .upload(&mut part_mut(&mut out.c, 0, n * m), host)?
                .sync()?,
        );
        for frozen in FROZEN {
            let counts = counts(&s.dims, r, frozen);
            let lens = counts.lens();
            let b = &mut out.blocks;
            for block in [&mut b.aa, &mut b.ca, &mut b.va, &mut b.cv, &mut b.vc] {
                held.gpu(0).stream().fill(block, 0xFF)?;
            }
            let mut into = MoBlocks {
                aa: part_mut(&mut b.aa, 0, lens.aa),
                ca: part_mut(&mut b.ca, 0, lens.ca),
                va: part_mut(&mut b.va, 0, lens.va),
                cv: part_mut(&mut b.cv, 0, lens.cv),
                vc: part_mut(&mut b.vc, 0, lens.vc),
            };
            mo_blocks(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                part(&out.c, n * frozen, n * (m - frozen)),
                &counts,
                &mut host,
                &mut out.scratch,
                &mut into,
            )?;
            let mut read = |block: &DeviceBuf<f64>, len: usize| -> Result<Vec<f64>> {
                let end = host.take().expect("the host end is home");
                let end = held
                    .gpu(0)
                    .stream()
                    .download(end, &part(block, 0, len))?
                    .sync()?;
                let got = end[..len].to_vec();
                host = Some(end);
                Ok(got)
            };
            out.got.push(MoBlocks {
                aa: read(&b.aa, lens.aa)?,
                ca: read(&b.ca, lens.ca)?,
                va: read(&b.va, lens.va)?,
                cv: read(&b.cv, lens.cv)?,
                vc: read(&b.vc, lens.vc)?,
            });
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

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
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

/// B over every orbital on the host from B's packed rows `b`: element
/// `(Q, p, q)` at `Q m² + p + m q`.
fn host_b_mo(dims: &EriDims, basis: &BasisSet, b: &[f64], r: &Reference) -> Vec<f64> {
    let (n, q, n_col, m) = (dims.n_ao, dims.n_aux, dims.n_col, r.n_mo);
    let c = &r.c;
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
        for qq in 0..m {
            for p in 0..m {
                bmo[row * m * m + p + m * qq] =
                    (0..n).map(|mu| c[mu + n * p] * half[mu + n * qq]).sum();
            }
        }
    }
    bmo
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_blocks_are_b_carried_to_the_orbitals_with_and_without_a_frozen_core() {
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let (b, _) = plan.output(EriS).manager.b_whole().expect("B is read back");
    let bmo = host_b_mo(&s.dims, &s.basis, &b, r);
    let (q, m) = (s.dims.n_aux, r.n_mo);
    let (v0, a0) = (r.n_core + r.n_act, r.n_core);
    for (frozen, got) in FROZEN.iter().zip(&plan.output(Probe).got) {
        let c = counts(&s.dims, r, *frozen);
        // Each block's first absolute orbital and extent, x then y.
        let (core, act, virt) = ((*frozen, c.core), (a0, c.act), (v0, c.virt));
        for (what, block, (x0, nx), (y0, ny)) in [
            ("B_aa", &got.aa, act, act),
            ("B_ca", &got.ca, core, act),
            ("B_va", &got.va, virt, act),
            ("B_cv", &got.cv, core, virt),
            ("B_vc", &got.vc, virt, core),
        ] {
            let mut want = Vec::with_capacity(q * nx * ny);
            for x in 0..nx {
                for y in 0..ny {
                    for row in 0..q {
                        want.push(bmo[row * m * m + (x0 + x) + m * (y0 + y)]);
                    }
                }
            }
            assert_eq!(block.len(), want.len(), "{what}'s length");
            assert!(
                block.iter().all(|v| v.is_finite()),
                "every element of {what} is written"
            );
            let of = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            let off = block
                .iter()
                .zip(&want)
                .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
            println!("frozen {frozen}: {what}, max off {off:.2e} of {of:.3e}");
            assert!(of > 1e-2, "frozen {frozen}: {what} is not empty");
            assert!(off <= BAR * of, "frozen {frozen}: {what} {off:e} of {of:e}");
        }
        assert_eq!(
            got.vc,
            {
                let mut swapped = Vec::with_capacity(got.cv.len());
                for x in 0..c.virt {
                    for y in 0..c.core {
                        let at = (y * c.virt + x) * q;
                        swapped.extend_from_slice(&got.cv[at..at + q]);
                    }
                }
                swapped
            },
            "frozen {frozen}: B_vc is B_cv's pair swapped"
        );
    }
}
