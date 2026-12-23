//! `fb_mcscf::zeta_terms::xx` (tier 4): ζ's xx share Λᵀ (∂²T/∂λ∂λ) Λ of
//! T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩, its three blocks and their sum, the port of
//! `cpp-final:src/hessian/df_qd_zeta.cpp`'s `lxx` (its README, "The zeta
//! term"; `docs/nevpt2_hessian.md`, "The Z terms"), on `casscf_hessian.json`'s
//! stretched water at `h2o_631g_sa2` and `h2o_631g_sa3`, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, their orbitals (rows into
//! the tree's AO order, `pyscf_rows`) and roots loaded, at
//! `zeta_terms.json`'s seeded ζ and three columns in the operator's layout
//! at `Every`.
//!
//! One step builds the manager's B; a second folds each evaluation's ζ
//! into its transition RDMs by `gradient::Tenants::pair_rdms` at ½ 𝒵; a
//! third makes the active space and runs `xx::Tenants::blocks` once an
//! evaluation, as a caller would. Checked:
//!
//! - **The orbital block** against `lxx_orbital`, the mixed difference of T
//!   itself along the columns' orbital parts alone, and **the CI block**
//!   against `lxx_ci`, along their CI rows and Θ slots alone
//!   (`tools/emit/casscf_hessian_prototype.py --zeta`: T over C e^K and the
//!   roots (V e^A)_r, the exponentials exact, H without E_core and V_nn),
//!   **the orbital–CI block** against `lxx − lxx_orbital − lxx_ci`, and
//!   **the whole share** against `lxx`, the difference along the whole
//!   columns, each to 1e-7 hartree/bohr² absolute on every element
//!   (`docs/nevpt2_hessian.md`, "The bars": ζ's three shares; the
//!   orbital–CI reference's three estimates sum under 3e-8). Each block
//!   depends on its own parts of a column alone, so one call at the whole
//!   columns gives all three; the generator refuses an entry whose error
//!   estimate is past a tenth of the bar, or a block whose largest element
//!   is under ten bars, so a missing or wrong block fails.
//! - **On `h2o_631g_sa3`, lines at 1e-12 absolute**: for each block and
//!   the whole share (a) ζ = 0 gives zeros and (b) the share at ζ₁ + ζ₂
//!   less those at ζ₁ and at ζ₂, ζ₁ the reference's and ζ₂ a fixed one;
//!   for the whole share (c) roots 0 and 2 swapped, their CI vectors, ζ and
//!   the columns' CI blocks and Θ slots re-indexed (a slot negated where
//!   its pair's order reverses), and (d) root 1's sign flipped with its ζ,
//!   its CI blocks and Θ slots, each against the share at ζ₁.
//!
//! Every input is the fixture's or fixed here, none from a backend's
//! eigensolver or generator, so the reference holds on either card. Each
//! evaluation's folded RDMs are its own roots' and ζ's.
//!
//! Measured on the RTX 3080 (CUDA): the orbital block within 5.9e-12 of a
//! largest 7.5e-2 on SA2 and 2.4e-11 of 5.5e-2 on SA3, the CI block within
//! 3.1e-12 of 3.5e-2 and 5.9e-12 of 1.7e-2, the orbital–CI block within
//! 1.1e-11 of 2.3e-3 and 1.3e-11 of 6.0e-3, the whole share within 1.2e-11
//! of 8.4e-2 and 1.4e-11 of 5.5e-2, the lines under 5e-15; 0.4 s for both.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::gradient;
use fb_mcscf::zeta_terms::xx::{self, Blocks};

use crate::common;
use common::pyscf_rows;

/// Each block against its difference, hartree/bohr² absolute.
const BAR: f64 = 1e-7;
/// The two lines, absolute.
const EXACT: f64 = 1e-12;
/// ζ₂ of line (b), a value a pair of three roots.
const SECOND: [f64; 3] = [-0.31, 0.27, 0.18];
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    orbitals: (usize, usize, usize),
    alpha: StringSet,
    beta: StringSet,
    /// C, the tree's AO rows.
    c: Vec<f64>,
    n_roots: usize,
    /// The columns of an evaluation, and a column's doubles.
    k: usize,
    size: usize,
    evaluations: Vec<Evaluation>,
}

/// One call's roots, side by side, its ζ and its columns, side by side.
struct Evaluation {
    roots: Vec<f64>,
    zeta: Vec<f64>,
    columns: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    folds: Slot<Folds>,
    probe: Slot<Probe>,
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

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    () => {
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
    };
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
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
        let staging = out.staging.take().expect("the staging is home");
        out.staging = Some(upload(held, &s.metric, &mut out.metric, staging)?);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// `pair_rdms`' tenants and the two string sets' spans.
type FoldsLayout = (gradient::Spans, (Span<u64>, Span<u64>));

/// Each evaluation's folded transition RDMs (γ^ζ, Γ^ζ) by `pair_rdms`.
struct Folds {
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    folded: Vec<[Vec<f64>; 2]>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    layout: Option<FoldsLayout>,
}

#[derive(Clone, Copy)]
struct FoldsS;

impl Step<Run> for FoldsS {
    const NAME: &'static str = "folds";
    type Output = Folds;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Folds> {
        &bus.folds
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Folds> {
        let (m, nc, a) = s.orbitals;
        let (dim, nr) = (ci_dim(s), s.n_roots);
        let atoms = s.basis.natoms() as usize;
        let grad = gradient::Spans::lagrangian(&s.dims, atoms, (m, nc, a), (nr, dim), 1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        budget.locks(std::iter::once(LockId::Gpu(0)));
        Ok(Folds {
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            roots: budget.device(0, dim * nr),
            folded: Vec::new(),
            staging: Some(budget.pinned(0, (dim * nr).max(a.pow(4)))),
            strings_staging: Some(budget.pinned(0, strings)),
            layout: Some((grad, sets)),
        })
    }

    fn compute(
        out: &mut Folds,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let a = s.orbitals.2;
        let (dim, nr) = (ci_dim(s), s.n_roots);
        let (grad, sets) = out.layout.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, sets.0), &s.alpha),
            DeviceStringSet::new(lease.device(0, sets.1), &s.beta),
        );
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        let mut lagrange = grad.carve(lease)?;
        for Evaluation { roots, zeta, .. } in &s.evaluations {
            staging = upload(held, roots, &mut out.roots, staging)?;
            lagrange.pair_rdms(
                held,
                ((&sets.0, &sets.1), part(&out.roots, 0, dim * nr)),
                &pair_matrix(zeta, nr),
                (&mut out.gamma, &mut out.gamma2),
            )?;
            let (g1, g2);
            (g1, staging) = download(held, &out.gamma, a * a, staging)?;
            (g2, staging) = download(held, &out.gamma2, a.pow(4), staging)?;
            out.folded.push([g1, g2]);
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// ζ's pair matrix ½ 𝒵, `n × n` column-major: ζ_sr / 2 at (r, s) and (s, r).
fn pair_matrix(zeta: &[f64], n: usize) -> Vec<f64> {
    let mut p = vec![0.0; n * n];
    let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    for ((r, s), z) in pairs.zip(zeta) {
        p[r + n * s] = 0.5 * z;
        p[s + n * r] = 0.5 * z;
    }
    p
}

/// One evaluation's three blocks and their sum, each `k × k` at `u + k v`.
struct Share {
    orbital: Vec<f64>,
    ci: Vec<f64>,
    orbital_ci: Vec<f64>,
    total: Vec<f64>,
}

struct Probe {
    shares: Vec<Share>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    slab: Vec<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    columns: DeviceBuf<f64>,
    layouts: Option<(common::Tables, xx::Spans)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct ProbeS;

impl Step<Run> for ProbeS {
    const NAME: &'static str = "probe";
    type Output = Probe;
    type Reads = (EriS, FoldsS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Probe> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.orbitals;
        let calls = [
            EriManager::active_space_least(&s.dims, (m, a), RING),
            xx::least(&s.dims, (nc, a)),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        xx::fits(&s.dims, (nc, a), None)?;
        let (dim, nr) = (ci_dim(s), s.n_roots);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let share = xx::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &tables.sigmas.0,
            (m, nc, a),
            (nr, s.k),
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let staging = [n * m, n * n, dim * nr, a.pow(4), s.k * s.size];
        Ok(Probe {
            shares: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(dim * nr),
            columns: dev(s.k * s.size),
            layouts: Some((tables, share)),
            staging: Some(budget.pinned(0, staging.into_iter().max().unwrap_or(0))),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (tables, share) = out.layouts.take().expect("laid out once");
        let tables = tables.carve(lease, (&s.alpha, &s.beta));
        let mut share = share.carve(lease);
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        let (dim, nr, k) = (ci_dim(s), s.n_roots, s.k);
        let manager = &view.read(EriS).manager;
        let folds = &view.read(FoldsS).folded;
        let mut sets = tables.sets;
        let mut sigma = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        for (evaluation, [g1, g2]) in s.evaluations.iter().zip(folds) {
            let zeta = &evaluation.zeta;
            staging = upload(held, &evaluation.roots, &mut out.roots, staging)?;
            staging = upload(held, &evaluation.columns, &mut out.columns, staging)?;
            staging = upload(held, g1, &mut out.gamma, staging)?;
            staging = upload(held, g2, &mut out.gamma2, staging)?;
            let [mut orbital, mut ci, mut orbital_ci, mut total] =
                std::array::from_fn(|_| vec![f64::NAN; k * k]);
            share.blocks(
                manager,
                (&s.dims, &s.basis),
                held,
                (&mut sigma, (&sets.0, &sets.1)),
                (
                    part(&out.h, 0, n * n),
                    part(&out.c, 0, n * m),
                    part(&out.roots, 0, dim * nr),
                ),
                (e_core, &into),
                (
                    zeta,
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                ),
                &part(&out.columns, 0, k * s.size),
                &mut Blocks {
                    orbital: &mut orbital,
                    ci: &mut ci,
                    orbital_ci: &mut orbital_ci,
                    total: &mut total,
                },
            )?;
            out.shares.push(Share {
                orbital,
                ci,
                orbital_ci,
                total,
            });
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The reference's `[i][j]` values at `i + k j`.
fn square(v: &serde_json::Value) -> Vec<f64> {
    let rows: Vec<Vec<f64>> = (v.as_array().expect("rows").iter()).map(floats).collect();
    let k = rows.len();
    (0..k * k).map(|at| rows[at % k][at / k]).collect()
}

fn reference() -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(data().join("zeta_terms.json")).expect("the reference"),
    )
    .expect("the reference")
}

/// The plan on gpu0 for the case `name` at the evaluations `of` makes from
/// the fixture's roots, the reference's columns, a root's determinants and
/// the packed pairs, budgeted and run.
fn run(
    name: &str,
    case: &serde_json::Value,
    of: impl Fn(&[f64], &[f64], usize, usize) -> Vec<Evaluation>,
) -> Plan<Run> {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let fixture = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    assert_eq!(fixture["basis"], "6-31g");
    assert_eq!(fixture["aux_basis"], "cc-pvdz-jkfit");
    let n_roots = floats(&fixture["weights"]).len();
    let atoms = (fixture["atoms"].as_array().expect("atoms").iter())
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
    let molecule = Molecule::new(atoms, 0, 1);
    let size = |key: &str| fixture[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&fixture["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let arrays = &fixture["arrays"];
    let file = |key: &str| read(arrays[key].as_str().expect("an array"));
    let pyscf = file("c");
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let ci = file("ci");
    let dim = size("na") * size("nb");
    assert_eq!(ci.len(), dim * n_roots, "a root a weight");
    let columns: Vec<Vec<f64>> = (case["columns"].as_array().expect("columns").iter())
        .map(floats)
        .collect();
    let k = columns.len();
    let count = nc * (m - nc) + a * (m - nc - a);
    let size = count + dim * n_roots + n_roots * (n_roots - 1) / 2;
    for column in &columns {
        assert_eq!(
            column.len(),
            size,
            "a column in the operator's layout at Every"
        );
    }
    let evaluations = of(&ci, &columns.concat(), dim, count);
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
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let alpha = StringSet::new(a, electrons[0] as usize).unwrap();
    let beta = StringSet::new(a, electrons[1] as usize).unwrap();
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
            orbitals: (m, nc, a),
            alpha,
            beta,
            c,
            n_roots,
            k,
            size,
            evaluations,
        },
        eri: Slot::new(),
        folds: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(FoldsS).add(ProbeS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn off(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "the shapes agree");
    got.iter()
        .zip(want)
        .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()))
}

/// The first evaluation's blocks and the whole share against the
/// reference at [`BAR`], the orbital–CI block against `lxx` less the
/// other two blocks' entries.
fn check_reference(name: &str, plan: &Plan<Run>, case: &serde_json::Value) {
    let share = &plan.output(ProbeS).shares[0];
    let value = |key: &str| square(&case[key]["value"]);
    let cross: Vec<f64> = (value("lxx")
        .iter()
        .zip(value("lxx_orbital"))
        .zip(value("lxx_ci")))
    .map(|((whole, orbital), ci)| whole - orbital - ci)
    .collect();
    for (what, got, want) in [
        ("orbital", &share.orbital, value("lxx_orbital")),
        ("CI", &share.ci, value("lxx_ci")),
        ("orbital–CI", &share.orbital_ci, cross),
        ("whole share", &share.total, value("lxx")),
    ] {
        let (gap, top) = (off(got, &want), largest(&want));
        println!(
            "{name} xx {what}: off the difference by {gap:.2e} of max {top:.3e} (bar {BAR:.0e})"
        );
        assert!(
            top > 10.0 * BAR && gap <= BAR,
            "{name} xx {what}: off by {gap:e}"
        );
    }
}

/// The reference's evaluation alone.
fn as_given(zeta: Vec<f64>) -> impl Fn(&[f64], &[f64], usize, usize) -> Vec<Evaluation> {
    move |ci, columns, _, _| {
        vec![Evaluation {
            roots: ci.to_vec(),
            zeta: zeta.clone(),
            columns: columns.to_vec(),
        }]
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn zeta_xx_blocks_on_sa2_are_ts_mixed_differences() {
    let doc = reference();
    let case = &doc["cases"]["h2o_631g_sa2"];
    let plan = run("h2o_631g_sa2", case, as_given(floats(&case["zeta"])));
    check_reference("h2o_631g_sa2", &plan, case);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn zeta_xx_blocks_on_sa3_are_ts_mixed_differences_and_hold_their_lines() {
    let doc = reference();
    let case = &doc["cases"]["h2o_631g_sa3"];
    let z = floats(&case["zeta"]);
    let plan = run("h2o_631g_sa3", case, |ci, columns, dim, count| {
        let root = |r: usize| &ci[r * dim..(r + 1) * dim];
        let negated = |r: usize| root(r).iter().map(|x| -x).collect::<Vec<_>>();
        // Each column's CI block r from `roots[r]`'s, signed by
        // `ci_sign[r]`, its Θ slot p from `slots[p]`'s, signed; κ kept.
        let size = count + 3 * dim + 3;
        let relabel = |roots: [usize; 3], ci_sign: [f64; 3], slots: [(usize, f64); 3]| {
            let mut to = columns.to_vec();
            for (column, from) in to.chunks_exact_mut(size).zip(columns.chunks_exact(size)) {
                for r in 0..3 {
                    for i in 0..dim {
                        column[count + r * dim + i] = ci_sign[r] * from[count + roots[r] * dim + i];
                    }
                }
                for (p, &(q, sign)) in slots.iter().enumerate() {
                    column[count + 3 * dim + p] = sign * from[count + 3 * dim + q];
                }
            }
            to
        };
        let at = |roots: Vec<f64>, zeta: Vec<f64>, columns: Vec<f64>| Evaluation {
            roots,
            zeta,
            columns,
        };
        // Pairs (0, 1), (0, 2), (1, 2).
        vec![
            at(ci.to_vec(), z.clone(), columns.to_vec()),
            at(ci.to_vec(), vec![0.0; 3], columns.to_vec()),
            at(ci.to_vec(), SECOND.to_vec(), columns.to_vec()),
            at(
                ci.to_vec(),
                z.iter().zip(&SECOND).map(|(x, y)| x + y).collect(),
                columns.to_vec(),
            ),
            // Roots 0 and 2 swapped: new root r is old 2 − r; new (0, 1)
            // is old (1, 2) reversed, (0, 2) old (0, 2) reversed, (1, 2)
            // old (0, 1) reversed. ζ is symmetric, Θ antisymmetric.
            at(
                [root(2), root(1), root(0)].concat(),
                vec![z[2], z[1], z[0]],
                relabel([2, 1, 0], [1.0; 3], [(2, -1.0), (1, -1.0), (0, -1.0)]),
            ),
            // Root 1's sign flipped with ζ and Θ on (0, 1) and (1, 2).
            at(
                [root(0).to_vec(), negated(1), root(2).to_vec()].concat(),
                vec![-z[0], z[1], -z[2]],
                relabel(
                    [0, 1, 2],
                    [1.0, -1.0, 1.0],
                    [(0, -1.0), (1, 1.0), (2, -1.0)],
                ),
            ),
        ]
    });
    check_reference("h2o_631g_sa3", &plan, case);
    let shares = &plan.output(ProbeS).shares;
    let line = |what: &str, which: &str, gap: f64| {
        println!("h2o_631g_sa3 xx {what} ({which}): {gap:.2e} (bar {EXACT:.0e})");
        assert!(gap <= EXACT, "h2o_631g_sa3 xx {what} ({which}): {gap:e}");
    };
    for (what, block) in [
        (
            "orbital",
            (|s: &Share| s.orbital.clone()) as fn(&Share) -> Vec<f64>,
        ),
        ("CI", |s: &Share| s.ci.clone()),
        ("orbital–CI", |s: &Share| s.orbital_ci.clone()),
        ("whole share", |s: &Share| s.total.clone()),
    ] {
        let at = |i: usize| block(&shares[i]);
        line(what, "a, ζ = 0", largest(&at(1)));
        let parts: Vec<f64> = (at(0).iter().zip(&at(2))).map(|(x, y)| x + y).collect();
        line(what, "b, linear in ζ", off(&at(3), &parts));
    }
    let total = |i: usize| &shares[i].total;
    line(
        "whole share",
        "c, roots 0 and 2 swapped",
        off(total(4), total(0)),
    );
    line("whole share", "d, root 1's sign", off(total(5), total(0)));
}
