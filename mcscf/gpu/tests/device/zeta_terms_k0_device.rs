//! `fb_mcscf::zeta_terms::k0::Tenants::lll` (tier 4): ζ's parameter third
//! share ∇³_λ T of T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ over three seeded columns,
//! on `casscf_hessian.json`'s stretched water at `h2o_631g_sa3`, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its orbitals (rows into
//! the tree's AO order, `pyscf_rows`), at a seeded ζ and seeded roots, the
//! fixture's turned off the eigenvectors and orthonormalized: nothing is
//! stationary. The columns x^A, x^B and x^C are seeded unit vectors over
//! `Tenants::lxl`'s layout, the packed pairs, every root's CI rows and every
//! pair's Θ.
//!
//! **Check (a)**: for each of the seven lines ℓ, the three columns and
//! their polarizations x^A ± x^B ± x^C, ∇³_λ T(ℓ, ℓ, ℓ) from the share's
//! trilinear tensor against the nine-point third central difference D of T
//! along s ℓ: the orbitals C e^{s K_ℓ} and the roots e^{s A_ℓ} c, both
//! exponentials on the host to round-off, A_ℓ the generator of
//! `third_derivative`'s parameters; and T at each point by the active
//! space there, `Σ_{r<s} ζ_sr (⟨h_eff, γ^rs⟩ + ½ ⟨(tu|vw), Γ^rs⟩)` over the
//! pairs' symmetric transition RDMs (`trans_rdm12`), core and V_nn
//! dropped since the roots stay orthonormal. The bar is the run's rule for
//! a third difference, `2 |D(h) − D(2h)| + 7.55 σ_T / h³` at h = 2e-2, σ_T
//! four ulp of the terms' absolute sum, from one run.
//!
//! The share builds `third_derivative`'s operator at two averages over the
//! roots turned into 𝒵's eigenbasis, which are no eigenvectors of H as
//! the operator's doc asks of its roots. So this check is also what holds
//! that the operator's sum uses no eigenvalue property of H.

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
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zeta_terms::k0;

use crate::common;
use common::{fd, pyscf_rows};

/// The case of `casscf_hessian.json`.
const CASE: &str = "h2o_631g_sa3";
/// The difference's step h along a line.
const STEP: f64 = 2e-2;
/// The three columns' seeds, then ζ's and the roots'.
const SEEDS: [u64; 3] = [5400, 5401, 5402];
const ZETA_SEED: u64 = 5403;
const ROOTS_SEED: u64 = 5404;
/// T's rounding σ_T, in units of ε times its terms' absolute sum: a few ulp.
const ULPS: f64 = 4.0;
/// The nine-point third difference's rounding bound, in units of σ_T / h³:
/// its weights' absolute sum.
const ROUNDING: f64 = 7.55;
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

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The `n × n` square of a packed lower triangle.
fn square(packed: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            out[p + n * r] = v;
            out[r + n * p] = v;
        }
    }
    out
}

/// `op(A) B` for column-major A (`a_rows × a_cols` stored) and B
/// (`inner × cols`), A transposed when `t`.
fn mul(a: &[f64], (a_rows, a_cols): (usize, usize), t: bool, b: &[f64], cols: usize) -> Vec<f64> {
    let (rows, inner) = if t {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let mut out = vec![0.0; rows * cols];
    for j in 0..cols {
        for k in 0..inner {
            let bkj = b[k + inner * j];
            for i in 0..rows {
                let aik = if t {
                    a[k + a_rows * i]
                } else {
                    a[i + a_rows * k]
                };
                out[i + rows * j] += aik * bkj;
            }
        }
    }
    out
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    orbitals: (usize, usize, usize),
    alpha: StringSet,
    beta: StringSet,
    /// C at this geometry, the tree's AO rows.
    c: Vec<f64>,
    weights: Vec<f64>,
    roots: Vec<f64>,
    zeta: Vec<f64>,
    /// x^A, x^B and x^C, side by side.
    columns: Vec<f64>,
}

impl Shared {
    fn dim(&self) -> usize {
        self.alpha.count() * self.beta.count()
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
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

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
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
    device: &impl DeviceSlice<f64>,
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
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, 3 * q * q)),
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
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
        out.staging = Some(staging);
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

/// The fixture's case: its atoms, sizes, orbitals and roots.
struct Fixture {
    atoms: Vec<(Element, [f64; 3])>,
    orbitals: (usize, usize, usize),
    electrons: (usize, usize),
    weights: Vec<f64>,
    /// C₀ in the tree's AO rows.
    c0: Vec<f64>,
    roots: Vec<f64>,
}

/// `len` seeded values of order one: `fd::direction`'s draws at `len + 1`,
/// scaled by its square root.
fn draws(seed: u64, len: usize) -> Vec<f64> {
    let v = fd::direction(seed, len + 1);
    #[allow(clippy::cast_precision_loss, reason = "a short length")]
    let scale = ((len + 1) as f64).sqrt();
    v[..len].iter().map(|x| x * scale).collect()
}

fn fixture() -> Fixture {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == CASE)
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let atoms: Vec<(Element, [f64; 3])> = (case["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at = floats(&a["coord"]);
            (
                Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
                [at[0], at[1], at[2]],
            )
        })
        .collect();
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&case["nelecas"]);
    let weights = floats(&case["weights"]);
    let arrays = &case["arrays"];
    let file = |key: &str| read(arrays[key].as_str().expect("an array"));
    let molecule = molecule(&atoms, &[]);
    let basis = place(&molecule).0;
    let n = basis.nao_sphe() as usize;
    let m = orbitals.0;
    let order = pyscf_rows(&basis);
    let pyscf = file("c");
    let mut c0 = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c0[to + n * i] = pyscf[from + n * i];
        }
    }
    // The fixture's roots turned by a seeded vector each and
    // orthonormalized: no eigenvectors of H.
    let ci = file("ci");
    let nr = weights.len();
    let dim = ci.len() / nr;
    let noise = draws(ROOTS_SEED, dim * nr);
    let mut roots: Vec<f64> = (ci.iter().zip(&noise))
        .map(|(x, e)| x + 0.2 * e / (dim as f64).sqrt())
        .collect();
    for r in 0..nr {
        for p in 0..r {
            let dot: f64 = (0..dim)
                .map(|i| roots[p * dim + i] * roots[r * dim + i])
                .sum();
            for i in 0..dim {
                roots[r * dim + i] -= dot * roots[p * dim + i];
            }
        }
        let norm = (0..dim)
            .map(|i| roots[r * dim + i].powi(2))
            .sum::<f64>()
            .sqrt();
        roots[r * dim..(r + 1) * dim]
            .iter_mut()
            .for_each(|x| *x /= norm);
    }
    Fixture {
        atoms,
        orbitals,
        electrons: (electrons[0] as usize, electrons[1] as usize),
        weights,
        c0,
        roots,
    }
}

/// The molecule at the fixture's atoms moved by `by` (`3 n_atom` bohr,
/// none when empty).
fn molecule(atoms: &[(Element, [f64; 3])], by: &[f64]) -> Molecule {
    let at = |i: usize| by.get(i).copied().unwrap_or(0.0);
    let atoms = (atoms.iter().enumerate())
        .map(|(k, (element, r))| Atom {
            position: Double3 {
                x: r[0] + at(3 * k),
                y: r[1] + at(3 * k + 1),
                z: r[2] + at(3 * k + 2),
            },
            element: *element,
        })
        .collect();
    Molecule::new(atoms, 0, 1)
}

fn place(molecule: &Molecule) -> (BasisSet, BasisSet) {
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(molecule).unwrap();
    (
        place(fb_io::basis::resolve_basis("6-31g").unwrap()),
        place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap()),
    )
}

/// The plan at the fixture's geometry moved by `by`, C₀ carried there by
/// Löwdin, budgeted and run; `center` runs `lxyz` and F^ζ too.
/// The plan at the fixture's geometry, budgeted and run.
fn run(f: &Fixture, (zeta, columns): (&[f64], &[f64])) -> Plan<Run> {
    let molecule = molecule(&f.atoms, &[]);
    let (basis, aux) = place(&molecule);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let metric = square(&fb_integrals_host::df_metric::metric(&aux), q);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let h: Vec<f64> = (square(&kinetic, n).iter().zip(&square(&potential, n)))
        .map(|(t, v)| t + v)
        .collect();
    let a = f.orbitals.2;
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
            orbitals: f.orbitals,
            alpha: StringSet::new(a, f.electrons.0).unwrap(),
            beta: StringSet::new(a, f.electrons.1).unwrap(),
            c: f.c0.clone(),
            weights: f.weights.clone(),
            roots: f.roots.clone(),
            zeta: zeta.to_vec(),
            columns: columns.to_vec(),
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ProbeS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The lines: the three columns, then their polarizations.
const LINES: [[f64; 3]; 7] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.0, -1.0, 1.0],
    [1.0, -1.0, -1.0],
];
/// The nine-point third difference's weights at s = k h, k = 1 to 4; at
/// −k, their negatives.
const STENCIL: [f64; 4] = [-61.0 / 30.0, 169.0 / 120.0, -3.0 / 10.0, 7.0 / 240.0];
/// The offsets T is taken at, in units of h: D(h)'s and D(2h)'s.
const OFFSETS: [i32; 12] = [-8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8];

struct Probe {
    /// ∇³_λ T over the three columns, `3³`.
    tensor: Vec<f64>,
    /// T at each line's offsets, with the terms' absolute sum there.
    energies: Vec<[(f64, f64); OFFSETS.len()]>,
    integrals: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    packed: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    slab: Vec<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    layouts: Option<k0::Spans>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct ProbeS;

impl Step<Run> for ProbeS {
    const NAME: &'static str = "probe";
    type Output = Probe;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Probe> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, _, a) = s.orbitals;
        let calls = [
            EriManager::transform_least(&s.dims, (m, m)),
            EriManager::active_space_least(&s.dims, (m, a), RING),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        let count = Pairs::new(m, nc, a)?.count();
        let (dim, nr) = (s.dim(), s.weights.len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let share = k0::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            (m, nc, a),
            nr,
            3,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            tensor: Vec::new(),
            energies: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            packed: dev(count),
            kappa: dev(m * m),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * nr),
            layouts: Some(share),
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, dim * nr, a.pow(4)]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the share, the columns' K, then T at every line's points"
    )]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let tables = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        let (dim, nr) = (s.dim(), s.weights.len());
        let lr = dim * nr;
        let count = Pairs::new(m, nc, a)?.count();
        let size = s.columns.len() / 3;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let mut sets = tables.sets;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut share = (out.layouts.take().expect("the layout is home")).carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.roots, &mut out.roots, staging)?;
        let mut tensor = vec![0.0; 27];
        share.lll(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
            (&sets.0, &sets.1),
            (part(&out.roots, 0, lr), &s.zeta),
            &s.columns,
            &mut tensor,
        )?;
        out.tensor = tensor;
        // Each column's K, unpacked on gpu0.
        let pairs = Pairs::new(m, nc, a)?;
        let mut kappas = Vec::new();
        for column in s.columns.chunks(size) {
            staging = upload(held, &column[..count], &mut out.packed, staging)?;
            pairs.unpack(held.gpu(0), &out.packed, &mut out.kappa)?;
            let (k, back) = download(held, &out.kappa, m * m, staging)?;
            staging = back;
            kappas.push(k);
        }
        // Each column's CI rows taken off every root, and its Θ_sr at s + R r.
        let c0 = &s.roots;
        let directions: Vec<(Vec<f64>, Vec<f64>)> = (s.columns.chunks(size))
            .map(|column| {
                let mut d = column[count..count + lr].to_vec();
                for r in 0..nr {
                    for q in 0..nr {
                        let c_q = &c0[q * dim..][..dim];
                        let dot: f64 = (0..dim).map(|i| c_q[i] * d[r * dim + i]).sum();
                        for i in 0..dim {
                            d[r * dim + i] -= dot * c_q[i];
                        }
                    }
                }
                let mut theta = vec![0.0; nr * nr];
                let every = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
                for ((low, high), value) in every.zip(&column[count + lr..]) {
                    theta[high + nr * low] = *value;
                    theta[low + nr * high] = -value;
                }
                (d, theta)
            })
            .collect();
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        for line in LINES {
            let mix = |parts: &dyn Fn(usize) -> Vec<f64>| -> Vec<f64> {
                let mut sum: Vec<f64> = parts(0).iter().map(|x| x * line[0]).collect();
                for (j, weight) in line.iter().enumerate().skip(1) {
                    for (t, x) in sum.iter_mut().zip(parts(j)) {
                        *t += weight * x;
                    }
                }
                sum
            };
            let kappa = mix(&|j| kappas[j].clone());
            let d = mix(&|j| directions[j].0.clone());
            let theta = mix(&|j| directions[j].1.clone());
            // A v = Σ_q [d_q (c_q · v) − c_q (d_q · v)] + Σ_{p,q} c_p Θ_pq (c_q · v).
            let generator = |v: &[f64]| -> Vec<f64> {
                let mut to = vec![0.0; dim];
                for q in 0..nr {
                    let (c_q, d_q) = (&c0[q * dim..][..dim], &d[q * dim..][..dim]);
                    let along_c: f64 = c_q.iter().zip(v).map(|(x, y)| x * y).sum();
                    let along_d: f64 = d_q.iter().zip(v).map(|(x, y)| x * y).sum();
                    for p in 0..nr {
                        let weight = theta[p + nr * q] * along_c;
                        for (t, x) in to.iter_mut().zip(&c0[p * dim..][..dim]) {
                            *t += weight * x;
                        }
                    }
                    for i in 0..dim {
                        to[i] += d_q[i] * along_c - c_q[i] * along_d;
                    }
                }
                to
            };
            let mut taken = [(0.0, 0.0); OFFSETS.len()];
            for (slot, &k) in taken.iter_mut().zip(&OFFSETS) {
                let t = f64::from(k) * STEP;
                let scaled: Vec<f64> = kappa.iter().map(|x| t * x).collect();
                let c = mul(&s.c, (n, m), false, &exponential(&scaled, m), m);
                let mut roots = vec![0.0; lr];
                for r in 0..nr {
                    let mut term = c0[r * dim..][..dim].to_vec();
                    let to = &mut roots[r * dim..][..dim];
                    to.copy_from_slice(&term);
                    for order in 1..60 {
                        term = (generator(&term).iter())
                            .map(|x| x * t / f64::from(order))
                            .collect();
                        to.iter_mut().zip(&term).for_each(|(p, q)| *p += q);
                        if term.iter().all(|x| x.abs() < 1e-300) {
                            break;
                        }
                    }
                }
                staging = upload(held, &c, &mut out.c, staging)?;
                staging = upload(held, &roots, &mut out.roots, staging)?;
                manager.active_space(
                    &s.dims,
                    &s.basis,
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (nc, a),
                    0.0,
                    (&mut work, &mut out.slab),
                    &mut into,
                )?;
                let (h_act, back) = download(held, &into.h_eff, a * a, staging)?;
                let (g_act, back) = download(held, &into.eri, a.pow(4), back)?;
                staging = back;
                let (mut value, mut scale) = (0.0, 0.0);
                let every = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
                for ((low, high), zeta) in every.zip(&s.zeta) {
                    rdm::trans_rdm12(
                        held.gpu(0),
                        (&sets.0, &sets.1),
                        CiLayout::Full,
                        &part(&out.roots, low * dim, dim),
                        &part(&out.roots, high * dim, dim),
                        &mut part_mut(&mut out.gamma, 0, a * a),
                        &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                        &mut out.rdm_scratch,
                    )?;
                    let (gamma, back) = download(held, &out.gamma, a * a, staging)?;
                    let (gamma2, back) = download(held, &out.gamma2, a.pow(4), back)?;
                    staging = back;
                    let one = h_act.iter().zip(&gamma).map(|(x, y)| x * y);
                    let two = g_act.iter().zip(&gamma2).map(|(x, y)| 0.5 * x * y);
                    let terms: Vec<f64> = one.chain(two).collect();
                    value += zeta * terms.iter().sum::<f64>();
                    scale += zeta.abs() * terms.iter().map(|x| x.abs()).sum::<f64>();
                }
                *slot = (value, scale);
            }
            out.energies.push(taken);
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// e^X of the `m × m` `x` by its Taylor series to round-off, `x` small.
fn exponential(x: &[f64], m: usize) -> Vec<f64> {
    let mut sum = vec![0.0; m * m];
    for p in 0..m {
        sum[p * (m + 1)] = 1.0;
    }
    let mut term = sum.clone();
    for order in 1..60 {
        term = (mul(&term, (m, m), false, x, m).iter())
            .map(|v| v / f64::from(order))
            .collect();
        sum.iter_mut().zip(&term).for_each(|(s, t)| *s += t);
        if term.iter().all(|v| v.abs() < 1e-300) {
            break;
        }
    }
    sum
}

/// Slow: the push gate's `zeta_xx_blocks_on_sa2_are_ts_mixed_differences`
/// holds T's second share beside it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lll_is_the_third_difference_of_t_along_its_lines() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let f = fixture();
    let nr = f.weights.len();
    let (m, nc, a) = f.orbitals;
    let count = Pairs::new(m, nc, a).expect("the pairs").count();
    let size = count + f.roots.len() + nr * (nr - 1) / 2;
    let zeta = draws(ZETA_SEED, nr * (nr - 1) / 2);
    let columns: Vec<f64> = (SEEDS.iter())
        .flat_map(|&seed| fd::direction(seed, size))
        .collect();
    let plan = run(&f, (&zeta, &columns));
    let got = plan.output(ProbeS);
    let t = &got.tensor;
    let cube = |l: &[f64; 3]| -> f64 {
        (0..27)
            .map(|i| t[i] * l[i / 9] * l[(i / 3) % 3] * l[i % 3])
            .sum()
    };
    let at = |taken: &[(f64, f64); OFFSETS.len()], k: i32| {
        taken[OFFSETS.iter().position(|&o| o == k).expect("an offset")].0
    };
    let (mut worst, mut top) = (0.0_f64, 0.0_f64);
    for (line, taken) in LINES.iter().zip(&got.energies) {
        let difference = |step: i32| -> f64 {
            let h = f64::from(step) * STEP;
            (STENCIL.iter().zip(1..))
                .map(|(w, k)| w * (at(taken, k * step) - at(taken, -k * step)))
                .sum::<f64>()
                / h.powi(3)
        };
        let (once, twice) = (difference(1), difference(2));
        let sigma = ULPS * f64::EPSILON * taken.iter().map(|p| p.1).fold(0.0, f64::max);
        let bar = 2.0 * (once - twice).abs() + ROUNDING * sigma / STEP.powi(3);
        let third = cube(line);
        top = top.max(third.abs());
        let off = (third - once).abs();
        println!(
            "{CASE} ∇³T along {line:?}: {third:.10e}, D(h) {once:.10e}, D(2h) {twice:.10e}, \
             off by {off:.2e}, bar {bar:.2e}"
        );
        worst = worst.max(off / bar);
        assert!(
            off <= bar,
            "{CASE} ∇³T along {line:?}: off by {off:e}, bar {bar:e}"
        );
    }
    let asymmetry = (0..27)
        .map(|i| {
            let (x, y, z) = (i / 9, (i / 3) % 3, i % 3);
            [y * 9 + x * 3 + z, x * 9 + z * 3 + y, z * 9 + y * 3 + x]
                .iter()
                .map(|&j| (t[i] - t[j]).abs())
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    println!(
        "{CASE} ∇³T: at most {worst:.2} of a bar, largest |∇³T(ℓ, ℓ, ℓ)| {top:.3e}; the \
         tensor's asymmetry {asymmetry:.2e}"
    );
    assert!(top > 0.0, "{CASE} ∇³T: a zero share");
}
