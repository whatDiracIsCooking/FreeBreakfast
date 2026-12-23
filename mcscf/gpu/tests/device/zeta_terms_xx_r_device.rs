//! `fb_mcscf::zeta_terms::xx_r` (tier 4): ζ's group k = 1, the three
//! blocks of x^Aᵀ ∂_C(∂²T/∂λ∂λ) x^B at the derivative integrals Ĩ^C, of
//! T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩, on `casscf_hessian.json`'s stretched water
//! at `h2o_631g_sa3`, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals,
//! its orbitals C₀ (rows into the tree's AO order, `pyscf_rows`), at a
//! seeded ζ, seeded roots (the fixture's turned off the eigenvectors and
//! orthonormalized: nothing is stationary) and three seeded columns in the
//! operator's layout at `Every`.
//!
//! **Against the five-point central difference of `xx::Tenants::blocks`**
//! along a seeded unit direction u, at R₀ + s h u, s = ±1, ±2, the
//! orbitals on the Löwdin path C₀ (C₀ᵀ S(R) C₀)^−½ and the roots, ζ, its
//! folded RDMs and the columns fixed, every displaced point its own plan.
//! `xx` at R′ is a function of R′ and C(R′) alone, and the Löwdin path's
//! first order is the connection C₀ τ^u, τ = −½ C₀ᵀ S^u C₀, that Ĩ^u
//! folds in: a first difference takes no frame correction, where
//! `zeta_terms_xyz_device.rs`'s, of a second derivative, does. Each block
//! Σ_z u_z B[z] is within 1e-7 of the largest |element| of the three
//! blocks and their sum (`docs/nevpt2_hessian.md`, "The bars", first row:
//! the difference's truncation, h⁴ at h = 2e-3 bohr, and its rounding, a
//! few 1e-11 over h). Each block's own largest is printed, and the check
//! refuses a block whose largest is under a hundred bars, so a missing
//! block fails.
//!
//! Taken on the GH200 (CUDA, debug): the orbital block within 4.0e-10 of
//! a largest 0.83, the CI block 6.7e-11 of 2.1, the orbital–CI block
//! 6.5e-11 of 2.1, their sum 4.5e-10 of 3.2 (bar 3.2e-7); 1.0 s.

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
use fb_ci::sigma::SigmaSpans;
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
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zeta_terms::xx::{self, Blocks};
use fb_mcscf::zeta_terms::xx_r;
use fb_mcscf::{derivative, gradient, third_derivative};
use fb_recipes::davidson::jacobi;

use crate::common;
use common::{fd, pyscf_rows};

/// The case of `casscf_hessian.json`.
const CASE: &str = "h2o_631g_sa3";
/// The difference's step, bohr.
const STEP: f64 = 2e-3;
/// The direction's, ζ's, the roots' and the columns' seeds.
const DIRECTION_SEED: u64 = 5382;
const ZETA_SEED: u64 = 5383;
const ROOTS_SEED: u64 = 5384;
const COLUMNS_SEED: u64 = 5385;
/// The columns.
const K: usize = 3;
/// The check's bar, of the largest |element|.
const BAR: f64 = 1e-7;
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

/// `a^{-1/2}` of the symmetric positive `n × n` `a`: U diag(d^−½) Uᵀ.
fn inverse_sqrt(a: &[f64], n: usize) -> Vec<f64> {
    let mut d = a.to_vec();
    let mut u = vec![0.0; n * n];
    jacobi(&mut d, &mut u, n);
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            out[i + n * j] = (0..n)
                .map(|k| u[i + n * k] * u[j + n * k] / d[k + n * k].sqrt())
                .sum();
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
    e_nuc: f64,
    molecule: Molecule,
    orbitals: (usize, usize, usize),
    alpha: StringSet,
    beta: StringSet,
    /// C at this geometry, the tree's AO rows.
    c: Vec<f64>,
    weights: Vec<f64>,
    roots: Vec<f64>,
    zeta: Vec<f64>,
    /// The K columns side by side, and a column's doubles.
    columns: Vec<f64>,
    size: usize,
    /// Whether this plan is the undisplaced one, which runs `xx_r` too.
    center: bool,
}

impl Shared {
    fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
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

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.n_atom();
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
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

/// Three blocks and their sum, side by side.
type Four = [Vec<f64>; 4];

/// The undisplaced plan's own layouts: the walk, the operator and the
/// share's.
type Center = (derivative::Spans, third_derivative::Spans, xx_r::Spans);

struct Probe {
    /// `xx`'s blocks at this point, `K × K` each.
    xx: Four,
    /// At the center, `xx_r`'s, `3 n_atom K²` each.
    xx_r: Four,
    integrals: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    slab: Vec<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    columns: DeviceBuf<f64>,
    layouts: Option<(gradient::Spans, common::Tables, xx::Spans, Option<Center>)>,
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
        let (m, nc, a) = s.orbitals;
        let calls = [
            EriManager::active_space_least(&s.dims, (m, a), RING),
            xx::least(&s.dims, (nc, a)),
            EriManager::transform_least(&s.dims, (m, m)),
            EriManager::transform_derivative_least(&s.dims, &s.aux, (m, m)),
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
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        EriManager::transform_derivative_fits(&s.dims, &s.aux, (m, m), None)?;
        let (dim, nr, atoms) = (s.dim(), s.weights.len(), s.n_atom());
        let grad = gradient::Spans::lagrangian(&s.dims, atoms, (m, nc, a), (nr, dim), 1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(grad.gpu0().0);
        let _: Span<u8> = pinned.span(grad.gpu0().1);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let share = xx::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &tables.sigmas.0,
            (m, nc, a),
            (nr, K),
        )?;
        let center = if s.center {
            let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
            let walk = derivative::Spans::new(
                (&mut device, &mut pinned),
                &s.dims,
                &sizing,
                (m, nc, a),
                (nr, atoms),
            );
            let operator = third_derivative::Spans::new(
                (&mut device, &mut pinned),
                &s.dims,
                (&s.alpha, &s.beta),
                (m, nc, a),
                nr,
            )?;
            let k1 = xx_r::Spans::new(
                (&mut device, &mut pinned),
                &s.dims,
                (m, nc, a),
                (dim, &s.weights),
                K,
                (atoms, atoms),
            )?;
            Some((walk, operator, k1))
        } else {
            None
        };
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let q = s.dims.n_aux;
        let staging = [n * m, n * n, dim * nr, a.pow(4), K * s.size];
        Ok(Probe {
            xx: Default::default(),
            xx_r: Default::default(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            slab: vec![f64::NAN; q * a * m],
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(dim * nr),
            columns: dev(K * s.size),
            layouts: Some((grad, tables, share, center)),
            staging: Some(budget.pinned(0, staging.into_iter().max().unwrap_or(0))),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the folded RDMs, the active space, xx's blocks, then at the center xx_r's"
    )]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (grad, tables, share, center) = out.layouts.take().expect("laid out once");
        let mut lagrange = grad.carve(lease)?;
        let tables = tables.carve(lease, (&s.alpha, &s.beta));
        let mut share = share.carve(lease);
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (dim, nr) = (s.dim(), s.weights.len());
        let eri = view.read(EriS);
        let manager = &eri.manager;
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
        staging = upload(held, &s.roots, &mut out.roots, staging)?;
        staging = upload(held, &s.columns, &mut out.columns, staging)?;
        lagrange.pair_rdms(
            held,
            ((&sets.0, &sets.1), part(&out.roots, 0, dim * nr)),
            &pair_matrix(&s.zeta, nr),
            (&mut out.gamma, &mut out.gamma2),
        )?;
        let (h, c) = (part(&out.h, 0, n * n), part(&out.c, 0, n * m));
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
            (h, c, m),
            (nc, a),
            s.e_nuc,
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        let [mut orbital, mut ci, mut orbital_ci, mut total] =
            std::array::from_fn(|_| vec![f64::NAN; K * K]);
        share.blocks(
            manager,
            (&s.dims, &s.basis),
            held,
            (&mut sigma, (&sets.0, &sets.1)),
            (h, c, part(&out.roots, 0, dim * nr)),
            (e_core, &into),
            (
                &s.zeta,
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            ),
            &part(&out.columns, 0, K * s.size),
            &mut Blocks {
                orbital: &mut orbital,
                ci: &mut ci,
                orbital_ci: &mut orbital_ci,
                total: &mut total,
            },
        )?;
        out.xx = [orbital, ci, orbital_ci, total];
        out.staging = Some(staging);
        let Some((walk, operator, k1)) = center else {
            return Ok(());
        };
        let mut walk = walk.carve(lease);
        let mut operator = operator.carve(lease);
        let mut k1 = k1.carve(lease);
        let ao = one_electron(s);
        let len = 3 * s.n_atom() * K * K;
        let [mut orbital, mut ci, mut orbital_ci, mut total] =
            std::array::from_fn(|_| vec![f64::NAN; len]);
        k1.blocks(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut operator),
            (c, h),
            ((&sets.0, &sets.1), part(&out.roots, 0, dim * nr)),
            ((&ao.0, &ao.1), part(&eri.m1, 0, 3 * q * q)),
            (&s.zeta, &s.columns),
            &mut Blocks {
                orbital: &mut orbital,
                ci: &mut ci,
                orbital_ci: &mut orbital_ci,
                total: &mut total,
            },
        )?;
        out.xx_r = [orbital, ci, orbital_ci, total];
        Ok(())
    }

    no_files!();
}

/// The fixture's case: its atoms, sizes, orbitals and roots, and the
/// seeded ζ and columns.
struct Fixture {
    atoms: Vec<(Element, [f64; 3])>,
    orbitals: (usize, usize, usize),
    electrons: (usize, usize),
    weights: Vec<f64>,
    /// C₀ in the tree's AO rows.
    c0: Vec<f64>,
    roots: Vec<f64>,
    zeta: Vec<f64>,
    columns: Vec<f64>,
    size: usize,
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
    let (m, nc, a) = orbitals;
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
    let count = Pairs::new(m, nc, a).expect("the pairs").count();
    let size = count + dim * nr + nr * (nr - 1) / 2;
    Fixture {
        atoms,
        orbitals,
        electrons: (electrons[0] as usize, electrons[1] as usize),
        weights,
        c0,
        roots,
        zeta: draws(ZETA_SEED, nr * (nr - 1) / 2),
        columns: draws(COLUMNS_SEED, K * size),
        size,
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
/// Löwdin, budgeted and run; `center` runs `xx_r` too.
fn run(f: &Fixture, by: &[f64], center: bool) -> Plan<Run> {
    let molecule = molecule(&f.atoms, by);
    let (basis, aux) = place(&molecule);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let m = f.orbitals.0;
    let s = square(&fb_integrals_host::s_overlap::overlap(&basis), n);
    let carried = mul(&f.c0, (n, m), true, &mul(&s, (n, n), false, &f.c0, m), m);
    let c = mul(&f.c0, (n, m), false, &inverse_sqrt(&carried, m), m);
    let metric = square(&fb_integrals_host::df_metric::metric(&aux), q);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let h: Vec<f64> = (square(&kinetic, n).iter().zip(&square(&potential, n)))
        .map(|(t, v)| t + v)
        .collect();
    let e_nuc = nuclear_repulsion_energy(&molecule);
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
            e_nuc,
            molecule,
            orbitals: f.orbitals,
            alpha: StringSet::new(a, f.electrons.0).unwrap(),
            beta: StringSet::new(a, f.electrons.1).unwrap(),
            c,
            weights: f.weights.clone(),
            roots: f.roots.clone(),
            zeta: f.zeta.clone(),
            columns: f.columns.clone(),
            size: f.size,
            center,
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

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// Slow: the push gate's `k1_products_are_the_harness_a_z_b_a` holds the
/// products it takes and `zeta_xx_blocks_on_sa2_are_ts_mixed_differences`
/// the blocks it differences.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_blocks_at_the_derivative_integrals_are_the_five_point_difference_of_xx() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let f = fixture();
    let begin = std::time::Instant::now();
    let center = run(&f, &[], true);
    let got = center.output(ProbeS);
    let n3 = 3 * center.bus().shared().n_atom();
    let kk = K * K;
    let u = fd::direction(DIRECTION_SEED, n3);
    // Σ_z u_z B[z] of each block.
    let along: Vec<Vec<f64>> = (got.xx_r.iter())
        .map(|block| {
            (0..kk)
                .map(|at| (0..n3).map(|z| u[z] * block[z * kk + at]).sum())
                .collect()
        })
        .collect();
    let at = |k: f64| {
        let by: Vec<f64> = u.iter().map(|x| k * STEP * x).collect();
        run(&f, &by, false).output(ProbeS).xx.clone()
    };
    let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
    let top = along.iter().fold(0.0_f64, |l, b| l.max(largest(b)));
    let names = ["orbital", "CI", "orbital–CI", "total"];
    let mut worst = 0.0_f64;
    for (b, name) in names.iter().enumerate() {
        let difference: Vec<f64> = (0..kk)
            .map(|i| (m2[b][i] - 8.0 * m1[b][i] + 8.0 * p1[b][i] - p2[b][i]) / (12.0 * STEP))
            .collect();
        let gap =
            (along[b].iter().zip(&difference)).fold(0.0_f64, |w, (x, y)| w.max((x - y).abs()));
        let own = largest(&along[b]);
        println!(
            "{CASE} k = 1 {name} block: off the difference by {gap:.2e} of its largest {own:.3e} \
             (bar {:.1e})",
            BAR * top
        );
        assert!(
            own > 100.0 * BAR * top,
            "{CASE} k = 1 {name} block: largest {own:e} is under a hundred bars"
        );
        worst = worst.max(gap);
    }
    println!(
        "{CASE} k = 1: worst {worst:.2e} of max {top:.3e}; {:.1} s",
        begin.elapsed().as_secs_f64()
    );
    assert!(worst <= BAR * top, "{CASE} k = 1: off by {worst:e}");
}
