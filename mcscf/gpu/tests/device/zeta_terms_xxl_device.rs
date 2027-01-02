//! `fb_mcscf::zeta_terms::Tenants::lxxl` (tier 4): ζ's mixed third share
//! ∂³T/∂R∂R∂λ of T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ along a seeded column x^C,
//! on `casscf_hessian.json`'s stretched water at `h2o_631g_sa2`, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its orbitals C₀ (rows into
//! the tree's AO order, `pyscf_rows`), at a seeded ζ and seeded roots, the
//! fixture's turned off the eigenvectors and orthonormalized: nothing is
//! stationary. x^C is a seeded unit vector over `Tenants::lxl`'s layout,
//! the packed pairs, every root's CI rows and every pair's Θ.
//!
//! **Against the five-point central difference of `Tenants::lxl` · x^C**
//! along three seeded unit directions u_b, the committed reference
//! `zeta_terms_xxl_device_fd.json` (`docs/testing.md`, "Finite-difference
//! references are generated, not recomputed"), taken at R₀ + s h u_b,
//! s = ±1, ±2, the orbitals on the Löwdin path C₀ (C₀ᵀ S(R) C₀)^−½ and
//! the roots and parameters fixed, every displaced point its own plan.
//! `lxl` at R′ differentiates along the connection that starts at C′ =
//! C(R′), which leaves the Löwdin path from C₀ by the rotation κ = ⅛
//! [A_x, A(R′)] to first order in x (`zeta_terms_xyz_device.rs`, A(R) =
//! C₀ᵀ S(R) C₀ − 1), so the difference D(a, b) = u_aᵀ (d (lxl · x^C) /
//! dt along u_b) is e(a, b) = ∂³T(a, b, x^C) plus T's second derivative
//! along κ_ab = ⅛ [A_a, A_b] and x^C, and κ_ab is antisymmetric in (a,
//! b) where e is symmetric. So the check is
//!
//! ```text
//! ½ (D(a, b) + D(b, a)) = e(a, b),   e(a, b) = u_aᵀ e^xy[𝔡(x^C)] u_b
//! ```
//!
//! over the nine (a, b), within 1e-7 of the largest |e(a, b)|
//! (`docs/nevpt2_hessian.md`, "The bars", first row: the difference's
//! truncation, h⁴ at h = 2e-3 bohr, and its rounding, a few 1e-11 over h).
//! e^xy is read from `lxxl` at x^C on coordinate 0 alone, the group's
//! entries `(x, y, 0)` over their splits. D's own antisymmetry, the
//! rotation's share, and e^xy's asymmetry are printed and not gated.
//!
//! **The guard**: `lxl · x^C` over the coordinates at R₀, from the plan
//! `lxxl` runs in, is the reference's copy within [`GUARD_BAR`].

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use common::{fd, pyscf_rows};
use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::dense::{jacobi, matmul};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{max_abs, permuted, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, upload_at};
use fb_integrals::df_eri::{ActiveSpaceInto, Bases, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zeta_terms::{self, Polarized, xxl};
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;

/// The case of `casscf_hessian.json`.
const CASE: &str = "h2o_631g_sa2";
/// This file's references, `zeta_terms_xxl_device_fd.json`.
const TEST: &str = "zeta_terms_xxl_device";
/// The difference's step, bohr.
const STEP: f64 = 2e-3;
/// The three directions' seeds, then ζ's, the roots' and x^C's.
const SEEDS: [u64; 3] = [5390, 5391, 5392];
const ZETA_SEED: u64 = 5393;
const ROOTS_SEED: u64 = 5394;
const COLUMN_SEED: u64 = 5395;
/// What the reference was taken at: the step, ζ's seed, and the first and
/// the last of the three directions' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: ZETA_SEED,
    directions: [SEEDS[0], SEEDS[2]],
};
/// The check's bar, of the largest |e(a, b)|.
const BAR: f64 = 1e-7;
/// `lxl · x^C` at R₀ against the reference's, hartree/bohr: the fit's
/// rounding of each of the two runs, ε κ(M) = 4.4e-10 at the JKFIT
/// metric's κ(M) = 2e6, over the walk's terms of order one.
const GUARD_BAR: f64 = 1e-9;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The derivative's run, in atoms.
const ATOMS: usize = 2;

fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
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
    let mut out = packed.to_vec();
    out.resize(n * n, 0.0);
    unpack_lower(n, &mut out);
    out
}

/// `op(A) B` for column-major A (`a_rows × a_cols` stored) and B
/// (`inner × cols`), A transposed when `t`.
fn mul(a: &[f64], (a_rows, a_cols): (usize, usize), t: bool, b: &[f64], cols: usize) -> Vec<f64> {
    if t {
        matmul(
            &permuted(a, &[a_cols, a_rows], &[1, 0]),
            b,
            a_cols,
            a_rows,
            cols,
        )
    } else {
        matmul(a, b, a_rows, a_cols, cols)
    }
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
    /// x^C, a column in `lxl`'s layout.
    column: Vec<f64>,
    /// Whether this plan runs `lxxl` past `lxl`: the check's, not the
    /// generator's.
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
            _: &WriteScratch<'_>,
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
        staging = upload_at(held.gpu(0).stream(), &s.metric, &mut out.metric, 0, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload_at(held.gpu(0).stream(), &m1, &mut out.m1, 0, staging)?;
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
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

/// The undisplaced plan's own layout: the share's.
struct Probe {
    /// `lxl · x^C` a coordinate (`3 n_atom`).
    lxl: Vec<f64>,
    /// The check's `lxxl` at x^C on coordinate 0 (`(3 n_atom)³`).
    lxxl: Vec<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    layouts: Option<(
        derivative::Spans,
        exy::Spans,
        hessian_explicit::Spans,
        zeta_terms::Spans,
        Option<xxl::Spans>,
    )>,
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

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.orbitals;
        let calls = [
            derivative::least(&s.dims, &s.aux, (m, nc, a)),
            EriManager::active_space_least(&s.dims, (m, a), RING),
            exy::least(&s.dims, m),
            sa_terms::least(&s.dims, &s.aux, m),
            hessian_explicit::least(&s.dims, &s.aux, (nc, a), gpus),
            hessian_explicit::rotated_least(&s.dims, &s.aux, (m, nc, a), gpus),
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
        let atoms = s.n_atom();
        let mut explicit = hessian_explicit::Spans::new(&s.dims, atoms, (m, nc, a), 1);
        if s.center {
            explicit = explicit.with_rotation();
        }
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let mut walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (nr, ATOMS),
        );
        if s.center {
            walk = walk.with_rotation((&mut device, &mut pinned));
        }
        let mut connection =
            exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1);
        if s.center {
            connection = connection.with_rotation(&mut device);
        }
        let share = zeta_terms::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (m, nc, a),
            (dim, nr),
            (ATOMS, atoms),
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let along = if s.center {
            Some(xxl::Spans::new(
                (&mut device, &mut pinned),
                &s.dims,
                (m, nc, a),
                (dim, &s.weights),
                (ATOMS, atoms),
            )?)
        } else {
            None
        };
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            lxl: Vec::new(),
            lxxl: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * nr),
            layouts: Some((walk, connection, explicit, share, along)),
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

    #[expect(
        clippy::too_many_lines,
        reason = "the point, the polarized halves, the share's first derivative, then the share"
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
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (dim, nr) = (s.dim(), s.weights.len());
        let n3 = 3 * s.n_atom();
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let metric = part(&eri.metric, 0, q * q);
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.molecule);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let (walk, connection, explicit, share, along) =
            out.layouts.take().expect("the layout is home");
        let mut walk = walk.carve(lease);
        let mut connection = connection.carve(lease);
        let mut explicit = explicit.carve(lease);
        let mut share = share.carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.c, &mut out.c, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.roots, &mut out.roots, 0, staging)?;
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
        rdm::rdm12(
            held.gpu(0),
            (&sets.0, &sets.1),
            CiLayout::Full,
            &s.weights,
            &part(&out.roots, 0, dim * nr),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        let count = Pairs::new(m, nc, a)?.count();
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (_, back) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        out.staging = Some(back);
        let point = Point {
            c,
            h,
            fock: &matrices,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            rdms: (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            roots: part(&out.roots, 0, dim * nr),
            weights: &s.weights,
        };
        let mut gamma = vec![f64::NAN; a * a];
        let mut gamma2 = vec![f64::NAN; a.pow(4)];
        let mut fock_x = vec![f64::NAN; n3 * m * m];
        let mut orbital = vec![f64::NAN; n3 * count];
        let mut ci = vec![f64::NAN; n3 * dim * nr];
        let mut hamiltonian = vec![f64::NAN; n3 * nr * nr];
        let mut polarized = Polarized {
            gamma: &mut gamma,
            gamma2: &mut gamma2,
            stacks: Stacks {
                fock: &mut fock_x,
                rhs_orbital: &mut orbital,
                rhs_ci: &mut ci,
                rhs_theta: &mut [],
                hamiltonian: &mut hamiltonian,
            },
        };
        share.polarized(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&sx, &hx),
            m1,
            &point,
            (e_core, &into),
            &s.zeta,
            &mut polarized,
        )?;
        let size = s.column.len();
        let mut lxl = vec![f64::NAN; n3 * size];
        share.lxl(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&sx, &hx),
            m1,
            &point,
            &s.zeta,
            &polarized,
            &mut lxl,
        )?;
        out.lxl = (lxl.chunks(size))
            .map(|row| row.iter().zip(&s.column).map(|(p, x)| p * x).sum())
            .collect();
        let Some(along) = along else {
            return Ok(());
        };
        let mut along = along.carve(lease);
        let mut columns = vec![0.0; n3 * size];
        columns[..size].copy_from_slice(&s.column);
        let mut lxxl = vec![0.0; n3 * n3 * n3];
        share.lxxl(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&mut explicit, &mut connection, &mut along),
            (&sx, &hx, &charges),
            (metric, m1),
            &point,
            (e_core, &into),
            (&columns, 0..n3),
            &mut lxxl,
        )?;
        out.lxxl = lxxl;
        Ok(())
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
    #[expect(clippy::cast_precision_loss, reason = "a short length")]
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
/// Löwdin, budgeted and run; `center` runs `lxxl` past `lxl`.
fn run(f: &Fixture, (zeta, column): (&[f64], &[f64]), by: &[f64], center: bool) -> Plan<Run> {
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
    let bus = Arc::new(Run {
        ledger: testing::ledger(&devices).unwrap(),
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
            zeta: zeta.to_vec(),
            column: column.to_vec(),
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

/// ζ, a value a pair of the roots, and the unit column x^C.
fn seeded(f: &Fixture) -> (Vec<f64>, Vec<f64>) {
    let nr = f.weights.len();
    let (m, nc, a) = f.orbitals;
    let count = Pairs::new(m, nc, a).expect("the pairs").count();
    let n_pairs = nr * (nr - 1) / 2;
    let size = count + f.roots.len() + n_pairs;
    (draws(ZETA_SEED, n_pairs), fd::direction(COLUMN_SEED, size))
}

/// Slow (`docs/testing.md`, "Slow cases"): the push gate's
/// `zeta_lxy_on_sa2_is_ts_mixed_difference` holds the share its reference
/// differences.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lxxl_is_the_symmetrized_five_point_difference_of_lxl_on_the_lowdin_path() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let f = fixture();
    let (zeta, column) = seeded(&f);
    let center = run(&f, (&zeta, &column), &[], true);
    let n3 = 3 * center.bus().shared().n_atom();
    let reference = fd::read(TEST, &TAKEN, CASE);
    let moved = fd::guard(TEST, &reference, &center.output(ProbeS).lxl, GUARD_BAR);
    println!("{CASE} lxl · x^C off the reference's by {moved:.2e} (bar {GUARD_BAR:.1e})");
    // e^xy[𝔡(x^C)] from the group's (x, y, 0) over their splits.
    let t = &center.output(ProbeS).lxxl;
    let e: Vec<f64> = (0..n3 * n3)
        .map(|i| {
            let (x, y) = (i / n3, i % n3);
            let splits = 1 + usize::from(x == 0) + usize::from(y == 0);
            #[expect(clippy::cast_precision_loss, reason = "at most three")]
            let splits = splits as f64;
            t[i * n3] / splits
        })
        .collect();
    let asymmetry = (0..n3 * n3)
        .map(|i| (e[i] - e[(i % n3) * n3 + i / n3]).abs())
        .fold(0.0_f64, f64::max);
    let us: Vec<Vec<f64>> = SEEDS.iter().map(|&seed| fd::direction(seed, n3)).collect();
    // v_b = d (lxl · x^C) / dt along u_b.
    let differences = &reference.difference;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    let quadratic =
        |x: &[f64], y: &[f64]| -> f64 { (0..n3 * n3).map(|i| e[i] * x[i / n3] * y[i % n3]).sum() };
    let (mut gap, mut rotation, mut top) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..3 {
        for j in 0..3 {
            let d = |a: usize, b: usize| dot(&us[a], &differences[b]);
            let sym = 0.5 * (d(i, j) + d(j, i));
            let third = quadratic(&us[i], &us[j]);
            top = top.max(third.abs());
            gap = gap.max((sym - third).abs());
            rotation = rotation.max(0.5 * (d(i, j) - d(j, i)).abs());
        }
    }
    let largest = max_abs(&e);
    println!(
        "{CASE} ∂³T/∂R∂R∂λ · x^C: sym D off e by {gap:.2e} of max {top:.3e} (bar {:.1e}); \
         the rotation's share {rotation:.2e}; e^xy's asymmetry {asymmetry:.2e} of max element \
         {largest:.3e}",
        BAR * top
    );
    assert!(
        top > 0.0 && gap <= BAR * top,
        "{CASE} ∂³T/∂R∂R∂λ: off by {gap:e}"
    );
}

/// Writes `zeta_terms_xxl_device_fd.json`: the five-point difference of
/// `lxl · x^C` over the coordinates along each of [`SEEDS`]' directions,
/// and `lxl · x^C` at the undisplaced geometry, its guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let f = fixture();
    let (zeta, column) = seeded(&f);
    let n3 = 3 * f.atoms.len();
    let at = |by: &[f64]| {
        run(&f, (&zeta, &column), by, false)
            .output(ProbeS)
            .lxl
            .clone()
    };
    let difference = (SEEDS.iter())
        .map(|&seed| {
            let u = fd::direction(seed, n3);
            let [m2, m1, p1, p2] = [-2.0, -1.0, 1.0, 2.0]
                .map(|k| at(&u.iter().map(|x| k * STEP * x).collect::<Vec<_>>()));
            (0..n3)
                .map(|i| (m2[i] - 8.0 * m1[i] + 8.0 * p1[i] - p2[i]) / (12.0 * STEP))
                .collect()
        })
        .collect();
    let cases = BTreeMap::from([(
        CASE.to_owned(),
        fd::Case {
            value: at(&[]),
            difference,
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}
