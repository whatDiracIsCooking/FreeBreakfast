//! `fb_mcscf::zeta_terms::Tenants::lxyz` (tier 4): ζ's skeleton third
//! share ∂³T/∂R∂R∂R of T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ at fixed parameters,
//! on `casscf_hessian.json`'s stretched water at `h2o_631g_sa2`, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its orbitals C₀ (rows into
//! the tree's AO order, `pyscf_rows`), at a seeded ζ and seeded roots, the
//! fixture's turned off the eigenvectors and orthonormalized: nothing is
//! stationary.
//!
//! **Against the five-point central difference of `Tenants::lxy`** along
//! three seeded unit directions u_c, at R₀ + s h u_c, s = ±1, ±2, the
//! orbitals on the Löwdin path C₀ (C₀ᵀ S(R) C₀)^−½ and the roots fixed,
//! every displaced point its own plan. `lxy` at R′ is the Hessian along
//! the connection that starts at C′ = C(R′), which is not the Löwdin path
//! from C₀ past first order: the two differ by the rotation U = 1 +
//! ⅛ [Δ, a] + (1/16) [a, Δ²] + O(a², Δ³), a = A(R′) and Δ = A(R) − A(R′),
//! A(R) = C₀ᵀ S(R) C₀ − 1. So the difference D_c(a, b) = u_aᵀ (d lxy /
//! dt) u_b is ∂³T(a, b, c) less T's response to that rotation's first
//! order in t. Symmetrized over (a, b, c), its terms through ∂²T/∂R∂κ and
//! the [a, Δ²] term cancel, and what is left is the orbital gradient's
//! 2 ⟨F^ζ, κ⟩ at κ = (1/24) Σ_c [A_ab, A_c], F^ζ the generalized Fock at
//! T's density (`fock::build` at γ^ζ, Γ^ζ less at zero RDMs):
//!
//! ```text
//! sym D (a, b, c) = ∂³T(a, b, c) − (1/12) Σ_(ab|c) ⟨S^ab, W_c⟩,   W_c = sym C₀ (F^ζ A_c − A_c F^ζ) C₀ᵀ
//! ```
//!
//! ⟨S^ab, W_c⟩ by `overlap_hessian`. The check is that line, within 1e-7
//! of the largest |∂³T(a, b, c)| (`docs/nevpt2_hessian.md`, "The bars",
//! first row: the difference's truncation, h⁴ at h = 2e-3 bohr, and its
//! rounding, a few 1e-11 over h); the line without the correction, and
//! the share's asymmetry under its index permutations, are printed and
//! not gated.
//!
//! Taken on the GH200 (CUDA, debug): within 2.4e-12 of a largest 2.9e-2,
//! 3.6e-4 without the rotation's correction, the asymmetry 3.6e-15; 4.7 s.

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
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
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
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::df_cubic::{K3Spans, k3_least};
use fb_mcscf::df_hessian::FirstDerivatives;
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zeta_terms::{self, Polarized, xyz};
use fb_recipes::davidson::jacobi;

use crate::common;
use common::{fd, pyscf_rows};

/// The case of `casscf_hessian.json`.
const CASE: &str = "h2o_631g_sa2";
/// The difference's step, bohr.
const STEP: f64 = 2e-3;
/// The three directions' seeds, then ζ's and the roots'.
const SEEDS: [u64; 3] = [5380, 5381, 5382];
const ZETA_SEED: u64 = 5383;
const ROOTS_SEED: u64 = 5384;
/// The check's bar, of the largest |∂³T(a, b, c)|.
const BAR: f64 = 1e-7;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The derivative's run, in atoms.
const ATOMS: usize = 2;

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

/// `C X Cᵀ`, C `n × m` and X `m × m`, column-major.
fn sandwich(c: &[f64], x: &[f64], (n, m): (usize, usize)) -> Vec<f64> {
    let y = mul(c, (n, m), false, x, m);
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            out[i + n * j] = (0..m).map(|k| y[i + n * k] * c[j + n * k]).sum();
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
    /// Whether this plan is the undisplaced one, which runs `lxyz` too.
    center: bool,
    pool: HostPool,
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

/// The host's first derivatives over every atom, k3's.
struct Built<'a>(&'a Shared);

impl FirstDerivatives for Built<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let s = self.0;
        metric_derivative_into(&s.aux, m1);
        overlap_derivative_into(&s.basis, 0..s.n_atom(), s_x);
    }

    fn core(&self, atoms: &std::ops::Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let s = self.0;
        kinetic_derivative_into(&s.basis, atoms.clone(), hx);
        let charges = point_charges(&s.molecule);
        potential_en_derivative_into(&s.basis, &charges, atoms.clone(), vx);
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// The undisplaced plan's own layouts: k3's, the moved term's.
type Center = (K3Spans, xyz::Spans);

struct Probe {
    lxy: Vec<f64>,
    /// At the center: ∂³T, F^ζ (`n_mo²`) and every coordinate's S^x.
    lxyz: Vec<f64>,
    fock_zeta: Vec<f64>,
    s_x: Vec<f64>,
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
        Option<Center>,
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
            hessian_explicit::least(&s.dims, &s.aux, (nc, a), gpus),
            hessian_explicit::rotated_least(&s.dims, &s.aux, (m, nc, a), gpus),
            k3_least(&s.dims, &s.aux, (m, nc, a), gpus),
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
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (nr, ATOMS),
        );
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1);
        let share = zeta_terms::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (m, nc, a),
            (dim, nr),
            (ATOMS, atoms),
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let center = if s.center {
            let sets = (s.alpha.clone(), s.beta.clone());
            let k3 = K3Spans::new(
                (&mut device, &mut pinned),
                (&s.dims, atoms),
                (m, nc, a),
                &sets,
                atoms,
            )?;
            let moved = xyz::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a));
            Some((k3, moved))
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
            lxy: Vec::new(),
            lxyz: Vec::new(),
            fock_zeta: Vec::new(),
            s_x: Vec::new(),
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
            layouts: Some((walk, connection, explicit, share, center)),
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
        reason = "the point, the share, then at the center its third share and F^ζ"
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
        let (walk, connection, explicit, share, center) =
            out.layouts.take().expect("the layout is home");
        let mut walk = walk.carve(lease);
        let mut connection = connection.carve(lease);
        let mut explicit = explicit.carve(lease);
        let mut share = share.carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.roots, &mut out.roots, staging)?;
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
        staging = back;
        let (nn, n2) = (n3 * n3, n * n);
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
        let mut terms = vec![f64::NAN; 3 * nn + 2 * n2];
        let (second, rest) = terms.split_at_mut(nn);
        let (fock_term, rest) = rest.split_at_mut(nn);
        let (twice, densities) = rest.split_at_mut(nn);
        let (density, weight) = densities.split_at_mut(n2);
        let mut blocks = vec![f64::NAN; 4 * nn + q * q];
        let (three_center, rest) = blocks.split_at_mut(nn);
        let (cross_coulomb, rest) = rest.split_at_mut(nn);
        let (cross_exchange, rest) = rest.split_at_mut(nn);
        let (cross_active, w) = rest.split_at_mut(nn);
        let mut lxy = vec![f64::NAN; nn];
        share.lxy(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&mut connection, &mut explicit),
            (&sx, &hx, &charges),
            (metric, m1),
            &point,
            (e_core, &into),
            &s.zeta,
            (
                &mut polarized,
                (
                    Connection {
                        second,
                        fock: fock_term,
                        twice,
                        density,
                        weight,
                    },
                    Pieces {
                        three_center,
                        cross_coulomb,
                        cross_exchange,
                        cross_active,
                        w,
                    },
                ),
            ),
            &mut lxy,
        )?;
        out.lxy = lxy;
        let Some((k3, moved)) = center else {
            out.staging = Some(staging);
            return Ok(());
        };
        let mut moved = moved.carve(lease);
        let mut lxyz = vec![f64::NAN; n3 * nn];
        share.lxyz(
            manager,
            (&s.dims, (&s.basis, &s.aux), &s.molecule),
            held,
            (k3, lease),
            (&s.pool, &Built(s)),
            (&mut explicit, &mut connection, &mut moved),
            (h, c),
            (metric, m1),
            &sx,
            &polarized,
            (&blocks[4 * nn..], &terms[3 * nn..]),
            &mut lxyz,
        )?;
        out.lxyz = lxyz;
        // F^ζ: F at (γ^ζ, Γ^ζ) less F at zero RDMs, the core's share
        // cancelled.
        let mut fock_at = |held: &mut Held<'_>,
                           rdms: (&[f64], &[f64]),
                           staging: PinnedBuf<f64>|
         -> Result<(Vec<f64>, PinnedBuf<f64>)> {
            let staging = upload(held, rdms.0, &mut out.gamma, staging)?;
            let staging = upload(held, rdms.1, &mut out.gamma2, staging)?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let (_, staging) = fock::build(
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
            download(held, &out.matrices[2], m * m, staging)
        };
        let (at_zeta, staging) = fock_at(held, (&gamma, &gamma2), staging)?;
        let zeros = vec![0.0; a.pow(4)];
        let (at_zero, staging) = fock_at(held, (&zeros[..a * a], &zeros), staging)?;
        out.fock_zeta = (at_zeta.iter().zip(&at_zero)).map(|(x, y)| x - y).collect();
        out.s_x = sx;
        out.staging = Some(staging);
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
fn run(f: &Fixture, zeta: &[f64], by: &[f64], center: bool) -> Plan<Run> {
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
            zeta: zeta.to_vec(),
            center,
            pool: HostPool::new(2).unwrap(),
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

/// Slow: the push gate's `zeta_lxy_on_sa2_is_ts_mixed_difference` holds
/// the share it differences.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the difference, the correction, then the line"
)]
fn lxyz_is_the_five_point_difference_of_lxy_on_the_lowdin_path() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let f = fixture();
    let nr = f.weights.len();
    let zeta = draws(ZETA_SEED, nr * (nr - 1) / 2);
    let center = run(&f, &zeta, &[], true);
    let got = center.output(ProbeS);
    let s = center.bus().shared();
    let (n3, n, m) = (3 * s.n_atom(), s.dims.n_ao, s.orbitals.0);
    let us: Vec<Vec<f64>> = SEEDS.iter().map(|&seed| fd::direction(seed, n3)).collect();
    // D_c = d lxy / dt along u_c, five points.
    let differences: Vec<Vec<f64>> = (us.iter())
        .map(|u| {
            let at = |k: f64| {
                let by: Vec<f64> = u.iter().map(|x| k * STEP * x).collect();
                run(&f, &zeta, &by, false).output(ProbeS).lxy.clone()
            };
            let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
            (0..n3 * n3)
                .map(|i| (m2[i] - 8.0 * m1[i] + 8.0 * p1[i] - p2[i]) / (12.0 * STEP))
                .collect()
        })
        .collect();
    // ∂³T(a, b, c) and its asymmetry.
    let t = &got.lxyz;
    let at = |x: usize, y: usize, z: usize| t[(x * n3 + y) * n3 + z];
    let mut asymmetry = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                for other in [at(y, x, z), at(x, z, y), at(z, y, x)] {
                    asymmetry = asymmetry.max((at(x, y, z) - other).abs());
                }
            }
        }
    }
    let cubic = |a: &[f64], b: &[f64], c: &[f64]| -> f64 {
        (0..n3 * n3 * n3)
            .map(|i| t[i] * a[i / (n3 * n3)] * b[(i / n3) % n3] * c[i % n3])
            .sum()
    };
    let quadratic = |mat: &[f64], a: &[f64], b: &[f64]| -> f64 {
        (0..n3 * n3).map(|i| mat[i] * a[i / n3] * b[i % n3]).sum()
    };
    // The rotation's correction: O_c = ⟨S^ab, W_c⟩ over (a, b).
    let c0 = &s.c;
    let f_zeta = &got.fock_zeta;
    let overlaps: Vec<Vec<f64>> = (us.iter())
        .map(|u| {
            let mut s_u = vec![0.0; n * n];
            for (x, ux) in u.iter().enumerate() {
                for (to, from) in s_u.iter_mut().zip(&got.s_x[x * n * n..(x + 1) * n * n]) {
                    *to += ux * from;
                }
            }
            let a_u = mul(c0, (n, m), true, &mul(&s_u, (n, n), false, c0, m), m);
            let fa = mul(f_zeta, (m, m), false, &a_u, m);
            let af = mul(&a_u, (m, m), false, f_zeta, m);
            let x: Vec<f64> = fa.iter().zip(&af).map(|(p, q)| p - q).collect();
            let w = sandwich(c0, &x, (n, m));
            let w_sym: Vec<f64> = (0..n * n)
                .map(|i| 0.5 * (w[i] + w[(i % n) * n + i / n]))
                .collect();
            overlap_hessian(&s.basis, &w_sym)
        })
        .collect();
    let (mut gap, mut raw, mut top) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let d = |a: usize, b: usize, c: usize| quadratic(&differences[c], &us[a], &us[b]);
                let sym =
                    (d(i, j, k) + d(j, i, k) + d(i, k, j) + d(k, i, j) + d(j, k, i) + d(k, j, i))
                        / 6.0;
                let o = |a: usize, b: usize, c: usize| quadratic(&overlaps[c], &us[a], &us[b]);
                let correction = (o(i, j, k) + o(i, k, j) + o(j, k, i)) / 12.0;
                let third = cubic(&us[i], &us[j], &us[k]);
                top = top.max(third.abs());
                gap = gap.max((sym - (third - correction)).abs());
                raw = raw.max((sym - third).abs());
            }
        }
    }
    let largest = t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!(
        "{CASE} ∂³T: sym D off ∂³T less the rotation by {gap:.2e} of max {top:.3e} \
         (bar {:.1e}); {raw:.2e} without the rotation; asymmetry {asymmetry:.2e} of max \
         element {largest:.3e}",
        BAR * top
    );
    assert!(top > 0.0 && gap <= BAR * top, "{CASE} ∂³T: off by {gap:e}");
}
