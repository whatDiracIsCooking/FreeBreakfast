//! `fb_mcscf::zeta_terms::third` (tier 4): ζ's third share of T = Σ_{r<s}
//! ζ_sr ⟨c_s|H|c_r⟩ along the path columns, and the covector
//! (∂²T/∂λ∂λ)·x^A, on `casscf_hessian.json`'s stretched water at
//! `h2o_631g_sa3`, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its
//! orbitals (rows into the tree's AO order, `pyscf_rows`), at a seeded ζ,
//! seeded roots (the fixture's turned off the eigenvectors and
//! orthonormalized) and a seeded column a coordinate over `Tenants::lxl`'s
//! layout: nothing is stationary.
//!
//! **The assembly** against the sum of its four groups' outputs at the
//! same inputs, each run on its own (`lxyz`, `lxxl` into zeros,
//! `xx_r::Tenants::blocks`' sum placed here at its three splits, `lll` into
//! zeros), within 1e-12 of the largest element: the assembly adds and
//! places, nothing more.
//!
//! **The share past `k3`** (`Tenants::lower`) plus `Share::k3`,
//! `df_cubic::k3` at T's density alone, against the assembly at the same
//! bar, the moved term over ten times it: a caller that takes its k = 3
//! from `df_cubic::k3` gets the whole share.
//!
//! **Check (b), the dot-product form**: ⟨(∂²T/∂λ∂λ)·x^A, x^B⟩ over every
//! pair of columns against x^Aᵀ `xx::Tenants::blocks` x^B, the existing
//! blocks' sum at the same ζ and roots, within 1e-12 of the largest
//! |element| of that sum: the covector is the same operator's other
//! contraction, so the bar is round-off.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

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
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::df_cubic::{K3Spans, k3_least};
use fb_mcscf::df_hessian::FirstDerivatives;
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zeta_terms::xx::{self, Blocks};
use fb_mcscf::zeta_terms::{self, Polarized, k0, third, xx_r, xxl, xyz};
use fb_mcscf::{sa_terms, third_derivative};

use crate::common;

/// The case of `casscf_hessian.json`.
const CASE: &str = "h2o_631g_sa3";
/// The seeds of ζ, the roots and the columns.
const ZETA_SEED: u64 = 5386;
const ROOTS_SEED: u64 = 5387;
const COLUMNS_SEED: u64 = 5388;
/// Both checks' bar, of the largest element: round-off.
const EXACT: f64 = 1e-12;
/// The ring of the manager's passes.
const RING: usize = 2;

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
    c: Vec<f64>,
    weights: Vec<f64>,
    roots: Vec<f64>,
    zeta: Vec<f64>,
    /// A column a coordinate, `size` each.
    columns: Vec<f64>,
    size: usize,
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

/// Every layout the probe carves: the walk, the operator, the two Hessian
/// parts and the share; the groups', the assembly's and `xx`'s.
struct Layouts {
    walk: derivative::Spans,
    operator: third_derivative::Spans,
    connection: exy::Spans,
    explicit: hessian_explicit::Spans,
    share: zeta_terms::Spans,
    /// The assembly's, the groups' run apart, then `Share::k3`'s alone.
    k3: [K3Spans; 3],
    moved: xyz::Spans,
    along: xxl::Spans,
    turned: xx_r::Spans,
    triple: k0::Spans,
    third: third::Spans,
    blocks: xx::Spans,
    tables: common::Tables,
}

struct Probe {
    /// The assembly's share, `(3 n_atom)³`.
    third: Vec<f64>,
    /// The four groups' outputs run apart, k = 3, 2, 1 placed and 0.
    groups: [Vec<f64>; 4],
    /// `Share::k3` alone, and `Tenants::lower` into zeros.
    split: [Vec<f64>; 2],
    /// A covector a column, and `xx`'s sum over the columns, `k × k`.
    covectors: Vec<f64>,
    xx: Vec<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    folded: [DeviceBuf<f64>; 2],
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    columns: DeviceBuf<f64>,
    layouts: Option<Layouts>,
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
            k3_least(&s.dims, &s.aux, (m, nc, a), gpus),
            xx::least(&s.dims, (nc, a)),
            EriManager::transform_least(&s.dims, (m, m)),
            EriManager::transform_derivative_least(&s.dims, &s.aux, (m, m)),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one layout: each span's length is read off the same dimensions, in the order they lie"
    )]
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        let orbitals = (m, nc, a);
        xx::fits(&s.dims, (nc, a), None)?;
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        EriManager::transform_derivative_fits(&s.dims, &s.aux, (m, m), None)?;
        let count = Pairs::new(m, nc, a)?.count();
        let (dim, nr) = (s.dim(), s.weights.len());
        let atoms = s.n_atom();
        let k = 3 * atoms;
        let explicit = hessian_explicit::Spans::new(&s.dims, atoms, orbitals, 1).with_rotation();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            orbitals,
            (nr, atoms),
        )
        .with_rotation((&mut device, &mut pinned));
        let operator = third_derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            orbitals,
            nr,
        )?;
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, orbitals, 1)
            .with_rotation(&mut device);
        let share = zeta_terms::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, nr),
            (atoms, atoms),
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let sets = (s.alpha.clone(), s.beta.clone());
        let mut k3 = || {
            K3Spans::new(
                (&mut device, &mut pinned),
                (&s.dims, atoms),
                orbitals,
                &sets,
                atoms,
            )
        };
        let k3 = [k3()?, k3()?, k3()?];
        let moved = xyz::Spans::new((&mut device, &mut pinned), &s.dims, atoms, orbitals);
        let along = xxl::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, &s.weights),
            (atoms, atoms),
        )?;
        let turned = xx_r::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, &s.weights),
            k,
            (atoms, atoms),
        )?;
        let triple = k0::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            orbitals,
            nr,
            k,
        )?;
        let third = third::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, nr),
            k,
            atoms,
        )?;
        let blocks = xx::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &tables.sigmas.0,
            orbitals,
            (nr, k),
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            third: Vec::new(),
            groups: Default::default(),
            split: Default::default(),
            covectors: Vec::new(),
            xx: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            folded: [a * a, a.pow(4)].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(dim * nr),
            columns: dev(k * s.size),
            layouts: Some(Layouts {
                walk,
                operator,
                connection,
                explicit,
                share,
                k3,
                moved,
                along,
                turned,
                triple,
                third,
                blocks,
                tables,
            }),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, dim * nr, a.pow(4), k * s.size]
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
        reason = "the point, lxy, the assembly, the groups apart, the covectors and xx's blocks"
    )]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let l = out.layouts.take().expect("laid out once");
        let tables = l.tables.carve(lease, (&s.alpha, &s.beta));
        let mut walk = l.walk.carve(lease);
        let mut operator = l.operator.carve(lease);
        let mut connection = l.connection.carve(lease);
        let mut explicit = l.explicit.carve(lease);
        let mut share = l.share.carve(lease);
        let mut moved = l.moved.carve(lease);
        let mut along = l.along.carve(lease);
        let mut turned = l.turned.carve(lease);
        let mut triple = l.triple.carve(lease);
        let mut third = l.third.carve(lease);
        let mut blocks = l.blocks.carve(lease);
        let [k3, k3_apart, k3_alone] = l.k3;
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (dim, nr, size) = (s.dim(), s.weights.len(), s.size);
        let n3 = 3 * s.n_atom();
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let metric = part(&eri.metric, 0, q * q);
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.molecule);
        let mut sets = tables.sets;
        let mut sigma = tables.sigma;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let sets = (&sets.0, &sets.1);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.c, &mut out.c, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.roots, &mut out.roots, 0, staging)?;
        staging = upload_at(
            held.gpu(0).stream(),
            &s.columns,
            &mut out.columns,
            0,
            staging,
        )?;
        let (h, c) = (part(&out.h, 0, n * n), part(&out.c, 0, n * m));
        let roots = part(&out.roots, 0, dim * nr);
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
            sets,
            CiLayout::Full,
            &s.weights,
            &roots,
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
            roots,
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
        let mut pieces = vec![f64::NAN; 4 * nn + q * q];
        let (three_center, rest) = pieces.split_at_mut(nn);
        let (cross_coulomb, rest) = rest.split_at_mut(nn);
        let (cross_exchange, rest) = rest.split_at_mut(nn);
        let (cross_active, w) = rest.split_at_mut(nn);
        let mut lxy = vec![f64::NAN; nn];
        share.lxy(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, sets),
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
        let lxy_pieces = (&pieces[4 * nn..], &terms[3 * nn..]);
        let mut share_third = vec![f64::NAN; n3 * nn];
        third.third(
            &mut share,
            manager,
            (&s.dims, (&s.basis, &s.aux), &s.molecule),
            held,
            (k3, lease),
            (&s.pool, &Built(s)),
            (&mut walk, &mut response, sets, &mut operator),
            (&mut explicit, &mut connection),
            (&mut moved, &mut along, &mut turned, &mut triple),
            (&sx, &hx, &charges),
            (metric, m1),
            (&point, (e_core, &into)),
            (&s.zeta, &polarized, lxy_pieces),
            &s.columns,
            &mut share_third,
        )?;
        out.third = share_third;
        // The groups apart: k = 3, 2 into zeros, 1 placed here, 0 into zeros.
        let mut g3 = vec![f64::NAN; n3 * nn];
        share.lxyz(
            manager,
            (&s.dims, (&s.basis, &s.aux), &s.molecule),
            held,
            (k3_apart, lease),
            (&s.pool, &Built(s)),
            (&mut explicit, &mut connection, &mut moved),
            (h, c),
            (metric, m1),
            &sx,
            &polarized,
            lxy_pieces,
            &mut g3,
        )?;
        let mut g2 = vec![0.0; n3 * nn];
        share.lxxl(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, sets),
            (&mut explicit, &mut connection, &mut along),
            (&sx, &hx, &charges),
            (metric, m1),
            &point,
            (e_core, &into),
            (&s.columns, 0..n3),
            &mut g2,
        )?;
        let [mut b_orbital, mut b_ci, mut b_orbital_ci, mut total] =
            std::array::from_fn(|_| vec![f64::NAN; n3 * nn]);
        turned.blocks(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut operator),
            (c, h),
            (sets, roots),
            ((&sx, &hx), m1),
            (&s.zeta, &s.columns),
            &mut Blocks {
                orbital: &mut b_orbital,
                ci: &mut b_ci,
                orbital_ci: &mut b_orbital_ci,
                total: &mut total,
            },
        )?;
        // Σ_(x|yz): the block at each of the three coordinates.
        let block = |z: usize, u: usize, v: usize| total[z * nn + u + n3 * v];
        let mut g1 = vec![0.0; n3 * nn];
        for x in 0..n3 {
            for y in 0..n3 {
                for z in 0..n3 {
                    g1[(x * n3 + y) * n3 + z] = block(x, y, z) + block(y, x, z) + block(z, x, y);
                }
            }
        }
        let mut g0 = vec![0.0; n3 * nn];
        triple.lll(
            manager,
            (&s.dims, &s.basis),
            held,
            (c, h),
            sets,
            (roots, &s.zeta),
            &s.columns,
            &mut g0,
        )?;
        out.groups = [g3, g2, g1, g0];
        let (mut alone, mut lower) = (vec![f64::NAN; n3 * nn], vec![0.0; n3 * nn]);
        share.k3(
            manager,
            (&s.dims, (&s.basis, &s.aux), &s.molecule),
            held,
            (k3_alone, lease),
            (&s.pool, &Built(s)),
            (h, c),
            metric,
            &polarized,
            lxy_pieces,
            &mut alone,
        )?;
        third.lower(
            &mut share,
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, sets, &mut operator),
            (&mut explicit, &mut connection),
            (&mut moved, &mut along, &mut turned, &mut triple),
            (&sx, &hx, &charges),
            (metric, m1),
            (&point, (e_core, &into)),
            &s.zeta,
            &s.columns,
            &mut lower,
        )?;
        out.split = [alone, lower];
        // The covectors, then xx's blocks at the folded RDMs, on H₀'s sigma.
        let mut covectors = vec![f64::NAN; n3 * size];
        third.covector(
            manager,
            (&s.dims, &s.basis),
            held,
            &mut operator,
            (c, h),
            sets,
            (roots, &s.zeta),
            &s.columns,
            &mut covectors,
        )?;
        out.covectors = covectors;
        staging = upload_at(held.gpu(0).stream(), &gamma, &mut out.folded[0], 0, staging)?;
        staging = upload_at(
            held.gpu(0).stream(),
            &gamma2,
            &mut out.folded[1],
            0,
            staging,
        )?;
        let [mut x_orbital, mut x_ci, mut x_orbital_ci, mut x_total] =
            std::array::from_fn(|_| vec![f64::NAN; nn]);
        blocks.blocks(
            manager,
            (&s.dims, &s.basis),
            held,
            (&mut sigma, sets),
            (h, c, roots),
            (e_core, &into),
            (
                &s.zeta,
                (
                    part(&out.folded[0], 0, a * a),
                    part(&out.folded[1], 0, a.pow(4)),
                ),
            ),
            &part(&out.columns, 0, n3 * size),
            &mut Blocks {
                orbital: &mut x_orbital,
                ci: &mut x_ci,
                orbital_ci: &mut x_orbital_ci,
                total: &mut x_total,
            },
        )?;
        out.xx = x_total;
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
    let molecule = molecule(&atoms);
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

fn molecule(atoms: &[(Element, [f64; 3])]) -> Molecule {
    let atoms = (atoms.iter())
        .map(|(element, r)| Atom {
            position: Double3 {
                x: r[0],
                y: r[1],
                z: r[2],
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

/// The plan at the fixture's geometry, C₀ orthonormalized by Löwdin,
/// budgeted and run.
fn run(f: &Fixture) -> Plan<Run> {
    let molecule = molecule(&f.atoms);
    let (basis, aux) = place(&molecule);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let (m, nc, a) = f.orbitals;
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
    let nr = f.weights.len();
    let dim = f.roots.len() / nr;
    let count = Pairs::new(m, nc, a).expect("the pairs").count();
    let size = count + dim * nr + nr * (nr - 1) / 2;
    let n3 = 3 * molecule.natoms() as usize;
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
            zeta: draws(ZETA_SEED, nr * (nr - 1) / 2),
            columns: draws(COLUMNS_SEED, n3 * size),
            size,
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

/// Slow: the push gate's `zeta_xx_blocks_on_sa2_are_ts_mixed_differences`
/// and `zeta_lxy_on_sa2_is_ts_mixed_difference` hold the shares it adds.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_third_share_is_its_groups_sum_and_the_covector_pairs_as_xx() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let f = fixture();
    let plan = run(&f);
    let got = plan.output(ProbeS);
    let s = plan.bus().shared();
    let (n3, size) = (3 * s.n_atom(), s.size);
    // The assembly against its groups' sum.
    let sum: Vec<f64> = (0..n3.pow(3))
        .map(|i| got.groups.iter().map(|g| g[i]).sum())
        .collect();
    let gap = (got.third.iter().zip(&sum)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    let top = max_abs(&sum);
    let tops = got.groups.each_ref().map(|g| max_abs(g));
    println!(
        "{CASE} third share: off its groups' sum by {gap:.2e} of max {top:.3e} (bar {:.1e}); \
         the groups' largest, k = 3, 2, 1, 0: {:.3e} {:.3e} {:.3e} {:.3e}",
        EXACT * top,
        tops[0],
        tops[1],
        tops[2],
        tops[3]
    );
    assert!(
        tops.iter().all(|&t| t > 0.0) && gap <= EXACT * top,
        "{CASE} third share: off by {gap:e}"
    );
    // The share past `k3`, and the moved term it holds.
    let [alone, lower] = &got.split;
    let (mut off, mut moved) = (0.0_f64, 0.0_f64);
    for (i, whole) in got.third.iter().enumerate() {
        off = off.max((alone[i] + lower[i] - whole).abs());
        moved = moved.max((got.groups[0][i] - alone[i]).abs());
    }
    println!(
        "{CASE} k3 and the share past it: off the whole by {off:.2e} (bar {:.1e}), the moved \
         term {moved:.3e}",
        EXACT * top
    );
    assert!(
        off <= EXACT * top && moved > 10.0 * EXACT * top,
        "{CASE} the share past k3: off by {off:e}, the moved term {moved:e}"
    );
    // ⟨(∂²T/∂λ∂λ)·x^A, x^B⟩ against x^Aᵀ xx x^B.
    let column = |a: usize| &s.columns[a * size..][..size];
    let covector = |a: usize| &got.covectors[a * size..][..size];
    let mut off = 0.0_f64;
    for a in 0..n3 {
        for b in 0..n3 {
            let dot: f64 = covector(a).iter().zip(column(b)).map(|(y, x)| y * x).sum();
            off = off.max((dot - got.xx[a + n3 * b]).abs());
        }
    }
    let scale = max_abs(&got.xx);
    println!(
        "{CASE} covector: ⟨y_A, x^B⟩ off xx's sum by {off:.2e} of max {scale:.3e} (bar {:.1e})",
        EXACT * scale
    );
    assert!(
        scale > 0.0 && off <= EXACT * scale,
        "{CASE} covector: off by {off:e}"
    );
}
