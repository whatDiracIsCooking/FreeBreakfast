//! `fb_mcscf::sa_terms::Tenants::lxl` (tier 4): a state-averaged root's
//! L_xλ, the caller's right-hand side at weights v plus I^x z, on
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals (`tools/emit/casscf_stretched_reference.py --part
//! hessian`), at the four state averages, (0.5, 0.5), (0.7, 0.3), three
//! equal and (0.5, 0.3, 0.2): the fixture's orbitals (rows into the tree's
//! AO order, `pyscf_rows`), roots, z and λ^x loaded, not solved. One step
//! builds the manager's B; a second, in one body, runs as a step's caller
//! would: `derivative`'s stacks over every atom at each root's one-hot
//! weights (and at v = (0.3, 0.7) for the two-root averages), then the
//! operator at each root's z, and `lxl` walking the atoms a run of one at
//! a time.
//!
//! - **L_xλ λ^y against `lxl_lambda`**, every root, to 1e-7 hartree/bohr²
//!   absolute (`df_sacasscf_hessian_gpu.cpp`'s bar, `docs/casscf_hessian.md`,
//!   "The bars"): the right-hand side at the root's one-hot weights.
//! - **I^F z** (`lxf`, no right-hand side), every root, its three field
//!   components at the generator's h^F = Cᵀ r_c C about the origin
//!   (`lxf_h`; the tree's dipole integrals give it to their agreement with
//!   PySCF's, ~1e-11 relative, printed), against `lxf_z`, the generator's
//!   SA Hessian along z at fixed parameters at the integrals (h^F, 0), to
//!   1e-10 of its largest
//!   element: E is linear in the integrals, so that is the field's
//!   derivative of the SA Hessian along z, and the generator holds its own
//!   λ-step error under 2e-11 of the largest and meets the ±1e-4 central
//!   difference in the field within that difference's rounding (≲ 1e-8).
//!   The CI rows are compared by their singlet parts, as
//!   `integral_derivative_device.rs` compares I^x z: the fixture's roots
//!   carry a quintet part under 1e-6 that its covectors leave out.
//! - **Linearity in v**, the two-root averages at root 0's z: L_xλ at
//!   v = (0.3, 0.7) less the multipliers' term alone (`rhs` none) against
//!   0.3 and 0.7 times the one-hot results less the same, to 1e-10 of the
//!   largest element: the stacks are linear in v and the Θ rule keeps
//!   them so; both sides are the one operator's, so only rounding
//!   separates them.
//! - **No right-hand side**, the two-root averages at root 0's z:
//!   L_xλ with `rhs` none against the one-hot result less root 0's stacks
//!   in the operator's layout (the module's Θ rule), to 1e-10 of the
//!   largest element: one addition apart.
//!
//! **Every pair's rotation** ([`Rotations::Every`] through
//! `sa_terms::Spans::with_rotations`), its own plan:
//!
//! - **L_xλ with no right-hand side against `lxl_every_*`** at the two
//!   cases with an equal pair, three equal weights and (0.4, 0.4, 0.2), at
//!   the fixture's seeded unit z with every pair's Θ drawn: I^x z over
//!   every coordinate, the equal pairs' Θ rows the new ones, against the
//!   generator's difference of Z·g's gradient along z at the integrals I^x
//!   (its `every` part, held to 1e-8 against half its step), to 1e-7
//!   absolute, the CI rows by their singlet parts.
//! - **Every against Unequal at (0.5, 0.3, 0.2)**, where every pair
//!   rotates already: the same layout, and L_xλ at root 0's z with no
//!   right-hand side and with a synthetic one at root 0's one-hot weights
//!   (pair (1, 2) not rotating there, so the Θ rule's zero is taken) the
//!   same to 1e-12 absolute, the one code path over the one layout.
//!
//! Measured on the RTX 3080 (CUDA): `lxl_lambda` within 3.0e-11 at every
//! root, of a largest 0.8; I^F z within 1.5e-12 of its largest element
//! (the tree's h^F off the generator's by 8.8e-11); linearity within
//! 1.3e-14 of the largest element; 3.3 s.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;

use common::{pyscf_rows, singlet};
use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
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
use fb_integrals_host::r_moment::moment_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::sa_terms::{self, Rhs};
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};
use fb_mcscf::zvector::rotating_pairs;

use crate::common;

/// L_xλ λ^y against `lxl_lambda`, hartree/bohr² absolute.
const BAR: f64 = 1e-7;
/// I^F z against `lxf_z`, of its largest element.
const FIELD_BAR: f64 = 1e-10;
/// Linearity in v, of the largest element.
const LINEAR_BAR: f64 = 1e-10;
/// With no right-hand side against the one-hot result less its stacks, of
/// the largest element: one addition apart, so rounding.
const NONE_BAR: f64 = 1e-10;
/// The mix the linearity is taken at.
const MIX: [f64; 2] = [0.3, 0.7];
const CASES: [&str; 4] = [
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
/// The ring of the manager's passes.
const RING: usize = 2;
/// The cases with an equal pair, at every pair's rotation.
const EVERY_CASES: [&str; 2] = ["h2o_631g_sa3", "h2o_631g_sa3_mixed"];
/// The case Every and Unequal agree at, its index in [`CASES`].
const ALL_ROTATE: usize = 3;
/// Every against Unequal where they are one layout: the same code path.
const SAME_BAR: f64 = 1e-12;

fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// The fixture's (orb, ci, theta) of `columns` vectors in the operator's
/// layout: the packed pairs, each root's d, then Θ_sr for each pair r < s
/// that rotates at `weights`, or with `every` each pair.
fn pack(
    (orb, ci, theta): (&[f64], &[f64], &[f64]),
    (m, nc, a): (usize, usize, usize),
    dim: usize,
    (weights, every): (&[f64], bool),
    columns: usize,
) -> Vec<f64> {
    let o = nc + a;
    let r = weights.len();
    let mut out = Vec::new();
    for col in 0..columns {
        let k = &orb[col * m * m..][..m * m];
        for q in 0..o {
            for p in (if q < nc { nc } else { o })..m {
                out.push(k[p + m * q]);
            }
        }
        out.extend_from_slice(&ci[col * dim * r..][..dim * r]);
        let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
        for ((low, high), rotates) in pairs.zip(rotating_pairs(weights)) {
            if rotates || every {
                out.push(theta[col * r * r + high + r * low]);
            }
        }
    }
    out
}

/// One root's z in the operator's layout, its `lxl_lambda`, and `lxf_z`,
/// the three field components' columns in the operator's layout.
struct Root {
    z: Vec<f64>,
    lxl_lambda: Vec<f64>,
    lxf_z: Vec<f64>,
}

struct Case {
    name: String,
    weights: Vec<f64>,
    /// C, the tree's AO rows.
    c: Vec<f64>,
    ci: Vec<f64>,
    /// λ^x, every coordinate's column in the operator's layout.
    lambda: Vec<f64>,
    /// The generator's h^F = Cᵀ r_c C, `3 n_mo²`.
    h_f: Vec<f64>,
    roots: Vec<Root>,
}

/// A case at every pair's rotation: C (the tree's AO rows), the roots, the
/// fixture's z and `lxl_every_*` (every coordinate's column) in the
/// operator's layout at [`Rotations::Every`].
struct EveryCase {
    name: String,
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    z: Vec<f64>,
    lxl: Vec<f64>,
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
    cases: Vec<Case>,
    every: Vec<EveryCase>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Probe>,
    every: Slot<Every>,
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

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.molecule.natoms() as usize;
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

/// One case's results: each root's L_xλ at its one-hot weights and its
/// I^F z, and for a two-root average at root 0's z, L_xλ at v = [`MIX`],
/// at e_1 and with no right-hand side, every coordinate's (or field
/// component's) column in the operator's layout.
struct Got {
    one_hot: Vec<Vec<f64>>,
    field: Vec<Vec<f64>>,
    linear: Option<[Vec<f64>; 3]>,
    /// For a two-root average, root 0's one-hot right-hand side in the
    /// operator's layout.
    rhs: Option<Vec<f64>>,
}

/// A right-hand side's stacks on the host: orbital, CI, Θ, and its weights.
type Owned = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// `owned`, `n3` coordinates' stacks of `count` pairs and `ci` CI rows
/// each, as columns in the operator's layout at the average's `weights`
/// (`sa_terms`' "The layout"): the packed pairs, the CI rows, then a Θ a
/// pair rotating at `weights`, `owned`'s row where its weights rotate the
/// pair too and 0 where they do not.
fn in_layout(
    (orbital, ci_rows, theta, at): &Owned,
    weights: &[f64],
    (count, ci, n3): (usize, usize, usize),
) -> Vec<f64> {
    let own = rotating_pairs(at).filter(|&p| p).count();
    let mut out = Vec::new();
    for x in 0..n3 {
        out.extend_from_slice(&orbital[x * count..][..count]);
        out.extend_from_slice(&ci_rows[x * ci..][..ci]);
        let mut from = theta[x * own..][..own].iter();
        for (average, mix) in rotating_pairs(weights).zip(rotating_pairs(at)) {
            let row = if mix { from.next().copied() } else { None };
            if average {
                out.push(row.unwrap_or(0.0));
            }
        }
    }
    out
}

/// `owned` as `lxl` takes it.
fn as_rhs((orbital, ci, theta, weights): &Owned) -> Rhs<'_> {
    Rhs {
        orbital,
        ci,
        theta,
        weights,
    }
}

struct Probe {
    got: Vec<Got>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Vec<Option<(derivative::Spans, third_derivative::Spans, sa_terms::Spans)>>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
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
            derivative::least(&s.dims, &s.aux, (m, nc, a)),
            sa_terms::least(&s.dims, &s.aux, m),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        sa_terms::fits(&s.dims, &s.aux, m, None)?;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let most = s.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let atoms = s.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let layouts = (s.cases.iter())
            .map(|case| {
                let nr = case.weights.len();
                let walk = derivative::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    &sizing,
                    (m, nc, a),
                    (nr, atoms),
                );
                let op = third_derivative::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    (&s.alpha, &s.beta),
                    (m, nc, a),
                    nr,
                )?;
                // The walk a run of one atom at a time.
                let terms = sa_terms::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    (m, nc, a),
                    (dim, &case.weights),
                    (1, 1),
                )?;
                Ok(Some((walk, op, terms)))
            })
            .collect::<Result<Vec<_>>>()?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        let widest = count + dim * most + most * (most - 1) / 2;
        lock_eri_and_every_gpu(budget);
        Ok(Probe {
            got: Vec::new(),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            z: budget.device(0, widest),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            roots: budget.device(0, dim * most),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            layouts,
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, a.pow(4), dim * most, widest]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the cases: the stacks at each weights, then each root's L_xλ"
    )]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut tables =
            (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let n_atom = s.molecule.natoms() as usize;
        let n3 = 3 * n_atom;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let (sx, hx) = one_electron(s);
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [
            (&mut tables.sets.0, &s.alpha),
            (&mut tables.sets.1, &s.beta),
        ] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        for (index, case) in s.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let (walk, op_spans, terms) = out.layouts[index].take().expect("the layout is home");
            let mut walk = walk.carve(lease);
            let mut op_tenants = op_spans.carve(lease);
            let mut terms = terms.carve(lease);
            staging = upload_at(held.gpu(0).stream(), &case.c, &mut out.c, 0, staging)?;
            staging = upload_at(held.gpu(0).stream(), &case.ci, &mut out.roots, 0, staging)?;
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a.pow(4)),
                ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut out.papa, 0, m * m * a * a),
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                s.e_nuc,
                (&mut tables.work, &mut out.slab),
                &mut into,
            )?;
            // The caller's stacks: each root's one-hot weights, and the mix.
            let mut at_weights: Vec<Vec<f64>> = (0..nroots)
                .map(|r| (0..nroots).map(|t| f64::from(u8::from(t == r))).collect())
                .collect();
            if nroots == 2 {
                at_weights.push(MIX.to_vec());
            }
            let mut stacks_at: Vec<Owned> = Vec::new();
            for weights in at_weights {
                rdm::rdm12(
                    held.gpu(0),
                    (&tables.sets.0, &tables.sets.1),
                    CiLayout::Full,
                    &weights,
                    &part(&out.roots, 0, dim * nroots),
                    &mut part_mut(&mut out.gamma, 0, a * a),
                    &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                    &mut out.rdm_scratch,
                )?;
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
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (nc, a),
                    (e_core, &into),
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    (&mut out.fock_scratch, staging),
                    &mut matrices,
                )?;
                staging = back;
                let point = Point {
                    c: part(&out.c, 0, n * m),
                    h: part(&out.h, 0, n * n),
                    fock: &matrices,
                    integrals: (
                        part(&into.ppaa, 0, m * m * a * a),
                        part(&into.papa, 0, m * m * a * a),
                    ),
                    rdms: (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    roots: part(&out.roots, 0, dim * nroots),
                    weights: &weights,
                };
                let n_theta = rotating_pairs(&weights).filter(|&p| p).count();
                let per = [m * m, count, dim * nroots, n_theta, nroots * nroots];
                let mut whole: [Vec<f64>; 5] = per.map(|p| vec![f64::NAN; n3 * p]);
                {
                    let [fock_x, orb, ci, theta, ham] = &mut whole;
                    let mut stacks = Stacks {
                        fock: fock_x,
                        rhs_orbital: orb,
                        rhs_ci: ci,
                        rhs_theta: theta,
                        hamiltonian: ham,
                    };
                    walk.run(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        (&mut tables.response, (&tables.sets.0, &tables.sets.1)),
                        0..n_atom,
                        (&sx, &hx),
                        m1,
                        &point,
                        &mut stacks,
                    )?;
                }
                let [_, orb, ci, theta, _] = whole;
                stacks_at.push((orb, ci, theta, weights));
            }
            let mut got = Got {
                one_hot: Vec::new(),
                field: Vec::new(),
                linear: None,
                rhs: None,
            };
            // The tree's dipole integrals give the generator's h^F to
            // their own agreement with PySCF's, which `derivative_device.rs`
            // holds; I^F z is taken at the generator's, printed against.
            let tree = field(s, &case.c);
            let h_f = &case.h_f;
            let apart = tree
                .iter()
                .zip(h_f)
                .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
            println!(
                "{}: the tree's h^F off the generator's by {apart:.2e}",
                case.name
            );
            for (r, root) in case.roots.iter().enumerate() {
                let size = root.z.len();
                staging = upload_at(held.gpu(0).stream(), &root.z, &mut out.z, 0, staging)?;
                let mut op = ThirdDerivative::new(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                    (&tables.sets.0, &tables.sets.1),
                    (part(&out.roots, 0, dim * nroots), &case.weights),
                    part(&out.z, 0, size),
                    &mut op_tenants,
                )?;
                let mut lxl = |rhs: Option<&Owned>, held: &mut Held<'_>| -> Result<Vec<f64>> {
                    let mut l = vec![f64::NAN; n3 * size];
                    let rhs = rhs.map(as_rhs);
                    terms.lxl(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        (&mut walk, &mut op),
                        (&sx, &hx),
                        m1,
                        part(&out.c, 0, n * m),
                        rhs.as_ref(),
                        &mut l,
                    )?;
                    Ok(l)
                };
                got.one_hot.push(lxl(Some(&stacks_at[r]), held)?);
                if nroots == 2 && r == 0 {
                    let ci = dim * nroots;
                    got.rhs = Some(in_layout(&stacks_at[0], &case.weights, (count, ci, n3)));
                    got.linear = Some([
                        lxl(Some(&stacks_at[2]), held)?,
                        lxl(Some(&stacks_at[1]), held)?,
                        lxl(None, held)?,
                    ]);
                }
                let mut l = vec![f64::NAN; 3 * size];
                terms.lxf(held, &mut op, h_f, None, &mut l)?;
                got.field.push(l);
            }
            out.got.push(got);
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// h^F = Cᵀ r_c C at the orbitals `c` (the tree's AO rows), the dipole
/// integrals r_c about the origin, `3 n_mo²`.
fn field(s: &Shared, c: &[f64]) -> Vec<f64> {
    let n = s.dims.n_ao;
    let m = s.orbitals.0;
    let mut r = vec![0.0; 3 * n * n];
    moment_into(&s.basis, [0.0; 3], 1, &mut r);
    let mut h_f = vec![0.0; 3 * m * m];
    for k in 0..3 {
        let rk = &r[k * n * n..][..n * n];
        for q in 0..m {
            let rc: Vec<f64> = (0..n)
                .map(|mu| (0..n).map(|nu| rk[mu + n * nu] * c[nu + n * q]).sum())
                .collect();
            for p in 0..m {
                h_f[k * m * m + p + m * q] = (0..n).map(|mu| c[mu + n * p] * rc[mu]).sum();
            }
        }
    }
    h_f
}

/// The plan on gpu0, budgeted and run.
#[expect(
    clippy::too_many_lines,
    reason = "one plan's inputs, each read into the bus its step shares"
)]
fn run(every_pair: bool, averages: &[&str]) -> Plan<Run> {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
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
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let dim = size("na") * size("nb");
    let electrons = floats(&first["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let n3 = 3 * molecule.natoms() as usize;
    let cases = averages
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let weights = floats(&case["weights"]);
            let array = |arrays: &serde_json::Value, key: &str| -> Vec<f64> {
                match arrays[key].as_str() {
                    Some(file) => read(file),
                    // No Θ where no pair rotates.
                    None => Vec::new(),
                }
            };
            let three = |arrays: &serde_json::Value, prefix: &str, columns: usize| {
                let every = false;
                pack(
                    (
                        &array(arrays, &format!("{prefix}orb")),
                        &array(arrays, &format!("{prefix}ci")),
                        &array(arrays, &format!("{prefix}theta")),
                    ),
                    (m, nc, a),
                    dim,
                    (&weights, every),
                    columns,
                )
            };
            let arrays = &case["arrays"];
            let pyscf = array(arrays, "c");
            let mut c = vec![0.0; n * m];
            for (to, &from) in order.iter().enumerate() {
                for i in 0..m {
                    c[to + n * i] = pyscf[from + n * i];
                }
            }
            let roots = (case["roots"].as_array().expect("roots").iter())
                .map(|root| {
                    let ra = &root["arrays"];
                    Root {
                        z: three(ra, "z_", 1),
                        lxl_lambda: array(ra, "lxl_lambda"),
                        lxf_z: three(ra, "lxf_z_", 3),
                    }
                })
                .collect();
            Case {
                name: (*name).to_owned(),
                c,
                ci: array(arrays, "ci"),
                lambda: three(arrays, "lambda_", n3),
                h_f: array(arrays, "lxf_h"),
                roots,
                weights,
            }
        })
        .collect();
    let every = EVERY_CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            let weights = floats(&case["weights"]);
            let arrays = &case["arrays"];
            let file = |key: &str| read(arrays[key].as_str().expect(key));
            let vector = |prefix: &str, columns| {
                pack(
                    (
                        &file(&format!("{prefix}orb")),
                        &file(&format!("{prefix}ci")),
                        &file(&format!("{prefix}theta")),
                    ),
                    (m, nc, a),
                    dim,
                    (&weights, true),
                    columns,
                )
            };
            let pyscf = file("c");
            let mut c = vec![0.0; n * m];
            for (to, &from) in order.iter().enumerate() {
                for i in 0..m {
                    c[to + n * i] = pyscf[from + n * i];
                }
            }
            EveryCase {
                name: (*name).to_owned(),
                c,
                ci: file("ci"),
                z: vector("every_z_", 1),
                lxl: vector("lxl_every_", n3),
                weights,
            }
        })
        .collect();
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let alpha = StringSet::new(a, electrons[0] as usize).unwrap();
    let beta = StringSet::new(a, electrons[1] as usize).unwrap();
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
            orbitals: (m, nc, a),
            alpha,
            beta,
            cases,
            every,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        every: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS);
    if every_pair {
        dag.add(EveryS);
    } else {
        dag.add(ProbeS);
    }
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The one-run checks (the module's doc) at the state averages `averages`.
fn lxl_and_lxf_match(averages: &[&str]) {
    let plan = run(false, averages);
    let s = &plan.bus().shared;
    let n3 = 3 * s.molecule.natoms() as usize;
    let probe = plan.output(ProbeS);
    assert_eq!(probe.got.len(), s.cases.len(), "every case ran");
    for (case, got) in s.cases.iter().zip(&probe.got) {
        let name = &case.name;
        let size = case.lambda.len() / n3;
        assert_eq!(
            got.one_hot.len(),
            case.roots.len(),
            "{name}: every root ran"
        );
        for (r, (want, l)) in case.roots.iter().zip(&got.one_hot).enumerate() {
            // L_xλ λ^y, (x, y) at x + n3 y.
            let mut lxl = vec![0.0; n3 * n3];
            for y in 0..n3 {
                for x in 0..n3 {
                    lxl[x + n3 * y] = (0..size)
                        .map(|i| l[i + size * x] * case.lambda[i + size * y])
                        .sum();
                }
            }
            let off = (lxl.iter())
                .zip(&want.lxl_lambda)
                .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()));
            println!(
                "{name} root {r}: L_xλ λ off `lxl_lambda` by {off:.2e} of max {:.3e} \
                 (bar {BAR:.0e})",
                max_abs(&want.lxl_lambda)
            );
            assert!(off <= BAR, "{name} root {r}: L_xλ λ off by {off:e}");
        }
        let pairs = Pairs::new(s.orbitals.0, s.orbitals.1, s.orbitals.2)
            .unwrap()
            .count();
        let ci = ci_dim(s) * case.weights.len();
        assert_eq!(
            got.field.len(),
            case.roots.len(),
            "{name}: every root's field ran"
        );
        for (r, (want, field)) in case.roots.iter().zip(&got.field).enumerate() {
            // Each component's CI rows by their singlet parts.
            let mut have = field.clone();
            for column in have.chunks_exact_mut(size) {
                let rows = singlet(&s.alpha, &s.beta, &column[pairs..pairs + ci]);
                column[pairs..pairs + ci].copy_from_slice(&rows);
            }
            let top = max_abs(&want.lxf_z);
            let off = (have.iter())
                .zip(&want.lxf_z)
                .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()));
            println!(
                "{name} root {r}: I^F z off `lxf_z` by {off:.2e} of max {top:.3e} \
                 ({:.2e} relative, bar {FIELD_BAR:.0e})",
                off / top
            );
            assert!(
                top > 0.0 && off <= FIELD_BAR * top,
                "{name} root {r}: I^F z off by {off:e} of {top:e}"
            );
        }
        if let Some([mix, e1, alone]) = &got.linear {
            let e0 = &got.one_hot[0];
            let want: Vec<f64> = (0..mix.len())
                .map(|i| MIX[0] * (e0[i] - alone[i]) + MIX[1] * (e1[i] - alone[i]))
                .collect();
            let have: Vec<f64> = mix.iter().zip(alone).map(|(v, z)| v - z).collect();
            let top = max_abs(mix);
            let off = (have.iter())
                .zip(&want)
                .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()));
            println!(
                "{name} at v = {MIX:?}: off the one-hot mix by {off:.2e} of max {top:.3e} \
                 ({:.2e} relative, bar {LINEAR_BAR:.0e}); the multipliers' term max {:.3e}",
                off / top,
                max_abs(alone)
            );
            assert!(
                top > 0.0 && max_abs(alone) > 0.0 && off <= LINEAR_BAR * top,
                "{name}: L_xλ is not linear in v, off by {off:e} of {top:e}"
            );
            // With no right-hand side: the one-hot result less root 0's
            // stacks in the operator's layout.
            let rhs = got.rhs.as_ref().expect("root 0's stacks");
            let e0 = &got.one_hot[0];
            let top = max_abs(e0);
            let off = (alone.iter())
                .zip(e0.iter().zip(rhs))
                .fold(0.0_f64, |w, (z, (e, g))| w.max((z - (e - g)).abs()));
            println!(
                "{name} with no right-hand side: off the one-hot result less its stacks by \
                 {off:.2e} of max {top:.3e} ({:.2e} relative, bar {NONE_BAR:.0e})",
                off / top
            );
            assert!(
                top > 0.0 && off <= NONE_BAR * top,
                "{name}: no right-hand side is not the one-hot result less its stacks, \
                 off by {off:e} of {top:e}"
            );
        }
    }
}

/// The gate's: two roots at weights (0.7, 0.3).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lxl_and_lxf_are_the_fixtures_and_linear_at_unequal_weights() {
    lxl_and_lxf_match(&["h2o_631g_sa2_unequal"]);
}

/// The four state averages.
///
/// Slow (`docs/testing.md`, "Slow cases"): ten roots' walks;
/// `lxl_and_lxf_are_the_fixtures_and_linear_at_unequal_weights` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lxl_and_lxf_are_the_fixtures_and_linear_in_the_weights() {
    if fb_core::testing::fast_tests() {
        return;
    }
    lxl_and_lxf_match(&CASES);
}

/// The Every run's results: each equal-pair case's L_xλ with no right-hand
/// side, and at [`ALL_ROTATE`] Unequal's and Every's sizes and L_xλ with
/// none and with the synthetic right-hand side, every coordinate's column
/// in the operator's layout.
struct Every {
    lxl: Vec<Vec<f64>>,
    sizes: [usize; 2],
    same: [[Vec<f64>; 2]; 2],
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    layouts: Option<(
        derivative::Spans,
        third_derivative::Spans,
        [sa_terms::Spans; 2],
    )>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

/// A right-hand side at root 0's one-hot weights over three roots, its
/// values a fixed function of their index: Θ for the pairs (0, 1) and
/// (0, 2), the ones those weights rotate.
fn synthetic(n3: usize, count: usize, ci: usize) -> Owned {
    let fill = |len: usize, phase: f64| -> Vec<f64> {
        (0..len).map(|i| (0.37 * i as f64 + phase).sin()).collect()
    };
    let weights = vec![1.0, 0.0, 0.0];
    let own = rotating_pairs(&weights).filter(|&p| p).count();
    (
        fill(n3 * count, 0.1),
        fill(n3 * ci, 0.2),
        fill(n3 * own, 0.3),
        weights,
    )
}

#[derive(Clone, Copy)]
struct EveryS;

impl Step<Run> for EveryS {
    const NAME: &'static str = "every";
    type Output = Every;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Every> {
        &bus.every
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.orbitals;
        let calls = [
            derivative::least(&s.dims, &s.aux, (m, nc, a)),
            sa_terms::least(&s.dims, &s.aux, m),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Every> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        sa_terms::fits(&s.dims, &s.aux, m, None)?;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let atoms = s.molecule.natoms() as usize;
        // Every case here is three roots: one layout of each, carved once.
        let weights = [1.0 / 3.0; 3];
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (3, atoms),
        );
        let op = third_derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            (m, nc, a),
            3,
        )?;
        // The walk a run of one atom at a time. At three roots every pair
        // has a slot under either choice at (0.5, 0.3, 0.2), so the two
        // layouts are laid out at the averages they run at.
        let mut terms = |weights: &[f64], rotations| {
            sa_terms::Spans::with_rotations(
                (&mut device, &mut pinned),
                &s.dims,
                (m, nc, a),
                (dim, weights),
                (1, 1),
                rotations,
            )
        };
        let unequal = terms(&s.cases[ALL_ROTATE].weights, Rotations::Unequal)?;
        let every = terms(&weights, Rotations::Every)?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        let widest = count + dim * 3 + 3;
        lock_eri_and_every_gpu(budget);
        Ok(Every {
            lxl: Vec::new(),
            sizes: [0; 2],
            same: Default::default(),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            z: budget.device(0, widest),
            roots: budget.device(0, dim * 3),
            layouts: Some((walk, op, [unequal, every])),
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, dim * 3, widest]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Every,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut tables =
            (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let n3 = 3 * s.molecule.natoms() as usize;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let (sx, hx) = one_electron(s);
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [
            (&mut tables.sets.0, &s.alpha),
            (&mut tables.sets.1, &s.beta),
        ] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let (walk, op_spans, [unequal, every]) = out.layouts.take().expect("laid out once");
        let mut walk = walk.carve(lease);
        let mut op_tenants = op_spans.carve(lease);
        let mut terms = [unequal.carve(lease), every.carve(lease)];
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        // One L_xλ: the operator at `rotations` and z, then `lxl` through
        // the terms laid out at the same choice.
        let mut one = |held: &mut Held<'_>,
                       out: &mut Every,
                       (weights, z, rotations): (&[f64], &[f64], Rotations),
                       rhs: Option<&Owned>|
         -> Result<(usize, Vec<f64>)> {
            let size = z.len();
            let mut op = ThirdDerivative::with_rotations(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                (&tables.sets.0, &tables.sets.1),
                (part(&out.roots, 0, dim * 3), weights),
                part(&out.z, 0, size),
                &mut op_tenants,
                rotations,
            )?;
            let at = usize::from(rotations == Rotations::Every);
            let mut l = vec![f64::NAN; n3 * size];
            let rhs = rhs.map(as_rhs);
            terms[at].lxl(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut walk, &mut op),
                (&sx, &hx),
                m1,
                part(&out.c, 0, n * m),
                rhs.as_ref(),
                &mut l,
            )?;
            Ok((op.size(), l))
        };
        // I^x z at every pair's rotation.
        for case in &s.every {
            staging = upload_at(held.gpu(0).stream(), &case.c, &mut out.c, 0, staging)?;
            staging = upload_at(held.gpu(0).stream(), &case.ci, &mut out.roots, 0, staging)?;
            staging = upload_at(held.gpu(0).stream(), &case.z, &mut out.z, 0, staging)?;
            let (size, l) = one(held, out, (&case.weights, &case.z, Rotations::Every), None)?;
            assert_eq!(size, case.z.len(), "{}: the layout", case.name);
            out.lxl.push(l);
        }
        // Every against Unequal where every pair rotates already.
        let case = &s.cases[ALL_ROTATE];
        let z = &case.roots[0].z;
        let rhs = synthetic(n3, count, dim * 3);
        staging = upload_at(held.gpu(0).stream(), &case.c, &mut out.c, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &case.ci, &mut out.roots, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), z, &mut out.z, 0, staging)?;
        for (k, rotations) in [Rotations::Unequal, Rotations::Every]
            .into_iter()
            .enumerate()
        {
            let (size, none) = one(held, out, (&case.weights, z, rotations), None)?;
            let (_, with) = one(held, out, (&case.weights, z, rotations), Some(&rhs))?;
            out.sizes[k] = size;
            out.same[k] = [none, with];
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// Every pair's rotation, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lxl_at_every_pairs_rotation_is_the_fixtures() {
    let plan = run(true, &CASES);
    let s = &plan.bus().shared;
    let n3 = 3 * s.molecule.natoms() as usize;
    let got = plan.output(EveryS);
    let (m, nc, a) = s.orbitals;
    let pairs = Pairs::new(m, nc, a).unwrap().count();
    let ci = ci_dim(s) * 3;
    assert_eq!(got.lxl.len(), s.every.len(), "every case ran");
    for (case, l) in s.every.iter().zip(&got.lxl) {
        let size = case.z.len();
        // The CI rows by their singlet parts.
        let mut have = l.clone();
        for column in have.chunks_exact_mut(size) {
            let rows = singlet(&s.alpha, &s.beta, &column[pairs..pairs + ci]);
            column[pairs..pairs + ci].copy_from_slice(&rows);
        }
        assert_eq!(have.len(), n3 * size, "{}: every coordinate", case.name);
        let off = |range: std::ops::Range<usize>| {
            (have.chunks_exact(size))
                .zip(case.lxl.chunks_exact(size))
                .flat_map(|(g, f)| g[range.clone()].iter().zip(&f[range.clone()]))
                .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()))
        };
        let (whole, theta) = (off(0..size), off(pairs + ci..size));
        let theta_top = (case.lxl.chunks_exact(size))
            .flat_map(|f| f[pairs + ci..].iter())
            .fold(0.0_f64, |l, v| l.max(v.abs()));
        println!(
            "{}: L_xλ at every pair off `lxl_every` by {whole:.2e} of max {:.3e}, its Θ rows \
             by {theta:.2e} of max {theta_top:.3e} (bar {BAR:.0e})",
            case.name,
            max_abs(&case.lxl)
        );
        assert!(
            theta_top > 0.0 && whole <= BAR,
            "{}: L_xλ off by {whole:e}",
            case.name
        );
    }
    let name = &s.cases[ALL_ROTATE].name;
    assert_eq!(got.sizes[0], got.sizes[1], "{name}: one layout");
    for (k, what) in ["no right-hand side", "the synthetic right-hand side"]
        .iter()
        .enumerate()
    {
        let (unequal, every) = (&got.same[0][k], &got.same[1][k]);
        let gap = (unequal.iter())
            .zip(every)
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!(
            "{name} with {what}: Every against Unequal {gap:.1e} of max {:.3e} \
             (bar {SAME_BAR:.0e})",
            max_abs(unequal)
        );
        assert!(
            max_abs(unequal) > 0.0 && gap <= SAME_BAR,
            "{name} with {what}: off by {gap:e}"
        );
    }
}
