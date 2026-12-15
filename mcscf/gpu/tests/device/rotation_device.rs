//! `fb_mcscf::derivative::Tenants::fock_rotated`,
//! `fb_mcscf::exy::Tenants::rotated` and
//! `fb_mcscf::hessian_explicit::Tenants::rotated`, and
//! `fb_mcscf::sa_terms::Tenants::{z_o, z_c, lxy}` over them (tier 4) on
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals, at each of the four state averages' committed
//! orbitals and roots (loaded, not solved) and the averaged RDMs: L_xy's
//! z_o part, E_xy's pieces differentiated along C → C (1 + ε K) at fixed
//! MO-basis RDMs.
//!
//! One step runs, per case, `derivative`'s F^\[x\] and `exy`'s pieces at
//! C exp(ε K), C exp(−ε K) and C with K = root 0's `z_orb`,
//! `hessian_explicit`'s at C exp(±h K) and C exp(±2 h K), then the rotated
//! calls at C; and for every root `sa_terms`' z_o pieces at its own z and
//! z_c's transition densities, then z_o's again with root's and z's
//! densities folded into its explicit pass.
//!
//! - **Each rotated piece against the difference** of the unrotated one,
//!   within 1e-7 of its largest element. F^\[x\] and `exy`'s take the
//!   central difference at ε = 1e-4: its truncation is ε² times the piece's
//!   third derivative along K, ‖K‖ ≤ 0.17 here, and its rounding about
//!   1e-16 / ε of the piece's size. `hessian_explicit`'s take the
//!   five-point difference at h = 2e-3: its explicit pass's accumulation
//!   moves an evaluation by about 2e-12 hartree/bohr², which over 2ε reached
//!   the bar (1.0e-7 of `three_center` once on the 3080), and over 12 h is
//!   about 1e-9, the truncation h⁴ times the fifth derivative about 1e-14. The difference is over parameters at one
//!   geometry, a fraction of a second, so it is taken here and not
//!   committed.
//!   - **F^\[x\]**: its outer index rotates with C in the difference, so
//!     `fock_rotated`, whose outer index is held, is the difference
//!     less `F^[x] K − K F^[x]` (`Kᵀ F − F Kᵀ` with K antisymmetric).
//!   - **`exy`'s and `hessian_explicit`'s pieces**: `second`, `fock` (at
//!     each C's F^\[x\], and the rotated one's at `fock_rotated`),
//!     `twice`, `density`, `weight`, and `three_center`, the three cross
//!     pieces and W are basis-free contractions or AO and aux matrices:
//!     the difference is their derivative as it stands.
//! - **L_xy's z part against the fixture's `exy_z`**, every root, within
//!   1e-7 hartree/bohr² (`df_sacasscf_hessian_gpu.cpp`'s bar): the z_o
//!   part, `z_o`'s pieces at the root's z with the host's one-electron,
//!   overlap and metric terms at the rotated D^AO, W and W_PQ, plus the z_c
//!   part as the step takes it: E_xy (less V_nn, which cancels) at the
//!   averaged RDMs and F^\[x\] plus `z_c`'s transition RDMs and F^\[x\],
//!   less E_xy at the averaged alone. E_xy is affine in (γ, Γ, F^\[x\]) at
//!   a fixed core, so the difference is the transition densities' E_xy
//!   exactly, the core's part counted once and cancelling; `z_c` forms
//!   them by polarization at `c_r ± dc_r`, no difference quotient. As the
//!   step takes it: `z_c` first, then `z_o` with the base `(γ̄ + γ_T,
//!   Γ̄ + Γ_T)`, its explicit pieces the one pass at those densities and
//!   along K, its connection pieces beside `exy`'s at them.
//! - **`sa_terms`' `lxy` against that z part**, every root, within 1e-10 of
//!   the larger of the two terms the assembly subtracts: the same pieces
//!   behind one function, the transition densities' E_xy taken at ω = 0
//!   rather than as a difference of two passes near 0.9, so the gap is the
//!   subtraction's rounding; and against `exy_z` at its 1e-7.
//! - **The folded explicit pass against its parts**, every root: `z_o`'s
//!   explicit pieces with the base against `build`'s at the base plus
//!   `z_o`'s without it, within 1e-10 of each piece's largest element. Both
//!   sides contract the same integrals and differ only in the order of the
//!   sums, so the bar is rounding.
//!
//! Measured on the RTX 3080 (CUDA): `hessian_explicit`'s pieces within
//! 5.3e-9 of the largest element (`three_center`), `exy`'s `weight` 4.6e-8
//! and the rest under 1e-8; the folded pieces within 1.5e-12 of their
//! largest (`three_center`), the rest under 5e-13; `exy_z` within 4.0e-11
//! of a largest 2.0e-2, its z_o part as large as the whole; 10 s.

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
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::sa_terms::{self, Transition};
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{gradient, hessian_explicit};

use crate::common;
use common::{pyscf_rows, rotated};

/// Each rotated piece against its difference, of its largest element.
const BAR: f64 = 1e-7;
/// L_xy's z part against the fixture's `exy_z`, hartree/bohr²
/// (`df_sacasscf_hessian_gpu.cpp`'s bar).
const EXY_Z_BAR: f64 = 1e-7;
/// The explicit pass with a base folded in against `build` at the base
/// plus the rotation alone, of each piece's largest element: the same
/// integrals summed in another order, so rounding.
const FOLD_BAR: f64 = 1e-10;
/// `sa_terms`' `lxy` against the z part assembled here, of the larger of
/// the two terms the assembly subtracts (E_xy at the averaged and
/// transition densities, and at the averaged alone, each near 0.9
/// hartree/bohr² here): `lxy` takes the transition densities' E_xy at ω =
/// 0 and cancels nothing, so the gap is the subtraction's own rounding,
/// measured 1.0e-11 to 3.8e-11 on the gfx1200 against about 9e-11. A bar
/// of the z part's largest (near 1e-2) would sit under that rounding;
/// `lxy` is held to the fixture's `exy_z` too, at [`EXY_Z_BAR`], which it
/// met within 1.3e-12 to 4.1e-12.
const LXY_BAR: f64 = 1e-10;
/// The difference's step along K.
const EPSILON: f64 = 1e-4;
/// The explicit pieces' five-point step along K: their pass's accumulation
/// moves each evaluation by about 2e-12, which over [`EPSILON`]'s 2e-4
/// came within a factor of one of the bar; over 12 h the rounding is
/// about 1e-9 of a 0.1 piece and the truncation, h⁴ times the fifth
/// derivative, about 1e-14.
const STEP: f64 = 2e-3;
const CASES: [&str; 4] = [
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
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

struct Case {
    name: String,
    weights: Vec<f64>,
    /// C at exp(±ε K) and at 0, in that order, the tree's AO rows.
    c: [Vec<f64>; 3],
    /// C at exp(±h K) and exp(±2 h K), h = [`STEP`], in that order.
    c_explicit: [Vec<f64>; 4],
    ci: Vec<f64>,
    /// K, root 0's `z_orb`, `n_mo²`.
    kappa: Vec<f64>,
    /// Every root's z and L_xy's z part.
    roots: Vec<Root>,
}

/// One root's z and its L_xy z part.
struct Root {
    /// z, one column in the operator's layout: the packed pairs of
    /// `z_orb`, `z_ci`, and `z_theta` at the rotating pairs.
    z: Vec<f64>,
    /// `exy_z`, at `x · 3 n_atom + y`.
    exy_z: Vec<f64>,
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

/// `exy`'s five pieces at one C, or rotated: second, fock, twice (`3
/// n_atom` squared each), density and weight (`n_ao²` each).
type Pieces = [Vec<f64>; 5];

/// `hessian_explicit`'s five pieces: three-center, the cross term's J,
/// core exchange and active (`3 n_atom` squared each), and W (`n_aux²`).
type Explicit = [Vec<f64>; 5];

/// One case's results: F^\[x\] and `exy`'s pieces at C exp(±ε K) and C,
/// `hessian_explicit`'s at C exp(±h K) and exp(±2 h K), then the rotated
/// ones; and every root's L_xy z part, its z_o pieces and its z_c pieces
/// at c + dc and c − dc.
struct Got {
    fock: [Vec<f64>; 3],
    pieces: [Pieces; 3],
    explicit: [Explicit; 4],
    fock_rotated: Vec<f64>,
    pieces_rotated: Pieces,
    explicit_rotated: Explicit,
    z: Vec<ZParts>,
}

/// One root's L_xy z part by piece: `(exy, hessian_explicit)` rotated by
/// its K, and at c + dc and c − dc; and rotated with c + dc's densities
/// folded into the explicit pass.
struct ZParts {
    o: (Pieces, Explicit),
    c: [(Pieces, Explicit); 2],
    folded: (Pieces, Explicit),
    /// `sa_terms::Tenants::lxy`'s whole block, at `x · 3 n_atom + y`.
    lxy: Vec<f64>,
}

struct Probe {
    got: Vec<Got>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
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
    /// L_xy's z part's tenants, a case each.
    terms: Vec<Option<sa_terms::Spans>>,
    explicit: Option<hessian_explicit::Spans>,
    layouts: Vec<Option<derivative::Spans>>,
    connection: Option<exy::Spans>,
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
            exy::least(&s.dims, m),
            hessian_explicit::rotated_least(&s.dims, &s.aux, (m, nc, a), 1),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        exy::fits(&s.dims, m, None)?;
        hessian_explicit::fits(&s.dims, &s.aux, (nc, a), 1, None)?;
        gradient::lagrangian_fits(&s.dims, &s.aux, (nc + a, m), 1, None)?;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let most = s.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let atoms = s.molecule.natoms() as usize;
        let explicit = hessian_explicit::Spans::new(&s.dims, atoms, (m, nc, a), 1).with_rotation();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let layouts = (s.cases.iter())
            .map(|case| {
                let spans = derivative::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    &sizing,
                    (m, nc, a),
                    (case.weights.len(), atoms),
                );
                Some(spans.with_rotation((&mut device, &mut pinned)))
            })
            .collect();
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1)
            .with_rotation(&mut device);
        let terms = (s.cases.iter())
            .map(|case| {
                sa_terms::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    (m, nc, a),
                    (dim, &case.weights),
                    (atoms, 0),
                )
                .map(|spans| Some(spans.with_lxy((&mut device, &mut pinned), atoms)))
            })
            .collect::<Result<Vec<_>>>()?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(Probe {
            got: Vec::new(),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            kappa: budget.device(0, m * m),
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
            terms,
            explicit: Some(explicit),
            layouts,
            connection: Some(connection),
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, a.pow(4), dim * most]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, case by case")]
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
        let mut connection = (out.connection.take().expect("laid out once")).carve(lease);
        let mut explicit = (out.explicit.take().expect("laid out once")).carve(lease);
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let n_atom = s.molecule.natoms() as usize;
        let n3 = 3 * n_atom;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let fit = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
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
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let pieces = || -> Pieces {
            [n3 * n3, n3 * n3, n3 * n3, n * n, n * n].map(|len| vec![f64::NAN; len])
        };
        for (index, case) in s.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let weights = &case.weights[..];
            let mut tenants = (out.layouts[index].take().expect("the layout is home")).carve(lease);
            let mut terms = (out.terms[index].take().expect("the layout is home")).carve(lease);
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            staging = upload(held, &case.kappa, &mut out.kappa, staging)?;
            let mut fock_at = [vec![], vec![], vec![]];
            let mut pieces_at = [pieces(), pieces(), pieces()];
            let mut fock_rotated = vec![f64::NAN; n3 * m * m];
            let mut pieces_rotated = pieces();
            let mut explicit_at: [Explicit; 4] = Default::default();
            let mut explicit_rotated = Explicit::default();
            let mut z = Vec::new();
            for (at, c) in case.c.iter().enumerate() {
                staging = upload(held, c, &mut out.c, staging)?;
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
                rdm::rdm12(
                    held.gpu(0),
                    (&tables.sets.0, &tables.sets.1),
                    CiLayout::Full,
                    weights,
                    &part(&out.roots, 0, dim * nroots),
                    &mut part_mut(&mut out.gamma, 0, a * a),
                    &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                    &mut out.rdm_scratch,
                )?;
                let gpu = held.gpu(0);
                staging = gpu.stream().download(staging, &out.gamma)?.sync()?;
                let gamma = staging[..a * a].to_vec();
                staging = gpu.stream().download(staging, &out.gamma2)?.sync()?;
                let gamma2 = staging[..a.pow(4)].to_vec();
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
                    weights,
                };
                let n_theta = rotating_pairs(weights).filter(|&p| p).count();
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
                    tenants.run(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        (&mut tables.response, (&tables.sets.0, &tables.sets.1)),
                        0..n_atom,
                        (&sx, &hx),
                        part(&eri.m1, 0, 3 * q * q),
                        &point,
                        &mut stacks,
                    )?;
                }
                let [fock_x, ..] = whole;
                let functional = (&gamma[..], &gamma2[..], 1.0);
                let [second, fock, twice, density, weight] = &mut pieces_at[at];
                connection.build(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    functional,
                    part(&out.h, 0, n * n),
                    (&sx, &fock_x),
                    Connection {
                        second,
                        fock,
                        twice,
                        density,
                        weight,
                    },
                )?;
                if at == 2 {
                    let kappa = part(&out.kappa, 0, m * m);
                    tenants.fock_rotated(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        0..n_atom,
                        &hx,
                        part(&eri.m1, 0, 3 * q * q),
                        &point,
                        kappa,
                        &mut fock_rotated,
                    )?;
                    let [second, fock, twice, density, weight] = &mut pieces_rotated;
                    connection.rotated(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        (part(&out.c, 0, n * m), m),
                        (nc, a),
                        functional,
                        part(&out.h, 0, n * n),
                        (&sx, &fock_rotated),
                        kappa,
                        Connection {
                            second,
                            fock,
                            twice,
                            density,
                            weight,
                        },
                    )?;
                    explicit_rotated = explicit_pieces(
                        &mut explicit,
                        (manager, s),
                        held,
                        part(&out.c, 0, n * m),
                        fit,
                        (&gamma, &gamma2),
                        Some(kappa),
                    )?;
                    // Every root's L_xy z part through `sa_terms`: z_o's
                    // pieces, and z_c's transition densities folded into
                    // E_xy beside the averaged ones, less the averaged.
                    let base = (
                        pieces_at[2].clone(),
                        explicit_pieces(
                            &mut explicit,
                            (manager, s),
                            held,
                            part(&out.c, 0, n * m),
                            fit,
                            (&gamma, &gamma2),
                            None,
                        )?,
                    );
                    for root in &case.roots {
                        // z_c's transition RDMs first, as the step takes
                        // them, then z_o alone and with root's and z's
                        // densities folded in.
                        let mut g_t = vec![f64::NAN; a * a];
                        let mut g2_t = vec![f64::NAN; a.pow(4)];
                        let mut f_t = vec![f64::NAN; n3 * m * m];
                        terms.z_c(
                            manager,
                            (&s.dims, (&s.basis, &s.aux)),
                            held,
                            (
                                &mut tenants,
                                &mut tables.response,
                                (&tables.sets.0, &tables.sets.1),
                            ),
                            (&sx, &hx),
                            part(&eri.m1, 0, 3 * q * q),
                            &point,
                            (e_core, &into),
                            &root.z,
                            Transition {
                                gamma: &mut g_t,
                                gamma2: &mut g2_t,
                                fock: &mut f_t,
                            },
                        )?;
                        let sum = |x: &[f64], y: &[f64]| -> Vec<f64> {
                            x.iter().zip(y).map(|(u, v)| u + v).collect()
                        };
                        let (g, g2, f) =
                            (sum(&gamma, &g_t), sum(&gamma2, &g2_t), sum(&fock_x, &f_t));
                        let folded = (
                            exy_pieces(
                                &mut connection,
                                (manager, s),
                                held,
                                (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                                (&g, &g2),
                                (&sx, &f),
                                None,
                            )?,
                            explicit_pieces(
                                &mut explicit,
                                (manager, s),
                                held,
                                part(&out.c, 0, n * m),
                                fit,
                                (&g, &g2),
                                None,
                            )?,
                        );
                        let mut z_o = |base| {
                            z_o_pieces(
                                &mut terms,
                                (manager, s),
                                held,
                                (&mut tenants, &mut connection, &mut explicit),
                                (&sx, &hx, fit),
                                (&point, &root.z),
                                base,
                            )
                        };
                        let o = z_o(None)?;
                        let one = z_o(Some((&g[..], &g2[..])))?;
                        // The same z part behind one function.
                        let mut lxy = vec![f64::NAN; n3 * n3];
                        terms.lxy(
                            manager,
                            (&s.dims, (&s.basis, &s.aux)),
                            held,
                            (
                                &mut tenants,
                                &mut tables.response,
                                (&tables.sets.0, &tables.sets.1),
                            ),
                            (&mut connection, &mut explicit),
                            (&sx, &hx, &point_charges(&s.molecule)),
                            fit,
                            &point,
                            (e_core, &into),
                            &root.z,
                            &mut lxy,
                        )?;
                        z.push(ZParts {
                            o,
                            c: [folded, base.clone()],
                            folded: one,
                            lxy,
                        });
                    }
                    // The explicit pieces at the five-point stencil's C.
                    for (got, c) in explicit_at.iter_mut().zip(&case.c_explicit) {
                        staging = upload(held, c, &mut out.c, staging)?;
                        *got = explicit_pieces(
                            &mut explicit,
                            (manager, s),
                            held,
                            part(&out.c, 0, n * m),
                            fit,
                            (&gamma, &gamma2),
                            None,
                        )?;
                    }
                }
                fock_at[at] = fock_x;
            }
            out.got.push(Got {
                fock: fock_at,
                pieces: pieces_at,
                explicit: explicit_at,
                fock_rotated,
                pieces_rotated,
                explicit_rotated,
                z,
            });
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// `hessian_explicit`'s five pieces at C and the averaged or shifted RDMs
/// `(γ, Γ)` with the core's own part, or rotated by `kappa`.
#[allow(
    clippy::too_many_arguments,
    reason = "the call's tenants, the manager, the orbitals, the fit, the RDMs and the rotation"
)]
fn explicit_pieces(
    explicit: &mut hessian_explicit::Tenants<'_>,
    (manager, s): (&EriManager, &Shared),
    held: &mut Held<'_>,
    c: Part<'_, f64>,
    fit: (Part<'_, f64>, Part<'_, f64>),
    (gamma, gamma2): (&[f64], &[f64]),
    kappa: Option<Part<'_, f64>>,
) -> Result<Explicit> {
    let q = s.dims.n_aux;
    let (m, nc, a) = s.orbitals;
    let o = nc + a;
    let n3 = 3 * s.molecule.natoms() as usize;
    let width = if kappa.is_some() { m } else { o };
    let (mut store, mut partner) = (vec![0.0; q * o * width], vec![0.0; q * o * width]);
    let mut got: Explicit = [n3 * n3, n3 * n3, n3 * n3, n3 * n3, q * q].map(|l| vec![f64::NAN; l]);
    {
        let [three_center, cross_coulomb, cross_exchange, cross_active, w] = &mut got;
        let into = hessian_explicit::Pieces {
            three_center,
            cross_coulomb,
            cross_exchange,
            cross_active,
            w,
        };
        let bases = (&s.dims, (&s.basis, &s.aux));
        match kappa {
            None => explicit.build(
                manager,
                bases,
                held,
                (c, m),
                (nc, a),
                (gamma, gamma2, 1.0),
                fit,
                (&mut store, &mut partner),
                into,
            )?,
            Some(kappa) => explicit.rotated(
                manager,
                bases,
                held,
                (c, m),
                (nc, a),
                (gamma, gamma2),
                None,
                fit,
                kappa,
                (&mut store, &mut partner),
                into,
            )?,
        }
    }
    Ok(got)
}

/// `sa_terms`' z_o pieces at `point` and z, with `base` folded into the
/// explicit pass or not.
#[allow(
    clippy::type_complexity,
    reason = "the four tenants, the integrals and the fit, the point and z, the base"
)]
fn z_o_pieces(
    terms: &mut sa_terms::Tenants<'_>,
    (manager, s): (&EriManager, &Shared),
    held: &mut Held<'_>,
    (walk, connection, explicit): (
        &mut derivative::Tenants<'_>,
        &mut exy::Tenants<'_>,
        &mut hessian_explicit::Tenants<'_>,
    ),
    (sx, hx, fit): (&[f64], &[f64], (Part<'_, f64>, Part<'_, f64>)),
    (point, z): (&Point<'_>, &[f64]),
    base: Option<(&[f64], &[f64])>,
) -> Result<(Pieces, Explicit)> {
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let n3 = 3 * s.molecule.natoms() as usize;
    let mut connection_got: Pieces =
        [n3 * n3, n3 * n3, n3 * n3, n * n, n * n].map(|l| vec![f64::NAN; l]);
    let mut explicit_got: Explicit =
        [n3 * n3, n3 * n3, n3 * n3, n3 * n3, q * q].map(|l| vec![f64::NAN; l]);
    {
        let [second, fock, twice, density, weight] = &mut connection_got;
        let [three_center, cross_coulomb, cross_exchange, cross_active, w] = &mut explicit_got;
        terms.z_o(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (walk, connection, explicit),
            (sx, hx),
            fit,
            point,
            z,
            base,
            (
                Connection {
                    second,
                    fock,
                    twice,
                    density,
                    weight,
                },
                hessian_explicit::Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w,
                },
            ),
        )?;
    }
    Ok((connection_got, explicit_got))
}

/// `exy`'s five pieces at C, the RDMs `(γ, Γ)` with the core's own part
/// and F^\[x\], or rotated by `kappa` at the rotated F^\[x\].
fn exy_pieces(
    connection: &mut exy::Tenants<'_>,
    (manager, s): (&EriManager, &Shared),
    held: &mut Held<'_>,
    (c, h): (Part<'_, f64>, Part<'_, f64>),
    (gamma, gamma2): (&[f64], &[f64]),
    (sx, fock_x): (&[f64], &[f64]),
    kappa: Option<Part<'_, f64>>,
) -> Result<Pieces> {
    let n = s.dims.n_ao;
    let (m, nc, a) = s.orbitals;
    let n3 = 3 * s.molecule.natoms() as usize;
    let mut got: Pieces = [n3 * n3, n3 * n3, n3 * n3, n * n, n * n].map(|l| vec![f64::NAN; l]);
    {
        let [second, fock, twice, density, weight] = &mut got;
        let into = Connection {
            second,
            fock,
            twice,
            density,
            weight,
        };
        let functional = (gamma, gamma2, 1.0);
        match kappa {
            None => connection.build(
                manager,
                (&s.dims, &s.basis),
                held,
                (c, m),
                (nc, a),
                functional,
                h,
                (sx, fock_x),
                into,
            )?,
            Some(kappa) => connection.rotated(
                manager,
                (&s.dims, &s.basis),
                held,
                (c, m),
                (nc, a),
                functional,
                h,
                (sx, fock_x),
                kappa,
                into,
            )?,
        }
    }
    Ok(got)
}

/// E_xy less V_nn from its pieces: the host's one-electron term at D^AO,
/// `hessian_explicit`'s four and the metric term at W, and the connection
/// terms with the host's `−Σ W S^xy`.
fn assembled(s: &Shared, (connection, explicit): &(Pieces, Explicit)) -> Vec<f64> {
    let [second, fock, twice, density, weight] = connection;
    let [three_center, coulomb, exchange, active, w] = explicit;
    let charges = point_charges(&s.molecule);
    let kinetic = kinetic_hessian(&s.basis, density);
    let potential = potential_en_hessian(&s.basis, &charges, density);
    let overlap = overlap_hessian(&s.basis, weight);
    let metric = metric_hessian(&s.aux, w);
    (0..second.len())
        .map(|i| {
            kinetic[i]
                + potential[i]
                + three_center[i]
                + coulomb[i]
                + exchange[i]
                + active[i]
                + metric[i]
                + second[i]
                - overlap[i]
                + fock[i]
                + twice[i]
        })
        .collect()
}

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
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
    let molecule = Molecule::new(atoms, 0, 1);
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let electrons = floats(&first["nelecas"]);
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let file = |arrays: &serde_json::Value, key: &str| {
                read(
                    arrays[key]
                        .as_str()
                        .unwrap_or_else(|| panic!("{name}'s {key}")),
                )
            };
            let pyscf = file(&case["arrays"], "c");
            let mut c = vec![0.0; n * m];
            for (to, &from) in order.iter().enumerate() {
                for i in 0..m {
                    c[to + n * i] = pyscf[from + n * i];
                }
            }
            let kappa = file(&case["roots"][0]["arrays"], "z_orb");
            assert_eq!(kappa.len(), m * m, "{name}'s z_orb is the full K");
            let weights = floats(&case["weights"]);
            let nr = weights.len();
            let ci = file(&case["arrays"], "ci");
            let n3 = 3 * molecule.natoms() as usize;
            let roots = (case["roots"].as_array().expect("roots").iter())
                .map(|root| {
                    let arrays = &root["arrays"];
                    // z in the operator's layout: the packed pairs, the CI
                    // rows, Θ_sr at (s, r) for each rotating pair r < s.
                    let k = file(arrays, "z_orb");
                    let mut z = Vec::new();
                    for q in 0..nc + a {
                        for p in (if q < nc { nc } else { nc + a })..m {
                            z.push(k[p + m * q]);
                        }
                    }
                    z.extend(file(arrays, "z_ci"));
                    let pairs = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
                    let rotating: Vec<_> = pairs
                        .zip(rotating_pairs(&weights))
                        .filter_map(|(pair, rotates)| rotates.then_some(pair))
                        .collect();
                    if !rotating.is_empty() {
                        let theta = file(arrays, "z_theta");
                        z.extend(rotating.iter().map(|&(low, high)| theta[high + nr * low]));
                    }
                    let fixture = file(arrays, "exy_z");
                    Root {
                        z,
                        // The fixture's (x, y) at x + n3 y.
                        exy_z: (0..n3 * n3)
                            .map(|at| fixture[at / n3 + n3 * (at % n3)])
                            .collect(),
                    }
                })
                .collect();
            Case {
                name: (*name).to_owned(),
                weights,
                c_explicit: [STEP, -STEP, 2.0 * STEP, -2.0 * STEP]
                    .map(|t| rotated(&c, n, m, &kappa, t)),
                c: [
                    rotated(&c, n, m, &kappa, EPSILON),
                    rotated(&c, n, m, &kappa, -EPSILON),
                    c,
                ],
                ci,
                kappa,
                roots,
            }
        })
        .collect();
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
            molecule,
            orbitals: (m, nc, a),
            alpha,
            beta,
            cases,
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

/// The central difference of the pieces at exp(±ε K).
fn central(plus: &[f64], minus: &[f64]) -> Vec<f64> {
    plus.iter()
        .zip(minus)
        .map(|(p, m)| (p - m) / (2.0 * EPSILON))
        .collect()
}

/// The five-point difference of the pieces at exp(±h K) and exp(±2 h K),
/// h = [`STEP`]: `(8 (f₊ − f₋) − (f₊₂ − f₋₂)) / 12 h`.
fn five_point([plus, minus, plus2, minus2]: [&[f64]; 4]) -> Vec<f64> {
    (0..plus.len())
        .map(|i| (8.0 * (plus[i] - minus[i]) - (plus2[i] - minus2[i])) / (12.0 * STEP))
        .collect()
}

/// `got` against `want` within `bar` of `got`'s largest element.
fn check(what: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{what}'s lengths");
    let largest = got.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    println!(
        "{what}: {gap:.2e} of max {largest:.4e}, {:.2e} relative (bar {bar:.0e})",
        gap / largest
    );
    assert!(
        largest > 0.0 && gap <= bar * largest,
        "{what} is off by {gap:e} of {largest:e}"
    );
}

/// Every check, over one run.
///
/// Slow (#4148): `sa_terms_device.rs`'s
/// `lxl_and_lxf_are_the_fixtures_and_linear_in_the_weights` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotations_are_their_central_differences() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run();
    let s = &plan.bus().shared;
    let m = s.orbitals.0;
    let probe = plan.output(ProbeS);
    for (case, got) in s.cases.iter().zip(&probe.got) {
        let name = &case.name;
        // F^[x]: the difference less `F^[x] K − K F^[x]`, its outer index's.
        let k = &case.kappa;
        let mut want = central(&got.fock[0], &got.fock[1]);
        for (block, f) in want.chunks_mut(m * m).zip(got.fock[2].chunks(m * m)) {
            for qq in 0..m {
                for p in 0..m {
                    block[p + m * qq] -= (0..m)
                        .map(|r| f[p + m * r] * k[r + m * qq] - k[p + m * r] * f[r + m * qq])
                        .sum::<f64>();
                }
            }
        }
        check(
            &format!("{name} fock_rotated"),
            &got.fock_rotated,
            &want,
            BAR,
        );
        let [plus, minus, _] = &got.pieces;
        for (((key, rotated), plus), minus) in ["second", "fock", "twice", "density", "weight"]
            .iter()
            .zip(&got.pieces_rotated)
            .zip(plus)
            .zip(minus)
        {
            check(
                &format!("{name} exy {key}"),
                rotated,
                &central(plus, minus),
                BAR,
            );
        }
        for ((key, rotated), at) in [
            "three_center",
            "cross_coulomb",
            "cross_exchange",
            "cross_active",
            "w",
        ]
        .iter()
        .zip(&got.explicit_rotated)
        .zip(0..)
        {
            let [p1, m1, p2, m2] = &got.explicit;
            check(
                &format!("{name} hessian_explicit {key}"),
                rotated,
                &five_point([&p1[at], &m1[at], &p2[at], &m2[at]]),
                BAR,
            );
        }
        // L_xy's z part as the step takes it: z_o's connection pieces, the
        // connection at the averaged and transition densities and the one
        // explicit pass with them folded into z_o's, less E_xy at the
        // averaged, against the fixture's `exy_z`. The folded pass's pieces
        // first, against `build` at those densities plus z_o's alone.
        for (r, (root, parts)) in case.roots.iter().zip(&got.z).enumerate() {
            let [plus, base] = &parts.c;
            for ((key, folded), at) in [
                "three_center",
                "cross_coulomb",
                "cross_exchange",
                "cross_active",
                "w",
            ]
            .iter()
            .zip(&parts.folded.1)
            .zip(0..)
            {
                let want: Vec<f64> = (parts.o.1[at].iter().zip(&plus.1[at]))
                    .map(|(x, y)| x + y)
                    .collect();
                check(
                    &format!("{name} root {r} folded {key}"),
                    folded,
                    &want,
                    FOLD_BAR,
                );
            }
            let connection: Pieces = std::array::from_fn(|at| {
                (parts.folded.0[at].iter().zip(&plus.0[at]))
                    .map(|(x, y)| x + y)
                    .collect()
            });
            let step = assembled(s, &(connection, parts.folded.1.clone()));
            let z_o = assembled(s, &parts.o);
            let minus = assembled(s, base);
            let z: Vec<f64> = (0..step.len()).map(|i| step[i] - minus[i]).collect();
            let gap = z
                .iter()
                .zip(&root.exy_z)
                .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
            let largest = root.exy_z.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            let z_o_largest = z_o.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            println!(
                "{name} root {r} exy_z: {gap:.2e} of max {largest:.4e}, z_o part max \
                 {z_o_largest:.4e} (bar {EXY_Z_BAR:.0e} hartree/bohr²)"
            );
            assert!(gap <= EXY_Z_BAR, "{name} root {r} exy_z is off by {gap:e}");
            // `lxy` against the hand assembly, at the subtraction's own
            // rounding, and against the fixture at `exy_z`'s bar.
            let big = |v: &[f64]| v.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
            let cancelled = big(&step).max(big(&minus));
            let off = |want: &[f64]| {
                (parts.lxy.iter().zip(want)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
            };
            let (hand, fixture) = (off(&z), off(&root.exy_z));
            println!(
                "{name} root {r} lxy: {hand:.2e} off the assembly (bar {:.2e}, 1e-10 of the \
                 cancelled {cancelled:.3e}), {fixture:.2e} off exy_z (bar {EXY_Z_BAR:.0e})",
                LXY_BAR * cancelled
            );
            assert!(
                cancelled > 0.0 && hand <= LXY_BAR * cancelled,
                "{name} root {r} lxy is off the assembly by {hand:e}"
            );
            assert!(
                fixture <= EXY_Z_BAR,
                "{name} root {r} lxy is off exy_z by {fixture:e}"
            );
        }
    }
}
