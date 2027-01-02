//! `fb_mcscf::nac` and the coupling's numerator through
//! [`gradient::Tenants::coupling`] (tier 4), against
//! `casscf_nac.json`'s PySCF DF couplings (`docs/casscf_gradient.md`, "The
//! coupling", "The bars"), the port of
//! `cpp-final:test/gtest/mcscf_transition_gradient_gpu.cpp`. The plan is
//! `lagrangian_device.rs`'s: a step that builds the manager's B, and a
//! probe that per case runs this tree's `solve` to ‖g‖ < 1e-10, puts it in
//! the reference's canonical orbitals (the core and the virtuals by
//! [`solve::Tenants::canonicalize`], the active space in the averaged
//! natural orbitals by descending occupation, PySCF's
//! `canonicalize(sort=True, cas_natorb=True)`), re-solves the CI there to
//! 1e-13, and builds H̃ at the weighted RDMs. Then for every ordered pair
//! (I, J):
//!
//! - **no multipliers**: the Lagrangian at the pair's symmetrized
//!   transition RDMs, a zero mix and zero z, its electronic terms' sum
//!   against PySCF's `grad_elec_active` (`hellmann_feynman`) to 1e-9
//!   hartree/bohr (no solve but the CASSCF's and the CI's, whose first
//!   order the transition terms do not see);
//! - **g^(IJ)**, [`nac::transition_gradient`] over [`fock::build`]'s at the
//!   transition RDMs, against `gen_g_hop_active`'s vector by (p, q), in
//!   magnitude (an orbital's sign flips every element it carries), to 1e-8
//!   (the CASSCF's convergence, at first order);
//! - **with the Z-vector** at g^(IJ), solved to [`nac::tolerance`] (1e-10
//!   times the gap in [1e-2, 1] hartree): the numerator h_IJ against the
//!   file's `h` to 1e-8 hartree/bohr, and its sum over the atoms under
//!   1e-9 per component (h_IJ is translation-invariant);
//! - **the CSF matrix**, [`nac::csf_matrix`], against `C_a (γᵀ − γ) C_aᵀ`
//!   built on the host from `trans_rdm1` read back to 1e-10 of its largest
//!   element; that γ against the file's `trans_1`ᵀ in magnitude to 1e-6
//!   (the C++ tree's RDM bar: the RDMs move with the CI at first order);
//!   and `½ G[Dᵀ − D]` by `overlap_half_gradient` against the file's `csf`
//!   to 1e-8 of `total`'s largest, which holds `_nac_csf`'s ½ and sign.
//!
//! Each comparison with PySCF is up to the one sign s_I s_J the two CI
//! phases carry, taken from `hellmann_feynman` and held for the pair's `h`
//! and `csf`. Then, with arbitrary multipliers (zero, and a fixed
//! pseudo-random z_o, z_c and Θ), each root's Lagrangian less the core-off
//! call at that root's own RDMs ([`gradient::Tenants::coupling`] at the
//! pair (I, I) and a zero u) is one array,
//! the core's own terms and V_nn, for every root and every z, to 1e-10 of
//! its largest element: the two differ by terms z does not touch. Every
//! root's energy is held to the file's at 1e-8 first, the canonical
//! orbitals' energies and the natural occupations at 1e-6, its guards.
//!
//! **The combinations of couplings** (`*_combination_is_the_pairs_couplings`,
//! the same plan with them, built once a case; [`nac`]'s "A combination of couplings"), each
//! through [`nac::Tenants::combination`]: its pair coefficients, its
//! right-hand side (the pairs' transition RDMs folded, [`fock::build`] and
//! [`nac::transition_gradient`] there, or [`nac::density_gradient`] of a
//! D^X at T = 0), one Z-vector at 1e-10 by the block solve and the basis
//! motion; then the functional [`gradient::Tenants::combination`] at its
//! multipliers, against this tree's pairs above:
//!
//! - every ordered pair as T = ½ (e_I e_Jᵀ − e_J e_Iᵀ): the right-hand side
//!   times E_J − E_I against g^(IJ) to 1e-12 of its largest, the basis
//!   motion against d^CSF_IJ and d against d_IJ = h_IJ / (E_J − E_I) +
//!   d^CSF_IJ to 1e-8 hartree/bohr (two solves' tolerances);
//! - a random antisymmetric T against Σ T_MN d_MN to 1e-7;
//! - D^X = γ^IJ of the first pair (`trans_rdm1`, the active block): no
//!   rotation row, so a zero right-hand side and multipliers, and d[D^X]
//!   against d^CSF_IJ to 1e-8;
//! - D^X = g^(IJ) / (E_J − E_I) in the lower blocks: the right-hand side
//!   is that g, and D^X's orbital response (the functional at its solve,
//!   P = 0) against the pair's, (h_IJ less its transition terms) / (E_J −
//!   E_I), to 1e-8.
//!
//! **The combination's right-hand side alone**
//! (`formaldehyde_sa2_combination_rhs_is_its_tangent`, the same plan):
//! [`nac::Tenants::combination_rhs`] at a seeded antisymmetric δT and a
//! seeded δD^X against the central difference, at h = 0.1, of
//! [`nac::Tenants::combination`]'s right-hand side and basis-motion matrix
//! about a seeded (T, D^X). Both are linear in (T, D^X), so the stencil is
//! exact and the bar, 1e-12 of the tangent's largest element, is rounding.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::testing::{Seeded, fast_tests, max_abs_diff};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, download_at, upload_at};
use fb_integrals::df_eri::{ActiveSpaceInto, Bases, EriDims, EriManager, GradientInto, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::solve::{self, Options};
use fb_mcscf::zvector::{self, response_tolerance_for};
use fb_mcscf::{gradient, nac};

use crate::common;

/// The caller's Z-vector tolerance, scaled by each pair's gap.
const TOLERANCE: f64 = 1e-10;
/// The upper pair from the RHF (`skew_formaldehyde_upper_pair_matches_pyscfs`):
/// the numerator, the CSF term and the total of the total's largest, the
/// loop's first-order bar, and the roots' energies, hartree (second order
/// in ‖g‖).
const RHF_COUPLING_BAR: f64 = 1e-8;
const RHF_ENERGY_BAR: f64 = 1e-9;
/// A root's CI overlap with the file's, in magnitude, at the file's start.
const OVERLAP_FLOOR: f64 = 0.99;
/// The transition terms against `grad_elec_active`, hartree/bohr.
const TERM_BAR: f64 = 1e-9;
/// g^(IJ) against `gen_g_hop_active`'s, by (p, q).
const GRADIENT_BAR: f64 = 1e-8;
/// h_IJ against the file's, hartree/bohr, and its sum over the atoms.
const NUMERATOR_BAR: f64 = 1e-8;
const TRANSLATION_BAR: f64 = 1e-9;
/// The CSF matrix against the host's, of its largest element; d^CSF
/// against PySCF's, of the total coupling's largest; the transition 1-RDM
/// in magnitude.
const CSF_MATRIX_BAR: f64 = 1e-10;
const CSF_BAR: f64 = 1e-8;
const RDM_BAR: f64 = 1e-6;
/// The core-off call against the root's, of the difference's largest.
const SELF_BAR: f64 = 1e-10;
/// The roots against the file's, hartree; the orbitals' energies and
/// occupations.
const ENERGY_BAR: f64 = 1e-8;
const ORBITAL_BAR: f64 = 1e-6;
/// A combination at one pair against the pair's coupling, and a random T
/// against Σ T_MN d_MN, hartree/bohr: two solves' tolerances, each pair's
/// at its gap-scaled tolerance and divided by its gap (the combination's
/// right-hand side is already over the gaps, solved at [`TOLERANCE`]).
const PAIR_COMBINATION_BAR: f64 = 1e-8;
const RANDOM_COMBINATION_BAR: f64 = 1e-7;
/// d[D^X] at a transition density against the pair's d^CSF, and D^X's
/// orbital response against the pair's over its gap, hartree/bohr.
const DENSITY_BAR: f64 = 1e-8;
/// The combination's right-hand side times the gap against g^(IJ), of the
/// latter's largest element: one fold of the same RDMs.
const RHS_BAR: f64 = 1e-12;
/// The tangent's central difference step, and its bar of the tangent's
/// largest element: the stencil is exact on a linear function, so rounding.
const TANGENT_STEP: f64 = 0.1;
const TANGENT_BAR: f64 = 1e-12;
/// The CI's relative residual and Davidson iterations.
const CI_TOLERANCE: f64 = 1e-13;
const CI_ITERATIONS: usize = 200;
/// The CASSCF's convergence, the C++ test's.
const CONV_TOL_GRAD: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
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

/// An array of rows, flattened row by row.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("rows").iter())
        .flat_map(floats)
        .collect()
}

fn atoms(v: &serde_json::Value) -> Vec<Atom> {
    (v.as_array().expect("atoms").iter())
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
        .collect()
}

/// One ordered pair of the file: bra I, ket J.
pub(crate) struct Coupling {
    pub(crate) bra: usize,
    pub(crate) ket: usize,
    /// `n_atom × 3`, at `3 A + k`.
    hellmann_feynman: Vec<f64>,
    h: Vec<f64>,
    csf: Vec<f64>,
    pub(crate) total: Vec<f64>,
    /// PySCF's `trans_1[p][q] = ⟨I|q†p|J⟩`, row-major.
    trans_1: Vec<f64>,
    /// `gen_g_hop_active`'s orbital vector over the file's `pairs`.
    b: Vec<f64>,
}

/// One state average of `casscf_nac.json`.
pub(crate) struct Reference {
    name: String,
    pub(crate) molecule: Molecule,
    n_mo: usize,
    pub(crate) n_core: usize,
    pub(crate) n_act: usize,
    pub(crate) electrons: (usize, usize),
    pub(crate) weights: Vec<f64>,
    energies: Vec<f64>,
    core_energies: Vec<f64>,
    virtual_energies: Vec<f64>,
    occupations: Vec<f64>,
    /// The start the CASSCF is solved from, in the tree's AO order.
    pub(crate) start: Vec<f64>,
    /// Whether the active space is put in the averaged natural orbitals,
    /// PySCF's `cas_natorb`; without, the CI stays in the start's active
    /// orbitals, where the file's CI is.
    natural: bool,
    /// The (p, q) of `b`'s elements.
    pairs: Vec<(usize, usize)>,
    pub(crate) couplings: Vec<Coupling>,
}

/// The case `name`, solved from `start`.
fn reference(name: &str, start: Vec<f64>) -> Reference {
    let doc = json("casscf_nac.json");
    let entry = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    assert_eq!(entry["basis"], "cc-pvdz");
    assert_eq!(entry["aux_basis"]["name"], "cc-pVDZ-JKFIT");
    let size = |key: &str| entry[key].as_u64().expect("a size") as usize;
    let index = |v: &serde_json::Value| v.as_u64().expect("an index") as usize;
    let orbitals = &entry["orbitals"];
    let half = size("nelecas") / 2;
    Reference {
        name: name.to_owned(),
        molecule: Molecule::new(atoms(&entry["atoms"]), 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        electrons: (half, half),
        weights: floats(&entry["weights"]),
        energies: floats(&entry["energies"]),
        core_energies: floats(&orbitals["core_energies"]),
        virtual_energies: floats(&orbitals["virtual_energies"]),
        occupations: floats(&orbitals["natural_occupations"]),
        start,
        natural: true,
        pairs: (entry["pairs"].as_array().into_iter().flatten())
            .map(|p| (index(&p[0]), index(&p[1])))
            .collect(),
        couplings: (entry["couplings"].as_array().expect("couplings").iter())
            .map(|c| {
                // The unequal case's pairs carry their directional
                // derivative alone: what it lacks is empty.
                let some = |v: &serde_json::Value, f: fn(&serde_json::Value) -> Vec<f64>| {
                    if v.is_null() { Vec::new() } else { f(v) }
                };
                Coupling {
                    bra: index(&c["bra"]),
                    ket: index(&c["ket"]),
                    hellmann_feynman: some(&c["hellmann_feynman"], rows),
                    h: some(&c["h"], rows),
                    csf: some(&c["csf"], rows),
                    total: some(&c["total"], rows),
                    trans_1: some(&c["rdm"]["trans_1"], rows),
                    b: some(&c["b"]["orbital"], floats),
                }
            })
            .collect(),
    }
}

/// H₂CO SA-2, from `casscf_start.json`'s orbitals.
pub(crate) fn formaldehyde() -> Reference {
    let start = &json("casscf_start.json")["cases"]["h2co_ccpvdz_sa2"];
    reference(
        "h2co_ccpvdz_sa2",
        read(start["c"].as_str().expect("a file")),
    )
}

/// The skew H₂CO SA-3 at equal weights, from the same geometry's
/// converged orbitals at (0.5, 0.3, 0.2), the file's unequal case.
pub(crate) fn skew() -> Reference {
    let doc = json("casscf_nac.json");
    let cases = doc["cases"].as_array().expect("cases");
    let find = |name: &str| cases.iter().find(|c| c["name"] == name).expect(name);
    let unequal = find("h2co_skew_ccpvdz_sa3_unequal");
    assert_eq!(unequal["atoms"], find("h2co_skew_ccpvdz_sa3")["atoms"]);
    reference(
        "h2co_skew_ccpvdz_sa3",
        read(unequal["arrays"]["c"].as_str().expect("a file")),
    )
}

/// What every step of the plan reads.
pub(crate) struct Shared {
    pub(crate) basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    e_nuc: f64,
    pub(crate) reference: Reference,
    pub(crate) alpha: StringSet,
    pub(crate) beta: StringSet,
    /// syevd's work, the largest over the CASSCF's orders.
    lwork: usize,
    /// Whether the probe also builds the combinations of couplings.
    combination: bool,
}

pub(crate) struct Run {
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
            Bases::new(&s.basis, &s.aux),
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// One Lagrangian's results read back: its ω, D, W, the three-center term
/// and W_PQ.
#[derive(Clone)]
struct Evaluated {
    omega: f64,
    d: Vec<f64>,
    w: Vec<f64>,
    three_center: Vec<f64>,
    w_pq: Vec<f64>,
}

/// What the probe read back for one ordered pair, in the file's order.
#[derive(Clone)]
pub(crate) struct GotPair {
    /// The gap E_J − E_I at this tree's roots.
    gap: f64,
    /// g^(IJ) over this tree's packed pairs.
    g: Vec<f64>,
    /// The CSF matrix, and `trans_rdm1(I, J)` row-major.
    csf_matrix: Vec<f64>,
    trans_1: Vec<f64>,
    /// The Lagrangian at no multipliers, then at the pair's Z-vector.
    bare: Evaluated,
    relaxed: Evaluated,
    pub(crate) residual: f64,
    pub(crate) tolerance: f64,
}

/// What the probe read back.
#[derive(Clone, Default)]
pub(crate) struct Got {
    energies: Vec<f64>,
    /// The canonical orbitals' energies and the natural occupations.
    orbital_energies: Vec<f64>,
    occupations: Vec<f64>,
    /// The active orbitals, `n_ao × n_act`.
    c_act: Vec<f64>,
    /// Every orbital, `n_ao × n_mo`.
    pub(crate) c: Vec<f64>,
    /// The CI's roots, `dim × n_roots` column-major.
    pub(crate) roots: Vec<f64>,
    pub(crate) pairs: Vec<GotPair>,
    /// Per z (zero, then arbitrary) and root: the root's Lagrangian and the
    /// core-off call at its own RDMs.
    selves: Vec<(Evaluated, Evaluated)>,
    /// The combinations of couplings, in [`Combined`]'s order.
    combinations: Vec<GotCombination>,
    /// The combination's right-hand side and basis-motion matrix about the
    /// seeded point, at its + and − steps, then their tangent.
    tangent: Option<[(Vec<f64>, Vec<f64>); 3]>,
}

/// Which combination: T one pair of the file's (its index), a random
/// antisymmetric T, or T = 0 with D^X the first pair's transition density
/// (the active block) or its g^(IJ) over its gap in the lower blocks.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Combined {
    Pair(usize),
    Random,
    Active,
    Lower,
}

/// What the probe read back for one combination.
#[derive(Clone)]
struct GotCombination {
    which: Combined,
    /// T and its pair coefficients P, `n_roots²` column-major.
    t: Vec<f64>,
    p: Vec<f64>,
    /// The Z-vector's right-hand side over the packed pairs.
    rhs: Vec<f64>,
    /// The Z-vector's slot and Θ, its residual and tolerance (none for the
    /// active block's D^X, whose right-hand side is zero).
    slot: usize,
    theta: Vec<f64>,
    residual: f64,
    /// The functional at P with the multipliers, and the basis-motion
    /// matrix `C (Mᵀ − M) Cᵀ`.
    evaluated: Evaluated,
    motion: Vec<f64>,
}

/// The probe's device buffers on gpu0, its scratch's layouts, and what it
/// read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    pair_matrices: [DeviceBuf<f64>; 4],
    /// Each pair's g^(IJ).
    gradients: DeviceBuf<f64>,
    /// Each pair's z_o and z_c, then the zero z's and the arbitrary one's.
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    csf_scratch: DeviceBuf<f64>,
    /// A caller's D^X, `n_mo²`.
    d_x: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    gradient: Option<gradient::Spans>,
    layouts: Option<Layouts>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    lagrange_store: Vec<f64>,
    partner: Vec<f64>,
    got: Got,
}

/// The layouts of the case's tenants.
struct Layouts {
    casscf: solve::Spans,
    ci: CiSolver,
    response: Response,
    zvector: zvector::Spans,
    nac: nac::Spans,
}

#[derive(Clone, Copy)]
struct Probe;

/// The eigenvalues of the symmetric `n × n` `a` by descending value and
/// its eigenvectors as columns, by cyclic Jacobi rotations.
fn descending_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v: Vec<f64> = (0..n * n)
        .map(|at| f64::from(u8::from(at % n == at / n)))
        .collect();
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|p| (0..n).filter(move |&q| q != p).map(move |q| (p, q)))
            .map(|(p, q)| a[p + n * q].powi(2))
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq == 0.0 {
                    continue;
                }
                let theta = 0.5 * (a[q + n * q] - a[p + n * p]) / apq;
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let (c, s) = (1.0 / t.hypot(1.0), t / t.hypot(1.0));
                for k in 0..n {
                    let (akp, akq) = (a[k + n * p], a[k + n * q]);
                    a[k + n * p] = c * akp - s * akq;
                    a[k + n * q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p + n * k], a[q + n * k]);
                    a[p + n * k] = c * apk - s * aqk;
                    a[q + n * k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k + n * p], v[k + n * q]);
                    v[k + n * p] = c * vkp - s * vkq;
                    v[k + n * q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[y + n * y].total_cmp(&a[x + n * x]));
    let values = order.iter().map(|&k| a[k + n * k]).collect();
    let vectors = order
        .iter()
        .flat_map(|&k| v[n * k..n * (k + 1)].to_vec())
        .collect();
    (values, vectors)
}

/// A fixed pseudo-random sequence in (−½, ½).
fn arbitrary(len: usize, seed: u64) -> Vec<f64> {
    let mut x = Seeded::lcg64(seed);
    (0..len).map(|_| 0.5 * x.next_f64()).collect()
}

/// The full layout's length of the probe's CI.
fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The ordered pairs and the Z-vector slots: one a pair, then the zero z
/// and the arbitrary one, then one a combination ([`combination_slot`]).
fn slots(r: &Reference) -> usize {
    2 * r.couplings.len() + 5
}

/// A combination's Z-vector slot, after the pairs' and the two fixed z.
fn combination_slot(r: &Reference, which: Combined) -> usize {
    let k = r.couplings.len();
    match which {
        Combined::Pair(at) => k + 2 + at,
        Combined::Random => 2 * k + 2,
        Combined::Lower => 2 * k + 3,
        Combined::Active => 2 * k + 4,
    }
}

impl ProbeOutput {
    /// At the orbitals in `c`: the active-space integrals, H₀ into the
    /// sigma, the CI's roots from scratch into `roots`, the weighted RDMs
    /// and the Fock; the roots' energies, E_core and the staging back.
    fn point(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        t: &mut common::Carved<'_>,
        solving: &mut Solving<'_>,
        staging: PinnedBuf<f64>,
    ) -> Result<(Vec<f64>, f64, PinnedBuf<f64>)> {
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
            s.e_nuc,
            (&mut t.work, &mut self.slab),
            &mut into,
        )?;
        let (h_eff, staging) = download_at(held.gpu(0).stream(), &into.h_eff, (0, a * a), staging)?;
        let (eri, staging) = download_at(held.gpu(0).stream(), &into.eri, (0, a.pow(4)), staging)?;
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging)?
            .sync()?;
        let block = ci_dim(s) * r.weights.len();
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut self.roots, 0, block),
        )?;
        let len = self.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &r.weights,
            &part(&self.roots, 0, block),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut self.rdm_scratch, 0, len),
        )?;
        let staging = self.fock(s, manager, held, false, e_core, staging)?;
        Ok((roots.energies, e_core, staging))
    }

    /// [`fock::build`] at the RDMs in `gamma` and `gamma2`, into the
    /// averaged matrices or, for a pair, its own.
    fn fock(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        pair: bool,
        e_core: f64,
        staging: PinnedBuf<f64>,
    ) -> Result<PinnedBuf<f64>> {
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let [inactive, active, generalized, gradient] = match pair {
            false => &mut self.matrices,
            true => &mut self.pair_matrices,
        };
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, gradient.len()),
        };
        let integrals = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        };
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            (e_core, &integrals),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        Ok(staging)
    }
}

/// One Lagrangian call's functional: a root's mix, a pair beside its u, or
/// a combination's pair coefficients beside its u.
#[derive(Clone, Copy)]
enum Functional<'f> {
    Mix(&'f [f64]),
    Pair(&'f [f64], (usize, usize)),
    Combination(&'f [f64], &'f [f64]),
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

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let o = r.n_core + r.n_act;
        let calls = [
            EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING),
            EriManager::jk_least(&s.dims, (Some(o), 1), PassSize::new(2, RING)),
            gradient::lagrangian_least(&s.dims, &s.aux, (o, r.n_mo), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one layout: the tables follow the step's other tenants, whose lengths they need"
    )]
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a, o) = (r.n_mo, r.n_act, r.n_core + r.n_act);
        gradient::lagrangian_fits(&s.dims, &s.aux, (o, m), budget.gpus(), None)?;
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let nroots = r.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        // The gradient's tenants first, where its manager call takes them.
        let grad = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, r.n_core, a),
            (nroots, dim),
            1,
        );
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let lwork = |order| match order <= m {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        };
        let casscf = solve::Spans::new(
            &mut device,
            &mut pinned,
            &s.dims,
            (sigma, &s.alpha, &s.beta),
            (m, r.n_core, a),
            nroots,
            lwork,
        )?;
        let ci = CiSolver::new(
            &mut device,
            &mut pinned,
            sigma,
            (&s.alpha, &s.beta),
            nroots,
            lwork,
        )?;
        let response_layout = Response::new(
            &mut device,
            &mut pinned,
            sigma,
            (&s.alpha, &s.beta),
            (m, r.n_core, a),
            (nroots, 1),
        );
        let zvector = zvector::Spans::new(&mut device, &mut pinned, count, nroots);
        let nac = nac::Spans::new(&mut device, &mut pinned, (n, m, r.n_core, a), (nroots, dim))?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        let slots = slots(r);
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            pair_matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            gradients: budget.device(0, count * slots),
            z_o: budget.device(0, count * slots),
            z_c: budget.device(0, dim * nroots * slots),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            csf_scratch: budget.device(0, nac::scratch_len(n, a, dim)),
            d_x: budget.device(0, m * m),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            roots: budget.device(0, dim * nroots),
            start: budget.device(0, dim * nroots),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            d: budget.device(0, n * n),
            w: budget.device(0, n * n),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, r.n_core, a),
                        sigma.staging_len(),
                        dim * nroots,
                        count,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            gradient: Some(grad),
            layouts: Some(Layouts {
                casscf,
                ci,
                response: response_layout,
                zvector,
                nac,
            }),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            lagrange_store: vec![f64::NAN; q * o * m],
            partner: vec![f64::NAN; q * o * m],
            got: Got::default(),
            tables: Some(tables),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let nc = r.n_core;
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let dim = ci_dim(s);
        let nroots = r.weights.len();
        let block = dim * nroots;
        let n_atom = s.basis.natoms() as usize;
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        let mut lagrange = (out.gradient.take().expect("the layout is home")).carve(lease)?;
        let layouts = out.layouts.take().expect("the layouts are home");
        let mut got = Got::default();

        // This tree's CASSCF, canonical core and virtuals.
        staging = upload_at(held.gpu(0).stream(), &r.start, &mut out.c, 0, staging)?;
        let mut casscf = layouts.casscf.carve(lease);
        let options = Options {
            conv_tol_grad: CONV_TOL_GRAD,
            ..Options::default()
        };
        let solution = casscf.solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), s.e_nuc),
            (&mut t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&r.weights, &options),
            None,
            (&mut out.c, &mut out.start),
        )?;
        got.orbital_energies = vec![0.0; m];
        casscf.canonicalize(held, &mut out.c, &mut got.orbital_energies)?;
        // The active space in the averaged natural orbitals, by descending
        // occupation.
        let (occupations, u) = descending_eigen(&solution.gamma, a);
        got.occupations = occupations;
        let c_act;
        (c_act, staging) = download_at(held.gpu(0).stream(), &out.c, (n * nc, n * a), staging)?;
        got.c_act = if r.natural {
            (0..n * a)
                .map(|at| {
                    let (mu, t) = (at % n, at / n);
                    (0..a).map(|u_| c_act[mu + n * u_] * u[u_ + a * t]).sum()
                })
                .collect()
        } else {
            c_act
        };
        staging = upload_at(
            held.gpu(0).stream(),
            &got.c_act,
            &mut out.c,
            n * nc,
            staging,
        )?;
        let mut solving = layouts.ci.carve(lease);
        let e_core;
        (got.energies, e_core, staging) =
            out.point(s, manager, held, &mut t, &mut solving, staging)?;
        (got.roots, staging) = download_at(
            held.gpu(0).stream(),
            &out.roots,
            (0, dim * r.weights.len()),
            staging,
        )?;

        (got.c, staging) = download_at(held.gpu(0).stream(), &out.c, (0, n * m), staging)?;
        if r.couplings.is_empty() {
            (out.staging, out.got) = (Some(staging), got);
            return Ok(());
        }

        // Each ordered pair's g^(IJ), its CSF matrix and trans_rdm1.
        let len = out.rdm_scratch.len();
        for (k, coupling) in r.couplings.iter().enumerate() {
            let (bra, ket) = (coupling.bra, coupling.ket);
            let gpu = held.gpu(0);
            rdm::trans_rdm12(
                gpu,
                (&t.sets.0, &t.sets.1),
                CiLayout::Full,
                &part(&out.roots, bra * dim, dim),
                &part(&out.roots, ket * dim, dim),
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                &mut part_mut(&mut out.rdm_scratch, 0, len),
            )?;
            staging = out.fock(s, manager, held, true, e_core, staging)?;
            let gpu = held.gpu(0);
            nac::transition_gradient(
                gpu,
                (m, nc),
                &part(&out.pair_matrices[0], 0, m * m),
                &part(&out.pair_matrices[3], 0, count),
                &mut part_mut(&mut out.gradients, k * count, count),
            )?;
            nac::csf_matrix(
                gpu,
                (&t.sets.0, &t.sets.1),
                (
                    &part(&out.roots, bra * dim, dim),
                    &part(&out.roots, ket * dim, dim),
                ),
                (&part(&out.c, n * nc, n * a), n, a),
                &mut out.csf_scratch,
                &mut part_mut(&mut out.d, 0, n * n),
            )?;
            rdm::trans_rdm1(
                gpu,
                (&t.sets.0, &t.sets.1),
                CiLayout::Full,
                &part(&out.roots, bra * dim, dim),
                &part(&out.roots, ket * dim, dim),
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.rdm_scratch, 0, len),
            )?;
            let (g, csf_matrix, trans_1);
            (g, staging) = download_at(
                held.gpu(0).stream(),
                &out.gradients,
                (k * count, count),
                staging,
            )?;
            (csf_matrix, staging) = download_at(held.gpu(0).stream(), &out.d, (0, n * n), staging)?;
            (trans_1, staging) =
                download_at(held.gpu(0).stream(), &out.gamma, (0, a * a), staging)?;
            let gap = got.energies[ket] - got.energies[bra];
            got.pairs.push(GotPair {
                gap,
                g,
                csf_matrix,
                trans_1,
                bare: Evaluated::empty(),
                relaxed: Evaluated::empty(),
                residual: f64::NAN,
                tolerance: nac::tolerance(TOLERANCE, gap),
            });
        }

        // The combinations: T, and D^X on the host, n_mo × n_mo
        // column-major (the first pair's γ^IJ in the active block, or its
        // g^(IJ) over its gap in the lower blocks).
        let mut list: Vec<(Combined, Vec<f64>, Option<Vec<f64>>)> = Vec::new();
        if s.combination {
            for (k, coupling) in r.couplings.iter().enumerate() {
                let mut tm = vec![0.0; nroots * nroots];
                tm[coupling.bra + nroots * coupling.ket] = 0.5;
                tm[coupling.ket + nroots * coupling.bra] = -0.5;
                list.push((Combined::Pair(k), tm, None));
            }
            let draws = arbitrary(nroots * nroots, 4);
            let random: Vec<f64> = (0..nroots * nroots)
                .map(|at| {
                    let (row, col) = (at % nroots, at / nroots);
                    draws[at] - draws[col + nroots * row]
                })
                .collect();
            list.push((Combined::Random, random, None));
            let first = &got.pairs[0];
            let active = (0..m * m)
                .map(|at| {
                    let (x, y) = (at % m, at / m);
                    let active = |o: usize| (nc..nc + a).contains(&o);
                    match active(x) && active(y) {
                        true => first.trans_1[(x - nc) * a + (y - nc)],
                        false => 0.0,
                    }
                })
                .collect();
            list.push((Combined::Active, vec![0.0; nroots * nroots], Some(active)));
            let lower = (0..m * m)
                .map(|at| match pairs.position(at % m, at / m) {
                    Some(k) => first.g[k] / first.gap,
                    None => 0.0,
                })
                .collect();
            list.push((Combined::Lower, vec![0.0; nroots * nroots], Some(lower)));
        }
        let mut combinations = Vec::new();

        // H̃ at the averaged RDMs, the weighted RDMs again first; each
        // pair's Z-vector at g^(IJ).
        let mut responding = layouts.response.carve(lease);
        let mut tenants = layouts.zvector.carve(lease);
        let mut combining = layouts.nac.carve(lease);
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &r.weights,
            &part(&out.roots, 0, block),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut out.rdm_scratch, 0, len),
        )?;
        let mut thetas = Vec::new();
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
            let (hessian, host) = Hessian::new(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                &integrals,
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                &matrices,
                (&mut out.store, staging),
            )?;
            let diagonal = host[..count].to_vec();
            staging = host;
            let tightest = (got.pairs.iter()).fold(TOLERANCE, |t, p| t.min(p.tolerance));
            let mut relaxed = RelaxedHessian::new(
                hessian,
                held,
                (&t.sigma, &mut t.response),
                (&t.sets.0, &t.sets.1),
                (&got.energies, &r.weights, part(&out.roots, 0, block)),
                (
                    part(&matrices.inactive, 0, m * m),
                    part(&integrals.ppaa, 0, m * m * a * a),
                    part(&integrals.papa, 0, m * m * a * a),
                ),
                &mut responding,
            )?
            .response_tolerance(response_tolerance_for(tightest));
            for (k, pair) in got.pairs.iter_mut().enumerate() {
                let mut theta = vec![0.0; nroots * (nroots - 1) / 2];
                let solved = tenants.solve(
                    held,
                    &mut relaxed,
                    (&part(&out.gradients, k * count, count), &diagonal),
                    pair.tolerance,
                    (
                        &mut part_mut(&mut out.z_o, k * count, count),
                        &mut part_mut(&mut out.z_c, k * block, block),
                    ),
                    &mut theta,
                )?;
                pair.residual = solved.residual;
                thetas.push(theta);
            }
            // The tangent: the combination's right-hand side and motion at
            // (T ± h δT, D^X ± h δD^X), then `combination_rhs` at (δT,
            // δD^X). Its solves take the random T's slot, which the list
            // below fills after it.
            if s.combination {
                let antisymmetric = |seed| -> Vec<f64> {
                    let draws = arbitrary(nroots * nroots, seed);
                    (0..nroots * nroots)
                        .map(|at| draws[at] - draws[at / nroots + nroots * (at % nroots)])
                        .collect()
                };
                // D^X at a tenth of T's scale, the lower blocks' g^(IJ) / gap's.
                let density =
                    |seed| -> Vec<f64> { arbitrary(m * m, seed).iter().map(|x| 0.1 * x).collect() };
                let (t0, dt, d0, dd) = (antisymmetric(5), antisymmetric(6), density(7), density(8));
                let step = |x: &[f64], dx: &[f64], h: f64| -> Vec<f64> {
                    x.iter().zip(dx).map(|(x, d)| x + h * d).collect()
                };
                let slot = combination_slot(r, Combined::Random);
                let mut ends = Vec::new();
                for h in [TANGENT_STEP, -TANGENT_STEP] {
                    let tm = step(&t0, &dt, h);
                    staging = upload_at(
                        held.gpu(0).stream(),
                        &step(&d0, &dd, h),
                        &mut out.d_x,
                        0,
                        staging,
                    )?;
                    let mut theta = vec![0.0; nroots * (nroots - 1) / 2];
                    combining.combination(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                        (nc, a),
                        (e_core, &integrals),
                        (
                            ((&t.sets.0, &t.sets.1), part(&out.roots, 0, block)),
                            &got.energies,
                        ),
                        (&tm, Some(part(&out.d_x, 0, m * m))),
                        (&mut relaxed, &diagonal, TOLERANCE),
                        (
                            &mut part_mut(&mut out.z_o, slot * count, count),
                            &mut part_mut(&mut out.z_c, slot * block, block),
                            &mut theta,
                        ),
                        &mut part_mut(&mut out.d, 0, n * n),
                    )?;
                    let (rhs, motion);
                    (rhs, staging) =
                        download_at(held.gpu(0).stream(), &combining.rhs(), (0, count), staging)?;
                    (motion, staging) =
                        download_at(held.gpu(0).stream(), &out.d, (0, n * n), staging)?;
                    ends.push((rhs, motion));
                }
                staging = upload_at(held.gpu(0).stream(), &dd, &mut out.d_x, 0, staging)?;
                combining.combination_rhs(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (nc, a),
                    (e_core, &integrals),
                    (
                        ((&t.sets.0, &t.sets.1), part(&out.roots, 0, block)),
                        &got.energies,
                    ),
                    (&dt, Some(part(&out.d_x, 0, m * m))),
                    &mut part_mut(&mut out.d, 0, n * n),
                )?;
                let (rhs, motion);
                (rhs, staging) =
                    download_at(held.gpu(0).stream(), &combining.rhs(), (0, count), staging)?;
                (motion, staging) = download_at(held.gpu(0).stream(), &out.d, (0, n * n), staging)?;
                let [plus, minus] = <[_; 2]>::try_from(ends).expect("two steps");
                got.tangent = Some([plus, minus, (rhs, motion)]);
            }
            // Each combination through `nac::Tenants::combination`: its
            // right-hand side, its one Z-vector at the caller's tolerance
            // and its basis-motion matrix.
            for (which, tm, d_x) in list {
                let slot = combination_slot(r, which);
                if let Some(d_x) = &d_x {
                    staging = upload_at(held.gpu(0).stream(), d_x, &mut out.d_x, 0, staging)?;
                }
                let mut theta = vec![0.0; nroots * (nroots - 1) / 2];
                let combined = combining.combination(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (nc, a),
                    (e_core, &integrals),
                    (
                        ((&t.sets.0, &t.sets.1), part(&out.roots, 0, block)),
                        &got.energies,
                    ),
                    (&tm, d_x.as_ref().map(|_| part(&out.d_x, 0, m * m))),
                    (&mut relaxed, &diagonal, TOLERANCE),
                    (
                        &mut part_mut(&mut out.z_o, slot * count, count),
                        &mut part_mut(&mut out.z_c, slot * block, block),
                        &mut theta,
                    ),
                    &mut part_mut(&mut out.d, 0, n * n),
                )?;
                let (rhs, motion);
                (rhs, staging) =
                    download_at(held.gpu(0).stream(), &combining.rhs(), (0, count), staging)?;
                (motion, staging) = download_at(held.gpu(0).stream(), &out.d, (0, n * n), staging)?;
                combinations.push(GotCombination {
                    which,
                    t: tm,
                    p: combined.pairs,
                    rhs,
                    slot,
                    theta,
                    residual: combined.residual,
                    evaluated: Evaluated::empty(),
                    motion,
                });
            }
        }
        // The zero z, and an arbitrary one.
        let (zero, any) = (r.couplings.len(), r.couplings.len() + 1);
        let gpu = held.gpu(0);
        gpu.stream()
            .zero(&mut part_mut(&mut out.z_o, zero * count, count))?;
        gpu.stream()
            .zero(&mut part_mut(&mut out.z_c, zero * block, block))?;
        staging = upload_at(
            held.gpu(0).stream(),
            &arbitrary(count, 1),
            &mut out.z_o,
            any * count,
            staging,
        )?;
        staging = upload_at(
            held.gpu(0).stream(),
            &arbitrary(block, 2),
            &mut out.z_c,
            any * block,
            staging,
        )?;
        let n_theta = nroots * (nroots - 1) / 2;
        let zero_theta = vec![0.0; n_theta];
        let any_theta = arbitrary(n_theta, 3);

        // One Lagrangian at `functional` and the multipliers of `slot`.
        let mut evaluate = |held: &mut Held<'_>,
                            staging: PinnedBuf<f64>,
                            functional: Functional<'_>,
                            (slot, theta): (usize, &[f64])|
         -> Result<(Evaluated, PinnedBuf<f64>)> {
            let mut three_center = vec![f64::NAN; 3 * n_atom];
            let mut w_pq = vec![f64::NAN; q * q];
            let mix = match functional {
                Functional::Mix(mix)
                | Functional::Pair(mix, _)
                | Functional::Combination(_, mix) => mix,
            };
            match functional {
                Functional::Mix(mix) => lagrange.lagrangian(
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    (
                        (&t.sets.0, &t.sets.1),
                        part(&out.roots, 0, block),
                        &r.weights,
                    ),
                    mix,
                    (
                        part(&out.z_o, slot * count, count),
                        part(&out.z_c, slot * block, block),
                        theta,
                    ),
                    (
                        part(&out.matrices[0], 0, m * m),
                        part(&out.ppaa, 0, m * m * a * a),
                        part(&out.papa, 0, m * m * a * a),
                    ),
                    (&mut out.lagrange_store, &mut out.partner),
                    (&mut out.d, &mut out.w),
                    GradientInto {
                        three_center: &mut three_center,
                        w: &mut w_pq,
                        exchange: None,
                    },
                ),
                Functional::Pair(mix, pair) => lagrange.coupling(
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    (
                        (&t.sets.0, &t.sets.1),
                        part(&out.roots, 0, block),
                        &r.weights,
                    ),
                    (pair, mix),
                    (
                        part(&out.z_o, slot * count, count),
                        part(&out.z_c, slot * block, block),
                        theta,
                    ),
                    (
                        part(&out.matrices[0], 0, m * m),
                        part(&out.ppaa, 0, m * m * a * a),
                        part(&out.papa, 0, m * m * a * a),
                    ),
                    (&mut out.lagrange_store, &mut out.partner),
                    (&mut out.d, &mut out.w),
                    GradientInto {
                        three_center: &mut three_center,
                        w: &mut w_pq,
                        exchange: None,
                    },
                ),
                Functional::Combination(pairs, mix) => lagrange.combination(
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    (
                        (&t.sets.0, &t.sets.1),
                        part(&out.roots, 0, block),
                        &r.weights,
                    ),
                    (pairs, mix),
                    (
                        part(&out.z_o, slot * count, count),
                        part(&out.z_c, slot * block, block),
                        theta,
                    ),
                    (
                        part(&out.matrices[0], 0, m * m),
                        part(&out.ppaa, 0, m * m * a * a),
                        part(&out.papa, 0, m * m * a * a),
                    ),
                    (&mut out.lagrange_store, &mut out.partner),
                    (&mut out.d, &mut out.w),
                    GradientInto {
                        three_center: &mut three_center,
                        w: &mut w_pq,
                        exchange: None,
                    },
                ),
            }?;
            let (d, staging) = download_at(held.gpu(0).stream(), &out.d, (0, n * n), staging)?;
            let (w, staging) = download_at(held.gpu(0).stream(), &out.w, (0, n * n), staging)?;
            let evaluated = Evaluated {
                omega: mix.iter().sum::<f64>().round(),
                d,
                w,
                three_center,
                w_pq,
            };
            Ok((evaluated, staging))
        };

        // Each pair's Lagrangian, bare and at its Z-vector.
        let none = vec![0.0; nroots];
        for (k, coupling) in r.couplings.iter().enumerate() {
            let functional = Functional::Pair(&none, (coupling.bra, coupling.ket));
            let (bare, relaxed);
            (bare, staging) = evaluate(held, staging, functional, (zero, &zero_theta))?;
            (relaxed, staging) = evaluate(held, staging, functional, (k, &thetas[k]))?;
            got.pairs[k].bare = bare;
            got.pairs[k].relaxed = relaxed;
        }
        // Each root's Lagrangian and its core-off call, at either z.
        for (slot, theta) in [(zero, &zero_theta), (any, &any_theta)] {
            for root in 0..nroots {
                let one_hot: Vec<f64> = (0..nroots)
                    .map(|s| f64::from(u8::from(s == root)))
                    .collect();
                let (whole, core_off);
                (whole, staging) =
                    evaluate(held, staging, Functional::Mix(&one_hot), (slot, theta))?;
                (core_off, staging) = evaluate(
                    held,
                    staging,
                    Functional::Pair(&none, (root, root)),
                    (slot, theta),
                )?;
                got.selves.push((whole, core_off));
            }
        }
        // Each combination at its pair coefficients and its multipliers.
        for combined in &mut combinations {
            let functional = Functional::Combination(&combined.p, &none);
            (combined.evaluated, staging) =
                evaluate(held, staging, functional, (combined.slot, &combined.theta))?;
        }
        got.combinations = combinations;
        out.staging = Some(staging);
        out.got = got;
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

impl Evaluated {
    fn empty() -> Self {
        Self {
            omega: f64::NAN,
            d: Vec::new(),
            w: Vec::new(),
            three_center: Vec::new(),
            w_pq: Vec::new(),
        }
    }
}

/// The plan over `reference` on gpu0, budgeted and run, with the
/// combinations of couplings when `combination`.
pub(crate) fn run(reference: Reference, combination: bool) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = packed;
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, as the metric's.
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let alpha = StringSet::new(reference.n_act, reference.electrons.0).unwrap();
    let beta = StringSet::new(reference.n_act, reference.electrons.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        // The loop's order, and the canonical core's and virtuals'.
        let virtuals = reference.n_mo - reference.n_core - reference.n_act;
        let orders = [reference.n_mo, reference.n_core, virtuals].into_iter();
        let orders = orders.filter(|&k| k > 0);
        fb_core_gpu::device::syevd_lwork(orders, |k| gpu.syevd_lwork(k)).unwrap()
    };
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
            reference,
            alpha,
            beta,
            lwork,
            combination,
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

/// One Lagrangian's total gradient: [`nac::numerator`] at its pass, the
/// host terms the coupling steps sum, plus ω V_nn′.
fn total(s: &Shared, got: &Evaluated) -> Vec<f64> {
    let molecule = &s.reference.molecule;
    let mut total = vec![0.0; got.three_center.len()];
    let pass = (&got.d[..], &got.w[..], &got.w_pq[..], &got.three_center[..]);
    nac::numerator((&s.basis, &s.aux, molecule), pass, &mut total);
    for (x, v) in total.iter_mut().zip(nuclear_repulsion_gradient(molecule)) {
        *x += got.omega * v;
    }
    total
}

/// Every check of the module's list.
#[expect(clippy::too_many_lines, reason = "the module's list, check by check")]
fn check(Kept { shared: s, got }: &Kept) {
    let r = &s.reference;
    let name = &r.name;
    let (n, m, nc, a) = (s.dims.n_ao, r.n_mo, r.n_core, r.n_act);
    let pairs = Pairs::new(m, nc, a).unwrap();

    for (root, (e, want)) in got.energies.iter().zip(&r.energies).enumerate() {
        let missed = (e - want).abs();
        println!("{name} root {root}: E {e:.12}, off the reference {missed:.2e}");
        assert!(missed <= ENERGY_BAR, "{name} root {root}'s energy");
    }
    let core = &got.orbital_energies[..nc];
    let virtuals = &got.orbital_energies[nc + a..];
    for (what, mine, want) in [
        ("core energies", core, &r.core_energies[..]),
        ("virtual energies", virtuals, &r.virtual_energies[..]),
        (
            "natural occupations",
            &got.occupations[..],
            &r.occupations[..],
        ),
    ] {
        let missed = max_abs_diff(mine, want);
        println!("{name}: {what} off {missed:.2e}");
        assert!(missed <= ORBITAL_BAR, "{name}: {what}");
    }

    for (coupling, pair) in r.couplings.iter().zip(&got.pairs) {
        let (bra, ket) = (coupling.bra, coupling.ket);
        let label = format!("{name} ({bra}, {ket})");
        // The transition terms, no multipliers; the pair's sign s_I s_J.
        let bare = total(s, &pair.bare);
        let dot: f64 = bare
            .iter()
            .zip(&coupling.hellmann_feynman)
            .map(|(x, y)| x * y)
            .sum();
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        let signed = |v: &[f64]| v.iter().map(|x| sign * x).collect::<Vec<f64>>();
        let missed = max_abs_diff(&bare, &signed(&coupling.hellmann_feynman));
        println!(
            "{label}: transition terms off grad_elec_active {missed:.2e} (max {:.2e}, sign {sign})",
            max_abs(&coupling.hellmann_feynman)
        );
        assert!(missed <= TERM_BAR, "{label}: the transition terms");

        // g^(IJ) by (p, q), in magnitude.
        let mut worst = 0.0_f64;
        for (&(p, q), want) in r.pairs.iter().zip(&coupling.b) {
            let at = pairs.position(p, q).expect("a non-redundant pair");
            worst = worst.max((pair.g[at].abs() - want.abs()).abs());
        }
        assert_eq!(r.pairs.len(), pairs.count(), "every pair in the file");
        println!(
            "{label}: g^(IJ) off gen_g_hop_active {worst:.2e} (max {:.2e})",
            max_abs(&coupling.b)
        );
        assert!(worst <= GRADIENT_BAR, "{label}: g^(IJ)");

        // The numerator with the Z-vector.
        println!(
            "{label}: gap {:.6}, Z-vector residual {:.2e} at {:.2e}",
            pair.gap, pair.residual, pair.tolerance
        );
        assert!(pair.residual <= pair.tolerance, "{label}: the residual");
        let h = total(s, &pair.relaxed);
        let missed = max_abs_diff(&h, &signed(&coupling.h));
        println!(
            "{label}: h_IJ off the file's {missed:.2e} (max {:.2e})",
            max_abs(&coupling.h)
        );
        assert!(missed <= NUMERATOR_BAR, "{label}: h_IJ");
        for k in 0..3 {
            let sum: f64 = (0..h.len() / 3).map(|atom| h[3 * atom + k]).sum();
            println!("{label}: Σ_A h_IJ[A, {k}] {sum:.2e}");
            assert!(sum.abs() <= TRANSLATION_BAR, "{label}: h_IJ's translation");
        }

        // The CSF matrix, its γ and the term it gives.
        let gamma = &pair.trans_1;
        let mut host = vec![0.0; n * n];
        for nu in 0..n {
            for mu in 0..n {
                let mut sum = 0.0;
                for t in 0..a {
                    for u in 0..a {
                        // γᵀ − γ at (t, u), γ row-major.
                        let x = gamma[u * a + t] - gamma[t * a + u];
                        sum += got.c_act[mu + n * t] * x * got.c_act[nu + n * u];
                    }
                }
                host[mu + n * nu] = sum;
            }
        }
        let missed = max_abs_diff(&pair.csf_matrix, &host);
        println!(
            "{label}: CSF matrix off the host's {missed:.2e} (max {:.2e})",
            max_abs(&host)
        );
        assert!(
            missed <= CSF_MATRIX_BAR * max_abs(&host),
            "{label}: the CSF matrix"
        );
        let magnitudes = |v: &[f64]| v.iter().map(|x| x.abs()).collect::<Vec<f64>>();
        let transposed: Vec<f64> = (0..a * a)
            .map(|at| coupling.trans_1[(at % a) * a + at / a])
            .collect();
        let missed = max_abs_diff(&magnitudes(gamma), &magnitudes(&transposed));
        println!("{label}: trans_rdm1 off the file's in magnitude {missed:.2e}");
        assert!(missed <= RDM_BAR, "{label}: trans_rdm1");
        let csf = half_gradient(s, &pair.csf_matrix);
        let missed = max_abs_diff(&csf, &signed(&coupling.csf));
        println!(
            "{label}: d^CSF off PySCF's {missed:.2e} (max {:.2e}, total's {:.2e})",
            max_abs(&coupling.csf),
            max_abs(&coupling.total)
        );
        assert!(
            missed <= CSF_BAR * max_abs(&coupling.total),
            "{label}: d^CSF"
        );
    }

    // A root's Lagrangian less its core-off call is one array.
    let differences: Vec<Vec<f64>> = (got.selves.iter())
        .map(|(whole, core_off)| {
            let (x, y) = (total(s, whole), total(s, core_off));
            x.iter().zip(&y).map(|(x, y)| x - y).collect()
        })
        .collect();
    let first = &differences[0];
    for (at, difference) in differences.iter().enumerate() {
        let missed = max_abs_diff(difference, first);
        println!(
            "{name}: root {} at z {}: the core's own part off the first's {missed:.2e} (max {:.2e})",
            at % r.weights.len(),
            at / r.weights.len(),
            max_abs(first)
        );
        assert!(
            missed <= SELF_BAR * max_abs(first),
            "{name}: the core-off call {at}"
        );
    }
}

/// A run's host side: what a case reads of it, the plan and its device
/// memory dropped.
pub(crate) struct Kept {
    pub(crate) shared: Shared,
    pub(crate) got: Got,
}

impl Kept {
    /// # Panics
    /// If the bus outlives `plan`.
    pub(crate) fn of(plan: Plan<Run>) -> Self {
        let got = plan.output(Probe).got.clone();
        let bus = Arc::clone(plan.bus());
        drop(plan);
        let run = Arc::into_inner(bus).expect("the plan held the bus's other counts");
        let shared = run.shared;
        Self { shared, got }
    }
}

/// The SA-2 (`0`) or the skew SA-3 (`1`) plan with its combinations,
/// run once for the binary and kept on the host: every case that reads
/// it is slow.
fn shared(at: usize) -> &'static Kept {
    static KEPT: [OnceLock<Kept>; 2] = [OnceLock::new(), OnceLock::new()];
    KEPT[at].get_or_init(|| Kept::of(run([formaldehyde, skew][at](), true)))
}

/// H₂CO SA-2: both ordered pairs against PySCF's DF couplings.
///
/// Slow (`docs/testing.md`, "Slow cases"): the plan's solves; `fb-steps`'
/// `casscf_nac_device.rs`'
/// `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric`, which
/// holds the numerator, the CSF term and their total to PySCF's, is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_coupling_densities_match_pyscf() {
    if fast_tests() {
        return;
    }
    check(shared(0));
}

/// The skew H₂CO SA-3: all six ordered pairs against PySCF's DF couplings.
///
/// Slow: `fb-steps`' `casscf_nac_device.rs`'
/// `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_sa3_coupling_densities_match_pyscf() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(shared(1));
}

/// A pair's coupling from this tree's functions in sequence: h_IJ by
/// [`nac::numerator`] at the pair's relaxed Lagrangian, d^CSF by
/// [`nac::csf_term`] at its CSF matrix, and d_IJ by [`nac::combine`] at
/// its gap, neither option set: `(h, csf, total)`.
pub(crate) fn coupling(s: &Shared, pair: &GotPair) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let h = total(s, &pair.relaxed);
    let csf = half_gradient(s, &pair.csf_matrix);
    let mut d = vec![f64::NAN; h.len()];
    nac::combine(&mut d, (&h, &csf), pair.gap, (false, false));
    (h, csf, d)
}

/// The skew H₂CO SA-3 at equal weights from this tree's own DF-RHF
/// (`scf_reference.py`'s `h2co_skew_ccpvdz`, the frontier space): the pair
/// (1, 2)'s numerator, CSF term and total against the file's, each to
/// [`RHF_COUPLING_BAR`] of the total's largest element, up to the one sign
/// s_I s_J h_IJ's overlap with the file's gives (the RHF's orbital signs
/// are not PySCF's) and held for the CSF term and the total; the roots'
/// energies to [`RHF_ENERGY_BAR`] first and the Z-vector's true residual
/// under its gap-scaled tolerance. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_upper_pair_matches_pyscfs() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run(
        reference("h2co_skew_ccpvdz_sa3", read("scf_h2co_skew_ccpvdz_c.npy")),
        false,
    );
    let s = &plan.bus().shared;
    let r = &s.reference;
    let got = &plan.output(Probe).got;
    for (root, (e, want)) in got.energies.iter().zip(&r.energies).enumerate() {
        let missed = (e - want).abs();
        println!("root {root}: E {e:.12}, off the file's {missed:.2e}");
        assert!(missed <= RHF_ENERGY_BAR, "root {root}'s energy");
    }
    let (k, want) = (r.couplings.iter().enumerate())
        .find(|(_, c)| (c.bra, c.ket) == (1, 2))
        .expect("the pair (1, 2)");
    let pair = &got.pairs[k];
    println!(
        "(1, 2): gap {:.6}, Z-vector residual {:.2e} at {:.2e}",
        pair.gap, pair.residual, pair.tolerance
    );
    assert!(pair.residual <= pair.tolerance, "(1, 2): the residual");
    let (h, csf, d) = coupling(s, pair);
    let dot: f64 = h.iter().zip(&want.h).map(|(x, y)| x * y).sum();
    let sign = dot.signum();
    let size = max_abs(&want.total);
    for (what, got, want) in [
        ("the numerator", &h, &want.h),
        ("the CSF term", &csf, &want.csf),
        ("the total", &d, &want.total),
    ] {
        let signed: Vec<f64> = got.iter().map(|x| sign * x).collect();
        let missed = max_abs_diff(&signed, want);
        println!(
            "(1, 2) at s_I s_J = {sign}: {what:13} off {missed:.2e} (max {:.2e}, the total's \
             {size:.2e})",
            max_abs(want)
        );
        assert!(missed <= RHF_COUPLING_BAR * size, "(1, 2): {what}");
    }
}

/// The skew SA-3 at (0.5, 0.3, 0.2) from the file's orbitals, the active
/// space left in them: each pair's d·d_IJ along the file's direction
/// against its overlap difference, within twice that pair's recorded error
/// estimate. Each root's phase is the file's by the sign of its CI
/// vector's overlap with the file's, which the orbitals, carried from the
/// file's, make a number near ±1 (held above [`OVERLAP_FLOOR`] in
/// magnitude first). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn unequal_weights_match_the_overlap_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let name = "h2co_skew_ccpvdz_sa3_unequal";
    let doc = json("casscf_nac.json");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    assert_eq!(case["weights"], serde_json::json!([0.5, 0.3, 0.2]));
    let mut unequal = reference(name, read(case["arrays"]["c"].as_str().expect("a file")));
    unequal.natural = false;
    let plan = run(unequal, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    // The CI, root r's 3 × 3 (α by β strings) row-major, the column r of
    // `dim × nroots`: `fci.direct_spin1`'s layout.
    let file_ci: Vec<Vec<f64>> = (case["ci"].as_array().expect("the CI").iter())
        .map(rows)
        .collect();
    let dim = file_ci[0].len();
    let phase = |root: usize| {
        let mine = &got.roots[root * dim..(root + 1) * dim];
        let overlap: f64 = mine.iter().zip(&file_ci[root]).map(|(x, y)| x * y).sum();
        println!("root {root}: the CI's overlap with the file's {overlap:.6}");
        assert!(overlap.abs() >= OVERLAP_FLOOR, "root {root}'s overlap");
        overlap.signum()
    };
    let along = rows(&case["direction"]);
    for (want, pair) in s.reference.couplings.iter().zip(&got.pairs) {
        let (bra, ket) = (want.bra, want.ket);
        let tolerance = pair.tolerance;
        assert!(pair.residual <= tolerance, "({bra}, {ket}): the residual");
        let (_, _, d) = coupling(s, pair);
        let sign = phase(bra) * phase(ket);
        let directional: f64 = sign * d.iter().zip(&along).map(|(x, v)| x * v).sum::<f64>();
        let entry = (case["couplings"].as_array().expect("couplings").iter())
            .find(|c| c["bra"] == bra && c["ket"] == ket)
            .expect("the pair");
        let (value, estimate) = (
            entry["directional"].as_f64().expect("a number"),
            entry["error_estimate"].as_f64().expect("a number"),
        );
        let miss = (directional - value).abs();
        println!(
            "({bra}, {ket}): d·d_IJ = {directional:.10}, the difference's {value:.10}, off \
             {miss:.2e} (bar {:.2e})",
            2.0 * estimate
        );
        assert!(miss <= 2.0 * estimate, "({bra}, {ket}): d·d_IJ");
    }
}

/// d^CSF's ½ G[·] of an AO matrix, `n_atom × 3`: [`nac::csf_term`].
fn half_gradient(s: &Shared, matrix: &[f64]) -> Vec<f64> {
    let mut csf = vec![0.0; 3 * s.reference.molecule.natoms() as usize];
    nac::csf_term(&s.basis, matrix, &mut csf);
    csf
}

/// The combinations' checks (the module's last list), against this tree's
/// own pairs: d_IJ = h_IJ / (E_J − E_I) + d^CSF_IJ from [`check`]'s
/// quantities.
fn check_combination(Kept { shared: s, got }: &Kept) {
    let r = &s.reference;
    let name = &r.name;
    let nroots = r.weights.len();
    // This tree's d_IJ, its d^CSF and the response part of h_IJ / gap.
    let pairs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (got.pairs.iter())
        .map(|pair| {
            let csf = half_gradient(s, &pair.csf_matrix);
            let (relaxed, bare) = (total(s, &pair.relaxed), total(s, &pair.bare));
            let d = (relaxed.iter().zip(&csf))
                .map(|(h, c)| h / pair.gap + c)
                .collect();
            let response = (relaxed.iter().zip(&bare))
                .map(|(h, b)| (h - b) / pair.gap)
                .collect();
            (d, csf, response)
        })
        .collect();
    assert_eq!(got.combinations.len(), r.couplings.len() + 3);
    for combined in &got.combinations {
        let label = format!("{name} {:?}", combined.which);
        let motion = half_gradient(s, &combined.motion);
        let response = total(s, &combined.evaluated);
        let d: Vec<f64> = (response.iter().zip(&motion)).map(|(x, y)| x + y).collect();
        if combined.which != Combined::Active {
            println!(
                "{label}: Z-vector residual {:.2e} at {TOLERANCE:.0e}",
                combined.residual
            );
            assert!(combined.residual <= TOLERANCE, "{label}: the residual");
        }
        match combined.which {
            Combined::Pair(k) => {
                let pair = &got.pairs[k];
                let scaled: Vec<f64> = combined.rhs.iter().map(|x| x * pair.gap).collect();
                let missed = max_abs_diff(&scaled, &pair.g);
                println!(
                    "{label}: right-hand side times the gap off g^(IJ) {missed:.2e} (max {:.2e})",
                    max_abs(&pair.g)
                );
                assert!(
                    missed <= RHS_BAR * max_abs(&pair.g),
                    "{label}: the right-hand side"
                );
                let missed = max_abs_diff(&motion, &pairs[k].1);
                println!("{label}: basis motion off d^CSF {missed:.2e}");
                assert!(missed <= DENSITY_BAR, "{label}: the CSF term");
                let missed = max_abs_diff(&d, &pairs[k].0);
                let file = max_abs_diff(&d, &r.couplings[k].total);
                println!(
                    "{label}: off the pair's d_IJ {missed:.2e} (max {:.2e}; off PySCF's total {file:.2e} \
                     up to the phases)",
                    max_abs(&pairs[k].0)
                );
                assert!(missed <= PAIR_COMBINATION_BAR, "{label}: d_IJ");
            }
            Combined::Random => {
                let mut want = vec![0.0; d.len()];
                for (coupling, (d_ij, _, _)) in r.couplings.iter().zip(&pairs) {
                    let t = combined.t[coupling.bra + nroots * coupling.ket];
                    for (w, x) in want.iter_mut().zip(d_ij) {
                        *w += t * x;
                    }
                }
                let missed = max_abs_diff(&d, &want);
                println!(
                    "{label}: off Σ T_MN d_MN {missed:.2e} (max {:.2e})",
                    max_abs(&want)
                );
                assert!(missed <= RANDOM_COMBINATION_BAR, "{label}: Σ T_MN d_MN");
            }
            Combined::Active => {
                assert!(combined.p.iter().all(|x| *x == 0.0), "{label}: P");
                assert!(
                    combined.rhs.iter().all(|x| *x == 0.0),
                    "{label}: the active block has no rotation rows"
                );
                let missed = max_abs_diff(&d, &pairs[0].1);
                println!(
                    "{label}: d[γ^IJ] off d^CSF_IJ {missed:.2e} (max {:.2e})",
                    max_abs(&pairs[0].1)
                );
                assert!(missed <= DENSITY_BAR, "{label}: d[γ^IJ]");
            }
            Combined::Lower => {
                let first = &got.pairs[0];
                let want: Vec<f64> = first.g.iter().map(|x| x / first.gap).collect();
                let missed = max_abs_diff(&combined.rhs, &want);
                println!("{label}: right-hand side off g^(IJ) / gap {missed:.2e}");
                assert!(
                    missed <= RHS_BAR * max_abs(&want),
                    "{label}: the right-hand side"
                );
                let missed = max_abs_diff(&response, &pairs[0].2);
                println!(
                    "{label}: D^X's response off the pair's over its gap {missed:.2e} (max {:.2e})",
                    max_abs(&pairs[0].2)
                );
                assert!(missed <= DENSITY_BAR, "{label}: D^X's response");
            }
        }
    }
}

/// H₂CO SA-2: the combination's right-hand side and basis-motion matrix
/// alone, by [`nac::Tenants::combination_rhs`] along (δT, δD^X), against
/// the central difference of [`nac::Tenants::combination`]'s.
///
/// Slow (`docs/testing.md`, "Slow cases"): the plan with its five
/// combinations;
/// `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_combination_rhs_is_its_tangent() {
    if fast_tests() {
        return;
    }
    let Kept { shared, got } = shared(0);
    let name = &shared.reference.name;
    let [plus, minus, tangent] = got.tangent.as_ref().expect("the tangent");
    for (what, plus, minus, tangent) in [
        ("right-hand side", &plus.0, &minus.0, &tangent.0),
        ("motion matrix", &plus.1, &minus.1, &tangent.1),
    ] {
        let difference: Vec<f64> = (plus.iter().zip(minus))
            .map(|(p, m)| (p - m) / (2.0 * TANGENT_STEP))
            .collect();
        let missed = max_abs_diff(tangent, &difference);
        println!(
            "{name}: the {what}'s tangent off its central difference {missed:.2e} (max {:.2e})",
            max_abs(tangent)
        );
        assert!(
            max_abs(tangent) > 0.0 && missed <= TANGENT_BAR * max_abs(tangent),
            "{name}: the {what}'s tangent"
        );
    }
}

/// H₂CO SA-2: each ordered pair as a combination against the pair's
/// coupling, a random T against Σ T_MN d_MN, and a caller's D^X.
///
/// Slow (`docs/testing.md`, "Slow cases"): the plan with its five
/// combinations; `h8_ring_sc_folded_coupling_is_the_pieces_total` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_combination_is_the_pairs_couplings() {
    if fast_tests() {
        return;
    }
    check_combination(shared(0));
}

/// The skew H₂CO SA-3: as the SA-2's, T over three roots.
///
/// Slow: `h8_ring_sc_folded_coupling_is_the_pieces_total` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_sa3_combination_is_the_pairs_couplings() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check_combination(shared(1));
}
