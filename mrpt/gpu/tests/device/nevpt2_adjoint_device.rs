//! `fb_mrpt::nevpt2::adjoint` (tier 4): the functional E(h, B, c)'s
//! builders, `sc_energy` and `sc_adjoint` over a real `EriManager`, on
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), 3 core
//! and 17 virtual orbitals, at its converged orbitals with the correlated
//! core (orbitals 1 and 2) and the virtuals each mixed by a fixed random
//! rotation (`MIXED_SEEDS`, as `nevpt2_sc_adjoint_device.rs`'s), the
//! lowest core orbital left as it is. The functional takes the orbitals as
//! they are, so this is a point of it like any other, and off the
//! symmetric one no perturber's norm is rounding, which the
//! reverse pass's differences need. The run is a plan of two
//! steps, as `nevpt2_integrals_mo_blocks_device.rs`'s: one builds the
//! manager's B, and a probe carries B and h to the orbitals on the host
//! (B read back whole by `EriManager::b_whole`), solves the CASCI's
//! ground state there by `fb_ci`'s solver, and runs the builders, the
//! energy, its adjoint and the orbital source term all-electron and with
//! the lowest core orbital frozen.
//!
//! - **Each builder's output against the host's** from the same h_MO and
//!   B_MO by `docs/nevpt2_gradient.md`'s formulas (F^I's four blocks, ε
//!   at every core and virtual orbital, B_cc and B_vv's diagonal), within
//!   1e-12 of the output's largest element: the same sums in another
//!   order, `fock_device`'s bar. With the frozen orbital h1e, the
//!   `h1e_v_*` values and ε are the all-electron ones, `h1e_v_si` and
//!   `h1e_v_sir` the correlated core's columns.
//! - **The five blocks and h2e against `integrals::mo_blocks` and `h2e`**
//!   over the same orbitals (the frame's, past the frozen one), at the
//!   same bar.
//! - **dm1 and dm2, dm3's traces, against `fb_ci::rdm::rdm12`** of the
//!   same vector (γ, and Γ_pqrs + δ_qr γ_ps, `make_dm123`'s ⟨E_pq E_rs⟩),
//!   at the same bar: equal to rounding on an N-electron vector.
//! - **`sc_energy`'s class energies equal `sc::class_energies`** run on
//!   the builders' own inputs, every norm and energy and the total, within
//!   1e-12 hartree, all-electron and frozen.
//! - **`sc_adjoint`'s h̄, Λ and y against the five-point difference of
//!   `sc_energy`** along two random directions (`TAKEN`'s), each moving h
//!   by a symmetric `n_mo²` direction, every B_L by a symmetric one over
//!   every orbital, the frozen one's included, and the CI vector by a
//!   random one, unprojected: ⟨h̄, ḣ⟩ + ⟨Λ, Ḃ⟩ + y·ċ against the committed
//!   difference (`tests/data/nevpt2_adjoint_device_fd.json`, the generator
//!   below), ε rebuilt from (h, B, γ) at every point, within 1e-7 of the
//!   largest of the three terms, all-electron and frozen. The guard is the
//!   eight class energies at the undisplaced point, within 1e-11 hartree:
//!   the CI vector is the solver's at a 1e-12 residual in each process, and
//!   through y, of order 0.1, and the CASCI's gap that moves the energies
//!   by about 1e-12. The step and the bar: the bar is the difference's
//!   truncation `h⁴ E⁽⁵⁾ / 30` and its rounding `~ ε |E| / h`, both
//!   measured along these directions in the generator's doc, 2e-10 of the
//!   largest term at the step.
//!   `sc_adjoint`'s energies are `sc_energy`'s within 1e-12 hartree and its
//!   ε the builders' within 1e-12 of the largest.
//! - **In tiles against one**: `sc_adjoint` again under `with_tile_cap`,
//!   `rdm3_adjoint` in two tiles and its forward whole, and Λ symmetrized
//!   in batches of aux rows, against the whole vector's one tile: the class
//!   energies and h̄ within 1e-13 of their largest element, and y and Λ
//!   within 1e-13 of their term scales, upper bounds of the magnitudes each
//!   element sums, as tiling reorders those sums. And `orbital_source`
//!   under the cap, Λ read back in batches of its columns, its X within
//!   twice γ_K of the magnitudes its D sums of the whole read's
//!   (`source_bar`).
//! - **h̄ and every Λ_L symmetric exactly**: they are symmetrized last, so a
//!   reader of X sees no antisymmetric part the directions do not move.
//! - **`orbital_source`'s X against the five-point difference of
//!   `sc_energy` along the orbitals**, C → C (1 + θ) for a random θ over
//!   every block (`theta`), h = Cᵀ h_AO C and B = Cᵀ B_AO C rebuilt on the
//!   host from the moved C and the manager's B, c held: Σ θ_xy X_xy against
//!   the committed difference (`orbitals/frozen*`, the same generator and
//!   step), within 1e-7 of the larger of its two terms, ⟨θ, 2 h h̄⟩ and
//!   ⟨θ, 2 Cᵀ D⟩, all-electron and frozen; A is X − Xᵀ.
//! - **A's active block against the gauge identity**: an active rotation
//!   of C with c rotated to match leaves E unchanged, so
//!   `A_tu = ⟨y|E_tu|c⟩ − ⟨y|E_ut|c⟩` (`fb_ci::rdm::trans_rdm1(y, c)`),
//!   within 1e-9 of A's largest element: both sides are the same sums of
//!   exact adjoints, the identity exact in arithmetic.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use common::fd;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::rdm;
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::Solver as CiSolver;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::stencil::FIRST_5;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals::df_eri::{Bases, EriDims, EriManager, pair_columns};
use fb_mrpt::class::Batch;
use fb_mrpt::functional::{Functional, LambdaRead, orbital_source};
use fb_mrpt::integrals::{
    Counts, MoBlocks, TILE_BYTES, h2e, h2e_scratch, mo_blocks, mo_blocks_least, mo_blocks_scratch,
};
use fb_mrpt::nevpt2::adjoint::{builders, sc_adjoint, sc_energy};
use fb_mrpt::nevpt2::sc::{ClassEnergies, class_energies};
use fb_mrpt::nevpt2::sc_adjoint::{class_energies_adjoint, class_energies_adjoint_scratch};

use crate::common;

/// Every builder's output against its reference, of the largest element.
const BAR: f64 = 1e-12;
/// `sc_energy` against `class_energies` on the builders' inputs, hartree.
const SAME: f64 = 1e-12;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The frozen orbitals of each run.
const FROZEN: [usize; 2] = [0, 1];
/// The seeds of the correlated core's and the virtuals' rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The CASCI's relative residual and its iterations.
const CI_TOLERANCE: f64 = 1e-12;
const CI_ITERATIONS: usize = 200;
/// The active electrons of each spin.
const ELECTRONS: (usize, usize) = (2, 2);

const TEST: &str = "nevpt2_adjoint_device";
/// The step, the data's seed (none) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.90625e-6,
    seed: 0,
    directions: [34_321, 34_322],
};
/// ⟨adjoints, direction⟩ against the difference, relative to the largest
/// term.
const DIFFERENCE: f64 = 1e-7;
/// A's active block against the gauge identity, of A's largest element.
const GAUGE: f64 = 1e-9;
/// The class energies at the undisplaced point against the stored ones,
/// hartree.
const GUARD: f64 = 1e-11;
/// The tile cap of the tiled run: `rdm3`'s tile of all 36 determinants
/// at CAS(4,4), `2 n² + n⁴` doubles each, so the forward is the whole
/// run's operation for operation, and `rdm3_adjoint`, at `4 n² + 2 n⁴` a
/// determinant with the f3 bars, takes two tiles of 18: the tiled run's
/// differences are the adjoint's alone.
const TILE_CAP: usize = 36 * (2 * 16 + 256) * size_of::<f64>();
/// The tiled run against the whole one (`docs/nevpt2_gradient.md`, "The
/// bars"): of the largest element where no tiled sum reaches (the class
/// energies, h̄), else of the quantity's term scale (y, Λ), a depth
/// constant of about 900 times u = 2⁻⁵³.
const TILED: f64 = 1e-13;

/// A direction of (h, B, c): h symmetric `n_mo²`, each B_L symmetric over
/// its orbital pair in B_MO's `[p][q][Q]` layout, and the CI vector's.
struct Direction {
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

/// `seed`'s direction over `m` orbitals, `q` aux functions and `dim`
/// determinants.
fn direction(seed: u64, m: usize, q: usize, dim: usize) -> Direction {
    let h = fd::direction(seed * 100, m * m);
    let b = fd::direction(seed * 100 + 1, m * m * q);
    let h = (0..m * m)
        .map(|k| 0.5 * (h[k] + h[(k % m) * m + k / m]))
        .collect();
    let b = (0..m * m * q)
        .map(|k| {
            let (p, r, l) = (k / (m * q), (k / q) % m, k % q);
            0.5 * (b[k] + b[(r * m + p) * q + l])
        })
        .collect();
    Direction {
        h,
        b,
        c: fd::direction(seed * 100 + 2, dim),
    }
}

/// A reference's key: the frozen orbitals'.
fn key(frozen: usize) -> String {
    format!("energy/frozen{frozen}")
}

/// The orbitals' reference's key: the frozen orbitals'.
fn orbitals_key(frozen: usize) -> String {
    format!("orbitals/frozen{frozen}")
}

/// The direction θ of the orbitals, `n_mo²` column-major over every block,
/// `θ_xy` at `x + m y`: C → C (1 + θ) moves column y by `Σ_x θ_xy` column x.
fn theta(m: usize) -> Vec<f64> {
    fd::direction(TAKEN.directions[0] * 100 + 3, m * m)
}

/// `c` moved to `C (1 + x θ)`, `n_ao × m` column-major.
fn rotated(c: &[f64], n: usize, m: usize, theta: &[f64], x: f64) -> Vec<f64> {
    let mut out = c.to_vec();
    for y in 0..m {
        for xx in 0..m {
            let w = x * theta[xx + m * y];
            for mu in 0..n {
                out[mu + n * y] += w * c[mu + n * xx];
            }
        }
    }
    out
}

/// The eight class energies.
fn classes(e: &ClassEnergies) -> Vec<f64> {
    e.classes.iter().map(|c| c.energy).collect()
}

fn data() -> PathBuf {
    common::mcscf_data_dir()
}

/// The case's molecule, sizes, mixed orbitals (column-major, `n_ao ×
/// n_mo`) and AO core Hamiltonian.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Vec<f64>,
    h: Vec<f64>,
}

/// A random orthogonal `n × n` matrix, row-major: `seed`'s rows by
/// Gram–Schmidt.
fn rotation(seed: u64, n: usize) -> Vec<f64> {
    let mut u = fd::direction(seed, n * n);
    for i in 0..n {
        for j in 0..i {
            let dot: f64 = (0..n).map(|k| u[i * n + k] * u[j * n + k]).sum();
            for k in 0..n {
                u[i * n + k] -= dot * u[j * n + k];
            }
        }
        let norm = (0..n).map(|k| u[i * n + k].powi(2)).sum::<f64>().sqrt();
        for k in 0..n {
            u[i * n + k] /= norm;
        }
    }
    u
}

/// `c`'s columns `[p0, p0 + len)` replaced by `u` (row-major `len²`)
/// times them, column `p0 + i` taking `Σ_k u[i, k]` column `p0 + k`.
fn mix(c: &mut [f64], n: usize, p0: usize, u: &[f64], len: usize) {
    let old = c[n * p0..n * (p0 + len)].to_vec();
    for i in 0..len {
        for mu in 0..n {
            c[mu + n * (p0 + i)] = (0..len).map(|k| u[i * len + k] * old[mu + n * k]).sum();
        }
    }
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
    let npy = |file: &str| {
        fb_io::npy::read_npy(&data().join(file))
            .expect("a committed array")
            .data
    };
    let (n_mo, n_core, n_act) = (size("nmo"), size("ncore"), size("ncas"));
    let n_ao = size("nao");
    let mut c = npy(doc["points"]["converged"]["c"].as_str().expect("a file"));
    let n_virt = n_mo - n_core - n_act;
    mix(
        &mut c,
        n_ao,
        1,
        &rotation(MIXED_SEEDS[0], n_core - 1),
        n_core - 1,
    );
    let v0 = n_core + n_act;
    mix(&mut c, n_ao, v0, &rotation(MIXED_SEEDS[1], n_virt), n_virt);
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo,
        n_core,
        n_act,
        c,
        h: npy(doc["h"].as_str().expect("a file")),
    }
}

/// The functional with `frozen` core orbitals left out of the walk.
fn functional(dims: &EriDims, r: &Reference, frozen: usize) -> Functional {
    Functional {
        counts: Counts {
            aux: dims.n_aux,
            core: r.n_core - frozen,
            act: r.n_act,
            virt: r.n_mo - r.n_core - r.n_act,
        },
        frozen,
        electrons: ELECTRONS.0 + ELECTRONS.1,
        tile_bytes: TILE_BYTES,
    }
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
    lwork: usize,
    /// The stencil's step, when the probe takes its energies too.
    step: Option<f64>,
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

/// What one run of the builders read back, beside its references.
struct Got {
    frozen: usize,
    h1e: Vec<f64>,
    h2e: Vec<f64>,
    sr: Vec<f64>,
    si: Vec<f64>,
    sir: Vec<f64>,
    dm1: Vec<f64>,
    dm2: Vec<f64>,
    cc: Vec<f64>,
    vvd: Vec<f64>,
    epsilon: Vec<f64>,
    blocks: MoBlocks<Vec<f64>>,
    /// `integrals::mo_blocks` and `h2e` over the frame's orbitals.
    want_blocks: MoBlocks<Vec<f64>>,
    want_h2e: Vec<f64>,
    walked: ClassEnergies,
    energy: ClassEnergies,
}

/// What one run of `sc_adjoint` read back.
struct Adjoint {
    frozen: usize,
    energies: ClassEnergies,
    epsilon: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    /// `orbital_source`'s X and A, column-major.
    x: Vec<f64>,
    a: Vec<f64>,
    /// `⟨y|E_tu|c⟩`, `trans_rdm1`'s, `[t][u]`.
    transition: Vec<f64>,
    /// `orbital_source`'s X and A over Λ by its rows at each of
    /// [`lambda_splits`]', the first all on the host.
    by_rows: Vec<([usize; 2], Vec<f64>, Vec<f64>)>,
}

/// What `sc_adjoint` under [`TILE_CAP`] read back: the class energies,
/// h̄, Λ and y.
struct Tiled {
    /// y's term scale, an upper bound of `Σ |bar · term|` over any one
    /// element's products:
    /// `2 ‖c‖₁ (8 Σ|dm3̄| + 16 n² max|(tu|vw)| (Σ|f3cā| + Σ|f3ac̄|))`, each
    /// y_K being `Σ_K' (A_KK' + A_K'K) c_K'` over the
    /// bars' elements, with a coupling coefficient of three E_pq in the
    /// determinant basis at most 2³ (each a sum of two spin terms of ±1)
    /// and of four, f3's, at most 2⁴ beside an (tu|vw) summed over n².
    scale: f64,
    /// Λ's: `2 n² max|B_aa| · 16 ‖c‖₁² (Σ|f3cā| + Σ|f3ac̄|)`. (tu|vw)'s
    /// bar, the one tiled sum Λ takes, sums `f3̄_e ⟨c|E⁴|c⟩` over the f3
    /// bars' elements and every determinant pair, at most `16 ‖c‖₁² Σ|f3̄|`
    /// in magnitude; h2e's adjoint carries it onto `Λ_L,tu` against
    /// `B_L,vw` over the n² pairs vw, twice for the two halves of (tu|vw).
    lambda_scale: f64,
    /// dm1's run in the arrays at the offset the scale's reads assume.
    dm1: Vec<f64>,
    energies: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    /// `orbital_source`'s X over the whole run's h̄ and Λ under
    /// [`TILE_CAP`], Λ down in batches of three columns, and its bar
    /// against the whole run's X, element by element ([`source_bar`]).
    x: Vec<f64>,
    x_bar: Vec<f64>,
}

/// γ_k = k u / (1 − k u), u = 2⁻⁵³: the bound on a sum of k products'
/// rounding, of the sum of their magnitudes, in any order.
fn depth(k: usize) -> f64 {
    let ku = k as f64 * f64::EPSILON / 2.0;
    ku / (1.0 - ku)
}

/// X's bar, Λ read back in batches of its columns against whole, by
/// analysis. Each batch is `EriManager::lambda` over its columns l, whose
/// aux batches and gemm shapes follow the columns' count, so each element
/// of D = Σ_L B^L_AO C Λ_L takes its `n_aux n_ao + n_mo` products in
/// another order: within γ_K, K = n_aux n_ao + n_mo, of
/// `T_D = Σ_L |B^L_AO| |C| |Λ_L|` of the exact value, and the two D within
/// 2 γ_K T_D of each other. X = 2 Cᵀ D + 2 h h̄ then moves by at most
/// `2 |C|ᵀ (2 γ_K T_D)` through D and by its own gemm's rounding of the
/// moved D, `2 γ_{n_ao + 2} 2 |C|ᵀ T_D` between the two; h h̄ is the same
/// product of the same inputs. `b` is B's packed rows, `c` the orbitals
/// `n_ao × n_mo` and `lambda` Λ in B_MO's layout; X's bar is column-major.
fn source_bar(dims: &EriDims, basis: &BasisSet, b: &[f64], c: &[f64], lambda: &[f64]) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let m = c.len() / n;
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize);
    });
    let c: Vec<f64> = c.iter().map(|v| v.abs()).collect();
    let mut square = vec![0.0; n * n];
    let mut half = vec![0.0; n * m];
    let mut t_d = vec![0.0; n * m];
    for row in 0..q {
        for (&(mu, nu), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
            square[mu + n * nu] = x.abs();
            square[nu + n * mu] = x.abs();
        }
        for y in 0..m {
            for nu in 0..n {
                half[nu + n * y] = (0..m)
                    .map(|r| c[nu + n * r] * lambda[(y * m + r) * q + row].abs())
                    .sum();
            }
        }
        for y in 0..m {
            for mu in 0..n {
                t_d[mu + n * y] += (0..n)
                    .map(|nu| square[mu + n * nu] * half[nu + n * y])
                    .sum::<f64>();
            }
        }
    }
    let factor = 2.0 * (2.0 * depth(q * n + m) + 2.0 * depth(n + 2));
    let mut bar = vec![0.0; m * m];
    for y in 0..m {
        for x in 0..m {
            bar[x + m * y] = factor
                * (0..n)
                    .map(|mu| c[mu + n * x] * t_d[mu + n * y])
                    .sum::<f64>();
        }
    }
    bar
}

/// `sc_energy` at the undisplaced point and at `TAKEN`'s stencil, by
/// direction, at −2h, −h, h and 2h.
struct Stencil {
    frozen: usize,
    value: Vec<f64>,
    energies: Vec<[f64; 4]>,
    /// The same along θ of the orbitals, at h and B rebuilt from the
    /// moved C.
    orbitals: [f64; 4],
}

/// The probe's buffers on gpu0, and what it read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    a: DeviceBuf<f64>,
    transition: DeviceBuf<f64>,
    /// The displaced h_MO, B_MO and vector of the stencil.
    moved: (DeviceBuf<f64>, DeviceBuf<f64>, DeviceBuf<f64>),
    scratch: DeviceBuf<f64>,
    blocks: MoBlocks<DeviceBuf<f64>>,
    h2e: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    ci: Option<CiSolver>,
    /// `mo_blocks`' host end, in the step scratch.
    mo_host: Option<Span<f64>>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    /// The host's h_MO and B_MO, `[p][q]` and `[p][q][Q]`.
    host_h: Vec<f64>,
    host_b: Vec<f64>,
    /// rdm12's γ and Γ of the vector.
    rdm12: (Vec<f64>, Vec<f64>),
    got: Vec<Got>,
    adjoints: Vec<Adjoint>,
    /// `sc_adjoint` again under [`TILE_CAP`], by frozen count.
    tiled: Vec<Tiled>,
    stencils: Vec<Stencil>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The head `len` of `device` down through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

/// `host` up into the head of `device` through `staging`.
fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let end = staging.take().expect("the staging is home");
    *staging = Some(upload_at(held.gpu(0).stream(), host, device, 0, end)?);
    Ok(())
}

/// B over the orbitals `c` (`n_ao × m`) on the host from B's packed rows
/// `b`, `[p][q][Q]`.
fn host_b_mo(dims: &EriDims, basis: &BasisSet, b: &[f64], c: &[f64], m: usize) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize);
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
        for p in 0..m {
            for qq in 0..m {
                bmo[(p * m + qq) * q + row] =
                    (0..n).map(|mu| c[mu + n * p] * half[mu + n * qq]).sum();
            }
        }
    }
    bmo
}

/// `Cᵀ h C` over the orbitals `c` (`n_ao × m`), `[p][q]`.
fn host_h_mo(n: usize, r: &Reference, c: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..m {
            out[p * m + qq] = (0..n)
                .map(|mu| {
                    c[mu + n * p]
                        * (0..n)
                            .map(|nu| r.h[mu + n * nu] * c[nu + n * qq])
                            .sum::<f64>()
                })
                .sum();
        }
    }
    out
}

/// The host's integrals over every orbital, `n_core` the whole core.
struct Host<'a> {
    h: &'a [f64],
    b: &'a [f64],
    m: usize,
    q: usize,
    n_core: usize,
}

impl Host<'_> {
    fn b(&self, p: usize, r: usize, l: usize) -> f64 {
        self.b[(p * self.m + r) * self.q + l]
    }

    /// `(pq|rs)`.
    fn eri(&self, p: usize, qq: usize, r: usize, s: usize) -> f64 {
        (0..self.q)
            .map(|l| self.b(p, qq, l) * self.b(r, s, l))
            .sum()
    }

    /// F^I_pq over the whole core.
    fn fock(&self, p: usize, qq: usize) -> f64 {
        self.h[p * self.m + qq]
            + (0..self.n_core)
                .map(|j| 2.0 * self.eri(p, qq, j, j) - self.eri(p, j, j, qq))
                .sum::<f64>()
    }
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

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) =
            mo_blocks_least(&s.dims, &functional(&s.dims, &s.reference, 0).counts);
        let m = s.reference.n_mo;
        let (ld, lp) = EriManager::lambda_least(&s.dims, (m, m));
        on.bytes(EriS, device.max(ld), pinned.max(lp));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let dim = s.dim();
        let all = functional(&s.dims, r, 0);
        let lens = all.counts.lens();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let lwork = |order| match order <= dim {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        };
        let ci = CiSolver::new(
            &mut device,
            &mut pinned,
            &sizing,
            (&s.alpha, &s.beta),
            1,
            lwork,
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let mo_host = pinned.span(mo_blocks_scratch(&all.counts).1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let mut need = (mo_blocks_scratch(&all.counts).0.max(h2e_scratch(a)), 0);
        let mut arrays = 0;
        for frozen in FROZEN {
            let f = functional(&s.dims, r, frozen);
            let (d, p) = f.sc_energy_scratch(dim, Batch::Width(0))?;
            let (ad, ap) = f.adjoint_scratch(dim)?;
            let (wd, wp) = class_energies_adjoint_scratch(&f.counts, Batch::Width(0))?;
            let (sd, sp) = f.source_scratch(n);
            need = (
                need.0.max(d).max(ad).max(wd).max(sd),
                need.1.max(p).max(ap).max(wp).max(sp),
            );
            arrays = arrays.max(f.arrays_len());
        }
        let staging = [n * m, m * m * q, sizing.staging_len(), a.pow(4), need.1]
            .into_iter()
            .max()
            .unwrap_or(0);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            c: dev(n * m),
            h_mo: dev(m * m),
            b_mo: dev(m * m * q),
            vector: dev(dim),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            arrays: dev(arrays),
            bars: dev(arrays),
            h_bar: dev(m * m),
            lambda: dev(m * m * q),
            y: dev(dim),
            x: dev(m * m),
            a: dev(m * m),
            transition: dev(a * a),
            moved: (dev(m * m), dev(m * m * q), dev(dim)),
            scratch: dev(need.0),
            blocks: MoBlocks {
                aa: dev(lens.aa),
                ca: dev(lens.ca),
                va: dev(lens.va),
                cv: dev(lens.cv),
                vc: dev(lens.vc),
            },
            h2e: dev(a.pow(4)),
            tables: Some(tables),
            ci: Some(ci),
            mo_host: Some(mo_host),
            staging: Some(budget.pinned(0, staging)),
            strings: Some(budget.pinned(0, strings)),
            host_h: Vec::new(),
            host_b: Vec::new(),
            rdm12: (Vec::new(), Vec::new()),
            got: Vec::new(),
            adjoints: Vec::new(),
            tiled: Vec::new(),
            stencils: Vec::new(),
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
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let dim = s.dim();
        let manager = &view.read(EriS).manager;
        let mut t = out
            .tables
            .take()
            .expect("laid out once")
            .carve(lease, (&s.alpha, &s.beta));
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);

        // The integrals at the orbitals, on the host and up.
        let (b_rows, _) = manager.b_whole()?;
        out.host_b = host_b_mo(&s.dims, &s.basis, &b_rows, &r.c, m);
        out.host_h = host_h_mo(n, r, &r.c, m);
        upload(held, &r.c, &mut out.c, &mut out.staging)?;
        upload(held, &out.host_h, &mut out.h_mo, &mut out.staging)?;
        upload(held, &out.host_b, &mut out.b_mo, &mut out.staging)?;

        // The CASCI's ground state: H over the active space from the
        // host's integrals, the whole core's mean field in h_eff.
        let host = Host {
            h: &out.host_h,
            b: &out.host_b,
            m,
            q,
            n_core: r.n_core,
        };
        let a0 = r.n_core;
        let h_eff: Vec<f64> = (0..a * a)
            .map(|k| host.fock(a0 + k / a, a0 + k % a))
            .collect();
        let eri: Vec<f64> = (0..a.pow(4))
            .map(|k| {
                let (t, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
                host.eri(a0 + t, a0 + u, a0 + v, a0 + w)
            })
            .collect();
        let staging = out.staging.take().expect("the staging is home");
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), 0.0, &h_eff, &eri, staging)?
            .sync()?;
        out.staging = Some(staging);
        let mut mo_host = Some(lease.pinned(0, out.mo_host.take().expect("carved once")));
        let mut solving = out.ci.take().expect("laid out once").carve(lease);
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut out.vector, 0, dim),
        )?;
        println!(
            "the CASCI's ground state: {:.12} (E_core aside), ⟨S²⟩ {:.1e}, {} iterations",
            roots.energies[0], roots.spin_squares[0], roots.iterations
        );
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &[1.0],
            &part(&out.vector, 0, dim),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        out.rdm12 = (
            download(held, &out.gamma, a * a, &mut out.staging)?,
            download(held, &out.gamma2, a.pow(4), &mut out.staging)?,
        );

        for frozen in FROZEN {
            let f = functional(&s.dims, r, frozen);
            let (c, lens) = (f.counts, f.counts.lens());
            let vector = part(&out.vector, 0, dim);
            let integrals = (part(&out.h_mo, 0, m * m), part(&out.b_mo, 0, m * m * q));
            let sets = (&t.sets.0, &t.sets.1);
            let gpu = held.gpu(0);
            let mut arrays = part_mut(&mut out.arrays, 0, f.arrays_len());
            gpu.stream().fill(&mut arrays, 0xFF)?;
            let built = builders(
                gpu,
                &f,
                integrals,
                sets,
                (&vector, Parity::None),
                &mut arrays,
                &mut out.staging,
                &mut out.scratch,
            )?;
            let inputs = built.inputs();
            let blocks = built.blocks();
            let mut read = |p: Part<'_, f64>| -> Result<Vec<f64>> {
                let end = out.staging.take().expect("the staging is home");
                let end = gpu.stream().download(end, &p)?.sync()?;
                let got = end[..p.len()].to_vec();
                out.staging = Some(end);
                Ok(got)
            };
            let got_h1e = read(inputs.h1e)?;
            let got_h2e = read(inputs.h2e)?;
            let got_sr = read(inputs.h1e_v_sr)?;
            let got_si = read(inputs.h1e_v_si)?;
            let got_sir = read(inputs.h1e_v_sir)?;
            let got_dm1 = read(inputs.dm1)?;
            let got_dm2 = read(inputs.dm2)?;
            let got_cc = read(built.b_cc())?;
            let got_vvd = read(built.b_vv_diagonal())?;
            let got_blocks = MoBlocks {
                aa: read(blocks.aa)?,
                ca: read(blocks.ca)?,
                va: read(blocks.va)?,
                cv: read(blocks.cv)?,
                vc: read(blocks.vc)?,
            };
            let epsilon = built.epsilon().to_vec();
            let walked = class_energies(
                gpu,
                &c,
                &blocks,
                &inputs,
                Batch::Width(0),
                &mut out.staging,
                &mut out.scratch,
            )?;
            drop(built);
            let energy = sc_energy(
                gpu,
                &f,
                integrals,
                sets,
                (&vector, Parity::None),
                Batch::Width(0),
                &mut arrays,
                &mut out.staging,
                &mut out.scratch,
            )?;

            // The references over the frame's orbitals.
            let b = &mut out.blocks;
            let mut into = MoBlocks {
                aa: part_mut(&mut b.aa, 0, lens.aa),
                ca: part_mut(&mut b.ca, 0, lens.ca),
                va: part_mut(&mut b.va, 0, lens.va),
                cv: part_mut(&mut b.cv, 0, lens.cv),
                vc: part_mut(&mut b.vc, 0, lens.vc),
            };
            mo_blocks(
                manager,
                (&s.dims, &s.basis),
                held,
                part(&out.c, n * frozen, n * (m - frozen)),
                &c,
                &mut mo_host,
                &mut out.scratch,
                &mut into,
            )?;
            h2e(held.gpu(0), &c, &into, &mut out.h2e, &mut out.scratch)?;
            let want_blocks = MoBlocks {
                aa: download(held, &into.aa, lens.aa, &mut out.staging)?,
                ca: download(held, &into.ca, lens.ca, &mut out.staging)?,
                va: download(held, &into.va, lens.va, &mut out.staging)?,
                cv: download(held, &into.cv, lens.cv, &mut out.staging)?,
                vc: download(held, &into.vc, lens.vc, &mut out.staging)?,
            };
            let want_h2e = download(held, &out.h2e, a.pow(4), &mut out.staging)?;
            out.got.push(Got {
                frozen,
                h1e: got_h1e,
                h2e: got_h2e,
                sr: got_sr,
                si: got_si,
                sir: got_sir,
                dm1: got_dm1,
                dm2: got_dm2,
                cc: got_cc,
                vvd: got_vvd,
                epsilon,
                blocks: got_blocks,
                want_blocks,
                want_h2e,
                walked,
                energy,
            });
        }

        // The adjoint, and under the generator the stencil's energies.
        let (m2, bq) = (m * m, m * m * q);
        let host_c = download(held, &out.vector, dim, &mut out.staging)?;
        for frozen in FROZEN {
            let f = functional(&s.dims, r, frozen);
            let counts = f.counts;
            let len = f.arrays_len();
            let sets = (&t.sets.0, &t.sets.1);
            let gpu = held.gpu(0);
            let (energies, epsilon) = sc_adjoint(
                gpu,
                &f,
                (part(&out.h_mo, 0, m2), part(&out.b_mo, 0, bq)),
                sets,
                (&part(&out.vector, 0, dim), Parity::None),
                |built, bars, lambda, host, scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        &built.blocks(),
                        &built.inputs(),
                        Batch::Width(0),
                        bars,
                        lambda,
                        host,
                        scratch,
                    )
                },
                (
                    &mut part_mut(&mut out.arrays, 0, len),
                    &mut part_mut(&mut out.bars, 0, len),
                ),
                (
                    &mut part_mut(&mut out.h_bar, 0, m2),
                    &mut part_mut(&mut out.lambda, 0, bq),
                    &mut part_mut(&mut out.y, 0, dim),
                ),
                &mut out.staging,
                &mut out.scratch,
            )?;
            // y's term scale ([`Tiled::scale`]) from the bars rdm3_adjoint
            // read, dm3's, f3ca's and f3ac's after the traces', and
            // (tu|vw), at their runs in the arrays' layout; dm1's run read
            // too, to hold the offsets to the builders' γ.
            let (a4, a6) = (a.pow(4), a.pow(6));
            let (cw, v) = (f.frozen + counts.core, counts.virt);
            let blocks = q * (a * a + cw * a + v * a + cw * v + v * counts.core + cw * cw + cw + v);
            let at_dm3 = blocks + a * a + cw * cw + 2 * a4;
            let bars = download(
                held,
                &part(&out.bars, at_dm3, 3 * a6),
                3 * a6,
                &mut out.staging,
            )?;
            let eri = download(
                held,
                &part(&out.arrays, at_dm3 - a4, a4),
                a4,
                &mut out.staging,
            )?;
            let at_dm1 = at_dm3 + 3 * a6 + a4;
            let dm1_run = download(
                held,
                &part(&out.arrays, at_dm1, a * a),
                a * a,
                &mut out.staging,
            )?;
            let b_aa = download(
                held,
                &part(&out.arrays, 0, a * a * q),
                a * a * q,
                &mut out.staging,
            )?;
            let sum = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
            let max = |x: &[f64]| x.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            let c_one = sum(&host_c);
            let n2 = (a * a) as f64;
            let scale =
                2.0 * c_one * (8.0 * sum(&bars[..a6]) + 16.0 * n2 * max(&eri) * sum(&bars[a6..]));
            let lambda_scale = 2.0 * n2 * max(&b_aa) * 16.0 * c_one * c_one * sum(&bars[a6..]);
            orbital_source(
                manager,
                (&s.dims, &s.basis),
                held,
                &f,
                part(&out.c, 0, n * m),
                (
                    part(&out.h_mo, 0, m2),
                    part(&out.h_bar, 0, m2),
                    part(&out.lambda, 0, bq),
                ),
                (
                    &mut part_mut(&mut out.x, 0, m2),
                    &mut part_mut(&mut out.a, 0, m2),
                ),
                &mut out.staging,
                &mut out.scratch,
            )?;
            rdm::trans_rdm1(
                held.gpu(0),
                sets,
                CiLayout::Full,
                &part(&out.y, 0, dim),
                &part(&out.vector, 0, dim),
                &mut part_mut(&mut out.transition, 0, a * a),
                &mut out.rdm_scratch,
            )?;
            out.adjoints.push(Adjoint {
                frozen,
                energies,
                epsilon,
                h_bar: download(held, &out.h_bar, m2, &mut out.staging)?,
                lambda: download(held, &out.lambda, bq, &mut out.staging)?,
                y: download(held, &out.y, dim, &mut out.staging)?,
                x: download(held, &out.x, m2, &mut out.staging)?,
                a: download(held, &out.a, m2, &mut out.staging)?,
                transition: download(held, &out.transition, a * a, &mut out.staging)?,
                by_rows: Vec::new(),
            });
            // The orbital source over Λ by its rows: its leading rows Λ's
            // own on gpu0, the rest the host's read back.
            let host_lambda = out.adjoints.last().expect("pushed").lambda.clone();
            let mut by_rows = Vec::new();
            for [k1, k2] in lambda_splits(f.frozen + counts.core, m) {
                let row = q * m;
                let pieces = [
                    (k1 > 0).then(|| part(&out.lambda, 0, k1 * row)),
                    (k2 > 0).then(|| part(&out.lambda, k1 * row, k2 * row)),
                ];
                orbital_source(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    &f,
                    part(&out.c, 0, n * m),
                    (
                        part(&out.h_mo, 0, m2),
                        part(&out.h_bar, 0, m2),
                        LambdaRead::Rows(pieces, &host_lambda),
                    ),
                    (
                        &mut part_mut(&mut out.x, 0, m2),
                        &mut part_mut(&mut out.a, 0, m2),
                    ),
                    &mut out.staging,
                    &mut out.scratch,
                )?;
                by_rows.push((
                    [k1, k2],
                    download(held, &out.x, m2, &mut out.staging)?,
                    download(held, &out.a, m2, &mut out.staging)?,
                ));
            }
            out.adjoints.last_mut().expect("pushed").by_rows = by_rows;
            // The orbital source again over the same h̄ and Λ, Λ down in
            // batches of its columns under the cap, and X's bar.
            {
                let f = Functional {
                    tile_bytes: TILE_CAP,
                    ..f
                };
                orbital_source(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    &f,
                    part(&out.c, 0, n * m),
                    (
                        part(&out.h_mo, 0, m2),
                        part(&out.h_bar, 0, m2),
                        part(&out.lambda, 0, bq),
                    ),
                    (
                        &mut part_mut(&mut out.x, 0, m2),
                        &mut part_mut(&mut out.a, 0, m2),
                    ),
                    &mut out.staging,
                    &mut out.scratch,
                )
            }?;
            let x_batched = download(held, &out.x, m2, &mut out.staging)?;
            let whole_lambda = &out.adjoints.last().expect("pushed").lambda;
            let x_bar = source_bar(&s.dims, &s.basis, &b_rows, &r.c, whole_lambda);
            // Again under a cap of seven determinants' adjoint tile.
            let gpu = held.gpu(0);
            let (energies, _) = {
                let f = Functional {
                    tile_bytes: TILE_CAP,
                    ..f
                };
                sc_adjoint(
                    gpu,
                    &f,
                    (part(&out.h_mo, 0, m2), part(&out.b_mo, 0, bq)),
                    sets,
                    (&part(&out.vector, 0, dim), Parity::None),
                    |built, bars, lambda, host, scratch| {
                        class_energies_adjoint(
                            gpu,
                            &counts,
                            &built.blocks(),
                            &built.inputs(),
                            Batch::Width(0),
                            bars,
                            lambda,
                            host,
                            scratch,
                        )
                    },
                    (
                        &mut part_mut(&mut out.arrays, 0, len),
                        &mut part_mut(&mut out.bars, 0, len),
                    ),
                    (
                        &mut part_mut(&mut out.h_bar, 0, m2),
                        &mut part_mut(&mut out.lambda, 0, bq),
                        &mut part_mut(&mut out.y, 0, dim),
                    ),
                    &mut out.staging,
                    &mut out.scratch,
                )
            }?;
            out.tiled.push(Tiled {
                x: x_batched,
                x_bar,
                scale,
                lambda_scale,
                dm1: dm1_run,
                energies: classes(&energies),
                h_bar: download(held, &out.h_bar, m2, &mut out.staging)?,
                lambda: download(held, &out.lambda, bq, &mut out.staging)?,
                y: download(held, &out.y, dim, &mut out.staging)?,
            });
            let Some(step) = s.step else {
                continue;
            };
            // At a direction of (h, B, c), or at the integrals of moved
            // orbitals, `(h_MO, B_MO)`, with c held.
            let mut at = |held: &mut Held<'_>,
                          d: Option<(&Direction, f64)>,
                          integrals: Option<(&[f64], &[f64])>|
             -> Result<Vec<f64>> {
                let moved = |base: &[f64], by: Option<&[f64]>, x: f64| -> Vec<f64> {
                    match by {
                        None => base.to_vec(),
                        Some(by) => base.iter().zip(by).map(|(v, w)| v + x * w).collect(),
                    }
                };
                let x = d.map_or(0.0, |d| d.1);
                let (h, b) = match integrals {
                    Some((h, b)) => (h.to_vec(), b.to_vec()),
                    None => (
                        moved(&out.host_h, d.map(|d| &d.0.h[..]), x),
                        moved(&out.host_b, d.map(|d| &d.0.b[..]), x),
                    ),
                };
                let (mh, mb, mc) = &mut out.moved;
                upload(held, &h, mh, &mut out.staging)?;
                upload(held, &b, mb, &mut out.staging)?;
                upload(
                    held,
                    &moved(&host_c, d.map(|d| &d.0.c[..]), x),
                    mc,
                    &mut out.staging,
                )?;
                let e = sc_energy(
                    held.gpu(0),
                    &f,
                    (part(&*mh, 0, m2), part(&*mb, 0, bq)),
                    sets,
                    (&part(&*mc, 0, dim), Parity::None),
                    Batch::Width(0),
                    &mut part_mut(&mut out.arrays, 0, len),
                    &mut out.staging,
                    &mut out.scratch,
                )?;
                Ok(classes(&e))
            };
            let value = at(held, None, None)?;
            let mut energies = Vec::new();
            for &seed in &TAKEN.directions {
                let d = direction(seed, m, q, dim);
                let mut e = [0.0; 4];
                for (slot, x) in e.iter_mut().zip([-2.0, -1.0, 1.0, 2.0]) {
                    *slot = at(held, Some((&d, x * step)), None)?.iter().sum();
                }
                energies.push(e);
            }
            let th = theta(m);
            let mut orbitals = [0.0; 4];
            for (slot, x) in orbitals.iter_mut().zip([-2.0, -1.0, 1.0, 2.0]) {
                let c = rotated(&r.c, n, m, &th, x * step);
                let (h, b) = (
                    host_h_mo(n, r, &c, m),
                    host_b_mo(&s.dims, &s.basis, &b_rows, &c, m),
                );
                *slot = at(held, None, Some((&h, &b)))?.iter().sum();
            }
            out.stencils.push(Stencil {
                frozen,
                value,
                energies,
                orbitals,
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan on gpu0, budgeted and run; with a `step`, the stencil's
/// energies at it too.
fn run(step: Option<f64>) -> Plan<Run> {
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
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let alpha = StringSet::new(reference.n_act, ELECTRONS.0).unwrap();
    let beta = StringSet::new(reference.n_act, ELECTRONS.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let dim = alpha.count() * beta.count();
        fb_core_gpu::device::syevd_lwork(std::iter::once(dim), |k| gpu.syevd_lwork(k)).unwrap()
    };
    let devices = [0];
    let bus = Arc::new(Run {
        ledger: fb_core_gpu::testing::ledger(&devices).unwrap(),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            reference,
            alpha,
            beta,
            lwork,
            step,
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

/// `got` against `want` within [`BAR`] of `want`'s largest element.
fn close(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}'s length");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "every element of {what} is written"
    );
    let of = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let off = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    println!("{what}: max off {off:.2e} of {of:.3e}");
    assert!(of > 1e-3, "{what} is not empty");
    assert!(off <= BAR * of, "{what}: {off:e} of {of:e}");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one plan's builders and energies against the one host reference"
)]
fn the_builders_are_the_hosts_and_sc_energy_is_class_energies_with_and_without_a_frozen_core() {
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let (m, a, q) = (r.n_mo, r.n_act, s.dims.n_aux);
    let (a0, v0, nv) = (r.n_core, r.n_core + r.n_act, r.n_mo - r.n_core - r.n_act);
    let host = Host {
        h: &probe.host_h,
        b: &probe.host_b,
        m,
        q,
        n_core: r.n_core,
    };
    let (gamma, gamma2) = &probe.rdm12;
    let g: Vec<f64> = (0..q)
        .map(|l| {
            (0..a * a)
                .map(|k| gamma[k] * host.b(a0 + k / a, a0 + k % a, l))
                .sum()
        })
        .collect();
    // ε over every orbital, 0 on the active.
    let epsilon: Vec<f64> = (0..m)
        .map(|p| {
            if (a0..v0).contains(&p) {
                return 0.0;
            }
            let coulomb: f64 = (0..q).map(|l| host.b(p, p, l) * g[l]).sum();
            let exchange: f64 = (0..a * a)
                .map(|k| gamma[k] * host.eri(p, a0 + k / a, a0 + k % a, p))
                .sum();
            host.fock(p, p) + coulomb - 0.5 * exchange
        })
        .collect();
    let dm2: Vec<f64> = (0..a.pow(4))
        .map(|k| {
            let (p, qq, rr, ss) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
            gamma2[k] + f64::from(u8::from(qq == rr)) * gamma[p * a + ss]
        })
        .collect();
    let cc: Vec<f64> = (0..r.n_core * r.n_core * q)
        .map(|k| host.b(k / (r.n_core * q), (k / q) % r.n_core, k % q))
        .collect();
    let vvd: Vec<f64> = (0..nv * q)
        .map(|k| host.b(v0 + k / q, v0 + k / q, k % q))
        .collect();
    for got in &probe.got {
        let fr = got.frozen;
        let nc = r.n_core - fr;
        let at = |name: &str| format!("frozen {fr}: {name}");
        let h1e: Vec<f64> = (0..a * a)
            .map(|k| host.fock(a0 + k / a, a0 + k % a))
            .collect();
        let sr: Vec<f64> = (0..nv * a)
            .map(|k| {
                let (x, t) = (v0 + k / a, a0 + k % a);
                host.fock(x, t) - (0..a).map(|u| host.eri(x, a0 + u, a0 + u, t)).sum::<f64>()
            })
            .collect();
        let si: Vec<f64> = (0..a * nc)
            .map(|k| host.fock(a0 + k / nc, fr + k % nc))
            .collect();
        let sir: Vec<f64> = (0..nv * nc)
            .map(|k| host.fock(v0 + k / nc, fr + k % nc))
            .collect();
        close(&at("h1e"), &got.h1e, &h1e);
        close(&at("h1e_v_sr"), &got.sr, &sr);
        close(&at("h1e_v_si"), &got.si, &si);
        close(&at("h1e_v_sir"), &got.sir, &sir);
        close(&at("ε"), &got.epsilon, &epsilon);
        close(&at("B_cc"), &got.cc, &cc);
        close(&at("B_vv's diagonal"), &got.vvd, &vvd);
        close(&at("dm1"), &got.dm1, gamma);
        close(&at("dm2"), &got.dm2, &dm2);
        close(&at("h2e"), &got.h2e, &got.want_h2e);
        let (w, b) = (&got.want_blocks, &got.blocks);
        close(&at("B_aa"), &b.aa, &w.aa);
        close(&at("B_ca"), &b.ca, &w.ca);
        close(&at("B_va"), &b.va, &w.va);
        close(&at("B_cv"), &b.cv, &w.cv);
        close(&at("B_vc"), &b.vc, &w.vc);
        let (walked, energy) = (&got.walked, &got.energy);
        println!(
            "frozen {fr}: E_SC {:.12}, sc_energy off class_energies by {:.1e}",
            energy.total,
            (energy.total - walked.total).abs()
        );
        assert!(
            energy.total.is_finite() && energy.total < 0.0,
            "{}",
            at("a correlation energy")
        );
        assert!(
            (energy.total - walked.total).abs() <= SAME,
            "{}",
            at("the total")
        );
        for (k, (e, w)) in energy.classes.iter().zip(&walked.classes).enumerate() {
            assert!(
                (e.norm - w.norm).abs() <= SAME,
                "{}",
                at(&format!("class {k}'s norm"))
            );
            assert!(
                (e.energy - w.energy).abs() <= SAME,
                "{}",
                at(&format!("class {k}'s energy"))
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_adjoints_match_the_difference_of_sc_energy_with_and_without_a_frozen_core() {
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let (m, q, dim) = (r.n_mo, s.dims.n_aux, s.dim());
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    assert_eq!(probe.adjoints.len(), FROZEN.len());
    for (adj, got) in probe.adjoints.iter().zip(&probe.got) {
        let fr = adj.frozen;
        let reference = fd::read(TEST, &TAKEN, &key(fr));
        let moved = fd::guard(TEST, &reference, &classes(&adj.energies), GUARD);
        println!("frozen {fr}: the class energies moved by {moved:.1e} since the reference");

        // The returned energies and ε are the forward's.
        for (k, (e, w)) in adj
            .energies
            .classes
            .iter()
            .zip(&got.energy.classes)
            .enumerate()
        {
            assert!(
                (e.energy - w.energy).abs() <= SAME,
                "frozen {fr}: class {k}'s energy is not sc_energy's"
            );
        }
        close(
            &format!("frozen {fr}: sc_adjoint's ε"),
            &adj.epsilon,
            &got.epsilon,
        );

        // h̄ and every Λ_L symmetric exactly.
        for p in 0..m {
            for x in 0..p {
                assert_eq!(
                    adj.h_bar[p * m + x].to_bits(),
                    adj.h_bar[x * m + p].to_bits(),
                    "frozen {fr}: h̄ at ({p}, {x})"
                );
                for l in 0..q {
                    assert_eq!(
                        adj.lambda[(p * m + x) * q + l].to_bits(),
                        adj.lambda[(x * m + p) * q + l].to_bits(),
                        "frozen {fr}: Λ_{l} at ({p}, {x})"
                    );
                }
            }
        }

        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let d = direction(seed, m, q, dim);
            let terms = [
                dot(&adj.h_bar, &d.h),
                dot(&adj.lambda, &d.b),
                dot(&adj.y, &d.c),
            ];
            let sum: f64 = terms.iter().sum();
            let largest = terms.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
            let diff = reference.difference[u][0];
            let off = (sum - diff).abs();
            println!(
                "frozen {fr} direction {u}: ⟨h̄, ḣ⟩ {:.6e}, ⟨Λ, Ḃ⟩ {:.6e}, y·ċ {:.6e}; sum \
                 {sum:.12e}, difference {diff:.12e}, off {off:.1e} of the largest term \
                 {largest:.1e}",
                terms[0], terms[1], terms[2]
            );
            assert!(largest > 0.0, "frozen {fr}: no adjoint");
            assert!(
                off <= DIFFERENCE * largest,
                "frozen {fr} along direction {u}: {off:e} off the difference, past \
                 {DIFFERENCE:e} of {largest:e}"
            );
        }
    }
}

/// `sc_adjoint` with `rdm3_adjoint` in two tiles under [`TILE_CAP`] (its
/// forward in one, the whole run's), against the whole vector's one tile:
/// the class energies and h̄, which no tiled sum reaches, within [`TILED`]
/// of their largest element; y and Λ within [`TILED`] of their term scales
/// ([`Tiled::scale`], [`Tiled::lambda_scale`]), as tiling changes the
/// gemms' shapes and so each element's order of summation, whose rounding
/// is a depth constant times u = 2⁻⁵³ times the sum of the products'
/// magnitudes; all-electron and frozen. Under the cap Λ's symmetrization
/// runs in batches of eighteen aux rows too, the same two products an
/// element, and `orbital_source` over the whole run's h̄ and Λ reads Λ
/// down three columns at a time: X within [`source_bar`]'s bar of the
/// whole run's, element by element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_adjoint_in_several_tiles_is_the_one_tiles_with_and_without_a_frozen_core() {
    let plan = run(None);
    let probe = plan.output(Probe);
    let dim = plan.bus().shared.dim();
    assert_eq!(
        dim, 36,
        "CAS(4,4)'s determinants: the adjoint's two tiles of 18"
    );
    assert_eq!(probe.tiled.len(), probe.adjoints.len());
    let same = |what: &str, got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len(), "{what}'s length");
        let of = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let off = got
            .iter()
            .zip(want)
            .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!("{what}: tiled off whole by {off:.2e} of {of:.3e}");
        assert!(of > 0.0 && off <= TILED * of, "{what}: {off:e} of {of:e}");
    };
    for (tiled, whole) in probe.tiled.iter().zip(&probe.adjoints) {
        let fr = whole.frozen;
        same(
            &format!("frozen {fr}: the class energies"),
            &tiled.energies,
            &classes(&whole.energies),
        );
        same(&format!("frozen {fr}: h̄"), &tiled.h_bar, &whole.h_bar);
        let off = tiled
            .lambda
            .iter()
            .zip(&whole.lambda)
            .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!(
            "frozen {fr}: Λ: tiled off whole by {off:.2e}, {:.2e} of its term scale {:.3e}",
            off / tiled.lambda_scale,
            tiled.lambda_scale
        );
        assert!(
            tiled.lambda.len() == whole.lambda.len() && off <= TILED * tiled.lambda_scale,
            "frozen {fr}: Λ: {off:e} of the term scale {:e}",
            tiled.lambda_scale
        );
        close(
            &format!("frozen {fr}: dm1 at the scale's offsets"),
            &tiled.dm1,
            &probe.got.iter().find(|g| g.frozen == fr).unwrap().dm1,
        );
        let off = tiled
            .y
            .iter()
            .zip(&whole.y)
            .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!(
            "frozen {fr}: y: tiled off whole by {off:.2e}, {:.2e} of its term scale {:.3e}",
            off / tiled.scale,
            tiled.scale
        );
        assert!(
            tiled.y.len() == whole.y.len() && off <= TILED * tiled.scale,
            "frozen {fr}: y: {off:e} of the term scale {:e}",
            tiled.scale
        );
        assert_eq!(tiled.x.len(), whole.x.len());
        let mut worst = 0.0_f64;
        for (k, ((g, w), b)) in tiled.x.iter().zip(&whole.x).zip(&tiled.x_bar).enumerate() {
            let off = (g - w).abs();
            assert!(
                off <= *b,
                "frozen {fr}: X at {k}: batched off by {off:e}, past {b:e}"
            );
            if *b > 0.0 {
                worst = worst.max(off / b);
            }
        }
        println!("frozen {fr}: X in column batches: worst element at {worst:.1e} of its bar");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_orbital_source_matches_the_difference_along_the_orbitals_with_and_without_a_frozen_core() {
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let m = r.n_mo;
    let th = theta(m);
    assert_eq!(probe.adjoints.len(), FROZEN.len());
    for adj in &probe.adjoints {
        let fr = adj.frozen;
        let reference = fd::read(TEST, &TAKEN, &orbitals_key(fr));
        let moved = fd::guard(TEST, &reference, &classes(&adj.energies), GUARD);
        println!("frozen {fr}: the class energies moved by {moved:.1e} since the reference");
        // X's h part, 2 h h̄, column-major, from the host's h and h̄.
        let x_h: Vec<f64> = (0..m * m)
            .map(|k| {
                let (x, y) = (k % m, k / m);
                2.0 * (0..m)
                    .map(|z| probe.host_h[x * m + z] * adj.h_bar[z * m + y])
                    .sum::<f64>()
            })
            .collect();
        let along_h: f64 = th.iter().zip(&x_h).map(|(t, x)| t * x).sum();
        let along: f64 = th.iter().zip(&adj.x).map(|(t, x)| t * x).sum();
        let terms = [along_h, along - along_h];
        let largest = terms.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let diff = reference.difference[0][0];
        let off = (along - diff).abs();
        println!(
            "frozen {fr}: ⟨θ, 2 h h̄⟩ {:.6e}, ⟨θ, 2 Cᵀ D⟩ {:.6e}; sum {along:.12e}, difference \
             {diff:.12e}, off {off:.1e} of the largest term {largest:.1e}",
            terms[0], terms[1]
        );
        assert!(largest > 0.0, "frozen {fr}: no source term");
        assert!(
            off <= DIFFERENCE * largest,
            "frozen {fr} along θ: {off:e} off the difference, past {DIFFERENCE:e} of {largest:e}"
        );
        // A is X − Xᵀ.
        for k in 0..m * m {
            let (x, y) = (k % m, k / m);
            assert_eq!(
                adj.a[k].to_bits(),
                (adj.x[k] - adj.x[y + m * x]).to_bits(),
                "frozen {fr}: A at ({x}, {y})"
            );
        }
        // Over Λ by its rows, each split against the all-host one.
        let ([_, _], want_x, want_a) = &adj.by_rows[0];
        for ([k1, k2], x, a) in &adj.by_rows[1..] {
            same_split(&format!("frozen {fr}, split {k1} + {k2}: X"), want_x, x);
            same_split(&format!("frozen {fr}, split {k1} + {k2}: A"), want_a, a);
        }
    }
}

/// An active rotation of C with c rotated to match leaves E unchanged:
/// along C → C (1 + κ), κ antisymmetric over the active orbitals, c moves
/// by `−Σ_tu κ_tu E_tu c`, so `Σ_tu κ_tu X_tu = Σ_tu κ_tu ⟨y|E_tu|c⟩` for
/// every such κ, that is `A_tu = T_tu − T_ut` with `T = ⟨y|E|c⟩`
/// (`trans_rdm1(y, c)`): ⟨κ_aa, A⟩ cancels y's share.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_active_block_of_a_is_the_gauge_identity_with_and_without_a_frozen_core() {
    let plan = run(None);
    let r = &plan.bus().shared.reference;
    let probe = plan.output(Probe);
    let (m, n_act, a0) = (r.n_mo, r.n_act, r.n_core);
    for adj in &probe.adjoints {
        let fr = adj.frozen;
        let scale = adj.a.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let t = &adj.transition;
        let mut off = 0.0_f64;
        let mut active = 0.0_f64;
        for tt in 0..n_act {
            for u in 0..n_act {
                let got = adj.a[(a0 + tt) + m * (a0 + u)];
                let want = t[tt * n_act + u] - t[u * n_act + tt];
                off = off.max((got - want).abs());
                active = active.max(got.abs());
            }
        }
        println!(
            "frozen {fr}: A's active block {active:.3e} off the gauge identity by {off:.1e}, \
             A's scale {scale:.3e}"
        );
        assert!(scale > 1e-3, "frozen {fr}: A is empty");
        assert!(
            off <= GAUGE * scale,
            "frozen {fr}: A's active block is {off:e} off the gauge identity, past {GAUGE:e} \
             of {scale:e}"
        );
    }
}

/// The five-point differences of `sc_energy`'s total along `TAKEN`'s
/// directions of (h, B, c), all-electron and frozen, and the class
/// energies at the undisplaced point, their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed").
///
/// **The step.** Against the adjoint the difference's error along the
/// second direction, the larger, was measured 5.8e-4 at h = 2.5e-4,
/// 2.0e-6 at 6.25e-5 and 7.8e-9 at 1.5625e-5, falling as h⁴ (a perturber
/// of small norm), so the truncation is about 3e-11 at 3.90625e-6, where
/// 6.9e-11 was measured, the rounding's floor: 1.2e-10 at 9.765625e-7.
/// Against the largest term, about 0.3, both are 2e-10, under the bar of
/// 1e-7 by a factor of 400. All-electron and frozen agree to 1e-12.
/// Along θ of the orbitals, at the same step, the difference was measured
/// 2.2e-12 off `orbital_source`'s Σ θ X (2.6e-12 frozen), 3e-10 of its
/// larger term, about 8e-3.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let plan = run(Some(TAKEN.h));
    let probe = plan.output(Probe);
    let h = TAKEN.h;
    let mut cases = BTreeMap::new();
    for st in &probe.stencils {
        let difference = st
            .energies
            .iter()
            .map(|f| {
                FIRST_5.accumulate(h, |k| {
                    [match k {
                        -2 => f[0],
                        -1 => f[1],
                        1 => f[2],
                        _ => f[3],
                    }]
                })
            })
            .collect();
        cases.insert(
            key(st.frozen),
            fd::Case {
                value: st.value.clone(),
                difference,
            },
        );
        let f = st.orbitals;
        cases.insert(
            orbitals_key(st.frozen),
            fd::Case {
                value: st.value.clone(),
                difference: vec![FIRST_5.accumulate(h, |k| {
                    [match k {
                        -2 => f[0],
                        -1 => f[1],
                        1 => f[2],
                        _ => f[3],
                    }]
                })],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// Λ's leading rows on gpu0 at each split of the streamed adjoints'
/// cases, `[k1, k2]` the two device pieces' rows over `nc` frozen and
/// core rows and `m` orbitals: all on the host; one piece of the frozen
/// and core rows; two, the second ending inside the active rows, so a
/// run of the block bars straddles it, and the host rest; two covering Λ.
pub(crate) fn lambda_splits(nc: usize, m: usize) -> [[usize; 2]; 4] {
    [[0, 0], [nc, 0], [nc, 2], [nc, m - nc]]
}

/// `got` against `want` within [`SPLIT`] of `want`'s largest element.
pub(crate) fn same_split(what: &str, want: &[f64], got: &[f64]) {
    assert_eq!(want.len(), got.len(), "{what}'s length");
    let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let worst = want
        .iter()
        .zip(got)
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
    println!(
        "{what}: within {:.3e} of its largest {largest:.3e}",
        worst / largest
    );
    assert!(largest > 0.0, "{what} is written");
    assert!(
        worst <= SPLIT * largest,
        "{what}: {:.3e} of its largest {largest:.3e}, over {SPLIT:e}",
        worst / largest
    );
}

/// Λ by its rows against the all-host Λ, of Λ's largest element
/// (`docs/nevpt2_gradient.md`, "The bars": Λ by row runs), the device
/// adds and the symmetrization are exact, so this holds the card's
/// run-to-run differences alone, about 2e-15.
pub(crate) const SPLIT: f64 = 1e-13;

/// The streamed SC adjoint (`sc_adjoint_streamed`) onto Λ by its rows
/// (`fb_mrpt::integrals::LambdaRows`) at each of
/// [`lambda_splits`]' four splits, the device pieces two allocations on
/// gpu0 and the host Λ NaN-filled: Λ, its device rows downloaded, h̄ and y
/// against the all-host call within [`SPLIT`] of their largest element,
/// and the host's device rows never written. At random inputs on 14
/// orbitals (5 core, 4 active, 5 virtual) and 10 aux functions, all
/// electron and with the lowest core orbital frozen, under a tile cap of
/// one core row, so the walk's bars drain in runs and Λ's rows are formed
/// in runs, as `nevpt2_builders_streamed_device.rs`' streamed case runs.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one card, tables and reference, then each split against them"
)]
fn the_streamed_adjoint_onto_lambda_by_rows_is_the_all_host_ones_at_four_splits() {
    use common::qd_point::ledger;
    use fb_core_gpu::budget::Kind;
    use fb_core_gpu::testing::{download, upload};
    use fb_mrpt::integrals::{LambdaRows, streamed_scratch};
    use fb_mrpt::nevpt2::adjoint::sc_adjoint_streamed;

    const AUX: usize = 10;
    const CORE: usize = 5;
    const ACT: usize = 4;
    const VIRT: usize = 5;
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let m = CORE + ACT + VIRT;
    let set = StringSet::new(ACT, ACT / 2).unwrap();
    let dim = set.count() * set.count();
    let tables = ledger();
    let mut at = Layout::new();
    let span_a = at.span(DeviceStringSet::staging_len(&set));
    let span_b = at.span(DeviceStringSet::staging_len(&set));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut alpha = DeviceStringSet::new(lease.device(0, span_a), &set);
    let mut beta = DeviceStringSet::new(lease.device(0, span_b), &set);
    for copy in [&mut alpha, &mut beta] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
        drop(copy.upload(stream, &set, staging).unwrap().sync().unwrap());
    }
    let (h, b, root) = split_inputs(m, AUX, CORE, ACT, dim);
    let (h_dev, root_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &root).unwrap(),
    );
    let (whole, row) = (AUX * m * m, AUX * m);
    let gpu = &*gpu;
    for frozen in FROZEN {
        let f = Functional {
            counts: Counts {
                aux: AUX,
                core: CORE - frozen,
                act: ACT,
                virt: VIRT,
            },
            frozen,
            electrons: ACT,
            tile_bytes: ((m + 2 * (VIRT + CORE)) * AUX + VIRT) * size_of::<f64>(),
        };
        let counts = f.counts;
        let (sd, sp) = f.streamed_scratch(dim, Parity::None).unwrap();
        let (wd, wp) = class_energies_adjoint_scratch(&counts, Batch::Width(2)).unwrap();
        let mut scratch = budget.device::<f64>(0, sd.max(wd).max(row));
        let mut host = Some(budget.pinned::<f64>(0, sp.max(wp).max(whole)));
        let slot = streamed_scratch(&counts, f.tile_bytes);
        let mut stage = budget.device::<f64>(0, 4 * slot);
        let mut stage_host = Some(budget.pinned::<f64>(0, slot));
        let mut bars_host = Some(budget.pinned::<f64>(0, slot));
        let mut b_end = Some(budget.pinned::<f64>(0, whole));
        b_end.as_mut().expect("made").copy_from_slice(&b);
        let (len, bars_len) = f.streamed_lens();
        let (mut arrays, mut bars) = (
            budget.device::<f64>(0, len),
            budget.device::<f64>(0, bars_len),
        );
        let (mut h_bar, mut y) = (budget.device::<f64>(0, m * m), budget.device::<f64>(0, dim));
        let mut runs = Vec::new();
        for [k1, k2] in lambda_splits(frozen + counts.core, m) {
            let (mut d0, mut d1) = (
                budget.device::<f64>(0, (k1 * row).max(1)),
                budget.device::<f64>(0, (k2 * row).max(1)),
            );
            let mut lambda = vec![f64::NAN; whole];
            let pieces = [
                (k1 > 0).then(|| part_mut(&mut d0, 0, k1 * row)),
                (k2 > 0).then(|| part_mut(&mut d1, 0, k2 * row)),
            ];
            let ends = [&mut stage_host, &mut bars_host];
            sc_adjoint_streamed(
                gpu,
                &f,
                (part(&h_dev, 0, m * m), &mut b_end),
                (&alpha, &beta),
                (&part(&root_dev, 0, dim), Parity::None),
                |built, source, energy_bars, target, host, scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        source,
                        &built.inputs(),
                        Batch::Width(2),
                        energy_bars,
                        target,
                        host,
                        scratch,
                    )
                },
                (&mut arrays, &mut bars),
                (
                    &mut h_bar,
                    LambdaRows::new(pieces, &mut lambda[..], row),
                    &mut y,
                ),
                &mut host,
                (&mut part_mut(&mut stage, 0, 4 * slot), ends).into(),
                &mut scratch,
            )
            .unwrap();
            let k = k1 + k2;
            assert!(
                lambda[..k * row].iter().all(|v| v.is_nan()),
                "{frozen} frozen, split {k1} + {k2}: the host's device rows are written"
            );
            lambda[..k1 * row]
                .copy_from_slice(&download(&budget, 0, stream, &part(&d0, 0, k1 * row)).unwrap());
            lambda[k1 * row..k * row]
                .copy_from_slice(&download(&budget, 0, stream, &part(&d1, 0, k2 * row)).unwrap());
            runs.push((
                [k1, k2],
                lambda,
                download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                download(&budget, 0, stream, &part(&y, 0, dim)).unwrap(),
            ));
        }
        let (_, want, want_h, want_y) = &runs[0];
        for ([k1, k2], lambda, h_bar, y) in &runs[1..] {
            let case = format!("{frozen} frozen, split {k1} + {k2}");
            same_split(&format!("{case}: Λ"), want, lambda);
            same_split(&format!("{case}: h̄"), want_h, h_bar);
            same_split(&format!("{case}: y"), want_y, y);
        }
    }
}

/// The streamed adjoints' random inputs over `m` orbitals and `q` aux
/// functions, as `nevpt2_builders_streamed_device.rs`' are: h symmetric
/// with its diagonal spread over the `core`, `act` active and virtual
/// orbitals, each B_L symmetric over its pair, and a random unit CI
/// vector of `dim` determinants.
pub(crate) fn split_inputs(
    m: usize,
    q: usize,
    core: usize,
    act: usize,
    dim: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let symmetric = |seed: u64, x: usize, scale: f64| -> Vec<f64> {
        let v = fd::direction(seed, m * m * x);
        (0..m * m * x)
            .map(|k| {
                let (p, r, l) = (k / (m * x), (k / x) % m, k % x);
                scale * 0.5 * (v[k] + v[(r * m + p) * x + l])
            })
            .collect()
    };
    let mut h = symmetric(40_720, 1, 0.05);
    for p in 0..m {
        h[p * m + p] += match p {
            p if p < core => -2.0 - 0.3 * p as f64,
            p if p < core + act => 0.1 * (p - core) as f64,
            p => 2.0 + 0.3 * (p - core - act) as f64,
        };
    }
    let v = fd::direction(40_722, dim);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let root = v.iter().map(|x| x / norm).collect();
    (h, symmetric(40_721, q, 0.2), root)
}
