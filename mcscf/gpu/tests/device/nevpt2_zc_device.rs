//! `fb_mcscf::nevpt2::zc` (tier 4): Φ = ⟨z, f(γ_SA)⟩'s adjoint and the
//! stationarity the multipliers make, over a real `EriManager`, on
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), 3 core
//! and 17 virtual orbitals, at its converged orbitals with the correlated
//! core (orbitals 1 and 2) and the virtuals each mixed by a fixed random
//! rotation (`MIXED_SEEDS`, `nevpt2_adjoint_device.rs`'s). The roots are
//! the CASCI's three lowest singlets there by `fb_ci`'s solver. The run is
//! a plan of two steps, as `nevpt2_adjoint_device.rs`'s: one builds the
//! manager's B, and a probe carries B and h to the orbitals on the host
//! (B read back whole by `EriManager::b_whole`), solves the roots there,
//! and runs `zc::adjoint` and `adjoint::orbital_source` over its h̄ and Λ.
//!
//! - **Φ's adjoint against the five-point difference of Φ**
//!   (`phis_adjoint_matches_the_difference_of_phi_at_one_and_three_roots`):
//!   at a fixed random symmetric z over the core–core and virtual–virtual
//!   pairs, at one root (root 0, weight 1) and at the three of weights
//!   `WEIGHTS`, ⟨h̄, ḣ⟩ + ⟨Λ, Ḃ⟩ + Σ_r y^c_r·ċ_r along two random
//!   directions (`TAKEN`'s), each moving h by a symmetric `n_mo²`
//!   direction, every B_L by a symmetric one over every orbital and every
//!   root's vector by a random one, unprojected, against the committed
//!   difference (`tests/data/nevpt2_zc_device_fd.json`, the generator
//!   below), within 1e-7 of the largest of the three terms; and X, from
//!   `orbital_source` over Φ's h̄ and Λ, along C → C (1 + θ) for a random θ
//!   over every pair, h and B moved in the MO basis, Σ θ X against the
//!   difference within 1e-7 of Σ |θ X|. Φ at the point is the guard,
//!   within 1e-10 of itself (the roots are the solver's at a 1e-12
//!   residual in each process). h̄ is z bitwise, Λ exactly symmetric and
//!   𝒲 symmetric within 1e-14 of its largest.
//! - **In aux batches against whole**
//!   (`phis_adjoint_in_aux_batches_is_the_whole_ones_at_one_and_three_roots`):
//!   `zc::adjoint_batched` under `with_tile_cap` ([`BATCH_CAP`], seventeen
//!   batches of seven aux rows) against `zc::adjoint` at the same z, one
//!   root and three: h̄ bitwise, and Φ, Λ^Φ, 𝒲 and y^c element by element
//!   within twice γ_K of an upper bound of the magnitudes each sums
//!   ([`bars`]), K its longest chain of sums; and the same again with B
//!   on the host (`BMo::Host`), each batch's aux rows gathered there and
//!   uploaded, its rows of g and w then of the batch, at the same bars.
//!   B's own pinned host end (`BRead::Owned`) with B whole on gpu0 among
//!   its pieces (each batch one 2D copy from it there), and with nothing
//!   resident (one 2D copy up from the host end), against the lent host
//!   route: everything bitwise, the same doubles at the same batches.
//! - **Stationarity**
//!   (`each_inactive_pair_of_phi_cancels_its_a_at_the_canonical_point`):
//!   the core and the virtuals canonicalized over f at the three roots'
//!   γ_SA (`fb_mcscf::canonical`), A a random antisymmetric matrix and ε
//!   the canonical orbitals' own, z = `multipliers(A, ε)`; then on every
//!   inactive pair, d⟨z, f⟩/dκ_pq along C exp(κ) is −A_pq: the committed
//!   five-point difference along that pair's rotation, and `orbital_source`'s
//!   A^Φ_pq, each within 1e-8 of A's largest. The guard is z on those pairs.
//!
//! **The step and the bars** (`writes_the_difference_references`): Φ is a
//! polynomial of degree four in the step along a direction of (h, B, c)
//! and along C (1 + t θ), so those differences are exact in arithmetic and
//! their error rounding alone, `~ ε |Φ| / h`; along a pair's rotation
//! exp(t κ) Φ is a trigonometric polynomial of frequency at most two, so
//! the truncation is `h⁴ 2⁵ |Φ| / 30`, 1e-12 relative at h = 2⁻¹⁰.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::Solver as CiSolver;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, pair_columns};

use fb_mcscf::canonical;
use fb_mcscf::nevpt2::adjoint::{BMo, BPieces, BRead, Functional, TILE_BYTES, orbital_source};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::zc;

use crate::common;

use common::fd;

/// The roots and the state average's weights, unequal.
const ROOTS: usize = 3;
const WEIGHTS: [f64; ROOTS] = [0.5, 0.3, 0.2];
/// The ring of the manager's passes.
const RING: usize = 2;
/// The seeds of the correlated core's and the virtuals' rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The seeds of z and of the stationarity's A.
const Z_SEED: u64 = 33_150;
const A_SEED: u64 = 33_151;
/// The CASCI's relative residual and its iterations.
const CI_TOLERANCE: f64 = 1e-12;
const CI_ITERATIONS: usize = 200;
/// The active electrons of each spin.
const ELECTRONS: (usize, usize) = (2, 2);

const TEST: &str = "nevpt2_zc_device";
/// The step, the data's seed (z's) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 9.765_625e-4,
    seed: Z_SEED,
    directions: [33_152, 33_153],
};
/// ⟨adjoints, direction⟩ against the difference, relative to the largest
/// term.
const DIFFERENCE: f64 = 1e-7;
/// The stationarity, of A's largest element.
const STATIONARY: f64 = 1e-8;
/// Φ at the undisplaced point against the stored one, relative.
const GUARD: f64 = 1e-10;
/// The tile's cap that puts `zc::adjoint_batched`'s two products in
/// batches of seven aux rows at water's 24 orbitals, 2 · 24² doubles a
/// row: seventeen batches of its 116.
const BATCH_CAP: usize = 1 << 16;

/// The two cases: root 0 alone at weight 1, and the three roots.
const CASES: [(&str, &[f64]); 2] = [("adjoint/roots1", &[1.0]), ("adjoint/roots3", &WEIGHTS)];
const STATIONARITY: &str = "stationarity/roots3";

/// A direction of (h, B, c): h symmetric `n_mo²`, each B_L symmetric over
/// its orbital pair in B_MO's `[p][q][Q]` layout, and every root's vector.
struct Direction {
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

/// `seed`'s direction over `m` orbitals, `q` aux functions and `len`
/// vector elements.
fn direction(seed: u64, m: usize, q: usize, len: usize) -> Direction {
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
        c: fd::direction(seed * 100 + 2, len),
    }
}

/// The direction θ of the orbitals, `n_mo²` column-major, `θ_xy` at
/// `x + m y`: C → C (1 + θ) moves column y by `Σ_x θ_xy` column x.
fn theta(m: usize) -> Vec<f64> {
    fd::direction(TAKEN.directions[0] * 100 + 3, m * m)
}

/// The space of orbital `p`: 0 core, 1 active, 2 virtual.
fn space(r: &Reference, p: usize) -> usize {
    match p {
        p if p < r.n_core => 0,
        p if p < r.n_core + r.n_act => 1,
        _ => 2,
    }
}

/// The inactive pairs `(p, q)`, p > q, core then virtual.
fn pairs(r: &Reference) -> Vec<(usize, usize)> {
    (0..r.n_mo)
        .flat_map(|p| (0..p).map(move |q| (p, q)))
        .filter(|&(p, q)| space(r, p) == space(r, q) && space(r, p) != 1)
        .collect()
}

/// A random symmetric z over the inactive pairs, zero elsewhere,
/// column-major.
fn random_z(r: &Reference) -> Vec<f64> {
    let m = r.n_mo;
    let v = fd::direction(Z_SEED, m * m);
    let mut z = vec![0.0; m * m];
    for (p, q) in pairs(r) {
        z[p + m * q] = v[p + m * q];
        z[q + m * p] = v[p + m * q];
    }
    z
}

/// A random antisymmetric A over every pair, column-major, `A_pq` at
/// `p + m q`.
fn random_a(m: usize) -> Vec<f64> {
    let v = fd::direction(A_SEED, m * m);
    let mut a = vec![0.0; m * m];
    for q in 0..m {
        for p in q + 1..m {
            a[p + m * q] = v[p + m * q];
            a[q + m * p] = -v[p + m * q];
        }
    }
    a
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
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
/// times them.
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

/// The functional's shape: every core orbital correlated, as z reads the
/// whole core.
fn functional(dims: &EriDims, r: &Reference) -> Functional {
    Functional {
        counts: Counts {
            aux: dims.n_aux,
            core: r.n_core,
            act: r.n_act,
            virt: r.n_mo - r.n_core - r.n_act,
        },
        frozen: 0,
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
    /// syevd's work at every order to the CI's dimension.
    lwork: usize,
    /// The stencil's step, when the probe takes its values too.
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
            (&s.basis, &s.aux),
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What one case's `zc::adjoint` read back, and under the generator its
/// stencil.
struct Adjoint {
    name: &'static str,
    phi: f64,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    w_act: Vec<f64>,
    /// `orbital_source`'s X over Φ's h̄ and Λ, column-major.
    x: Vec<f64>,
    /// Φ at −2h, −h, h and 2h along each direction, then along θ.
    stencil: Vec<[f64; 4]>,
    /// `zc::adjoint_batched` in batches of seven aux rows, B whole on
    /// gpu0; and again from B's host end.
    batched: Option<Batched>,
    from_host: Option<Batched>,
    /// The same from B's own pinned host end, with B whole on gpu0 among
    /// its pieces and then with nothing resident.
    owned: [Option<Batched>; 2],
}

/// Where `zc::adjoint_batched` reads B: lent whole on gpu0, lent on the
/// host, or B's pinned host end with B whole resident or nothing.
#[derive(Clone, Copy)]
enum Route {
    Device,
    Lent,
    Whole,
    End,
}

/// What `zc::adjoint_batched` under [`BATCH_CAP`] read back, and its bars
/// against `zc::adjoint`'s ([`bars`]).
struct Batched {
    phi: f64,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    w_act: Vec<f64>,
    bars: Bars,
}

/// The most the batched Φ, Λ, 𝒲 and y may differ from the whole, element
/// by element, by analysis ([`bars`]).
struct Bars {
    phi: f64,
    lambda: Vec<f64>,
    w_act: Vec<f64>,
    y: Vec<f64>,
}

/// γ_k = k u / (1 − k u), u = 2⁻⁵³: the bound on a sum of k products'
/// rounding, of the sum of their magnitudes, in any order.
fn depth(k: usize) -> f64 {
    let ku = k as f64 * f64::EPSILON / 2.0;
    ku / (1.0 - ku)
}

/// `a b`, row-major `m × m`.
fn product(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for x in 0..m {
        for k in 0..m {
            let v = a[x * m + k];
            if v != 0.0 {
                for y in 0..m {
                    out[x * m + y] += v * b[k * m + y];
                }
            }
        }
    }
    out
}

/// The bars of `zc::adjoint_batched` against `zc::adjoint` at z, the roots
/// `c` at `weights` and `host`'s integrals, over `a` active orbitals. Each
/// computes its quantity's sums in some order, so each is within γ_K of
/// the sum of its products' magnitudes, T, of the exact value, and the two
/// within 2 γ_K T of each other, K the longest chain of sums an element
/// takes: the batches change the order of f's and 𝒲's sums over the aux
/// rows, and the gemms' shapes in each row's own. The magnitudes are
/// bounded from |B|, |z|, |h| and |D| ≤ 2 on the core's diagonal and over
/// the active block (|γ_tu| ≤ √(γ_tt γ_uu) ≤ 2), so g and w by
/// `Σ |D| |B_L|` and `Σ |z| |B_L|`:
///
/// - Λ^Φ_L: `|g_L| |z| + |w_L| |D| + ½ (|D| |B_L| |z| + its transpose)`,
///   K = 2 n_mo + 4 (two products of n_mo terms and three additions);
/// - f: `|h| + Σ_L |g_L| |B_L| + ½ Σ_L |B_L| |D| |B_L|`, and 𝒲's active
///   block `Σ_L |w_L| |B_L| + ½ Σ_L |B_L| |z| |B_L|`, K = n_aux (n_mo + 1)
///   + n_mo + 1; Φ = ⟨z, f⟩ then within `Σ |z| (2 γ_K + 2 γ_{n_mo²}) T_f`;
/// - y^c_r, w_r times the sigma of 𝒲 + 𝒲ᵀ on c_r, each `(E_tu c)_K` at
///   most 2 max|c_r| (two spin terms): `w_r 2 max|c_r| Σ_tu (Δ_tu +
///   2 γ_{2 n_act² + 1} T_tu)`, T_tu and Δ_tu the operator's magnitude and
///   difference from 𝒲's.
fn bars(host: &Host<'_>, z: &[f64], (a, weights, c): (usize, &[f64], &[f64])) -> Bars {
    let (m, q, nc) = (host.m, host.q, host.n_core);
    let mut d = vec![0.0; m * m];
    for i in 0..nc {
        d[i * m + i] = 2.0;
    }
    for t in nc..nc + a {
        for u in nc..nc + a {
            d[t * m + u] = 2.0;
        }
    }
    let z: Vec<f64> = z.iter().map(|v| v.abs()).collect();
    let mut lambda = vec![0.0; q * m * m];
    let mut f: Vec<f64> = host.h.iter().map(|v| v.abs()).collect();
    let mut w_act = vec![0.0; a * a];
    let mut b = vec![0.0; m * m];
    for l in 0..q {
        for (k, v) in b.iter_mut().enumerate() {
            *v = host.b(k / m, k % m, l).abs();
        }
        let g: f64 = d.iter().zip(&b).map(|(x, y)| x * y).sum();
        let w: f64 = z.iter().zip(&b).map(|(x, y)| x * y).sum();
        let (db, zb) = (product(&d, &b, m), product(&z, &b, m));
        let (dbz, bdb, bzb) = (
            product(&db, &z, m),
            product(&b, &db, m),
            product(&b, &zb, m),
        );
        for x in 0..m {
            for y in 0..m {
                let k = x * m + y;
                lambda[k * q + l] = g * z[k] + w * d[k] + 0.5 * (dbz[k] + dbz[y * m + x]);
                f[k] += g * b[k] + 0.5 * bdb[k];
            }
        }
        for t in 0..a {
            for u in 0..a {
                let k = (nc + t) * m + nc + u;
                w_act[t + a * u] += w * b[k] + 0.5 * bzb[k];
            }
        }
    }
    let k_sums = q * (m + 1) + m + 1;
    let phi = z
        .iter()
        .zip(&f)
        .map(|(x, t)| x * t * (2.0 * depth(k_sums) + 2.0 * depth(m * m)))
        .sum();
    let lambda: Vec<f64> = lambda.iter().map(|t| 2.0 * depth(2 * m + 4) * t).collect();
    let delta: Vec<f64> = w_act.iter().map(|t| 2.0 * depth(k_sums) * t).collect();
    let operator: f64 = (0..a * a)
        .map(|k| {
            let (t, u) = (k % a, k / a);
            let (dt, tt) = (
                delta[t + a * u] + delta[u + a * t],
                w_act[t + a * u] + w_act[u + a * t],
            );
            dt + 2.0 * depth(2 * a * a + 1) * tt
        })
        .sum();
    let dim = c.len() / weights.len();
    let y = (0..c.len())
        .map(|k| {
            let r = k / dim;
            let largest = c[r * dim..][..dim]
                .iter()
                .fold(0.0_f64, |l, v| l.max(v.abs()));
            weights[r] * 2.0 * largest * operator
        })
        .collect();
    Bars {
        phi,
        lambda,
        w_act: delta,
        y,
    }
}

/// The stationarity's point, and under the generator its stencil.
struct Stationary {
    /// The random A and z = `multipliers(A, ε)`, column-major.
    a: Vec<f64>,
    z: Vec<f64>,
    /// `orbital_source`'s A over Φ's h̄ and Λ.
    a_phi: Vec<f64>,
    /// Φ at −2h, −h, h and 2h along each inactive pair's rotation.
    stencil: Vec<[f64; 4]>,
}

/// The probe's buffers on gpu0, and what it read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    a: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    fock: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    scratch: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    ci: Option<CiSolver>,
    staging: Option<PinnedBuf<f64>>,
    staging_info: Option<PinnedBuf<i32>>,
    strings: Option<PinnedBuf<u64>>,
    /// B's own pinned host end, `n_aux n_mo²`.
    b_end: Option<PinnedBuf<f64>>,
    /// The roots on the host, `ROOTS × dim`.
    roots: Vec<f64>,
    adjoints: Vec<Adjoint>,
    stationary: Option<Stationary>,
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
    let end = held
        .gpu(0)
        .stream()
        .download(end, &part(device, 0, len))?
        .sync()?;
    let got = end[..len].to_vec();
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
    let mut end = staging.take().expect("the staging is home");
    end[..host.len()].copy_from_slice(host);
    let end = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), end)?
        .sync()?;
    *staging = Some(end);
    Ok(())
}

/// B over the orbitals `c` (`n_ao × m`) on the host from B's packed rows
/// `b`, `[p][q][Q]`.
fn host_b_mo(dims: &EriDims, basis: &BasisSet, b: &[f64], c: &[f64], m: usize) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize)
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

/// `Uᵀ h U` and every `Uᵀ B_L U`, `u` column-major `m × m`: the integrals
/// of the orbitals C U.
fn rotate(h: &[f64], b: &[f64], u: &[f64], m: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let mut h_out = vec![0.0; m * m];
    let mut half = vec![0.0; m * m];
    for x in 0..m {
        for y in 0..m {
            half[x * m + y] = (0..m).map(|k| h[x * m + k] * u[k + m * y]).sum();
        }
    }
    for x in 0..m {
        for y in 0..m {
            h_out[x * m + y] = (0..m).map(|k| u[k + m * x] * half[k * m + y]).sum();
        }
    }
    let mut b_out = vec![0.0; m * m * q];
    let mut bh = vec![0.0; m * m * q];
    for x in 0..m {
        for k in 0..m {
            let row = &b[(x * m + k) * q..][..q];
            for y in 0..m {
                let w = u[k + m * y];
                if w != 0.0 {
                    let to = &mut bh[(x * m + y) * q..][..q];
                    to.iter_mut().zip(row).for_each(|(t, v)| *t += w * v);
                }
            }
        }
    }
    for k in 0..m {
        for x in 0..m {
            let w = u[k + m * x];
            if w == 0.0 {
                continue;
            }
            for y in 0..m {
                let from = (k * m + y) * q;
                let to = (x * m + y) * q;
                for l in 0..q {
                    b_out[to + l] += w * bh[from + l];
                }
            }
        }
    }
    (h_out, b_out)
}

/// The integrals of C rotated by `exp(κ)`, `κ_pq = t = −κ_qp`, p > q: a
/// Givens rotation of columns and rows p and q, whose first order is
/// C (1 + κ), column q gaining `t` column p.
fn givens(
    h: &[f64],
    b: &[f64],
    (p, qq): (usize, usize),
    t: f64,
    m: usize,
    q: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (cs, sn) = (t.cos(), t.sin());
    let turn = |x: &mut [f64], at: &dyn Fn(usize) -> usize, len: usize| {
        for k in 0..len {
            let (xq, xp) = (x[at(qq) + k], x[at(p) + k]);
            x[at(qq) + k] = cs * xq + sn * xp;
            x[at(p) + k] = -sn * xq + cs * xp;
        }
    };
    let mut h = h.to_vec();
    let mut b = b.to_vec();
    for x in 0..m {
        // Columns p and q of row x: h[x m + ·], B[(x m + ·) q + l].
        turn(&mut h, &|y| x * m + y, 1);
        turn(&mut b, &|y| (x * m + y) * q, q);
    }
    // Rows p and q, every column.
    turn(&mut h, &|y| y * m, m);
    turn(&mut b, &|y| y * m * q, m * q);
    (h, b)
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

    /// The generalized Fock over D = 2 on the core's diagonal and `gamma`
    /// (`n_act²`, row-major) on the active block, column-major `m²`.
    fn generalized(&self, gamma: &[f64], a: usize) -> Vec<f64> {
        let (m, q, nc) = (self.m, self.q, self.n_core);
        let mut d = vec![0.0; m * m];
        for i in 0..nc {
            d[i * m + i] = 2.0;
        }
        for t in 0..a {
            for u in 0..a {
                d[(nc + t) * m + nc + u] = 0.5 * (gamma[t * a + u] + gamma[u * a + t]);
            }
        }
        let occupied: Vec<(usize, usize)> = (0..m * m)
            .filter(|&k| d[k] != 0.0)
            .map(|k| (k / m, k % m))
            .collect();
        let g: Vec<f64> = (0..q)
            .map(|l| {
                occupied
                    .iter()
                    .map(|&(r, s)| d[r * m + s] * self.b(r, s, l))
                    .sum()
            })
            .collect();
        let mut f = vec![0.0; m * m];
        for x in 0..m {
            for y in 0..m {
                let coulomb: f64 = (0..q).map(|l| g[l] * self.b(x, y, l)).sum();
                let exchange: f64 = occupied
                    .iter()
                    .map(|&(r, s)| {
                        d[r * m + s]
                            * (0..q)
                                .map(|l| self.b(x, r, l) * self.b(s, y, l))
                                .sum::<f64>()
                    })
                    .sum();
                f[x + m * y] = self.h[x * m + y] + coulomb - 0.5 * exchange;
            }
        }
        f
    }
}

/// `zc::adjoint` at h, B and the first `weights.len()` roots, the adjoints
/// zeroed first, and its Φ; with a `cap`, `zc::adjoint_batched` under
/// `with_tile_cap(cap)`, B by its route.
#[allow(clippy::too_many_arguments, reason = "the probe's buffers")]
fn adjoint_at(
    held: &mut Held<'_>,
    s: &Shared,
    out: &mut ProbeOutput,
    sigma: &mut fb_ci::sigma::Sigma<'_>,
    sets: (&DeviceStringSet, &DeviceStringSet),
    weights: &[f64],
    (h, b, c): (&[f64], &[f64], &[f64]),
    work: &mut [f64],
    cap: Option<(usize, Route)>,
) -> Result<f64> {
    let r = &s.reference;
    let (m, q, a) = (r.n_mo, s.dims.n_aux, r.n_act);
    let len = weights.len() * s.dim();
    let f = functional(&s.dims, r);
    upload(held, h, &mut out.h_mo, &mut out.staging)?;
    upload(held, b, &mut out.b_mo, &mut out.staging)?;
    upload(held, c, &mut out.vectors, &mut out.staging)?;
    let gpu = held.gpu(0);
    let mut h_bar = part_mut(&mut out.h_bar, 0, m * m);
    let mut lambda = part_mut(&mut out.lambda, 0, q * m * m);
    let mut y = part_mut(&mut out.y, 0, len);
    gpu.stream().zero(&mut h_bar)?;
    gpu.stream().zero(&mut lambda)?;
    gpu.stream().zero(&mut y)?;
    let integrals = (part(&out.h_mo, 0, m * m), part(&out.b_mo, 0, q * m * m));
    let (vectors, z) = (part(&out.vectors, 0, len), part(&out.z, 0, m * m));
    let mut w_act = part_mut(&mut out.w_act, 0, a * a);
    let adjoints = (&mut h_bar, &mut lambda, &mut y, &mut w_act);
    match cap {
        None => zc::adjoint(
            gpu,
            &f,
            integrals,
            (sigma, sets),
            (weights, vectors),
            z,
            adjoints,
            (&mut out.staging, work),
            &mut out.scratch,
        ),
        Some((cap, route)) => {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            if let Some(end) = out.b_end.as_mut() {
                end[..q * m * m].copy_from_slice(&b[..q * m * m]);
            }
            let end = &mut out.b_end;
            let b_mo: BRead<'_, '_, _> = match route {
                Route::Device => BMo::Device(integrals.1).into(),
                Route::Lent => BMo::Host(&b[..q * m * m]).into(),
                Route::Whole => BPieces {
                    end,
                    resident: [None, Some(integrals.1)],
                }
                .into(),
                Route::End => end.into(),
            };
            zc::adjoint_batched(
                gpu,
                &f,
                (integrals.0, b_mo),
                (sigma, sets),
                (weights, vectors),
                z,
                adjoints,
                (&mut out.staging, work),
                &mut out.scratch,
            )
        }
    }
}

/// `orbital_source` over the adjoints in place, at the orbitals `c` on the
/// device, into `out.x` and `out.a`.
fn source(held: &mut Held<'_>, s: &Shared, manager: &EriManager, out: &mut ProbeOutput) -> Status {
    let r = &s.reference;
    let (n, m, q) = (s.dims.n_ao, r.n_mo, s.dims.n_aux);
    let f = functional(&s.dims, r);
    orbital_source(
        manager,
        (&s.dims, &s.basis),
        held,
        &f,
        part(&out.c, 0, n * m),
        (
            part(&out.h_mo, 0, m * m),
            part(&out.h_bar, 0, m * m),
            part(&out.lambda, 0, q * m * m),
        ),
        (
            &mut part_mut(&mut out.x, 0, m * m),
            &mut part_mut(&mut out.a, 0, m * m),
        ),
        &mut out.staging,
        &mut out.scratch,
    )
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
        let m = s.reference.n_mo;
        let (ld, lp) = EriManager::lambda_least(&s.dims, (m, m));
        on.bytes(EriS, ld, lp);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let dim = s.dim();
        let f = functional(&s.dims, r);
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
            ROOTS,
            lwork,
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let (zd, zp, _) = zc::adjoint_scratch(&f, ROOTS, &sizing);
        let (sd, sp) = f.source_scratch(n);
        let cd = canonical::scratch_len(n, (m, r.n_core, a), lwork)?;
        let need = zd.max(sd).max(cd).max(rdm::scratch_len(a, dim));
        let staging = [n * m, m * m * q, sizing.staging_len(), zp, sp, ROOTS * dim]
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
            vectors: dev(ROOTS * dim),
            z: dev(m * m),
            h_bar: dev(m * m),
            lambda: dev(m * m * q),
            y: dev(ROOTS * dim),
            w_act: dev(a * a),
            x: dev(m * m),
            a: dev(m * m),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            fock: dev(m * m),
            r: dev(m * m),
            info: budget.device(0, 2),
            scratch: dev(need),
            tables: Some(tables),
            ci: Some(ci),
            staging: Some(budget.pinned(0, staging)),
            staging_info: Some(budget.pinned(0, 2)),
            strings: Some(budget.pinned(0, strings)),
            b_end: Some(budget.pinned(0, m * m * q)),
            roots: Vec::new(),
            adjoints: Vec::new(),
            stationary: None,
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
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
        let f = functional(&s.dims, r);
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
        let sets = (&t.sets.0, &t.sets.1);

        // The integrals at the orbitals, on the host and up.
        let (b_rows, _) = manager.b_whole()?;
        let host_b = host_b_mo(&s.dims, &s.basis, &b_rows, &r.c, m);
        let host_h = host_h_mo(n, r, &r.c, m);
        upload(held, &r.c, &mut out.c, &mut out.staging)?;

        // The CASCI's three lowest singlets.
        let host = Host {
            h: &host_h,
            b: &host_b,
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
                let (tt, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
                host.eri(a0 + tt, a0 + u, a0 + v, a0 + w)
            })
            .collect();
        let staging = out.staging.take().expect("the staging is home");
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), 0.0, &h_eff, &eri, staging)?
            .sync()?;
        out.staging = Some(staging);
        let mut solving = out.ci.take().expect("laid out once").carve(lease);
        let solved = solving.solve(
            held,
            &t.sigma,
            sets,
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut out.vectors, 0, ROOTS * dim),
        )?;
        println!(
            "the CASCI's roots: {:?} (E_core aside), ⟨S²⟩ {:?}, {} iterations",
            solved.energies, solved.spin_squares, solved.iterations
        );
        out.roots = download(held, &out.vectors, ROOTS * dim, &mut out.staging)?;
        let roots = out.roots.clone();
        let mut work = vec![0.0; a * a + a.pow(4)];

        // Φ's adjoint at a random z, at one root and at three, and its
        // stencil under the generator.
        let z = random_z(r);
        upload(held, &z, &mut out.z, &mut out.staging)?;
        for (name, weights) in CASES {
            let len = weights.len() * dim;
            let c = &roots[..len];
            let phi = adjoint_at(
                held,
                s,
                out,
                &mut t.response,
                sets,
                weights,
                (&host_h, &host_b, c),
                &mut work,
                None,
            )?;
            source(held, s, manager, out)?;
            let mut got = Adjoint {
                name,
                phi,
                h_bar: download(held, &out.h_bar, m * m, &mut out.staging)?,
                lambda: download(held, &out.lambda, q * m * m, &mut out.staging)?,
                y: download(held, &out.y, len, &mut out.staging)?,
                w_act: download(held, &out.w_act, a * a, &mut out.staging)?,
                x: download(held, &out.x, m * m, &mut out.staging)?,
                stencil: Vec::new(),
                batched: None,
                from_host: None,
                owned: [None, None],
            };
            // Again in batches of seven aux rows, `zc::adjoint_batched`, B
            // whole on gpu0, from its host end lent, then from B's own
            // host end with B whole resident and with nothing.
            for route in [Route::Device, Route::Lent, Route::Whole, Route::End] {
                let phi = adjoint_at(
                    held,
                    s,
                    out,
                    &mut t.response,
                    sets,
                    weights,
                    (&host_h, &host_b, c),
                    &mut work,
                    Some((BATCH_CAP, route)),
                )?;
                let batched = Some(Batched {
                    phi,
                    h_bar: download(held, &out.h_bar, m * m, &mut out.staging)?,
                    lambda: download(held, &out.lambda, q * m * m, &mut out.staging)?,
                    y: download(held, &out.y, len, &mut out.staging)?,
                    w_act: download(held, &out.w_act, a * a, &mut out.staging)?,
                    bars: bars(&host, &z, (a, weights, c)),
                });
                match route {
                    Route::Device => got.batched = batched,
                    Route::Lent => got.from_host = batched,
                    Route::Whole => got.owned[0] = batched,
                    Route::End => got.owned[1] = batched,
                }
            }
            if let Some(step) = s.step {
                let moved = |base: &[f64], by: &[f64], x: f64| -> Vec<f64> {
                    base.iter().zip(by).map(|(v, w)| v + x * w).collect()
                };
                for &seed in &TAKEN.directions {
                    let d = direction(seed, m, q, len);
                    let mut e = [0.0; 4];
                    for (slot, x) in e.iter_mut().zip([-2.0, -1.0, 1.0, 2.0]) {
                        let x = x * step;
                        *slot = adjoint_at(
                            held,
                            s,
                            out,
                            &mut t.response,
                            sets,
                            weights,
                            (
                                &moved(&host_h, &d.h, x),
                                &moved(&host_b, &d.b, x),
                                &moved(c, &d.c, x),
                            ),
                            &mut work,
                            None,
                        )?;
                    }
                    got.stencil.push(e);
                }
                let th = theta(m);
                let mut e = [0.0; 4];
                for (slot, x) in e.iter_mut().zip([-2.0, -1.0, 1.0, 2.0]) {
                    let u: Vec<f64> = (0..m * m)
                        .map(|k| x * step * th[k] + f64::from(u8::from(k % (m + 1) == 0)))
                        .collect();
                    let (h, b) = rotate(&host_h, &host_b, &u, m, q);
                    *slot = adjoint_at(
                        held,
                        s,
                        out,
                        &mut t.response,
                        sets,
                        weights,
                        (&h, &b, c),
                        &mut work,
                        None,
                    )?;
                }
                got.stencil.push(e);
            }
            out.adjoints.push(got);
        }

        // The stationarity: f at the three roots' γ_SA, the core and the
        // virtuals canonical over it, and A random.
        rdm::rdm12(
            held.gpu(0),
            sets,
            CiLayout::Full,
            &WEIGHTS,
            &part(&out.vectors, 0, ROOTS * dim),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.scratch,
        )?;
        let gamma = download(held, &out.gamma, a * a, &mut out.staging)?;
        let fock = host.generalized(&gamma, a);
        upload(held, &fock, &mut out.fock, &mut out.staging)?;
        let mut energies = vec![0.0; m];
        {
            let gpu = held.gpu(0);
            let (up, host_info) = canonical::canonicalize(
                gpu,
                n,
                (m, r.n_core, a),
                &part(&out.fock, 0, m * m),
                &mut part_mut(&mut out.c, 0, n * m),
                &mut part_mut(&mut out.r, 0, m * m),
                &mut out.scratch,
                &mut out.info,
                out.staging.take().expect("the staging is home"),
                out.staging_info.take().expect("the staging is home"),
                &mut energies,
            )?;
            out.staging = Some(up.sync()?);
            out.staging_info = Some(host_info);
        }
        let rot = download(held, &out.r, m * m, &mut out.staging)?;
        let (canon_h, canon_b) = rotate(&host_h, &host_b, &rot, m, q);
        let a_src = random_a(m);
        let mut z = vec![0.0; m * m];
        let report = zc::multipliers(&f, &a_src, &energies, &mut z)?;
        println!(
            "the canonical point: max z {:.3e}, min gap {:.3e}",
            report.max_z, report.min_gap
        );
        upload(held, &z, &mut out.z, &mut out.staging)?;
        let c = &roots[..ROOTS * dim];
        adjoint_at(
            held,
            s,
            out,
            &mut t.response,
            sets,
            &WEIGHTS,
            (&canon_h, &canon_b, c),
            &mut work,
            None,
        )?;
        source(held, s, manager, out)?;
        let mut st = Stationary {
            a: a_src,
            z,
            a_phi: download(held, &out.a, m * m, &mut out.staging)?,
            stencil: Vec::new(),
        };
        if let Some(step) = s.step {
            for pair in pairs(r) {
                let mut e = [0.0; 4];
                for (slot, x) in e.iter_mut().zip([-2.0, -1.0, 1.0, 2.0]) {
                    let (h, b) = givens(&canon_h, &canon_b, pair, x * step, m, q);
                    *slot = adjoint_at(
                        held,
                        s,
                        out,
                        &mut t.response,
                        sets,
                        &WEIGHTS,
                        (&h, &b, c),
                        &mut work,
                        None,
                    )?;
                }
                st.stencil.push(e);
            }
        }
        out.stationary = Some(st);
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan on gpu0, budgeted and run; with a `step`, the stencils at it
/// too.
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
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let alpha = StringSet::new(reference.n_act, ELECTRONS.0).unwrap();
    let beta = StringSet::new(reference.n_act, ELECTRONS.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let dim = alpha.count() * beta.count();
        syevd_lwork(1..=dim, |k| gpu.syevd_lwork(k)).unwrap()
    };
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn phis_adjoint_matches_the_difference_of_phi_at_one_and_three_roots() {
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let (m, q, a, dim) = (r.n_mo, s.dims.n_aux, r.n_act, s.dim());
    let z = random_z(r);
    let th = theta(m);
    assert_eq!(probe.adjoints.len(), CASES.len());
    for (adj, (_, weights)) in probe.adjoints.iter().zip(CASES) {
        let name = adj.name;
        let reference = fd::read(TEST, &TAKEN, name);
        let moved = fd::guard(TEST, &reference, &[adj.phi], GUARD * adj.phi.abs());
        println!(
            "{name}: Φ {:.12e}, moved by {moved:.1e} since the reference",
            adj.phi
        );

        // h̄ is z, Λ exactly symmetric, 𝒲 symmetric.
        for (k, (g, w)) in adj.h_bar.iter().zip(&z).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{name}: h̄ at {k} is z's");
        }
        for p in 0..m {
            for x in 0..p {
                for l in 0..q {
                    assert_eq!(
                        adj.lambda[(p * m + x) * q + l].to_bits(),
                        adj.lambda[(x * m + p) * q + l].to_bits(),
                        "{name}: Λ_{l} at ({p}, {x})"
                    );
                }
            }
        }
        let w_max = adj.w_act.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        for t in 0..a {
            for u in 0..t {
                let off = (adj.w_act[t + a * u] - adj.w_act[u + a * t]).abs();
                assert!(
                    off <= 1e-14 * w_max,
                    "{name}: 𝒲 at ({t}, {u}) off by {off:e}"
                );
            }
        }

        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let d = direction(seed, m, q, weights.len() * dim);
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
                "{name} direction {u}: ⟨h̄, ḣ⟩ {:.6e}, ⟨Λ, Ḃ⟩ {:.6e}, y·ċ {:.6e}; sum {sum:.12e}, \
                 difference {diff:.12e}, off {off:.1e} of the largest term {largest:.1e}",
                terms[0], terms[1], terms[2]
            );
            assert!(
                terms.iter().all(|t| t.abs() > 0.0),
                "{name}: an empty adjoint"
            );
            assert!(
                off <= DIFFERENCE * largest,
                "{name} along direction {u}: {off:e} off the difference, past {DIFFERENCE:e} of \
                 {largest:e}"
            );
        }
        let along = dot(&th, &adj.x);
        let scale: f64 = th.iter().zip(&adj.x).map(|(t, x)| (t * x).abs()).sum();
        let diff = reference.difference[2][0];
        let off = (along - diff).abs();
        println!(
            "{name} along θ: Σ θ X {along:.12e}, difference {diff:.12e}, off {off:.1e} of {scale:.1e}"
        );
        assert!(
            off <= DIFFERENCE * scale,
            "{name} along θ: {off:e} off the difference, past {DIFFERENCE:e} of {scale:e}"
        );
    }
}

/// `zc::adjoint_batched` with its products in seventeen batches of seven
/// aux rows ([`BATCH_CAP`]) against `zc::adjoint`'s whole, at one root
/// and at three, B whole on gpu0 and from its host end: h̄ is z in both,
/// bitwise; Φ, every element of Λ^Φ, 𝒲 and y^c within [`bars`]', set by
/// analysis from the products' magnitudes. From B's own host end, with B
/// whole resident and with nothing, everything is the lent host route's,
/// bitwise.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn phis_adjoint_in_aux_batches_is_the_whole_ones_at_one_and_three_roots() {
    let plan = run(None);
    let probe = plan.output(Probe);
    assert_eq!(probe.adjoints.len(), CASES.len());
    let runs = probe.adjoints.iter().flat_map(|adj| {
        [
            ("B on gpu0", &adj.batched),
            ("B on the host", &adj.from_host),
        ]
        .map(|(from, got)| (adj, from, got))
    });
    for (adj, from, got) in runs {
        let name = format!("{} ({from})", adj.name);
        let got = got.as_ref().expect("the batched run");
        for (k, (g, w)) in got.h_bar.iter().zip(&adj.h_bar).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{name}: h̄ at {k}");
        }
        let off = (got.phi - adj.phi).abs();
        println!(
            "{name}: Φ batched {:.15e}, whole {:.15e}, off {off:.1e}, bar {:.1e}",
            got.phi, adj.phi, got.bars.phi
        );
        assert!(off <= got.bars.phi, "{name}: Φ off by {off:e}");
        for (what, batched, whole, bar) in [
            ("Λ", &got.lambda, &adj.lambda, &got.bars.lambda),
            ("𝒲", &got.w_act, &adj.w_act, &got.bars.w_act),
            ("y", &got.y, &adj.y, &got.bars.y),
        ] {
            assert_eq!(batched.len(), whole.len());
            let mut worst = 0.0_f64;
            for (k, ((x, y), b)) in batched.iter().zip(whole).zip(bar).enumerate() {
                let off = (x - y).abs();
                assert!(
                    off <= *b,
                    "{name}: {what} at {k} off by {off:e}, past {b:e}"
                );
                if *b > 0.0 {
                    worst = worst.max(off / b);
                }
            }
            println!("{name}: {what}'s worst element at {worst:.1e} of its bar");
        }
    }
    for adj in &probe.adjoints {
        let lent = adj.from_host.as_ref().expect("the lent host run");
        for (from, got) in ["B whole resident", "B's host end"].iter().zip(&adj.owned) {
            let name = format!("{} ({from})", adj.name);
            let got = got.as_ref().expect("the owned run");
            assert_eq!(got.phi.to_bits(), lent.phi.to_bits(), "{name}: Φ");
            for (what, got, want) in [
                ("h̄", &got.h_bar, &lent.h_bar),
                ("Λ", &got.lambda, &lent.lambda),
                ("𝒲", &got.w_act, &lent.w_act),
                ("y", &got.y, &lent.y),
            ] {
                assert_eq!(got.len(), want.len());
                for (k, (x, y)) in got.iter().zip(want).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{name}: {what} at {k}");
                }
            }
            println!("{name}: bitwise the lent host route's");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_inactive_pair_of_phi_cancels_its_a_at_the_canonical_point() {
    let plan = run(None);
    let r = &plan.bus().shared.reference;
    let probe = plan.output(Probe);
    let m = r.n_mo;
    let st = probe.stationary.as_ref().expect("the stationarity ran");
    let pairs = pairs(r);
    let reference = fd::read(TEST, &TAKEN, STATIONARITY);
    let z_pairs: Vec<f64> = pairs.iter().map(|&(p, q)| st.z[p + m * q]).collect();
    let z_max = z_pairs.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let moved = fd::guard(TEST, &reference, &z_pairs, 1e-9 * z_max);
    println!("z moved by {moved:.1e} of {z_max:.3e} since the reference");
    let a_max = st.a.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let (mut worst_source, mut worst_difference) = (0.0_f64, 0.0_f64);
    for (k, &(p, q)) in pairs.iter().enumerate() {
        let want = -st.a[p + m * q];
        let source = (st.a_phi[p + m * q] - want).abs();
        let difference = (reference.difference[0][k] - want).abs();
        worst_source = worst_source.max(source);
        worst_difference = worst_difference.max(difference);
        assert!(
            source <= STATIONARY * a_max,
            "pair ({p}, {q}): A^Φ {:e} against −A {want:e}, past {STATIONARY:e} of {a_max:e}",
            st.a_phi[p + m * q]
        );
        assert!(
            difference <= STATIONARY * a_max,
            "pair ({p}, {q}): the difference {:e} against −A {want:e}, past {STATIONARY:e} of \
             {a_max:e}",
            reference.difference[0][k]
        );
    }
    println!(
        "{} inactive pairs: A^Φ off −A by at most {worst_source:.1e}, the difference by \
         {worst_difference:.1e}, of A's largest {a_max:.3e}",
        pairs.len()
    );
}

/// The five-point differences of Φ along `TAKEN`'s directions of (h, B, c)
/// and along θ, at one root and at three, Φ their guard; and along each
/// inactive pair's rotation at the canonical point, z on those pairs the
/// guard (`docs/testing.md`, "Finite-difference references are generated,
/// not recomputed").
///
/// **The step**, 2⁻¹⁰: along (h, B, c) and C (1 + t θ), Φ is a polynomial
/// of degree four in t (γ_SA quadratic in the raw vectors, B and h linear
/// or quadratic, Φ at most quadratic in each), so the stencil is exact in
/// arithmetic and its error the rounding `~ ε |Φ| / h`; along a pair's
/// exp(t κ), f moves as a trigonometric polynomial of frequency at most
/// two, so the truncation is `h⁴ 2⁵ |Φ| / 30`, about 1e-12 of Φ.
/// Measured on the RTX A6000: along (h, B, c) at most 1.9e-13 off the
/// adjoint of a largest term 1.7e-2, along θ 1.3e-13 of Σ |θ X| 1.7, and
/// over the 139 pairs at most 1.2e-13 off −A_pq of A's largest 7.2e-2,
/// six orders under the bars; Φ and z moved by 1.4e-16 and 9.6e-12 (of
/// z's largest, 16) between two processes.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let plan = run(Some(TAKEN.h));
    let r = &plan.bus().shared.reference;
    let probe = plan.output(Probe);
    let h = TAKEN.h;
    let five = |f: &[f64; 4]| (f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h);
    let mut cases = BTreeMap::new();
    for adj in &probe.adjoints {
        cases.insert(
            adj.name.to_owned(),
            fd::Case {
                value: vec![adj.phi],
                difference: adj.stencil.iter().map(|f| vec![five(f)]).collect(),
            },
        );
    }
    let st = probe.stationary.as_ref().expect("the stationarity ran");
    let m = r.n_mo;
    cases.insert(
        STATIONARITY.to_owned(),
        fd::Case {
            value: pairs(r).iter().map(|&(p, q)| st.z[p + m * q]).collect(),
            difference: vec![st.stencil.iter().map(five).collect()],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
