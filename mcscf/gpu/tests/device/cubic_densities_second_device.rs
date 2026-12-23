//! `fb_mcscf::cubic::densities`' second-order parts (tier 4), the run of
//! first-order values the module's table spells, by exact polarization,
//! against `hessian_explicit::Tenants::build` along the parameters' own
//! paths: `casscf_hessian.json`'s `h2o_631g_sa2_unequal`, the stretched
//! water at 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, two roots
//! at weights (0.7, 0.3), its committed orbitals C and roots c_r. One plan
//! of two steps on GPU 0: the manager's B from the host's metric, then a
//! probe that makes every call.
//!
//! **The directions**, every number seeded in ±½: λ^z's and z's orbital
//! generators K_λ and K_z, antisymmetric; their CI rows d_r, taken off
//! both roots, and their one rotation Θ_10; τ, symmetric.
//!
//! **What is compared, each exact.**
//!
//! - **The CI–CI rows**: g_st from `densities::ci_rows`' vectors against
//!   the st coefficient of `rdm12` at `c_r + s A_λ c_r + t A_z c_r + st ½
//!   {A_λ, A_z} c_r`, A as a dense matrix of the parameters. The RDMs are
//!   quadratic in each of s and t, so the four corners `(±h, ±h)` are
//!   exact.
//! - **The two parts' explicit pass**, taken together along M = K_λ + τ
//!   in s (each part is linear in its s generator, so the stencil values
//!   at C (1 + s_k M) are the mixed part's at K_λ plus 𝔡_z ∘ τ^z's at τ):
//!   the run (the module's table at the explicit weights) through
//!   `FirstOrder::explicit` against the st coefficient of `build` at
//!   `C (1 + s M + t K_z + st (½ {K_λ, K_z} + τ K_z))`, the exponential's
//!   st order and τ's product, at the RDMs `ḡ + s T̄_λ + t T̄_z + st g_st`.
//!   That is four terms: `build` at ḡ and ω = 1, quartic in each of s and
//!   t (five points a direction); the transitions' at ω = 0 along one
//!   direction (five points); and g_st's at C.
//!
//! - **The mixed part's connection terms**: the run along K_λ alone (τ
//!   is explicit-only) at the nine-point weights through
//!   `k2::connection`, against the st coefficient of `exy`'s `build` at
//!   `C ((1 + s K_λ)(1 + t K_z) + st W)`, W = −½ [K_λ, K_z], which has the
//!   exponential's st order and is orthonormal but at O(s², t²), and at
//!   the same RDMs. Again four terms, eight points a direction: `exy` is
//!   of degree at most 8 in each. Every F^\[x\] stack is zero on both
//!   sides. The connection is linear in its stacks, which are the caller's
//!   (`derivative`'s), so the Gram piece `fock` is zero, and the other
//!   four pieces are compared.
//!
//! h is of order one: no truncation, rounding scaled by `1 / h²` alone.
//! The CI rows are taken at two steps, h and h/2, against one value; the
//! explicit pass's and the connection's runs, one-dimensional stencils,
//! agree with their references' two-dimensional ones at the same h, which
//! no truncation of either would leave.
//!
//! **The bar**: each piece within 1e-10 of the largest summand of its two
//! sides, `max_k |w_k| max|f_k|` over every value's weight w_k (path
//! agreement, `docs/testing.md`, "Acceptance criteria").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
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
    Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::densities::{self, FirstOrder, STENCIL};
use fb_mcscf::cubic::k2;
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::hessian_explicit::{self, Pieces, Spans};

use crate::common::pyscf_rows;

/// The polarizations' step, of order one (module docs); the CI rows are
/// also taken at half of it.
const H: f64 = 0.25;
/// Path agreement, relative to the largest summand.
const BAR: f64 = 1e-10;
/// The seeds of K_λ, K_z, τ, the CI rows and Θ.
const SEED: u64 = 0x4787;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The five-point derivative's offsets and weights, times `1 / h`.
const FIVE: [(f64, f64); 4] = [
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
];
/// The st coefficient of a function quadratic in each of s and t: the
/// four corners `(±h, ±h)` and their weights, times `1 / h²`.
const CORNERS: [(f64, f64, f64); 4] = [
    (1.0, 1.0, 0.25),
    (1.0, -1.0, -0.25),
    (-1.0, 1.0, -0.25),
    (-1.0, -1.0, 0.25),
];

/// `len` numbers in ±½ from `seed` (splitmix64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// A seeded `n × n` matrix, its symmetric (`sign` 1) or antisymmetric
/// (`sign` −1) part.
fn generator(seed: u64, n: usize, sign: f64) -> Vec<f64> {
    let raw = seeded(seed, n * n);
    (0..n * n)
        .map(|e| 0.5 * (raw[e] + sign * raw[e % n * n + e / n]))
        .collect()
}

/// `x y`, both `n × n` column-major.
fn times(x: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for k in 0..n {
            let b = y[k + n * j];
            for i in 0..n {
                out[i + n * j] += x[i + n * k] * b;
            }
        }
    }
    out
}

/// `C (1 + M)` on the host, `n × m` by `m × m`.
fn moved(c: &[f64], n: usize, m: usize, generator_m: &[f64]) -> Vec<f64> {
    let mut out = c.to_vec();
    for j in 0..m {
        for k in 0..m {
            let g = generator_m[k + m * j];
            for i in 0..n {
                out[i + n * j] += c[i + n * k] * g;
            }
        }
    }
    out
}

/// `Σ_i scale_i x_i` over equal-length matrices.
fn combine(terms: &[(f64, &[f64])]) -> Vec<f64> {
    let mut out = vec![0.0; terms[0].1.len()];
    for (scale, x) in terms {
        for (o, v) in out.iter_mut().zip(*x) {
            *o += scale * v;
        }
    }
    out
}

/// What every step reads: the fixture's water, its spaces, C in the
/// tree's AO order, the roots (root-major) and their weights, and the
/// seeded directions.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Vec<f64>,
    roots: Vec<f64>,
    weights: Vec<f64>,
    alpha: StringSet,
    beta: StringSet,
    kappa_lambda: Vec<f64>,
    kappa_z: Vec<f64>,
    tau: Vec<f64>,
    /// The AO core Hamiltonian, and S^x over every atom.
    h: Vec<f64>,
    s_x: Vec<f64>,
    /// λ^z's and z's CI rows, root-major, and their Θ, `R × R`.
    rows: [(Vec<f64>, Vec<f64>); 2],
}

#[allow(
    clippy::too_many_lines,
    reason = "the fixture, then the seeded directions"
)]
fn shared() -> Shared {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data.join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2o_631g_sa2_unequal")
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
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
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let read = |key: &str| {
        let file = case["arrays"][key].as_str().expect("the array's file");
        fb_io::npy::read_npy(&data.join(file))
            .expect("the array")
            .data
    };
    let pyscf = read("c");
    let order = pyscf_rows(&basis);
    let rows = order.len();
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..pyscf.len() / rows {
            c[to + rows * i] = pyscf[from + rows * i];
        }
    }
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (n_core, n_act) = (size("ncore"), size("ncas"));
    let n_mo = c.len() / rows;
    let electrons: Vec<usize> = (case["nelecas"].as_array().expect("nelecas").iter())
        .map(|e| e.as_f64().expect("a count") as usize)
        .collect();
    let alpha = StringSet::new(n_act, electrons[0]).unwrap();
    let beta = StringSet::new(n_act, electrons[1]).unwrap();
    let dim = alpha.count() * beta.count();
    let weights: Vec<f64> = (case["weights"].as_array().expect("weights").iter())
        .map(|w| w.as_f64().expect("a weight"))
        .collect();
    let r = weights.len();
    let roots = read("ci")[..r * dim].to_vec();
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for s in 0..=p {
            let v = packed[p * (p + 1) / 2 + s];
            metric[p + q * s] = v;
            metric[s + q * p] = v;
        }
    }
    // A direction's CI rows off both roots, and its Θ antisymmetric.
    let direction = |seed: u64| {
        let mut d = seeded(seed, r * dim);
        for k in 0..r {
            for s in 0..r {
                let c_s = &roots[s * dim..][..dim];
                let on: f64 = (d[k * dim..][..dim].iter().zip(c_s))
                    .map(|(x, y)| x * y)
                    .sum();
                for (x, y) in d[k * dim..][..dim].iter_mut().zip(c_s) {
                    *x -= on * y;
                }
            }
        }
        (d, generator(seed + 1, r, -1.0))
    };
    let rows = [direction(SEED + 3), direction(SEED + 5)];
    let n = dims.n_ao;
    let charges = point_charges(&molecule);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for t in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + t] + potential[p * (p + 1) / 2 + t];
            h[p + n * t] = v;
            h[t + n * p] = v;
        }
    }
    let atoms = 0..molecule.natoms() as usize;
    let mut s_x = vec![0.0; 3 * atoms.len() * n * n];
    overlap_derivative_into(&basis, atoms, &mut s_x);
    Shared {
        basis,
        aux,
        dims,
        metric,
        n_mo,
        n_core,
        n_act,
        c,
        roots,
        weights,
        alpha,
        beta,
        kappa_lambda: generator(SEED, n_mo, -1.0),
        kappa_z: generator(SEED + 1, n_mo, -1.0),
        tau: generator(SEED + 2, n_mo, 1.0),
        h,
        s_x,
        rows,
    }
}

/// A direction's CI generator A as a dense `dim × dim` matrix, column-major:
/// `Σ_r (d_r c_rᵀ − c_r d_rᵀ) + Σ_rs c_s Θ_sr c_rᵀ`.
fn dense(s: &Shared, (d, theta): &(Vec<f64>, Vec<f64>)) -> Vec<f64> {
    let dim = s.roots.len() / s.weights.len();
    let r = s.weights.len();
    let mut a = vec![0.0; dim * dim];
    for k in 0..r {
        let (c_k, d_k) = (&s.roots[k * dim..][..dim], &d[k * dim..][..dim]);
        for j in 0..dim {
            for i in 0..dim {
                a[i + dim * j] += d_k[i] * c_k[j] - c_k[i] * d_k[j];
                for l in 0..r {
                    a[i + dim * j] += s.roots[l * dim + i] * theta[l + r * k] * c_k[j];
                }
            }
        }
    }
    a
}

/// `A v` for a dense `dim × dim` A.
fn act(a: &[f64], v: &[f64]) -> Vec<f64> {
    let dim = v.len();
    (0..dim)
        .map(|i| (0..dim).map(|j| a[i + dim * j] * v[j]).sum())
        .collect()
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Got>,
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

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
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
        lock_eri_and_gpu0(budget);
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

/// The five pieces of one call, in [`Pieces`]' order.
type Five = [Vec<f64>; 5];

/// One comparison: what, the value, the reference and the largest summand
/// of either.
struct Check {
    what: String,
    got: Vec<f64>,
    want: Vec<f64>,
    summand: f64,
}

/// A weighted sum of piece sets and each piece's largest summand.
struct Sum {
    value: Five,
    summand: [f64; 5],
}

impl Sum {
    fn new(template: Five) -> Sum {
        let mut value = template;
        value.iter_mut().for_each(|v| v.fill(0.0));
        Sum {
            value,
            summand: [0.0; 5],
        }
    }

    fn add(&mut self, weight: f64, f: &Five) {
        for (k, piece) in f.iter().enumerate() {
            self.summand[k] = self.summand[k].max(weight.abs() * largest(piece));
            for (v, x) in self.value[k].iter_mut().zip(piece) {
                *v += weight * x;
            }
        }
    }
}

/// The five pieces' names, in [`Pieces`]' order.
const NAMES: [&str; 5] = [
    "three_center",
    "cross_coulomb",
    "cross_exchange",
    "cross_active",
    "w",
];
/// The connection's five pieces' names, in [`Connection`]'s order.
const CONNECTION: [&str; 5] = ["second", "fock", "twice", "density", "weight"];

/// Each piece of `got` against `want`, into `checks`.
fn compare(what: &str, names: &[&str; 5], got: &Sum, want: &Sum, checks: &mut Vec<Check>) {
    for (k, name) in names.iter().enumerate() {
        checks.push(Check {
            what: format!("{what} {name}"),
            got: got.value[k].clone(),
            want: want.value[k].clone(),
            summand: got.summand[k].max(want.summand[k]),
        });
    }
}

/// What the probe leaves: every comparison.
struct Got {
    spans: Option<(Spans, exy::Spans)>,
    h: DeviceBuf<f64>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    moved: DeviceBuf<f64>,
    kappa_lambda: DeviceBuf<f64>,
    kappa_z: DeviceBuf<f64>,
    along: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    checks: Vec<Check>,
}

fn five(s: &Shared) -> Five {
    let n3 = 3 * s.basis.natoms() as usize;
    let q = s.dims.n_aux;
    [
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; q * q],
    ]
}

/// The connection's five pieces: three `3 n_atom × 3 n_atom`, then D^AO
/// and W, `n_ao²` each.
fn five_connection(s: &Shared) -> Five {
    let n3 = 3 * s.basis.natoms() as usize;
    let n = s.dims.n_ao;
    [
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n * n],
        vec![f64::NAN; n * n],
    ]
}

fn connection_pieces(f: &mut Five) -> Connection<'_> {
    let [second, fock, twice, density, weight] = f;
    Connection {
        second,
        fock,
        twice,
        density,
        weight,
    }
}

fn pieces(f: &mut Five) -> Pieces<'_> {
    let [three_center, cross_coulomb, cross_exchange, cross_active, w] = f;
    Pieces {
        three_center,
        cross_coulomb,
        cross_exchange,
        cross_active,
        w,
    }
}

/// An RDM pair on the host.
type Rdms = (Vec<f64>, Vec<f64>);

/// `x + scale y` over both RDMs.
fn plus(x: &Rdms, scale: f64, y: &Rdms) -> Rdms {
    (
        combine(&[(1.0, &x.0), (scale, &y.0)]),
        combine(&[(1.0, &x.1), (scale, &y.1)]),
    )
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = Got;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Got> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let explicit =
            hessian_explicit::rotated_least(&s.dims, &s.aux, (s.n_mo, s.n_core, s.n_act), 1);
        let connection = exy::least(&s.dims, s.n_mo);
        on.bytes(
            EriS,
            explicit.0.max(connection.0),
            explicit.1.max(connection.1),
        );
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Got> {
        let (n, m, a) = (s.dims.n_ao, s.n_mo, s.n_act);
        let vectors = 2 * s.roots.len();
        let dim = s.roots.len() / s.weights.len();
        let n_atom = s.basis.natoms() as usize;
        let spans = Spans::new(&s.dims, n_atom, (m, s.n_core, a), 1).with_rotation();
        let (gpu0, pinned) = spans.gpu0();
        let (mut device, mut pinned_layout) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(gpu0);
        let _: Span<u8> = pinned_layout.span(pinned);
        let connection = exy::Spans::new(
            (&mut device, &mut pinned_layout),
            &s.dims,
            n_atom,
            (m, s.n_core, a),
            1,
        )
        .with_rotation(&mut device);
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned_layout.bytes());
        lock_eri_and_gpu0(budget);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Got {
            spans: Some((spans, connection)),
            h: budget.device(0, n * n),
            sets: Some(sets),
            c: budget.device(0, n * m),
            moved: budget.device(0, n * m),
            kappa_lambda: budget.device(0, m * m),
            kappa_z: budget.device(0, m * m),
            along: budget.device(0, m * m),
            product: budget.device(0, m * m),
            vectors: budget.device(0, vectors),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(budget.pinned(0, (n * m).max(n * n).max(vectors).max(a.pow(4)))),
            strings: Some(budget.pinned(0, strings)),
            checks: Vec::new(),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the RDMs, the runs, then the references"
    )]
    fn compute(
        out: &mut Got,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, m, nc, a) = (s.dims.n_ao, s.dims.n_aux, s.n_mo, s.n_core, s.n_act);
        let o = nc + a;
        let r = s.weights.len();
        let dim = s.roots.len() / r;
        let eri = view.read(EriS);
        let bases = (&s.basis, &s.aux);
        let fit = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let (spans, connection_spans) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let mut connection = connection_spans.carve(lease);
        let (span_a, span_b) = out.sets.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, span_a), &s.alpha),
            DeviceStringSet::new(lease.device(0, span_b), &s.beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        strings = (sets.0)
            .upload(held.gpu(0).stream(), &s.alpha, strings)?
            .sync()?;
        strings = (sets.1)
            .upload(held.gpu(0).stream(), &s.beta, strings)?
            .sync()?;
        out.strings = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        let (mut store, mut partner) = (vec![0.0; q * o * m], vec![0.0; q * o * m]);
        let mut checks = Vec::new();

        // rdm12 of `vectors` at `weights`, on the host.
        let mut rdms = |held: &mut Held<'_>,
                        staging: PinnedBuf<f64>,
                        weights: &[f64],
                        vectors: &[f64]|
         -> Result<(PinnedBuf<f64>, Rdms)> {
            let staging = upload(held, vectors, &mut out.vectors, staging)?;
            let gpu = held.gpu(0);
            rdm::rdm12(
                gpu,
                (&sets.0, &sets.1),
                CiLayout::Full,
                weights,
                &part(&out.vectors, 0, vectors.len()),
                &mut out.gamma,
                &mut out.gamma2,
                &mut out.rdm_scratch,
            )?;
            let staging = gpu.stream().download(staging, &out.gamma)?.sync()?;
            let g = staging[..a * a].to_vec();
            let staging = gpu.stream().download(staging, &out.gamma2)?.sync()?;
            let g2 = staging[..a.pow(4)].to_vec();
            Ok((staging, (g, g2)))
        };
        // `Σ_k scale_k v_k` root by root, each `v_k` R root-major vectors.
        let along = |terms: &[(f64, &[f64])]| combine(terms);

        // The CI rows: ḡ, T̄_λ, T̄_z, and g_st from `ci_rows`.
        let (back, gbar) = rdms(held, staging, &s.weights, &s.roots)?;
        staging = back;
        let generators = [dense(s, &s.rows[0]), dense(s, &s.rows[1])];
        let on_roots = |g: &[f64], of: &[f64]| -> Vec<f64> {
            (0..r).flat_map(|k| act(g, &of[k * dim..][..dim])).collect()
        };
        let lam = on_roots(&generators[0], &s.roots);
        let zed = on_roots(&generators[1], &s.roots);
        let curvature = combine(&[
            (0.5, &on_roots(&generators[0], &zed)),
            (0.5, &on_roots(&generators[1], &lam)),
        ]);
        let mut transitions = Vec::new();
        for row in [&lam, &zed] {
            let (back, up) = rdms(
                held,
                staging,
                &s.weights,
                &along(&[(1.0, &s.roots), (1.0, row)]),
            )?;
            let (back, down) = rdms(
                held,
                back,
                &s.weights,
                &along(&[(1.0, &s.roots), (-1.0, row)]),
            )?;
            staging = back;
            let half = plus(&up, -1.0, &down);
            transitions.push((
                half.0.iter().map(|x| 0.5 * x).collect::<Vec<_>>(),
                half.1.iter().map(|x| 0.5 * x).collect::<Vec<_>>(),
            ));
        }
        let (t_lambda, t_z) = (transitions[0].clone(), transitions[1].clone());
        let (mut up, mut down) = (vec![0.0; 2 * r * dim], vec![0.0; 2 * r * dim]);
        let directions = (
            (&s.rows[0].0[..], &s.rows[0].1[..]),
            (&s.rows[1].0[..], &s.rows[1].1[..]),
        );
        densities::ci_rows(&s.roots, directions.0, directions.1, (&mut up, &mut down));
        let halves: Vec<f64> = (0..2)
            .flat_map(|_| s.weights.iter().map(|w| 0.5 * w))
            .collect();
        let (back, g_up) = rdms(held, staging, &halves, &up)?;
        let (back, g_down) = rdms(held, back, &halves, &down)?;
        staging = back;
        let g_st = plus(&g_up, -1.0, &g_down);
        for h in [H, 0.5 * H] {
            let (mut want, mut summand) = ((vec![0.0; a * a], vec![0.0; a.pow(4)]), [0.0_f64; 2]);
            for &(sa, ta, weight) in &CORNERS {
                let path = along(&[
                    (1.0, &s.roots),
                    (sa * h, &lam),
                    (ta * h, &zed),
                    (sa * ta * h * h, &curvature),
                ]);
                let (back, at) = rdms(held, staging, &s.weights, &path)?;
                staging = back;
                let scale = weight / (h * h);
                summand[0] = summand[0].max(scale.abs() * largest(&at.0));
                summand[1] = summand[1].max(scale.abs() * largest(&at.1));
                want = plus(&want, scale, &at);
            }
            for (k, (got, want)) in [(&g_st.0, want.0), (&g_st.1, want.1)]
                .into_iter()
                .enumerate()
            {
                checks.push(Check {
                    what: format!("the CI rows {} at h = {h}", ["γ", "Γ"][k]),
                    got: got.clone(),
                    want,
                    summand: summand[k],
                });
            }
        }

        // The runs, through `FirstOrder::explicit`.
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.kappa_lambda, &mut out.kappa_lambda, staging)?;
        staging = upload(held, &s.kappa_z, &mut out.kappa_z, staging)?;
        let along_m = combine(&[(1.0, &s.kappa_lambda), (1.0, &s.tau)]);
        staging = upload(held, &along_m, &mut out.along, staging)?;
        staging = upload(held, &s.h, &mut out.h, staging)?;
        // F^[x], every stack zero on both sides (module docs).
        let zero = vec![0.0; s.s_x.len() / (n * n) * m * m];
        let mut spare = five(s);
        let mut eval = |held: &mut Held<'_>, density: FirstOrder<'_>| -> Result<Five> {
            let mut f = five(s);
            density.explicit(
                &mut tenants,
                &eri.manager,
                (&s.dims, bases),
                held,
                (nc, a),
                fit,
                (&mut store, &mut partner),
                (pieces(&mut f), pieces(&mut spare)),
            )?;
            Ok(f)
        };
        let half_g_st = (
            g_st.0.iter().map(|x| 0.5 * x).collect::<Vec<_>>(),
            g_st.1.iter().map(|x| 0.5 * x).collect::<Vec<_>>(),
        );
        let ci_side = plus(&gbar, 1.0, &t_lambda);
        let base = (&gbar.0[..], &gbar.1[..]);
        let transition = (&t_z.0[..], &t_z.1[..]);
        let mut got = Sum::new(five(s));
        for &(k, we, _) in &STENCIL {
            if we == 0.0 {
                continue;
            }
            let gpu = held.gpu(0);
            densities::displace(
                gpu,
                (part(&out.c, 0, n * m), part(&out.along, 0, m * m)),
                k * H,
                &mut out.moved,
            )?;
            gpu.stream().sync()?;
            let density = FirstOrder::rotation(
                part(&out.moved, 0, n * m),
                part(&out.kappa_z, 0, m * m),
                base,
                transition,
            );
            got.add(we / H, &eval(held, density)?);
        }
        let c = part(&out.c, 0, n * m);
        let half = (&half_g_st.0[..], &half_g_st.1[..]);
        let side = FirstOrder::rotation(
            c,
            part(&out.kappa_z, 0, m * m),
            (&ci_side.0, &ci_side.1),
            half,
        );
        got.add(1.0, &eval(held, side)?);
        let gpu = held.gpu(0);
        densities::product(
            gpu,
            (
                part(&out.kappa_lambda, 0, m * m),
                part(&out.kappa_z, 0, m * m),
            ),
            &mut out.product,
        )?;
        gpu.stream().sync()?;
        let product = FirstOrder::rotation(c, part(&out.product, 0, m * m), base, half);
        got.add(1.0, &eval(held, product)?);

        // The connection run, through `k2::connection`, along K_λ alone.
        let mut spare_connection = five_connection(s);
        let mut connect = |held: &mut Held<'_>, density: FirstOrder<'_>| -> Result<Five> {
            let mut f = five_connection(s);
            k2::connection(
                &mut connection,
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                (nc, a),
                (part(&out.h, 0, n * n), &s.s_x),
                (&density, (&zero, &zero)),
                (
                    connection_pieces(&mut f),
                    connection_pieces(&mut spare_connection),
                ),
            )?;
            Ok(f)
        };
        let mut got_connection = Sum::new(five_connection(s));
        for &(k, _, wc) in &STENCIL {
            let gpu = held.gpu(0);
            densities::displace(
                gpu,
                (part(&out.c, 0, n * m), part(&out.kappa_lambda, 0, m * m)),
                k * H,
                &mut out.moved,
            )?;
            gpu.stream().sync()?;
            let density = FirstOrder::rotation(
                part(&out.moved, 0, n * m),
                part(&out.kappa_z, 0, m * m),
                base,
                transition,
            );
            got_connection.add(wc / H, &connect(held, density)?);
        }
        let side = FirstOrder::rotation(
            c,
            part(&out.kappa_z, 0, m * m),
            (&ci_side.0, &ci_side.1),
            half,
        );
        got_connection.add(1.0, &connect(held, side)?);
        let product = FirstOrder::rotation(c, part(&out.product, 0, m * m), base, half);
        got_connection.add(1.0, &connect(held, product)?);

        // The reference, through `build` along the paths.
        let mut build = |held: &mut Held<'_>,
                         staging: PinnedBuf<f64>,
                         c: &[f64],
                         (g, g2, omega): (&[f64], &[f64], f64)|
         -> Result<(PinnedBuf<f64>, Five)> {
            let staging = upload(held, c, &mut out.c, staging)?;
            let mut f = five(s);
            tenants.build(
                &eri.manager,
                (&s.dims, bases),
                held,
                (part(&out.c, 0, n * m), m),
                (nc, a),
                (g, g2, omega),
                fit,
                (&mut store[..q * o * o], &mut partner[..q * o * o]),
                pieces(&mut f),
            )?;
            Ok((staging, f))
        };
        let scaled = |x: &[f64], by: f64| x.iter().map(|v| by * v).collect::<Vec<_>>();
        // The st order: the exponential's ½ {K_λ, K_z}, and τ K_z.
        let second = combine(&[
            (0.5, &times(&s.kappa_lambda, &s.kappa_z, m)),
            (0.5, &times(&s.kappa_z, &s.kappa_lambda, m)),
            (1.0, &times(&s.tau, &s.kappa_z, m)),
        ]);
        let along_m = combine(&[(1.0, &s.kappa_lambda), (1.0, &s.tau)]);
        let mut want = Sum::new(five(s));
        for &(sk, ws) in &FIVE {
            for &(tk, wt) in &FIVE {
                let (sh, th) = (sk * H, tk * H);
                let path = combine(&[(sh, &along_m), (th, &s.kappa_z), (sh * th, &second)]);
                let (back, f) = build(
                    held,
                    staging,
                    &moved(&s.c, n, m, &path),
                    (&gbar.0, &gbar.1, 1.0),
                )?;
                staging = back;
                want.add(ws * wt / (H * H), &f);
            }
        }
        for (generator_m, t) in [(&along_m, &t_z), (&s.kappa_z, &t_lambda)] {
            for &(k, w) in &FIVE {
                let c = moved(&s.c, n, m, &scaled(generator_m, k * H));
                let (back, f) = build(held, staging, &c, (&t.0, &t.1, 0.0))?;
                staging = back;
                want.add(w / H, &f);
            }
        }
        let (back, f) = build(held, staging, &s.c, (&g_st.0, &g_st.1, 0.0))?;
        staging = back;
        want.add(1.0, &f);
        compare("∂_λ 𝔡_z·λ^z + 𝔡_z ∘ τ^z", &NAMES, &got, &want, &mut checks);

        // The connection's reference, through `exy`'s `build` at
        // C ((1 + s K_λ)(1 + t K_z) + st W), W = −½ [K_λ, K_z]: the
        // exponential's st order, orthonormal but at O(s², t²).
        let mut build_connection = |held: &mut Held<'_>,
                                    staging: PinnedBuf<f64>,
                                    c: &[f64],
                                    (g, g2, omega): (&[f64], &[f64], f64)|
         -> Result<(PinnedBuf<f64>, Five)> {
            let staging = upload(held, c, &mut out.c, staging)?;
            let mut f = five_connection(s);
            connection.build(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.c, 0, n * m), m),
                (nc, a),
                (g, g2, omega),
                part(&out.h, 0, n * n),
                (&s.s_x, &zero),
                connection_pieces(&mut f),
            )?;
            Ok((staging, f))
        };
        let w = combine(&[
            (-0.5, &times(&s.kappa_lambda, &s.kappa_z, m)),
            (0.5, &times(&s.kappa_z, &s.kappa_lambda, m)),
        ]);
        let mut want_connection = Sum::new(five_connection(s));
        for &(sk, _, ws) in &STENCIL {
            for &(tk, _, wt) in &STENCIL {
                let (sh, th) = (sk * H, tk * H);
                // (1 + s K_λ)(1 + t K_z) + st W − 1.
                let path = combine(&[
                    (sh, &s.kappa_lambda),
                    (th, &s.kappa_z),
                    (sh * th, &times(&s.kappa_lambda, &s.kappa_z, m)),
                    (sh * th, &w),
                ]);
                let (back, f) = build_connection(
                    held,
                    staging,
                    &moved(&s.c, n, m, &path),
                    (&gbar.0, &gbar.1, 1.0),
                )?;
                staging = back;
                want_connection.add(ws * wt / (H * H), &f);
            }
        }
        for (generator_m, t) in [(&s.kappa_lambda, &t_z), (&s.kappa_z, &t_lambda)] {
            for &(k, _, w) in &STENCIL {
                let c = moved(&s.c, n, m, &scaled(generator_m, k * H));
                let (back, f) = build_connection(held, staging, &c, (&t.0, &t.1, 0.0))?;
                staging = back;
                want_connection.add(w / H, &f);
            }
        }
        let (back, f) = build_connection(held, staging, &s.c, (&g_st.0, &g_st.1, 0.0))?;
        staging = back;
        want_connection.add(1.0, &f);
        compare(
            "∂_λ 𝔡_z·λ^z's connection",
            &CONNECTION,
            &got_connection,
            &want_connection,
            &mut checks,
        );
        out.checks = checks;
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

fn largest(x: &[f64]) -> f64 {
    assert!(x.iter().all(|v| v.is_finite()), "not finite");
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// The CI rows and the two parts' explicit pass against their paths' st
/// coefficients, over one run.
///
/// Slow (`docs/testing.md`, "Slow cases"): the second-order paths over every
/// coordinate; `the_explicit_pass_is_the_paths_derivative` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_order_parts_are_the_paths_st_coefficients() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let shared = shared();
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    for check in &plan.output(Probe).checks {
        let gap =
            (check.got.iter().zip(&check.want)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!(
            "{}: {gap:.2e} of the largest summand {:.3e}, the value's max {:.3e} (bar {BAR:.0e} relative)",
            check.what,
            check.summand,
            largest(&check.got)
        );
        assert!(
            gap <= BAR * check.summand,
            "{} is off by {gap:e} against {:e}",
            check.what,
            check.summand
        );
    }
}
