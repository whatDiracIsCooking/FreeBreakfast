//! `fb_mcscf::nevpt2::tangent` (tier 4): `builders_tangent`, the forward
//! tangent of the functional E(h, B, c)'s builders and of f's inactive
//! blocks, and `qd_builders_tangent`, the same over a state average with
//! its weight slot, on `nevpt2_adjoint_device.rs`'s point:
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), 3 core
//! and 17 virtual orbitals, at its converged orbitals with the correlated
//! core (orbitals 1 and 2) and the virtuals each mixed by a fixed random
//! rotation (`MIXED_SEEDS`), the CI vectors `fb_ci`'s solver's two lowest
//! roots over the host's integrals, each one's sign fixed by its largest
//! element, all-electron; the single state is root 0, and the state
//! averages (`AVERAGES`) take both at equal weights, 0.5 / 0.5, and at
//! unequal ones, 0.6 / 0.4. `n2_ccpvdz_cas44_casscf_df`, `h6_631g_sa2`
//! and `h2co_ccpvdz_sa2_weighted` commit no C, h_AO or AO B, so no
//! (h, B, c) can be moved on them (the split of #3323). One plan of two
//! steps, as
//! `nevpt2_adjoint_device.rs`'s: one builds the manager's B, and a probe
//! carries B and h to the orbitals on the host, solves the CASCI there and
//! runs the builders and their tangent.
//!
//! Every output is read through the public views a reader has:
//! [`Built::inputs`]' h1e, h2e, the three `h1e_v_*`, dm1, dm2, dm3, f3ca
//! and f3ac, [`Built::blocks`]' five, B_cc, B_vv's diagonal and ε, and
//! f's two blocks (`NAMES`).
//!
//! - **The value is the builders' and its f the host's**: the value's
//!   arrays against `adjoint::builders`' on the same point, every double,
//!   and ε, within 1e-12 of the largest element (the same calls, so
//!   bitwise in fact); f_core and f_virt against the host's
//!   `f_pq = F^I_pq + Σ_L B_L,pq g_L − ½ Σ_tu γ_tu (pt|uq)` from the same
//!   h_MO, B_MO and `rdm12`'s γ, within 1e-12 of the largest (the same sums
//!   in another order; #3315's Φ, which the issue named, is not built).
//! - **Each output's tangent against the five-point difference of the
//!   value** along two random directions (`TAKEN`'s, `direction`): each
//!   output contracted with a fixed random unit weight (`weight`), its
//!   tangent's ⟨w, ṫ⟩ against the committed difference of ⟨w, value⟩
//!   (`tests/data/nevpt2_tangent_device_fd.json`), within 1e-7 of
//!   `Σ_i |w_i ṫ_i|`, the largest the sum's terms make it. A projection
//!   keeps the reference a few hundred numbers, against tens of thousands
//!   elementwise; a wrong element moves it by its own size times a random
//!   weight. The guard is every output's ⟨w, value⟩ at the undisplaced
//!   point, within 1e-10. **The step and the bar**: every output is a
//!   polynomial of degree at most four in the step (B², γ B², dm3 quadratic
//!   in c, f3 quadratic in c and in B), so the five-point stencil's
//!   truncation is zero and only its rounding is left, `~ ε |value| / h`,
//!   measured in the generator's doc; the bar is the design page's for a
//!   tangent (`docs/nevpt2_hessian.md`, "The bars").
//! - **The δ's tangent is zero**: a constant.
//! - **Linearity**: the tangent along the sum of the two directions, a
//!   third direction of the same call, against the sum of their tangents,
//!   every element within 1e-12 of the output's largest.
//!
//! Over a state average every output is read as the walks and κ_oo read
//! it (`qd_names`): the shared ones with γ_SA, ε_SA and f^SA's blocks, and
//! each entry of `QdBuilt::pairs`, a root's own RDMs on the diagonal and a
//! pair's transition dm1, dm2 and dm3 off it.
//!
//! - **The value's γ_SA is Σ_r w_r γ_r** of its roots' own dm1, and f^SA's
//!   blocks the host's at it, within 1e-12 of the largest element.
//! - **Each output's tangent against the five-point difference**, as for
//!   one state, along the same two directions of (h, B) with every root's
//!   vector moved by a random direction (raw, unnormalized), at each
//!   average, within 1e-7 of `Σ_i |w_i ṫ_i|`; the outputs are again
//!   polynomials of degree at most four in the step (γ_SA quadratic in the
//!   roots), so the stencil is exact but for rounding.
//! - **Along ẇ alone** (ḣ = Ḃ = ċ = 0, ẇ = `W_DOT`, summing to 0): every
//!   output's tangent against half the difference of the value at w + ẇ
//!   and w − ẇ, elementwise within 1e-9 of the larger of the two's largest
//!   element. The builders are linear in w at fixed (h, B, c), so this
//!   difference is exact in arithmetic, no approximation, and is taken in
//!   the test; γ_SA's, ε_SA's and f^SA's are not empty.
//! - **At one root of weight 1** the shared outputs are `builders_tangent`'s
//!   but the shared dm2, dm3, f3ca and f3ac, which a state average leaves
//!   zero and no walk reads, and the root's own RDMs its dm1, dm2, dm3,
//!   f3ca and f3ac, the value's and along the first two directions, within
//!   1e-12 of the largest element (the same calls, so bitwise in fact).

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
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::Solver as CiSolver;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, pair_columns};

use fb_mcscf::nevpt2::adjoint::{Functional, builders};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::tangent::{
    Outputs, QdOutputs, builders_tangent, qd_builders_tangent, qd_outputs_len,
};

use crate::common;

use common::fd;

/// The value against the builders' and the host's, and the linearity, of
/// the largest element.
const BAR: f64 = 1e-12;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The seeds of the correlated core's and the virtuals' rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The CASCI's relative residual and its iterations.
const CI_TOLERANCE: f64 = 1e-12;
const CI_ITERATIONS: usize = 200;
/// The active electrons of each spin.
const ELECTRONS: (usize, usize) = (2, 2);

const TEST: &str = "nevpt2_tangent_device";
/// The step, the weights' seed and the directions' the reference was taken
/// at.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.0625,
    seed: 3344,
    directions: [34_441, 34_442],
};
/// ⟨w, ṫ⟩ against the difference, relative to `Σ |w_i ṫ_i|`.
const DIFFERENCE: f64 = 1e-7;
/// Every ⟨w, value⟩ at the undisplaced point against the stored ones.
const GUARD: f64 = 1e-10;
/// The reference's single-state case.
const CASE: &str = "builders";
/// The CASCI's roots the state averages take, root 0 the single state's.
const ROOTS: usize = 2;
/// The state averages, by their case in the reference.
const AVERAGES: [(&str, [f64; ROOTS]); 2] = [("equal", [0.5, 0.5]), ("unequal", [0.6, 0.4])];
/// The weight direction, summing to 0, of the check along ẇ alone.
const W_DOT: [f64; ROOTS] = [0.25, -0.25];
/// The tangent along ẇ alone against the difference of the value at
/// w ± ẇ, relative to the larger of the two's largest element.
const WEIGHT_BAR: f64 = 1e-9;

/// The outputs read, in order.
const NAMES: [&str; 20] = [
    "h1e",
    "h2e",
    "h1e_v_sr",
    "h1e_v_si",
    "h1e_v_sir",
    "dm1",
    "dm2",
    "dm3",
    "f3ca",
    "f3ac",
    "B_aa",
    "B_ca",
    "B_va",
    "B_cv",
    "B_vc",
    "B_cc",
    "B_vv's diagonal",
    "ε",
    "f_core",
    "f_virt",
];

/// The state average's outputs read, in order, over `roots` roots: the
/// shared ones, then each entry of `QdBuilt::pairs`, row-major, a root's
/// own dm1, dm2, dm3, f3ca and f3ac on the diagonal and a pair's
/// transition dm1, dm2 and dm3 off it.
fn qd_names(roots: usize) -> Vec<String> {
    let mut names: Vec<String> = [
        "h1e",
        "h2e",
        "h1e_v_sr",
        "h1e_v_si",
        "h1e_v_sir",
        "γ_SA",
        "B_aa",
        "B_ca",
        "B_va",
        "B_cv",
        "B_vc",
        "B_cc",
        "B_vv's diagonal",
        "ε_SA",
        "f^SA_core",
        "f^SA_virt",
    ]
    .map(str::to_owned)
    .to_vec();
    for k in 0..roots * roots {
        let (i, j) = (k / roots, k % roots);
        let rdms: &[&str] = match i == j {
            true => &["dm1", "dm2", "dm3", "f3ca", "f3ac"],
            false => &["dm1", "dm2", "dm3"],
        };
        names.extend(rdms.iter().map(|r| format!("({i}, {j})'s {r}")));
    }
    names
}

/// A direction of (h, B, c): h symmetric `n_mo²`, each B_L symmetric over
/// its orbital pair in B_MO's `[p][q][Q]` layout, and the CI vector's.
struct Direction {
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

/// `seed`'s direction over `m` orbitals, `q` aux functions and `dim`
/// determinants, as `nevpt2_adjoint_device.rs`'s.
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

/// The weight output `k` of [`NAMES`] is contracted with, `len` long.
fn weight(k: usize, len: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed * 100 + k as u64, len)
}

/// Each output's ⟨w, ·⟩.
fn project(outputs: &[Vec<f64>]) -> Vec<f64> {
    outputs
        .iter()
        .enumerate()
        .map(|(k, o)| weight(k, o.len()).iter().zip(o).map(|(w, x)| w * x).sum())
        .collect()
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

/// The functional, all-electron.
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

/// Outputs read back, one array each.
type Arrays = Vec<Vec<f64>>;

/// The probe's buffers on gpu0, and what it read back.
struct ProbeOutput {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    /// The roots, `ROOTS × dim`, root 0 the single state's.
    vectors: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    value: DeviceBuf<f64>,
    tangents: DeviceBuf<f64>,
    /// The directions, stacked: ḣ, Ḃ and ċ.
    dots: (DeviceBuf<f64>, DeviceBuf<f64>, DeviceBuf<f64>),
    /// The displaced h_MO, B_MO and vector of the stencil.
    moved: (DeviceBuf<f64>, DeviceBuf<f64>, DeviceBuf<f64>),
    scratch: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    ci: Option<CiSolver>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    /// The host's h_MO and B_MO, `[p][q]` and `[p][q][Q]`.
    host_h: Vec<f64>,
    host_b: Vec<f64>,
    /// rdm12's γ of the vector.
    gamma_host: Vec<f64>,
    /// `builders`' arrays and ε, and the value's arrays, every double.
    forward: (Vec<f64>, Vec<f64>),
    value_arrays: Vec<f64>,
    /// The value's outputs and each direction's, by [`NAMES`]; each
    /// direction's δ.
    got: Vec<Vec<f64>>,
    tangents_got: Vec<Vec<Vec<f64>>>,
    deltas: Vec<Vec<f64>>,
    /// The projections at the stencil, by direction, at −2h, −h, h and 2h.
    stencil: Vec<[Vec<f64>; 4]>,
    /// The state averages' value and tangents, every root's ċ a direction,
    /// zeros a direction long, and the moved roots.
    qd_value: DeviceBuf<f64>,
    qd_tangents: DeviceBuf<f64>,
    qd_c: DeviceBuf<f64>,
    qd_zero: DeviceBuf<f64>,
    qd_moved: DeviceBuf<f64>,
    /// By case: the value's outputs by [`qd_names`], each direction's, and
    /// the projections at the stencil.
    qd_got: BTreeMap<String, Vec<Vec<f64>>>,
    qd_tangents_got: BTreeMap<String, Vec<Vec<Vec<f64>>>>,
    qd_stencil: BTreeMap<String, Vec<[Vec<f64>; 4]>>,
    /// By case: the tangent along ẇ alone, and half the difference of the
    /// value at w + ẇ and w − ẇ.
    weight_tangent: BTreeMap<String, (Arrays, Arrays)>,
    /// At one root of weight 1, the value and each direction: the shared
    /// outputs by [`NAMES`], and the root's own dm1, dm2, dm3, f3ca, f3ac.
    one_root: Vec<(Arrays, Arrays)>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The head `len` of `device` down through `staging`.
fn download(
    gpu: &GpuResources,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let end = gpu.stream().download(end, &part(device, 0, len))?.sync()?;
    let got = end[..len].to_vec();
    *staging = Some(end);
    Ok(got)
}

/// `host` up into the head of `device` through `staging`.
fn upload(
    gpu: &GpuResources,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut end = staging.take().expect("the staging is home");
    end[..host.len()].copy_from_slice(host);
    let end = gpu
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), end)?
        .sync()?;
    *staging = Some(end);
    Ok(())
}

/// Every output of `o` by [`NAMES`], down.
fn outputs(
    gpu: &GpuResources,
    o: &Outputs<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<Vec<f64>>> {
    let (inputs, blocks) = (o.built.inputs(), o.built.blocks());
    let mut out = Vec::new();
    for p in [
        inputs.h1e,
        inputs.h2e,
        inputs.h1e_v_sr,
        inputs.h1e_v_si,
        inputs.h1e_v_sir,
        inputs.dm1,
        inputs.dm2,
        inputs.dm3,
        inputs.f3ca,
        inputs.f3ac,
        blocks.aa,
        blocks.ca,
        blocks.va,
        blocks.cv,
        blocks.vc,
        o.built.b_cc(),
        o.built.b_vv_diagonal(),
    ] {
        out.push(download(gpu, &p, p.len(), staging)?);
    }
    out.push(o.built.epsilon().to_vec());
    for p in [o.f_core, o.f_virt] {
        out.push(download(gpu, &p, p.len(), staging)?);
    }
    Ok(out)
}

/// Every output of the state average `o` over `roots` roots by
/// [`qd_names`], down.
fn qd_outputs(
    gpu: &GpuResources,
    o: &QdOutputs<'_>,
    roots: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<Vec<f64>>> {
    let built = &o.shared.built;
    let (inputs, blocks) = (built.inputs(), built.blocks());
    let mut out = Vec::new();
    for p in [
        inputs.h1e,
        inputs.h2e,
        inputs.h1e_v_sr,
        inputs.h1e_v_si,
        inputs.h1e_v_sir,
        inputs.dm1,
        blocks.aa,
        blocks.ca,
        blocks.va,
        blocks.cv,
        blocks.vc,
        built.b_cc(),
        built.b_vv_diagonal(),
    ] {
        out.push(download(gpu, &p, p.len(), staging)?);
    }
    out.push(built.epsilon().to_vec());
    for p in [o.shared.f_core, o.shared.f_virt] {
        out.push(download(gpu, &p, p.len(), staging)?);
    }
    for (k, e) in o.qd.pairs().iter().enumerate() {
        let mut rdms = vec![e.dm1, e.dm2, e.dm3];
        if k / roots == k % roots {
            rdms.extend([e.f3ca, e.f3ac]);
        }
        for p in rdms {
            out.push(download(gpu, &p, p.len(), staging)?);
        }
    }
    Ok(out)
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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let r = &s.reference;
        let (m, a, q) = (r.n_mo, r.n_act, s.dims.n_aux);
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
        let (need, host) = f.tangent_scratch(dim)?;
        let (m2, bq, len) = (m * m, m * m * q, f.outputs_len());
        let (vl, qlen) = (ROOTS * dim, qd_outputs_len(&f, ROOTS));
        let staging = [3 * bq, len, qlen, sizing.staging_len(), a.pow(4), host]
            .into_iter()
            .max()
            .unwrap_or(0);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            h_mo: dev(m2),
            b_mo: dev(bq),
            vectors: dev(vl),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            arrays: dev(f.arrays_len()),
            value: dev(len),
            tangents: dev(3 * len),
            dots: (dev(3 * m2), dev(3 * bq), dev(3 * dim)),
            moved: (dev(m2), dev(bq), dev(dim)),
            scratch: dev(need),
            tables: Some(tables),
            ci: Some(ci),
            staging: Some(budget.pinned(0, staging)),
            strings: Some(budget.pinned(0, strings)),
            host_h: Vec::new(),
            host_b: Vec::new(),
            gamma_host: Vec::new(),
            forward: (Vec::new(), Vec::new()),
            value_arrays: Vec::new(),
            got: Vec::new(),
            tangents_got: Vec::new(),
            deltas: Vec::new(),
            stencil: Vec::new(),
            qd_value: dev(qlen),
            qd_tangents: dev(2 * qlen),
            qd_c: dev(2 * vl),
            qd_zero: dev(bq.max(vl)),
            qd_moved: dev(vl),
            qd_got: BTreeMap::new(),
            qd_tangents_got: BTreeMap::new(),
            qd_stencil: BTreeMap::new(),
            weight_tangent: BTreeMap::new(),
            one_root: Vec::new(),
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
        let (m2, bq) = (m * m, m * m * q);
        let f = functional(&s.dims, r);
        let len = f.outputs_len();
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
        let gpu = held.gpu(0);
        upload(gpu, &out.host_h, &mut out.h_mo, &mut out.staging)?;
        upload(gpu, &out.host_b, &mut out.b_mo, &mut out.staging)?;

        // The CASCI's two lowest roots over the host's integrals, each
        // one's sign fixed by its largest element.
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
                let (tt, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
                host.eri(a0 + tt, a0 + u, a0 + v, a0 + w)
            })
            .collect();
        let staging = out.staging.take().expect("the staging is home");
        let staging = t
            .sigma
            .set_integrals(gpu.stream(), 0.0, &h_eff, &eri, staging)?
            .sync()?;
        out.staging = Some(staging);
        let mut solving = out.ci.take().expect("laid out once").carve(lease);
        let vl = ROOTS * dim;
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            None,
            &mut part_mut(&mut out.vectors, 0, vl),
        )?;
        println!(
            "the CASCI's roots: {:.12?} (E_core aside), ⟨S²⟩ {:.3?}, {} iterations",
            roots.energies, roots.spin_squares, roots.iterations
        );
        let gpu = held.gpu(0);
        let mut host_c = download(gpu, &out.vectors, vl, &mut out.staging)?;
        for root in host_c.chunks_mut(dim) {
            let largest = root
                .iter()
                .copied()
                .fold(0.0_f64, |l, x| if x.abs() > l.abs() { x } else { l });
            if largest < 0.0 {
                root.iter_mut().for_each(|x| *x = -*x);
            }
        }
        upload(gpu, &host_c, &mut out.vectors, &mut out.staging)?;
        let sets = (&t.sets.0, &t.sets.1);
        rdm::rdm12(
            gpu,
            sets,
            CiLayout::Full,
            &[1.0],
            &part(&out.vectors, 0, dim),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        out.gamma_host = download(gpu, &out.gamma, a * a, &mut out.staging)?;
        let integrals = (part(&out.h_mo, 0, m2), part(&out.b_mo, 0, bq));
        let vector = part(&out.vectors, 0, dim);

        // The builders alone.
        let total = f.arrays_len();
        let epsilon = builders(
            gpu,
            &f,
            integrals,
            sets,
            (&vector, Parity::None),
            &mut part_mut(&mut out.arrays, 0, total),
            &mut out.staging,
            &mut out.scratch,
        )?
        .epsilon()
        .to_vec();
        out.forward = (
            download(gpu, &out.arrays, total, &mut out.staging)?,
            epsilon,
        );

        // The value and the tangent along the two directions and their sum.
        let d = TAKEN.directions.map(|seed| direction(seed, m, q, dim));
        let sum =
            |x: &[f64], y: &[f64]| -> Vec<f64> { x.iter().zip(y).map(|(u, v)| u + v).collect() };
        let stacked = |of: fn(&Direction) -> &[f64]| -> Vec<f64> {
            let (x, y) = (of(&d[0]), of(&d[1]));
            [x.to_vec(), y.to_vec(), sum(x, y)].concat()
        };
        let (hd, bd, cd) = &mut out.dots;
        upload(gpu, &stacked(|d| &d.h), hd, &mut out.staging)?;
        upload(gpu, &stacked(|d| &d.b), bd, &mut out.staging)?;
        upload(gpu, &stacked(|d| &d.c), cd, &mut out.staging)?;
        out.value_arrays = {
            let mut value = part_mut(&mut out.value, 0, len);
            let mut tangents = part_mut(&mut out.tangents, 0, 3 * len);
            let (got, along) = builders_tangent(
                gpu,
                &f,
                integrals,
                sets,
                &vector,
                (
                    part(&out.dots.0, 0, 3 * m2),
                    part(&out.dots.1, 0, 3 * bq),
                    part(&out.dots.2, 0, 3 * dim),
                ),
                (&mut value, &mut tangents),
                &mut out.staging,
                &mut out.scratch,
            )?;
            out.got = outputs(gpu, &got, &mut out.staging)?;
            for o in &along {
                out.tangents_got.push(outputs(gpu, o, &mut out.staging)?);
                let delta = o.built.inputs().delta;
                out.deltas
                    .push(download(gpu, &delta, delta.len(), &mut out.staging)?);
            }
            drop(got);
            download(gpu, &value, total, &mut out.staging)?
        };

        // At one root of weight 1, along the first two directions.
        {
            let qlen = qd_outputs_len(&f, 1);
            let mut value = part_mut(&mut out.qd_value, 0, qlen);
            let mut tangents = part_mut(&mut out.qd_tangents, 0, 2 * qlen);
            let (got, along) = qd_builders_tangent(
                gpu,
                &f,
                &[1.0],
                integrals,
                sets,
                &vector,
                (
                    part(&out.dots.0, 0, 2 * m2),
                    part(&out.dots.1, 0, 2 * bq),
                    part(&out.dots.2, 0, 2 * dim),
                ),
                None,
                (&mut value, &mut tangents),
                &mut out.staging,
                &mut out.scratch,
            )?;
            for o in std::iter::once(&got).chain(&along) {
                let shared = outputs(gpu, &o.shared, &mut out.staging)?;
                let own = qd_outputs(gpu, o, 1, &mut out.staging)?.split_off(16);
                out.one_root.push((shared, own));
            }
        }

        // The state averages: the value and the tangent along the two
        // directions, every root moved, and along ẇ alone against half the
        // difference of the value at w ± ẇ, exact, the builders being
        // linear in w.
        let qlen = qd_outputs_len(&f, ROOTS);
        let dq = TAKEN.directions.map(|seed| direction(seed, m, q, vl));
        upload(
            gpu,
            &[dq[0].c.clone(), dq[1].c.clone()].concat(),
            &mut out.qd_c,
            &mut out.staging,
        )?;
        gpu.stream().zero(&mut out.qd_zero)?;
        let vectors = part(&out.vectors, 0, vl);
        for (case, weights) in AVERAGES {
            let mut value = part_mut(&mut out.qd_value, 0, qlen);
            let mut tangents = part_mut(&mut out.qd_tangents, 0, 2 * qlen);
            let (got, along) = qd_builders_tangent(
                gpu,
                &f,
                &weights,
                integrals,
                sets,
                &vectors,
                (
                    part(&out.dots.0, 0, 2 * m2),
                    part(&out.dots.1, 0, 2 * bq),
                    part(&out.qd_c, 0, 2 * vl),
                ),
                None,
                (&mut value, &mut tangents),
                &mut out.staging,
                &mut out.scratch,
            )?;
            let got = qd_outputs(gpu, &got, ROOTS, &mut out.staging)?;
            let along = along
                .iter()
                .map(|o| qd_outputs(gpu, o, ROOTS, &mut out.staging))
                .collect::<Result<Vec<_>>>()?;
            out.qd_got.insert(case.to_owned(), got);
            out.qd_tangents_got.insert(case.to_owned(), along);

            let mut value = part_mut(&mut out.qd_value, 0, qlen);
            let mut tangents = part_mut(&mut out.qd_tangents, 0, qlen);
            let (_, along) = qd_builders_tangent(
                gpu,
                &f,
                &weights,
                integrals,
                sets,
                &vectors,
                (
                    part(&out.qd_zero, 0, m2),
                    part(&out.qd_zero, 0, bq),
                    part(&out.qd_zero, 0, vl),
                ),
                Some(&W_DOT),
                (&mut value, &mut tangents),
                &mut out.staging,
                &mut out.scratch,
            )?;
            let tangent = qd_outputs(gpu, &along[0], ROOTS, &mut out.staging)?;
            drop(along);
            let mut at = |sign: f64| -> Result<Vec<Vec<f64>>> {
                let moved: Vec<f64> = weights
                    .iter()
                    .zip(W_DOT)
                    .map(|(w, d)| w + sign * d)
                    .collect();
                let mut value = part_mut(&mut out.qd_value, 0, qlen);
                let mut none = part_mut(&mut out.qd_tangents, 0, 0);
                let (got, _) = qd_builders_tangent(
                    gpu,
                    &f,
                    &moved,
                    integrals,
                    sets,
                    &vectors,
                    (
                        part(&out.qd_zero, 0, 0),
                        part(&out.qd_zero, 0, 0),
                        part(&out.qd_zero, 0, 0),
                    ),
                    None,
                    (&mut value, &mut none),
                    &mut out.staging,
                    &mut out.scratch,
                )?;
                qd_outputs(gpu, &got, ROOTS, &mut out.staging)
            };
            let (plus, minus) = (at(1.0)?, at(-1.0)?);
            let half = plus
                .iter()
                .zip(&minus)
                .map(|(p, n)| p.iter().zip(n).map(|(x, y)| 0.5 * (x - y)).collect())
                .collect();
            out.weight_tangent.insert(case.to_owned(), (tangent, half));
        }

        // Under the generator, every output's projection at the stencil.
        let Some(step) = s.step else {
            return Ok(());
        };
        for dir in &d {
            let mut at = |x: f64| -> Result<Vec<f64>> {
                let moved = |base: &[f64], by: &[f64]| -> Vec<f64> {
                    base.iter().zip(by).map(|(v, w)| v + x * w).collect()
                };
                let (mh, mb, mc) = &mut out.moved;
                upload(gpu, &moved(&out.host_h, &dir.h), mh, &mut out.staging)?;
                upload(gpu, &moved(&out.host_b, &dir.b), mb, &mut out.staging)?;
                upload(gpu, &moved(&host_c[..dim], &dir.c), mc, &mut out.staging)?;
                let mut value = part_mut(&mut out.value, 0, len);
                let mut none = part_mut(&mut out.tangents, 0, 0);
                let (got, _) = builders_tangent(
                    gpu,
                    &f,
                    (part(&*mh, 0, m2), part(&*mb, 0, bq)),
                    sets,
                    &part(&*mc, 0, dim),
                    (
                        part(&out.dots.0, 0, 0),
                        part(&out.dots.1, 0, 0),
                        part(&out.dots.2, 0, 0),
                    ),
                    (&mut value, &mut none),
                    &mut out.staging,
                    &mut out.scratch,
                )?;
                Ok(project(&outputs(gpu, &got, &mut out.staging)?))
            };
            out.stencil
                .push([at(-2.0 * step)?, at(-step)?, at(step)?, at(2.0 * step)?]);
        }
        for (case, weights) in AVERAGES {
            let mut stencil = Vec::new();
            for dir in &dq {
                let mut at = |x: f64| -> Result<Vec<f64>> {
                    let moved = |base: &[f64], by: &[f64]| -> Vec<f64> {
                        base.iter().zip(by).map(|(v, w)| v + x * w).collect()
                    };
                    let (mh, mb, _) = &mut out.moved;
                    upload(gpu, &moved(&out.host_h, &dir.h), mh, &mut out.staging)?;
                    upload(gpu, &moved(&out.host_b, &dir.b), mb, &mut out.staging)?;
                    let mc = &mut out.qd_moved;
                    upload(gpu, &moved(&host_c, &dir.c), mc, &mut out.staging)?;
                    let mut value = part_mut(&mut out.qd_value, 0, qlen);
                    let mut none = part_mut(&mut out.qd_tangents, 0, 0);
                    let (got, _) = qd_builders_tangent(
                        gpu,
                        &f,
                        &weights,
                        (part(&out.moved.0, 0, m2), part(&out.moved.1, 0, bq)),
                        sets,
                        &part(&out.qd_moved, 0, vl),
                        (
                            part(&out.qd_zero, 0, 0),
                            part(&out.qd_zero, 0, 0),
                            part(&out.qd_zero, 0, 0),
                        ),
                        None,
                        (&mut value, &mut none),
                        &mut out.staging,
                        &mut out.scratch,
                    )?;
                    Ok(project(&qd_outputs(gpu, &got, ROOTS, &mut out.staging)?))
                };
                stencil.push([at(-2.0 * step)?, at(-step)?, at(step)?, at(2.0 * step)?]);
            }
            out.qd_stencil.insert(case.to_owned(), stencil);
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan on gpu0, budgeted and run; with a `step`, the stencil's
/// projections at it too.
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
        fb_core_gpu::device::syevd_lwork(std::iter::once(dim), |k| gpu.syevd_lwork(k)).unwrap()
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

/// The largest `|x|`.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// `got` against `want` within [`BAR`] of `want`'s largest element.
fn close(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}'s length");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "every element of {what} is written"
    );
    let of = largest(want);
    let off = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    println!("{what}: max off {off:.2e} of {of:.3e}");
    assert!(of > 1e-6, "{what} is not empty");
    assert!(off <= BAR * of, "{what}: {off:e} of {of:e}");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_value_is_the_builders_and_its_f_blocks_are_the_hosts() {
    let plan = run(None);
    let s = &plan.bus().shared;
    let r = &s.reference;
    let probe = plan.output(Probe);
    let (m, a, q) = (r.n_mo, r.n_act, s.dims.n_aux);
    let (nc, a0, v0) = (r.n_core, r.n_core, r.n_core + r.n_act);
    let nv = m - v0;
    close("the value's arrays", &probe.value_arrays, &probe.forward.0);
    close("the value's ε", &probe.got[17], &probe.forward.1);
    let host = Host {
        h: &probe.host_h,
        b: &probe.host_b,
        m,
        q,
        n_core: nc,
    };
    // f's two blocks at γ, the host's.
    let blocks = |gamma: &[f64]| {
        let g: Vec<f64> = (0..q)
            .map(|l| {
                (0..a * a)
                    .map(|k| gamma[k] * host.b(a0 + k / a, a0 + k % a, l))
                    .sum()
            })
            .collect();
        let f = |p: usize, x: usize| {
            let coulomb: f64 = (0..q).map(|l| host.b(p, x, l) * g[l]).sum();
            let exchange: f64 = (0..a * a)
                .map(|k| gamma[k] * host.eri(p, a0 + k / a, a0 + k % a, x))
                .sum();
            host.fock(p, x) + coulomb - 0.5 * exchange
        };
        let f_core: Vec<f64> = (0..nc * nc).map(|k| f(k / nc, k % nc)).collect();
        let f_virt: Vec<f64> = (0..nv * nv).map(|k| f(v0 + k / nv, v0 + k % nv)).collect();
        (f_core, f_virt)
    };
    let (f_core, f_virt) = blocks(&probe.gamma_host);
    close("f_core", &probe.got[18], &f_core);
    close("f_virt", &probe.got[19], &f_virt);
    // f^SA's at each state average's γ_SA, Σ_r w_r γ_r of the roots' own.
    let names = qd_names(ROOTS);
    let own_dm1 = |r: usize| {
        let at = names.iter().position(|n| *n == format!("({r}, {r})'s dm1"));
        at.expect("a root's own dm1")
    };
    for (case, weights) in AVERAGES {
        let got = &probe.qd_got[case];
        let gamma: Vec<f64> = (0..a * a)
            .map(|k| (0..ROOTS).map(|r| weights[r] * got[own_dm1(r)][k]).sum())
            .collect();
        close(&format!("{case}: γ_SA"), &got[5], &gamma);
        let (f_core, f_virt) = blocks(&gamma);
        close(&format!("{case}: f^SA_core"), &got[14], &f_core);
        close(&format!("{case}: f^SA_virt"), &got[15], &f_virt);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_outputs_tangent_matches_the_difference_of_the_value() {
    let plan = run(None);
    let probe = plan.output(Probe);
    let reference = fd::read(TEST, &TAKEN, CASE);
    let moved = fd::guard(TEST, &reference, &project(&probe.got), GUARD);
    println!("the value's projections moved by {moved:.1e} since the reference");
    for (u, tangent) in probe.tangents_got.iter().take(2).enumerate() {
        assert!(
            probe.deltas[u].iter().all(|&x| x == 0.0),
            "direction {u}: the δ's tangent is not zero"
        );
        for (k, t) in tangent.iter().enumerate() {
            let w = weight(k, t.len());
            let got: f64 = w.iter().zip(t).map(|(w, x)| w * x).sum();
            let scale: f64 = w.iter().zip(t).map(|(w, x)| (w * x).abs()).sum();
            let diff = reference.difference[u][k];
            let off = (got - diff).abs();
            println!(
                "direction {u} {}: ⟨w, ṫ⟩ {got:.12e}, difference {diff:.12e}, off {off:.1e} of \
                 {scale:.1e}",
                NAMES[k]
            );
            assert!(scale > 0.0, "direction {u}: {}'s tangent is zero", NAMES[k]);
            assert!(
                off <= DIFFERENCE * scale,
                "direction {u}: {}'s tangent is {off:e} off the difference, past {DIFFERENCE:e} \
                 of {scale:e}",
                NAMES[k]
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_state_averages_tangent_matches_the_difference_of_the_value() {
    let plan = run(None);
    let probe = plan.output(Probe);
    let names = qd_names(ROOTS);
    for (case, _) in AVERAGES {
        let reference = fd::read(TEST, &TAKEN, case);
        let moved = fd::guard(TEST, &reference, &project(&probe.qd_got[case]), GUARD);
        println!("{case}: the value's projections moved by {moved:.1e} since the reference");
        for (u, tangent) in probe.qd_tangents_got[case].iter().enumerate() {
            for (k, t) in tangent.iter().enumerate() {
                let w = weight(k, t.len());
                let got: f64 = w.iter().zip(t).map(|(w, x)| w * x).sum();
                let scale: f64 = w.iter().zip(t).map(|(w, x)| (w * x).abs()).sum();
                let diff = reference.difference[u][k];
                let off = (got - diff).abs();
                println!(
                    "{case} direction {u} {}: ⟨w, ṫ⟩ {got:.12e}, difference {diff:.12e}, off \
                     {off:.1e} of {scale:.1e}",
                    names[k]
                );
                assert!(
                    scale > 0.0,
                    "{case} direction {u}: {}'s tangent is zero",
                    names[k]
                );
                assert!(
                    off <= DIFFERENCE * scale,
                    "{case} direction {u}: {}'s tangent is {off:e} off the difference, past \
                     {DIFFERENCE:e} of {scale:e}",
                    names[k]
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_weight_tangent_is_the_difference_in_the_weights() {
    let plan = run(None);
    let probe = plan.output(Probe);
    let names = qd_names(ROOTS);
    for (case, _) in AVERAGES {
        let (tangent, half) = &probe.weight_tangent[case];
        for (k, (t, d)) in tangent.iter().zip(half).enumerate() {
            assert_eq!(t.len(), d.len(), "{case}: {}'s length", names[k]);
            let of = largest(t).max(largest(d));
            let off = t
                .iter()
                .zip(d)
                .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
            println!(
                "{case} along ẇ: {}: max off {off:.2e} of {of:.3e}",
                names[k]
            );
            assert!(
                off <= WEIGHT_BAR * of,
                "{case} along ẇ: {} is {off:e} off the difference, past {WEIGHT_BAR:e} of {of:e}",
                names[k]
            );
        }
        for k in [5, 13, 14, 15] {
            assert!(
                largest(&tangent[k]) > 1e-6,
                "{case} along ẇ: {}'s tangent is empty",
                names[k]
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_state_averages_tangent_is_the_single_states() {
    let plan = run(None);
    let probe = plan.output(Probe);
    let singles = std::iter::once(&probe.got).chain(&probe.tangents_got[..2]);
    for (u, ((shared, own), single)) in probe.one_root.iter().zip(singles).enumerate() {
        let what = match u {
            0 => "the value".to_owned(),
            _ => format!("direction {}", u - 1),
        };
        // The shared dm2, dm3, f3ca and f3ac (6 to 9) are zero over a state
        // average; the root's own stand for them below.
        for (k, name) in NAMES
            .iter()
            .enumerate()
            .filter(|(k, _)| !(6..=9).contains(k))
        {
            close(&format!("{what}: {name}"), &shared[k], &single[k]);
        }
        for (k, name) in ["dm1", "dm2", "dm3", "f3ca", "f3ac"].iter().enumerate() {
            close(
                &format!("{what}: the root's own {name}"),
                &own[k],
                &single[5 + k],
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_tangent_is_linear_in_the_direction() {
    let plan = run(None);
    let probe = plan.output(Probe);
    let [t0, t1, both] = &probe.tangents_got[..] else {
        panic!("three directions");
    };
    for (k, name) in NAMES.iter().enumerate() {
        let sum: Vec<f64> = t0[k].iter().zip(&t1[k]).map(|(x, y)| x + y).collect();
        close(
            &format!("the tangent of {name} along the sum"),
            &both[k],
            &sum,
        );
    }
}

/// The five-point differences of every output's projection along
/// `TAKEN`'s two directions, and the projections at the undisplaced point,
/// their guard (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed").
///
/// **The step.** Every output is a polynomial of degree at most four in
/// the step, so the stencil is exact in arithmetic at any h and its error
/// is rounding alone, `~ ε |value| / h`: h = 1/16 keeps the points within
/// an eighth of the direction's unit norm of the value. Against the
/// tangent the difference was measured at most 9.0e-14 off (ε along the
/// second direction, of a largest term sum 4.3) and at most 7.3e-14 of
/// that sum (f_core along the first), under the bar of 1e-7 by six orders;
/// the guard moved by 4.2e-15 between two processes. Over the state
/// averages, the same stencil along the same directions with every root
/// moved: at most 2.0e-13 of the sum (h1e along the second).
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
    let difference = probe
        .stencil
        .iter()
        .map(|[a, b, c, d]| {
            (0..NAMES.len())
                .map(|k| (a[k] - 8.0 * b[k] + 8.0 * c[k] - d[k]) / (12.0 * h))
                .collect()
        })
        .collect();
    let mut cases = BTreeMap::new();
    cases.insert(
        CASE.to_owned(),
        fd::Case {
            value: project(&probe.got),
            difference,
        },
    );
    for (case, _) in AVERAGES {
        let difference = probe.qd_stencil[case]
            .iter()
            .map(|[a, b, c, d]| {
                (0..a.len())
                    .map(|k| (a[k] - 8.0 * b[k] + 8.0 * c[k] - d[k]) / (12.0 * h))
                    .collect()
            })
            .collect();
        cases.insert(
            case.to_owned(),
            fd::Case {
                value: project(&probe.qd_got[case]),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
