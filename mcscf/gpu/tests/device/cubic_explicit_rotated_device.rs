//! `fb_mcscf::cubic::explicit::Tenants::rotated` (tier 4), the explicit
//! pass's and the fit's tensors differentiated along C → C (1 + ε K) at
//! fixed MO-basis RDMs: `casscf_hessian.json`'s stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, at its
//! `h2o_631g_sa2_unequal` point, the CASSCF cubic's harness
//! (`casscf_cubic.json`) case of that name. Each test is a plan of two
//! steps on GPU 0: one that builds the manager's B from the host's metric,
//! unscreened, and a probe.
//!
//! **The difference** (check (a), seeded). f(t) is [`explicit::build`]'s
//! tensor and [`explicit::Tenants::fit`]'s, apart, at the orbitals C(t) =
//! C (1 + t K), seeded γ and Γ with a 2-RDM's symmetries and ω = 1, the
//! store, its partner and W from `hessian_explicit::Tenants::build` at
//! C(t) and the Coulomb pairs from D_c(t) and D_a(t), as
//! `cubic_explicit_fit_device.rs` forms them; K is seeded antisymmetric,
//! `‖K‖_F = 1`. Every object of f is a polynomial of degree four in t (the
//! fitted pairs quadratic in C, each store, weight and pair product of two
//! of them), so the five-point polarization `(f(−2h) − 8 f(−h) + 8 f(h) −
//! f(2h)) / 12h` is f′(0) at any h, to the rounding alone; h = [`H`] is of
//! order one. Its rounding is `Σ_k |w_k| ε_k / h` over the weights w_k,
//! ε_k an evaluation's, `ε (√N κ ρ + κ(M)) max|f_k|` as
//! `cubic_explicit_fit_device.rs` bounds it; each tensor is held to it at
//! twice that plus the rotated side's own rounding, the same unit times
//! its largest element, and must have an element over ten times its
//! bar.
//!
//! **The harness** (check (a) at the point). At the converged SA-2 [0.7,
//! 0.3] point, root 1, k = 3's skeleton `⟨I^(xyz), 𝔡_I + 𝔡_z⟩`, the
//! harness's `relaxed_exyz_skeleton`, is the plain explicit pass and fit
//! at root I's RDMs plus z_c's transition RDMs (`½ (RDM(c + dc) − RDM(c −
//! dc))` at the average's weights, `dc_r = z_ci,r + Σ_s Θ_sr c_s`, all at
//! ω = 1), plus the rotated pass and fit at K = `z_orb` on the average's
//! RDMs, z_o's share. Each element is held to twice the array's error bar
//! plus `ε κ(M) max|term|`, κ(M) = [`KAPPA`] (`df_cubic_k3_device.rs`),
//! and the rotated share must have an element over ten times that bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::{BasisSet, SolidHarmonics};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::pool::HostPool;
use fb_mcscf::cubic::explicit;
use fb_mcscf::gradient;
use fb_mcscf::hessian_explicit::{self, Pieces};

use crate::common::pyscf_rows;

/// The harness's case, its point's in `casscf_hessian.json`.
const CASE: &str = "h2o_631g_sa2_unequal";
/// The polarization's step in t, of order one (module docs).
const H: f64 = 0.25;
/// The five-point polarization's offsets and weights, times `1 / h`
/// (`cubic_densities_device.rs`).
const FIVE: [(f64, f64); 4] = [
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
];
/// The seed of γ, Γ and K.
const SEED: u64 = 0x4942;
/// The largest centres' term an element's atomic adds carry over the
/// largest element (`cubic_explicit_device.rs`' `RHO`).
const RHO: f64 = 16.0;
/// The metric's condition number on this water and aux set, 2.4e6, and a
/// quarter again (`cubic_explicit_fit_device.rs`' `KAPPA_M`).
const KAPPA_M: f64 = 3e6;
/// The JKFIT set's metric conditioning a fitted term's rounding carries
/// against the harness (`df_cubic_k3_device.rs`).
const KAPPA: f64 = 2e6;
/// The Coulomb pairs of the plain passes, and of the rotated pass.
const PAIRS: usize = 2;
const ROTATED_PAIRS: usize = 4;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the file"))
        .expect("the file")
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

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

/// What the probe computes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Job {
    /// The polarization and the rotated tensors at the seeded RDMs and K.
    Seeded,
    /// The relaxed skeleton's two shares at the harness's point.
    Harness,
}

/// What every step of a plan reads.
struct Shared {
    job: Job,
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    /// C in the tree's AO order, the roots, the weights and the root.
    c: Vec<f64>,
    ci: Vec<f64>,
    weights: Vec<f64>,
    root: usize,
    /// z's orbital part K, CI rows and Θ (`Θ_sr` at `s + n_roots r`).
    z: (Vec<f64>, Vec<f64>, Vec<f64>),
}

impl Shared {
    fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
    fn dim(&self) -> usize {
        self.sets.0.count() * self.sets.1.count()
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

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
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

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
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
        let (d, aux) = (&s.dims, &s.aux);
        let (m, nc, a) = s.orbitals;
        let o = nc + a;
        let least = [
            hessian_explicit::least(d, aux, (nc, a), 1),
            gradient::least(d, aux, o, 1),
            EriManager::transform_derivative_least(d, aux, (o, o)),
            EriManager::three_center_least(d, aux, (o, o), PAIRS, 1),
            EriManager::three_center_least(d, aux, (o, m), ROTATED_PAIRS, 1),
            EriManager::transform_least(d, (o, o)),
            EriManager::coulomb_vector_least(d),
        ]
        .into_iter()
        .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        let manager = EriManager::new(d, 1, 2, None, (0.0, false, false), least, budget);
        lock_eri_and_gpu0(budget);
        let q = d.n_aux;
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
        let q = s.dims.n_aux;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let gpu = held.gpu(0);
        let mut staging = out.staging.take().expect("the staging is home");
        staging[..q * q].copy_from_slice(&s.metric);
        staging = gpu.stream().upload(&mut out.metric, staging)?.sync()?;
        staging.copy_from_slice(&m1);
        out.staging = Some(gpu.stream().upload(&mut out.m1, staging)?.sync()?);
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

/// The probe's layouts: the Hessian's explicit pass's, the cubic's and
/// the string sets'.
type Layouts = (
    hessian_explicit::Spans,
    explicit::Spans,
    (Span<u64>, Span<u64>),
);

/// A tensor pair `(pass, fit)`.
type Tensors = (Vec<f64>, Vec<f64>);

/// A device buffer and its staging.
type Staged = (DeviceBuf<f64>, Option<PinnedBuf<f64>>);

/// `data` up into `to` through its staging, waited on.
fn up(gpu: &GpuResources, (to, staging): &mut Staged, data: &[f64]) -> Status {
    let mut h = staging.take().expect("the staging is home");
    h[..data.len()].copy_from_slice(data);
    *staging = Some(gpu.stream().upload(to, h)?.sync()?);
    Ok(())
}

/// `from` down through `to`'s staging into a vector of `len`.
fn down(gpu: &GpuResources, (from, staging): &mut Staged, len: usize) -> Result<Vec<f64>> {
    let h = staging.take().expect("the staging is home");
    let h = gpu.stream().download(h, &part(from, 0, len))?.sync()?;
    let v = h[..len].to_vec();
    *staging = Some(h);
    Ok(v)
}

/// The probe's buffers, layouts and outputs: per job the pairs of
/// tensors `(pass, fit)` it leaves.
struct ProbeOutput {
    c: Staged,
    d_core: Staged,
    d_act: Staged,
    kappa: Staged,
    roots: Staged,
    /// γ and Γ, each with its staging, and the RDMs' scratch.
    rdm: (Staged, Staged, DeviceBuf<f64>),
    strings: Option<PinnedBuf<u64>>,
    spans: Option<Layouts>,
    /// Where the plain cubic pass's, the rotated one's, the fit's, the
    /// run's pass's and the records' resident scratch start.
    pasts: [(usize, usize); 5],
    /// Seeded: the polarization's `(pass, fit)` and the rotated ones. Harness:
    /// the plain `(pass, fit)` and the rotated ones.
    tensors: [Tensors; 2],
    seconds: f64,
}

#[derive(Clone, Copy)]
struct Probe;

/// The probe's tenants, carved once.
struct Carved<'a> {
    hessian: hessian_explicit::Tenants<'a>,
    explicit: explicit::Tenants<'a>,
    scratches: [ResidentScratch<'a>; 5],
}

/// `D_c = 2 C_core C_coreᵀ` and `D_a = C_act γ C_actᵀ` of `c`, `n_ao²` each.
fn densities(c: &[f64], n: usize, (nc, a): (usize, usize), gamma: &[f64]) -> [Vec<f64>; 2] {
    let mut d_core = vec![0.0; n * n];
    let mut d_act = vec![0.0; n * n];
    for nu in 0..n {
        for mu in 0..n {
            d_core[mu + n * nu] = 2.0 * (0..nc).map(|i| c[mu + n * i] * c[nu + n * i]).sum::<f64>();
            d_act[mu + n * nu] = (0..a * a)
                .map(|tu| {
                    let (t, u) = (tu % a, tu / a);
                    c[mu + n * (nc + t)] * gamma[tu] * c[nu + n * (nc + u)]
                })
                .sum();
        }
    }
    [d_core, d_act]
}

impl Probe {
    /// `build`'s and `fit`'s tensors at the orbitals `c` (host) and RDMs,
    /// ω = 1, their store, partner and W from the Hessian's explicit pass.
    #[allow(clippy::too_many_arguments, reason = "the probe's whole state")]
    fn plain(
        out: &mut ProbeOutput,
        s: &Shared,
        eri: &Eri,
        held: &mut Held<'_>,
        pool: &HostPool,
        carved: &mut Carved<'_>,
        c: &[f64],
        (gamma, gamma2): (&[f64], &[f64]),
    ) -> Result<Tensors> {
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let o = nc + a;
        let n3 = 3 * s.n_atom();
        let [d_core, d_act] = densities(c, n, (nc, a), gamma);
        up(held.gpu(0), &mut out.c, c)?;
        up(held.gpu(0), &mut out.d_core, &d_core)?;
        up(held.gpu(0), &mut out.d_act, &d_act)?;
        let (metric, m1) = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let cc = part(&out.c.0, 0, n * m);
        let mut store = vec![0.0; q * o * o];
        let mut partner = vec![0.0; q * o * o];
        let mut pieces = vec![vec![0.0; n3 * n3]; 4];
        let mut w = vec![0.0; q * q];
        {
            let [three_center, cross_coulomb, cross_exchange, cross_active] = &mut pieces[..]
            else {
                unreachable!("four pieces")
            };
            carved.hessian.build(
                &eri.manager,
                (dims, b),
                held,
                (cc, m),
                (nc, a),
                (gamma, gamma2, 1.0),
                (metric, m1),
                (&mut store, &mut partner),
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: &mut w,
                },
            )?;
        }
        let (dc, da) = (part(&out.d_core.0, 0, n * n), part(&out.d_act.0, 0, n * n));
        let (mut d_c, mut d_a) = (vec![0.0; q], vec![0.0; q]);
        eri.manager
            .coulomb_vector(dims, &s.basis, held, dc, &mut d_c)?;
        eri.manager
            .coulomb_vector(dims, &s.basis, held, da, &mut d_a)?;
        let v: Vec<f64> = d_c.iter().zip(&d_a).map(|(c, a)| c + a).collect();
        let coulomb = [(&v[..], dc), (&d_c[..], da)];
        let c_occ = part(&out.c.0, 0, n * o);
        let dd: Vec<f64> = d_core.iter().zip(&d_act).map(|(c, a)| c + a).collect();
        let n33 = n3.pow(3);
        let (mut pass, mut fit, mut term) = (vec![0.0; n33], vec![0.0; n33], vec![0.0; n33]);
        let [cubic, _, _, run, records] = &mut carved.scratches;
        explicit::build(
            &eri.manager,
            (dims, b, &s.molecule),
            (held, pool),
            cubic,
            (Store::new(&store[..], c_occ, c_occ, -1.0), &coulomb),
            (&dd, &w, 1.0),
            (&mut pass, &mut term),
        )?;
        carved.explicit.fit(
            &eri.manager,
            (dims, b),
            (held, pool),
            (run, records),
            (c_occ, nc),
            (dc, da),
            (gamma, gamma2, 1.0),
            (metric, m1),
            &partner,
            &mut fit,
        )?;
        Ok((pass, fit))
    }

    /// The rotated tensors at the plan's C and `kappa` (host), on the RDMs.
    #[allow(clippy::too_many_arguments, reason = "the probe's whole state")]
    fn rotated(
        out: &mut ProbeOutput,
        s: &Shared,
        eri: &Eri,
        held: &mut Held<'_>,
        pool: &HostPool,
        carved: &mut Carved<'_>,
        kappa: &[f64],
        (gamma, gamma2): (&[f64], &[f64]),
    ) -> Result<Tensors> {
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, _) = s.orbitals;
        let n33 = (3 * s.n_atom()).pow(3);
        up(held.gpu(0), &mut out.c, &s.c)?;
        up(held.gpu(0), &mut out.kappa, kappa)?;
        let (metric, m1) = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let (mut pass, mut fit) = (vec![0.0; n33], vec![0.0; n33]);
        let [_, cubic, fit_scratch, run, records] = &mut carved.scratches;
        carved.explicit.rotated(
            &eri.manager,
            (dims, b, &s.molecule),
            (held, pool),
            (cubic, fit_scratch, run, records),
            (part(&out.c.0, 0, n * m), m),
            nc,
            (gamma, gamma2),
            (metric, m1),
            part(&out.kappa.0, 0, m * m),
            (&mut pass, &mut fit),
        )?;
        Ok((pass, fit))
    }

    /// γ and Γ at `weights` over `vectors`, one a weight, `dim` each.
    fn rdms(
        out: &mut ProbeOutput,
        s: &Shared,
        gpu: &GpuResources,
        sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        weights: &[f64],
        vectors: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let a = s.orbitals.2;
        up(gpu, &mut out.roots, vectors)?;
        let (gamma, gamma2, scratch) = &mut out.rdm;
        rdm::rdm12(
            gpu,
            sets,
            CiLayout::Full,
            weights,
            &part(&out.roots.0, 0, vectors.len()),
            &mut part_mut(&mut gamma.0, 0, a * a),
            &mut part_mut(&mut gamma2.0, 0, a.pow(4)),
            scratch,
        )?;
        Ok((down(gpu, gamma, a * a)?, down(gpu, gamma2, a.pow(4))?))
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
        let d = &s.dims;
        let (m, nc, a) = s.orbitals;
        let (n, n_atom, dim) = (d.n_ao, s.n_atom(), s.dim());
        let hessian = hessian_explicit::Spans::new(d, n_atom, (m, nc, a), n_atom);
        let plain = hessian.gpu0();
        let rotated = EriManager::cubic_scratch(d, n_atom, PAIRS, plain);
        let fit = EriManager::cubic_scratch(d, n_atom, ROTATED_PAIRS, rotated);
        let run = EriManager::fit_scratch(d, fit);
        let records = EriManager::hessian_scratch(d, n_atom, PAIRS, run);
        let own = EriManager::transform_derivative_scratch(d, records);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(own.0);
        let _: Span<u8> = pinned.span(own.1);
        let spans = explicit::Spans::new((&mut device, &mut pinned), d, n_atom, (nc, a), n_atom)
            .with_rotation((&mut device, &mut pinned), m);
        let (alpha, beta) = &s.sets;
        let sets = (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        let roots = s.weights.len() * dim;
        let strings = DeviceStringSet::staging_len(alpha).max(DeviceStringSet::staging_len(beta));
        Ok(ProbeOutput {
            c: staged(n * m),
            d_core: staged(n * n),
            d_act: staged(n * n),
            kappa: staged(m * m),
            roots: staged(roots),
            rdm: (
                staged(a * a),
                staged(a.pow(4)),
                budget.device(0, rdm::scratch_len(a, dim)),
            ),
            strings: Some(budget.pinned(0, strings)),
            spans: Some((hessian, spans, sets)),
            pasts: [plain, rotated, fit, run, records],
            tensors: Default::default(),
            seconds: 0.0,
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let read = view.read(EriS);
        let eri = &*read;
        let (n, m) = (s.dims.n_ao, s.orbitals.0);
        let a = s.orbitals.2;
        let n33 = (3 * s.n_atom()).pow(3);
        let pool = HostPool::new(4).expect("the host pool");
        let (hessian, spans, sets) = out.spans.take().expect("laid out once");
        let mut carved = Carved {
            hessian: hessian.carve(scratch),
            explicit: spans.carve(scratch),
            scratches: out.pasts.map(|past| ResidentScratch::new(scratch, past)),
        };
        match s.job {
            Job::Seeded => {
                let raw = seeded(SEED, a * a);
                let gamma: Vec<f64> = (0..a * a)
                    .map(|e| 0.5 * (raw[e] + raw[e % a * a + e / a]))
                    .collect();
                let raw = seeded(SEED + 1, a.pow(4));
                let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
                let mut gamma2 = vec![0.0; a.pow(4)];
                for w in 0..a {
                    for v in 0..a {
                        for u in 0..a {
                            for t in 0..a {
                                gamma2[at(t, u, v, w)] = 0.25
                                    * (raw[at(t, u, v, w)]
                                        + raw[at(v, w, t, u)]
                                        + raw[at(u, t, w, v)]
                                        + raw[at(w, v, u, t)]);
                            }
                        }
                    }
                }
                let raw = seeded(SEED + 2, m * m);
                let mut kappa: Vec<f64> = (0..m * m)
                    .map(|e| 0.5 * (raw[e] - raw[e % m * m + e / m]))
                    .collect();
                let norm = kappa.iter().map(|k| k * k).sum::<f64>().sqrt();
                kappa.iter_mut().for_each(|k| *k /= norm);
                let rdms = (&gamma[..], &gamma2[..]);
                let start = Instant::now();
                let rotated = Self::rotated(out, s, eri, held, &pool, &mut carved, &kappa, rdms)?;
                out.seconds = start.elapsed().as_secs_f64();
                // C(t) = C (1 + t K) at t = ±h, ±2h.
                let mut at_step = |t: f64| {
                    let mut c = s.c.clone();
                    for y in 0..m {
                        for mu in 0..n {
                            c[mu + n * y] += t
                                * (0..m)
                                    .map(|r| s.c[mu + n * r] * kappa[r + m * y])
                                    .sum::<f64>();
                        }
                    }
                    Self::plain(out, s, eri, held, &pool, &mut carved, &c, rdms)
                };
                // The polarization's sums, and in the last element of each
                // `Σ_k |w_k| max|f_k| / h`, which its bar reads.
                let (mut pass, mut fit) = (vec![0.0; n33 + 1], vec![0.0; n33 + 1]);
                for (offset, weight) in FIVE {
                    let (p, f) = at_step(offset * H)?;
                    for (sum, x) in [(&mut pass, &p), (&mut fit, &f)] {
                        for (y, v) in sum.iter_mut().zip(x) {
                            *y += weight / H * v;
                        }
                        sum[n33] += (weight / H).abs() * largest(x);
                    }
                }
                out.tensors = [(pass, fit), rotated];
            }
            Job::Harness => {
                let (alpha, beta) = &s.sets;
                let mut device_sets = (
                    DeviceStringSet::new(scratch.device(0, sets.0), alpha),
                    DeviceStringSet::new(scratch.device(0, sets.1), beta),
                );
                let mut strings = out.strings.take().expect("the staging is home");
                for (device, set) in [(&mut device_sets.0, alpha), (&mut device_sets.1, beta)] {
                    strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
                }
                out.strings = Some(strings);
                let dim = s.dim();
                let roots = s.weights.len();
                let gpu = held.gpu(0);
                let sets = (&device_sets.0, &device_sets.1);
                let average = Self::rdms(out, s, gpu, sets, &s.weights, &s.ci)?;
                let root = Self::rdms(
                    out,
                    s,
                    gpu,
                    sets,
                    &[1.0],
                    &s.ci[s.root * dim..(s.root + 1) * dim],
                )?;
                // dc_r = z_ci,r + Σ_s Θ_sr c_s, and c ± dc.
                let (kappa, z_ci, theta) = &s.z;
                let mut plus = s.ci.clone();
                let mut minus = s.ci.clone();
                for r in 0..roots {
                    for det in 0..dim {
                        let dc = z_ci[det + dim * r]
                            + (0..roots)
                                .map(|q| theta[q + roots * r] * s.ci[det + dim * q])
                                .sum::<f64>();
                        plus[det + dim * r] += dc;
                        minus[det + dim * r] -= dc;
                    }
                }
                let plus = Self::rdms(out, s, gpu, sets, &s.weights, &plus)?;
                let minus = Self::rdms(out, s, gpu, sets, &s.weights, &minus)?;
                let relaxed = |root: &[f64], p: &[f64], q: &[f64]| -> Vec<f64> {
                    (0..root.len())
                        .map(|e| root[e] + 0.5 * (p[e] - q[e]))
                        .collect::<Vec<f64>>()
                };
                let gamma = relaxed(&root.0, &plus.0, &minus.0);
                let gamma2 = relaxed(&root.1, &plus.1, &minus.1);
                let start = Instant::now();
                let rotated = Self::rotated(
                    out,
                    s,
                    eri,
                    held,
                    &pool,
                    &mut carved,
                    kappa,
                    (&average.0, &average.1),
                )?;
                out.seconds = start.elapsed().as_secs_f64();
                let plain = Self::plain(
                    out,
                    s,
                    eri,
                    held,
                    &pool,
                    &mut carved,
                    &s.c,
                    (&gamma, &gamma2),
                )?;
                out.tensors = [plain, rotated];
            }
        }
        Ok(())
    }

    no_files!();
}

/// The plan of `job` at the harness's point.
fn run(job: Job) -> (Arc<Run>, [Tensors; 2], f64) {
    let hessian = json("casscf_hessian.json");
    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == CASE)
        .expect("the case");
    let point = (hessian["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == harness["point"]["case"])
        .expect("the point");
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (point["atoms"].as_array().expect("atoms").iter())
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
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let electrons = floats(&point["nelecas"]);
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let m = orbitals.0;
    let order = pyscf_rows(&basis);
    let pyscf = read(point["arrays"]["c"].as_str().expect("C"));
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + m * i] = pyscf[from + m * i];
        }
    }
    let vector = |key: &str| read(harness["vectors"][key].as_str().expect("a vector's file"));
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
    let shared = Shared {
        job,
        sets: (
            StringSet::new(orbitals.2, electrons[0] as usize).unwrap(),
            StringSet::new(orbitals.2, electrons[1] as usize).unwrap(),
        ),
        molecule,
        basis,
        aux,
        dims,
        metric,
        orbitals,
        c,
        ci: read(point["arrays"]["ci"].as_str().expect("the roots")),
        weights: floats(&harness["weights"]),
        root: harness["root"].as_u64().expect("the root") as usize,
        z: (vector("z_orb"), vector("z_ci"), vector("z_theta")),
    };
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
    let plan = dag.build(Arc::clone(&bus)).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Probe);
    (bus, out.tensors.clone(), out.seconds)
}

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`.
fn kappa_l(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// `ε (√N κ ρ + κ(M))`, one evaluation's rounding per unit of the largest
/// element (`cubic_explicit_fit_device.rs`).
fn rounding_unit(basis: &BasisSet, aux: &BasisSet) -> f64 {
    let highest = |b: &BasisSet| {
        (b.shells().iter())
            .map(|s| s.angular_momentum())
            .max()
            .unwrap_or(0)
    };
    let (n, q) = (basis.nao_sphe() as f64, aux.nao_sphe() as f64);
    let k = kappa_l(highest(basis)).powi(2) * kappa_l(highest(aux));
    f64::EPSILON * ((n * n * q).sqrt() * k * RHO + KAPPA_M)
}

fn largest(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The worst element of `got` against `want` over `bar`, and how many of
/// `got`'s are over ten times it.
fn worst(got: &[f64], want: &[f64], bar: f64) -> (f64, usize, usize) {
    let (mut worst, mut at) = (0.0_f64, 0);
    for e in 0..got.len() {
        let ratio = (got[e] - want[e]).abs() / bar;
        if ratio > worst {
            (worst, at) = (ratio, e);
        }
    }
    let held = got.iter().filter(|g| g.abs() > 10.0 * bar).count();
    (worst, at, held)
}

/// Each rotated tensor against the exact polarization of the plain one
/// along K
/// (module docs).
///
/// Slow (`docs/testing.md`, "Slow cases"): a difference of the explicit pass
/// along the generator;
/// `the_rotated_share_completes_the_harness_relaxed_skeleton` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotated_pass_and_fit_are_the_derivative_along_the_generator() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let start = Instant::now();
    let (bus, [(pass_fd, fit_fd), (pass, fit)], seconds) = run(Job::Seeded);
    println!(
        "the plan: {:.2} s, the rotated call {seconds:.2} s",
        start.elapsed().as_secs_f64()
    );
    let s = &bus.shared;
    let unit = rounding_unit(&s.basis, &s.aux);
    for (what, mut fd, got) in [("pass", pass_fd, pass), ("fit", fit_fd, fit)] {
        let summands = fd.pop().expect("the weighted largest values");
        let bar = 2.0 * unit * (summands + largest(&got));
        let (worst, at, held) = worst(&got, &fd, bar);
        println!(
            "{what}: max|T′| {:.3e}; worst {worst:.2e} of the bar {bar:.2e} ({:.2e} at element \
             {at}); {held} of {} elements over ten times it",
            largest(&got),
            (got[at] - fd[at]).abs(),
            got.len(),
        );
        assert!(
            worst <= 1.0,
            "{what}: element {at} is {:e} off the polarization, over the bar {bar:e}",
            (got[at] - fd[at]).abs()
        );
        assert!(held > 0, "{what}: no element is over ten times the bar");
    }
}

/// The plain and rotated shares at the harness's relaxed density against
/// its `relaxed_exyz_skeleton` (module docs).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotated_share_completes_the_harness_relaxed_skeleton() {
    let start = Instant::now();
    let (_, [(pass, fit), (pass_r, fit_r)], seconds) = run(Job::Harness);
    println!(
        "the plan: {:.2} s, the rotated call {seconds:.2} s",
        start.elapsed().as_secs_f64()
    );
    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == CASE)
        .expect("the case");
    let entry = &harness["arrays"]["relaxed_exyz_skeleton"];
    let want = read(entry["file"].as_str().expect("the skeleton's file"));
    let error_bar = entry["error_bar"].as_f64().expect("an error bar");
    let share: Vec<f64> = pass_r.iter().zip(&fit_r).map(|(p, f)| p + f).collect();
    let got: Vec<f64> = (0..want.len())
        .map(|e| pass[e] + fit[e] + share[e])
        .collect();
    let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * largest(&got);
    let (worst, at, _) = worst(&got, &want, bar);
    let held = share.iter().filter(|x| x.abs() > 10.0 * bar).count();
    println!(
        "{CASE} relaxed skeleton: max {:.3e}, z_o's share max {:.3e}; worst {worst:.2e} of the \
         bar {bar:.2e} ({:.2e} at element {at}); the share over ten times it at {held} of {} \
         elements",
        largest(&got),
        largest(&share),
        (got[at] - want[at]).abs(),
        share.len(),
    );
    assert!(
        worst <= 1.0,
        "element {at} is {:e} off the harness, over the bar {bar:e}",
        (got[at] - want[at]).abs()
    );
    assert!(held > 0, "z_o's share is nowhere over ten times the bar");
}
