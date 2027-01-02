//! EDIIS's model energy is exact, for RHF and at an open shell (tier 4).
//! The open shell's case states its own; the closed shell's: on a skew water in
//! cc-pVDZ / cc-pVDZ-JKFIT, `M` fixed densities `D_i = 2 C_i C_iᵀ` (each
//! `C_i` `n_ao × 5` of fixed pseudo-random entries, scaled to one
//! two-electron energy) and a fixed symmetric H, `F_i = H + J_i − K_i/2`
//! by one J/K call and `E_i = ½ tr D_i (H + F_i)`; [`fb_recipes::diis::ediis_solve`]
//! minimises `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fᵢ−Fⱼ)(Dᵢ−Dⱼ)]` over the
//! simplex at a residual above `ediis_above`, so its blend is EDIIS's
//! alone, bitwise. Then `D̃ = Σ cᵢDᵢ` at the solve's c and at a fixed
//! interior point (every coefficient positive, so the check is not a
//! vertex's trivial one) is built by a second pass, and each one's energy
//! `½ tr D̃ (H + F̃)` equals `E(c)` within 1e-10 Eh; the solve's value is
//! the host's `E(c)` at its c, and no vertex nor the interior point is
//! below it.
//!
//! The bar: the two energies are the same quadratic in D (F linear in D,
//! the DF J and K symmetric bilinear forms), so they differ by rounding
//! alone, the passes' reassociated sums over B's rows, `√N ε` of energies
//! of order 1 Eh, about 1e-15; 1e-10 is the issue's bar, orders above it.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Lease, Ledger, LockId,
    ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{Bases, Density, EriDims, EriManager, JkSum};
use fb_recipes::diis::{Diis, DiisRing, EnergyRing, Spins};

/// The densities of the history.
const M: usize = 4;
/// The columns of each orbital factor.
const O: usize = 5;
/// The bar on the energy, Eh.
const BAR: f64 = 1e-10;

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
    open: Slot<OpenOutput>,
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
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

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
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), (0, 0), budget);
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

/// What the probe leaves on the host.
#[derive(Default)]
struct Found {
    /// The EDIIS coefficients, the blended ones and the model energy.
    ediis: Vec<f64>,
    blended: Vec<f64>,
    model: f64,
    /// `E(c)` on the host from the same `E_i` and traces.
    host_model: f64,
    /// The energy of `D̃ = Σ c_i D_i` from its own pass.
    built: f64,
    /// The `E_i`, the model's values at the vertices.
    vertices: Vec<f64>,
    /// `E(c)` and the built density's energy at [`INTERIOR`].
    interior: (f64, f64),
}

/// A point inside the simplex, every coefficient positive.
const INTERIOR: [f64; M] = [0.4, 0.3, 0.2, 0.1];

struct ProbeOutput {
    /// The `M` densities and `D̃`.
    d: Vec<DeviceBuf<f64>>,
    /// Their `J − K/2`.
    g: Vec<DeviceBuf<f64>>,
    energies: DeviceBuf<f64>,
    traces: DeviceBuf<f64>,
    gram: DeviceBuf<f64>,
    coeff: DeviceBuf<f64>,
    ediis: DeviceBuf<f64>,
    model: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    h_m2: Option<PinnedBuf<f64>>,
    found: Found,
}

/// Orbital factor `i`, `n × O` column-major, entries in ±0.15.
fn factor(n: usize, i: usize) -> Vec<f64> {
    (0..n * O)
        .map(|at| {
            let h = (i * 104_729 + at * 7919) % 1013;
            0.3 * (h as f64 / 1013.0 - 0.5)
        })
        .collect()
}

/// `D_i = 2 C_i C_iᵀ`.
fn density(n: usize, i: usize) -> Vec<f64> {
    let c = factor(n, i);
    (0..n * n)
        .map(|at| {
            let (a, b) = (at % n, at / n);
            2.0 * (0..O).map(|k| c[a + n * k] * c[b + n * k]).sum::<f64>()
        })
        .collect()
}

/// A fixed symmetric one-electron matrix of mixed sign.
fn core(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|at| {
            let (a, b) = (at % n, at / n);
            let (lo, hi) = (a.min(b), a.max(b));
            let h = (lo * 7919 + hi * 104_729) % 997;
            0.01 * (h as f64 / 997.0 - 0.5)
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `½ tr D (2H + G)`, the electronic energy of D whose `J − K/2` is G.
fn energy_of(d: &[f64], h: &[f64], g: &[f64]) -> f64 {
    0.5 * d
        .iter()
        .zip(h.iter().zip(g))
        .map(|(d, (h, g))| d * (2.0 * h + g))
        .sum::<f64>()
}

/// `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fᵢ−Fⱼ)(Dᵢ−Dⱼ)]` on the host, from the
/// `E_i` and `tr(F_i D_j)` at `i + j m`, `m` the history.
fn model_at(e: &[f64], t: &[f64], c: &[f64]) -> f64 {
    let m = e.len();
    (0..m).map(|i| c[i] * e[i]).sum::<f64>()
        - 0.25
            * (0..m)
                .flat_map(|i| (0..m).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let mij = t[i + i * m] + t[j + j * m] - t[i + j * m] - t[j + i * m];
                    c[i] * c[j] * mij
                })
                .sum::<f64>()
}

#[derive(Clone, Copy)]
struct Probe;

impl Probe {
    /// `J − K/2` of the densities `of` into their `g`, one pass.
    fn pass(
        out: &mut ProbeOutput,
        s: &Shared,
        eri: &EriManager,
        held: &mut Held<'_>,
        of: &[usize],
    ) -> Status {
        let n2 = s.dims.n_ao * s.dims.n_ao;
        let d: Vec<_> = of
            .iter()
            .map(|&i| Density::Dense(part(&out.d[i], 0, n2)))
            .collect();
        let weights: Vec<(Vec<f64>, Vec<f64>)> = (0..of.len())
            .map(|t| {
                let mut j = vec![0.0; of.len()];
                let mut k = vec![0.0; of.len()];
                (j[t], k[t]) = (1.0, -0.5);
                (j, k)
            })
            .collect();
        let mut sums: Vec<_> = (out.g.iter_mut().enumerate())
            .filter(|(i, _)| of.contains(i))
            .zip(&weights)
            .map(|((_, b), (j, k))| JkSum {
                j,
                k,
                into: part_mut(b, 0, n2),
            })
            .collect();
        eri.build_jk(&s.dims, &s.basis, held, (&d, false), &mut sums)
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
        let n2 = s.dims.n_ao * s.dims.n_ao;
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            d: (0..M + 2).map(|_| budget.device(0, n2)).collect(),
            g: (0..M + 2).map(|_| budget.device(0, n2)).collect(),
            energies: budget.device(0, M),
            traces: budget.device(0, M * M),
            gram: budget.device(0, M * M),
            coeff: budget.device(0, M),
            ediis: budget.device(0, M),
            model: budget.device(0, 1),
            h_n2: Some(budget.pinned(0, n2)),
            h_m2: Some(budget.pinned(0, M * M)),
            found: Found::default(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let eri = &view.read(EriS).manager;
        let h = core(n);
        let ds: Vec<Vec<f64>> = (0..M).map(|i| density(n, i)).collect();
        let (mut h_n2, mut h_m2) = (out.h_n2.take().unwrap(), out.h_m2.take().unwrap());
        for (i, d) in ds.iter().enumerate() {
            h_n2.copy_from_slice(d);
            h_n2 = held.gpu(0).stream().upload(&mut out.d[i], h_n2)?.sync()?;
        }
        Self::pass(out, s, eri, held, &(0..M).collect::<Vec<_>>())?;
        let mut gs = Vec::new();
        for g in &out.g[..M] {
            h_n2 = held.gpu(0).stream().download(h_n2, g)?.sync()?;
            gs.push(h_n2.to_vec());
        }
        // Each density and its G scaled to tr(D_i G_i) = 1 (G is linear in
        // D): the vertices' two-electron energies equal, each of order 1 Eh,
        // the scale the bar is set at. The model is convex on the simplex,
        // but H's share differs between the vertices, so its least may
        // still be one; the interior point is the check no vertex makes
        // trivial.
        let mut ds = ds;
        for (d, g) in ds.iter_mut().zip(&mut gs) {
            let s = 1.0 / dot(d, g).sqrt();
            d.iter_mut().chain(g.iter_mut()).for_each(|v| *v *= s);
        }
        // F_i = H + G_i, E_i, and tr(F_i D_j) at i + j M.
        let fs: Vec<Vec<f64>> = gs
            .iter()
            .map(|g| h.iter().zip(g).map(|(a, b)| a + b).collect())
            .collect();
        let e: Vec<f64> = (0..M).map(|i| energy_of(&ds[i], &h, &gs[i])).collect();
        let mut t = vec![0.0; M * M];
        for i in 0..M {
            for j in 0..M {
                t[i + j * M] = dot(&fs[i], &ds[j]);
            }
        }
        // A residual of norm 10 at the newest: above any ediis_above, the
        // blend is EDIIS's alone.
        let mut gram = vec![0.0; M * M];
        gram[(M - 1) * M + (M - 1)] = 100.0;
        let up = |held: &mut Held<'_>, dst: &mut DeviceBuf<f64>, v: &[f64], h: PinnedBuf<f64>| {
            let mut h = h;
            h[..v.len()].copy_from_slice(v);
            held.gpu(0).stream().upload(dst, h)?.sync()
        };
        h_m2 = up(held, &mut out.energies, &e, h_m2)?;
        h_m2 = up(held, &mut out.traces, &t, h_m2)?;
        h_m2 = up(held, &mut out.gram, &gram, h_m2)?;
        h_m2 = up(held, &mut out.coeff, &[0.25; M], h_m2)?;
        fb_recipes::diis::ediis_solve(
            held.gpu(0),
            M,
            M,
            M - 1,
            &out.energies,
            &out.traces,
            &out.gram,
            (1.0, 1e-4, 1e-1),
            &mut out.coeff,
            &mut out.ediis,
            &mut out.model,
        )?;
        let read = |held: &mut Held<'_>, b: &DeviceBuf<f64>, h: PinnedBuf<f64>| {
            let h = held.gpu(0).stream().download(h, b)?.sync()?;
            Ok::<_, fb_core::error_handling::Error>((h[..b.len()].to_vec(), h))
        };
        let (c, hm) = read(held, &out.ediis, h_m2)?;
        let (blended, hm) = read(held, &out.coeff, hm)?;
        let (model, hm) = read(held, &out.model, hm)?;
        h_m2 = hm;
        // D̃ = Σ c_i D_i at the solve's c and at a fixed interior point, by
        // one pass of their own.
        let points = [c.clone(), INTERIOR.to_vec()];
        let mut tildes = Vec::new();
        for (k, p) in points.iter().enumerate() {
            let tilde: Vec<f64> = (0..n * n)
                .map(|at| (0..M).map(|i| p[i] * ds[i][at]).sum())
                .collect();
            h_n2.copy_from_slice(&tilde);
            h_n2 = held
                .gpu(0)
                .stream()
                .upload(&mut out.d[M + k], h_n2)?
                .sync()?;
            tildes.push(tilde);
        }
        Self::pass(out, s, eri, held, &[M, M + 1])?;
        let mut built = Vec::new();
        for (k, tilde) in tildes.iter().enumerate() {
            h_n2 = held.gpu(0).stream().download(h_n2, &out.g[M + k])?.sync()?;
            built.push(energy_of(tilde, &h, &h_n2));
        }
        out.found = Found {
            host_model: model_at(&e, &t, &c),
            ediis: c,
            blended,
            model: model[0],
            built: built[0],
            vertices: e.clone(),
            interior: (model_at(&e, &t, &INTERIOR), built[1]),
        };
        (out.h_n2, out.h_m2) = (Some(h_n2), Some(h_m2));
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

/// A water with no symmetry, bohr.
fn water() -> Molecule {
    let at = |element, [x, y, z]: [f64; 3]| Atom {
        position: Double3 { x, y, z },
        element,
    };
    Molecule::new(
        Vec::from([
            at(Element::O, [0.0, 0.0, 0.0]),
            at(Element::H, [1.43, 0.21, -1.07]),
            at(Element::H, [-1.38, 0.35, -1.12]),
        ]),
        0,
        1,
    )
}

/// The bus over the skew water in cc-pVDZ / cc-pVDZ-JKFIT on GPU 0.
fn bus() -> Arc<Run> {
    let m = water();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        open: Slot::new(),
    })
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ediis_model_is_the_built_densitys_energy() {
    fb_recipes::check_library().unwrap();
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus()).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let f = &plan.output(Probe).found;
    println!(
        "c^E = {:?}; E(c) = {:.12} (host {:.12}); built D's E = {:.12}; off {:.1e}",
        f.ediis,
        f.model,
        f.host_model,
        f.built,
        (f.built - f.model).abs()
    );
    assert!(f.ediis.iter().all(|&c| c >= 0.0), "{:?}", f.ediis);
    assert!((f.ediis.iter().sum::<f64>() - 1.0).abs() <= 1e-14);
    assert_eq!(f.blended, f.ediis, "above ediis_above the blend is EDIIS's");
    assert!(
        (f.model - f.host_model).abs() <= BAR,
        "{} {}",
        f.model,
        f.host_model
    );
    assert!((f.built - f.model).abs() <= BAR, "{} {}", f.built, f.model);
    let (interior, interior_built) = f.interior;
    println!(
        "at {INTERIOR:?}: E(c) = {interior:.12}, built D's E = {interior_built:.12}, off {:.1e}",
        (interior - interior_built).abs()
    );
    assert!((interior - interior_built).abs() <= BAR);
    // The solve's is the least: no vertex nor the interior point lower.
    for v in f.vertices.iter().chain([&interior]) {
        assert!(*v >= f.model - 1e-12, "{v} below {}", f.model);
    }
}

/// The open shell's history: three pairs.
const M_OPEN: usize = 3;
/// A point inside the open shell's simplex, every coefficient positive.
const INTERIOR_OPEN: [f64; M_OPEN] = [0.5, 0.3, 0.2];
/// The water cation's occupations, α then β.
const OCC: [usize; 2] = [5, 4];

/// The open shell's ring, carved from the step's scratch on gpu0, at
/// `n2 = n²`: the pairs' iterates and residuals, the Gram, the CDIIS
/// coefficients and flag, the energy half's spin densities and Fock
/// matrices, energies, traces, EDIIS coefficients and model energy, and
/// `F*`.
struct RingSpans {
    pairs: [Span<f64>; 4],
    singular: Span<i32>,
    energy: [Span<f64>; 6],
    star: Span<f64>,
}

fn ring_layout(n2: usize) -> (RingSpans, usize) {
    let (cap, mut l) = (M_OPEN, Layout::new());
    let spans = RingSpans {
        pairs: [
            l.span(cap * n2),
            l.span(cap * n2),
            l.span(cap * cap),
            l.span(cap),
        ],
        singular: l.span(1),
        energy: [
            l.span(cap * 2 * n2),
            l.span(cap * 2 * n2),
            l.span(cap),
            l.span(cap * cap),
            l.span(cap),
            l.span(1),
        ],
        star: l.span(n2),
    };
    (spans, l.bytes())
}

struct OpenOutput {
    /// Each pair's `[Dα, Dβ]` at `2i + σ`, then the two built points'.
    d: Vec<DeviceBuf<f64>>,
    /// Their `Gσ = J(Dα + Dβ) − K(Dσ)`.
    g: Vec<DeviceBuf<f64>>,
    /// Each pair's `Fσ = H + Gσ` at `2i + σ`.
    f: Vec<DeviceBuf<f64>>,
    /// Each pair's DIIS residual.
    e: Vec<DeviceBuf<f64>>,
    energies: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    h_m2: Option<PinnedBuf<f64>>,
    found: Found,
}

/// Pair `i`'s density of `spin`, α 0 or β 1: `C Cᵀ` over the first `OCC[spin]`
/// columns of factor `10 + i`, so `Dβ` lies inside `Dα`, as ROHF's do.
fn spin_density(n: usize, i: usize, spin: usize) -> Vec<f64> {
    let c = factor(n, 10 + i);
    (0..n * n)
        .map(|at| {
            let (a, b) = (at % n, at / n);
            (0..OCC[spin])
                .map(|k| c[a + n * k] * c[b + n * k])
                .sum::<f64>()
        })
        .collect()
}

/// A symmetric residual of entries in ±0.5, seeded by `i`: its norm,
/// about `n / √12`, is above any `ediis_above`.
fn residual(n: usize, i: usize) -> Vec<f64> {
    (0..n * n)
        .map(|at| {
            let (a, b) = (at % n, at / n);
            let (lo, hi) = (a.min(b), a.max(b));
            ((lo * 104_729 + hi * 7919 + i * 15_485_863) % 1009) as f64 / 1009.0 - 0.5
        })
        .collect()
}

#[derive(Clone, Copy)]
struct OpenProbe;

impl OpenProbe {
    /// `[Gα, Gβ]` of the pairs `of` into their `g`, one pass a pair.
    fn pass(
        out: &mut OpenOutput,
        s: &Shared,
        eri: &EriManager,
        held: &mut Held<'_>,
        of: &[usize],
    ) -> Status {
        let n2 = s.dims.n_ao * s.dims.n_ao;
        for &p in of {
            let d = [0, 1].map(|sp| Density::Dense(part(&out.d[2 * p + sp], 0, n2)));
            let [ga, gb] = &mut out.g[2 * p..2 * p + 2] else {
                unreachable!("two spins")
            };
            let mut sums = [
                JkSum {
                    j: &[1.0, 1.0],
                    k: &[-1.0, 0.0],
                    into: part_mut(ga, 0, n2),
                },
                JkSum {
                    j: &[1.0, 1.0],
                    k: &[0.0, -1.0],
                    into: part_mut(gb, 0, n2),
                },
            ];
            eri.build_jk(&s.dims, &s.basis, held, (&d, false), &mut sums)?;
        }
        Ok(())
    }
}

impl Step<Run> for OpenProbe {
    const NAME: &'static str = "open_probe";
    type Output = OpenOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<OpenOutput> {
        &bus.open
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<OpenOutput> {
        let n2 = s.dims.n_ao * s.dims.n_ao;
        lock_eri_and_every_gpu(budget);
        budget.scratch(0, Kind::Device, ring_layout(n2).1);
        let m = M_OPEN;
        Ok(OpenOutput {
            d: (0..2 * (m + 2)).map(|_| budget.device(0, n2)).collect(),
            g: (0..2 * (m + 2)).map(|_| budget.device(0, n2)).collect(),
            f: (0..2 * m).map(|_| budget.device(0, n2)).collect(),
            e: (0..m).map(|_| budget.device(0, n2)).collect(),
            energies: budget.device(0, m),
            h_n2: Some(budget.pinned(0, n2)),
            h_m2: Some(budget.pinned(0, m * m)),
            found: Found::default(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's pairs, ring and solve in the order its buffers are written"
    )]
    fn compute(
        out: &mut OpenOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, m) = (s.dims.n_ao, M_OPEN);
        let eri = &view.read(EriS).manager;
        let h = core(n);
        let (mut h_n2, mut h_m2) = (out.h_n2.take().unwrap(), out.h_m2.take().unwrap());
        let up = |held: &mut Held<'_>, dst: &mut DeviceBuf<f64>, v: &[f64], h: PinnedBuf<f64>| {
            let mut h = h;
            h[..v.len()].copy_from_slice(v);
            held.gpu(0).stream().upload(dst, h)?.sync()
        };
        let mut ds: Vec<Vec<f64>> = (0..2 * m)
            .map(|at| spin_density(n, at / 2, at % 2))
            .collect();
        for (d, buf) in ds.iter().zip(&mut out.d) {
            h_n2 = up(held, buf, d, h_n2)?;
        }
        Self::pass(out, s, eri, held, &(0..m).collect::<Vec<_>>())?;
        let mut gs = Vec::new();
        for g in &out.g[..2 * m] {
            h_n2 = held.gpu(0).stream().download(h_n2, g)?.sync()?;
            gs.push(h_n2.to_vec());
        }
        // Each pair and its G scaled to Σσ tr(Dσ Gσ) = 1 (G is linear in
        // the pair): the vertices' two-electron energies equal, each of
        // order 1 Eh, the scale the bar is set at. H's share differs
        // between the vertices, so the solve's least may still be one;
        // the interior point is the check no vertex makes trivial. The
        // scaled densities replace the built ones.
        for i in 0..m {
            let two = (0..2)
                .map(|sp| dot(&ds[2 * i + sp], &gs[2 * i + sp]))
                .sum::<f64>();
            let scale = 1.0 / two.sqrt();
            for at in [2 * i, 2 * i + 1] {
                ds[at]
                    .iter_mut()
                    .chain(gs[at].iter_mut())
                    .for_each(|v| *v *= scale);
            }
        }
        for (d, buf) in ds.iter().zip(&mut out.d) {
            h_n2 = up(held, buf, d, h_n2)?;
        }
        // Fσ = H + Gσ, E_i = ½ Σσ tr Dσ (2H + Gσ), and the open shell's
        // tr(F_i D_j) = Σσ tr(Fσ_i Dσ_j) at i + j M.
        let fs: Vec<Vec<f64>> = gs
            .iter()
            .map(|g| h.iter().zip(g).map(|(a, b)| a + b).collect())
            .collect();
        for (f, buf) in fs.iter().zip(&mut out.f) {
            h_n2 = up(held, buf, f, h_n2)?;
        }
        for (i, buf) in out.e.iter_mut().enumerate() {
            h_n2 = up(held, buf, &residual(n, i), h_n2)?;
        }
        let e: Vec<f64> = (0..m)
            .map(|i| {
                (0..2)
                    .map(|sp| energy_of(&ds[2 * i + sp], &h, &gs[2 * i + sp]))
                    .sum()
            })
            .collect();
        let mut t = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                t[i + j * m] = (0..2).map(|sp| dot(&fs[2 * i + sp], &ds[2 * j + sp])).sum();
            }
        }
        h_m2 = up(held, &mut out.energies, &e, h_m2)?;

        // The ring: each pair filed as the SCF files it, [Dα, Dβ] and
        // [Fα, Fβ], the device's traces summed over the spins; the last
        // turn's solve is over all three.
        let (spans, _) = ring_layout(n * n);
        let RingSpans {
            pairs: [iterates, residuals, gram, coefficients],
            singular,
            energy: [densities, spin_focks, energies, traces, ediis, model],
            star,
        } = spans;
        let dev = |span| scratch.device(0, span);
        let mut ring = DiisRing {
            iterates: dev(iterates),
            residuals: dev(residuals),
            gram: dev(gram),
            coefficients: dev(coefficients),
            singular: scratch.device(0, singular),
            energy: Some(EnergyRing {
                densities: dev(densities),
                spin_focks: Some(dev(spin_focks)),
                energies: dev(energies),
                traces: dev(traces),
                coefficients: dev(ediis),
                model: dev(model),
                cdiis_below: 1e-4,
                ediis_above: 1e-1,
            }),
        };
        let mut f_star = dev(star);
        let mut cursor = Diis::new(m);
        for i in 0..m {
            let turn = cursor.advance();
            let (da, db) = (&out.d[2 * i], &out.d[2 * i + 1]);
            let (fa, fb) = (&out.f[2 * i], &out.f[2 * i + 1]);
            ring.extrapolate(
                held.gpu(0),
                n * n,
                turn,
                (fa, &out.e[i]),
                (Spins::Open([da, db], [fa, fb]), &part(&out.energies, i, 1)),
                &mut f_star,
            )?;
        }
        let read = |held: &mut Held<'_>, b: &DeviceScratch<'_, f64>, h: PinnedBuf<f64>| {
            let h = held.gpu(0).stream().download(h, b)?.sync()?;
            Ok::<_, fb_core::error_handling::Error>((h[..b.len()].to_vec(), h))
        };
        let half = ring.energy.as_ref().expect("the energy half");
        let (c, hm) = read(held, &half.coefficients, h_m2)?;
        let (model, hm) = read(held, &half.model, hm)?;
        let (blended, hm) = read(held, &ring.coefficients, hm)?;
        h_m2 = hm;

        // (Σ cᵢDαᵢ, Σ cᵢDβᵢ) at the solve's c and at a fixed interior
        // point, by a pass of their own.
        let points = [c.clone(), INTERIOR_OPEN.to_vec()];
        let mut tildes = Vec::new();
        for (k, p) in points.iter().enumerate() {
            for sp in 0..2 {
                let tilde: Vec<f64> = (0..n * n)
                    .map(|at| (0..m).map(|i| p[i] * ds[2 * i + sp][at]).sum())
                    .collect();
                h_n2 = up(held, &mut out.d[2 * (m + k) + sp], &tilde, h_n2)?;
                tildes.push(tilde);
            }
        }
        Self::pass(out, s, eri, held, &[m, m + 1])?;
        let mut built = Vec::new();
        for k in 0..2 {
            let mut energy = 0.0;
            for sp in 0..2 {
                let at = 2 * (m + k) + sp;
                h_n2 = held.gpu(0).stream().download(h_n2, &out.g[at])?.sync()?;
                energy += energy_of(&tildes[2 * k + sp], &h, &h_n2);
            }
            built.push(energy);
        }
        out.found = Found {
            host_model: model_at(&e, &t, &c),
            ediis: c,
            blended,
            model: model[0],
            built: built[0],
            vertices: e.clone(),
            interior: (model_at(&e, &t, &INTERIOR_OPEN), built[1]),
        };
        (out.h_n2, out.h_m2) = (Some(h_n2), Some(h_m2));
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

/// EDIIS's model energy is exact at an open shell (tier 4): on the skew
/// water in cc-pVDZ / cc-pVDZ-JKFIT, three fixed pairs `(Dα_i, Dβ_i)` at
/// the water cation's occupations (`Dσ_i = C_i C_iᵀ` over the first 5 and
/// 4 columns of a fixed pseudo-random `C_i`, each pair scaled to one
/// two-electron energy) and a fixed symmetric H, `Fσ_i = H + J(Dα_i +
/// Dβ_i) − K(Dσ_i)` by one J/K call a pair and `E_i = ½ tr(D_i H + Dα_i
/// Fα_i + Dβ_i Fβ_i)`, are filed through [`fb_recipes::diis::DiisRing::extrapolate`]
/// as the SCF files an open shell's ([`fb_recipes::diis::Spins::Open`]), at
/// residuals above `ediis_above`, so its blend is EDIIS's alone, bitwise.
/// Its solve minimises `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fαᵢ−Fαⱼ)(Dαᵢ−Dαⱼ) +
/// (Fβᵢ−Fβⱼ)(Dβᵢ−Dβⱼ)]` over the device's spin-summed traces. Then the
/// pair `(Σ cᵢDαᵢ, Σ cᵢDβᵢ)` at the solve's c and at a fixed interior
/// point is built by a pass of its own, and each one's energy equals
/// `E(c)` within 1e-10 Eh; the solve's value is the host's `E(c)` from the
/// host's traces at its c, and no vertex nor the interior point is below
/// it.
///
/// The bar: the open-shell energy is quadratic in `(Dα, Dβ)` with
/// gradient `(Fα, Fβ)` (J and K symmetric bilinear forms), so the model
/// and the built pair's energy are the same quadratic and differ by
/// rounding alone, the passes' and the traces' reassociated sums over
/// `2n²` terms, `√N ε` of energies of order 1 Eh, about 1e-15; 1e-10 is
/// the closed shell's bar, orders above it.
/// Catches the open shell's model taken over one spin, or over the
/// Roothaan iterates, or a spin's trace filed at the other's: each moves
/// `E(c)` off the built pair's energy by the dropped spin's share, order 1.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_open_shell_ediis_model_is_the_built_pairs_energy() {
    fb_recipes::check_library().unwrap();
    let mut dag = Dag::new();
    dag.add(EriS).add(OpenProbe);
    let plan = dag.build(bus()).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let f = &plan.output(OpenProbe).found;
    println!(
        "open: c^E = {:?}; E(c) = {:.12} (host {:.12}); built pair's E = {:.12}; off {:.1e}",
        f.ediis,
        f.model,
        f.host_model,
        f.built,
        (f.built - f.model).abs()
    );
    assert!(f.ediis.iter().all(|&c| c >= 0.0), "{:?}", f.ediis);
    assert!((f.ediis.iter().sum::<f64>() - 1.0).abs() <= 1e-14);
    assert_eq!(f.blended, f.ediis, "above ediis_above the blend is EDIIS's");
    assert!(
        (f.model - f.host_model).abs() <= BAR,
        "{} {}",
        f.model,
        f.host_model
    );
    assert!((f.built - f.model).abs() <= BAR, "{} {}", f.built, f.model);
    let (interior, interior_built) = f.interior;
    println!(
        "open at {INTERIOR_OPEN:?}: E(c) = {interior:.12}, built pair's E = \
         {interior_built:.12}, off {:.1e}",
        (interior - interior_built).abs()
    );
    assert!((interior - interior_built).abs() <= BAR);
    for v in f.vertices.iter().chain([&interior]) {
        assert!(*v >= f.model - 1e-12, "{v} below {}", f.model);
    }
}
