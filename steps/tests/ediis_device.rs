//! EDIIS's model energy is exact for RHF (tier 4): on a skew water in
//! cc-pVDZ / cc-pVDZ-JKFIT, `M` fixed densities `D_i = 2 C_i C_iᵀ` (each
//! `C_i` `n_ao × 5` of fixed pseudo-random entries, scaled to one
//! two-electron energy) and a fixed symmetric H, `F_i = H + J_i − K_i/2`
//! by one J/K pass and `E_i = ½ tr D_i (H + F_i)`; [`fb_diis::ediis_solve`]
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

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};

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

    fn run(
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
        eri.build_jk(&s.dims, &s.basis, held, (&d, false), &mut sums, None)
    }
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);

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

    fn run(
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
        Probe::pass(out, s, eri, held, &(0..M).collect::<Vec<_>>())?;
        let mut gs = Vec::new();
        for g in &out.g[..M] {
            h_n2 = held.gpu(0).stream().download(h_n2, g)?.sync()?;
            gs.push(h_n2.to_vec());
        }
        // Each density and its G scaled to tr(D_i G_i) = 1 (G is linear in
        // D): the vertices' two-electron energies equal, so the convex
        // model's least is on no vertex.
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
        fb_diis::ediis_solve(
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
        let model_at = |c: &[f64]| {
            (0..M).map(|i| c[i] * e[i]).sum::<f64>()
                - 0.25
                    * (0..M)
                        .flat_map(|i| (0..M).map(move |j| (i, j)))
                        .map(|(i, j)| {
                            let mij = t[i + i * M] + t[j + j * M] - t[i + j * M] - t[j + i * M];
                            c[i] * c[j] * mij
                        })
                        .sum::<f64>()
        };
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
        Probe::pass(out, s, eri, held, &[M, M + 1])?;
        let mut built = Vec::new();
        for (k, tilde) in tildes.iter().enumerate() {
            h_n2 = held.gpu(0).stream().download(h_n2, &out.g[M + k])?.sync()?;
            built.push(energy_of(tilde, &h, &h_n2));
        }
        out.found = Found {
            host_model: model_at(&c),
            ediis: c,
            blended,
            model: model[0],
            built: built[0],
            vertices: e.clone(),
            interior: (model_at(&INTERIOR), built[1]),
        };
        (out.h_n2, out.h_m2) = (Some(h_n2), Some(h_m2));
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ediis_model_is_the_built_densitys_energy() {
    fb_diis::check_library().unwrap();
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
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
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
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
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
