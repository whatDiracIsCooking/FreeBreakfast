//! The derivative pass's fit on device arrays (#5747), beside today's
//! `EriManager::fit` over the same arrays, in one process on GPU 0.
//!
//! The molecule's manager is built as the `eri` step builds it (cc-pVDZ /
//! cc-pVDZ-JKFIT, `[eri]`'s defaults, its ERI buffer at least the L-RSB
//! gradient pass's calls' least, `fb_mcscf::gradient::adjoint_least`
//! spelled from the manager's public leasts). No SCF: the metric and its
//! factor are fixed by the geometry and the bases. The stores are three
//! adjoints' widened stores and their partner T^w, `n_aux × n_ao²` each,
//! seeded uniform in [-1, 1) on the host and uploaded once to device
//! arrays held whole.
//!
//! - **Before**: `EriManager::fit` over the host copies, one call for the
//!   three stores against the one partner, as `mcscf`'s
//!   `with_adjoints` makes it. Its rows are its own scopes: `fit` and
//!   under it `upload`, `trsm`, `product`, `download` and `weight`.
//! - **After**, on the device arrays: the partner and each store solved in
//!   place, one `fb_recipes::trsm` each against L (the same
//!   `fb_recipes::cholesky` of the same metric the build factors), X_z =
//!   (L⁻ᵀA_z)(L⁻ᵀB)ᵀ by one gemm, W_z = ½(X_z + X_zᵀ) by one geam, and the
//!   three W down. Nothing goes up: the stores are made on the device
//!   (#5746) and stay there for pass two (#5748). Its rows are scopes
//!   `trsm`, `product` and `download` under `device fit`. After it, the
//!   product again as a variant, `product in k cuts`: each store's gemm
//!   cut along its m columns into gemms of [`K_CUT`], summed in X.
//!
//! The run syncs every stage (`sync_stages`), so each row is the
//! device's time. Then the check: each fitted store and each W against
//! production's, ‖Δ‖_F ≤ 10 · n_aux · u · κ₂(L) · ‖·‖_F, κ₂(L) from the
//! eigenvalues of L Lᵀ.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/derivative_pass_share/target/release/fit <xyz> [charge]'
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its host arrays on the plain heap and waits on the stream"
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{
    DeviceSlice, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation,
    wwr_blas_side_mode,
};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, ScopeTime, Slot, Step, StepStreams,
    View,
};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};

/// The adjoints whose stores share the partner.
const STORES: usize = 3;
/// `[eri] ring`'s default.
const RING: usize = 2;
/// `[eri] schwarz_threshold`'s default.
const SCHWARZ: f64 = 1e-12;
/// L-RSB's occupied orbitals, 87 core and 12 active, for the pass's least.
const N_OCC: usize = 99;
/// The gradient's Lagrangian pairs (`mcscf/gpu/src/gradient.rs`).
const LAGRANGIAN_PAIRS: usize = 4;
/// The doubles of the pinned staging the seeds go up and the check comes
/// down through: 512 MiB.
const STAGE: usize = 1 << 26;
/// The seeds: the stores', the partner's.
const SEEDS: [u64; 2] = [0x5747_0000, 0x5747_1000];
/// The unit roundoff the bar is written at.
const U: f64 = 1.1e-16;
/// The columns of a cut of the product's variant.
const K_CUT: usize = 16384;
/// The host threads the seeds are drawn on.
const THREADS: usize = 6;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// What both steps read.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric, `n_aux²` column-major.
    metric: Vec<f64>,
    locks: Locks,
}

struct Run {
    ledger: Ledger,
    shared: Shared,
    eri: Slot<Eri>,
    fit: Slot<FitOut>,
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
        &self.shared.locks
    }
    fn sync_stages(&self) -> bool {
        true
    }
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The ledger hands out empty buffers past its cap: every buffer's length
/// is checked.
fn device<T: fb_core_gpu::budget::Plain>(
    what: &str,
    budget: &Budget<'_>,
    len: usize,
) -> Result<DeviceBuf<T>> {
    let buf = budget.device(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!("{what}: {len} past the cap")));
    }
    Ok(buf)
}

fn pinned<T: fb_core_gpu::budget::Plain>(
    what: &str,
    budget: &Budget<'_>,
    len: usize,
) -> Result<PinnedBuf<T>> {
    let buf = budget.pinned(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!("{what}: {len} past the cap")));
    }
    Ok(buf)
}

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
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
        let q = s.dims.n_aux;
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (SCHWARZ, false, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_every_gpu(budget);
        let metric = (0..budget.gpus())
            .map(|_| device("the metric", budget, q * q))
            .collect::<Result<_>>()?;
        Ok(Eri {
            manager,
            metric,
            staging: Some(pinned("the metric's staging", budget, q * q)?),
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
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The fit step's device arrays, its staging and what it found.
struct FitOut {
    /// The three stores, whole, then the partner.
    stores: DeviceBuf<f64>,
    partner: DeviceBuf<f64>,
    /// L, then L Lᵀ (its eigenvectors after syevd), X and the three W.
    l: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    eig: DeviceBuf<f64>,
    work: DeviceBuf<f64>,
    tile: DeviceBuf<f64>,
    flags: DeviceBuf<i32>,
    stage: Option<PinnedBuf<f64>>,
    h_w: Option<PinnedBuf<f64>>,
    h_flags: Option<PinnedBuf<i32>>,
    /// The report's lines, printed after the plan.
    lines: Vec<String>,
    /// Whether every compare met its bar.
    pass: bool,
}

#[derive(Clone, Copy)]
struct FitS;

/// The `(device, pinned)` least of the L-RSB gradient pass's manager
/// calls at k adjoints: `fb_mcscf::gradient::adjoint_least` at
/// `(n_occ, n_ao)`, spelled from the manager's public leasts.
fn pass_least(s: &Shared) -> (usize, usize) {
    let d = &s.dims;
    let fit = 2 * d.n_aux * size_of::<f64>();
    let calls = [
        EriManager::transform_least(d, (d.n_ao, N_OCC)),
        EriManager::coulomb_vector_least(d),
        (fit, fit),
        EriManager::three_center_least(d, &s.aux, (d.n_ao, d.n_ao), LAGRANGIAN_PAIRS, 1),
        EriManager::jk_least(d, (Some(N_OCC), 1), (2, RING)),
    ];
    calls
        .into_iter()
        .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

impl Step<Run> for FitS {
    const NAME: &'static str = "fit";
    type Output = FitOut;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<FitOut> {
        &bus.fit
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = pass_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<FitOut> {
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let len = q * n * n;
        let (device_bytes, pinned_bytes) = EriManager::fit_scratch(&s.dims, (0, 0));
        budget.scratch(0, Kind::Device, device_bytes);
        budget.scratch(0, Kind::Pinned, pinned_bytes);
        lock_eri_and_every_gpu(budget);
        let lwork = s.locks.query(budget, 0, |gpu| gpu.syevd_lwork(q))?;
        let tile = fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE;
        Ok(FitOut {
            stores: device("the stores", budget, STORES * len)?,
            partner: device("the partner", budget, len)?,
            l: device("L", budget, q * q)?,
            g: device("L Lᵀ", budget, q * q)?,
            x: device("X", budget, q * q)?,
            w: device("W", budget, STORES * q * q)?,
            eig: device("the eigenvalues", budget, q)?,
            work: device("syevd's work", budget, lwork)?,
            tile: device("the Cholesky tile", budget, tile)?,
            flags: device("the flags", budget, 2)?,
            stage: Some(pinned("the staging", budget, STAGE)?),
            h_w: Some(pinned("W's host end", budget, STORES * q * q)?),
            h_flags: Some(pinned("the flags' host end", budget, 2)?),
            lines: Vec::new(),
            pass: false,
        })
    }

    fn compute(
        out: &mut FitOut,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let (m, len) = (n * n, q * n * n);
        let mut lines = Vec::new();

        // The seeds, on the host and up whole.
        let t = Instant::now();
        let mut h_stores = vec![0.0; STORES * len];
        let mut h_partner = vec![0.0; len];
        seed(SEEDS[0], &mut h_stores);
        seed(SEEDS[1], &mut h_partner);
        lines.push(format!(
            "seeded on the host in {:.3} s",
            t.elapsed().as_secs_f64()
        ));
        let t = Instant::now();
        let mut stage = out.stage.take().expect("the staging is home");
        stage = up(held, stage, &h_stores, &mut out.stores)?;
        stage = up(held, stage, &h_partner, &mut out.partner)?;
        lines.push(format!(
            "seeds up ({:.2} GB, through {} MiB of pinned staging) in {:.3} s; not a row",
            ((STORES + 1) * len * 8) as f64 / 1e9,
            (STAGE * 8) >> 20,
            t.elapsed().as_secs_f64()
        ));

        // L, the build's factor of the same metric, and κ₂(L) from the
        // eigenvalues of L Lᵀ (its strict upper triangle zero).
        let gpu = held.gpu(0);
        let mut lower = s.metric.clone();
        for c in 0..q {
            for r in 0..c {
                lower[r + q * c] = 0.0;
            }
        }
        stage[..q * q].copy_from_slice(&lower);
        stage = gpu
            .stream()
            .upload(&mut part_mut(&mut out.l, 0, q * q), stage)?
            .sync()?;
        fb_recipes::cholesky(
            gpu,
            q,
            &mut out.l,
            &mut out.tile,
            &mut part_mut(&mut out.flags, 0, 1),
        )?;
        let (qi, mi) = (q as i32, m as i32);
        gpu.gemm(
            OP_N, OP_T, qi, qi, qi, 1.0, &out.l, qi, &out.l, qi, 0.0, &mut out.g, qi,
        )?;
        gpu.syevd(
            q,
            &mut out.g,
            &mut out.eig,
            &mut out.work,
            &mut part_mut(&mut out.flags, 1, 1),
        )?;
        let flags = gpu
            .stream()
            .download(out.h_flags.take().expect("home"), &out.flags)?
            .sync()?;
        if flags[0] != 0 || flags[1] != 0 {
            return Err(Error::numerical(format!(
                "the metric's factor ({}) or L Lᵀ's eigensolve ({}) failed",
                flags[0], flags[1]
            )));
        }
        out.h_flags = Some(flags);
        stage = gpu
            .stream()
            .download(stage, &part(&out.eig, 0, q))?
            .sync()?;
        let (low, high) = (stage[0], stage[q - 1]);
        let kappa = (high / low).sqrt();
        let unit = 10.0 * q as f64 * U * kappa;
        lines.push(format!(
            "κ₂(L) = {kappa:.4e} (L Lᵀ's eigenvalues {low:.4e} to {high:.4e}); \
             the bar is ‖Δ‖_F ≤ 10 · {q} · {U:e} · κ₂(L) · ‖·‖_F = {unit:.4e} ‖·‖_F"
        ));

        // Before: today's fit over the host copies.
        let mut w_prod = vec![0.0; STORES * q * q];
        let eri = view.read(EriS);
        eri.manager.fit(
            &s.dims,
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            usize::MAX,
            &mut h_stores,
            &h_partner,
            &mut w_prod,
        )?;
        drop(h_partner);

        // After: on the device arrays.
        let gpu = held.gpu(0);
        let (left, fill, diag) = (
            wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
            wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
            wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
        );
        let whole = scope!("device fit");
        let stage_t = scope!(trace, "trsm");
        fb_recipes::trsm(
            gpu,
            left,
            fill,
            OP_T,
            diag,
            qi,
            mi,
            1.0,
            &out.l,
            qi,
            &mut out.partner,
            qi,
        )?;
        for z in 0..STORES {
            fb_recipes::trsm(
                gpu,
                left,
                fill,
                OP_T,
                diag,
                qi,
                mi,
                1.0,
                &out.l,
                qi,
                &mut part_mut(&mut out.stores, z * len, len),
                qi,
            )?;
        }
        stage_t.end([gpu.stream()])?;
        let stage_p = scope!(trace, "product");
        product(gpu, out, (q, m), m)?;
        stage_p.end([gpu.stream()])?;
        let stage_d = scope!(trace, "download");
        let h_w = gpu
            .stream()
            .download(out.h_w.take().expect("home"), &out.w)?
            .sync()?;
        let w_one = h_w[..STORES * q * q].to_vec();
        out.h_w = Some(h_w);
        stage_d.end([gpu.stream()])?;
        whole.end([gpu.stream()])?;
        // The product's variant: each store's gemm cut along its m
        // columns, X summed over the cuts.
        let variant = scope!("product in k cuts");
        product(gpu, out, (q, m), K_CUT)?;
        variant.end([gpu.stream()])?;
        let h_w = gpu
            .stream()
            .download(out.h_w.take().expect("home"), &out.w)?
            .sync()?;
        let w_cut = h_w[..STORES * q * q].to_vec();
        out.h_w = Some(h_w);

        // The check, store by store and W by W.
        let mut pass = true;
        for z in 0..STORES {
            let mut sums = (0.0, 0.0, 0.0_f64);
            for off in (0..len).step_by(STAGE) {
                let count = STAGE.min(len - off);
                stage = gpu
                    .stream()
                    .download(stage, &part(&out.stores, z * len + off, count))?
                    .sync()?;
                let host = &h_stores[z * len + off..][..count];
                for (d, p) in stage[..count].iter().zip(host) {
                    sums.0 += (d - p) * (d - p);
                    sums.1 += p * p;
                    sums.2 = sums.2.max((d - p).abs());
                }
            }
            pass &= report(&mut lines, &format!("store {z}"), sums, unit);
            for (what, w) in [("W", &w_one), ("W, k cuts,", &w_cut)] {
                let mut sums = (0.0, 0.0, 0.0_f64);
                let (d, p) = (&w[z * q * q..][..q * q], &w_prod[z * q * q..][..q * q]);
                for (d, p) in d.iter().zip(p) {
                    sums.0 += (d - p) * (d - p);
                    sums.1 += p * p;
                    sums.2 = sums.2.max((d - p).abs());
                }
                pass &= report(&mut lines, &format!("{what} {z}"), sums, unit);
            }
        }
        out.stage = Some(stage);
        out.lines = lines;
        out.pass = pass;
        Ok(())
    }
    fn load(
        _: &mut FitOut,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &FitOut,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Each store's W_z = ½(X_z + X_zᵀ), X_z = Ã_z B̃ᵀ over the fitted device
/// arrays, by gemms over cuts of at most `cut` of the m columns, summed in
/// X, and one geam.
fn product(
    gpu: &fb_core_gpu::device::GpuResources,
    out: &mut FitOut,
    (q, m): (usize, usize),
    cut: usize,
) -> Status {
    let qi = q as i32;
    let len = q * m;
    for z in 0..STORES {
        for c0 in (0..m).step_by(cut) {
            let count = cut.min(m - c0);
            gpu.gemm(
                OP_N,
                OP_T,
                qi,
                qi,
                count as i32,
                1.0,
                &part(&out.stores, z * len + q * c0, q * count),
                qi,
                &part(&out.partner, q * c0, q * count),
                qi,
                if c0 == 0 { 0.0 } else { 1.0 },
                &mut out.x,
                qi,
            )?;
        }
        gpu.geam(
            OP_N,
            OP_T,
            qi,
            qi,
            0.5,
            &out.x,
            qi,
            0.5,
            &out.x,
            qi,
            &mut part_mut(&mut out.w, z * q * q, q * q),
            qi,
        )?;
    }
    Ok(())
}

/// One compare's line, `(Σ Δ², Σ ref², max |Δ|)` against `unit · ‖ref‖_F`.
fn report(lines: &mut Vec<String>, what: &str, (dd, rr, most): (f64, f64, f64), unit: f64) -> bool {
    let (delta, norm) = (dd.sqrt(), rr.sqrt());
    let bar = unit * norm;
    let ok = delta <= bar;
    lines.push(format!(
        "{what}: ‖Δ‖_F = {delta:.4e} against the bar {bar:.4e} (‖·‖_F = {norm:.4e}, \
         ‖Δ‖_F / ‖·‖_F = {:.3e}, max |Δ| = {most:.3e}): {}",
        delta / norm,
        if ok { "ok" } else { "FAIL" }
    ));
    ok
}

/// `into[i]` uniform in [-1, 1), a pure function of `seed` and `i`, drawn on
/// [`THREADS`] threads.
fn seed(seed: u64, into: &mut [f64]) {
    let each = into.len().div_ceil(THREADS).max(1);
    std::thread::scope(|scope| {
        for (t, chunk) in into.chunks_mut(each).enumerate() {
            scope.spawn(move || {
                for (i, x) in chunk.iter_mut().enumerate() {
                    let mut z = seed
                        .wrapping_add(((t * each + i) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    *x = (z >> 11) as f64 * (2.0 / (1u64 << 53) as f64) - 1.0;
                }
            });
        }
    });
}

/// `host` up into `dev` through the pinned `stage`, a chunk at a time.
fn up(
    held: &mut Held<'_>,
    mut stage: PinnedBuf<f64>,
    host: &[f64],
    dev: &mut DeviceBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    let s = held.gpu(0).stream();
    for off in (0..host.len()).step_by(STAGE) {
        let count = STAGE.min(host.len() - off);
        stage[..count].copy_from_slice(&host[off..][..count]);
        stage = s.upload(&mut part_mut(dev, off, count), stage)?.sync()?;
    }
    Ok(stage)
}

/// The rows of a step's scopes, each indented under its parent.
fn rows(scopes: &[ScopeTime]) {
    for row in scopes {
        let mut depth = 0;
        let mut at = row.parent;
        while let Some(p) = at {
            depth += 1;
            at = scopes[p].parent;
        }
        println!(
            "{:indent$}{:<14} {:>4} calls {:>9.3} s",
            "",
            row.name,
            row.count,
            row.total.as_secs_f64(),
            indent = 2 * depth
        );
    }
}

fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let mut args = std::env::args().skip(1);
    let xyz = PathBuf::from(
        args.next()
            .ok_or_else(|| Error::config("usage: fit <xyz> [charge]"))?,
    );
    let charge: i32 = (args.next().map_or(Ok(1), |c| c.parse()))
        .map_err(|e| Error::config(format!("the charge: {e}")))?;
    let mol = fb_io::xyz::read_xyz(&xyz, charge, 1)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&mol);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    println!(
        "molecule {}: {} atoms, {n} AOs, {q} aux functions; a store n_aux × n_ao² = {} doubles \
         ({:.2} GB), {STORES} stores and the partner {:.2} GB",
        xyz.display(),
        basis.natoms(),
        q * n * n,
        (q * n * n * 8) as f64 / 1e9,
        ((STORES + 1) * q * n * n * 8) as f64 / 1e9
    );
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            locks: Locks::new(&devices),
        },
        eri: Slot::new(),
        fit: Slot::new(),
    });
    let least = pass_least(&bus.shared);
    println!(
        "the pass's least of the ERI buffer: {} device bytes, {} pinned",
        least.0, least.1
    );
    let mut dag = Dag::new();
    dag.add(EriS).add(FitS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    let times = plan.execute(&executor)?;
    for t in &times {
        println!("step '{}': {:.3} s", t.name, t.run.as_secs_f64());
        if t.name == FitS::NAME {
            rows(&t.scopes);
        }
    }
    let out = plan.output(FitS);
    for line in &out.lines {
        println!("{line}");
    }
    println!("check: {}", if out.pass { "pass" } else { "FAIL" });
    if out.pass {
        Ok(())
    } else {
        Err(Error::numerical("a compare is past its bar"))
    }
}
