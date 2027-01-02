//! Today's derivative pass against itself screened on its adjoint (#7113).
//!
//! A cell is a kept shell pair against an aux shell. Its estimate is
//!
//! ```text
//! est = max |Γ_mnP + Γ_nmP| · [ (‖∂A‖ + ‖∂B‖) ‖P‖ + ‖mn‖ ‖∂P‖ ]
//! ```
//!
//! over the block and every density of the pass, the norms `bound`'s, so
//! it bounds every component of the cell's gradient. For each threshold
//! the cells below it are dropped, two ways, in one process:
//!
//! - **zeroed**: their blocks of Γ zeroed, then today's
//!   `EriManager::three_center_run` over the rest: the error is this
//!   pass's against the unscreened one's;
//! - **dropped**: today's kernels over the cells left, Γ whole: the
//!   launches a port would make, and their seconds.
//!
//! Γ is a real run's, dumped by `gamma_dump.patch`; the pass takes it as a
//! store against identity factors at scale ½, `2 s Σ S L R = S`.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     target/cuda/release/fb-derivative-screen <xyz> <dump>'
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its host arrays on the plain heap and waits on the stream"
)]

mod bound;

use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bound::{Norms, norms};
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_derivative_pass_share::{Aux, Bra, CELL_FIELDS, aux_records, bra_records};
use fb_integrals::df_eri::{
    Bases, Columns, EriDims, EriManager, Past, ResidentScratch, RunDensity, Store,
};
use fb_integrals_sys::{FB_THREE_CENTER_GRADIENT_CELL_TARGET, three_center_gradient_class};

/// `[eri] ring`'s and `schwarz_threshold`'s defaults.
const RING: usize = 2;
const SCHWARZ: f64 = 1e-12;
/// The issue's thresholds, 0 first, and two past them, so that the
/// loosest that holds has one that does not beside it.
const THRESHOLDS: [f64; 10] = [0.0, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
/// #4969's bar on the step's gradient, hartree/bohr.
const BAR: f64 = 1e-6;
/// Threshold 0's bar, relative.
const SAME: f64 = 1e-12;
/// The cells launched alone to hold the estimate to its claim.
const SAMPLES: usize = 400;
const THREADS: usize = 6;
/// The doubles of a staged copy.
const STAGE: usize = 1 << 25;
const TARGET: usize = FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize;

/// Γ of every density, `(Q, i, j)` at `Q + n_aux (i + n_ao (j + n_ao z))`.
struct Gamma {
    dens: usize,
    values: Vec<f64>,
}

impl Gamma {
    /// `gamma_dump.patch`'s file: the pass's batches, one after another.
    fn read(path: &PathBuf, (n, q): (usize, usize)) -> Result<Gamma> {
        let io = |e: std::io::Error| Error::config(format!("{}: {e}", path.display()));
        let mut from =
            std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(path).map_err(io)?);
        let (mut dens, mut values, mut next) = (0, Vec::new(), 0);
        while next < q {
            let mut head = [0u8; 40];
            from.read_exact(&mut head).map_err(io)?;
            let at = |i: usize| i64::from_le_bytes(head[8 * i..][..8].try_into().unwrap()) as usize;
            let (p0, rows) = (at(0), at(1));
            if (at(3), at(4), p0) != (n, q, next) || (next > 0 && at(2) != dens) {
                return Err(Error::config("the dump is not one pass over this molecule"));
            }
            dens = at(2);
            values.resize(dens * q * n * n, 0.0);
            let mut bytes = vec![0u8; 8 * rows];
            for col in 0..dens * n * n {
                from.read_exact(&mut bytes).map_err(io)?;
                for (v, b) in values[q * col + p0..]
                    .iter_mut()
                    .zip(bytes.as_chunks::<8>().0)
                {
                    *v = f64::from_le_bytes(*b);
                }
            }
            next += rows;
        }
        if from.read(&mut [0u8; 1]).map_err(io)? != 0 {
            return Err(Error::config("the dump holds more than one pass"));
        }
        Ok(Gamma { dens, values })
    }
}

/// What both steps read.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric, `n_aux²` column-major.
    metric: Vec<f64>,
    gamma: Gamma,
    locks: Locks,
    /// The bra and aux records on GPU 0, formed before the plan.
    records: OnceLock<(Bra, Aux)>,
}

struct Run {
    ledger: Ledger,
    shared: Shared,
    eri: Slot<Eri>,
    screen: Slot<Out>,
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

/// `step`'s load and write, which this bus never calls or needs.
macro_rules! no_files {
    ($out:ty) => {
        fn load(
            _: &mut $out,
            _: &View<'_, Run, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            unreachable!("the bus never loads {}", Self::NAME)
        }
        fn write(
            _: &$out,
            _: &View<'_, Run, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &WriteScratch<'_>,
        ) -> Status {
            Ok(())
        }
    };
}

/// The manager and the metric it is built from (`fit`'s step).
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
            Bases::new(&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
    no_files!(Eri);
}

/// The screen's device arrays and what it printed.
struct Out {
    /// Γ whole, for the dropped form.
    gamma: DeviceBuf<f64>,
    /// The identity, the store's two factors.
    one: DeviceBuf<f64>,
    /// A density of zeros, the one Coulomb pair's.
    zero: DeviceBuf<f64>,
    acc: DeviceBuf<f64>,
    cells_dev: DeviceBuf<i32>,
    h_cells: Option<PinnedBuf<i32>>,
    h_acc: Option<PinnedBuf<f64>>,
    stage: Option<PinnedBuf<f64>>,
    lines: Vec<String>,
    pass: bool,
}

/// One launch's cells: a class's kept pairs against the aux shells of one
/// momentum, each with its estimate.
struct Launch {
    class: usize,
    lp: i32,
    shells: Vec<usize>,
    /// `est[pair][k]`, k over `shells`, row by row.
    est: Vec<f64>,
}

/// The pass's launches with one batch of every aux function, and their
/// estimates.
fn estimates(s: &Shared, bra: &Bra) -> Vec<Launch> {
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let aux_norms: Vec<Norms> = s.aux.shells().iter().map(|p| norms(p, None)).collect();
    let shell_at: std::collections::HashMap<i32, usize> = (0..s.basis.nshells())
        .map(|k| (s.basis.ao_offset_sphe(k) as i32, k as usize))
        .collect();
    let l_max = s
        .aux
        .shells()
        .iter()
        .map(|a| a.angular_momentum())
        .max()
        .unwrap_or(0);
    let mut out = Vec::new();
    for (c, kept) in bra.kept.iter().enumerate() {
        let mut of_pair = vec![Vec::new(); kept.len()];
        std::thread::scope(|scope| {
            let each = kept.len().div_ceil(THREADS).max(1);
            for (pairs, rows) in kept.chunks(each).zip(of_pair.chunks_mut(each)) {
                let (aux_norms, shell_at) = (&aux_norms, &shell_at);
                scope.spawn(move || {
                    for (p, row) in pairs.iter().zip(rows) {
                        let (a, b) = (shell_at[&p[2]], shell_at[&p[3]]);
                        let (sa, sb) = (&s.basis.shells()[a], &s.basis.shells()[b]);
                        let pair = norms(sa, Some(sb));
                        let mut most = vec![0.0_f64; q];
                        for z in 0..s.gamma.dens {
                            for i in 0..sa.function_count_sphe() as usize {
                                for j in 0..sb.function_count_sphe() as usize {
                                    let (i, j) = (p[2] as usize + i, p[3] as usize + j);
                                    let x = &s.gamma.values[q * (i + n * (j + n * z))..][..q];
                                    let y = &s.gamma.values[q * (j + n * (i + n * z))..][..q];
                                    // A shell with itself is read once.
                                    let f = if a == b { 0.5 } else { 1.0 };
                                    for (m, (x, y)) in most.iter_mut().zip(x.iter().zip(y)) {
                                        *m = m.max(f * (x + y).abs());
                                    }
                                }
                            }
                        }
                        *row = (s.aux.shells().iter().zip(aux_norms).enumerate())
                            .map(|(k, (shell, aux))| {
                                let at = s.aux.ao_offset_sphe(k as u32) as usize;
                                let top = most[at..][..shell.function_count_sphe() as usize]
                                    .iter()
                                    .fold(0.0_f64, |m, v| m.max(*v));
                                top * ((pair.bra + pair.ket) * aux.plain + pair.plain * aux.bra)
                            })
                            .collect();
                    }
                });
            }
        });
        for lp in 0..=l_max {
            let shells: Vec<usize> = (s.aux.shells().iter().enumerate())
                .filter(|(_, a)| a.angular_momentum() == lp)
                .map(|(k, _)| k)
                .collect();
            if kept.is_empty() || shells.is_empty() {
                continue;
            }
            let est = (of_pair.iter())
                .flat_map(|row| shells.iter().map(|&k| row[k]))
                .collect();
            out.push(Launch {
                class: c,
                lp,
                shells,
                est,
            });
        }
    }
    out
}

/// The cells of `launch` that `keep` takes, field-major, cut into
/// sub-cells as `split.rs` cuts them (`fb_derivative_pass_share::cells`,
/// with a choice of cells); their record products beside them.
fn cells(
    launch: &Launch,
    pairs: &[[i32; 6]],
    aux: &Aux,
    keep: impl Fn(f64) -> bool,
) -> (usize, Vec<i32>, usize) {
    let size = |r: (i32, i32)| (r.1 - r.0) as usize;
    let near = |r: (i32, i32), k: usize, i: usize| {
        (
            r.0 + (size(r) * i / k) as i32,
            r.0 + (size(r) * (i + 1) / k) as i32,
        )
    };
    let n_shell = launch.shells.len();
    let left = || {
        (launch.est.iter().enumerate())
            .filter(|(_, e)| keep(**e))
            .map(|(at, _)| {
                let (p, s) = (&pairs[at / n_shell], launch.shells[at % n_shell]);
                (p, s, (p[0], p[1]), (aux.rec[s], aux.rec[s + 1]))
            })
    };
    let work: usize = left().map(|(_, _, b, a)| size(b) * size(a)).sum();
    let w = work.div_ceil(TARGET).max(1);
    let mut rows: Vec<[i32; CELL_FIELDS]> = Vec::new();
    for (p, s, b, a) in left() {
        let (nb, na) = (size(b), size(a));
        let (k_a, k_b) = if nb * na <= w {
            (1, 1)
        } else {
            let k_a = (nb * na).div_ceil(w).min(na);
            (k_a, (nb * na.div_ceil(k_a)).div_ceil(w).min(nb))
        };
        for i in 0..k_b {
            let br = near(b, k_b, i);
            for j in 0..k_a {
                let ar = near(a, k_a, j);
                rows.push([
                    br.0,
                    br.1,
                    ar.0,
                    ar.1,
                    p[2],
                    p[3],
                    aux.sph[s],
                    p[4],
                    p[5],
                    aux.atom[s],
                ]);
            }
        }
    }
    let mut out = vec![0i32; CELL_FIELDS * rows.len()];
    for (k, row) in rows.iter().enumerate() {
        for (f, v) in row.iter().enumerate() {
            out[f * rows.len() + k] = *v;
        }
    }
    (rows.len(), out, work)
}

/// Today's kernels over the cells `keep` takes, Γ whole: the terms, the
/// launches, their synced seconds (upload and the launcher's check of the
/// cells with them) and their record products.
fn dropped(
    gpu: &GpuResources,
    s: &Shared,
    (bra, ax): (&Bra, &Aux),
    launches: &[Launch],
    keep: impl Fn(usize, f64) -> bool,
    out: &mut Out,
) -> Result<(Vec<f64>, usize, f64, usize)> {
    let (d, stream, n_atom) = (&s.dims, gpu.stream(), s.basis.natoms() as usize);
    let dens = s.gamma.dens;
    stream.zero(&mut out.acc)?;
    let (mut made, mut seconds, mut products) = (0, 0.0, 0);
    for (i, launch) in launches.iter().enumerate() {
        let class = &d.classes[launch.class];
        let (n_cell, list, work) = cells(launch, &bra.kept[launch.class], ax, |e| keep(i, e));
        if n_cell == 0 {
            continue;
        }
        let mut home = out.h_cells.take().expect("home");
        let mut h = home.tenant(&Layout::new().span::<i32>(list.len()));
        h.copy_from_slice(&list);
        stream.sync()?;
        let start = Instant::now();
        drop(
            three_center_gradient_class(
                stream,
                (class.la, class.lb, launch.lp),
                class.n_rec,
                &bra.rec_f[launch.class],
                d.n_aux_prim,
                &ax.dev,
                n_cell,
                h,
                &mut out.cells_dev,
                (d.n_ao, d.n_aux, n_atom, dens),
                &out.gamma,
                &mut out.acc,
            )?
            .sync()?,
        );
        stream.sync()?;
        seconds += start.elapsed().as_secs_f64();
        out.h_cells = Some(home);
        made += 1;
        products += work;
    }
    let h = stream
        .download(out.h_acc.take().expect("home"), &out.acc)?
        .sync()?;
    let g = h[..].to_vec();
    out.h_acc = Some(h);
    Ok((g, made, seconds, products))
}

/// The largest |got − want|.
fn off(got: &[f64], want: &[f64]) -> f64 {
    (got.iter().zip(want)).fold(0.0, |m, (a, b)| {
        let d = (a - b).abs();
        if d.is_nan() { f64::INFINITY } else { m.max(d) }
    })
}

#[derive(Clone, Copy)]
struct ScreenS;

impl Step<Run> for ScreenS {
    const NAME: &'static str = "screen";
    type Output = Out;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Out> {
        &bus.screen
    }
    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }
    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let n = s.dims.n_ao;
        let (device, pinned) =
            EriManager::three_center_least(&s.dims, &s.aux, Columns::new(n, n), 1, 1);
        on.bytes(EriS, device, pinned);
    }
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Out> {
        let (n, q, dens) = (s.dims.n_ao, s.dims.n_aux, s.gamma.dens);
        let n_atom = s.basis.natoms() as usize;
        let Past {
            device: d,
            pinned: p,
        } = EriManager::three_center_scratch(&s.dims, n_atom, dens, Past::NONE);
        budget.scratch(0, Kind::Device, d);
        budget.scratch(0, Kind::Pinned, p);
        lock_eri_and_every_gpu(budget);
        let (bra, _) = s.records.get().expect("the records are formed first");
        let most = bra.kept.iter().map(Vec::len).max().unwrap_or(0);
        let cap = CELL_FIELDS * (most * s.aux.nshells() as usize + 4 * TARGET);
        let acc = dens * 3 * n_atom;
        Ok(Out {
            gamma: device("Γ", budget, dens * q * n * n)?,
            one: device("the identity", budget, n * n)?,
            zero: device("a density", budget, n * n)?,
            acc: device("the terms", budget, acc)?,
            cells_dev: device("the cells", budget, cap)?,
            h_cells: Some(pinned("the cells' staging", budget, cap)?),
            h_acc: Some(pinned("the terms' host end", budget, acc)?),
            stage: Some(pinned("the staging", budget, STAGE)?),
            lines: Vec::new(),
            pass: false,
        })
    }

    #[allow(clippy::too_many_lines, reason = "the harness, step for step")]
    fn compute(
        out: &mut Out,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, dens) = (s.dims.n_ao, s.dims.n_aux, s.gamma.dens);
        let (n_atom, len) = (s.basis.natoms() as usize, q * n * n);
        let g_len = 3 * n_atom;
        let (bra, ax) = s.records.get().expect("the records are formed first");
        {
            let stream = held.gpu(0).stream();
            let mut stage = out.stage.take().expect("home");
            for at in (0..dens * len).step_by(STAGE) {
                let count = STAGE.min(dens * len - at);
                stage[..count].copy_from_slice(&s.gamma.values[at..][..count]);
                stage = stream
                    .upload(&mut part_mut(&mut out.gamma, at, count), stage)?
                    .sync()?;
            }
            stage[..n * n].fill(0.0);
            (0..n).for_each(|i| stage[i * (n + 1)] = 1.0);
            out.stage = Some(
                stream
                    .upload(&mut part_mut(&mut out.one, 0, n * n), stage)?
                    .sync()?,
            );
            stream.zero(&mut out.zero)?;
        }
        let t = Instant::now();
        let launches = estimates(s, bra);
        println!(
            "estimates on the host in {:.2} s",
            t.elapsed().as_secs_f64()
        );

        // Today's pass over a store that is Γ itself.
        let zeros = vec![0.0; q];
        let mut run_scratch = ResidentScratch::new(scratch, Past::NONE);
        let eri = view.read(EriS);
        let (one, zero) = (part(&out.one, 0, n * n), part(&out.zero, 0, n * n));
        let mut today = |held: &mut Held<'_>, gamma: &[f64]| -> Result<(Vec<f64>, f64)> {
            let pairs = [(&zeros[..], zero)];
            let run: Vec<_> = (gamma.chunks(len))
                .map(|slab| RunDensity {
                    store: Store::new((None, slab), one, one, 0.5),
                    coulomb: &pairs[..],
                })
                .collect();
            let mut g = vec![0.0; dens * g_len];
            let start = Instant::now();
            eri.manager.three_center_run(
                &s.dims,
                Bases::new(&s.basis, &s.aux),
                held,
                &mut run_scratch,
                &run,
                &mut g,
            )?;
            Ok((g, start.elapsed().as_secs_f64()))
        };
        // The device arrays `today` borrows lie apart from `dropped`'s.
        let (g0, first) = today(held, &s.gamma.values)?;
        let mut rows = Vec::new();
        let mut screened = s.gamma.values.clone();
        let mut at_or_below = 0.0;
        for tau in THRESHOLDS {
            for launch in &launches {
                for (at, &e) in launch.est.iter().enumerate() {
                    if e < tau && e >= at_or_below {
                        zero_block(
                            &mut screened,
                            s,
                            &bra.kept[launch.class][at / launch.shells.len()],
                            launch.shells[at % launch.shells.len()],
                        );
                    }
                }
            }
            at_or_below = tau;
            let (g, seconds) = today(held, &screened)?;
            rows.push((tau, g, seconds));
        }
        drop(screened);
        let gpu = held.gpu(0);
        let total: usize = launches.iter().map(|l| l.est.len()).sum();
        // The launches' first loads are not timed.
        dropped(gpu, s, (bra, ax), &launches, |_, _| true, out)?;
        let mut lines = vec![format!(
            "today's pass, unscreened: {first:.3} s; ‖g‖_∞ a density {:?}; width {} rows",
            g0.chunks(g_len)
                .map(|g| off(g, &vec![0.0; g_len]))
                .collect::<Vec<_>>(),
            eri.manager.gradient_width()
        )];
        let mut pass = true;
        let mut whole = None;
        for (tau, zeroed, today_s) in &rows {
            let tau = *tau;
            let (g, made, seconds, products) =
                dropped(gpu, s, (bra, ax), &launches, |_, e| e >= tau, out)?;
            let (all_s, all_p) = *whole.get_or_insert((seconds, products));
            let left: usize = (launches.iter())
                .map(|l| l.est.iter().filter(|e| **e >= tau).count())
                .sum();
            // The estimate's own claim: the dropped cells' sum an atom.
            let mut claim = vec![0.0; n_atom];
            for l in &launches {
                for (at, e) in l.est.iter().enumerate().filter(|(_, e)| **e < tau) {
                    let p = &bra.kept[l.class][at / l.shells.len()];
                    let mut atoms = [p[4], p[5], ax.atom[l.shells[at % l.shells.len()]]];
                    atoms.sort_unstable();
                    for (i, a) in atoms.iter().enumerate() {
                        if i == 0 || atoms[i - 1] != *a {
                            claim[*a as usize] += e;
                        }
                    }
                }
            }
            let claim = claim.iter().fold(0.0_f64, |m, c| m.max(*c));
            let errors: Vec<f64> = (zeroed.chunks(g_len).zip(g0.chunks(g_len)))
                .map(|(a, b)| off(a, b))
                .collect();
            let error = errors.iter().fold(0.0_f64, |m, e| m.max(*e));
            let top = off(&g0, &vec![0.0; g0.len()]);
            if tau == 0.0 {
                pass &= error <= SAME * top && off(&g, &g0) <= SAME * top;
            }
            pass &= error <= claim + SAME * top;
            lines.push(format!(
                "tau {tau:.0e}: cells left {left} of {total}, dropped {:.2} %; record products dropped {:.2} %; \
                 launches {made}; kernels {:.4} s, {:.2} % off; today's pass {today_s:.3} s; \
                 error {error:.3e} [{}] {}; the claim {claim:.2e}; dropped against zeroed {:.1e}, relative {:.1e}",
                100.0 * (1.0 - left as f64 / total as f64),
                100.0 * (1.0 - products as f64 / all_p as f64),
                seconds,
                100.0 * (1.0 - seconds / all_s),
                errors.iter().map(|e| format!("{e:.2e}")).collect::<Vec<_>>().join(" "),
                if error <= BAR { "holds 1e-6" } else { "past 1e-6" },
                off(&g, zeroed),
                off(&g, zeroed) / top,
            ));
        }
        // Single cells against their estimates, spread over every launch.
        let every = total / SAMPLES + 1;
        let (mut seen, mut ratios) = (0, Vec::new());
        for (i, l) in launches.iter().enumerate() {
            for (at, &e) in l.est.iter().enumerate() {
                seen += 1;
                if seen % every != 0 || e == 0.0 {
                    continue;
                }
                let alone = Launch {
                    class: l.class,
                    lp: l.lp,
                    shells: vec![l.shells[at % l.shells.len()]],
                    est: (0..bra.kept[l.class].len())
                        .map(|p| f64::from(u8::from(p == at / l.shells.len())))
                        .collect(),
                };
                let (g, ..) = dropped(gpu, s, (bra, ax), &[alone], |_, e| e > 0.5, out)?;
                ratios.push((off(&g, &vec![0.0; g.len()]) / e, i));
            }
        }
        ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
        let most = ratios.last().map_or(0.0, |r| r.0);
        pass &= most <= 1.0 + 1e-9;
        lines.push(format!(
            "{} cells alone: gradient over estimate at most {most:.3}, median {:.2e}, least {:.1e}",
            ratios.len(),
            ratios[ratios.len() / 2].0,
            ratios[0].0
        ));
        out.lines = lines;
        out.pass = pass;
        Ok(())
    }
    no_files!(Out);
}

/// The cell's block of every density zeroed, in both orders.
fn zero_block(gamma: &mut [f64], s: &Shared, p: &[i32; 6], shell: usize) {
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let count = |at: i32| {
        let k = (0..s.basis.nshells())
            .find(|&k| s.basis.ao_offset_sphe(k) as i32 == at)
            .expect("a shell's offset");
        s.basis.shells()[k as usize].function_count_sphe() as usize
    };
    let at = s.aux.ao_offset_sphe(shell as u32) as usize;
    let funcs = s.aux.shells()[shell].function_count_sphe() as usize;
    for z in 0..s.gamma.dens {
        for i in p[2] as usize..p[2] as usize + count(p[2]) {
            for j in p[3] as usize..p[3] as usize + count(p[3]) {
                gamma[q * (i + n * (j + n * z)) + at..][..funcs].fill(0.0);
                gamma[q * (j + n * (i + n * z)) + at..][..funcs].fill(0.0);
            }
        }
    }
}

fn main() -> Result<()> {
    fb_integrals_sys::check_library().map_err(Error::config)?;
    fb_core_gpu::check_library().map_err(Error::config)?;
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let [xyz, dump] = &args[..] else {
        return Err(Error::config("usage: fb-derivative-screen <xyz> <dump>"));
    };
    let mol = fb_io::xyz::read_xyz(xyz, 0, 1)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&mol);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let gamma = Gamma::read(dump, (dims.n_ao, dims.n_aux))?;
    println!(
        "{}: {} atoms, {} AOs, {} aux functions, {} densities, Γ {:.2} GB",
        xyz.display(),
        basis.natoms(),
        dims.n_ao,
        dims.n_aux,
        gamma.dens,
        (gamma.values.len() * 8) as f64 / 1e9
    );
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
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            gamma,
            locks: Locks::new(&devices),
            records: OnceLock::new(),
        },
        eri: Slot::new(),
        screen: Slot::new(),
    });
    // The records on GPU 0 before the plan takes it; their budget lives as
    // long as the run.
    let b = bus.ledger.budget("records");
    {
        let s = &bus.shared;
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().expect("GPU 0");
        let bra = bra_records(&gpu, &b, &s.basis, &s.dims)?;
        let ax = aux_records(&gpu, &b, &s.aux, &s.dims)?;
        println!(
            "kept pairs {} of {} over {} classes, {} aux shells",
            bra.kept.iter().map(Vec::len).sum::<usize>(),
            s.dims.classes.iter().map(|c| c.n_pair).sum::<usize>(),
            bra.kept.len(),
            s.aux.nshells()
        );
        if s.records.set((bra, ax)).is_err() {
            unreachable!("the records are set once");
        }
    }
    let mut dag = Dag::new();
    dag.add(EriS).add(ScreenS);
    let plan: Plan<Run> = dag.build(Arc::clone(&bus))?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let out = plan.output(ScreenS);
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
