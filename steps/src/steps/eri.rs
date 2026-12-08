//! The two-electron integrals' step: [`EriStep`], one all-GPU step whose
//! `Output` is [`Eri`], the manager `[eri] mode` asks for: the
//! density-fitted [`EriManager`] by default, the [`ConventionalManager`]
//! with `mode = "conventional"`. The method code is the managers', in
//! `fb-integrals` (`docs/design.md`, "A step's design"): this module holds
//! the step, which reads `[eri]`'s keys and the metric, declares the
//! locks, and hands the manager its budget ([`EriManager::new`],
//! [`ConventionalManager::new`]) and its build ([`EriManager::build`],
//! [`ConventionalManager::build`]). This module is private, so rustdoc
//! publishes no page for this header, and the spec is on the items' pages.
//!
//! The step reads `metric` in either mode, `Step::Reads` being a type: the
//! conventional mode's plan keeps `metric`, which holds nothing there
//! (`docs/conventional_eri.md`, "Config").
//!
//! Its file is `b.npy`, B as `n_aux × n_col` float64 in C order, the host
//! slab's bytes as they are (`docs/step_files.md`, "B's layout"), written
//! in one sequential write at the step's end when it writes. A load
//! (`[eri] load = true`) reads it into the slab and does the rest of the
//! build's work beside B ([`EriManager::load`]); a loaded step writes the
//! bytes it read. With either key the slab is whole ("The whole slab", on
//! [`EriManager`]).
//!
//! The conventional mode's files are `g.npy` and, with an open shell,
//! `x.npy`, each slab's packed rows as float64, `n_pp (n_pp + 1) / 2`
//! long (`docs/step_files.md`, "The conventional slabs' layout"), written
//! from the host rows as they are and loaded into them
//! ([`ConventionalManager::load`]); with either key the slabs are whole
//! ("The whole slabs", on [`ConventionalManager::load`]).

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::conventional::{ConventionalManager, Slab};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::hessian::cross_columns;
use crate::steps::hessian_response::{atom_batch, batch_least};
use crate::steps::metric::MetricStep;
use crate::steps::mp2::gradient;
use crate::steps::{Entry, aux_basis, lock_eri_and_every_gpu, table};

/// The `eri` step: all-GPU, reading the metric, with [`Eri`] as its
/// `Output`. Its `mem_budget` reads `[eri]`'s keys, which setup has
/// checked ([`EriTable`](crate::EriTable)), allocates all of the manager
/// `[eri] mode` asks for ([`EriManager::new`], or
/// [`ConventionalManager::new`] holding [`Slab::X`] exactly when the plan
/// has an open shell) and declares the manager's lock and every GPU's.
/// The density-fitted manager is made at the least batch of every call
/// the plan makes of it, the planned readers' folded demand
/// ([`Budget::demand`]) among them, and a set `[eri] mem_per_gpu` under
/// that least is refused there, `Unsupported` naming the key, its value,
/// the bytes and, where a reader's demand set them, that reader, before
/// the manager is made.
/// Its `run` builds it: the density-fitted manager from the metric and
/// the aux basis, [`EriManager::build`] factoring the metric on every GPU
/// and building the fitted tensor B, and that page is the build's spec;
/// or, with `[eri] load`, `b.npy` from `input` and the metric:
/// [`EriManager::load`]. It writes `b.npy` at its end with `[eri] write`.
/// The conventional manager's slabs by [`ConventionalManager::build`], or
/// with `[eri] load` from `g.npy` and `x.npy` by
/// [`ConventionalManager::load`], the metric unread; it writes them at its
/// end with `[eri] write`.
/// One stream per buffer of the build's ring.
#[derive(Clone, Copy)]
pub struct EriStep;

/// The `eri` step's `Output`: the manager `[eri] mode` asks for. The SCF's
/// J/K passes go through [`Eri::build_jk`], one call in either mode; a step
/// that needs the fitted tensor's derivatives reads
/// [`Eri::fitted`], and the plan refuses it beside the conventional mode.
pub enum Eri {
    /// `mode = "df"`, the default.
    Df(EriManager),
    /// `mode = "conventional"`.
    Conventional(ConventionalManager),
}

impl Eri {
    /// The density-fitted manager.
    ///
    /// # Errors
    /// `Unsupported` in the conventional mode, which fits nothing.
    pub fn fitted(&self) -> Result<&EriManager> {
        match self {
            Eri::Df(m) => Ok(m),
            Eri::Conventional(_) => Err(Error::unsupported(
                "the density-fitted ERI is asked of [eri] mode = \"conventional\"",
            )),
        }
    }

    /// J and K of `d` summed into `sums` by the manager it holds: the same
    /// call either way, [`EriManager::build_jk`]'s or
    /// [`ConventionalManager::build_jk`]'s, whose pages are its spec and
    /// whose contracts it keeps.
    ///
    /// # Errors
    /// The manager's.
    #[track_caller]
    pub fn build_jk(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        d: (&[Density<'_>], bool),
        sums: &mut [JkSum<'_, '_>],
    ) -> Status {
        match self {
            Eri::Df(m) => m.build_jk(dims, basis, held, d, sums),
            Eri::Conventional(m) => m.build_jk(dims, basis, held, d, sums),
        }
    }
}

/// The densities the SCF's J/K pass takes, which the pass's buffers are
/// sized for at the manager's J/K width: an open shell's two spin factors,
/// a closed shell's one.
pub(crate) fn densities(d: &Dims) -> usize {
    if d.n_alpha > d.n_beta { 2 } else { 1 }
}

impl EriStep {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes: the build's
    /// ring at a width of one pair, or a J/K pass's ring at aux batches of
    /// one row, whichever is larger ([`EriManager::least_mem_per_gpu`]). A
    /// byte under it, setup refuses the config.
    #[must_use]
    pub fn least_mem_per_gpu(d: &Dims, ring: usize) -> u64 {
        EriManager::least_mem_per_gpu(&d.eri, densities(d), ring)
    }
}

impl Step<MainBus> for EriStep {
    const NAME: &'static str = "eri";
    /// One stream per buffer of the build's ring.
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = (MetricStep,);

    fn slot(bus: &MainBus) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let d = &shared.dims;
        let table = table::<Self, _>(shared.config.eri.as_ref())?;
        if shared.config.conventional() {
            // `X` exactly when the plan has an open shell, whose spin term
            // it is; a product into as many matrices as the SCF's pass.
            let manager = ConventionalManager::new(
                &d.eri,
                &shared.basis,
                table.ring,
                table.mem_per_gpu,
                (
                    table.schwarz_threshold,
                    table.fp32_copy,
                    shared.config.writes(Self::NAME) || shared.config.loads(Self::NAME),
                ),
                (d.n_alpha > d.n_beta, densities(d)),
                budget,
            )?;
            lock_eri_and_every_gpu(budget);
            return Ok(Eri::Conventional(manager));
        }
        // With [hessian], the buffer and its staging hold `hessian_response`'s
        // batch, its derivative J/K run and its pass of `3 s` response
        // densities at one aux row (`batch_least`), and `df_hessian`'s cross
        // terms' batch of columns: the larger of the two, each.
        // A basis past the derivative kernels has neither: the Hessian's
        // steps refuse it (`EriManager::derivatives_reach`).
        let least = match (shared.config.requests::<crate::HessianStep>(), &shared.aux) {
            (true, Some(aux)) if EriManager::derivatives_reach(&d.eri).is_ok() => {
                let run = Some(atom_batch(shared, budget.gpus()))
                    .filter(|&s| s > 0)
                    .map_or((0, 0), |s| batch_least(shared, aux, s));
                let cross = Some(cross_columns(shared))
                    .filter(|&s| s > 0)
                    .map_or((0, 0), |s| {
                        EriManager::hessian_least(&d.eri, aux, d.n_beta, s)
                    });
                (run.0.max(cross.0), run.1.max(cross.1))
            }
            _ => (0, 0),
        };
        // With [cubic], `df_cubic`'s calls at their least: the cubic
        // pass's store of the occupied pairs at one Coulomb pair
        // (`EriManager::three_center_least`, the batch `EriManager::cubic`
        // walks), the first-order call's
        // (`EriManager::cubic_first_order_least`) and E1's three-centre
        // walk's (`EriManager::three_center_walk_least`), past the cubic
        // kernels' reach none, which `df_cubic` refuses.
        let least = match (shared.config.requests::<crate::CubicStep>(), &shared.aux) {
            (true, Some(aux)) if EriManager::cubic_reach(&d.eri).is_ok() => {
                let (o, gpus) = (d.n_beta, budget.gpus());
                let pass = EriManager::three_center_least(&d.eri, aux, (o, o), 1, gpus);
                let first = EriManager::cubic_first_order_least(&d.eri, aux, o, gpus);
                let walk = EriManager::three_center_walk_least(&d.eri, aux, o);
                (
                    least.0.max(pass.0).max(first.0).max(walk.0),
                    least.1.max(pass.1).max(first.1).max(walk.1),
                )
            }
            _ => least,
        };
        // With the DF-MP2 gradient planned, its calls' least batches too.
        let least = gradient::least(shared, budget.gpus(), least);
        // With the DF-MP2 Hessian's explicit part planned, its cross terms'.
        let least = crate::steps::mp2::hessian::df::least(shared, least);
        // With the DF-MP2 Hessian's amplitudes' loop planned, its calls'.
        let least = crate::steps::mp2::hessian::least(shared, budget.gpus(), least);
        // With the MO store wanted, its build's, and with [hessian]
        // explicit_orbital_hessian the explicit orbital Hessian's.
        let least = crate::steps::mo_store::least(shared, least);
        // The planned readers' declared demands, folded by the planner
        // (`Step::demands`): `mp2_pairs`' transform among them. The reader
        // that set the device bytes is named where they are the least.
        let demand = budget.demand();
        let by = demand.device_by.filter(|_| demand.device >= least.0);
        let least = (least.0.max(demand.device), least.1.max(demand.pinned));
        // A set limit under the folded least holds no batch of some planned
        // call: refused here, before the manager, whose limit must hold it.
        if let Some(limit) = table.mem_per_gpu.filter(|&l| l < least.0 as u64) {
            let whose = by.map_or_else(String::new, |r| format!(", step '{r}''s the largest"));
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the plan's calls of the ERI manager take {} bytes \
                 of the ERI buffer at their least batch{whose}; raise it",
                least.0
            )));
        }
        // Unset: the buffer's batches within the default limit, and the
        // resident rows from what each GPU's cap leaves.
        let manager = EriManager::new(
            &d.eri,
            densities(d),
            table.ring,
            table.mem_per_gpu,
            (
                table.schwarz_threshold,
                table.fp32_copy,
                shared.config.writes(Self::NAME) || shared.config.loads(Self::NAME),
            ),
            least,
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri::Df(manager))
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if streams.gpus().is_empty() {
            return Err(Error::config("the eri step runs on a device"));
        }
        let out = match out {
            Eri::Df(m) => m,
            Eri::Conventional(m) => return run_conventional(m, shared, held, streams, scratch),
        };
        let metric = view.read(MetricStep);
        let d = &shared.dims.eri;
        let shape = [d.n_aux, d.n_col];
        if shared.loads(Self::NAME) {
            let input = shared.config.input.as_ref().ok_or_else(|| {
                Error::config(format!("[{}] load = true with no input", Self::NAME))
            })?;
            let path = input.join(FILE);
            out.load(
                d,
                (&shared.basis, metric.gpus()),
                held,
                streams,
                scratch,
                |b| fb_io::npy::read_npy_c_into(&path, &shape, b),
            )?;
        } else {
            let aux = aux_basis::<Self>(shared)?;
            out.build(
                d,
                (&shared.basis, aux),
                metric.gpus(),
                held,
                streams,
                scratch,
            )?;
        }
        log::info!(
            "step 'eri': {} of B's {} rows resident on the GPUs, {:?}",
            out.resident_rows().iter().sum::<usize>(),
            out.n_aux(),
            out.resident_rows()
        );
        if out.dropped_pairs() > 0 {
            log::info!(
                "step 'eri': [eri] schwarz_threshold drops {} of {} shell pairs",
                out.dropped_pairs(),
                shared.dims.eri.n_shell_pair
            );
        }
        // `b.npy` from the slab, whole with `[eri] write` (`new`'s `whole`),
        // in C order as it lies: `write_file`'s condition, at B's order.
        match &shared.config.output {
            Some(dir) if shared.config.writes(Self::NAME) => {
                let b = out.b().ok_or_else(|| {
                    Error::unsupported("eri: [eri] write = true and B's slab is not whole")
                })?;
                fb_io::npy::write_npy_c(&dir.join(FILE), &shape, &b)
            }
            _ => Ok(()),
        }
    }
}

/// The conventional mode's `run`: the slabs built, or with `[eri] load`
/// read from `input`'s files ([`ConventionalManager::load`]), then with
/// `[eri] write` each written from its host rows in one sequential write.
///
/// # Errors
/// The build's or the load's; a file's read or write.
fn run_conventional(
    m: &mut ConventionalManager,
    shared: &Shared,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let len = slab_len(&shared.dims);
    if shared.loads(EriStep::NAME) {
        let input = shared.config.input.as_ref().ok_or_else(|| {
            Error::config(format!("[{}] load = true with no input", EriStep::NAME))
        })?;
        m.load(streams, scratch, |slab, host| {
            fb_io::npy::read_npy_c_into(&input.join(slab_file(slab)), &[len], host)
        })?;
    } else {
        m.build(&shared.dims.eri, &shared.basis, held, streams, scratch)?;
    }
    log::info!(
        "step 'eri': the conventional ERI's {} of {} pair rows resident on the GPUs, {:?}",
        m.resident_rows().iter().sum::<usize>(),
        m.n_pp(),
        m.resident_rows()
    );
    match &shared.config.output {
        Some(dir) if shared.config.writes(EriStep::NAME) => {
            for slab in [Slab::G, Slab::X].into_iter().filter(|&s| m.holds(s)) {
                // Whole with `[eri] write` (`new`'s `whole`).
                let host = m.host(slab).ok_or_else(|| {
                    Error::unsupported(
                        "eri: [eri] write = true and a conventional slab is not whole",
                    )
                })?;
                fb_io::npy::write_npy_c(&dir.join(slab_file(slab)), &[len], &host)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The file's name.
const FILE: &str = "b.npy";

/// A conventional slab's file: `g.npy` or `x.npy`.
fn slab_file(slab: Slab) -> &'static str {
    match slab {
        Slab::G => "g.npy",
        Slab::X => "x.npy",
    }
}

/// A conventional slab's packed rows, `n_pp (n_pp + 1) / 2` doubles,
/// `n_pp = n_ao (n_ao + 1) / 2`: the orbital basis's alone.
fn slab_len(dims: &Dims) -> usize {
    let n_pp = dims.n_ao * (dims.n_ao + 1) / 2;
    n_pp * (n_pp + 1) / 2
}

/// `b.npy`, `n_aux × n_col`: the two bases' alone. In the conventional
/// mode `g.npy` and, with an open shell, `x.npy`, each `n_pp (n_pp + 1) /
/// 2` long: the orbital basis's and the occupations' alone, so a load
/// into an open shell from a directory without `x.npy` is refused naming
/// it.
///
/// One line: B's shape and where it is, and the batches it was built and
/// is read in.
impl Entry for EriStep {
    type Options = ();
    fn files(config: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        if !config.conventional() {
            return crate::files::own([(FILE, Vec::from([dims.eri.n_aux, dims.eri.n_col]))]);
        }
        let held: &[Slab] = if dims.n_alpha > dims.n_beta {
            &[Slab::G, Slab::X]
        } else {
            &[Slab::G]
        };
        crate::files::own((held.iter()).map(|&s| (slab_file(s), Vec::from([slab_len(dims)]))))
    }

    fn lines(eri: &Eri, _: &Shared) -> Vec<String> {
        let eri = match eri {
            Eri::Df(m) => m,
            Eri::Conventional(m) => {
                let slabs = if m.holds(Slab::X) { "G and X" } else { "G" };
                return Vec::from([format!(
                    "eri: the conventional ERI, {slabs} over {} AO pairs on the host, built in \
                     {:?} row batches of at most {} elements per GPU",
                    m.n_pp(),
                    m.batches(),
                    m.width()
                )]);
            }
        };
        let line = format!(
            "eri: B is {} aux x {} pair columns on the host, built in {} pair batches of at \
             most {} columns; J/K passes in aux batches of {}",
            eri.n_aux(),
            eri.n_col(),
            eri.batches(),
            eri.width(),
            eri.jk_width()
        );
        Vec::from([line])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! J and K from C against J and K from `D = 2 C Cᵀ` on water (tier 4),
    //! through a probe step that reads the manager and calls
    //! [`EriManager::build_jk`] as a reader does, under the locks the
    //! wrapper takes; a pass over resident rows of B against the streamed
    //! pass, with none, some and all of the rows resident; and the
    //! negative control of the event before the fit. The layouts' host arithmetic is tested beside it, in
    //! `fb-integrals`.
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its result back on the host: the harness waits, not a task"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Kind, Layout, Ledger};
    use fb_core_gpu::device::{Stream, part, part_mut};
    use fb_core_gpu::flow::{Bus, Dag, Executor};
    // The negative control of the event before the fit: set, the fit no
    // longer waits for its batch's kernels on the ring buffer's stream
    // (`fb-integrals`' `test-support` feature, which this crate's
    // dev-dependency switches on). Only
    // `removing_the_event_before_the_fit_fails_under_the_nan_fill` sets
    // it, under `CONTROL`.
    use fb_integrals::df_eri::{DROP_THE_FIT_EVENT, Density, JkSum};

    use crate::bus::Config;
    use crate::steps::{GPU0, OP_N, OP_T};

    /// Held by every device case of this module, so the control's switch
    /// is never set while another builds B.
    static CONTROL: Mutex<()> = Mutex::new(());

    fn water(eri: &str) -> Config {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&text, &dir).unwrap();
        // A test's run writes nothing (`docs/step_files.md`, "Config").
        config.output = None;
        config
    }

    /// The probe: J and K from C, from D and from C again, on gpu0, the
    /// last pass also leaving `J - K/2`, a sum formed on each GPU. The
    /// first pass after the build fills the manager's resident rows of B
    /// and the later ones read them. With `[eri] fp32_copy`, fp32 passes
    /// go first, from C, from D and from C as a left factor against
    /// itself (`D = C Cᵀ + C Cᵀ`), each J and K apart, the first of them
    /// the one that fills the resident rows: `jk[7..13]`.
    pub(crate) struct ProbeOutput {
        c: DeviceBuf<f64>,
        d: DeviceBuf<f64>,
        jk: [DeviceBuf<f64>; 13],
    }

    #[derive(Clone, Copy)]
    struct Probe;

    /// C, a fixed `n × n_occ` of mixed sign.
    fn c_of(n: usize, n_occ: usize) -> Vec<f64> {
        (0..n * n_occ)
            .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
            .collect()
    }

    impl Step<MainBus> for Probe {
        const NAME: &'static str = "probe";
        type Output = ProbeOutput;
        type Reads = (EriStep,);

        fn slot(bus: &MainBus) -> &Slot<ProbeOutput> {
            &bus.probe
        }

        fn placement(_: &Shared) -> Placement {
            Placement::AllGpus
        }

        fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let mut l = Layout::new();
            let _ = l.span::<f64>(n * o);
            budget.scratch(GPU0, Kind::Pinned, l.bytes());
            lock_eri_and_every_gpu(budget);
            Ok(ProbeOutput {
                c: budget.device(GPU0, n * o),
                d: budget.device(GPU0, n * n),
                jk: std::array::from_fn(|_| budget.device(GPU0, n * n)),
            })
        }

        fn compute(
            out: &mut ProbeOutput,
            view: &View<'_, MainBus, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            scratch: &Lease<'_>,
        ) -> Status {
            let shared = view.shared();
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let mut staged = scratch.pinned(GPU0, Layout::new().span::<f64>(n * o));
            staged.copy_from_slice(&c_of(n, o));
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut out.c, staged)?);
            let (ni, oi) = (n as i32, o as i32);
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 2.0, &out.c, ni, &out.c, ni, 0.0, &mut out.d, ni,
            )?;
            let eri = view.read(EriStep);
            let [jc, kc, jd, kd, jc2, kc2, g, fp32 @ ..] = &mut out.jk;
            if shared.config.eri.as_ref().is_some_and(|e| e.fp32_copy) {
                let (c, d) = (part(&out.c, 0, n * o), part(&out.d, 0, n * n));
                let passes = [
                    Density::Occupied(c, o),
                    Density::Dense(d),
                    Density::Shared(c, c, o),
                ];
                for (dm, jk) in passes.iter().zip(fp32.chunks_mut(2)) {
                    let [j, k] = jk else { unreachable!("J and K") };
                    eri.build_jk(
                        &shared.dims.eri,
                        &shared.basis,
                        held,
                        (&[*dm], true),
                        &mut [
                            JkSum {
                                j: &[1.0],
                                k: &[0.0],
                                into: part_mut(j, 0, n * n),
                            },
                            JkSum {
                                j: &[0.0],
                                k: &[1.0],
                                into: part_mut(k, 0, n * n),
                            },
                        ],
                    )?;
                }
            }
            eri.build_jk(
                &shared.dims.eri,
                &shared.basis,
                held,
                (&[Density::Occupied(part(&out.c, 0, n * o), o)], false),
                &mut [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(jc, 0, n * n),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(kc, 0, n * n),
                    },
                ],
            )?;
            eri.build_jk(
                &shared.dims.eri,
                &shared.basis,
                held,
                (&[Density::Dense(part(&out.d, 0, n * n))], false),
                &mut [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(jd, 0, n * n),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(kd, 0, n * n),
                    },
                ],
            )?;
            eri.build_jk(
                &shared.dims.eri,
                &shared.basis,
                held,
                (&[Density::Occupied(part(&out.c, 0, n * o), o)], false),
                &mut [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(jc2, 0, n * n),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(kc2, 0, n * n),
                    },
                    JkSum {
                        j: &[1.0],
                        k: &[-0.5],
                        into: part_mut(g, 0, n * n),
                    },
                ],
            )
        }
    }

    /// Water's dimensions.
    fn water_dims() -> Dims {
        MainBus::setup(water(""), Backing::Dry)
            .unwrap()
            .shared()
            .dims
            .clone()
    }

    /// Water's J and K from C and from D, `[J_C, K_C, J_D, K_D]`, and from
    /// C again, through the probe on `devices`, at forced batches (twice
    /// the least that holds a batch, so several pair batches and aux
    /// batches go through each ring).
    fn jk_on(devices: &str) -> Vec<Vec<f64>> {
        let mem = 2 * EriStep::least_mem_per_gpu(&water_dims(), 2);
        let (jk, _, width, n_aux, batches) = jk_at(devices, mem);
        assert!(width < n_aux && batches > 1, "several batches");
        jk
    }

    /// Water's J and K through the probe on `devices` at `[eri]
    /// mem_per_gpu = mem`, `[J_C, K_C, J_D, K_D, J_C, K_C, J_C - K_C/2]`,
    /// the first pass the one that fills the resident rows; with each
    /// GPU's resident rows, the aux batch width, B's rows and the pair
    /// batches. The formed `J - K/2` is checked against the same pass's J
    /// and K summed on the host, to the bar of [`within`]: the one sum,
    /// formed on each GPU before the reduce, against J and K reduced apart,
    /// reassociates two terms an element.
    fn jk_at(devices: &str, mem: u64) -> (Vec<Vec<f64>>, Vec<usize>, usize, usize, usize) {
        jk_of(devices, &format!("mem_per_gpu = {mem}\n"))
    }

    /// [`jk_at`] with `eri`, `[eri]`'s keys past the aux basis.
    fn jk_of(devices: &str, eri: &str) -> (Vec<Vec<f64>>, Vec<usize>, usize, usize, usize) {
        let element = if eri.contains("fp32_copy = true") {
            12
        } else {
            8
        };
        let _turn = CONTROL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let config = water(&format!("{eri}[resources]\ndevices = {devices}\n"));
        let bus = MainBus::setup(config, Backing::Real).unwrap();
        let mut dag = Dag::new();
        dag.add(MetricStep).add(EriStep).add(Probe);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        let n = plan.bus().shared().dims.n_ao;
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        println!(
            "water on {devices}: {} pair batches, aux batches of {} rows of {}, resident {:?}",
            eri.batches(),
            eri.jk_width(),
            eri.n_aux(),
            eri.resident_rows()
        );
        let plan_of = (
            eri.resident_rows().to_vec(),
            eri.jk_width(),
            eri.n_aux(),
            eri.batches(),
        );
        // The fill uploaded each GPU's resident rows but for its own
        // columns, which its build placed on it: its upload bytes fell by
        // its columns' share. On one GPU, or with no row resident, nothing
        // was filled.
        let (resident, n_col) = (eri.resident_rows(), eri.n_col());
        let filled = eri.filled();
        if resident.len() == 1 || resident.iter().all(|&rows| rows == 0) {
            assert!(filled.is_empty(), "nothing filled: {filled:?}");
        } else {
            assert_eq!(filled.len(), resident.len(), "every GPU filled");
            for ((bytes, own), &rows) in filled.iter().zip(resident) {
                println!(
                    "water on {devices}: {rows} resident rows, columns {own:?} of {n_col} its \
                     own, {bytes} bytes filled"
                );
                assert!(!own.is_empty() && own.len() < n_col, "{own:?} of {n_col}");
                assert_eq!(*bytes, element * rows * (n_col - own.len()), "{own:?}");
            }
        }
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
        let budget = ledger.budget("test");
        let stream = Stream::new(0);
        let probe = plan.output(Probe);
        let jk: Vec<Vec<f64>> = probe
            .jk
            .iter()
            .map(|m| {
                let host = budget.pinned::<f64>(0, n * n);
                stream.download(host, m).unwrap().sync().unwrap().to_vec()
            })
            .collect();
        let g: Vec<f64> = jk[4].iter().zip(&jk[5]).map(|(j, k)| j - 0.5 * k).collect();
        within(&format!("J - K/2 formed, on {devices}"), &jk[6], &g);
        (jk, plan_of.0, plan_of.1, plan_of.2, plan_of.3)
    }

    /// Each GPU's resident rows and the aux batch width water's manager
    /// plans on `gpus` GPUs at `mem`: a dry budget.
    fn planned(dims: &Dims, gpus: usize, mem: u64) -> (Vec<usize>, usize) {
        let caps = Caps::read(&vec![0; gpus], &vec![None; gpus], None, Backing::Dry).unwrap();
        let ledger = Ledger::new(caps, Backing::Dry, vec![0; gpus], false);
        let eri = EriManager::new(
            &dims.eri,
            1,
            2,
            Some(mem),
            (0.0, false, false),
            (0, 0),
            &ledger.budget("test"),
        );
        (eri.resident_rows().to_vec(), eri.jk_width())
    }

    /// Water's J and K on `devices`, `gpus` GPUs, with none of B's rows
    /// resident, with some of every GPU's share (the
    /// rest streamed) and with all: the last two against the first, and in
    /// each run the pass from C that reads the resident rows against the
    /// pass from C that filled them. The bar is the one J and K from C
    /// hold against D: the limits differ in their aux batch width, so the
    /// aux sum is reassociated, and at one width a batch's rows are the
    /// same doubles on the GPU whether its upload ran in this pass or in
    /// an earlier one.
    fn resident_rows_against_streamed(devices: &str, gpus: usize) {
        let dims = water_dims();
        let least = EriStep::least_mem_per_gpu(&dims, 2);
        let row = (dims.eri.n_col * 8) as u64;
        let q = dims.eri.n_aux;
        // The first limit, a row of B at a time from the least, whose plan
        // holds: forcing a small bound.
        let first = |holds: &dyn Fn(&[usize], usize) -> bool| {
            (0..100_000)
                .map(|i| least + i * row)
                .find(|&mem| {
                    let (resident, width) = planned(&dims, gpus, mem);
                    holds(&resident, width)
                })
                .expect("a limit whose plan holds")
        };
        let none = first(&|r, w| w > 1 && r.iter().all(|&rows| rows == 0));
        let some = first(&|r, _| r.iter().all(|&rows| rows > 0 && rows < q / gpus));
        let all = 1 << 30;
        let (streamed, resident, ..) = jk_at(devices, none);
        assert!(resident.iter().all(|&rows| rows == 0), "{resident:?}");
        for (what, mem) in [("some rows resident", some), ("all rows resident", all)] {
            let (jk, resident, ..) = jk_at(devices, mem);
            assert_eq!(
                resident.iter().sum::<usize>() == q,
                mem == all,
                "{what}: {resident:?} of {q}"
            );
            assert!(
                resident.iter().all(|&rows| rows > 0),
                "{what}: {resident:?}"
            );
            for (i, name) in ["J from C", "K from C", "J from D", "K from D"]
                .iter()
                .enumerate()
            {
                within(
                    &format!("{name}, {what} against streamed, on {devices}"),
                    &jk[i],
                    &streamed[i],
                );
            }
            for (i, name) in ["J", "K"].iter().enumerate() {
                within(
                    &format!("{name} from C, {what}: read against filled, on {devices}"),
                    &jk[4 + i],
                    &jk[i],
                );
            }
        }
    }

    /// `got` against `want` at 1e-12 of `want`'s largest element, every
    /// element of `got` finite.
    fn within(what: &str, got: &[f64], want: &[f64]) {
        let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(want)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!("{what}: max difference {worst:e}, max element {largest:e}");
        assert!(largest > 1e-3, "{what}: empty");
        // f64::max passes a NaN over, so the fold alone would not see one.
        assert!(got.iter().all(|v| v.is_finite()), "{what}: not finite");
        assert!(
            worst <= 1e-12 * largest,
            "{what}: {worst:e} > 1e-12 × {largest:e}"
        );
    }

    /// J and K from C equal J and K from D = 2 C Cᵀ to 1e-12 of the
    /// largest element: one contraction in two association orders, FP64
    /// reassociation over the aux and AO sums alone.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn j_and_k_from_c_equal_j_and_k_from_d_on_water() {
        let jk = jk_on("[0]");
        within("J from C against D", &jk[0], &jk[2]);
        within("K from C against D", &jk[1], &jk[3]);
    }

    /// One GPU's pass over resident rows gives the streamed pass's J and K.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn a_pass_over_resident_rows_gives_the_streamed_j_and_k() {
        resident_rows_against_streamed("[0]", 1);
    }

    /// So do two logical GPUs' on one card, each with its own resident
    /// rows of its own share.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn two_gpus_of_one_card_pass_over_resident_rows() {
        resident_rows_against_streamed("[0, 0]", 2);
    }

    /// And two devices', a clique.
    #[test]
    #[ignore = "tier 5: needs two GPUs"]
    fn tier5_two_devices_pass_over_resident_rows() {
        resident_rows_against_streamed("[0, 1]", 2);
    }

    /// Two logical GPUs on the card against one: B built in two column
    /// runs, each GPU's share of the aux rows contracted apart, D sent
    /// through the host and the fragments summed there. The same bar: the
    /// split reassociates the aux sum alone.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn two_gpus_of_one_card_give_one_gpus_j_and_k() {
        let (one, two) = (jk_on("[0]"), jk_on("[0, 0]"));
        for (i, what) in ["J from C", "K from C", "J from D", "K from D"]
            .iter()
            .enumerate()
        {
            within(&format!("{what}, two GPUs against one"), &two[i], &one[i]);
        }
    }

    /// Water's B at forced batches (the least `mem_per_gpu` of the ring of
    /// two: many pair batches through each ring buffer), NaN-filled, on
    /// the card: with the event before each fit, without it, and with it
    /// restored. Without it the build enqueues each fit ahead of its
    /// batch's kernels, which the ring buffer's stream holds behind the
    /// fit ([`DROP_THE_FIT_EVENT`]): the fit reads its tensor before they
    /// write it, never the batch's integrals, so B is wrong on every run,
    /// by the streams' order and not by a race; restored, B is the first
    /// run's to the bar on B, 1e-10 of its largest element. The control
    /// asserts the failure.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn removing_the_event_before_the_fit_fails_under_the_nan_fill() {
        let _turn = CONTROL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let least = EriStep::least_mem_per_gpu(&water_dims(), 2);
        let b = |drop_the_event: bool| {
            let mut config = water(&format!("mem_per_gpu = {least}\n"));
            config.resources.nan_fill = true;
            DROP_THE_FIT_EVENT.store(drop_the_event, Ordering::SeqCst);
            let run = crate::run(config, Backing::Real);
            DROP_THE_FIT_EVENT.store(false, Ordering::SeqCst);
            let run = run.unwrap();
            let eri = run.plan.output(EriStep);
            let eri = eri.fitted().unwrap();
            assert!(eri.batches() > 6, "the build is batched");
            eri.b().expect("no pass ran: B is on the host").to_vec()
        };
        let first = b(false);
        let largest = first.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = |other: &[f64]| {
            other.iter().zip(&first).fold(0.0f64, |m, (a, b)| {
                if (a - b).is_nan() {
                    f64::INFINITY
                } else {
                    m.max((a - b).abs())
                }
            })
        };
        let (without, restored) = (off(&b(true)), off(&b(false)));
        println!(
            "B: max |B| = {largest:.6}; without the event max |ΔB| = {without:.1e}, restored \
             {restored:.1e} (bar {:.1e})",
            1e-10 * largest
        );
        assert!(largest > 0.1);
        assert!(without > 1e-10 * largest, "B is right without the event");
        assert!(restored <= 1e-10 * largest, "B is wrong with it restored");
    }

    /// Water's B and its fp32 copy after the build, before any pass, the
    /// resident rows read back from the card where the build placed them
    /// ([`EriManager::b_whole`](fb_integrals::df_eri::EriManager::b_whole)),
    /// at `[eri]`'s keys `eri` with `fp32_copy`, and each GPU's resident
    /// rows (with `mem_per_gpu` unset, the granted remainder's, which the
    /// build takes).
    fn b_and_copy(eri: &str) -> (Vec<f64>, Vec<f32>, Vec<usize>) {
        let _turn = CONTROL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let config = water(&format!("{eri}fp32_copy = true\n"));
        let bus = MainBus::setup(config, Backing::Real).unwrap();
        let mut dag = Dag::new();
        dag.add(MetricStep).add(EriStep);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        let (b, b32) = eri.b_whole().unwrap();
        let b32 = b32.expect("the plan keeps the copy");
        (b, b32, eri.resident_rows().to_vec())
    }

    /// With `[eri] fp32_copy`, every element of B's fp32 copy is the `f32`
    /// cast of B's, bit for bit, on a plan that streams every row (the
    /// least `mem_per_gpu`, many batches) and ones that hold every row, at
    /// 1 GiB and with the key unset (the remainder, split in two):
    /// the bar is exact, a cast being one correctly rounded conversion an
    /// element. Its J/K passes then give the plan's J and K without the
    /// copy, to the bar of [`within`] (the same batches: the same
    /// doubles), both precisions' resident rows placed on the card by the
    /// build (one GPU) and read back here.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_fp32_copy_is_bs_cast_streamed_and_resident() {
        let dims = water_dims();
        let q = dims.eri.n_aux;
        let least = EriStep::least_mem_per_gpu(&dims, 2);
        for (what, eri, rows) in [
            ("streamed", format!("mem_per_gpu = {least}\n"), 0),
            ("resident", format!("mem_per_gpu = {}\n", 1 << 30), q),
            ("the remainder", String::new(), q),
        ] {
            let (b, b32, resident) = b_and_copy(&eri);
            assert_eq!(resident, [rows], "{what}");
            assert_eq!(b.len(), b32.len(), "{what}");
            let largest = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(largest > 0.1, "{what}: B is built");
            for (i, (x, y)) in b.iter().zip(&b32).enumerate() {
                assert_eq!(
                    y.to_bits(),
                    (*x as f32).to_bits(),
                    "{what}: element {i} of the copy is {y:e}, B's is {x:e}"
                );
            }
            println!("{what}: {} elements of the fp32 copy are B's cast", b.len());
            let plain = jk_of("[0]", &eri);
            let copy = jk_of("[0]", &format!("{eri}fp32_copy = true\n"));
            assert_eq!(copy.1, [rows], "{what}");
            for (i, name) in [
                "J from C", "K from C", "J from D", "K from D", "J", "K", "J - K/2",
            ]
            .iter()
            .enumerate()
            {
                within(
                    &format!("{name}, {what}, with the copy"),
                    &copy.0[i],
                    &plain.0[i],
                );
            }
        }
    }

    /// Each pair column of B's AOs `(m, n)`, in B's order: the classes
    /// ascending, each class's pairs in the walk's order, a pair's columns
    /// bra-major. An off-diagonal pair's column stands for `(n, m)` too.
    fn pair_aos(shared: &Shared) -> Vec<(usize, usize, bool)> {
        let classes = &shared.dims.eri.classes;
        let mut first: Vec<usize> = classes
            .iter()
            .scan(0, |at, c| {
                let here = *at;
                *at += c.n_pair * c.sph();
                Some(here)
            })
            .collect();
        let mut aos = vec![(0, 0, false); shared.dims.eri.n_col];
        crate::for_each_pair(&shared.basis, |la, lb, bra, ket| {
            let c = classes
                .iter()
                .position(|c| (c.la, c.lb) == (la, lb))
                .unwrap();
            let (a0, b0) = (
                shared.basis.ao_offset_sphe(bra) as usize,
                shared.basis.ao_offset_sphe(ket) as usize,
            );
            for ia in 0..(2 * la + 1) as usize {
                for ib in 0..(2 * lb + 1) as usize {
                    aos[first[c]] = (a0 + ia, b0 + ib, bra != ket);
                    first[c] += 1;
                }
            }
        });
        aos
    }

    /// With `[eri] fp32_copy`, the fp32 passes' J and K against the fp64
    /// passes' over the same densities, each element within its rounding
    /// bound, on a plan that streams every row (the least `mem_per_gpu`)
    /// and one that holds every row (1 GiB), the fp32 passes the plan's
    /// first, so the first of them fills both precisions' resident rows
    /// and the fp64 passes after it read the f64 ones. The fp32 passes
    /// are from C, from D and from C as a left factor against itself, the
    /// fp64 ones from C and from D, all of one `D = 2 C Cᵀ`.
    ///
    /// **The bar**, element `(μ, ν)` of J or K: each is a sum of terms,
    /// each a product of two elements of B and the density's (two of C or
    /// one of D), and `T_μν`, the sum of the terms' magnitudes, is formed
    /// here on the host from `|B|` and `|D| <= 2 |C| |C|ᵀ`. With
    /// `u = eps_f32 / 2` the unit roundoff:
    ///
    /// - The casts, each factor once (B's in the build, the density's
    ///   once a pass): at most two of B's and two of the density's, so
    ///   `4u` of each term.
    /// - The fp32 sums of one batch, nested: a half-transform over `n`
    ///   AOs, then γ over `n²` (from D) or `n k` (from C), or K over the
    ///   batch's `n r` (from D) or `k r` (from C), then J over its `r`
    ///   rows, `r` at most the fp32 width, `min(n_aux, 2 jk_width)`. A
    ///   chain of `L` roundings is at most `γ_L = L u / (1 - L u)` of the
    ///   terms' magnitudes (Higham, *Accuracy and Stability of Numerical
    ///   Algorithms*, 2nd ed., §3.1), and every chain here is at most
    ///   `L = n (n + r)` long (`n² + r`, `n + n r`, `2n + k r` and
    ///   `n + n k + r` each within it, `k <= n`).
    /// - The fp64 side: the fp64 pass's own sums, as long, and one fold a
    ///   batch, at most `n_aux`, each `eps_f64` of the terms at most.
    ///
    /// So `|J32 - J64|_μν <= (γ_{L+4} + (L + n_aux) eps_f64) T_μν`,
    /// first order in u. The bar is that, of each element: no constant is
    /// fitted to the run. The fp32 passes must also differ from the fp64
    /// ones somewhere, or the pass did not run in fp32.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn an_fp32_pass_is_within_its_rounding_bound_streamed_and_resident() {
        let dims = water_dims();
        let (n, q, o) = (dims.n_ao, dims.eri.n_aux, dims.n_beta);
        let least = EriStep::least_mem_per_gpu(&dims, 2);
        let streamed = format!("mem_per_gpu = {least}\n");
        // B on the host, unpacked: a plan that streams keeps it.
        let (b, ..) = b_and_copy(&streamed);
        let shared = MainBus::setup(water(""), Backing::Dry).unwrap();
        let aos = pair_aos(shared.shared());
        let n2 = n * n;
        let mut b_abs = vec![0.0f64; q * n2];
        for (col, &(m, nn, twin)) in aos.iter().enumerate() {
            for row in 0..q {
                let v = b[row * aos.len() + col].abs();
                b_abs[row * n2 + nn + n * m] = v;
                if twin {
                    b_abs[row * n2 + m + n * nn] = v;
                }
            }
        }
        // |D| at most 2 |C| |C|ᵀ, C column-major n × o.
        let c = c_of(n, o);
        let mut d_abs = vec![0.0f64; n2];
        for i in 0..o {
            for l in 0..n {
                for s in 0..n {
                    d_abs[l + n * s] += 2.0 * c[l + n * i].abs() * c[s + n * i].abs();
                }
            }
        }
        // T for J: Σ_Q |B_Q|_μν Σ_λσ |B_Q|_λσ |D|_λσ; for K:
        // Σ_Q Σ_λσ |B_Q|_μλ |D|_λσ |B_Q|_σν. Every matrix symmetric.
        let (mut t_j, mut t_k) = (vec![0.0f64; n2], vec![0.0f64; n2]);
        let mut bd = vec![0.0f64; n2];
        for bq in b_abs.chunks(n2) {
            let g: f64 = bq.iter().zip(&d_abs).map(|(x, y)| x * y).sum();
            for (t, x) in t_j.iter_mut().zip(bq) {
                *t += g * x;
            }
            for mu in 0..n {
                for s in 0..n {
                    bd[mu + n * s] = (0..n).map(|l| bq[mu + n * l] * d_abs[l + n * s]).sum();
                }
            }
            for mu in 0..n {
                for nu in 0..n {
                    t_k[mu + n * nu] +=
                        (0..n).map(|s| bd[mu + n * s] * bq[s + n * nu]).sum::<f64>();
                }
            }
        }
        for (what, eri) in [
            ("streamed", streamed.clone()),
            ("resident", format!("mem_per_gpu = {}\n", 1 << 30)),
        ] {
            let (jk, resident, jk_width, ..) = jk_of("[0]", &format!("{eri}fp32_copy = true\n"));
            let rows = q.min(2 * jk_width);
            assert_eq!(
                resident.iter().sum::<usize>() == q,
                what == "resident",
                "{what}"
            );
            let l = (n * (n + rows)) as f64;
            let u = f64::from(f32::EPSILON) / 2.0;
            let gamma = (l + 4.0) * u / (1.0 - (l + 4.0) * u);
            let factor = gamma + (l + q as f64) * f64::EPSILON;
            // fp32 J and K from C, D and the shared factor, against the fp64
            // J and K from C and from D.
            let pairs = [
                ("J from C", 7, 0, &t_j),
                ("K from C", 8, 1, &t_k),
                ("J from D", 9, 2, &t_j),
                ("K from D", 10, 3, &t_k),
                ("J from C against itself", 11, 0, &t_j),
                ("K from C against itself", 12, 1, &t_k),
            ];
            for (name, got, want, t) in pairs {
                let (got, want) = (&jk[got], &jk[want]);
                let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                assert!(largest > 1e-3, "{what}, {name}: empty");
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "{what}, {name}: not finite"
                );
                let (mut worst, mut ratio) = (0.0f64, 0.0f64);
                for (i, ((g, w), t)) in got.iter().zip(want).zip(t.iter()).enumerate() {
                    let off = (g - w).abs();
                    worst = worst.max(off);
                    ratio = ratio.max(off / (factor * t));
                    assert!(
                        off <= factor * t,
                        "{what}, {name}: element {i} is off by {off:e}, over its bar \
                         {factor:e} x {t:e}"
                    );
                }
                println!(
                    "{what}, {name}: max difference {worst:e} ({:e} of the largest element), at \
                     most {ratio:.3} of its bar; fp32 batches of at most {rows} rows",
                    worst / largest
                );
                assert!(worst > 0.0, "{what}, {name}: the pass did not run in fp32");
            }
        }
    }
}
