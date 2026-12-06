//! SPIKE (shape B, `.temp/eri_manager_subflow.html`): the DIIS phase of
//! the loop, its state one struct ([`Phase`]), each turn its J/K pass
//! ([`Phase::begin`] gives its arguments) and the rest of the turn with the
//! host's decisions ([`Phase::finish`]). Run as today's loop by
//! [`crate::Loop::run`], or as a condition-task graph over the ERI
//! manager's J/K module ([`run_graph`]):
//!
//! ```text
//!                           ┌───────────────────────────────────────────┐
//!                           ▼                                           │ 0: another turn
//! [scf.start] ──► [scf.fill] ──► [module: jk] ──► [scf.turn: fock · diag · converged?] ──► 1: [scf.done]
//! ```
//!
//! The fp32 → fp64 switch and a singular subspace's restart are the turn
//! task's branch 0 (another turn, the state changed); convergence, the
//! not-converged exit, an error and GDM's or TRAH's hand-off are its branch
//! 1, an exit from the graph back to the loop's code, which runs the
//! descent, the stability follow and the publish as before.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, Lent, part, part_mut};
use fb_core_gpu::flow::{Carry, Executor, FlowBuilder, Held, Passes, Taskflow};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Density, JkCaller, JkSum};
use fb_recipes::diis::{Diis, DiisTurn};

use crate::diis::drop_the_guess;
use crate::driver::{Tenants, not_converged, read_turn};
use crate::gdm::Algorithm;
use crate::open::Pass;
use crate::turn::Turn;
use crate::{GPU0, Options};

/// SPIKE (shape B2): the ERI manager's J/K graph as the loop composes it:
/// its module (`EriManager::jk_module`), the executor the loop's graph
/// coruns on (`EriManager::jk_executor`), and the manager's lend of a
/// caller's passes around the run (`EriManager::jk_lend`).
pub struct JkGraph<'g> {
    /// The manager's J/K taskflow.
    pub module: Arc<Taskflow>,
    /// The run's executor, the calling thread one of its workers.
    pub executor: &'g Executor,
    /// Lend the caller's passes to the module's tasks for the span of the
    /// closure.
    #[allow(
        clippy::type_complexity,
        reason = "spike: the manager's lend, as a closure"
    )]
    pub lend: &'g dyn Fn(&dyn JkCaller, &mut dyn FnMut(&Passes<'_>)),
}

/// The DIIS phase's state, moved out of [`crate::Loop::run`]'s locals and
/// back.
pub(crate) struct Phase<'p> {
    pub(crate) diis: Diis,
    pub(crate) pass: Pass,
    pub(crate) cols: usize,
    pub(crate) fp32: bool,
    pub(crate) from_factor: bool,
    pub(crate) since: usize,
    /// The turn's read ends, E and `‖e‖²`, the DIIS solve's flag and the
    /// eigensolve's.
    #[allow(clippy::type_complexity, reason = "spike: read_turn's three ends")]
    pub(crate) h: Option<(
        PinnedScratch<'p, f64>,
        PinnedScratch<'p, i32>,
        PinnedScratch<'p, i32>,
    )>,
    pub(crate) iteration: usize,
    pub(crate) last_energy: f64,
    /// The outcome's energy, residual and fp32 turns.
    pub(crate) out: (f64, f64, usize),
    /// Whether GDM's tenants wait for a hand-off.
    pub(crate) has_gdm: bool,
    /// The turn in flight's DIIS step, [`Phase::begin`]'s.
    pub(crate) turn: Option<DiisTurn>,
    /// The phase's J/K passes.
    pub(crate) passes: usize,
}

/// What the phase does not change.
pub(crate) struct Fixed<'o> {
    pub(crate) options: &'o Options,
    pub(crate) e_nuc: f64,
    pub(crate) ediis: bool,
    pub(crate) dims: (usize, usize, usize),
    pub(crate) after_roothaan: Pass,
}

/// How the phase ends.
pub(crate) enum End {
    /// Converged at this turn.
    Converged(Turn),
    /// GDM's or TRAH's hand-off after this turn.
    Handoff(Turn),
}

impl Phase<'_> {
    /// A turn's start: its DIIS step, and its J/K pass's pass, columns and
    /// precision.
    pub(crate) fn begin(&mut self) -> (Pass, usize, bool) {
        self.turn = Some(self.diis.advance());
        self.passes += 1;
        (self.pass, self.cols, self.fp32)
    }

    /// The rest of a turn after its J/K pass, on gpu0, and the host's
    /// decisions on its read: `None` for another turn.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve; `MaxIterationsExceeded` at `[scf] max_iterations`.
    pub(crate) fn finish(
        &mut self,
        fx: &Fixed<'_>,
        lp: &mut Tenants<'_>,
        gpu: &mut GpuResources,
    ) -> Result<Option<End>> {
        let options = fx.options;
        let (n, n_alpha, n_beta) = fx.dims;
        let turn = Turn {
            n,
            n_alpha,
            n_beta,
            pass: self.pass,
            diis: self.turn.take().expect("the turn began"),
        };
        lp.turn(gpu, &turn)?;
        (self.cols, self.pass) = (n_alpha, fx.after_roothaan);

        // The turn's read and the host's decisions on it, to the
        // iteration's end.
        let _read = scope!("read");
        let iteration = self.iteration;
        let h = self.h.take().expect("the read ends are home");
        let (h_scalars, h_singular, h_info) = read_turn(gpu, lp, h, iteration)?;
        let energy = h_scalars[0] + fx.e_nuc;
        let norm = h_scalars[1].sqrt();
        let singular = h_singular[0] != 0;
        self.h = Some((h_scalars, h_singular, h_info));
        let change = energy - self.last_energy;
        log::info!(
            "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  |e| = {norm:.3e}"
        );
        if fx.ediis {
            // The blend's weight on EDIIS, from the norm the device read off
            // the Gram: the same ‖e‖.
            let w = match norm {
                e if e > options.ediis_above => 1.0,
                e if e < options.cdiis_below => 0.0,
                e => e / options.ediis_above,
            };
            log::debug!("scf: iteration {iteration:3}  EDIIS weight {w:.3}");
        }
        // Never on an fp32 pass: the converged loop's are fp64; and never
        // on a descent's first turn.
        let fp32 = self.fp32;
        let converged = !fp32
            && iteration > self.since
            && change.abs() < options.energy_tolerance
            && norm < options.commutator_tolerance;
        (self.out.0, self.out.1, self.last_energy) = (energy, norm, energy);
        let iteration = iteration + 1;
        self.iteration = iteration;
        self.out.2 += usize::from(fp32);

        if converged {
            return Ok(Some(End::Converged(turn)));
        }
        if iteration >= options.max_iterations {
            return Err(not_converged(options, iteration, change, norm));
        }
        // GDM's hand-off: after the guess's Roothaan step, or at the bar or
        // the cap; never back.
        let since = self.since;
        let switch = match options.algorithm {
            Algorithm::Diis => None,
            Algorithm::Gdm => Some("[scf] algorithm = \"gdm\""),
            Algorithm::Trah => Some("[scf] algorithm = \"trah\""),
            Algorithm::DiisGdm | Algorithm::DiisTrah if norm < options.switch_below => {
                Some("the bar, [scf] switch_below")
            }
            Algorithm::DiisGdm | Algorithm::DiisTrah
                if iteration - since >= options.max_diis_iterations =>
            {
                Some("the cap, [scf] max_diis_iterations")
            }
            Algorithm::DiisGdm | Algorithm::DiisTrah => None,
        };
        if let Some(rule) = switch
            && self.has_gdm
        {
            log::info!(
                "scf: {} from iteration {iteration}, after {} DIIS turns, by {rule}: |e| = \
                 {norm:.3e}{}",
                if options.algorithm.trah() {
                    "TRAH"
                } else {
                    "GDM"
                },
                iteration - since,
                if fp32 { "; the fp32 passes end" } else { "" }
            );
            return Ok(Some(End::Handoff(turn)));
        }
        let rule = match fp32 {
            true if norm < options.fp32_until => Some("the bar, [scf] fp32_until"),
            true if self.out.2 >= options.max_fp32_iterations => {
                Some("the cap, [scf] max_fp32_iterations")
            }
            _ => None,
        };
        // With EDIIS, the guess's pair dropped; a reset below supersedes it.
        drop_the_guess(&mut self.diis, fx.ediis, self.from_factor, iteration);
        if let Some(rule) = rule {
            // The switch: the subspace's fp32 builds dropped, at the
            // residual's scale as a singular restart is.
            log::info!(
                "scf: fp32 passes end after iteration {} by {rule}: |e| = {norm:.3e} against \
                 {:.1e}, {} fp32 turns of at most {}; DIIS reset, fp64 passes from iteration \
                 {iteration}",
                iteration - 1,
                options.fp32_until,
                self.out.2,
                options.max_fp32_iterations
            );
            self.fp32 = false;
            self.diis.reset(1.0 / norm);
        } else if singular {
            // The solve's pivot test is absolute and the Gram is squares of
            // the residuals: restart at the residual's scale.
            log::info!("scf: DIIS subspace singular at iteration {iteration}; restarting");
            self.diis.reset(1.0 / norm);
        }
        Ok(None)
    }
}

/// Each sum's weights on each density's J and K for `pass`: an open
/// shell's spin Fock matrices, each density a factor of `D = 2 C Cᵀ` and
/// so twice its spin's.
pub(crate) fn jk_weights(open: bool, pass: Pass) -> &'static [(&'static [f64], &'static [f64])] {
    match pass {
        _ if !open => &[(&[1.0], &[-0.5])],
        Pass::Spinless => &[(&[1.0], &[-0.5])],
        Pass::Alpha => &[(&[0.5], &[-0.5]), (&[0.5], &[0.0])],
        Pass::Both => &[(&[0.5, 0.5], &[-0.5, 0.0]), (&[0.5, 0.5], &[0.0, -0.5])],
    }
}

/// The pass's densities, C's first `cols` columns or an open shell's two
/// factors, and how many of the two.
pub(crate) fn jk_densities<'c>(
    c: &'c fb_core_gpu::budget::DeviceBuf<f64>,
    (n, n_alpha, n_beta): (usize, usize, usize),
    (pass, cols): (Pass, usize),
) -> ([Density<'c>; 2], usize) {
    let open = n_alpha > n_beta;
    let densities = if open && pass == Pass::Both { 2 } else { 1 };
    let first = if densities == 2 { n_alpha } else { cols };
    (
        [
            Density::Occupied(part(c, 0, n * first), first),
            Density::Occupied(part(c, 0, n * n_beta), n_beta),
        ],
        densities,
    )
}

/// The loop's state shared by its graph's tasks, and the caller the
/// manager's J/K module reads ([`JkCaller`]): each GPU's guard, the loop's
/// buffers on gpu0, the phase.
struct Shared<'s, 'a, 'p> {
    gpus: Vec<Mutex<&'s mut GpuResources>>,
    lp: RwLock<&'s mut Tenants<'a>>,
    phase: Mutex<&'s mut Phase<'p>>,
    /// The pass in flight's pass, columns and precision, [`Phase::begin`]'s.
    args: Mutex<(Pass, usize, bool)>,
    fixed: &'s Fixed<'s>,
    /// How the phase ended, once it has.
    end: Mutex<Option<Result<End>>>,
}

/// A GPU's guard out of its cell.
fn locked<'m, 'g>(m: &'m Mutex<&'g mut GpuResources>) -> MutexGuard<'m, &'g mut GpuResources> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl JkCaller for Shared<'_, '_, '_> {
    fn gpus(
        &self,
        gpu: Option<usize>,
        f: &mut dyn FnMut(&mut [&mut GpuResources]) -> Status,
    ) -> Status {
        let at = gpu.map_or(0..self.gpus.len(), |g| g..g + 1);
        let mut guards: Vec<_> = self.gpus[at].iter().map(locked).collect();
        let mut refs: Vec<&mut GpuResources> = guards.iter_mut().map(|g| &mut ***g).collect();
        f(&mut refs)
    }

    fn inputs(
        &self,
        f: &mut dyn FnMut(&[Density<'_>], bool, &[(&[f64], &[f64])]) -> Status,
    ) -> Status {
        let (pass, cols, fp32) = *self.args.lock().unwrap_or_else(PoisonError::into_inner);
        let lp = self.lp.read().unwrap_or_else(PoisonError::into_inner);
        let dims = self.fixed.dims;
        let (d, count) = jk_densities(&*lp.c, dims, (pass, cols));
        f(&d[..count], fp32, jk_weights(dims.1 > dims.2, pass))
    }

    fn sums(&self, f: &mut dyn FnMut(&mut [JkSum<'_, '_>]) -> Status) -> Status {
        let (pass, _, _) = *self.args.lock().unwrap_or_else(PoisonError::into_inner);
        let mut lp = self.lp.write().unwrap_or_else(PoisonError::into_inner);
        let (n, n_alpha, n_beta) = self.fixed.dims;
        let n2 = n * n;
        let lp = &mut **lp;
        let into = [part_mut(&mut lp.j, 0, n2), part_mut(&mut lp.k, 0, n2)];
        let mut sums: Vec<JkSum<'_, '_>> = jk_weights(n_alpha > n_beta, pass)
            .iter()
            .zip(into)
            .map(|(&(j, k), into)| JkSum { j, k, into })
            .collect();
        f(&mut sums)
    }
}

/// The loop's graph's tasks, by what [`Lent`] calls them with.
const FILL: u8 = 0;
const TURN: u8 = 1;

/// Whether the DOT dump (`FB_SPIKE_DOT`) was written.
static DUMPED: AtomicBool = AtomicBool::new(false);

/// The DIIS phase as a condition-task graph over the manager's J/K module,
/// corun on the calling worker: `[scf.fill] → [module: jk] → [scf.turn]`,
/// the turn 0 for another and 1 for done. Its end.
///
/// # Errors
/// A turn's, its J/K pass's, or the corun's, as [`Phase::finish`]'s.
pub(crate) fn run_graph(
    g: &JkGraph<'_>,
    phase: &mut Phase<'_>,
    fixed: &Fixed<'_>,
    held: &mut Held<'_>,
    lp: &mut Tenants<'_>,
) -> Result<End> {
    let lent: Arc<Lent<u8>> = Arc::new(Lent::new());
    let next = Arc::new(AtomicI32::new(1));
    let mut flow = Taskflow::with_name("scf");
    let fill = {
        let lent = Arc::clone(&lent);
        flow.emplace(move || {
            lent.call(FILL);
        })
    };
    flow.task(fill).name("scf.fill");
    let module = flow.composed_of(Arc::clone(&g.module));
    flow.task(module).name("module: jk");
    let turn = {
        let (lent, next) = (Arc::clone(&lent), Arc::clone(&next));
        flow.emplace_condition(move || {
            if lent.call(TURN) {
                next.load(Ordering::Acquire)
            } else {
                1
            }
        })
    };
    flow.task(turn).name("scf.turn: fock · diag · converged?");
    let done = flow.emplace(|| {});
    flow.task(done).name("scf.done");
    // A task whose only dependency is a condition's is no source: the
    // loop is entered from a start, as upstream's loops are.
    let start = flow.emplace(|| {});
    flow.task(start).name("scf.start");
    flow.linearize([start, fill, module, turn]);
    flow.task(turn).precede([fill, done]);
    if let Some(path) = std::env::var_os("FB_SPIKE_DOT")
        && !DUMPED.swap(true, Ordering::Relaxed)
        && let Err(e) = std::fs::write(&path, flow.dump())
    {
        log::warn!("spike: the DOT dump to {}: {e}", path.display());
    }

    let shared = Shared {
        gpus: held.all_gpus().into_iter().map(Mutex::new).collect(),
        lp: RwLock::new(lp),
        phase: Mutex::new(phase),
        args: Mutex::new((Pass::Spinless, 0, false)),
        fixed,
        end: Mutex::new(None),
    };
    let carry = Carry::here();
    let mut ran = Ok(());
    (g.lend)(&shared, &mut |passes| {
        let body = |task: u8| {
            carry.enter(|| match task {
                FILL => {
                    let args =
                        (shared.phase.lock().unwrap_or_else(PoisonError::into_inner)).begin();
                    *shared.args.lock().unwrap_or_else(PoisonError::into_inner) = args;
                    passes.fill();
                }
                _ => {
                    let finished = passes.drain().and_then(|()| {
                        let mut gpu0 = locked(&shared.gpus[GPU0]);
                        let mut lp = shared.lp.write().unwrap_or_else(PoisonError::into_inner);
                        let mut phase = shared.phase.lock().unwrap_or_else(PoisonError::into_inner);
                        phase.finish(shared.fixed, &mut lp, &mut gpu0)
                    });
                    let again = matches!(finished, Ok(None));
                    if !again {
                        *shared.end.lock().unwrap_or_else(PoisonError::into_inner) =
                            Some(finished.map(|end| end.expect("not another turn")));
                    }
                    next.store(i32::from(!again), Ordering::Release);
                }
            });
        };
        ran = lent.lend(&body, || g.executor.corun(&flow));
    });
    ran.map_err(|e| fb_core::error_handling::Error::unsupported(format!("the SCF's graph: {e}")))?;
    let end = shared
        .end
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    end.unwrap_or_else(|| {
        Err(fb_core::error_handling::Error::unsupported(
            "the SCF's graph ended with no turn's verdict: the J/K lend ran nothing",
        ))
    })
}
