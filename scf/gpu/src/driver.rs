//! The loop's driver: the [`Loop`] carved from the step's scratch, its
//! turns and their host decisions ([`Loop::run`]), and a load's rebuild in
//! place of them ([`Loop::load`]).

use std::cell::Cell;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, Part, PartMut, Pending, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Density, JkSum};
use fb_recipes::diis::{Diis, DiisRing, EnergyRing};

use crate::diis::drop_the_guess;
use crate::layout::{HostEnds, ScfLayout};
use crate::open::{Open, Pass, spin_densities};
use crate::orbital_hessian::{HessianSpans, OrbitalHessian};
use crate::roothaan::closed_density;
use crate::turn::Turn;
use crate::{Accelerator, GPU0, OP_N, Options};
use fb_orbital_opt::follow::{FollowSpans, MAX_FOLLOWS, davidson_start};
use fb_orbital_opt::gdm::{
    Algorithm, Decision, GdmHost, GdmTenants, MAX_BACKTRACKS, MAX_ROTATION, Minimiser, rise_bar,
    shortened,
};
use fb_orbital_opt::trah::{INITIAL_RADIUS, Newton, SHRINK, Scaled, TrahSpans, updated};

/// The guess's factor keeps the eigenvalues of D above this fraction of
/// the largest: the C++ floor. The SAD density's
/// eigenvalues are its atoms' natural occupations, of order 1e-2 and up,
/// and round-off, under 1e-14 of the largest; the floor parts the two by
/// orders on either side, so the dropped eigenvalues are round-off and the
/// first pass's D is the guess's to round-off. Bounded however: at most
/// `n_ao` of them, each at most 1e-12 of the largest (2 for a closed-shell
/// atom), so at most `2e-12 n_ao` of the trace in all, 1.5e-9 at gly10,
/// a change in the first build's F and never in the converged energy,
/// which is the guess's fixed point to the loop's tolerance.
const GUESS_FLOOR: f64 = 1e-12;

/// Where a run of the loop starts.
#[derive(Clone, Copy)]
pub enum Start<'a> {
    /// A fresh run from a density, the guess's: its first J/K call is
    /// given the density's factor (the crate doc's "K from a factor").
    Density(&'a DeviceBuf<f64>),
    /// A fresh run from orbitals, `n_ao²` column-major: an open shell's
    /// guess from orbitals, whose first pass is given their two spins', as
    /// a replay's.
    Orbitals(&'a DeviceBuf<f64>),
    /// A replay: from the C and D the last run left in the loop's buffers.
    Replay,
}

/// What a run of the loop leaves beside C, ε and D: a plain record.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    /// The total energy, hartree: that of the density the last Fock matrix
    /// was built from.
    pub energy: f64,
    /// `‖Xᵀ (F D S - S D F) X‖_F` at that build.
    pub residual: f64,
    /// The same norm at the last run's first build: of the guess's
    /// density, or of the orbitals the run was seeded from.
    pub first_residual: f64,
    /// The Fock builds of the last run.
    pub iterations: usize,
    /// Whether the last run converged.
    pub converged: bool,
    /// The rank of the guess's factor, the columns of the first J/K call of
    /// the last run that started from a density; from orbitals, `n_alpha`.
    /// A replay leaves it.
    pub guess_rank: usize,
    /// The Fock builds of the last run whose J/K calls were fp32.
    pub fp32_iterations: usize,
    /// The Fock builds of the last run's GDM turns, each one J/K call,
    /// the rejected trials of its line search among them; 0 under `[scf]
    /// algorithm = "diis"`.
    pub gdm_iterations: usize,
    /// The largest rise of a GDM or TRAH turn's energy over the energy of
    /// the reference it was taken from, among the accepted turns and the
    /// converged one, hartree: at most the J/K call's rounding for an
    /// accepted one; 0 without either.
    pub largest_rise: f64,
    /// The macro-iterations of the last run's TRAH, `[scf] algorithm =
    /// "trah"` or `"diis+trah"`: its Davidsons over the augmented Hessian,
    /// one at each accepted reference; 0 without it.
    pub macro_iterations: usize,
    /// The J/K calls of the last run: its Fock builds', and every
    /// orbital Hessian product's, TRAH's micro-iterations and the
    /// follow's Davidsons.
    pub jk_passes: usize,
    /// The follows of the last run (`[scf] follow_instability`), at most
    /// [`MAX_FOLLOWS`]: rotations along a negative eigenvalue of the
    /// orbital Hessian that the line search took.
    pub follows: usize,
    /// Each follow's lowest eigenvalue of the orbital Hessian, hartree,
    /// and the energy it lowered the converged solution by, the first
    /// `follows`.
    pub followed: [(f64, f64); MAX_FOLLOWS],
    /// Whether a follow's Davidson did not converge in the last run (its
    /// cap or its stagnation, logged at `warn`): the follow was skipped and
    /// the converged solution published, its stability unchecked.
    pub follow_unconverged: bool,
}

/// The loop on gpu0, carved from the step's scratch at its [`ScfLayout`]
/// ([`Loop::carve`]), then run once ([`Loop::run`]) or loaded in place of
/// a run ([`Loop::load`]).
pub struct Loop<'a> {
    tenants: Tenants<'a>,
    host: HostEnds,
    /// With GDM, its pinned spans.
    gdm_host: Option<GdmHost>,
    /// With `[scf] follow_instability`, its spans and its product's.
    follow: Option<(FollowSpans, HessianSpans)>,
    /// With TRAH, its spans and its product's.
    trah: Option<(TrahSpans, HessianSpans)>,
    /// The AOs, and the alpha and beta electrons.
    dims: (usize, usize, usize),
    options: Options,
}

impl<'a> Loop<'a> {
    /// The loop on gpu0: its reads `[S, H, X]`, the C, ε and D it leaves
    /// (`products`), each `n_ao²` but ε's `n_ao`, an open shell's
    /// published Fock matrix, and its tenants of gpu0's `scratch`, carved
    /// at the layout `l`; an open shell's identity uploaded on `gpu`'s
    /// stream.
    ///
    /// # Errors
    /// The identity's upload's enqueue.
    pub fn carve(
        products: [&'a mut DeviceBuf<f64>; 3],
        fock: Option<&'a mut DeviceBuf<f64>>,
        reads: [&'a DeviceBuf<f64>; 3],
        gpu: &GpuResources,
        scratch: &'a Lease<'_>,
        l: ScfLayout,
    ) -> Result<Self> {
        let [c, epsilon, d] = products;
        let [s, h, x] = reads;
        let (n, options) = (l.dims.0, l.options);
        let (cdiis_below, ediis_above) = (options.cdiis_below, options.ediis_above);
        let dev = |span| scratch.device(GPU0, span);
        let (gdm, gdm_host) = match l.gdm {
            Some(spans) => {
                let (tenants, host) = spans.carve(scratch);
                (Some(tenants), Some(host))
            }
            None => (None, None),
        };
        let tenants = Tenants {
            s,
            h,
            x,
            c,
            epsilon,
            d,
            fock,
            j: dev(l.j),
            k: dev(l.k),
            f: dev(l.f),
            f_star: dev(l.f_star),
            f_ortho: dev(l.f_ortho),
            error: dev(l.error),
            t1: dev(l.t1),
            t2: dev(l.t2),
            scalars: dev(l.scalars),
            diis: DiisRing {
                iterates: dev(l.iterates),
                residuals: dev(l.residuals),
                gram: dev(l.gram),
                coefficients: dev(l.coefficients),
                singular: scratch.device(GPU0, l.singular),
                energy: l.energy.map(|e| EnergyRing {
                    densities: dev(e.densities),
                    spin_focks: e.spin_focks.map(dev),
                    energies: dev(e.energies),
                    traces: dev(e.traces),
                    coefficients: dev(e.coefficients),
                    model: dev(e.model),
                    cdiis_below,
                    ediis_above,
                }),
            },
            work: dev(l.work),
            info: scratch.device(GPU0, l.info),
            open: match l.open {
                Some(spans) => Some(Open::carve(gpu, scratch, spans, n)?),
                None => None,
            },
            gdm,
        };
        Ok(Loop {
            tenants,
            host: l.host,
            gdm_host,
            follow: l.follow,
            trah: l.trah,
            dims: l.dims,
            options,
        })
    }

    /// The loop, from `start`, until it converges: each turn's J/K call by
    /// `jk` (the caller's manager: the densities and whether fp32, and the
    /// sums it fills),
    /// the rest of the turn on gpu0, and the turn's read on the host
    /// through `scratch`'s pinned tenants, its energy logged with `e_nuc`
    /// added; with `[scf] algorithm` other than `"diis"`, GDM's or TRAH's
    /// turns from the hand-off on (the crate doc's "`[scf] algorithm`").
    /// Its record is
    /// kept in `out` as it goes; once converged, the orbitals of F as
    /// built and their density are on gpu0 and in `hosts`, C, ε and D in
    /// that order, and an open shell's effective Fock matrix on gpu0.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve, a guess with no positive eigenvalue, GDM's line
    /// search or TRAH's trust region finding no lower energy, or TRAH's
    /// Davidson stagnating; `MaxIterationsExceeded` at `[scf]
    /// max_iterations`.
    #[expect(clippy::too_many_arguments, reason = "the loop's inputs, each its own")]
    #[expect(
        clippy::too_many_lines,
        reason = "the loop's state is this function's locals, which every turn's branch reads and writes"
    )]
    pub fn run<F>(
        self,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        start: Start<'_>,
        jk: F,
        e_nuc: f64,
        out: &mut Outcome,
        hosts: [&mut [f64]; 3],
    ) -> Status
    where
        F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
    {
        let Loop {
            tenants: mut lp,
            host,
            gdm_host,
            follow,
            trah,
            dims,
            options,
        } = self;
        // Every J/K call, counted.
        let passes = Cell::new(0);
        let mut jk = counted(jk, &passes);
        let (n, n_alpha, n_beta) = dims;
        let cap = options.diis_history;
        let ediis = options.accelerator == Accelerator::EdiisCdiis;
        let HostEnds {
            h_scalars,
            h_info,
            h_singular,
            h_c,
            h_epsilon,
            h_d,
            h_w,
            h_open_info,
        } = host;
        // The turn's host ends, gpu0's, carved once and handed from
        // `Pending` to `Pending`.
        let mut h_scalars = scratch.pinned(GPU0, h_scalars);
        let mut h_info = scratch.pinned(GPU0, h_info);
        let mut h_singular = scratch.pinned(GPU0, h_singular);

        // A fresh loop in the same buffers. The first run starts from the
        // guess and its factor; a replay from the C and D the last run left,
        // and an open shell seeded from orbitals from the guess's C, as a
        // replay (the crate doc's "An open shell").
        // The columns of C the next pass is given: the occupied
        // orbitals of D after any Roothaan step, so on a replay from
        // the start, and the guess's factor's rank on a fresh run's first.
        // An open shell's are its alpha factor's, its beta factor their
        // first `n_beta`; a closed shell's `n_alpha` is `n_beta`.
        let mut cols = n_alpha;
        let after_roothaan = if n_beta > 0 { Pass::Both } else { Pass::Alpha };
        let mut from_factor = matches!(start, Start::Density(_));
        match start {
            Start::Orbitals(c) => {
                held.gpu(GPU0).stream().copy_device(&mut *lp.c, c)?;
                out.guess_rank = n_alpha;
            }
            Start::Density(guess) => {
                let h_w = scratch.pinned(GPU0, h_w);
                let rank;
                (rank, h_info) = factor_guess(&mut lp, held, guess, h_w, h_info, n)?;
                (cols, out.guess_rank) = (rank, rank);
            }
            Start::Replay => {}
        }
        let mut pass = if from_factor {
            Pass::Spinless
        } else {
            after_roothaan
        };
        first_spin_densities(&mut lp, held, from_factor, n, (n_alpha, n_beta))?;
        out.converged = false;
        // Mixed precision: fp32 passes until the residual is under the
        // bar, then fp64 to convergence.
        let mut fp32 = options.fp32;
        out.fp32_iterations = 0;
        let mut diis = Diis::new(cap);
        let mut last_energy = 0.0;
        let mut iteration = 0;
        // The loop, its turns' stages its children ("The turn, timed by
        // stage", in the crate doc).
        let _loop = scope!("loop");
        (out.gdm_iterations, out.macro_iterations) = (0, 0);
        out.largest_rise = 0.0;
        (out.follows, out.followed) = (0, [(0.0, 0.0); MAX_FOLLOWS]);
        out.follow_unconverged = false;
        // GDM's tenants and host side, made once a run: the rotation's
        // constants uploaded, its flags zeroed. Under `[scf] algorithm`
        // other than `"diis"` the minimisation runs in them; with `[scf]
        // follow_instability` the follow rotates by them. Taken by the
        // phase that runs in them, DIIS's hand-off or a follow, and put
        // back when it converges.
        let mut gdm = match (lp.gdm.take(), gdm_host) {
            (Some(mut g), Some(host)) => {
                let m = Minimiser::new(held.gpu(GPU0), &mut g, scratch, host, (n, n_beta))?;
                Some((g, m))
            }
            _ => None,
        };
        // `[scf] follow_instability`: its tenants, the descent's first
        // iteration, and a follow taken, its eigenvalue and the energy it
        // was taken from, until the loop converges after it.
        let mut follower = follow.map(|(f, p)| (f.carve(scratch), p.carve(scratch)));
        let mut trah = trah.map(|(t, p)| (t.carve(scratch), p.carve(scratch)));
        let mut since = 0;
        let mut taken: Option<(f64, f64)> = None;
        // After a follow, the converged turn it left from and GDM's: the
        // descent resumes by GDM from the rotated orbitals, with no DIIS
        // turn.
        let mut resumed = None;
        loop {
            let turn = 'converged: {
                let (turn, after_follow, (mut tenants, mut m)) = if let Some((turn, x)) =
                    resumed.take()
                {
                    (turn, true, x)
                } else {
                    loop {
                        let diis_turn = diis.advance();
                        // J and K of the carried D, from its factor: the
                        // manager's, into this step's scratch on gpu0.
                        jk_pass(&mut jk, held, &mut lp, dims, (pass, cols, fp32))?;
                        // The rest of the turn, on gpu0.
                        let turn = Turn {
                            n,
                            n_alpha,
                            n_beta,
                            pass,
                            diis: diis_turn,
                        };
                        lp.turn(held.gpu(GPU0), &turn)?;
                        (cols, pass) = (n_alpha, after_roothaan);

                        // The turn's read and the host's decisions on it,
                        // to the iteration's end.
                        let _read = scope!("read");
                        let h = (h_scalars, h_singular, h_info);
                        (h_scalars, h_singular, h_info) = read_turn(held, &lp, h, iteration)?;
                        let energy = h_scalars[0] + e_nuc;
                        let norm = h_scalars[1].sqrt();
                        let change = energy - last_energy;
                        log::info!(
                            "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  \
                         |e| = {norm:.3e}"
                        );
                        if ediis {
                            // The blend's weight on EDIIS, from the norm the
                            // device read off the Gram: the same ‖e‖.
                            let w = match norm {
                                e if e > options.ediis_above => 1.0,
                                e if e < options.cdiis_below => 0.0,
                                e => e / options.ediis_above,
                            };
                            log::debug!("scf: iteration {iteration:3}  EDIIS weight {w:.3}");
                        }
                        // Never on an fp32 pass: the converged loop's are fp64;
                        // and never on a descent's first turn.
                        let converged = !fp32
                            && iteration > since
                            && change.abs() < options.energy_tolerance
                            && norm < options.commutator_tolerance;
                        (out.energy, out.residual, last_energy) = (energy, norm, energy);
                        if iteration == 0 {
                            out.first_residual = norm;
                        }
                        iteration += 1;
                        out.iterations = iteration;
                        out.fp32_iterations += usize::from(fp32);

                        if converged {
                            break 'converged turn;
                        }
                        if iteration >= options.max_iterations {
                            return Err(not_converged(&options, iteration, change, norm));
                        }
                        // GDM's hand-off: after the guess's Roothaan step, or
                        // at the bar or the cap; never back.
                        let switch = match options.algorithm {
                            Algorithm::Diis => None,
                            Algorithm::Gdm => Some("[scf] algorithm = \"gdm\""),
                            Algorithm::Trah => Some("[scf] algorithm = \"trah\""),
                            Algorithm::DiisGdm | Algorithm::DiisTrah
                                if norm < options.switch_below =>
                            {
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
                            && let Some(x) = gdm.take()
                        {
                            log::info!(
                                "scf: {} from iteration {iteration}, after {} DIIS turns, by \
                             {rule}: |e| = {norm:.3e}{}",
                                if options.algorithm.trah() {
                                    "TRAH"
                                } else {
                                    "GDM"
                                },
                                iteration - since,
                                if fp32 { "; the fp32 passes end" } else { "" }
                            );
                            break (turn, false, x);
                        }
                        let rule = match fp32 {
                            true if norm < options.fp32_until => Some("the bar, [scf] fp32_until"),
                            true if out.fp32_iterations >= options.max_fp32_iterations => {
                                Some("the cap, [scf] max_fp32_iterations")
                            }
                            _ => None,
                        };
                        // With EDIIS, the guess's pair dropped; a reset below
                        // supersedes it.
                        drop_the_guess(&mut diis, ediis, from_factor, iteration);
                        if let Some(rule) = rule {
                            // The switch: the subspace's fp32 builds dropped, at
                            // the residual's scale as a singular restart is.
                            log::info!(
                                "scf: fp32 passes end after iteration {} by {rule}: |e| = {norm:.3e} \
                             against {:.1e}, {} fp32 turns of at most {}; DIIS reset, fp64 \
                             passes from iteration {iteration}",
                                iteration - 1,
                                options.fp32_until,
                                out.fp32_iterations,
                                options.max_fp32_iterations
                            );
                            fp32 = false;
                            diis.reset(1.0 / norm);
                        } else if h_singular[0] != 0 {
                            // The solve's pivot test is absolute and the Gram is
                            // squares of the residuals: restart at the
                            // residual's scale.
                            log::info!(
                                "scf: DIIS subspace singular at iteration {iteration}; restarting"
                            );
                            diis.reset(1.0 / norm);
                        }
                    }
                };
                fp32 = false;

                // TRAH to convergence (`fb_orbital_opt::trah`): fp64 passes, at
                // C's occupied columns; after a follow, GDM's descent
                // whatever the algorithm (the crate doc's).
                if let (true, false, Some((t, p))) =
                    (options.algorithm.trah(), after_follow, trah.as_mut())
                {
                    let g = &mut tenants;
                    // The reference's energy and eigenpair, the step taken
                    // from it, the radius, and the trials rejected in a row.
                    let mut reference: Option<(f64, Newton)> = None;
                    let mut step: Option<Scaled> = None;
                    let mut radius = INITIAL_RADIUS;
                    let mut rejected = 0;
                    loop {
                        let gpu = held.gpu(GPU0);
                        closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
                        let trial = (after_roothaan, n_alpha, false);
                        jk_pass(&mut jk, held, &mut lp, dims, trial)?;
                        let gpu = held.gpu(GPU0);
                        lp.fock(gpu, n, after_roothaan)?;
                        g.canonical(gpu, (n, n_beta), (&lp.f, &*lp.c), &mut lp.t1, &mut lp.work)?;
                        (m, h_scalars) = m.read_flags(gpu, g, (h_scalars, &lp.scalars))?;
                        let energy = h_scalars[0] + e_nuc;
                        let norm = h_scalars[1].sqrt();
                        let e_ref = reference.map(|(e, _)| e);
                        let change = energy - e_ref.unwrap_or(last_energy);
                        log::info!(
                            "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  \
                             |e| = {norm:.3e}  (TRAH)"
                        );
                        (out.energy, out.residual) = (energy, norm);
                        iteration += 1;
                        out.iterations = iteration;
                        if change.abs() < options.energy_tolerance
                            && norm < options.commutator_tolerance
                        {
                            let rise = e_ref.map_or(0.0, |_| change);
                            out.largest_rise = out.largest_rise.max(rise);
                            log::info!(
                                "scf: TRAH converged: {} macro-iterations, {} J/K calls",
                                out.macro_iterations,
                                passes.get()
                            );
                            gdm = Some((tenants, m));
                            break 'converged turn;
                        }
                        if iteration >= options.max_iterations {
                            return Err(not_converged(&options, iteration, change, norm));
                        }
                        if let (Some((e_ref, newton)), Some(s)) = (reference, step) {
                            if change > rise_bar(n, e_ref) {
                                // Rejected: the same eigenvector, shorter.
                                rejected += 1;
                                if rejected >= MAX_BACKTRACKS {
                                    return Err(Error::numerical(format!(
                                        "scf: TRAH found no energy under {e_ref:.12} in \
                                         {MAX_BACKTRACKS} trials, the trust radius {radius:.2e}"
                                    )));
                                }
                                radius = SHRINK * s.length;
                                let s = t.within(held.gpu(GPU0), &newton, radius)?;
                                log::info!(
                                    "scf: iteration {} rejected: its energy rose {change:.3e} \
                                     against a predicted {:.3e}; the trust radius {radius:.3e}",
                                    iteration - 1,
                                    4.0 * s.predicted
                                );
                                step = Some(s);
                                g.rotate_along(
                                    held.gpu(GPU0),
                                    (n, n_beta),
                                    (s.t, &part(&t.vectors, 1, (n - n_beta) * n_beta)),
                                    &lp.f_star,
                                    [&mut lp.t1, &mut lp.t2],
                                    &mut lp.work,
                                    &mut *lp.c,
                                )?;
                                continue;
                            }
                            radius = radius_after(radius, &s, change, rise_bar(n, e_ref));
                            out.largest_rise = out.largest_rise.max(change);
                            log::debug!(
                                "scf: TRAH: the ratio {:.3}, the trust radius {radius:.3e}",
                                change / (4.0 * s.predicted)
                            );
                        }
                        // Accepted: the reference, its pseudo-canonical
                        // orbitals kept in F*'s tenant, and its eigenpair.
                        rejected = 0;
                        held.gpu(GPU0)
                            .stream()
                            .copy_device(&mut lp.f_star, g.frame().0)?;
                        // M at the reference: its gaps and their floored
                        // inverse, the preconditioner's tail, on gpu0 from
                        // the frame's ε, and its product, one J/K call a
                        // column.
                        let (c_pc, epsilon, gradient, constants) = g.frame();
                        p.device_gaps(held.gpu(GPU0), (epsilon, constants))?;
                        let (v, no) = (n - n_beta, n * n_beta);
                        let vo = v * n_beta;
                        let (gaps, inverse) = (part(&p.diagonal, 0, vo), part(&p.diagonal, vo, vo));
                        let f = part(gradient, 0, vo);
                        let c = (part(c_pc, 0, no), part(c_pc, no, n * v));
                        let hessian = OrbitalHessian::new((n, n_beta), c, gaps, &p.h_weights);
                        let (left, half, sums) = (&mut p.left, &mut p.half, &mut p.sums[..]);
                        let mut product = |held: &mut Held<'_>,
                                           columns: &[usize],
                                           input: &Part<'_, f64>,
                                           output: &mut PartMut<'_, f64>,
                                           fp32: bool| {
                            hessian.with_fp32(fp32).apply(
                                held,
                                &mut jk,
                                (&mut *left, &mut *half, &mut *sums),
                                (input, columns.len()),
                                output,
                            )
                        };
                        let newton =
                            t.solve(held, "scf: TRAH", &mut product, (&f, &inverse), norm)?;
                        out.macro_iterations += 1;
                        let s = t.within(held.gpu(GPU0), &newton, radius)?;
                        log::info!(
                            "scf: TRAH macro-iteration {}: mu = {:.6e}, {} micro-iterations, \
                             |r| = {:.2e}; the step {:.3e} in the trust radius {radius:.3e}, \
                             predicting {:+.3e}",
                            out.macro_iterations,
                            newton.mu,
                            newton.micro,
                            newton.residual,
                            s.length,
                            4.0 * s.predicted
                        );
                        (reference, step) = (Some((energy, newton)), Some(s));
                        g.rotate_along(
                            held.gpu(GPU0),
                            (n, n_beta),
                            (s.t, &part(&t.vectors, 1, (n - n_beta) * n_beta)),
                            &lp.f_star,
                            [&mut lp.t1, &mut lp.t2],
                            &mut lp.work,
                            &mut *lp.c,
                        )?;
                    }
                }

                // GDM to convergence (the module `gdm`): fp64 passes, at C's
                // occupied columns, the line search's trials among the
                // turns, in the tenants the hand-off or the follow brought.
                let g = &mut tenants;
                m.restart();
                loop {
                    m.start(
                        held.gpu(GPU0),
                        g,
                        &mut *lp.c,
                        &mut lp.work,
                        [&mut lp.t1, &mut lp.t2],
                    )?;
                    closed_density(held.gpu(GPU0), n, n_beta, &*lp.c, &mut *lp.d)?;
                    jk_pass(
                        &mut jk,
                        held,
                        &mut lp,
                        dims,
                        (after_roothaan, n_alpha, false),
                    )?;
                    let gpu = held.gpu(GPU0);
                    lp.fock(gpu, n, after_roothaan)?;
                    m.after_pass(gpu, g, (&lp.f, &*lp.c), &mut lp.t1, &mut lp.work)?;
                    (m, h_scalars) = m.read(gpu, g, (h_scalars, &lp.scalars))?;
                    let energy = h_scalars[0] + e_nuc;
                    let norm = h_scalars[1].sqrt();
                    // Against the last accepted turn's, or the DIIS phase's
                    // last.
                    let reference = m.reference();
                    let change = energy - reference.unwrap_or(last_energy);
                    log::info!(
                        "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  \
                         |e| = {norm:.3e}  (GDM)"
                    );
                    (out.energy, out.residual) = (energy, norm);
                    iteration += 1;
                    out.iterations = iteration;
                    out.gdm_iterations += 1;
                    if change.abs() < options.energy_tolerance
                        && norm < options.commutator_tolerance
                    {
                        let rise = reference.map_or(0.0, |_| change);
                        out.largest_rise = m.largest_rise.max(rise);
                        log::info!(
                            "scf: GDM converged: {} turns accepted, {} trials rejected",
                            m.accepted + 1,
                            m.rejected
                        );
                        gdm = Some((tenants, m));
                        break 'converged turn;
                    }
                    if iteration >= options.max_iterations {
                        return Err(not_converged(&options, iteration, change, norm));
                    }
                    if m.decide(held.gpu(GPU0), g, energy)? == Decision::Rejected {
                        log::info!("scf: iteration {} rejected: its energy rose", iteration - 1);
                    }
                    out.largest_rise = m.largest_rise;
                }
            };

            // `[scf] follow_instability` (the crate doc's): a follow
            // converged after is recorded, and ends the follows unless it
            // lowered the energy.
            if let Some((lambda, before)) = taken.take() {
                let lowered = before - out.energy;
                out.followed[out.follows] = (lambda, lowered);
                out.follows += 1;
                log::info!(
                    "scf: follow {}: converged at E = {:.12}, {lowered:.3e} Eh under the saddle \
                     point's",
                    out.follows,
                    out.energy
                );
                if lowered <= options.energy_tolerance {
                    log::info!(
                        "scf: the follow did not lower the energy by more than [scf] \
                         energy_tolerance; the follows end"
                    );
                    follower = None;
                }
            }
            if out.follows == MAX_FOLLOWS && follower.is_some() {
                log::info!(
                    "scf: {MAX_FOLLOWS} follows made, the most; the solution's stability is not \
                     checked again"
                );
                follower = None;
            }
            if let Some((f, p)) = follower.as_mut()
                && let Some((mut tenants, m)) = gdm.take()
            {
                let g = &mut tenants;
                // The converged orbitals on gpu0, canonical in F as built,
                // M's diagonal there formed on the host, and its lowest
                // pairs, its product by passes of at most the width.
                lp.publish(held.gpu(GPU0), &turn)?;
                h_info = p.host_gaps(held, (&*lp.epsilon, &lp.info), h_info)?;
                let tolerance = f.follow.tolerance;
                let (gaps_h, inverse_h) = p.host_diagonal();
                let (v, no) = (n - n_beta, n * n_beta);
                let vo = v * n_beta;
                let (gaps, prec) = (part(&p.diagonal, 0, vo), part(&p.diagonal, vo, vo));
                let c = (part(&*lp.c, 0, no), part(&*lp.c, no, n * v));
                let hessian = OrbitalHessian::new((n, n_beta), c, gaps, &p.h_weights);
                let start = davidson_start(gaps_h, inverse_h, f.follow.roots);
                let w = p.sums.len();
                let (left, half, sums) = (&mut p.left, &mut p.half, &mut p.sums[..]);
                let mut product = |held: &mut Held<'_>,
                                   columns: &[usize],
                                   input: &Part<'_, f64>,
                                   output: &mut PartMut<'_, f64>,
                                   fp32: bool|
                 -> Status {
                    for (c0, pass) in (0..).step_by(w).zip(columns.chunks(w)) {
                        let mc = pass.len();
                        hessian.with_fp32(fp32).apply(
                            held,
                            &mut jk,
                            (&mut *left, &mut *half, &mut *sums),
                            (&part(input, c0 * vo, mc * vo), mc),
                            &mut part_mut(output, c0 * vo, mc * vo),
                        )?;
                    }
                    Ok(())
                };
                let solved = f.lowest(held, &mut product, (&start.0, start.1), &prec)?;
                // A Davidson that did not converge leaves the converged
                // solution standing, its stability unchecked.
                let lambda = match solved {
                    Ok((values, largest, iterations)) => {
                        log::info!(
                            "scf: the orbital Hessian's lowest eigenvalues {values:.8?} Eh, \
                             largest residual {largest:.2e}, {iterations} Davidson iterations"
                        );
                        Some(values[0])
                    }
                    Err(e) => {
                        log::warn!(
                            "{}; the follow is skipped and the converged solution stands, its \
                             stability unchecked",
                            e.message
                        );
                        out.follow_unconverged = true;
                        None
                    }
                };
                if let Some(lambda) = lambda.filter(|&lambda| lambda < -tolerance) {
                    // The line search along x, from the converged
                    // orbitals, kept in F*'s tenant: GDM's rotation and
                    // backtracking, in u = t².
                    let e0 = out.energy;
                    held.gpu(GPU0)
                        .stream()
                        .copy_device(&mut lp.f_star, &*lp.c)?;
                    let mut t = MAX_ROTATION;
                    // The lowest trial so far, its t and energy; the last
                    // trial's t.
                    let mut lower: Option<(f64, f64)> = None;
                    let mut last = t;
                    for _ in 0..MAX_BACKTRACKS {
                        let gpu = held.gpu(GPU0);
                        g.rotate_along(
                            gpu,
                            (n, n_beta),
                            (t, &f.vectors),
                            &lp.f_star,
                            [&mut lp.t1, &mut lp.t2],
                            &mut lp.work,
                            &mut *lp.c,
                        )?;
                        closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
                        let trial = (after_roothaan, n_alpha, false);
                        jk_pass(&mut jk, held, &mut lp, dims, trial)?;
                        let gpu = held.gpu(GPU0);
                        lp.fock(gpu, n, after_roothaan)?;
                        let on = gpu.stream();
                        let read = on
                            .download(h_scalars, &lp.scalars)?
                            .join(on.download(h_info, &part(g.info(), 0, 1))?)?;
                        (h_scalars, h_info) = turn_read!(read)?;
                        if h_info[0] != 0 {
                            return Err(Error::numerical(format!(
                                "scf: [scf] follow_instability's rotation: the syevd of κᵀκ: \
                                 info = {}",
                                h_info[0]
                            )));
                        }
                        let energy = h_scalars[0] + e_nuc;
                        let rise = energy - e0;
                        log::info!(
                            "scf: iteration {iteration:3}  E = {energy:.12}  dE = {rise:+.3e}  \
                             (follow {} along λ = {lambda:.6e}, t = {t:.4})",
                            out.follows + 1
                        );
                        (out.energy, out.residual) = (energy, h_scalars[1].sqrt());
                        iteration += 1;
                        out.iterations = iteration;
                        last = t;
                        if iteration >= options.max_iterations {
                            return Err(not_converged(&options, iteration, rise, out.residual));
                        }
                        let bar = rise_bar(n, e0);
                        match lower {
                            // Lower than the best by more than the
                            // rounding: kept, and the step doubled while
                            // it stays under the largest follow.
                            Some((_, best)) if energy >= best - bar => break,
                            _ if rise < -bar => {
                                lower = Some((t, energy));
                                if 2.0 * t > MAX_FOLLOW_ROTATION {
                                    break;
                                }
                                t *= 2.0;
                            }
                            // E(u) = E₀ + 2λ t² u + c u² through the trial
                            // at u = 1: its minimum, between a tenth and a
                            // half.
                            _ => t *= shortened(rise, 2.0 * lambda * t * t).sqrt(),
                        }
                    }
                    // The lowest trial's orbitals, if the last was not it.
                    if let Some((best, _)) = lower.filter(|&(best, _)| best != last) {
                        let gpu = held.gpu(GPU0);
                        g.rotate_along(
                            gpu,
                            (n, n_beta),
                            (best, &f.vectors),
                            &lp.f_star,
                            [&mut lp.t1, &mut lp.t2],
                            &mut lp.work,
                            &mut *lp.c,
                        )?;
                        closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
                    }
                    match lower {
                        Some((_, energy)) => {
                            // GDM from the rotated orbitals: an energy
                            // descent, which cannot climb back to the
                            // saddle point it left, as DIIS can.
                            log::info!(
                                "scf: follow {}: E = {energy:.12}, {:.3e} Eh under the saddle \
                                 point's; GDM from here",
                                out.follows + 1,
                                e0 - energy
                            );
                            taken = Some((lambda, e0));
                            resumed = Some((turn, (tenants, m)));
                            last_energy = energy;
                        }
                        None => {
                            // No lower energy along x: the converged
                            // orbitals back, and the loop converges again
                            // from them to publish.
                            log::info!(
                                "scf: [scf] follow_instability: no energy under {e0:.12} along \
                                 the eigenvector in {MAX_BACKTRACKS} trials; the follows end"
                            );
                            follower = None;
                            gdm = Some((tenants, m));
                            let gpu = held.gpu(GPU0);
                            gpu.stream().copy_device(&mut *lp.c, &lp.f_star)?;
                            closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
                            last_energy = e0;
                        }
                    }
                    // The loop resumes from C, the DIIS ring and GDM's
                    // history reset.
                    diis = Diis::new(cap);
                    (cols, pass, from_factor, since) = (n_alpha, after_roothaan, false, iteration);
                    continue;
                }
                if let Some(lambda) = lambda {
                    log::info!(
                        "scf: stable: the orbital Hessian's lowest eigenvalue {lambda:.6e} is \
                         above -{tolerance:.1e}"
                    );
                }
            }
            let _publish = scope!("publish");
            let published = ([h_c, h_epsilon, h_d], h_open_info);
            publish(held, &mut lp, &turn, scratch, published, h_info, hosts)?;
            out.converged = true;
            out.jk_passes = passes.get();
            return Ok(());
        }
    }

    /// A load, in place of the loop (`docs/step_files.md`, "Loading"): C
    /// and ε, read by the caller, staged into their pinned tenants and
    /// uploaded to gpu0; D rebuilt there from C by the loop's routine; then
    /// D read on the host, after the step's last enqueue, every copy
    /// joined, one wait, into `d_host`. An open shell's Fock matrix is the
    /// caller's to upload.
    ///
    /// # Errors
    /// An enqueue's or the read's failure.
    pub fn load(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        [c, epsilon]: [&[f64]; 2],
        d_host: &mut [f64],
    ) -> Status {
        let Loop {
            tenants: mut lp,
            host,
            dims: (n, n_alpha, n_beta),
            ..
        } = self;
        let mut h_c = scratch.pinned(GPU0, host.h_c);
        let mut h_epsilon = scratch.pinned(GPU0, host.h_epsilon);
        h_c.copy_from_slice(c);
        h_epsilon.copy_from_slice(epsilon);
        // C's copy is dropped: its host end is a tenant of the lease, and D's
        // product after it is on the same stream.
        drop(gpu.stream().upload(&mut *lp.c, h_c)?);
        match lp.open.as_mut() {
            Some(o) => spin_densities(gpu, n, (n_alpha, n_beta), &*lp.c, o, &mut *lp.d),
            None => closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d),
        }?;
        let on = gpu.stream();
        let read = on
            .upload(&mut *lp.epsilon, h_epsilon)?
            .join(on.download(scratch.pinned(GPU0, host.h_d), &*lp.d)?)?;
        d_host.copy_from_slice(&read_loaded(read)?.1);
        Ok(())
    }
}

/// The loop's buffers on gpu0: the matrices it reads, C, ε and D it
/// leaves, and its tenants of the step's scratch.
pub(crate) struct Tenants<'a> {
    pub(crate) s: &'a DeviceBuf<f64>,
    pub(crate) h: &'a DeviceBuf<f64>,
    pub(crate) x: &'a DeviceBuf<f64>,
    pub(crate) c: &'a mut DeviceBuf<f64>,
    pub(crate) epsilon: &'a mut DeviceBuf<f64>,
    pub(crate) d: &'a mut DeviceBuf<f64>,
    /// An open shell's published Fock matrix.
    pub(crate) fock: Option<&'a mut DeviceBuf<f64>>,
    pub(crate) j: DeviceScratch<'a, f64>,
    pub(crate) k: DeviceScratch<'a, f64>,
    pub(crate) f: DeviceScratch<'a, f64>,
    pub(crate) f_star: DeviceScratch<'a, f64>,
    pub(crate) f_ortho: DeviceScratch<'a, f64>,
    pub(crate) error: DeviceScratch<'a, f64>,
    pub(crate) t1: DeviceScratch<'a, f64>,
    pub(crate) t2: DeviceScratch<'a, f64>,
    pub(crate) scalars: DeviceScratch<'a, f64>,
    pub(crate) diis: DiisRing<'a>,
    pub(crate) work: DeviceScratch<'a, f64>,
    pub(crate) info: DeviceScratch<'a, i32>,
    pub(crate) open: Option<Open<'a>>,
    /// With GDM, its tenants.
    pub(crate) gdm: Option<GdmTenants<'a>>,
}

/// The guess's factor (the crate doc's "K from a factor"): gpu0's
/// eigensolve of the `guess`, its eigenvalues and flag read on the host
/// through `h_w` and `h_info`, which decide the rank, and the factor into
/// C. The rank, and `h_info` handed back.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve or a guess with no positive eigenvalue.
fn factor_guess<'p>(
    lp: &mut Tenants<'_>,
    held: &mut Held<'_>,
    guess: &DeviceBuf<f64>,
    h_w: PinnedScratch<'_, f64>,
    h_info: PinnedScratch<'p, i32>,
    n: usize,
) -> Result<(usize, PinnedScratch<'p, i32>)> {
    let gpu = held.gpu(GPU0);
    lp.guess_eigen(gpu, n, guess)?;
    let on = gpu.stream();
    let (read_w, read_info) = (
        on.download(h_w, &*lp.epsilon)?,
        on.download(h_info, &lp.info)?,
    );
    let (h_w, h_info) = turn_read!(read_w.join(read_info)?)?;
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: the guess's syevd: info = {}",
            h_info[0]
        )));
    }
    // Ascending, so the kept eigenvalues are the last `rank`.
    let floor = GUESS_FLOOR * h_w.last().copied().unwrap_or(0.0).max(0.0);
    let rank = h_w.iter().filter(|&&w| w > floor).count();
    if rank == 0 {
        return Err(Error::numerical(
            "scf: the guess density has no positive eigenvalue",
        ));
    }
    let dropped: f64 = h_w[..n - rank].iter().map(|w| w.abs()).sum();
    log::info!(
        "scf: the guess's factor: rank {rank} of {n}, the dropped eigenvalues' |w| \
         summing to {dropped:.1e}"
    );
    lp.guess_factor(held.gpu(GPU0), n, rank, floor)?;
    Ok((rank, h_info))
}

/// An open shell's spin densities of the first build: the guess's split
/// evenly when the first pass is the guess's factor (`fresh`), or the
/// carried orbitals' at `occ`, `(n_alpha, n_beta)`; nothing for a closed
/// shell.
///
/// # Errors
/// An enqueue's failure.
fn first_spin_densities(
    lp: &mut Tenants<'_>,
    held: &mut Held<'_>,
    fresh: bool,
    n: usize,
    occ: (usize, usize),
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "layout's refusal of an n² past the i32"
    )]
    let ni = n as i32;
    let gpu = held.gpu(GPU0);
    let Some(o) = lp.open.as_mut() else {
        return Ok(());
    };
    if fresh {
        // The guess's D, copied into the carried density.
        gpu.geam(
            OP_N, OP_N, ni, ni, 0.5, &*lp.d, ni, 0.0, &*lp.d, ni, &mut o.da, ni,
        )?;
        gpu.stream().copy_device(&mut o.db, &o.da)
    } else {
        spin_densities(gpu, n, occ, &*lp.c, o, &mut *lp.d)
    }
}

/// A turn's J/K call by the manager, into gpu0's J and K tenants the
/// two-electron part of each Fock matrix, each formed on every GPU before
/// the fragments cross, so one matrix is reduced a Fock matrix: a closed
/// shell's `J - K/2` of C's first `cols` columns into J's tenant; an open
/// shell's `Fa - H` into J's tenant and `Fb - H` into K's, but after
/// [`Pass::Spinless`], whose two are one, in J's alone ([`Pass`] has
/// each), at `(n, n_alpha, n_beta)`. An fp32 pass with `fp32` ("Mixed
/// precision"). The pass is `jk`'s, the caller's manager.
///
/// # Errors
/// The manager's failure.
fn jk_pass<F>(
    jk: &mut F,
    held: &mut Held<'_>,
    lp: &mut Tenants<'_>,
    (n, n_alpha, n_beta): (usize, usize, usize),
    (pass, cols, fp32): (Pass, usize, bool),
) -> Status
where
    F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
{
    let n2 = n * n;
    let open = n_alpha > n_beta;
    // Each sum's weights on each density's J and K: an open shell's spin
    // Fock matrices, each density a factor of `D = 2 C Cᵀ` and so twice
    // its spin's.
    let weights: &[(&[f64], &[f64])] = match pass {
        _ if !open => &[(&[1.0], &[-0.5])],
        Pass::Spinless => &[(&[1.0], &[-0.5])],
        Pass::Alpha => &[(&[0.5], &[-0.5]), (&[0.5], &[0.0])],
        Pass::Both => &[(&[0.5, 0.5], &[-0.5, 0.0]), (&[0.5, 0.5], &[0.0, -0.5])],
    };
    let densities = if open && pass == Pass::Both { 2 } else { 1 };
    let c = &*lp.c;
    // An open shell's two factors, its alpha's and its beta's, or one.
    let first = if densities == 2 { n_alpha } else { cols };
    let d = [
        Density::Occupied(part(c, 0, n * first), first),
        Density::Occupied(part(c, 0, n * n_beta), n_beta),
    ];
    let into = [part_mut(&mut lp.j, 0, n2), part_mut(&mut lp.k, 0, n2)];
    let mut sums: Vec<JkSum<'_, '_>> = weights
        .iter()
        .zip(into)
        .map(|(&(j, k), into)| JkSum { j, k, into })
        .collect();
    let d = &d[..densities];
    jk(held, (d, fp32), &mut sums)
}

/// The turn's read, after its last enqueue: gpu0's E and `‖e‖²`, the
/// DIIS solve's flag and the eigensolve's into the pinned tenants `h`, in
/// that order, the three copies joined: one wait. The tenants, handed
/// back.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve at `iteration`.
fn read_turn<'p>(
    held: &mut Held<'_>,
    lp: &Tenants<'_>,
    h: (
        PinnedScratch<'p, f64>,
        PinnedScratch<'p, i32>,
        PinnedScratch<'p, i32>,
    ),
    iteration: usize,
) -> Result<(
    PinnedScratch<'p, f64>,
    PinnedScratch<'p, i32>,
    PinnedScratch<'p, i32>,
)> {
    let (h_scalars, h_singular, h_info) = h;
    let on = held.gpu(GPU0).stream();
    let (read_scalars, read_singular, read_info) = (
        on.download(h_scalars, &lp.scalars)?,
        on.download(h_singular, &lp.diis.singular)?,
        on.download(h_info, &lp.info)?,
    );
    let ((h_scalars, h_singular), h_info) =
        turn_read!(read_scalars.join(read_singular)?.join(read_info)?)?;
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: syevd at iteration {iteration}: info = {}",
            h_info[0]
        )));
    }
    Ok((h_scalars, h_singular, h_info))
}

/// The converged turn's last work ([`Tenants::publish`]), then its read on
/// the host, after the step's last enqueue: the solver flags with the
/// orbitals they vouch for, every copy joined, one wait, into the pinned
/// tenants `published`, C's, ε's and D's and the open block's flag's; C,
/// ε and D into `hosts`, in that order.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve.
fn publish(
    held: &mut Held<'_>,
    lp: &mut Tenants<'_>,
    turn: &Turn,
    scratch: &Lease<'_>,
    published: ([Span<f64>; 3], Span<i32>),
    h_info: PinnedScratch<'_, i32>,
    hosts: [&mut [f64]; 3],
) -> Status {
    let gpu = held.gpu(GPU0);
    lp.publish(gpu, turn)?;
    let r0 = &*lp;
    let ([c, epsilon, d], open_info) = published;
    let on = gpu.stream();
    let (h_c, h_epsilon, h_d) = (
        on.download(scratch.pinned(GPU0, c), &*r0.c)?,
        on.download(scratch.pinned(GPU0, epsilon), &*r0.epsilon)?,
        on.download(scratch.pinned(GPU0, d), &*r0.d)?,
    );
    let read_info = on.download(h_info, &r0.info)?;
    let read_open = match r0.open.as_ref() {
        Some(o) => Some(on.download(scratch.pinned(GPU0, open_info), &o.info)?),
        None => None,
    };
    // The solver's flag, with the orbitals it vouches for, read
    // on the host after the step's last enqueue. Every copy
    // joined: one wait.
    let read = read_info.join(h_c)?.join(h_epsilon)?.join(h_d)?;
    let ((((h_info, h_c), h_epsilon), h_d), h_open) = match read_open {
        Some(r) => {
            let (read, open) = solver_flag!(read.join(r)?)?;
            (read, Some(open))
        }
        None => (solver_flag!(read)?, None),
    };
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: the converged F's syevd: info = {}",
            h_info[0]
        )));
    }
    if let Some(h_open) = h_open.filter(|h| h[0] != 0) {
        return Err(Error::numerical(format!(
            "scf: the open block's syevd: info = {}",
            h_open[0]
        )));
    }
    let [c, epsilon, d] = hosts;
    c.copy_from_slice(&h_c);
    epsilon.copy_from_slice(&h_epsilon);
    d.copy_from_slice(&h_d);
    Ok(())
}

/// A load's one wait, after the step's last enqueue: its copies' joined
/// `Pending` synced; the host ends.
///
/// # Errors
/// The sync's failure.
fn read_loaded<H>(read: Pending<'_, H, false>) -> Result<H> {
    #[expect(
        clippy::disallowed_methods,
        reason = "a loaded SCF reads its rebuilt D on the host after the step's last enqueue (docs/gpu_layer.md, \"The runtime\")"
    )]
    let host = read.sync();
    host
}

/// A follow's largest rotation, radians: the line search doubles a step
/// that lowered the energy while it stays at or under it. At π/2 along x
/// the occupied orbital it moves is the virtual one, and past it the
/// rotation turns back.
const MAX_FOLLOW_ROTATION: f64 = std::f64::consts::FRAC_PI_2;

/// TRAH's trust radius after an accepted trial `step` from `radius`
/// whose energy changed by `change`: [`updated`] by the ratio to the
/// model's `4 q` (the energy's model is `E_ref + 4 q(κ)`), unless the
/// model's change is within `noise`, the pass's rounding of the energy
/// ([`rise_bar`]), where the radius stays. There the actual change is
/// that rounding and the ratio says nothing of the model: read anyway, a
/// ratio of −0.000 took water's radius in cc-pVDZ from 1 to 6.5e-9 at
/// `|e|` 5e-9, and the next step was the radius's (as the
/// CASSCF's was).
fn radius_after(radius: f64, step: &Scaled, change: f64, noise: f64) -> f64 {
    let model = 4.0 * step.predicted;
    if model.abs() > noise {
        updated(radius, step, change / model)
    } else {
        radius
    }
}

/// `jk`, each call counted into `passes`.
fn counted<'c, F>(
    mut jk: F,
    passes: &'c Cell<usize>,
) -> impl FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status + 'c
where
    F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status + 'c,
{
    move |held, d, sums| {
        passes.set(passes.get() + 1);
        jk(held, d, sums)
    }
}

/// The loop's failure at `[scf] max_iterations`: its last `change` in
/// the energy and residual `norm`, against the tolerances.
fn not_converged(options: &Options, iteration: usize, change: f64, norm: f64) -> Error {
    Error::max_iterations_exceeded(format!(
        "scf: not converged in {iteration} iterations (|dE| = {:.3e} against \
         {:.1e}, |e| = {norm:.3e} against {:.1e})",
        change.abs(),
        options.energy_tolerance,
        options.commutator_tolerance
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The check of `docs/rules/core.md`'s TRAH row's radius: a
    /// trial whose model change is within the energy's rounding leaves
    /// the radius, whatever its actual change; past it the ratio moves
    /// the radius as [`updated`] does. Water's numbers from a traced
    /// run: at E −76 in 24 AOs the rounding is 4.1e-13.
    #[test]
    fn a_trial_within_the_energys_rounding_leaves_the_radius() {
        let noise = rise_bar(24, -76.026_751_140_543);
        let tiny = Scaled {
            t: 1.0,
            length: 9.288e-9,
            predicted: -1.914e-16 / 4.0,
        };
        for change in [0.0, 7.105e-14, -1.137e-13] {
            assert_eq!(radius_after(1.0, &tiny, change, noise), 1.0, "{change}");
        }
        let large = Scaled {
            t: 1.0,
            length: 1e-3,
            predicted: -1e-6 / 4.0,
        };
        assert_eq!(
            radius_after(0.5, &large, 1e-7, noise),
            updated(0.5, &large, -0.1)
        );
        assert_eq!(
            radius_after(0.5, &large, -1e-6, noise),
            updated(0.5, &large, 1.0)
        );
        assert!(
            radius_after(0.5, &large, 1e-7, noise) < 0.5,
            "a poor ratio shrinks it"
        );
    }
}
