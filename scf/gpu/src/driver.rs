//! The loop's driver: the [`Loop`] carved from the step's scratch, its
//! turns and their host decisions ([`Loop::run`]), and a load's rebuild in
//! place of them ([`Loop::load`]).
//!
//! A run's state between its phases is one struct, `Run`, and the phases
//! are its methods in the order [`Loop::run`] takes them: the start and
//! the descents' tenants, the turns to a converged one (DIIS's in
//! `diis_phase`, then TRAH's in `trah_phase` or GDM's here), the follow
//! (`follow`) and the publication.

mod decisions;
mod diis_phase;
mod follow;
mod passes;
mod tenants;
mod trah_phase;

use std::cell::Cell;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, Lease, PinnedScratch, Span};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Density, JkSum};
use fb_orbital_opt::follow::{FollowSpans, Follower, MAX_FOLLOWS};
use fb_orbital_opt::gdm::{Decision, GdmHost, GdmTenants, Minimiser};
use fb_orbital_opt::trah::{Trah, TrahSpans};
use fb_recipes::diis::Diis;

use self::decisions::not_converged;
use self::passes::{
    JkCall, PublishedSpans, counted, factor_guess, first_spin_densities, jk_pass, publish,
};
pub(crate) use self::tenants::Tenants;
use crate::layout::HostEnds;
#[cfg(doc)]
use crate::layout::ScfLayout;
use crate::open::Pass;
use crate::orbital_hessian::{HessianSpans, HessianTenants};
use crate::roothaan::closed_density;
use crate::turn::Turn;
use crate::{GPU0, Options};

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

/// What [`Loop::run`] leaves on the host.
pub struct Results<'a> {
    /// The run's record, kept as it goes.
    pub record: &'a mut Outcome,
    /// The orbitals of F as built, `n²`.
    pub c: &'a mut [f64],
    /// Their energies, `n`.
    pub epsilon: &'a mut [f64],
    /// Their density, `n²`.
    pub d: &'a mut [f64],
}

impl Loop<'_> {
    /// The loop, from `start`, until it converges: each turn's J/K call by
    /// `jk` (the caller's manager: the densities and whether fp32, and the
    /// sums it fills),
    /// the rest of the turn on gpu0, and the turn's read on the host
    /// through `scratch`'s pinned tenants, its energy logged with `e_nuc`
    /// added; with `[scf] algorithm` other than `"diis"`, GDM's or TRAH's
    /// turns from the hand-off on (the crate doc's "`[scf] algorithm`").
    /// Its record is
    /// kept in `to.record` as it goes; once converged, the orbitals of F as
    /// built and their density are on gpu0 and in `to`'s `c`, `epsilon`
    /// and `d`, and an open shell's effective Fock matrix on gpu0.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve, a guess with no positive eigenvalue, GDM's line
    /// search or TRAH's trust region finding no lower energy, or TRAH's
    /// Davidson stagnating; `MaxIterationsExceeded` at `[scf]
    /// max_iterations`.
    pub fn run<F>(
        self,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        start: Start<'_>,
        jk: F,
        e_nuc: f64,
        to: Results<'_>,
    ) -> Status
    where
        F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
    {
        let Loop {
            tenants,
            host,
            gdm_host,
            follow,
            trah,
            dims: (n, n_alpha, n_beta),
            options,
        } = self;
        // Every J/K call, counted.
        let passes = Cell::new(0);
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
        let after_roothaan = if n_beta > 0 { Pass::Both } else { Pass::Alpha };
        let from_factor = matches!(start, Start::Density(_));
        let mut run = Run {
            lp: tenants,
            held,
            jk: counted(jk, &passes),
            passes: &passes,
            n,
            n_alpha,
            n_beta,
            options,
            e_nuc,
            out: to.record,
            h_scalars: Some(scratch.pinned(GPU0, h_scalars)),
            h_info: Some(scratch.pinned(GPU0, h_info)),
            h_singular: Some(scratch.pinned(GPU0, h_singular)),
            cols: n_alpha,
            pass: if from_factor {
                Pass::Spinless
            } else {
                after_roothaan
            },
            after_roothaan,
            from_factor,
            fp32: options.fp32,
            diis: Diis::new(options.diis_history),
            last_energy: 0.0,
            iteration: 0,
            since: 0,
            gdm: None,
            follower: None,
            trah: None,
            taken: None,
            resumed: None,
        };
        run.start(start, scratch, h_w)?;
        // The loop, its turns' stages its children ("The turn, timed by
        // stage", in the crate doc).
        let _loop = scope!("loop");
        run.descents(scratch, gdm_host, follow, trah)?;
        loop {
            let turn = run.converge()?;
            run.record_follow();
            if run.follow(&turn)? {
                continue;
            }
            let published = PublishedSpans {
                c: h_c,
                epsilon: h_epsilon,
                d: h_d,
                open_info: h_open_info,
            };
            return run.publish(&turn, scratch, published, [to.c, to.epsilon, to.d]);
        }
    }
}

/// GDM's tenants on gpu0 and its host side, which move together between
/// the phase that runs in them and their slot.
type Descent<'a, 'r> = (GdmTenants<'a>, Minimiser<'r>);

/// One run's state on the host between its phases, which are its methods
/// in the order [`Loop::run`] takes them.
///
/// A host end or a descent's tenants that a read or a phase takes by value
/// is a slot here: taken, and put back when the read or the phase returns
/// it. An error leaves a slot empty, and ends the run.
struct Run<'r, 'a, 'h, J> {
    /// The loop's buffers on gpu0.
    lp: Tenants<'a>,
    held: &'r mut Held<'h>,
    /// The caller's manager, each call counted into `passes`.
    jk: J,
    passes: &'r Cell<usize>,
    /// The AOs.
    n: usize,
    n_alpha: usize,
    n_beta: usize,
    options: Options,
    e_nuc: f64,
    out: &'r mut Outcome,
    /// The turn's host ends, gpu0's, carved once and handed from
    /// `Pending` to `Pending`.
    h_scalars: Option<PinnedScratch<'r, f64>>,
    h_info: Option<PinnedScratch<'r, i32>>,
    h_singular: Option<PinnedScratch<'r, i32>>,
    /// The columns of C the next pass is given: the occupied
    /// orbitals of D after any Roothaan step, so on a replay from
    /// the start, and the guess's factor's rank on a fresh run's first.
    /// An open shell's are its alpha factor's, its beta factor their
    /// first `n_beta`; a closed shell's `n_alpha` is `n_beta`.
    cols: usize,
    /// What the next pass forms.
    pass: Pass,
    /// What a pass after a Roothaan step forms.
    after_roothaan: Pass,
    /// Whether the run's first pass is the guess's factor's.
    from_factor: bool,
    /// Mixed precision: fp32 passes until the residual is under the
    /// bar, then fp64 to convergence.
    fp32: bool,
    diis: Diis,
    last_energy: f64,
    iteration: usize,
    /// The descent's first iteration: the run's, or the last follow's.
    since: usize,
    /// GDM's tenants and host side, made once a run: the rotation's
    /// constants uploaded, its flags zeroed. Under `[scf] algorithm`
    /// other than `"diis"` the minimisation runs in them; with `[scf]
    /// follow_instability` the follow rotates by them. Taken by the
    /// phase that runs in them, DIIS's hand-off or a follow, and put
    /// back when it converges.
    gdm: Option<Descent<'a, 'r>>,
    /// `[scf] follow_instability`: its tenants and its product's, until
    /// the follows end.
    follower: Option<(Follower<'r>, HessianTenants<'r>)>,
    /// With TRAH, its tenants and its product's.
    trah: Option<(Trah<'r>, HessianTenants<'r>)>,
    /// A follow taken, its eigenvalue and the energy it was taken from,
    /// until the loop converges after it.
    taken: Option<(f64, f64)>,
    /// After a follow, the converged turn it left from and GDM's: the
    /// descent resumes by GDM from the rotated orbitals, with no DIIS
    /// turn.
    resumed: Option<(Turn, Descent<'a, 'r>)>,
}

/// A host end out of its slot, for a read that takes it by value.
///
/// # Panics
/// If the slot is empty: an earlier read failed, which ended the run.
fn home<T>(slot: &mut Option<T>) -> T {
    slot.take()
        .expect("the host end is home: no earlier read failed")
}

impl<'r, 'a, J> Run<'r, 'a, '_, J>
where
    J: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
{
    /// A fresh loop in the same buffers: the first pass's orbitals from
    /// `start`, the guess's eigenvalues read through `h_w` of `scratch`,
    /// and an open shell's first spin densities.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve or a guess with no positive eigenvalue.
    fn start(&mut self, start: Start<'_>, scratch: &Lease<'_>, h_w: Span<f64>) -> Status {
        // A fresh loop in the same buffers. The first run starts from the
        // guess and its factor; a replay from the C and D the last run left,
        // and an open shell seeded from orbitals from the guess's C, as a
        // replay (the crate doc's "An open shell").
        match start {
            Start::Orbitals(c) => {
                self.held
                    .gpu(GPU0)
                    .stream()
                    .copy_device(&mut *self.lp.c, c)?;
                self.out.guess_rank = self.n_alpha;
            }
            Start::Density(guess) => {
                let h_w = scratch.pinned(GPU0, h_w);
                let h_info = home(&mut self.h_info);
                let (rank, h_info) =
                    factor_guess(&mut self.lp, self.held, guess, h_w, h_info, self.n)?;
                self.h_info = Some(h_info);
                (self.cols, self.out.guess_rank) = (rank, rank);
            }
            Start::Replay => {}
        }
        let (n, n_alpha, n_beta) = (self.n, self.n_alpha, self.n_beta);
        let fresh = self.from_factor;
        first_spin_densities(&mut self.lp, self.held, fresh, n, n_alpha, n_beta)?;
        self.out.converged = false;
        self.out.fp32_iterations = 0;
        Ok(())
    }

    /// The descents' tenants, made once a run from `scratch`: GDM's with
    /// its host side at `gdm_host`, the follow's and TRAH's with their
    /// products' at `follow` and `trah`; the run's record of them zeroed.
    ///
    /// # Errors
    /// The enqueues' failure.
    fn descents(
        &mut self,
        scratch: &'r Lease<'_>,
        gdm_host: Option<GdmHost>,
        follow: Option<(FollowSpans, HessianSpans)>,
        trah: Option<(TrahSpans, HessianSpans)>,
    ) -> Status {
        let out = &mut *self.out;
        (out.gdm_iterations, out.macro_iterations) = (0, 0);
        out.largest_rise = 0.0;
        (out.follows, out.followed) = (0, [(0.0, 0.0); MAX_FOLLOWS]);
        out.follow_unconverged = false;
        self.gdm = match (self.lp.gdm.take(), gdm_host) {
            (Some(mut g), Some(host)) => {
                let dims = (self.n, self.n_beta);
                let m = Minimiser::new(self.held.gpu(GPU0), &mut g, scratch, host, dims)?;
                Some((g, m))
            }
            _ => None,
        };
        self.follower = follow.map(|(f, p)| (f.carve(scratch), p.carve(scratch)));
        self.trah = trah.map(|(t, p)| (t.carve(scratch), p.carve(scratch)));
        Ok(())
    }

    /// The turns to the next converged one: DIIS's until they converge or
    /// hand off, then TRAH's or GDM's; after a follow, GDM's alone. The
    /// last DIIS turn, which the converged orbitals are published at.
    ///
    /// # Errors
    /// As [`Loop::run`]'s.
    fn converge(&mut self) -> Result<Turn> {
        let (turn, after_follow, (tenants, m)) = if let Some((turn, x)) = self.resumed.take() {
            (turn, true, x)
        } else {
            let (turn, handed) = self.diis_phase()?;
            let Some(x) = handed else {
                return Ok(turn);
            };
            (turn, false, x)
        };
        self.fp32 = false;

        // TRAH to convergence (`fb_orbital_opt::trah`): fp64 passes, at
        // C's occupied columns; after a follow, GDM's descent
        // whatever the algorithm (the crate doc's).
        if self.options.algorithm.trah()
            && !after_follow
            && let Some((mut t, mut p)) = self.trah.take()
        {
            self.trah_phase(&mut t, &mut p, tenants, m)?;
            self.trah = Some((t, p));
            return Ok(turn);
        }

        // GDM to convergence (the module `gdm`): fp64 passes, at C's
        // occupied columns, the line search's trials among the
        // turns, in the tenants the hand-off or the follow brought.
        self.gdm_phase(tenants, m)?;
        Ok(turn)
    }

    /// GDM to convergence in `tenants` and `m`, which go back to their
    /// slot: each turn a J/K call at C's occupied columns, its read and
    /// the line search's decision.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve or the line search finding no lower energy;
    /// `MaxIterationsExceeded` at `[scf] max_iterations`.
    fn gdm_phase(&mut self, mut tenants: GdmTenants<'a>, mut m: Minimiser<'r>) -> Status {
        let (n, n_alpha, n_beta) = (self.n, self.n_alpha, self.n_beta);
        let (lp, options) = (&mut self.lp, self.options);
        let g = &mut tenants;
        m.restart();
        loop {
            m.start(
                self.held.gpu(GPU0),
                g,
                &mut *lp.c,
                &mut lp.work,
                [&mut lp.t1, &mut lp.t2],
            )?;
            closed_density(self.held.gpu(GPU0), n, n_beta, &*lp.c, &mut *lp.d)?;
            let trial = JkCall {
                pass: self.after_roothaan,
                cols: n_alpha,
                fp32: false,
            };
            jk_pass(&mut self.jk, self.held, lp, n, n_alpha, n_beta, trial)?;
            let gpu = self.held.gpu(GPU0);
            lp.fock(gpu, n, self.after_roothaan)?;
            m.after_pass(gpu, g, (&lp.f, &*lp.c), &mut lp.t1, &mut lp.work)?;
            let h_scalars;
            (m, h_scalars) = m.read(gpu, g, (home(&mut self.h_scalars), &lp.scalars))?;
            let energy = h_scalars[0] + self.e_nuc;
            let norm = h_scalars[1].sqrt();
            self.h_scalars = Some(h_scalars);
            // Against the last accepted turn's, or the DIIS phase's
            // last.
            let reference = m.reference();
            let change = energy - reference.unwrap_or(self.last_energy);
            log::info!(
                "scf: iteration {:3}  E = {energy:.12}  dE = {change:+.3e}  \
                         |e| = {norm:.3e}  (GDM)",
                self.iteration
            );
            (self.out.energy, self.out.residual) = (energy, norm);
            self.iteration += 1;
            self.out.iterations = self.iteration;
            self.out.gdm_iterations += 1;
            if change.abs() < options.energy_tolerance && norm < options.commutator_tolerance {
                let rise = reference.map_or(0.0, |_| change);
                self.out.largest_rise = m.largest_rise.max(rise);
                log::info!(
                    "scf: GDM converged: {} turns accepted, {} trials rejected",
                    m.accepted + 1,
                    m.rejected
                );
                self.gdm = Some((tenants, m));
                return Ok(());
            }
            if self.iteration >= options.max_iterations {
                return Err(not_converged(&options, self.iteration, change, norm));
            }
            if m.decide(self.held.gpu(GPU0), g, energy)? == Decision::Rejected {
                log::info!(
                    "scf: iteration {} rejected: its energy rose",
                    self.iteration - 1
                );
            }
            self.out.largest_rise = m.largest_rise;
        }
    }

    /// The converged `turn`'s publication ([`publish`]): C, ε and D
    /// through `scratch`'s pinned tenants at `published` into `hosts`,
    /// and the run's record closed.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    fn publish(
        &mut self,
        turn: &Turn,
        scratch: &Lease<'_>,
        published: PublishedSpans,
        hosts: [&mut [f64]; 3],
    ) -> Status {
        let _publish = scope!("publish");
        let h_info = home(&mut self.h_info);
        publish(
            self.held,
            &mut self.lp,
            turn,
            scratch,
            published,
            h_info,
            hosts,
        )?;
        self.out.converged = true;
        self.out.jk_passes = self.passes.get();
        Ok(())
    }
}
