//! The run harness of `cut` and `cone`: one basis run with spawning
//! ([`run`]), and an average over TBFs sampled from an initial wavepacket's
//! Wigner distribution ([`ensemble`], `note.md` §9).
//!
//! A step moves the basis from `t_n` to `t_{n+1}` and then reads each TBF's
//! coupling `Λ` at `t_{n+1}`; in a coupling region, with
//! [`Refine::coupling`], a step is one substep of its interval and its end
//! a point of the run (#5429). A maximum at `t_n` is known only then, so the
//! loop keeps the basis of every point. On a coupling region's first spawn
//! it goes back to where the region began (or to `t_n` without
//! back-propagation), adds the child there with zero amplitude, and runs on.
//! What it evaluated before going back is kept, by TBF and point, so that
//! the rebuilt basis evaluates only what involves the child ([`run`]).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::basis::{
    self, ANSWERED, Basis, Coupling, Elements, End, Named, Projection, Propagator, Scope,
};
use crate::checkpoint::{self, Field, Reader, Writer};
use crate::electronic::{
    self, Electronic, Lit, Overlaps, Persist, Point, Request, Signs, Surrogate, Want,
};
use crate::field::Pulse;
use crate::gaussian::{Gaussian, Pair};
use crate::grid::Packet;
use crate::initial::Swarm;
use crate::lvc::LvcSurrogate;
use crate::model::{Diabatic, Lvc};
use crate::refine::{self, Floor, Halt, Refine, Rejections, Trigger};
use crate::selection::{self, Selected, Selection};
use crate::spawn::{self, Direction, Spawn, Spawning, Tested};
use crate::trajectory::{self, Flip, Tbf, relabel};

/// The settings of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The coupling form between TBFs on different states.
    pub mode: Coupling,
    /// The criterion's threshold and the child's momentum direction.
    pub spawning: Spawning,
    /// The time step.
    pub dt: f64,
    /// The readout time; the run takes `round(time / dt)` steps from t = 0.
    pub time: f64,
    /// How the pair elements are integrated ([`alone`] builds the basis with
    /// them); under a quadrature a coupling
    /// region lasts while the coupling averaged over the TBF's density
    /// ([`Basis::averaged_strength`]) or its value at the centre is above the threshold.
    pub elements: Elements,
    /// The amplitude step's substeps, at least 1 ([`Basis::with_substeps`];
    /// [`alone`] builds the basis with them); 1 is the midpoint exponential.
    pub substeps: usize,
    /// How each interval of `dt` is refined when a substep is refused
    /// ([`refine`], #5420), and in a coupling region ([`Refine::coupling`],
    /// #5429); `None`, never: every step is taken whole and the first
    /// refused one stops the run.
    pub refine: Option<Refine>,
    /// How the basis is selected at a point where no coupling region is
    /// open ([`selection`], #5424); `None`, never.
    pub selection: Option<Selection>,
    /// How a step advances the amplitudes ([`Basis::with_propagator`];
    /// [`alone`] builds the basis with it).
    pub propagator: Propagator,
    /// When a TBF that carries and couples to nothing leaves the basis
    /// (#6830); `None`, never.
    pub prune: Option<Prune>,
    /// Whether a TBF whose state exchanges whole with another within a step
    /// goes on as one on that state (#6833, [`Basis::with_flip`]; [`alone`]
    /// builds the basis with it) or the step is refused.
    pub flip: Flip,
    /// A light pulse and its polarisation, one number per component of the
    /// backend's dipoles ([`Point::dipoles`]; 0 where it has none), from the
    /// run's t = 0; `None`, no field. `H` gains `−Σ_c μ^c_IJ ε_c(t)`, on one
    /// state too, and with [`Spawning::potential_threshold`] a TBF makes one
    /// child per state by it ([`run`]). No force: the dipole's gradient is left
    /// out. [`alone`] builds the basis under it.
    pub field: Option<(Pulse, [f64; 3])>,
    /// The most the norm `c†Sc` may change by over one step, or over one
    /// substep under [`Settings::refine`], either way (#7068); `None`, any
    /// change. Past it the step is refused: retaken finer
    /// ([`Trigger::Norm`]), or without a refinement [`Error::NormStep`]. Under
    /// [`Propagator::Orthonormal`], which keeps the norm of what it carries, the
    /// bound is on what the step projected out ([`Projection::norm`]).
    pub norm_step: Option<f64>,
    /// The most the norm may have drifted by from the run's start, either way,
    /// at any step's end, what was [`Outcome::pruned`] counted with it
    /// ([`Outcome::norm_drift`]); `None`, any drift. At the first point past it
    /// the run ends with [`Error::NormRun`]. Under
    /// [`Propagator::Orthonormal`] the bound is on what the steps projected out
    /// in all ([`Outcome::norm_bound`]). A point counts when the run reaches it,
    /// as a refused step does, though a rebuild might have gone back past it.
    pub norm_run: Option<f64>,
}

/// The rule that removes a dead TBF (#6830): one whose Mulliken population
/// `Re(c_i* (S c)_i)`, not divided by the norm, has stayed under `population`
/// in magnitude (in mode [`Coupling::Crude`] it can be negative), and whose
/// `|S^χ|` with every other TBF, whatever their states, under
/// [`basis::CENTROID_SCREEN`], for more than `time` without a break. It is
/// read at every point of the run and acted on at the grid's. A TBF in a
/// coupling region stays until it is out, and none leaves where a rebuild may
/// still go back (a region whose first child is not made yet) or where a child
/// has just joined; the last TBF never leaves. The norm that goes is not
/// divided back in: [`Outcome::pruned`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prune {
    /// The Mulliken population under which a TBF carries nothing.
    pub population: f64,
    /// How long it must have been dead, a.u.
    pub time: f64,
}

impl Default for Prune {
    fn default() -> Self {
        Prune {
            population: 1e-3,
            time: 200.0,
        }
    }
}

/// The TBFs that [`Settings::prune`] removed at one point.
#[derive(Clone, Debug, PartialEq)]
pub struct Removed {
    /// The time.
    pub time: f64,
    /// The TBFs kept, by their indices in the basis before, ascending: the
    /// k-th is TBF k of the basis after.
    pub kept: Vec<usize>,
    /// The TBFs removed, likewise.
    pub dropped: Vec<usize>,
    /// What the norm `c†Sc` fell by.
    pub norm: f64,
}

/// Why a run stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// An initial TBF could not be placed.
    Start(trajectory::Error),
    /// The basis refused the step from `time`.
    Basis { time: f64, error: basis::Error },
    /// A child could not be placed at `time`.
    Spawn { time: f64, error: trajectory::Error },
    /// A child made at `time` could not be propagated back.
    Back { time: f64, error: trajectory::Error },
    /// A checkpoint or an output file could not be written, or no
    /// checkpoint could be read ([`start`], [`resume`]).
    Checkpoint(checkpoint::Error),
    /// A substep at [`Settings::refine`]'s floor was refused, in a step or
    /// a back-propagation.
    Floor(Floor),
    /// A child was asked for on a potential ([`Spawning::potential_threshold`])
    /// with its momentum changed along this, not [`Direction::Momentum`]: the
    /// two states have no coupling vector.
    Direction(Direction),
    /// The step from `time` changed the norm by `change`, over
    /// [`Settings::norm_step`], with no [`Settings::refine`] to retake it.
    NormStep { time: f64, change: f64, bound: f64 },
    /// At `time` the norm, `norm` there, had `drift`ed past
    /// [`Settings::norm_run`].
    NormRun {
        time: f64,
        norm: f64,
        drift: f64,
        bound: f64,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Start(e) => write!(f, "initial TBF: {e}"),
            Error::Basis { time, error } => write!(f, "step from t = {time}: {error}"),
            Error::Spawn { time, error } => write!(f, "spawn at t = {time}: {error}"),
            Error::Back { time, error } => {
                write!(f, "back-propagation of the child of t = {time}: {error}")
            }
            Error::Checkpoint(e) => write!(f, "checkpoint: {e}"),
            Error::Floor(e) => write!(f, "{e}"),
            Error::Direction(d) => write!(
                f,
                "a child made by a potential takes the direction Momentum, not {d:?}"
            ),
            Error::NormStep {
                time,
                change,
                bound,
            } => write!(
                f,
                "step from t = {time}: the norm changed by {change:e}, over the step's bound {bound:e}"
            ),
            Error::NormRun {
                time,
                norm,
                drift,
                bound,
            } => write!(
                f,
                "at t = {time} the norm is {norm}: it has drifted by {drift:e}, over the run's bound {bound:e}"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// What one run left.
#[derive(Clone, Debug)]
pub struct Outcome<C> {
    /// The basis at the readout time.
    pub basis: Basis<C>,
    /// Every child made, in order.
    pub spawns: Vec<Spawn>,
    /// Spawns that made no child: frustrated, overlapped by a TBF already
    /// there (a first child), or capped ([`Spawning::cap`], counted at every
    /// point it refuses).
    pub refusals: Vec<(f64, spawn::Refusal)>,
    /// Repeated spawns refused because a TBF on the state already overlaps
    /// the would-be child ([`spawn::Refusal::Overlapped`]): not listed in
    /// `refusals`, the usual case while the last child is near.
    pub overlapped: usize,
    /// The largest `|c†Sc − c†Sc(0)|` at any step's end, `c†Sc` with what was
    /// [`Outcome::pruned`] before it.
    pub norm_drift: f64,
    /// The integrator's leading-order bound on that drift, summed over the
    /// steps ([`basis::Step::drift_bound`], `note.md` §8): #4960's bar. With
    /// one TBF per state `S = 1`, the step is unitary and the drift is
    /// rounding alone, which #4960 holds to 1e-12. Under
    /// [`Propagator::Orthonormal`] every step is unitary, and the bound is
    /// the norm `projected` out.
    pub norm_bound: f64,
    /// The substeps refused under [`Settings::refine`], by trigger, in the
    /// steps and the back-propagations of the run as it stands (a rebuild
    /// counts again what it retakes).
    pub rejections: Rejections,
    /// Every selection that drew ([`Settings::selection`]), in order.
    pub selections: Vec<Selected>,
    /// Under [`Propagator::Orthonormal`], what each step that left out a
    /// direction under the cut left out, by the time of its end.
    pub projected: Vec<(f64, Projection)>,
    /// What the norm fell by in all at the removals of [`Settings::prune`]:
    /// the removed TBFs' Mulliken populations, and what little they still
    /// overlapped the rest by, so that the norm with it is the run's own.
    pub pruned: f64,
    /// Those removals, in order.
    pub removals: Vec<Removed>,
}

/// The norm's drift and its bound so far, the last step's `M_n`, the
/// overlapped repeated spawns and the refused substeps so far.
#[derive(Clone, Debug, Default)]
struct Track {
    drift: f64,
    bound: f64,
    previous: Option<basis::Matrix>,
    overlapped: usize,
    rejections: Rejections,
    /// The projections of the interval being taken, moved to
    /// [`State::projected`] once it is accepted: empty at every point.
    projected: Vec<(f64, Projection)>,
    /// [`Outcome::pruned`] so far.
    pruned: f64,
    /// Under [`Settings::prune`], per TBF, the point since which it has been
    /// dead without a break; a child's comes with the point after its join.
    dead: Vec<Option<Tick>>,
}

impl<C: Clone> Outcome<C> {
    /// The population of each of `states` states at the readout, divided by the norm.
    pub fn populations(&self, states: usize) -> Vec<f64> {
        let norm = self.basis.norm();
        self.basis
            .populations(states)
            .iter()
            .map(|p| p / norm)
            .collect()
    }
}

/// The pairs `(I, J)`, J ≠ I, whose `d_IJ` a TBF on `state` stores: every
/// other state in mode [`Coupling::Vector`], whose criterion reads them, and
/// in mode [`Coupling::Crude`], whose elements do too; none
/// in mode [`Coupling::Overlap`], which asks for no coupling vector.
pub fn couplings(state: usize, states: usize, mode: Coupling) -> Vec<(usize, usize)> {
    match mode {
        Coupling::Vector | Coupling::Crude => (0..states)
            .filter(|&j| j != state)
            .map(|j| (state, j))
            .collect(),
        Coupling::Overlap => vec![],
    }
}

/// Those of [`couplings`] that `electronic` has a `d_IJ` for: none across two
/// blocks of states ([`Electronic::derivative_coupled`]).
fn stored<E: Electronic>(
    electronic: &E,
    state: usize,
    states: usize,
    mode: Coupling,
) -> Vec<(usize, usize)> {
    let mut pairs = couplings(state, states, mode);
    pairs.retain(|&(i, j)| electronic.derivative_coupled(i, j));
    pairs
}

/// A point of the run: the grid's point `n` (`t = n·dt`), or, within the
/// interval from it, the end of substep `at` of `2^level` (an interval taken
/// in a coupling region, [`Refine::coupling`], #5429), in lowest terms: `at`
/// odd, or `level` and `at` 0 on the grid. Ordered by time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Tick {
    n: usize,
    level: usize,
    at: usize,
}

impl Tick {
    fn grid(n: usize) -> Self {
        Tick { n, level: 0, at: 0 }
    }

    /// The end of substep `sub` of `2^level` of the interval from `n`, so
    /// that `sub + 1 = 2^level` is the grid's next point.
    fn after(n: usize, mut level: usize, sub: usize) -> Self {
        let mut at = sub + 1;
        if at == 1 << level {
            return Tick::grid(n + 1);
        }
        while level > 0 && at.is_multiple_of(2) {
            at /= 2;
            level -= 1;
        }
        Tick { n, level, at }
    }

    fn on_grid(&self) -> bool {
        self.level == 0
    }

    /// The substeps of `2^level` (at least its own) of its interval before it.
    fn sub(&self, level: usize) -> usize {
        self.at << (level - self.level)
    }

    /// `t`, as the run at `dt / 2^level` reaches it: `(n·2^level + at)·(dt/2^level)`,
    /// the same bits as the grid's `n·dt` at `level` 0.
    fn time(&self, dt: f64) -> f64 {
        let count = 1_usize << self.level;
        ((self.n << self.level) + self.at) as f64 * (dt / count as f64)
    }
}

impl Ord for Tick {
    fn cmp(&self, other: &Self) -> Ordering {
        self.n
            .cmp(&other.n)
            .then((self.at << other.level).cmp(&(other.at << self.level)))
    }
}

impl PartialOrd for Tick {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// What a TBF watches of its coupling to one other state: the last three
/// `Λ`, and the point at which the current excursion above the threshold
/// began (`None` below it).
#[derive(Clone, Debug, Default)]
struct Watch {
    values: Vec<f64>,
    entry: Option<Tick>,
}

/// Per TBF, per state (empty towards its own); under a field that makes
/// children, per state again by the field, state J's at `states + J`: its
/// child's [`Key::Spawn`], [`Made`] and [`Regions`] are then no coupling's. The
/// numbers from `2 states` on are no watch's: [`decided`] and [`Made`] use them for
/// the children made beside another, and [`Regions`] those from `3 states` on for
/// the repeated children of a region ([`repeat`]).
type History = Vec<Vec<Watch>>;

/// The watch that is `j` ([`History`]) once two of the `states` have exchanged.
fn relabeled(j: usize, states: usize, pair: (usize, usize)) -> usize {
    j - j % states + relabel(j % states, Some(pair))
}

/// A TBF's watches before its first point.
fn watches(states: usize, settings: &Settings) -> Vec<Watch> {
    let lit = settings.field.is_some() && settings.spawning.potential_threshold.is_some();
    vec![Watch::default(); if lit { 2 * states } else { states }]
}

/// Whether any TBF's coupling to any state is in a region.
fn open(history: &History) -> bool {
    history.iter().flatten().any(|w| w.entry.is_some())
}

/// [`open`] of the electronic couplings alone, which [`Refine::coupling`] reads.
fn coupled(history: &History, states: usize) -> bool {
    (history.iter()).any(|h| h[..states].iter().any(|w| w.entry.is_some()))
}

/// Reads `Λ` at point `k` of every TBF into `history`, mode `Overlap`'s
/// over the step of `step` that ended there, and between two states with no
/// `d_IJ` in `electronic` the potential's ([`spawn::potential_strength`]).
fn record<C: Clone, E: Electronic>(
    electronic: &E,
    history: &mut History,
    basis: &Basis<C>,
    k: Tick,
    settings: &Settings,
    step: f64,
) {
    let averaged = matches!(settings.elements, Elements::Quadrature(_));
    for (index, (h, t)) in history.iter_mut().zip(basis.tbfs()).enumerate() {
        let states = t.point().energies.len();
        for (j, w) in h.iter_mut().enumerate() {
            if j % states == t.state() {
                continue;
            }
            if j >= states {
                record_light(w, basis, t, j - states, k, settings);
                continue;
            }
            let by_potential = !electronic.derivative_coupled(t.state(), j);
            let at_centre = if by_potential {
                spawn::potential_strength(t, j)
            } else {
                spawn::strength(t, j, settings.mode, step)
            };
            if let Some(l) = at_centre {
                w.values.push(l);
                if w.values.len() > 3 {
                    w.values.remove(0);
                }
            }
            // The region: under quadrature, while either the coupling averaged
            // over the TBF's density or the centre's is above the threshold, so
            // that the average starts a region earlier where the density
            // reaches the coupling first, and never removes one the centre sees.
            let gate = match (averaged, basis.averaged_strength(index, j)) {
                (true, Some(a)) => Some(at_centre.map_or(a, |c| c.max(a))),
                _ => at_centre,
            };
            if let Some(l) = gate {
                if l > settings.spawning.threshold_of(by_potential) {
                    w.entry.get_or_insert(k);
                } else {
                    w.entry = None;
                }
            }
        }
    }
}

/// [`record`] of the field between `t`'s state and `state`: the watch reads
/// `|Σ_c μ^c_IJ ε_c|` with the carrier left out, 0 before t = 0, and its region
/// is where that over the gap is above [`Spawning::potential_threshold`].
fn record_light<C: Clone>(
    w: &mut Watch,
    basis: &Basis<C>,
    t: &Tbf<C>,
    state: usize,
    k: Tick,
    settings: &Settings,
) {
    let (point, i) = (t.point(), t.state());
    let light = basis.light.as_ref().expect("a watched field");
    let Some(mu) = light.dipole(point, i, state) else {
        return; // The first step refuses the backend.
    };
    let l = (mu * light.pulse.strength(k.time(settings.dt))).abs();
    if k == Tick::grid(0) {
        w.values.push(0.0);
    }
    w.values.push(l);
    if w.values.len() > 3 {
        w.values.remove(0);
    }
    let gap = (point.energies[i] - point.energies[state]).abs();
    let threshold = settings.spawning.potential_threshold;
    if threshold.is_some_and(|x| l > x * gap) {
        w.entry.get_or_insert(k);
    } else {
        w.entry = None;
    }
}

/// The coupling regions whose first child is made: (parent, state, entry).
type Regions = HashSet<(usize, usize, Tick)>;

/// Whether the region of TBF `i`'s watch `j` that began at `entry` is decided in
/// `first`: it has its first child, or holds the time `i` itself was made beside
/// another ([`Spawning::beside`]), marked by a watch past the last ([`History`]).
fn decided(first: &Regions, (i, j, entry): (usize, usize, Tick), states: usize) -> bool {
    first.contains(&(i, j, entry))
        || (first.iter()).any(|&(k, l, made)| (k, l) == (i, j + 2 * states) && entry <= made)
}

/// The mark in [`Regions`] of the next repeated child of TBF `i`'s region of watch
/// `j` that began at `entry`, under [`Spawning::repeats`]; none once it has `most`.
fn repeat(
    first: &Regions,
    (i, j, entry): (usize, usize, Tick),
    states: usize,
    most: usize,
) -> Option<(usize, usize, Tick)> {
    (0..most)
        .map(|k| (i, j + (3 + k) * states, entry))
        .find(|mark| !first.contains(mark))
}

/// The basis, the watches, the regions and the TBFs' identities at one
/// point, after that point's spawns.
type Snapshot<C> = (Basis<C>, History, Regions, Track, Vec<Id>);

/// A TBF's identity within one run, across its rebuilds: an initial TBF's
/// index, or the number [`Memo::child`] gave a child.
type Id = usize;

/// What a kept evaluation was for; with its place in the scope's calls, the
/// cache's key. A step's keys name the interval from the grid's `point`,
/// the level it is taken at (`2^level` substeps, [`Settings::refine`]) and
/// the substep; a spawn's the run's point, on the grid or a substep's end
/// ([`Tick`]), and the level of the interval it lies within; a
/// back-propagation's the child (whose identity holds both) and the point.
/// The geometry at the start of an interval is the one the levels its
/// predecessors were taken at give: [`Memo::taken`] keeps those, and drops
/// what a retake at another level makes stale (#5564).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Key {
    /// TBF `id`'s substep `sub` at `level` of the interval from `point`.
    Tbf {
        id: Id,
        point: usize,
        level: usize,
        sub: usize,
    },
    /// The centroid of the TBFs `bra` and `ket` (`bra` the lower index) at
    /// the start of substep `at` at `level` of the interval from `point`
    /// (`at = 2^level` its end); the interval's start is `level` 0, `at` 0
    /// at every level, the same evaluation.
    Pair {
        bra: Id,
        ket: Id,
        point: usize,
        level: usize,
        at: usize,
    },
    /// A spawn onto `state` at the parent's point `point`, within an
    /// interval taken at `level` (0 on the grid): the direction's
    /// evaluation and the child's start.
    Spawn {
        parent: Id,
        state: usize,
        point: Tick,
        level: usize,
    },
    /// A first child's back-propagation from its spawn at `point`.
    Back { child: Id, point: Tick },
    /// The overlap of the TBF `bra` with a first child at a `point` within its
    /// back-propagation ([`Tested::Path`]).
    Path { bra: Id, child: Id, point: Tick },
}

impl Key {
    /// Whether a rebuild to `frontier` or later can ask for it again.
    fn reached_from(&self, frontier: Tick) -> bool {
        match *self {
            Key::Tbf { point, .. } | Key::Pair { point, .. } => point >= frontier.n,
            Key::Spawn { point, .. } | Key::Back { point, .. } | Key::Path { point, .. } => {
                point >= frontier
            }
        }
    }

    /// Whether it is a pair's at the end of the interval that ends at `n`.
    fn ends_at(&self, n: usize) -> bool {
        matches!(*self, Key::Pair { point, level, at, .. } if point + 1 == n && at == 1 << level)
    }

    /// Whether its geometry is reached through the end of the interval from `n`.
    fn after(&self, n: usize) -> bool {
        match *self {
            Key::Tbf { point, .. } | Key::Pair { point, .. } => point > n,
            Key::Spawn { point, .. } | Key::Back { point, .. } | Key::Path { point, .. } => {
                point >= Tick::grid(n + 1)
            }
        }
    }
}

/// A child's identity's key: (parent, state, point made with its
/// interval's level as in [`Key::Spawn`], point joined).
type Made = (Id, usize, (Tick, usize), Tick);

/// The kept evaluations by key, each with the geometry it was made at.
type Store<C> = HashMap<(Key, usize), (Vec<f64>, Point, C)>;

/// [`Overlaps::between`] of the backend `E`.
type Between<E> = fn(
    &mut E,
    &<E as Electronic>::Carried,
    &<E as Electronic>::Carried,
) -> Result<Vec<Vec<f64>>, electronic::Error>;

/// The kept overlaps of two TBFs' points, by [`Memo::ends`]' key.
type Held = HashMap<Key, Vec<Vec<f64>>>;

/// The run's cache around its backend: each evaluation made in a named
/// scope is kept under its [`Key`] and its place among the scope's calls,
/// and the same call again is answered from it (`keep` off: never kept, the
/// uncached run the tests compare against). A call in no scope (a
/// quadrature's nodes) is passed through. The overlaps of mode
/// [`Coupling::Crude`] are kept too, by the pair and its point.
struct Memo<'a, E: Electronic> {
    inner: &'a mut E,
    /// The backend's overlaps, where its caller knows it has them.
    between: Option<Between<E>>,
    keep: bool,
    /// The identity of each TBF of the current basis, by index.
    ids: Vec<Id>,
    /// The interval the basis's next step is in, its level and substep.
    point: usize,
    level: usize,
    sub: usize,
    key: Option<Key>,
    calls: usize,
    kept: Store<E::Carried>,
    held: Held,
    /// The calls the backend refused as not converged, with the geometry
    /// and its iterations: a refusal is kept too, so that a rebuild repeats
    /// none.
    refused: HashMap<(Key, usize), (Vec<f64>, usize)>,
    /// The last `S` a would-be child was projected on, with its inverse.
    inverse: Option<basis::Inverse>,
    /// Each child's identity by [`Made`].
    children: HashMap<Made, Id>,
    /// The level each interval from the frontier on was last taken at, the
    /// kept evaluations past it made after it ([`Memo::taken`]).
    levels: HashMap<usize, usize>,
    next: Id,
}

impl<'a, E: Electronic> Memo<'a, E> {
    fn new(inner: &'a mut E, between: Option<Between<E>>, tbfs: usize, keep: bool) -> Self {
        Memo {
            inner,
            between,
            keep,
            ids: (0..tbfs).collect(),
            point: 0,
            level: 0,
            sub: 0,
            key: None,
            calls: 0,
            kept: HashMap::new(),
            held: HashMap::new(),
            refused: HashMap::new(),
            inverse: None,
            children: HashMap::new(),
            levels: HashMap::new(),
            next: tbfs,
        }
    }

    /// The evaluations that follow are `key`'s, until `None`.
    fn scope(&mut self, key: Option<Key>) {
        self.key = key;
        self.calls = 0;
    }

    /// The identity of `parent`'s child on `state` made at `made` (within
    /// an interval taken at `level`) and joined at `joined`.
    fn child(&mut self, parent: Id, state: usize, made: (Tick, usize), joined: Tick) -> Id {
        let next = &mut self.next;
        *self
            .children
            .entry((parent, state, made, joined))
            .or_insert_with(|| {
                *next += 1;
                *next - 1
            })
    }

    /// The interval from `n` was taken at `level`: if it was last taken at
    /// another, what was kept past its end was made at other geometries,
    /// and is dropped, with the identities of the children made there.
    fn taken(&mut self, n: usize, level: usize) {
        if self.levels.insert(n, level).is_some_and(|l| l != level) {
            self.kept.retain(|(k, _), _| !k.after(n));
            self.held.retain(|k, _| !k.after(n));
            self.refused.retain(|(k, _), _| !k.after(n));
            self.children
                .retain(|&(_, _, (made, _), _), _| made < Tick::grid(n + 1));
            self.levels.retain(|&m, _| m <= n);
        }
    }

    /// Drops what no rebuild to `frontier` or later asks for.
    fn prune(&mut self, frontier: Tick) {
        self.kept.retain(|(k, _), _| k.reached_from(frontier));
        self.refused.retain(|(k, _), _| k.reached_from(frontier));
        // The overlaps at the frontier itself are the end of the interval before.
        self.held
            .retain(|k, _| k.reached_from(frontier) || k.ends_at(frontier.n));
        self.levels.retain(|&n, _| n + 1 >= frontier.n);
    }

    /// The basis is at `point`, within an interval taken at `level` (off the grid).
    fn stand(&mut self, point: Tick, level: usize) {
        (self.point, self.level, self.sub) = if point.on_grid() {
            (point.n, 0, 0)
        } else {
            (point.n, level, point.sub(level))
        };
    }

    /// The key of `scope` in the current basis's next step.
    fn named(&self, scope: Scope) -> Key {
        match scope {
            Scope::Tbf(i) => Key::Tbf {
                id: self.ids[i],
                point: self.point,
                level: self.level,
                sub: self.sub,
            },
            Scope::Pair(i, j, end) => self.pair(i, j, end),
        }
    }

    /// The key of the pair `i < j` of the current basis at one end of its step.
    fn pair(&self, i: usize, j: usize, end: End) -> Key {
        self.pair_of(self.ids[i], self.ids[j], end)
    }

    /// [`Memo::pair`] by the TBFs' identities, the ket's one that need not
    /// have joined yet.
    fn pair_of(&self, bra: Id, ket: Id, end: End) -> Key {
        let at = self.sub + usize::from(end == End::Next);
        Key::Pair {
            bra,
            ket,
            point: self.point,
            level: if at == 0 { 0 } else { self.level },
            at,
        }
    }

    /// `key` with the start of an interval told as the end of the one
    /// before, at the level that was last taken at: the same point, whose
    /// overlap is therefore one call. (A centroid's evaluation at the start
    /// continues another history than the end's and is none.)
    fn ends(&self, key: Key) -> Key {
        match key {
            Key::Pair {
                bra,
                ket,
                point,
                at: 0,
                ..
            } if point > 0 => {
                let level = self.levels[&(point - 1)];
                Key::Pair {
                    bra,
                    ket,
                    point: point - 1,
                    level,
                    at: 1 << level,
                }
            }
            key => key,
        }
    }

    /// The overlap of the points `a` and `b` of the pair `key`, bra first.
    fn overlap(
        &mut self,
        key: Key,
        a: &E::Carried,
        b: &E::Carried,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        let key = self.ends(key);
        if let Some(o) = self.held.get(&key) {
            return Ok(o.clone());
        }
        let between = self.between.expect("a run in mode Crude has the overlaps");
        let o = between(self.inner, a, b)?;
        if self.keep {
            self.held.insert(key, o.clone());
        }
        Ok(o)
    }
}

impl<E: Electronic<Carried: Clone>> Memo<'_, E> {
    /// What was kept at `at`, an evaluation or its refusal.
    fn look(
        &self,
        at: &(Key, usize),
        geometry: &[f64],
    ) -> Option<Result<(Point, E::Carried), electronic::Error>> {
        if let Some((made_at, point, c)) = self.kept.get(at) {
            // INVARIANT: a key names the geometry its evaluation was made
            // at: its interval's start is fixed by the levels kept in
            // `levels`, whose change drops what it reaches (#5564).
            debug_assert_eq!(
                made_at.as_slice(),
                geometry,
                "{at:?} kept at another geometry"
            );
            return Some(Ok((point.clone(), c.clone())));
        }
        let (made_at, iterations) = self.refused.get(at)?;
        // INVARIANT: as a kept evaluation's.
        debug_assert_eq!(
            made_at.as_slice(),
            geometry,
            "{at:?} refused at another geometry"
        );
        Some(Err(electronic::Error::NotConverged {
            iterations: *iterations,
        }))
    }

    /// Keeps what the backend `made` at `at`.
    fn hold(
        &mut self,
        at: (Key, usize),
        geometry: &[f64],
        made: &Result<(Point, E::Carried), electronic::Error>,
    ) {
        if !self.keep {
            return;
        }
        match made {
            Ok((point, c)) => {
                self.kept
                    .insert(at, (geometry.to_vec(), point.clone(), c.clone()));
            }
            Err(electronic::Error::NotConverged { iterations }) => {
                self.refused.insert(at, (geometry.to_vec(), *iterations));
            }
            Err(_) => {}
        }
    }
}

impl<E: Electronic<Carried: Clone>> Named for Memo<'_, E> {
    fn name(&mut self, scope: Option<Scope>) {
        let key = scope.map(|s| self.named(s));
        self.scope(key);
    }

    fn again(&mut self, scope: Scope) {
        self.name(Some(scope));
        self.calls = 1;
    }

    /// The backend is asked for what is not kept, one batch of it, up to the
    /// first refusal kept: what one call after another would ask it.
    fn evaluate_named(
        &mut self,
        asked: &[(Scope, Request<'_, Self::Carried>)],
    ) -> Vec<Result<(Point, Self::Carried), electronic::Error>> {
        let mut known = Vec::with_capacity(asked.len());
        let mut missing = vec![];
        for &(scope, request) in asked {
            let at = (self.named(scope), 0);
            let kept = self.look(&at, request.geometry);
            let refused = matches!(kept, Some(Err(_)));
            if kept.is_none() {
                missing.push(request);
            }
            known.push((at, request.geometry, kept));
            if refused {
                break;
            }
        }
        let mut fresh = if missing.is_empty() {
            vec![]
        } else {
            self.inner.evaluate_batch(&missing)
        }
        .into_iter();
        let mut out = Vec::with_capacity(known.len());
        for (at, geometry, kept) in known {
            let made = kept.unwrap_or_else(|| {
                let made = fresh.next().expect(ANSWERED);
                self.hold(at, geometry, &made);
                made
            });
            let refused = made.is_err();
            out.push(made);
            if refused {
                break;
            }
        }
        out
    }

    fn between(
        &mut self,
        a: &Self::Carried,
        b: &Self::Carried,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        let key = self.key.expect("a pair's overlap is named");
        self.overlap(key, a, b)
    }
}

impl<E: Electronic<Carried: Clone>> Electronic for Memo<'_, E> {
    type Carried = E::Carried;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(Point, Self::Carried), electronic::Error> {
        let Some(key) = self.key else {
            return self.inner.evaluate(geometry, want, carried);
        };
        let at = (key, self.calls);
        self.calls += 1;
        if let Some(made) = self.look(&at, geometry) {
            return made;
        }
        let made = self.inner.evaluate(geometry, want, carried);
        self.hold(at, geometry, &made);
        made
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.inner.derivative_coupled(i, j)
    }
}

/// The TBFs of `basis` on `state`.
fn on<C: Clone>(basis: &Basis<C>, state: usize) -> Vec<&Gaussian> {
    basis
        .tbfs()
        .iter()
        .filter(|o| o.state() == state)
        .map(|o| o.gaussian())
        .collect()
}

/// What [`spawn::OVERLAP_CAP`] is held against, of a would-be child `child`
/// on `state` in the sign `sign`: under `span` its projection onto the whole
/// basis ([`Basis::projection`]), `overlap(k, t)` the overlap of TBF `k`'s
/// state with the child's, asked for only where the screen keeps the pair;
/// else its largest nuclear overlap with a TBF on `state`. `held` is
/// [`Basis::projection`]'s.
fn reach<C: Clone>(
    basis: &Basis<C>,
    (child, state, sign): (&Gaussian, usize, f64),
    span: bool,
    held: &mut Option<basis::Inverse>,
    mut overlap: impl FnMut(usize, &Tbf<C>) -> Result<f64, electronic::Error>,
) -> Result<f64, electronic::Error> {
    if !span {
        return Ok(spawn::nearest(&on(basis, state), child));
    }
    let mut s = vec![];
    for (k, t) in basis.tbfs().iter().enumerate() {
        let chi = Pair::new(t.gaussian(), child).overlap();
        let o = if chi.norm() < basis.screen {
            0.0
        } else {
            overlap(k, t)?
        };
        s.push(t.signs()[t.state()] * o * sign * chi);
    }
    Ok(basis.projection(&s, held))
}

/// Whether the settings refuse a child by its projection onto the span of
/// the basis, [`Spawning::span`], a rule of mode [`Coupling::Crude`] alone.
fn by_span(settings: &Settings) -> bool {
    settings.mode == Coupling::Crude && settings.spawning.span
}

/// The child of TBF `i` of `basis` by its watch `j` ([`History`]), evaluated
/// under `key`; `memo` stands at `basis`'s point. It is refused by [`reach`], if `tested` here,
/// and by [`Spawning::parent_floor`].
///
/// The child starts at its parent's centre, where its states are the
/// parent's, so its overlaps with the basis are the parent's own at this
/// point, kept since the matrices were assembled: none is made for a child
/// before it joins, but by [`back_reach`].
fn offspring<C: Clone, E: Electronic<Carried = C>>(
    memo: &mut Memo<'_, E>,
    basis: &Basis<C>,
    (i, j): (usize, usize),
    states: usize,
    settings: &Settings,
    key: Key,
    tested: bool,
) -> Result<Result<Tbf<C>, spawn::Refusal>, trajectory::Error> {
    let Spawning {
        direction,
        parent_floor,
        ..
    } = settings.spawning;
    let parent = &basis.tbfs()[i];
    // By the field, the photon makes up the gap: the momentum is the parent's.
    let direction = (j < states).then_some(direction);
    let j = j % states;
    let pairs = stored(memo, j, states, settings.mode);
    memo.scope(Some(key));
    let made = spawn::child_apart(memo, parent, j, direction, pairs, |memo, child| {
        if tested {
            let as_child = (child, j, parent.signs()[j]);
            let mut held = memo.inverse.take();
            let x = reach(basis, as_child, by_span(settings), &mut held, |k, t| {
                Ok(match k.cmp(&i) {
                    Ordering::Equal => f64::from(t.state() == j),
                    Ordering::Less => {
                        let key = memo.pair(k, i, End::Now);
                        memo.overlap(key, t.carried(), parent.carried())?[t.state()][j]
                    }
                    Ordering::Greater => {
                        let key = memo.pair(i, k, End::Now);
                        memo.overlap(key, parent.carried(), t.carried())?[j][t.state()]
                    }
                })
            })?;
            memo.inverse = held;
            if x > settings.spawning.most_overlap() {
                return Ok(Some(spawn::Refusal::Overlapped(x)));
            }
        }
        Ok(parent_floor.and_then(|floor| {
            let x = Pair::new(parent.gaussian(), child).overlap().norm();
            (x < floor).then_some(spawn::Refusal::Apart(x))
        }))
    });
    memo.scope(None);
    made
}

/// The largest [`reach`] of the child `id` over `points`, the first of them
/// the one it would join at, where `path` holds it from the last to the first.
///
/// It makes no evaluation. Under [`Spawning::span`] it needs the child's
/// overlaps with each point's basis: those at the first point are kept as the
/// pairs' own, which the child's joining asks for. Those at the others are
/// not: run forward again, it comes back to them to rounding only.
fn back_reach<C: Clone, E: Electronic<Carried = C>>(
    memo: &mut Memo<'_, E>,
    points: &[(Tick, Option<usize>, Snapshot<C>)],
    path: &[Tbf<C>],
    id: Id,
    settings: &Settings,
) -> Result<f64, electronic::Error> {
    let mut largest = 0.0_f64;
    for (n, ((point, level, snapshot), child)) in points.iter().zip(path.iter().rev()).enumerate() {
        let (basis, .., ids) = snapshot;
        let j = child.state();
        let as_child = (child.gaussian(), j, child.signs()[j]);
        let x = reach(basis, as_child, by_span(settings), &mut None, |k, t| {
            let key = if n == 0 {
                memo.stand(*point, level.unwrap_or(0));
                memo.pair_of(ids[k], id, End::Now)
            } else {
                Key::Path {
                    bra: ids[k],
                    child: id,
                    point: *point,
                }
            };
            Ok(memo.overlap(key, t.carried(), child.carried())?[t.state()][j])
        })?;
        largest = largest.max(x);
    }
    Ok(largest)
}

/// Runs `basis` from t = 0 to the readout, spawning (`note.md` §9) on
/// `states` states. A TBF on state I in mode `Vector` must store the pairs
/// [`couplings`] gives, less those with no `d_IJ`
/// ([`Electronic::derivative_coupled`]); [`alone`] builds one such TBF.
/// Towards a state with none, `Λ` is the potential's
/// ([`spawn::potential_strength`]) and the threshold
/// [`Spawning::potential_threshold`].
///
/// The first child of each coupling region (a TBF's excursion of `Λ` towards
/// one state above the threshold) is made at the excursion's first maximum
/// at `t_s`, propagated back on its own surface to the excursion's start
/// `t_0` (with [`Spawning::back_propagation`]; else `t_0 = t_s`), and the run
/// goes back to its basis at `t_0`, adds the child with zero amplitude, and
/// runs on from there; what the run had made after `t_0` is made again. With
/// [`Spawning::repeated`], the parent then spawns at each later point of the
/// same region where no TBF on the state overlaps the would-be child above
/// [`spawn::OVERLAP_CAP`] (or [`Spawning::overlap_cap`]), at most
/// [`Spawning::repeats`] times, the child joining there. Where the coupling is a
/// potential, [`Spawning::beside`] makes more with the first, spread in momentum;
/// they make none at the crossing they were made at.
///
/// With [`Refine::coupling`] above 0, an interval with a region open at its
/// start (any TBF's `Λ` towards any state above the threshold) is taken at
/// that level, and each of its substeps' ends is a point: the watch, its
/// maximum, the spawn point, a region's start, the points a back-propagation
/// steps through and a rebuild goes back to, and the selection's reading
/// that no region is open. An interval taken whole that ends with a region
/// open is refused ([`Trigger::Coupling`]) and retaken at the level; a
/// refused substep within one retakes the interval from its start one level
/// finer. The output stays on the grid.
///
/// Under [`Settings::field`], with [`Spawning::potential_threshold`], a TBF
/// makes one more child per state, by the pulse: where `|Σ_c μ^c_IJ ε_c|`, the
/// carrier left out, is greatest, a region being where that over the gap is above
/// the threshold. It takes its parent's Gaussian unchanged, the photon making
/// up the gap, and joins as another first child does, back at the region's
/// start with [`Spawning::back_propagation`]; none is repeated.
///
/// Going back repeats no evaluation: the run keeps each TBF's step, each
/// centroid's evaluation, each spawn's and each back-propagation's, by the
/// TBFs' identities (an initial TBF, or a child by its parent, state and
/// points) and the point, and the rebuilt basis looks them up; only what
/// involves the new child reaches `electronic`. A lookup returns the
/// stored `Point` and `Carried`, so the run is the one it would be with
/// every call made again (a backend whose signs are random per call, as
/// [`Surrogate`]'s, ends at the same values: every stored quantity is fixed
/// to the TBF's sign convention). What lies before the earliest open
/// coupling region's start, where no rebuild can go back, is dropped. A
/// quadrature's node evaluations are not kept.
///
/// # Panics
///
/// If `settings`' mode, elements, substeps, propagator, flip or field are not `basis`'s,
/// or the mode is [`Coupling::Crude`], which [`run_overlapping`] runs.
pub fn run<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
) -> Result<Outcome<C>, Error> {
    run_kept(electronic, None, basis, states, settings, true)
}

/// [`run`] over a backend with [`Overlaps`], in any mode. In mode
/// [`Coupling::Crude`] a child is refused by its projection onto the span of
/// the whole basis ([`spawn::OVERLAP_CAP`]), and each pair's overlap at a
/// point is made once, kept and looked up as the evaluations are. `basis`
/// need not be prepared ([`Basis::prepare`]): the run does it, and its norm
/// starts from the whole `S`.
///
/// # Panics
///
/// If `settings`' mode, elements, substeps, propagator, flip or field are not `basis`'s.
pub fn run_overlapping<C: Clone, E: Overlaps<Carried = C>>(
    electronic: &mut E,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
) -> Result<Outcome<C>, Error> {
    run_kept(electronic, Some(E::between), basis, states, settings, true)
}

/// [`run_overlapping`], `seen` given the time and the basis at the start and at
/// every multiple of `every` steps as the run reaches it. A rebuild goes back
/// and reaches a time again, so the last call for a time is the one that
/// stands. On a refused step the times reached have been given.
///
/// # Panics
///
/// As [`run_overlapping`].
pub fn run_watched<C: Clone, E: Overlaps<Carried = C>>(
    electronic: &mut E,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
    every: usize,
    seen: &mut dyn FnMut(f64, &Basis<C>),
) -> Result<Outcome<C>, Error> {
    let mut memo = Memo::new(electronic, Some(E::between), basis.tbfs().len(), true);
    let mut state = State::new(basis, states, settings, &memo, None)?;
    state.begin(&mut memo)?;
    seen(0.0, &state.basis);
    let mut reached = |_: &Memo<'_, E>, s: &State<C>| {
        seen(s.at.time(settings.dt), &s.basis);
        Ok(())
    };
    let files = Files {
        every,
        ..Files::default()
    };
    match drive(&mut memo, &mut state, &files, &mut reached)? {
        Ended::Done(outcome) => Ok(*outcome),
        Ended::Stopped { .. } => unreachable!("a run with no stop runs to the readout"),
    }
}

/// [`run`], its evaluations kept or (`keep` false) all made again on a rebuild.
fn run_kept<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    between: Option<Between<E>>,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
    keep: bool,
) -> Result<Outcome<C>, Error> {
    let mut memo = Memo::new(electronic, between, basis.tbfs().len(), keep);
    let mut state = State::new(basis, states, settings, &memo, None)?;
    match drive(&mut memo, &mut state, &Files::default(), &mut |_, _| Ok(()))? {
        Ended::Done(outcome) => Ok(*outcome),
        Ended::Stopped { .. } => unreachable!("a run with no stop runs to the readout"),
    }
}

/// Everything a run carries from one step to the next but its cache: what
/// a checkpoint holds with the cache ([`start`]).
struct State<C> {
    states: usize,
    settings: Settings,
    /// The initial norm, from [`State::begin`].
    n0: f64,
    /// The point the next step starts from.
    at: Tick,
    /// The level of the interval `at` is within, its substeps watched
    /// ([`Refine::coupling`]); at a point of the grid, the level a refused
    /// interval is retaken at, else `None`: the interval's own choice.
    level: Option<usize>,
    basis: Basis<C>,
    history: History,
    first: Regions,
    track: Track,
    spawns: Vec<Spawn>,
    refusals: Vec<(f64, spawn::Refusal)>,
    /// The snapshot of every point from the earliest a rebuild can go back
    /// to, with its `level`; none until [`State::begin`].
    snapshots: Vec<(Tick, Option<usize>, Snapshot<C>)>,
    /// The grid's points before this are final, and in the output if there is one.
    written: usize,
    output: Option<Output>,
    /// The generator of [`Settings::selection`]'s draws, and its selections so
    /// far. A rebuild never goes back past a selection, made only where no
    /// region is open, so neither is in the snapshots.
    rng: Option<ChaCha8Rng>,
    selections: Vec<Selected>,
    /// [`Outcome::projected`] up to `at`.
    projected: Vec<(f64, Projection)>,
    /// [`Outcome::removals`] so far; no rebuild goes back past one.
    removals: Vec<Removed>,
}

impl<C: Clone> State<C> {
    /// The start, with nothing evaluated yet ([`State::begin`]).
    fn new<E: Electronic<Carried = C>>(
        basis: Basis<C>,
        states: usize,
        settings: &Settings,
        memo: &Memo<'_, E>,
        output: Option<Output>,
    ) -> Result<Self, Error> {
        assert_eq!(
            basis.mode(),
            settings.mode,
            "the settings' mode is the basis's"
        );
        assert_eq!(
            basis.elements(),
            settings.elements,
            "the settings' elements are the basis's"
        );
        assert_eq!(
            basis.substeps(),
            settings.substeps,
            "the settings' substeps are the basis's"
        );
        assert_eq!(
            basis.propagator(),
            settings.propagator,
            "the settings' propagator is the basis's"
        );
        assert_eq!(
            basis.flip(),
            settings.flip,
            "the settings' flip is the basis's"
        );
        assert_eq!(
            basis.field(),
            settings.field,
            "the settings' field is the basis's"
        );
        check_overlaps(settings.mode, memo);
        if let Some(beside) = settings.spawning.beside {
            assert!(
                beside.overlap > 0.0 && beside.overlap < 1.0,
                "the overlap of children beside each other is between 0 and 1"
            );
        }
        assert!(
            (settings.spawning.overlap_cap).is_none_or(|x| x > 0.0 && x <= 1.0),
            "a child's largest overlap is between 0 and 1"
        );
        let direction = settings.spawning.direction;
        if settings.spawning.potential_threshold.is_some()
            && direction != Direction::Momentum
            && (0..states).any(|i| (0..i).any(|j| !memo.derivative_coupled(i, j)))
        {
            return Err(Error::Direction(direction));
        }
        Ok(State {
            states,
            settings: *settings,
            n0: 0.0,
            at: Tick::grid(0),
            level: None,
            history: vec![watches(states, settings); basis.tbfs().len()],
            basis,
            first: Regions::new(),
            track: Track::default(),
            spawns: vec![],
            refusals: vec![],
            snapshots: vec![],
            written: 0,
            output,
            rng: settings.selection.as_ref().map(Selection::generator),
            selections: vec![],
            projected: vec![],
            removals: vec![],
        })
    }

    /// Assembles the matrices at the start, the run's first evaluations, and
    /// takes the start's snapshot. A checkpoint with no snapshot is of a run
    /// stopped before this, and the resumed run does it.
    fn begin<E: Electronic<Carried = C>>(&mut self, memo: &mut Memo<'_, E>) -> Result<(), Error> {
        let (at, settings) = (self.at, self.settings);
        (self.basis.prepare_named(memo)).map_err(|error| Error::Basis { time: 0.0, error })?;
        self.n0 = self.basis.norm();
        let dt = settings.dt;
        record(memo, &mut self.history, &self.basis, at, &settings, dt);
        if let Some(rule) = &settings.prune {
            mark_dead(&mut self.track, &self.basis, at, rule);
        }
        self.snapshots.push((
            at,
            None,
            (
                self.basis.clone(),
                self.history.clone(),
                self.first.clone(),
                self.track.clone(),
                memo.ids.clone(),
            ),
        ));
        Ok(())
    }

    /// Assembles the matrices at `s.at`, where a TBF has joined or a
    /// selection has dropped some ([`Basis::prepare`]).
    fn prepare<E: Electronic<Carried = C>>(
        &mut self,
        memo: &mut Memo<'_, E>,
        point: Tick,
    ) -> Result<(), Error> {
        memo.stand(point, self.level.unwrap_or(0));
        let time = point.time(self.settings.dt);
        (self.basis.prepare_named(memo)).map_err(|error| Error::Basis { time, error })
    }

    fn snapshot(&self, point: Tick) -> &Snapshot<C> {
        let i = self
            .snapshots
            .binary_search_by(|x| x.0.cmp(&point))
            .expect("a snapshot at every point a rebuild goes back to");
        &self.snapshots[i].2
    }

    /// The label at `point` of what is state `j` to TBF `i` now: a TBF's flips
    /// since ([`Flip::Follow`]) have each exchanged two of its states.
    fn label_at(&self, i: usize, mut j: usize, point: Tick) -> usize {
        let mut state = self.basis.tbfs()[i].state();
        for (_, _, (basis, ..)) in self.snapshots.iter().rev().take_while(|x| x.0 >= point) {
            let before = basis.tbfs()[i].state();
            j = relabeled(j, basis.tbfs()[i].point().energies.len(), (state, before));
            state = before;
        }
        j
    }

    /// The watches and the regions by the labels after the step just taken from
    /// the last snapshot: a TBF that flipped from I to J is as strongly coupled
    /// to I as it was to J, and in the same region.
    fn follow_flips(&mut self) {
        let before = &self.snapshots.last().expect("the step's start").2.0;
        for (i, (a, b)) in before.tbfs().iter().zip(self.basis.tbfs()).enumerate() {
            let (a, b) = (a.state(), b.state());
            if a != b {
                let states = self.basis.tbfs()[i].point().energies.len();
                self.history[i]
                    .chunks_mut(states)
                    .for_each(|w| w.swap(a, b));
                self.first = (self.first.iter())
                    .map(|&(k, j, e)| {
                        (
                            k,
                            if k == i {
                                relabeled(j, states, (a, b))
                            } else {
                                j
                            },
                            e,
                        )
                    })
                    .collect();
            }
        }
    }

    /// Back to the snapshot of `point`: every later point, spawn and
    /// refusal dropped, and the step from it next.
    fn back_to<E: Electronic>(&mut self, memo: &mut Memo<'_, E>, point: Tick) {
        let i = self
            .snapshots
            .binary_search_by(|x| x.0.cmp(&point))
            .expect("a snapshot at every point a rebuild goes back to");
        self.snapshots.truncate(i + 1);
        let (at, level, snapshot) = self.snapshots[i].clone();
        (self.at, self.level) = (at, level);
        (self.basis, self.history, self.first, self.track, memo.ids) = snapshot;
        let t = at.time(self.settings.dt);
        self.spawns.retain(|sp| sp.joined <= t);
        self.refusals.retain(|(r, _)| *r <= t);
        self.projected.retain(|(p, _)| *p <= t);
    }
}

/// Panics if a run in mode [`Coupling::Crude`] came through an entry point
/// whose backend need not have the overlaps.
fn check_overlaps<E: Electronic>(mode: Coupling, memo: &Memo<'_, E>) {
    assert!(
        mode != Coupling::Crude || memo.between.is_some(),
        "mode Crude needs the overlap of two points: run_overlapping, \
         start_overlapping and resume_overlapping run it"
    );
}

/// What [`drive`] calls to write a checkpoint, or to show the basis.
type Save<'s, E, C> = dyn FnMut(&Memo<'_, E>, &State<C>) -> Result<(), Error> + 's;

/// Runs `s` to the readout or to one of `files`' stops, calling `save` at
/// every point of the grid reached that is a multiple of [`Files::every`]
/// (0: never) and where it stops. Nothing else of `files` is read.
fn drive<C: Clone, E: Electronic<Carried = C>>(
    memo: &mut Memo<'_, E>,
    s: &mut State<C>,
    files: &Files,
    save: &mut Save<'_, E, C>,
) -> Result<Ended<C>, Error> {
    let settings = s.settings;
    let Settings { spawning, dt, .. } = settings;
    let states = s.states;
    let steps = (settings.time / dt).round() as usize;
    // The level an interval in a coupling region is taken at, if any.
    let coupling = settings
        .refine
        .filter(|r| r.coupling > 0)
        .map(|r| r.coupling.max(r.least));
    let unbegun = s.snapshots.is_empty();
    if s.at < Tick::grid(steps) && files.stop_file_there() {
        // A resumed run's checkpoint is the one it was read from.
        if unbegun {
            save(memo, s)?;
        }
        let (point, by) = (s.at.n, StoppedBy::File);
        return Ok(Ended::Stopped { point, by });
    }
    if unbegun {
        s.begin(memo)?;
    }
    'steps: while s.at < Tick::grid(steps) {
        let from = s.at;
        let n = from.n;
        let t = from.time(dt);
        let n0 = s.n0;
        // The level of a step within an interval watched at its substeps:
        // one already within it, a retaken interval's, or one in a region
        // at its start (#5429); `None`, the interval whole.
        let watched = match (from.on_grid(), s.level) {
            (false, level) => Some(level.expect("a point within an interval has its level")),
            (true, Some(level)) => Some(level),
            (true, None) => coupling.filter(|_| coupled(&s.history, states)),
        };
        // The matrices at the last accepted substep's end, for the selection.
        let mut at_end: Option<basis::Matrices> = None;
        // One substep of `h`, its norm's drift and bound in `track`; under
        // refinement, the trigger that refused it.
        let mut substep = |basis: &mut Basis<C>,
                           track: &mut Track,
                           level: usize,
                           sub: usize,
                           h: f64|
         -> Result<Option<Trigger>, Error> {
            let c2: f64 = basis.amplitudes().iter().map(|c| c.norm_sqr()).sum();
            (memo.point, memo.level, memo.sub) = (n, level, sub);
            basis.stand(Tick { n, level, at: sub }.time(dt));
            let before = settings.refine.map(|_| basis.tbfs().to_vec());
            let norm = settings.norm_step.map(|bound| (bound, basis.norm()));
            let step = match basis.step_named(memo, h) {
                Ok(step) => step,
                Err(error) => {
                    return match settings.refine.and(refine::basis_trigger(&error)) {
                        Some(trigger) => Ok(Some(trigger)),
                        None => Err(Error::Basis { time: t, error }),
                    };
                }
            };
            if let (Some(r), Some(before)) = (&settings.refine, &before) {
                let refused = before
                    .iter()
                    .zip(basis.tbfs())
                    .any(|(b, a)| refine::energy_refused(r, b, a, h));
                if refused {
                    return Ok(Some(Trigger::Energy));
                }
            }
            if let Some((bound, norm)) = norm {
                let change = match settings.propagator {
                    Propagator::Midpoint => (basis.norm() - norm).abs(),
                    Propagator::Orthonormal { .. } => step.projected.norm,
                };
                if change > bound {
                    return match settings.refine {
                        Some(_) => Ok(Some(Trigger::Norm)),
                        None => Err(Error::NormStep {
                            time: t,
                            change,
                            bound,
                        }),
                    };
                }
            }
            match settings.propagator {
                Propagator::Midpoint => {
                    let (local, m0) = step.drift_bound(track.previous.as_ref(), c2, h);
                    track.bound += local;
                    track.previous = Some(m0);
                }
                Propagator::Orthonormal { .. } => track.bound += step.projected.norm,
            }
            if step.projected.directions > 0 {
                let end = Tick::after(n, level, sub).time(dt);
                track.projected.push((end, step.projected));
            }
            track.drift = track.drift.max((basis.norm() + track.pruned - n0).abs());
            if settings.selection.is_some() {
                at_end = Some(step.end);
            }
            Ok(None)
        };
        // The level the interval is taken at.
        let mut interval_level = watched.unwrap_or(0);
        let (next, h) = match (watched, &settings.refine) {
            (None, None) => {
                substep(&mut s.basis, &mut s.track, 0, 0, dt)?;
                (Tick::grid(n + 1), dt)
            }
            (None, Some(r)) => {
                let mut rejections = s.track.rejections;
                let mut taken = (s.basis.clone(), s.track.clone());
                let level = refine::interval(
                    r,
                    t,
                    dt,
                    &mut taken,
                    &mut rejections,
                    |(b, track), level, sub, h| substep(b, track, level, sub, h),
                )
                .map_err(|halt| match halt {
                    Halt::Failed(e) => e,
                    Halt::Floor(f) => Error::Floor(f),
                })?;
                (s.basis, s.track) = taken;
                s.track.rejections = rejections;
                interval_level = level;
                (Tick::grid(n + 1), dt)
            }
            (Some(level), refine) => {
                let sub = from.sub(level);
                let h = dt / (1_usize << level) as f64;
                if let Some(trigger) = substep(&mut s.basis, &mut s.track, level, sub, h)? {
                    // As [`refine::interval`]: the interval retaken from its
                    // start one level finer, its points dropped.
                    let r = refine.expect("a watched interval is refined");
                    let mut rejections = s.track.rejections;
                    rejections.add(trigger);
                    if level >= r.levels {
                        return Err(Error::Floor(Floor {
                            time: n as f64 * dt,
                            substep: h,
                            trigger,
                        }));
                    }
                    s.back_to(memo, Tick::grid(n));
                    s.track.rejections = rejections;
                    s.level = Some(level + 1);
                    continue 'steps;
                }
                (Tick::after(n, level, sub), h)
            }
        };
        s.projected.append(&mut s.track.projected);
        s.level = watched.filter(|_| !next.on_grid());
        s.follow_flips();
        record(memo, &mut s.history, &s.basis, next, &settings, h);
        // An interval taken whole that ends in a region: retaken from its
        // start at the region's level.
        if let (None, Some(level)) = (watched, coupling)
            && coupled(&s.history, states)
        {
            let mut rejections = s.track.rejections;
            rejections.add(Trigger::Coupling);
            s.back_to(memo, Tick::grid(n));
            s.track.rejections = rejections;
            s.level = Some(level);
            continue 'steps;
        }
        if next.on_grid() {
            memo.taken(n, interval_level);
        }

        // A first child at a maximum at the step's start.
        for (i, w) in s.history.iter().enumerate() {
            for (j, w) in w.iter().enumerate() {
                let (Ok(last), Some(entry)) = (<[f64; 3]>::try_from(w.values.as_slice()), w.entry)
                else {
                    continue;
                };
                // A field makes one child a state, and its region is its test:
                // a later region of it is decided, so that it holds no
                // snapshot and no removal.
                let lit = j >= states;
                if lit && s.first.iter().any(|r| (r.0, r.1) == (i, j)) {
                    s.first.insert((i, j, entry));
                    continue;
                }
                let threshold = if lit {
                    0.0
                } else {
                    let from = s.basis.tbfs()[i].state();
                    spawning.threshold_of(!memo.derivative_coupled(from, j))
                };
                if !spawn::is_maximum(last, threshold) || decided(&s.first, (i, j, entry), states) {
                    continue;
                }
                s.first.insert((i, j, entry));
                let start = if spawning.back_propagation {
                    entry.min(from)
                } else {
                    from
                };
                // The state by its labels at the spawn and where the child joins.
                let (region, j) = (s.label_at(i, j, start), s.label_at(i, j, from));
                let joining = s.snapshot(start).0.tbfs().len();
                if joining >= spawning.cap {
                    s.refusals.push((t, spawn::Refusal::Capped(joining)));
                    continue;
                }
                let at = &s.snapshot(from).0;
                let parent = &at.tbfs()[i];
                let parent_id = memo.ids[i];
                let made_in = if from.on_grid() { 0 } else { interval_level };
                let key = Key::Spawn {
                    parent: parent_id,
                    state: j,
                    point: from,
                    level: made_in,
                };
                memo.stand(from, made_in);
                // Tested once back at the region's start instead.
                let later = spawning.tested == Tested::Entry && start < from;
                let made = offspring(memo, at, (i, j), states, &settings, key, !later);
                let made = made.map_err(|error| Error::Spawn { time: t, error })?;
                let child = match made {
                    Ok(child) => child,
                    Err(r) => {
                        s.refusals.push((t, r));
                        continue;
                    }
                };
                // Its neighbours in momentum, where the coupling is a potential.
                let beside = match spawning.beside {
                    Some(rule) if !lit && !memo.derivative_coupled(parent.state(), j) => {
                        rule.of(parent, &child)
                    }
                    _ => vec![],
                };
                let refuse_beside = |child: &Gaussian| {
                    let x = spawn::nearest(&on(at, j), child);
                    if !later && x > spawning.most_overlap() {
                        return Some(spawn::Refusal::Overlapped(x));
                    }
                    let x = Pair::new(parent.gaussian(), child).overlap().norm();
                    (spawning.parent_floor.is_some_and(|floor| x < floor))
                        .then_some(spawn::Refusal::Apart(x))
                };
                // The run's own steps from `start` to `from`, latest first:
                // each from its end, at the finer of its two ends' levels.
                let points: Vec<Tick> = s
                    .snapshots
                    .iter()
                    .map(|x| x.0)
                    .filter(|&p| start <= p && p <= from)
                    .collect();
                let steps: Vec<(f64, usize)> = points
                    .windows(2)
                    .rev()
                    .map(|w| (w[1].time(dt), w[0].level.max(w[1].level)))
                    .collect();
                let family = std::iter::once((None, child))
                    .chain(beside.into_iter().map(|(q, child)| (Some(q), child)));
                let mut made = vec![];
                let mut refused = vec![];
                let mut rejected = Rejections::default();
                for (member, (offset, child)) in family.enumerate() {
                    if offset.is_some() {
                        let full = joining + made.len();
                        let refusal = if full >= spawning.cap {
                            Some(spawn::Refusal::Capped(full))
                        } else {
                            refuse_beside(child.gaussian())
                        };
                        if let Some(refusal) = refusal {
                            refused.push(refusal);
                            continue;
                        }
                    }
                    let energy_error = child.energy() - parent.energy();
                    let decoherence = selection::decoherence_time(
                        &parent.motion().force,
                        &child.motion().force,
                        &parent.gaussian().width,
                    );
                    // Labels from `2 states` on are the neighbours': under it
                    // are the states', and a field's.
                    let label = if member == 0 {
                        j
                    } else {
                        j + states * (member + 1)
                    };
                    let id = memo.child(parent_id, label, (from, made_in), start);
                    memo.scope(Some(Key::Back {
                        child: id,
                        point: from,
                    }));
                    let mut path = vec![];
                    let back = spawn::back_refined(
                        memo,
                        child,
                        &steps,
                        dt,
                        (settings.refine.as_ref(), settings.flip),
                        &mut rejected,
                        |t| {
                            if spawning.tested == Tested::Path {
                                path.push(t.clone());
                            }
                        },
                    );
                    memo.scope(None);
                    let (child, back) = back.map_err(|halt| match halt {
                        Halt::Failed(error) => Error::Back { time: t, error },
                        Halt::Floor(f) => Error::Floor(f),
                    })?;
                    if later {
                        path.push(child.clone());
                    }
                    if !path.is_empty() {
                        let first = s.snapshots.partition_point(|x| x.0 < start);
                        let passed = &s.snapshots[first..][..path.len()];
                        let x = back_reach(memo, passed, &path, id, &settings);
                        let x = x.map_err(|e| Error::Spawn {
                            time: t,
                            error: e.into(),
                        })?;
                        if x > spawning.most_overlap() {
                            refused.push(if later {
                                spawn::Refusal::AtEntry(x)
                            } else {
                                spawn::Refusal::OnPath(x)
                            });
                            // None is made beside a first child that is refused.
                            if member == 0 {
                                break;
                            }
                            continue;
                        }
                    }
                    let spawn = Spawn {
                        time: t,
                        joined: start.time(dt),
                        parent: i,
                        child: joining + made.len(),
                        state: j % states,
                        energy_error,
                        back,
                        decoherence,
                        beside: offset,
                    };
                    made.push((spawn, child, id));
                }
                if made.is_empty() {
                    s.refusals.extend(refused.into_iter().map(|r| (t, r)));
                    s.track.rejections += rejected;
                    continue;
                }
                s.back_to(memo, start);
                s.track.rejections += rejected;
                s.first.insert((i, region, entry));
                // At the time the others joined, which a later rebuild that keeps
                // those keeps too.
                let joined = start.time(dt);
                s.refusals.extend(refused.into_iter().map(|r| (joined, r)));
                for (spawn, child, id) in made {
                    // It crosses as its parent does and where it was made: with
                    // children of its own there it would fill the basis.
                    if spawn.beside.is_some() {
                        let back_to = s.basis.tbfs()[i].state();
                        s.first.insert((spawn.child, back_to + 2 * states, from));
                    }
                    s.spawns.push(spawn);
                    s.basis.add(child);
                    s.history.push(watches(states, &settings));
                    memo.ids.push(id);
                }
                s.prepare(memo, start)?;
                let last = s.snapshots.len() - 1;
                s.snapshots[last].2 = (
                    s.basis.clone(),
                    s.history.clone(),
                    s.first.clone(),
                    s.track.clone(),
                    memo.ids.clone(),
                );
                continue 'steps;
            }
        }

        // The norm at the step's end, where no refusal and no child has gone back.
        if let Some(bound) = settings.norm_run {
            let drift = match settings.propagator {
                Propagator::Midpoint => s.track.drift,
                Propagator::Orthonormal { .. } => s.track.bound,
            };
            if drift > bound {
                return Err(Error::NormRun {
                    time: next.time(dt),
                    norm: s.basis.norm(),
                    drift,
                    bound,
                });
            }
        }

        // Repeated children at the step's end.
        if spawning.repeated {
            let t1 = next.time(dt);
            for i in 0..s.basis.tbfs().len() {
                for j in 0..states {
                    let w = &s.history[i][j];
                    let Some(entry) = w.entry else { continue };
                    if !s.first.contains(&(i, j, entry)) {
                        continue;
                    }
                    let mark = (spawning.repeats)
                        .map(|most| repeat(&s.first, (i, j, entry), states, most));
                    if mark == Some(None) {
                        continue;
                    }
                    let joining = s.basis.tbfs().len();
                    if joining >= spawning.cap {
                        s.refusals.push((t1, spawn::Refusal::Capped(joining)));
                        continue;
                    }
                    let parent = s.basis.tbfs()[i].clone();
                    let parent_id = memo.ids[i];
                    let key = Key::Spawn {
                        parent: parent_id,
                        state: j,
                        point: next,
                        level: s.level.unwrap_or(0),
                    };
                    memo.stand(next, s.level.unwrap_or(0));
                    let made = offspring(memo, &s.basis, (i, j), states, &settings, key, true);
                    let made = made.map_err(|error| Error::Spawn { time: t1, error })?;
                    match made {
                        Ok(child) => {
                            s.spawns.push(Spawn {
                                time: t1,
                                joined: t1,
                                parent: i,
                                child: s.basis.tbfs().len(),
                                state: j,
                                energy_error: child.energy() - parent.energy(),
                                back: spawn::Back {
                                    steps: 0,
                                    energy_excursion: 0.0,
                                    verlet_bar: 0.0,
                                },
                                decoherence: selection::decoherence_time(
                                    &parent.motion().force,
                                    &child.motion().force,
                                    &parent.gaussian().width,
                                ),
                                beside: None,
                            });
                            s.first.extend(mark.flatten());
                            s.basis.add(child);
                            s.history.push(watches(states, &settings));
                            let id = memo.child(parent_id, j, (next, s.level.unwrap_or(0)), next);
                            memo.ids.push(id);
                            s.prepare(memo, next)?;
                        }
                        // The usual case while the last child is near.
                        Err(spawn::Refusal::Overlapped(_)) => s.track.overlapped += 1,
                        Err(r) => s.refusals.push((t1, r)),
                    }
                }
            }
        }
        // On the grid alone, which a refusal never goes back past.
        if let (Some(rule), Some(m), true) = (&settings.selection, &at_end, next.on_grid()) {
            select(s, memo, rule, m, next.time(dt));
            s.prepare(memo, next)?;
        }
        if let Some(rule) = &settings.prune {
            prune(s, memo, rule, next);
            s.prepare(memo, next)?;
        }
        s.snapshots.push((
            next,
            s.level,
            (
                s.basis.clone(),
                s.history.clone(),
                s.first.clone(),
                s.track.clone(),
                memo.ids.clone(),
            ),
        ));
        // A rebuild goes back to the start of a region whose first child is
        // not made yet, or to a point not yet reached. One to point p
        // restores p's regions, so it reopens every region decided after p
        // (a refused first child is decided where it was refused, not at
        // its region's entry, #5484), whose replay goes back to its entry in
        // turn; and a refusal goes back from a point within an interval to
        // the interval's start: the points before the start of the interval
        // of the earliest of these are final.
        // A region a rebuild reopens may have closed undecided since, its
        // maximum never seen, so the walk reads what was undecided at each
        // point it reaches and not what was decided after it.
        let undecided = |history: &History, first: &Regions| {
            let entries = history.iter().enumerate().flat_map(|(i, h)| {
                (h.iter().enumerate()).filter_map(move |(j, w)| Some((i, j, w.entry?)))
            });
            (entries.filter(|&r| !decided(first, r, states)).map(|r| r.2)).min()
        };
        let grid = |t: Tick| Tick::grid(t.n);
        let mut frontier = grid(undecided(&s.history, &s.first).unwrap_or(next));
        loop {
            let (_, history, first, ..) = s.snapshot(frontier);
            match undecided(history, first).map(grid) {
                Some(e) if e < frontier => frontier = e,
                _ => break,
            }
        }
        memo.prune(frontier);
        settle(s, frontier)?;
        s.at = next;
        if next.on_grid() {
            let p = next.n;
            let due = files.every > 0 && p.is_multiple_of(files.every);
            if due {
                save(memo, s)?;
            }
            if let Some(by) = files.stopped(p, steps) {
                if !due {
                    save(memo, s)?;
                }
                return Ok(Ended::Stopped { point: p, by });
            }
        }
    }
    settle(s, Tick::grid(steps + 1))?;
    Ok(Ended::Done(Box::new(Outcome {
        basis: s.basis.clone(),
        spawns: s.spawns.clone(),
        refusals: s.refusals.clone(),
        overlapped: s.track.overlapped,
        norm_drift: s.track.drift,
        norm_bound: s.track.bound,
        rejections: s.track.rejections,
        selections: s.selections.clone(),
        projected: s.projected.clone(),
        pruned: s.track.pruned,
        removals: s.removals.clone(),
    })))
}

/// [`selection::select`] at `time`, if no TBF's coupling to any state is in
/// a region (so that no rebuild goes back past it): the dropped TBFs leave
/// the watches, the regions, the identities, and the last step's `M_n`.
fn select<C: Clone, E: Electronic>(
    s: &mut State<C>,
    memo: &mut Memo<'_, E>,
    rule: &Selection,
    end: &basis::Matrices,
    time: f64,
) {
    if open(&s.history) {
        return;
    }
    let due = selection::due(rule, &s.spawns, &departures(s), time);
    let rng = s.rng.as_mut().expect("a generator with a selection");
    let Some(selected) = selection::select(rule, &mut s.basis, &end.h, &end.s, time, rng, &due)
    else {
        return;
    };
    keep(s, memo, &selected.kept);
    s.selections.push(selected);
}

/// The TBFs not in `kept` have left the basis: they leave the watches, the
/// regions, the identities, the clocks and the last step's `M_n`.
fn keep<C, E: Electronic>(s: &mut State<C>, memo: &mut Memo<'_, E>, kept: &[usize]) {
    let new: HashMap<usize, usize> = kept.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    s.history = kept.iter().map(|&i| s.history[i].clone()).collect();
    memo.ids = kept.iter().map(|&i| memo.ids[i]).collect();
    s.first = s
        .first
        .iter()
        .filter_map(|&(i, j, e)| Some((*new.get(&i)?, j, e)))
        .collect();
    s.track.previous = None;
    // The TBFs with no clock yet are the last ones.
    let dead = &s.track.dead;
    s.track.dead = kept.iter().filter_map(|&i| dead.get(i).copied()).collect();
}

/// The selections and the removals so far in one list, by which
/// [`selection::due`] follows a spawn's indices: at one time the selection is
/// first, as the run makes them.
fn departures<C>(s: &State<C>) -> Vec<Selected> {
    let removed = s.removals.iter().map(|r| Selected {
        time: r.time,
        kept: r.kept.clone(),
        dropped: r.dropped.clone(),
        probability: 1.0,
        separated: vec![],
    });
    let mut all: Vec<Selected> = s.selections.iter().cloned().chain(removed).collect();
    all.sort_by(|a, b| a.time.total_cmp(&b.time));
    all
}

/// Starts, keeps or stops the clock of each TBF of `basis` at `point`
/// ([`Prune`]), and gives their Mulliken populations.
fn mark_dead<C: Clone>(track: &mut Track, basis: &Basis<C>, point: Tick, rule: &Prune) -> Vec<f64> {
    let (tbfs, c) = (basis.tbfs(), basis.amplitudes());
    let shares: Vec<f64> = (basis.overlap().apply(c).iter().zip(c))
        .map(|(x, c)| (c.conj() * x).re)
        .collect();
    track.dead.resize(tbfs.len(), None);
    for (i, since) in track.dead.iter_mut().enumerate() {
        let apart = |j: usize| {
            let pair = Pair::new(tbfs[i].gaussian(), tbfs[j].gaussian());
            pair.overlap().norm() < basis::CENTROID_SCREEN
        };
        let dead = shares[i].abs() < rule.population && (0..tbfs.len()).all(|j| j == i || apart(j));
        *since = dead.then(|| since.unwrap_or(point));
    }
    shares
}

/// The clocks at `point`, and there, on the grid, the removal of the TBFs
/// whose time has come, as [`Prune`] says. Where every region has its first
/// child no rebuild goes back before `point`, so nothing reads them again.
fn prune<C: Clone, E: Electronic>(
    s: &mut State<C>,
    memo: &mut Memo<'_, E>,
    rule: &Prune,
    point: Tick,
) {
    let shares = mark_dead(&mut s.track, &s.basis, point, rule);
    let time = point.time(s.settings.dt);
    let undecided = s.history.iter().enumerate().any(|(i, h)| {
        (h.iter().enumerate())
            .any(|(j, w)| (w.entry).is_some_and(|e| !decided(&s.first, (i, j, e), s.states)))
    });
    // A spawn's indices are those of the basis it joined, so that a removal
    // at the same time would leave in doubt which came first.
    let joined = s.spawns.iter().any(|sp| sp.joined == time);
    if undecided || joined || !point.on_grid() {
        return;
    }
    let all = 0..s.basis.tbfs().len();
    let mut dropped: Vec<usize> = (all.clone())
        .filter(|&i| s.track.dead[i].is_some_and(|e| time - e.time(s.settings.dt) > rule.time))
        .filter(|&i| s.history[i].iter().all(|w| w.entry.is_none()))
        .collect();
    if dropped.len() == all.len() {
        let most = (all.clone()).max_by(|&a, &b| shares[a].total_cmp(&shares[b]));
        dropped.retain(|&i| Some(i) != most);
    }
    if dropped.is_empty() {
        return;
    }
    let kept: Vec<usize> = all.filter(|i| !dropped.contains(i)).collect();
    let before = s.basis.norm();
    let overlap = s.basis.overlap().into_owned();
    s.basis.retain(&kept, &overlap);
    let norm = before - s.basis.norm();
    keep(s, memo, &kept);
    s.track.pruned += norm;
    s.removals.push(Removed {
        time,
        kept,
        dropped,
        norm,
    });
}

/// The points before `frontier` are final: those of the grid written out,
/// and every snapshot before it dropped.
fn settle<C: Clone>(s: &mut State<C>, frontier: Tick) -> Result<(), Error> {
    let before = s.snapshots.partition_point(|x| x.0 < frontier);
    let written = s.written;
    let finals = || {
        s.snapshots[..before]
            .iter()
            .filter(move |x| x.0.on_grid() && x.0.n >= written)
            .map(|x| (x.0.n, &x.2.0, x.2.3.pruned))
    };
    if let Some(o) = &s.output {
        o.append(finals(), &s.settings, s.states)?;
    }
    if let Some((n, ..)) = finals().next_back() {
        s.written = n + 1;
    }
    let dropped = before.min(s.snapshots.len() - 1);
    s.snapshots.drain(..dropped);
    Ok(())
}

/// Where a checkpointed run ([`start`], [`resume`]) writes, how often, and
/// where it stops: at the first of `stop`, `deadline` and `stop_file`, each
/// looked at once a step, at the grid's point it reached and after the
/// checkpoint due there. The default has no directory and no stop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Files {
    /// The run's directory: the checkpoint's two generations
    /// ([`checkpoint::LATEST`], [`checkpoint::PREVIOUS`]) and the output,
    /// [`POPULATIONS`], [`TBFS`] and [`AMPLITUDES`].
    pub dir: PathBuf,
    /// A checkpoint at every point reached that is a multiple of this; 0, none but where it stops.
    pub every: usize,
    /// Stop when the run first reaches this point, after its checkpoint (a
    /// batch job's slice); `None` runs to the readout.
    pub stop: Option<usize>,
    /// The wall-time limit: stop after the first step that ends at or past
    /// this instant, unless it reached the readout. A limit from the start of
    /// the process is the caller's `Instant::now()` there, plus the limit; an
    /// instant is no part of the checkpoint, so a resumed piece has its own.
    /// One past already still takes one step, so a series of pieces ends.
    pub deadline: Option<Instant>,
    /// Stop once this file exists, whatever is in it, unless at the readout.
    /// Looked at before the first step too, a resumed run's and a new one's,
    /// which then stops at the point it is at having evaluated nothing. Never
    /// removed: a run resumed with the file still there stops again. A path
    /// that cannot be looked at counts as no file.
    pub stop_file: Option<PathBuf>,
}

impl Files {
    fn stop_file_there(&self) -> bool {
        self.stop_file.as_ref().is_some_and(|p| p.exists())
    }

    /// What stops a run at point `p` of `steps`, its step taken.
    fn stopped(&self, p: usize, steps: usize) -> Option<StoppedBy> {
        if self.stop == Some(p) {
            Some(StoppedBy::Point)
        } else if p >= steps {
            None
        } else if self.stop_file_there() {
            Some(StoppedBy::File)
        } else if self.deadline.is_some_and(|d| Instant::now() >= d) {
            Some(StoppedBy::Deadline)
        } else {
            None
        }
    }
}

/// Which of [`Files`]' stops ended a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoppedBy {
    /// [`Files::stop`].
    Point,
    /// [`Files::deadline`].
    Deadline,
    /// [`Files::stop_file`].
    File,
}

/// How a checkpointed run ended.
#[derive(Clone, Debug)]
pub enum Ended<C> {
    /// At the readout.
    Done(Box<Outcome<C>>),
    /// At one of [`Files`]' stops, its checkpoint written: [`resume`] goes on from it.
    Stopped {
        /// The point reached.
        point: usize,
        /// What stopped it.
        by: StoppedBy,
    },
}

/// Which generation a resumed run took.
#[derive(Clone, Debug, PartialEq)]
pub struct Resumed {
    /// The checkpoint read.
    pub from: PathBuf,
    /// Why the latest generation was refused, if the previous was read.
    pub refused: Option<checkpoint::Error>,
}

/// The output file of populations: per final point `t`, the norm `c†Sc`
/// and each state's population divided by it. Under [`Settings::prune`] what
/// was [`Outcome::pruned`] by then stands after the norm, as the header says.
pub const POPULATIONS: &str = "populations.txt";
/// The output file of TBFs: per final point and TBF, `t`, the TBF's index
/// and state, its classical energy, centre, momentum and the adiabatic
/// energies at its centre.
pub const TBFS: &str = "tbfs.txt";
/// The output file of amplitudes, its first line [`AMPLITUDES_HEADER`]: per
/// final point and TBF, in [`TBFS`]' order, `t`, the TBF's index and state,
/// the real and imaginary parts of its amplitude `c_i` (not divided by the
/// norm) and its Mulliken weight `Re(c_i* (S c)_i) / c†Sc`. An observable at
/// the TBFs' centres is averaged with the weights, which sum to 1 at a
/// point and, over a state's TBFs, to the state's population.
pub const AMPLITUDES: &str = "amplitudes.txt";
/// [`AMPLITUDES`]' first line, without its newline: the format's name and
/// version, then its fields. A reader refuses any other.
pub const AMPLITUDES_HEADER: &str = "# fb-aims-amplitudes 1: t tbf state c_re c_im weight";

/// The Mulliken weights `Re(c_i* (S c)_i) / c†Sc` of amplitudes `c` over the
/// whole of the overlap matrix `s`, which may couple the states.
fn mulliken(s: impl Fn(usize, usize) -> Complex64, c: &[Complex64]) -> Vec<f64> {
    let shares: Vec<f64> = (0..c.len())
        .map(|i| {
            (0..c.len())
                .map(|j| (c[i].conj() * s(i, j) * c[j]).re)
                .sum()
        })
        .collect();
    let norm: f64 = shares.iter().sum();
    shares.iter().map(|x| x / norm).collect()
}

/// The run's output files, appended to as points become final.
#[derive(Clone, Debug)]
struct Output {
    populations: PathBuf,
    tbfs: PathBuf,
    /// `None` in a run resumed from a checkpoint older than the file.
    amplitudes: Option<PathBuf>,
}

/// The files' lengths, [`Output::amplitudes`]' if there is one.
type Lengths = ([u64; 2], Option<u64>);

impl Output {
    fn in_dir(dir: &Path) -> Self {
        Output {
            populations: dir.join(POPULATIONS),
            tbfs: dir.join(TBFS),
            amplitudes: Some(dir.join(AMPLITUDES)),
        }
    }

    /// New files with their headers, replacing any there; `pruning`, with
    /// what was pruned beside the norm.
    fn create(&self, pruning: bool) -> Result<(), checkpoint::Error> {
        let header = [
            (
                &self.populations,
                match pruning {
                    false => "# t norm populations (divided by the norm)\n",
                    true => "# t norm pruned populations (divided by the norm)\n",
                },
            ),
            (
                &self.tbfs,
                "# t tbf state energy centre[D] momentum[D] energies[N]\n",
            ),
        ];
        for (path, text) in header {
            fs::write(path, text).map_err(|e| checkpoint::Error::at(path, e))?;
        }
        if let Some(path) = &self.amplitudes {
            fs::write(path, format!("{AMPLITUDES_HEADER}\n"))
                .map_err(|e| checkpoint::Error::at(path, e))?;
        }
        Ok(())
    }

    fn append<'a, C: Clone + 'a>(
        &self,
        points: impl Iterator<Item = (usize, &'a Basis<C>, f64)>,
        settings: &Settings,
        states: usize,
    ) -> Result<(), Error> {
        let (mut pops, mut tbfs) = (String::new(), String::new());
        let mut amplitudes = String::new();
        for (p, b, pruned) in points {
            let t = p as f64 * settings.dt;
            let norm = b.norm();
            pops.push_str(&format!("{t:e} {norm:e}"));
            if settings.prune.is_some() {
                pops.push_str(&format!(" {pruned:e}"));
            }
            for x in b.populations(states) {
                pops.push_str(&format!(" {:e}", x / norm));
            }
            pops.push('\n');
            for (k, tbf) in b.tbfs().iter().enumerate() {
                tbfs.push_str(&format!("{t:e} {k} {} {:e}", tbf.state(), tbf.energy()));
                let g = tbf.gaussian();
                for x in g
                    .centre
                    .iter()
                    .chain(&g.momentum)
                    .chain(&tbf.point().energies)
                {
                    tbfs.push_str(&format!(" {x:e}"));
                }
                tbfs.push('\n');
            }
            let s = b.overlap();
            let c = b.amplitudes();
            for (k, weight) in mulliken(|i, j| s[(i, j)], c).iter().enumerate() {
                amplitudes.push_str(&format!(
                    "{t:e} {k} {} {:e} {:e} {weight:e}\n",
                    b.tbfs()[k].state(),
                    c[k].re,
                    c[k].im
                ));
            }
        }
        let files = [(&self.populations, pops), (&self.tbfs, tbfs)];
        let third = self.amplitudes.as_ref().map(|p| (p, amplitudes));
        for (path, text) in files.into_iter().chain(third) {
            fs::OpenOptions::new()
                .append(true)
                .open(path)
                .and_then(|mut f| f.write_all(text.as_bytes()))
                .map_err(|e| Error::Checkpoint(checkpoint::Error::at(path, e)))?;
        }
        Ok(())
    }

    fn lengths(&self) -> Result<Lengths, Error> {
        let len = |p: &Path| {
            fs::metadata(p)
                .map(|m| m.len())
                .map_err(|e| Error::Checkpoint(checkpoint::Error::at(p, e)))
        };
        Ok((
            [len(&self.populations)?, len(&self.tbfs)?],
            self.amplitudes.as_deref().map(len).transpose()?,
        ))
    }

    /// Cuts the files back to `lengths`, what they held at the checkpoint;
    /// without amplitudes there, none are written on.
    fn truncate(&mut self, (two, third): Lengths) -> Result<(), checkpoint::Error> {
        if third.is_none() {
            self.amplitudes = None;
        }
        let files = [&self.populations, &self.tbfs].into_iter().zip(two);
        for (path, len) in files.chain(self.amplitudes.iter().zip(third)) {
            let f = fs::OpenOptions::new()
                .write(true)
                .open(path)
                .map_err(|e| checkpoint::Error::at(path, e))?;
            let had = f
                .metadata()
                .map_err(|e| checkpoint::Error::at(path, e))?
                .len();
            if had < len {
                return Err(checkpoint::Error::at(
                    path,
                    format!("{had} bytes, shorter than the checkpoint's {len}"),
                ));
            }
            f.set_len(len).map_err(|e| checkpoint::Error::at(path, e))?;
        }
        Ok(())
    }
}

/// [`run`], writing as it goes into `files.dir`: a checkpoint every
/// `files.every` points ([`checkpoint`]) and the output files [`POPULATIONS`],
/// [`TBFS`] and [`AMPLITUDES`], one line per point (and TBF) once the point is final (no
/// rebuild can go back to it), so that a run [`resume`]d from a checkpoint
/// continues the same files. Any checkpoint and output already in the
/// directory are replaced. A checkpoint holds every TBF (its Gaussian,
/// state, masses, signs, `Point` and `Carried`), the amplitudes, the spawn
/// state of every coupling region, the kept evaluations, the basis of every
/// point a rebuild can still go back to, the settings, the record so far
/// and `electronic`'s own state ([`Persist`]): the resumed run is the
/// uninterrupted one to the bit.
///
/// # Panics
///
/// As [`run`].
pub fn start<C: Clone, E: Persist<Carried = C>>(
    electronic: &mut E,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
    files: &Files,
) -> Result<Ended<C>, Error> {
    start_with(electronic, None, basis, states, settings, files)
}

/// [`start`] over a backend with [`Overlaps`], in any mode ([`run_overlapping`]).
///
/// # Panics
///
/// As [`run_overlapping`].
pub fn start_overlapping<C: Clone, E: Persist + Overlaps<Carried = C>>(
    electronic: &mut E,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
    files: &Files,
) -> Result<Ended<C>, Error> {
    let between = Some(E::between as Between<E>);
    start_with(electronic, between, basis, states, settings, files)
}

fn start_with<C: Clone, E: Persist<Carried = C>>(
    electronic: &mut E,
    between: Option<Between<E>>,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
    files: &Files,
) -> Result<Ended<C>, Error> {
    let dir = &files.dir;
    let fail = |p: &Path, e: std::io::Error| Error::Checkpoint(checkpoint::Error::at(p, e));
    fs::create_dir_all(dir).map_err(|e| fail(dir, e))?;
    for name in [checkpoint::LATEST, checkpoint::PREVIOUS] {
        let p = dir.join(name);
        if p.exists() {
            fs::remove_file(&p).map_err(|e| fail(&p, e))?;
        }
    }
    let output = Output::in_dir(dir);
    (output.create(settings.prune.is_some())).map_err(Error::Checkpoint)?;
    let mut memo = Memo::new(electronic, between, basis.tbfs().len(), true);
    let mut state = State::new(basis, states, settings, &memo, Some(output))?;
    drive(&mut memo, &mut state, files, &mut |m, s| save(dir, m, s))
}

/// Resumes the run whose checkpoint is in `files.dir` ([`start`]): the
/// latest generation, or, if it is refused (truncated, or not a checkpoint),
/// the previous one, which [`Resumed`] reports. The output files are cut
/// back to what they held at that checkpoint and continued; one written
/// before [`AMPLITUDES`] was goes on without that file. `electronic`
/// takes the state the checkpoint holds for it.
///
/// # Panics
///
/// If the checkpoint is of a run in mode [`Coupling::Crude`], which
/// [`resume_overlapping`] resumes.
pub fn resume<C: Clone, E: Persist<Carried = C>>(
    electronic: &mut E,
    files: &Files,
) -> Result<(Ended<C>, Resumed), Error> {
    resume_with(electronic, None, files)
}

/// [`resume`] over a backend with [`Overlaps`], in any mode ([`run_overlapping`]).
pub fn resume_overlapping<C: Clone, E: Persist + Overlaps<Carried = C>>(
    electronic: &mut E,
    files: &Files,
) -> Result<(Ended<C>, Resumed), Error> {
    resume_with(electronic, Some(E::between), files)
}

fn resume_with<C: Clone, E: Persist<Carried = C>>(
    electronic: &mut E,
    between: Option<Between<E>>,
    files: &Files,
) -> Result<(Ended<C>, Resumed), Error> {
    let dir = &files.dir;
    let latest = dir.join(checkpoint::LATEST);
    let (loaded, resumed) = match load(electronic, &latest) {
        Ok(l) => (
            l,
            Resumed {
                from: latest,
                refused: None,
            },
        ),
        Err(refused) => {
            let previous = dir.join(checkpoint::PREVIOUS);
            let l = load(electronic, &previous).map_err(Error::Checkpoint)?;
            (
                l,
                Resumed {
                    from: previous,
                    refused: Some(refused),
                },
            )
        }
    };
    let Loaded {
        mut state,
        kept,
        backend,
        lengths,
    } = loaded;
    electronic
        .state_in(&backend)
        .map_err(|e| Error::Checkpoint(checkpoint::Error::at(&resumed.from, e)))?;
    let mut memo = Memo::new(electronic, between, 0, true);
    check_overlaps(state.settings.mode, &memo);
    let mut output = Output::in_dir(dir);
    output.truncate(lengths).map_err(Error::Checkpoint)?;
    state.output = Some(output);
    (
        memo.ids,
        memo.kept,
        memo.held,
        memo.refused,
        memo.children,
        memo.levels,
        memo.next,
    ) = kept;
    let ended = drive(&mut memo, &mut state, files, &mut |m, s| save(dir, m, s))?;
    Ok((ended, resumed))
}

/// The cache's part of a checkpoint: the TBFs' identities, the kept
/// evaluations, overlaps and refusals, the children's identities, the intervals'
/// levels and the next identity.
type Kept<C> = (
    Vec<Id>,
    Store<C>,
    Held,
    HashMap<(Key, usize), (Vec<f64>, usize)>,
    HashMap<Made, Id>,
    HashMap<usize, usize>,
    Id,
);

/// A checkpoint read back.
struct Loaded<C> {
    state: State<C>,
    kept: Kept<C>,
    backend: Vec<u8>,
    lengths: Lengths,
}

/// Writes the checkpoint of `s` and `memo` into `dir`.
fn save<E: Persist>(dir: &Path, memo: &Memo<'_, E>, s: &State<E::Carried>) -> Result<(), Error> {
    let lengths = match &s.output {
        Some(o) => o.lengths()?,
        None => ([0, 0], None),
    };
    let inner: &E = &*memo.inner;
    let carried = |c: &E::Carried| inner.carried_out(c);
    let mut w = Writer::new(&carried);
    w.field("states", &s.states);
    w.field("settings", &s.settings);
    w.field("n0", &s.n0);
    w.field("at", &s.at);
    w.field("level", &s.level);
    w.field("written", &s.written);
    w.field("populations", &lengths.0[0]);
    w.field("tbfs", &lengths.0[1]);
    if let Some(n) = &lengths.1 {
        w.field("amplitudes", n);
    }
    w.name("backend");
    w.bytes(&inner.state_out());
    w.field("basis", &s.basis);
    w.field("history", &s.history);
    w.field("first", &s.first);
    w.field("track", &s.track);
    w.field("spawns", &s.spawns);
    w.field("refusals", &s.refusals);
    w.field("ids", &memo.ids);
    let mut kept: Vec<_> = memo.kept.iter().collect();
    kept.sort_by(|a, b| a.0.cmp(b.0));
    w.field("kept", &kept.len());
    for ((key, call), (geometry, point, c)) in kept {
        w.field("key", &(*key, *call));
        w.field("geometry", geometry);
        w.field("value", point);
        w.carried(c);
    }
    if s.settings.mode == Coupling::Crude {
        w.field("overlaps", &memo.held);
    }
    w.field("refused", &memo.refused);
    w.field("children", &memo.children);
    w.field("levels", &memo.levels);
    w.field("next", &memo.next);
    w.field("snapshots", &s.snapshots.len());
    for (at, level, (basis, history, first, track, ids)) in &s.snapshots {
        w.field("at", at);
        w.field("level", level);
        w.field("basis", basis);
        w.field("history", history);
        w.field("first", first);
        w.field("track", track);
        w.field("ids", ids);
    }
    w.field("rng", &s.rng);
    w.field("selections", &s.selections);
    w.field("projected", &s.projected);
    w.field("removals", &s.removals);
    checkpoint::save(dir, &w.finish()).map_err(Error::Checkpoint)
}

/// The spawns of the run in `dir` up to its checkpoint, whatever its
/// backend: the latest generation's, or the previous one's if it is refused.
pub fn spawns(dir: &Path) -> Result<Vec<Spawn>, checkpoint::Error> {
    unread(dir).map(|s| s.spawns)
}

/// [`Outcome::removals`] up to the checkpoint, read as [`spawns`] reads it.
pub fn removals(dir: &Path) -> Result<Vec<Removed>, checkpoint::Error> {
    unread(dir).map(|s| s.removals)
}

/// The state of the checkpoint in `dir`, or of the one before it.
fn unread(dir: &Path) -> Result<State<()>, checkpoint::Error> {
    /// A backend that only reads a checkpoint, its carried state unread.
    struct Unread;
    impl Electronic for Unread {
        type Carried = ();
        fn evaluate(
            &mut self,
            _: &[f64],
            _: &Want,
            _: Option<&()>,
        ) -> Result<(Point, ()), electronic::Error> {
            unreachable!("reading a checkpoint evaluates nothing")
        }
    }
    impl Persist for Unread {
        fn carried_out(&self, _: &()) -> Vec<u8> {
            vec![]
        }
        fn carried_in(&self, _: &[u8]) -> Result<(), String> {
            Ok(())
        }
    }
    load(&Unread, &dir.join(checkpoint::LATEST))
        .or_else(|e| load(&Unread, &dir.join(checkpoint::PREVIOUS)).map_err(|_| e))
        .map(|l| l.state)
}

/// Reads the checkpoint at `path`.
fn load<E: Persist>(electronic: &E, path: &Path) -> Result<Loaded<E::Carried>, checkpoint::Error> {
    let body = checkpoint::body(path)?;
    let carried = |b: &[u8]| electronic.carried_in(b);
    let mut r = Reader::new(&body, &carried);
    let read = |r: &mut Reader<'_, E::Carried>| -> Result<Loaded<E::Carried>, String> {
        let states = r.field("states")?;
        let settings = r.field("settings")?;
        let n0 = r.field("n0")?;
        let at = r.field("at")?;
        let level = r.field("level")?;
        let written = r.field("written")?;
        let two = [r.field("populations")?, r.field("tbfs")?];
        let lengths = (two, r.optional("amplitudes")?);
        r.name("backend")?;
        let backend = r.bytes()?;
        let basis = r.field("basis")?;
        let history = r.field("history")?;
        let first = r.field("first")?;
        let track = r.field("track")?;
        let spawns = r.field("spawns")?;
        let refusals = r.field("refusals")?;
        let ids = r.field("ids")?;
        let count: usize = r.field("kept")?;
        let mut kept = HashMap::with_capacity(count);
        for _ in 0..count {
            let key: (Key, usize) = r.field("key")?;
            let geometry = r.field("geometry")?;
            let point: Point = r.field("value")?;
            kept.insert(key, (geometry, point, r.carried()?));
        }
        let held = r.optional("overlaps")?.unwrap_or_default();
        let refused = r.field("refused")?;
        let children = r.field("children")?;
        let levels = r.field("levels")?;
        let next = r.field("next")?;
        let count: usize = r.field("snapshots")?;
        let mut snapshots = Vec::with_capacity(count);
        for _ in 0..count {
            snapshots.push((
                r.field("at")?,
                r.field("level")?,
                (
                    r.field("basis")?,
                    r.field("history")?,
                    r.field("first")?,
                    r.field("track")?,
                    r.field("ids")?,
                ),
            ));
        }
        let rng = r.field("rng")?;
        let selections = r.field("selections")?;
        let projected = r.field("projected")?;
        let removals = r.optional("removals")?.unwrap_or_default();
        r.end()?;
        Ok(Loaded {
            state: State {
                states,
                settings,
                n0,
                at,
                level,
                basis,
                history,
                first,
                track,
                spawns,
                refusals,
                snapshots,
                written,
                output: None,
                rng,
                selections,
                projected,
                removals,
            },
            kept: (ids, kept, held, refused, children, levels, next),
            backend,
            lengths,
        })
    };
    read(&mut r).map_err(|e| checkpoint::Error::at(path, e))
}

impl<C> Field<C> for Settings {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.field("mode", &self.mode);
        w.field("spawning", &self.spawning);
        w.field("dt", &self.dt);
        w.field("time", &self.time);
        w.field("elements", &self.elements);
        w.field("substeps", &self.substeps);
        w.field("refine", &self.refine);
        w.field("selection", &self.selection);
        w.field("propagator", &self.propagator);
        w.field("prune", &self.prune);
        w.field("flip", &self.flip);
        w.field("field", &self.field);
        w.field("norm_step", &self.norm_step);
        w.field("norm_run", &self.norm_run);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok(Settings {
            mode: r.field("mode")?,
            spawning: r.field("spawning")?,
            dt: r.field("dt")?,
            time: r.field("time")?,
            elements: r.field("elements")?,
            substeps: r.field("substeps")?,
            refine: r.field("refine")?,
            selection: r.field("selection")?,
            propagator: r.field("propagator")?,
            prune: r.optional("prune")?.flatten(),
            flip: r.optional("flip")?.unwrap_or_default(),
            field: r.optional("field")?.flatten(),
            norm_step: r.optional("norm_step")?.flatten(),
            norm_run: r.optional("norm_run")?.flatten(),
        })
    }
}

impl<C> Field<C> for Watch {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.values.put(w);
        self.entry.put(w);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok(Watch {
            values: Field::get(r)?,
            entry: Field::get(r)?,
        })
    }
}

impl<C> Field<C> for Track {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.field("drift", &self.drift);
        w.field("bound", &self.bound);
        w.field("previous", &self.previous);
        w.field("overlapped", &self.overlapped);
        w.field("rejections", &self.rejections);
        w.field("pruned", &self.pruned);
        w.field("dead", &self.dead);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok(Track {
            drift: r.field("drift")?,
            bound: r.field("bound")?,
            previous: r.field("previous")?,
            overlapped: r.field("overlapped")?,
            rejections: r.field("rejections")?,
            projected: vec![],
            pruned: r.optional("pruned")?.unwrap_or_default(),
            dead: r.optional("dead")?.unwrap_or_default(),
        })
    }
}

impl<C> Field<C> for Tick {
    fn put(&self, w: &mut Writer<'_, C>) {
        (self.n, self.level, self.at).put(w);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let (n, level, at) = Field::get(r)?;
        Ok(Tick { n, level, at })
    }
}

impl<C> Field<C> for Key {
    fn put(&self, w: &mut Writer<'_, C>) {
        match *self {
            Key::Tbf {
                id,
                point,
                level,
                sub,
            } => {
                w.token("Tbf");
                (id, point, level, sub).put(w);
            }
            Key::Pair {
                bra,
                ket,
                point,
                level,
                at,
            } => {
                w.token("Pair");
                (bra, ket, point).put(w);
                (level, at).put(w);
            }
            Key::Spawn {
                parent,
                state,
                point,
                level,
            } => {
                w.token("Spawn");
                (parent, state, point, level).put(w);
            }
            Key::Back { child, point } => {
                w.token("Back");
                (child, point).put(w);
            }
            Key::Path { bra, child, point } => {
                w.token("Path");
                (bra, child, point).put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "Tbf" => {
                let (id, point, level, sub) = Field::get(r)?;
                Ok(Key::Tbf {
                    id,
                    point,
                    level,
                    sub,
                })
            }
            "Pair" => {
                let (bra, ket, point) = Field::get(r)?;
                let (level, at) = Field::get(r)?;
                Ok(Key::Pair {
                    bra,
                    ket,
                    point,
                    level,
                    at,
                })
            }
            "Spawn" => {
                let (parent, state, point, level) = Field::get(r)?;
                Ok(Key::Spawn {
                    parent,
                    state,
                    point,
                    level,
                })
            }
            "Back" => {
                let (child, point) = Field::get(r)?;
                Ok(Key::Back { child, point })
            }
            "Path" => {
                let (bra, child, point) = Field::get(r)?;
                Ok(Key::Path { bra, child, point })
            }
            t => Err(format!("unknown key {t:?}")),
        }
    }
}

/// A standard normal deviate, by Box–Muller.
fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// A TBF centre drawn from `packet`'s Wigner distribution,
/// `∝ exp(−2α (r − R_0)² − (p − P_0)²/(2α))` per coordinate: normal with
/// standard deviations `1/(2√α)` in position and `√α` in momentum
/// (`note.md` §9). Zero phase, `packet`'s widths.
pub fn wigner(rng: &mut ChaCha8Rng, packet: &Packet) -> Gaussian {
    let mut centre = vec![];
    let mut momentum = vec![];
    for ((r, p), a) in packet
        .centre
        .iter()
        .zip(&packet.momentum)
        .zip(&packet.alpha)
    {
        centre.push(r + normal(rng) / (2.0 * a.sqrt()));
        momentum.push(p + normal(rng) * a.sqrt());
    }
    Gaussian::new(centre, momentum, 0.0, packet.alpha.clone())
}

/// A pool of `threads` threads for [`ensemble`]; 0 takes rayon's default
/// count (the machine's cores). The results do not depend on it.
///
/// # Panics
///
/// If the pool cannot be built.
pub fn pool(threads: usize) -> Arc<ThreadPool> {
    Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool"),
    )
}

/// An [`Electronic`] that counts its calls: every evaluation, those that
/// asked for a coupling vector (`Want::couplings` not empty) and, apart from
/// both, the overlaps between two carried points ([`Overlaps::between`]).
#[derive(Clone, Debug)]
pub struct Counted<E> {
    /// The backend.
    pub inner: E,
    /// The counts so far.
    pub count: Evaluations,
}

/// How many electronic-structure evaluations a run made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evaluations {
    /// Every evaluation.
    pub total: usize,
    /// Those that asked for at least one coupling vector `d_IJ`.
    pub coupling: usize,
    /// The calls of [`Overlaps::between`], which are no evaluations: neither
    /// count above holds them.
    pub overlaps: usize,
}

impl Evaluations {
    /// One evaluation more, for `want`.
    fn add(&mut self, want: &Want) {
        self.total += 1;
        self.coupling += usize::from(!want.couplings.is_empty());
    }
}

impl<E> Counted<E> {
    /// `inner`, with no call counted yet.
    pub fn new(inner: E) -> Self {
        Counted {
            inner,
            count: Evaluations::default(),
        }
    }
}

impl<E: Electronic> Electronic for Counted<E> {
    type Carried = E::Carried;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(Point, Self::Carried), electronic::Error> {
        self.count.add(want);
        self.inner.evaluate(geometry, want, carried)
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.inner.derivative_coupled(i, j)
    }

    /// Counts the requests answered, an error among them.
    fn evaluate_batch(
        &mut self,
        requests: &[Request<'_, Self::Carried>],
    ) -> Vec<Result<(Point, Self::Carried), electronic::Error>> {
        let made = self.inner.evaluate_batch(requests);
        for (request, _) in requests.iter().zip(&made) {
            self.count.add(request.want);
        }
        made
    }
}

impl<E: Overlaps> Overlaps for Counted<E> {
    fn between(
        &mut self,
        a: &Self::Carried,
        b: &Self::Carried,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        self.count.overlaps += 1;
        self.inner.between(a, b)
    }
}

/// The counts are state: a resumed run's counts continue the stopped run's.
impl<E: Persist> Persist for Counted<E> {
    fn carried_out(&self, carried: &Self::Carried) -> Vec<u8> {
        self.inner.carried_out(carried)
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Self::Carried, String> {
        self.inner.carried_in(bytes)
    }

    fn state_out(&self) -> Vec<u8> {
        let mut out = (self.count.total as u64).to_le_bytes().to_vec();
        out.extend((self.count.coupling as u64).to_le_bytes());
        out.extend((self.count.overlaps as u64).to_le_bytes());
        out.extend(self.inner.state_out());
        out
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() < 24 {
            return Err(format!("{} bytes of counts, not 24", bytes.len()));
        }
        let count = |k: usize| u64::from_le_bytes(bytes[8 * k..8 * k + 8].try_into().unwrap());
        self.inner.state_in(&bytes[24..])?;
        self.count = Evaluations {
            total: count(0) as usize,
            coupling: count(1) as usize,
            overlaps: count(2) as usize,
        };
        Ok(())
    }
}

/// One TBF at `gaussian` on `state` with `c = 1`, as a basis in
/// `settings.mode` over `states` states: in mode `Vector` storing the pairs
/// [`couplings`] gives; its pair elements by `settings.elements`, its
/// amplitude step by `settings.substeps` and `settings.propagator`, a root flip
/// as `settings.flip` says, under `settings.field`. `masses[k]` is the mass of
/// coordinate k.
///
/// # Panics
///
/// As [`Tbf::new`], [`Basis::with_substeps`] and [`Basis::with_propagator`],
/// or if the field has a number that is not finite or no positive duration.
pub fn alone<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    gaussian: Gaussian,
    state: usize,
    masses: &[f64],
    states: usize,
    settings: &Settings,
) -> Result<Basis<C>, Error> {
    let c = stored(electronic, state, states, settings.mode);
    let tbf = match settings.field {
        Some(_) => Tbf::new(&mut Lit(electronic), gaussian, state, masses, c),
        None => Tbf::new(electronic, gaussian, state, masses, c),
    };
    let tbf = tbf.map_err(Error::Start)?;
    let one = vec![Complex64::new(1.0, 0.0)];
    let basis = Basis::new(vec![tbf], one, settings.mode)
        .with_elements(settings.elements)
        .with_substeps(settings.substeps)
        .with_propagator(settings.propagator)
        .with_flip(settings.flip);
    Ok(match settings.field {
        Some(field) => basis.with_field(field),
        None => basis,
    })
}

/// The halvings of the way from one member of a [`swarm`] to the next
/// before their relative signs are refused.
const HALVINGS: usize = 5;

/// `swarm`'s members on `state` with its amplitudes, as a basis in
/// `settings`' mode, [`alone`]'s sibling for a coherent start.
///
/// The members share one sign convention, the first's, which every mode's
/// elements between TBFs on different states and `S` itself need: each
/// member continues the nearest one already placed, its states' signs fixed
/// by their overlap with that one's as along a step, at one evaluation a
/// member. Where a state overlaps by less than [`basis::CENTROID_SIGN`] the
/// straight way between the two is halved, up to 5 times, with an
/// evaluation at each point; signs still undecided are refused
/// ([`trajectory::Error::RootFlip`]). About an intersection no convention is
/// single-valued, and the members' is that of the straight ways taken. Being
/// related, they also run under [`Elements::Centres`] in mode `Vector`,
/// which [`Basis::with_elements`] refuses to several unrelated TBFs.
///
/// The swarm's captured fraction is the norm of its nuclear functions. In
/// mode [`Coupling::Crude`] `S` also holds the overlap of the members'
/// electronic states, so the norm a run starts from is another.
///
/// Under [`Propagator::Midpoint`] a swarm whose `S` has an eigenvalue under
/// [`basis::ILL_CONDITIONED`] is refused at its first step.
///
/// # Panics
///
/// As [`alone`], or if the settings' cut is not the one `swarm` was
/// expanded with: its captured fraction would not be the run's.
pub fn swarm<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    swarm: &Swarm,
    state: usize,
    masses: &[f64],
    states: usize,
    settings: &Settings,
) -> Result<Basis<C>, Error> {
    if let Propagator::Orthonormal { cut } = settings.propagator {
        assert_eq!(cut, swarm.cut, "the settings' cut is the swarm's");
    }
    let first = swarm.members[0].clone();
    let mut basis = alone(electronic, first, state, masses, states, settings)?;
    for g in &swarm.members[1..] {
        let away = |t: &Tbf<C>| -> f64 {
            let at = &t.gaussian().centre;
            (at.iter().zip(&g.centre).zip(&g.width))
                .map(|((a, b), w)| w * (a - b).powi(2))
                .sum()
        };
        let nearest = (basis.tbfs().iter())
            .min_by(|a, b| away(a).total_cmp(&away(b)))
            .expect("the first member");
        let pairs = stored(electronic, state, states, settings.mode);
        let mut tbf =
            joined(electronic, nearest, g.clone(), pairs, HALVINGS).map_err(Error::Start)?;
        // No step ends here: mode `Overlap` would read one from it.
        tbf.point.overlap = None;
        basis.add(tbf);
    }
    basis.amplitudes = swarm.amplitudes.clone();
    // The members have amplitudes now, so mode `Crude`'s `S` is to be
    // assembled before a norm reads it.
    basis.coupled = None;
    Ok(basis)
}

/// A TBF at `gaussian` in `from`'s convention and on its state, storing
/// `couplings`, by way of up to `2^halvings − 1` points between them.
fn joined<C, E: Electronic<Carried = C>>(
    electronic: &mut E,
    from: &Tbf<C>,
    gaussian: Gaussian,
    couplings: Vec<(usize, usize)>,
    halvings: usize,
) -> Result<Tbf<C>, trajectory::Error> {
    let made = from.followed(
        electronic,
        gaussian.clone(),
        from.state(),
        couplings.clone(),
    );
    let undecided = match made {
        Ok(tbf) => {
            let overlap = tbf.point().overlap.as_ref().expect("a continued point's");
            let weak = (0..overlap.len()).find(|&k| overlap[k][k] < basis::CENTROID_SIGN);
            match weak {
                None => return Ok(tbf),
                Some(state) => trajectory::Error::RootFlip {
                    state,
                    overlap: overlap[state][state],
                },
            }
        }
        Err(e @ trajectory::Error::RootFlip { .. }) => e,
        Err(e) => return Err(e),
    };
    if halvings == 0 {
        return Err(undecided);
    }
    let mut middle = gaussian.clone();
    for (x, y) in middle.centre.iter_mut().zip(&from.gaussian().centre) {
        *x = 0.5 * (*x + y);
    }
    let middle = joined(electronic, from, middle, vec![], halvings - 1)?;
    joined(electronic, &middle, gaussian, couplings, halvings - 1)
}

/// The runs of an ensemble and their mean.
#[derive(Clone, Debug)]
pub struct Ensemble<C> {
    /// One per sample, in the order drawn.
    pub outcomes: Vec<Outcome<C>>,
    /// The evaluations each sample's run made, its initial TBF's included.
    pub evaluations: Vec<Evaluations>,
    /// The mean over the samples of each state's normalized population.
    pub populations: Vec<f64>,
}

/// How the starts of independent samples are drawn, with the seeds of their
/// backends' state signs; the two seedings the binaries' numbers were taken
/// with. The first n samples are those of any larger set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draws {
    /// One stream of the seed drawn through by the samples in turn; sample
    /// k's signs from the seed + 1 + k. A bare seed is this.
    InTurn(u64),
    /// Sample k on stream k of the seed, its signs from the seed + k.
    Streams(u64),
}

impl From<u64> for Draws {
    fn from(seed: u64) -> Self {
        Draws::InTurn(seed)
    }
}

impl Draws {
    /// Sample `index`'s centre, from `packet`'s Wigner distribution
    /// ([`wigner`]), and its backend's signs.
    pub fn sample(self, index: u64, packet: &Packet) -> (Gaussian, Signs) {
        match self {
            Draws::InTurn(seed) => {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                for _ in 0..index {
                    wigner(&mut rng, packet);
                }
                let signs = Signs::Seeded(seed + 1 + index);
                (wigner(&mut rng, packet), signs)
            }
            Draws::Streams(seed) => {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(index);
                (wigner(&mut rng, packet), Signs::Seeded(seed + index))
            }
        }
    }
}

/// A model [`ensemble`] runs over: an [`Lvc`], or a two-state [`Diabatic`]
/// of one mass by its closed form.
pub trait Sampled {
    /// Its backend.
    type Backend: Overlaps<Carried: Clone + Send>;

    /// The backend, its signs as `signs` says.
    fn backend(&self, signs: Signs) -> Self::Backend;

    /// The number of states.
    fn states(&self) -> usize;

    /// The mass of each coordinate.
    fn masses(&self) -> Vec<f64>;

    /// The curvature common to every state that mode [`Coupling::Crude`]'s
    /// elements are given ([`Basis::with_curvature`]); by default none.
    fn curvature(&self) -> Option<Vec<f64>> {
        None
    }
}

impl<M: Diabatic + Clone> Sampled for M {
    type Backend = Surrogate<M>;

    fn backend(&self, signs: Signs) -> Surrogate<M> {
        Surrogate::new(self.clone(), signs)
    }

    fn states(&self) -> usize {
        2
    }

    fn masses(&self) -> Vec<f64> {
        vec![self.mass(); self.dim()]
    }
}

impl Sampled for Lvc {
    type Backend = LvcSurrogate;

    fn backend(&self, signs: Signs) -> LvcSurrogate {
        LvcSurrogate::new(self.clone(), signs)
    }

    fn states(&self) -> usize {
        self.states()
    }

    fn masses(&self) -> Vec<f64> {
        self.masses().to_vec()
    }

    fn curvature(&self) -> Option<Vec<f64>> {
        Some(self.k().to_vec())
    }
}

/// What [`ensemble`] returns over the model `M`.
type Average<M> = Ensemble<<<M as Sampled>::Backend as Electronic>::Carried>;

/// `samples` TBFs drawn from `packet`'s Wigner distribution as `draws` says (a
/// bare seed is [`Draws::InTurn`]), each with `c = 1` on `packet.state`
/// ([`alone`]), run on `model`'s states and averaged (`note.md` §9). The starts
/// depend on `draws` and `packet` only, so every setting sees the same initial
/// conditions. The samples run at once on `pool`, each with its own
/// backend, collected by index: the result does not depend on the pool's
/// thread count.
pub fn ensemble<M: Sampled + Sync>(
    model: &M,
    packet: &Packet,
    samples: usize,
    draws: impl Into<Draws>,
    settings: &Settings,
    pool: &Arc<ThreadPool>,
) -> Result<Average<M>, Error> {
    let draws: Draws = draws.into();
    let (states, masses) = (model.states(), model.masses());
    let curvature = (model.curvature()).filter(|_| settings.mode == Coupling::Crude);
    let runs: Vec<Result<_, Error>> = pool.install(|| {
        (0..samples as u64)
            .into_par_iter()
            .map(|k| {
                // Sample k's selections draw on stream k.
                let settings = &Settings {
                    selection: settings.selection.map(|rule| rule.on(k)),
                    ..*settings
                };
                let (g, signs) = draws.sample(k, packet);
                let mut s = Counted::new(model.backend(signs));
                let mut basis = alone(&mut s, g, packet.state, &masses, states, settings)?;
                if let Some(k) = &curvature {
                    basis = basis.with_curvature(k.clone());
                }
                let outcome = run_overlapping(&mut s, basis, states, settings)?;
                Ok((outcome, s.count))
            })
            .collect()
    });
    let mut outcomes = vec![];
    let mut evaluations = vec![];
    let mut populations = vec![0.0; states];
    for r in runs {
        let (outcome, count) = r?;
        for (sum, p) in populations.iter_mut().zip(outcome.populations(states)) {
            *sum += p / samples as f64;
        }
        outcomes.push(outcome);
        evaluations.push(count);
    }
    Ok(Ensemble {
        outcomes,
        evaluations,
        populations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::Eigenvectors;
    use crate::field::Envelope;
    use crate::initial::{self, Placement};
    use crate::lvc::Vectors;
    use crate::model::Cut;
    use crate::spawn::Beside;

    /// The issue's gated bars other than the population, on a reduced
    /// ensemble (4 samples, the binary's seed, dt = 2 to t = 900) so that it
    /// runs in debug: both cuts, both modes, direction `d`, the pair elements
    /// at the centroid and by quadrature (#5009).
    ///
    /// - Every child's classical energy is its parent's within the issue's
    ///   1e-10; `β` is solved from the energies at the point, so the error is
    ///   rounding in `|P|² ≈ 600`, about 1e-16 (`spawn`'s tests).
    /// - The norm `c†Sc` is conserved within #4960's 1e-12: each run holds one
    ///   TBF per state (checked), so `S = 1`, `M` is Hermitian (the
    ///   quadrature's `H` as much as the centroid's: each element below the
    ///   diagonal is the conjugate of its mirror) and the
    ///   midpoint exponential unitary; what is left is rounding, about ε per
    ///   step over 450 steps.
    /// - The child's classical energy along its back-propagation stays within
    ///   velocity Verlet's leading-order estimate (#4959, [`spawn::Back`]),
    ///   and the back-propagation reaches before the maximum.
    #[test]
    fn spawning_on_the_cuts_conserves_energy_and_norm() {
        let packet = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let cases = [Cut::WIDE, Cut::NARROW].into_iter().flat_map(|cut| {
            [Coupling::Vector, Coupling::Overlap]
                .into_iter()
                .flat_map(move |mode| {
                    [Elements::Centroid, Elements::Quadrature(7)]
                        .into_iter()
                        .map(move |elements| (cut, mode, elements))
                })
        });
        for (cut, mode, elements) in cases {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 900.0,
                elements,
                substeps: 1,
                refine: None,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let e = ensemble(&cut, &packet, 4, 4961, &settings, &pool(2)).unwrap();
            for o in &e.outcomes {
                assert_eq!(o.spawns.len(), 1, "{:?}", o.spawns);
                let s = &o.spawns[0];
                assert!(s.energy_error.abs() <= 1e-10, "{s:?}");
                assert_eq!((s.parent, s.child, s.state), (0, 1, 0));
                // The spawn is at the passage, x ≈ 0 near t ≈ 400.
                assert!((300.0..500.0).contains(&s.time), "{s:?}");
                assert!(s.back.steps > 0 && s.joined < s.time, "{s:?}");
                assert_eq!(s.joined, s.time - 2.0 * s.back.steps as f64);
                assert!(s.back.energy_excursion <= s.back.verlet_bar, "{s:?}");
                let states: Vec<usize> = o.basis.tbfs().iter().map(|t| t.state()).collect();
                assert_eq!(states, vec![1, 0]);
                assert!(
                    o.norm_drift <= 1e-12,
                    "{mode:?} {elements:?}: {:e}",
                    o.norm_drift
                );
                assert!(o.populations(2)[0] > 0.0);
            }
            let total: f64 = e.populations.iter().sum();
            assert!((total - 1.0).abs() <= 1e-12, "{total}");
        }
    }

    /// With a threshold low enough that the parent stays coupled after its
    /// child has moved off (`Λ_spawn = 4e-5`, a 250th of the wide cut's peak),
    /// repeated spawning adds children at the point they join, with no
    /// back-propagation (a child, still coupled far from the spike, may then
    /// spawn back onto the upper state); without it the run makes one. One
    /// TBF at the packet's centre, dt = 2.
    #[test]
    fn repeated_spawning_adds_children_while_coupled() {
        let packet = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let mut counts = vec![];
        for repeated in [false, true] {
            let settings = Settings {
                mode: Coupling::Overlap,
                spawning: Spawning {
                    threshold: 4e-5,
                    repeated,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 900.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(7));
            let g = Gaussian::new(
                packet.centre.clone(),
                packet.momentum.clone(),
                0.0,
                packet.alpha.clone(),
            );
            let tbf = Tbf::new(&mut s, g, 1, &[Cut::WIDE.mass()], vec![]).unwrap();
            let basis = Basis::new(vec![tbf], vec![Complex64::new(1.0, 0.0)], settings.mode);
            let o = run(&mut s, basis, 2, &settings).unwrap();
            assert!(o.norm_drift <= o.norm_bound + 1e-12, "{o:?}");
            for sp in &o.spawns[1..] {
                assert_eq!(sp.joined, sp.time, "{sp:?}");
                assert_eq!(sp.back.steps, 0);
                assert!(sp.energy_error.abs() <= 1e-10, "{sp:?}");
            }
            println!(
                "repeated {repeated}: {} spawns, |Δnorm| {:e}",
                o.spawns.len(),
                o.norm_drift
            );
            counts.push(o.spawns.len());
        }
        assert_eq!(counts[0], 1);
        assert!(counts[1] > 1, "{counts:?}");
    }

    /// #7072: [`Spawning::repeats`] and [`Spawning::overlap_cap`] on the run above.
    /// Unset, or set to what they replace, they change nothing; at no repeat the run
    /// is the one with [`Spawning::repeated`] off, at `n` the parent's one region has
    /// the unbounded run's first `n`, and stopped within the region after
    /// that and resumed it makes no other. A larger overlap makes more, each parent's
    /// next sooner.
    #[test]
    fn a_region_makes_as_many_repeats_as_asked() {
        let ran = |set: &dyn Fn(&mut Spawning), stop: Option<(&Path, usize)>| {
            let mut settings = Settings {
                mode: Coupling::Overlap,
                spawning: Spawning {
                    threshold: 4e-5,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 900.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            set(&mut settings.spawning);
            let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(7));
            let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
            let b = alone(&mut s, g, 1, &[Cut::WIDE.mass()], 2, &settings).unwrap();
            let Some((dir, stop)) = stop else {
                return run(&mut s, b, 2, &settings).unwrap();
            };
            let files = |stop| Files {
                dir: dir.to_owned(),
                every: 10,
                stop,
                deadline: None,
                stop_file: None,
            };
            let ended = start_overlapping(&mut s, b, 2, &settings, &files(Some(stop))).unwrap();
            assert!(matches!(ended, Ended::Stopped { point, .. } if point == stop));
            let mut other = Surrogate::new(Cut::WIDE, Signs::Seeded(8));
            let Ended::Done(o) = resume_overlapping(&mut other, &files(None)).unwrap().0 else {
                panic!("no stop");
            };
            *o
        };
        let of_parent = |o: &Outcome<_>| -> Vec<f64> {
            (o.spawns[1..].iter().filter(|s| s.parent == 0))
                .map(|s| s.time)
                .collect()
        };
        let plain = ran(&|_| (), None);
        let far = of_parent(&plain);
        same(&ran(&|s| s.repeats = Some(1000), None), &plain);
        same(
            &ran(&|s| s.overlap_cap = Some(spawn::OVERLAP_CAP), None),
            &plain,
        );
        let none = ran(&|s| s.repeated = false, None);
        same(&ran(&|s| s.repeats = Some(0), None), &none);

        let near = of_parent(&ran(&|s| s.overlap_cap = Some(0.9), None));
        println!("repeats of the parent at {far:?}, at an overlap of 0.9 at {near:?}");
        assert!(!far.is_empty() && near.len() > 2 && near[0] < far[0]);
        let two = |s: &mut Spawning| (s.overlap_cap, s.repeats) = (Some(0.9), Some(2));
        let twice = ran(&two, None);
        assert_eq!(of_parent(&twice), near[..2]);
        let dir = std::env::temp_dir().join(format!("fb-aims-7072-{}", std::process::id()));
        let between = (near[1] + 0.5 * (near[2] - near[1])) / 2.0;
        same(&ran(&two, Some((&dir, between as usize))), &twice);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// On the cone at zero offset, the TBFs nearest the intersection: two
    /// samples of the `cone` binary's packet, both modes, direction `d`. Every
    /// run spawns, repeatedly (several TBFs share a state, so `S ≠ 1`), and
    /// its norm stays within the integrator's bound ([`Outcome::norm_bound`],
    /// #4960's bar) plus 1e-12 of rounding; every child's energy is its
    /// parent's within 1e-10 and its back-propagation within Verlet's estimate.
    #[test]
    fn spawning_on_the_cone_conserves_norm_within_its_bound() {
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, 0.0],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let e = ensemble(
                &crate::model::Cone::STANDARD,
                &packet,
                2,
                4962,
                &settings,
                &pool(2),
            )
            .unwrap();
            for o in &e.outcomes {
                assert!(o.spawns.len() > 1, "{mode:?}: {:?}", o.spawns);
                assert!(
                    o.norm_drift <= o.norm_bound + 1e-12,
                    "{mode:?}: drift {:e}, bound {:e}",
                    o.norm_drift,
                    o.norm_bound
                );
                for s in &o.spawns {
                    assert!(s.energy_error.abs() <= 1e-10, "{s:?}");
                    assert!(s.back.energy_excursion <= s.back.verlet_bar, "{s:?}");
                }
                println!(
                    "{mode:?}: {} spawns, drift {:e} within {:e}",
                    o.spawns.len(),
                    o.norm_drift,
                    o.norm_bound
                );
            }
        }
    }

    /// #5422: the amplitude substeps are second order in the substep. On the
    /// cone at an offset of one width (seed 4962, mode `Vector`, spawning
    /// on, dt = 2 to t = 600) the TBFs' motion does not depend on the
    /// amplitudes, so every substep count sees the same matrices (checked:
    /// the same spawns and TBFs); the final amplitudes at n = 2, 4, 8, 16
    /// against n = 1024 fall by 3 to 5 per doubling (4: the substeps'
    /// Magnus commutator term is `(Δt/n)²/12` of `[M_n, M_{n+1}]/n` each),
    /// and the norm's drift is within [`Outcome::norm_bound`] at each n.
    #[test]
    fn substeps_converge_at_second_order() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone);
        let go = |substeps| {
            let settings = Settings {
                mode: Coupling::Vector,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps,
                refine: None,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let mut s = Surrogate::new(model, Signs::Seeded(4963));
            let b = alone(&mut s, g.clone(), 1, &masses, 2, &settings).unwrap();
            run(&mut s, b, 2, &settings).unwrap()
        };
        let reference = go(1024);
        assert!(reference.spawns.len() > 1, "{:?}", reference.spawns);
        let mut errors = vec![];
        for n in [2, 4, 8, 16] {
            let o = go(n);
            assert_eq!(o.spawns, reference.spawns, "n = {n}");
            for (x, y) in o.basis.tbfs().iter().zip(reference.basis.tbfs()) {
                assert_eq!(x.gaussian(), y.gaussian(), "n = {n}");
            }
            assert!(
                o.norm_drift <= o.norm_bound,
                "n = {n}: drift {:e}, bound {:e}",
                o.norm_drift,
                o.norm_bound
            );
            let error = o
                .basis
                .amplitudes()
                .iter()
                .zip(reference.basis.amplitudes())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, f64::max);
            println!(
                "n = {n}: amplitude error {error:e}, drift {:e} within {:e}",
                o.norm_drift, o.norm_bound
            );
            errors.push(error);
        }
        for w in errors.windows(2) {
            let ratio = w[0] / w[1];
            assert!((3.0..=5.0).contains(&ratio), "{errors:?}: ratio {ratio}");
        }
    }

    /// The cone at an offset of one width, dt = 2 to t = 600, spawning on
    /// (seed 4962, as [`substeps_converge_at_second_order`]): the outcome in
    /// `mode` with `propagator` at `substeps`, `copies` of the initial TBF
    /// sharing its amplitude, each a few ulp from the last.
    fn at_one_width(
        mode: Coupling,
        substeps: usize,
        propagator: Propagator,
        copies: usize,
    ) -> Outcome<Eigenvectors> {
        at_one_width_within(mode, substeps, propagator, copies, [None; 2]).unwrap()
    }

    /// [`at_one_width`] under [`Settings::norm_step`] and [`Settings::norm_run`].
    fn at_one_width_within(
        mode: Coupling,
        substeps: usize,
        propagator: Propagator,
        copies: usize,
        bounds: [Option<f64>; 2],
    ) -> Result<Outcome<Eigenvectors>, Error> {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone);
        let settings = Settings {
            mode,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps,
            refine: None,
            selection: None,
            prune: None,
            propagator,
            flip: Default::default(),
            field: None,
            norm_step: bounds[0],
            norm_run: bounds[1],
        };
        let mut s = Surrogate::new(model, Signs::Seeded(4963));
        let first = alone(&mut s, g, 1, &masses, 2, &settings).unwrap().tbfs()[0].clone();
        let tbfs = (0..copies)
            .map(|k| {
                let mut t = first.clone();
                t.gaussian.centre[0] *= 1.0 + 4.0 * k as f64 * f64::EPSILON;
                t
            })
            .collect();
        let c = vec![Complex64::new(1.0 / copies as f64, 0.0); copies];
        let b = Basis::new(tbfs, c, mode)
            .with_substeps(substeps)
            .with_propagator(propagator);
        run(&mut s, b, 2, &settings)
    }

    /// #6210: with no direction under the cut, [`Propagator::Orthonormal`]
    /// keeps the norm on the cone at one width within the issue's 1e-12, in
    /// both modes at 1 to 16 substeps, where the default's drift is above
    /// 1e-6, and makes the default's spawns. It is second order in the
    /// substep: the amplitudes' error against 1024 substeps falls by 3 to 5
    /// a halving. A debug build takes 64 for the reference, for its time:
    /// an error is then `1/n² − 1/64²` of the same term, whose last ratio is 4.2.
    #[test]
    fn the_orthonormal_step_keeps_the_norm_on_the_cone() {
        let propagator = Propagator::Orthonormal { cut: 1e-8 };
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let default = at_one_width(mode, 1, Propagator::Midpoint, 1);
            println!(
                "{mode:?}: {} spawns, smallest eigenvalue {:e}, default's drift {:e}",
                default.spawns.len(),
                default.basis.record().smallest_eigenvalue,
                default.norm_drift
            );
            assert!(default.norm_drift > 1e-6);
            let runs = [1, 2, 4, 8, 16].map(|n| at_one_width(mode, n, propagator, 1));
            for o in &runs {
                assert_eq!(o.spawns, default.spawns);
                assert_eq!(o.projected, vec![]);
                assert_eq!(o.norm_bound, 0.0);
                println!("{} substeps: drift {:e}", o.basis.substeps(), o.norm_drift);
                assert!(o.norm_drift <= 1e-12, "{:e}", o.norm_drift);
            }
            let finest = if cfg!(debug_assertions) { 64 } else { 1024 };
            let reference = at_one_width(mode, finest, propagator, 1);
            let errors = runs.map(|o| {
                (o.basis.amplitudes().iter())
                    .zip(reference.basis.amplitudes())
                    .map(|(a, b)| (a - b).norm())
                    .fold(0.0, f64::max)
            });
            println!("amplitude errors against {finest} substeps {errors:?}");
            for w in errors.windows(2) {
                let ratio = w[0] / w[1];
                assert!((3.0..=5.0).contains(&ratio), "{errors:?}: ratio {ratio}");
            }
        }
    }

    /// #6210: the same run from the initial TBF twice, the second a few ulp
    /// away, and half the amplitude on each. The default refuses it; under
    /// [`Propagator::Orthonormal`] it runs, spawning as the run without the
    /// duplicate does (the duplicate's own children, found over the first's,
    /// are refused), leaves one direction out of every step and gives the
    /// same amplitudes, the pair's summed, populations and norm within the
    /// issue's 1e-10.
    #[test]
    fn a_duplicated_tbf_changes_nothing() {
        let propagator = Propagator::Orthonormal { cut: 1e-8 };
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let one = at_one_width(mode, 1, propagator, 1);
            let two = at_one_width(mode, 1, propagator, 2);
            assert_eq!(two.spawns.len(), one.spawns.len());
            assert_eq!(two.projected.len(), 300);
            assert!(two.projected.iter().all(|(_, p)| p.directions == 1));
            let lost: f64 = two.projected.iter().map(|(_, p)| p.norm).sum();
            let apart = (one.basis.populations(2).iter())
                .zip(two.basis.populations(2))
                .map(|(a, b)| (a - b).abs())
                .fold((one.basis.norm() - two.basis.norm()).abs(), f64::max);
            let (a, b) = (one.basis.amplitudes(), two.basis.amplitudes());
            let mut folded = b[1..].to_vec();
            folded[0] += b[0];
            assert_eq!(folded.len(), a.len());
            let apart = (a.iter().zip(&folded))
                .map(|(a, b)| (a - b).norm())
                .fold(apart, f64::max);
            println!(
                "{mode:?}: {} spawns, apart {apart:e}, lost {lost:e}",
                two.spawns.len()
            );
            assert!(apart <= 1e-10 && lost <= 1e-10, "{apart:e}, lost {lost:e}");
        }
    }

    /// #6222: a swarm of 5 on the wide cut, to t = 800 with spawning, in
    /// both modes and with the elements at the centroid and at the centres:
    /// it starts at its captured fraction, ends with that norm within the
    /// record, and does not depend on the signs the backend draws at each
    /// member and point (two seeds, 1e-10: rounding), so the members'
    /// conventions are one. The same members placed apart, each in the
    /// convention it was drawn, are the control: two seeds disagree.
    #[test]
    fn a_swarm_s_members_share_one_convention() {
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        let place = Placement::Wigner {
            seed: 6222,
            index: 3,
            scale: 1.0,
        };
        let cut = 1e-6;
        let five = initial::swarm(&g, place.members(&g, 5), cut, 0.9).unwrap();
        let mass = [Cut::WIDE.mass()];
        let cases = [Coupling::Vector, Coupling::Overlap]
            .into_iter()
            .flat_map(|m| [Elements::Centroid, Elements::Centres].map(|e| (m, e)));
        for (mode, elements) in cases {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 4.0,
                time: 800.0,
                elements,
                substeps: 1,
                refine: None,
                selection: None,
                prune: None,
                propagator: Propagator::Orthonormal { cut },
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let go = |seed| {
                let mut s = Counted::new(Surrogate::new(Cut::WIDE, Signs::Seeded(seed)));
                let b = swarm(&mut s, &five, 1, &mass, 2, &settings).unwrap();
                assert_eq!(s.count.total, 5);
                assert!((b.norm() - five.captured).abs() <= 1e-12);
                run(&mut s, b, 2, &settings).unwrap()
            };
            let (a, b) = (go(1), go(2));
            let lost: f64 = a.projected.iter().map(|(_, p)| p.norm).sum();
            assert!((a.basis.norm() + lost - five.captured).abs() <= 1e-10);
            let apart = |a: &[f64], b: &[f64]| (a[0] - b[0]).abs();
            let (pa, pb) = (a.populations(2), b.populations(2));
            println!(
                "{mode:?} {elements:?}: held {}, {} TBFs, lower {} and {}",
                five.captured,
                a.basis.tbfs().len(),
                pa[0],
                pb[0]
            );
            assert!(apart(&pa, &pb) <= 1e-10, "{pa:?} {pb:?}");
            if elements == Elements::Centroid {
                let unrelated: Vec<_> = (1..6)
                    .map(|seed| {
                        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(seed));
                        let pairs = couplings(1, 2, mode);
                        let tbfs = (five.members.iter())
                            .map(|g| Tbf::new(&mut s, g.clone(), 1, &mass, pairs.clone()).unwrap())
                            .collect();
                        let b = Basis::new(tbfs, five.amplitudes.clone(), mode)
                            .with_propagator(settings.propagator);
                        run(&mut s, b, 2, &settings).unwrap().populations(2)
                    })
                    .collect();
                assert!(
                    unrelated.iter().any(|p| apart(p, &unrelated[0]) > 1e-3),
                    "{unrelated:?}"
                );
            }
        }
    }

    /// #6222: two members on either side of the cone, 3 bohr from it and
    /// half a bohr off the line through it, where their states overlap by
    /// 0.16: the way between is halved, and the second's coupling vector has
    /// the sign it has at the end of 200 short steps. On the line itself the
    /// way meets the intersection, and the swarm is refused.
    #[test]
    fn members_across_the_cone_are_joined_by_halves() {
        let model = crate::model::Cone::STANDARD;
        let settings = Settings {
            mode: Coupling::Vector,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 0.0,
            elements: Elements::Centres,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let at = |x: f64, y: f64| Gaussian::new(vec![x, y], vec![0.0; 2], 0.0, vec![0.5; 2]);
        let masses = [model.mass(); 2];
        let place = |y| {
            let (a, b) = (at(-3.0, y), at(3.0, y));
            let two = initial::swarm(&a, vec![a.clone(), b], 1e-8, 0.9).unwrap();
            let mut s = Counted::new(Surrogate::new(model, Signs::Seeded(6222)));
            let placed = swarm(&mut s, &two, 1, &masses, 2, &settings);
            (placed, s)
        };
        let (basis, mut s) = place(0.5);
        let basis = basis.unwrap();
        assert!(s.count.total > 2, "{:?}", s.count);
        let mut t = basis.tbfs()[0].clone();
        for k in 1..=200 {
            let g = at(-3.0 + 6.0 * f64::from(k) / 200.0, 0.5);
            t = joined(&mut s, &t, g, vec![(1, 0)], 0).unwrap();
        }
        let (d, walked) = (
            basis.tbfs()[1].point().coupling(1, 0).unwrap(),
            t.point().coupling(1, 0).unwrap(),
        );
        let apart = d
            .iter()
            .zip(walked)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(
            apart <= 1e-14 && d[1].abs() > 1e-2,
            "{d:?} against {walked:?}"
        );
        let refused = place(0.0).0.unwrap_err();
        println!("{refused}");
        assert!(matches!(refused, Error::Start(_)), "{refused:?}");
    }

    /// One call: the geometry's bits, the request, and the carried point's bits.
    type Call = (Vec<u64>, Want, Option<[u64; 4]>);

    /// A backend that logs every call.
    struct Logged<E> {
        inner: E,
        calls: Vec<Call>,
    }

    impl<E: Electronic<Carried = Eigenvectors>> Electronic for Logged<E> {
        type Carried = Eigenvectors;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Self::Carried>,
        ) -> Result<(Point, Self::Carried), electronic::Error> {
            let bits = geometry.iter().map(|x| x.to_bits()).collect();
            let c = carried
                .map(|Eigenvectors(m)| [m[0][0], m[0][1], m[1][0], m[1][1]].map(f64::to_bits));
            self.calls.push((bits, want.clone(), c));
            self.inner.evaluate(geometry, want, carried)
        }
    }

    impl<E: Overlaps<Carried = Eigenvectors>> Overlaps for Logged<E> {
        fn between(
            &mut self,
            a: &Self::Carried,
            b: &Self::Carried,
        ) -> Result<Vec<Vec<f64>>, electronic::Error> {
            self.inner.between(a, b)
        }
    }

    /// The evaluations a cached run makes, from its own record: the initial
    /// TBF's; each TBF's steps from the point it joined; under
    /// [`Elements::Centroid`] each centroid evaluated (same-state pairs, and
    /// in mode `Vector` the others too) at every point from the later of its
    /// two TBFs' joins, if one is left to step from, and under
    /// [`Elements::Centres`] or in mode `Crude` none; and per spawn the direction's evaluation and the child's
    /// start, with, for a first child (the only ones back-propagated, so the
    /// only ones with a Verlet estimate), the estimate's two at the spawn and
    /// one step and two a step back. Every refusal, the overlapped ones
    /// included, cost the direction's evaluation (direction `d`), but one:
    /// a first child propagated back is met again by its parent's repeated
    /// spawn at the same point, refused as overlapped by the child, whose
    /// direction's evaluation is the first child's own, looked up (the
    /// settings' spawning repeats), unless the cap refuses it first.
    ///
    /// Under [`Settings::refine`] at level `least` with no rejection, each
    /// interval is `per = 2^least` substeps: a TBF's interval costs `per`
    /// evaluations, a centroid's `per` ends, and a back step `per` and its
    /// estimate's two.
    fn derived(
        o: &Outcome<Eigenvectors>,
        steps: usize,
        dt: f64,
        settings: &Settings,
        per: usize,
    ) -> usize {
        assert_eq!(o.rejections, Rejections::default(), "no substep refused");
        let mode = settings.mode;
        let tbfs = o.basis.tbfs();
        let mut joined = vec![0; tbfs.len()];
        for s in &o.spawns {
            joined[s.child] = (s.joined / dt).round() as usize;
        }
        let tbf_steps: usize = joined.iter().map(|&j| (steps - j) * per).sum();
        let mut centroids = 0;
        for a in 0..tbfs.len() {
            for b in a + 1..tbfs.len() {
                let p = joined[a].max(joined[b]);
                let evaluated = settings.elements == Elements::Centroid
                    && mode != Coupling::Crude
                    && (mode == Coupling::Vector || tbfs[a].state() == tbfs[b].state());
                if evaluated && p < steps {
                    centroids += (steps - p) * per + 1;
                }
            }
        }
        // A first child's parent meeting it again at the same point is no
        // lookup when that repeated spawn is capped instead.
        let capped_at = |t: f64| {
            o.refusals
                .iter()
                .any(|(r, why)| *r == t && matches!(why, spawn::Refusal::Capped(_)))
        };
        let spawns: usize = o
            .spawns
            .iter()
            .map(|s| match (s.back.verlet_bar > 0.0, s.back.steps) {
                (false, _) => 2,
                (true, 0) => 4,
                (true, back) => 3 + (per + 2) * back + usize::from(capped_at(s.time)),
            })
            .sum();
        // A capped spawn is refused before any evaluation.
        let refused = o
            .refusals
            .iter()
            .filter(|(_, r)| !matches!(r, spawn::Refusal::Capped(_)))
            .count();
        1 + tbf_steps + centroids + spawns + refused + o.overlapped
    }

    /// The overlaps a cached run in mode `Crude` makes, from its own record:
    /// each pair's one at every point from the later of its two TBFs' joins,
    /// the ends of an interval's `per` substeps among them; a child, made or
    /// refused, none before it joins.
    fn derived_overlaps(o: &Outcome<Eigenvectors>, steps: usize, dt: f64, per: usize) -> usize {
        let mut joined = vec![0; o.basis.tbfs().len()];
        for s in &o.spawns {
            joined[s.child] = (s.joined / dt).round() as usize;
        }
        (0..joined.len())
            .flat_map(|b| (0..b).map(move |a| (a, b)))
            .map(|(a, b)| (steps - joined[a].max(joined[b])) * per + 1)
            .sum()
    }

    /// One TBF drawn from `packet` with `seed` (as [`ensemble`]'s first
    /// sample), run with spawning on, its evaluations kept or not: the
    /// outcome, the counts, and the calls' log.
    fn sampled<M: Diabatic + Clone>(
        model: &M,
        packet: &Packet,
        seed: u64,
        settings: &Settings,
        keep: bool,
    ) -> (Outcome<Eigenvectors>, Evaluations, Vec<Call>) {
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(seed), packet);
        let surrogate = Surrogate::new(model.clone(), Signs::Seeded(seed + 1));
        let logged = Logged {
            inner: surrogate,
            calls: vec![],
        };
        let mut s = Counted::new(logged);
        let masses = vec![model.mass(); model.dim()];
        let basis = alone(&mut s, g, packet.state, &masses, 2, settings).unwrap();
        let o = run_kept(&mut s, Some(Overlaps::between), basis, 2, settings, keep).unwrap();
        (o, s.count, s.inner.calls)
    }

    /// A region can close with no maximum seen and be open again at a point a
    /// later spawn's rebuild goes back to, so what lies back to its entry is
    /// still needed. On this sample of pyrazine's model a TBF's region closes at
    /// step 159 and its sibling's first child goes back to 156. The run ends, as
    /// the one that keeps no evaluation does, with whole and with refined steps.
    #[test]
    fn a_rebuild_reopens_a_region_closed_undecided() {
        let path = [env!("CARGO_MANIFEST_DIR"), "models", "pyrazine.toml"];
        let model = Lvc::read(&path.iter().collect::<PathBuf>()).unwrap();
        let packet = Packet {
            state: 1,
            centre: vec![0.0; 4],
            momentum: vec![0.0; 4],
            alpha: vec![0.5; 4],
        };
        let mut rng = ChaCha8Rng::seed_from_u64(6243);
        rng.set_stream(6);
        let g = wigner(&mut rng, &packet);
        let finer = Refine {
            coupling: 1,
            ..Refine::default()
        };
        for refine in [None, Some(finer)] {
            let settings = Settings {
                mode: Coupling::Vector,
                spawning: Spawning::new(Direction::Coupling),
                dt: 5.0,
                time: 900.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine,
                selection: None,
                prune: None,
                propagator: Propagator::Orthonormal { cut: 1e-6 },
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let ran = |keep| {
                let mut e = LvcSurrogate::new(model.clone(), Signs::Seeded(6249));
                let b = alone(&mut e, g.clone(), 1, model.masses(), 2, &settings).unwrap();
                run_kept(&mut e, None, b, 2, &settings, keep).unwrap()
            };
            let (kept, again) = (ran(true), ran(false));
            assert!(kept.spawns.iter().any(|s| s.joined == 780.0), "{refine:?}");
            assert_eq!(kept.basis.amplitudes(), again.basis.amplitudes());
        }
    }

    /// [`run_watched`] is [`run_overlapping`] to the bit, gives the readout's
    /// basis last, gives the times a rebuild goes back over again, and its last
    /// call for a time no region is open at is what a run that ends there has.
    #[test]
    fn a_watched_run_gives_each_time_last_as_it_stands() {
        let packet = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4961), &packet);
        let made = |settings: &Settings| {
            let mut e = Surrogate::new(Cut::WIDE, Signs::Seeded(4961));
            let b = alone(&mut e, g.clone(), 1, &[Cut::WIDE.mass()], 2, settings).unwrap();
            (e, b)
        };
        let plain = |time: f64| {
            let settings = Settings { time, ..settings };
            let (mut e, b) = made(&settings);
            run_overlapping(&mut e, b, 2, &settings).unwrap()
        };
        let (mut e, b) = made(&settings);
        let mut calls = vec![];
        let watched = run_watched(&mut e, b, 2, &settings, 25, &mut |t, b| {
            calls.push((t, b.tbfs().len(), b.amplitudes().to_vec()));
        })
        .unwrap();
        assert_eq!(watched.spawns.len(), 1);
        let last = |t: f64| calls.iter().rfind(|c| c.0 == t).unwrap();
        assert_eq!(calls[0].0, 0.0);
        assert!(calls.windows(2).any(|w| w[1].0 <= w[0].0), "a rebuild");
        for t in [50.0, 600.0] {
            let o = plain(t);
            assert_eq!(&last(t).2, o.basis.amplitudes(), "at {t}");
        }
        assert_eq!(watched.basis.amplitudes(), last(600.0).2);
    }

    /// #5186: on the wide cut and on the cone at an offset of one width,
    /// both modes, spawning on (direction `d`, back-propagation and repeated
    /// spawning), the cached run makes no call twice, the same geometry with
    /// the same request against the same carried point (so no TBF's point,
    /// no centroid at a point, no spawn and no back-propagation twice; a
    /// child's forward step may land on a point of its back-propagation to
    /// the bit, velocity Verlet being reversible, but it carries another
    /// point and is another evaluation), its count is exactly the one its record
    /// gives ([`derived`]), and it is the uncached run's to the bit: the
    /// spawns, the populations, the norm and its drift, and every TBF's
    /// Gaussian and point at the readout. The uncached run, for contrast,
    /// repeats evaluations whenever a first child is propagated back. The
    /// same holds refined (#5420), every interval taken as two substeps
    /// (`least` 1), each substep's evaluations kept under its level and index.
    ///
    /// The same under [`Elements::Centres`] (#5421), whose count has no pair
    /// evaluation; there every child's energy is its parent's within 1e-12
    /// and the norm's drift within [`Outcome::norm_bound`] (the debug build's
    /// `assemble` holds `H` Hermitian within 1e-14 of its largest element at
    /// every step).
    ///
    /// And in mode `Crude` (#6232), whole and refined, where no overlap is
    /// made twice either: each pair at each point is needed, so a count that
    /// is one a pair and point ([`derived_overlaps`]) repeats none. Every
    /// child's energy there is its parent's within 1e-12.
    #[test]
    fn kept_evaluations_are_not_repeated() {
        let cut = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let halved = Refine {
            least: 1,
            ..Refine::default()
        };
        let cases = [
            (Elements::Centroid, None),
            (Elements::Centroid, Some(halved)),
            (Elements::Centres, None),
        ]
        .into_iter()
        .flat_map(|(e, r)| [Coupling::Vector, Coupling::Overlap].map(|m| (e, m, r)))
        .chain([None, Some(halved)].map(|r| (Elements::Centroid, Coupling::Crude, r)));
        for (elements, mode, refine) in cases {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements,
                substeps: 1,
                refine,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let steps = (settings.time / settings.dt).round() as usize;
            let per = 1 << refine.map_or(0, |r| r.least);
            let runs = |keep| {
                [
                    sampled(&Cut::WIDE, &cut, 4961, &settings, keep),
                    sampled(&crate::model::Cone::STANDARD, &cone, 4962, &settings, keep),
                ]
            };
            for ((o, count, calls), (u, uncounted, _)) in runs(true).into_iter().zip(runs(false)) {
                let mut seen = HashSet::new();
                for (bits, want, carried) in &calls {
                    let key = (
                        bits,
                        &want.gradients,
                        &want.couplings,
                        want.overlap,
                        carried,
                    );
                    assert!(seen.insert(key), "{mode:?}: evaluated twice: {key:?}");
                }
                assert_eq!(
                    count.total,
                    derived(&o, steps, settings.dt, &settings, per),
                    "{elements:?} {mode:?} {refine:?} {:?} {:?} {}",
                    o.spawns,
                    o.refusals,
                    o.overlapped
                );
                assert_eq!(o.spawns, u.spawns);
                assert_eq!(o.refusals, u.refusals);
                assert_eq!(o.overlapped, u.overlapped);
                assert_eq!(o.populations(2), u.populations(2));
                assert_eq!(o.basis.norm(), u.basis.norm());
                assert_eq!(o.norm_drift, u.norm_drift);
                assert_eq!(o.basis.amplitudes(), u.basis.amplitudes());
                for (a, b) in o.basis.tbfs().iter().zip(u.basis.tbfs()) {
                    assert_eq!(a.gaussian(), b.gaussian());
                    assert_eq!(a.point(), b.point());
                }
                let back: usize = o.spawns.iter().map(|s| s.back.steps).sum();
                assert!(back > 0, "{mode:?}: {:?}", o.spawns);
                assert!(uncounted.total > count.total);
                if mode == Coupling::Crude {
                    let overlaps = derived_overlaps(&o, steps, settings.dt, per);
                    assert_eq!(count.overlaps, overlaps, "{refine:?} {:?}", o.spawns);
                    assert!(overlaps > 0 && uncounted.overlaps > overlaps);
                    println!("{overlaps} overlaps, {} uncached", uncounted.overlaps);
                }
                if elements == Elements::Centres || mode == Coupling::Crude {
                    for s in &o.spawns {
                        assert!(s.energy_error.abs() <= 1e-12, "{s:?}");
                    }
                }
                if elements == Elements::Centres {
                    assert!(o.norm_drift <= o.norm_bound, "{o:?}");
                }
                println!(
                    "{elements:?} {mode:?} {refine:?}: {} spawns, {} overlapped, {} back steps; \
                     {} evaluations, {} uncached; drift {:e} within {:e}",
                    o.spawns.len(),
                    o.overlapped,
                    back,
                    count.total,
                    uncounted.total,
                    o.norm_drift,
                    o.norm_bound
                );
            }
        }
    }

    /// A backend that answers a batch last request first, each answer in its
    /// request's place, and logs every batch's length and its single calls.
    struct Reversed<E> {
        inner: E,
        batches: Vec<usize>,
        singles: usize,
    }

    impl<E> Reversed<E> {
        fn new(inner: E) -> Self {
            Reversed {
                inner,
                batches: vec![],
                singles: 0,
            }
        }
    }

    impl<E: Electronic> Electronic for Reversed<E> {
        type Carried = E::Carried;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Self::Carried>,
        ) -> Result<(Point, Self::Carried), electronic::Error> {
            self.singles += 1;
            self.inner.evaluate(geometry, want, carried)
        }

        fn evaluate_batch(
            &mut self,
            requests: &[Request<'_, Self::Carried>],
        ) -> Vec<Result<(Point, Self::Carried), electronic::Error>> {
            self.batches.push(requests.len());
            let mut made: Vec<_> = (requests.iter().rev())
                .map(|r| self.inner.evaluate(r.geometry, r.want, r.carried))
                .collect();
            made.reverse();
            made
        }

        fn derivative_coupled(&self, i: usize, j: usize) -> bool {
            self.inner.derivative_coupled(i, j)
        }
    }

    impl<E: Overlaps> Overlaps for Reversed<E> {
        fn between(
            &mut self,
            a: &Self::Carried,
            b: &Self::Carried,
        ) -> Result<Vec<Vec<f64>>, electronic::Error> {
            self.inner.between(a, b)
        }
    }

    /// #6835: a run's answers are placed by request, not by arrival. On the
    /// cone (one sample, dt = 2 to t = 600, spawning on, the surrogate's
    /// signs off, since a drawn sign goes by the order of the calls) a
    /// backend that answers each batch backwards gives the default's run to
    /// the bit and its counts, in every mode. Over [`Leash`] at 0.012 bohr
    /// some batches hold refusals and are retaken finer: the run is again the
    /// same, though the backwards backend made the calls after a refusal too.
    /// (At the centres: a pair's first centroid is further than the leash
    /// from its bra at any substep.)
    #[test]
    fn a_batch_answered_backwards_is_the_same_run() {
        let model = crate::model::Cone::STANDARD;
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &packet);
        let masses = [model.mass(); 2];
        let surrogate = || Surrogate::new(model, Signs::Off);
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Default::default(),
                flip: Default::default(),
                prune: None,
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let mut s = Counted::new(surrogate());
            let b = alone(&mut s, g.clone(), 1, &masses, 2, &settings).unwrap();
            let o = run_overlapping(&mut s, b, 2, &settings).unwrap();
            let mut r = Counted::new(Reversed::new(surrogate()));
            let b = alone(&mut r, g.clone(), 1, &masses, 2, &settings).unwrap();
            let q = run_overlapping(&mut r, b, 2, &settings).unwrap();
            same(&o, &q);
            assert_eq!(s.count, r.count);
            let Reversed {
                batches, singles, ..
            } = &r.inner;
            assert_eq!(batches.iter().sum::<usize>() + singles, r.count.total);
            assert!(batches.iter().any(|&n| n > 2), "{mode:?}: {batches:?}");
            println!(
                "{mode:?}: {} evaluations, {singles} single, the rest in {} batches of up to {}",
                r.count.total,
                batches.len(),
                batches.iter().max().unwrap()
            );
            if mode == Coupling::Crude {
                continue;
            }

            let settings = Settings {
                elements: Elements::Centres,
                refine: Some(Refine {
                    energy: f64::INFINITY,
                    ..Refine::default()
                }),
                ..settings
            };
            let leash = || Leash {
                inner: surrogate(),
                bound: 0.012,
                refusals: 0,
                widest: 0.0,
            };
            let mut s = leash();
            let b = alone(&mut s, g.clone(), 1, &masses, 2, &settings).unwrap();
            let o = run(&mut s, b, 2, &settings);
            let mut r = Reversed::new(leash());
            let b = alone(&mut r, g.clone(), 1, &masses, 2, &settings).unwrap();
            let q = run(&mut r, b, 2, &settings);
            let (o, q) = (o.unwrap(), q.unwrap());
            same(&o, &q);
            assert_eq!(o.rejections, q.rejections);
            assert!(r.batches.iter().any(|&n| n > 2));
            assert!(r.inner.refusals > s.refusals && s.refusals > 0);
            println!(
                "{mode:?} on a leash: {:?}, {} calls refused, {} backwards",
                o.rejections, s.refusals, r.inner.refusals
            );
        }
    }

    /// Four TBFs on the wide cut left of its spike, two on each state, with
    /// amplitude ½ each.
    fn four(
        s: &mut impl Electronic<Carried = Eigenvectors>,
        settings: &Settings,
    ) -> Basis<Eigenvectors> {
        let tbfs = [(-4.0, 1), (-3.2, 0), (-2.4, 1), (-1.6, 0)].map(|(x, state)| {
            let g = Gaussian::new(vec![x], vec![20.0], 0.0, vec![0.5]);
            let c = couplings(state, 2, settings.mode);
            Tbf::new(s, g, state, &[Cut::WIDE.mass()], c).unwrap()
        });
        let half = vec![Complex64::new(0.5, 0.0); 4];
        Basis::new(tbfs.into(), half, settings.mode).with_elements(settings.elements)
    }

    /// #6835: a step of four TBFs ([`four`], spawning off) is two batches,
    /// one of its TBFs and one of its centroids (six in mode `Vector`, the
    /// two same-state pairs in mode `Overlap`), and no single call; the
    /// centroids at the run's start are one more. Under
    /// [`Elements::Centres`] and in mode `Crude` a step is the TBFs' alone.
    #[test]
    fn a_step_is_one_batch_of_tbfs_and_one_of_centroids() {
        const STEPS: usize = 10;
        for (mode, elements, centroids) in [
            (Coupling::Vector, Elements::Centroid, 6),
            (Coupling::Overlap, Elements::Centroid, 2),
            (Coupling::Overlap, Elements::Centres, 0),
            (Coupling::Crude, Elements::Centroid, 0),
        ] {
            let settings = Settings {
                mode,
                spawning: Spawning {
                    threshold: f64::INFINITY,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 2.0 * STEPS as f64,
                elements,
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Default::default(),
                flip: Default::default(),
                prune: None,
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let mut s = Reversed::new(Surrogate::new(Cut::WIDE, Signs::Off));
            let basis = four(&mut s, &settings);
            assert_eq!((s.singles, s.batches.len()), (4, 0));
            run_overlapping(&mut s, basis, 2, &settings).unwrap();
            let start = Some(centroids).filter(|&n| n > 0);
            let step = [4].into_iter().chain(start);
            let steps = std::iter::repeat_n(step, STEPS).flatten();
            let expected: Vec<usize> = start.into_iter().chain(steps).collect();
            assert_eq!(s.batches, expected, "{mode:?} {elements:?}");
            assert_eq!(s.singles, 4, "{mode:?} {elements:?}");
        }
    }

    /// A backend that refuses, by name, every geometry past `limit`.
    struct Walled<E> {
        inner: E,
        limit: f64,
    }

    impl<E: Electronic> Electronic for Walled<E> {
        type Carried = E::Carried;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Self::Carried>,
        ) -> Result<(Point, Self::Carried), electronic::Error> {
            if geometry[0] > self.limit {
                return Err(electronic::Error::Backend(format!("wall: {geometry:?}")));
            }
            self.inner.evaluate(geometry, want, carried)
        }

        fn derivative_coupled(&self, i: usize, j: usize) -> bool {
            self.inner.derivative_coupled(i, j)
        }
    }

    /// #6835: of a batch's errors the first in the requests' order is the
    /// step's, whichever the backend met first: [`four`]'s TBFs 2 and 3 are
    /// past a wall at −3, each refused at its own geometry. The default
    /// stops at the first, three calls; the backwards backend answers all four.
    #[test]
    fn a_batch_s_first_error_in_order_is_the_step_s() {
        let settings = Settings {
            mode: Coupling::Vector,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 2.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Default::default(),
            flip: Default::default(),
            prune: None,
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let walled = || Walled {
            inner: Surrogate::new(Cut::WIDE, Signs::Off),
            limit: f64::INFINITY,
        };
        let mut s = Counted::new(walled());
        let mut basis = four(&mut s, &settings);
        basis.step(&mut s, settings.dt).unwrap();
        let mut backwards = basis.clone();
        let mut r = Counted::new(Reversed::new(walled()));
        s.count = Evaluations::default();
        s.inner.limit = -3.0;
        r.inner.inner.limit = -3.0;
        let e = basis.step(&mut s, settings.dt).unwrap_err();
        let f = backwards.step(&mut r, settings.dt).unwrap_err();
        assert_eq!(e, f);
        assert!(matches!(e, basis::Error::Tbf { index: 2, .. }), "{e}");
        assert_eq!((s.count.total, r.count.total), (3, 4));
    }

    /// #5421: on the wide cut in mode `Overlap` (seed 4961, dt = 2 to
    /// t = 600, spawning on), one TBF a state, so no same-state pair and no
    /// centroid call: [`Elements::Centres`]'s run is [`Elements::Centroid`]'s
    /// to the bit, its evaluations included.
    #[test]
    fn centres_on_the_wide_cut_is_the_centroid() {
        let cut = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let run = |elements| {
            let settings = Settings {
                mode: Coupling::Overlap,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements,
                substeps: 1,
                refine: None,
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            sampled(&Cut::WIDE, &cut, 4961, &settings, true)
        };
        let (centres, count, _) = run(Elements::Centres);
        let (centroid, centroid_count, _) = run(Elements::Centroid);
        let states: Vec<usize> = centres.basis.tbfs().iter().map(|t| t.state()).collect();
        assert_eq!(states, vec![1, 0]);
        same(&centres, &centroid);
        assert_eq!(count, centroid_count);
    }

    /// #5190, on the cone at an offset of one width (seed 4962, dt = 2 to
    /// t = 600, mode `Vector`, direction `d`, spawning as `Spawning::new`):
    ///
    /// - **The cap**: at `cap` 3 the basis never holds more than 3 TBFs,
    ///   each spawn past it is refused as `Capped(3)` and listed, and the
    ///   count is still exactly the record's ([`derived`]: a capped spawn
    ///   costs no evaluation). Uncapped the run makes more than 2 children,
    ///   so the cap binds.
    /// - **The screen** at [`basis::CENTROID_SCREEN`]: the TBFs' motion
    ///   does not depend on the amplitudes, so the spawns are the
    ///   unscreened run's; at least one pair-end is screened, each costs no
    ///   call (the screened run's evaluations plus its screened count are
    ///   at most the unscreened run's), the norm stays within its bound and
    ///   the populations move by under the screen itself, 1e-3 (a screened
    ///   pair's elements are of order `S^χ` < 1e-3 of the others').
    #[test]
    fn the_cap_and_the_screen() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone);
        let settings = |cap| Settings {
            mode: Coupling::Vector,
            spawning: Spawning {
                cap,
                ..Spawning::new(Direction::Coupling)
            },
            dt: 2.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let go = |settings: &Settings, screen: f64| {
            let mut s = Counted::new(Surrogate::new(model, Signs::Seeded(4963)));
            let b = alone(&mut s, g.clone(), 1, &masses, 2, settings)
                .unwrap()
                .with_screen(screen);
            let o = run(&mut s, b, 2, settings).unwrap();
            (o, s.count)
        };
        let steps = 300;

        let free = settings(spawn::CAP);
        let (open, _) = go(&free, 0.0);
        assert!(open.spawns.len() > 2, "{:?}", open.spawns);
        let capped = settings(3);
        let (o, count) = go(&capped, 0.0);
        assert!(o.basis.tbfs().len() <= 3);
        let refused = o
            .refusals
            .iter()
            .filter(|(_, r)| *r == spawn::Refusal::Capped(3))
            .count();
        assert!(refused > 0, "{:?}", o.refusals);
        assert_eq!(count.total, derived(&o, steps, 2.0, &capped, 1));
        assert!(o.norm_drift <= o.norm_bound);

        let (screened, count) = go(&free, basis::CENTROID_SCREEN);
        let (plain, uncounted) = go(&free, 0.0);
        let skipped = screened.basis.record().screened;
        assert_eq!(screened.spawns, plain.spawns);
        assert!(skipped > 0);
        assert!(count.total + skipped <= uncounted.total);
        assert!(screened.norm_drift <= screened.norm_bound);
        let moved = screened
            .populations(2)
            .iter()
            .zip(plain.populations(2))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(moved < basis::CENTROID_SCREEN, "{moved}");
        println!(
            "cap 3: {} TBFs, {refused} capped; screen: {skipped} pair-ends screened, \
             {} evaluations against {}, populations moved {moved:.2e}",
            o.basis.tbfs().len(),
            count.total,
            uncounted.total
        );
    }

    /// An overlap between two carried points leaves the evaluation counts as
    /// they were and is counted apart; all three survive a checkpoint.
    #[test]
    fn overlaps_are_counted_apart_from_evaluations() {
        let surrogate = Surrogate::new(Cut::WIDE, Signs::Seeded(6208));
        let mut s = Counted::new(surrogate.clone());
        let coupled = Want {
            couplings: vec![(0, 1)],
            ..Want::default()
        };
        let (_, a) = s.evaluate(&[-1.0], &coupled, None).unwrap();
        let (_, b) = s.evaluate(&[1.0], &Want::default(), None).unwrap();
        let before = s.count;
        for _ in 0..3 {
            s.between(&a, &b).unwrap();
        }
        assert_eq!((before.total, before.coupling, before.overlaps), (2, 1, 0));
        let after = Evaluations {
            overlaps: 3,
            ..before
        };
        assert_eq!(s.count, after);
        let mut resumed = Counted::new(surrogate);
        resumed.state_in(&s.state_out()).unwrap();
        assert_eq!(resumed.count, after);
    }

    /// Every file of `dir`, by name.
    fn files_in(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                (
                    e.file_name().into_string().unwrap(),
                    fs::read(e.path()).unwrap(),
                )
            })
            .collect();
        out.sort();
        out
    }

    /// #6218: at every point of `dir`'s files the weights of `amplitudes.txt`
    /// sum over each state's TBFs to `populations.txt`'s value, and over all
    /// to 1, within the issue's 1e-12, and its rows are `tbfs.txt`'s.
    fn weights_sum_to_the_populations(dir: &Path) {
        let rows = |name| -> Vec<Vec<f64>> {
            let text = fs::read_to_string(dir.join(name)).unwrap();
            if name == AMPLITUDES {
                assert_eq!(text.lines().next(), Some(AMPLITUDES_HEADER));
            }
            text.lines()
                .skip(1)
                .map(|l| l.split(' ').map(|x| x.parse().unwrap()).collect())
                .collect()
        };
        let (amplitudes, tbfs) = (rows(AMPLITUDES), rows(TBFS));
        assert_eq!(amplitudes.len(), tbfs.len());
        for (a, b) in amplitudes.iter().zip(&tbfs) {
            assert_eq!((a.len(), &a[..3]), (6, &b[..3]));
        }
        let mut left = amplitudes.as_slice();
        let mut worst: f64 = 0.0;
        for point in rows(POPULATIONS) {
            let n = left.partition_point(|a| a[0] <= point[0]);
            let (here, rest) = left.split_at(n);
            left = rest;
            let sum = |state: Option<usize>| -> f64 {
                here.iter()
                    .filter(|a| state.is_none_or(|s| a[2] == s as f64))
                    .map(|a| a[5])
                    .sum()
            };
            worst = worst.max((sum(None) - 1.0).abs());
            for (state, population) in point[2..].iter().enumerate() {
                worst = worst.max((sum(Some(state)) - population).abs());
            }
        }
        assert!(left.is_empty());
        println!("weights against the populations: {worst:e}");
        assert!(worst <= 1e-12, "{worst:e}");
    }

    /// Over an overlap matrix that couples two states, the weights are the
    /// closed form's and sum to 1: `c = (1, i)/√2`, `S₀₁ = 0.3 − 0.4i` give
    /// `c†Sc = 1.4` and equal shares `(1 + 0.4)/2`, and with `c = (2, i)`,
    /// shares `4 + 0.8` and `1 + 0.8`.
    #[test]
    fn mulliken_weights_take_the_whole_overlap() {
        let s = |i: usize, j: usize| match (i, j) {
            (0, 1) => Complex64::new(0.3, -0.4),
            (1, 0) => Complex64::new(0.3, 0.4),
            _ => Complex64::ONE,
        };
        let close = |c: [Complex64; 2], want: [f64; 2]| {
            for (got, want) in mulliken(s, &c).iter().zip(want) {
                assert!((got - want).abs() < 1e-15, "{got} against {want}");
            }
        };
        let r = std::f64::consts::FRAC_1_SQRT_2;
        close([Complex64::new(r, 0.0), Complex64::new(0.0, r)], [0.5, 0.5]);
        close(
            [Complex64::new(2.0, 0.0), Complex64::I],
            [4.8 / 6.6, 1.8 / 6.6],
        );
    }

    /// #6220: of a basis in mode `Crude`, whose `S` couples the states, the
    /// weights of `amplitudes.txt` sum to `populations.txt`'s values and to 1
    /// at every point written.
    #[test]
    fn crude_weights_take_the_coupled_overlap() {
        use crate::basis::tests::{AMPLITUDES as C, THREE, crude};
        let (mut s, mut basis) = crude(Signs::Seeded(6223), &THREE, &C);
        basis.prepare(&mut s).unwrap();
        let mut points = vec![basis.clone()];
        for _ in 0..50 {
            basis.step_overlapping(&mut s, 2.0).unwrap();
            points.push(basis.clone());
        }
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 100.0,
            elements: Elements::Centroid,
            substeps: 1,
            propagator: Default::default(),
            refine: None,
            selection: None,
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let dir = std::env::temp_dir().join(format!("fb-aims-6220-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let output = Output::in_dir(&dir);
        output.create(false).unwrap();
        let points = points.iter().enumerate().map(|(p, b)| (p, b, 0.0));
        output.append(points, &settings, 2).unwrap();
        weights_sum_to_the_populations(&dir);
        fs::remove_dir_all(&dir).unwrap();
        let s = basis.overlap();
        assert!(s[(0, 1)].norm() > 1e-3, "S couples the states");
    }

    /// The entry points that take any [`Electronic`] refuse mode `Crude` by
    /// name, before the first step.
    #[test]
    #[should_panic(expected = "mode Crude needs the overlap of two points: run_overlapping")]
    fn a_run_refuses_mode_crude() {
        use crate::basis::tests::{AMPLITUDES as C, THREE, crude};
        let (mut s, basis) = crude(Signs::Off, &THREE[..1], &C);
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 100.0,
            elements: Elements::Centroid,
            substeps: 1,
            propagator: Default::default(),
            refine: None,
            selection: None,
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let _ = run(&mut s, basis, 2, &settings);
    }

    /// #6232: in mode `Crude` a child is refused by its projection onto the
    /// span of the basis, `p`, held here to the whole `S'` of the basis with
    /// the child in it by the Schur complement, `1/(S'⁻¹)_cc = 1 − p²`: to
    /// 1e-10, `S'`'s smallest eigenvalue (checked above 1e-3) times rounding
    /// and the division by `p`. The basis holds an upper and a lower TBF, the
    /// upper one's child and a second upper one, `gap` further on, whose
    /// child is asked for: refused near the first's, made away from it. No
    /// overlap is made for it, the parent's kept ones serving.
    #[test]
    fn a_crude_child_is_refused_by_the_span_of_the_basis() {
        use crate::basis::tests::{AMPLITUDES as C, crude};
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 100.0,
            elements: Elements::Centroid,
            substeps: 1,
            propagator: Default::default(),
            refine: None,
            selection: None,
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let key = |parent| Key::Spawn {
            parent,
            state: 0,
            point: Tick::grid(0),
            level: 0,
        };
        let (mut refused, mut made) = (0, 0);
        for (seed, gap) in [0.4, 0.8, 1.2, 1.6, 2.4].into_iter().enumerate() {
            let places = [(1, -1.2), (0, -1.0), (1, gap - 1.2)];
            let (mut s, mut basis) = crude(Signs::Seeded(seed as u64), &places, &C);
            let mut memo = Memo::new(&mut s, Some(Overlaps::between), 3, true);
            basis.prepare_named(&mut memo).unwrap();
            let first = offspring(&mut memo, &basis, (0, 0), 2, &settings, key(0), true);
            basis.add(first.unwrap().unwrap());
            memo.ids.push(3);
            basis.prepare_named(&mut memo).unwrap();
            assert_eq!(memo.inner.count.overlaps, 6, "one a pair");
            let got = offspring(&mut memo, &basis, (2, 0), 2, &settings, key(2), true).unwrap();
            assert_eq!(memo.inner.count.overlaps, 6, "none for a child");

            let (parent, pairs) = (&basis.tbfs()[2], couplings(0, 2, Coupling::Crude));
            let child = spawn::child(&mut s, parent, 0, Direction::Coupling, pairs, &[]);
            let mut whole = basis.clone();
            whole.add(child.unwrap().unwrap());
            whole.prepare(&mut s).unwrap();
            let spectrum = basis::Spectrum::new(&whole.overlap());
            assert_eq!(spectrum.count(|x| x < 1e-3), 0);
            let p = (1.0 - 1.0 / spectrum.function(|x| 1.0 / x)[(4, 4)].re).sqrt();
            println!("gap {gap}: {p}, {:?}", got.as_ref().err());
            match got {
                Err(spawn::Refusal::Overlapped(x)) => {
                    assert!(x > spawn::OVERLAP_CAP && (x - p).abs() <= 1e-10, "{x} {p}");
                    refused += 1;
                }
                Ok(_) => {
                    assert!(p <= spawn::OVERLAP_CAP, "{p}");
                    made += 1;
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(refused > 0 && made > 0, "{refused} refused, {made} made");
    }

    /// #6238: five TBFs on the upper state about the spike, whose frozen states
    /// turn from one to the next, hold a child on the lower state in their span
    /// above the cap, so `Spawning::span` refuses it; the other test has no
    /// TBF on its state to refuse it by.
    #[test]
    fn only_the_span_refuses_a_child_alone_on_its_state() {
        use crate::basis::tests::crude;
        let places = [0.0, -0.4, 0.4, -0.8, 0.8].map(|x| (1, x));
        let one = [Complex64::new(1.0, 0.0); 5];
        for span in [true, false] {
            let settings = Settings {
                mode: Coupling::Crude,
                spawning: Spawning {
                    span,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 100.0,
                elements: Elements::Centroid,
                substeps: 1,
                propagator: Default::default(),
                refine: None,
                selection: None,
                prune: None,
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let (mut s, mut basis) = crude(Signs::Seeded(6238), &places, &one);
            basis.prepare(&mut s).unwrap();
            let mut memo = Memo::new(&mut s, Some(Overlaps::between), 5, true);
            basis.prepare_named(&mut memo).unwrap();
            let key = Key::Spawn {
                parent: 0,
                state: 0,
                point: Tick::grid(0),
                level: 0,
            };
            let made = offspring(&mut memo, &basis, (0, 0), 2, &settings, key, true).unwrap();
            let refused = matches!(made, Err(spawn::Refusal::Overlapped(_)));
            assert_eq!(refused, span, "{:?}", made.err());
        }
    }

    /// #6232 with #6222: a swarm of 5 on the wide cut runs in mode `Crude`,
    /// to t = 800 with spawning. It is not prepared by [`swarm`]; the run
    /// does it, and its norm, that of the whole `S`, ends as it began within
    /// the record. The overlaps are one a pair and point, the first points'
    /// among them, and the run does not depend on the backend's signs (two
    /// seeds, 1e-10: rounding).
    #[test]
    fn a_swarm_runs_in_mode_crude() {
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        let place = Placement::Wigner {
            seed: 6222,
            index: 3,
            scale: 1.0,
        };
        let cut = 1e-6;
        let five = initial::swarm(&g, place.members(&g, 5), cut, 0.9).unwrap();
        let mass = [Cut::WIDE.mass()];
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 4.0,
            time: 800.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Propagator::Orthonormal { cut },
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let go = |seed| {
            let mut s = Counted::new(Surrogate::new(Cut::WIDE, Signs::Seeded(seed)));
            let b = swarm(&mut s, &five, 1, &mass, 2, &settings).unwrap();
            let mut first = b.clone();
            first.prepare(&mut s.inner).unwrap();
            let o = run_overlapping(&mut s, b, 2, &settings).unwrap();
            let lost: f64 = o.projected.iter().map(|(_, p)| p.norm).sum();
            assert!((o.basis.norm() + lost - first.norm()).abs() <= 1e-10);
            assert_eq!(s.count.overlaps, derived_overlaps(&o, 200, 4.0, 1));
            println!(
                "held {}, norm {}, {} TBFs, {} overlaps, lost {lost:e}, populations {:?}",
                five.captured,
                first.norm(),
                o.basis.tbfs().len(),
                s.count.overlaps,
                o.populations(2)
            );
            o
        };
        let (a, b) = (go(1), go(2));
        assert!(a.basis.tbfs().len() > 5, "the swarm spawns");
        for (x, y) in a.populations(2).iter().zip(b.populations(2)) {
            assert!((x - y).abs() <= 1e-10, "{x} {y}");
        }
    }

    /// A directory from before `amplitudes.txt` (#6218), made by hand from a
    /// stopped run's by dropping the file and its length in the checkpoint,
    /// resumes to the uninterrupted run and its other two files, and writes
    /// no amplitudes, nor their length in its own checkpoints.
    #[test]
    fn a_run_older_than_the_amplitudes_resumes_without_them() {
        let settings = Settings {
            mode: Coupling::Vector,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 40.0,
            elements: Elements::Centroid,
            substeps: 1,
            propagator: Default::default(),
            refine: None,
            selection: None,
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let root = std::env::temp_dir().join(format!("fb-aims-6218-{}", std::process::id()));
        let files = |name: &str, stop| Files {
            dir: root.join(name),
            every: 5,
            stop,
            ..Default::default()
        };
        let begin = |s: &mut Surrogate<_>| {
            let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
            alone(s, g, 1, &[Cut::WIDE.mass()], 2, &settings).unwrap()
        };
        let mut finals = vec![];
        for (name, stop) in [("whole", None), ("old", Some(10))] {
            let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(6218));
            let b = begin(&mut s);
            finals.push(start(&mut s, b, 2, &settings, &files(name, stop)).unwrap());
        }
        let old = root.join("old");
        fs::remove_file(old.join(AMPLITUDES)).unwrap();
        let body = checkpoint::body(&old.join(checkpoint::LATEST)).unwrap();
        let without: Vec<&str> = body
            .lines()
            .filter(|l| l.split(' ').count() != 2 || !l.starts_with("amplitudes "))
            .collect();
        assert_eq!(without.len() + 1, body.lines().count());
        checkpoint::save(&old, &without.join("\n")).unwrap();

        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(1));
        let (ended, resumed) = resume(&mut s, &files("old", None)).unwrap();
        assert_eq!(resumed.refused, None);
        let (Ended::Done(whole), Ended::Done(ended)) = (&finals[0], &ended) else {
            panic!("no stop");
        };
        same(ended, whole);
        for name in [POPULATIONS, TBFS] {
            let read = |dir: &str| fs::read(root.join(dir).join(name)).unwrap();
            assert_eq!(read("old"), read("whole"), "{name}");
        }
        assert!(!old.join(AMPLITUDES).exists());
        let last = load(&s, &old.join(checkpoint::LATEST)).unwrap();
        assert_eq!(last.lengths.1, None);
        assert!(last.state.at > Tick::grid(10));
        fs::remove_dir_all(&root).unwrap();
    }

    /// #6833: the wide cut with its coupling at 0, whose adiabatic states exchange
    /// whole at x = 0, from the frozen start, one TBF, in every mode. Followed, it
    /// changes its label once, holds its classical energy to velocity Verlet's
    /// estimate (`trajectory`'s energy tests' bar) and ends with all of its
    /// population below. The grid's packet leaves above what of it is still on
    /// the near side of x = 0, and no more. Refused, the run stops at the same step.
    #[test]
    fn a_followed_flip_keeps_the_energy_and_the_grids_population() {
        let model = Cut {
            b: 0.0,
            ..Cut::WIDE
        };
        let packet = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let (dt, time) = (2.0, 900.0);
        let axis = crate::grid::Axis {
            min: -32.0,
            max: 32.0,
            n: 1280,
        };
        let mut grid = crate::grid::Wavepacket::frozen(&model, &[axis], &packet, dt).unwrap();
        grid.run_to(time).unwrap();
        let grid = grid.observe().adiabatic;
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let refuse = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt,
                time,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Propagator::Midpoint,
                prune: None,
                flip: Flip::Refuse,
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let run = |settings: &Settings| {
                let mut s = Surrogate::new(model, Signs::Seeded(6833));
                let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
                let b = alone(&mut s, g, 1, &[model.mass()], 2, settings).unwrap();
                let mut path = vec![];
                let mut seen = |_: f64, b: &Basis<_>| path.push(b.tbfs()[0].clone());
                let ended = run_watched(&mut s, b, 2, settings, 1, &mut seen);
                (ended, path)
            };
            let follow = Settings {
                flip: Flip::Follow,
                ..refuse
            };
            let (ended, path) = run(&follow);
            let ended = ended.unwrap();
            let last = path.iter().rposition(|t| t.state() == 1).unwrap();
            assert_eq!((path.len(), ended.basis.tbfs().len()), (451, 1));
            assert!(path[..=last].iter().all(|t| t.state() == 1), "{mode:?}");
            assert!(path[last + 1..].iter().all(|t| t.state() == 0) && last < 450);
            let x = |t: &Tbf<Eigenvectors>| t.gaussian().centre[0];
            assert!(x(&path[last]) < 0.0 && x(&path[last + 1]) > 0.0);

            let probe = Surrogate::new(model, Signs::Off);
            let (excursion, bar) = trajectory::tests::excursion(probe, dt, &path);
            assert!(excursion <= bar, "{mode:?}: {excursion:e} over {bar:e}");
            let below = ended.populations(2)[0];
            assert!((below - 1.0).abs() <= 1e-15, "{mode:?}: {below}");
            println!(
                "{mode:?}: energy {excursion:e} of {bar:e}, grid above {:e}",
                grid[1]
            );
            // What is above is 5e-20; the bar is the rounding of the grid's norm.
            assert!((below - grid[0]).abs() <= 1e-12, "{mode:?}: {grid:?}");

            let (ended, path) = run(&refuse);
            let Err(Error::Basis {
                time: at,
                error:
                    basis::Error::Tbf {
                        index: 0,
                        error: trajectory::Error::RootFlip { .. },
                    },
            }) = ended
            else {
                panic!("{mode:?}: {:?}", ended.map(|o| o.populations(2)));
            };
            assert_eq!((at, path.len()), (last as f64 * dt, last + 1));

            // Refined, a followed flip is no refusal, and a refused one is met
            // again at every substep down to the floor.
            let refine = Some(Refine::default());
            let ended = run(&Settings { refine, ..follow }).0.unwrap();
            assert_eq!(ended.rejections, Rejections::default());
            assert_eq!(ended.basis.tbfs()[0].state(), 0);
            let Err(Error::Floor(floor)) = run(&Settings { refine, ..refuse }).0 else {
                panic!("{mode:?}: a refused flip refined away");
            };
            assert_eq!(floor.trigger, Trigger::Overlap);
        }
    }

    /// #6833: a TBF that passes 5e-4 bohr from the cone's intersection, its states
    /// exchanging whole within one step inside its coupling region. Followed, the
    /// region and its first child go through with it. The two starts put `Λ`'s
    /// maximum on either side of the flip, so the child is made from the TBF as
    /// it was on the upper state and as it is on the lower one; propagated back
    /// it is on the lower state both times, and it flips up as the TBF flips down.
    ///
    /// The run whose evaluations are kept is the uncached one. One stopped on
    /// either side of the flip and resumed is the uninterrupted one, output
    /// files and all; the region's first child is not made yet at the stop
    /// before the flip, nor at the one after it where it is made after it.
    /// In every mode.
    #[test]
    fn a_region_and_a_restart_go_through_a_followed_flip() {
        let model = crate::model::Cone::STANDARD;
        let root = std::env::temp_dir().join(format!("fb-aims-6833-{}", std::process::id()));
        // The points the TBF is on the upper state to, and on the lower one from.
        let (upper, lower) = (183, 184);
        let cases = [
            (Coupling::Vector, -4.0, 366.0),
            (Coupling::Vector, -4.01, 368.0),
            (Coupling::Overlap, -4.01, 368.0),
            (Coupling::Crude, -4.0, 366.0),
            (Coupling::Crude, -4.01, 368.0),
        ];
        for (n, (mode, x, made)) in cases.into_iter().enumerate() {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Propagator::Orthonormal { cut: 1e-6 },
                prune: None,
                flip: Flip::Follow,
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let fresh = |seed| Surrogate::new(model, Signs::Seeded(seed));
            let begin = |s: &mut Surrogate<_>| {
                let g = Gaussian::new(vec![x, 5e-4], vec![20.0, 0.0], 0.0, vec![0.5, 0.5]);
                alone(s, g, 1, &[model.mass(); 2], 2, &settings).unwrap()
            };
            let mut s = fresh(6833);
            let b = begin(&mut s);
            let mut labels = HashMap::new();
            let mut seen = |t: f64, b: &Basis<_>| {
                let states = b.tbfs().iter().map(|t| t.state()).collect::<Vec<_>>();
                labels.insert((t / 2.0) as usize, states);
            };
            let whole = run_watched(&mut s, b, 2, &settings, 1, &mut seen).unwrap();
            let [spawn] = &whole.spawns[..] else {
                panic!("{mode:?} {x}: {:?}", whole.spawns);
            };
            let child_on = usize::from(made > 367.0);
            assert_eq!((spawn.time, spawn.state), (made, child_on), "{mode:?} {x}");
            let joined = (spawn.joined / 2.0) as usize;
            assert!(joined < upper);
            for (point, states) in &labels {
                let expected: &[usize] = match *point {
                    p if p <= joined => &[1],
                    p if p <= upper => &[1, 0],
                    _ => &[0, 1],
                };
                assert_eq!(states, expected, "{mode:?} {x}: point {point}");
            }

            let mut s = fresh(6833);
            let b = begin(&mut s);
            let between: Between<Surrogate<_>> = Overlaps::between;
            let uncached = run_kept(&mut s, Some(between), b, 2, &settings, false).unwrap();
            // All but the signs the backend drew, and what carries them.
            assert_eq!(uncached.spawns, whole.spawns);
            assert_eq!(uncached.basis.amplitudes(), whole.basis.amplitudes());
            for (a, b) in uncached.basis.tbfs().iter().zip(whole.basis.tbfs()) {
                assert_eq!((a.gaussian(), a.point()), (b.gaussian(), b.point()));
            }

            let files = |name: usize, stop| Files {
                dir: root.join(format!("{n}-{name}")),
                every: 0,
                stop,
                ..Default::default()
            };
            let mut s = fresh(6833);
            let b = begin(&mut s);
            start_overlapping(&mut s, b, 2, &settings, &files(0, None)).unwrap();
            for stop in [upper, lower] {
                let mut s = fresh(6833);
                let b = begin(&mut s);
                start_overlapping(&mut s, b, 2, &settings, &files(stop, Some(stop))).unwrap();
                let held = load(&s, &files(stop, None).dir.join(checkpoint::LATEST)).unwrap();
                let states = held.state.basis.tbfs().iter().map(|t| t.state());
                let states = states.collect::<Vec<_>>();
                // The child waits for the point after its maximum.
                let expected: &[usize] = match (stop == upper, child_on) {
                    (true, _) => &[1],
                    (false, 0) => &[0, 1],
                    (false, _) => &[0],
                };
                assert_eq!(states, expected, "{mode:?} {x}: stopped at {stop}");
                let (ended, _) = resume_overlapping(&mut fresh(1), &files(stop, None)).unwrap();
                let Ended::Done(cut) = ended else {
                    panic!("no stop");
                };
                same(&cut, &whole);
                for name in [POPULATIONS, TBFS, AMPLITUDES] {
                    let of = |k: usize| fs::read(files(k, None).dir.join(name)).unwrap();
                    assert!(of(stop) == of(0), "{mode:?} {x}: {name} from {stop}");
                }
            }
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// Two outcomes are one to the bit.
    fn same<C: Clone + PartialEq + fmt::Debug>(a: &Outcome<C>, b: &Outcome<C>) {
        assert_eq!(a.spawns, b.spawns);
        assert_eq!(a.refusals, b.refusals);
        assert_eq!(a.overlapped, b.overlapped);
        assert_eq!(a.projected, b.projected);
        assert_eq!(a.norm_drift.to_bits(), b.norm_drift.to_bits());
        assert_eq!(a.norm_bound.to_bits(), b.norm_bound.to_bits());
        assert_eq!(a.basis.amplitudes(), b.basis.amplitudes());
        assert_eq!(a.basis.tbfs().len(), b.basis.tbfs().len());
        for (x, y) in a.basis.tbfs().iter().zip(b.basis.tbfs()) {
            assert_eq!(x.gaussian(), y.gaussian());
            assert_eq!(x.point(), y.point());
            assert_eq!(x.carried(), y.carried());
            assert_eq!(x.signs(), y.signs());
        }
    }

    /// #7067: the cone's run of [`a_resumed_run_is_the_uninterrupted_one`],
    /// also with a coupling region's intervals refined, in pieces: a step a
    /// piece, each piece's deadline its own start; and by a stop file that
    /// appears during the checkpoint of a point inside an open region, the
    /// piece resumed under it, and a run started under it, stopping with no
    /// evaluation of theirs. Each is the uninterrupted run to the bit, its
    /// files and evaluation counts too, and the file is as it was.
    #[test]
    fn a_deadline_and_a_stop_file_stop_a_run_that_resumes() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone);
        let root = std::env::temp_dir().join(format!("fb-aims-7067-{}", std::process::id()));
        let refined = Refine {
            coupling: 2,
            ..Default::default()
        };
        for (mode, refine) in [
            (Coupling::Vector, None),
            (Coupling::Crude, None),
            (Coupling::Overlap, Some(refined)),
        ] {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 1,
                propagator: Default::default(),
                refine,
                selection: None,
                prune: None,
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let steps = 300;
            let dir = |name: &str| root.join(format!("{mode:?}-{}-{name}", refine.is_some()));
            let files = |name: &str| Files {
                dir: dir(name),
                every: 10,
                ..Default::default()
            };
            let begin = || {
                let mut s = Counted::new(Surrogate::new(model, Signs::Seeded(4963)));
                let b = alone(&mut s, g.clone(), 1, &masses, 2, &settings).unwrap();
                (s, b)
            };
            let other = || Counted::new(Surrogate::new(model, Signs::Seeded(1)));
            let (mut s, b) = begin();
            let ended = start_overlapping(&mut s, b, 2, &settings, &files("whole")).unwrap();
            let Ended::Done(whole) = ended else {
                panic!("no stop");
            };
            let equal = |ended: Ended<_>, count: Evaluations, name: &str| {
                let Ended::Done(o) = ended else {
                    panic!("{name}: not at the readout");
                };
                same(&o, &whole);
                assert_eq!(count, s.count, "{mode:?} {name}");
                for file in [POPULATIONS, TBFS, AMPLITUDES] {
                    let read = |name: &str| fs::read(dir(name).join(file)).unwrap();
                    assert!(read(name) == read("whole"), "{mode:?} {name}: {file}");
                }
            };

            // Points go back at a rebuild, so there are more pieces than steps.
            let now = || Files {
                deadline: Some(Instant::now()),
                ..files("wall")
            };
            let (mut one, b) = begin();
            let mut ended = start_overlapping(&mut one, b, 2, &settings, &now()).unwrap();
            let (mut pieces, mut back) = (1, false);
            let mut reached = 0;
            while let Ended::Stopped { point, by } = ended {
                assert_eq!(by, StoppedBy::Deadline);
                assert!(point < steps);
                back |= point <= reached;
                reached = point;
                one = other();
                ended = resume_overlapping(&mut one, &now()).unwrap().0;
                pieces += 1;
            }
            assert!(back && pieces > steps, "{mode:?}: {pieces} pieces");
            equal(ended, one.count, "wall");

            // One step before a first child's maximum, its region open.
            let first = (whole.spawns.iter())
                .find(|s| s.back.steps >= 2)
                .expect("a child propagated back two steps or more");
            let at = (first.time / settings.dt).round() as usize - 1;
            let stop = root.join("stop");
            let under = |name: &str| Files {
                stop_file: Some(stop.clone()),
                ..files(name)
            };
            let there = || fs::read(&stop).unwrap() == b"mine";
            let (mut one, b) = begin();
            let f = Files {
                every: at,
                ..under("file")
            };
            fs::create_dir_all(&f.dir).unwrap();
            let output = Output::in_dir(&f.dir);
            output.create(false).unwrap();
            let mut memo = Memo::new(&mut one, Some(Overlaps::between), b.tbfs().len(), true);
            let mut state = State::new(b, 2, &settings, &memo, Some(output)).unwrap();
            let ended = drive(&mut memo, &mut state, &f, &mut |m, s| {
                fs::write(&stop, "mine").unwrap();
                save(&f.dir, m, s)
            })
            .unwrap();
            let by = StoppedBy::File;
            let stopped_at = |ended: &Ended<_>, p| matches!(ended, Ended::Stopped { point, by: b } if (*point, *b) == (p, by));
            assert!(stopped_at(&ended, at) && there());
            let count = one.count;
            let mut again = other();
            let (ended, _) = resume_overlapping(&mut again, &under("file")).unwrap();
            assert!(stopped_at(&ended, at) && there());
            assert_eq!(again.count, count, "evaluated under the stop file");

            let (mut one, b) = begin();
            let count = one.count;
            let ended = start_overlapping(&mut one, b, 2, &settings, &under("start")).unwrap();
            assert!(stopped_at(&ended, 0) && there());
            assert_eq!(one.count, count, "evaluated under the stop file");

            fs::remove_file(&stop).unwrap();
            for name in ["file", "start"] {
                let mut one = other();
                let (ended, _) = resume_overlapping(&mut one, &under(name)).unwrap();
                equal(ended, one.count, name);
            }
            println!("{mode:?} {refine:?}: {pieces} pieces by the deadline, the file at {at}");
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// #5188: on the cone at an offset of one width, both modes, spawning on
    /// (the toy's settings, dt = 2 to t = 600, one sample), at 1 and (#5422)
    /// 4 amplitude substeps, a run stopped
    /// inside an open coupling region (a region whose first child is not
    /// made yet, so that the resumed run goes back to before the stop) and
    /// resumed by a surrogate seeded otherwise equals the uninterrupted run
    /// exactly: amplitudes, every TBF's Gaussian, point, carried state and
    /// signs, the spawns, refusals, norm drift and bound, and the output
    /// files byte for byte. The uninterrupted checkpointed run is [`run`]'s
    /// to the bit. A checkpoint truncated by hand is refused by name and
    /// the previous generation resumes to the same run and files.
    ///
    /// The same holds refined (#5420, every interval as two substeps), and
    /// (#5429) with a coupling region's intervals at a quarter step, the
    /// region open at the stop and its first child joining between the
    /// grid's points. That last case is run again (#6210) under
    /// [`Propagator::Orthonormal`] at a cut wide enough to leave directions
    /// out, one record a step in time's order through every rebuild. The
    /// cases of the centroid's elements hold in mode `Crude` too (#6232).
    #[test]
    fn a_resumed_run_is_the_uninterrupted_one() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone);
        let root = std::env::temp_dir().join(format!("fb-aims-5188-{}", std::process::id()));
        let halved = Refine {
            least: 1,
            ..Refine::default()
        };
        let coupled = Refine {
            coupling: 2,
            ..Refine::default()
        };
        let default = Propagator::Midpoint;
        let wide = Propagator::Orthonormal { cut: 0.3 };
        let cases = [
            (Elements::Centroid, 1, None, default),
            (Elements::Centroid, 4, None, default),
            (Elements::Centroid, 1, Some(halved), default),
            (Elements::Centroid, 1, Some(coupled), default),
            (Elements::Centres, 1, None, default),
            (Elements::Centroid, 1, Some(coupled), wide),
        ]
        .into_iter()
        .flat_map(|(e, n, r, p)| {
            let mut modes = vec![Coupling::Vector, Coupling::Overlap];
            if e == Elements::Centroid {
                modes.push(Coupling::Crude);
            }
            modes.into_iter().map(move |m| (e, m, n, r, p))
        });
        for (elements, mode, substeps, refine, propagator) in cases {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements,
                substeps,
                refine,
                selection: None,
                prune: None,
                propagator,
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let fresh = || Surrogate::new(model, Signs::Seeded(4963));
            let begin =
                |s: &mut Surrogate<_>| alone(s, g.clone(), 1, &masses, 2, &settings).unwrap();
            let dir = |name: &str| {
                root.join(format!(
                    "{elements:?}-{mode:?}-{substeps}-{:?}-{propagator:?}-{name}",
                    refine.map(|r| (r.least, r.coupling))
                ))
            };
            let files = |name: &str, stop| Files {
                dir: dir(name),
                every: 10,
                stop,
                ..Default::default()
            };

            let mut s = fresh();
            let b = begin(&mut s);
            let plain = run_overlapping(&mut s, b, 2, &settings).unwrap();
            let mut s = fresh();
            let b = begin(&mut s);
            let Ended::Done(whole) =
                start_overlapping(&mut s, b, 2, &settings, &files("whole", None)).unwrap()
            else {
                panic!("no stop");
            };
            same(&whole, &plain);
            // The last checkpoint is at the readout, 300 = 30 × 10.
            assert_eq!(spawns(&dir("whole")).unwrap(), whole.spawns);
            assert_eq!(whole.projected.is_empty(), propagator == default);
            assert!(whole.projected.is_sorted_by(|a, b| a.0 < b.0));

            // One step before a first child's maximum, two or more steps
            // after the start of its region.
            let s0 = whole
                .spawns
                .iter()
                .find(|s| s.back.steps >= 2)
                .expect("a child propagated back two steps or more");
            if refine.is_some_and(|r| r.coupling > 0) {
                assert!((s0.joined / settings.dt).fract() != 0.0, "{s0:?}");
            }
            let stop = (s0.time / settings.dt).round() as usize - 1;
            let mut s = fresh();
            let b = begin(&mut s);
            let ended =
                start_overlapping(&mut s, b, 2, &settings, &files("cut", Some(stop))).unwrap();
            assert!(matches!(ended, Ended::Stopped { point, .. } if point == stop));
            let held = load(&fresh(), &dir("cut").join(checkpoint::LATEST)).unwrap();
            let open = held.state.history.iter().enumerate().any(|(i, h)| {
                h.iter().enumerate().any(|(j, w)| {
                    w.entry.is_some_and(|e| {
                        e < Tick::grid(stop) && !held.state.first.contains(&(i, j, e))
                    })
                })
            });
            assert!(
                open,
                "{elements:?} {mode:?} {substeps}: no open region at the stop, point {stop}"
            );
            fs::create_dir_all(dir("truncated")).unwrap();
            for (name, bytes) in files_in(&dir("cut")) {
                fs::write(dir("truncated").join(name), bytes).unwrap();
            }

            let other = || Surrogate::new(model, Signs::Seeded(1));
            let (ended, resumed) = resume_overlapping(&mut other(), &files("cut", None)).unwrap();
            assert_eq!(resumed.from, dir("cut").join(checkpoint::LATEST));
            assert_eq!(resumed.refused, None);
            let Ended::Done(cut) = ended else {
                panic!("no stop");
            };
            same(&cut, &whole);
            let output = |name: &str| {
                files_in(&dir(name))
                    .into_iter()
                    .filter(|(n, _)| [POPULATIONS, TBFS, AMPLITUDES].contains(&n.as_str()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(output("cut"), output("whole"));
            assert_eq!(output("whole").len(), 3);
            weights_sum_to_the_populations(&dir("whole"));

            let latest = dir("truncated").join(checkpoint::LATEST);
            let text = fs::read(&latest).unwrap();
            fs::write(&latest, &text[..text.len() / 2]).unwrap();
            let (ended, resumed) =
                resume_overlapping(&mut other(), &files("truncated", None)).unwrap();
            assert_eq!(resumed.from, dir("truncated").join(checkpoint::PREVIOUS));
            let refused = resumed.refused.expect("the latest refused");
            assert_eq!(refused.path, latest);
            assert!(refused.reason.starts_with("truncated"), "{refused}");
            let Ended::Done(truncated) = ended else {
                panic!("no stop");
            };
            same(&truncated, &whole);
            assert_eq!(output("truncated"), output("whole"));
            let lines = output("whole")
                .iter()
                .map(|(_, b)| b.iter().filter(|&&c| c == b'\n').count())
                .collect::<Vec<_>>();
            println!(
                "{elements:?} {mode:?}, {substeps} substeps, {refine:?}: {} spawns, stopped at point {stop} (region from {}), output lines {lines:?}; refused: {refused}",
                whole.spawns.len(),
                (s0.joined / settings.dt).round()
            );
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// Every line of `name` in `dir` after its header, those of points
    /// whose `t` is a multiple of `dt` alone.
    fn on_grid(dir: &Path, name: &str, dt: f64) -> Vec<String> {
        fs::read_to_string(dir.join(name))
            .unwrap()
            .lines()
            .skip(1)
            .filter(|l| {
                let t: f64 = l.split(' ').next().unwrap().parse().unwrap();
                (t / dt).fract() == 0.0
            })
            .map(str::to_owned)
            .collect()
    }

    /// #5420, the identity: with `least = k` (k = 1, 2) and spawning off,
    /// a run at dt = 2 is the run at `dt / 2^k` to the bit at the shared
    /// points: the amplitudes, every TBF's Gaussian, point, carried state and
    /// signs, the norm's drift and bound at the readout, and the output
    /// files' lines at every point of the coarse grid. Three TBFs (two on
    /// the upper state, one on the lower) on the cone at an offset of one
    /// width, both modes, to t = 600.
    #[test]
    fn a_refined_interval_is_the_finer_grid() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let mut rng = ChaCha8Rng::seed_from_u64(5420);
        let starts: Vec<Gaussian> = (0..3).map(|_| wigner(&mut rng, &cone)).collect();
        let root = std::env::temp_dir().join(format!("fb-aims-5420-{}", std::process::id()));
        for mode in [Coupling::Vector, Coupling::Overlap] {
            for k in [1, 2] {
                let coarse = Settings {
                    mode,
                    spawning: Spawning {
                        threshold: f64::INFINITY,
                        ..Spawning::new(Direction::Coupling)
                    },
                    dt: 2.0,
                    time: 600.0,
                    elements: Elements::Centroid,
                    substeps: 1,
                    refine: Some(Refine {
                        least: k,
                        ..Refine::default()
                    }),
                    selection: None,
                    prune: None,
                    propagator: Default::default(),
                    flip: Default::default(),
                    field: None,
                    norm_step: None,
                    norm_run: None,
                };
                let fine = Settings {
                    dt: coarse.dt / f64::from(1 << k),
                    refine: None,
                    ..coarse
                };
                let go = |settings: &Settings, name: &str| {
                    let mut s = Surrogate::new(model, Signs::Seeded(5421));
                    let tbfs = starts
                        .iter()
                        .zip([1, 1, 0])
                        .map(|(g, state)| {
                            let c = couplings(state, 2, mode);
                            Tbf::new(&mut s, g.clone(), state, &masses, c).unwrap()
                        })
                        .collect();
                    let c = vec![
                        Complex64::new(0.8, 0.0),
                        Complex64::new(0.0, 0.6),
                        Complex64::new(0.0, 0.0),
                    ];
                    let b = Basis::new(tbfs, c, mode);
                    let files = Files {
                        dir: root.join(format!("{mode:?}-{k}-{name}")),
                        every: 0,
                        stop: None,
                        ..Default::default()
                    };
                    let Ended::Done(o) = start(&mut s, b, 2, settings, &files).unwrap() else {
                        panic!("no stop");
                    };
                    (*o, files.dir)
                };
                let (a, a_dir) = go(&coarse, "coarse");
                let (b, b_dir) = go(&fine, "fine");
                assert_eq!(a.rejections, Rejections::default(), "{mode:?} {k}");
                assert!(a.spawns.is_empty());
                same(&a, &b);
                for name in [POPULATIONS, TBFS] {
                    let lines = on_grid(&a_dir, name, coarse.dt);
                    assert_eq!(lines.len(), on_grid(&a_dir, name, fine.dt).len());
                    assert_eq!(
                        lines,
                        on_grid(&b_dir, name, coarse.dt),
                        "{mode:?} {k} {name}"
                    );
                }
                println!(
                    "{mode:?}, least {k}: identical to dt = {}, {} lines of {TBFS}",
                    fine.dt,
                    on_grid(&a_dir, TBFS, coarse.dt).len()
                );
            }
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// A backend that refuses as not converged every call whose geometry
    /// is further than `bound` from its carried point's, which it carries.
    struct Leash<E> {
        inner: E,
        bound: f64,
        refusals: usize,
        /// The widest distance of a call it answered.
        widest: f64,
    }

    impl<E: Electronic> Electronic for Leash<E> {
        type Carried = (Vec<f64>, E::Carried);

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Self::Carried>,
        ) -> Result<(Point, Self::Carried), electronic::Error> {
            if let Some((from, _)) = carried {
                let d = geometry
                    .iter()
                    .zip(from)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                if d > self.bound {
                    self.refusals += 1;
                    return Err(electronic::Error::NotConverged { iterations: 50 });
                }
                self.widest = self.widest.max(d);
            }
            let (p, c) = self
                .inner
                .evaluate(geometry, want, carried.map(|(_, c)| c))?;
            Ok((p, (geometry.to_vec(), c)))
        }
    }

    /// #5420, the rejection: one TBF on the wide cut (the packet's centre,
    /// p = 20, dt = 2, a step of about 0.02 bohr), mode `Overlap`, spawning
    /// on (a first child propagated back, its back steps refined too), over
    /// [`Leash`] at 0.012 bohr: the run completes, every call answered is
    /// within the bound, at least one substep was refused, and it is the
    /// uncached run to the bit (the record's rejections, the spawns, every
    /// TBF's Gaussian): the child's refusals retake an interval at another
    /// level, and no lookup past it returns the old path's evaluation
    /// (#5564). The record counts the refusals on the path taken (a first
    /// child's rebuild rolls back what the abandoned path refused), so it is
    /// not the backend's total; the energy trigger is off. At 0.002,
    /// below the floor's step of about 0.0025, the run stops at the first
    /// interval with the floor's error, naming it: t = 0, a substep of 0.25.
    #[test]
    fn a_refused_substep_is_retaken_finer() {
        let cut = Cut::WIDE;
        let settings = Settings {
            mode: Coupling::Overlap,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 900.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: Some(Refine {
                energy: f64::INFINITY,
                ..Refine::default()
            }),
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let go = |bound: f64, keep: bool| {
            let mut s = Leash {
                inner: Surrogate::new(cut, Signs::Seeded(5422)),
                bound,
                refusals: 0,
                widest: 0.0,
            };
            let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
            let b = alone(&mut s, g, 1, &[cut.mass()], 2, &settings).unwrap();
            let o = run_kept(&mut s, None, b, 2, &settings, keep);
            (o, s.refusals, s.widest)
        };
        let (o, refusals, widest) = go(0.012, true);
        let o = o.unwrap();
        assert!(widest <= 0.012, "{widest}");
        assert!(refusals > 0);
        assert!(o.rejections.not_converged > 0);
        assert_eq!(o.rejections.total(), o.rejections.not_converged);
        assert!(o.spawns.iter().any(|s| s.back.steps > 0), "{:?}", o.spawns);
        let (u, uncached, _) = go(0.012, false);
        let u = u.unwrap();
        assert_eq!(o.rejections, u.rejections);
        assert_eq!(o.spawns, u.spawns);
        let gaussians = |o: &Outcome<_>| -> Vec<Gaussian> {
            o.basis
                .tbfs()
                .iter()
                .map(|t| t.gaussian().clone())
                .collect()
        };
        assert_eq!(gaussians(&o), gaussians(&u));
        println!(
            "the record's {:?}; the backend refused {refusals} calls cached, {uncached} \
             uncached; widest call {widest:e}, {} spawns",
            o.rejections,
            o.spawns.len()
        );

        let (o, _, _) = go(0.002, true);
        let e = o.unwrap_err();
        assert_eq!(
            e,
            Error::Floor(Floor {
                time: 0.0,
                substep: 0.25,
                trigger: Trigger::NotConverged,
            })
        );
        println!("{e}");
    }

    /// [`basis::tests::THREE`] on the wide cut in mode `Crude`, all overlapping,
    /// through the passage at dt = 2 to t = 800, spawning shut: under
    /// [`Propagator::Midpoint`] the run whose norm drifts by 1.3e-4
    /// (`basis::tests::crude_norm_drift_is_the_integrators`), `bounds` its
    /// [`Settings::norm_step`] and [`Settings::norm_run`]. With it the norm at
    /// every point reached, the start's first.
    fn losing(
        refine: Option<Refine>,
        bounds: [Option<f64>; 2],
    ) -> (Result<Outcome<Eigenvectors>, Error>, Vec<f64>) {
        use crate::basis::tests::{AMPLITUDES, THREE, crude};
        let (mut s, basis) = crude(Signs::Seeded(6221), &THREE, &AMPLITUDES);
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning {
                threshold: f64::INFINITY,
                ..Spawning::new(Direction::Coupling)
            },
            dt: 2.0,
            time: 800.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine,
            selection: None,
            propagator: Propagator::Midpoint,
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: bounds[0],
            norm_run: bounds[1],
        };
        let mut norms = vec![];
        let o = run_watched(&mut s, basis, 2, &settings, 1, &mut |_, b| {
            norms.push(b.norm())
        });
        (o, norms)
    }

    /// The refinement that only the norm's bound starts.
    const BY_NORM: Refine = Refine {
        levels: 3,
        energy: f64::INFINITY,
        least: 0,
        coupling: 0,
    };

    /// #7068: at a bound of half the largest step's change of the norm, the run
    /// that loses norm is refused at the first step past it, named with its
    /// change, and with [`Settings::refine`] runs to the readout, every interval's
    /// change within the bound: the midpoint's error is third order in a step,
    /// so a halving leaves a quarter of the interval's. No other trigger fired.
    /// A bound at the largest change itself refuses nothing and leaves the run
    /// as it is to the bit; at the floor the refusal is [`Error::Floor`].
    #[test]
    fn a_step_that_changes_the_norm_is_refused_and_retaken_finer() {
        let (plain, norms) = losing(None, [None; 2]);
        let plain = plain.unwrap();
        assert_eq!(norms.len(), 401);
        let changes =
            |norms: &[f64]| -> Vec<f64> { norms.windows(2).map(|w| (w[1] - w[0]).abs()).collect() };
        let free = changes(&norms);
        let largest = free.iter().copied().fold(0.0, f64::max);
        let bound = largest / 2.0;
        let first = free.iter().position(|&x| x > bound).unwrap();

        let (refused, reached) = losing(None, [Some(bound), None]);
        let refused = refused.unwrap_err();
        assert_eq!(
            refused,
            Error::NormStep {
                time: 2.0 * first as f64,
                change: free[first],
                bound,
            }
        );
        assert_eq!(reached, norms[..=first]);
        let text = refused.to_string();
        assert!(text.contains("the norm changed by"), "{text}");

        let (refined, reached) = losing(Some(BY_NORM), [Some(bound), None]);
        let refined = refined.unwrap();
        assert_eq!(reached.len(), 401);
        let kept = changes(&reached).into_iter().fold(0.0, f64::max);
        assert!(kept <= bound, "{kept:e} over {bound:e}");
        assert!(refined.rejections.norm > 0);
        assert_eq!(refined.rejections.total(), refined.rejections.norm);
        assert!(refined.norm_drift < plain.norm_drift);
        println!(
            "drift {:.2e}, largest step {largest:.2e}; bound {bound:.2e}: {text}; refined, \
             {} refused, largest interval {kept:.2e}, drift {:.2e}",
            plain.norm_drift, refined.rejections.norm, refined.norm_drift
        );

        let (whole, _) = losing(None, [Some(largest), Some(plain.norm_drift)]);
        same(&whole.unwrap(), &plain);
        let (floor, _) = losing(
            Some(Refine {
                levels: 0,
                ..BY_NORM
            }),
            [Some(bound), None],
        );
        assert_eq!(
            floor.unwrap_err(),
            Error::Floor(Floor {
                time: 2.0 * first as f64,
                substep: 2.0,
                trigger: Trigger::Norm,
            })
        );
    }

    /// #7068: at a bound of half its drift the same run, not refined, ends at
    /// the first point past it, told with the norm there. Refined by a bound on
    /// the step that keeps the drift under it, it does not.
    #[test]
    fn a_run_ends_where_its_norm_has_drifted() {
        let (plain, norms) = losing(None, [None; 2]);
        let bound = plain.unwrap().norm_drift / 2.0;
        let drift = |norm: &f64| (norm - norms[0]).abs();
        let first = norms.iter().position(|x| drift(x) > bound).unwrap();
        let (ended, reached) = losing(None, [None, Some(bound)]);
        let ended = ended.unwrap_err();
        assert_eq!(
            ended,
            Error::NormRun {
                time: 2.0 * first as f64,
                norm: norms[first],
                drift: drift(&norms[first]),
                bound,
            }
        );
        assert_eq!(reached, norms[..first]);
        println!("{ended}");
        // A finer step everywhere has a quarter of the drift.
        let finer = Refine {
            least: 1,
            ..BY_NORM
        };
        let o = losing(Some(finer), [None, Some(bound)]).0.unwrap();
        assert!(o.norm_drift <= bound, "{:e}", o.norm_drift);
    }

    /// #7068: under [`Propagator::Orthonormal`] both bounds are on what the
    /// steps projected out, not on the norm: the cone's run at a cut that leaves
    /// directions out is refused at the step that first loses more than half the
    /// most any does, and ends where the losses first pass half their sum.
    #[test]
    fn the_orthonormal_steps_bounds_are_on_what_it_projects_out() {
        let wide = Propagator::Orthonormal { cut: 0.3 };
        let ran = |bounds| at_one_width_within(Coupling::Overlap, 1, wide, 1, bounds);
        let plain = ran([None; 2]).unwrap();
        let lost = &plain.projected;
        let bound = lost.iter().map(|(_, p)| p.norm).fold(0.0, f64::max) / 2.0;
        assert!(bound > 0.0);
        let (time, p) = lost.iter().find(|(_, p)| p.norm > bound).unwrap();
        let refused = ran([Some(bound), None]).unwrap_err();
        println!("{refused}");
        assert_eq!(
            refused,
            Error::NormStep {
                time: time - 2.0,
                change: p.norm,
                bound,
            }
        );

        let bound = plain.norm_bound / 2.0;
        let mut drift = 0.0;
        let (time, _) = (lost.iter())
            .find(|(_, p)| {
                drift += p.norm;
                drift > bound
            })
            .unwrap();
        let ended = ran([None, Some(bound)]).unwrap_err();
        println!("{ended}");
        let Error::NormRun {
            time: t, drift: d, ..
        } = ended
        else {
            panic!("{ended}");
        };
        assert_eq!((t, d), (*time, drift));
    }

    /// #7068: a run with both bounds, stopped before an interval the norm's
    /// bound refines and within the refined stretch, resumes to the
    /// uninterrupted one to the bit with its refusals; and a checkpoint from
    /// before the bounds and their count, made by hand by dropping their lines,
    /// reads as one without.
    #[test]
    fn a_resumed_run_keeps_the_norms_bounds() {
        let root = std::env::temp_dir().join(format!("fb-aims-7068-{}", std::process::id()));
        use crate::basis::tests::{AMPLITUDES, THREE, crude};
        let free = losing(None, [None; 2]).1;
        let change = |w: &[f64]| (w[1] - w[0]).abs();
        let bound = free.windows(2).map(change).fold(0.0, f64::max) / 2.0;
        let at = free.windows(2).position(|w| change(w) > bound).unwrap();
        let go = |name: &str, stop, bounds: [Option<f64>; 2]| {
            let (mut s, basis) = crude(Signs::Seeded(6221), &THREE, &AMPLITUDES);
            let settings = Settings {
                mode: Coupling::Crude,
                spawning: Spawning {
                    threshold: f64::INFINITY,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 800.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: Some(BY_NORM),
                selection: None,
                propagator: Propagator::Midpoint,
                prune: None,
                flip: Default::default(),
                field: None,
                norm_step: bounds[0],
                norm_run: bounds[1],
            };
            let files = Files {
                dir: root.join(name),
                stop,
                ..Default::default()
            };
            start_overlapping(&mut s, basis, 2, &settings, &files).unwrap()
        };
        let on = |name: &str| {
            let files = Files {
                dir: root.join(name),
                ..Default::default()
            };
            let mut s = Counted::new(Surrogate::new(Cut::WIDE, Signs::Seeded(1)));
            let (ended, _) = resume_overlapping(&mut s, &files).unwrap();
            let Ended::Done(o) = ended else {
                panic!("no stop");
            };
            o
        };
        let bounds = [Some(bound), Some(1.0)];
        let Ended::Done(whole) = go("whole", None, bounds) else {
            panic!("no stop");
        };
        for stop in [at, at + 2] {
            let name = format!("{stop}");
            go(&name, Some(stop), bounds);
            let resumed = on(&name);
            same(&resumed, &whole);
            assert_eq!(resumed.rejections, whole.rejections);
        }

        let Ended::Done(whole) = go("plain", None, [None; 2]) else {
            panic!("no stop");
        };
        go("old", Some(at), [None; 2]);
        let old = root.join("old");
        let body = checkpoint::body(&old.join(checkpoint::LATEST)).unwrap();
        let without: Vec<&str> = (body.lines())
            .filter(|l| !["norm_step -", "norm_run -", "norm 0"].contains(l))
            .collect();
        // The bounds once, the count in the record and in the one snapshot.
        assert_eq!(without.len() + 4, body.lines().count());
        checkpoint::save(&old, &without.join("\n")).unwrap();
        same(&on("old"), &whole);
        fs::remove_dir_all(&root).unwrap();
    }

    /// #5420, the energy trigger: one TBF alone on the narrow cut at
    /// dt = 50, spawning off, refinement at its defaults. The run is
    /// replayed here TBF by TBF (its motion does not depend on the
    /// amplitudes), each interval from level 0, a substep refused by its
    /// energy change over `energy` times [`refine::estimate`] or by a root
    /// flip: the replay ends at the run's Gaussian to the bit, with the
    /// run's rejections, every accepted substep within the bar, and at
    /// least one interval refined.
    #[test]
    fn the_energy_trigger_refines_the_narrow_cut() {
        let cut = Cut::NARROW;
        let refine = Refine::default();
        let settings = Settings {
            mode: Coupling::Overlap,
            spawning: Spawning {
                threshold: f64::INFINITY,
                ..Spawning::new(Direction::Coupling)
            },
            dt: 50.0,
            time: 900.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: Some(refine),
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        let mut s = Surrogate::new(cut, Signs::Seeded(5423));
        let b = alone(&mut s, g.clone(), 1, &[cut.mass()], 2, &settings).unwrap();
        let o = run(&mut s, b, 2, &settings).unwrap();

        let mut s = Surrogate::new(cut, Signs::Seeded(5424));
        let mut tbf = Tbf::new(&mut s, g, 1, &[cut.mass()], vec![]).unwrap();
        let (mut refined, mut energy, mut overlap, mut worst) = (0, 0, 0, 0.0_f64);
        for _ in 0..(settings.time / settings.dt).round() as usize {
            let start = tbf.clone();
            let mut level = 0;
            'interval: loop {
                assert!(level <= refine.levels, "the floor");
                let h = settings.dt / f64::from(1 << level);
                for _ in 0..1 << level {
                    let before = tbf.clone();
                    if tbf.step(&mut s, h).is_err() {
                        overlap += 1;
                    } else {
                        let ratio = (tbf.energy() - before.energy()).abs()
                            / refine::estimate(&before, &tbf, h);
                        if ratio <= refine.energy {
                            worst = worst.max(ratio);
                            continue;
                        }
                        energy += 1;
                    }
                    tbf = start.clone();
                    level += 1;
                    continue 'interval;
                }
                break;
            }
            refined += usize::from(level > 0);
        }
        assert_eq!(o.basis.tbfs()[0].gaussian(), tbf.gaussian());
        assert_eq!(
            (o.rejections.energy, o.rejections.overlap),
            (energy, overlap)
        );
        assert_eq!(o.rejections.not_converged, 0);
        assert!(
            refined > 0 && worst <= refine.energy,
            "{refined} refined, worst {worst}, {:?}",
            o.rejections
        );
        println!(
            "{refined} of {} intervals refined, {:?}, the largest accepted |ΔE| {worst:.3} of its estimate",
            (settings.time / settings.dt).round(),
            o.rejections
        );
    }

    /// #5484: a refused first child is decided at the point it is refused,
    /// not at its region's entry, so a rebuild to a point before that
    /// reopens the region, and the replay asks again from its entry. The
    /// `cone` binary's sample 18 (seed 4962, offset 0, mode `Overlap`
    /// along `∇ΔE`, dt = 1, repeated spawning) refuses two first children
    /// as frustrated, at t = 370 (entered at 307) and t = 371 (entered at
    /// 359), then
    /// makes one entered at 371 and rebuilds from there: the snapshots
    /// before 371 had been dropped, and the replayed region asked for 359.
    /// It runs to t = 600, its norm within [`Outcome::norm_bound`].
    #[test]
    fn a_rebuild_past_a_refused_first_child_keeps_its_entry() {
        const SAMPLE: usize = 18;
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, 0.0],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let settings = Settings {
            mode: Coupling::Overlap,
            spawning: Spawning::new(Direction::GradientDifference),
            dt: 1.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let cone = crate::model::Cone::STANDARD;
        // As `ensemble`'s sample 18.
        let mut rng = ChaCha8Rng::seed_from_u64(4962);
        let g = (0..=SAMPLE)
            .map(|_| wigner(&mut rng, &packet))
            .last()
            .unwrap();
        let mut s = Surrogate::new(cone, Signs::Seeded(4962 + 1 + SAMPLE as u64));
        let masses = vec![cone.mass(); cone.dim()];
        let basis = alone(&mut s, g, packet.state, &masses, 2, &settings).unwrap();
        let o = run(&mut s, basis, 2, &settings).unwrap();
        assert!(
            o.norm_drift <= o.norm_bound + 1e-12,
            "drift {:e}, bound {:e}",
            o.norm_drift,
            o.norm_bound
        );
        println!(
            "{} spawns, refusals {:?}, drift {:e} within {:e}",
            o.spawns.len(),
            o.refusals,
            o.norm_drift,
            o.norm_bound
        );
    }

    /// #5429, the identity: with `coupling = 2`, the spawn threshold at 0
    /// (so that the region is the whole run) and the energy trigger off, a
    /// run at dt = 2 is the unrefined run at dt = 0.5 to the bit at the
    /// shared points, spawning on (back-propagation and repeated spawns): the
    /// same spawns at the same times (their back-propagations' steps,
    /// excursions and bars), the same refusals, the amplitudes, every TBF's
    /// Gaussian, point, carried state and signs, the norm's drift and bound,
    /// and the output files' lines at every point of the coarse grid. One
    /// TBF on the cone at an offset of one width, both modes, to t = 300.
    #[test]
    fn a_coupling_region_is_the_finer_grid() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(5429), &cone);
        let root = std::env::temp_dir().join(format!("fb-aims-5429-{}", std::process::id()));
        const K: usize = 2;
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let coarse = Settings {
                mode,
                spawning: Spawning {
                    threshold: 0.0,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 300.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: Some(Refine {
                    energy: f64::INFINITY,
                    coupling: K,
                    ..Refine::default()
                }),
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let fine = Settings {
                dt: coarse.dt / f64::from(1 << K),
                refine: None,
                ..coarse
            };
            let go = |settings: &Settings, name: &str| {
                // Mode `Overlap` has no `Λ` at t = 0, so the coarse run's first
                // interval is taken whole, refused as ending in the region,
                // and retaken: one call more, which would draw the later
                // calls' signs otherwise.
                let signs = match mode {
                    Coupling::Vector => Signs::Seeded(5430),
                    _ => Signs::Off,
                };
                let mut s = Surrogate::new(model, signs);
                let b = alone(&mut s, g.clone(), 1, &masses, 2, settings).unwrap();
                let files = Files {
                    dir: root.join(format!("{mode:?}-{name}")),
                    every: 0,
                    stop: None,
                    ..Default::default()
                };
                let Ended::Done(o) = start(&mut s, b, 2, settings, &files).unwrap() else {
                    panic!("no stop");
                };
                (*o, files.dir)
            };
            let (a, a_dir) = go(&coarse, "coarse");
            let (b, b_dir) = go(&fine, "fine");
            same(&a, &b);
            let back: usize = a.spawns.iter().map(|s| s.back.steps).sum();
            let repeated = a.spawns.iter().filter(|s| s.back.verlet_bar == 0.0).count();
            assert!(back > 0 && repeated > 0, "{mode:?}: {:?}", a.spawns);
            let off_grid = a
                .spawns
                .iter()
                .filter(|s| (s.time / coarse.dt).fract() != 0.0)
                .count();
            assert!(off_grid > 0, "{mode:?}: {:?}", a.spawns);
            for name in [POPULATIONS, TBFS] {
                let lines = on_grid(&a_dir, name, coarse.dt);
                assert_eq!(lines.len(), on_grid(&a_dir, name, fine.dt).len());
                assert_eq!(lines, on_grid(&b_dir, name, coarse.dt), "{mode:?} {name}");
            }
            println!(
                "{mode:?}, coupling {K}: identical to dt = {}: {} spawns ({off_grid} between \
                 the grid's points, {repeated} repeated, {back} steps back), {} refusals, \
                 rejections {:?}, {} lines of {TBFS}",
                fine.dt,
                a.spawns.len(),
                a.refusals.len(),
                a.rejections,
                on_grid(&a_dir, TBFS, coarse.dt).len()
            );
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// #5429: with `coupling = 2` (spawning on, the defaults otherwise), on
    /// the wide cut and on the cone at an offset of one width, every mode,
    /// every first child joins between the grid's points, and the rebuild
    /// from there makes no call twice (as [`kept_evaluations_are_not_repeated`]
    /// tells calls apart), the uncached run's to the bit: the spawns,
    /// refusals, rejections, populations, norm's drift, amplitudes and every
    /// TBF's Gaussian and point. In mode `Crude` (#6232) the rebuild makes
    /// fewer overlaps than the uncached run too.
    #[test]
    fn a_rebuild_from_a_substep_repeats_no_evaluation() {
        let cut = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: Some(Refine {
                    coupling: 2,
                    ..Refine::default()
                }),
                selection: None,
                prune: None,
                propagator: Default::default(),
                flip: Default::default(),
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let runs = |keep| {
                [
                    sampled(&Cut::WIDE, &cut, 4961, &settings, keep),
                    sampled(&crate::model::Cone::STANDARD, &cone, 4962, &settings, keep),
                ]
            };
            for ((o, count, calls), (u, uncounted, _)) in runs(true).into_iter().zip(runs(false)) {
                let mut seen = HashSet::new();
                for (bits, want, carried) in &calls {
                    let key = (
                        bits,
                        &want.gradients,
                        &want.couplings,
                        want.overlap,
                        carried,
                    );
                    assert!(seen.insert(key), "{mode:?}: evaluated twice: {key:?}");
                }
                let first: Vec<_> = o.spawns.iter().filter(|s| s.back.steps > 0).collect();
                assert!(!first.is_empty(), "{mode:?}: {:?}", o.spawns);
                for s in &first {
                    assert!((s.joined / settings.dt).fract() != 0.0, "{mode:?}: {s:?}");
                }
                assert_eq!(o.spawns, u.spawns);
                assert_eq!(o.refusals, u.refusals);
                assert_eq!(o.rejections, u.rejections);
                assert_eq!(o.populations(2), u.populations(2));
                assert_eq!(o.norm_drift, u.norm_drift);
                assert_eq!(o.basis.amplitudes(), u.basis.amplitudes());
                for (a, b) in o.basis.tbfs().iter().zip(u.basis.tbfs()) {
                    assert_eq!(a.gaussian(), b.gaussian());
                    assert_eq!(a.point(), b.point());
                }
                assert!(uncounted.total > count.total);
                if mode == Coupling::Crude {
                    assert!(uncounted.overlaps > count.overlaps && count.overlaps > 0);
                    println!(
                        "{} overlaps, {} uncached",
                        count.overlaps, uncounted.overlaps
                    );
                }
                println!(
                    "{mode:?}: {} spawns, first children joined at {:?}, rejections {:?}; \
                     {} evaluations, {} uncached",
                    o.spawns.len(),
                    first.iter().map(|s| s.joined).collect::<Vec<_>>(),
                    o.rejections,
                    count.total,
                    uncounted.total
                );
            }
        }
    }

    /// #5429, the narrow cut: the `cut` binary's zeroth-order row (`d, c0`:
    /// 50 samples, seed 4961, direction `d`, the centroid, to t = 900), both
    /// modes, at dt = 16 with `coupling = 4` (a step of 1 in the region)
    /// against dt = 1: the lower population within 0.01, where dt = 16
    /// unrefined, printed, is 0.007 and 0.010 off.
    #[test]
    fn the_narrow_cut_at_a_coarse_step() {
        let packet = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        let pool = pool(0);
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let lower = |dt: f64, refine: Option<Refine>| {
                let settings = Settings {
                    mode,
                    spawning: Spawning::new(Direction::Coupling),
                    dt,
                    time: 900.0,
                    elements: Elements::Centroid,
                    substeps: 1,
                    refine,
                    selection: None,
                    prune: None,
                    propagator: Default::default(),
                    flip: Default::default(),
                    field: None,
                    norm_step: None,
                    norm_run: None,
                };
                let e = ensemble(&Cut::NARROW, &packet, 50, 4961, &settings, &pool).unwrap();
                let rejections = e.outcomes.iter().fold(Rejections::default(), |mut a, o| {
                    a += o.rejections;
                    a
                });
                (e.populations[0], rejections)
            };
            let (fine, _) = lower(1.0, None);
            let (whole, _) = lower(16.0, None);
            let coupled = Refine {
                coupling: 4,
                ..Refine::default()
            };
            let (refined, rejections) = lower(16.0, Some(coupled));
            println!(
                "{mode:?}: dt = 1 {fine:.4}, dt = 16 {whole:.4} ({:+.4}), dt = 16 coupling 4 \
                 {refined:.4} ({:+.4}), rejections {rejections:?}",
                whole - fine,
                refined - fine
            );
            assert!(
                (refined - fine).abs() <= 0.01,
                "{mode:?}: {refined} against {fine}"
            );
        }
    }

    /// The wide cut in x beside a free, light coordinate y (masses 2000 and
    /// 5), dt = 2, spawning without repeats.
    fn beside(mode: Coupling, tested: Tested) -> (LvcSurrogate, Settings) {
        let sigma_x = vec![vec![0.0, 0.005], vec![0.005, 0.0]];
        let sigma_z = vec![vec![0.01, 0.0], vec![0.0, -0.01]];
        let none = vec![vec![0.0; 2]; 2];
        let model = Lvc::new(vec![2000.0, 5.0], &none, &sigma_x, &[sigma_z, none.clone()]).unwrap();
        let settings = Settings {
            mode,
            spawning: Spawning {
                repeated: false,
                tested,
                ..Spawning::new(Direction::Coupling)
            },
            dt: 2.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Default::default(),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        (LvcSurrogate::new(model, Signs::Seeded(6832)), settings)
    }

    /// The parent of [`beside`], on the upper state towards the crossing.
    fn parent(s: &mut LvcSurrogate, mode: Coupling) -> Tbf<Vectors> {
        let g = Gaussian::new(vec![-3.0, 0.0], vec![20.0, 0.0], 0.0, vec![0.5, 2.0]);
        Tbf::new(s, g, 1, &[2000.0, 5.0], couplings(1, 2, mode)).unwrap()
    }

    /// Whether nothing is refused but by the cap, which the tests below set
    /// to end a run with the first child: its own maximum, met on the run's
    /// last step, then costs nothing.
    fn only_capped(o: &Outcome<Vectors>) -> bool {
        (o.refusals.iter()).all(|(_, r)| matches!(r, spawn::Refusal::Capped(_)))
    }

    /// The first spawn of the parent alone.
    fn alone_spawns(mode: Coupling) -> Spawn {
        let (mut s, settings) = beside(mode, Tested::Spawn);
        let basis = Basis::new(vec![parent(&mut s, mode)], vec![1.0.into()], mode);
        run_overlapping(&mut s, basis, 2, &settings).unwrap().spawns[0].clone()
    }

    /// The parent, and with no amplitude a TBF on the child's state that is on
    /// the child's own path in x, 0.5 bohr behind, and crosses it in y at the
    /// point `after` steps from where the child joins: there they overlap by
    /// 0.88, and 15 steps from it by under 1e-9.
    fn crossed(
        s: &mut LvcSurrogate,
        settings: &Settings,
        first: &Spawn,
        after: usize,
    ) -> Basis<Vectors> {
        let (mode, dt) = (settings.mode, settings.dt);
        let parent = parent(s, mode);
        let mut at = parent.clone();
        for _ in 0..(first.time / dt).round() as usize {
            at.step(s, dt).unwrap();
        }
        let pairs = couplings(0, 2, mode);
        let child = spawn::child(s, &at, 0, Direction::Coupling, pairs.clone(), &[]);
        let back = first.back.steps - after;
        let (child, _) = spawn::back_propagate(s, child.unwrap().unwrap(), back, dt).unwrap();
        let g = child.gaussian();
        let g = Gaussian::new(
            vec![g.centre[0] - 0.5, 0.0],
            vec![g.momentum[0], 1.0],
            0.0,
            g.width.clone(),
        );
        let other = Tbf::new(s, g, 0, &[2000.0, 5.0], pairs).unwrap();
        let start = (first.joined / dt).round() as usize + after;
        let (other, _) = spawn::back_propagate(s, other, start, dt).unwrap();
        let c = vec![1.0.into(), 0.0.into()];
        Basis::new(vec![parent, other], c, mode)
    }

    /// #6832: a TBF that crosses the child where it joins is let by at the
    /// spawn and refuses it at the entry and over the path; one that crosses it
    /// midway refuses it over the path alone. The run ends one step past the
    /// spawn, before the other TBF's own maximum. Every setting has made the
    /// same evaluations by then but for the admitted child's from where it
    /// joined, one a step and in mode `Vector` one a centroid and point: none is
    /// the test's. In mode `Crude`, by the span, the entry's test makes the two
    /// overlaps the child would have joined with, and the path's two more at
    /// each point within it.
    #[test]
    fn a_child_is_tested_where_it_is_asked_to_be() {
        for (mode, span) in [
            (Coupling::Vector, true),
            (Coupling::Crude, false),
            (Coupling::Crude, true),
        ] {
            let first = alone_spawns(mode);
            let steps = first.back.steps;
            assert!(steps >= 30, "{first:?}");
            for (after, entry_refuses) in [(0, true), (steps / 2, false)] {
                let ran = |tested, keep| {
                    let (mut s, mut settings) = beside(mode, tested);
                    settings.spawning.span = span;
                    settings.spawning.cap = 3;
                    settings.time = first.time + settings.dt;
                    let basis = crossed(&mut s, &settings, &first, after);
                    let mut s = Counted::new(s);
                    let between = Some(Overlaps::between as Between<_>);
                    let o = run_kept(&mut s, between, basis, 2, &settings, keep).unwrap();
                    (o, s.count)
                };
                let (o, admitted) = ran(Tested::Spawn, true);
                assert_eq!(o.spawns.len(), 1, "{:?}", o.refusals);
                assert!(only_capped(&o), "{:?}", o.refusals);
                assert_eq!(o.spawns[0].back.steps, steps);
                // From where it joined to the end, the step past the spawn.
                let own = steps + 1;
                for tested in [Tested::Entry, Tested::Path] {
                    let (o, count) = ran(tested, true);
                    let (u, _) = ran(tested, false);
                    assert_eq!((&o.spawns, &o.refusals), (&u.spawns, &u.refusals));
                    assert_eq!(o.basis.amplitudes(), u.basis.amplitudes());
                    println!(
                        "{mode:?} span {span}, crossed {after} of {steps}, {tested:?}: {:?}, \
                         {count:?}, admitted {admitted:?}",
                        o.refusals
                    );
                    let within = match tested {
                        Tested::Path if span && mode == Coupling::Crude => 2 * (steps - 1),
                        _ => 0,
                    };
                    let pairs = if mode == Coupling::Crude { 2 } else { 0 };
                    if tested == Tested::Entry && !entry_refuses {
                        assert!(o.spawns.len() == 1 && only_capped(&o));
                        assert_eq!(count, admitted);
                        continue;
                    }
                    assert!(o.spawns.is_empty(), "{:?}", o.spawns);
                    let [(t, why)] = o.refusals[..] else {
                        panic!("{:?}", o.refusals)
                    };
                    assert_eq!(t, first.time);
                    let x = match (tested, why) {
                        (Tested::Entry, spawn::Refusal::AtEntry(x)) => x,
                        (Tested::Path, spawn::Refusal::OnPath(x)) => x,
                        _ => panic!("{tested:?}: {why:?}"),
                    };
                    assert!(x > 0.85 && x <= 1.0, "{x}");
                    let centroids = match mode {
                        Coupling::Vector => 2 * (own + 1),
                        _ => 0,
                    };
                    assert_eq!(count.total + own + centroids, admitted.total);
                    let joining = if mode == Coupling::Crude && span {
                        2
                    } else {
                        0
                    };
                    assert_eq!(
                        count.overlaps + pairs * (own + 1),
                        admitted.overlaps + joining + within
                    );
                }
            }
        }
    }

    /// #6832: the child's momentum is changed by the gap, so its overlap with
    /// its parent is under 0.99: refused by that floor, naming the overlap,
    /// after the direction's evaluation and no other, and made without one.
    #[test]
    fn the_floor_refuses_a_child_apart_from_its_parent() {
        let first = alone_spawns(Coupling::Vector);
        let ran = |parent_floor, time: f64| {
            let (mut s, mut settings) = beside(Coupling::Vector, Tested::Spawn);
            settings.spawning.parent_floor = parent_floor;
            settings.spawning.cap = 2;
            settings.time = time;
            let basis = Basis::new(
                vec![parent(&mut s, settings.mode)],
                vec![1.0.into()],
                settings.mode,
            );
            let mut s = Counted::new(s);
            let o = run_overlapping(&mut s, basis, 2, &settings).unwrap();
            (o, s.count.total)
        };
        let end = first.time + 2.0;
        let (o, _) = ran(None, end);
        assert!(o.spawns.len() == 1 && only_capped(&o));
        let (o, count) = ran(Some(0.99), end);
        assert!(o.spawns.is_empty(), "{:?}", o.spawns);
        let [(t, spawn::Refusal::Apart(x))] = o.refusals[..] else {
            panic!("{:?}", o.refusals)
        };
        println!("overlap with the parent {x}");
        assert!(t == first.time && x < 0.99, "{t}: {x}");
        assert_eq!(count, (end / 2.0).round() as usize + 1);
        let (o, _) = ran(Some(x), end);
        assert!(o.spawns.len() == 1 && only_capped(&o), "at the floor");
    }

    /// #6832: under each setting, a run resumed from any of its checkpoints,
    /// those before a refusal, within the region after it and past it among
    /// them, is the uninterrupted one to the bit, its counts included, by a
    /// backend seeded otherwise, with a coupling region's steps whole and at a
    /// quarter. The child that joins is refused, as in
    /// `a_child_is_tested_where_it_is_asked_to_be`, or by the floor; the other
    /// TBF spawns after it.
    #[test]
    fn a_resumed_run_repeats_its_refusals() {
        let root = std::env::temp_dir().join(format!("fb-aims-6832-{}", std::process::id()));
        let quarter = Refine {
            coupling: 2,
            ..Refine::default()
        };
        for (mode, refine) in [Coupling::Vector, Coupling::Crude]
            .into_iter()
            .flat_map(|m| [None, Some(quarter)].map(|r| (m, r)))
        {
            let first = alone_spawns(mode);
            for (tested, floor) in [
                (Tested::Entry, None),
                (Tested::Path, None),
                (Tested::Spawn, Some(0.99)),
            ] {
                let (_, mut settings) = beside(mode, tested);
                settings.spawning.parent_floor = floor;
                settings.refine = refine;
                let begin = |name: &str, stop| {
                    let (mut s, _) = beside(mode, tested);
                    let basis = crossed(&mut s, &settings, &first, 0);
                    let mut s = Counted::new(s);
                    let files = Files {
                        dir: root.join(format!("{mode:?}-{}-{tested:?}-{name}", refine.is_some())),
                        every: 0,
                        stop,
                        ..Default::default()
                    };
                    let ended = start_overlapping(&mut s, basis, 2, &settings, &files).unwrap();
                    (ended, s.count, files)
                };
                let (Ended::Done(whole), count, _) = begin("whole", None) else {
                    panic!("no stop")
                };
                assert!(
                    whole.refusals.iter().any(|(_, r)| match r {
                        spawn::Refusal::AtEntry(_) => tested == Tested::Entry,
                        spawn::Refusal::OnPath(_) => tested == Tested::Path,
                        spawn::Refusal::Apart(_) => floor.is_some(),
                        _ => false,
                    }),
                    "{mode:?} {tested:?}: {:?}",
                    whole.refusals
                );
                let at = (first.time / settings.dt).round() as usize;
                for stop in [at - 5, at, at + 1, at + 3, at + 20, at + 40] {
                    let (ended, _, mut files) = begin(&format!("{stop}"), Some(stop));
                    assert!(matches!(ended, Ended::Stopped { .. }));
                    files.stop = None;
                    let model = beside(mode, tested).0.model().clone();
                    let mut other = Counted::new(LvcSurrogate::new(model, Signs::Seeded(1)));
                    let (ended, _) = resume_overlapping(&mut other, &files).unwrap();
                    let Ended::Done(cut) = ended else {
                        panic!("no stop")
                    };
                    same(&cut, &whole);
                    assert_eq!(other.count, count, "{mode:?} {tested:?} {stop}");
                }
                println!(
                    "{mode:?} {tested:?} {floor:?}, refined {}: {:?}, {} spawns",
                    refine.is_some(),
                    whole.refusals,
                    whole.spawns.len()
                );
            }
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// #6830: TBFs on the wide cut, 20 bohr and more from its coupling, each
    /// (centre, momentum, state, amplitude), in `settings`' mode.
    fn placed(
        s: &mut Counted<Surrogate<Cut>>,
        tbfs: &[(f64, f64, usize, f64)],
        settings: &Settings,
    ) -> Basis<Eigenvectors> {
        let mode = settings.mode;
        let made = tbfs.iter().map(|&(r, p, state, _)| {
            let g = Gaussian::new(vec![r], vec![p], 0.0, vec![0.5]);
            Tbf::new(s, g, state, &[Cut::WIDE.mass()], couplings(state, 2, mode)).unwrap()
        });
        let c = tbfs.iter().map(|t| Complex64::new(t.3, 0.0)).collect();
        Basis::new(made.collect(), c, mode)
    }

    fn pruning(mode: Coupling, time: f64) -> Settings {
        Settings {
            mode,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 200.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Default::default(),
            prune: Some(Prune {
                time,
                ..Prune::default()
            }),
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        }
    }

    /// The run of `tbfs` with its basis at every point, and its evaluations.
    type Watched = (
        Outcome<Eigenvectors>,
        Vec<(f64, Basis<Eigenvectors>)>,
        Evaluations,
    );
    fn watched(tbfs: &[(f64, f64, usize, f64)], settings: &Settings) -> Watched {
        let mut s = Counted::new(Surrogate::new(Cut::WIDE, Signs::Seeded(6830)));
        let basis = placed(&mut s, tbfs, settings);
        let mut points = vec![];
        let mut seen = |t: f64, b: &Basis<_>| points.push((t, b.clone()));
        let o = run_watched(&mut s, basis, 2, settings, 1, &mut seen).unwrap();
        assert!(o.spawns.is_empty());
        (o, points, s.count)
    }

    /// #6830: of three TBFs, two that overlap and one of amplitude 1e-2 apart
    /// from both, in norm 1 and each mode, the third is removed at the first
    /// step past the rule's time and not before. The norm falls by its Mulliken
    /// population, 1e-4, to 1e-14, and with that added has not moved but by
    /// the integrator's. No evaluation and no overlap is made for it after,
    /// and none again for the two that stay.
    #[test]
    fn a_dead_tbf_is_removed() {
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let settings = pruning(mode, 50.0);
            let tbfs = [
                (-20.0, 1.0, 0, 0.99995_f64.sqrt()),
                // Off the mirror of the first: a pair whose centroid stands makes no call.
                (21.0, -1.0, 0, 1e-2),
                (-24.0, 1.0, 0, 0.0),
            ];
            let (o, points, count) = watched(&tbfs, &settings);
            for (t, b) in &points {
                assert_eq!(b.tbfs().len(), if *t <= 50.0 { 3 } else { 2 }, "t = {t}");
            }
            let removed = &o.removals[..];
            let [r] = removed else { panic!("{removed:?}") };
            assert_eq!((r.time, &r.kept, &r.dropped), (52.0, &vec![0, 2], &vec![1]));

            // The population just before: it has been alone, so at its last point.
            let (before, after) = (&points[25].1, &points[26].1);
            let share = before.amplitudes()[1].norm_sqr();
            assert!((share - 1e-4).abs() < 1e-12, "{share:e}");
            let fell = before.norm() - after.norm();
            println!("{mode:?}: population {share:e}, the norm fell by {fell:e}");
            assert!((o.pruned - share).abs() <= 1e-14, "{:e}", o.pruned - share);
            assert!((o.pruned - fell).abs() <= o.norm_bound + 1e-14);
            assert_eq!(o.pruned, r.norm);
            let kept = (o.basis.norm() + o.pruned - before.norm()).abs();
            assert!(kept <= o.norm_bound + 1e-13, "{kept:e}");
            assert!(o.norm_drift <= o.norm_bound + 1e-13, "{:e}", o.norm_drift);

            // Three TBFs over 26 steps, then two over 74; their pairs alike,
            // each also at the start.
            let (steps, pairs) = (3 + 3 * 26 + 2 * 74, 3 * 27 + 74);
            let of = match mode {
                Coupling::Crude => (steps, pairs),
                _ => (steps + pairs, 0),
            };
            assert_eq!((count.total, count.overlaps), of, "{mode:?}");
        }
    }

    /// #6830: a TBF under the population stays while its `|S^χ|` with another
    /// is over 1e-3, on either state (4 bohr apart, 1.8e-2), where one 6 bohr
    /// apart (1.2e-4) goes; one that comes under the bar loses its clock, and one
    /// that leaves is removed the rule's time after; and of TBFs all
    /// dead the largest is left.
    #[test]
    fn a_tbf_that_overlaps_another_is_kept() {
        let settings = pruning(Coupling::Crude, 50.0);
        let one = 0.99995_f64.sqrt();
        let left = |apart: f64, state: usize| {
            let tbfs = [(-20.0, 0.0, 0, one), (-20.0 - apart, 0.0, state, 1e-2)];
            // Short of where the two states' forces part the pair.
            let settings = Settings {
                time: 100.0,
                ..settings
            };
            let (o, points, _) = watched(&tbfs, &settings);
            for (_, b) in &points {
                let t = b.tbfs();
                if t.len() == 2 {
                    let s = Pair::new(t[0].gaussian(), t[1].gaussian()).overlap();
                    assert_eq!(s.norm() > basis::CENTROID_SCREEN, apart < 5.0);
                    let share = mulliken(|i, j| b.overlap()[(i, j)], b.amplitudes())[1];
                    assert!(share.abs() < 1e-3 && share != 0.0, "{share:e}");
                }
            }
            o.basis.tbfs().len()
        };
        assert_eq!([left(4.0, 0), left(4.0, 1)], [2, 2]);
        assert_eq!([left(6.0, 0), left(6.0, 1)], [1, 1]);

        // At a relative momentum of 3 the bar is at 4.32 bohr. One comes under
        // it from 4.34 with its clock running, the other leaves from 4.1.
        let met = |b: &Basis<_>| {
            let t = b.tbfs();
            t.len() == 2
                && Pair::new(t[0].gaussian(), t[1].gaussian()).overlap().norm()
                    >= basis::CENTROID_SCREEN
        };
        let still = (-20.0, 0.0, 0, one);
        let (o, points, _) = watched(&[still, (-24.34, 3.0, 0, 1e-2)], &settings);
        assert!(!met(&points[0].1) && met(&points[25].1));
        assert_eq!(o.removals, []);
        let (o, points, _) = watched(&[still, (-24.1, -3.0, 0, 1e-2)], &settings);
        let last = points.iter().rposition(|(_, b)| met(b)).unwrap();
        assert!(last > 25, "{last}");
        assert_eq!(o.removals[0].time, points[last + 1].0 + 52.0);

        let settings = Settings {
            prune: Some(Prune {
                population: 2.0,
                time: 50.0,
            }),
            ..settings
        };
        let three = [
            (-20.0, 0.0, 0, 0.6),
            (20.0, 0.0, 0, 0.7),
            (40.0, 0.0, 0, 0.3),
        ];
        let (o, ..) = watched(&three, &settings);
        assert_eq!(o.removals.len(), 1);
        assert_eq!((o.removals[0].time, &o.removals[0].kept), (52.0, &vec![1]));
    }

    /// #6830: with its time come, a TBF stays while its own coupling region is
    /// open, or another's whose first child is not made, or at a point a child
    /// has joined, and goes once none of these holds; the regions, watches and
    /// identities of the others move to their new indices.
    #[test]
    fn a_dead_tbf_stays_where_a_region_needs_it() {
        let settings = pruning(Coupling::Vector, 0.0);
        let mut s = Counted::new(Surrogate::new(Cut::WIDE, Signs::Seeded(6830)));
        let tbfs = [(20.0, 0.0, 0, 1e-2), (-20.0, 0.0, 0, 1.0)];
        let basis = placed(&mut s, &tbfs, &settings);
        let mut memo = Memo::new(&mut s, None, 2, true);
        let mut state = State::new(basis, 2, &settings, &memo, None).unwrap();
        state.begin(&mut memo).unwrap();
        let rule = settings.prune.unwrap();
        let entry = Tick::grid(0);
        let mut left = |state: &mut State<_>, at: Tick| {
            prune(state, &mut memo, &rule, at);
            (state.basis.tbfs().len(), memo.ids.clone())
        };
        let (both, at) = ((2, vec![0, 1]), Tick::grid(1));

        state.history[0][1].entry = Some(entry);
        state.first.insert((0, 1, entry));
        assert_eq!(left(&mut state, at), both, "its own region");
        state.history[0][1].entry = None;
        state.history[1][1].entry = Some(entry);
        assert_eq!(left(&mut state, at), both, "another's, undecided");
        state.first.insert((1, 1, entry));
        let half = Tick::after(1, 1, 0);
        assert_eq!(left(&mut state, half), both, "within an interval");
        state.spawns.push(Spawn {
            time: 2.0,
            joined: 2.0,
            parent: 1,
            child: 2,
            state: 1,
            energy_error: 0.0,
            back: spawn::Back {
                steps: 0,
                energy_excursion: 0.0,
                verlet_bar: 0.0,
            },
            decoherence: 0.0,
            beside: None,
        });
        assert_eq!(left(&mut state, at), both, "a child joined there");
        assert_eq!(left(&mut state, Tick::grid(2)), (1, vec![1]));
        assert_eq!(state.first, HashSet::from([(0, 1, entry)]));
        assert_eq!(state.history.len(), 1);
        assert_eq!(state.history[0][1].entry, Some(entry));
        assert_eq!(state.track.dead, [None]);
        assert_eq!(state.removals[0].dropped, [0]);
        let all = departures(&state);
        assert_eq!((all.len(), &all[0].kept), (1, &vec![1]));
    }

    /// #6830: the cone's sample of [`a_resumed_run_is_the_uninterrupted_one`]
    /// with a dead TBF 30 bohr off, whose time comes inside the region of the
    /// other's first child, so that a rebuild goes back over its clock. Stopped
    /// before the removal and after it, and resumed, the run is the
    /// uninterrupted one to the bit, its output files byte for byte, in every
    /// mode; `populations.txt` has what was pruned beside the norm, the two
    /// adding up to the first within the drift. A checkpoint with no removal's
    /// fields is one of a run without the rule.
    #[test]
    fn a_resumed_run_is_the_uninterrupted_one_across_a_removal() {
        let cone = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = crate::model::Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone);
        let far = Gaussian::new(vec![-30.0, 0.0], vec![0.0; 2], 0.0, vec![0.5; 2]);
        let root = std::env::temp_dir().join(format!("fb-aims-6830-{}", std::process::id()));
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let settings = Settings {
                time: 600.0,
                ..pruning(mode, 470.0)
            };
            let begin = |s: &mut Surrogate<_>, settings: &Settings| {
                let pairs = couplings(1, 2, mode);
                let made =
                    [&g, &far].map(|g| Tbf::new(s, g.clone(), 1, &masses, pairs.clone()).unwrap());
                let c = [0.99995_f64.sqrt(), 1e-2].map(|c| Complex64::new(c, 0.0));
                Basis::new(made.into(), c.into(), settings.mode)
            };
            let dir = |name: &str| root.join(format!("{mode:?}-{name}"));
            let files = |name: &str, stop| Files {
                dir: dir(name),
                every: 10,
                stop,
                ..Default::default()
            };
            let go = |name: &str, stop, settings: &Settings| {
                let mut s = Surrogate::new(model, Signs::Seeded(4963));
                let b = begin(&mut s, settings);
                start_overlapping(&mut s, b, 2, settings, &files(name, stop)).unwrap()
            };
            let Ended::Done(whole) = go("whole", None, &settings) else {
                panic!("no stop");
            };
            let r = whole.removals.first().expect("a removal");
            let point = (r.time / settings.dt).round() as usize;
            assert_eq!(r.dropped, [1]);
            assert!(r.time > 472.0, "held back by the region: {r:?}");
            println!(
                "{mode:?}: {:?}, spawns {:?}",
                whole.removals,
                (whole.spawns.iter())
                    .map(|s| (s.joined, s.time))
                    .collect::<Vec<_>>()
            );
            for (name, stop) in [("before", point - 1), ("at", point), ("after", point + 15)] {
                let ended = go(name, Some(stop), &settings);
                assert!(matches!(ended, Ended::Stopped { point, .. } if point == stop));
                let mut other = Surrogate::new(model, Signs::Seeded(1));
                let (ended, _) = resume_overlapping(&mut other, &files(name, None)).unwrap();
                let Ended::Done(cut) = ended else {
                    panic!("no stop");
                };
                same(&cut, &whole);
                assert_eq!(cut.removals, whole.removals);
                assert_eq!(removals(&dir(name)).unwrap(), whole.removals);
                assert_eq!(cut.pruned.to_bits(), whole.pruned.to_bits());
                for file in [POPULATIONS, TBFS, AMPLITUDES] {
                    let read = |name: &str| fs::read(dir(name).join(file)).unwrap();
                    assert_eq!(read(name), read("whole"), "{mode:?} {name} {file}");
                }
            }
            let text = fs::read_to_string(dir("whole").join(POPULATIONS)).unwrap();
            assert!(text.starts_with("# t norm pruned populations"), "{text}");
            let rows: Vec<Vec<f64>> = (text.lines().skip(1))
                .map(|l| l.split(' ').map(|x| x.parse().unwrap()).collect())
                .collect();
            assert_eq!(rows.len(), 301);
            for row in &rows {
                assert_eq!(row.len(), 5);
                assert_eq!(row[2] > 0.0, row[0] >= r.time, "{row:?}");
                assert!((row[1] + row[2] - rows[0][1]).abs() <= whole.norm_drift + 1e-14);
            }

            // Without the rule the new fields are the defaults an older
            // checkpoint, which has none of them, is read as.
            let without = Settings {
                prune: None,
                ..settings
            };
            let Ended::Done(plain) = go("plain", None, &without) else {
                panic!("no stop");
            };
            assert_eq!((plain.pruned, plain.removals.len()), (0.0, 0));
            go("old", Some(50), &without);
            let body = checkpoint::body(&dir("old").join(checkpoint::LATEST)).unwrap();
            let new = ["prune ", "pruned ", "dead ", "removals ", "flip "];
            let old: Vec<&str> = (body.lines())
                .filter(|l| !new.iter().any(|n| l.starts_with(n)))
                .collect();
            assert!(old.len() + 8 <= body.lines().count());
            checkpoint::save(&dir("old"), &old.join("\n")).unwrap();
            let mut other = Surrogate::new(model, Signs::Seeded(1));
            let (ended, _) = resume_overlapping(&mut other, &files("old", None)).unwrap();
            let Ended::Done(old) = ended else {
                panic!("no stop");
            };
            same(&old, &plain);
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// A backend that keeps every pair whose `d_IJ` was asked for.
    struct Asked {
        inner: LvcSurrogate,
        pairs: HashSet<(usize, usize)>,
    }

    impl Electronic for Asked {
        type Carried = Vectors;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Vectors>,
        ) -> Result<(Point, Vectors), electronic::Error> {
            self.pairs.extend(&want.couplings);
            self.inner.evaluate(geometry, want, carried)
        }

        fn derivative_coupled(&self, i: usize, j: usize) -> bool {
            self.inner.derivative_coupled(i, j)
        }
    }

    impl Overlaps for Asked {
        fn between(
            &mut self,
            a: &Vectors,
            b: &Vectors,
        ) -> Result<Vec<Vec<f64>>, electronic::Error> {
            self.inner.between(a, b)
        }
    }

    /// `models/crossing.toml`'s diabats, a block each, and the settings of a
    /// run past their crossing with children made by the potential.
    fn diabats(mode: Coupling, elements: Elements) -> (LvcSurrogate, Settings) {
        let path = [env!("CARGO_MANIFEST_DIR"), "models", "crossing.toml"];
        let model = Lvc::read(&path.iter().collect::<PathBuf>()).unwrap();
        assert_eq!(model, Cut::WIDE.into());
        let s = LvcSurrogate::new(model, Signs::Seeded(6839));
        let settings = Settings {
            mode,
            spawning: Spawning {
                potential_threshold: Some(0.1),
                ..Spawning::new(Direction::Momentum)
            },
            dt: 2.0,
            time: 600.0,
            elements,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Default::default(),
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        (s.with_blocks(&[vec![0], vec![1]]).unwrap(), settings)
    }

    /// The parent on state 1 at the packet's centre, 4 bohr before the crossing.
    fn towards(s: &mut impl Electronic<Carried = Vectors>, settings: &Settings) -> Basis<Vectors> {
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        alone(s, g, 1, &[2000.0], 2, settings).unwrap()
    }

    /// #6839: children are made by a potential, in every mode (`Crude`, #7070)
    /// and by every pair element it takes. The first is made at the step where the
    /// parent's gap `0.02 |x|` is least, `x = −4 + 0.01 t + t²/400000` (Verlet
    /// is exact on a line), and joins where `0.005 / gap` first passed 0.1;
    /// every child's energy is its parent's within 1e-12 and no `d_IJ` is asked
    /// for. The population crosses. The run that keeps no evaluation is the
    /// same. With no threshold, or one the strength never passes, no child is made.
    #[test]
    fn a_potential_makes_children_at_the_least_gap() {
        for elements in [
            Elements::Centroid,
            Elements::Centres,
            Elements::Quadrature(5),
        ] {
            for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
                if mode == Coupling::Crude && elements != Elements::Centroid {
                    continue;
                }
                let (s, settings) = diabats(mode, elements);
                let ran = |settings: &Settings, keep| {
                    let mut s = Counted::new(s.clone());
                    let basis = towards(&mut s, settings);
                    let between = Some(Overlaps::between as Between<_>);
                    let o = run_kept(&mut s, between, basis, 2, settings, keep).unwrap();
                    (o, s.count)
                };
                let (o, count) = ran(&settings, true);
                assert_eq!(count.coupling, 0);
                assert!(!o.spawns.is_empty());
                for s in &o.spawns {
                    assert!(s.energy_error.abs() <= 1e-12, "{s:?}");
                }
                let gap = |n: &usize| {
                    let t = 2.0 * *n as f64;
                    0.02 * (-4.0 + 0.01 * t + t * t / 4e5).abs()
                };
                let least = (0..300).min_by(|a, b| gap(a).total_cmp(&gap(b))).unwrap();
                let entry = (0..300).find(|n| 0.005 / gap(n) > 0.1).unwrap();
                let first = &o.spawns[0];
                assert_eq!((first.parent, first.state), (0, 0));
                assert_eq!(
                    (first.time, first.joined),
                    (2.0 * least as f64, 2.0 * entry as f64)
                );
                let crossed = o.populations(2)[0];
                assert!((0.3..0.7).contains(&crossed), "{crossed}");
                let (u, uncounted) = ran(&settings, false);
                assert_eq!((&o.spawns, &o.refusals), (&u.spawns, &u.refusals));
                assert_eq!(o.basis.amplitudes(), u.basis.amplitudes());
                assert!(uncounted.total > count.total);

                for threshold in [None, Some(1e3)] {
                    let mut settings = settings;
                    settings.spawning.potential_threshold = threshold;
                    let (o, _) = ran(&settings, true);
                    assert!(o.spawns.is_empty() && o.refusals.is_empty());
                }
            }
        }
    }

    /// The run of `settings` with its children placed by hand, by nothing of
    /// [`Spawning`]'s: the parent alone to the point `joined`; from there it alone
    /// to the point `at`, a child there along the momentum, one TBF at each of the
    /// `offsets` from the child's momentum, propagated back to `joined` and added
    /// with no amplitude; and all of them to the readout, no child made.
    fn placed_by_hand(
        s: &mut LvcSurrogate,
        settings: &Settings,
        [joined, at]: [usize; 2],
        offsets: &[f64],
    ) -> Outcome<Vectors> {
        let dt = settings.dt;
        let shut = |time| Settings {
            spawning: Spawning::new(Direction::Momentum),
            time,
            ..*settings
        };
        let alone = towards(s, settings);
        let mut basis = run(s, alone, 2, &shut(joined as f64 * dt)).unwrap().basis;
        let mut parent = basis.tbfs()[0].clone();
        for _ in joined..at {
            parent.step(s, dt).unwrap();
        }
        let child = spawn::child(s, &parent, 0, Direction::Momentum, vec![], &[]);
        let child = child.unwrap().unwrap();
        for off in offsets {
            let p = child.gaussian().momentum[0] + off;
            let beside = child.clone().with_momentum(vec![p]);
            let (tbf, _) = spawn::back_propagate(s, beside, at - joined, dt).unwrap();
            basis.add(tbf);
        }
        let left = settings.time - joined as f64 * dt;
        run(s, basis, 2, &shut(left)).unwrap()
    }

    /// #6839: what one child leaves out of the population that crosses, the
    /// basis does and not the potential's elements. The child's momentum parts
    /// from the parent's at the forces' difference `ΔF`, so the coupling fades
    /// about the crossing by `exp(−(ΔF t)²/8α)`: at first order in `W` that
    /// takes `1/√(1 + (ΔF/4αv)²)`, 0.76, of the Landau-Zener population at a
    /// tenth of the coupling. Seven TBFs on state 0 that cross with the
    /// child, their momenta 0.8 apart about its own, give it to 1 %, and the
    /// whole coupling's to 0.01.
    #[test]
    fn children_beside_the_first_fill_what_it_leaves_out() {
        let (_, settings) = diabats(Coupling::Overlap, Elements::Centroid);
        let settings = Settings {
            propagator: Propagator::Orthonormal { cut: 1e-6 },
            time: 900.0,
            ..settings
        };
        let v = 560_f64.sqrt() / 2000.0;
        let ran = |w: f64, count: usize| {
            let w0 = [vec![0.0, w], vec![w, 0.0]];
            let w1 = vec![vec![0.01, 0.0], vec![0.0, -0.01]];
            let model = Lvc::new(vec![2000.0], &[vec![0.0]], &w0, &[w1]).unwrap();
            let s = LvcSurrogate::new(model, Signs::Seeded(6839));
            let mut s = s.with_blocks(&[vec![0], vec![1]]).unwrap();
            let offsets: Vec<f64> = (0..count)
                .map(|k| 0.8 * (k as f64 - (count - 1) as f64 / 2.0))
                .collect();
            let o = placed_by_hand(&mut s, &settings, [0, 183], &offsets);
            let crossed = o.populations(2)[0];
            let exact = 1.0 - (-std::f64::consts::TAU * w * w / (v * 0.02)).exp();
            println!("W = {w}, {count} on state 0: {crossed:.5}, Landau-Zener {exact:.5}");
            (crossed, exact)
        };
        let part = 1.0 / (1.0 + (0.02 / (2.0 * v)).powi(2)).sqrt();
        let (one, exact) = ran(5e-4, 1);
        assert!((one / exact - part).abs() < 0.02, "{} {part}", one / exact);
        let (seven, _) = ran(5e-4, 7);
        assert!((seven / exact - 1.0).abs() < 0.01, "{}", seven / exact);
        let (one, exact) = ran(5e-3, 1);
        assert!(exact - one > 0.05, "{one} {exact}");
        let (seven, _) = ran(5e-3, 7);
        assert!((seven - exact).abs() < 0.01, "{seven} {exact}");
    }

    /// #7069: the run [`Spawning::beside`] makes is the one
    /// [`children_beside_the_first_fill_what_it_leaves_out`] builds by hand.
    ///
    /// - At that test's values, `W` = 0.005 and three each side 0.8 apart, an
    ///   overlap of `exp(−0.8²/8α)`, and at the threshold 0.05, where the region
    ///   is open from t = 0: the first child is made at its step, 183, and all
    ///   join at t = 0, where it puts them. So too at the gated threshold 0.1, which they
    ///   join at past the start, and at the overlap of 0.85, placed by hand at the
    ///   same two points. **To the bit:** the same seven Gaussians, amplitudes and
    ///   populations, by hand in the order the run adds them in, the offsets
    ///   `±k √(−8α ln overlap)` computed here. The backends' signs are drawn
    ///   apart; the parent's convention fixes them.
    /// - In that test's own order, by momentum, the offsets are the same to
    ///   rounding and `S` is summed otherwise, so the population is to rounding
    ///   alone: `ε` a TBF of an energy of 0.14, over the cut's 1e-6
    ///   ([`Propagator::Orthonormal`]), for the run's 900.
    #[test]
    fn children_made_beside_are_the_ones_placed_by_hand() {
        for mode in [Coupling::Vector, Coupling::Overlap] {
            for (threshold, overlap) in [(0.05, (-0.16_f64).exp()), (0.1, 0.85)] {
                let (mut s, mut settings) = diabats(mode, Elements::Centroid);
                settings.time = 900.0;
                settings.propagator = Propagator::Orthonormal { cut: 1e-6 };
                settings.spawning.potential_threshold = Some(threshold);
                settings.spawning.beside = Some(Beside {
                    each_side: 3,
                    overlap,
                });
                let basis = towards(&mut s, &settings);
                let made = run(&mut s, basis, 2, &settings).unwrap();
                assert_eq!(made.spawns.len(), 7);
                let first = &made.spawns[0];
                let points = [first.joined, first.time].map(|t| (t / settings.dt) as usize);
                assert_eq!(points[1], 183);
                assert_eq!(points[0] == 0, threshold == 0.05);

                let again = |offsets: &[f64]| {
                    let model = s.model().clone();
                    let other = LvcSurrogate::new(model, Signs::Seeded(7069));
                    let mut other = other.with_blocks(&[vec![0], vec![1]]).unwrap();
                    placed_by_hand(&mut other, &settings, points, offsets)
                };
                let step = (-4.0 * overlap.ln()).sqrt();
                // State 0's force less state 1's is negative, and the first of each
                // two is against it.
                let by_hand = again(&[0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0].map(|k| k * step));
                let gaussians = |o: &Outcome<_>| -> Vec<(usize, Gaussian)> {
                    (o.basis.tbfs().iter())
                        .map(|t| (t.state(), t.gaussian().clone()))
                        .collect()
                };
                assert_eq!(gaussians(&made), gaussians(&by_hand));
                assert_eq!(made.basis.amplitudes(), by_hand.basis.amplitudes());
                assert_eq!(made.populations(2), by_hand.populations(2));

                if threshold == 0.05 {
                    assert!((step - 0.8).abs() <= 1e-15);
                    let sorted = again(&[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0].map(|k| 0.8 * k));
                    let [a, b] = [&made, &sorted].map(|o| o.populations(2)[0]);
                    let bar = 900.0 * 0.14 * 8.0 * f64::EPSILON / 1e-6;
                    println!("{mode:?}: {a:.5}, by momentum apart by {:e}", (a - b).abs());
                    assert!((a - b).abs() <= bar, "{a} {b}, bar {bar:e}");
                }
            }
        }
    }

    /// #6927: the children beside the first are made with it, the nearest first:
    /// at the same times, their momenta at the spawn the steps of their overlap
    /// apart and their energies not the parent's. They make none of their own at
    /// the crossing, the basis's cap takes the outer ones first and
    /// [`Spawning::parent_floor`] those past it (#7069), and one refused is
    /// told at the time they joined. They give more of the population than the
    /// one child, in every mode, and none is made without a potential.
    #[test]
    fn children_are_made_beside_a_potentials_first() {
        for (mode, elements) in [
            (Coupling::Vector, Elements::Centroid),
            (Coupling::Overlap, Elements::Centres),
            (Coupling::Crude, Elements::Centroid),
        ] {
            let (s, mut settings) = diabats(mode, elements);
            settings.time = 900.0;
            settings.propagator = Propagator::Orthonormal { cut: 1e-6 };
            let ran = |cap, beside, keep| {
                let mut settings = settings;
                settings.spawning.cap = cap;
                settings.spawning.beside = beside;
                let mut s = Counted::new(s.clone());
                let basis = towards(&mut s, &settings);
                let between = Some(Overlaps::between as Between<_>);
                run_kept(&mut s, between, basis, 2, &settings, keep).unwrap()
            };
            let six = Some(Beside {
                each_side: 3,
                overlap: 0.85,
            });
            let (one, seven) = (ran(20, None, true), ran(20, six, true));
            assert_eq!((one.spawns.len(), seven.spawns.len()), (1, 7));
            let first = &seven.spawns[0];
            assert_eq!(first, &one.spawns[0]);
            assert!(first.beside.is_none() && first.energy_error.abs() <= 1e-12);
            // exp(−Δ²/8α) at α = 0.5.
            let step = (-4.0 * 0.85_f64.ln()).sqrt();
            for (k, s) in seven.spawns[1..].iter().enumerate() {
                let q = [-1.0, 1.0, -2.0, 2.0, -3.0, 3.0][k] * step;
                assert!((s.beside.unwrap() - q).abs() <= 1e-12, "{s:?}");
                assert_eq!((s.time, s.joined), (first.time, first.joined));
                assert_eq!((s.parent, s.child, s.state), (0, k + 2, 0));
                assert!(s.energy_error.abs() > 1e-3, "{s:?}");
            }
            let [one, more] = [&one, &seven].map(|o| o.populations(2)[0]);
            assert!(more > one + 0.03, "{mode:?}: {one} {more}");

            let again = ran(20, six, false);
            assert_eq!(again.spawns, seven.spawns);
            assert_eq!(again.basis.amplitudes(), seven.basis.amplitudes());

            let capped = ran(4, six, true);
            assert_eq!(capped.spawns, seven.spawns[..3]);
            let full = (first.joined, spawn::Refusal::Capped(4));
            let told = capped.refusals.iter().filter(|r| **r == full).count();
            assert_eq!(told, 4, "{:?}", capped.refusals);

            // Under a floor on the overlap with the parent, exp(−Δ²/8α), which is
            // 0.23 three steps out and 0.52 at two, the outer two alone go.
            let mut floored = settings;
            floored.spawning.beside = six;
            floored.spawning.parent_floor = Some(0.4);
            let mut s = s.clone();
            let basis = towards(&mut s, &floored);
            let o = run_overlapping(&mut s, basis, 2, &floored).unwrap();
            assert_eq!(o.spawns, seven.spawns[..5]);
            let apart = |r: &&(f64, _)| {
                r.0 == first.joined
                    && matches!(r.1, spawn::Refusal::Apart(x) if (x - 0.232).abs() < 0.01)
            };
            assert_eq!(
                o.refusals.iter().filter(apart).count(),
                2,
                "{:?}",
                o.refusals
            );
        }
        // A pair with a d_IJ keeps its one.
        let model = diabats(Coupling::Vector, Elements::Centroid)
            .0
            .model()
            .clone();
        let (_, mut settings) = diabats(Coupling::Vector, Elements::Centroid);
        settings.spawning.beside = Some(Beside {
            each_side: 3,
            overlap: 0.85,
        });
        let mut s = LvcSurrogate::new(model, Signs::Seeded(6927));
        let basis = towards(&mut s, &settings);
        let o = run(&mut s, basis, 2, &settings).unwrap();
        assert!(!o.spawns.is_empty());
        assert!(o.spawns.iter().all(|s| s.beside.is_none()));
    }

    /// #6839: another direction than the momentum is refused by its name where a
    /// potential makes children, before any step, and only there.
    #[test]
    fn a_potential_child_takes_the_momentum_alone() {
        let (mut s, settings) = diabats(Coupling::Overlap, Elements::Centroid);
        for direction in [Direction::Coupling, Direction::GradientDifference] {
            let mut settings = settings;
            settings.time = 20.0;
            settings.spawning.direction = direction;
            let basis = towards(&mut s, &settings);
            let refused = run(&mut s, basis, 2, &settings).unwrap_err();
            assert_eq!(refused, Error::Direction(direction));
            let text = refused.to_string();
            assert!(text.contains(&format!("{direction:?}")), "{text}");
            settings.spawning.potential_threshold = None;
            let basis = towards(&mut s, &settings);
            run(&mut s, basis, 2, &settings).unwrap();
        }
    }

    /// #6839: of three states in two blocks, {0, 1} and {2}, a run in modes
    /// `Vector` and `Crude` (#7070) asks for the `d` of 0 and 1 and for none across the blocks, and
    /// makes children by both couplings, each by its own threshold: with either
    /// shut, the other's alone. State 2 meets the pair at x = 0, where their gap is
    /// 0.01, with a potential of 0.003 to each.
    #[test]
    fn each_coupling_makes_its_own_children() {
        let (_, mut settings) = diabats(Coupling::Vector, Elements::Centroid);
        settings.spawning.threshold = 1e-3;
        let w0 = [
            vec![0.0, 0.005, 0.003],
            vec![0.005, 0.0, 0.003],
            vec![0.003, 0.003, 0.0],
        ];
        let mut w1 = vec![vec![0.0; 3]; 3];
        (w1[0][0], w1[1][1]) = (0.01, -0.01);
        let model = Lvc::new(vec![2000.0], &[vec![0.0]], &w0, &[w1]).unwrap();
        let ran = |settings: &Settings| {
            let inner = LvcSurrogate::new(model.clone(), Signs::Seeded(6839));
            let mut s = Asked {
                inner: inner.with_blocks(&[vec![0, 1], vec![2]]).unwrap(),
                pairs: HashSet::new(),
            };
            let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
            let basis = alone(&mut s, g, 1, &[2000.0], 3, settings).unwrap();
            let o = run_overlapping(&mut s, basis, 3, settings).unwrap();
            assert_eq!(s.pairs, HashSet::from([(0, 1), (1, 0)]));
            let of = |i: usize| o.basis.tbfs()[i].state();
            let across = |s: &&Spawn| (s.state == 2) != (of(s.parent) == 2);
            for s in &o.spawns {
                assert!(s.energy_error.abs() <= 1e-12, "{s:?}");
            }
            let n = o.spawns.iter().filter(across).count();
            (n, o.spawns.len() - n)
        };
        for mode in [Coupling::Vector, Coupling::Crude] {
            settings.mode = mode;
            let (across, inside) = ran(&settings);
            assert!(across > 0 && inside > 0, "{across} {inside}");
            let mut shut = settings;
            shut.spawning.potential_threshold = None;
            let (across, inside) = ran(&shut);
            assert!(across == 0 && inside > 0, "{across} {inside}");
            let mut shut = settings;
            shut.spawning.threshold = 1e3;
            let (across, inside) = ran(&shut);
            assert!(across > 0 && inside == 0, "{across} {inside}");
        }
    }

    /// #6839: a run whose children a potential makes, stopped within the region
    /// before its first child, at the child and past it, and resumed by a
    /// backend seeded otherwise, is the uninterrupted one to the bit, its counts
    /// included; and so with a coupling region's steps at a quarter.
    #[test]
    fn a_resumed_run_makes_the_same_potential_children() {
        let root = std::env::temp_dir().join(format!("fb-aims-6839-{}", std::process::id()));
        let quarter = Refine {
            coupling: 2,
            ..Refine::default()
        };
        let six = Some(Beside {
            each_side: 3,
            overlap: 0.85,
        });
        for (mode, refine, beside) in [
            (Coupling::Vector, None, None),
            (Coupling::Vector, Some(quarter), None),
            (Coupling::Overlap, None, None),
            (Coupling::Overlap, Some(quarter), None),
            (Coupling::Vector, None, six),
            (Coupling::Overlap, Some(quarter), six),
            (Coupling::Crude, None, None),
            (Coupling::Crude, Some(quarter), six),
        ] {
            let (s, mut settings) = diabats(mode, Elements::Centroid);
            settings.refine = refine;
            settings.spawning.beside = beside;
            let begin = |name: &str, stop| {
                let mut s = Counted::new(s.clone());
                let basis = towards(&mut s, &settings);
                let files = Files {
                    dir: root.join(format!(
                        "{mode:?}-{}-{}-{name}",
                        refine.is_some(),
                        beside.is_some()
                    )),
                    every: 0,
                    stop,
                    ..Default::default()
                };
                let ended = start_overlapping(&mut s, basis, 2, &settings, &files).unwrap();
                (ended, s.count, files)
            };
            let (Ended::Done(whole), count, _) = begin("whole", None) else {
                panic!("no stop")
            };
            let first = &whole.spawns[0];
            let [joined, at] = [first.joined, first.time].map(|t| (t / settings.dt) as usize);
            assert!(joined + 5 < at);
            for stop in [at - 1, at, at + 1, at + 20] {
                let (ended, _, mut files) = begin(&format!("{stop}"), Some(stop));
                assert!(matches!(ended, Ended::Stopped { .. }));
                files.stop = None;
                let model = s.model().clone();
                let other = LvcSurrogate::new(model, Signs::Seeded(1));
                let mut other = Counted::new(other.with_blocks(&[vec![0], vec![1]]).unwrap());
                let (ended, _) = resume_overlapping(&mut other, &files).unwrap();
                let Ended::Done(cut) = ended else {
                    panic!("no stop")
                };
                same(&cut, &whole);
                assert_eq!(other.count, count, "{mode:?} {stop}");
            }
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// The cone as an [`Lvc`] gives the closed form's ensemble as the `cone`
    /// binary prints it, four decimals and every count, in every mode; the two
    /// backends differ by rounding alone.
    #[test]
    fn an_ensemble_over_an_lvc_is_the_two_state_model_s() {
        let cone = crate::model::Cone::STANDARD;
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, 0.0],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let settings = Settings {
                mode,
                spawning: Spawning {
                    cap: 6,
                    ..Spawning::new(Direction::Coupling)
                },
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Default::default(),
                prune: None,
                flip: Flip::Refuse,
                field: None,
                norm_step: None,
                norm_run: None,
            };
            let pool = pool(2);
            let a = ensemble(&cone, &packet, 3, 4962, &settings, &pool).unwrap();
            let b = ensemble(&Lvc::from(cone), &packet, 3, 4962, &settings, &pool).unwrap();
            assert_eq!(a.evaluations, b.evaluations, "{mode:?}");
            for (x, y) in a.outcomes.iter().zip(&b.outcomes) {
                assert!(!x.spawns.is_empty());
                assert_eq!(x.spawns.len(), y.spawns.len());
                assert_eq!(x.basis.tbfs().len(), y.basis.tbfs().len());
                assert_eq!(y.basis.curvature().is_some(), mode == Coupling::Crude);
            }
            for (x, y) in a.populations.iter().zip(&b.populations) {
                println!("{mode:?}: {x:.4}, apart by {:.1e}", (x - y).abs());
                assert!((x - y).abs() < 1e-9, "{mode:?}: {x} and {y}");
            }
        }
    }

    /// Three states over two coordinates of unequal masses: the averaged
    /// populations are three, sum to 1, and every state but the highest is
    /// spawned to. A sample does not depend on how many are drawn, under either
    /// seeding.
    #[test]
    fn an_ensemble_over_three_states() {
        let model = Lvc::new(
            vec![2000.0, 1000.0],
            &[vec![1e-3, 0.0], vec![0.0, 1e-3]],
            &[
                vec![0.0, 2e-3, 0.0],
                vec![2e-3, 1e-2, 2e-3],
                vec![0.0, 2e-3, 2e-2],
            ],
            &[
                vec![
                    vec![-1e-2, 0.0, 0.0],
                    vec![0.0, 0.0, 0.0],
                    vec![0.0, 0.0, 1e-2],
                ],
                vec![vec![0.0; 3]; 3],
            ],
        )
        .unwrap();
        let packet = Packet {
            state: 2,
            centre: vec![2.0, 0.0],
            momentum: vec![-20.0, 0.0],
            alpha: vec![0.7, 0.5],
        };
        let settings = Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 5.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Propagator::Orthonormal { cut: 1e-6 },
            prune: None,
            flip: Flip::Refuse,
            field: None,
            norm_step: None,
            norm_run: None,
        };
        for draws in [Draws::InTurn(1), Draws::Streams(1)] {
            let of = |n| ensemble(&model, &packet, n, draws, &settings, &pool(2)).unwrap();
            let (all, two) = (of(4), of(2));
            assert_eq!(all.populations.len(), 3);
            let sum: f64 = all.populations.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "{sum}");
            for state in [0, 1] {
                let spawned = |o: &Outcome<_>| o.spawns.iter().any(|s| s.state == state);
                assert!(all.outcomes.iter().any(spawned), "state {state}");
            }
            for (a, b) in all.outcomes.iter().zip(&two.outcomes) {
                assert_eq!(a.basis.amplitudes(), b.basis.amplitudes());
            }
        }
    }

    /// The wide cut as a linear-vibronic model with a unit transition dipole
    /// between its diabatic states, and a sin² pulse over t = 0 to 200
    /// resonant with the gap at x = −4.
    fn lit_cut(signs: Signs) -> (LvcSurrogate, Pulse) {
        let s = LvcSurrogate::new(Lvc::from(Cut::WIDE), signs)
            .with_dipole(&[vec![vec![0.0, 1.0], vec![1.0, 0.0]]])
            .unwrap();
        let pulse = Pulse {
            amplitude: 0.01,
            envelope: Envelope::SinSquared { duration: 200.0 },
            omega: 2.0 * f64::hypot(0.04, 0.005),
            centre: 100.0,
            phase: 0.0,
        };
        (s, pulse)
    }

    /// #6840: from the lower state at x = −4, p = 20 through the pulse and the
    /// crossing at x = 0. By the pulse a TBF makes one child a state, at the
    /// envelope's top to 10 a.u., at its parent's own Gaussian, the gap its
    /// energy error, and it joins where the field passed the threshold;
    /// beside it the derivative coupling makes its own at the crossing. A run
    /// stopped before the pulse's child is made, once it has joined, late in the
    /// pulse and past it, and resumed over a surrogate seeded otherwise, is
    /// the uninterrupted one to the bit, files included, and with no signs
    /// drawn so is the run that keeps no evaluation; with a coupling region's
    /// intervals at a quarter step too, which the pulse alone does not refine.
    /// With no threshold the pulse makes no child, and a settings block
    /// written before there was a field reads as without.
    #[test]
    fn a_resumed_run_under_a_pulse_is_the_uninterrupted_one() {
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        let root = std::env::temp_dir().join(format!("fb-aims-6840-{}", std::process::id()));
        let coupled = Refine {
            coupling: 2,
            ..Refine::default()
        };
        let along = [1.0, 0.0, 0.0];
        let (_, pulse) = lit_cut(Signs::Off);
        for (mode, refine) in [
            (Coupling::Vector, None),
            (Coupling::Overlap, None),
            (Coupling::Overlap, Some(coupled)),
            (Coupling::Crude, None),
        ] {
            let settings = Settings {
                mode,
                spawning: Spawning {
                    potential_threshold: Some(0.02),
                    ..Spawning::new(Direction::Momentum)
                },
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
                substeps: 2,
                refine,
                selection: None,
                propagator: Propagator::Orthonormal { cut: 1e-6 },
                field: Some((pulse, along)),
                prune: None,
                flip: Flip::Refuse,
                norm_step: None,
                norm_run: None,
            };
            let dir = |name: &str| root.join(format!("{mode:?}-{}-{name}", refine.is_some()));
            let files = |name: &str, stop| Files {
                dir: dir(name),
                every: 10,
                stop,
                ..Default::default()
            };
            let begin = |s: &mut LvcSurrogate, settings: &Settings| {
                alone(s, g.clone(), 0, &[2000.0], 2, settings).unwrap()
            };
            let from_start = |name: &str, stop| {
                let mut s = lit_cut(Signs::Seeded(1)).0;
                let b = begin(&mut s, &settings);
                start_overlapping(&mut s, b, 2, &settings, &files(name, stop)).unwrap()
            };
            let Ended::Done(whole) = from_start("whole", None) else {
                panic!("no stop");
            };
            let kept = |keep| {
                let mut s = lit_cut(Signs::Off).0;
                let b = begin(&mut s, &settings);
                run_kept(&mut s, Some(Overlaps::between), b, 2, &settings, keep).unwrap()
            };
            same(&kept(true), &kept(false));

            let first = whole.spawns[0].clone();
            assert_eq!((first.parent, first.state, first.child), (0, 1, 1));
            assert!((first.time - 100.0).abs() <= 10.0, "{first:?}");
            assert!((10.0..30.0).contains(&first.joined), "{first:?}");
            assert_eq!(first.back.steps as f64, (first.time - first.joined) / 2.0);
            assert!((0.05..0.07).contains(&first.energy_error), "{first:?}");
            let late = &whole.spawns[1..];
            assert!(
                !late.is_empty() && late.iter().all(|s| s.time > 250.0),
                "{late:?}"
            );
            println!("{mode:?}: {first:?}, then {} at the crossing", late.len());

            let n = (first.time / settings.dt).round() as usize;
            // The child is made at point n once n + 1 is reached; the run is
            // then back where it joined and comes to n + 1 again.
            for (name, stop, tbfs) in [
                ("before", n, 1),
                ("joined", n + 1, 2),
                ("within", 80, 2),
                ("after", 110, 2),
            ] {
                let ended = from_start(name, Some(stop));
                assert!(matches!(ended, Ended::Stopped { point, .. } if point == stop));
                let latest = dir(name).join(checkpoint::LATEST);
                let held = load(&lit_cut(Signs::Off).0, &latest).unwrap();
                assert_eq!(held.state.basis.tbfs().len(), tbfs, "{name}");
                assert_eq!(held.state.settings, settings);
                let marked = held.state.first.iter().any(|r| (r.0, r.1) == (0, 3));
                assert_eq!(marked, tbfs == 2, "{name}");
                let mut other = lit_cut(Signs::Seeded(77)).0;
                let (ended, _) = resume_overlapping(&mut other, &files(name, None)).unwrap();
                let Ended::Done(resumed) = ended else {
                    panic!("no stop");
                };
                same(&resumed, &whole);
                for file in [POPULATIONS, TBFS, AMPLITUDES] {
                    let read = |name: &str| fs::read(dir(name).join(file)).unwrap();
                    assert_eq!(read(name), read("whole"), "{name} {file}");
                }
            }

            let dark = Settings {
                spawning: Spawning::new(Direction::Momentum),
                time: 200.0,
                ..settings
            };
            let mut s = lit_cut(Signs::Off).0;
            let b = begin(&mut s, &dark);
            assert!(
                run_overlapping(&mut s, b, 2, &dark)
                    .unwrap()
                    .spawns
                    .is_empty()
            );

            let none = |_: &()| vec![];
            let mut w = Writer::new(&none);
            w.field(
                "settings",
                &Settings {
                    field: None,
                    ..dark
                },
            );
            let body = w.finish();
            let (before, _) = body.split_once("\nfield -").unwrap();
            let unit = |_: &[u8]| Ok(());
            let back: Settings = Reader::new(before, &unit).field("settings").unwrap();
            assert_eq!(
                back,
                Settings {
                    field: None,
                    ..dark
                }
            );
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// Without back-propagation the pulse's child joins at the top, there its
    /// parent's own Gaussian to the bit; a constant field's is made at t = 0. At
    /// a cap of one TBF it is refused, once: its region is decided.
    #[test]
    fn a_fields_child_is_its_parents_gaussian() {
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        let (mut s, resonant) = lit_cut(Signs::Seeded(3));
        let constant = Pulse {
            envelope: Envelope::Constant,
            omega: 0.0,
            ..resonant
        };
        let mut watched = |pulse, cap| {
            let settings = Settings {
                mode: Coupling::Overlap,
                spawning: Spawning {
                    potential_threshold: Some(0.02),
                    back_propagation: false,
                    cap,
                    ..Spawning::new(Direction::Momentum)
                },
                dt: 2.0,
                time: 200.0,
                elements: Elements::Centres,
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Propagator::Midpoint,
                field: Some((pulse, [1.0, 0.0, 0.0])),
                prune: None,
                flip: Flip::Refuse,
                norm_step: None,
                norm_run: None,
            };
            let b = alone(&mut s, g.clone(), 0, &[2000.0], 2, &settings).unwrap();
            let mut joined = None;
            let mut seen = |t: f64, b: &Basis<Vectors>| {
                if let [parent, child] = b.tbfs()
                    && joined.is_none()
                {
                    joined = Some((t, parent.gaussian().clone(), child.gaussian().clone()));
                }
            };
            let o = run_watched(&mut s, b, 2, &settings, 1, &mut seen).unwrap();
            (o, joined)
        };
        for (pulse, near) in [(constant, 0.0), (resonant, 100.0)] {
            let (o, joined) = watched(pulse, 20);
            let first = &o.spawns[0];
            assert_eq!((first.time, first.back.steps), (first.joined, 0));
            assert!((first.time - near).abs() <= 10.0, "{first:?}");
            // First seen a step on: one step of the two surfaces' forces, which
            // differ by at most 2κ = 0.02, has parted them, and no more.
            let (t, parent, child) = joined.unwrap();
            assert_eq!(t, first.time + 2.0);
            let apart = (parent.momentum[0] - child.momentum[0]).abs();
            assert!(apart > 0.0 && apart <= 0.04 * (1.0 + 1e-12), "{apart}");
        }
        let (o, _) = watched(resonant, 1);
        assert!(o.spawns.is_empty());
        assert_eq!(o.refusals.len(), 1);
        assert_eq!(o.refusals[0].1, spawn::Refusal::Capped(1));
    }

    /// Through the crossing a constant field's `|μ_IJ| / |E_I − E_J|` falls to 0
    /// and rises again, so a TBF has two regions of it. The second asks
    /// for no child, here where the cap refused the first's, and is decided
    /// all the same: it holds no snapshot of its start.
    #[test]
    fn a_fields_second_region_is_decided() {
        let (mut s, resonant) = lit_cut(Signs::Off);
        let constant = Pulse {
            envelope: Envelope::Constant,
            omega: 0.0,
            ..resonant
        };
        let settings = Settings {
            mode: Coupling::Overlap,
            spawning: Spawning {
                potential_threshold: Some(0.2),
                threshold: f64::INFINITY,
                cap: 1,
                ..Spawning::new(Direction::Momentum)
            },
            dt: 2.0,
            time: 400.0,
            elements: Elements::Centres,
            substeps: 1,
            refine: None,
            selection: None,
            prune: None,
            propagator: Propagator::Orthonormal { cut: 1e-6 },
            field: Some((constant, [1.0, 0.0, 0.0])),
            flip: Flip::Refuse,
            norm_step: None,
            norm_run: None,
        };
        let g = Gaussian::new(vec![-1.5], vec![20.0], 0.0, vec![0.5]);
        let b = alone(&mut s, g, 0, &[2000.0], 2, &settings).unwrap();
        let dir = std::env::temp_dir().join(format!("fb-aims-6840-two-{}", std::process::id()));
        let files = Files {
            dir: dir.clone(),
            every: 0,
            stop: Some(105),
            ..Default::default()
        };
        start(&mut s, b, 2, &settings, &files).unwrap();
        let held = load(&lit_cut(Signs::Off).0, &dir.join(checkpoint::LATEST)).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let s = &held.state;
        assert_eq!((s.spawns.len(), s.refusals.len()), (0, 1), "asked once");
        let of_field = |r: &&(usize, usize, Tick)| (r.0, r.1) == (0, 3);
        assert_eq!(s.first.iter().filter(of_field).count(), 2);
        assert!(s.history[0][3].entry.is_some(), "the second is open");
        assert!(s.snapshots.len() <= 3, "{} kept", s.snapshots.len());
    }

    /// Two diabats that cross uncoupled, a unit dipole between them: the TBF's
    /// states exchange whole within the pulse's region, before its envelope's
    /// top. Followed, the region goes through with it, so the child made at the
    /// top, on what is the upper state there, joins on the lower one before the
    /// exchange, and flips up as its parent flips down. It is the pulse's one
    /// child; the run that keeps no evaluation is the same, and so are ones
    /// resumed from either side of the exchange and of the child.
    #[test]
    fn a_fields_region_follows_a_flip() {
        let uncoupled = Cut {
            b: 0.0,
            ..Cut::WIDE
        };
        let made = |signs| {
            let s = LvcSurrogate::new(Lvc::from(uncoupled), signs);
            s.with_dipole(&[vec![vec![0.0, 1.0], vec![1.0, 0.0]]])
                .unwrap()
        };
        let pulse = Pulse {
            amplitude: 0.005,
            envelope: Envelope::SinSquared { duration: 240.0 },
            omega: 0.0,
            centre: 120.0,
            phase: 0.0,
        };
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let settings = Settings {
                mode,
                spawning: Spawning {
                    potential_threshold: Some(0.02),
                    threshold: f64::INFINITY,
                    ..Spawning::new(Direction::Momentum)
                },
                dt: 2.0,
                time: 300.0,
                elements: match mode {
                    Coupling::Crude => Elements::Centroid,
                    _ => Elements::Centres,
                },
                substeps: 1,
                refine: None,
                selection: None,
                propagator: Propagator::Orthonormal { cut: 1e-6 },
                prune: None,
                flip: Flip::Follow,
                field: Some((pulse, [1.0, 0.0, 0.0])),
                norm_step: None,
                norm_run: None,
            };
            let begin = |s: &mut LvcSurrogate| {
                let g = Gaussian::new(vec![-1.0], vec![20.0], 0.0, vec![0.5]);
                alone(s, g, 1, &[2000.0], 2, &settings).unwrap()
            };
            let kept = |keep| {
                let mut s = made(Signs::Off);
                let b = begin(&mut s);
                run_kept(&mut s, Some(Overlaps::between), b, 2, &settings, keep).unwrap()
            };
            let o = kept(true);
            same(&o, &kept(false));
            let mut path = vec![];
            let mut seen = |t: f64, b: &Basis<Vectors>| {
                path.push((t, b.tbfs().iter().map(Tbf::state).collect::<Vec<_>>()));
            };
            let mut s = made(Signs::Off);
            let b = begin(&mut s);
            run_watched(&mut s, b, 2, &settings, 1, &mut seen).unwrap();
            let flip = path.iter().find(|x| x.1[0] == 0).unwrap().0;
            let [first] = o.spawns.as_slice() else {
                panic!("{:?}", o.spawns);
            };
            assert_eq!((first.parent, first.time, first.state), (0, 120.0, 1));
            assert!(first.joined < flip && flip < first.time, "{first:?} {flip}");
            // The points before the run went back have the parent alone.
            let both: Vec<_> = path.iter().filter(|x| x.1.len() == 2).collect();
            assert_eq!(both.len() as f64, (300.0 - first.joined) / 2.0);
            for (t, states) in both {
                let want = if *t < flip { [1, 0] } else { [0, 1] };
                assert_eq!(states, &want, "{t}");
            }

            let name = format!("fb-aims-6840-flip-{mode:?}-{}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            let files = |name: &str, stop| Files {
                dir: dir.join(name),
                every: 0,
                stop,
                ..Default::default()
            };
            let from_start = |name, stop| {
                let mut s = made(Signs::Seeded(1));
                let b = begin(&mut s);
                start_overlapping(&mut s, b, 2, &settings, &files(name, stop)).unwrap()
            };
            let Ended::Done(whole) = from_start("whole", None) else {
                panic!("no stop");
            };
            let at = (flip / 2.0) as usize;
            for (name, stop) in [
                ("flip", at - 1),
                ("exchanged", at),
                ("top", 60),
                ("made", 61),
            ] {
                assert!(matches!(
                    from_start(name, Some(stop)),
                    Ended::Stopped { .. }
                ));
                let mut other = made(Signs::Seeded(77));
                let (ended, _) = resume_overlapping(&mut other, &files(name, None)).unwrap();
                let Ended::Done(resumed) = ended else {
                    panic!("no stop");
                };
                same(&resumed, &whole);
            }
            fs::remove_dir_all(&dir).unwrap();
        }
    }
}
