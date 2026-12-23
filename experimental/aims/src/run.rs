//! The run harness of `cut` and `cone`: one basis run with spawning
//! ([`run`]), and an average over TBFs sampled from an initial wavepacket's
//! Wigner distribution ([`ensemble`], `note.md` §9).
//!
//! A step moves the basis from `t_n` to `t_{n+1}` and then reads each TBF's
//! coupling `Λ` at `t_{n+1}`. A maximum at `t_n` is known only then, so the
//! loop keeps the basis of every point. On a coupling region's first spawn
//! it goes back to where the region began (or to `t_n` without
//! back-propagation), adds the child there with zero amplitude, and runs on.
//! What it evaluated before going back is kept, by TBF and point, so that
//! the rebuilt basis evaluates only what involves the child ([`run`]).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::basis::{self, Basis, Coupling, Elements, End, Named, Scope};
use crate::electronic::{self, Eigenvectors, Electronic, Point, Signs, Surrogate, Want};
use crate::gaussian::Gaussian;
use crate::grid::Packet;
use crate::model::Diabatic;
use crate::spawn::{self, Spawn, Spawning};
use crate::trajectory::{self, Tbf};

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
    /// Maxima that made no child: frustrated, or overlapped by a TBF already there.
    pub refusals: Vec<(f64, spawn::Refusal)>,
    /// Repeated spawns refused because a TBF on the state already overlaps
    /// the would-be child ([`spawn::Refusal::Overlapped`]): not listed in
    /// `refusals`, the usual case while the last child is near.
    pub overlapped: usize,
    /// The largest `|c†Sc − c†Sc(0)|` at any step's end.
    pub norm_drift: f64,
    /// The integrator's leading-order bound on that drift, summed over the
    /// steps ([`basis::Step::drift_bound`], `note.md` §8): #4960's bar. With
    /// one TBF per state `S = 1`, the step is unitary and the drift is
    /// rounding alone, which #4960 holds to 1e-12.
    pub norm_bound: f64,
}

/// The norm's drift and its bound so far, the last step's `M_n`, and the
/// overlapped repeated spawns so far.
#[derive(Clone, Debug, Default)]
struct Track {
    drift: f64,
    bound: f64,
    previous: Option<basis::Matrix>,
    overlapped: usize,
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
/// other state in mode [`Coupling::Vector`], whose criterion reads them; none
/// in mode [`Coupling::Overlap`], which asks for no coupling vector.
pub fn couplings(state: usize, states: usize, mode: Coupling) -> Vec<(usize, usize)> {
    match mode {
        Coupling::Vector => (0..states)
            .filter(|&j| j != state)
            .map(|j| (state, j))
            .collect(),
        Coupling::Overlap => vec![],
    }
}

/// What a TBF watches of its coupling to one other state: the last three
/// `Λ`, and the point index at which the current excursion above the
/// threshold began (`None` below it).
#[derive(Clone, Debug, Default)]
struct Watch {
    values: Vec<f64>,
    entry: Option<usize>,
}

/// Per TBF, per state (empty towards its own).
type History = Vec<Vec<Watch>>;

/// Reads `Λ` at point `k` of every TBF into `history`.
fn record<C: Clone>(history: &mut History, basis: &Basis<C>, k: usize, settings: &Settings) {
    let averaged = matches!(settings.elements, Elements::Quadrature(_));
    for (index, (h, t)) in history.iter_mut().zip(basis.tbfs()).enumerate() {
        for (j, w) in h.iter_mut().enumerate() {
            if j == t.state() {
                continue;
            }
            let at_centre = spawn::strength(t, j, settings.mode, settings.dt);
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
                if l > settings.spawning.threshold {
                    w.entry.get_or_insert(k);
                } else {
                    w.entry = None;
                }
            }
        }
    }
}

/// The coupling regions whose first child is made: (parent, state, entry).
type Regions = HashSet<(usize, usize, usize)>;

/// The basis, the watches, the regions and the TBFs' identities at one
/// point, after that point's spawns.
type Snapshot<C> = (Basis<C>, History, Regions, Track, Vec<Id>);

/// A TBF's identity within one run, across its rebuilds: an initial TBF's
/// index, or the number [`Memo::child`] gave a child.
type Id = usize;

/// What a kept evaluation was for; with its place in the scope's calls, the
/// cache's key. Every `point` is a step index, `t = point · dt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    /// TBF `id`'s step to `point`.
    Tbf { id: Id, point: usize },
    /// The centroid of the TBFs `bra` and `ket` (`bra` the lower index) at `point`.
    Pair { bra: Id, ket: Id, point: usize },
    /// A spawn onto `state` at the parent's point `point`: the direction's
    /// evaluation and the child's start.
    Spawn {
        parent: Id,
        state: usize,
        point: usize,
    },
    /// A first child's back-propagation from its spawn at `point`.
    Back { child: Id, point: usize },
}

impl Key {
    fn point(&self) -> usize {
        match *self {
            Key::Tbf { point, .. }
            | Key::Pair { point, .. }
            | Key::Spawn { point, .. }
            | Key::Back { point, .. } => point,
        }
    }
}

/// The run's cache around its backend: each evaluation made in a named
/// scope is kept under its [`Key`] and its place among the scope's calls,
/// and the same call again is answered from it (`keep` off: never kept, the
/// uncached run the tests compare against). A call in no scope (a
/// quadrature's nodes) is passed through.
struct Memo<'a, E: Electronic> {
    inner: &'a mut E,
    keep: bool,
    /// The identity of each TBF of the current basis, by index.
    ids: Vec<Id>,
    /// The point the basis's next step starts from.
    point: usize,
    key: Option<Key>,
    calls: usize,
    kept: HashMap<(Key, usize), (Point, E::Carried)>,
    /// Each child's identity by (parent, state, point made, point joined).
    children: HashMap<(Id, usize, usize, usize), Id>,
    next: Id,
}

impl<'a, E: Electronic> Memo<'a, E> {
    fn new(inner: &'a mut E, tbfs: usize, keep: bool) -> Self {
        Memo {
            inner,
            keep,
            ids: (0..tbfs).collect(),
            point: 0,
            key: None,
            calls: 0,
            kept: HashMap::new(),
            children: HashMap::new(),
            next: tbfs,
        }
    }

    /// The evaluations that follow are `key`'s, until `None`.
    fn scope(&mut self, key: Option<Key>) {
        self.key = key;
        self.calls = 0;
    }

    /// The identity of `parent`'s child on `state` made at `made` and joined at `joined`.
    fn child(&mut self, parent: Id, state: usize, made: usize, joined: usize) -> Id {
        let next = &mut self.next;
        *self
            .children
            .entry((parent, state, made, joined))
            .or_insert_with(|| {
                *next += 1;
                *next - 1
            })
    }

    /// Drops what was evaluated before `point`.
    fn prune(&mut self, point: usize) {
        self.kept.retain(|(k, _), _| k.point() >= point);
    }
}

impl<E: Electronic> Named for Memo<'_, E> {
    fn name(&mut self, scope: Option<Scope>) {
        let key = scope.map(|s| match s {
            Scope::Tbf(i) => Key::Tbf {
                id: self.ids[i],
                point: self.point + 1,
            },
            Scope::Pair(i, j, end) => Key::Pair {
                bra: self.ids[i],
                ket: self.ids[j],
                point: self.point + usize::from(end == End::Next),
            },
        });
        self.scope(key);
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
        if let Some(kept) = self.kept.get(&at) {
            return Ok(kept.clone());
        }
        let made = self.inner.evaluate(geometry, want, carried)?;
        if self.keep {
            self.kept.insert(at, made.clone());
        }
        Ok(made)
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

/// Runs `basis` from t = 0 to the readout, spawning (`note.md` §9) on
/// `states` states. A TBF on state I in mode `Vector` must store the pairs
/// [`couplings`] gives ([`alone`] builds one such TBF).
///
/// The first child of each coupling region (a TBF's excursion of `Λ` towards
/// one state above the threshold) is made at the excursion's first maximum
/// at `t_s`, propagated back on its own surface to the excursion's start
/// `t_0` (with [`Spawning::back_propagation`]; else `t_0 = t_s`), and the run
/// goes back to its basis at `t_0`, adds the child with zero amplitude, and
/// runs on from there; what the run had made after `t_0` is made again. With
/// [`Spawning::repeated`], the parent then spawns at each later point of the
/// same region where no TBF on the state overlaps the would-be child above
/// [`spawn::OVERLAP_CAP`], the child joining there.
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
/// If `settings.mode` is not `basis`'s.
pub fn run<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    basis: Basis<C>,
    states: usize,
    settings: &Settings,
) -> Result<Outcome<C>, Error> {
    run_kept(electronic, basis, states, settings, true)
}

/// [`run`], its evaluations kept or (`keep` false) all made again on a rebuild.
fn run_kept<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    mut basis: Basis<C>,
    states: usize,
    settings: &Settings,
    keep: bool,
) -> Result<Outcome<C>, Error> {
    let Settings {
        mode,
        spawning,
        dt,
        time,
        elements,
        ..
    } = *settings;
    assert_eq!(basis.mode(), mode, "the settings' mode is the basis's");
    assert_eq!(
        basis.elements(),
        elements,
        "the settings' elements are the basis's"
    );
    let mut history: History = vec![vec![Watch::default(); states]; basis.tbfs().len()];
    record(&mut history, &basis, 0, settings);
    let n0 = basis.norm();
    let mut out = Outcome {
        basis: basis.clone(),
        spawns: vec![],
        refusals: vec![],
        overlapped: 0,
        norm_drift: 0.0,
        norm_bound: 0.0,
    };
    let mut first = Regions::new();
    let mut track = Track::default();
    let mut memo = Memo::new(electronic, basis.tbfs().len(), keep);
    let mut snapshots: Vec<Snapshot<C>> = vec![(
        basis.clone(),
        history.clone(),
        first.clone(),
        track.clone(),
        memo.ids.clone(),
    )];
    let steps = (time / dt).round() as usize;
    let mut n = 0;
    'steps: while n < steps {
        let t = n as f64 * dt;
        let c2: f64 = basis.amplitudes().iter().map(|c| c.norm_sqr()).sum();
        memo.point = n;
        let step = basis
            .step_named(&mut memo, dt)
            .map_err(|error| Error::Basis { time: t, error })?;
        record(&mut history, &basis, n + 1, settings);

        // A first child at a maximum at t_n.
        for (i, h) in history.iter().enumerate() {
            for (j, w) in h.iter().enumerate() {
                let (Ok(last), Some(entry)) = (<[f64; 3]>::try_from(w.values.as_slice()), w.entry)
                else {
                    continue;
                };
                if !spawn::is_maximum(last, spawning.threshold) || !first.insert((i, j, entry)) {
                    continue;
                }
                let at = &snapshots[n].0;
                let parent = &at.tbfs()[i];
                let parent_id = memo.ids[i];
                memo.scope(Some(Key::Spawn {
                    parent: parent_id,
                    state: j,
                    point: n,
                }));
                let made = spawn::child(
                    &mut memo,
                    parent,
                    j,
                    spawning.direction,
                    couplings(j, states, mode),
                    &on(at, j),
                );
                memo.scope(None);
                let made = made.map_err(|error| Error::Spawn { time: t, error })?;
                let child = match made {
                    Ok(child) => child,
                    Err(r) => {
                        out.refusals.push((t, r));
                        continue;
                    }
                };
                let energy_error = child.energy() - parent.energy();
                let start = if spawning.back_propagation {
                    entry.min(n)
                } else {
                    n
                };
                let id = memo.child(parent_id, j, n, start);
                memo.scope(Some(Key::Back {
                    child: id,
                    point: n,
                }));
                let back = spawn::back_propagate(&mut memo, child, n - start, dt);
                memo.scope(None);
                let (child, back) = back.map_err(|error| Error::Back { time: t, error })?;
                let joined = start as f64 * dt;
                let ids;
                (basis, history, first, track, ids) = snapshots[start].clone();
                memo.ids = ids;
                first.insert((i, j, entry));
                snapshots.truncate(start + 1);
                out.spawns.retain(|s| s.joined <= joined);
                out.refusals.retain(|(r, _)| *r <= joined);
                out.spawns.push(Spawn {
                    time: t,
                    joined,
                    parent: i,
                    child: basis.tbfs().len(),
                    state: j,
                    energy_error,
                    back,
                });
                basis.add(child);
                history.push(vec![Watch::default(); states]);
                memo.ids.push(id);
                snapshots[start] = (
                    basis.clone(),
                    history.clone(),
                    first.clone(),
                    track.clone(),
                    memo.ids.clone(),
                );
                n = start;
                continue 'steps;
            }
        }

        // Repeated children at t_{n+1}.
        if spawning.repeated {
            let t1 = (n + 1) as f64 * dt;
            for i in 0..basis.tbfs().len() {
                for j in 0..states {
                    let w = &history[i][j];
                    let Some(entry) = w.entry else { continue };
                    if !first.contains(&(i, j, entry)) {
                        continue;
                    }
                    let parent = basis.tbfs()[i].clone();
                    let parent_id = memo.ids[i];
                    memo.scope(Some(Key::Spawn {
                        parent: parent_id,
                        state: j,
                        point: n + 1,
                    }));
                    let made = spawn::child(
                        &mut memo,
                        &parent,
                        j,
                        spawning.direction,
                        couplings(j, states, mode),
                        &on(&basis, j),
                    );
                    memo.scope(None);
                    let made = made.map_err(|error| Error::Spawn { time: t1, error })?;
                    match made {
                        Ok(child) => {
                            out.spawns.push(Spawn {
                                time: t1,
                                joined: t1,
                                parent: i,
                                child: basis.tbfs().len(),
                                state: j,
                                energy_error: child.energy() - parent.energy(),
                                back: spawn::Back {
                                    steps: 0,
                                    energy_excursion: 0.0,
                                    verlet_bar: 0.0,
                                },
                            });
                            basis.add(child);
                            history.push(vec![Watch::default(); states]);
                            let id = memo.child(parent_id, j, n + 1, n + 1);
                            memo.ids.push(id);
                        }
                        // The usual case while the last child is near.
                        Err(spawn::Refusal::Overlapped(_)) => track.overlapped += 1,
                        Err(r) => out.refusals.push((t1, r)),
                    }
                }
            }
        }
        let (local, m0) = step.drift_bound(track.previous.as_ref(), c2, dt);
        track.bound += local;
        track.previous = Some(m0);
        track.drift = track.drift.max((basis.norm() - n0).abs());
        snapshots.push((
            basis.clone(),
            history.clone(),
            first.clone(),
            track.clone(),
            memo.ids.clone(),
        ));
        // A rebuild goes back to the start of a region whose first child is
        // not made yet, or to a point not yet reached.
        let open = history
            .iter()
            .enumerate()
            .flat_map(|(i, h)| h.iter().enumerate().map(move |(j, w)| (i, j, w.entry)))
            .filter_map(|(i, j, entry)| entry.filter(|&e| !first.contains(&(i, j, e))))
            .min();
        memo.prune(open.unwrap_or(n + 1));
        n += 1;
    }
    out.basis = basis;
    out.overlapped = track.overlapped;
    out.norm_drift = track.drift;
    out.norm_bound = track.bound;
    Ok(out)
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

/// An [`Electronic`] that counts its calls: every evaluation, and those
/// that asked for a coupling vector (`Want::couplings` not empty).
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
        self.count.total += 1;
        if !want.couplings.is_empty() {
            self.count.coupling += 1;
        }
        self.inner.evaluate(geometry, want, carried)
    }
}

/// One TBF at `gaussian` on `state` with `c = 1`, as a basis in
/// `settings.mode` over `states` states: in mode `Vector` storing the pairs
/// [`couplings`] gives; its pair elements by `settings.elements`.
/// `masses[k]` is the mass of coordinate k.
///
/// # Panics
///
/// As [`Tbf::new`].
pub fn alone<E: Electronic<Carried = Eigenvectors>>(
    electronic: &mut E,
    gaussian: Gaussian,
    state: usize,
    masses: &[f64],
    states: usize,
    settings: &Settings,
) -> Result<Basis<Eigenvectors>, Error> {
    let c = couplings(state, states, settings.mode);
    let tbf = Tbf::new(electronic, gaussian, state, masses, c).map_err(Error::Start)?;
    let one = vec![Complex64::new(1.0, 0.0)];
    Ok(Basis::new(vec![tbf], one, settings.mode).with_elements(settings.elements))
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

/// `samples` TBFs drawn from `packet`'s Wigner distribution with `seed`, each
/// with `c = 1` on `packet.state` ([`alone`]), run on `model`'s two states
/// and averaged (`note.md` §9). Sample k's surrogate draws its state signs
/// from `seed + 1 + k`. The draws depend on `seed` and `samples` only, so
/// every setting sees the same initial conditions. The samples run at once
/// on `pool`, each with its own
/// backend, collected by index: the result does not depend on the pool's
/// thread count.
pub fn ensemble<M: Diabatic + Clone + Send + Sync>(
    model: &M,
    packet: &Packet,
    samples: usize,
    seed: u64,
    settings: &Settings,
    pool: &Arc<ThreadPool>,
) -> Result<Ensemble<Eigenvectors>, Error> {
    const STATES: usize = 2;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let starts: Vec<Gaussian> = (0..samples).map(|_| wigner(&mut rng, packet)).collect();
    let masses = vec![model.mass(); model.dim()];
    let runs: Vec<Result<(Outcome<Eigenvectors>, Evaluations), Error>> = pool.install(|| {
        starts
            .into_par_iter()
            .enumerate()
            .map(|(k, g)| {
                let surrogate = Surrogate::new(model.clone(), Signs::Seeded(seed + 1 + k as u64));
                let mut s = Counted::new(surrogate);
                let basis = alone(&mut s, g, packet.state, &masses, STATES, settings)?;
                let outcome = run(&mut s, basis, STATES, settings)?;
                Ok((outcome, s.count))
            })
            .collect()
    });
    let mut outcomes = vec![];
    let mut evaluations = vec![];
    let mut populations = vec![0.0; STATES];
    for r in runs {
        let (outcome, count) = r?;
        for (sum, p) in populations.iter_mut().zip(outcome.populations(STATES)) {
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
    use crate::electronic::{Signs, Surrogate};
    use crate::model::Cut;
    use crate::spawn::Direction;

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

    /// The evaluations a cached run makes, from its own record: the initial
    /// TBF's; each TBF's steps from the point it joined; each centroid
    /// evaluated (same-state pairs, and in mode `Vector` the others too) at
    /// every point from the later of its two TBFs' joins, if one is left to
    /// step from; and per spawn the direction's evaluation and the child's
    /// start, with, for a first child (the only ones back-propagated, so the
    /// only ones with a Verlet estimate), the estimate's two at the spawn and
    /// one step and two a step back. Every refusal, the overlapped ones
    /// included, cost the direction's evaluation (direction `d`), but one:
    /// a first child propagated back is met again by its parent's repeated
    /// spawn at the same point, refused as overlapped by the child, whose
    /// direction's evaluation is the first child's own, looked up (the
    /// settings' spawning repeats).
    fn derived(o: &Outcome<Eigenvectors>, steps: usize, dt: f64, mode: Coupling) -> usize {
        let tbfs = o.basis.tbfs();
        let mut joined = vec![0; tbfs.len()];
        for s in &o.spawns {
            joined[s.child] = (s.joined / dt).round() as usize;
        }
        let tbf_steps: usize = joined.iter().map(|&j| steps - j).sum();
        let mut centroids = 0;
        for a in 0..tbfs.len() {
            for b in a + 1..tbfs.len() {
                let p = joined[a].max(joined[b]);
                let evaluated = mode == Coupling::Vector || tbfs[a].state() == tbfs[b].state();
                if evaluated && p < steps {
                    centroids += steps - p + 1;
                }
            }
        }
        let spawns: usize = o
            .spawns
            .iter()
            .map(|s| match (s.back.verlet_bar > 0.0, s.back.steps) {
                (false, _) => 2,
                (true, 0) => 4,
                (true, back) => 3 + 3 * back,
            })
            .sum();
        1 + tbf_steps + centroids + spawns + o.refusals.len() + o.overlapped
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
        let o = run_kept(&mut s, basis, 2, settings, keep).unwrap();
        (o, s.count, s.inner.calls)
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
    /// repeats evaluations whenever a first child is propagated back.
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
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let settings = Settings {
                mode,
                spawning: Spawning::new(Direction::Coupling),
                dt: 2.0,
                time: 600.0,
                elements: Elements::Centroid,
            };
            let steps = (settings.time / settings.dt).round() as usize;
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
                    derived(&o, steps, settings.dt, mode),
                    "{mode:?} {:?} {:?} {}",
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
                println!(
                    "{mode:?}: {} spawns, {} overlapped, {} back steps; {} evaluations, {} uncached",
                    o.spawns.len(),
                    o.overlapped,
                    back,
                    count.total,
                    uncounted.total
                );
            }
        }
    }
}
