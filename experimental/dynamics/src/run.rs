//! The run harness of `cut` and `cone`: one basis run with spawning
//! ([`run`]), and an average over TBFs sampled from an initial wavepacket's
//! Wigner distribution ([`ensemble`], `note.md` §9).
//!
//! A step moves the basis from `t_n` to `t_{n+1}` and then reads each TBF's
//! coupling `Λ` at `t_{n+1}`. A maximum at `t_n` is known only then, so the
//! loop keeps the basis of every point. On a coupling region's first spawn
//! it goes back to where the region began (or to `t_n` without
//! back-propagation), adds the child there with zero amplitude, and runs on.
//! In mode [`Coupling::Hybrid`] the same loop watches each TBF's `|G_IJ|`
//! and carries a child's diabats with it (`note.md` §11).

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::basis::{self, Basis, Coupling, Elements};
use crate::diabatic::{self, Diabats, Frame};
use crate::electronic::{self, Eigenvectors, Electronic, Point, Signs, Surrogate, Want};
use crate::gaussian::Gaussian;
use crate::grid::Packet;
use crate::model::Diabatic;
use crate::property::Property;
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
    /// The property whose maximum gives the diabats, in mode
    /// [`Coupling::Hybrid`] ([`alone`], [`ensemble`]); unused otherwise.
    pub property: Property,
    /// How the pair elements are integrated in modes `Vector` and `Overlap`
    /// ([`alone`] builds the basis with them; [`Elements::Quadrature`] does
    /// not apply to mode [`Coupling::Hybrid`]); under a quadrature a coupling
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
    Back { time: f64, error: spawn::BackError },
    /// A child's or an initial TBF's diabats could not be taken at `time`
    /// (mode [`Coupling::Hybrid`]).
    Diabats { time: f64, error: diabatic::Error },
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
            Error::Diabats { time, error } => write!(f, "diabats at t = {time}: {error}"),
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
    /// The largest `|c†Sc − c†Sc(0)|` at any step's end.
    pub norm_drift: f64,
    /// The integrator's leading-order bound on that drift, summed over the
    /// steps ([`basis::Step::drift_bound`], `note.md` §8): #4960's bar. With
    /// one TBF per state `S = 1`, the step is unitary and the drift is
    /// rounding alone, which #4960 holds to 1e-12.
    pub norm_bound: f64,
}

/// The norm's drift and its bound so far, and the last step's `M_n`.
#[derive(Clone, Debug, Default)]
struct Track {
    drift: f64,
    bound: f64,
    previous: Option<basis::Matrix>,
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
/// in modes [`Coupling::Overlap`] and [`Coupling::Hybrid`], which ask for no
/// coupling vector.
pub fn couplings(state: usize, states: usize, mode: Coupling) -> Vec<(usize, usize)> {
    match mode {
        Coupling::Vector => (0..states)
            .filter(|&j| j != state)
            .map(|j| (state, j))
            .collect(),
        Coupling::Overlap | Coupling::Hybrid => vec![],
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
        let frame = basis.frames().map(|f| &f[index]);
        for (j, w) in h.iter_mut().enumerate() {
            if j == t.state() {
                continue;
            }
            let at_centre = spawn::strength(t, frame, j, settings.mode, settings.dt);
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

/// The basis, the watches and the regions at one point, after that point's spawns.
type Snapshot<C> = (Basis<C>, History, Regions, Track);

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
/// [`couplings`] gives; a basis in mode [`Coupling::Hybrid`] is built by
/// `Basis::hybrid` ([`alone`] for one TBF).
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
/// In mode [`Coupling::Hybrid`] the coupling watched is `|G_IJ|` of each
/// TBF's frame, and a child's frame is its parent's carried to it at the
/// spawn point (`Frame::continuing`, the same diabats and signs), then back
/// along the child's own back-propagation; a repeated child joins by
/// `Basis::add_from`.
///
/// # Panics
///
/// If `settings.mode` is not `basis`'s.
pub fn run<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    mut basis: Basis<C>,
    states: usize,
    settings: &Settings,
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
        norm_drift: 0.0,
        norm_bound: 0.0,
    };
    let mut first = Regions::new();
    let mut track = Track::default();
    let mut snapshots: Vec<Snapshot<C>> =
        vec![(basis.clone(), history.clone(), first.clone(), track.clone())];
    let steps = (time / dt).round() as usize;
    let mut n = 0;
    'steps: while n < steps {
        let t = n as f64 * dt;
        let c2: f64 = basis.amplitudes().iter().map(|c| c.norm_sqr()).sum();
        let step = basis
            .step(electronic, dt)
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
                let made = spawn::child(
                    electronic,
                    parent,
                    j,
                    spawning.direction,
                    couplings(j, states, mode),
                    &on(at, j),
                )
                .map_err(|error| Error::Spawn { time: t, error })?;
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
                // Mode `Hybrid`: the parent's diabats at the spawn point.
                let diabats: Option<Diabats<C>> = at.diabats().copied();
                let frame = match (&diabats, at.frames()) {
                    (Some(d), Some(f)) => Some(
                        Frame::continuing(d, &f[i], parent.signs(), &child)
                            .map_err(|error| Error::Diabats { time: t, error })?,
                    ),
                    _ => None,
                };
                let carry = diabats.as_ref().zip(frame);
                let (child, back, frame) =
                    spawn::back_propagate(electronic, child, carry, n - start, dt)
                        .map_err(|error| Error::Back { time: t, error })?;
                let joined = start as f64 * dt;
                (basis, history, first, track) = snapshots[start].clone();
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
                match frame {
                    Some(f) => basis.add_with_frame(child, f),
                    None => basis.add(child),
                }
                history.push(vec![Watch::default(); states]);
                snapshots[start] = (basis.clone(), history.clone(), first.clone(), track.clone());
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
                    let made = spawn::child(
                        electronic,
                        &parent,
                        j,
                        spawning.direction,
                        couplings(j, states, mode),
                        &on(&basis, j),
                    )
                    .map_err(|error| Error::Spawn { time: t1, error })?;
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
                            basis
                                .add_from(child, i)
                                .map_err(|error| Error::Basis { time: t1, error })?;
                            history.push(vec![Watch::default(); states]);
                        }
                        // The usual case while the last child is near.
                        Err(spawn::Refusal::Overlapped(_)) => {}
                        Err(r) => out.refusals.push((t1, r)),
                    }
                }
            }
        }
        let (local, m0) = step.drift_bound(track.previous.as_ref(), c2, dt);
        track.bound += local;
        track.previous = Some(m0);
        track.drift = track.drift.max((basis.norm() - n0).abs());
        snapshots.push((basis.clone(), history.clone(), first.clone(), track.clone()));
        n += 1;
    }
    out.basis = basis;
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
/// `settings.mode` over `states` states: in mode [`Coupling::Hybrid`] built
/// by `Basis::hybrid`, its diabats from `settings.property` (the
/// surrogate's `U`, [`Diabats::new`]) and its pair loops on `pool`; in
/// mode `Vector` storing the pairs [`couplings`] gives; its pair elements
/// by `settings.elements`.
///
/// # Panics
///
/// If `settings.elements` is a quadrature and the mode [`Coupling::Hybrid`]
/// ([`Basis::with_elements`]).
pub fn alone<E: Electronic<Carried = Eigenvectors>>(
    electronic: &mut E,
    gaussian: Gaussian,
    state: usize,
    mass: f64,
    states: usize,
    settings: &Settings,
    pool: &Arc<ThreadPool>,
) -> Result<Basis<Eigenvectors>, Error> {
    let c = couplings(state, states, settings.mode);
    let tbf = Tbf::new(electronic, gaussian, state, mass, c).map_err(Error::Start)?;
    let one = vec![Complex64::new(1.0, 0.0)];
    match settings.mode {
        Coupling::Hybrid => {
            let diabats = Diabats::new(settings.property);
            Basis::hybrid(vec![tbf], one, &[None], diabats, Arc::clone(pool))
                .map(|b| b.with_elements(settings.elements))
                .map_err(|error| match error {
                    basis::Error::Diabats { error, .. } => Error::Diabats { time: 0.0, error },
                    error => Error::Basis { time: 0.0, error },
                })
        }
        mode => Ok(Basis::new(vec![tbf], one, mode).with_elements(settings.elements)),
    }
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
/// on `pool` (and a hybrid basis's pair loops on it too), each with its own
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
    let runs: Vec<Result<(Outcome<Eigenvectors>, Evaluations), Error>> = pool.install(|| {
        starts
            .into_par_iter()
            .enumerate()
            .map(|(k, g)| {
                let surrogate = Surrogate::new(model.clone(), Signs::Seeded(seed + 1 + k as u64));
                let mut s = Counted::new(surrogate);
                let basis = alone(
                    &mut s,
                    g,
                    packet.state,
                    model.mass(),
                    STATES,
                    settings,
                    pool,
                )?;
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
                property: Property::standard(0.0),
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
                property: Property::standard(0.0),
                elements: Elements::Centroid,
            };
            let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(7));
            let g = Gaussian::new(
                packet.centre.clone(),
                packet.momentum.clone(),
                0.0,
                packet.alpha.clone(),
            );
            let tbf = Tbf::new(&mut s, g, 1, Cut::WIDE.mass(), vec![]).unwrap();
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
                property: Property::standard(0.0),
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

    /// The grid reference's initial packet on the cuts (`src/bin/cut.rs`).
    fn cut_packet() -> Packet {
        Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        }
    }

    /// Mode `Hybrid` takes no quadrature (#5009): it evaluates nothing
    /// between TBFs, so the combination is refused by name.
    #[test]
    #[should_panic(expected = "Elements::Quadrature does not apply to Coupling::Hybrid")]
    fn quadrature_is_refused_in_the_hybrid_mode() {
        let settings = Settings {
            elements: Elements::Quadrature(7),
            ..hybrid(Direction::Momentum, 2.0, 0.0)
        };
        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(7));
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![0.5]);
        let _ = alone(&mut s, g, 1, Cut::WIDE.mass(), 2, &settings, &pool(1));
    }

    fn hybrid(direction: Direction, dt: f64, epsilon: f64) -> Settings {
        Settings {
            mode: Coupling::Hybrid,
            spawning: Spawning::new(direction),
            dt,
            time: 900.0,
            property: Property::standard(epsilon),
            elements: Elements::Centroid,
        }
    }

    /// Spawning in mode `Hybrid` (#5005) at `ε = 0`, on milestone 94's
    /// reduced ensemble (4 samples, seed 4961, dt = 2 to t = 900), both
    /// cuts, both momentum directions, held to the bars of
    /// [`spawning_on_the_cuts_conserves_energy_and_norm`] and, for the norm,
    /// [`spawning_on_the_cone_conserves_norm_within_its_bound`]:
    ///
    /// - every child's classical energy is its parent's within 1e-10;
    /// - the child's energy along its back-propagation within velocity
    ///   Verlet's leading-order estimate, and the back-propagation reaches
    ///   before the maximum;
    /// - the norm within the integrator's bound plus 1e-12. `S` couples the
    ///   states in this mode (`note.md` §10), so the step is not unitary and
    ///   #4960's 1e-12 for one TBF per state does not apply; the cone's
    ///   bar, for an `S ≠ 1`, does.
    ///
    /// The spawn is the passage's, as in modes `Vector` and `Overlap`, the
    /// child joins with its parent's diabats carried back with it, and the
    /// gradient difference asks the backend for no coupling vector.
    #[test]
    fn hybrid_spawning_on_the_cuts_conserves_energy_and_norm() {
        for cut in [Cut::WIDE, Cut::NARROW] {
            for direction in [Direction::GradientDifference, Direction::Coupling] {
                let settings = hybrid(direction, 2.0, 0.0);
                let e = ensemble(&cut, &cut_packet(), 4, 4961, &settings, &pool(2)).unwrap();
                for (o, count) in e.outcomes.iter().zip(&e.evaluations) {
                    assert_eq!(o.spawns.len(), 1, "{:?}", o.spawns);
                    let s = &o.spawns[0];
                    assert!(s.energy_error.abs() <= 1e-10, "{s:?}");
                    assert_eq!((s.parent, s.child, s.state), (0, 1, 0));
                    assert!((300.0..500.0).contains(&s.time), "{s:?}");
                    assert!(s.back.steps > 0 && s.joined < s.time, "{s:?}");
                    assert!(s.back.energy_excursion <= s.back.verlet_bar, "{s:?}");
                    assert!(
                        o.norm_drift <= o.norm_bound + 1e-12,
                        "drift {:e}, bound {:e}",
                        o.norm_drift,
                        o.norm_bound
                    );
                    assert_eq!(o.basis.frames().map(<[Frame]>::len), Some(2));
                    if direction == Direction::GradientDifference {
                        assert_eq!(count.coupling, 0, "{count:?}");
                    } else {
                        assert!(count.coupling > 0, "{count:?}");
                    }
                }
                let total: f64 = e.populations.iter().sum();
                assert!((total - 1.0).abs() <= 1e-12, "{total}");
            }
        }
    }

    /// At the spawn the child's `Ũ` is its parent's (the same diabats in the
    /// same sign convention), as `run` places it: one hybrid TBF from the packet's
    /// centre on the wide cut at `ε = 0.05`, seeded signs, stepped to the
    /// passage (t = 400, dt = 2); its child there by each direction, its
    /// frame carried from the parent's (`Frame::continuing`) and through a
    /// back-propagation of zero steps.
    #[test]
    fn hybrid_child_takes_its_parents_diabats() {
        let settings = hybrid(Direction::GradientDifference, 2.0, 0.05);
        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(11));
        let p = cut_packet();
        let g = Gaussian::new(p.centre, p.momentum, 0.0, p.alpha);
        let mut basis = alone(&mut s, g, 1, Cut::WIDE.mass(), 2, &settings, &pool(1)).unwrap();
        for _ in 0..200 {
            basis.step(&mut s, 2.0).unwrap();
        }
        let parent = &basis.tbfs()[0];
        let pf = &basis.frames().unwrap()[0];
        let d = *basis.diabats().unwrap();
        for direction in [Direction::GradientDifference, Direction::Coupling] {
            let child = spawn::child(&mut s, parent, 0, direction, vec![], &[])
                .unwrap()
                .unwrap();
            let frame = Frame::continuing(&d, pf, parent.signs(), &child).unwrap();
            let (child, _, frame) =
                spawn::back_propagate(&mut s, child, Some((&d, frame)), 0, 2.0).unwrap();
            let frame = frame.unwrap();
            assert_eq!(child.gaussian().centre, parent.gaussian().centre);
            // The backend drew fresh signs at the child's evaluation, so `U`
            // on its states may differ by a row's sign; `Ũ = S U`, on the
            // TBF's own convention, is the parent's.
            for (x, y) in pf.tilde.iter().zip(&frame.tilde) {
                assert!(
                    (x - y).abs() <= 1e-12,
                    "{:?} against {:?}",
                    frame.tilde,
                    pf.tilde
                );
            }
            assert_eq!(frame.tilde, diabatic::carry(&frame.u, child.signs()));
            let mut joined = basis.clone();
            joined.add_with_frame(child, frame);
            joined.step(&mut s, 2.0).unwrap();
        }
    }

    /// The seeded set in mode `Hybrid` on a 1-thread and a 4-thread pool
    /// (the samples and the bases' pair loops both on it): the same bits.
    #[test]
    fn hybrid_seeded_set_is_independent_of_thread_count() {
        let settings = hybrid(Direction::GradientDifference, 2.0, 0.05);
        let one = ensemble(&Cut::WIDE, &cut_packet(), 8, 4961, &settings, &pool(1)).unwrap();
        let four = ensemble(&Cut::WIDE, &cut_packet(), 8, 4961, &settings, &pool(4)).unwrap();
        assert_eq!(one.populations, four.populations);
        assert_eq!(one.evaluations, four.evaluations);
        for (a, b) in one.outcomes.iter().zip(&four.outcomes) {
            assert_eq!(a.spawns, b.spawns);
            assert_eq!(a.basis.amplitudes(), b.basis.amplitudes());
            assert_eq!(a.basis.frames(), b.basis.frames());
            assert_eq!(a.norm_drift, b.norm_drift);
        }
    }

    /// The final lower-state population in mode `Hybrid`, `ε = 0`, the
    /// gradient difference, against the grid, in #4991's run of the `cut`
    /// binary: 50 samples, seed 4961, dt = 1, to t = 900. The bar is the one
    /// that run holds mode `Overlap` to on each cut, `|lower − grid| ≤ 0.05`
    /// (`src/bin/cut.rs`, `BAR`; README, "Spawning on the cut").
    ///
    /// Gated on the narrow cut, where `Overlap` meets it (−0.009). On the
    /// wide cut `Overlap` misses it (0.4293 against 0.5149, the zeroth-order
    /// saddle point, `note.md` §9) and so does this mode, by the same
    /// amount (README, "Spawning in the hybrid mode"): there the run is
    /// printed, not gated, and the bar is reported unmet.
    #[test]
    fn hybrid_population_against_the_grid() {
        const BAR: f64 = 0.05;
        let p = cut_packet();
        for (cut, gated) in [(Cut::NARROW, true), (Cut::WIDE, false)] {
            let axis = crate::grid::Axis {
                min: -16.0,
                max: 16.0,
                n: 640,
            };
            let mut w = crate::grid::Wavepacket::new(&cut, &[axis], &p, 1.0).unwrap();
            w.run_to(900.0).unwrap();
            let snap = w.observe();
            let grid = snap.adiabatic[0] / snap.norm;
            let settings = hybrid(Direction::GradientDifference, 1.0, 0.0);
            let e = ensemble(&cut, &p, 50, 4961, &settings, &pool(4)).unwrap();
            let lower = e.populations[0];
            println!("{:?}: hybrid {lower:.4}, grid {grid:.4}", cut.gap());
            if gated {
                assert!((lower - grid).abs() <= BAR, "{lower} against {grid}");
            } else {
                println!(
                    "wide cut: |Δ| {:.4} against the bar {BAR}, not met",
                    (lower - grid).abs()
                );
            }
        }
    }
}
