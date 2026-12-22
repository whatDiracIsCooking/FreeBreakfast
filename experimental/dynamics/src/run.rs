//! The run harness of `cut` and `cone`: one basis run with spawning
//! ([`run`]), and an average over TBFs sampled from an initial wavepacket's
//! Wigner distribution ([`ensemble`], `note.md` §9).
//!
//! A step moves the basis from `t_n` to `t_{n+1}` and then reads each TBF's
//! coupling `Λ` at `t_{n+1}`. A maximum at `t_n` is known only then, so the
//! loop keeps the basis of `t_n`: on a spawn it goes back to it, adds the
//! children there with zero amplitude, and takes the step again. That one
//! step is all it goes back; there is no back-propagation.

use std::fmt;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::basis::{self, Basis, Coupling};
use crate::electronic::{Eigenvectors, Electronic, Signs, Surrogate};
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
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Start(e) => write!(f, "initial TBF: {e}"),
            Error::Basis { time, error } => write!(f, "step from t = {time}: {error}"),
            Error::Spawn { time, error } => write!(f, "spawn at t = {time}: {error}"),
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

/// The last three `Λ` of each TBF towards each state (empty towards its own).
type History = Vec<Vec<Vec<f64>>>;

fn record<C: Clone>(
    history: &mut History,
    basis: &Basis<C>,
    states: usize,
    mode: Coupling,
    dt: f64,
) {
    for (h, t) in history.iter_mut().zip(basis.tbfs()) {
        for (j, values) in h.iter_mut().enumerate().take(states) {
            if j == t.state() {
                continue;
            }
            if let Some(l) = spawn::strength(t, j, mode, dt) {
                values.push(l);
                if values.len() > 3 {
                    values.remove(0);
                }
            }
        }
    }
}

/// Runs `tbfs` with `amplitudes` from t = 0 to the readout, spawning
/// (`note.md` §9) on `states` states. A TBF on state I in mode `Vector` must
/// store the pairs [`couplings`] gives.
pub fn run<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    tbfs: Vec<Tbf<C>>,
    amplitudes: Vec<Complex64>,
    states: usize,
    settings: &Settings,
) -> Result<Outcome<C>, Error> {
    let Settings {
        mode,
        spawning,
        dt,
        time,
    } = *settings;
    let mut basis = Basis::new(tbfs, amplitudes, mode);
    let mut history: History = vec![vec![vec![]; states]; basis.tbfs().len()];
    record(&mut history, &basis, states, mode, dt);
    let n0 = basis.norm();
    let mut out = Outcome {
        basis: basis.clone(),
        spawns: vec![],
        refusals: vec![],
        norm_drift: 0.0,
    };
    let steps = (time / dt).round() as usize;
    for n in 0..steps {
        let t = n as f64 * dt;
        let before = (basis.clone(), history.clone());
        basis
            .step(electronic, dt)
            .map_err(|error| Error::Basis { time: t, error })?;
        record(&mut history, &basis, states, mode, dt);

        let mut rebuilt = before.0.clone();
        let mut rebuilt_history = before.1.clone();
        for (i, h) in history.iter().enumerate() {
            for (j, values) in h.iter().enumerate() {
                let Ok(last) = <[f64; 3]>::try_from(values.as_slice()) else {
                    continue;
                };
                if !spawn::is_maximum(last, spawning.threshold) {
                    continue;
                }
                let parent = &before.0.tbfs()[i];
                let others: Vec<&Gaussian> = rebuilt
                    .tbfs()
                    .iter()
                    .filter(|o| o.state() == j)
                    .map(|o| o.gaussian())
                    .collect();
                let made = spawn::child(
                    electronic,
                    parent,
                    j,
                    spawning.direction,
                    couplings(j, states, mode),
                    &others,
                )
                .map_err(|error| Error::Spawn { time: t, error })?;
                match made {
                    Ok(child) => {
                        out.spawns.push(Spawn {
                            time: t,
                            parent: i,
                            child: rebuilt.tbfs().len(),
                            state: j,
                            energy_error: child.energy() - parent.energy(),
                        });
                        rebuilt.add(child);
                        rebuilt_history.push(vec![vec![]; states]);
                    }
                    Err(r) => out.refusals.push((t, r)),
                }
            }
        }
        if rebuilt.tbfs().len() > before.0.tbfs().len() {
            // Back to t_n with the children, and the step again. The
            // parents' Λ at t_{n+1} is the same; it is not read again for a
            // maximum at t_n, which is behind.
            basis = rebuilt;
            history = rebuilt_history;
            basis
                .step(electronic, dt)
                .map_err(|error| Error::Basis { time: t, error })?;
            record(&mut history, &basis, states, mode, dt);
        }
        out.norm_drift = out.norm_drift.max((basis.norm() - n0).abs());
    }
    out.basis = basis;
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

/// The runs of an ensemble and their mean.
#[derive(Clone, Debug)]
pub struct Ensemble<C> {
    /// One per sample, in the order drawn.
    pub outcomes: Vec<Outcome<C>>,
    /// The mean over the samples of each state's normalized population.
    pub populations: Vec<f64>,
}

/// `samples` TBFs drawn from `packet`'s Wigner distribution with `seed`, each
/// with `c = 1` on `packet.state`, run alone on `model`'s two states and
/// averaged (`note.md` §9). Sample k's surrogate draws its state signs from
/// `seed + 1 + k`. The draws depend on `seed` and `samples` only, so every
/// setting sees the same initial conditions.
pub fn ensemble<M: Diabatic + Clone>(
    model: &M,
    packet: &Packet,
    samples: usize,
    seed: u64,
    settings: &Settings,
) -> Result<Ensemble<Eigenvectors>, Error> {
    const STATES: usize = 2;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let starts: Vec<Gaussian> = (0..samples).map(|_| wigner(&mut rng, packet)).collect();
    let mut outcomes = vec![];
    let mut populations = vec![0.0; STATES];
    for (k, g) in starts.into_iter().enumerate() {
        let mut s = Surrogate::new(model.clone(), Signs::Seeded(seed + 1 + k as u64));
        let state = packet.state;
        let c = couplings(state, STATES, settings.mode);
        let tbf = Tbf::new(&mut s, g, state, model.mass(), c).map_err(Error::Start)?;
        let outcome = run(
            &mut s,
            vec![tbf],
            vec![Complex64::new(1.0, 0.0)],
            STATES,
            settings,
        )?;
        for (sum, p) in populations.iter_mut().zip(outcome.populations(STATES)) {
            *sum += p / samples as f64;
        }
        outcomes.push(outcome);
    }
    Ok(Ensemble {
        outcomes,
        populations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Cut;
    use crate::spawn::Direction;

    /// The issue's gated bars other than the population, on a reduced
    /// ensemble (4 samples, the binary's seed, dt = 2 to t = 900) so that it
    /// runs in debug: both cuts, both modes, direction `d`.
    ///
    /// - Every child's classical energy is its parent's within the issue's
    ///   1e-10; `β` is solved from the energies at the point, so the error is
    ///   rounding in `|P|² ≈ 600`, about 1e-16 (`spawn`'s tests).
    /// - The norm `c†Sc` is conserved within #4960's 1e-12: each run holds one
    ///   TBF per state (checked), so `S = 1`, `M` is Hermitian and the
    ///   midpoint exponential unitary; what is left is rounding, about ε per
    ///   step over 450 steps.
    #[test]
    fn spawning_on_the_cuts_conserves_energy_and_norm() {
        let packet = Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        };
        for cut in [Cut::WIDE, Cut::NARROW] {
            for mode in [Coupling::Vector, Coupling::Overlap] {
                let settings = Settings {
                    mode,
                    spawning: Spawning {
                        threshold: 1e-3,
                        direction: Direction::Coupling,
                    },
                    dt: 2.0,
                    time: 900.0,
                };
                let e = ensemble(&cut, &packet, 4, 4961, &settings).unwrap();
                for o in &e.outcomes {
                    assert_eq!(o.spawns.len(), 1, "{:?}", o.spawns);
                    let s = &o.spawns[0];
                    assert!(s.energy_error.abs() <= 1e-10, "{s:?}");
                    assert_eq!((s.parent, s.child, s.state), (0, 1, 0));
                    // The spawn is at the passage, x ≈ 0 near t ≈ 400.
                    assert!((300.0..500.0).contains(&s.time), "{s:?}");
                    let states: Vec<usize> = o.basis.tbfs().iter().map(|t| t.state()).collect();
                    assert_eq!(states, vec![1, 0]);
                    assert!(o.norm_drift <= 1e-12, "{mode:?}: {:e}", o.norm_drift);
                    assert!(o.populations(2)[0] > 0.0);
                }
                let total: f64 = e.populations.iter().sum();
                assert!((total - 1.0).abs() <= 1e-12, "{total}");
            }
        }
    }
}
