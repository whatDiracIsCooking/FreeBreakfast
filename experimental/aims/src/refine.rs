//! Step rejection with a restorable start (#5420): an interval of the run's
//! grid `[t_n, t_n + dt]` taken as `2^k` equal substeps, and retaken at
//! `k + 1` from its start when a substep is refused.
//!
//! The output and the checkpoints stay on the grid of `dt`. So do the spawn
//! watch and the points a rebuild goes back to, but in a coupling region
//! ([`Refine::coupling`], #5429): there an interval is taken at its own
//! level from the start and each substep's end is a point of the run
//! ([`crate::run::run`]), refused and retaken from the interval's start as
//! [`interval`] does it. A substep
//! is refused by the backend's [`electronic::Error::NotConverged`] (after its
//! own retry, for a backend that has one), by an overlap diagonal under
//! [`ROOT_FLIP`] (a TBF's step or a centroid's history, where it is not
//! followed, [`crate::trajectory::Flip`]), by a TBF whose
//! classical energy changes over the substep by more than
//! [`Refine::energy`] times velocity Verlet's leading-order estimate
//! ([`estimate`]), or by a norm that changes over it by more than
//! [`crate::run::Settings::norm_step`], if there is one. On a refusal the interval's start is restored, the
//! basis as it was with every TBF's and centroid's `Carried`, and the
//! interval is retaken one level finer; at [`Refine::levels`] the run stops
//! with [`Floor`].

use std::fmt;

use crate::basis;
use crate::electronic;
use crate::trajectory::{self, ROOT_FLIP, Tbf};

/// How an interval of the grid is refined ([`crate::run::Settings::refine`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refine {
    /// The most halvings: the floor is `dt / 2^levels`.
    pub levels: usize,
    /// The factor on a substep's Verlet estimate ([`estimate`]) above which
    /// a TBF's energy change refuses it.
    pub energy: f64,
    /// The level every interval starts at: `2^least` substeps.
    pub least: usize,
    /// The level an interval is taken at when a coupling region is open at
    /// its start, `dt / 2^coupling` (2, `dt / 4`, is openfms's ratio), its
    /// substeps watched as points of the run (#5429); one that starts with
    /// none open and ends with one is refused ([`Trigger::Coupling`]) and
    /// retaken there. 0: none, every point on the grid.
    pub coupling: usize,
}

impl Default for Refine {
    /// Three halvings (the floor `dt / 8`), the Verlet estimate itself (a
    /// bound at leading order already), every interval started whole, no
    /// step of its own in a coupling region.
    fn default() -> Self {
        Refine {
            levels: 3,
            energy: 1.0,
            least: 0,
            coupling: 0,
        }
    }
}

/// What refused a substep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trigger {
    /// The backend's [`electronic::Error::NotConverged`].
    NotConverged,
    /// An overlap diagonal under [`ROOT_FLIP`]: a TBF's root flip or a
    /// centroid's sign against its last point.
    Overlap,
    /// A TBF's classical-energy change over [`Refine::energy`] times its estimate.
    Energy,
    /// An interval taken outside a coupling region that ends in one
    /// ([`Refine::coupling`]).
    Coupling,
    /// The norm's change over [`crate::run::Settings::norm_step`] (#7068).
    Norm,
}

impl fmt::Display for Trigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Trigger::NotConverged => "the backend not converged",
            Trigger::Overlap => "an overlap diagonal under ROOT_FLIP",
            Trigger::Energy => "a TBF's energy change over its Verlet estimate",
            Trigger::Coupling => "a coupling region opened within the interval",
            Trigger::Norm => "the norm's change over the step's bound",
        })
    }
}

/// The substeps refused, by trigger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rejections {
    pub not_converged: usize,
    pub overlap: usize,
    pub energy: usize,
    pub coupling: usize,
    pub norm: usize,
}

impl std::ops::AddAssign for Rejections {
    fn add_assign(&mut self, other: Rejections) {
        self.not_converged += other.not_converged;
        self.overlap += other.overlap;
        self.energy += other.energy;
        self.coupling += other.coupling;
        self.norm += other.norm;
    }
}

impl Rejections {
    /// Every refusal.
    pub fn total(&self) -> usize {
        self.not_converged + self.overlap + self.energy + self.coupling + self.norm
    }

    pub(crate) fn add(&mut self, trigger: Trigger) {
        *match trigger {
            Trigger::NotConverged => &mut self.not_converged,
            Trigger::Overlap => &mut self.overlap,
            Trigger::Energy => &mut self.energy,
            Trigger::Coupling => &mut self.coupling,
            Trigger::Norm => &mut self.norm,
        } += 1;
    }
}

/// A substep refused at the floor: the interval from `time`, the substep's
/// size (negative in a back-propagation), and what refused it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    pub time: f64,
    pub substep: f64,
    pub trigger: Trigger,
}

impl fmt::Display for Floor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the interval from t = {} refused at its floor, a substep of {}, by {}",
            self.time, self.substep, self.trigger
        )
    }
}

/// Why [`interval`] stopped: the substep's own error, or the floor.
pub(crate) enum Halt<E> {
    Failed(E),
    Floor(Floor),
}

/// Takes the interval of `dt` from `time` as `2^k` substeps of `dt / 2^k`
/// from `k = refine.least`: `substep(state, k, m, h)` takes substep `m`,
/// returning the trigger that refused it, if one did. On a refusal, counted
/// in `rejections`, `state` is restored to the interval's start and the
/// interval retaken at `k + 1`; a refusal at `refine.levels` or past it is
/// [`Halt::Floor`]. Returns the level taken.
pub(crate) fn interval<T: Clone, E>(
    refine: &Refine,
    time: f64,
    dt: f64,
    state: &mut T,
    rejections: &mut Rejections,
    mut substep: impl FnMut(&mut T, usize, usize, f64) -> Result<Option<Trigger>, E>,
) -> Result<usize, Halt<E>> {
    let start = state.clone();
    let mut level = refine.least;
    loop {
        let count = 1_usize << level;
        let h = dt / count as f64;
        let mut refused = None;
        for m in 0..count {
            refused = substep(state, level, m, h).map_err(Halt::Failed)?;
            if refused.is_some() {
                break;
            }
        }
        let Some(trigger) = refused else {
            return Ok(level);
        };
        rejections.add(trigger);
        *state = start.clone();
        if level >= refine.levels {
            return Err(Halt::Floor(Floor {
                time,
                substep: h,
                trigger,
            }));
        }
        level += 1;
    }
}

/// The trigger of a TBF's refused step, if it is one a smaller step can mend.
pub(crate) fn tbf_trigger(e: &trajectory::Error) -> Option<Trigger> {
    match e {
        trajectory::Error::Electronic(electronic::Error::NotConverged { .. }) => {
            Some(Trigger::NotConverged)
        }
        trajectory::Error::RootFlip { .. } => Some(Trigger::Overlap),
        trajectory::Error::Electronic(_) => None,
    }
}

/// The trigger of a basis's refused step, if it is one a smaller step can
/// mend: a TBF's ([`tbf_trigger`]), a centroid's `NotConverged`, or a
/// centroid's state overlapping its reference under [`ROOT_FLIP`].
pub(crate) fn basis_trigger(e: &basis::Error) -> Option<Trigger> {
    match e {
        basis::Error::Tbf { error, .. } => tbf_trigger(error),
        basis::Error::Electronic(electronic::Error::NotConverged { .. }) => {
            Some(Trigger::NotConverged)
        }
        basis::Error::CentroidSign { overlap, .. } if overlap.abs() < ROOT_FLIP => {
            Some(Trigger::Overlap)
        }
        _ => None,
    }
}

/// Velocity Verlet's leading-order estimate of a TBF's classical-energy
/// change over a step of `h` from `before` to `after` (`note.md` §4,
/// `trajectory`'s tests): `2 h² max|H₂|` with `|H₂| ≤ |vᵀ∇∇E v|/12 +
/// ∇Eᵀ M⁻¹ ∇E/24`, the curvature along the step from the two ends' gradients
/// (`h² vᵀ∇∇E v ≈ ΔRᵀ ΔG`) and the gradient term the larger of the two ends',
/// so that it costs no evaluation: `|ΔRᵀ ΔG|/6 + h² max ∇Eᵀ M⁻¹ ∇E / 12`.
pub fn estimate<C>(before: &Tbf<C>, after: &Tbf<C>, h: f64) -> f64 {
    let gradient = |t: &Tbf<C>| {
        t.point()
            .gradient(t.state())
            .expect("a TBF stores its gradient")
            .to_vec()
    };
    let (g0, g1) = (gradient(before), gradient(after));
    let (r0, r1) = (&before.gaussian().centre, &after.gaussian().centre);
    let curvature: f64 = (0..g0.len())
        .map(|k| (r1[k] - r0[k]) * (g1[k] - g0[k]))
        .sum();
    let force = |g: &[f64]| -> f64 { g.iter().zip(before.masses()).map(|(g, m)| g * g / m).sum() };
    curvature.abs() / 6.0 + h * h * force(&g0).max(force(&g1)) / 12.0
}

/// Whether a TBF's energy change over a step of `h` from `before` to
/// `after` exceeds `refine.energy` times its [`estimate`].
pub(crate) fn energy_refused<C>(refine: &Refine, before: &Tbf<C>, after: &Tbf<C>, h: f64) -> bool {
    (after.energy() - before.energy()).abs() > refine.energy * estimate(before, after, h)
}
