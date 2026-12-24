//! Spawning on ethylene over [`SaCasscf`](crate::electronic::SaCasscf):
//! `fb_aims`' [`run`], from one TBF (README, "Spawning on ethylene").
//!
//! [`settings`] is the run's, in a mode and along a direction [`mode`] and
//! [`direction`] read by name, its elements at the centroid or, by
//! [`elements`], at the TBFs' centres; [`basis`] its one initial TBF
//! (refusing [`Elements::Quadrature`] by name), and [`beside_seam`] the
//! start the gated tests and the `spawn` binary take: a geometry beside the
//! twisted-pyramidalised intersection and a momentum toward it. Atomic
//! units.
//!
//! [`refine`] checks a step refinement (`fb_aims::refine`, #5426) the
//! `[dynamics.refine]` table or the `spawn` binary's `--refine-*` flags
//! give.
//!
//! [`selection`] reads a stochastic selection (`fb_aims::selection`,
//! #5424, #5428) by name, for the `[dynamics] selection` key and the
//! `spawn` binary's `--selection` flag (#5431).

use std::fmt;

use fb_aims::basis::{Basis, CENTROID_SCREEN, Coupling, Elements};
use fb_aims::electronic::Electronic;
use fb_aims::gaussian::Gaussian;
use fb_aims::refine::Refine;
use fb_aims::run::{self, Settings};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Direction, Spawning};

use crate::{Converged, ethylene};

/// The states of the run: SA-2, `ethylene::problem()`'s.
pub const STATES: usize = 2;

/// [`beside_seam`]'s torsion, degrees: the mirror-symmetric twist.
pub const TWIST: f64 = 90.0;
/// [`beside_seam`]'s pyramidalisation, degrees: 6° past the crossing,
/// where S1 falls toward it.
pub const PYRAMIDALISATION: f64 = 120.0;
/// [`beside_seam`]'s rate of torsion, degrees per a.u.: off the mirror
/// plane, along the coupling.
pub const TWIST_RATE: f64 = 0.02;
/// [`beside_seam`]'s rate of pyramidalisation, degrees per a.u.: toward the
/// crossing.
pub const PYRAMIDALISATION_RATE: f64 = -0.08;

/// Why a spawning run could not start.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// [`Elements::Quadrature`] with this backend: one SA-CASSCF a node,
    /// `n^18` a pair-end at `n` nodes a coordinate, is not affordable.
    Quadrature(usize),
    /// The initial TBF could not be placed.
    Run(run::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Quadrature(n) => write!(
                f,
                "Elements::Quadrature({n}) is refused with the SA-CASSCF backend: \
                 one CASSCF a node is not affordable"
            ),
            Self::Run(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// The run's settings at `dt` to `time` in `mode`: [`Spawning::new`] along
/// `direction` (`Λ_spawn = 1e-3`, back-propagation, repeated spawning, at
/// most 20 TBFs), the elements at the centroid.
pub fn settings(dt: f64, time: f64, mode: Coupling, direction: Direction) -> Settings {
    Settings {
        mode,
        spawning: Spawning::new(direction),
        dt,
        time,
        elements: Elements::Centroid,
        substeps: 1,
        refine: None,
        selection: None,
        propagator: Default::default(),
    }
}

/// The mode named `name`: `"vector"` [`Coupling::Vector`], `"overlap"`
/// [`Coupling::Overlap`].
///
/// # Errors
///
/// Any other name, the message naming it and the names allowed.
pub fn mode(name: &str) -> Result<Coupling, String> {
    match name {
        "vector" => Ok(Coupling::Vector),
        "overlap" => Ok(Coupling::Overlap),
        _ => Err(format!("{name:?}: not one of \"vector\", \"overlap\"")),
    }
}

/// The elements named `name` (#5425): `"centroid"` [`Elements::Centroid`],
/// `"centres"` [`Elements::Centres`]. `"quadrature"` is refused, as
/// [`basis`] refuses [`Elements::Quadrature`]: one CASSCF a node is not
/// affordable.
///
/// # Errors
///
/// `"quadrature"`, and any other name, the message naming it and the names
/// allowed.
pub fn elements(name: &str) -> Result<Elements, String> {
    match name {
        "centroid" => Ok(Elements::Centroid),
        "centres" => Ok(Elements::Centres),
        "quadrature" => Err(format!(
            "{name:?}: refused with the SA-CASSCF backend (one CASSCF a node is not \
             affordable); one of \"centroid\", \"centres\""
        )),
        _ => Err(format!("{name:?}: not one of \"centroid\", \"centres\"")),
    }
}

/// The direction named `name`: `"coupling"` [`Direction::Coupling`],
/// `"gradient-difference"` [`Direction::GradientDifference`], `"momentum"`
/// [`Direction::Momentum`].
///
/// # Errors
///
/// Any other name, the message naming it and the names allowed.
pub fn direction(name: &str) -> Result<Direction, String> {
    match name {
        "coupling" => Ok(Direction::Coupling),
        "gradient-difference" => Ok(Direction::GradientDifference),
        "momentum" => Ok(Direction::Momentum),
        _ => Err(format!(
            "{name:?}: not one of \"coupling\", \"gradient-difference\", \"momentum\""
        )),
    }
}

/// One TBF at `gaussian` on `state` with `c = 1`, storing `d` towards the
/// other states (`run::alone`), its pairs screened at [`CENTROID_SCREEN`].
/// `masses` is one per coordinate.
///
/// # Errors
///
/// [`Error::Quadrature`] under [`Elements::Quadrature`], before any call;
/// the backend's refusal of the first point.
///
/// # Panics
///
/// As `fb_aims::trajectory::Tbf::new`.
pub fn basis<E: Electronic<Carried = Converged>>(
    electronic: &mut E,
    gaussian: Gaussian,
    state: usize,
    masses: &[f64],
    settings: &Settings,
) -> Result<Basis<Converged>, Error> {
    if let Elements::Quadrature(n) = settings.elements {
        return Err(Error::Quadrature(n));
    }
    run::alone(electronic, gaussian, state, masses, STATES, settings)
        .map(|b| b.with_screen(CENTROID_SCREEN))
        .map_err(Error::Run)
}

/// A start beside the intersection: [`ethylene::pyramidalised`] at
/// [`TWIST`] and [`PYRAMIDALISATION`], and the momentum `P_k = m_k v_k` of
/// the path that changes the two angles at [`TWIST_RATE`] and
/// [`PYRAMIDALISATION_RATE`] (its velocity by a central difference in time,
/// h = 1e-3 a.u.), less the centre of mass's. `masses` is one per
/// coordinate. Returns the geometry and the momentum.
///
/// # Panics
///
/// If `masses` is not one per coordinate of ethylene.
pub fn beside_seam(masses: &[f64]) -> (Vec<f64>, Vec<f64>) {
    const H: f64 = 1e-3;
    let at = |t: f64| {
        ethylene::pyramidalised(
            TWIST + TWIST_RATE * t,
            PYRAMIDALISATION + PYRAMIDALISATION_RATE * t,
        )
    };
    let x = at(0.0);
    assert_eq!(masses.len(), x.len(), "one mass per coordinate");
    let mut p: Vec<f64> = at(H)
        .iter()
        .zip(at(-H))
        .zip(masses)
        .map(|((a, b), m)| m * (a - b) / (2.0 * H))
        .collect();
    let total: f64 = masses.iter().step_by(3).sum();
    for axis in 0..3 {
        let drift: f64 = p.iter().skip(axis).step_by(3).sum::<f64>() / total;
        for k in (axis..p.len()).step_by(3) {
            p[k] -= masses[k] * drift;
        }
    }
    (x, p)
}

/// `refine`, checked: `levels` at least 1, `least` and `coupling` at most
/// `levels`, and `energy` positive (`inf` turns the energy trigger off).
///
/// # Errors
///
/// A value out of range, the message naming its key (`levels = 0: …`).
pub fn refine(refine: Refine) -> Result<Refine, String> {
    let Refine {
        levels,
        energy,
        least,
        coupling,
    } = refine;
    if levels == 0 {
        return Err("levels = 0: no halving allowed, at least 1".into());
    }
    if least > levels {
        return Err(format!("least = {least}: past levels = {levels}"));
    }
    if coupling > levels {
        return Err(format!("coupling = {coupling}: past levels = {levels}"));
    }
    if energy.is_nan() || energy <= 0.0 {
        return Err(format!("energy = {energy}: not a positive number"));
    }
    Ok(refine)
}

/// The `selection_epsilon` taken when none is given, a.u. of energy: the
/// coupling `|H_ij − Ē S_ij|` under which two TBFs are in different
/// blocks, `fb_aims`' selection tests' value.
pub const SELECTION_EPSILON: f64 = 1e-4;

/// The selection named `name` at `epsilon`, its draws seeded by `seed` on
/// `stream`: `"none"` none, `"energy"` [`Selection::Energy`],
/// `"decoherence"` [`Selection::Decoherence`].
///
/// # Errors
///
/// Any other name, or an `epsilon` negative or NaN, the message naming its
/// key (`selection = "x": …`, `selection_epsilon = -1: …`).
pub fn selection(
    name: &str,
    epsilon: f64,
    seed: u64,
    stream: u64,
) -> Result<Option<Selection>, String> {
    let rule = match name {
        "none" => None,
        "energy" => Some(Selection::Energy {
            epsilon,
            seed,
            stream,
        }),
        "decoherence" => Some(Selection::Decoherence {
            epsilon,
            seed,
            stream,
        }),
        _ => {
            return Err(format!(
                "selection = {name:?}: not one of \"none\", \"energy\", \"decoherence\""
            ));
        }
    };
    if epsilon.is_nan() || epsilon < 0.0 {
        return Err(format!(
            "selection_epsilon = {epsilon}: not zero or positive"
        ));
    }
    Ok(rule)
}
