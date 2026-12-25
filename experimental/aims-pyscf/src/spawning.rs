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
//!
//! Mode `Crude` (#6240) is a mode like the others by name; what goes with
//! it, or with it alone, is checked by [`frame`], [`own_elements`] and
//! [`curvature`], and [`propagator`] reads the amplitude step of any mode.
//! [`tested`], [`parent_floor`], [`flip`] and [`prune`] read the engine's
//! settings of those names (#6846), in any mode, and [`bound`] and
//! [`siblings`] the norm's bounds and the children beside a first (#7077).
//! [`members`] is the swarm the `spawn` binary starts from with `--swarm`.

use std::fmt;

use fb_aims::basis::{Basis, CENTROID_SCREEN, Coupling, Elements, Propagator};
use fb_aims::electronic::Electronic;
use fb_aims::gaussian::Gaussian;
use fb_aims::initial::Placement;
use fb_aims::refine::Refine;
use fb_aims::run::{self, Prune, Settings};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Beside, Direction, Spawning, Tested};
use fb_aims::trajectory::Flip;

use crate::{Converged, Frame, ethylene};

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
        prune: None,
        flip: Default::default(),
        field: None,
        norm_step: None,
        norm_run: None,
    }
}

/// The mode named `name`: `"vector"` [`Coupling::Vector`], `"overlap"`
/// [`Coupling::Overlap`], `"crude"` [`Coupling::Crude`].
///
/// # Errors
///
/// Any other name, the message naming it and the names allowed.
pub fn mode(name: &str) -> Result<Coupling, String> {
    match name {
        "vector" => Ok(Coupling::Vector),
        "overlap" => Ok(Coupling::Overlap),
        "crude" => Ok(Coupling::Crude),
        _ => Err(format!(
            "{name:?}: not one of \"vector\", \"overlap\", \"crude\""
        )),
    }
}

/// The frame of the state overlaps and couplings named `name`, `"space"`
/// [`Frame::Space`] or `"follow"` [`Frame::Follow`]; with none, `mode`'s:
/// [`Frame::Follow`] in mode [`Coupling::Crude`], else [`Frame::Space`].
///
/// # Errors
///
/// `"space"` in mode [`Coupling::Crude`], whose elements need the coupling
/// that is the derivative of the overlap between two TBFs, and any other
/// name, the message naming the key.
pub fn frame(name: Option<&str>, mode: Coupling) -> Result<Frame, String> {
    match name {
        None if mode == Coupling::Crude => Ok(Frame::Follow),
        Some("follow") => Ok(Frame::Follow),
        Some("space") if mode == Coupling::Crude => Err("frame = \"space\": refused in mode \
             \"crude\", whose coupling is the derivative of the overlap that follows the nuclei"
            .into()),
        None | Some("space") => Ok(Frame::Space),
        Some(name) => Err(format!(
            "frame = {name:?}: not one of \"space\", \"follow\""
        )),
    }
}

/// The orthonormal propagator's cut when none is given: well above what
/// the rounding of `H` leaves in a direction at the cut, and nothing a
/// swarm here comes near (README, "Mode `Crude`").
pub const CUT: f64 = 1e-6;

/// The propagator named `name`: `"midpoint"` [`Propagator::Midpoint`],
/// `"orthonormal"` [`Propagator::Orthonormal`] at `cut` ([`CUT`] with none).
/// With no name, `mode`'s: the orthonormal one in mode [`Coupling::Crude`],
/// where the midpoint loses norm as `S` changes (README, "Mode `Crude`"), else
/// the midpoint.
///
/// # Errors
///
/// Any other name, a `cut` with `"midpoint"`, which has none, or one not
/// between 0 and 1, the message naming the key.
pub fn propagator(
    name: Option<&str>,
    cut: Option<f64>,
    mode: Coupling,
) -> Result<Propagator, String> {
    let name = name.unwrap_or(match mode {
        Coupling::Crude => "orthonormal",
        _ => "midpoint",
    });
    match (name, cut) {
        ("midpoint", None) => Ok(Propagator::Midpoint),
        ("midpoint", Some(cut)) => {
            Err(format!("cut = {cut}: the \"midpoint\" propagator has none"))
        }
        ("orthonormal", cut) => {
            let cut = cut.unwrap_or(CUT);
            if cut > 0.0 && cut < 1.0 {
                Ok(Propagator::Orthonormal { cut })
            } else {
                Err(format!("cut = {cut}: not between 0 and 1"))
            }
        }
        _ => Err(format!(
            "propagator = {name:?}: not one of \"midpoint\", \"orthonormal\""
        )),
    }
}

/// Refuses `elements` other than the default in mode [`Coupling::Crude`],
/// whose elements are its own.
///
/// # Errors
///
/// The refusal, the message naming the key.
pub fn own_elements(mode: Coupling, elements: Elements) -> Result<(), String> {
    if mode == Coupling::Crude && elements != Elements::Centroid {
        return Err(format!(
            "elements = {:?}: refused in mode \"crude\", which has its own",
            format!("{elements:?}").to_lowercase()
        ));
    }
    Ok(())
}

/// Whether the run takes the common curvature: `asked`, or by default in
/// mode [`Coupling::Crude`].
///
/// # Errors
///
/// Any value in another mode, whose elements have no place for one, the
/// message naming the key.
pub fn curvature(asked: Option<bool>, mode: Coupling) -> Result<bool, String> {
    match asked {
        Some(asked) if mode != Coupling::Crude => Err(format!(
            "curvature = {asked}: refused outside mode \"crude\""
        )),
        asked => Ok(asked.unwrap_or(mode == Coupling::Crude)),
    }
}

/// `Spawning::span` (#6238) by the name of what mode [`Coupling::Crude`]
/// refuses an overlapping child by: `"basis"` (by default) its projection
/// onto the span of every TBF, `"state"` its overlap with each TBF on its
/// own state.
///
/// # Errors
///
/// Any name in another mode, which always refuses by the state's TBFs, and
/// any other name, the message naming the key.
pub fn refuse_by(name: Option<&str>, mode: Coupling) -> Result<bool, String> {
    match name {
        Some(name @ ("basis" | "state")) if mode != Coupling::Crude => Err(format!(
            "refuse_by = {name:?}: refused outside mode \"crude\""
        )),
        None | Some("basis") => Ok(true),
        Some("state") => Ok(false),
        Some(name) => Err(format!(
            "refuse_by = {name:?}: not one of \"basis\", \"state\""
        )),
    }
}

/// Where a first child is held to the refusal rule (#6832), by name:
/// `"spawn"` [`Tested::Spawn`], `"entry"` [`Tested::Entry`], `"path"`
/// [`Tested::Path`].
///
/// # Errors
///
/// Any other name, the message naming it and the names allowed.
pub fn tested(name: &str) -> Result<Tested, String> {
    match name {
        "spawn" => Ok(Tested::Spawn),
        "entry" => Ok(Tested::Entry),
        "path" => Ok(Tested::Path),
        _ => Err(format!(
            "{name:?}: not one of \"spawn\", \"entry\", \"path\""
        )),
    }
}

/// What a step does with a state that exchanges whole (#6833), by name:
/// `"refuse"` [`Flip::Refuse`], `"follow"` [`Flip::Follow`].
///
/// # Errors
///
/// Any other name, the message naming it and the names allowed.
pub fn flip(name: &str) -> Result<Flip, String> {
    match name {
        "refuse" => Ok(Flip::Refuse),
        "follow" => Ok(Flip::Follow),
        _ => Err(format!("{name:?}: not one of \"refuse\", \"follow\"")),
    }
}

/// `Spawning::parent_floor` (#6832), checked: an overlap, between 0, which
/// refuses nothing, and 1, which refuses every child.
///
/// # Errors
///
/// A value not between them, the message naming the key.
pub fn parent_floor(floor: Option<f64>) -> Result<Option<f64>, String> {
    match floor {
        Some(x) if !(x > 0.0 && x < 1.0) => Err(format!("parent_floor = {x}: not between 0 and 1")),
        floor => Ok(floor),
    }
}

/// A bound on the norm (#7068), `run::Settings`' `norm_step` or `norm_run` as
/// `key` says, checked: positive and finite.
///
/// # Errors
///
/// Any other value, the message naming `key`.
pub fn bound(key: &str, bound: Option<f64>) -> Result<Option<f64>, String> {
    match bound {
        Some(x) if !(x.is_finite() && x > 0.0) => {
            Err(format!("{key} = {x}: not a positive number"))
        }
        bound => Ok(bound),
    }
}

/// [`siblings`]' children each side of the first and their overlap when not
/// given: what `fb_aims`' README measured to do ("The defaults, and what to use").
pub const SIBLINGS: Beside = Beside {
    each_side: 3,
    overlap: 0.85,
};

/// `Spawning::beside` (#6927), checked: at least one child each side, an
/// overlap between 0 and 1, and a run whose children a potential can make
/// (`potential`: it has a `Spawning::potential_threshold`).
///
/// # Errors
///
/// A value out of range, or any without `potential`, the message naming the key.
pub fn siblings(siblings: Option<Beside>, potential: bool) -> Result<Option<Beside>, String> {
    let Some(Beside { each_side, overlap }) = siblings else {
        return Ok(None);
    };
    if each_side == 0 {
        return Err("siblings.each_side = 0: not at least 1".into());
    }
    if !(overlap > 0.0 && overlap < 1.0) {
        return Err(format!("siblings.overlap = {overlap}: not between 0 and 1"));
    }
    if !potential {
        return Err(
            "siblings: refused without [field], whose potential_threshold they go with".into(),
        );
    }
    Ok(siblings)
}

/// `prune` (#6830), checked: `population` between 0 and 1, the run's norm,
/// and `time` not negative.
///
/// # Errors
///
/// A value out of range, the message naming its key (`population = 0: …`).
pub fn prune(prune: Prune) -> Result<Prune, String> {
    let Prune { population, time } = prune;
    if !(population > 0.0 && population < 1.0) {
        return Err(format!("population = {population}: not between 0 and 1"));
    }
    if !(time.is_finite() && time >= 0.0) {
        return Err(format!("time = {time}: not zero or positive"));
    }
    Ok(prune)
}

/// [`members`]' scale: a member's mean `ln |S^χ|` with the packet is
/// `−scale² D/4`, −0.72 over ethylene's 18 coordinates, an overlap of about
/// ½ where a draw at scale 1 has 0.01.
pub const SWARM_SCALE: f64 = 0.4;

/// A swarm of `n`: `packet` itself, then `n − 1` draws of its Wigner
/// distribution at `scale` ([`Placement::Wigner`], stream 0 of `seed`). A
/// larger swarm of the same seed and scale holds the smaller one.
///
/// # Panics
///
/// If `n` is 0 or `scale` is not positive.
pub fn members(packet: &Gaussian, n: usize, seed: u64, scale: f64) -> Vec<Gaussian> {
    let wigner = Placement::Wigner {
        seed,
        index: 0,
        scale,
    };
    let mut all = vec![packet.clone()];
    all.extend(wigner.members(packet, n - 1));
    all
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
