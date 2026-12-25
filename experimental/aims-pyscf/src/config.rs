//! The `aims` binary's configuration: one TOML file per ensemble, one
//! initial condition per run of it (README, "The `aims` binary").
//!
//! [`Config::parse`] reads the tables, `[system]`, `[dynamics]`,
//! `[sampling]`, `[output]`, `[analysis]`, `[field]` and `[minimum]`, refusing an unknown key by name, and checks
//! every value it can without the Hessian; [`Config::start`] reads the
//! Hessian file, refuses a mode with `ω² ≤ 0` by name, and draws sample
//! `index`; [`run`] runs it over [`Backend`], from the start or resumed
//! from its checkpoint. Atomic units; the draw is seeded by
//! `sampling.seed` on stream `index` (`fb_aims::initial`), and so are a
//! selection's draws ([`Config::selection`]).

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fb_aims::basis::{CENTROID_SCREEN, Coupling, Elements, Propagator};
use fb_aims::field::{Envelope, Pulse};
use fb_aims::gaussian::Gaussian;
use fb_aims::hessian::Hessian;
use fb_aims::initial::{NormalModes, Widths};
use fb_aims::refine::Refine;
use fb_aims::run::{self, Counted, Ended, Files, Prune, Resumed, StoppedBy};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Beside, CAP, Direction, Spawning, Tested};
use fb_aims::trajectory::Flip;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Deserializer};

use crate::analysis::Coordinate;
use crate::pool::{self, Backend};
use crate::spectrum::{Choice, Vertical};
use crate::{Converged, Frame, Problem, geometry, spawning};

/// One configuration file, every path in it resolved against the file's
/// directory.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub system: System,
    pub dynamics: Dynamics,
    pub sampling: Sampling,
    pub output: Output,
    /// `[analysis]`: what `aims analyze` reads; no run does.
    #[serde(default)]
    pub analysis: Analysis,
    /// `[field]`: the light pulse the run is under (#6845); absent, none.
    #[serde(default)]
    pub field: Option<Field>,
    /// `[minimum]`: what `aims minimum` and `aims hessian` read; no run does.
    #[serde(default)]
    pub minimum: Minimum,
}

/// The minimum the samples are drawn about (`crate::minimum`).
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct Minimum {
    /// The geometry file the optimiser starts from.
    pub start: Option<PathBuf>,
    /// The state optimised, and differenced for the Hessian, from 0 (0).
    pub state: usize,
}

/// The molecule and the state-averaged active space.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct System {
    /// One element symbol per atom; the Hessian file's, in its order.
    pub atoms: Vec<String>,
    /// The orbital basis, by a name PySCF knows.
    pub basis: String,
    /// The net charge (0 by default).
    #[serde(default)]
    pub charge: i32,
    /// The geometry file ([`crate::geometry`]) `aims minimum` writes and
    /// `aims hessian` reads; no run reads it.
    #[serde(default)]
    pub geometry: Option<PathBuf>,
    /// Active orbitals.
    pub ncas: usize,
    /// Active electrons.
    pub nelecas: usize,
    /// 2S of the states (0, singlets, by default).
    #[serde(default)]
    pub two_s: usize,
    /// States averaged, with equal weights.
    pub states: usize,
    /// The processes a step's evaluations are spread over, each with its own
    /// PySCF and its share of the threads (1, this process, by default;
    /// `crate::pool`, #6838).
    #[serde(default = "one")]
    pub workers: usize,
}

/// The run: one TBF on `initial_state`, in `mode`, the pair elements by
/// `elements`, spawning along `direction` with back-propagation and
/// repeated spawns.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Dynamics {
    /// The state the TBF starts on, from 0.
    pub initial_state: usize,
    /// The time step, a.u.
    pub dt: f64,
    /// The readout time, a.u.: `round(time / dt)` steps.
    pub time: f64,
    /// The coupling between TBFs, `"vector"`, `"overlap"` or `"crude"` (by
    /// default, #6246; `spawning::mode`).
    #[serde(default = "crude", deserialize_with = "mode")]
    pub mode: Coupling,
    /// The child's momentum change, along `"coupling"` (by default),
    /// `"gradient-difference"` or `"momentum"` (`spawning::direction`).
    #[serde(default = "coupling", deserialize_with = "direction")]
    pub direction: Direction,
    /// `Λ_spawn`, a.u.⁻¹ (1e-3 by default).
    #[serde(default = "spawn_threshold")]
    pub spawn_threshold: f64,
    /// Under `[field]`, the light's coupling over the gap, `|Σ_c μ^c_IJ ε_c|`
    /// with the carrier left out over `|E_I − E_J|`, above which a TBF makes
    /// its child by the pulse ([`FIELD_THRESHOLD`] by default); refused with
    /// no field, this backend's states having no other potential.
    #[serde(default)]
    pub potential_threshold: Option<f64>,
    /// The `|S^χ|` under which a pair makes no centroid call, or in mode
    /// `"crude"` no overlap
    /// (`fb_aims::basis::CENTROID_SCREEN` by default); no effect under
    /// `"centres"` elements, which make none.
    #[serde(default = "screen")]
    pub screen: f64,
    /// The pair elements, `"centroid"` (by default) or `"centres"`
    /// (`spawning::elements`, #5425).
    #[serde(default = "centroid", deserialize_with = "elements")]
    pub elements: Elements,
    /// The most TBFs the basis may hold (`fb_aims::spawn::CAP` by default).
    #[serde(default = "cap")]
    pub cap: usize,
    /// Frozen-Gaussian widths `α`, bohr⁻², by element, over
    /// `fb_aims::initial::Widths`' table.
    #[serde(default)]
    pub widths: BTreeMap<String, f64>,
    /// `[dynamics.refine]`: each interval of `dt` refined when a substep is
    /// refused (`fb_aims::refine`, #5420); absent, none.
    #[serde(default)]
    pub refine: Option<Refinement>,
    /// The stochastic selection, `"none"` (by default), `"energy"` or
    /// `"decoherence"` (`spawning::selection`, #5431).
    #[serde(default = "no_selection")]
    pub selection: String,
    /// The selection's `ε`, a.u. of energy (`spawning::SELECTION_EPSILON`
    /// by default).
    #[serde(default = "selection_epsilon")]
    pub selection_epsilon: f64,
    /// The amplitude step's substeps, at least 1 (4 by default, #5427's
    /// rule; README, "What the amplitude step costs").
    #[serde(default = "substeps")]
    pub substeps: usize,
    /// The amplitude step, `"midpoint"` or `"orthonormal"`, and the latter's
    /// cut (`spawning::CUT` by default); by default the mode's,
    /// `"orthonormal"` in mode `"crude"`, else `"midpoint"`
    /// (`spawning::propagator`, #6240).
    #[serde(default)]
    pub propagator: Option<String>,
    #[serde(default)]
    pub cut: Option<f64>,
    /// The frame of the state overlaps and couplings, `"space"` or
    /// `"follow"`; by default the mode's, `"follow"` in mode `"crude"`, where
    /// `"space"` is refused (`spawning::frame`, #6240).
    #[serde(default)]
    pub frame: Option<String>,
    /// Whether mode `"crude"` takes the sampling Hessian as the curvature
    /// common to every state (it does by default; refused in any other mode,
    /// `spawning::curvature`, #6240).
    #[serde(default)]
    pub curvature: Option<bool>,
    /// What mode `"crude"` refuses an overlapping child by, `"basis"` (by
    /// default) or `"state"` (refused in any other mode,
    /// `spawning::refuse_by`, #6238).
    #[serde(default)]
    pub refuse_by: Option<String>,
    /// Where a first child is held to that rule, `"spawn"` (by default),
    /// `"entry"` or `"path"` (`spawning::tested`, #6832).
    #[serde(default, deserialize_with = "tested")]
    pub tested: Tested,
    /// The overlap with its parent under which a child is refused; absent,
    /// none is (`spawning::parent_floor`, #6832).
    #[serde(default)]
    pub parent_floor: Option<f64>,
    /// What a step does with a state that exchanges whole with another,
    /// `"refuse"` (by default) or `"follow"` (`spawning::flip`, #6833).
    #[serde(default, deserialize_with = "flip")]
    pub flip: Flip,
    /// `[dynamics.prune]`: a TBF that carries and couples to nothing is
    /// removed (`fb_aims::run::Prune`, #6830); absent, none is.
    #[serde(default)]
    pub prune: Option<Pruning>,
    /// The most the norm may change by over one step, past which the step is
    /// refused; absent, any change (`fb_aims::run::Settings::norm_step`, #7068).
    #[serde(default)]
    pub norm_step: Option<f64>,
    /// The most the norm may have drifted by since the start, past which the
    /// run ends as failed; absent, any drift
    /// (`fb_aims::run::Settings::norm_run`, #7068).
    #[serde(default)]
    pub norm_run: Option<f64>,
    /// `[dynamics.siblings]`: the children made beside the first where a
    /// potential makes it, `fb_aims::spawn::Spawning::beside` (#6927, #7069);
    /// absent, none. It goes with `potential_threshold` and is refused where
    /// that is, without `[field]`; and a field's own child has none beside it, so
    /// that with this backend, whose states have no other potential, none is made.
    #[serde(default)]
    pub siblings: Option<Siblings>,
}

/// `[dynamics.siblings]`, each key `fb_aims::spawn::Beside`'s, by default
/// [`spawning::SIBLINGS`]'.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct Siblings {
    /// The children either way of the first's momentum, at least 1 (3).
    pub each_side: usize,
    /// The overlap `|S^χ|` of each with the next, between 0 and 1 (0.85).
    pub overlap: f64,
}

impl Default for Siblings {
    fn default() -> Self {
        let Beside { each_side, overlap } = spawning::SIBLINGS;
        Siblings { each_side, overlap }
    }
}

impl From<Siblings> for Beside {
    fn from(s: Siblings) -> Self {
        Beside {
            each_side: s.each_side,
            overlap: s.overlap,
        }
    }
}

/// `[dynamics.prune]`, each key `fb_aims::run::Prune`'s and its default.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct Pruning {
    /// The Mulliken population under which a TBF carries nothing (1e-3).
    pub population: f64,
    /// How long it must have been dead, a.u. (200).
    pub time: f64,
}

impl Default for Pruning {
    fn default() -> Self {
        let Prune { population, time } = Prune::default();
        Pruning { population, time }
    }
}

impl From<Pruning> for Prune {
    fn from(p: Pruning) -> Self {
        Prune {
            population: p.population,
            time: p.time,
        }
    }
}

/// `[dynamics.refine]`, each key `fb_aims::refine::Refine`'s and its
/// default.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Refinement {
    /// The most halvings, at least 1: the floor is `dt / 2^levels` (3).
    #[serde(default = "levels")]
    pub levels: usize,
    /// The factor on a substep's Verlet estimate above which a TBF's energy
    /// change refuses it (1; `inf`, never).
    #[serde(default = "energy")]
    pub energy: f64,
    /// The level every interval starts at, at most `levels` (0).
    #[serde(default = "least")]
    pub least: usize,
    /// The level an interval in a coupling region is taken at, at most
    /// `levels` (0, none: every point on the grid; #5429).
    #[serde(default = "coupling_level")]
    pub coupling: usize,
}

impl From<Refinement> for Refine {
    fn from(r: Refinement) -> Self {
        Refine {
            levels: r.levels,
            energy: r.energy,
            least: r.least,
            coupling: r.coupling,
        }
    }
}

/// Where the initial condition comes from.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    /// The Hessian file (`fb_aims::hessian`): the reference geometry, the
    /// masses and the Hessian the Wigner sample is drawn from.
    pub hessian: PathBuf,
    /// The ensemble's seed.
    pub seed: u64,
    /// The sample this run takes (0 by default); `aims run --index`
    /// overrides it.
    #[serde(default)]
    pub index: u64,
    /// The ensemble's temperature, kelvin (0 by default).
    #[serde(default)]
    pub temperature: f64,
    /// The normal modes left at their minimum, from 0 in ascending
    /// frequency (none by default).
    #[serde(default)]
    pub frozen: Vec<usize>,
    /// The excitation energies from the ground state to
    /// `dynamics.initial_state`, hartree, a sample is taken in
    /// ([`Config::choice`]); absent, every sample is.
    #[serde(default)]
    pub window: Option<[f64; 2]>,
    /// The oscillator strength taken for certain in the window (1 by
    /// default); a weaker sample is taken with its share of it.
    #[serde(default = "strength")]
    pub strength: f64,
}

/// Where a run writes.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// The ensemble's directory: sample `i` writes its checkpoint and its
    /// output files into `dir/sample-<i>` ([`Config::run_dir`]).
    pub dir: PathBuf,
    /// A checkpoint every this many points (5 by default; 0, none).
    #[serde(default = "every")]
    pub every: usize,
    /// The wall-time limit of one invocation, seconds from its start: the run
    /// stops after the first step that ends past it, its checkpoint written
    /// ([`deadline`], `fb_aims::run::Files::deadline`); absent, none.
    #[serde(default)]
    pub wall: Option<f64>,
    /// A run stops once this file is there, its checkpoint written, and a
    /// resumed one too while it stays (`fb_aims::run::Files::stop_file`);
    /// absent, none.
    #[serde(default)]
    pub stop_file: Option<PathBuf>,
}

/// The instant `wall` seconds after `began`, a process's start.
///
/// # Errors
///
/// A `wall` that is not positive, or past what a clock holds, the message
/// naming the key (`wall = 0: ...`).
pub fn deadline(wall: Option<f64>, began: Instant) -> Result<Option<Instant>, String> {
    let Some(wall) = wall else { return Ok(None) };
    Duration::try_from_secs_f64(wall)
        .ok()
        .filter(|_| wall > 0.0)
        .and_then(|d| began.checked_add(d))
        .map(Some)
        .ok_or_else(|| format!("wall = {wall}: not a number of seconds above 0"))
}

/// The exit status of a run that `by` stopped: [`AT_LIMIT`], [`AT_FILE`], or 0
/// at the point it was asked to stop at.
pub fn status(by: StoppedBy) -> u8 {
    match by {
        StoppedBy::Point => 0,
        StoppedBy::Deadline => AT_LIMIT,
        StoppedBy::File => AT_FILE,
    }
}

/// The exit status of a process its wall-time limit stopped before the end: the
/// same command (`--resume` for one run) goes on.
pub const AT_LIMIT: u8 = 3;
/// The exit status of a process the stop file stopped before the end: the same
/// command goes on once the file is gone.
pub const AT_FILE: u8 = 4;

/// `dynamics.potential_threshold` under `[field]` by default. A child by the
/// pulse joins where the coupling over the gap first passes it, and misses the
/// pulse before: under 1 % of the envelope's area if the peak is 8 times it or
/// more (README, "Under a light pulse").
pub const FIELD_THRESHOLD: f64 = 1e-5;

/// A sin² pulse, `ε(t) = polarisation × amplitude × sin²(π (t − centre +
/// duration/2) / duration) × cos(omega (t − centre) + phase)` for `duration`
/// about `centre` and 0 outside, in atomic units from the run's t = 0.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// x, y and z, as given: a vector that is not a unit one scales the pulse.
    pub polarisation: [f64; 3],
    /// The field strength at the envelope's top.
    pub amplitude: f64,
    /// The carrier's angular frequency.
    pub omega: f64,
    /// The time from the pulse's first zero to its last.
    pub duration: f64,
    /// The time of the envelope's top.
    pub centre: f64,
    /// The carrier's phase at `centre`, radians (0 by default).
    #[serde(default)]
    pub phase: f64,
}

impl Field {
    /// The pulse, as `fb_aims` takes it.
    pub fn pulse(&self) -> Pulse {
        Pulse {
            amplitude: self.amplitude,
            envelope: Envelope::SinSquared {
                duration: self.duration,
            },
            omega: self.omega,
            centre: self.centre,
            phase: self.phase,
        }
    }

    /// Refuses, naming the key, a number the engine would panic on, a
    /// polarisation of 0 and a mode that takes no field.
    fn check(&self, mode: Coupling) -> Result<(), String> {
        let p = self.polarisation;
        if !p.iter().all(|x| x.is_finite()) || p == [0.0; 3] {
            return Err(format!("field.polarisation = {p:?}: not a direction"));
        }
        for (key, x) in [
            ("amplitude", self.amplitude),
            ("omega", self.omega),
            ("centre", self.centre),
            ("phase", self.phase),
        ] {
            if !x.is_finite() {
                return Err(format!("field.{key} = {x}: not a number"));
            }
        }
        if !(self.duration.is_finite() && self.duration > 0.0) {
            return Err(format!(
                "field.duration = {}: not a positive number",
                self.duration
            ));
        }
        if mode == Coupling::Crude {
            return Err(
                "field: refused in mode \"crude\", which has no element for it; \
                 dynamics.mode takes \"vector\" or \"overlap\""
                    .into(),
            );
        }
        Ok(())
    }
}

/// What `aims analyze` prints (`crate::analysis`): coordinates by atom
/// index from 0, `[[0, 1], [2, 3]]`, none by default.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct Analysis {
    pub bonds: Vec<[usize; 2]>,
    /// The vertex second.
    pub angles: Vec<[usize; 3]>,
    pub dihedrals: Vec<[usize; 4]>,
    /// The centre, the atom whose bond leaves the plane, and the plane's
    /// other two (`Coordinate::Pyramidalisation`).
    pub pyramidalisations: Vec<[usize; 4]>,
    /// The bins of each coordinate's histograms (0, none).
    pub histogram: usize,
    /// The lifetime's bootstrap: its resamples (1000) and their seed (0).
    pub resamples: usize,
    pub seed: u64,
}

impl Default for Analysis {
    fn default() -> Self {
        Analysis {
            bonds: vec![],
            angles: vec![],
            dihedrals: vec![],
            pyramidalisations: vec![],
            histogram: 0,
            resamples: 1000,
            seed: 0,
        }
    }
}

impl Analysis {
    /// Its coordinates, kind by kind in the order given.
    pub fn coordinates(&self) -> Vec<Coordinate> {
        let bonds = self.bonds.iter().map(|&a| Coordinate::Bond(a));
        let angles = self.angles.iter().map(|&a| Coordinate::Angle(a));
        let dihedrals = self.dihedrals.iter().map(|&a| Coordinate::Dihedral(a));
        let out = self.pyramidalisations.iter();
        bonds
            .chain(angles)
            .chain(dihedrals)
            .chain(out.map(|&a| Coordinate::Pyramidalisation(a)))
            .collect()
    }

    /// Refuses an atom past `atoms`, one named twice in a coordinate, and
    /// a bootstrap of fewer than two resamples.
    fn check(&self, atoms: usize) -> Result<(), String> {
        fn each<const N: usize>(key: &str, all: &[[usize; N]], atoms: usize) -> Result<(), String> {
            for x in all {
                if let Some(a) = x.iter().find(|a| **a >= atoms) {
                    return Err(format!("analysis.{key} {x:?}: no atom {a}, {atoms} from 0"));
                }
                if (1..N).any(|k| x[..k].contains(&x[k])) {
                    return Err(format!("analysis.{key} {x:?}: an atom named twice"));
                }
            }
            Ok(())
        }
        each("bonds", &self.bonds, atoms)?;
        each("angles", &self.angles, atoms)?;
        each("dihedrals", &self.dihedrals, atoms)?;
        each("pyramidalisations", &self.pyramidalisations, atoms)?;
        if self.resamples < 2 {
            return Err(format!(
                "analysis.resamples = {}: fewer than 2",
                self.resamples
            ));
        }
        Ok(())
    }
}

fn one() -> usize {
    1
}
fn crude() -> Coupling {
    Coupling::Crude
}
fn coupling() -> Direction {
    Direction::Coupling
}
fn mode<'de, D: Deserializer<'de>>(d: D) -> Result<Coupling, D::Error> {
    let name = String::deserialize(d)?;
    spawning::mode(&name).map_err(|e| serde::de::Error::custom(format!("dynamics.mode = {e}")))
}
fn direction<'de, D: Deserializer<'de>>(d: D) -> Result<Direction, D::Error> {
    let name = String::deserialize(d)?;
    spawning::direction(&name)
        .map_err(|e| serde::de::Error::custom(format!("dynamics.direction = {e}")))
}
fn centroid() -> Elements {
    Elements::Centroid
}
fn elements<'de, D: Deserializer<'de>>(d: D) -> Result<Elements, D::Error> {
    let name = String::deserialize(d)?;
    spawning::elements(&name)
        .map_err(|e| serde::de::Error::custom(format!("dynamics.elements = {e}")))
}
fn tested<'de, D: Deserializer<'de>>(d: D) -> Result<Tested, D::Error> {
    let name = String::deserialize(d)?;
    spawning::tested(&name).map_err(|e| serde::de::Error::custom(format!("dynamics.tested = {e}")))
}
fn flip<'de, D: Deserializer<'de>>(d: D) -> Result<Flip, D::Error> {
    let name = String::deserialize(d)?;
    spawning::flip(&name).map_err(|e| serde::de::Error::custom(format!("dynamics.flip = {e}")))
}
fn spawn_threshold() -> f64 {
    1e-3
}
fn screen() -> f64 {
    CENTROID_SCREEN
}
fn cap() -> usize {
    CAP
}
fn strength() -> f64 {
    1.0
}
fn every() -> usize {
    5
}
fn levels() -> usize {
    Refine::default().levels
}
fn energy() -> f64 {
    Refine::default().energy
}
fn least() -> usize {
    Refine::default().least
}
fn coupling_level() -> usize {
    Refine::default().coupling
}
fn no_selection() -> String {
    "none".into()
}
fn selection_epsilon() -> f64 {
    spawning::SELECTION_EPSILON
}
fn substeps() -> usize {
    4
}

/// Why a configuration was refused or its run stopped.
#[derive(Debug)]
pub enum Error {
    /// The file, or a value in it, refused: the message names the key.
    Config(String),
    /// PySCF could not be started.
    Pyscf(crate::Error),
    /// The run stopped.
    Run(run::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Config(e) => write!(f, "{e}"),
            Error::Pyscf(e) => write!(f, "PySCF: {e}"),
            Error::Run(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// A run's initial TBF: sample `index`'s Gaussian and one mass per
/// coordinate, the Hessian file's.
#[derive(Clone, Debug)]
pub struct Start {
    pub gaussian: Gaussian,
    pub masses: Vec<f64>,
    /// The common curvature, the Hessian file's matrix, D × D in
    /// hartree/bohr² over the TBFs' own coordinates, if the run takes one.
    pub curvature: Option<Vec<f64>>,
}

impl Config {
    /// The file at `path`, its paths resolved against its directory.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let base = path.parent().unwrap_or(Path::new(""));
        Self::parse(&text, base).map_err(|e| match e {
            Error::Config(m) => Error::Config(format!("{}: {m}", path.display())),
            e => e,
        })
    }

    /// `text`, its relative paths resolved against `base`; an unknown key
    /// or a value out of range is refused, naming it.
    pub fn parse(text: &str, base: &Path) -> Result<Self, Error> {
        let mut c: Config = toml::from_str(text).map_err(|e| Error::Config(e.to_string()))?;
        c.sampling.hessian = base.join(&c.sampling.hessian);
        c.output.dir = base.join(&c.output.dir);
        for path in [&mut c.system.geometry, &mut c.minimum.start] {
            *path = path.take().map(|p| base.join(p));
        }
        c.output.stop_file = match c.output.stop_file {
            // Joined, it would be the directory, which is always there.
            Some(p) if !p.as_os_str().is_empty() => Some(base.join(p)),
            p => p,
        };
        c.checked()
    }

    /// `self`, if [`Config::parse`] would take its values: for one changed
    /// since, by a flag.
    pub fn checked(self) -> Result<Self, Error> {
        self.check().map_err(Error::Config)?;
        Ok(self)
    }

    fn check(&self) -> Result<(), String> {
        let (s, d) = (&self.system, &self.dynamics);
        let positive = |name: &str, x: f64| {
            if x.is_finite() && x > 0.0 {
                Ok(())
            } else {
                Err(format!("{name} = {x}: not a positive number"))
            }
        };
        if s.atoms.is_empty() {
            return Err("system.atoms is empty".into());
        }
        if s.states < 2 {
            return Err(format!("system.states = {}: fewer than 2", s.states));
        }
        if s.workers == 0 {
            return Err("system.workers = 0: not at least 1".into());
        }
        if d.initial_state >= s.states {
            return Err(format!(
                "dynamics.initial_state = {}: not below system.states = {}",
                d.initial_state, s.states
            ));
        }
        if self.minimum.state >= s.states {
            return Err(format!(
                "minimum.state = {}: not below system.states = {}",
                self.minimum.state, s.states
            ));
        }
        positive("dynamics.dt", d.dt)?;
        if !(d.time.is_finite() && d.time >= 0.0) {
            return Err(format!("dynamics.time = {}: negative", d.time));
        }
        positive("dynamics.spawn_threshold", d.spawn_threshold)?;
        if let Some(x) = d.potential_threshold {
            positive("dynamics.potential_threshold", x)?;
            if self.field.is_none() {
                return Err(format!(
                    "dynamics.potential_threshold = {x}: refused without [field]"
                ));
            }
        }
        if let Some(f) = &self.field {
            f.check(d.mode)?;
        }
        if !(d.screen.is_finite() && d.screen >= 0.0) {
            return Err(format!("dynamics.screen = {}: negative", d.screen));
        }
        if d.cap == 0 {
            return Err("dynamics.cap = 0: no TBF allowed".into());
        }
        for (symbol, alpha) in &d.widths {
            positive(&format!("dynamics.widths.{symbol}"), *alpha)?;
        }
        if let Some(r) = d.refine {
            spawning::refine(r.into()).map_err(|e| format!("dynamics.refine.{e}"))?;
        }
        spawning::selection(&d.selection, d.selection_epsilon, 0, 0)
            .map_err(|e| format!("dynamics.{e}"))?;
        if d.substeps == 0 {
            return Err("dynamics.substeps = 0: not at least 1".into());
        }
        let key = |e: String| format!("dynamics.{e}");
        spawning::propagator(d.propagator.as_deref(), d.cut, d.mode).map_err(key)?;
        spawning::frame(d.frame.as_deref(), d.mode).map_err(key)?;
        spawning::own_elements(d.mode, d.elements).map_err(key)?;
        spawning::curvature(d.curvature, d.mode).map_err(key)?;
        spawning::refuse_by(d.refuse_by.as_deref(), d.mode).map_err(key)?;
        spawning::parent_floor(d.parent_floor).map_err(key)?;
        if let Some(p) = d.prune {
            spawning::prune(p.into()).map_err(|e| format!("dynamics.prune.{e}"))?;
        }
        spawning::bound("norm_step", d.norm_step).map_err(key)?;
        spawning::bound("norm_run", d.norm_run).map_err(key)?;
        spawning::siblings(d.siblings.map(Beside::from), self.field.is_some()).map_err(key)?;
        deadline(self.output.wall, Instant::now()).map_err(|e| format!("output.{e}"))?;
        if (self.output.stop_file.as_ref()).is_some_and(|p| p.as_os_str().is_empty()) {
            return Err("output.stop_file = \"\": not a file".into());
        }
        self.analysis.check(s.atoms.len())?;
        if let Some([low, high]) = self.sampling.window {
            if !(low >= 0.0 && low < high && high.is_finite()) {
                return Err(format!(
                    "sampling.window = [{low}, {high}]: not two energies, the lower first"
                ));
            }
            if d.initial_state == 0 {
                return Err("sampling.window: dynamics.initial_state is the ground state".into());
            }
        }
        positive("sampling.strength", self.sampling.strength)?;
        let t = self.sampling.temperature;
        if !(t.is_finite() && t >= 0.0) {
            return Err(format!(
                "sampling.temperature = {t}: not a temperature in kelvin"
            ));
        }
        Ok(())
    }

    /// The system as the backend takes it.
    pub fn problem(&self) -> Problem {
        let s = &self.system;
        Problem {
            symbols: s.atoms.clone(),
            basis: s.basis.clone(),
            charge: s.charge,
            ncas: s.ncas,
            nelecas: s.nelecas,
            two_s: s.two_s,
            nstates: s.states,
        }
    }

    /// The geometry `system.geometry` names, read, its atoms `system.atoms`; or
    /// the refusal naming the key.
    pub fn geometry(&self) -> Result<Vec<f64>, Error> {
        self.read_geometry("system.geometry", self.system.geometry.as_deref())
    }

    /// The geometry `minimum.start` names, as [`Config::geometry`].
    pub fn minimum_start(&self) -> Result<Vec<f64>, Error> {
        self.read_geometry("minimum.start", self.minimum.start.as_deref())
    }

    fn read_geometry(&self, key: &str, path: Option<&Path>) -> Result<Vec<f64>, Error> {
        let path =
            path.ok_or_else(|| Error::Config(format!("{key} is needed: a geometry file")))?;
        geometry::load(path, &self.system.atoms)
            .map_err(|e| Error::Config(format!("{key} = {}: {e}", path.display())))
    }

    /// Each worker's share of `threads` PySCF threads, `jobs` runs at once
    /// (`pool::share`), or the refusal naming `system.workers`.
    pub fn share(&self, threads: usize, jobs: usize) -> Result<usize, Error> {
        pool::share(threads, self.system.workers, jobs, pool::cores())
            .map_err(|e| Error::Config(format!("system.{e}")))
    }

    /// The run's settings: the file's mode and elements,
    /// `Spawning::new` along the file's direction at its threshold and cap,
    /// its refusal rule and where it looks, its root flips and pruning, the file's refinement and selection (sample `sampling.index`'s,
    /// [`Config::selection`]), its propagator and its pulse.
    ///
    /// # Panics
    ///
    /// As [`Config::selection`], or if [`Config::parse`] refuses the propagator
    /// or the refusal rule.
    pub fn settings(&self) -> run::Settings {
        let d = &self.dynamics;
        run::Settings {
            mode: d.mode,
            spawning: Spawning {
                threshold: d.spawn_threshold,
                potential_threshold: (self.field)
                    .map(|_| d.potential_threshold.unwrap_or(FIELD_THRESHOLD)),
                cap: d.cap,
                span: spawning::refuse_by(d.refuse_by.as_deref(), d.mode)
                    .expect("a rule Config::parse took"),
                tested: d.tested,
                parent_floor: d.parent_floor,
                beside: d.siblings.map(Beside::from),
                ..Spawning::new(d.direction)
            },
            dt: d.dt,
            time: d.time,
            elements: d.elements,
            substeps: d.substeps,
            refine: d.refine.map(Refine::from),
            selection: self.selection(self.sampling.index),
            propagator: self.propagator(),
            prune: d.prune.map(Prune::from),
            flip: d.flip,
            field: self.field.map(|f| (f.pulse(), f.polarisation)),
            norm_step: d.norm_step,
            norm_run: d.norm_run,
        }
    }

    fn propagator(&self) -> Propagator {
        let d = &self.dynamics;
        spawning::propagator(d.propagator.as_deref(), d.cut, d.mode)
            .expect("a propagator Config::parse took")
    }

    /// The frame of the backend's overlaps and couplings.
    ///
    /// # Panics
    ///
    /// If [`Config::parse`] refuses it.
    pub fn frame(&self) -> Frame {
        let d = &self.dynamics;
        spawning::frame(d.frame.as_deref(), d.mode).expect("a frame Config::parse took")
    }

    /// Sample `index`'s selection: `dynamics.selection` at
    /// `selection_epsilon`, its draws seeded by `sampling.seed` on stream
    /// `index`, so that a sample's selections depend on those two alone.
    ///
    /// # Panics
    ///
    /// If `dynamics.selection` or `selection_epsilon` is one
    /// [`Config::parse`] refuses.
    pub fn selection(&self, index: u64) -> Option<Selection> {
        let d = &self.dynamics;
        spawning::selection(&d.selection, d.selection_epsilon, self.sampling.seed, index)
            .expect("a selection Config::parse took")
    }

    /// Whether the window takes sample `index`, whose excitations are `v`:
    /// its energy to `dynamics.initial_state` inside `sampling.window`, ends
    /// included, and a draw under `f / sampling.strength`. It rests on the
    /// seed, the index and the sample alone. With no window, always. A
    /// strength above `sampling.strength` inside the window is refused: its
    /// share would be cut to 1.
    pub fn choice(&self, index: u64, v: &Vertical) -> Result<Choice, Error> {
        let Some([low, high]) = self.sampling.window else {
            return Ok(Choice::Accepted);
        };
        let (gap, f) = v.transitions[self.dynamics.initial_state - 1];
        if !(low..=high).contains(&gap) {
            return Ok(Choice::Outside);
        }
        let most = self.sampling.strength;
        if f > most {
            return Err(Error::Config(format!(
                "sample {index} has the oscillator strength {f:.6}, above sampling.strength = {most}"
            )));
        }
        Ok(if self.window_draw(index) < f / most {
            Choice::Accepted
        } else {
            Choice::Dark
        })
    }

    /// Sample `index`'s uniform draw in [0, 1): ChaCha8 seeded by
    /// `sampling.seed` on stream `index`, as the sample's own deviates and
    /// its selections are, 2⁴⁰ words on, where neither reaches.
    pub(crate) fn window_draw(&self, index: u64) -> f64 {
        let mut rng = ChaCha8Rng::seed_from_u64(self.sampling.seed);
        rng.set_stream(index);
        rng.set_word_pos(1 << 40);
        rng.random()
    }

    /// Sample `index`'s directory, `output.dir/sample-<index>`.
    pub fn run_dir(&self, index: u64) -> PathBuf {
        self.output.dir.join(format!("sample-{index}"))
    }

    /// Sample `index` of the Hessian's Wigner distribution at
    /// `sampling.temperature`, the modes of `sampling.frozen` at their
    /// minimum, seeded by `sampling.seed`, as a zero-phase Gaussian at the
    /// file's widths. A Hessian whose atoms are not `system.atoms`, or with a
    /// mode of `ω² ≤ 0`, is refused naming the file (and the mode), and a
    /// frozen mode past the mode count naming the key and the mode.
    pub fn start(&self, index: u64) -> Result<Start, Error> {
        let path = &self.sampling.hessian;
        let named = |e: &dyn fmt::Display| {
            Error::Config(format!("sampling.hessian = {}: {e}", path.display()))
        };
        let hessian = Hessian::load(path).map_err(|e| named(&e))?;
        if hessian.symbols != self.system.atoms {
            return Err(named(&format!(
                "its atoms {:?} are not system.atoms {:?}",
                hessian.symbols, self.system.atoms
            )));
        }
        let modes = NormalModes::new(&hessian)
            .map_err(|e| named(&e))?
            .at_temperature(self.sampling.temperature)
            .frozen(&self.sampling.frozen)
            .map_err(|e| {
                Error::Config(format!("sampling.frozen = {:?}: {e}", self.sampling.frozen))
            })?;
        let mut widths = Widths::default();
        for (symbol, alpha) in &self.dynamics.widths {
            widths.set(symbol, *alpha);
        }
        let widths = widths
            .per_coordinate(&self.system.atoms)
            .map_err(|e| Error::Config(format!("dynamics.widths: {e}")))?;
        let d = &self.dynamics;
        let curved = spawning::curvature(d.curvature, d.mode)
            .map_err(|e| Error::Config(format!("dynamics.{e}")))?;
        Ok(Start {
            gaussian: modes.sample(self.sampling.seed, index).gaussian(&widths),
            masses: modes.coordinate_masses(),
            curvature: curved.then_some(hessian.matrix),
        })
    }
}

/// How [`run`] begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begin {
    /// From sample `index`'s initial TBF, replacing any checkpoint and
    /// output in its directory.
    Start,
    /// From the checkpoint in its directory (`fb_aims::run::resume`).
    Resume,
}

/// What [`run`] did.
pub struct Ran {
    pub ended: Ended<Converged>,
    /// The checkpoint a resumed run took.
    pub resumed: Option<Resumed>,
    /// The backend, with its counts (`Counted::count`, `Backend::retries`).
    pub backend: Counted<Backend>,
}

/// Sample `index` of `config` over [`Backend`], `system.workers` of them, at
/// `settings` (PySCF's threads among them, shared by the workers; its frame is
/// the file's), into [`Config::run_dir`]: a
/// checkpoint every `output.every` points and at `stop` if given, or where
/// `output.wall`, counted from `began`, or `output.stop_file` stops it. A resumed
/// run is the checkpoint's: its mode, frame, propagator, curvature and other
/// settings, whatever the file now says; `[output]` is the file's.
pub fn run(
    config: &Config,
    index: u64,
    settings: crate::Settings,
    begin: Begin,
    stop: Option<usize>,
    began: Instant,
) -> Result<Ran, Error> {
    let settings = crate::Settings {
        frame: config.frame(),
        threads: config.share(settings.threads, 1)?,
        ..settings
    };
    let backend =
        Backend::start(config.problem(), settings, config.system.workers).map_err(Error::Pyscf)?;
    let mut backend = Counted::new(backend);
    let files = Files {
        dir: config.run_dir(index),
        every: config.output.every,
        stop,
        deadline: deadline(config.output.wall, began)
            .map_err(|e| Error::Config(format!("output.{e}")))?,
        stop_file: config.output.stop_file.clone(),
    };
    let s = run::Settings {
        selection: config.selection(index),
        ..config.settings()
    };
    let states = config.system.states;
    let (ended, resumed) = match begin {
        Begin::Resume => {
            let (ended, resumed) =
                run::resume_overlapping(&mut backend, &files).map_err(Error::Run)?;
            (ended, Some(resumed))
        }
        Begin::Start => {
            let start = config.start(index)?;
            let c = config.dynamics.initial_state;
            let mut basis = run::alone(&mut backend, start.gaussian, c, &start.masses, states, &s)
                .map_err(Error::Run)?
                .with_screen(config.dynamics.screen);
            if let Some(k) = start.curvature {
                basis = basis.with_curvature(k);
            }
            let ended = run::start_overlapping(&mut backend, basis, states, &s, &files);
            (ended.map_err(Error::Run)?, None)
        }
    };
    Ok(Ran {
        ended,
        resumed,
        backend,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example with `keys` in its `[sampling]` table.
    fn sampling(keys: &str) -> Result<Config, Error> {
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let text = std::fs::read_to_string(examples.join("ethylene.toml")).unwrap();
        Config::parse(
            &text.replace("\n[sampling]\n", &format!("\n[sampling]\n{keys}\n")),
            &examples,
        )
    }

    fn refusal<T>(got: Result<T, Error>) -> String {
        match got {
            Err(Error::Config(m)) => m,
            Err(e) => panic!("another error: {e}"),
            Ok(_) => panic!("not refused"),
        }
    }

    /// `sampling.temperature` and `sampling.frozen` (#6216): 0 K and none by
    /// default, each reaching the sample; a temperature that is none is
    /// refused at the parse, a mode past ethylene's 12 at the start, both
    /// naming the key.
    #[test]
    fn a_config_s_temperature_and_frozen_modes_reach_its_sample() {
        let start = |keys: &str| sampling(keys).unwrap().start(3).unwrap().gaussian;
        let c = sampling("").unwrap();
        assert_eq!(c.sampling.temperature, 0.0);
        assert!(c.sampling.frozen.is_empty());
        let hessian = Hessian::load(&c.sampling.hessian).unwrap();
        let modes = NormalModes::new(&hessian).unwrap();
        let ground = start("");
        let sample = modes.sample(5191, 3);
        assert_eq!(
            (&ground.centre, &ground.momentum),
            (&sample.positions, &sample.momenta)
        );
        assert_eq!(start("temperature = 0.0"), ground);

        let warm = start("temperature = 300.0\nfrozen = [0, 11]");
        let sample = modes
            .at_temperature(300.0)
            .frozen(&[0, 11])
            .unwrap()
            .sample(5191, 3);
        assert_eq!(
            (&warm.centre, &warm.momentum),
            (&sample.positions, &sample.momenta)
        );
        assert_ne!(warm, ground);

        for bad in ["-1.0", "nan", "inf"] {
            let m = refusal(sampling(&format!("temperature = {bad}")));
            assert!(m.contains("sampling.temperature = "), "{m}");
        }
        let m = refusal(sampling("frozen = [12]").unwrap().start(0));
        assert!(m.contains("sampling.frozen = [12]"), "{m}");
        assert!(m.contains("no normal mode 12 to freeze: 12 modes"), "{m}");
    }
}
