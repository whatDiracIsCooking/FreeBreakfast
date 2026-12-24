//! Pyrazine's two-state, four-mode linear-vibronic model
//! (`models/pyrazine.toml`, its source there) on the four-dimensional grid,
//! the reference of #6243: the diabatic and adiabatic populations and the
//! autocorrelation function over 120 fs of a vertical excitation from the
//! ground state.
//!
//! `bath grid frozen | adiabatic [--threads n]` runs one start three times, at
//! the base grid, at half its time step and at a third more points an axis,
//! prints how far each refinement moves the curves, writes the curve to
//! `models/pyrazine-grid-<start>.txt` and exits 1 if a population moved by 1e-3
//! or more. `frozen` is the Gaussian times diabatic S2, the literature's start
//! and that of a TBF whose state is frozen at its centre; its curve is the
//! half-step run's. `adiabatic` is the Gaussian on the upper adiabatic state,
//! that of a TBF whose state follows r; it is refined over the first 23 fs, its
//! finer points until the edge refuses them, and its curve is the base run's.
//! Each takes a quarter of an hour or more, so the curves are kept.
//!
//! `bath starts` sets the two curves side by side.
//!
//! `bath samples | swarms [--mode crude|vector|overlap] [--threads n]` runs the
//! engine from the same excitation and sets each row beside both curves:
//! `samples`, one TBF a run from the packet's Wigner distribution, averaged over
//! the runs; `swarms`, the packet expanded over several TBFs
//! (`initial::swarm`), one amplitude vector. Every setting is a constant below.
//! A row whose run is refused says so, with its curve up to there. The
//! `samples` takes further `--elements centres` (the modes other than `Crude`),
//! `--cap n,...` (a row for each), `--rule span|state` (mode `Crude`'s),
//! `--propagator midpoint`, `--samples n` (the first n), `--prune` (after each
//! row the same one under `run::Prune`'s defaults, and what that took from the
//! norm), `--selection energy|decoherence [--epsilon e]` (after each row the same
//! one under that `Selection`, its draws on the sample's stream; both flags give
//! the four rows, and [`paid`]'s table), and `--keep dir`, which
//! writes each finished sample there and reads the ones it finds: a command
//! stopped and given again goes on. After its rows come the counts, and each
//! row beside the first over the samples that finished in both, or a row at each
//! cap beside the others over those that finished at all ([`Compared`]). The
//! populations are the wavefunction's own ([`populations`]), not the engine's
//! shares, so that all modes are read as the grid is.

use std::path::{Path, PathBuf};
use std::process::exit;
use std::time::Instant;

use fb_aims::basis::{Basis, Coupling, Elements, Propagator};
use fb_aims::electronic::{Electronic, Signs, Want};
use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::grid::{Axis, Packet, Wavepacket};
use fb_aims::initial::{self, Placement};
use fb_aims::lvc::{LvcSurrogate, Vectors};
use fb_aims::model::Lvc;
use fb_aims::run::{self, Counted, Prune, Settings, pool};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Direction, Refusal, Spawning};
use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// A grid's bounds, its points and the refined grid's in the same bounds, for
/// v6a, v1, v9a, v10a. The momenta reach as far as the coordinates (about 9 in
/// v6a), so `π/dx` must clear them too.
type Bounds = [(f64, f64, usize, usize); 4];
const FROZEN: Bounds = [
    (-10.5, 10.5, 64, 84),
    (-9.0, 7.5, 36, 48),
    (-8.0, 6.5, 30, 40),
    (-10.0, 10.0, 54, 72),
];
/// The adiabatic start's: the same spacings in a box a quarter wider. Its state
/// jumps behind the intersection seam, 3.2 from the centre, and what the jump
/// throws out puts 1e-7 in the edge of the box above and 3e-10 in this one's.
/// More points hold more of the jump's momenta, whose tail falls only as a power,
/// so the refined grid's edge is over the bar within a few femtoseconds.
const ADIABATIC: Bounds = [
    (-13.125, 13.125, 80, 108),
    (-11.25, 9.75, 46, 62),
    (-10.0, 8.5, 38, 50),
    (-12.5, 12.5, 68, 90),
];
/// How many rows the adiabatic start is refined over, 23 fs, for the cost of its
/// box: the packet is through the intersection by then.
const REFINED_ROWS: usize = 12;
/// The base time step, 0.48 fs; the refined one is half.
const DT: f64 = 20.0;
/// The curves' spacing, 1.94 fs, and their length, 120 fs.
const EVERY: f64 = 80.0;
const ROWS: usize = 62;
/// One atomic unit of time in femtoseconds.
const FS: f64 = 0.024188843265864;
/// The issue's bar on a population under each refinement.
const BAR: f64 = 1e-3;

/// Seeds the samples, the drawn swarm, the backend's signs and the points the
/// populations are read at, each on its own stream.
const SEED: u64 = 6243;
/// The runs of `samples`.
const SAMPLES: u64 = 100;
/// The engine's time step, 0.12 fs; the fastest mode's period is 1089.
const STEP: f64 = 5.0;
/// The eigenvalue of `S` under which a direction is dropped, in every run.
const CUT: f64 = 1e-6;
/// The most TBFs of one run.
const SAMPLE_CAP: usize = 20;
const SWARM_CAP: usize = 60;
/// Points a population is read at: its error is about `0.5 / √n`, 0.004 in a
/// swarm's, and in a sample's far under the samples' spread.
const SAMPLE_POINTS: usize = 1000;
const SWARM_POINTS: usize = 16000;
/// `--epsilon`'s default, #6232's for mode `Crude`.
const EPSILON: f64 = 1e-3;
const MODES: [Coupling; 3] = [Coupling::Crude, Coupling::Vector, Coupling::Overlap];
const UPPER: usize = 1;

/// One time of a curve.
#[derive(Clone, Copy)]
struct Row {
    time: f64,
    /// The population of diabatic S1.
    s1: f64,
    /// The population of the lower adiabatic state.
    lower: f64,
    autocorrelation: Complex64,
}

fn models(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "models", name]
        .iter()
        .collect()
}

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("bath: {what}");
    exit(1)
}

/// The ground state's Gaussian at Q = 0 on the upper state.
fn excited() -> Packet {
    Packet {
        state: UPPER,
        centre: vec![0.0; 4],
        momentum: vec![0.0; 4],
        alpha: vec![0.5; 4],
    }
}

/// The curve to row `rows`, or to the last before the grid's edge refuses it.
fn curve(model: &Lvc, frozen: bool, points: [usize; 4], dt: f64, rows: usize) -> Vec<Row> {
    let bounds = if frozen { FROZEN } else { ADIABATIC };
    let axes: Vec<Axis> = (bounds.iter().zip(points))
        .map(|(&(min, max, ..), n)| Axis { min, max, n })
        .collect();
    let clock = Instant::now();
    let packet = excited();
    let build = if frozen {
        Wavepacket::frozen
    } else {
        Wavepacket::new
    };
    let mut w = build(model, &axes, &packet, dt).unwrap_or_else(|e| fail(e));
    let mut norm = 0.0_f64;
    let mut curve = vec![];
    for i in 0..=rows {
        if let Err(e) = w.run_to(EVERY * i as f64) {
            println!("{points:?} points, dt = {dt}: stopped, {e}");
            break;
        }
        let s = w.observe();
        norm = norm.max((s.norm - 1.0).abs());
        curve.push(Row {
            time: s.time,
            s1: s.diabatic[0],
            lower: s.adiabatic[0],
            autocorrelation: w.autocorrelation(),
        });
    }
    println!(
        "{points:?} points, dt = {dt}: {:.0} s, |norm - 1| <= {norm:.1e}",
        clock.elapsed().as_secs_f64()
    );
    curve
}

/// The largest difference of two curves in S1, in the lower state and in the
/// autocorrelation function.
fn apart(a: &[Row], b: &[Row]) -> [f64; 3] {
    let mut out = [0.0_f64; 3];
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.time, b.time);
        let d = [
            (a.s1 - b.s1).abs(),
            (a.lower - b.lower).abs(),
            (a.autocorrelation - b.autocorrelation).norm(),
        ];
        out = std::array::from_fn(|k| out[k].max(d[k]));
    }
    out
}

fn grid(start: &str) {
    let model = Lvc::read(&models("pyrazine.toml")).unwrap_or_else(|e| fail(e));
    let frozen = start == "frozen";
    let (bounds, rows) = if frozen {
        (FROZEN, ROWS)
    } else {
        (ADIABATIC, REFINED_ROWS)
    };
    let points = bounds.map(|a| a.2);
    let base = curve(&model, frozen, points, DT, ROWS);
    let half = curve(&model, frozen, points, 0.5 * DT, rows);
    let finer = curve(&model, frozen, bounds.map(|a| a.3), DT, rows);
    println!("largest change               S1        lower     |C(t)|    over");
    let mut ok = base.len() == ROWS + 1;
    for (name, other) in [("half the time step", &half), ("finer points", &finer)] {
        let [s1, lower, c] = apart(&base, other);
        let end = other.last().map_or(0.0, |r| r.time * FS);
        println!("  {name:<26} {s1:.1e}   {lower:.1e}   {c:.1e}   {end:.1} fs");
        ok &= s1.max(lower) < BAR && (!frozen || other.len() == ROWS + 1);
    }
    // The finest run that spans the 120 fs.
    let (kept, dt) = if frozen {
        (&half, 0.5 * DT)
    } else {
        (&base, DT)
    };
    let mut text = format!(
        "# models/pyrazine.toml on the grid, {start} start: bath grid {start}\n\
         # {points:?} points, dt = {dt}; atomic units\n\
         # t  S1 (diabatic)  lower (adiabatic)  Re C  Im C, C = <psi(0)|psi(t)>\n"
    );
    for r in kept {
        let c = r.autocorrelation;
        text += &format!(
            "{} {:.6} {:.6} {:.6} {:.6}\n",
            r.time, r.s1, r.lower, c.re, c.im
        );
    }
    let path = models(&format!("pyrazine-grid-{start}.txt"));
    std::fs::write(&path, text).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    if !ok {
        fail(format!(
            "a population moved by {BAR} or more, or a run stopped"
        ));
    }
}

/// The curve `bath grid <start>` wrote.
fn kept(start: &str) -> Vec<Row> {
    let path = models(&format!("pyrazine-grid-{start}.txt"));
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let x: Vec<f64> = l.split(' ').map_while(|x| x.parse().ok()).collect();
            match x[..] {
                [time, s1, lower, re, im] => Row {
                    time,
                    s1,
                    lower,
                    autocorrelation: Complex64::new(re, im),
                },
                _ => fail(format!("{}: bad line {l:?}", path.display())),
            }
        })
        .collect()
}

fn starts() {
    let (frozen, adiabatic) = (kept("frozen"), kept("adiabatic"));
    println!("              S1 (diabatic)       lower (adiabatic)   |C(t)|");
    println!("  t (fs)      frozen  adiabatic   frozen  adiabatic   frozen  adiabatic");
    for (f, a) in frozen.iter().zip(&adiabatic).step_by(5) {
        println!(
            "  {:>6.1}      {:.4}  {:.4}      {:.4}  {:.4}      {:.4}  {:.4}",
            f.time * FS,
            f.s1,
            a.s1,
            f.lower,
            a.lower,
            f.autocorrelation.norm(),
            a.autocorrelation.norm()
        );
    }
    let [s1, lower, c] = apart(&frozen, &adiabatic);
    println!("largest difference: S1 {s1:.4}, lower {lower:.4}, C {c:.4}");
}

fn usage() -> ! {
    eprintln!(
        "usage: bath grid frozen | adiabatic [--threads n]\n       bath starts\n       \
         bath samples | swarms [--mode crude|vector|overlap] [--threads n]\n       \
         samples also: [--elements centroid|centres] [--cap n,...] [--rule span|state]\n       \
         [--propagator orthonormal|midpoint] [--samples n] [--prune] [--keep dir]\n       \
         [--selection energy|decoherence [--epsilon e]]"
    );
    exit(2)
}

/// How one row of the engine's tables is run.
#[derive(Clone, Copy)]
struct Case {
    mode: Coupling,
    /// The swarm; `None`, the average over samples.
    swarm: Option<(Placement, usize)>,
    /// Whether mode `Crude`'s elements have the model's curvature.
    curved: bool,
    /// Mode `Crude`'s refusal rule ([`Spawning::span`]).
    span: bool,
    dt: f64,
    /// The pair elements; mode `Crude` has its own whatever this says.
    elements: Elements,
    cap: usize,
    propagator: Propagator,
    /// Whether dead TBFs are removed, by [`Prune::default`].
    prune: bool,
    /// The selection, on stream 0: a sample's own is its index's.
    selection: Option<Selection>,
    /// The runs averaged; a swarm's is one.
    samples: u64,
}

impl Case {
    fn name(&self) -> String {
        let start = match self.swarm {
            None => format!("{} samples", self.samples),
            Some((Placement::Lattice { .. }, n)) => format!("lattice {n}"),
            Some((Placement::Wigner { .. }, n)) => format!("Wigner {n}"),
        };
        let crude = self.mode == Coupling::Crude;
        let rule = match (crude, self.span) {
            (true, true) => ", span",
            (true, false) => ", own state",
            _ => "",
        };
        let plain = if crude && !self.curved { ", no K" } else { "" };
        let step = if self.dt == STEP {
            String::new()
        } else {
            format!(", dt = {}", self.dt)
        };
        format!(
            "`{:?}`, {start}{rule}{plain}{step}{}",
            self.mode,
            self.chosen()
        )
    }

    /// What of the case is not the table's own setting.
    fn chosen(&self) -> String {
        let mut out = String::new();
        if self.elements == Elements::Centres && self.mode != Coupling::Crude {
            out += ", centres";
        }
        if self.swarm.is_none() && self.cap != SAMPLE_CAP {
            out += &format!(", cap {}", self.cap);
        }
        if self.propagator == Propagator::Midpoint {
            out += ", midpoint";
        }
        match self.selection {
            Some(Selection::Energy { epsilon, .. }) => out += &format!(", energy {epsilon:e}"),
            Some(Selection::Decoherence { epsilon, .. }) => {
                out += &format!(", decoherence {epsilon:e}");
            }
            None => {}
        }
        if self.prune {
            out += ", pruned";
        }
        out
    }

    /// A sample's file in `--keep`'s directory: every setting that is not a
    /// constant of this file, so a change of a constant wants a new directory.
    fn file(&self, index: u64) -> String {
        let rule = match (self.mode, self.span) {
            (Coupling::Crude, true) => "-span",
            (Coupling::Crude, false) => "-state",
            _ => "",
        };
        let chosen = self.chosen().replace(", ", "-").replace(' ', "");
        format!("{:?}{rule}{chosen}-{index}.txt", self.mode).to_lowercase()
    }

    fn settings(&self) -> Settings {
        Settings {
            mode: self.mode,
            spawning: Spawning {
                cap: self.cap,
                span: self.span,
                ..Spawning::new(Direction::Coupling)
            },
            dt: self.dt,
            time: EVERY * ROWS as f64,
            elements: match self.mode {
                Coupling::Crude => Elements::Centroid,
                _ => self.elements,
            },
            substeps: 1,
            refine: None,
            selection: self.selection,
            propagator: self.propagator,
            prune: self.prune.then(Prune::default),
            flip: Default::default(),
        }
    }
}

/// Component a of state K in TBF t's own convention, for every a.
fn vector(carried: &Vectors, signs: &[f64], state: usize) -> [f64; 2] {
    [0, 1].map(|a| signs[state] * carried.0[2 * a + state])
}

/// The shares of diabatic S1 and of the lower adiabatic state in the
/// wavefunction of `basis`, from its components at `points` points drawn from
/// `Σ_j |c_j|² |χ_j|²`, each weighted by the density it was drawn from.
///
/// In mode `Crude` a TBF holds its own centre's state. In the others the state
/// follows r and the TBFs of a state are added as one function of r; the
/// relative sign of the two states at r, which only S1 reads, is that of the TBF
/// largest there, since about the intersection no convention is single-valued.
fn populations(
    model: &mut LvcSurrogate,
    basis: &Basis<Vectors>,
    points: usize,
    rng: &mut ChaCha8Rng,
) -> [f64; 2] {
    let (tbfs, c) = (basis.tbfs(), basis.amplitudes());
    let total: f64 = c.iter().map(|c| c.norm_sqr()).sum();
    let mut normal = || {
        let (u, v) = (1.0 - rng.random::<f64>(), rng.random::<f64>());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let (mut j, mut below) = (0, c[0].norm_sqr());
    let (mut s1, mut lower, mut all) = (0.0, 0.0, 0.0);
    for point in 0..points {
        // The TBFs in proportion to their weights, evenly.
        while (point as f64 + 0.5) / points as f64 * total > below && j + 1 < c.len() {
            j += 1;
            below += c[j].norm_sqr();
        }
        let g = tbfs[j].gaussian();
        let r: Vec<f64> = (g.centre.iter().zip(&g.width))
            .map(|(x, a)| x + normal() / (2.0 * a.sqrt()))
            .collect();
        let values: Vec<Complex64> = (tbfs.iter().zip(c))
            .map(|(t, c)| c * t.gaussian().value(&r))
            .collect();
        let drawn: f64 = values.iter().map(|v| v.norm_sqr()).sum();
        let here = model
            .evaluate(&r, &Want::default(), None)
            .unwrap_or_else(|e| fail(e))
            .1;
        let largest = (0..tbfs.len())
            .max_by(|&a, &b| values[a].norm_sqr().total_cmp(&values[b].norm_sqr()))
            .expect("a basis has a TBF");
        let states = [0, 1].map(|k| {
            let v = vector(&here, &[1.0; 2], k);
            let own = vector(tbfs[largest].carried(), tbfs[largest].signs(), k);
            let sign = (v[0] * own[0] + v[1] * own[1]).signum();
            v.map(|x| sign * x)
        });
        let mut diabatic = [Complex64::new(0.0, 0.0); 2];
        for (t, value) in tbfs.iter().zip(&values) {
            let v = match basis.mode() {
                Coupling::Crude => vector(t.carried(), t.signs(), t.state()),
                _ => states[t.state()],
            };
            (diabatic.iter_mut().zip(v)).for_each(|(d, v)| *d += value * v);
        }
        let on_lower = diabatic[0] * states[0][0] + diabatic[1] * states[0][1];
        s1 += diabatic[0].norm_sqr() / drawn;
        lower += on_lower.norm_sqr() / drawn;
        all += (diabatic[0].norm_sqr() + diabatic[1].norm_sqr()) / drawn;
    }
    [s1 / all, lower / all]
}

/// `⟨ψ_0|Ψ⟩` over `Ψ`'s norm: `ψ_0` is the packet on diabatic S2 in mode `Crude`
/// and on the upper adiabatic state in the others, each its reference's own.
fn overlap(packet: &Gaussian, basis: &Basis<Vectors>) -> Complex64 {
    let sum: Complex64 = (basis.tbfs().iter().zip(basis.amplitudes()))
        .map(|(t, c)| {
            let electronic = match basis.mode() {
                Coupling::Crude => vector(t.carried(), t.signs(), t.state())[1],
                _ => f64::from(t.state() == UPPER),
            };
            c * Pair::new(packet, t.gaussian()).overlap() * electronic
        })
        .sum();
    sum / basis.norm().sqrt()
}

/// One run of the engine.
struct Ran {
    curve: Vec<Row>,
    tbfs: usize,
    capped: bool,
    /// The children made, the first ones refused by an overlap over the cap,
    /// the repeated ones refused so.
    children: [usize; 3],
    smallest: f64,
    /// The norm at the start and what was projected out of it.
    norm: [f64; 2],
    /// The evaluations and the overlaps of two carried points.
    calls: [usize; 2],
    /// The TBFs removed and what the norm fell by with them; `None` in a row
    /// that removes none.
    pruned: Option<(usize, f64)>,
    /// The selections that drew; `None` in a row with no selection.
    draws: Option<usize>,
    refused: Option<String>,
}

impl Ran {
    /// The run as lines: its record, what refused it, its curve.
    fn text(&self) -> String {
        let [made, near, over] = self.children;
        let pruned = (self.pruned).map_or(String::new(), |(n, p)| format!(" {n} {p:e}"));
        let draws = self.draws.map_or(String::new(), |n| format!(" {n}"));
        let mut out = format!(
            "{} {} {made} {near} {over} {:e} {:e} {:e} {} {}{pruned}{draws}\n{}\n",
            self.tbfs,
            u8::from(self.capped),
            self.smallest,
            self.norm[0],
            self.norm[1],
            self.calls[0],
            self.calls[1],
            self.refused.as_deref().unwrap_or("-").replace('\n', " ")
        );
        for r in &self.curve {
            let c = r.autocorrelation;
            out += &format!(
                "{:e} {:e} {:e} {:e} {:e}\n",
                r.time, r.s1, r.lower, c.re, c.im
            );
        }
        out
    }

    /// [`Ran::text`]'s run, `None` if `text` is none.
    fn read(text: &str) -> Option<Ran> {
        let mut lines = text.lines();
        let record: Vec<&str> = lines.next()?.split(' ').collect();
        let &[
            tbfs,
            capped,
            made,
            near,
            over,
            smallest,
            start,
            lost,
            evaluations,
            overlaps,
            ref last @ ..,
        ] = &record[..]
        else {
            return None;
        };
        let count = |x: &str| x.parse::<usize>().ok();
        let float = |x: &str| x.parse::<f64>().ok();
        let (pruned, draws) = match *last {
            [] => (None, None),
            [d] => (None, Some(d)),
            [n, p] => (Some((n, p)), None),
            [n, p, d] => (Some((n, p)), Some(d)),
            _ => return None,
        };
        let pruned = match pruned {
            Some((n, p)) => Some((count(n)?, float(p)?)),
            None => None,
        };
        let draws = match draws {
            Some(d) => Some(count(d)?),
            None => None,
        };
        let refused = lines.next()?;
        let curve = lines
            .map(|l| {
                let x: Option<Vec<f64>> = l.split(' ').map(float).collect();
                match x?[..] {
                    [time, s1, lower, re, im] => Some(Row {
                        time,
                        s1,
                        lower,
                        autocorrelation: Complex64::new(re, im),
                    }),
                    _ => None,
                }
            })
            .collect::<Option<_>>()?;
        Some(Ran {
            curve,
            tbfs: count(tbfs)?,
            capped: count(capped)? == 1,
            children: [count(made)?, count(near)?, count(over)?],
            smallest: float(smallest)?,
            norm: [float(start)?, float(lost)?],
            calls: [count(evaluations)?, count(overlaps)?],
            pruned,
            draws,
            refused: (refused != "-").then(|| refused.to_owned()),
        })
    }
}

/// [`ran`], or the run `keep` holds of it; a run made is written there whole or
/// not at all.
fn kept_or_ran(model: &Lvc, case: &Case, index: u64, keep: Option<&Path>) -> Ran {
    let Some(dir) = keep.filter(|_| case.swarm.is_none()) else {
        return ran(model, case, index);
    };
    let path = dir.join(case.file(index));
    if let Ok(text) = std::fs::read_to_string(&path) {
        return Ran::read(&text).unwrap_or_else(|| fail(format!("{}: no run", path.display())));
    }
    let out = ran(model, case, index);
    let half = path.with_extension("half");
    std::fs::write(&half, out.text())
        .and_then(|()| std::fs::rename(&half, &path))
        .unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    out
}

/// Two rows over the same samples, one population: each one's error to its own
/// reference and how far they are apart.
struct Compared {
    /// The root mean square over the times of the mean curve less the grid's.
    error: [f64; 2],
    /// Its jackknife standard error over the samples.
    spread: [f64; 2],
    /// The jackknife standard error of the second error less the first, sample
    /// by sample.
    paired: f64,
    /// The root mean square over the times of the second mean curve less the
    /// first, and of the standard error of that mean difference.
    change: [f64; 2],
}

/// The standard error of a statistic from its leave-one-out values.
fn jackknife(left: &[f64]) -> f64 {
    let n = left.len() as f64;
    let m = left.iter().sum::<f64>() / n;
    ((n - 1.0) / n * left.iter().map(|x| (x - m).powi(2)).sum::<f64>()).sqrt()
}

fn rms(x: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = x.len() as f64;
    (x.map(|x| x * x).sum::<f64>() / n).sqrt()
}

/// `curves[k][sample][time]` against `reference[k][time]`, two samples or more.
fn compare(curves: [&[Vec<f64>]; 2], reference: [&[f64]; 2]) -> Compared {
    let n = curves[0].len();
    let sums = curves.map(|c| -> Vec<f64> {
        (0..reference[0].len())
            .map(|t| c.iter().map(|x| x[t]).sum())
            .collect()
    });
    let error = |k: usize, left: Option<usize>| {
        let m = (n - usize::from(left.is_some())) as f64;
        rms((0..sums[k].len()).map(|t| {
            let out = left.map_or(0.0, |i| curves[k][i][t]);
            (sums[k][t] - out) / m - reference[k][t]
        }))
    };
    let left = [0, 1].map(|k| (0..n).map(|i| error(k, Some(i))).collect::<Vec<_>>());
    let paired: Vec<f64> = left[0].iter().zip(&left[1]).map(|(a, b)| b - a).collect();
    let moved = |t: usize| {
        let d = |i: usize| curves[1][i][t] - curves[0][i][t];
        let m = (0..n).map(d).sum::<f64>() / n as f64;
        let v = (0..n).map(|i| (d(i) - m).powi(2)).sum::<f64>();
        [m, (v / (n * (n - 1)) as f64).sqrt()]
    };
    let times = 0..sums[0].len();
    Compared {
        error: [error(0, None), error(1, None)],
        spread: [jackknife(&left[0]), jackknife(&left[1])],
        paired: jackknife(&paired),
        change: [0, 1].map(|k| rms(times.clone().map(|t| moved(t)[k]))),
    }
}

/// `samples`' counts a run, then its rows compared ([`Compared`]): at several
/// caps every two of them over the samples that finished at all, else each beside
/// the first over those that finished in both.
fn compared(cases: &[Case], ran: &[Vec<Ran>], references: &[Vec<Row>; 2]) {
    println!("\n| run | finished | at the cap | TBFs, mean | evaluations | overlaps |");
    println!("|---|---|---|---|---|---|");
    for (case, runs) in cases.iter().zip(ran) {
        let whole: Vec<&Ran> = runs.iter().filter(|r| r.refused.is_none()).collect();
        let mean = |f: &dyn Fn(&Ran) -> usize| {
            whole.iter().map(|r| f(r)).sum::<usize>() as f64 / whole.len() as f64
        };
        println!(
            "| {} | {} | {} | {:.1} | {:.0} | {:.0} |",
            case.name(),
            whole.len(),
            whole.iter().filter(|r| r.capped).count(),
            mean(&|r| r.tbfs),
            mean(&|r| r.calls[0]),
            mean(&|r| r.calls[1])
        );
    }
    if cases.iter().any(|c| c.prune) {
        println!("\n| run | TBFs pruned, mean | norm pruned, mean | largest |\n|---|---|---|---|");
        for (case, runs) in cases.iter().zip(ran).filter(|(c, _)| c.prune) {
            let of: Vec<(usize, f64)> = (runs.iter())
                .filter(|r| r.refused.is_none())
                .filter_map(|r| r.pruned)
                .collect();
            let n = of.len() as f64;
            println!(
                "| {} | {:.1} | {:.1e} | {:.1e} |",
                case.name(),
                of.iter().map(|x| x.0).sum::<usize>() as f64 / n,
                of.iter().map(|x| x.1).sum::<f64>() / n,
                of.iter().map(|x| x.1).fold(0.0, f64::max)
            );
        }
    }
    if cases.iter().any(|c| c.selection.is_some()) {
        worth(cases, ran);
    }
    let caps = cases.iter().any(|c| c.cap != cases[0].cap);
    let pairs: Vec<(usize, usize)> = (0..cases.len())
        .flat_map(|b| (0..b).map(move |a| (a, b)))
        .filter(|&(a, _)| caps || a == 0)
        .collect();
    println!(
        "\n| a | b | samples | population | error of a | error of b | b less a | errors combined | \
         paired | change | its error |"
    );
    println!("|{}", "---|".repeat(11));
    for (a, b) in pairs {
        let finished = |k: usize, i: usize| ran[k].get(i).is_some_and(|r| r.refused.is_none());
        let common: Vec<usize> = (0..ran[a].len().min(ran[b].len()))
            .filter(|&i| match caps {
                true => (0..cases.len()).all(|k| finished(k, i)),
                false => finished(a, i) && finished(b, i),
            })
            .collect();
        if common.len() < 2 {
            continue;
        }
        type Of = fn(&Row) -> f64;
        let populations: [(&str, Of); 2] = [("S1", |r| r.s1), ("lower", |r| r.lower)];
        for (name, of) in populations {
            let curves = [a, b].map(|k| -> Vec<Vec<f64>> {
                (common.iter())
                    .map(|&i| ran[k][i].curve.iter().map(of).collect())
                    .collect()
            });
            let own = [a, b].map(|k| -> Vec<f64> {
                let start = usize::from(cases[k].mode != Coupling::Crude);
                references[start].iter().map(of).collect()
            });
            let c = compare([&curves[0], &curves[1]], [&own[0], &own[1]]);
            println!(
                "| {} | {} | {} | {name} | {:.4} ± {:.4} | {:.4} ± {:.4} | {:+.4} | {:.4} | {:.4} | {:.4} | {:.4} |",
                cases[a].name(),
                cases[b].name(),
                common.len(),
                c.error[0],
                c.spread[0],
                c.error[1],
                c.spread[1],
                c.error[1] - c.error[0],
                c.spread[0].hypot(c.spread[1]),
                c.paired,
                c.change[0],
                c.change[1]
            );
        }
    }
}

/// The selections' draws, and what each row is worth beside the first ([`paid`])
/// over the samples that finished in both.
fn worth(cases: &[Case], ran: &[Vec<Ran>]) {
    println!(
        "\n| run | draws, mean | samples that drew | TBFs at the readout | samples | \
         evaluations | overlaps | S1: variance | product | lower: variance | product |"
    );
    println!("|{}", "---|".repeat(11));
    for (case, runs) in cases.iter().zip(ran).skip(1) {
        let both: Vec<(&Ran, &Ran)> = (ran[0].iter().zip(runs))
            .filter(|(a, b)| a.refused.is_none() && b.refused.is_none())
            .collect();
        if both.len() < 2 {
            continue;
        }
        let of = |f: fn(&Row) -> f64| {
            let row = |r: &Ran| (r.calls[0], r.curve.iter().map(f).collect::<Vec<_>>());
            let (a, b): (Vec<_>, Vec<_>) = both.iter().map(|(a, b)| (row(a), row(b))).unzip();
            paid(&a, &b)
        };
        let (s1, lower) = (of(|r| r.s1), of(|r| r.lower));
        let draws = || both.iter().filter_map(|(_, b)| b.draws);
        let overlaps = |k: usize| -> f64 {
            let of = both.iter().map(|&(a, b)| [a, b][k].calls[1]);
            of.sum::<usize>() as f64
        };
        println!(
            "| {} | {:.2} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} ± {:.3} | {:.3} | {:.3} ± {:.3} |",
            case.name(),
            draws().sum::<usize>() as f64 / both.len() as f64,
            draws().filter(|&n| n > 0).count(),
            range(both.iter().map(|(_, b)| b.tbfs)),
            both.len(),
            s1.evaluations,
            overlaps(1) / overlaps(0),
            s1.variance,
            s1.product[0],
            s1.product[1],
            lower.variance,
            lower.product[0],
            lower.product[1]
        );
    }
}

/// What a lever is worth, `b` beside `a` over the same samples.
struct Paid {
    /// `b`'s evaluations over `a`'s.
    evaluations: f64,
    /// The samples `b` needs for `a`'s standard error over `a`'s: the ratio of
    /// the variances over the samples, each summed over the times.
    variance: f64,
    /// Their product, under 1 where the lever pays, and its jackknife standard error.
    product: [f64; 2],
}

/// [`Paid`] from each row's `(evaluations, curve)` a sample, two samples or more.
fn paid(a: &[(usize, Vec<f64>)], b: &[(usize, Vec<f64>)]) -> Paid {
    let ratios = |left: Option<usize>| {
        let of = |rows: &[(usize, Vec<f64>)]| {
            let used: Vec<_> = (rows.iter().enumerate())
                .filter(|(i, _)| Some(*i) != left)
                .map(|(_, r)| r)
                .collect();
            let n = used.len() as f64;
            let variance: f64 = (0..used[0].1.len())
                .map(|t| {
                    let m = used.iter().map(|r| r.1[t]).sum::<f64>() / n;
                    used.iter().map(|r| (r.1[t] - m).powi(2)).sum::<f64>()
                })
                .sum();
            [used.iter().map(|r| r.0).sum::<usize>() as f64, variance]
        };
        let (a, b) = (of(a), of(b));
        [b[0] / a[0], b[1] / a[1]]
    };
    let [evaluations, variance] = ratios(None);
    let left: Vec<f64> = (0..a.len())
        .map(|i| ratios(Some(i)).iter().product())
        .collect();
    Paid {
        evaluations,
        variance,
        product: [evaluations * variance, jackknife(&left)],
    }
}

/// `case`'s run, a sample's its `index`-th.
fn ran(model: &Lvc, case: &Case, index: u64) -> Ran {
    let settings = Settings {
        selection: case.selection.map(|rule| rule.on(index)),
        ..case.settings()
    };
    let p = excited();
    let packet = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
    let mut backend = Counted::new(LvcSurrogate::new(
        model.clone(),
        Signs::Seeded(SEED + index),
    ));
    let masses = model.masses();
    let start = match case.swarm {
        None => {
            let mut rng = ChaCha8Rng::seed_from_u64(SEED);
            rng.set_stream(index);
            let g = run::wigner(&mut rng, &p);
            run::alone(&mut backend, g, UPPER, masses, 2, &settings)
        }
        Some((placement, n)) => {
            let members = placement.members(&packet, n);
            let swarm = initial::swarm(&packet, members, CUT, 0.0).unwrap_or_else(|e| fail(e));
            run::swarm(&mut backend, &swarm, UPPER, masses, 2, &settings)
        }
    };
    let mut out = Ran {
        curve: vec![],
        tbfs: 0,
        capped: false,
        children: [0; 3],
        smallest: f64::NAN,
        norm: [0.0; 2],
        calls: [0; 2],
        pruned: None,
        draws: None,
        refused: None,
    };
    let mut basis = match start {
        Ok(basis) => basis,
        Err(e) => {
            out.refused = Some(e.to_string());
            return out;
        }
    };
    if case.mode == Coupling::Crude && case.curved {
        basis = basis.with_curvature(model.k().to_vec());
    }
    let points = case.swarm.map_or(SAMPLE_POINTS, |_| SWARM_POINTS);
    let mut reader = LvcSurrogate::new(model.clone(), Signs::Off);
    // The first TBF's state against S2: the backend's sign, not the packet's.
    let sign = match case.mode {
        Coupling::Crude => {
            let t = &basis.tbfs()[0];
            vector(t.carried(), t.signs(), UPPER)[1].signum()
        }
        _ => 1.0,
    };
    let every = (EVERY / case.dt).round() as usize;
    let curve = &mut out.curve;
    let mut seen = |time: f64, basis: &Basis<Vectors>| {
        let row = (time / EVERY).round() as usize;
        curve.truncate(row);
        let mut rng = ChaCha8Rng::seed_from_u64(SEED);
        rng.set_stream(1 << 32 | index << 8 | row as u64);
        let [s1, lower] = populations(&mut reader, basis, points, &mut rng);
        curve.push(Row {
            time,
            s1,
            lower,
            autocorrelation: sign * overlap(&packet, basis),
        });
        if row == 0 {
            out.norm[0] = basis.norm();
        }
        out.tbfs = basis.tbfs().len();
    };
    match run::run_watched(&mut backend, basis, 2, &settings, every, &mut seen) {
        Ok(o) => {
            out.capped = (o.refusals.iter()).any(|(_, r)| matches!(r, Refusal::Capped(_)));
            let near = (o.refusals.iter()).filter(|(_, r)| matches!(r, Refusal::Overlapped(_)));
            out.children = [o.spawns.len(), near.count(), o.overlapped];
            out.smallest = o.basis.record().smallest_eigenvalue;
            let removed = o.removals.iter().map(|r| r.dropped.len()).sum();
            out.pruned = case.prune.then_some((removed, o.pruned));
            out.draws = case.selection.map(|_| o.selections.len());
            out.norm[1] = o.projected.iter().fold(0.0, |sum, (_, p)| sum + p.norm);
        }
        Err(e) => {
            // A rebuild that was refused leaves rows past where it stopped.
            if let run::Error::Basis { time, .. } = &e {
                out.curve.retain(|r| r.time <= *time);
            }
            out.refused = Some(e.to_string());
        }
    }
    out.calls = [backend.count.total, backend.count.overlaps];
    out
}

/// `n` as `min-max`, or alone.
fn range(n: impl Iterator<Item = usize> + Clone) -> String {
    let (a, b) = (n.clone().min().unwrap_or(0), n.max().unwrap_or(0));
    if a == b {
        a.to_string()
    } else {
        format!("{a}-{b}")
    }
}

/// The rows of `cases`: what each run left and how far it is from both curves,
/// then the curves themselves at every tenth time.
fn engine(cases: &[Case], keep: Option<&Path>) {
    let model = Lvc::read(&models("pyrazine.toml")).unwrap_or_else(|e| fail(e));
    let references = [("frozen", kept("frozen")), ("adiabatic", kept("adiabatic"))];
    println!(
        "| run | against | S1: rms | largest | lower: rms | largest | \\|C\\|: rms | largest | \
         C: largest | TBFs | capped | made | refused first | repeated | smallest S | norm at the start | projected | ran |"
    );
    println!("|{}", "---|".repeat(18));
    let mut curves = vec![];
    let ran: Vec<Vec<Ran>> = (cases.par_iter())
        .map(|case| {
            let clock = Instant::now();
            let one = |index| kept_or_ran(&model, case, index, keep);
            let runs = (0..case.samples).into_par_iter().map(one).collect();
            let s = clock.elapsed().as_secs_f64();
            eprintln!("{}: {s:.0} s", case.name());
            runs
        })
        .collect();
    for (case, runs) in cases.iter().zip(&ran) {
        // The runs that reached the readout; if none did, a lone run's curve.
        let whole: Vec<&Ran> = runs.iter().filter(|r| r.refused.is_none()).collect();
        let used = if whole.is_empty() && runs.len() == 1 {
            runs.iter().collect()
        } else {
            whole
        };
        let rows = used.iter().map(|r| r.curve.len()).min().unwrap_or(0);
        let mean = |i: usize, f: fn(&Row) -> f64| -> [f64; 2] {
            let n = used.len() as f64;
            let x: Vec<f64> = used.iter().map(|r| f(&r.curve[i])).collect();
            let m = x.iter().sum::<f64>() / n;
            let v = x.iter().map(|x| (x - m).powi(2)).sum::<f64>();
            [m, (v / (n * (n - 1.0).max(1.0))).sqrt()]
        };
        let curve: Vec<[[f64; 2]; 2]> = (0..rows)
            .map(|i| [mean(i, |r| r.s1), mean(i, |r| r.lower)])
            .collect();
        let coherent = case.swarm.is_some();
        for (name, reference) in &references {
            let of = |d: &dyn Fn(usize) -> f64| -> String {
                let d: Vec<f64> = (0..rows).map(d).collect();
                let rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt();
                let largest = d.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
                format!("{rms:.4} | {largest:.4}")
            };
            let c = |i: usize| used[0].curve[i].autocorrelation;
            let (magnitude, complex) = if coherent && rows > 0 {
                let d = (0..rows).map(|i| (c(i) - reference[i].autocorrelation).norm());
                (
                    of(&|i| c(i).norm() - reference[i].autocorrelation.norm()),
                    format!("{:.4}", d.fold(0.0, f64::max)),
                )
            } else {
                ("- | -".into(), "-".into())
            };
            // A lone refused run leaves no outcome to count in.
            let reached = used.iter().all(|r| r.refused.is_none());
            let left = |x: String| if reached { x } else { "-".into() };
            let children = |k: usize| {
                let n: usize = used.iter().map(|r| r.children[k]).sum();
                left(n.to_string())
            };
            let ran = match (&runs[..], used.len()) {
                ([one], _) => one.refused.clone().unwrap_or("120 fs".into()),
                (all, n) => format!("{n} of {} to 120 fs", all.len()),
            };
            println!(
                "| {} | {name} | {} | {} | {magnitude} | {complex} | {} | {} | {} | {} | {} | {} | {} | {} | {ran} |",
                case.name(),
                of(&|i| curve[i][0][0] - reference[i].s1),
                of(&|i| curve[i][1][0] - reference[i].lower),
                range(used.iter().map(|r| r.tbfs)),
                left(used.iter().filter(|r| r.capped).count().to_string()),
                children(0),
                children(1),
                children(2),
                left(format!(
                    "{:.1e}",
                    used.iter().map(|r| r.smallest).fold(f64::NAN, f64::min)
                )),
                match runs.len() {
                    1 => format!("{:.4}", runs[0].norm[0]),
                    _ => "1".into(),
                },
                left(format!(
                    "{:.1e}",
                    used.iter().map(|r| r.norm[1]).fold(0.0, f64::max)
                )),
            );
        }
        for r in runs.iter().filter(|r| r.refused.is_some()) {
            let end = r.curve.last().map_or(0.0, |r| r.time * FS);
            let why = r.refused.as_deref().unwrap_or("");
            eprintln!("{}: refused after {end:.1} fs: {why}", case.name());
        }
        curves.push((case.name(), coherent, curve, runs));
    }
    println!("\n| run | t (fs) | S1 | lower | \\|C\\| |\n|---|---|---|---|---|");
    for i in (0..=ROWS).step_by(10) {
        let t = EVERY * i as f64 * FS;
        for (name, r) in &references {
            let (s1, lower, c) = (r[i].s1, r[i].lower, r[i].autocorrelation.norm());
            println!("| grid, {name} | {t:.1} | {s1:.4} | {lower:.4} | {c:.4} |");
        }
        for (name, coherent, curve, runs) in &curves {
            let Some([s1, lower]) = curve.get(i) else {
                println!("| {name} | {t:.1} | - | - | - |");
                continue;
            };
            if *coherent {
                let c = runs[0].curve[i].autocorrelation.norm();
                println!(
                    "| {name} | {t:.1} | {:.4} | {:.4} | {c:.4} |",
                    s1[0], lower[0]
                );
            } else {
                let show = |x: &[f64; 2]| format!("{:.4} ± {:.4}", x[0], x[1]);
                println!("| {name} | {t:.1} | {} | {} | - |", show(s1), show(lower));
            }
        }
    }
    if cases[0].swarm.is_none() {
        let [(_, frozen), (_, adiabatic)] = references;
        compared(cases, &ran, &[frozen, adiabatic]);
    }
}

/// The modes' rows of one start, mode `Crude`'s under both refusal rules.
fn each(swarm: Option<(Placement, usize)>) -> Vec<Case> {
    let case = |mode, span| Case {
        mode,
        swarm,
        curved: true,
        span,
        dt: STEP,
        elements: Elements::Centroid,
        cap: swarm.map_or(SAMPLE_CAP, |_| SWARM_CAP),
        propagator: Propagator::Orthonormal { cut: CUT },
        prune: false,
        selection: None,
        samples: swarm.map_or(SAMPLES, |_| 1),
    };
    let crude = [true, false].map(|span| case(Coupling::Crude, span));
    let others = [Coupling::Vector, Coupling::Overlap].map(|mode| case(mode, true));
    crude.into_iter().chain(others).collect()
}

/// `swarms`' cases: sets drawn at half the packet's spread, of 9 and of 33, the
/// first holding the start of the second; the smaller in mode `Crude` without
/// the curvature and at half the step; and lattices about the packet, of 1, 17
/// and 33. The model is symmetric in v10a, which alone couples the states, so a
/// lattice's TBFs at rest at 0 in it meet the intersection head on, one state's
/// overlap along a step is 0, and the run is refused.
fn swarms() -> Vec<Case> {
    let lattice = Placement::Lattice { spacing: 1.0 };
    let drawn = Placement::Wigner {
        seed: SEED,
        index: 1 << 40,
        scale: 0.5,
    };
    let sets = [
        (drawn, 9),
        (drawn, 33),
        (lattice, 1),
        (lattice, 17),
        (lattice, 33),
    ];
    let mut out: Vec<Case> = (sets.into_iter()).flat_map(|set| each(Some(set))).collect();
    let smaller = out[0];
    out.push(Case {
        curved: false,
        ..smaller
    });
    out.push(Case {
        dt: 0.5 * STEP,
        ..smaller
    });
    out
}

/// The `--flag value` pairs of the command line, and `--prune`, which has none.
#[derive(Default)]
struct Flags {
    threads: usize,
    mode: Option<Coupling>,
    elements: Option<Elements>,
    caps: Vec<usize>,
    span: Option<bool>,
    propagator: Option<Propagator>,
    samples: Option<u64>,
    prune: bool,
    /// The selection, at [`EPSILON`] whatever `epsilon`.
    selection: Option<Selection>,
    epsilon: Option<f64>,
    keep: Option<PathBuf>,
}

impl Flags {
    /// `None` for a flag or a value there is none of.
    fn read(args: &[&str]) -> Option<Flags> {
        let mut out = Flags {
            prune: args.contains(&"--prune"),
            ..Flags::default()
        };
        let valued: Vec<&str> = args.iter().copied().filter(|a| *a != "--prune").collect();
        for pair in valued.chunks(2) {
            let &[flag, value] = pair else { return None };
            match (flag, value) {
                ("--threads", n) => out.threads = n.parse().ok()?,
                ("--mode", name) => {
                    let named = |m: &Coupling| format!("{m:?}").eq_ignore_ascii_case(name);
                    out.mode = Some(MODES.into_iter().find(named)?);
                }
                ("--elements", "centroid") => out.elements = Some(Elements::Centroid),
                ("--elements", "centres") => out.elements = Some(Elements::Centres),
                ("--cap", list) => {
                    let caps: Option<Vec<usize>> =
                        list.split(',').map(|n| n.parse().ok()).collect();
                    out.caps = caps.filter(|c| c.iter().all(|&n| n > 0))?;
                }
                ("--rule", "span") => out.span = Some(true),
                ("--rule", "state") => out.span = Some(false),
                ("--propagator", "orthonormal") => {
                    out.propagator = Some(Propagator::Orthonormal { cut: CUT });
                }
                ("--propagator", "midpoint") => out.propagator = Some(Propagator::Midpoint),
                ("--samples", n) => out.samples = Some(n.parse().ok().filter(|&n| n > 0)?),
                ("--selection", "energy") => {
                    out.selection = Some(Selection::Energy {
                        epsilon: EPSILON,
                        seed: SEED,
                        stream: 0,
                    });
                }
                ("--selection", "decoherence") => {
                    out.selection = Some(Selection::Decoherence {
                        epsilon: EPSILON,
                        seed: SEED,
                        stream: 0,
                    });
                }
                ("--epsilon", e) => {
                    out.epsilon = Some(e.parse().ok().filter(|e: &f64| *e >= 0.0)?);
                }
                ("--keep", dir) => out.keep = Some(dir.into()),
                _ => return None,
            }
        }
        if let Some(e) = out.epsilon {
            let (Selection::Energy { epsilon, .. } | Selection::Decoherence { epsilon, .. }) =
                out.selection.as_mut()?;
            *epsilon = e;
        }
        Some(out)
    }

    /// Whether a flag of `samples` alone was given.
    fn only_samples(&self) -> bool {
        self.elements.is_some()
            || !self.caps.is_empty()
            || self.span.is_some()
            || self.propagator.is_some()
            || self.samples.is_some()
            || self.prune
            || self.selection.is_some()
            || self.keep.is_some()
    }

    /// `cases` as the flags have them, a row for each cap, after each the
    /// same one selected, and after those the same ones pruned.
    fn of(&self, cases: Vec<Case>) -> Vec<Case> {
        (cases.into_iter())
            .filter(|c| self.mode.is_none_or(|m| c.mode == m))
            .filter(|c| c.mode != Coupling::Crude || self.span.is_none_or(|span| c.span == span))
            .flat_map(|c| {
                let caps = match &self.caps[..] {
                    [] => vec![c.cap],
                    caps => caps.to_vec(),
                };
                caps.into_iter().map(move |cap| Case {
                    cap,
                    elements: self.elements.unwrap_or(c.elements),
                    propagator: self.propagator.unwrap_or(c.propagator),
                    samples: self.samples.unwrap_or(c.samples),
                    ..c
                })
            })
            .flat_map(|c| {
                let selected = self.selection.map(|_| Case {
                    selection: self.selection,
                    ..c
                });
                std::iter::once(c).chain(selected)
            })
            .flat_map(|c| {
                let pruned = Case { prune: true, ..c };
                std::iter::once(c).chain(self.prune.then_some(pruned))
            })
            .collect()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let named = args.iter().position(|a| a.starts_with("--"));
    let (command, rest) = args.split_at(named.unwrap_or(args.len()));
    let Some(flags) = Flags::read(rest) else {
        usage()
    };
    if let Some(dir) = &flags.keep {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| fail(format!("{}: {e}", dir.display())));
    }
    let run =
        |cases| pool(flags.threads).install(|| engine(&flags.of(cases), flags.keep.as_deref()));
    match command {
        ["samples"] => run(each(None)),
        _ if flags.only_samples() => usage(),
        ["swarms"] => run(swarms()),
        _ if flags.mode.is_some() => usage(),
        ["grid", start @ ("frozen" | "adiabatic")] => {
            pool(flags.threads).install(|| grid(start));
        }
        ["starts"] => starts(),
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packet's populations at the start are the grid's in both conventions,
    /// and later the wavefunction's points give what has a closed form: S1 from
    /// the pairs' overlaps in mode `Crude`, the lower state's share of the engine
    /// in mode `Vector`. The bar is four standard errors, `4 · 0.5/√n`; at the
    /// start `4 √(0.019/n)`.
    #[test]
    fn populations_are_the_closed_forms() {
        let model = Lvc::read(&models("pyrazine.toml")).unwrap();
        let n = 4000;
        let mut reader = LvcSurrogate::new(model.clone(), Signs::Off);
        let mut rng = ChaCha8Rng::seed_from_u64(SEED);
        let p = excited();
        let packet = Gaussian::new(p.centre, p.momentum, 0.0, p.alpha);
        for (mode, start) in [(Coupling::Crude, "frozen"), (Coupling::Vector, "adiabatic")] {
            let mut backend = LvcSurrogate::new(model.clone(), Signs::Seeded(SEED));
            let mut begun = |placement: Placement, size| {
                let case = Case {
                    mode,
                    swarm: Some((placement, size)),
                    curved: false,
                    span: true,
                    dt: 10.0,
                    elements: Elements::Centroid,
                    cap: SWARM_CAP,
                    propagator: Propagator::Orthonormal { cut: CUT },
                    prune: false,
                    selection: None,
                    samples: 1,
                };
                let settings = Settings {
                    time: 800.0,
                    ..case.settings()
                };
                let members = placement.members(&packet, size);
                let swarm = initial::swarm(&packet, members, CUT, 0.0).unwrap();
                let masses = model.masses();
                let basis = run::swarm(&mut backend, &swarm, UPPER, masses, 2, &settings);
                (basis.unwrap(), settings)
            };
            let (whole, _) = begun(Placement::Lattice { spacing: 1.0 }, 1);
            let first = &kept(start)[0];
            let [s1, lower] = populations(&mut reader, &whole, n, &mut rng);
            let bar = 4.0 * (0.019 / n as f64).sqrt();
            assert!((s1 - first.s1).abs() < bar, "{mode:?}: {s1}");
            assert!((lower - first.lower).abs() < bar, "{mode:?}: {lower}");

            let drawn = Placement::Wigner {
                seed: SEED,
                index: 1 << 40,
                scale: 0.5,
            };
            let (basis, settings) = begun(drawn, 3);
            let o = run::run_overlapping(&mut backend, basis, 2, &settings).unwrap();
            assert!(!o.spawns.is_empty(), "{mode:?}: both states hold TBFs");
            let read = populations(&mut reader, &o.basis, n, &mut rng);
            let (tbfs, c) = (o.basis.tbfs(), o.basis.amplitudes());
            let exact = if mode == Coupling::Crude {
                let on = |j: usize| {
                    let t = &tbfs[j];
                    c[j] * vector(t.carried(), t.signs(), t.state())[0]
                };
                let pair = |i: usize, j: usize| {
                    let s = Pair::new(tbfs[i].gaussian(), tbfs[j].gaussian()).overlap();
                    (on(i).conj() * s * on(j)).re
                };
                let all = 0..c.len();
                let sum: f64 = all
                    .clone()
                    .flat_map(|i| all.clone().map(move |j| (i, j)))
                    .map(|(i, j)| pair(i, j))
                    .sum();
                (sum / o.basis.norm(), read[0])
            } else {
                (o.populations(2)[0], read[1])
            };
            assert!(
                (exact.0 - exact.1).abs() < 2.0 / (n as f64).sqrt(),
                "{mode:?}: {exact:?}"
            );
            assert!(
                exact.0 > 0.05,
                "{mode:?}: a population to compare, {exact:?}"
            );
        }
    }

    /// Four samples by hand, two times: the errors, the jackknife as the
    /// standard error of a mean where the statistic is one, and the change.
    #[test]
    fn two_rows_are_compared_over_their_samples() {
        // The first is 0.1 over its grid in the mean, the second 0.3, at both
        // times, so an error is the mean's distance and its jackknife the
        // mean's standard error.
        let apart = [-0.03, -0.01, 0.01, 0.03];
        let first: Vec<Vec<f64>> = apart.iter().map(|d| vec![0.5 + d, 0.6 + d]).collect();
        let second: Vec<Vec<f64>> = apart.iter().map(|d| vec![0.7 - d, 0.8 - d]).collect();
        let c = compare([&first, &second], [&[0.4, 0.5], &[0.4, 0.5]]);
        let se = (apart.iter().map(|d| d * d).sum::<f64>() / 12.0).sqrt();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-14, "{a} for {b}");
        near(c.error[0], 0.1);
        near(c.error[1], 0.3);
        near(c.spread[0], se);
        near(c.spread[1], se);
        near(c.paired, 2.0 * se);
        near(c.change[0], 0.2);
        near(c.change[1], 2.0 * se);
    }

    /// By hand: half the evaluations at three times the spread are 4.5 times
    /// the cost; a row beside itself is 1 with no error; and the product's
    /// jackknife over three samples, whose evaluations' ratio alone moves.
    #[test]
    fn a_lever_pays_by_its_product() {
        let spread = [-0.03, 0.01, 0.02];
        let row = |calls: [usize; 3], scale: f64| -> Vec<(usize, Vec<f64>)> {
            let curve = |d: &f64| vec![0.5 + scale * d, 0.6 - scale * d];
            calls.into_iter().zip(spread.iter().map(curve)).collect()
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} for {b}");
        let a = row([10, 10, 10], 1.0);
        let p = paid(&a, &row([5, 5, 5], 3.0));
        near(p.evaluations, 0.5);
        near(p.variance, 9.0);
        near(p.product[0], 4.5);
        near(p.product[1], 0.0);
        let same = paid(&a, &a);
        assert_eq!(same.product, [1.0, 0.0]);
        // Left out in turn: 9/20, 10/20 and 11/20.
        let p = paid(&a, &row([6, 5, 4], 1.0));
        near(p.product[0], 0.5);
        near(p.product[1], (2.0 / 3.0 * 2.0 * 0.05_f64.powi(2)).sqrt());
    }

    /// A sample kept is the sample run, to the bit, refused or not, and what the
    /// flags choose is in its file's name.
    #[test]
    fn a_kept_sample_reads_back() {
        let row = Row {
            time: 80.0,
            s1: 1.0 / 3.0,
            lower: 1e-17,
            autocorrelation: Complex64::new(-0.1, 0.7),
        };
        for (refused, pruned, draws) in [
            (None, None, None),
            (None, Some((2, 1.0 / 3.0)), None),
            (None, None, Some(5)),
            (None, Some((2, 1.0 / 3.0)), Some(5)),
            (Some("two\nlines".to_owned()), None, None),
        ] {
            let r = Ran {
                curve: vec![row],
                tbfs: 7,
                capped: true,
                children: [1, 2, 3],
                smallest: 0.1,
                norm: [1.0, 1e-9],
                calls: [11, 13],
                pruned,
                draws,
                refused,
            };
            let text = r.text();
            let back = Ran::read(&text).unwrap();
            assert_eq!(back.text(), text);
            assert_eq!(back.curve[0].s1.to_bits(), row.s1.to_bits());
            assert_eq!(back.pruned, r.pruned);
            assert_eq!(back.draws, r.draws);
            assert_eq!(back.refused.is_some(), r.refused.is_some());
        }
        let args = "--elements centres --cap 20,40 --prune --propagator midpoint --samples 3";
        let args: Vec<&str> = args.split(' ').collect();
        let cases = Flags::read(&args).unwrap().of(each(None));
        let files: std::collections::HashSet<String> = cases.iter().map(|c| c.file(0)).collect();
        assert_eq!((cases.len(), files.len()), (16, 16));
        for name in ["", "-pruned"] {
            let name = format!("vector-centres-cap40-midpoint{name}-0.txt");
            assert!(files.contains(&name), "{files:?}");
        }
        assert!(Flags::read(&["--cap", "0"]).is_none());

        let args = "--mode crude --rule span --selection energy --epsilon 1e-5 --prune";
        let args: Vec<&str> = args.split(' ').collect();
        let cases = Flags::read(&args).unwrap().of(each(None));
        let files: Vec<String> = cases.iter().map(|c| c.file(0)).collect();
        assert_eq!(
            files,
            [
                "crude-span-0.txt",
                "crude-span-pruned-0.txt",
                "crude-span-energy1e-5-0.txt",
                "crude-span-energy1e-5-pruned-0.txt"
            ]
        );
        assert!(Flags::read(&["--epsilon", "1e-5"]).is_none());
    }
}
