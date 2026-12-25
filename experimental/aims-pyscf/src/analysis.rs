//! What an ensemble's files say of its molecule (README, "Analysis"): the
//! internal coordinates by state and point, where each spawn happened, and
//! the initial state's lifetime. No PySCF call.
//!
//! An average over the TBFs' centres takes the Mulliken weights of
//! `fb_aims::run::AMPLITUDES`, `w_i = Re(c_i* (S c)_i) / c†Sc`, as the file
//! gives them: nothing here forms an overlap or assumes that `S` is block
//! diagonal by state. A weight is a share of the norm, not a probability: it
//! can be negative or above 1 where TBFs overlap. The spread `√(Σw(x − m)²/Σw)`
//! is then the second moment of a signed distribution: a standard deviation
//! where no weight is negative, and where one is, possibly too small, and
//! undefined when the sum is negative, which is refused by name.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use fb_aims::run::{self, AMPLITUDES, AMPLITUDES_HEADER, Removed, TBFS};
use fb_aims::spawn::Spawn;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::Config;
use crate::ensemble;

/// The file a finished run leaves in its directory.
pub const OUTCOME: &str = "outcome.txt";
/// Femtoseconds in one atomic unit of time.
const FEMTOSECOND: f64 = 0.024_188_843_265_857;
/// The least relative fall of the initial state's population a lifetime is
/// fitted to.
pub const LEAST_FALL: f64 = 0.2;

/// An internal coordinate, by atom index from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinate {
    /// The distance of two atoms, bohr.
    Bond([usize; 2]),
    /// The angle at the second atom, degrees in [0, 180].
    Angle([usize; 3]),
    /// The dihedral about the middle two, degrees in (−180, 180]: 0 cis,
    /// positive when, seen along the middle bond, the far bond is clockwise
    /// of the near one.
    Dihedral([usize; 4]),
    /// For `[c, o, a, b]`, the angle of the bond c–o out of the plane of c,
    /// a and b, degrees in [−90, 90], positive on the side of
    /// `(a − c) × (b − c)`: 0 at a planar centre.
    Pyramidalisation([usize; 4]),
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// `x` degrees, brought into (−180, 180].
fn wrapped(x: f64) -> f64 {
    let y = x - 360.0 * (x / 360.0).round();
    if y <= -180.0 { y + 360.0 } else { y }
}

impl Coordinate {
    /// Its value at the geometry `x`, 3 numbers an atom.
    pub fn value(&self, x: &[f64]) -> f64 {
        let r = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        match *self {
            Coordinate::Bond([a, b]) => norm(sub(r(a), r(b))),
            Coordinate::Angle([a, b, c]) => {
                let (u, v) = (sub(r(a), r(b)), sub(r(c), r(b)));
                norm(cross(u, v)).atan2(dot(u, v)).to_degrees()
            }
            Coordinate::Dihedral([a, b, c, d]) => {
                let (u, v, w) = (sub(r(b), r(a)), sub(r(c), r(b)), sub(r(d), r(c)));
                let (m, n) = (cross(u, v), cross(v, w));
                wrapped((norm(v) * dot(u, n)).atan2(dot(m, n)).to_degrees())
            }
            Coordinate::Pyramidalisation([c, o, a, b]) => {
                let u = sub(r(o), r(c));
                let n = cross(sub(r(a), r(c)), sub(r(b), r(c)));
                dot(n, u).atan2(norm(cross(n, u))).to_degrees()
            }
        }
    }

    /// Its column's name: the kind, the atoms and the unit.
    pub fn name(&self) -> String {
        let (kind, atoms, unit): (_, &[usize], _) = match self {
            Coordinate::Bond(a) => ("bond", a, "bohr"),
            Coordinate::Angle(a) => ("angle", a, "deg"),
            Coordinate::Dihedral(a) => ("dihedral", a, "deg"),
            Coordinate::Pyramidalisation(a) => ("pyramidalisation", a, "deg"),
        };
        let atoms: Vec<String> = atoms.iter().map(usize::to_string).collect();
        format!("{kind}_{}/{unit}", atoms.join("_"))
    }

    fn periodic(&self) -> bool {
        matches!(self, Coordinate::Dihedral(_))
    }
}

/// One TBF at one point, as the files give it.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub state: usize,
    /// Its share of the point's norm.
    pub weight: f64,
    /// The adiabatic energies at its centre.
    pub energies: Vec<f64>,
    /// Each coordinate at its centre.
    pub values: Vec<f64>,
}

/// One run's points: `t` and its TBFs, by index.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub dir: PathBuf,
    pub points: Vec<(f64, Vec<Seen>)>,
}

/// The run in `dir`, whose geometries have `dim` numbers, from its
/// amplitudes and TBF files. An amplitudes file of another version is
/// refused, and so are two files whose rows are not each other's.
pub fn read(dir: &Path, dim: usize, coordinates: &[Coordinate]) -> Result<Run, String> {
    let (first, second) = (dir.join(AMPLITUDES), dir.join(TBFS));
    let text = |p: &Path| fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
    let (amplitudes, tbfs) = (text(&first)?, text(&second)?);
    let header = amplitudes.lines().next().unwrap_or_default();
    if header != AMPLITUDES_HEADER {
        return Err(format!(
            "{}: its header is {header:?}, not {AMPLITUDES_HEADER:?}",
            first.display()
        ));
    }
    let rows = |text: &str, path: &Path, least: usize| -> Result<Vec<Vec<f64>>, String> {
        text.lines()
            .enumerate()
            .filter(|(_, l)| !l.starts_with('#'))
            .map(|(k, l)| {
                l.split_whitespace()
                    .map(|x| x.parse().ok().filter(|x: &f64| x.is_finite()))
                    .collect::<Option<Vec<f64>>>()
                    .filter(|r| r.len() >= least)
                    .ok_or_else(|| format!("{}, line {}: {l:?}", path.display(), k + 1))
            })
            .collect()
    };
    let amplitudes = rows(&amplitudes, &first, 6)?;
    let tbfs = rows(&tbfs, &second, 4 + 2 * dim + 1)?;
    if amplitudes.len() != tbfs.len() {
        return Err(format!(
            "{}: {} rows of {AMPLITUDES} and {} of {TBFS}",
            dir.display(),
            amplitudes.len(),
            tbfs.len()
        ));
    }
    let mut points: Vec<(f64, Vec<Seen>)> = vec![];
    for (a, b) in amplitudes.iter().zip(&tbfs) {
        if a[..3] != b[..3] {
            return Err(format!(
                "{}: a row of {AMPLITUDES} begins {:?} where {TBFS}'s begins {:?}",
                dir.display(),
                &a[..3],
                &b[..3]
            ));
        }
        if points.last().is_none_or(|(t, _)| *t != a[0]) {
            points.push((a[0], vec![]));
        }
        points.last_mut().expect("a point").1.push(Seen {
            state: a[2] as usize,
            weight: a[5],
            energies: b[4 + 2 * dim..].to_vec(),
            values: coordinates.iter().map(|c| c.value(&b[4..])).collect(),
        });
    }
    Ok(Run {
        dir: dir.to_path_buf(),
        points,
    })
}

/// A coordinate's weighted mean and spread, or why it has none.
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    pub mean: Result<f64, String>,
    pub spread: Result<f64, String>,
}

/// The moments of `(weight, value)`s: the mean `m = Σwx/Σw` and the spread
/// `√(Σw(x − m)²/Σw)`. Refused by name: both where `Σw` is not positive,
/// the spread where its variance is negative. A periodic coordinate's
/// deviations are taken from the direction of `Σ w e^{ix}`, the short way.
fn moment(seen: &[(f64, f64)], periodic: bool) -> Moment {
    let total: f64 = seen.iter().map(|(w, _)| w).sum();
    if total <= 0.0 {
        let why = format!("total weight {total:e}: not positive");
        return Moment {
            mean: Err(why.clone()),
            spread: Err(why),
        };
    }
    let mean = |f: &dyn Fn(f64) -> f64| seen.iter().map(|&(w, x)| w * f(x)).sum::<f64>() / total;
    let about = if periodic {
        let (c, s) = (
            mean(&|x| x.to_radians().cos()),
            mean(&|x| x.to_radians().sin()),
        );
        s.atan2(c).to_degrees()
    } else {
        0.0
    };
    let from = |x: f64| {
        if periodic { wrapped(x - about) } else { x }
    };
    let m = mean(&from);
    let variance = mean(&|x| (from(x) - m).powi(2));
    Moment {
        mean: Ok(if periodic { wrapped(about + m) } else { m }),
        spread: if variance >= 0.0 {
            Ok(variance.sqrt())
        } else {
            Err(format!(
                "variance {variance:e}: negative, from TBFs of negative weight"
            ))
        },
    }
}

/// One point and state of the ensemble.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub t: f64,
    /// The runs that reached the point.
    pub runs: usize,
    pub state: usize,
    /// The state's weight, over the runs' mean: `ensemble::average`'s population.
    pub weight: f64,
    /// Per coordinate; empty where no run has a TBF on the state.
    pub moments: Vec<Moment>,
}

/// `(weight, value of coordinate k)` of every TBF on `state` at point `p`.
fn seen(runs: &[Run], p: usize, state: usize, k: usize) -> Vec<(f64, f64)> {
    at(runs, p, state)
        .map(|x| (x.weight, x.values[k]))
        .collect()
}

/// Every TBF on `state` at point `p`.
fn at(runs: &[Run], p: usize, state: usize) -> impl Iterator<Item = &Seen> {
    runs.iter()
        .filter_map(move |r| r.points.get(p))
        .flat_map(|(_, tbfs)| tbfs)
        .filter(move |x| x.state == state)
}

/// Per point and state, the runs' weighted moments. `average` is
/// [`ensemble::average`]'s of the same runs, which holds them to one set of
/// times; a run whose files stop at another point than its populations is refused.
pub fn moments(
    runs: &[Run],
    average: &[ensemble::Row],
    coordinates: &[Coordinate],
) -> Result<Vec<Row>, String> {
    for r in runs {
        if let Some(p) =
            (0..r.points.len()).find(|&p| average.get(p).is_none_or(|a| a.t != r.points[p].0))
        {
            return Err(format!(
                "{}: point {p} of {AMPLITUDES} is t = {}, not the populations'",
                r.dir.display(),
                r.points[p].0
            ));
        }
    }
    let mut rows = vec![];
    for (p, a) in average.iter().enumerate() {
        let reached = runs.iter().filter(|r| r.points.len() > p).count();
        if reached != a.runs {
            return Err(format!(
                "t = {}: {} runs have populations and {reached} have amplitudes",
                a.t, a.runs
            ));
        }
        for state in 0..a.mean.len() {
            // From +0: an empty sum of floats is −0.
            let total = at(runs, p, state).fold(0.0, |sum, x| sum + x.weight);
            let weight = total / reached as f64;
            let any = at(runs, p, state).next().is_some();
            rows.push(Row {
                t: a.t,
                runs: reached,
                state,
                weight,
                moments: coordinates
                    .iter()
                    .enumerate()
                    .filter(|_| any)
                    .map(|(k, c)| moment(&seen(runs, p, state, k), c.periodic()))
                    .collect(),
            });
        }
    }
    Ok(rows)
}

/// The range of coordinate `k` over every run, point and TBF, cut into
/// `bins`: their edges.
fn edges(runs: &[Run], k: usize, bins: usize) -> Vec<f64> {
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for x in runs.iter().flat_map(|r| &r.points).flat_map(|(_, s)| s) {
        low = low.min(x.values[k]);
        high = high.max(x.values[k]);
    }
    (0..=bins)
        .map(|b| low + (high - low) * b as f64 / bins as f64)
        .collect()
}

/// The weight of `seen` in each bin of `edges`, over `runs` runs: the bins
/// sum to the state's weight, and one can be negative.
fn histogram(seen: &[(f64, f64)], edges: &[f64], runs: usize) -> Vec<f64> {
    let mut out = vec![0.0; edges.len() - 1];
    for (w, x) in seen {
        let b = edges.partition_point(|e| e <= x);
        out[b.clamp(1, edges.len() - 1) - 1] += w / runs as f64;
    }
    out
}

/// The line `aims run` lists `s` by in its [`OUTCOME`].
pub fn spawn_line(s: &Spawn) -> String {
    format!(
        "spawn t {:e} joined {:e} parent {} child {} state {}",
        s.time, s.joined, s.parent, s.child, s.state
    )
}

/// A spawn as a run's directory records it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spawned {
    pub time: f64,
    pub joined: f64,
    pub parent: usize,
    pub child: usize,
    pub state: usize,
}

/// The spawns of the run in `dir`: its [`OUTCOME`]'s if it lists them, else
/// its checkpoint's. Also whether they are all the run made: a checkpoint
/// holds those up to its own point.
pub fn spawns(dir: &Path) -> Result<(Vec<Spawned>, bool), String> {
    let listed = fs::read_to_string(dir.join(OUTCOME)).ok().and_then(|text| {
        let count: usize = text
            .lines()
            .find_map(|l| l.strip_prefix("spawns "))?
            .parse()
            .ok()?;
        let all: Vec<Spawned> = text
            .lines()
            .filter(|l| l.starts_with("spawn t "))
            .map(|l| {
                let x: Vec<&str> = l.split_whitespace().collect();
                Some(Spawned {
                    time: x.get(2)?.parse().ok()?,
                    joined: x.get(4)?.parse().ok()?,
                    parent: x.get(6)?.parse().ok()?,
                    child: x.get(8)?.parse().ok()?,
                    state: x.get(10)?.parse().ok()?,
                })
            })
            .collect::<Option<_>>()?;
        (all.len() == count).then_some(all)
    });
    match listed {
        Some(all) => Ok((all, true)),
        None => Ok((
            run::spawns(dir)
                .map_err(|e| e.to_string())?
                .iter()
                .map(|s| Spawned {
                    time: s.time,
                    joined: s.joined,
                    parent: s.parent,
                    child: s.child,
                    state: s.state,
                })
                .collect(),
            false,
        )),
    }
}

/// The line `aims run` lists `r` by in the [`OUTCOME`] of a run that prunes.
pub fn removal_line(r: &Removed) -> String {
    format!(
        "removal t {:e} kept {:?} dropped {:?} norm {:e}",
        r.time, r.kept, r.dropped, r.norm
    )
}

/// The time and the TBFs kept of each removal of the run in `dir`, from
/// where [`spawns`] takes its spawns: its [`OUTCOME`] if it lists them, else
/// its checkpoint.
fn removals(dir: &Path) -> Result<Vec<(f64, Vec<usize>)>, String> {
    let listed = fs::read_to_string(dir.join(OUTCOME)).ok().and_then(|text| {
        let count: usize = (text.lines())
            .find_map(|l| l.strip_prefix("removals "))?
            .parse()
            .ok()?;
        let all: Vec<(f64, Vec<usize>)> = text
            .lines()
            .filter_map(|l| l.strip_prefix("removal t "))
            .map(|l| {
                let (t, rest) = l.split_once(" kept [")?;
                let kept = rest.split_once(']')?.0.split(", ");
                let kept = kept.map(|x| x.parse().ok()).collect::<Option<_>>()?;
                Some((t.parse().ok()?, kept))
            })
            .collect::<Option<_>>()?;
        (all.len() == count).then_some(all)
    });
    match listed {
        Some(all) => Ok(all),
        None => Ok((run::removals(dir).map_err(|e| e.to_string())?.into_iter())
            .map(|r| (r.time, r.kept))
            .collect()),
    }
}

/// The parent of `s` in `run` at the last point written at or before the
/// spawn, and that point's index: the spawn's own point unless it is
/// within a refined interval. `None` if the files end before it: the point
/// was not final when the run stopped.
///
/// A spawn has its parent's index in the basis its child joined, at the start
/// of the region: `removals` since move it (a selection makes none there, the
/// region being open). The state is the parent's at the point, which a
/// followed root flip changes along the run; where that is already the
/// child's, the parent went over to another by the spawn, within a refined
/// interval, and its state is the next point's.
fn parent(run: &Run, s: &Spawned, removals: &[(f64, Vec<usize>)]) -> Option<(usize, Seen)> {
    let p = run.points.partition_point(|(t, _)| *t <= s.time);
    let last = run.points.last()?.0;
    if p == 0 || (p == run.points.len() && last < s.time) {
        return None;
    }
    let at = |p: usize| {
        let (t, tbfs) = run.points.get(p)?;
        let mut since = (removals.iter()).filter(|(r, _)| s.joined < *r && r <= t);
        let index = since.try_fold(s.parent, |i, (_, kept)| kept.binary_search(&i).ok())?;
        tbfs.get(index)
    };
    let mut seen = at(p - 1)?.clone();
    if seen.state == s.state && run.points[p - 1].0 < s.time {
        seen.state = at(p).map_or(seen.state, |x| x.state);
    }
    Some((p - 1, seen))
}

/// The delayed exponential `P(t) = P(0) exp(−max(t − delay, 0)/lifetime)`
/// fitted to a population, in atomic units, with bootstrap errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lifetime {
    pub delay: f64,
    pub lifetime: f64,
    pub delay_error: f64,
    pub lifetime_error: f64,
    /// `1 − P/P(0)` at the last point.
    pub fall: f64,
}

/// The least-squares delay and rate for `y` at `t`, from `(delay, rate)`
/// `start`: Levenberg and Marquardt's steps, the delay held at 0 or above
/// and the rate above 0. Also the sum of squares.
fn refined(t: &[f64], y: &[f64], start: (f64, f64)) -> ((f64, f64), f64) {
    let model = |(delay, k): (f64, f64), t: f64| (-k * (t - delay).max(0.0)).exp();
    let cost = |x| -> f64 {
        t.iter()
            .zip(y)
            .map(|(t, y)| (y - model(x, *t)).powi(2))
            .sum()
    };
    let (mut x, mut best, mut damping) = (start, cost(start), 1e-3);
    for _ in 0..200 {
        // The normal equations in (delay, rate).
        let (mut a, mut b, mut c, mut g, mut h) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&t, y) in t.iter().zip(y).filter(|(t, _)| **t > x.0) {
            let m = model(x, t);
            let (d, k) = (x.1 * m, -(t - x.0) * m);
            a += d * d;
            b += d * k;
            c += k * k;
            g += d * (y - m);
            h += k * (y - m);
        }
        let held = a == 0.0 || (x.0 == 0.0 && g < 0.0);
        let mut moved = None;
        while damping < 1e12 {
            let (p, q) = (a * (1.0 + damping), c * (1.0 + damping));
            let step = if held {
                (0.0, h / q)
            } else {
                let det = p * q - b * b;
                ((q * g - b * h) / det, (p * h - b * g) / det)
            };
            let new = ((x.0 + step.0).max(0.0), x.1 + step.1);
            let at = if new.1 > 0.0 { cost(new) } else { f64::NAN };
            if at < best {
                damping = (damping * 0.1).max(1e-12);
                moved = Some((new, at));
                break;
            }
            damping *= 10.0;
        }
        let Some((new, at)) = moved else { break };
        let small = best - at <= 1e-14 * best;
        (x, best) = (new, at);
        if small {
            break;
        }
    }
    (x, best)
}

/// The initial state's lifetime from each run's population of it, point by
/// point at times `t` (a run may stop early): the delayed exponential fitted
/// by least squares to the mean over the runs that reached each point, and
/// its errors the standard deviations of the fits of `resamples` ensembles
/// drawn from the runs with replacement, from ChaCha8 seeded by `seed`.
///
/// Refused: fewer than two runs; a population fallen by less than
/// [`LEAST_FALL`] at the last point, whose lifetime would be an
/// extrapolation; and a resample whose population does not fall, whose
/// lifetime is infinite, so that no error can be given.
pub fn lifetime(
    t: &[f64],
    runs: &[Vec<f64>],
    seed: u64,
    resamples: usize,
) -> Result<Lifetime, String> {
    if runs.len() < 2 {
        return Err(format!("{} run: an error needs two at least", runs.len()));
    }
    // The mean over the runs, each taken `times` times, over its first
    // value, at the points any of them reached.
    let mean = |times: &[usize]| -> (Vec<f64>, Vec<f64>) {
        let (mut ts, mut ys) = (vec![], vec![]);
        for (p, &t) in t.iter().enumerate() {
            let (mut n, mut sum) = (0, 0.0);
            for (r, &k) in runs.iter().zip(times) {
                if let Some(x) = r.get(p) {
                    n += k;
                    sum += k as f64 * x;
                }
            }
            if n > 0 {
                ts.push(t);
                ys.push(sum / n as f64);
            }
        }
        let first = ys.first().copied().unwrap_or(1.0);
        ys.iter_mut().for_each(|y| *y /= first);
        (ts, ys)
    };
    let (ts, ys) = mean(&vec![1; runs.len()]);
    let (Some(&end), Some(&last)) = (ts.last(), ys.last()) else {
        return Err("no point".into());
    };
    let fall = 1.0 - last;
    if fall.is_nan() || fall < LEAST_FALL {
        return Err(format!(
            "the population fell by {:.1} % by t = {end}, under {:.0} %: its lifetime would be \
             an extrapolation",
            100.0 * fall,
            100.0 * LEAST_FALL
        ));
    }
    // From ten delays over the times, each with the rate that meets the
    // last point (1 % where the population is gone).
    let ((delay, rate), _) = (0..10)
        .map(|k| {
            let delay = end * f64::from(k) / 10.0;
            let rate = -last.clamp(0.01, 0.99).ln() / (end - delay);
            refined(&ts, &ys, (delay, rate))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("ten starts");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (mut fits, mut flat) = (vec![], 0);
    for _ in 0..resamples {
        let mut times = vec![0; runs.len()];
        for _ in 0..runs.len() {
            times[rng.random_range(0..runs.len())] += 1;
        }
        let (ts, ys) = mean(&times);
        let ((d, k), _) = refined(&ts, &ys, (delay, rate));
        // A rate this small is a population that does not fall.
        if k < 1e-6 * rate {
            flat += 1;
        }
        fits.push((d, 1.0 / k));
    }
    if flat > 0 {
        return Err(format!(
            "{flat} of {resamples} resamples of {} runs do not decay: too few runs for an error",
            runs.len()
        ));
    }
    let deviation = |f: &dyn Fn(&(f64, f64)) -> f64| {
        let n = fits.len() as f64;
        let m = fits.iter().map(f).sum::<f64>() / n;
        (fits.iter().map(|x| (f(x) - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    };
    Ok(Lifetime {
        delay,
        lifetime: 1.0 / rate,
        delay_error: deviation(&|x| x.0),
        lifetime_error: deviation(&|x| x.1),
        fall,
    })
}

/// What `aims analyze` prints of the runs in `dirs`: `config`'s
/// `[analysis]` coordinates per point and state, their histograms if asked
/// for, a row a spawn, and the lifetime of `dynamics.initial_state`.
pub fn report(config: &Config, dirs: &[PathBuf]) -> Result<String, String> {
    let a = &config.analysis;
    let coordinates = a.coordinates();
    let average = ensemble::average(dirs)?;
    let runs = dirs
        .iter()
        .map(|d| read(d, 3 * config.system.atoms.len(), &coordinates))
        .collect::<Result<Vec<_>, _>>()?;
    let rows = moments(&runs, &average, &coordinates)?;
    let names: Vec<String> = coordinates.iter().map(Coordinate::name).collect();

    let mut out = String::new();
    let mut refused = vec![];
    let _ = write!(
        out,
        "# coordinates of {} runs: t runs state weight",
        runs.len()
    );
    for n in &names {
        let _ = write!(out, " mean[{n}] spread[{n}]");
    }
    out.push('\n');
    for r in &rows {
        let _ = write!(out, "{:e} {} {} {:.6e}", r.t, r.runs, r.state, r.weight);
        if r.moments.is_empty() {
            out.push_str(&" - -".repeat(names.len()));
        }
        for (m, n) in r.moments.iter().zip(&names) {
            for (what, x) in [("mean", &m.mean), ("spread", &m.spread)] {
                match x {
                    Ok(x) => {
                        let _ = write!(out, " {x:.6}");
                    }
                    Err(why) => {
                        out.push_str(" refused");
                        refused.push(format!("t {:e} state {} {what}[{n}]: {why}", r.t, r.state));
                    }
                }
            }
        }
        out.push('\n');
    }
    for r in &refused {
        let _ = writeln!(out, "# refused: {r}");
    }

    if average.iter().any(|r| r.pruned.is_some()) {
        out.push_str("\n# norm: t runs norm pruned norm+pruned");
        for s in 0..average[0].shares.len() {
            let _ = write!(out, " share[S{s}]");
        }
        out.push('\n');
        for r in &average {
            let pruned = r.pruned.unwrap_or(0.0);
            let _ = write!(
                out,
                "{:e} {} {:.12} {pruned:.6e} {:.12}",
                r.t,
                r.runs,
                r.norm,
                r.norm + pruned
            );
            for x in &r.shares {
                let _ = write!(out, " {x:.12}");
            }
            out.push('\n');
        }
    }

    if a.histogram > 0 {
        out.push_str("\n# histogram: t state coordinate low high weight\n");
        for (k, name) in names.iter().enumerate() {
            let edges = edges(&runs, k, a.histogram);
            for (i, r) in rows.iter().enumerate() {
                let p = i / average[0].mean.len();
                let bins = histogram(&seen(&runs, p, r.state, k), &edges, r.runs);
                for (e, w) in edges.windows(2).zip(bins) {
                    let _ = writeln!(
                        out,
                        "{:e} {} {name} {:.6} {:.6} {w:.6e}",
                        r.t, r.state, e[0], e[1]
                    );
                }
            }
        }
    }

    out.push_str("\n# spawns: run t joined parent child direction t_point gap/hartree");
    for n in &names {
        let _ = write!(out, " {n}");
    }
    out.push('\n');
    for run in &runs {
        let name = run.dir.file_name().unwrap_or(run.dir.as_os_str());
        let name = name.to_string_lossy();
        let (spawned, all) = match spawns(&run.dir) {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(out, "# {name}: its spawns are not known: {e}");
                continue;
            }
        };
        if !all {
            let _ = writeln!(out, "# {name}: its checkpoint's spawns, none after it");
        }
        // Read only where there can be some: an older outcome lists none.
        let prunes = ensemble::populations(&run.dir)?
            .first()
            .is_some_and(|x| x.pruned.is_some());
        let removed = if prunes { removals(&run.dir)? } else { vec![] };
        for s in &spawned {
            let _ = write!(
                out,
                "{name} {:e} {:e} {} {}",
                s.time, s.joined, s.parent, s.child
            );
            match parent(run, s, &removed) {
                Some((p, x)) => {
                    let gap = match (x.energies.get(s.state), x.energies.get(x.state)) {
                        (Some(a), Some(b)) => (a - b).abs(),
                        _ => return Err(format!("{}: {s:?} is on no state", run.dir.display())),
                    };
                    let _ = write!(
                        out,
                        " {}->{} {:e} {gap:.6e}",
                        x.state, s.state, run.points[p].0
                    );
                    for v in &x.values {
                        let _ = write!(out, " {v:.6}");
                    }
                }
                None => {
                    let _ = write!(out, " ->{} - -{}", s.state, " -".repeat(names.len()));
                }
            }
            out.push('\n');
        }
    }

    let state = config.dynamics.initial_state;
    let populations = dirs
        .iter()
        .map(|d| {
            let points = ensemble::populations(d)?;
            points
                .iter()
                .map(|p| p.states.get(state).copied())
                .collect::<Option<Vec<f64>>>()
                .ok_or_else(|| format!("{}: no state {state}", d.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let t: Vec<f64> = average.iter().map(|r| r.t).collect();
    match lifetime(&t, &populations, a.seed, a.resamples) {
        Ok(l) => {
            let _ = writeln!(
                out,
                "\n# lifetime of state {state}, {} resamples of seed {}: quantity a.u. error fs error",
                a.resamples, a.seed
            );
            for (name, x, e) in [
                ("delay", l.delay, l.delay_error),
                ("lifetime", l.lifetime, l.lifetime_error),
            ] {
                let _ = writeln!(
                    out,
                    "{name} {x:.3} {e:.3} {:.4} {:.4}",
                    x * FEMTOSECOND,
                    e * FEMTOSECOND
                );
            }
        }
        Err(e) => {
            let _ = writeln!(out, "\n# lifetime of state {state}: refused: {e}");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use fb_aims::basis::{Basis, Coupling, Elements};
    use fb_aims::electronic::{Signs, Surrogate};
    use fb_aims::gaussian::Gaussian;
    use fb_aims::grid::Packet;
    use fb_aims::model::{Cone, Diabatic};
    use fb_aims::run::{Ended, Files, POPULATIONS, Settings};
    use fb_aims::spawn::{Direction, Spawning};

    use numpy::Complex64;

    use super::*;

    /// A fresh directory for `test`'s files.
    fn scratch(test: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("fb-aims-analysis-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Four atoms at hand-built places, against each coordinate's closed
    /// form: a 3-4-5 triangle's side and angle; a dihedral of any `φ`, both
    /// signs, with bonds off the axis; and a bond raised by `θ` out of the
    /// plane of its centre and two others, both sides.
    #[test]
    fn coordinates_have_their_closed_forms() {
        let near = |c: Coordinate, x: &[f64], want: f64| {
            let got = c.value(x);
            assert!((got - want).abs() < 1e-12, "{c:?}: {got} against {want}");
        };
        let triangle = [1.0, 1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 5.0, 1.0];
        near(Coordinate::Bond([1, 2]), &triangle, 5.0);
        near(Coordinate::Angle([1, 0, 2]), &triangle, 90.0);
        near(
            Coordinate::Angle([0, 1, 2]),
            &triangle,
            (4.0_f64 / 3.0).atan().to_degrees(),
        );
        let straight = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0];
        near(Coordinate::Angle([0, 1, 2]), &straight, 180.0);
        for deg in [-179.0_f64, -90.0, -30.0, 0.0, 1e-3, 60.0, 135.0, 180.0] {
            // Along +z the near bond points to +x; the far one is turned by
            // φ clockwise as seen from the near end, looking along +z.
            let (s, c) = deg.to_radians().sin_cos();
            let x = [
                1.1,
                0.0,
                -0.4,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.5,
                0.9 * c,
                0.9 * s,
                1.8,
            ];
            near(Coordinate::Dihedral([0, 1, 2, 3]), &x, deg);
            near(Coordinate::Dihedral([3, 2, 1, 0]), &x, deg);
        }
        for deg in [-90.0_f64, -25.0, 0.0, 1e-3, 54.75, 89.0] {
            let (s, c) = deg.to_radians().sin_cos();
            // a × b is along +z.
            let x = [
                0.0,
                0.0,
                0.0,
                -2.0 * c,
                0.0,
                2.0 * s,
                0.5,
                -0.8,
                0.0,
                0.6,
                0.9,
                0.0,
            ];
            near(Coordinate::Pyramidalisation([0, 1, 2, 3]), &x, deg);
            near(Coordinate::Pyramidalisation([0, 1, 3, 2]), &x, -deg);
        }
    }

    /// The issue's bar: 200 random geometries of four atoms in a box of 6
    /// bohr, each turned by a random rotation and moved by up to 10 bohr:
    /// every coordinate, in bohr or in radians, is its own within 1e-12.
    #[test]
    fn coordinates_are_invariant_under_a_motion() {
        let mut rng = ChaCha8Rng::seed_from_u64(6228);
        let mut worst = [0.0_f64; 4];
        for _ in 0..200 {
            let x: Vec<f64> = (0..12).map(|_| rng.random_range(-3.0..3.0)).collect();
            // A rotation from a random unit quaternion.
            let q: Vec<f64> = (0..4).map(|_| rng.random_range(-1.0..1.0)).collect();
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let [w, i, j, k] = [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
            let turn = [
                [
                    1.0 - 2.0 * (j * j + k * k),
                    2.0 * (i * j - k * w),
                    2.0 * (i * k + j * w),
                ],
                [
                    2.0 * (i * j + k * w),
                    1.0 - 2.0 * (i * i + k * k),
                    2.0 * (j * k - i * w),
                ],
                [
                    2.0 * (i * k - j * w),
                    2.0 * (j * k + i * w),
                    1.0 - 2.0 * (i * i + j * j),
                ],
            ];
            let shift: [f64; 3] = std::array::from_fn(|_| rng.random_range(-10.0..10.0));
            let y: Vec<f64> = x
                .chunks(3)
                .flat_map(|r| [0, 1, 2].map(|a| dot(turn[a], [r[0], r[1], r[2]]) + shift[a]))
                .collect();
            let all = [
                Coordinate::Bond([0, 1]),
                Coordinate::Angle([0, 1, 2]),
                Coordinate::Dihedral([0, 1, 2, 3]),
                Coordinate::Pyramidalisation([0, 1, 2, 3]),
            ];
            for (c, worst) in all.iter().zip(&mut worst) {
                let d = c.value(&x) - c.value(&y);
                let d = match c {
                    Coordinate::Bond(_) => d,
                    _ => wrapped(d).to_radians(),
                };
                *worst = worst.max(d.abs());
            }
        }
        println!("bond, angle, dihedral, pyramidalisation: {worst:?}");
        assert!(worst.iter().all(|w| *w <= 1e-12), "{worst:?}");
    }

    /// The weighted mean and spread by hand; a dihedral's across ±180; and
    /// the refusals by name: with weights 1.2 and −0.2 at 0 and 1, the mean
    /// is −0.2 and the variance `1.2·0.04 − 0.2·1.44 = −0.24`.
    #[test]
    fn a_signed_weight_s_moments_are_given_or_refused() {
        let near = |a: &Result<f64, String>, b: f64| {
            let a = a.as_ref().unwrap();
            assert!((a - b).abs() < 1e-12, "{a} against {b}");
        };
        let m = moment(&[(0.25, 1.0), (0.75, 5.0)], false);
        near(&m.mean, 4.0);
        near(&m.spread, 3.0_f64.sqrt());
        let m = moment(&[(0.5, 170.0), (0.5, -170.0)], true);
        near(&m.mean, 180.0);
        near(&m.spread, 10.0);
        // A negative weight whose variance is still positive.
        let m = moment(&[(0.6, 0.0), (0.6, 1.0), (-0.2, 0.5)], false);
        near(&m.mean, 0.5);
        near(&m.spread, 0.3_f64.sqrt());
        let m = moment(&[(1.2, 0.0), (-0.2, 1.0)], false);
        near(&m.mean, -0.2);
        let why = m.spread.unwrap_err();
        assert!(
            why.starts_with("variance -2.3999") || why.starts_with("variance -2.4"),
            "{why}"
        );
        assert!(why.contains("negative weight"), "{why}");
        let m = moment(&[(0.1, 0.0), (-0.2, 1.0)], false);
        assert!(m.mean.unwrap_err().contains("total weight -1e-1"));
    }

    /// Runs whose population of the initial state drops from 1 to 0 at
    /// `delay` plus a draw of the exponential distribution of mean `tau`:
    /// their mean is the delayed exponential, with an ensemble's noise.
    fn hops(rng: &mut ChaCha8Rng, n: usize, delay: f64, tau: f64, t: &[f64]) -> Vec<Vec<f64>> {
        (0..n)
            .map(|_| {
                let hop = delay - tau * (1.0 - rng.random::<f64>()).ln();
                t.iter().map(|&t| f64::from(t < hop)).collect()
            })
            .collect()
    }

    /// The issue's bar: twelve seeded ensembles of known delay and
    /// lifetime, 40 to 400 runs, followed for one to five lifetimes: each
    /// fitted lifetime within 3 of its own reported errors of the known
    /// one. Two runs that are the model itself give it back to 1e-8.
    #[test]
    fn a_known_lifetime_is_fitted_within_its_error() {
        let t: Vec<f64> = (0..=200).map(|p| 20.0 * f64::from(p)).collect();
        let exact: Vec<f64> = t
            .iter()
            .map(|t| (-(t - 507.0_f64).max(0.0) / 1234.0).exp())
            .collect();
        let l = lifetime(&t, &[exact.clone(), exact], 1, 20).unwrap();
        assert!((l.lifetime / 1234.0 - 1.0).abs() < 1e-8, "{l:?}");
        assert!((l.delay / 507.0 - 1.0).abs() < 1e-8, "{l:?}");
        assert!(l.lifetime_error < 1e-4, "{l:?}");

        let mut rng = ChaCha8Rng::seed_from_u64(6228);
        for n in [40, 100, 400] {
            for (delay, tau) in [
                (0.0, 800.0),
                (400.0, 1500.0),
                (1000.0, 600.0),
                (600.0, 3400.0),
            ] {
                let runs = hops(&mut rng, n, delay, tau, &t);
                let l = lifetime(&t, &runs, 7, 100).unwrap();
                let off = (l.lifetime - tau) / l.lifetime_error;
                println!(
                    "{n} runs, delay {delay}, lifetime {tau}: {:.0} ± {:.0}, delay {:.0} ± {:.0}, {off:.2} errors",
                    l.lifetime, l.lifetime_error, l.delay, l.delay_error
                );
                assert!(off.abs() <= 3.0, "{off}");
                // An error that says something: under half the lifetime.
                assert!(l.lifetime_error < 0.5 * tau);
            }
        }
        let runs = hops(&mut ChaCha8Rng::seed_from_u64(1), 40, 0.0, 800.0, &t);
        assert_eq!(lifetime(&t, &runs, 7, 50), lifetime(&t, &runs, 7, 50));
        assert_ne!(lifetime(&t, &runs, 7, 50), lifetime(&t, &runs, 8, 50));
    }

    /// Refused: a fall of 19 % (21 % is fitted), one run, and two runs of
    /// which one never leaves the state, whose resamples can hold it alone.
    #[test]
    fn a_lifetime_that_would_be_an_extrapolation_is_refused() {
        let t: Vec<f64> = (0..50).map(f64::from).collect();
        let fallen = |by: f64| -> Vec<f64> {
            let k = -(1.0 - by).ln() / 49.0;
            t.iter().map(|t| (-k * t).exp()).collect()
        };
        let two = |by| vec![fallen(by), fallen(by)];
        let why = lifetime(&t, &two(0.19), 0, 20).unwrap_err();
        assert!(why.contains("fell by 19.0 %"), "{why}");
        assert!(lifetime(&t, &two(0.21), 0, 20).is_ok());
        let why = lifetime(&t, &[fallen(0.5)], 0, 20).unwrap_err();
        assert!(why.contains("needs two"), "{why}");
        let why = lifetime(&t, &[fallen(0.9), vec![1.0; 50]], 0, 100).unwrap_err();
        assert!(why.contains("do not decay"), "{why}");
    }

    /// The issue's bar on the cone's stored runs: four seeded runs to
    /// t = 500, one of them stopped at t = 200, the state weights of every
    /// point `ensemble::average`'s populations within 1e-12. Each spawn the
    /// checkpoint holds is the outcome's, and at its point the child, which
    /// joined earlier and moved forward again, is at the parent's centre:
    /// the row read is the parent's at the spawn.
    #[test]
    fn a_cone_s_weights_are_its_average_populations() {
        let root = scratch("cone");
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = Cone::STANDARD;
        let settings = Settings {
            mode: Coupling::Vector,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 500.0,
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
        };
        let (mut dirs, mut runs, mut found) = (vec![], vec![], 0);
        for k in 0..4_u64 {
            let mut s = Surrogate::new(model, Signs::Seeded(6228 + k));
            let g = run::wigner(&mut ChaCha8Rng::seed_from_u64(6228 + k), &packet);
            let basis = run::alone(&mut s, g, 1, &[model.mass(); 2], 2, &settings).unwrap();
            let dir = root.join(format!("sample-{k}"));
            let files = Files {
                dir: dir.clone(),
                every: 25,
                stop: (k == 3).then_some(100),
                ..Default::default()
            };
            let ended = run::start(&mut s, basis, 2, &settings, &files).unwrap();
            let r = read(&dir, 2, &[]).unwrap();
            let (spawned, all) = spawns(&dir).unwrap();
            assert!(!all);
            if let Ended::Done(o) = &ended {
                assert_eq!(spawned.len(), o.spawns.len());
                fs::write(
                    dir.join(OUTCOME),
                    format!(
                        "spawns {}\n{}\n",
                        o.spawns.len(),
                        o.spawns
                            .iter()
                            .map(spawn_line)
                            .collect::<Vec<_>>()
                            .join("\n")
                    ),
                )
                .unwrap();
                assert_eq!(
                    spawns(&dir).unwrap(),
                    (spawned.clone(), true),
                    "from the outcome's lines"
                );
            }
            let tbfs: Vec<Vec<f64>> = fs::read_to_string(dir.join(TBFS))
                .unwrap()
                .lines()
                .skip(1)
                .map(|l| l.split(' ').map(|x| x.parse().unwrap()).collect())
                .collect();
            for s in &spawned {
                let (p, at) = parent(&r, s, &[]).expect("a final point");
                let t = r.points[p].0;
                assert_eq!(t, s.time);
                assert_ne!(at.state, s.state);
                let centre = |i: usize| {
                    let row = tbfs.iter().find(|x| x[0] == t && x[1] == i as f64);
                    row.expect("a row")[4..6].to_vec()
                };
                for (a, b) in centre(s.parent).iter().zip(centre(s.child)) {
                    assert!((a - b).abs() < 1e-9, "{s:?}: {a} against {b}");
                }
                found += 1;
            }
            dirs.push(dir);
            runs.push(r);
        }
        assert!(found > 5, "{found} spawns");
        let average = ensemble::average(&dirs).unwrap();
        assert_eq!((average[0].runs, average[250].runs), (4, 3));
        let rows = moments(&runs, &average, &[]).unwrap();
        assert_eq!(rows.len(), 2 * 251);
        let mut worst: f64 = 0.0;
        for (i, r) in rows.iter().enumerate() {
            let a = &average[i / 2];
            assert_eq!((r.t, r.runs, r.state), (a.t, a.runs, i % 2));
            worst = worst.max((r.weight - a.mean[r.state]).abs());
        }
        println!("{found} spawns; weights against the average: {worst:e}");
        assert!(worst <= 1e-12, "{worst:e}");
        fs::remove_dir_all(&root).unwrap();
    }

    /// The whole report of two hand-written runs of a four-atom molecule:
    /// the config's coordinates, their histogram, the spawn's row at its
    /// parent, the lifetime's refusal; another version of the amplitudes
    /// file is refused naming it, and so is a coordinate past the atoms.
    #[test]
    fn a_report_of_hand_written_runs() {
        let root = scratch("report");
        let text = |bonds: &str| {
            format!(
                "[system]\natoms = [\"C\", \"O\", \"H\", \"H\"]\nbasis = \"sto-3g\"\nncas = 2\n\
                 nelecas = 2\nstates = 2\n[dynamics]\ninitial_state = 1\ndt = 1.0\ntime = 1.0\n\
                 [sampling]\nhessian = \"none\"\nseed = 0\n[output]\ndir = \"runs\"\n\
                 [analysis]\nbonds = {bonds}\nhistogram = 2\n"
            )
        };
        let config = Config::parse(&text("[[0, 1]]"), &root).unwrap();
        // A molecule whose bond 0–1 is `r`, its energies 0.1 and 0.35.
        let tbf = |t: u8, i: u8, state: u8, r: f64| {
            format!(
                "{t}e0 {i} {state} 0e0 0 0 0 {r} 0 0 0 1 0 0 0 1{} 0.1 0.35\n",
                " 0".repeat(12)
            )
        };
        let write = |dir: &Path, pops: &str, tbfs: String, amplitudes: &str| {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join(POPULATIONS), pops).unwrap();
            fs::write(dir.join(TBFS), tbfs).unwrap();
            fs::write(
                dir.join(AMPLITUDES),
                format!("{AMPLITUDES_HEADER}\n{amplitudes}"),
            )
            .unwrap();
        };
        let dirs = [root.join("sample-0"), root.join("sample-1")];
        write(
            &dirs[0],
            "0e0 1 0 1\n1e0 1 0.25 0.75\n",
            tbf(0, 0, 1, 2.0) + &tbf(1, 0, 1, 2.5) + &tbf(1, 1, 0, 2.5),
            "0e0 0 1 1 0 1\n1e0 0 1 0 0 0.75\n1e0 1 0 0 0 0.25\n",
        );
        fs::write(
            dirs[0].join(OUTCOME),
            "spawns 1\nspawn t 1e0 joined 0e0 parent 0 child 1 state 0\n",
        )
        .unwrap();
        write(
            &dirs[1],
            "0e0 1 0 1\n1e0 1 0 1\n",
            tbf(0, 0, 1, 3.0) + &tbf(1, 0, 1, 6.0),
            "0e0 0 1 1 0 1\n1e0 0 1 1 0 1\n",
        );
        let out = report(&config, &dirs).unwrap();
        println!("{out}");
        for line in [
            "# coordinates of 2 runs: t runs state weight mean[bond_0_1/bohr] spread[bond_0_1/bohr]",
            "0e0 2 0 0.000000e0 - -",
            "0e0 2 1 1.000000e0 2.500000 0.500000",
            "1e0 2 0 1.250000e-1 2.500000 0.000000",
            // (0.75·2.5 + 6)/1.75 and √(0.75·1/1.75²)·3.5.
            "1e0 2 1 8.750000e-1 4.500000 1.732051",
            "1e0 1 bond_0_1/bohr 2.000000 4.000000 3.750000e-1",
            "1e0 1 bond_0_1/bohr 4.000000 6.000000 5.000000e-1",
            "sample-0 1e0 0e0 0 1 1->0 1e0 2.500000e-1 2.500000",
        ] {
            assert!(out.lines().any(|l| l == line), "no line {line:?}");
        }
        assert!(out.contains("# sample-1: its spawns are not known: "));
        assert!(out.contains("# lifetime of state 1: refused: the population fell by 12.5 %"));

        let why = Config::parse(&text("[[0, 4]]"), &root)
            .unwrap_err()
            .to_string();
        assert!(why.contains("analysis.bonds [0, 4]: no atom 4"), "{why}");
        let why = Config::parse(&text("[[1, 1]]"), &root)
            .unwrap_err()
            .to_string();
        assert!(why.contains("named twice"), "{why}");
        fs::write(
            dirs[1].join(AMPLITUDES),
            "# fb-aims-amplitudes 2: t tbf state c_re c_im weight\n",
        )
        .unwrap();
        let why = report(&config, &dirs).unwrap_err();
        assert!(
            why.contains("sample-1") && why.contains("amplitudes 2"),
            "{why}"
        );
        fs::remove_dir_all(&root).unwrap();
    }

    /// The cone with a third coordinate nothing depends on: one atom's three,
    /// so that `report` can read the runs.
    struct Atom(Cone);

    impl Diabatic for Atom {
        fn dim(&self) -> usize {
            3
        }
        fn mass(&self) -> f64 {
            self.0.mass()
        }
        fn w(&self, r: &[f64]) -> [[f64; 2]; 2] {
            self.0.w(&r[..2])
        }
        fn grad_w(&self, r: &[f64]) -> Vec<[[f64; 2]; 2]> {
            let mut g = self.0.grad_w(&r[..2]);
            g.push([[0.0; 2]; 2]);
            g
        }
    }

    /// #6846: `aims analyze` over a run by a file's settings with a removal and a
    /// relabelling, both between the time its child joined and the spawn's. TBF 0
    /// is dead, 26 bohr off, and removed at the first point the rebuild lets it;
    /// TBF 1 passes the intersection, goes from S1 to S0, and spawns, being by
    /// then TBF 0 of the files.
    ///
    /// At every point the shares by state sum to the norm, and the norm and what
    /// was pruned to 1 within the run's drift; a TBF counts on the state it is
    /// on there. The spawn is read at the parent. It is the same from the
    /// outcome's lines as from the checkpoint. Averaged with the run of the
    /// same start without the key, whose file has no such column, the pruned
    /// norm is half as large, and the two still make 1.
    #[test]
    fn a_run_with_a_removal_and_a_relabelling_is_read_as_it_was() {
        let root = scratch("removal");
        let with = |keys: &str| {
            let text = format!(
                "[system]\natoms = [\"X\"]\nbasis = \"none\"\nncas = 2\nnelecas = 2\nstates = 2\n\
                 [dynamics]\ninitial_state = 1\ndt = 2.0\ntime = 600.0\nflip = \"follow\"\n\
                 spawn_threshold = 1e-6\ncap = 3\n{keys}\n\
                 [sampling]\nhessian = \"none\"\nseed = 0\n[output]\ndir = \"runs\"\n"
            );
            Config::parse(&text, &root).unwrap()
        };
        let config = with("prune = { time = 229.0 }");
        let go = |name: &str, settings: &Settings| {
            let mut s = Surrogate::new(Atom(Cone::STANDARD), Signs::Seeded(6846));
            let mut placed = |x: f64, y: f64, p: f64| {
                let g = Gaussian::new(vec![x, y, 0.0], vec![p, 0.0, 0.0], 0.0, vec![0.5; 3]);
                let b = run::alone(&mut s, g, 1, &[2000.0; 3], 2, settings).unwrap();
                b.tbfs()[0].clone()
            };
            let tbfs = vec![placed(-30.0, 0.0, 0.0), placed(-4.01, 5e-4, 20.0)];
            let c = [1e-2, 0.9999_f64.sqrt()].map(|c| Complex64::new(c, 0.0));
            let basis = Basis::new(tbfs, c.into(), settings.mode)
                .with_substeps(settings.substeps)
                .with_propagator(settings.propagator)
                .with_flip(settings.flip);
            let files = Files {
                dir: root.join(name),
                every: 50,
                stop: None,
                ..Default::default()
            };
            match run::start_overlapping(&mut s, basis, 2, settings, &files).unwrap() {
                Ended::Done(o) => o,
                Ended::Stopped { .. } => panic!("no stop was set"),
            }
        };
        let o = go("sample-0", &config.settings());
        let dir = root.join("sample-0");
        let ([s, ..], [r]) = (&o.spawns[..], &o.removals[..]) else {
            panic!("{:?}, {:?}", o.spawns, o.removals);
        };
        println!(
            "{} spawns, {s:?}\n{r:?}\ndrift {:e}",
            o.spawns.len(),
            o.norm_drift
        );
        assert_eq!((s.parent, &r.dropped), (1, &vec![0]));
        assert!(s.joined < r.time && r.time < s.time);

        // The relabelling, in the files, by the spawn too.
        let read = read(&dir, 3, &[]).unwrap();
        let state = |t: f64, i: usize| {
            let (_, tbfs) = read.points.iter().find(|(u, _)| *u == t).unwrap();
            tbfs[i].state
        };
        let flipped = (read.points.iter())
            .position(|(t, tbfs)| *t > r.time && tbfs[0].state == 0)
            .expect("a relabelling");
        let flipped = read.points[flipped].0;
        assert!(r.time < flipped && flipped <= s.time);
        assert_eq!((state(0.0, 0), state(0.0, 1)), (1, 1));
        println!("relabelled at t = {flipped}");

        let table = |out: &str, name: &str| -> Vec<Vec<f64>> {
            out.lines()
                .skip_while(|l| !l.starts_with(name))
                .skip(1)
                .take_while(|l| !l.is_empty() && !l.starts_with('#'))
                .map(|l| l.split(' ').map(|x| x.parse().unwrap()).collect())
                .collect()
        };
        let out = report(&config, std::slice::from_ref(&dir)).unwrap();
        assert!(out.contains("# norm: t runs norm pruned norm+pruned share[S0] share[S1]\n"));
        let (norms, weights) = (table(&out, "# norm"), table(&out, "# coordinates"));
        assert_eq!((norms.len(), weights.len()), (301, 602));
        let bar = o.norm_drift + 2e-12;
        for (p, x) in norms.iter().enumerate() {
            let [t, _, norm, pruned, all, s0, s1] = x[..] else {
                panic!("{x:?}");
            };
            assert!((s0 + s1 - norm).abs() <= 2e-12, "{x:?}");
            assert!((all - 1.0).abs() <= bar, "{x:?}");
            assert_eq!(pruned > 0.0, t >= r.time, "{x:?}");
            for (state, share) in [s0, s1].into_iter().enumerate() {
                let w = weights[2 * p + state][3];
                assert!((w * norm - share).abs() <= 1e-6, "{x:?}: {w}");
            }
        }
        // Without what was pruned the bar does not hold.
        assert!((norms[300][2] - 1.0).abs() > 10.0 * bar);

        // Read at the parent, TBF 0 there, on the state it went to.
        let (spawned, _) = spawns(&dir).unwrap();
        let from = parent(&read, &spawned[0], &removals(&dir).unwrap()).unwrap();
        assert_eq!(from.1, read.points[from.0].1[0]);
        assert_eq!((from.1.state, s.state), (0, 1));
        let row = format!(
            "sample-0 {:e} {:e} 1 2 {}->{} ",
            s.time,
            s.joined,
            1 - s.state,
            s.state
        );
        assert!(out.contains(&row), "no {row:?}");

        let text = format!(
            "spawns {}\n{}\npruned {:e}\nremovals 1\n{}\n",
            o.spawns.len(),
            o.spawns
                .iter()
                .map(spawn_line)
                .collect::<Vec<_>>()
                .join("\n"),
            o.pruned,
            removal_line(r)
        );
        fs::write(dir.join(OUTCOME), text).unwrap();
        let listed = report(&config, std::slice::from_ref(&dir)).unwrap();
        let line = "# sample-0: its checkpoint's spawns, none after it\n";
        assert!(out.contains(line) && listed == out.replace(line, ""));

        // Beside a run of the older file, without the column.
        go("sample-1", &with("").settings());
        let dirs = [dir, root.join("sample-1")];
        let rows = ensemble::average(&dirs).unwrap();
        let last = rows.last().unwrap();
        assert_eq!(last.pruned, Some(o.pruned / 2.0));
        assert!((last.norm + o.pruned / 2.0 - 1.0).abs() <= bar);
        assert_eq!(ensemble::average(&dirs[1..]).unwrap()[300].pruned, None);
        let out = report(&with(""), &dirs[1..]).unwrap();
        assert!(!out.contains("# norm"));
        fs::remove_dir_all(&root).unwrap();
    }

    /// A spawn within a refined interval is read at the last point before it;
    /// where the parent is still on the child's state there, it has gone over by
    /// the spawn, and is given the next point's.
    #[test]
    fn a_parent_relabelled_within_a_refined_interval() {
        let on = |state: usize| Seen {
            state,
            weight: 1.0,
            energies: vec![0.1, 0.35],
            values: vec![],
        };
        let run = Run {
            dir: PathBuf::new(),
            points: vec![(0.0, vec![on(1)]), (1.0, vec![on(0)])],
        };
        let spawned = |time: f64, state: usize| Spawned {
            time,
            joined: 0.0,
            parent: 0,
            child: 1,
            state,
        };
        let state = |time: f64, to: usize| {
            let (p, x) = parent(&run, &spawned(time, to), &[]).unwrap();
            (p, x.state)
        };
        assert_eq!(state(0.5, 0), (0, 1));
        assert_eq!(state(0.5, 1), (0, 0));
        assert_eq!(state(1.0, 1), (1, 0));
    }

    /// A populations file is read by its header's columns, one without a header
    /// as a run's without pruning, and one with a column unknown is refused.
    #[test]
    fn populations_are_read_by_their_header() {
        let dir = scratch("header");
        let read = |text: &str| {
            fs::write(dir.join(POPULATIONS), text).unwrap();
            ensemble::populations(&dir)
        };
        let point = |pruned, states: &[f64]| ensemble::Point {
            t: 0.0,
            norm: 0.75,
            pruned,
            states: states.into(),
        };
        let row = "0e0 0.75 0.25 0.5 0.5\n";
        let three = point(None, &[0.25, 0.5, 0.5]);
        assert_eq!(read(row).unwrap(), std::slice::from_ref(&three));
        let old = "# t norm populations (divided by the norm)\n";
        assert_eq!(read(&format!("{old}{row}")).unwrap(), [three]);
        let new = "# t norm pruned populations (divided by the norm)\n";
        let two = point(Some(0.25), &[0.5, 0.5]);
        assert_eq!(read(&format!("{new}{row}")).unwrap(), [two]);
        let why = read(&format!("{new}0e0 0.75 0.25\n")).unwrap_err();
        assert!(why.contains("line 2"), "{why}");
        let why = read(&format!("# t norm lost populations\n{row}")).unwrap_err();
        assert!(why.contains("line 1") && why.contains("lost"), "{why}");
        fs::remove_dir_all(&dir).unwrap();
    }
}
