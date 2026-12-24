//! An ensemble's average: each state's population over the runs, point by
//! point, with its standard error (README, "The `aims` binary").
//!
//! A run is a directory holding `fb_aims::run::POPULATIONS`, whose lines are
//! `t`, the norm, what was pruned by then if the run prunes (its header says
//! so), and each state's population over the norm. At each point
//! the average is over the runs that reached it, so a run that stopped
//! early (a CASSCF that did not converge) counts until it stopped.

use std::fs;
use std::path::{Path, PathBuf};

use fb_aims::run::POPULATIONS;

/// One point of the average.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// The time, a.u.
    pub t: f64,
    /// The runs that reached it.
    pub runs: usize,
    /// Each state's mean population.
    pub mean: Vec<f64>,
    /// Its standard error, `s / √n` with the sample deviation `s` (n − 1 in
    /// its denominator); `NaN` for one run.
    pub error: Vec<f64>,
    /// The mean norm.
    pub norm: f64,
    /// The mean of what was pruned, a run without pruning taken at 0, so that
    /// `norm + pruned` is the mean of the norms the runs would have; `None`
    /// where none of them prunes.
    pub pruned: Option<f64>,
    /// Each state's mean population not divided by the norm: they sum to `norm`.
    pub shares: Vec<f64>,
}

/// One point of a run's populations file.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub t: f64,
    /// The norm `c†Sc`.
    pub norm: f64,
    /// `fb_aims::run::Outcome::pruned` by then, in a run that prunes.
    pub pruned: Option<f64>,
    /// Each state's population over the norm.
    pub states: Vec<f64>,
}

/// Whether the header `line` of a populations file has the pruned column:
/// its names before `populations` are `t norm` or `t norm pruned`. `None` if
/// they are neither.
fn pruning(line: &str) -> Option<bool> {
    let names = line.trim_start_matches('#').split_whitespace();
    let names: Vec<&str> = names.take_while(|n| *n != "populations").collect();
    match names[..] {
        ["t", "norm"] => Some(false),
        ["t", "norm", "pruned"] => Some(true),
        _ => None,
    }
}

/// The populations file of the run in `dir`, its columns by its header; a
/// file without one is a run's without pruning.
pub fn populations(dir: &Path) -> Result<Vec<Point>, String> {
    let path = dir.join(POPULATIONS);
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut points = vec![];
    let mut prunes = false;
    for (k, line) in text.lines().enumerate() {
        let bad = || format!("{}, line {}: {line:?}", path.display(), k + 1);
        if line.starts_with('#') {
            prunes = pruning(line).ok_or_else(|| format!("{}: unknown columns", bad()))?;
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let values: Vec<f64> = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad())?;
        let first = 2 + usize::from(prunes);
        if values.len() <= first {
            return Err(bad());
        }
        points.push(Point {
            t: values[0],
            norm: values[1],
            pruned: prunes.then(|| values[2]),
            states: values[first..].to_vec(),
        });
    }
    Ok(points)
}

/// The average of the runs in `dirs`, at every point any of them reached.
/// Runs must share their times and their states' count: a point whose `t`
/// differs from the first run's at it is refused, naming the run.
pub fn average(dirs: &[PathBuf]) -> Result<Vec<Row>, String> {
    let runs = dirs
        .iter()
        .map(|d| populations(d))
        .collect::<Result<Vec<_>, _>>()?;
    let longest = runs.iter().map(Vec::len).max().unwrap_or(0);
    let mut rows = Vec::with_capacity(longest);
    for p in 0..longest {
        let at: Vec<(&Path, &Point)> = dirs
            .iter()
            .zip(&runs)
            .filter_map(|(d, r)| r.get(p).map(|x| (d.as_path(), x)))
            .collect();
        let (
            first,
            Point {
                t, states: pops, ..
            },
        ) = at[0];
        for (d, x) in &at[1..] {
            if x.t != *t || x.states.len() != pops.len() {
                return Err(format!(
                    "{}: point {p} is t = {} with {} states, {}'s t = {t} with {}",
                    d.display(),
                    x.t,
                    x.states.len(),
                    first.display(),
                    pops.len()
                ));
            }
        }
        let n = at.len() as f64;
        let mean: Vec<f64> = (0..pops.len())
            .map(|s| at.iter().map(|(_, x)| x.states[s]).sum::<f64>() / n)
            .collect();
        let mean_of = |f: &dyn Fn(&Point) -> f64| at.iter().map(|(_, x)| f(x)).sum::<f64>() / n;
        let error = (0..pops.len())
            .map(|s| {
                let squares: f64 = (at.iter())
                    .map(|(_, x)| (x.states[s] - mean[s]).powi(2))
                    .sum();
                (squares / (n - 1.0)).sqrt() / n.sqrt()
            })
            .map(|e| if at.len() > 1 { e } else { f64::NAN })
            .collect();
        rows.push(Row {
            t: *t,
            runs: at.len(),
            mean,
            error,
            norm: mean_of(&|x| x.norm),
            pruned: (at.iter().any(|(_, x)| x.pruned.is_some()))
                .then(|| mean_of(&|x| x.pruned.unwrap_or(0.0))),
            shares: (0..pops.len())
                .map(|s| mean_of(&|x| x.norm * x.states[s]))
                .collect(),
        });
    }
    Ok(rows)
}
