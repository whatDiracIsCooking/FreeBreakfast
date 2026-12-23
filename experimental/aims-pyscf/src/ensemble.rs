//! An ensemble's average: each state's population over the runs, point by
//! point, with its standard error (README, "The `aims` binary").
//!
//! A run is a directory holding `fb_aims::run::POPULATIONS`, whose lines are
//! `t`, the norm and each state's population over the norm. At each point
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
}

/// The populations file of the run in `dir`: per point, `t` and each
/// state's population.
pub fn populations(dir: &Path) -> Result<Vec<(f64, Vec<f64>)>, String> {
    let path = dir.join(POPULATIONS);
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut points = vec![];
    for (k, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let bad = || format!("{}, line {}: {line:?}", path.display(), k + 1);
        let values: Vec<f64> = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad())?;
        if values.len() < 3 {
            return Err(bad());
        }
        points.push((values[0], values[2..].to_vec()));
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
        let at: Vec<(&Path, &(f64, Vec<f64>))> = dirs
            .iter()
            .zip(&runs)
            .filter_map(|(d, r)| r.get(p).map(|x| (d.as_path(), x)))
            .collect();
        let (first, (t, pops)) = at[0];
        for (d, (u, q)) in &at[1..] {
            if u != t || q.len() != pops.len() {
                return Err(format!(
                    "{}: point {p} is t = {u} with {} states, {}'s t = {t} with {}",
                    d.display(),
                    q.len(),
                    first.display(),
                    pops.len()
                ));
            }
        }
        let n = at.len() as f64;
        let mean: Vec<f64> = (0..pops.len())
            .map(|s| at.iter().map(|(_, (_, q))| q[s]).sum::<f64>() / n)
            .collect();
        let error = (0..pops.len())
            .map(|s| {
                let squares: f64 = at.iter().map(|(_, (_, q))| (q[s] - mean[s]).powi(2)).sum();
                (squares / (n - 1.0)).sqrt() / n.sqrt()
            })
            .map(|e| if at.len() > 1 { e } else { f64::NAN })
            .collect();
        rows.push(Row {
            t: *t,
            runs: at.len(),
            mean,
            error,
        });
    }
    Ok(rows)
}
