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

use std::path::PathBuf;
use std::process::exit;
use std::time::Instant;

use fb_aims::grid::{Axis, Packet, Wavepacket};
use fb_aims::model::Lvc;
use fb_aims::run::pool;
use num_complex::Complex64;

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

/// One time of a curve.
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

/// The curve to row `rows`, or to the last before the grid's edge refuses it.
fn curve(model: &Lvc, frozen: bool, points: [usize; 4], dt: f64, rows: usize) -> Vec<Row> {
    let bounds = if frozen { FROZEN } else { ADIABATIC };
    let axes: Vec<Axis> = (bounds.iter().zip(points))
        .map(|(&(min, max, ..), n)| Axis { min, max, n })
        .collect();
    let clock = Instant::now();
    let packet = Packet {
        state: 1,
        centre: vec![0.0; 4],
        momentum: vec![0.0; 4],
        alpha: vec![0.5; 4],
    };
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (command, threads) = match args[..] {
        [ref command @ .., "--threads", n] => (command, n.parse().ok()),
        ref command => (command, Some(0)),
    };
    match (command, threads) {
        (["grid", start @ ("frozen" | "adiabatic")], Some(n)) => pool(n).install(|| grid(start)),
        (["starts"], Some(_)) => starts(),
        _ => {
            eprintln!("usage: bath grid frozen | adiabatic [--threads n]\n       bath starts");
            exit(2);
        }
    }
}
