//! How fast ethylene's Boys diabats turn beside the seam, against the
//! coupling a spawning run needs (README, "Boys diabats along a passage").
//!
//! ```text
//! cargo run --release --locked --bin diabats -- run --out <file>
//!     [--states 2] [--dt 5] [--before 15] [--time 120] [--frame space]
//!     [--threads 2]
//! cargo run --release --locked --bin diabats -- report <file>...
//! ```
//!
//! `run` is one TBF on S1 of SA-CASSCF(2,2)/6-31G* over `--states` singlets,
//! from `--before` a.u. ahead of `spawning::beside_seam`'s start (its momentum
//! reversed and the TBF run back) to `--time` past it. A line per point goes to
//! `--out`, everything `report` reads: the dipole matrices, the overlap with
//! the last point, the couplings along the velocity, the centre and the
//! momentum, all in the TBF's signs. `--frame` is where the overlap and the
//! coupling hold the orbitals (`space` or `follow`); the diabats have none.
//! `report` calls no PySCF: `fb_aims::boys` on the stored dipoles, and per
//! step and pair of states three rates of one meaning, `⟨φ_I|φ̇_J⟩`.

use std::error::Error;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use fb_aims::basis::npi;
use fb_aims::boys::{self, Diabats};
use fb_aims::gaussian::Gaussian;
use fb_aims::initial::Widths;
use fb_aims::trajectory::Tbf;
use fb_aims_pyscf::electronic::SaCasscf;
use fb_aims_pyscf::trajectory::per_coordinate;
use fb_aims_pyscf::{Converged, Frame, Problem, Pyscf, Settings, ethylene, hessian, spawning};

const USAGE: &str = "usage: diabats run --out FILE [--states N] [--dt T] [--before T] [--time T] \
                     [--frame space|follow] [--threads N]\n       diabats report FILE...";

/// The TBF's state: S1.
const STATE: usize = 1;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match args.split_first() {
        Some((command, rest)) if command == "run" => parse(rest).and_then(|args| run(&args)),
        Some((command, files)) if command == "report" && !files.is_empty() => {
            files.iter().try_for_each(|file| {
                let points = read(&std::fs::read_to_string(file)?)?;
                print!("{file}\n{}", report(&points)?);
                Ok(())
            })
        }
        _ => Err(USAGE.into()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("diabats: {err}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    out: String,
    states: usize,
    dt: f64,
    before: f64,
    time: f64,
    frame: Frame,
    threads: usize,
}

fn parse(args: &[String]) -> Result<Args, Box<dyn Error>> {
    let mut made = Args {
        out: String::new(),
        states: 2,
        dt: 5.0,
        before: 15.0,
        time: 120.0,
        frame: Frame::Space,
        threads: 2,
    };
    for pair in args.chunks(2) {
        let [flag, value] = pair else {
            return Err(format!("{} needs a value", pair[0]).into());
        };
        match flag.as_str() {
            "--out" => made.out.clone_from(value),
            "--states" => made.states = value.parse()?,
            "--dt" => made.dt = value.parse()?,
            "--before" => made.before = value.parse()?,
            "--time" => made.time = value.parse()?,
            "--threads" => made.threads = value.parse()?,
            "--frame" if value == "space" => made.frame = Frame::Space,
            "--frame" if value == "follow" => made.frame = Frame::Follow,
            _ => return Err(format!("{flag} {value}: unknown\n{USAGE}").into()),
        }
    }
    if made.out.is_empty() || made.states < 2 || made.threads == 0 {
        return Err(USAGE.into());
    }
    if !(made.dt > 0.0 && made.before >= 0.0 && made.time > 0.0) {
        return Err("dt and time must be positive, before not negative".into());
    }
    Ok(made)
}

fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    let began = Instant::now();
    let problem = Problem {
        nstates: args.states,
        ..ethylene::problem()
    };
    let pyscf = Pyscf::new()?;
    let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols)?);
    let widths = Widths::default().per_coordinate(&problem.symbols)?;
    let settings = Settings {
        threads: args.threads,
        frame: args.frame,
        ..Settings::default()
    };
    let mut backend = SaCasscf::new(pyscf, problem, settings);

    let reversed = |g: &Gaussian| {
        let momentum = g.momentum.iter().map(|p| -p).collect();
        Gaussian::new(g.centre.clone(), momentum, 0.0, g.width.clone())
    };
    let (x, p) = spawning::beside_seam(&masses);
    let mut start = Gaussian::new(x, p, 0.0, widths);
    let steps = |time: f64| (time / args.dt).round() as usize;
    let before = steps(args.before);
    if before > 0 {
        let mut back = Tbf::new(&mut backend, reversed(&start), STATE, &masses, Vec::new())?;
        for _ in 0..before {
            back.step(&mut backend, args.dt)?;
        }
        start = reversed(back.gaussian());
    }

    let pairs = pairs(args.states);
    let mut out = File::create(&args.out)?;
    let mut tbf = Tbf::new(&mut backend, start, STATE, &masses, pairs)?;
    let e0 = tbf.energy();
    for n in 0..=before + steps(args.time) {
        if n > 0 {
            tbf.step(&mut backend, args.dt)?;
        }
        let t = (n as f64 - before as f64) * args.dt;
        let line = Point::of(t, &tbf, &backend)?.line();
        writeln!(out, "{line}")?;
        out.flush()?;
    }
    println!(
        "{} points, {:.1} s, {} cold retries, energy {:+.2e} hartree over the run",
        before + steps(args.time) + 1,
        began.elapsed().as_secs_f64(),
        backend.retries(),
        tbf.energy() - e0
    );
    Ok(())
}

/// The pairs `I < J`, in the order a point lists its couplings.
fn pairs(states: usize) -> Vec<(usize, usize)> {
    (0..states)
        .flat_map(|i| (i + 1..states).map(move |j| (i, j)))
        .collect()
}

/// One stored point, in the TBF's signs.
#[derive(Clone, Debug, PartialEq)]
struct Point {
    t: f64,
    energies: Vec<f64>,
    /// The x, y and z dipole matrices.
    dipoles: Vec<Vec<Vec<f64>>>,
    /// The state overlap from the last point to this one; the identity at the
    /// first.
    overlap: Vec<Vec<f64>>,
    /// `d_IJ · v` for each of [`pairs`].
    couplings: Vec<f64>,
    centre: Vec<f64>,
    momentum: Vec<f64>,
}

impl Point {
    fn of(t: f64, tbf: &Tbf<Converged>, backend: &SaCasscf) -> Result<Self, Box<dyn Error>> {
        let (point, signs) = (tbf.point(), tbf.signs());
        let n = signs.len();
        let stack = backend.pyscf().dipoles(backend.problem(), tbf.carried())?;
        let signed = |data: &[f64]| -> Vec<Vec<f64>> {
            let element = |i: usize, j: usize| signs[i] * data[i * n + j] * signs[j];
            (0..n)
                .map(|i| (0..n).map(|j| element(i, j)).collect())
                .collect()
        };
        let velocity = tbf.motion().velocity;
        let along = |d: &[f64]| d.iter().zip(&velocity).map(|(d, v)| d * v).sum();
        let identity = |i: usize| (0..n).map(|j| f64::from(i == j)).collect();
        Ok(Self {
            t,
            energies: point.energies.clone(),
            dipoles: stack.iter().map(|m| signed(&m.data)).collect(),
            overlap: point
                .overlap
                .clone()
                .unwrap_or_else(|| (0..n).map(identity).collect()),
            couplings: point.couplings.iter().map(|(_, _, d)| along(d)).collect(),
            centre: tbf.gaussian().centre.clone(),
            momentum: tbf.gaussian().momentum.clone(),
        })
    }

    /// The point as `N t E… μ… S… d·v… R… P…`, each number as the shortest
    /// text that reads back to it.
    fn line(&self) -> String {
        let mut out = self.energies.len().to_string();
        let numbers = std::iter::once(&self.t)
            .chain(&self.energies)
            .chain(self.dipoles.iter().flatten().flatten())
            .chain(self.overlap.iter().flatten())
            .chain(&self.couplings)
            .chain(&self.centre)
            .chain(&self.momentum);
        for x in numbers {
            write!(out, " {x:e}").expect("a String takes any text");
        }
        out
    }
}

/// A run's points, from the text `run` wrote.
fn read(text: &str) -> Result<Vec<Point>, String> {
    let point = |line: &str| -> Option<Point> {
        let mut words = line.split_whitespace();
        let n: usize = words.next()?.parse().ok()?;
        let x: Vec<f64> = words.map(|w| w.parse().ok()).collect::<Option<_>>()?;
        let mut rest = x.as_slice();
        let mut take = |count: usize| -> Option<Vec<f64>> {
            let (head, tail) = rest.split_at_checked(count)?;
            rest = tail;
            Some(head.to_vec())
        };
        let rows = |x: Vec<f64>| x.chunks(n).map(<[f64]>::to_vec).collect::<Vec<_>>();
        let made = Point {
            t: take(1)?[0],
            energies: take(n)?,
            dipoles: (0..3)
                .map(|_| take(n * n).map(rows))
                .collect::<Option<_>>()?,
            overlap: rows(take(n * n)?),
            couplings: take(n * (n - 1) / 2)?,
            centre: take(18)?,
            momentum: take(18)?,
        };
        rest.is_empty().then_some(made)
    };
    text.lines()
        .enumerate()
        .map(|(n, line)| point(line).ok_or_else(|| format!("line {} is not a point", n + 1)))
        .collect()
}

/// One step of a pair of states: the three mean rates over it.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// The step's middle.
    t: f64,
    /// The two states' gap, the ends' mean, hartree.
    gap: f64,
    /// `d_IJ · v`, by the cubic through the four points about the step (the
    /// ends' mean at the run's two ends).
    vector: f64,
    /// The norm-preserving interpolation of the state overlap.
    overlap: f64,
    /// The same of `U(t) U(t + dt)ᵀ`.
    boys: f64,
}

/// The steps of each pair, and per step the smallest overlap of a diabat with
/// its last self and the smallest distance of two diabats' dipoles.
struct Passage {
    pairs: Vec<((usize, usize), Vec<Step>)>,
    followed: Vec<f64>,
    apart: Vec<f64>,
}

fn analyse(points: &[Point]) -> Result<Passage, Box<dyn Error>> {
    if points.len() < 2 {
        return Err("a run of under two points".into());
    }
    let mut diabats: Vec<Diabats> = Vec::new();
    let (mut followed, mut apart) = (Vec::new(), Vec::new());
    for point in points {
        let fresh = boys::maximize(&point.dipoles)?;
        let made = match diabats.last() {
            None => fresh,
            Some(last) => {
                let (made, matched) = fresh.following(last, &point.overlap);
                followed.push(matched);
                apart.push(separation(&point.dipoles, &made));
                made
            }
        };
        diabats.push(made);
    }
    let steps = |k: usize, (i, j): (usize, usize)| -> Vec<Step> {
        let dv = |n: usize| points[n].couplings[k];
        let gap = |n: usize| points[n].energies[j] - points[n].energies[i];
        (0..points.len() - 1)
            .map(|n| {
                let (a, b) = (&points[n], &points[n + 1]);
                let dt = b.t - a.t;
                let vector = if n == 0 || n + 2 == points.len() {
                    0.5 * (dv(n) + dv(n + 1))
                } else {
                    (13.0 * (dv(n) + dv(n + 1)) - dv(n - 1) - dv(n + 2)) / 24.0
                };
                Step {
                    t: 0.5 * (a.t + b.t),
                    gap: 0.5 * (gap(n) + gap(n + 1)),
                    vector,
                    overlap: npi(&b.overlap, i, j, dt),
                    boys: npi(&boys::turn(&diabats[n], &diabats[n + 1]), i, j, dt),
                }
            })
            .collect()
    };
    let states = points[0].energies.len();
    let all = pairs(states).into_iter().enumerate();
    Ok(Passage {
        pairs: all.map(|(k, pair)| (pair, steps(k, pair))).collect(),
        followed,
        apart,
    })
}

/// The smallest `|μ_AA − μ_BB|` of two diabats, a.u.: what tells them apart.
fn separation(stack: &[Vec<Vec<f64>>], diabats: &Diabats) -> f64 {
    let u = &diabats.u;
    let n = u.len();
    let own = |o: &[Vec<f64>], a: usize| -> f64 {
        let row = |i: usize| (0..n).map(|j| u[i][a] * o[i][j] * u[j][a]).sum::<f64>();
        (0..n).map(row).sum()
    };
    let distance = |a: usize, b: usize| {
        let squares = stack.iter().map(|o| (own(o, a) - own(o, b)).powi(2));
        squares.sum::<f64>().sqrt()
    };
    let all = pairs(n).into_iter().map(|(a, b)| distance(a, b));
    all.fold(f64::INFINITY, f64::min)
}

fn report(points: &[Point]) -> Result<String, Box<dyn Error>> {
    let passage = analyse(points)?;
    let dt = points[1].t - points[0].t;
    let mut out = String::new();
    for ((i, j), steps) in &passage.pairs {
        writeln!(
            out,
            "states {i}, {j}; rates in 1/a.u. of time, the mean over each step of {dt} a.u.\n\
             {:>7} {:>8} {:>11} {:>11} {:>11} {:>10} {:>10} {:>9} {:>6}",
            "t", "gap/eV", "d·v", "overlap", "Boys", "S − d·v", "B − d·v", "followed", "|Δμ|"
        )?;
        for (n, s) in steps.iter().enumerate() {
            let (a, b) = (s.overlap - s.vector, s.boys - s.vector);
            writeln!(
                out,
                "{:>7.1} {:>8.4} {:>11.3e} {:>11.3e} {:>11.3e} {a:>10.1e} {b:>10.1e} {:>9.5} {:>6.3}{}",
                s.t,
                s.gap * fb_aims::model::HARTREE_IN_EV,
                s.vector,
                s.overlap,
                s.boys,
                passage.followed[n],
                passage.apart[n],
                if b.abs() > a.abs() { " *" } else { "" }
            )?;
        }
        let farther = |s: &&Step| (s.boys - s.vector).abs() > (s.overlap - s.vector).abs();
        writeln!(
            out,
            "* the Boys rate is farther from d·v than the overlap's: {} of {} steps\n\
             {:>8} {:>8} {:>10} {:>10} {:>12}",
            steps.iter().filter(farther).count(),
            steps.len(),
            "rate",
            "peak at",
            "height",
            "integral",
            "largest off"
        )?;
        type Rate = (&'static str, fn(&Step) -> f64);
        let rates: [Rate; 3] = [
            ("d·v", |s| s.vector),
            ("overlap", |s| s.overlap),
            ("Boys", |s| s.boys),
        ];
        for (name, of) in rates {
            let peak = steps
                .iter()
                .max_by(|a, b| of(a).abs().total_cmp(&of(b).abs()))
                .expect("a step");
            let integral: f64 = steps.iter().map(|s| dt * of(s)).sum();
            let off = steps.iter().map(|s| (of(s) - s.vector).abs());
            writeln!(
                out,
                "{name:>8} {:>8.1} {:>10.3e} {integral:>10.4} {:>12.2e}",
                peak.t,
                of(peak),
                off.fold(0.0, f64::max)
            )?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation(theta: f64) -> Vec<Vec<f64>> {
        let (s, c) = theta.sin_cos();
        vec![vec![c, s], vec![-s, c]]
    }

    /// A model passage: `φ` turned by `θ(t)` on fixed diabats, `d_01 · v = θ̇`,
    /// and a dipole whose own axes turn by `β(t)` on them.
    fn model(beta: fn(f64) -> f64) -> Vec<Point> {
        let theta = |t: f64| 0.5 * (t / 20.0).atan();
        (-20..=20)
            .map(|n| {
                let t = 5.0 * f64::from(n);
                // Adiabats by diabats, then by the dipole's axes.
                let u = rotation(theta(t) + beta(t));
                let dipole = |q: [f64; 2]| -> Vec<Vec<f64>> {
                    let e = |i: usize, j: usize| (0..2).map(|a| u[i][a] * q[a] * u[j][a]).sum();
                    (0..2).map(|i| (0..2).map(|j| e(i, j)).collect()).collect()
                };
                Point {
                    t,
                    energies: vec![-77.9, -77.8],
                    dipoles: vec![dipole([1.0, -0.5]), dipole([0.0, 0.0]), dipole([0.2, 0.9])],
                    overlap: transposed(rotation(theta(t) - theta(t - 5.0))),
                    couplings: vec![-0.5 / 20.0 / (1.0 + (t / 20.0).powi(2))],
                    centre: vec![0.1; 18],
                    momentum: vec![1.0 / 3.0; 18],
                }
            })
            .collect()
    }

    fn transposed(m: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        vec![vec![m[0][0], m[1][0]], vec![m[0][1], m[1][1]]]
    }

    fn integral(steps: &[Step], of: fn(&Step) -> f64) -> f64 {
        steps.iter().map(|s| 5.0 * of(s)).sum()
    }

    /// A point reads back from its line to the bit; a line cut short, or with
    /// a number too many, is refused by its number.
    #[test]
    fn a_stored_run_reads_back() {
        let points = model(|_| 0.0);
        let lines: Vec<String> = points.iter().map(Point::line).collect();
        assert_eq!(read(&lines.join("\n")).unwrap(), points);
        let short = lines[1].rsplit_once(' ').unwrap().0;
        for bad in [short.to_owned(), format!("{} 1", lines[1])] {
            let text = format!("{}\n{bad}\n", lines[0]);
            assert_eq!(read(&text).unwrap_err(), "line 2 is not a point");
        }
    }

    /// Where the dipole is diagonal in the fixed diabats the Boys rate is the
    /// overlap's to rounding and `d · v` within the cubic's error, all of the
    /// one sign; where its axes turn by `β`, the Boys integral is off by just
    /// that.
    #[test]
    fn the_rates_of_a_model_passage() {
        let made = analyse(&model(|_| 0.0)).unwrap();
        let steps = &made.pairs[0].1;
        assert_eq!(steps.len(), 40);
        for s in steps {
            assert!((s.boys - s.overlap).abs() < 1e-14, "{s:?}");
            assert!((s.boys - s.vector).abs() < 3e-5, "{s:?}");
        }
        assert!(made.followed.iter().all(|m| (m - 1.0).abs() < 1e-12));
        assert!(
            made.apart
                .iter()
                .all(|m| (m - 1.5_f64.hypot(0.7)).abs() < 1e-12)
        );

        let made = analyse(&model(|t| 1e-3 * t)).unwrap();
        let steps = &made.pairs[0].1;
        let excess = integral(steps, |s| s.boys) - integral(steps, |s| s.overlap);
        assert!((excess.abs() - 0.2).abs() < 1e-12, "{excess}");
        let off = |s: &Step| (s.boys - s.vector).abs() > (s.overlap - s.vector).abs();
        assert!(steps.iter().filter(|s| off(s)).count() > 35);
    }
}
