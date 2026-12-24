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
//! populations are the wavefunction's own ([`populations`]), not the engine's
//! shares, so that all modes are read as the grid is.

use std::path::PathBuf;
use std::process::exit;
use std::time::Instant;

use fb_aims::basis::{Basis, Coupling, Elements, Propagator};
use fb_aims::electronic::{Electronic, Signs, Want};
use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::grid::{Axis, Packet, Wavepacket};
use fb_aims::initial::{self, Placement};
use fb_aims::lvc::{LvcSurrogate, Vectors};
use fb_aims::model::Lvc;
use fb_aims::run::{self, Settings, pool};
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
const MODES: [Coupling; 3] = [Coupling::Crude, Coupling::Vector, Coupling::Overlap];
const UPPER: usize = 1;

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
         bath samples | swarms [--mode crude|vector|overlap] [--threads n]"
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
}

impl Case {
    fn name(&self) -> String {
        let start = match self.swarm {
            None => format!("{SAMPLES} samples"),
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
        format!("`{:?}`, {start}{rule}{plain}{step}", self.mode)
    }

    fn settings(&self) -> Settings {
        let cap = self.swarm.map_or(SAMPLE_CAP, |_| SWARM_CAP);
        Settings {
            mode: self.mode,
            spawning: Spawning {
                cap,
                span: self.span,
                ..Spawning::new(Direction::Coupling)
            },
            dt: self.dt,
            time: EVERY * ROWS as f64,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Propagator::Orthonormal { cut: CUT },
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
    refused: Option<String>,
}

/// `case`'s run, a sample's its `index`-th.
fn ran(model: &Lvc, case: &Case, index: u64) -> Ran {
    let settings = case.settings();
    let p = excited();
    let packet = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
    let mut backend = LvcSurrogate::new(model.clone(), Signs::Seeded(SEED + index));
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
fn engine(cases: &[Case]) {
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
            let count = case.swarm.map_or(SAMPLES, |_| 1);
            let one = |index| ran(&model, case, index);
            let runs = (0..count).into_par_iter().map(one).collect();
            let s = clock.elapsed().as_secs_f64();
            eprintln!("{}: {s:.0} s", case.name());
            runs
        })
        .collect();
    for (case, runs) in cases.iter().zip(ran) {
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
}

/// The modes' rows of one start, mode `Crude`'s under both refusal rules.
fn each(swarm: Option<(Placement, usize)>) -> Vec<Case> {
    let case = |mode, span| Case {
        mode,
        swarm,
        curved: true,
        span,
        dt: STEP,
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (command, threads) = match args[..] {
        [ref command @ .., "--threads", n] => (command, n.parse().ok()),
        ref command => (command, Some(0)),
    };
    let (command, mode) = match *command {
        [ref command @ .., "--mode", name] => {
            let named = |m: &Coupling| format!("{m:?}").eq_ignore_ascii_case(name);
            (command, Some(MODES.into_iter().find(named)))
        }
        ref command => (command, None),
    };
    let of = |cases: Vec<Case>, mode: Option<Coupling>| -> Vec<Case> {
        (cases.into_iter())
            .filter(|c| mode.is_none_or(|m| c.mode == m))
            .collect()
    };
    match (command, threads) {
        ([which @ ("samples" | "swarms")], Some(n)) if mode != Some(None) => {
            let all = if *which == "samples" {
                each(None)
            } else {
                swarms()
            };
            pool(n).install(|| engine(&of(all, mode.flatten())));
        }
        _ if mode.is_some() => usage(),
        (["grid", start @ ("frozen" | "adiabatic")], Some(n)) => pool(n).install(|| grid(start)),
        (["starts"], Some(_)) => starts(),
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
}
