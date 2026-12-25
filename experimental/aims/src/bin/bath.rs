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
//! `swarms` takes further `--rule span|state`, `--cut c` for the eigenvalue of `S`
//! under which a direction is dropped, `--drawn n,...`, drawn sets of those sizes in
//! place of its table's, and `--draw k`, the `k`-th set of a size and not the first.
//! A row whose run is refused says so, with its curve up to there. The
//! `samples` takes further `--elements centres` (the modes other than `Crude`),
//! `--cap n,...` (a row for each), `--rule span|state` (mode `Crude`'s),
//! `--propagator midpoint`, `--samples n` (the first n), `--prune` (after each
//! row the same one under `run::Prune`'s defaults, and what that took from the
//! norm), `--flip refuse|follow` (a TBF whose state turns whole in a step:
//! `Settings::flip`), `--place shipped,first,second,dense` (where children are made,
//! a row each: [`Place`]; it adds what the number of samples alone leaves to
//! the error), `--selection energy|decoherence [--epsilon e]` (after each row the same
//! one under that `Selection`, its draws on the sample's stream; both flags give
//! the four rows, and [`paid`]'s table), and `--keep dir`, which
//! writes each finished sample there and reads the ones it finds: a command
//! stopped and given again goes on. After its rows come the counts, and each
//! row beside the first over the samples that finished in both, or a row at each
//! cap beside the others over those that finished at all ([`Compared`]). The
//! populations are the wavefunction's own ([`populations`]), not the engine's
//! shares, so that all modes are read as the grid is.
//!
//! `bath elements [--samples n] [--cap n] [--nodes n,...]` runs the first samples
//! in mode `Crude` and sets the elements of each one's last basis beside
//! Gauss–Hermite quadrature on `Elements::Quadrature`'s nodes, at least so many a
//! coordinate ([`Apart`]).
//!
//! `bath exact [--samples n] [--cap n,...] [--keep dir]` runs the same samples each
//! on the grid, from the Gaussian and the constant state its run of the engine in
//! mode `Crude` starts from, and sets three errors beside each other: their average
//! against the packet's curve, the engine's average against theirs, and the
//! engine's against the packet's ([`shares`]). `bath exact half` runs the one of
//! them that takes the most points again at half the step. It is for pyrazine
//! alone, whose box is [`EXTENT`].
//!
//! `bath family --seed s --count n` draws n two-state, three-mode models and
//! writes them to `models/family/<k>.toml` ([`member`]). Every other command
//! takes `--model file`, another two-state model in dimensionless coordinates
//! in place of pyrazine's: `grid` writes its curves beside it, as
//! `<model>-grid-<start>.txt`, and the rest read them there; `--keep dir` keeps
//! its samples in `dir/<model>`. `grid` has a box for four modes, pyrazine's,
//! and one for three, the family's, whose refined runs all span the 120 fs and
//! whose adiabatic start has its highest momenta cut ([`banded`]).

use std::path::{Path, PathBuf};
use std::process::exit;
use std::time::Instant;

use fb_aims::basis::{Basis, Coupling, Elements, Propagator};
use fb_aims::electronic::{Electronic, Signs, Want};
use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::grid::{self, Axis, Packet, Wavepacket};
use fb_aims::initial::{self, Placement};
use fb_aims::lvc::{LvcSurrogate, Vectors};
use fb_aims::model::Lvc;
use fb_aims::quadrature;
use fb_aims::run::{self, Counted, Draws, Prune, Settings, pool};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Direction, Refusal, Spawning};
use fb_aims::trajectory::Flip;
use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustfft::FftPlanner;

/// A grid's bounds, its points and the refined grid's in the same bounds, for
/// v6a, v1, v9a, v10a. The momenta reach as far as the coordinates (about 9 in
/// v6a), so `π/dx` must clear them too.
type Bounds = [(f64, f64, usize, usize)];
const FROZEN: &Bounds = &[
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
const ADIABATIC: &Bounds = &[
    (-13.125, 13.125, 80, 108),
    (-11.25, 9.75, 46, 62),
    (-10.0, 8.5, 38, 50),
    (-12.5, 12.5, 68, 90),
];
/// Where the packet stays, frozen start, 120 fs, v6a, v1, v9a, v10a: the least and
/// the greatest coordinate and the greatest momentum with 1e-8 of it outside, read
/// off its run in [`FROZEN`]. [`moved`] makes a sample's box of it.
const EXTENT: [(f64, f64, f64); 4] = [
    (-8.4, 9.4, 8.0),
    (-7.7, 6.3, 6.5),
    (-6.7, 4.7, 5.25),
    (-8.4, 8.4, 6.6),
];
/// What a sample's first box adds at every end: without it the first sample put
/// 1.1e-8 into the edge at 108 fs.
const MARGIN: f64 = 0.35;
/// The outer fraction of the momenta a grid holds that a sample stays out of, to
/// [`grid::EDGE_POPULATION`]: a momentum past the last comes back as another.
const MOMENTUM_EDGE: f64 = 0.05;
/// `exact`'s samples where `--samples` does not say, #7072's.
const EXACT_SAMPLES: u64 = 30;
/// How many rows the adiabatic start is refined over, 23 fs, for the cost of its
/// box: the packet is through the intersection by then.
const REFINED_ROWS: usize = 12;
/// The base time step, 0.48 fs; the refined one is half.
const DT: f64 = 20.0;
/// The family's box, both starts': two tuning modes and the coupling mode.
/// The last is moved by half a spacing: past the seam the adiabatic states jump
/// where that mode is 0, and points on the jump put 3e-3 into the lower
/// population where points beside it put 1e-4.
const FAMILY: &Bounds = &[(-15.0, 15.0, 96, 128); 3];
/// Its base time step, 0.24 fs: at pyrazine's a member's lower population moves by
/// 1.1e-3 under half the step.
const FAMILY_DT: f64 = 10.0;
/// The momentum past which the family's adiabatic start is cut ([`banded`]).
const BAND: f64 = 7.0;
/// The furthest a member's intersection seam may lie from the start, in the
/// packet's widths `1/(2√α)`.
const FAMILY_REACH: f64 = 3.0;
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
/// The stream of a size's first drawn swarm; the k-th is k further.
const DRAWN: u64 = 1 << 40;
/// Points a population is read at: its error is about `0.5 / √n`, 0.004 in a
/// swarm's, and in a sample's far under the samples' spread.
const SAMPLE_POINTS: usize = 1000;
const SWARM_POINTS: usize = 16000;
/// `--epsilon`'s default, #6232's for mode `Crude`.
const EPSILON: f64 = 1e-3;
const MODES: [Coupling; 3] = [Coupling::Crude, Coupling::Vector, Coupling::Overlap];
const UPPER: usize = 1;
/// [`Place::Dense`]'s overlap for [`fb_aims::spawn::OVERLAP_CAP`]'s 0.6: a child
/// at 0.9 of the basis's span brings 0.19 of its norm.
const DENSE: f64 = 0.9;
/// `elements`' samples and node counts a coordinate where no flag names others.
const ELEMENT_SAMPLES: u64 = 4;
const NODES: [usize; 3] = [3, 7, 11];
/// A pair that takes more nodes than this is left out of `elements`' table.
const MOST_NODES: usize = 30_000;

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

/// The model run where no other is named.
const PYRAZINE: &str = "pyrazine.toml";

fn models(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "models", name]
        .iter()
        .collect()
}

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("bath: {what}");
    exit(1)
}

/// The model a command runs, and its file.
struct Model {
    file: PathBuf,
    lvc: Lvc,
}

impl Model {
    /// The model in `file`, refused if it is not of two states in dimensionless
    /// coordinates, whose ground state is [`excited`]'s Gaussian.
    fn read(file: PathBuf) -> Model {
        let lvc = Lvc::read(&file).unwrap_or_else(|e| fail(e));
        let (d, masses) = (lvc.dim(), lvc.masses());
        let dimensionless = (0..d * d).all(|i| {
            let one = f64::from(i / d == i % d);
            (lvc.k()[i] * masses[i % d] - one).abs() < 1e-12
        });
        if lvc.states() != 2 || !dimensionless {
            fail(format!(
                "{}: not two states over omega's coordinates",
                file.display()
            ));
        }
        Model { file, lvc }
    }

    /// Its file from this crate's directory, if it is in it.
    fn name(&self) -> String {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let file = self.file.canonicalize().unwrap_or(self.file.clone());
        file.strip_prefix(here)
            .unwrap_or(&file)
            .display()
            .to_string()
    }

    /// The curve of `bath grid <start>`: `<model>-grid-<start>.txt` beside it.
    fn curve(&self, start: &str) -> PathBuf {
        let stem = self.file.file_stem().unwrap_or_default().to_string_lossy();
        self.file.with_file_name(format!("{stem}-grid-{start}.txt"))
    }
}

/// The ground state's Gaussian at Q = 0 on the upper state, over `dim`
/// dimensionless coordinates.
fn excited(dim: usize) -> Packet {
    Packet {
        state: UPPER,
        centre: vec![0.0; dim],
        momentum: vec![0.0; dim],
        alpha: vec![0.5; dim],
    }
}

/// `w` at its start with each axis's momenta past `band` taken out, by the
/// factor `exp(−(p/band)⁸)`, and normalized again.
///
/// The adiabatic start's state jumps behind the intersection. Where that is
/// within three widths of the centre the jump's momenta, which fall off only as
/// a power, hold enough to fill the edge of any box in the first femtosecond.
/// What the factor takes out is printed, and the box holds the rest.
fn banded(w: Wavepacket, band: f64) -> Result<Wavepacket, grid::Error> {
    let axes = w.axes().to_vec();
    let mut psi = w.components().to_vec();
    let mut planner = FftPlanner::new();
    let mut stride = 1;
    for axis in axes.iter().rev() {
        let n = axis.n;
        let factor: Vec<f64> = (0..n)
            .map(|j| {
                let p = std::f64::consts::TAU / (axis.max - axis.min) * j.min(n - j) as f64;
                (-(p / band).powi(8)).exp() / n as f64
            })
            .collect();
        let (forward, inverse) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
        for slab in psi.iter_mut().flat_map(|c| c.chunks_exact_mut(n * stride)) {
            for i in 0..stride {
                let mut line: Vec<Complex64> = (0..n).map(|j| slab[j * stride + i]).collect();
                forward.process(&mut line);
                line.iter_mut().zip(&factor).for_each(|(z, f)| *z *= f);
                inverse.process(&mut line);
                (line.iter().enumerate()).for_each(|(j, z)| slab[j * stride + i] = *z);
            }
        }
        stride *= n;
    }
    let dv: f64 = axes.iter().map(Axis::spacing).product();
    let norm = psi.iter().flatten().map(|z| z.norm_sqr()).sum::<f64>() * dv;
    println!(
        "momenta past {band}: {:.1e} of the norm taken out",
        1.0 - norm
    );
    w.starting_from(|r| {
        let index = (r.iter().zip(&axes)).fold(0, |index, (x, a)| {
            index * a.n + ((x - a.min) / a.spacing()).round() as usize
        });
        psi.iter().map(|c| c[index] / norm.sqrt()).collect()
    })
}

/// The curve to row `rows`, or to the last before the grid's edge refuses it.
fn curve(
    model: &Lvc,
    frozen: bool,
    band: Option<f64>,
    axes: &[Axis],
    dt: f64,
    rows: usize,
) -> Vec<Row> {
    let points: Vec<usize> = axes.iter().map(|a| a.n).collect();
    let clock = Instant::now();
    let packet = excited(model.dim());
    let build = if frozen {
        Wavepacket::frozen
    } else {
        Wavepacket::new
    };
    let mut w = build(model, axes, &packet, dt)
        .and_then(|w| match band {
            Some(band) => banded(w, band),
            None => Ok(w),
        })
        .unwrap_or_else(|e| fail(e));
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

fn grid(model: &Model, start: &str) {
    let frozen = start == "frozen";
    // The box, the base time step, the rows the refined runs go to and, for a start whose jump is
    // close, where its momenta are cut.
    let (bounds, base_dt, rows, band) = match (model.lvc.dim(), frozen) {
        (4, true) => (FROZEN, DT, ROWS, None),
        (4, false) => (ADIABATIC, DT, REFINED_ROWS, None),
        (3, true) => (FAMILY, FAMILY_DT, ROWS, None),
        (3, false) => (FAMILY, FAMILY_DT, ROWS, Some(BAND)),
        (d, _) => fail(format!("no box for {d} coordinates")),
    };
    let axes = |finer: bool| -> Vec<Axis> {
        let axis = |&(min, max, n, more)| Axis {
            min,
            max,
            n: if finer { more } else { n },
        };
        let mut axes: Vec<Axis> = bounds.iter().map(axis).collect();
        if let [.., coupling] = &mut axes[..]
            && bounds == FAMILY
        {
            let half = 0.5 * coupling.spacing();
            coupling.min += half;
            coupling.max += half;
        }
        axes
    };
    let points: Vec<usize> = bounds.iter().map(|a| a.2).collect();
    let base = curve(&model.lvc, frozen, band, &axes(false), base_dt, ROWS);
    let half = curve(&model.lvc, frozen, band, &axes(false), 0.5 * base_dt, rows);
    let finer = curve(&model.lvc, frozen, band, &axes(true), base_dt, rows);
    println!("largest change               S1        lower     |C(t)|    over");
    // A start's momenta that no box holds stop the finer points early (`ADIABATIC`).
    let held = frozen || band.is_some();
    let mut ok =
        base.len() == ROWS + 1 && half.len() == rows + 1 && (!held || finer.len() == rows + 1);
    for (name, other) in [("half the time step", &half), ("finer points", &finer)] {
        let [s1, lower, c] = apart(&base, other);
        let end = other.last().map_or(0.0, |r| r.time * FS);
        println!("  {name:<26} {s1:.1e}   {lower:.1e}   {c:.1e}   {end:.1} fs");
        ok &= s1.max(lower) < BAR;
    }
    // The finest run that spans the 120 fs.
    let (kept, dt) = if half.len() == ROWS + 1 {
        (&half, 0.5 * base_dt)
    } else {
        (&base, base_dt)
    };
    let mut text = format!(
        "# {} on the grid, {start} start: bath grid {start}{}\n\
         # {points:?} points, dt = {dt}{}; atomic units\n\
         # t  S1 (diabatic)  lower (adiabatic)  Re C  Im C, C = <psi(0)|psi(t)>\n",
        model.name(),
        if model.file == models(PYRAZINE) {
            String::new()
        } else {
            format!(" --model {}", model.name())
        },
        band.map_or(String::new(), |p| format!(", the start's momenta to {p}"))
    );
    for r in kept {
        let c = r.autocorrelation;
        text += &format!(
            "{} {:.6} {:.6} {:.6} {:.6}\n",
            r.time, r.s1, r.lower, c.re, c.im
        );
    }
    let path = model.curve(start);
    std::fs::write(&path, text).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    if !ok {
        fail(format!(
            "a population moved by {BAR} or more, or a run stopped"
        ));
    }
}

/// The curve `bath grid <start>` wrote.
fn kept(model: &Model, start: &str) -> Vec<Row> {
    rows_in(&model.curve(start))
}

/// The rows of a curve's file.
fn rows_in(path: &Path) -> Vec<Row> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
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

fn starts(model: &Model) {
    let (frozen, adiabatic) = (kept(model, "frozen"), kept(model, "adiabatic"));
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

/// Member `index` of the family `seed` draws, as its file: two states a vertical
/// gap apart, two tuning modes and one coupling mode, every number uniform and to
/// 1e-4 eV as printed. A draw is taken again if no tuning mode's slopes oppose or
/// its seam is over [`FAMILY_REACH`] widths away. Member k is drawn on stream k,
/// so it does not depend on how many are written.
fn member(seed: u64, index: u64) -> String {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(index);
    let mut uniform = |low: f64, high: f64| (rng.random_range(low..high) * 1e4).round() / 1e4;
    loop {
        let omega = [(); 3].map(|()| uniform(0.06, 0.14));
        let gap = uniform(0.6, 1.0);
        let lambda = uniform(0.10, 0.25);
        let kappa = [(); 2].map(|()| {
            [(); 2].map(|()| {
                let size = uniform(0.05, 0.20);
                if uniform(0.0, 1.0) < 0.5 { -size } else { size }
            })
        });
        // The states meet where the coupling mode is 0 and the slopes' difference
        // closes the gap: at the nearest, this far from Q = 0.
        let [a, b] = kappa.map(|[lower, upper]| upper - lower);
        let seam = gap / a.hypot(b) / std::f64::consts::FRAC_1_SQRT_2;
        if kappa.iter().all(|[l, u]| l * u > 0.0) || seam > FAMILY_REACH {
            continue;
        }
        let tuning = kappa.map(|[l, u]| format!("    [[{l:.4}, 0.0], [0.0, {u:.4}]],\n"));
        let [w1, w2, w3] = omega;
        let half = 0.5 * gap;
        return format!(
            "# Two states and three modes, drawn: member {index} of bath family --seed {seed}.\n\
             # The coordinates are dimensionless, two tuning modes and the coupling mode;\n\
             # the states' nearest crossing is {seam:.2} widths (0.707) from Q = 0.\n\n\
             unit = \"eV\"\n\
             omega = [{w1:.4}, {w2:.4}, {w3:.4}]\n\
             w0 = [[-{half:.5}, 0.0], [0.0, {half:.5}]]\n\
             w1 = [\n{}{}    [[0.0, {lambda:.4}], [{lambda:.4}, 0.0]],\n]\n",
            tuning[0], tuning[1],
        );
    }
}

/// Members 0 to `count` − 1 of `seed`'s family, as `<k>.toml` in `dir`.
fn family(seed: u64, count: u64, dir: &Path) {
    for k in 0..count {
        let path = dir.join(format!("{k}.toml"));
        std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::write(&path, member(seed, k)))
            .unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
        println!("{}", path.display());
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: bath family --seed s --count n\n       \
         bath grid frozen | adiabatic [--threads n]\n       bath starts\n       \
         bath samples | swarms [--mode crude|vector|overlap] [--threads n]\n       \
         samples also: [--elements centroid|centres] [--cap n,...] [--rule span|state]\n       \
         [--propagator orthonormal|midpoint] [--samples n] [--prune] [--keep dir]\n       \
         [--flip refuse|follow] [--selection energy|decoherence [--epsilon e]]\n       \
         [--place shipped|first|second|dense,...]\n       \
         bath elements [--samples n] [--cap n] [--nodes n,...] [--threads n]\n       \
         swarms also: [--rule span|state] [--cut c] [--drawn n,...] [--draw k]\n       \
         bath exact [half] [--samples n] [--cap n,...] [--keep dir] [--threads n]\n       \
         all but family also: [--model file.toml]"
    );
    exit(2)
}

/// Where and when children are made (#7072).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// `Spawning::new`'s: the first at the region's maximum, back to its start,
    /// and as many repeated as the overlap allows.
    Shipped,
    /// The first alone.
    First,
    /// The first and one repeated, at the first point the overlap allows.
    Second,
    /// Repeated up to an overlap of [`DENSE`], the first child's test too.
    Dense,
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
    /// What becomes of a TBF whose state turns whole in a step.
    flip: Flip,
    place: Place,
    /// The runs averaged; a swarm's is one.
    samples: u64,
}

impl Case {
    fn name(&self) -> String {
        let start = match self.swarm {
            None => format!("{} samples", self.samples),
            Some((Placement::Lattice { .. }, n)) => format!("lattice {n}"),
            Some((Placement::Wigner { index, .. }, n)) => match index - DRAWN {
                0 => format!("Wigner {n}"),
                k => format!("Wigner {n}, set {k}"),
            },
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

    /// The eigenvalue of `S` under which the swarm's projection and the run drop
    /// a direction.
    fn cut(&self) -> f64 {
        match self.propagator {
            Propagator::Orthonormal { cut } => cut,
            Propagator::Midpoint => CUT,
        }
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
        if self.cut() != CUT {
            out += &format!(", cut {:e}", self.cut());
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
        if self.flip == Flip::Follow {
            out += ", followed";
        }
        out += match self.place {
            Place::Shipped => "",
            Place::First => ", first alone",
            Place::Second => ", one repeat",
            Place::Dense => ", dense",
        };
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
                repeated: self.place != Place::First,
                repeats: (self.place == Place::Second).then_some(1),
                overlap_cap: (self.place == Place::Dense).then_some(DENSE),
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
            flip: self.flip,
            field: None,
            norm_step: None,
            norm_run: None,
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
/// the first over those that finished in both. With `places`, [`drawn`] first.
fn compared(cases: &[Case], ran: &[Vec<Ran>], references: &[Vec<Row>; 2], places: bool) {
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
    if places {
        drawn(cases, ran, references);
    }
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

/// What the points of run `index`'s populations at row `row` are drawn from.
fn points_of(index: u64, row: usize) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    rng.set_stream(1 << 32 | index << 8 | row as u64);
    rng
}

/// `case`'s run, a sample's its `index`-th.
fn ran(model: &Lvc, case: &Case, index: u64) -> Ran {
    ran_to(model, case, index, &mut |_, _| ())
}

/// [`ran`], `last` given the backend and the basis at 120 fs.
fn ran_to(
    model: &Lvc,
    case: &Case,
    index: u64,
    last: &mut dyn FnMut(&mut Counted<LvcSurrogate>, &Basis<Vectors>),
) -> Ran {
    let settings = Settings {
        selection: case.selection.map(|rule| rule.on(index)),
        ..case.settings()
    };
    let p = excited(model.dim());
    let packet = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
    let (g, signs) = Draws::Streams(SEED).sample(index, &p);
    let mut backend = Counted::new(LvcSurrogate::new(model.clone(), signs));
    let masses = model.masses();
    let start = match case.swarm {
        None => run::alone(&mut backend, g, UPPER, masses, 2, &settings),
        Some((placement, n)) => {
            let members = placement.members(&packet, n);
            let swarm =
                initial::swarm(&packet, members, case.cut(), 0.0).unwrap_or_else(|e| fail(e));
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
        let mut rng = points_of(index, row);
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
            out.calls = [backend.count.total, backend.count.overlaps];
            last(&mut backend, &o.basis);
            return out;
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
/// then the curves themselves at every tenth time; `places` is [`compared`]'s.
fn engine(model: &Model, cases: &[Case], keep: Option<&Path>, places: bool) {
    let references = ["frozen", "adiabatic"].map(|start| (start, kept(model, start)));
    println!(
        "| run | against | S1: rms | largest | lower: rms | largest | \\|C\\|: rms | largest | \
         C: largest | TBFs | capped | made | refused first | repeated | smallest S | norm at the start | projected | ran |"
    );
    println!("|{}", "---|".repeat(18));
    let mut curves = vec![];
    let ran: Vec<Vec<Ran>> = (cases.par_iter())
        .map(|case| {
            let clock = Instant::now();
            let one = |index| kept_or_ran(&model.lvc, case, index, keep);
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
        compared(cases, &ran, &[frozen, adiabatic], places);
    }
}

/// The error a row's number of samples alone would leave: the root mean square over
/// the times of the standard error of the mean `curves[sample][time]`.
fn chance(curves: &[Vec<f64>]) -> f64 {
    let n = curves.len() as f64;
    rms((0..curves[0].len()).map(|t| {
        let m = curves.iter().map(|c| c[t]).sum::<f64>() / n;
        let v = curves.iter().map(|c| (c[t] - m).powi(2)).sum::<f64>();
        (v / (n * (n - 1.0))).sqrt()
    }))
}

/// Each row's error over its finished samples, [`chance`]'s part of it, and what is
/// left once that is taken out in squares, which over many draws of the samples
/// is the error of the mean of all.
fn drawn(cases: &[Case], ran: &[Vec<Ran>], references: &[Vec<Row>; 2]) {
    println!(
        "\n| run | samples | population | error | of the draw | left |\n|---|---|---|---|---|---|"
    );
    for (case, runs) in cases.iter().zip(ran) {
        let whole: Vec<&Ran> = runs.iter().filter(|r| r.refused.is_none()).collect();
        if whole.len() < 2 {
            continue;
        }
        let reference = &references[usize::from(case.mode != Coupling::Crude)];
        type Of = fn(&Row) -> f64;
        let populations: [(&str, Of); 2] = [("S1", |r| r.s1), ("lower", |r| r.lower)];
        for (name, of) in populations {
            let curves: Vec<Vec<f64>> = (whole.iter())
                .map(|r| r.curve.iter().map(of).collect())
                .collect();
            let grid: Vec<f64> = reference.iter().map(of).collect();
            let c = compare([&curves, &curves], [&grid, &grid]);
            let by_chance = chance(&curves);
            println!(
                "| {} | {} | {name} | {:.4} ± {:.4} | {by_chance:.4} | {:.4} |",
                case.name(),
                whole.len(),
                c.error[0],
                c.spread[0],
                (c.error[0].powi(2) - by_chance.powi(2)).max(0.0).sqrt()
            );
        }
    }
}

/// Sample `index` of [`ran`]'s as the grid starts it: [`Wavepacket::frozen`] gives it
/// the state at its own centre at every point, which is what the TBF of mode `Crude`
/// holds.
fn sampled(model: &Lvc, index: u64) -> Packet {
    let p = excited(model.dim());
    let g = Draws::Streams(SEED).sample(index, &p).0;
    Packet {
        centre: g.centre,
        momentum: g.momentum,
        ..p
    }
}

/// The least even number from `n` with no prime factor over 5, a fast FFT's.
fn smooth(n: f64) -> usize {
    let mut n = (0.5 * n).ceil() as usize * 2;
    while [2, 3, 5].iter().fold(n, |mut n, p| {
        while n.is_multiple_of(*p) {
            n /= p;
        }
        n
    }) != 1
    {
        n += 2;
    }
    n
}

/// A box for `packet`, a displaced ground state, `margin` wider than it asks for at
/// each end in coordinate and momentum.
///
/// The model is a harmonic oscillator common to the states and terms linear in Q, so
/// the packet displaced by (q, p) in a mode is, in the frame that turns with that
/// oscillator, the packet at rest under the same slopes and a W0 that moves: it goes
/// out of [`EXTENT`] by no more than hypot(q, p), up to what the moved W0 does.
/// The edge checks of [`exact_run`] decide.
fn moved(packet: &Packet, margin: f64) -> Vec<Axis> {
    let away = packet.centre.iter().zip(&packet.momentum);
    (EXTENT.iter().zip(away))
        .map(|(&(min, max, momentum), (q, p))| {
            let by = q.hypot(*p) + margin;
            let half = (0.5 * (max - min) + by) / (1.0 - 2.0 * grid::EDGE_FRACTION);
            let middle = 0.5 * (max + min);
            let most = (momentum + by) / (1.0 - MOMENTUM_EDGE);
            Axis {
                min: middle - half,
                max: middle + half,
                n: smooth(2.0 * half * most / std::f64::consts::PI),
            }
        })
        .collect()
}

/// The largest population over the axes in the outer [`MOMENTUM_EDGE`] of the
/// momenta the grid holds.
fn outer_momenta(w: &Wavepacket) -> f64 {
    let axes = w.axes();
    let dv: f64 = axes.iter().map(Axis::spacing).product();
    let mut planner = FftPlanner::new();
    let mut stride = 1;
    let mut most = 0.0_f64;
    for axis in axes.iter().rev() {
        let n = axis.n;
        let forward = planner.plan_fft_forward(n);
        let outer = |j: usize| j.min(n - j) as f64 > (1.0 - MOMENTUM_EDGE) * 0.5 * n as f64;
        let mut out = 0.0;
        for psi in w.components() {
            // The lines of one run of `stride` together, summed in order.
            let parts: Vec<f64> = (psi.par_chunks_exact(n * stride))
                .map(|slab| {
                    let mut lines = vec![Complex64::new(0.0, 0.0); slab.len()];
                    for (j, row) in slab.chunks_exact(stride).enumerate() {
                        (row.iter().enumerate()).for_each(|(i, z)| lines[i * n + j] = *z);
                    }
                    forward.process(&mut lines);
                    (lines
                        .chunks_exact(n)
                        .flat_map(|line| line.iter().enumerate()))
                    .filter(|(j, _)| outer(*j))
                    .map(|(_, z)| z.norm_sqr())
                    .sum()
                })
                .collect();
            out += parts.iter().sum::<f64>();
        }
        most = most.max(out * dv / n as f64);
        stride *= n;
    }
    most
}

/// `packet`'s curve on the grid from [`Wavepacket::frozen`], and a line of what it
/// took. A run that comes to the edge of its box, or, by [`outer_momenta`] at every
/// second row, of its momenta, is made again half a unit wider at each end.
fn exact_run(model: &Lvc, packet: &Packet, dt: f64) -> (Vec<Row>, String) {
    let clock = Instant::now();
    for margin in [MARGIN, MARGIN + 0.5, MARGIN + 1.0] {
        let axes = moved(packet, margin);
        let mut momenta = 0.0_f64;
        let mut norm = 0.0_f64;
        let mut run = || -> Result<Vec<Row>, grid::Error> {
            let mut w = Wavepacket::frozen(model, &axes, packet, dt)?;
            let mut curve = vec![];
            for i in 0..=ROWS {
                w.run_to(EVERY * i as f64)?;
                let s = w.observe();
                norm = norm.max((s.norm - 1.0).abs());
                if i % 2 == 0 {
                    momenta = momenta.max(outer_momenta(&w));
                    if momenta > grid::EDGE_POPULATION {
                        break;
                    }
                }
                curve.push(Row {
                    time: s.time,
                    s1: s.diabatic[0],
                    lower: s.adiabatic[0],
                    autocorrelation: w.autocorrelation(),
                });
            }
            Ok(curve)
        };
        let points: Vec<usize> = axes.iter().map(|a| a.n).collect();
        match run() {
            Ok(curve) if curve.len() == ROWS + 1 => {
                let line = format!(
                    "{points:?} points, dt = {dt}, margin {margin}, |norm - 1| <= {norm:.1e}, \
                     outer momenta <= {momenta:.1e}, {:.0} s",
                    clock.elapsed().as_secs_f64()
                );
                return (curve, line);
            }
            Ok(_) => eprintln!("{points:?}: {momenta:.1e} in the outer momenta"),
            Err(e @ grid::Error::Edge { .. }) => eprintln!("{points:?}: {e}"),
            Err(e) => fail(e),
        }
    }
    fail("a sample leaves every box")
}

/// [`exact_run`] of sample `index`, or the one `keep` holds of it.
fn exact_sample(model: &Lvc, index: u64, dt: f64, keep: Option<&Path>) -> Vec<Row> {
    let step = if dt == DT {
        String::new()
    } else {
        format!("-dt{dt}")
    };
    let path = keep.map(|dir| dir.join(format!("exact{step}-{index}.txt")));
    if let Some(path) = path.as_ref().filter(|p| p.exists()) {
        return rows_in(path);
    }
    let packet = sampled(model, index);
    let (curve, line) = exact_run(model, &packet, dt);
    eprintln!("sample {index}: {line}");
    if let Some(path) = path {
        let mut text = format!("# sample {index}: {line}\n");
        for r in &curve {
            let c = r.autocorrelation;
            text += &format!(
                "{:e} {:e} {:e} {:e} {:e}\n",
                r.time, r.s1, r.lower, c.re, c.im
            );
        }
        let half = path.with_extension("half");
        std::fs::write(&half, text)
            .and_then(|()| std::fs::rename(&half, &path))
            .unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    }
    curve
}

/// A population's name and where a [`Row`] holds it.
type Population = (&'static str, fn(&Row) -> f64);
const POPULATIONS: [Population; 2] = [("S1", |r| r.s1), ("lower", |r| r.lower)];

/// The engine's error parted over one set of samples, one population.
struct Shares {
    /// The rms over the times of (a) the exact samples' mean less the packet's
    /// curve, (b) the engine's mean less theirs, (c) the engine's less the packet's.
    error: [f64; 3],
    /// Their jackknife standard errors.
    spread: [f64; 3],
    /// (c) less (b), and the jackknife standard error of that over the samples.
    gap: [f64; 2],
    /// [`chance`] of (a)'s and of (b)'s curves.
    drawn: [f64; 2],
}

/// [`Shares`] from `[sample][time]` of both and the packet's curve.
fn shares(exact: &[Vec<f64>], engine: &[Vec<f64>], packet: &[f64]) -> Shares {
    let zeros = vec![0.0; packet.len()];
    let less: Vec<Vec<f64>> = (engine.iter().zip(exact))
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect())
        .collect();
    let of = compare([&less, engine], [&zeros, packet]);
    let average = compare([exact, exact], [packet, packet]);
    Shares {
        error: [average.error[0], of.error[0], of.error[1]],
        spread: [average.spread[0], of.spread[0], of.spread[1]],
        gap: [of.error[1] - of.error[0], of.paired],
        drawn: [chance(exact), chance(&less)],
    }
}

/// `exact`'s tables: [`Shares`] of each case over its samples that finished, and the
/// mean curves of the first at every tenth time.
fn exact(model: &Model, cases: &[Case], keep: Option<&Path>) {
    let packet = kept(model, "frozen");
    let grids: Vec<Vec<Row>> = (0..cases[0].samples)
        .map(|index| exact_sample(&model.lvc, index, DT, keep))
        .collect();
    println!(
        "| run | samples | population | (a) exact samples, packet | of the draw | left | \
         (b) engine, exact samples | of the draw | (c) engine, packet | (c) less (b) | paired | share |"
    );
    println!("|{}", "---|".repeat(12));
    for (k, case) in cases.iter().enumerate() {
        let runs: Vec<Ran> = (0..case.samples)
            .into_par_iter()
            .map(|index| kept_or_ran(&model.lvc, case, index, keep))
            .collect();
        let both: Vec<(&Vec<Row>, &Ran)> = (grids.iter().zip(&runs))
            .filter(|(_, r)| r.refused.is_none())
            .collect();
        if both.len() < 2 {
            continue;
        }
        let mut means = vec![];
        for (name, of) in POPULATIONS {
            let own: Vec<f64> = packet.iter().map(of).collect();
            let (a, b): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (both.iter())
                .map(|(g, r)| {
                    let engine = r.curve.iter().map(of).collect();
                    (g.iter().map(of).collect(), engine)
                })
                .unzip();
            let s = shares(&a, &b, &own);
            let cell = |k: usize| format!("{:.4} ± {:.4}", s.error[k], s.spread[k]);
            println!(
                "| {} | {} | {name} | {} | {:.4} | {:.4} | {} | {:.4} | {} | {:+.4} | {:.4} | {} |",
                case.name(),
                both.len(),
                cell(0),
                s.drawn[0],
                (s.error[0].powi(2) - s.drawn[0].powi(2)).max(0.0).sqrt(),
                cell(1),
                s.drawn[1],
                cell(2),
                s.gap[0],
                s.gap[1],
                if s.gap[0] > 2.0 * s.gap[1] {
                    "yes"
                } else {
                    "no"
                }
            );
            means.push((name, own, a, b));
        }
        if k > 0 {
            continue;
        }
        let start = (both.iter()).fold(0.0_f64, |most, (g, r)| {
            most.max((g[0].s1 - r.curve[0].s1).abs())
        });
        eprintln!(
            "{}: S1 at t = 0 of a sample and of its grid at most {start:.4} apart",
            case.name()
        );
        eprintln!(
            "| t (fs) | population | packet | exact samples | engine |\n|---|---|---|---|---|"
        );
        for (name, own, a, b) in means {
            for t in (0..=ROWS).step_by(10) {
                let mean = |c: &[Vec<f64>]| {
                    let at: Vec<Vec<f64>> = c.iter().map(|c| vec![c[t]]).collect();
                    let m = at.iter().map(|c| c[0]).sum::<f64>() / at.len() as f64;
                    format!("{m:.4} ± {:.4}", chance(&at))
                };
                eprintln!(
                    "| {:.1} | {name} | {:.4} | {} | {} |",
                    packet[t].time * FS,
                    own[t],
                    mean(&a),
                    mean(&b)
                );
            }
        }
    }
}

/// The one of the first `samples` whose box takes the most points, so the one of the
/// highest energy to within a mode's own weight, at half the step beside the whole,
/// against a tenth of the standard error of the samples' mean curve.
fn exact_half(model: &Lvc, samples: u64, keep: Option<&Path>) {
    let points = |index: &u64| -> usize {
        let axes = moved(&sampled(model, *index), MARGIN);
        axes.iter().map(|a| a.n).product()
    };
    let index = (0..samples).max_by_key(points).unwrap_or(0);
    let half = exact_sample(model, index, 0.5 * DT, keep);
    let all: Vec<Vec<Row>> = (0..samples)
        .map(|index| exact_sample(model, index, DT, keep))
        .collect();
    println!(
        "| sample | points | population | rms | largest | a tenth of the standard error, rms |"
    );
    println!("|{}", "---|".repeat(6));
    for (name, of) in POPULATIONS {
        let of_all: Vec<Vec<f64>> = all.iter().map(|c| c.iter().map(of).collect()).collect();
        let change: Vec<f64> = (half.iter().zip(&all[index as usize]))
            .map(|(a, b)| of(a) - of(b))
            .collect();
        println!(
            "| {index} | {} | {name} | {:.1e} | {:.1e} | {:.1e} |",
            points(&index),
            rms(change.iter().copied()),
            change.iter().fold(0.0_f64, |a, x| a.max(x.abs())),
            0.1 * chance(&of_all)
        );
    }
}

/// How far mode `Crude`'s elements of one basis are from quadrature.
#[derive(Clone)]
struct Apart {
    /// The pairs integrated, a TBF with itself among them.
    pairs: usize,
    /// The pairs left out, over [`quadrature::MAX_NODES`] a coordinate or
    /// [`MOST_NODES`] in all, and the largest `|S^χ|` of one.
    left_out: (usize, f64),
    /// The most nodes a pair took.
    nodes: usize,
    /// The largest `|ΔS_ij|` and `|ΔH_ij|`.
    largest: [f64; 2],
    /// `‖ΔH‖_F` over the smallest eigenvalue of `S`: what the elements' difference
    /// adds to the generator in the orthonormal basis at most, and over a time `t`
    /// to the wavefunction at most `t` times.
    rate: f64,
}

/// `basis`'s `S` and `H` beside `⟨χ_i|φ_i†(…)φ_j|χ_j⟩` with the electronic
/// Hamiltonian, `Σ_K |K(r)⟩ E_K(r) ⟨K(r)|`, evaluated at the nodes of
/// [`quadrature::nodes`] at `base`, `Elements::Quadrature`'s own, which mode `Crude`
/// does not take: there the TBFs' electronic states follow r. The kinetic
/// integral is the closed form.
fn apart_from_nodes(
    backend: &mut Counted<LvcSurrogate>,
    basis: &Basis<Vectors>,
    masses: &[f64],
    base: usize,
) -> Apart {
    let step = (basis.clone().step_overlapping(backend, STEP)).unwrap_or_else(|e| fail(e));
    let (s, h, tbfs) = (&step.start.s, &step.start.h, basis.tbfs());
    let mut reader = LvcSurrogate::new(backend.inner.model().clone(), Signs::Off);
    let mut out = Apart {
        pairs: 0,
        left_out: (0, 0.0),
        nodes: 0,
        largest: [0.0; 2],
        rate: 0.0,
    };
    let mut squares = 0.0;
    for (j, ket) in tbfs.iter().enumerate() {
        for (i, bra) in tbfs[..=j].iter().enumerate() {
            let pair = Pair::new(bra.gaussian(), ket.gaussian());
            let count: Option<usize> = (bra.gaussian().momentum.iter())
                .zip(&ket.gaussian().momentum)
                .zip(bra.gaussian().width.iter().zip(&ket.gaussian().width))
                .map(|((p, q), (a, b))| quadrature::rule_size((q - p).abs() / (a + b).sqrt(), base))
                .product();
            if count.is_none_or(|n| n > MOST_NODES) {
                out.left_out.0 += 1;
                out.left_out.1 = out.left_out.1.max(pair.overlap().norm());
                continue;
            }
            let nodes = quadrature::nodes(bra.gaussian(), ket.gaussian(), base)
                .expect("every coordinate has a rule");
            let [v, w] = [bra, ket].map(|t| vector(t.carried(), t.signs(), t.state()));
            let mut overlap = Complex64::new(0.0, 0.0);
            let mut potential = overlap;
            for (r, weight) in nodes.points.iter().zip(&nodes.weights) {
                let (point, here) =
                    (reader.evaluate(r, &Want::default(), None)).unwrap_or_else(|e| fail(e));
                let along = |v: [f64; 2], k| {
                    let u = vector(&here, &[1.0; 2], k);
                    v[0] * u[0] + v[1] * u[1]
                };
                let at: f64 = (0..2)
                    .map(|k| along(v, k) * point.energies[k] * along(w, k))
                    .sum();
                overlap += weight;
                potential += weight * at;
            }
            let dot = v[0] * w[0] + v[1] * w[1];
            let off = [
                (dot * overlap - s[(i, j)]).norm(),
                (dot * pair.kinetic(masses) + potential - h[(i, j)]).norm(),
            ];
            out.pairs += 1;
            out.nodes = out.nodes.max(nodes.points.len());
            out.largest = std::array::from_fn(|k| out.largest[k].max(off[k]));
            squares += if i == j { 1.0 } else { 2.0 } * off[1] * off[1];
        }
    }
    out.rate = squares.sqrt() / s.eigenvalues()[0];
    out
}

/// `elements`' table, a line for each sample and node count.
fn elements(model: &Lvc, case: &Case, nodes: &[usize]) {
    println!(
        "| sample | TBFs | nodes, least | most a pair | pairs | left out | their largest overlap | \
         largest dS | largest dH | on the wavefunction over 120 fs, at most |"
    );
    println!("|{}", "---|".repeat(10));
    let lines: Vec<String> = (0..case.samples)
        .into_par_iter()
        .map(|index| {
            let mut out = String::new();
            let run = ran_to(model, case, index, &mut |backend, basis| {
                for &n in nodes {
                    let a = apart_from_nodes(backend, basis, model.masses(), n);
                    out += &format!(
                        "| {index} | {} | {n} | {} | {} | {} | {:.1e} | {:.1e} | {:.1e} | {:.1e} |\n",
                        basis.tbfs().len(),
                        a.nodes,
                        a.pairs,
                        a.left_out.0,
                        a.left_out.1,
                        a.largest[0],
                        a.largest[1],
                        a.rate * EVERY * ROWS as f64
                    );
                }
            });
            if let Some(why) = run.refused {
                out = format!("| {index} | refused: {why} |\n");
            }
            out
        })
        .collect();
    print!("{}", lines.concat());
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
        flip: Flip::Refuse,
        place: Place::Shipped,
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
///
/// With `sizes`, drawn sets of those alone, the `draw`-th of each.
fn swarms(sizes: &[usize], draw: u64) -> Vec<Case> {
    let lattice = Placement::Lattice { spacing: 1.0 };
    let drawn = Placement::Wigner {
        seed: SEED,
        index: DRAWN + draw,
        scale: 0.5,
    };
    if !sizes.is_empty() {
        let sets = sizes.iter().map(|n| Some((drawn, *n)));
        return sets.flat_map(each).collect();
    }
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
#[derive(Default, PartialEq)]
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
    flip: Option<Flip>,
    places: Vec<Place>,
    /// `elements`' alone.
    nodes: Vec<usize>,
    cut: Option<f64>,
    drawn: Vec<usize>,
    draw: u64,
    keep: Option<PathBuf>,
    model: Option<PathBuf>,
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
                ("--flip", "refuse") => out.flip = Some(Flip::Refuse),
                ("--flip", "follow") => out.flip = Some(Flip::Follow),
                ("--place", list) => {
                    let place = |name| match name {
                        "shipped" => Some(Place::Shipped),
                        "first" => Some(Place::First),
                        "second" => Some(Place::Second),
                        "dense" => Some(Place::Dense),
                        _ => None,
                    };
                    out.places = list.split(',').map(place).collect::<Option<_>>()?;
                }
                ("--nodes", list) => {
                    let nodes: Option<Vec<usize>> =
                        list.split(',').map(|n| n.parse().ok()).collect();
                    let odd = |n: &usize| n % 2 == 1 && *n <= quadrature::MAX_NODES;
                    out.nodes = nodes.filter(|n| n.iter().all(odd))?;
                }
                ("--cut", c) => {
                    let within = |c: &f64| *c > 0.0 && *c < 1.0;
                    out.cut = Some(c.parse().ok().filter(within)?);
                }
                ("--drawn", list) => {
                    let sizes: Option<Vec<usize>> =
                        list.split(',').map(|n| n.parse().ok()).collect();
                    out.drawn = sizes.filter(|s| s.iter().all(|&n| n > 0))?;
                }
                ("--draw", k) => out.draw = k.parse().ok().filter(|k| *k < DRAWN)?,
                ("--keep", dir) => out.keep = Some(dir.into()),
                ("--model", file) => out.model = Some(file.into()),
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
            || self.propagator.is_some()
            || self.samples.is_some()
            || self.prune
            || self.selection.is_some()
            || self.flip.is_some()
            || !self.places.is_empty()
            || self.keep.is_some()
    }

    /// `elements`' case, `None` for a flag it does not take.
    fn for_elements(&self) -> Option<Case> {
        let known = Flags {
            threads: self.threads,
            samples: self.samples,
            caps: self.caps.clone(),
            nodes: self.nodes.clone(),
            model: self.model.clone(),
            ..Flags::default()
        };
        let case = Case {
            samples: self.samples.unwrap_or(ELEMENT_SAMPLES),
            cap: self.caps.first().copied().unwrap_or(SAMPLE_CAP),
            ..each(None)[0]
        };
        (*self == known && self.caps.len() < 2).then_some(case)
    }

    /// Whether a flag of `swarms` alone was given, or a draw of no `--drawn`.
    fn only_swarms(&self) -> bool {
        self.cut.is_some() || !self.drawn.is_empty() || self.draw > 0
    }

    /// `exact`'s cases, a cap each; `None` for a flag it does not take.
    fn for_exact(&self) -> Option<Vec<Case>> {
        let known = Flags {
            threads: self.threads,
            samples: self.samples,
            caps: self.caps.clone(),
            keep: self.keep.clone(),
            ..Flags::default()
        };
        let first = Case {
            samples: self.samples.unwrap_or(EXACT_SAMPLES),
            ..each(None)[0]
        };
        (*self == known).then(|| Flags::of(self, vec![first]))
    }

    /// Where samples are kept: `--keep`'s directory, and with `--model` the
    /// file's stem under it, since a sample's file does not name its model.
    fn kept_in(&self) -> Option<PathBuf> {
        let stem = self.model.as_ref().and_then(|m| m.file_stem());
        (self.keep.as_ref()).map(|dir| stem.map_or(dir.clone(), |stem| dir.join(stem)))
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
                    propagator: match self.cut {
                        Some(cut) => Propagator::Orthonormal { cut },
                        None => self.propagator.unwrap_or(c.propagator),
                    },
                    samples: self.samples.unwrap_or(c.samples),
                    flip: self.flip.unwrap_or(c.flip),
                    ..c
                })
            })
            .flat_map(|c| {
                let places = match &self.places[..] {
                    [] => vec![c.place],
                    places => places.to_vec(),
                };
                places.into_iter().map(move |place| Case { place, ..c })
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
    if let ["family", "--seed", seed, "--count", count] = args[..] {
        let (Ok(seed), Ok(count)) = (seed.parse(), count.parse()) else {
            usage()
        };
        return family(seed, count, &models("family"));
    }
    let named = args.iter().position(|a| a.starts_with("--"));
    let (command, rest) = args.split_at(named.unwrap_or(args.len()));
    let Some(flags) = Flags::read(rest) else {
        usage()
    };
    let model = || Model::read(flags.model.clone().unwrap_or(models(PYRAZINE)));
    let keep = flags.kept_in();
    if let Some(dir) = &keep {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| fail(format!("{}: {e}", dir.display())));
    }
    let run = |cases| {
        let places = !flags.places.is_empty();
        let cases = flags.of(cases);
        pool(flags.threads).install(|| engine(&model(), &cases, keep.as_deref(), places));
    };
    match command {
        ["elements"] => {
            let Some(case) = flags.for_elements() else {
                usage()
            };
            let nodes = match &flags.nodes[..] {
                [] => &NODES,
                nodes => nodes,
            };
            pool(flags.threads).install(|| elements(&model().lvc, &case, nodes));
        }
        ["exact", half @ ..] => {
            let Some(cases) = flags.for_exact().filter(|_| matches!(half, [] | ["half"])) else {
                usage()
            };
            let model = model();
            pool(flags.threads).install(|| match half {
                [] => exact(&model, &cases, keep.as_deref()),
                _ => exact_half(&model.lvc, cases[0].samples, keep.as_deref()),
            });
        }
        _ if !flags.nodes.is_empty() => usage(),
        ["samples"] if !flags.only_swarms() => run(each(None)),
        _ if flags.only_samples() => usage(),
        ["swarms"] if flags.draw == 0 || !flags.drawn.is_empty() => {
            run(swarms(&flags.drawn, flags.draw));
        }
        _ if flags.mode.is_some() || flags.span.is_some() || flags.only_swarms() => usage(),
        ["grid", start @ ("frozen" | "adiabatic")] => {
            pool(flags.threads).install(|| grid(&model(), start));
        }
        ["starts"] => starts(&model()),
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
        let file = Model::read(models(PYRAZINE));
        let model = &file.lvc;
        let n = 4000;
        let mut reader = LvcSurrogate::new(model.clone(), Signs::Off);
        let mut rng = ChaCha8Rng::seed_from_u64(SEED);
        let p = excited(model.dim());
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
                    flip: Flip::Refuse,
                    place: Place::Shipped,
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
            let first = &kept(&file, start)[0];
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

    /// The flags of `swarms` give the drawn sets asked for, at the cut asked for;
    /// without them its cases are the table's, at [`CUT`].
    #[test]
    fn the_flags_choose_a_swarm() {
        let of = |args: &[&str]| -> Vec<String> {
            let flags = Flags::read(args).expect("the flags");
            assert!(!flags.only_samples());
            let cases = flags.of(swarms(&flags.drawn, flags.draw));
            cases.iter().map(Case::name).collect()
        };
        let table = of(&[]);
        assert_eq!(table.len(), 22);
        assert!(
            table
                .iter()
                .all(|n| !n.contains("cut") && !n.contains("set"))
        );
        let args = "--mode crude --rule state --cut 1e-3 --drawn 9,17 --draw 2";
        let args: Vec<&str> = args.split(' ').collect();
        assert_eq!(
            of(&args),
            [9, 17].map(|n| format!("`Crude`, Wigner {n}, set 2, own state, cut 1e-3"))
        );
        assert!(Flags::read(&["--cut", "1"]).is_none());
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

        let args = ["--mode", "crude", "--rule", "span", "--flip"];
        for (value, file) in [
            ("refuse", "crude-span-0.txt"),
            ("follow", "crude-span-followed-0.txt"),
        ] {
            let cases = Flags::read(&[&args[..], &[value]].concat())
                .unwrap()
                .of(each(None));
            assert_eq!(cases.len(), 1);
            assert_eq!(cases[0].file(0), file);
            let follows = cases[0].settings().flip == Flip::Follow;
            assert_eq!(follows, value == "follow");
        }
        assert!(Flags::read(&["--flip", "whole"]).is_none());

        let place = |list| Flags::read(&[&args[..4], &["--place", list]].concat());
        let cases = place("shipped,first,second,dense").unwrap().of(each(None));
        let files: Vec<String> = cases.iter().map(|c| c.file(0)).collect();
        assert_eq!(
            files,
            [
                "crude-span-0.txt",
                "crude-span-firstalone-0.txt",
                "crude-span-onerepeat-0.txt",
                "crude-span-dense-0.txt"
            ]
        );
        assert_eq!(
            cases[0].settings().spawning,
            each(None)[0].settings().spawning
        );
        let of = |k: usize| {
            let s = cases[k].settings().spawning;
            (s.repeated, s.repeats, s.overlap_cap)
        };
        assert_eq!(of(1), (false, None, None));
        assert_eq!(of(2), (true, Some(1), None));
        assert_eq!(of(3), (true, None, Some(DENSE)));
        assert!(place("sparse").is_none());

        assert!(Flags::read(&["--nodes", "3,8"]).is_none());
        let case = |args: &[&str]| Flags::read(args).unwrap().for_elements();
        let one = case(&["--samples", "2", "--cap", "5", "--nodes", "3"]).unwrap();
        assert_eq!(
            (one.samples, one.cap, one.file(0)),
            (2, 5, "crude-span-cap5-0.txt".into())
        );
        assert!(case(&["--flip", "follow"]).is_none() && case(&["--cap", "3,5"]).is_none());
    }

    /// #7072: mode `Crude`'s elements on a sample's last basis are the integrals of
    /// the model's Hamiltonian, by quadrature to rounding from 7 nodes; without the
    /// curvature they are not.
    #[test]
    fn the_crude_elements_are_the_integrals() {
        let model = Model::read(models(PYRAZINE)).lvc;
        let case = Case {
            cap: 3,
            ..each(None)[0]
        };
        for curved in [true, false] {
            let mut off = vec![];
            let case = Case { curved, ..case };
            ran_to(&model, &case, 0, &mut |backend, basis| {
                off = [3, 7]
                    .map(|n| apart_from_nodes(backend, basis, model.masses(), n))
                    .to_vec();
            });
            for a in &off {
                let ([ds, dh], (left_out, overlap)) = (a.largest, a.left_out);
                println!(
                    "curved {curved}: dS {ds:.1e}, dH {dh:.1e}, {left_out} out, {overlap:.1e}"
                );
                assert!(a.pairs >= 5 && a.pairs + left_out == 6 && overlap < 1e-5);
                assert!(ds <= 1e-10);
            }
            assert_eq!(off[1].largest[1] <= 1e-12, curved);
        }
    }

    /// #7096: a sample's grid starts from the engine's TBF: the same Gaussian and, by
    /// the state at its own centre, the same populations.
    #[test]
    fn an_exact_sample_starts_as_the_engines() {
        let model = Model::read(models(PYRAZINE)).lvc;
        let case = each(None)[0];
        for index in 0..4 {
            let packet = sampled(&model, index);
            let (g, signs) = Draws::Streams(SEED).sample(index, &excited(4));
            let mut backend = Counted::new(LvcSurrogate::new(model.clone(), signs));
            let settings = case.settings();
            let start = run::alone(&mut backend, g, UPPER, model.masses(), 2, &settings);
            let start = start.unwrap();
            let t = &start.tbfs()[0];
            // A small box about its centre, which holds the start alone.
            let axes: Vec<Axis> = (packet.centre.iter())
                .map(|x| Axis {
                    min: x - 6.0,
                    max: x + 6.0,
                    n: 16,
                })
                .collect();
            let w = Wavepacket::frozen(&model, &axes, &packet, DT).unwrap();
            let v = vector(t.carried(), t.signs(), t.state());
            let mut overlap = Complex64::new(0.0, 0.0);
            for i in 0..w.components()[0].len() {
                let x = t.gaussian().value(&w.point(i)).conj();
                overlap += x * (w.components()[0][i] * v[0] + w.components()[1][i] * v[1]);
            }
            let overlap = overlap.norm() * axes.iter().map(Axis::spacing).product::<f64>();
            assert!((overlap - 1.0).abs() < 1e-7, "sample {index}: {overlap}");
            assert!((w.observe().diabatic[0] - v[0] * v[0]).abs() < 1e-12);
        }
    }

    /// `note.md` §10: the samples' centres have the packet's own variance, ½ in every
    /// coordinate and momentum, and each sample another ½ about its centre. The
    /// bar is four standard errors, `½ √(2/n)` each.
    #[test]
    fn the_samples_have_twice_the_packets_variance() {
        let model = Model::read(models(PYRAZINE)).lvc;
        let n = 4000;
        let drawn: Vec<Packet> = (0..n).map(|index| sampled(&model, index)).collect();
        let bar = 4.0 * 0.5 * (2.0 / n as f64).sqrt();
        for k in 0..4 {
            for of in [|p: &Packet, k| p.centre[k], |p: &Packet, k| p.momentum[k]] {
                let v = drawn.iter().map(|p| of(p, k).powi(2)).sum::<f64>() / n as f64;
                assert!((v - 0.5).abs() < bar, "mode {k}: {v}");
            }
        }
    }

    /// The box of the packet itself is [`EXTENT`] inside the edges, and a sample's is
    /// wider at every end by its distance; its points hold its momenta.
    #[test]
    fn a_samples_box_moves_with_it() {
        assert_eq!([31.0, 32.0, 32.1, 41.0].map(smooth), [32, 32, 36, 48]);
        let model = Model::read(models(PYRAZINE)).lvc;
        let mut packet = excited(4);
        for (q, p) in [(0.0, 0.0), (0.6, -0.8)] {
            (packet.centre[2], packet.momentum[2]) = (q, p);
            let axis = moved(&packet, 0.0)[2];
            let band = grid::EDGE_FRACTION * (axis.max - axis.min);
            let by = q.hypot(p);
            let (min, max, momentum) = EXTENT[2];
            assert!((axis.min + band - (min - by)).abs() < 1e-12);
            assert!((axis.max - band - (max + by)).abs() < 1e-12);
            let most = std::f64::consts::PI / axis.spacing();
            assert!(most * (1.0 - MOMENTUM_EDGE) >= momentum + by);
        }
        // A start at rest has none of its momenta out there, one at the last holds a bin there.
        let axes = [(); 4].map(|()| Axis {
            min: -6.0,
            max: 6.0,
            n: 32,
        });
        let outer = [0.0, 8.3].map(|p| {
            packet = excited(4);
            packet.momentum[1] = p;
            outer_momenta(&Wavepacket::frozen(&model, &axes, &packet, DT).unwrap())
        });
        assert!(outer[0] < 1e-12 && outer[1] > 0.2, "{outer:?}");
    }

    /// By hand, one time and three samples: the engine 0.2 over the exact samples and
    /// they 0.1 over the packet.
    #[test]
    fn the_shares_are_the_parts() {
        let exact: Vec<Vec<f64>> = [0.4, 0.5, 0.6].map(|x| vec![x]).to_vec();
        let engine: Vec<Vec<f64>> = [0.6, 0.7, 0.8].map(|x| vec![x]).to_vec();
        let s = shares(&exact, &engine, &[0.4]);
        let se = 0.1 / 3.0_f64.sqrt();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-14, "{a} for {b}");
        (s.error.iter().zip([0.1, 0.2, 0.3])).for_each(|(a, b)| near(*a, b));
        (s.spread.iter().zip([se, 0.0, se])).for_each(|(a, b)| near(*a, b));
        (s.gap.iter().zip([0.1, se])).for_each(|(a, b)| near(*a, b));
        (s.drawn.iter().zip([se, 0.0])).for_each(|(a, b)| near(*a, b));
    }

    /// The spread of `n` samples' mean, constant over the times.
    #[test]
    fn the_draw_leaves_the_standard_error() {
        let curves: Vec<Vec<f64>> = [0.0, 1.0, 2.0].iter().map(|&x| vec![x; 4]).collect();
        assert!((chance(&curves) - (1.0_f64 / 3.0).sqrt()).abs() < 1e-15);
    }

    /// `ensemble` over the model gives each of `case`'s samples to the bit: the
    /// populations and the overlap read from its last basis, and what its run
    /// counted.
    fn ensemble_is(case: Case) {
        let model = Model::read(models(PYRAZINE)).lvc;
        let p = excited(model.dim());
        let packet = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
        let n = case.samples;
        let threads = pool(0);
        let e = run::ensemble(
            &model,
            &p,
            n as usize,
            Draws::Streams(SEED),
            &case.settings(),
            &threads,
        )
        .unwrap();
        let ran: Vec<Ran> = threads.install(|| {
            let one = |index| ran(&model, &case, index);
            (0..n).into_par_iter().map(one).collect()
        });
        let mut reader = LvcSurrogate::new(model, Signs::Off);
        for (k, r) in ran.iter().enumerate() {
            let (o, count) = (&e.outcomes[k], &e.evaluations[k]);
            let last = r.curve.last().unwrap();
            assert_eq!(last.time, EVERY * ROWS as f64);
            let mut rng = points_of(k as u64, ROWS);
            let read = populations(&mut reader, &o.basis, SAMPLE_POINTS, &mut rng);
            assert_eq!(read, [last.s1, last.lower], "sample {k}");
            let c = overlap(&packet, &o.basis);
            assert!(c == last.autocorrelation || -c == last.autocorrelation);
            assert_eq!([count.total, count.overlaps], r.calls);
            assert_eq!(o.basis.tbfs().len(), r.tbfs);
            assert_eq!(
                [o.spawns.len(), o.overlapped],
                [r.children[0], r.children[2]]
            );
            assert_eq!(o.basis.record().smallest_eigenvalue, r.smallest);
        }
        assert!(ran.iter().any(|r| r.children[0] > 0), "a sample spawns");
    }

    /// The first 10 of `samples` at a cap of 3, for its time.
    #[test]
    fn samples_are_an_ensemble_of_pyrazine() {
        for case in each(None) {
            if case.mode != Coupling::Vector && case.span {
                ensemble_is(Case {
                    samples: 10,
                    cap: 3,
                    ..case
                });
            }
        }
    }

    /// The first 10 of `samples` as it runs them, in the modes that refuse none.
    #[test]
    #[ignore = "minutes in release: by hand"]
    fn the_whole_samples_are_an_ensemble_of_pyrazine() {
        for case in each(None) {
            if case.mode != Coupling::Vector {
                ensemble_is(Case {
                    samples: 10,
                    ..case
                });
            }
        }
    }

    /// One seed writes the same four files twice, those of `models/family`, and
    /// each is a member: every number in its range, a tuning mode whose slopes
    /// oppose, the seam within reach. Another seed writes others.
    #[test]
    fn a_family_is_its_seed() {
        const FAMILY_SEED: u64 = 6831;
        let dir = std::env::temp_dir().join(format!("fb-aims-family-{}", std::process::id()));
        let written = |seed: u64| -> Vec<String> {
            family(seed, 4, &dir);
            let read = |k| std::fs::read_to_string(dir.join(format!("{k}.toml"))).unwrap();
            (0..4).map(read).collect()
        };
        let first = written(FAMILY_SEED);
        let other = written(FAMILY_SEED + 1);
        let again = written(FAMILY_SEED);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(first, again);
        for (k, text) in first.iter().enumerate() {
            assert_ne!(text, &other[k]);
            let file = models("family").join(format!("{k}.toml"));
            assert_eq!(text, &std::fs::read_to_string(&file).unwrap());
            let model = Model::read(file).lvc;
            let ev = |x: f64| x * fb_aims::model::HARTREE_IN_EV;
            let within = |x: f64, low: f64, high: f64| {
                assert!((low - 1e-9..=high + 1e-9).contains(&x), "member {k}: {x}");
            };
            for m in model.masses() {
                within(ev(1.0 / m), 0.06, 0.14);
            }
            let gap = ev(model.w0()[3] - model.w0()[0]);
            within(gap, 0.6, 1.0);
            let [a, b, coupling] = model.w1() else {
                panic!("member {k}: three modes")
            };
            within(ev(coupling[1]), 0.10, 0.25);
            assert_eq!([coupling[0], coupling[3]], [0.0; 2]);
            for w in [a, b] {
                within(ev(w[0]).abs(), 0.05, 0.20);
                within(ev(w[3]).abs(), 0.05, 0.20);
                assert_eq!(w[1], 0.0);
            }
            assert!(a[0] * a[3] < 0.0 || b[0] * b[3] < 0.0, "member {k}");
            // On the line to the seam's nearest point the diabats meet at `seam`.
            let slope = [a, b].map(|w| ev(w[3] - w[0]));
            let seam = gap / slope[0].hypot(slope[1]);
            let r = [
                -seam * slope[0] / slope[0].hypot(slope[1]),
                -seam * slope[1] / slope[0].hypot(slope[1]),
                0.0,
            ];
            let w = model.w(&r);
            assert!((w[0] - w[3]).abs() < 1e-14 && w[1] == 0.0, "{w:?}");
            within(seam * std::f64::consts::SQRT_2, 0.0, FAMILY_REACH);
        }
    }

    /// The cut takes out the momenta past the band and leaves the rest: the
    /// adiabatic start of a member loses about 1e-3 of its norm and is
    /// normalized, and in a box whose edge refuses the uncut start within the
    /// first row the cut one goes on.
    #[test]
    fn a_banded_start_stays_off_the_edge() {
        let model = Model::read(models("family/0.toml")).lvc;
        let axes = [Axis {
            min: -15.0,
            max: 15.0,
            n: 64,
        }; 3];
        let whole = || Wavepacket::new(&model, &axes, &excited(3), DT).unwrap();
        assert!(matches!(
            whole().run_to(EVERY),
            Err(grid::Error::Edge { .. })
        ));
        let mut cut = banded(whole(), 5.0).unwrap();
        let s = cut.observe();
        assert!((s.norm - 1.0).abs() < 1e-12, "{}", s.norm);
        assert!((1e-4..1e-2).contains(&(1.0 - cut.autocorrelation().norm_sqr())));
        // Its kinetic energy is less than the start's, whose tail it lacks.
        assert!(s.kinetic.iter().sum::<f64>() < whole().observe().kinetic.iter().sum());
        cut.run_to(EVERY).unwrap();
    }

    /// `--model`'s curves lie beside it, pyrazine's where they were, and its
    /// kept samples in a directory of their own.
    #[test]
    fn a_model_names_its_files() {
        let file = |name| Model::read(models(name)).curve("frozen");
        assert_eq!(file(PYRAZINE), models("pyrazine-grid-frozen.txt"));
        assert_eq!(file("family/2.toml"), models("family/2-grid-frozen.txt"));
        let kept = |args: &[&str]| Flags::read(args).unwrap().kept_in();
        assert_eq!(kept(&["--keep", "d"]), Some("d".into()));
        let with = kept(&["--keep", "d", "--model", "models/family/2.toml"]);
        assert_eq!(with, Some("d/2".into()));
        assert_eq!(kept(&["--model", "models/family/2.toml"]), None);
    }
}
