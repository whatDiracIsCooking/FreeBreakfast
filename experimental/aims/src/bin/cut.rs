//! The 1D cut against the grid (#4961, #4991): the wide and the narrow cut, 50 TBFs
//! sampled from the initial wavepacket's Wigner distribution, each run alone
//! with spawning, the final lower-state population averaged and set beside
//! the grid's. `cargo run --release --locked --bin cut`.
//!
//! `cut --model crossing [--threads n]` runs instead the wide cut's two diabats
//! left undiagonalised, children made by the potential between them ([`crossing`]).
//!
//! `cut --field [--threads n]` runs instead the wide cut from its lower state
//! under a resonant pulse, children made by the field ([`lit`]).

use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use fb_aims::basis::{Coupling, Elements, Propagator};
use fb_aims::electronic::{Eigenvectors, Signs, Surrogate};
use fb_aims::field::{Envelope, Pulse};
use fb_aims::gaussian::Gaussian;
use fb_aims::grid::{Axis, Packet, Snapshot, Wavepacket};
use fb_aims::lvc::{LvcSurrogate, Vectors};
use fb_aims::model::{Cut, Diabatic, Lvc};
use fb_aims::run::{
    Counted, Ensemble, Settings, alone, ensemble, pool, run, run_overlapping, wigner,
};
use fb_aims::spawn::{Beside, Direction, Spawning};

/// The issue's sample count and the run's one seed.
const SAMPLES: usize = 50;
const SEED: u64 = 4961;
/// The readout: the grid's t = 900 (`README.md`, "The grid reference"), 500
/// a.u. after the packet's centre passes x = 0 at about t = 400; on the cut at
/// k = 0 nothing returns (both surfaces are monotone in |x| away from 0).
const TIME: f64 = 900.0;
/// 0.012 bohr a step at the passage's speed: 40 steps across the narrow
/// spike's 20 a.u. and 100 across the wide one's.
const DT: f64 = 1.0;
/// A step that steps over the narrow spike (2.5 of its full widths), for
/// the `Vector` mode's report, not gated.
const COARSE_DT: f64 = 50.0;
/// `Λ_spawn`, a tenth of the wide cut's peak `|τ|` of 0.01 a.u.⁻¹ and a
/// fiftieth of the narrow one's ("Scales of the model" in `note.md`).
const THRESHOLD: f64 = 1e-3;
/// The issue's bar on the lower-state population against the grid's, an
/// estimate, not a bound: multiple spawning is approximate and the mean is
/// over 50 samples (its sampling error alone is printed beside it).
const BAR: f64 = 0.05;

const LOWER: usize = 0;
/// The gated rows' pair elements: Gauss–Hermite at 7 nodes a coordinate
/// (#5009). The rule is exact through t¹³; on the cut its elements converge
/// to 1e-3 of the dense quadrature's at the narrow spike (`basis`'s tests).
const QUADRATURE: Elements = Elements::Quadrature(7);

fn packet() -> Packet {
    Packet {
        state: 1,
        centre: vec![-4.0],
        momentum: vec![20.0],
        alpha: vec![0.5],
    }
}

/// The grid's lower-state population at the readout: [−16, 16) in 640 points
/// at dt = 1, the setup of `grid`'s tests.
fn grid(cut: Cut) -> f64 {
    let s = readout(&cut);
    s.adiabatic[LOWER] / s.norm
}

fn readout<M: Clone + Into<Lvc>>(model: &M) -> Snapshot {
    let axis = Axis {
        min: -16.0,
        max: 16.0,
        n: 640,
    };
    let mut w = Wavepacket::new(model, &[axis], &packet(), 1.0).expect("the grid's packet");
    w.run_to(TIME).expect("the grid's run");
    w.observe()
}

struct Row {
    mean: f64,
    stderr: f64,
    spawns: (usize, usize),
    refusals: usize,
    norm: f64,
    energy: f64,
    /// The largest back-propagation energy excursion over its Verlet bar.
    back: f64,
}

fn summarize<C: Clone>(e: &Ensemble<C>) -> Row {
    let n = e.outcomes.len() as f64;
    let lower: Vec<f64> = e.outcomes.iter().map(|o| o.populations(2)[LOWER]).collect();
    let mean = e.populations[LOWER];
    let var = if n > 1.0 {
        lower.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let counts = e.outcomes.iter().map(|o| o.spawns.len());
    let spawns = || e.outcomes.iter().flat_map(|o| o.spawns.iter());
    Row {
        mean,
        stderr: (var / n).sqrt(),
        spawns: (counts.clone().min().unwrap_or(0), counts.max().unwrap_or(0)),
        refusals: e.outcomes.iter().map(|o| o.refusals.len()).sum(),
        norm: e.outcomes.iter().map(|o| o.norm_drift).fold(0.0, f64::max),
        energy: spawns().map(|s| s.energy_error.abs()).fold(0.0, f64::max),
        back: spawns()
            .filter(|s| s.back.steps > 0)
            .map(|s| s.back.energy_excursion / s.back.verlet_bar)
            .fold(0.0, f64::max),
    }
}

fn settings(mode: Coupling, spawning: Spawning, dt: f64, elements: Elements) -> Settings {
    Settings {
        mode,
        spawning,
        dt,
        time: TIME,
        elements,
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

const HEADER: &str =
    "mode     dir      lower  ±stderr   Δ grid   spawns   refused   |Δnorm|      |ΔE|  back/bar";

fn line(mode: Coupling, label: &str, r: &Row, reference: f64) -> String {
    format!(
        "{:<8} {:<6} {:>7.4} {:>8.4} {:>+8.4} {:>8} {:>9} {:>9.1e} {:>9.1e} {:>9.2}",
        format!("{mode:?}"),
        label,
        r.mean,
        r.stderr,
        r.mean - reference,
        format!("{}-{}", r.spawns.0, r.spawns.1),
        r.refusals,
        r.norm,
        r.energy,
        r.back,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] => cuts(),
        ["--model", "crossing"] => crossing(0),
        ["--model", "crossing", "--threads", n] if n.parse::<usize>().is_ok() => {
            crossing(n.parse().unwrap())
        }
        ["--field"] => lit(0),
        ["--field", "--threads", n] if n.parse::<usize>().is_ok() => lit(n.parse().unwrap()),
        _ => {
            eprintln!("usage: cut [--model crossing | --field [--threads N]]");
            std::process::exit(2);
        }
    }
}

/// How one row of [`crossing`] is run: the mode and its elements, the threshold, the
/// children beside the first and the propagator.
type Case = (Coupling, Elements, f64, Option<Beside>, Propagator);

/// The crossing's gated `Spawning::potential_threshold`.
const MIXING: f64 = 0.1;
/// Its gated `Spawning::beside`: #6839's seven children, 0.8 apart in momentum,
/// `exp(−0.8²/8α)` at the packet's width of 0.5.
const BESIDE: Beside = Beside {
    each_side: 3,
    overlap: 0.85,
};
/// The issue's bar beyond three standard errors on the population that crosses,
/// an estimate: the size of the cuts' own departures.
const CROSSING_BAR: f64 = 0.03;

/// `models/crossing.toml`, whose coupling is a potential between its two
/// diabats, a block each: the population of state 0 after one passage, 50
/// samples from state 1, against the grid's of the same model whole: by one
/// child a crossing, and by [`BESIDE`] in orthonormal coordinates. The second's
/// rows at the gated threshold are held to the issue's bars; those at others, with
/// other children beside the first, and at a tenth of the coupling, with the
/// Landau-Zener value, are not, nor is any row in mode `Crude` (#7070), one beside
/// each of mode `Vector`'s by the threshold, or mode `Vector`'s by the quadrature.
fn crossing(threads: usize) {
    let pool = pool(threads);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/crossing.toml");
    let whole = Lvc::read(&path).expect("the model");
    let w0: Vec<Vec<f64>> = (whole.w0().chunks(2))
        .map(|row| row.iter().map(|x| x / 10.0).collect())
        .collect();
    let w1: Vec<Vec<f64>> = whole.w1()[0].chunks(2).map(<[f64]>::to_vec).collect();
    let tenth = Lvc::new(whole.masses().to_vec(), &[whole.k().to_vec()], &w0, &[w1])
        .expect("the model at a tenth of the coupling");
    println!(
        "two diabats, {SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, \
         direction P, back-propagation and repeated spawning on"
    );
    let mut all = true;
    let thresholds = [MIXING, 0.05, 0.2, 0.5, 1.0];
    let tenths = thresholds.map(|x| x / 10.0);
    for (name, model, thresholds, extra) in [
        ("the coupling", &whole, thresholds, [0.02, 0.07, 0.15]),
        ("a tenth of it", &tenth, tenths, [0.002, 0.007, 0.015]),
    ] {
        let s = pool.install(|| readout(model));
        let reference = s.diabatic[LOWER] / s.norm;
        println!(
            "\n{name}, W = {}: grid population of state 0 {reference:.4}, Landau-Zener {:.4}",
            model.w0()[1],
            landau_zener(model)
        );
        println!("{HEADER}   d asked  capped  evals  verdict");
        let mut row = |label: &str, rule: Case, gated: bool| {
            let (mode, elements, threshold, beside, propagator) = rule;
            let spawning = Spawning {
                potential_threshold: Some(threshold),
                beside,
                ..Spawning::new(Direction::Momentum)
            };
            let s = Settings {
                propagator,
                ..settings(mode, spawning, DT, elements)
            };
            let e = pool.install(|| crossings(model, &s));
            // Those beside a first child have not its energy.
            let first = (e.outcomes.iter().flat_map(|o| &o.spawns))
                .filter(|s| s.beside.is_none())
                .map(|s| s.energy_error.abs())
                .fold(0.0, f64::max);
            let r = Row {
                energy: first,
                ..summarize(&e)
            };
            let asked: usize = e.evaluations.iter().map(|c| c.coupling).sum();
            let evaluations: usize = e.evaluations.iter().map(|c| c.total).sum();
            let capped = (e.outcomes.iter())
                .filter(|o| o.basis.tbfs().len() == spawning.cap)
                .count();
            let pass = (r.mean - reference).abs() <= 3.0 * r.stderr + CROSSING_BAR
                && r.energy <= 1e-12
                && asked == 0;
            all &= pass || !gated;
            let verdict = match (gated, pass) {
                (false, _) => "(not gated)",
                (true, true) => "PASS",
                (true, false) => "FAIL",
            };
            println!(
                "{} {asked:>9} {capped:>7} {:>6}  {verdict} {elements:?}",
                line(mode, label, &r, reference),
                evaluations / SAMPLES,
            );
        };
        let (vector, centroid) = (Coupling::Vector, Elements::Centroid);
        let orthonormal = Propagator::Orthonormal { cut: 1e-6 };
        println!("one child, by the threshold:");
        for mode in [vector, Coupling::Crude] {
            for x in thresholds {
                let case = (mode, centroid, x, None, Propagator::Midpoint);
                row(&format!("{x}"), case, false);
            }
        }
        println!("{BESIDE:?}, orthonormal, by the threshold:");
        let centres = Elements::Centres;
        for x in thresholds.into_iter().chain(extra) {
            let gated = name == "the coupling" && x == thresholds[0];
            let mut run = |mode, elements| {
                let case = (mode, elements, x, Some(BESIDE), orthonormal);
                row(&format!("{x}"), case, gated);
            };
            run(vector, centres);
            // The rest at one row each: the four agree to the digits printed.
            if gated {
                run(vector, centroid);
                run(Coupling::Overlap, centres);
                run(Coupling::Overlap, centroid);
            }
        }
        for x in thresholds.into_iter().chain(extra) {
            let case = (Coupling::Crude, centroid, x, Some(BESIDE), orthonormal);
            row(&format!("{x}"), case, false);
        }
        // Mode `Crude`'s elements are exact on straight lines, energies too; mode
        // `Vector`'s are by the quadrature, and the two are to be one row.
        let case = (vector, QUADRATURE, thresholds[0], Some(BESIDE), orthonormal);
        row(&format!("{}", thresholds[0]), case, false);
        if name != "the coupling" {
            continue;
        }
        // The region is open at the start there, so that no child joins late.
        let early = thresholds[1];
        println!("others beside it at the threshold {early}, each side and overlap:");
        for overlap in [0.6, 0.85] {
            for each_side in 1..=3 {
                let beside = Some(Beside { each_side, overlap });
                let case = (vector, centres, early, beside, orthonormal);
                row(&format!("{each_side} {overlap}"), case, false);
            }
        }
        println!("{BESIDE:?} at the threshold {early}, midpoint:");
        let case = (vector, centres, early, Some(BESIDE), Propagator::Midpoint);
        row("mid", case, false);
    }
    println!(
        "\nbar: |Δ grid| <= 3 stderr + {CROSSING_BAR} with {BESIDE:?} at the threshold {MIXING}, a first \
         child's energy within 1e-12, no d asked: {}",
        if all { "PASS" } else { "FAIL" }
    );
}

/// `1 − exp(−2π W² / (v |F_0 − F_1|))` at the packet's centre, its speed at the
/// crossing, x = 0, by the energy of its state's straight line.
fn landau_zener(model: &Lvc) -> f64 {
    let (p, m, f) = (packet(), model.masses()[0], &model.w1()[0]);
    let kinetic = p.momentum[0].powi(2) / (2.0 * m) + f[3] * p.centre[0];
    let v = (2.0 * kinetic / m).sqrt();
    let w = model.w0()[1];
    1.0 - (-std::f64::consts::TAU * w * w / (v * (f[0] - f[3]).abs())).exp()
}

/// [`ensemble`]'s samples and seeds over `model`'s two diabats, a block each.
fn crossings(model: &Lvc, s: &Settings) -> Ensemble<Vectors> {
    let p = packet();
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let starts: Vec<Gaussian> = (0..SAMPLES).map(|_| wigner(&mut rng, &p)).collect();
    let (outcomes, evaluations): (Vec<_>, Vec<_>) = (starts.into_par_iter().enumerate())
        .map(|(k, g)| {
            let e = LvcSurrogate::new(model.clone(), Signs::Seeded(SEED + 1 + k as u64));
            let mut e = Counted::new(e.with_blocks(&[vec![0], vec![1]]).expect("two blocks"));
            let basis = alone(&mut e, g, p.state, model.masses(), 2, s).expect("the TBF");
            let o = run_overlapping(&mut e, basis, 2, s).expect("the run");
            (o, e.count)
        })
        .unzip();
    let mean = |state: usize| {
        let all = outcomes.iter().map(|o| o.populations(2)[state]);
        all.sum::<f64>() / SAMPLES as f64
    };
    Ensemble {
        evaluations,
        populations: vec![mean(0), mean(1)],
        outcomes,
    }
}

/// The pulse's length: the packet goes from x = −4 to about −2 in it.
const PULSE: f64 = 200.0;
/// The gated `Spawning::potential_threshold` of the field's children.
const LIT: f64 = 0.02;
/// The issue's bar beyond three standard errors on the population the pulse
/// moves, an estimate.
const LIT_BAR: f64 = 0.03;

/// The wide cut, a unit dipole between its two diabats, from the lower state
/// under a sin² pulse over t = 0 to [`PULSE`] resonant with the gap at the
/// packet's centre: the upper adiabatic population once the pulse is over, and
/// after the crossing at x = 0 too, 50 samples against the grid's. The rows at
/// the pulse's end at the gated threshold are held to the issue's bar, in mode
/// `Crude` too (#7076), whose elements are its own whichever are named.
fn lit(threads: usize) {
    let pool = pool(threads);
    let centre = f64::hypot(Cut::WIDE.cone.kappa * 4.0, 0.5 * Cut::WIDE.gap());
    let pulse = Pulse {
        amplitude: 0.01,
        envelope: Envelope::SinSquared { duration: PULSE },
        omega: 2.0 * centre,
        centre: 0.5 * PULSE,
        phase: 0.0,
    };
    println!(
        "the wide cut from its lower state, {SAMPLES} samples, seed {SEED}, dt = {DT}; a sin² \
         pulse of {} a.u. at ω = {:.4}, over t = 0 to {PULSE}",
        pulse.amplitude, pulse.omega
    );
    let mut all = true;
    let mut row = |label: &str, spawning: Spawning, s: Settings, reference: f64, gated: bool| {
        let e = pool.install(|| lit_samples(&Settings { spawning, ..s }));
        let r = summarize(&e);
        let upper = 1.0 - r.mean;
        let pass = (upper - reference).abs() <= 3.0 * r.stderr + LIT_BAR;
        all &= pass || !gated;
        let evaluations: usize = e.evaluations.iter().map(|c| c.total).sum();
        println!(
            "{:<8} {label:<16} {upper:>7.4} {:>8.4} {:>+8.4} {:>8} {evaluations:>12} {:>9.1e}  {}",
            format!("{:?}", s.mode),
            r.stderr,
            upper - reference,
            format!("{}-{}", r.spawns.0, r.spawns.1),
            r.norm,
            match (gated, pass) {
                (false, _) => "(not gated)",
                (true, true) => "PASS",
                (true, false) => "FAIL",
            }
        );
    };
    let spawning = |threshold, direction| Spawning {
        potential_threshold: Some(threshold),
        ..Spawning::new(direction)
    };
    let modes = [Coupling::Vector, Coupling::Overlap, Coupling::Crude];
    // Mode `Crude` has its own elements, under the default's name.
    let own = |mode, elements| match mode {
        Coupling::Crude => Elements::Centroid,
        _ => elements,
    };
    let of = |mode, time, elements| Settings {
        time,
        field: Some((pulse, [1.0, 0.0, 0.0])),
        ..settings(mode, Spawning::new(Direction::Momentum), DT, elements)
    };
    const HEADER: &str = "mode     threshold          upper  ±stderr   Δ grid   spawns  evaluations   |Δnorm|  verdict";

    let reference = lit_grid(pulse, PULSE);
    for elements in [Elements::Centroid, Elements::Centres] {
        println!(
            "\nt = {PULSE}, {elements:?}: grid upper-state population {reference:.4}\n{HEADER}"
        );
        for mode in modes {
            if own(mode, elements) != elements {
                continue;
            }
            let s = of(mode, PULSE, elements);
            for threshold in [LIT / 4.0, LIT, 2.5 * LIT, 5.0 * LIT] {
                let spawning = spawning(threshold, Direction::Momentum);
                let gated = threshold == LIT;
                row(&threshold.to_string(), spawning, s, reference, gated);
            }
            let spawning = Spawning {
                back_propagation: false,
                ..spawning(LIT, Direction::Momentum)
            };
            row(&format!("{LIT}, at the top"), spawning, s, reference, false);
        }
    }
    // The crossing after the pulse, by the cuts' own gated settings.
    let dark = Pulse {
        amplitude: 0.0,
        ..pulse
    };
    for (name, pulse) in [("the pulse", pulse), ("no pulse", dark)] {
        let reference = lit_grid(pulse, TIME);
        println!("\nt = {TIME}, {QUADRATURE:?}, {name}: grid {reference:.4}\n{HEADER}");
        for mode in modes {
            let mut s = of(mode, TIME, own(mode, QUADRATURE));
            s.field = s.field.map(|(_, along)| (pulse, along));
            row(
                &LIT.to_string(),
                spawning(LIT, Direction::Coupling),
                s,
                reference,
                false,
            );
        }
    }
    println!(
        "\nbar: |Δ grid| <= 3 stderr + {LIT_BAR} at the pulse's end and the threshold {LIT}: {}",
        if all { "PASS" } else { "FAIL" }
    );
}

/// The packet of [`packet`] on the lower state.
fn lower_packet() -> Packet {
    Packet {
        state: LOWER,
        ..packet()
    }
}

/// The unit dipole between the diabats.
fn dipole() -> Vec<Vec<f64>> {
    vec![vec![0.0, 1.0], vec![1.0, 0.0]]
}

/// The grid's upper-state population under `pulse` at `time`.
fn lit_grid(pulse: Pulse, time: f64) -> f64 {
    let axis = Axis {
        min: -16.0,
        max: 16.0,
        n: 640,
    };
    let mut w = Wavepacket::new(&Cut::WIDE, &[axis], &lower_packet(), 1.0)
        .and_then(|w| w.with_field(&dipole(), pulse))
        .expect("the grid's packet");
    w.run_to(time).expect("the grid's run");
    let s = w.observe();
    s.adiabatic[1 - LOWER] / s.norm
}

/// [`ensemble`]'s samples and seeds from the lower state, over the wide cut as
/// a linear-vibronic model with the dipole.
fn lit_samples(s: &Settings) -> Ensemble<Vectors> {
    let p = lower_packet();
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let starts: Vec<Gaussian> = (0..SAMPLES).map(|_| wigner(&mut rng, &p)).collect();
    let (outcomes, evaluations): (Vec<_>, Vec<_>) = (starts.into_par_iter().enumerate())
        .map(|(k, g)| {
            let signs = Signs::Seeded(SEED + 1 + k as u64);
            let e = LvcSurrogate::new(Lvc::from(Cut::WIDE), signs);
            let mut e = Counted::new(e.with_dipole(&[dipole()]).expect("the dipole"));
            let basis = alone(&mut e, g, p.state, &[Cut::WIDE.mass()], 2, s).expect("the TBF");
            let o = run_overlapping(&mut e, basis, 2, s).expect("the run");
            (o, e.count)
        })
        .unzip();
    let mean = |state: usize| {
        let all = outcomes.iter().map(|o| o.populations(2)[state]);
        all.sum::<f64>() / SAMPLES as f64
    };
    Ensemble {
        evaluations,
        populations: vec![mean(0), mean(1)],
        outcomes,
    }
}

fn cuts() {
    let pool = pool(0);
    let directions = [
        (Direction::Coupling, "d"),
        (Direction::GradientDifference, "∇ΔE"),
        (Direction::Momentum, "P"),
    ];
    let modes = [Coupling::Vector, Coupling::Overlap];
    let cuts = [(Cut::WIDE, "wide"), (Cut::NARROW, "narrow")];
    let mut all = true;
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, Λ_spawn = {THRESHOLD:e}, \
         back-propagation and repeated spawning on"
    );
    let references: Vec<f64> = cuts.iter().map(|(c, _)| grid(*c)).collect();
    for ((cut, name), &reference) in cuts.iter().zip(&references) {
        println!(
            "\n{name} cut (gap {}): grid lower-state population {reference:.4}",
            cut.gap()
        );
        println!("{HEADER}  verdict");
        for mode in modes {
            for (direction, dname) in directions {
                let s = settings(mode, Spawning::new(direction), DT, QUADRATURE);
                let r = summarize(
                    &ensemble(cut, &packet(), SAMPLES, SEED, &s, &pool).expect("the run"),
                );
                let verdict = if direction == Direction::Coupling {
                    let pass = (r.mean - reference).abs() <= BAR
                        && r.norm <= 1e-12
                        && r.energy <= 1e-10
                        && r.back <= 1.0;
                    all &= pass;
                    if pass { "PASS" } else { "FAIL" }
                } else {
                    "(not gated)"
                };
                println!("{}  {verdict}", line(mode, dname, &r, reference));
            }
            // The zeroth-order baseline (#4991), the same run at the centroid.
            let s = settings(
                mode,
                Spawning::new(Direction::Coupling),
                DT,
                Elements::Centroid,
            );
            let r =
                summarize(&ensemble(cut, &packet(), SAMPLES, SEED, &s, &pool).expect("the run"));
            println!(
                "{}  (zeroth order, the baseline)",
                line(mode, "d, c0", &r, reference)
            );
        }
    }

    println!("\nnot gated: the diagnosis, direction d (label: what differs from the gated row)");
    for ((cut, name), &reference) in cuts.iter().zip(&references) {
        println!("\n{name} cut, grid {reference:.4}");
        println!("{HEADER}");
        for mode in modes {
            let base = Spawning::new(Direction::Coupling);
            let variants = [
                (
                    "4961",
                    Spawning {
                        back_propagation: false,
                        repeated: false,
                        ..base
                    },
                ),
                (
                    "back",
                    Spawning {
                        repeated: false,
                        ..base
                    },
                ),
                (
                    "Λ/5",
                    Spawning {
                        threshold: THRESHOLD / 5.0,
                        ..base
                    },
                ),
                (
                    "Λ/25",
                    Spawning {
                        threshold: THRESHOLD / 25.0,
                        ..base
                    },
                ),
            ];
            for (label, spawning) in variants {
                let s = settings(mode, spawning, DT, Elements::Centroid);
                let r = summarize(
                    &ensemble(cut, &packet(), SAMPLES, SEED, &s, &pool).expect("the run"),
                );
                println!("{}", line(mode, label, &r, reference));
            }
            // The initial wavefunction itself: one TBF at the packet's centre.
            let s = settings(mode, base, DT, Elements::Centroid);
            let r = summarize(&centre(cut, &s));
            println!("{}", line(mode, "centre", &r, reference));
        }
    }

    println!(
        "\nnot gated: the quadrature's least node count a coordinate (gated: {}), direction d",
        nodes(QUADRATURE)
    );
    for ((cut, name), &reference) in cuts.iter().zip(&references) {
        println!("\n{name} cut, grid {reference:.4}");
        println!("{HEADER}");
        for mode in modes {
            for n in [15, 31] {
                let s = settings(
                    mode,
                    Spawning::new(Direction::Coupling),
                    DT,
                    Elements::Quadrature(n),
                );
                let r = summarize(
                    &ensemble(cut, &packet(), SAMPLES, SEED, &s, &pool).expect("the run"),
                );
                println!("{}", line(mode, &format!("n={n}"), &r, reference));
            }
            let s = settings(mode, Spawning::new(Direction::Coupling), DT, QUADRATURE);
            let r = summarize(&centre(cut, &s));
            println!("{}", line(mode, "centre", &r, reference));
        }
    }

    println!("\nnot gated: the narrow cut at dt = {COARSE_DT}, stepping over its spike");
    println!("{HEADER}");
    for mode in modes {
        let s = settings(
            mode,
            Spawning::new(Direction::Coupling),
            COARSE_DT,
            Elements::Centroid,
        );
        match ensemble(&Cut::NARROW, &packet(), SAMPLES, SEED, &s, &pool) {
            Ok(e) => println!("{}", line(mode, "dt=50", &summarize(&e), references[1])),
            Err(err) => println!("{mode:?}: refused: {err}"),
        }
    }
    println!(
        "\nbar: |Δ grid| <= {BAR} with direction d in both modes, norm within 1e-12, \
         child energy within 1e-10, back-propagation within its Verlet bar: {}",
        if all { "PASS" } else { "FAIL" }
    );
}

/// The least node count of a quadrature.
fn nodes(elements: Elements) -> usize {
    match elements {
        Elements::Quadrature(n) => n,
        Elements::Centroid | Elements::Centres => 1,
    }
}

/// One TBF with the packet's own centre, momentum and width: the initial
/// wavefunction exactly, with no sampling.
fn centre(cut: &Cut, s: &Settings) -> Ensemble<Eigenvectors> {
    let p = packet();
    let mut e = Surrogate::new(*cut, Signs::Seeded(SEED));
    let g = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
    let basis = alone(&mut e, g, p.state, &[cut.mass()], 2, s).expect("the TBF");
    let o = run(&mut e, basis, 2, s).expect("the run");
    let populations = o.populations(2);
    Ensemble {
        outcomes: vec![o],
        evaluations: vec![],
        populations,
    }
}
