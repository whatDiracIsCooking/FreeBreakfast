//! The 2D cone against the grid (#4962, #5006): a packet on the upper state
//! aimed past the intersection at three impact offsets, 50 TBFs sampled from
//! its Wigner distribution, each run alone with #4991's spawning, the final
//! lower-state population averaged and set beside the grid's, in the two
//! coupling modes (`Vector`, `Overlap`); the TBF count, the evaluations and
//! those asking for a coupling vector; the centroid coupling and `S`'s
//! smallest eigenvalue per run; the three spawn directions; the lower-state
//! density behind the intersection, where the grid's two halves meet with
//! the geometric phase; and the seeded set on a 1-thread and a 4-thread
//! pool, compared bit for bit. Then direction d again in both modes with
//! the pair elements by quadrature (#5009, rows `d GH7`), beside the
//! zeroth-order rows; and direction d in both modes with the pair elements
//! from the TBFs' own centres (#5421, rows `d ctr`), not gated.
//! `cargo run --release --locked --bin cone`.
//!
//! `cone --substeps n` runs instead the amplitude step's cost (#5427):
//! mode `Vector` along d at offsets 0 and one width, at `n` amplitude
//! substeps (`Settings::substeps`), the lower population and the norm's
//! drift, mean and largest over the samples (measurements.md, "What the amplitude
//! step costs").
//!
//! `cone --selection none | energy | decoherence [--epsilon e]` runs instead
//! what a selection does to the ensemble (#5430): mode `Vector` along d and
//! mode `Overlap` along the gradient difference at the three offsets, with
//! `Settings::selection` that rule at `epsilon` (default 1e-4), each row's
//! lower population against the grid, the final TBF count, the evaluations
//! and the selections a run; then the seeded set with that selection on a
//! 1-thread and a 4-thread pool (measurements.md, "Selection on the cone").
//!
//! `cone --crude [--offset 0 | 1 | 3]` runs instead mode `Crude` beside the
//! other two (#6232), each along d and along the gradient difference, at the
//! three offsets or the one of that many widths, each beside the grid of its
//! mode's own start: the binary's columns and the overlaps a run (measurements.md, "Mode `Crude` on the cone").

use fb_aims::basis::{Coupling, Elements};
use fb_aims::electronic::Eigenvectors;
use fb_aims::gaussian::Gaussian;
use fb_aims::grid::{Axis, Packet, Wavepacket};
use fb_aims::model::Cone;
use fb_aims::run::{Ensemble, Settings, ensemble, pool};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Direction, Spawning};
use num_complex::Complex64;

/// The issue's sample count and the run's one seed.
const SAMPLES: usize = 50;
const SEED: u64 = 4962;
/// The packet: upper state, x = −4 (the cut's start, 4 bohr from the
/// intersection, so the grid packet's sign jump is under e⁻¹⁶ in density),
/// momentum 20 along x, α = 0.5.
const X0: f64 = -4.0;
const P0: f64 = 20.0;
const ALPHA: f64 = 0.5;
/// "One width": the density's standard deviation `1/(2√α)`, 0.707 bohr.
const WIDTH: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// The readout: the centre passes x = 0 near t = 360 (it accelerates down the
/// upper cone from v = 0.010 to 0.012); by t = 600 it is about 3 bohr past
/// the intersection, where `|d| = 1/(2ρ)` is under 0.17 bohr⁻¹ and `|τ|`
/// under 2e-3, and nothing has come back.
const TIME: f64 = 600.0;
const DT: f64 = 1.0;
/// The population estimate of #4961, reported, not gated (#4991 closed with
/// the wide cut's bar unmet).
const BAR: f64 = 0.05;
const LOWER: usize = 0;
const STATES: usize = 2;
/// The quadrature rows' pair elements, the cut's gated choice (#5009).
const QUADRATURE: Elements = Elements::Quadrature(7);
/// The selection's draws' seed (`run::ensemble` puts sample k on stream k),
/// apart from the Wigner draws' `SEED`.
const SELECTION_SEED: u64 = 5430;
/// `--epsilon`'s default: the selection tests' threshold (a.u. of energy).
const EPSILON: f64 = 1e-4;

/// The grid: x on [−12, 12) in 320 points (dx = 0.075, p to ±42), y on
/// [−8, 8) in 128 (dy = 0.125, p to ±25); `grid::Error::Edge` refuses a run
/// that puts more than 1e-8 in the outer 5% of either axis.
fn axes() -> [Axis; 2] {
    [
        Axis {
            min: -12.0,
            max: 12.0,
            n: 320,
        },
        Axis {
            min: -8.0,
            max: 8.0,
            n: 128,
        },
    ]
}

fn packet(offset: f64) -> Packet {
    Packet {
        state: 1,
        centre: vec![X0, offset],
        momentum: vec![P0, 0.0],
        alpha: vec![ALPHA, ALPHA],
    }
}

fn settings(mode: Coupling, direction: Direction, dt: f64) -> Settings {
    Settings {
        mode,
        spawning: Spawning::new(direction),
        dt,
        time: TIME,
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
    }
}

/// The grid's lower-state population and its lower-state density at the readout.
fn grid(offset: f64) -> (f64, Wavepacket) {
    read(Wavepacket::new(
        &Cone::STANDARD,
        &axes(),
        &packet(offset),
        DT,
    ))
}

/// [`grid`]'s from the start mode `Crude`'s first TBF stands for, one state over
/// the whole packet ([`Wavepacket::frozen`]).
fn grid_frozen(offset: f64) -> (f64, Wavepacket) {
    read(Wavepacket::frozen(
        &Cone::STANDARD,
        &axes(),
        &packet(offset),
        DT,
    ))
}

fn read(w: Result<Wavepacket, fb_aims::grid::Error>) -> (f64, Wavepacket) {
    let mut w = w.expect("the grid's packet");
    w.run_to(TIME).expect("the grid's run stays off the edge");
    let s = w.observe();
    (s.adiabatic[LOWER] / s.norm, w)
}

struct Row {
    mean: f64,
    stderr: f64,
    spawns: (usize, usize),
    /// The final TBF count over the runs, smallest and largest.
    tbfs: (usize, usize),
    /// Electronic-structure evaluations a run, and those asking for a coupling
    /// vector, means over the runs (the initial TBF's included).
    evaluations: f64,
    coupling_evaluations: f64,
    norm: f64,
    /// The runs whose norm drift is within the integrator's bound plus 1e-12 of rounding.
    norm_ok: usize,
    energy: f64,
    back: f64,
    /// Over the runs: the median and largest of each run's largest centroid `|d|`.
    coupling: (f64, f64),
    /// Over the runs: the median and smallest of each run's smallest eigenvalue of `S`.
    smallest: (f64, f64),
    /// Selections that drew a run, mean over the runs.
    selections: f64,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn summarize(e: &Ensemble<Eigenvectors>) -> Row {
    let n = e.outcomes.len() as f64;
    let lower: Vec<f64> = e
        .outcomes
        .iter()
        .map(|o| o.populations(STATES)[LOWER])
        .collect();
    let mean = e.populations[LOWER];
    let var = lower.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let counts = e.outcomes.iter().map(|o| o.spawns.len());
    let tbfs = e.outcomes.iter().map(|o| o.basis.tbfs().len());
    let spawns = || e.outcomes.iter().flat_map(|o| o.spawns.iter());
    let d: Vec<f64> = e
        .outcomes
        .iter()
        .map(|o| o.basis.record().largest_coupling)
        .collect();
    let s: Vec<f64> = e
        .outcomes
        .iter()
        .map(|o| o.basis.record().smallest_eigenvalue)
        .collect();
    Row {
        mean,
        stderr: (var / n).sqrt(),
        spawns: (counts.clone().min().unwrap_or(0), counts.max().unwrap_or(0)),
        tbfs: (tbfs.clone().min().unwrap_or(0), tbfs.max().unwrap_or(0)),
        evaluations: e.evaluations.iter().map(|c| c.total as f64).sum::<f64>() / n,
        coupling_evaluations: e.evaluations.iter().map(|c| c.coupling as f64).sum::<f64>() / n,
        norm: e.outcomes.iter().map(|o| o.norm_drift).fold(0.0, f64::max),
        norm_ok: e
            .outcomes
            .iter()
            .filter(|o| o.norm_drift <= o.norm_bound + 1e-12)
            .count(),
        energy: spawns().map(|s| s.energy_error.abs()).fold(0.0, f64::max),
        back: spawns()
            .filter(|s| s.back.steps > 0)
            .map(|s| s.back.energy_excursion / s.back.verlet_bar)
            .fold(0.0, f64::max),
        coupling: (median(d.clone()), d.iter().copied().fold(0.0, f64::max)),
        smallest: (
            median(s.clone()),
            s.iter().copied().fold(f64::INFINITY, f64::min),
        ),
        selections: e
            .outcomes
            .iter()
            .map(|o| o.selections.len() as f64)
            .sum::<f64>()
            / n,
    }
}

const HEADER: &str = "mode     dir     lower  ±stderr   Δ grid  spawns   TBFs    evals  d-evals   |Δnorm| norm ok      |ΔE|  back/bar   |d|c med    |d|c max  eigS med  eigS min";

fn line(mode: Coupling, dname: &str, r: &Row, reference: f64) -> String {
    format!(
        "{:<8} {:<5} {:>7.4} {:>8.4} {:>+8.4} {:>7} {:>6} {:>8.1} {:>8.1} {:>9.1e} {:>7} {:>9.1e} {:>9.2} {:>10.3} {:>11.3} {:>9.3} {:>9.3}",
        format!("{mode:?}"),
        dname,
        r.mean,
        r.stderr,
        r.mean - reference,
        format!("{}-{}", r.spawns.0, r.spawns.1),
        format!("{}-{}", r.tbfs.0, r.tbfs.1),
        r.evaluations,
        r.coupling_evaluations,
        r.norm,
        format!("{}/{SAMPLES}", r.norm_ok),
        r.energy,
        r.back,
        r.coupling.0,
        r.coupling.1,
        r.smallest.0,
        r.smallest.1,
    )
}

/// The density of `state` marginal over x > 0, `∫ ρ_I(x, y) dx`, at each y
/// of the grid; for an ensemble, the mean over its runs of
/// `|Σ_{i on I} c_i χ_i(r)|²` (the real state's own factor is 1; the runs,
/// one initial TBF each, do not interfere with each other).
fn marginal_grid(w: &Wavepacket, state: usize) -> Vec<f64> {
    let [ax, ay] = axes();
    let rho = w.adiabatic_density(state);
    let mut out = vec![0.0; ay.n];
    for i in 0..ax.n {
        if ax.point(i) <= 0.0 {
            continue;
        }
        for (j, o) in out.iter_mut().enumerate() {
            *o += rho[i * ay.n + j] * ax.spacing();
        }
    }
    out
}

fn marginal_ensemble(e: &Ensemble<Eigenvectors>, state: usize) -> Vec<f64> {
    let [ax, ay] = axes();
    let mut out = vec![0.0; ay.n];
    let runs = e.outcomes.len() as f64;
    for o in &e.outcomes {
        let on: Vec<(Complex64, &Gaussian)> = o
            .basis
            .tbfs()
            .iter()
            .zip(o.basis.amplitudes())
            .filter(|(t, _)| t.state() == state)
            .map(|(t, c)| (*c, t.gaussian()))
            .collect();
        for i in 0..ax.n {
            let x = ax.point(i);
            if x <= 0.0 {
                continue;
            }
            for (j, out) in out.iter_mut().enumerate() {
                let r = [x, ay.point(j)];
                let psi: Complex64 = on.iter().map(|(c, g)| c * g.value(&r)).sum();
                *out += psi.norm_sqr() * ax.spacing() / runs;
            }
        }
    }
    out
}

/// Whether two ensembles are the same bits: populations, evaluations, and
/// each run's spawns, selections, amplitudes and norm drift.
fn identical(a: &Ensemble<Eigenvectors>, b: &Ensemble<Eigenvectors>) -> bool {
    a.populations == b.populations
        && a.evaluations == b.evaluations
        && a.outcomes.len() == b.outcomes.len()
        && a.outcomes.iter().zip(&b.outcomes).all(|(x, y)| {
            x.spawns == y.spawns
                && x.selections == y.selections
                && x.basis.amplitudes() == y.basis.amplitudes()
                && x.norm_drift == y.norm_drift
        })
}

/// The cone's seeded set at offset 0, `samples` samples,
/// on a 1-thread and a 4-thread pool.
fn thread_check(samples: usize, s: &Settings) -> bool {
    let run = |threads| {
        ensemble(
            &Cone::STANDARD,
            &packet(0.0),
            samples,
            SEED,
            s,
            &pool(threads),
        )
        .expect("the run")
    };
    identical(&run(1), &run(4))
}

/// The `--substeps n` rows: mode `Vector` along d at offsets 0 and one
/// width, the amplitude step in `n` substeps.
fn substeps_rows(n: usize) {
    let pool = pool(0);
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, mode Vector, direction d, \
         #4991's spawning (repeated), {n} amplitude substeps"
    );
    println!(
        "{:<10} {:>3} {:>9} {:>8} {:>10} {:>10} {:>10} {:>8}",
        "offset", "n", "lower", "±stderr", "drift mean", "drift max", "bound max", "seconds"
    );
    for (offset, name) in [(0.0, "0"), (WIDTH, "one width")] {
        let start = std::time::Instant::now();
        let e = ensemble(
            &Cone::STANDARD,
            &packet(offset),
            SAMPLES,
            SEED,
            &Settings {
                substeps: n,
                ..settings(Coupling::Vector, Direction::Coupling, DT)
            },
            &pool,
        )
        .expect("the run");
        let r = summarize(&e);
        let drifts = e.outcomes.iter().map(|o| o.norm_drift);
        println!(
            "{name:<10} {n:>3} {:>9.7} {:>8.4} {:>10.3e} {:>10.3e} {:>10.3e} {:>8.0}",
            r.mean,
            r.stderr,
            drifts.clone().sum::<f64>() / e.outcomes.len() as f64,
            r.norm,
            e.outcomes.iter().map(|o| o.norm_bound).fold(0.0, f64::max),
            start.elapsed().as_secs_f64()
        );
    }
}

/// `--selection`'s rule at `epsilon`, `None` for `none`.
fn rule(name: &str, epsilon: f64) -> Option<Option<Selection>> {
    let (seed, stream) = (SELECTION_SEED, 0);
    match name {
        "none" => Some(None),
        "energy" => Some(Some(Selection::Energy {
            epsilon,
            seed,
            stream,
        })),
        "decoherence" => Some(Some(Selection::Decoherence {
            epsilon,
            seed,
            stream,
        })),
        _ => None,
    }
}

/// The `--selection` rows: mode `Vector` along d and mode `Overlap` along
/// the gradient difference at the three offsets, under `selection`; then the
/// seeded set under it on a 1-thread and a 4-thread pool.
fn selection_rows(name: &str, epsilon: f64, selection: Option<Selection>) {
    let pool = pool(0);
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, #4991's spawning \
         (repeated), selection {name}{}",
        match selection {
            Some(_) => format!(" at epsilon {epsilon:e}, draws seed {SELECTION_SEED}"),
            None => String::new(),
        }
    );
    println!("sels: selections that drew a run, mean over the runs; s: the row's wall time");
    let rows = [
        (Coupling::Vector, Direction::Coupling, "d"),
        (Coupling::Overlap, Direction::GradientDifference, "∇ΔE"),
    ];
    let offsets = [
        (0.0, "0"),
        (WIDTH, "one width"),
        (3.0 * WIDTH, "three widths"),
    ];
    let with = |mode, direction, dt| Settings {
        selection,
        ..settings(mode, direction, dt)
    };
    for (offset, oname) in offsets {
        let (reference, _) = grid(offset);
        println!("\noffset {oname} (b = {offset:.3}): grid lower-state population {reference:.4}");
        println!("{HEADER}     sels       s");
        for (mode, direction, dname) in rows {
            let start = std::time::Instant::now();
            match ensemble(
                &Cone::STANDARD,
                &packet(offset),
                SAMPLES,
                SEED,
                &with(mode, direction, DT),
                &pool,
            ) {
                Ok(e) => {
                    let r = summarize(&e);
                    println!(
                        "{} {:>8.2} {:>7.0}",
                        line(mode, dname, &r, reference),
                        r.selections,
                        start.elapsed().as_secs_f64()
                    );
                }
                Err(error) => println!("{:<8} {:<5} refused: {error}", format!("{mode:?}"), dname),
            }
        }
    }
    let same = thread_check(SAMPLES, &with(Coupling::Vector, Direction::Coupling, DT));
    println!(
        "\nseeded set, Vector d, offset 0, selection {name}, {SAMPLES} samples, on a 1-thread and \
         a 4-thread pool: {}",
        if same { "identical" } else { "DIFFERENT" }
    );
    assert!(same, "the seeded set depends on the pool's thread count");
}

/// The `--crude` rows: the three modes along d and along the gradient
/// difference at each of `offsets`, in widths.
fn crude_rows(offsets: &[f64]) {
    let pool = pool(0);
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, #4991's spawning (repeated)"
    );
    println!("overlaps: those between two carried points, mean over the runs; s: the wall time");
    for widths in offsets {
        let offset = widths * WIDTH;
        let ((follows, _), (frozen, _)) = (grid(offset), grid_frozen(offset));
        println!(
            "\noffset {widths} widths: grid lower-state population {follows:.4}, and {frozen:.4} \
             from the frozen start, mode Crude's own"
        );
        println!("{HEADER} overlaps       s");
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let reference = if mode == Coupling::Crude {
                frozen
            } else {
                follows
            };
            for (direction, dname) in [
                (Direction::Coupling, "d"),
                (Direction::GradientDifference, "∇ΔE"),
            ] {
                let start = std::time::Instant::now();
                let s = settings(mode, direction, DT);
                let run = ensemble(&Cone::STANDARD, &packet(offset), SAMPLES, SEED, &s, &pool);
                match run {
                    Ok(e) => println!(
                        "{} {:>8.1} {:>7.0}",
                        line(mode, dname, &summarize(&e), reference),
                        e.evaluations.iter().map(|c| c.overlaps as f64).sum::<f64>()
                            / SAMPLES as f64,
                        start.elapsed().as_secs_f64()
                    ),
                    Err(error) => {
                        println!("{:<8} {dname:<5} refused: {error}", format!("{mode:?}"));
                    }
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = || -> ! {
        eprintln!(
            "usage: cone [--substeps N | --selection none|energy|decoherence [--epsilon E] | --crude [--offset 0|1|3]]"
        );
        std::process::exit(2);
    };
    match args.as_slice() {
        [] => {}
        [flag, name, rest @ ..] if flag == "--selection" => {
            let epsilon = match rest {
                [] => EPSILON,
                [f, e] if f == "--epsilon" => match e.parse::<f64>() {
                    Ok(e) if e >= 0.0 => e,
                    _ => {
                        eprintln!("cone: --epsilon {e}: not a non-negative number");
                        std::process::exit(2);
                    }
                },
                _ => usage(),
            };
            match rule(name, epsilon) {
                Some(selection) => selection_rows(name, epsilon, selection),
                None => {
                    eprintln!("cone: --selection {name}: not none, energy or decoherence");
                    std::process::exit(2);
                }
            }
            return;
        }
        [flag, rest @ ..] if flag == "--crude" => {
            match rest {
                [] => crude_rows(&[0.0, 1.0, 3.0]),
                [f, n] if f == "--offset" => match n.as_str() {
                    "0" => crude_rows(&[0.0]),
                    "1" => crude_rows(&[1.0]),
                    "3" => crude_rows(&[3.0]),
                    _ => usage(),
                },
                _ => usage(),
            }
            return;
        }
        [flag, n] if flag == "--substeps" => {
            match n.parse::<usize>() {
                Ok(n) if n >= 1 => substeps_rows(n),
                _ => {
                    eprintln!("cone: --substeps {n}: not a positive integer");
                    std::process::exit(2);
                }
            }
            return;
        }
        _ => usage(),
    }
    let pool = pool(0);
    let directions = [
        (Direction::Coupling, "d"),
        (Direction::GradientDifference, "∇ΔE"),
        (Direction::Momentum, "P"),
    ];
    // (mode, direction, elements): the three directions in each mode, then
    // #5009's quadrature along d, then #5421's centres along d.
    let mut rows: Vec<(Coupling, Direction, &str, Elements)> = vec![];
    for mode in [Coupling::Vector, Coupling::Overlap] {
        for &(d, n) in &directions {
            rows.push((mode, d, n, Elements::Centroid));
        }
    }
    for mode in [Coupling::Vector, Coupling::Overlap] {
        rows.push((mode, Direction::Coupling, "d GH7", QUADRATURE));
    }
    for mode in [Coupling::Vector, Coupling::Overlap] {
        rows.push((mode, Direction::Coupling, "d ctr", Elements::Centres));
    }
    let offsets = [
        (0.0, "0"),
        (WIDTH, "one width"),
        (3.0 * WIDTH, "three widths"),
    ];
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, packet ({X0}, b) p = ({P0}, 0) \
         α = {ALPHA}, #4991's spawning (Λ_spawn = 1e-3, back-propagation, repeated)"
    );
    let [ax, ay] = axes();
    println!(
        "grid: x [{}, {}) × {}, y [{}, {}) × {}, dt = {DT}; every run stayed off the edge \
         (it refuses one that puts > 1e-8 in the outer 5%)",
        ax.min, ax.max, ax.n, ay.min, ay.max, ay.n
    );
    println!(
        "TBFs: the final count over the runs; evals, d-evals: electronic-structure evaluations a \
         run, and those asking for a coupling vector (means, the initial TBF's included). |d|c: \
         each run's largest centroid |d| (bohr⁻¹; none in mode Overlap), eigS: each \
         run's smallest eigenvalue of S; median and extreme over the runs. norm ok: runs whose \
         drift is within the integrator's bound (note.md §8) plus 1e-12"
    );
    let mut within = true;
    let mut within_quadrature = true;
    let mut zero = None;
    // (offset, mode, direction, lower − grid) of the summary.
    let mut summary: Vec<(&str, Coupling, &str, f64)> = vec![];
    let mut refused = vec![];
    for (offset, name) in offsets {
        let grid_result = grid(offset);
        // Each ensemble's samples at once on the pool, collected by index.
        let ensembles: Vec<_> = rows
            .iter()
            .map(|&(mode, direction, _, elements)| {
                let start = std::time::Instant::now();
                let e = ensemble(
                    &Cone::STANDARD,
                    &packet(offset),
                    SAMPLES,
                    SEED,
                    &Settings {
                        elements,
                        refine: None,
                        ..settings(mode, direction, DT)
                    },
                    &pool,
                );
                (e, start.elapsed().as_secs_f64())
            })
            .collect();
        let (reference, w) = grid_result;
        println!("\noffset {name} (b = {offset:.3}): grid lower-state population {reference:.4}");
        println!("{HEADER}");
        let mut kept = vec![];
        let mut quadrature = vec![];
        for (&(mode, direction, dname, elements), (e, seconds)) in rows.iter().zip(ensembles) {
            let e = match e {
                Ok(e) => e,
                Err(error) => {
                    // Anything that stops a run.
                    println!("{:<8} {:<5} refused: {error}", format!("{mode:?}"), dname);
                    refused.push(format!("offset {name}, {mode:?} {dname}: {error}"));
                    continue;
                }
            };
            let r = summarize(&e);
            let centroid = elements == Elements::Centroid;
            let by_nodes = matches!(elements, Elements::Quadrature(_));
            if by_nodes {
                let (fallbacks, unsigned) = e.outcomes.iter().fold((0, 0), |(f, u), o| {
                    let r = o.basis.record();
                    (f + r.fallbacks, u + r.unsigned)
                });
                quadrature.push(format!(
                    "{mode:?} d GH7: {seconds:.0} s; over the runs, {fallbacks} pair-ends past 31 \
                     nodes and {unsigned} with an unsigned node kept the centroid's element"
                ));
            }
            let gated_row = direction == Direction::Coupling
                && offset != WIDTH
                && elements != Elements::Centres;
            let note = if gated_row {
                let ok = (r.mean - reference).abs() <= BAR;
                if centroid {
                    within &= ok;
                } else {
                    within_quadrature &= ok;
                }
                if ok {
                    "  within 0.05"
                } else {
                    "  outside 0.05"
                }
            } else {
                ""
            };
            println!("{}{note}", line(mode, dname, &r, reference));
            if !centroid {
                continue;
            }
            summary.push((name, mode, dname, r.mean - reference));
            if direction == Direction::Coupling {
                kept.push((mode, e));
            }
        }
        for q in quadrature {
            println!("{q}");
        }
        if offset == 0.0 {
            zero = Some((w, reference, kept));
        }
    }

    let (w, reference, kept) = zero.expect("the zero offset ran");
    println!(
        "\nopposite sides (offset 0, direction d): each state's density marginal over \
         x > 0, ∫ρ_I dx, at y, each column over its own largest value"
    );
    let modes: Vec<Coupling> = kept.iter().map(|(m, _)| *m).collect();
    let columns: Vec<Vec<f64>> = [0, 1]
        .into_iter()
        .flat_map(|state| {
            let mut c = vec![marginal_grid(&w, state)];
            c.extend(kept.iter().map(|(_, e)| marginal_ensemble(e, state)));
            c
        })
        .map(|m| {
            let top = m.iter().copied().fold(0.0, f64::max);
            m.iter().map(|x| x / top).collect()
        })
        .collect();
    let names: Vec<String> = modes
        .iter()
        .map(|m| format!("{:>8}", format!("{m:?}")))
        .collect();
    let k = modes.len() + 1;
    println!(
        "{:>7} | {:>8} {} | {:>8} {}",
        "y",
        "lower",
        names.join(" "),
        "upper",
        names.join(" ")
    );
    for j in (0..ay.n).step_by(4) {
        let y = ay.point(j);
        if y.abs() > 3.01 {
            continue;
        }
        let v: Vec<String> = columns.iter().map(|c| format!("{:>8.4}", c[j])).collect();
        println!("{y:>7.3} | {} | {}", v[..k].join(" "), v[k..].join(" "));
    }
    for (mode, e) in &kept {
        let r = summarize(e);
        println!(
            "norm over the opposite-sides runs, {mode:?}: largest |Δnorm| {:.1e}, {}/{SAMPLES} \
             within the bound",
            r.norm, r.norm_ok
        );
    }

    println!("\nalignment and other refusals: {}", refused.len());
    for r in &refused {
        println!("  {r}");
    }

    // The seeded set on a 1-thread and a 4-thread pool, all 50 samples.
    let same = thread_check(
        SAMPLES,
        &settings(Coupling::Vector, Direction::Coupling, DT),
    );
    println!(
        "seeded set, Vector d, offset 0, {SAMPLES} samples, on a 1-thread and a 4-thread \
         pool: {}",
        if same { "identical" } else { "DIFFERENT" }
    );

    println!(
        "\npopulation estimate (reported, not gated): |Δ grid| <= {BAR} at offsets 0 and three \
         widths with direction d in modes Vector and Overlap: {}",
        if within { "within" } else { "outside" }
    );
    println!(
        "with the quadrature (d GH7): {}",
        if within_quadrature {
            "within"
        } else {
            "outside"
        }
    );
    println!("offset 0, lower − grid ({reference:.4}), in this one run:");
    for dname in ["d", "∇ΔE", "P"] {
        let v: Vec<String> = summary
            .iter()
            .filter(|(o, _, n, _)| *o == "0" && *n == dname)
            .map(|(_, m, _, d)| {
                format!(
                    "{m:?} {d:+.4} ({})",
                    if d.abs() <= BAR { "within" } else { "outside" }
                )
            })
            .collect();
        println!("  direction {dname}: {}", v.join(", "));
    }
    assert!(same, "the seeded set depends on the pool's thread count");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cone's seeded set in mode `Vector` along `d` on a 1-thread and a
    /// 4-thread pool gives the same bits. Reduced so that it runs in debug: 3
    /// of the 50 samples, dt = 2 (the binary checks all 50 at dt = 1).
    #[test]
    fn cone_seeded_set_is_independent_of_thread_count() {
        assert!(thread_check(
            3,
            &settings(Coupling::Vector, Direction::Coupling, 2.0),
        ));
    }

    /// The same with each selection on, at `--epsilon`'s default, and the
    /// reduced set selects: the thread check covers the draws.
    #[test]
    fn cone_selected_set_is_independent_of_thread_count() {
        for name in ["energy", "decoherence"] {
            let s = Settings {
                selection: rule(name, EPSILON).expect("a rule"),
                ..settings(Coupling::Vector, Direction::Coupling, 2.0)
            };
            let e = ensemble(&Cone::STANDARD, &packet(0.0), 3, SEED, &s, &pool(1)).unwrap();
            let drew: usize = e.outcomes.iter().map(|o| o.selections.len()).sum();
            assert!(drew > 0, "{name}: the reduced set selects");
            assert!(thread_check(3, &s), "{name}");
        }
    }
}
