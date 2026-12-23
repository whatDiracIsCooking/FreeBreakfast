//! The 2D cone against the grid (#4962, #5006): a packet on the upper state
//! aimed past the intersection at three impact offsets, 50 TBFs sampled from
//! its Wigner distribution, each run alone with #4991's spawning, the final
//! lower-state population averaged and set beside the grid's, in the three
//! coupling modes (`Vector`, `Overlap` and #5005's `Hybrid`, at `ε = 0` and,
//! along the gradient difference, `ε = 0.05`); the TBF count, the
//! evaluations and those asking for a coupling vector; the centroid coupling
//! and `S`'s smallest eigenvalue per run; the three spawn directions; the
//! hybrid mode's tracked `U` turned through the intersection, with the side
//! each path passed; the lower-state density behind the intersection, where
//! the grid's two halves meet with the geometric phase; and the hybrid mode's
//! seeded set on a 1-thread and a 4-thread pool, compared bit for bit. Then
//! direction d again in modes `Vector` and `Overlap` with the pair elements
//! by quadrature (#5009, rows `d GH7`), beside the zeroth-order rows.
//! `cargo run --release --locked --bin cone`.

use std::sync::Arc;

use fb_dynamics_toy::basis::{Coupling, Elements};
use fb_dynamics_toy::electronic::{Eigenvectors, Signs, Surrogate};
use fb_dynamics_toy::gaussian::Gaussian;
use fb_dynamics_toy::grid::{Axis, Packet, Wavepacket};
use fb_dynamics_toy::model::{Cone, Diabatic};
use fb_dynamics_toy::property::Property;
use fb_dynamics_toy::run::{Ensemble, Settings, alone, ensemble, pool, wigner};
use fb_dynamics_toy::spawn::{Direction, Spawning};
use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPool;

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
/// the wide cut's bar unmet). #5006 reports the hybrid mode against the same
/// estimate, beside mode `Overlap` in the same run.
const BAR: f64 = 0.05;
/// The hybrid mode's second property strength, as `hybrid` runs it on the cuts.
const EPSILON: f64 = 0.05;
const LOWER: usize = 0;
const STATES: usize = 2;
/// The quadrature rows' pair elements, the cut's gated choice (#5009).
const QUADRATURE: Elements = Elements::Quadrature(7);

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

fn settings(mode: Coupling, direction: Direction, epsilon: f64, dt: f64) -> Settings {
    Settings {
        mode,
        spawning: Spawning::new(direction),
        dt,
        time: TIME,
        property: Property::standard(epsilon),
        elements: Elements::Centroid,
    }
}

/// The grid's lower-state population and its lower-state density at the readout.
fn grid(offset: f64) -> (f64, Wavepacket) {
    let cone = Cone::STANDARD;
    let mut w = Wavepacket::new(&cone, &axes(), &packet(offset), DT).expect("the grid's packet");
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
    }
}

const HEADER: &str = "mode     ε     dir     lower  ±stderr   Δ grid  spawns   TBFs    evals  d-evals   |Δnorm| norm ok      |ΔE|  back/bar   |d|c med    |d|c max  eigS med  eigS min";

fn label(mode: Coupling, epsilon: f64) -> String {
    if mode == Coupling::Hybrid {
        format!("{epsilon}")
    } else {
        "–".to_string()
    }
}

fn line(mode: Coupling, epsilon: f64, dname: &str, r: &Row, reference: f64) -> String {
    format!(
        "{:<8} {:<5} {:<5} {:>7.4} {:>8.4} {:>+8.4} {:>7} {:>6} {:>8.1} {:>8.1} {:>9.1e} {:>7} {:>9.1e} {:>9.2} {:>10.3} {:>11.3} {:>9.3} {:>9.3}",
        format!("{mode:?}"),
        label(mode, epsilon),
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

/// A sample's start in the hybrid mode, rebuilt as `run::ensemble` builds
/// it (the same Wigner draws from `SEED`, sample k's surrogate seeded
/// `SEED + 1 + k`): its initial TBF's `Ũ`, its diabats on the model's
/// basis `D = V U` (`V` the eigenvectors as the backend returned them),
/// and its centre.
struct Start {
    tilde: Vec<f64>,
    diabats: [[f64; 2]; 2],
    centre: Vec<f64>,
}

/// `D = V U` on the model's diabatic basis, row `component`, column diabat A.
fn on_model(v: &Eigenvectors, u: &[f64]) -> [[f64; 2]; 2] {
    let mut d = [[0.0; 2]; 2];
    for (c, row) in d.iter_mut().enumerate() {
        for (a, x) in row.iter_mut().enumerate() {
            *x = (0..STATES).map(|b| v.0[c][b] * u[b * 2 + a]).sum();
        }
    }
    d
}

fn starts(offset: f64, s: &Settings, pool: &Arc<ThreadPool>) -> Vec<Start> {
    let cone = Cone::STANDARD;
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    (0..SAMPLES)
        .map(|k| {
            let g = wigner(&mut rng, &packet(offset));
            let centre = g.centre.clone();
            let mut e = Surrogate::new(cone, Signs::Seeded(SEED + 1 + k as u64));
            let b = alone(&mut e, g, 1, cone.mass(), STATES, s, pool).expect("the initial TBF");
            let f = &b.frames().expect("a hybrid basis")[0];
            Start {
                tilde: f.tilde.clone(),
                diabats: on_model(b.tbfs()[0].carried(), &f.u),
                centre,
            }
        })
        .collect()
}

/// One run's initial TBF through the intersection, in the hybrid mode.
struct Turn {
    /// The angle of `R = D Ũ(t)ᵀ Ũ(0) Dᵀ`, the rotation that takes the
    /// TBF's adiabats at t = 0 to those at the readout on the model's
    /// basis, both read through its tracked diabats `D`: free of the
    /// backend's signs, the TBF's convention and the diabats' signs.
    angle: f64,
    det: f64,
    /// The largest `|D(t) − D(0)|`, `D(t) = V(t) U(t)`: whether the tracked
    /// diabats came through unchanged, sign included.
    diabats: f64,
    /// The y at which the centre crossed x = 0, by the line through its
    /// start and its readout.
    side: f64,
}

/// At `ε = 0` the diabats are the model's own and the upper adiabat turns
/// from one diabat to the other, by `±π/2`: the sign of the turn is the side
/// the path passed, so the two halves of the packet end with opposite signs
/// on the same diabat, the geometric phase, which the tracked sign carries.
fn turns(e: &Ensemble<Eigenvectors>, starts: &[Start]) -> Vec<Turn> {
    e.outcomes
        .iter()
        .zip(starts)
        .map(|(o, s0)| {
            let tbf = &o.basis.tbfs()[0];
            let f = &o.basis.frames().expect("a hybrid basis")[0];
            let (uf, u0, d) = (&f.tilde, &s0.tilde, &s0.diabats);
            // Ũ(t)ᵀ Ũ(0) on the diabats, then D · that · Dᵀ.
            let inner = |a: usize, b: usize| -> f64 {
                (0..STATES).map(|i| uf[i * 2 + a] * u0[i * 2 + b]).sum()
            };
            let r = |c: usize, e: usize| -> f64 {
                (0..2)
                    .flat_map(|a| (0..2).map(move |b| (a, b)))
                    .map(|(a, b)| d[c][a] * inner(a, b) * d[e][b])
                    .sum()
            };
            let (r00, r01, r10, r11) = (r(0, 0), r(0, 1), r(1, 0), r(1, 1));
            let df = on_model(tbf.carried(), &f.u);
            let diabats = (0..2)
                .flat_map(|c| (0..2).map(move |a| (c, a)))
                .map(|(c, a)| (df[c][a] - d[c][a]).abs())
                .fold(0.0, f64::max);
            let (x0, y0) = (s0.centre[0], s0.centre[1]);
            let (xf, yf) = (tbf.gaussian().centre[0], tbf.gaussian().centre[1]);
            Turn {
                angle: r10.atan2(r00),
                det: r00 * r11 - r01 * r10,
                diabats,
                side: y0 + (yf - y0) * (0.0 - x0) / (xf - x0),
            }
        })
        .collect()
}

/// Whether two ensembles are the same bits: populations, evaluations, and
/// each run's spawns, amplitudes, frames and norm drift.
fn identical(a: &Ensemble<Eigenvectors>, b: &Ensemble<Eigenvectors>) -> bool {
    a.populations == b.populations
        && a.evaluations == b.evaluations
        && a.outcomes.len() == b.outcomes.len()
        && a.outcomes.iter().zip(&b.outcomes).all(|(x, y)| {
            x.spawns == y.spawns
                && x.basis.amplitudes() == y.basis.amplitudes()
                && x.basis.frames() == y.basis.frames()
                && x.norm_drift == y.norm_drift
        })
}

/// The cone's seeded set in mode `Hybrid` at offset 0, `samples` samples,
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

fn main() {
    let pool = pool(0);
    let directions = [
        (Direction::Coupling, "d"),
        (Direction::GradientDifference, "∇ΔE"),
        (Direction::Momentum, "P"),
    ];
    // (mode, ε, direction): the three directions in each mode at ε = 0, and
    // the hybrid mode along its own direction, the gradient difference, at
    // ε = 0.05.
    let mut rows: Vec<(Coupling, f64, Direction, &str, Elements)> = vec![];
    for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Hybrid] {
        for &(d, n) in &directions {
            rows.push((mode, 0.0, d, n, Elements::Centroid));
        }
    }
    rows.push((
        Coupling::Hybrid,
        EPSILON,
        Direction::GradientDifference,
        "∇ΔE",
        Elements::Centroid,
    ));
    // #5009's quadrature, direction d; mode `Hybrid` takes none (it
    // evaluates nothing between TBFs).
    for mode in [Coupling::Vector, Coupling::Overlap] {
        rows.push((mode, 0.0, Direction::Coupling, "d GH7", QUADRATURE));
    }
    let offsets = [
        (0.0, "0"),
        (WIDTH, "one width"),
        (3.0 * WIDTH, "three widths"),
    ];
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, packet ({X0}, b) p = ({P0}, 0) \
         α = {ALPHA}, #4991's spawning (Λ_spawn = 1e-3, back-propagation, repeated); Hybrid's Λ \
         is |G_IJ| of the parent's frame, its diabats from #5003's property at ε"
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
         each run's largest centroid |d| (bohr⁻¹; none in modes Overlap and Hybrid), eigS: each \
         run's smallest eigenvalue of S; median and extreme over the runs. norm ok: runs whose \
         drift is within the integrator's bound (note.md §8) plus 1e-12"
    );
    let mut within = true;
    let mut within_quadrature = true;
    let mut zero = None;
    // (offset, mode, ε, direction, lower − grid) of the summary.
    let mut summary: Vec<(&str, Coupling, f64, &str, f64)> = vec![];
    let mut refused = vec![];
    for (offset, name) in offsets {
        let grid_result = grid(offset);
        // Each ensemble's samples at once on the pool, collected by index.
        let ensembles: Vec<_> = rows
            .iter()
            .map(|&(mode, eps, direction, _, elements)| {
                let start = std::time::Instant::now();
                let e = ensemble(
                    &Cone::STANDARD,
                    &packet(offset),
                    SAMPLES,
                    SEED,
                    &Settings {
                        elements,
                        ..settings(mode, direction, eps, DT)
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
        for (&(mode, eps, direction, dname, elements), (e, seconds)) in rows.iter().zip(ensembles) {
            let e = match e {
                Ok(e) => e,
                Err(error) => {
                    // #4997's alignment (a frame's `track::align` or its
                    // step generator) or anything else that stops a run.
                    println!(
                        "{:<8} {:<5} {:<5} refused: {error}",
                        format!("{mode:?}"),
                        label(mode, eps),
                        dname
                    );
                    refused.push(format!(
                        "offset {name}, {mode:?} ε = {eps} {dname}: {error}"
                    ));
                    continue;
                }
            };
            let r = summarize(&e);
            let centroid = elements == Elements::Centroid;
            if !centroid {
                let (fallbacks, unsigned) = e.outcomes.iter().fold((0, 0), |(f, u), o| {
                    let r = o.basis.record();
                    (f + r.fallbacks, u + r.unsigned)
                });
                quadrature.push(format!(
                    "{mode:?} d GH7: {seconds:.0} s; over the runs, {fallbacks} pair-ends past 31 \
                     nodes and {unsigned} with an unsigned node kept the centroid's element"
                ));
            }
            let gated_row = direction == Direction::Coupling && offset != WIDTH;
            let note = if gated_row && mode != Coupling::Hybrid {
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
            println!("{}{note}", line(mode, eps, dname, &r, reference));
            if !centroid {
                continue;
            }
            summary.push((name, mode, eps, dname, r.mean - reference));
            if eps == 0.0
                && (direction == Direction::Coupling || direction == Direction::GradientDifference)
            {
                kept.push((mode, direction, e));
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
    let with = |m: Coupling, d: Direction| kept.iter().find(|(km, kd, _)| *km == m && *kd == d);

    println!(
        "\nthe hybrid mode's tracked U through the intersection (offset 0, ε = 0): each run's \
         initial TBF, R = D Ũ(t = {TIME})ᵀ Ũ(0) Dᵀ on the model's basis, D its tracked diabats, its \
         angle φ and det R, against the side y at which the centre crossed x = 0"
    );
    for direction in [Direction::Coupling, Direction::GradientDifference] {
        let Some((_, _, e)) = with(Coupling::Hybrid, direction) else {
            continue;
        };
        let s = settings(Coupling::Hybrid, direction, 0.0, DT);
        let t = turns(e, &starts(0.0, &s, &pool));
        let near = |a: f64| (a.abs() - std::f64::consts::FRAC_PI_2).abs();
        let worst = t.iter().map(|x| near(x.angle)).fold(0.0, f64::max);
        let det = t.iter().map(|x| (x.det - 1.0).abs()).fold(0.0, f64::max);
        let diabats = t.iter().map(|x| x.diabats).fold(0.0, f64::max);
        let plus = t.iter().filter(|x| x.angle > 0.0).count();
        let agree = t
            .iter()
            .filter(|x| (x.angle > 0.0) == (x.side > 0.0))
            .count();
        let closest = t.iter().map(|x| x.side.abs()).fold(f64::INFINITY, f64::min);
        println!(
            "direction {direction:?}: φ = +π/2 on {plus}, −π/2 on {} of {SAMPLES} runs; largest \
             ||φ| − π/2| {worst:.1e}, largest |det R − 1| {det:.1e}, largest |D(t) − D(0)| \
             {diabats:.1e}; sign of φ against the side y at x = 0 (closest |y| {closest:.3}): \
             the same on {agree}, opposite on {} of {SAMPLES}",
            SAMPLES - plus,
            SAMPLES - agree
        );
    }

    println!(
        "\nopposite sides (offset 0, direction d, ε = 0): each state's density marginal over \
         x > 0, ∫ρ_I dx, at y, each column over its own largest value"
    );
    let modes: Vec<Coupling> = kept
        .iter()
        .filter(|(_, d, _)| *d == Direction::Coupling)
        .map(|(m, _, _)| *m)
        .collect();
    let columns: Vec<Vec<f64>> = [0, 1]
        .into_iter()
        .flat_map(|state| {
            let mut c = vec![marginal_grid(&w, state)];
            c.extend(
                kept.iter()
                    .filter(|(_, d, _)| *d == Direction::Coupling)
                    .map(|(_, _, e)| marginal_ensemble(e, state)),
            );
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
    for (mode, _, e) in kept.iter().filter(|(_, d, _)| *d == Direction::Coupling) {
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

    // The seeded set on a 1-thread and a 4-thread pool, all 50 samples, in
    // the hybrid mode along its own direction.
    let same = thread_check(
        SAMPLES,
        &settings(Coupling::Hybrid, Direction::GradientDifference, 0.0, DT),
    );
    println!(
        "seeded set, Hybrid ε = 0 ∇ΔE, offset 0, {SAMPLES} samples, on a 1-thread and a 4-thread \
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
    println!("offset 0, ε = 0, lower − grid ({reference:.4}), in this one run:");
    for dname in ["d", "∇ΔE", "P"] {
        let v: Vec<String> = summary
            .iter()
            .filter(|(o, _, eps, n, _)| *o == "0" && *eps == 0.0 && *n == dname)
            .map(|(_, m, _, _, d)| {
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

    /// The cone's seeded set in mode `Hybrid` on a 1-thread and a 4-thread
    /// pool gives the same bits. Reduced so that it runs in debug: 3 of the
    /// 50 samples, dt = 2 (the binary checks all 50 at dt = 1).
    #[test]
    fn hybrid_cone_seeded_set_is_independent_of_thread_count() {
        assert!(thread_check(
            3,
            &settings(Coupling::Hybrid, Direction::GradientDifference, 0.0, 2.0),
        ));
    }
}
