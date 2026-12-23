//! The 2D cone against the grid (#4962): a packet on the upper state aimed
//! past the intersection at three impact offsets, 50 TBFs sampled from its
//! Wigner distribution, each run alone with #4991's spawning, the final
//! lower-state population averaged and set beside the grid's; the centroid
//! coupling and `S`'s smallest eigenvalue per run; the three spawn
//! directions; and the lower-state density behind the intersection, where
//! the grid's two halves meet with the geometric phase.
//! `cargo run --release --locked --bin cone`.

use fb_dynamics_toy::basis::Coupling;
use fb_dynamics_toy::electronic::Eigenvectors;
use fb_dynamics_toy::gaussian::Gaussian;
use fb_dynamics_toy::grid::{Axis, Packet, Wavepacket};
use fb_dynamics_toy::model::Cone;
use fb_dynamics_toy::property::Property;
use fb_dynamics_toy::run::{Ensemble, Settings, ensemble, pool};
use fb_dynamics_toy::spawn::{Direction, Spawning};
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
    let lower: Vec<f64> = e.outcomes.iter().map(|o| o.populations(2)[LOWER]).collect();
    let mean = e.populations[LOWER];
    let var = lower.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let counts = e.outcomes.iter().map(|o| o.spawns.len());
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

const HEADER: &str = "mode     dir     lower  ±stderr   Δ grid  spawns   |Δnorm| norm ok      |ΔE|  back/bar   |d|c med    |d|c max  eigS med  eigS min";

fn line(mode: Coupling, label: &str, r: &Row, reference: f64) -> String {
    format!(
        "{:<8} {:<5} {:>7.4} {:>8.4} {:>+8.4} {:>7} {:>9.1e} {:>7} {:>9.1e} {:>9.2} {:>10.3} {:>11.3} {:>9.3} {:>9.3}",
        format!("{mode:?}"),
        label,
        r.mean,
        r.stderr,
        r.mean - reference,
        format!("{}-{}", r.spawns.0, r.spawns.1),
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

fn main() {
    let pool = pool(0);
    let modes = [Coupling::Vector, Coupling::Overlap];
    let directions = [
        (Direction::Coupling, "d"),
        (Direction::GradientDifference, "∇ΔE"),
        (Direction::Momentum, "P"),
    ];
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
        "|d|c: each run's largest centroid |d| (bohr⁻¹; none in mode Overlap), eigS: each run's \
         smallest eigenvalue of S; median and extreme over the runs. norm ok: runs whose drift is \
         within the integrator's bound (note.md §8) plus 1e-12"
    );
    let mut within = true;
    let mut zero = None;
    for (offset, name) in offsets {
        let settings: Vec<(Coupling, Direction, &str)> = modes
            .iter()
            .flat_map(|&m| directions.iter().map(move |&(d, n)| (m, d, n)))
            .collect();
        // Each ensemble's samples at once on the pool, collected by index.
        let grid_result = grid(offset);
        let ensembles: Vec<_> = settings
            .iter()
            .map(|&(mode, direction, _)| {
                ensemble(
                    &Cone::STANDARD,
                    &packet(offset),
                    SAMPLES,
                    SEED,
                    &Settings {
                        mode,
                        spawning: Spawning::new(direction),
                        dt: DT,
                        time: TIME,
                        property: Property::standard(0.0),
                    },
                    &pool,
                )
                .expect("the run")
            })
            .collect();
        let (reference, w) = grid_result;
        println!("\noffset {name} (b = {offset:.3}): grid lower-state population {reference:.4}");
        println!("{HEADER}");
        let mut kept = vec![];
        for (&(mode, direction, dname), e) in settings.iter().zip(ensembles) {
            let r = summarize(&e);
            let note = if direction == Direction::Coupling && offset != WIDTH {
                let ok = (r.mean - reference).abs() <= BAR;
                within &= ok;
                if ok {
                    "  within 0.05"
                } else {
                    "  outside 0.05"
                }
            } else {
                ""
            };
            println!("{}{note}", line(mode, dname, &r, reference));
            if direction == Direction::Coupling {
                kept.push(e);
            }
        }
        if offset == 0.0 {
            zero = Some((w, kept));
        }
    }

    let (w, kept) = zero.expect("the zero offset ran");
    println!(
        "\nopposite sides (offset 0, direction d): each state's density marginal over x > 0, \
         ∫ρ_I dx, at y, each column over its own largest value"
    );
    let columns: Vec<Vec<f64>> = [0, 1]
        .into_iter()
        .flat_map(|state| {
            let mut c = vec![marginal_grid(&w, state)];
            c.extend(kept.iter().map(|e| marginal_ensemble(e, state)));
            c
        })
        .map(|m| {
            let top = m.iter().copied().fold(0.0, f64::max);
            m.iter().map(|x| x / top).collect()
        })
        .collect();
    println!(
        "{:>7} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8}",
        "y", "lower", "Vector", "Overlap", "upper", "Vector", "Overlap"
    );
    println!(
        "{:>7} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8}",
        "", "grid", "", "", "grid", "", ""
    );
    for j in (0..ay.n).step_by(4) {
        let y = ay.point(j);
        if y.abs() > 3.01 {
            continue;
        }
        let v: Vec<String> = columns.iter().map(|c| format!("{:>8.4}", c[j])).collect();
        println!("{y:>7.3} | {} | {}", v[..3].join(" "), v[3..].join(" "));
    }
    for (e, mode) in kept.iter().zip(modes) {
        let r = summarize(e);
        println!(
            "norm over the opposite-sides runs, {mode:?}: largest |Δnorm| {:.1e}, {}/{SAMPLES} \
             within the bound",
            r.norm, r.norm_ok
        );
    }
    println!(
        "\npopulation estimate (reported, not gated): |Δ grid| <= {BAR} at offsets 0 and three \
         widths with direction d in both modes: {}",
        if within { "within" } else { "outside" }
    );
}
