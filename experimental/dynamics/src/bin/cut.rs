//! The 1D cut against the grid (#4961, #4991): the wide and the narrow cut, 50 TBFs
//! sampled from the initial wavepacket's Wigner distribution, each run alone
//! with spawning, the final lower-state population averaged and set beside
//! the grid's. `cargo run --release --locked --bin cut`.

use fb_dynamics_toy::basis::{Coupling, Elements};
use fb_dynamics_toy::electronic::{Eigenvectors, Signs, Surrogate};
use fb_dynamics_toy::gaussian::Gaussian;
use fb_dynamics_toy::grid::{Axis, Packet, Wavepacket};
use fb_dynamics_toy::model::{Cut, Diabatic};
use fb_dynamics_toy::property::Property;
use fb_dynamics_toy::run::{Ensemble, Settings, alone, ensemble, pool, run};
use fb_dynamics_toy::spawn::{Direction, Spawning};
use rayon::ThreadPool;
use std::sync::Arc;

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
    let axis = Axis {
        min: -16.0,
        max: 16.0,
        n: 640,
    };
    let mut w = Wavepacket::new(&cut, &[axis], &packet(), 1.0).expect("the grid's packet");
    w.run_to(TIME).expect("the grid's run");
    let s = w.observe();
    s.adiabatic[LOWER] / s.norm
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

fn summarize(e: &Ensemble<Eigenvectors>) -> Row {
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
        property: Property::standard(0.0),
        elements,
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
            let r = summarize(&centre(cut, &s, &pool));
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
            let r = summarize(&centre(cut, &s, &pool));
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
        Elements::Centroid => 1,
    }
}

/// One TBF with the packet's own centre, momentum and width: the initial
/// wavefunction exactly, with no sampling.
fn centre(cut: &Cut, s: &Settings, pool: &Arc<ThreadPool>) -> Ensemble<Eigenvectors> {
    let p = packet();
    let mut e = Surrogate::new(*cut, Signs::Seeded(SEED));
    let g = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
    let basis = alone(&mut e, g, p.state, cut.mass(), 2, s, pool).expect("the TBF");
    let o = run(&mut e, basis, 2, s).expect("the run");
    let populations = o.populations(2);
    Ensemble {
        outcomes: vec![o],
        evaluations: vec![],
        populations,
    }
}
