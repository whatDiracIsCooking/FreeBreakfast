//! The 1D cut against the grid (#4961): the wide and the narrow cut, 50 TBFs
//! sampled from the initial wavepacket's Wigner distribution, each run alone
//! with spawning, the final lower-state population averaged and set beside
//! the grid's. `cargo run --release --locked --bin cut`.

use fb_dynamics_toy::basis::Coupling;
use fb_dynamics_toy::grid::{Axis, Packet, Wavepacket};
use fb_dynamics_toy::model::Cut;
use fb_dynamics_toy::run::{Ensemble, Settings, ensemble};
use fb_dynamics_toy::spawn::{Direction, Spawning};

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
}

fn summarize(e: &Ensemble<fb_dynamics_toy::electronic::Eigenvectors>) -> Row {
    let n = e.outcomes.len() as f64;
    let lower: Vec<f64> = e.outcomes.iter().map(|o| o.populations(2)[LOWER]).collect();
    let mean = e.populations[LOWER];
    let var = lower.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let counts = e.outcomes.iter().map(|o| o.spawns.len());
    Row {
        mean,
        stderr: (var / n).sqrt(),
        spawns: (counts.clone().min().unwrap_or(0), counts.max().unwrap_or(0)),
        refusals: e.outcomes.iter().map(|o| o.refusals.len()).sum(),
        norm: e.outcomes.iter().map(|o| o.norm_drift).fold(0.0, f64::max),
        energy: e
            .outcomes
            .iter()
            .flat_map(|o| o.spawns.iter().map(|s| s.energy_error.abs()))
            .fold(0.0, f64::max),
    }
}

fn main() {
    let directions = [
        (Direction::Coupling, "d"),
        (Direction::GradientDifference, "∇ΔE"),
        (Direction::Momentum, "P"),
    ];
    let mut all = true;
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, Λ_spawn = {THRESHOLD:e}"
    );
    for (cut, name) in [(Cut::WIDE, "wide"), (Cut::NARROW, "narrow")] {
        let reference = grid(cut);
        println!(
            "\n{name} cut (gap {}): grid lower-state population {reference:.4}",
            cut.gap()
        );
        println!(
            "{:<8} {:<5} {:>7} {:>8} {:>8} {:>8} {:>9} {:>9} {:>9}  verdict",
            "mode", "dir", "lower", "±stderr", "Δ grid", "spawns", "refused", "|Δnorm|", "|ΔE|"
        );
        for mode in [Coupling::Vector, Coupling::Overlap] {
            for (direction, dname) in directions {
                let settings = Settings {
                    mode,
                    spawning: Spawning {
                        threshold: THRESHOLD,
                        direction,
                    },
                    dt: DT,
                    time: TIME,
                };
                let e = ensemble(&cut, &packet(), SAMPLES, SEED, &settings).expect("the run");
                let r = summarize(&e);
                let diff = r.mean - reference;
                let verdict = if direction == Direction::Coupling {
                    let pass = diff.abs() <= BAR && r.norm <= 1e-12 && r.energy <= 1e-10;
                    all &= pass;
                    if pass { "PASS" } else { "FAIL" }
                } else {
                    "(not gated)"
                };
                println!(
                    "{:<8} {:<5} {:>7.4} {:>8.4} {:>+8.4} {:>8} {:>9} {:>9.1e} {:>9.1e}  {verdict}",
                    format!("{mode:?}"),
                    dname,
                    r.mean,
                    r.stderr,
                    diff,
                    format!("{}-{}", r.spawns.0, r.spawns.1),
                    r.refusals,
                    r.norm,
                    r.energy,
                );
            }
        }
    }

    println!("\nnot gated: the narrow cut at dt = {COARSE_DT}, stepping over its spike");
    let reference = grid(Cut::NARROW);
    for mode in [Coupling::Vector, Coupling::Overlap] {
        let settings = Settings {
            mode,
            spawning: Spawning {
                threshold: THRESHOLD,
                direction: Direction::Coupling,
            },
            dt: COARSE_DT,
            time: TIME,
        };
        match ensemble(&Cut::NARROW, &packet(), SAMPLES, SEED, &settings) {
            Ok(e) => {
                let r = summarize(&e);
                println!(
                    "{:<8} lower {:.4} (Δ grid {:+.4}), spawns {}-{} a run, |Δnorm| {:.1e}",
                    format!("{mode:?}"),
                    r.mean,
                    r.mean - reference,
                    r.spawns.0,
                    r.spawns.1,
                    r.norm
                );
            }
            Err(err) => println!("{mode:?}: refused: {err}"),
        }
    }
    println!(
        "\nbar: |Δ grid| <= {BAR} with direction d in both modes, norm within 1e-12, \
         child energy within 1e-10: {}",
        if all { "PASS" } else { "FAIL" }
    );
}
