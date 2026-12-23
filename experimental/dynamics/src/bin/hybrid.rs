//! Spawning in the hybrid mode on the 1D cuts against the grid (#5005): the
//! wide and the narrow cut, 50 TBFs sampled from the grid reference's initial
//! wavepacket, each run alone with #4991's spawning, in the three coupling
//! modes side by side, with the two momentum directions, at `ε = 0` and, for
//! the hybrid mode, `ε = 0.05`. `cargo run --release --locked --bin hybrid`.
//!
//! The run entry is [`run::ensemble`] with `Settings::mode` =
//! `Coupling::Hybrid` and `Settings::property`, the same call the `cone`
//! binary makes for the other modes.

use fb_dynamics_toy::basis::{Coupling, Elements};
use fb_dynamics_toy::electronic::Eigenvectors;
use fb_dynamics_toy::grid::{Axis, Packet, Wavepacket};
use fb_dynamics_toy::model::Cut;
use fb_dynamics_toy::property::Property;
use fb_dynamics_toy::run::{self, Ensemble, Settings, ensemble};
use fb_dynamics_toy::spawn::{Direction, Spawning};

/// #4961's sample count and seed, as `cut` runs them.
const SAMPLES: usize = 50;
const SEED: u64 = 4961;
/// `cut`'s readout and time step (#4991's run, `src/bin/cut.rs` `TIME`, `DT`).
const TIME: f64 = 900.0;
const DT: f64 = 1.0;
/// The bar #4991's run holds mode `Overlap` to on each cut, against the
/// grid: `src/bin/cut.rs`, `BAR = 0.05` on `|lower − grid|`, direction `d`,
/// dt = 1, 50 samples, seed 4961. The same bar, the same run, here.
const BAR: f64 = 0.05;
/// The `ε` of the README's second report.
const EPSILON: f64 = 0.05;
const LOWER: usize = 0;

fn packet() -> Packet {
    Packet {
        state: 1,
        centre: vec![-4.0],
        momentum: vec![20.0],
        alpha: vec![0.5],
    }
}

/// The grid's lower-state population at the readout, as `cut` computes it.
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
    tbfs: (usize, usize),
    evaluations: f64,
    coupling: f64,
    norm: f64,
    /// Every run's drift within its integrator's bound plus 1e-12.
    norm_ok: bool,
    energy: f64,
    back: f64,
}

fn summarize(e: &Ensemble<Eigenvectors>) -> Row {
    let n = e.outcomes.len() as f64;
    let lower: Vec<f64> = e.outcomes.iter().map(|o| o.populations(2)[LOWER]).collect();
    let mean = e.populations[LOWER];
    let var = lower.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let counts = e.outcomes.iter().map(|o| o.basis.tbfs().len());
    let spawns = || e.outcomes.iter().flat_map(|o| o.spawns.iter());
    Row {
        mean,
        stderr: (var / n).sqrt(),
        tbfs: (counts.clone().min().unwrap_or(0), counts.max().unwrap_or(0)),
        evaluations: e.evaluations.iter().map(|c| c.total as f64).sum::<f64>() / n,
        coupling: e.evaluations.iter().map(|c| c.coupling as f64).sum::<f64>() / n,
        norm: e.outcomes.iter().map(|o| o.norm_drift).fold(0.0, f64::max),
        norm_ok: e
            .outcomes
            .iter()
            .all(|o| o.norm_drift <= o.norm_bound + 1e-12),
        energy: spawns().map(|s| s.energy_error.abs()).fold(0.0, f64::max),
        back: spawns()
            .filter(|s| s.back.steps > 0)
            .map(|s| s.back.energy_excursion / s.back.verlet_bar)
            .fold(0.0, f64::max),
    }
}

const HEADER: &str = "mode     ε     dir     lower  ±stderr   Δ grid  Δ Overlap   TBFs   evals  d-evals   |Δnorm|  ≤bound      |ΔE|  back/bar";

fn main() {
    let pool = run::pool(0);
    let modes = [Coupling::Vector, Coupling::Overlap, Coupling::Hybrid];
    let directions = [
        (Direction::GradientDifference, "∇ΔE"),
        (Direction::Coupling, "d"),
    ];
    println!(
        "{SAMPLES} samples, seed {SEED}, dt = {DT}, readout t = {TIME}, #4991's spawning \
         (Λ_spawn = 1e-3, back-propagation, repeated); Hybrid's Λ is |G_IJ| of the parent's \
         frame. evals, d-evals: electronic-structure evaluations a run, and those asking for a \
         coupling vector (mean over the runs, the initial TBF's included)"
    );
    let mut all = true;
    for (cut, name) in [(Cut::WIDE, "wide"), (Cut::NARROW, "narrow")] {
        let reference = grid(cut);
        println!(
            "\n{name} cut (gap {}): grid lower-state population {reference:.4}",
            cut.gap()
        );
        println!("{HEADER}  verdict");
        let mut overlap = None;
        let mut rows = vec![];
        for mode in modes {
            let epsilons: &[f64] = if mode == Coupling::Hybrid {
                &[0.0, EPSILON]
            } else {
                &[0.0]
            };
            for &eps in epsilons {
                for (direction, dname) in directions {
                    let s = Settings {
                        mode,
                        spawning: Spawning::new(direction),
                        dt: DT,
                        time: TIME,
                        property: Property::standard(eps),
                        elements: Elements::Centroid,
                    };
                    let e = ensemble(&cut, &packet(), SAMPLES, SEED, &s, &pool).expect("the run");
                    let r = summarize(&e);
                    if mode == Coupling::Overlap && direction == Direction::Coupling {
                        overlap = Some(r.mean);
                    }
                    rows.push((mode, eps, direction, dname, r));
                }
            }
        }
        let overlap = overlap.expect("the Overlap row");
        for (mode, eps, direction, dname, r) in rows {
            // The gated row: the hybrid mode at ε = 0 with its choice of
            // direction, the gradient difference.
            let verdict = if mode == Coupling::Hybrid
                && eps == 0.0
                && direction == Direction::GradientDifference
            {
                let pass = (r.mean - reference).abs() <= BAR
                    && r.norm_ok
                    && r.energy <= 1e-10
                    && r.back <= 1.0;
                all &= pass;
                if pass { "PASS" } else { "FAIL" }
            } else {
                "(not gated)"
            };
            println!(
                "{:<8} {:<5} {:<5} {:>7.4} {:>8.4} {:>+8.4} {:>+10.4} {:>6} {:>7.1} {:>8.1} {:>9.1e} {:>7} {:>9.1e} {:>9.2}  {verdict}",
                format!("{mode:?}"),
                eps,
                dname,
                r.mean,
                r.stderr,
                r.mean - reference,
                r.mean - overlap,
                format!("{}-{}", r.tbfs.0, r.tbfs.1),
                r.evaluations,
                r.coupling,
                r.norm,
                if r.norm_ok { "yes" } else { "NO" },
                r.energy,
                r.back,
            );
        }
    }
    println!(
        "\nbar (Hybrid, ε = 0, ∇ΔE): |Δ grid| <= {BAR} (#4991's bar for mode Overlap, \
         src/bin/cut.rs), every norm within its bound plus 1e-12, child energy within 1e-10, \
         back-propagation within its Verlet bar: {}",
        if all { "PASS" } else { "FAIL" }
    );
}
