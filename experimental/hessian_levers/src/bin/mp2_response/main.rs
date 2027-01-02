//! DF-MP2's first-order response phase without rebuilding the
//! zeroth-order amplitudes (#7861, `mp2_response.md`): `mp2_response
//! [--counts] [--gly5] [--split]`.
//!
//! Runs `fb_mp2::ResponsePhase` and the prototype's two walks over one
//! batch of perturbations at seeded inputs and compares Γ^x, P^x_ij and
//! P^x_ab: at small sizes the check alone, at gly3's the table. `--gly5`
//! adds one task of today's and one pass of the prototype's at gly5's
//! sizes. `--counts` prints the operation counts alone and takes no card.
//! `--split` times gly3's walk by stage. Exits 1 past the bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod case;
mod step;
mod walk;

use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_hessian_levers::{Row, provenance, table};
use fb_mp2::ResponsePhase;
use fb_mp2::hessian::Sizing;

use case::{Case, Results, Sizes};
use step::{Taken, Way, measure};
use walk::{Hold, STAGES};

/// Each result against today's, of today's largest element.
const BAR: f64 = 1e-12;
const GLY3: Sizes = Sizes {
    q: 1163,
    o: 37,
    v: 187,
};
const GLY5: Sizes = Sizes {
    q: 1861,
    o: 59,
    v: 299,
};
/// Their atoms.
const ATOMS: [usize; 2] = [24, 38];
/// `[mp2] mem_per_gpu`'s default.
const GRANT: usize = 2 << 30;
/// The field's components, one more phase a run.
const DIPOLE: usize = 3;

/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// Γ^x's, P^x_ij's and P^x_ab's errors.
fn errors(got: &Results, today: &Results) -> [f64; 3] {
    [
        relative(&got.gamma, &today.gamma),
        relative(&got.p_ij, &today.p_ij),
        relative(&got.p_ab, &today.p_ab),
    ]
}

fn worst(e: [f64; 3]) -> f64 {
    e.iter().fold(0.0, |w: f64, &e| if e <= w { w } else { e })
}

/// A perturbation's double-precision operations, by stage.
struct Flops {
    /// `(ia|jb)^x`.
    integrals: f64,
    /// The Fock terms.
    fock: f64,
    gamma: f64,
    densities: f64,
}

impl Flops {
    fn sum(&self) -> f64 {
        self.integrals + self.fock + self.gamma + self.densities
    }
    /// Today's; `pairs` is the walk by pairs, where pair symmetry leaves
    /// half of every stage but Γ^x's.
    fn new(s: Sizes, pairs: bool) -> Self {
        let [q, o, v] = [s.q, s.o, s.v].map(|x| x as f64);
        let half = if pairs { 0.5 } else { 1.0 };
        let (oovv, rest) = (4.0 * q * (o * v).powi(2), 4.0 * (o * v).powi(2) * (o + v));
        Self {
            integrals: half * oovv,
            fock: half * rest,
            gamma: oovv,
            densities: half * rest,
        }
    }
}

/// The operations that form every row of t once.
fn rows_flops(s: Sizes) -> f64 {
    2.0 * s.q as f64 * ((s.o * s.v) as f64).powi(2)
}

/// Today's tasks over a molecule's coordinates, and over the field's
/// three components.
fn tasks(sizing: &Sizing, atoms: usize) -> [usize; 2] {
    let batches = atoms.div_ceil(sizing.atoms);
    let [whole, last, field] = sizing.phases.map(|p| p.tasks());
    [(batches - 1) * whole + last, field]
}

/// Today's whole-run counts at several grants beside the pairs', T̃ formed
/// once.
fn counts() -> Result<()> {
    println!(
        "| Molecule | `[mp2] mem_per_gpu`, GiB | Batch | Phase | Times t is formed | TFLOP forming \
         t | TFLOP in all, today | By pairs, T̃ held | Ratio |\n|---|---|---|---|---|---|---|---|---|"
    );
    for ((name, s), atoms) in [("gly3", GLY3), ("gly5", GLY5)].into_iter().zip(ATOMS) {
        let n = (3 * atoms + DIPOLE) as f64;
        for gib in [2, 4, 8, 16, 64] {
            let sizing = Sizing::new(s.q, atoms, s.o, s.v, gib << 30)?;
            let phase = sizing.phases[0];
            let formed: usize = tasks(&sizing, atoms).iter().sum();
            let forming = formed as f64 * rows_flops(s);
            let today = forming + n * Flops::new(s, false).sum();
            let pairs = rows_flops(s) + n * Flops::new(s, true).sum();
            println!(
                "| {name} | {gib} | {} atoms | {}, blocks of {}, {} a pass | {formed} | {:.1} | \
                 {:.1} | {:.1} | {:.2} |",
                sizing.atoms,
                if phase.resident() {
                    "resident"
                } else {
                    "streamed"
                },
                phase.width(),
                phase.pass(),
                forming / 1e12,
                today / 1e12,
                pairs / 1e12,
                pairs / today,
            );
        }
    }
    for (name, s) in [("gly3", GLY3), ("gly5", GLY5)] {
        for pairs in [false, true] {
            let f = Flops::new(s, pairs);
            println!(
                "{name}, a perturbation, {}: (ia|jb)^x {:.1}, Fock {:.1}, Γ^x {:.1}, densities \
                 {:.1}, in all {:.1} GFLOP; every row of t {:.1}",
                if pairs { "pairs" } else { "today" },
                f.integrals / 1e9,
                f.fock / 1e9,
                f.gamma / 1e9,
                f.densities / 1e9,
                f.sum() / 1e9,
                rows_flops(s) / 1e9,
            );
        }
    }
    Ok(())
}

fn name(way: Way) -> String {
    match way {
        Way::Today { phase, .. } => format!(
            "today, blocks of {}, {} a pass",
            phase.width(),
            phase.pass()
        ),
        Way::Rows { width, pass, gram } => format!(
            "(a) today's walk, T̃ from the host{}, blocks of {width}, {pass} a pass",
            if gram { ", one product a density" } else { "" }
        ),
        Way::Pairs { width, pass, hold } => {
            let hold = match hold {
                Hold::Device => "T̃ on the card",
                Hold::Host => "T̃ from the host",
            };
            format!("by pairs, {hold}, blocks of {width}, {pass} a pass")
        }
    }
}

/// A row, `k` perturbations run.
fn row(case: &str, s: Sizes, k: usize, run: usize, way: Way, t: &Taken, e: Option<f64>) -> Row {
    let (device, pinned) = way.lens(s, k);
    let c = &t.counts;
    let counts = match way {
        Way::Today { phase, one } => {
            let tasks = if one { 1 } else { phase.tasks() };
            let share = if one {
                phase.pass() as f64 * phase.width() as f64 / s.o as f64
            } else {
                run as f64
            };
            let flops = tasks as f64 * rows_flops(s) + share * Flops::new(s, false).sum();
            vec![("rows of t formed", (tasks * s.o) as f64), ("flops", flops)]
        }
        _ => vec![
            ("rows of t formed", t.form_counts.formed),
            ("flops", c.flops),
            ("forming T̃, flops", t.form_counts.flops),
            ("bytes up", c.up),
            ("bytes down", c.down),
            ("calls", c.calls),
        ],
    };
    Row {
        case: case.into(),
        variant: name(way),
        device: (0, 8 * device as u64),
        host: 8 * pinned.iter().sum::<usize>() as u64,
        counts,
        seconds: t.phase,
        error: e,
    }
}

/// Every way at `s` against `today`; the rows, and whether each is within
/// the bar.
fn run_case(
    label: &str,
    s: Sizes,
    k: usize,
    today: ResponsePhase,
    ways: &[Way],
) -> Result<Vec<Row>> {
    let case = Arc::new(Case::new(s, k));
    let way = Way::Today {
        phase: today,
        one: false,
    };
    let (reference, taken) = measure(&case, way, k, false)?;
    println!("{label}, {}: {:.3} s", name(way), taken.phase);
    let mut rows = vec![row(label, s, k, k, way, &taken, None)];
    for &way in ways {
        let (got, taken) = measure(&case, way, k, false)?;
        let e = errors(&got, &reference);
        println!(
            "{label}, {}: T̃ formed in {:.3} s, the phase {:.3} s; Γ^x {:.1e}, P_ij {:.1e}, P_ab \
             {:.1e}",
            name(way),
            taken.form,
            taken.phase,
            e[0],
            e[1],
            e[2]
        );
        rows.push(row(label, s, k, k, way, &taken, Some(worst(e))));
    }
    Ok(rows)
}

/// The ways at small sizes: ragged blocks and passes, one block, blocks of
/// one.
fn check() -> Result<Vec<Row>> {
    let s = Sizes { q: 41, o: 7, v: 35 };
    let k = 5;
    let pairs = |width, pass, hold| Way::Pairs { width, pass, hold };
    let today = ResponsePhase::new(s.q, s.o, s.v, k, usize::MAX).expect("no limit");
    run_case(
        "small",
        s,
        k,
        today,
        &[
            Way::Rows {
                width: 3,
                pass: 2,
                gram: false,
            },
            Way::Rows {
                width: 7,
                pass: 5,
                gram: true,
            },
            pairs(3, 2, Hold::Device),
            pairs(3, 2, Hold::Host),
            pairs(1, 1, Hold::Host),
            pairs(7, 5, Hold::Device),
        ],
    )
}

fn gly3() -> Result<Vec<Row>> {
    let sizing = Sizing::new(GLY3.q, ATOMS[0], GLY3.o, GLY3.v, GRANT)?;
    let phase = sizing.phases[0];
    let (width, pass) = (phase.width(), phase.pass());
    let pairs = |width, pass, hold| Way::Pairs { width, pass, hold };
    run_case(
        "gly3, one batch of six",
        GLY3,
        3 * sizing.atoms,
        phase,
        &[
            Way::Rows {
                width,
                pass,
                gram: false,
            },
            Way::Rows {
                width,
                pass,
                gram: true,
            },
            pairs(width, pass, Hold::Device),
            pairs(width, 1, Hold::Device),
            pairs(width, pass, Hold::Host),
            pairs(5, 2, Hold::Host),
        ],
    )
}

/// One task of today's and one pass by pairs at gly5's sizes, each pair
/// within one grant: the default, and twice it.
fn gly5() -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for (grant, width, hold) in [(GRANT, 5, Hold::Host), (2 * GRANT, 12, Hold::Device)] {
        let sizing = Sizing::new(GLY5.q, ATOMS[1], GLY5.o, GLY5.v, grant)?;
        let phase = sizing.phases[0];
        let k = 3 * sizing.atoms;
        let case = Arc::new(Case::new(GLY5, k));
        let pairs = Way::Pairs {
            width,
            pass: 1,
            hold,
        };
        for (label, way, run) in [
            (
                "gly5, one task",
                Way::Today { phase, one: true },
                phase.pass(),
            ),
            ("gly5, one pass", pairs, 1),
        ] {
            let (_, taken) = measure(&case, way, run, false)?;
            println!(
                "{label}, {}: T̃ formed in {:.3} s, the phase {:.3} s",
                name(way),
                taken.form,
                taken.phase
            );
            rows.push(row(label, GLY5, k, run, way, &taken, None));
        }
        println!(
            "gly5 today at {} GiB: {} atoms a batch, {:?} tasks over the coordinates and the field",
            grant >> 30,
            sizing.atoms,
            tasks(&sizing, ATOMS[1])
        );
    }
    Ok(rows)
}

/// Where the two walks' seconds go at gly3, with a sync a stage.
fn split() -> Result<bool> {
    let case = Arc::new(Case::new(GLY3, 6));
    let (width, pass) = (14, 6);
    let hold = Hold::Device;
    for way in [
        Way::Pairs { width, pass, hold },
        Way::Rows {
            width,
            pass,
            gram: false,
        },
    ] {
        let (_, taken) = measure(&case, way, pass, true)?;
        println!("{}: {:.3} s, synced a stage", name(way), taken.phase);
        for (stage, seconds) in STAGES.iter().zip(taken.stages) {
            println!("  {stage}: {seconds:.3} s");
        }
    }
    Ok(true)
}

fn run(large: bool) -> Result<bool> {
    let mut rows = check()?;
    rows.extend(gly3()?);
    if large {
        rows.extend(gly5()?);
    }
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(rows.iter().all(|r| r.error.is_none_or(|e| e <= BAR)))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| args.iter().any(|a| a == name);
    if args
        .iter()
        .any(|a| a != "--counts" && a != "--gly5" && a != "--split")
    {
        eprintln!("usage: mp2_response [--counts] [--gly5] [--split]");
        std::process::exit(2);
    }
    let ran = if has("--counts") {
        counts().map(|()| true)
    } else if has("--split") {
        split()
    } else {
        run(has("--gly5"))
    };
    match ran {
        Ok(true) => {}
        Ok(false) => {
            println!("a difference is past {BAR:.0e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
