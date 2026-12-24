//! The threshold sweeps (#6328): on one case, the energy against the dense
//! method's as one threshold moves and every other sits at its default, and
//! what the region leaves out.
//!
//! | Sweep | What moves |
//! |---|---|
//! | `pno`, `singles`, `domains` | `t_cut_pno`, `singles_pno_scale`, `t_cut_do` |
//! | `pairs` | `t_cut_pairs`, with the two cutoffs defined as fractions of it |
//! | `region` | `t_cut_active`, also against 0, every LMO in the region |
//! | `presets` | several at once: Loose, Normal and Tight ([`presets`]) |
//! | `edge` | `t_cut_active`: what a pair with an end outside the region misses ([`edge`]) |
//!
//! The orbitals, which no threshold enters, are made once and not in the
//! seconds; a set that two sweeps of one invocation share is run once. The
//! output is the README's tables, markdown, on stdout; progress on stderr. From
//! `experimental/dlpno/ic_mr_ccsd`:
//!
//! ```text
//! cargo run --release --locked --bin mr_sweeps -- <case> <sweep>...
//! ```

use std::process::ExitCode;

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::Equations;
use fb_dlpno_ic_mr_ccsd::energy::{Choice, Energy, Sizes, choose};
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, dense, load};
use fb_dlpno_ic_mr_ccsd::plan::{Class, Plan, committed};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::residual::{Amplitudes, Point, Residual};
use fb_dlpno_ic_mr_ccsd::thresholds::{CcsdThresholds, MrThresholds, Thresholds};

/// One sweep: what moves, and its points, each a label and a whole set.
struct Sweep {
    name: &'static str,
    points: Vec<(String, MrThresholds)>,
}

fn label(v: f64) -> String {
    if v != 0.0 && v < 0.01 {
        format!("{v:e}")
    } else {
        v.to_string()
    }
}

fn sweep(name: &'static str, values: &[f64], set: fn(&mut MrThresholds, f64)) -> Sweep {
    let point = |&v: &f64| {
        let mut t = MrThresholds::default();
        set(&mut t, v);
        (label(v), t)
    };
    let points = values.iter().map(point).collect();
    Sweep { name, points }
}

fn named(name: &str) -> Option<Sweep> {
    Some(match name {
        "pno" => sweep("t_cut_pno", &[1e-6, 1e-7, 1e-8, 1e-9], |t, v| {
            t.ccsd.mp2.t_cut_pno = v;
        }),
        "singles" => sweep("singles_pno_scale", &[1.0, 0.1, 0.03, 0.01], |t, v| {
            t.ccsd.singles_pno_scale = v;
        }),
        "pairs" => sweep("t_cut_pairs", &[1e-3, 1e-4, 1e-5], with_pairs),
        "domains" => sweep("t_cut_do", &[2e-2, 1e-2, 5e-3], |t, v| {
            t.ccsd.mp2.t_cut_do = v;
        }),
        "region" => sweep(
            "t_cut_active",
            &[0.0, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
            |t, v| t.t_cut_active = v,
        ),
        "presets" => presets(),
        _ => return None,
    })
}

/// `t_cut_pairs` with the two cutoffs that follow it.
fn with_pairs(t: &mut MrThresholds, v: f64) {
    let ccsd = CcsdThresholds::with_pairs(v);
    t.ccsd = CcsdThresholds {
        mp2: Thresholds {
            t_cut_pno: t.ccsd.mp2.t_cut_pno,
            ..ccsd.mp2
        },
        ..ccsd
    };
}

/// Loose, Normal and Tight: ccsd's own multiples, `t_cut_pno` × 10, 1, 0.1,
/// `t_cut_do` × 2, 1, 0.5 and `t_cut_pairs` × 10, 1, 0.1, and `t_cut_active`
/// as `t_cut_pairs`. Normal is the defaults.
fn presets() -> Sweep {
    let preset = |label: &str, pno: f64, d: f64, energy: f64| {
        let mut t = MrThresholds::default();
        let pairs = t.ccsd.t_cut_pairs * energy;
        with_pairs(&mut t, pairs);
        t.ccsd.mp2.t_cut_pno *= pno;
        t.ccsd.mp2.t_cut_do *= d;
        t.t_cut_active *= energy;
        (label.to_owned(), t)
    };
    Sweep {
        name: "preset",
        points: vec![
            preset("Loose", 10.0, 2.0, 10.0),
            preset("Normal", 1.0, 1.0, 1.0),
            preset("Tight", 0.1, 0.5, 0.1),
        ],
    }
}

/// One case and the runs made of it so far.
struct Runs {
    plan: Plan,
    case: Reference,
    casscf: Casscf,
    /// The dense correlation energy.
    dense: f64,
    /// The energy, and the smallest `|ε_iA|` in the region.
    done: Vec<(MrThresholds, Result<(Energy, f64)>)>,
}

impl Runs {
    fn choose(&self, t: &MrThresholds) -> Result<Choice> {
        choose(&self.plan, &self.casscf, &self.case.molecule.molecule, t)
    }

    fn run(&self, t: &MrThresholds) -> Result<(Energy, f64)> {
        let choice = self.choose(t)?;
        let of = |&i: &usize| choice.first.pair_energies[i].energy().abs();
        let least = choice.first.region.iter().map(of).fold(f64::NAN, f64::min);
        let made = choice.converge(&self.plan, &self.casscf, t)?;
        Ok((made.energy, least))
    }

    fn get(&mut self, t: &MrThresholds) -> &Result<(Energy, f64)> {
        let at = self.done.iter().position(|(d, _)| d == t);
        let at = at.unwrap_or_else(|| {
            eprintln!("{t:?}");
            let made = self.run(t);
            match &made {
                Ok((e, _)) => eprintln!("  {:.10}, {:.1} s", e.parts.correlation(), seconds(e)),
                Err(e) => eprintln!("  {e}"),
            }
            self.done.push((*t, made));
            self.done.len() - 1
        });
        &self.done[at].1
    }

    /// The two tables of `sweep`: the energies and the counts.
    fn tables(&mut self, sweep: &Sweep) {
        let golden = self.dense;
        let every = sweep.points.iter().find(|(_, t)| t.t_cut_active == 0.0);
        let every = every.and_then(|(_, t)| self.get(t).as_ref().ok());
        let every = every.map(|(e, _)| e.parts.correlation());
        let (mut energies, mut counts) = (Vec::new(), Vec::new());
        for (label, t) in &sweep.points {
            match self.get(t) {
                Ok((e, least)) => {
                    energies.push(energy_row(label, e, golden, every));
                    counts.push(count_row(label, e, *least));
                }
                Err(e) => energies.push(format!("| {label} | {e} |")),
            }
        }
        let beside = every.map_or("", |_| " E − every LMO's |");
        let head = format!(
            "| {} | E_corr | Recovery | E − dense |{beside} E_CCSD | E_active | E_weak \
             | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |",
            sweep.name
        );
        table(&head, &energies);
        let head = format!(
            "| {} | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R \
             | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |",
            sweep.name
        );
        table(&head, &counts);
    }
}

fn table(head: &str, rows: &[String]) {
    println!("\n{head}");
    println!("{}|", "|---".repeat(head.matches('|').count() - 1));
    rows.iter().for_each(|row| println!("{row}"));
}

/// Every stage past the orbitals.
fn seconds(e: &Energy) -> f64 {
    e.timings.total().as_secs_f64()
}

/// `every` is the energy with every LMO in the region.
fn energy_row(label: &str, e: &Energy, dense: f64, every: Option<f64>) -> String {
    let (p, x) = (&e.parts, &e.parts.corrections);
    let corr = p.correlation();
    let strong = e.delta_e_pno[&Class::Sijrs];
    let beside = every.map_or(String::new(), |every| format!(" {:.2e} |", corr - every));
    format!(
        "| {label} | {corr:.8} | {:.3}% | {:.2e} |{beside} {:.7} | {:.7} | {:.2e} | {strong:.2e} \
         | {:.2e} | {:.2e} | {:.2e} | {:.2e} | {} | {:.0} |",
        100.0 * corr / dense,
        corr - dense,
        p.e_ccsd,
        p.e_active,
        x.e_weak + 0.0,
        x.delta_e_pno - strong,
        x.delta_e_crude + 0.0,
        x.delta_e_dip + 0.0,
        x.delta_e_active + 0.0,
        e.iterations,
        seconds(e),
    )
}

fn count_row(label: &str, e: &Energy, least: f64) -> String {
    let c = &e.counts;
    let mean = |space: &str| c.spaces.get(space).map_or(0.0, |x: &Sizes| x.mean);
    let kept: usize = c.kept.values().map(|x| x.count).sum();
    format!(
        "| {label} | {} / {} / {} / {} | {} of {} | {least:.1e} | {} | {:.1} / {:.1} | {:.1} \
         | {:.1} | {:.1} | {:.1} | {:.1} | {kept} |",
        c.strong,
        c.weak,
        c.dropped,
        c.prescreened,
        e.region.len(),
        c.lmos,
        c.region_virtuals,
        mean("PNO(ij)"),
        mean("PNO(ij), weak"),
        mean("V(i)"),
        mean("V(A)"),
        mean("V(ij)"),
        mean("W(i)"),
        mean("W(A)"),
    )
}

/// What the doubles of a pair with an end outside the region miss: the active
/// part of their residual. At each `t_cut_active` three energies,
///
/// - the region R's;
/// - R's with that part for every pair, the active classes still R's: the
///   same choice over the orbitals and integrals of every LMO;
/// - every LMO's, all else fixed;
///
/// and, at the last one's amplitudes, the part itself A for the strong pairs
/// by their ends in R: its norm and its energy to first order,
/// `Σ_{i≤j} (2 − δ_ij) A·(2t − tᵀ)`. The energy is split by the amplitudes that
/// have a label outside R: with none of them, with the closed-shell ones, with
/// all.
fn edge(runs: &Runs) -> Result<()> {
    let Runs { plan, casscf, .. } = runs;
    let defaults = MrThresholds::default();
    let all = MrThresholds {
        t_cut_active: 0.0,
        ..defaults
    };
    let whole = runs.choose(&all)?.converge(plan, casscf, &all)?;
    let (choice, equations) = (&whole.choice, &whole.equations);
    let e_all = whole.energy.parts.correlation();
    eprintln!("every LMO: {e_all:.10}");
    let residual = Residual::new(
        plan,
        casscf,
        equations,
        &choice.spaces,
        choice.region.as_ref(),
    )?;
    let point = residual.point(&whole.solution.ci)?;

    let (mut energies, mut parts) = (Vec::new(), Vec::new());
    for cut in [1e-3, 3e-4, 1e-4, 1e-5] {
        let t = MrThresholds {
            t_cut_active: cut,
            ..defaults
        };
        let own = runs.choose(&t)?;
        let region = own.first.region.clone();
        let inside = |i: usize| region.binary_search(&i).is_ok();
        let missed = own.first.delta_e_active;
        let mut coupled = own.clone();
        coupled.region.clone_from(&choice.region);
        let [e_own, e_coupled] = [own, coupled].map(|x| {
            let e = x.converge(plan, casscf, &t)?.energy.parts.correlation();
            eprintln!("{cut:e}: {e:.10}");
            Ok::<f64, Error>(e)
        });
        let (e_own, e_coupled) = (e_own?, e_coupled?);
        energies.push(format!(
            "| {} | {} of {} | {missed:.2e} | {:.2e} | {:.2e} | {:.2e} |",
            label(cut),
            region.len(),
            whole.energy.counts.lmos,
            e_own - e_all,
            e_own - e_coupled,
            e_coupled - e_all,
        ));

        let full = &whole.solution.amplitudes;
        let mut closed_only = full.clone();
        for (part, arrays) in choice.spaces.parts.iter().zip(&mut closed_only.active) {
            if !part.lmos.iter().all(|&i| inside(i)) {
                // The first array of an LMO's `Sir` is its closed-shell single.
                let single = usize::from(part.key.family().classes()[0] == Class::Ia);
                arrays[single..].iter_mut().for_each(|x| x.fill(0.0));
            }
        }
        let mut none = closed_only.clone();
        for (part, arrays) in choice.spaces.parts.iter().zip(&mut none.active) {
            if !part.lmos.iter().all(|&i| inside(i)) {
                arrays[0].fill(0.0);
            }
        }
        for (pair, t) in equations.bases.pairs.iter().zip(&mut none.closed.t2) {
            if !pair.iter().all(|&i| inside(i)) {
                t.fill(0.0);
            }
        }
        let made = [&none, &closed_only, full]
            .map(|t| active_doubles(&residual, equations, &point, t))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        for (ends, name) in [(1, "one"), (0, "none")] {
            let of: Vec<usize> = (0..equations.strong.len())
                .filter(|&p| equations.strong[p])
                .filter(|&p| {
                    let [i, j] = equations.bases.pairs[p];
                    usize::from(inside(i)) + usize::from(inside(j)) == ends
                })
                .collect();
            let energy = |a: &[Vec<f64>]| -> f64 {
                let pairs = of.iter();
                pairs
                    .map(|&p| {
                        let [i, j] = equations.bases.pairs[p];
                        let twice = if i == j { 1.0 } else { 2.0 };
                        twice * first_order(&a[p], &full.closed.t2[p])
                    })
                    .sum()
            };
            let square: f64 = of.iter().flat_map(|&p| &made[2][p]).map(|x| x * x).sum();
            parts.push(format!(
                "| {} | {name} | {} | {:.2e} | {:.2e} | {:.2e} | {:.2e} |",
                label(cut),
                of.len(),
                square.sqrt(),
                energy(&made[2]),
                energy(&made[0]),
                energy(&made[1]),
            ));
        }
    }
    table(
        "| t_cut_active | LMOs in R | ΔE_active | E(R) − E(every LMO) | of it the outer pairs' \
         active part | the rest |",
        &energies,
    );
    table(
        "| t_cut_active | Ends in R | Strong pairs | ‖A‖ | E(A) | with no outer amplitude \
         | with the outer closed-shell ones |",
        &parts,
    );
    Ok(())
}

/// The active part of every pair's residual at `t`, in `fb_dlpno_ccsd`'s
/// form; empty for a weak pair.
fn active_doubles(
    residual: &Residual<'_>,
    equations: &Equations,
    point: &Point,
    t: &Amplitudes,
) -> Result<Vec<Vec<f64>>> {
    let gathered = residual.gather(t);
    let mut out = residual.at(point, &gathered)?.closed.t2;
    let closed = equations.residual(&gathered.closed).t2;
    for (x, y) in out.iter_mut().flatten().zip(closed.iter().flatten()) {
        *x -= y;
    }
    Ok(out)
}

/// `Σ_rs A^rs (2 t^rs − t^sr)`.
fn first_order(a: &[f64], t: &[f64]) -> f64 {
    let n = a.len().isqrt();
    let of = |(at, a): (usize, &f64)| a * (2.0 * t[at] - t[at / n + n * (at % n)]);
    a.iter().enumerate().map(of).sum()
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let case = args.next().unwrap_or_else(|| "butadiene".into());
    match run(&case, &args.collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mr_sweeps: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(name: &str, sweeps: &[String]) -> Result<()> {
    let unknown = |s: &&String| *s != "edge" && named(s).is_none();
    if let Some(s) = sweeps.iter().find(unknown) {
        return Err(Error::config(format!("no sweep is named {s}")));
    }
    let case = load(name)?;
    let casscf = Casscf::new(&case)?;
    let energy = dense(name)?["relaxed"]["energy"].as_f64();
    let energy = energy.ok_or_else(|| Error::config(format!("{name} has no dense energy")))?;
    let mut runs = Runs {
        plan: committed()?,
        dense: energy - casscf.energy,
        case,
        casscf,
        done: Vec::new(),
    };
    println!(
        "{name}: the dense method's E_corr {:.10} hartree; {} cores, {} rayon threads; release, \
         one run each",
        runs.dense,
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    for s in sweeps {
        match named(s) {
            Some(sweep) => runs.tables(&sweep),
            None => edge(&runs)?,
        }
    }
    Ok(())
}
