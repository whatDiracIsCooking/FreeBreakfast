//! Two curves, the local method against the dense one (#6329): ethylene's
//! twist and 1-butene's double bond stretched, every point of
//! `reference/references.py`'s `CURVES`.
//!
//! Each at the defaults and at tight cutoffs, up to four times: every choice
//! made anew at each point; the region held at the first point's LMOs; with it
//! every pair's class and the size of every natural-orbital space, at the first
//! point's; and all of these at the most any point has. An LMO is followed from
//! a point to the next by its overlap. For each a line a point, with the
//! error and the counts, then the errors' mean, spread and jumps; and
//! DLPNO-CCSD over the point's own RHF.
//!
//! The dense energy is this pipeline's at zero thresholds, which is the dense
//! method (`tests/energy.rs`); at the points `reference/data/curves/dense.json`
//! has, it is first compared with `reference/dense.py`'s.
//!
//!     cargo run --release --locked --bin mr_curve -- [curve]

use std::collections::BTreeMap;
use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy as ccsd;
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ic_mr_ccsd::basis::Metric;
use fb_dlpno_ic_mr_ccsd::energy::{Choice, Energy, choose, correlate};
use fb_dlpno_ic_mr_ccsd::first_order::Part;
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, load_in, reference_dir};
use fb_dlpno_ic_mr_ccsd::plan::{Plan, committed};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::Regions;
use fb_dlpno_ic_mr_ccsd::spaces::{Counts, Spaces};
use fb_dlpno_ic_mr_ccsd::thresholds::{CcsdThresholds, MrThresholds};
use fb_dlpno_mp2::molecules::names_in;
use fb_dlpno_mp2::{energy as mp2, pno};

const CURVES: [&str; 2] = ["ethylene_twist", "butene_stretch"];
/// An LMO is the one of the point before with an overlap above this.
const SAME: f64 = 0.7;

/// What is held along the curve.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hold {
    Nothing,
    /// The first point's region.
    Region,
    /// The first point's region, pair classes and sizes.
    First,
    /// The union of every point's region and strong pairs, and the largest of
    /// each space's sizes.
    Most,
}

/// The most that zero thresholds may miss `reference/dense.py` by, hartree:
/// `tests/energy.rs`' bar.
const DENSE_BAR: f64 = 1e-8;

/// One point's reference and its dense energy, hartree.
struct Point {
    label: String,
    case: Reference,
    casscf: Casscf,
    dense: f64,
    /// The LMO that is each of the first point's.
    lmos: Vec<usize>,
}

impl Point {
    /// The first point's LMOs `lmos`, here, sorted.
    fn named(&self, lmos: &[usize]) -> Vec<usize> {
        let mut here: Vec<usize> = lmos.iter().map(|&i| self.lmos[i]).collect();
        here.sort_unstable();
        here
    }

    /// The LMOs `lmos` of here, as the first point's, sorted.
    fn first(&self, lmos: &[usize]) -> Vec<usize> {
        let of = |&i| self.lmos.iter().position(|&j| j == i);
        let mut first: Vec<usize> = lmos.iter().filter_map(of).collect();
        first.sort_unstable();
        first
    }
}

/// One point's choices or more, by the first point's LMOs.
#[derive(Clone)]
struct Held {
    region: Vec<usize>,
    spaces: Counts,
    /// PNO(ij)'s size and whether the pair is strong.
    pairs: BTreeMap<[usize; 2], (usize, bool)>,
}

/// The sizes of a [`Choice`] that a table shows.
struct Sizes {
    region: Vec<usize>,
    /// Strong, weak and left-out pairs.
    pairs: [usize; 3],
    /// Orbitals summed over the pairs' spaces, and over the others.
    orbitals: [usize; 2],
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = || -> Result<()> {
        if let Some(name) = args.iter().find(|x| !CURVES.contains(&x.as_str())) {
            return Err(Error::config(format!("no such curve: {name}")));
        }
        let plan = committed()?;
        for curve in CURVES {
            if args.is_empty() || args.iter().any(|x| x == curve) {
                tables(&plan, &points(&plan, curve)?)?;
            }
        }
        Ok(())
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mr_curve: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The functions that the metric's cut keeps, of every class.
fn kept(energy: &Energy) -> usize {
    energy.counts.kept.values().map(|x| x.count).sum()
}

/// The points of `curve`, in order, a line of the dense energy each.
fn points(plan: &Plan, curve: &str) -> Result<Vec<Point>> {
    let dir = reference_dir().join("curves");
    let path = dir.join("dense.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let known: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))?;
    println!("\n| Point | E at zero thresholds, hartree | less `dense.py`'s | Kept | s |");
    println!("|---|---|---|---|---|");
    let mut points: Vec<Point> = Vec::new();
    for name in names_in(&dir)? {
        let Some(label) = name.strip_prefix(curve) else {
            continue;
        };
        let case = load_in(&dir, &name)?;
        let casscf = Casscf::new(&case)?;
        let lmos = match points.last() {
            Some(before) => followed(before, &casscf)?,
            None => (0..casscf.orbitals.n_lmo()).collect(),
        };
        points.push(Point {
            label: label[1..].to_string(),
            dense: dense(plan, &case, &casscf, known[&name]["energy"].as_f64())?,
            case,
            casscf,
            lmos,
        });
    }
    Ok(points)
}

/// The LMO of `here` that is each of the first point's, through `before`.
fn followed(before: &Point, here: &Casscf) -> Result<Vec<usize>> {
    let (nao, n) = (here.orbitals.nao(), here.orbitals.n_lmo());
    let c = &here.orbitals.lmos.coefficients;
    let sc = matmul(
        &here.orbitals.reference.s,
        (nao, nao),
        false,
        c,
        (nao, n),
        false,
    );
    let old = &before.casscf.orbitals.lmos.coefficients;
    let overlap = matmul(old, (nao, n), true, &sc, (nao, n), false);
    let same = |&i: &usize| (0..n).find(|j| overlap[i + n * j].abs() > SAME);
    let found: Vec<usize> = before.lmos.iter().filter_map(same).collect();
    let distinct: std::collections::BTreeSet<_> = found.iter().collect();
    if distinct.len() != n {
        return Err(Error::numerical(format!(
            "after {}: an LMO is not one of this point's",
            before.label
        )));
    }
    Ok(found)
}

/// The dense energy of `case`: at zero thresholds, and `known` if that is
/// given, `reference/dense.py`'s.
fn dense(plan: &Plan, case: &Reference, casscf: &Casscf, known: Option<f64>) -> Result<f64> {
    let (name, thresholds) = (&case.molecule.name, MrThresholds::zero());
    let clock = Instant::now();
    let energy = correlate(plan, casscf, &case.molecule.molecule, &thresholds)?;
    let (e, seconds) = (energy.parts.total(), clock.elapsed().as_secs_f64());
    let off = known.map_or("-".into(), |known| format!("{:.1e}", e - known));
    let kept = kept(&energy);
    println!("| {name} | {e:.10} | {off} | {kept} | {seconds:.0} |");
    if known.is_some_and(|known| (e - known).abs() > DENSE_BAR) {
        return Err(Error::numerical(format!(
            "{name}: {off} hartree off dense.py"
        )));
    }
    Ok(e)
}

/// Every run of one curve.
fn tables(plan: &Plan, points: &[Point]) -> Result<()> {
    let defaults = MrThresholds::default();
    let mut tight = defaults;
    tight.ccsd.mp2.t_cut_pno = 1e-8;
    tight.t_cut_active = 1e-5;
    for (setting, thresholds) in [("defaults", defaults), ("tight", tight)] {
        // What the free run chose; so the held ones' first point goes through
        // [`holding`] too and has to give the free run's energy again.
        let mut chosen: Vec<Held> = Vec::new();
        for hold in [Hold::Nothing, Hold::Region, Hold::First, Hold::Most] {
            let held = match hold {
                Hold::Nothing => None,
                Hold::Region | Hold::First => chosen.first().cloned(),
                Hold::Most => chosen.iter().cloned().reduce(Held::or),
            };
            let still = chosen.iter().all(|x| x.region == chosen[0].region);
            if hold == Hold::Region && still {
                println!("\nThe region is the first point's at every one.");
                continue;
            }
            println!(
                "\n{}, {setting}, held: {hold:?}\n",
                points[0].case.molecule.name
            );
            println!(
                "| Point | E, hartree | Error, µEh | ΔE_PNO | ΔE_active | R | Strong, weak, left out | Orbitals of the \
                 pairs, of the active classes | n_R | Kept | \\|⟨c\\|c⁰⟩\\| | s |"
            );
            println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
            let mut errors = Vec::new();
            for p in points {
                let clock = Instant::now();
                match point(plan, p, &thresholds, hold, held.as_ref()) {
                    Ok((made, sizes, e)) => {
                        if hold == Hold::Nothing {
                            chosen.push(made);
                        }
                        let error = 1e6 * (e.parts.total() - p.dense);
                        errors.push(error);
                        let kept = kept(&e);
                        println!(
                            "| {} | {:.8} | {error:.2} | {:.1} | {:.1} | {} | {:?} | {:?} | {} | {kept} | {:.5} | {:.1} |",
                            p.label,
                            e.parts.total(),
                            1e6 * e.parts.corrections.delta_e_pno,
                            1e6 * e.parts.corrections.delta_e_active,
                            sizes.region.len(),
                            sizes.pairs,
                            sizes.orbitals,
                            e.counts.region_virtuals,
                            e.overlap,
                            clock.elapsed().as_secs_f64(),
                        );
                    }
                    Err(e) => {
                        errors.push(f64::NAN);
                        println!("| {} | not converged: {e} |", p.label);
                    }
                }
            }
            summary(&errors);
        }
        println!("\nDLPNO-CCSD, {setting}\n");
        closed_shell(points, &thresholds.ccsd);
    }
    Ok(())
}

/// DLPNO-CCSD over each point's own DF-RHF.
fn closed_shell(points: &[Point], thresholds: &CcsdThresholds) {
    println!("| Point | RHF, hartree | E, hartree | Error, µEh | Updates |");
    println!("|---|---|---|---|---|");
    let mut errors = Vec::new();
    for p in points {
        let made = mp2::orbitals(&p.case.molecule).and_then(|orbitals| {
            let e = ccsd::correlate(&orbitals, thresholds)?;
            Ok((orbitals.reference.e_rhf, e.correlation(), e.iterations))
        });
        match made {
            Ok((rhf, correlation, updates)) => {
                let e = rhf + correlation;
                let error = 1e6 * (e - p.dense);
                errors.push(error);
                println!(
                    "| {} | {rhf:.8} | {e:.8} | {error:.1} | {updates} |",
                    p.label
                );
            }
            Err(e) => {
                errors.push(f64::NAN);
                println!("| {} | not converged: {e} |", p.label);
            }
        }
    }
    summary(&errors);
}

/// The energy at `p`, with `hold` of its choices those in `held`, what was
/// chosen, and the sizes.
fn point(
    plan: &Plan,
    p: &Point,
    thresholds: &MrThresholds,
    hold: Hold,
    held: Option<&Held>,
) -> Result<(Held, Sizes, Energy)> {
    let molecule = &p.case.molecule.molecule;
    let choice = match held {
        Some(held) => holding(plan, p, thresholds, hold, held)?,
        None => choose(plan, &p.casscf, molecule, thresholds)?,
    };
    let pairs = &choice.pairs;
    let strong = pairs.n_strong();
    let sizes = Sizes {
        region: choice.first.region.clone(),
        pairs: [
            strong,
            pairs.strong.len() - strong,
            pairs.dropped.len() + pairs.prescreened.len(),
        ],
        orbitals: [
            pairs.states.iter().map(|x| x.pno.pnos.len()).sum(),
            choice.spaces.counts().values().sum(),
        ],
    };
    let made = Held::of(&choice, p);
    let energy = choice.converge(plan, &p.casscf, thresholds)?.energy;
    Ok((made, sizes, energy))
}

impl Held {
    /// The choices at `p`.
    fn of(choice: &Choice, p: &Point) -> Held {
        let named = |lmos: &[usize]| p.first(lmos);
        let pairs = choice.pairs.states.iter().zip(&choice.pairs.strong);
        let spaces = choice.spaces.counts();
        Held {
            region: named(&choice.first.region),
            spaces: (spaces.into_iter())
                .map(|((family, lmos), n)| ((family, named(&lmos)), n))
                .collect(),
            pairs: pairs
                .map(|(x, &strong)| {
                    let pair = named(&x.pair);
                    ([pair[0], pair[1]], (x.pno.pnos.len(), strong))
                })
                .collect(),
        }
    }

    /// The more of the two.
    fn or(mut self, other: Held) -> Held {
        self.region.extend(other.region);
        self.region.sort_unstable();
        self.region.dedup();
        for (key, n) in other.spaces {
            let here = self.spaces.entry(key).or_default();
            *here = n.max(*here);
        }
        for (pair, (n, strong)) in other.pairs {
            let here = self.pairs.entry(pair).or_default();
            *here = (n.max(here.0), strong || here.1);
        }
        self
    }
}

/// [`choose`] at `p`, but the region that of `held`, and with
/// [`Hold::First`] or [`Hold::Most`] every space's size and every pair's class too.
fn holding(
    plan: &Plan,
    p: &Point,
    thresholds: &MrThresholds,
    hold: Hold,
    held: &Held,
) -> Result<Choice> {
    let (molecule, orbitals) = (&p.case.molecule.molecule, &p.casscf.orbitals);
    // Every LMO in the region and, where the pairs' classes are held, every
    // pair strong; then those that were not are made so.
    let mut every = MrThresholds {
        t_cut_active: 0.0,
        ..*thresholds
    };
    if hold != Hold::Region {
        let ccsd = &mut every.ccsd;
        (ccsd.t_cut_pairs, ccsd.t_cut_pairs_mp2, ccsd.mp2.t_cut_pre) = (0.0, 0.0, 0.0);
    }
    let mut choice = choose(plan, &p.casscf, molecule, &every)?;
    let region = p.named(&held.region);
    let inside = |i: &usize| region.binary_search(i).is_ok();
    let whole: f64 = choice.first.parts.iter().map(Part::energy).sum();
    (choice.first.parts).retain(|x| x.lmos.iter().all(inside));
    choice.first.delta_e_active = whole - choice.first.parts.iter().map(Part::energy).sum::<f64>();

    let basis = Metric::new(plan, &p.casscf.space).basis(
        &p.casscf.ci,
        &p.casscf.active_fock(),
        thresholds.eta,
    )?;
    let (pairs, first) = (&mut choice.pairs, &choice.first);
    choice.spaces = if hold != Hold::Region {
        for (state, strong) in pairs.states.iter_mut().zip(&mut pairs.strong) {
            let [i, j] = state.pair;
            let then = held.pairs.iter().find(|(x, _)| p.named(&x[..]) == [i, j]);
            let Some((_, &(count, class))) = then else {
                return Err(Error::config(format!(
                    "the held choice leaves out the pair {i}, {j}"
                )));
            };
            let (domain, f) = (&state.domain, &orbitals.fock_diagonal);
            let (np, n) = (domain.paos.len(), domain.len());
            let count = count.min(n);
            state.pno =
                pno::pair_at_count(&state.exchange, &domain.energies, f[i], f[j], i == j, count)?;
            let transform = &state.pno.pnos.transform;
            state.q = matmul(
                &domain.transform,
                (np, n),
                false,
                transform,
                (n, count),
                false,
            );
            *strong = class;
        }
        let counts = held.spaces.iter();
        let counts = counts.map(|((family, lmos), &n)| ((*family, p.named(lmos)), n));
        Spaces::at_counts(orbitals, pairs, &basis, first, &counts.collect())?
    } else {
        Spaces::new(orbitals, pairs, &basis, first, &thresholds.ccsd)?
    };
    let regions = Regions::new(&p.casscf, molecule, &thresholds.ccsd.mp2)?;
    choice.region = Some(regions.region(&region)?);
    choice.first.region = region;
    Ok(choice)
}

/// The errors' mean and spread; the largest step from a point to the next;
/// and the largest jump, `experimental/ic_mr_ccsd/threshold.py`'s: a step
/// less the mean of the two beside it. µEh, over the converged points.
fn summary(errors: &[f64]) {
    let made: Vec<f64> = errors.iter().copied().filter(|x| x.is_finite()).collect();
    let (least, most) = made
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    let largest = |of: &[f64]| {
        let of = of.iter().enumerate().filter(|(_, x)| x.is_finite());
        of.fold(
            (0, 0.0),
            |m: (usize, f64), (at, &x)| if x.abs() > m.1.abs() { (at, x) } else { m },
        )
    };
    let steps: Vec<f64> = errors.windows(2).map(|x| x[1] - x[0]).collect();
    let jumps: Vec<f64> = (steps.windows(3))
        .map(|x| x[1] - 0.5 * (x[0] + x[2]))
        .collect();
    let ((step_at, step), (jump_at, jump)) = (largest(&steps), largest(&jumps));
    println!(
        "\nmean {:.2}, spread {:.2}, largest step {step:.2} after point {}, largest jump {jump:.2} \
         after point {}; {} of {} converged",
        made.iter().sum::<f64>() / made.len() as f64,
        most - least,
        step_at + 1,
        jump_at + 2,
        made.len(),
        errors.len(),
    );
}
