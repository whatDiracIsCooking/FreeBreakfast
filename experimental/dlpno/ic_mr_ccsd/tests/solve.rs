//! The solve (#6326):
//!
//! - **in complete spaces**, every LMO in the region, `h2o_sym` at the
//!   CASSCF's CI vector and relaxed, `h2o_str` and `ethylene_90` relaxed: the
//!   energy and the kept functions are `reference/dense.py`'s;
//! - **without active orbitals** it is one macro-iteration, and
//!   `fb_dlpno_ccsd`'s energy;
//! - **at the defaults** on `butene` it converges with every LMO in the
//!   region and with some left out;
//! - one that has not converged says so, and one that diverges is an error.

use fb_dlpno_ccsd::energy::{Equations, converge};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ic_mr_ccsd::basis::Metric;
use fb_dlpno_ic_mr_ccsd::effective::Corrections;
use fb_dlpno_ic_mr_ccsd::first_order::FirstOrder;
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, dense, load};
use fb_dlpno_ic_mr_ccsd::plan::{Class, Plan, committed};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::{Region, Regions};
use fb_dlpno_ic_mr_ccsd::solve::{Problem, Solution, Solver};
use fb_dlpno_ic_mr_ccsd::spaces::Spaces;
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;

/// The energy against the dense one, hartree.
const DENSE_BAR: f64 = 1e-8;
/// The energy against `H_eff`'s root, hartree.
const ROOT_BAR: f64 = 1e-9;
/// The energy against `fb_dlpno_ccsd`'s, hartree.
const CLOSED_BAR: f64 = 1e-9;

struct Case {
    golden: Reference,
    casscf: Casscf,
    plan: Plan,
    pairs: Pairs,
    first: FirstOrder,
    spaces: Spaces,
    equations: Equations,
    region: Option<Region>,
    thresholds: MrThresholds,
}

impl Case {
    fn new(name: &str, thresholds: MrThresholds) -> Case {
        let golden = load(name).unwrap();
        let casscf = Casscf::new(&golden).unwrap();
        let plan = committed().unwrap();
        let basis = Metric::new(&plan, &casscf.space)
            .basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)
            .unwrap();
        let ccsd = &thresholds.ccsd;
        let regions = Regions::new(&casscf, &golden.molecule.molecule, &ccsd.mp2).unwrap();
        let first = FirstOrder::new(&plan, &regions, &basis, &thresholds).unwrap();
        let region = (golden.n_active > 0).then(|| regions.region(&first.region).unwrap());
        let orbitals = &casscf.orbitals;
        let pairs = classify(orbitals, ccsd).unwrap();
        let spaces = Spaces::new(orbitals, &pairs, &basis, &first, ccsd).unwrap();
        let like = transform_vv(orbitals, &pairs.domains);
        let equations = spaces.equations(orbitals, &pairs, &like, ccsd).unwrap();
        Case {
            golden,
            casscf,
            plan,
            pairs,
            first,
            spaces,
            equations,
            region,
            thresholds,
        }
    }

    fn problem(&self) -> Problem<'_> {
        Problem::new(
            &self.plan,
            &self.casscf,
            &self.equations,
            &self.spaces,
            self.region.as_ref(),
            self.thresholds.eta,
        )
        .unwrap()
    }

    /// The solve from the first-order amplitudes and the reference's CI
    /// vector, printed.
    fn solved(&self, problem: &Problem<'_>, relax: bool) -> Solution {
        let solver = Solver {
            relax,
            ..Solver::default()
        };
        let start = problem.start(&self.pairs);
        let clock = std::time::Instant::now();
        let made = problem.solve(start, &self.casscf.ci, &solver).unwrap();
        println!(
            "{}, relax {relax}: {} updates, {:.1?}, residual {:.1e}, E {:.12}",
            self.golden.molecule.name,
            made.iterations,
            clock.elapsed(),
            made.residual,
            uncorrected(&made)
        );
        for m in &made.macros {
            println!(
                "  E {:.12}, root {:+.1e}, step {:.1e}, {:2} updates to {:.1e}",
                m.energy,
                m.eigenvalue - m.energy,
                m.step,
                m.iterations,
                m.residual
            );
        }
        assert!(made.converged);
        made
    }
}

fn uncorrected(made: &Solution) -> f64 {
    let energy = made.hamiltonian.energy(&made.ci, Corrections::default());
    energy.uncorrected()
}

/// The dense method's energy and its counts, `key` `fixed` or `relaxed`.
fn compare(name: &str, problem: &Problem<'_>, made: &Solution, key: &str) {
    let golden = &dense(name).unwrap()[key];
    let kept = problem.kept(&made.basis);
    for class in Class::ALL {
        let count = kept.get(&class).map_or(0, |x| x.count);
        let want = golden["kept"][class.name()].as_u64().unwrap();
        assert_eq!(count as u64, want, "{name}, {key}: {class:?} kept");
    }
    let off = uncorrected(made) - golden["energy"].as_f64().unwrap();
    println!("{name}, {key}: {off:.1e} hartree off the dense energy");
    assert!(off.abs() < DENSE_BAR, "{name}, {key}: {off:e}");
    let overlap: f64 = (made.ci.iter().zip(&load(name).unwrap().ci))
        .map(|(x, y)| x * y)
        .sum();
    let off = overlap - golden["overlap"].as_f64().unwrap();
    assert!(off.abs() < 1e-8, "{name}, {key}: ⟨c|c⁰⟩ {off:e}");
    if let Some(last) = made.macros.last() {
        let off = last.eigenvalue - uncorrected(made);
        assert!(off.abs() < ROOT_BAR, "{name}: the root {off:e}");
    }
}

#[test]
fn in_complete_spaces_it_is_the_dense_solve() {
    for (name, fixed) in [("h2o_sym", true), ("h2o_str", false)] {
        let case = Case::new(name, MrThresholds::zero());
        let problem = case.problem();
        if fixed {
            compare(name, &problem, &case.solved(&problem, false), "fixed");
        }
        compare(name, &problem, &case.solved(&problem, true), "relaxed");
    }
}

/// Two active electrons that one configuration holds by symmetry: no `Sr` or
/// `Si` is kept, and c has nothing to relax.
#[test]
fn a_degenerate_active_space_is_the_dense_solve() {
    let case = Case::new("ethylene_90", MrThresholds::zero());
    let problem = case.problem();
    let made = case.solved(&problem, true);
    compare("ethylene_90", &problem, &made, "relaxed");
}

#[test]
fn without_active_orbitals_it_is_ccsd() {
    let thresholds = MrThresholds::zero();
    let case = Case::new("h2o_cas00", thresholds);
    let problem = case.problem();
    let made = case.solved(&problem, true);
    assert_eq!(made.macros.len(), 1);
    compare("h2o_cas00", &problem, &made, "relaxed");
    let ccsd = converge(&case.casscf.orbitals, &thresholds.ccsd).unwrap();
    let off = uncorrected(&made) - case.casscf.energy - ccsd.energy.e_strong;
    println!("h2o_cas00: {off:.1e} hartree off ccsd's");
    assert!(off.abs() < CLOSED_BAR, "{off:e}");
}

#[test]
fn at_the_defaults_it_converges() {
    for t_cut_active in [1e-4, 1e-3] {
        let thresholds = MrThresholds {
            t_cut_active,
            ..MrThresholds::default()
        };
        let case = Case::new("butene", thresholds);
        let inside = case.first.region.len();
        println!("butene: {inside} of {} LMOs in", case.golden.n_core);
        assert_eq!(inside == case.golden.n_core, t_cut_active == 1e-4);
        let problem = case.problem();
        case.solved(&problem, false);
        let made = case.solved(&problem, true);
        let doubles = &made.amplitudes.closed.t2;
        for (p, strong) in case.pairs.strong.iter().enumerate() {
            if !strong {
                let start = case.pairs.amplitudes(&case.casscf.orbitals, p);
                assert_eq!(doubles[p], start, "weak pair {p}");
            }
        }
    }
}

#[test]
fn a_solve_that_fails_says_so() {
    let case = Case::new("h2o_sym", MrThresholds::zero());
    let problem = case.problem();
    let start = problem.start(&case.pairs);
    for relax in [false, true] {
        let short = Solver {
            relax,
            max_iterations: 2,
            max_macro: 1,
            ..Solver::default()
        };
        let made = problem.solve(start.clone(), &case.casscf.ci, &short);
        let made = made.unwrap();
        assert!(!made.converged);
        assert!(made.residual > short.residual);
    }
    let mut broken = start;
    broken.active[0][0][0] = f64::NAN;
    let made = problem.solve(broken, &case.casscf.ci, &Solver::default());
    assert!(made.is_err());
}
