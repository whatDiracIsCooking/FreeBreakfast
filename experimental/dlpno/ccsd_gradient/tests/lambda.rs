//! `lambda`'s multipliers at converged amplitudes (#6223), h2o_dimer at zero
//! thresholds, at the defaults and at `t_cut_pairs` = 1e-3.
//!
//! - **What they are for**: an input moved, `E_CCSD` at the re-solved
//!   amplitudes has the derivative `∂E + ⟨λ, ∂R⟩` at fixed ones. The inputs
//!   are every set's undressed blocks, `F_ij`, and a weak pair's exchange
//!   block through its semicanonical amplitudes.
//! - **What they solve**: `⟨λ, b⟩ = −⟨∂E/∂t, x⟩`, `J x = b`, x the change of
//!   the amplitudes with b as the residual's source.
//!
//! Both are four-point differences at [`STEP`]. A solve to a residual r,
//! 1e-12 or for the smaller derivatives 1e-13,
//! leaves `⟨λ, r⟩` in the energy, so four of them leave at most
//! `1.5 |λ| |r| / h` in a derivative; that this is under the bar is asserted
//! of each one. The truncation is `64 (h |v| / Δ)⁴` for a move of a
//! denominator `Δ` by `2 h |v|`, Δ twice the smallest gap of 0.5 hartree:
//! 2.5e-9 at `|v|` = 1. The bars are the issue's, 1e-8 and 1e-7 relative.

mod common;

use std::cell::RefCell;

use common::{Arrays, central, dot, random, rng, symmetric};
use fb_dlpno_ccsd::energy::{Amplitudes, DIIS, Equations, Solver, converge};
use fb_dlpno_ccsd::linalg::{add, transposed};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::energy::pair_energy_adjoint;
use fb_dlpno_ccsd_gradient::lambda::{MAX_ITERATIONS, Multipliers, energy_adjoint, solve};
use fb_dlpno_ccsd_gradient::residual::{Point, Set};
use fb_dlpno_mp2::residual::extrapolate;
use fb_dlpno_mp2::{energy, molecules};

const BAR: f64 = 1e-8;
const SOURCE_BAR: f64 = 1e-7;
const STEP: f64 = 2.5e-3;

/// Every amplitude, to a residual norm of `residual`; the multipliers too.
fn solver(residual: f64) -> Solver {
    Solver {
        residual,
        energy: 1e-12,
        max_iterations: MAX_ITERATIONS,
    }
}

/// h2o_dimer's equations with no coupling skipped, solved.
struct State {
    eq: Equations,
    t: Amplitudes,
    multipliers: Multipliers,
    residual: f64,
}

impl State {
    fn new(mut thresholds: CcsdThresholds, residual: f64) -> State {
        thresholds.mp2.f_cut = 0.0;
        let orbitals = energy::orbitals(&molecules::load("h2o_dimer").unwrap()).unwrap();
        let made = converge(&orbitals, &thresholds).unwrap();
        let eq = made.equations;
        let t = eq.solve(made.amplitudes, &solver(residual)).unwrap();
        let t = t.amplitudes;
        let multipliers = solve(&eq, &t, residual, MAX_ITERATIONS).unwrap();
        State {
            eq,
            t,
            multipliers,
            residual,
        }
    }

    /// `dE_CCSD` along `moved`, the equations at h and what h does to the
    /// weak pairs' amplitudes. A solve starts from the polynomial through the
    /// converged amplitudes and the solves before it.
    fn along(&self, moved: impl Fn(f64) -> (Equations, Vec<Vec<f64>>)) -> f64 {
        let solved = RefCell::new(vec![(0.0, self.t.clone())]);
        central(STEP, |h| {
            let (eq, weak) = moved(h);
            let mut start = through(&solved.borrow(), h);
            let weak = weak.into_iter().enumerate();
            for (p, t) in weak.filter(|x| !eq.strong[x.0]) {
                start.t2[p] = t;
            }
            let t = eq.solve(start, &solver(self.residual)).unwrap().amplitudes;
            let energy = eq.energy(&t);
            solved.borrow_mut().push((h, t));
            energy
        })
    }
}

/// The polynomial through `points`, at `h`.
fn through(points: &[(f64, Amplitudes)], h: f64) -> Amplitudes {
    let mut out = points[0].1.clone();
    for x in out.t1.iter_mut().chain(&mut out.t2) {
        x.fill(0.0);
    }
    for (at, t) in points {
        let others = points.iter().map(|x| x.0).filter(|x| x != at);
        let weight: f64 = others.map(|x| (h - x) / (at - x)).product();
        for (x, t) in out.t1.iter_mut().zip(&t.t1) {
            add(x, weight, t);
        }
        for (x, t) in out.t2.iter_mut().zip(&t.t2) {
            add(x, weight, t);
        }
    }
    out
}

/// `analytic` against the difference `along`, whose solves' own error is
/// first shown to be under `bar`.
fn compare(state: &State, label: &str, analytic: f64, along: f64, bar: f64) {
    let lambda = &state.multipliers.lambda;
    let square = lambda.t1.iter().chain(&lambda.t2).flatten();
    let norm = square.map(|x| x * x).sum::<f64>().sqrt();
    let solves = 1.5 * norm * state.residual / STEP / along.abs();
    assert!(solves <= bar, "{label}: the solves leave {solves:e}");
    let error = (analytic - along).abs() / along.abs();
    println!("{label}: {analytic:.6e}, off by {error:.1e}, the solves' at most {solves:.1e}");
    assert!(error <= bar, "{label}: {analytic:e} against {along:e}");
}

/// The re-solved energy along the blocks, `F_ij` and the weak pairs' K.
fn check_energy(label: &str, state: &State, seed: u64) {
    let (eq, rng) = (&state.eq, &mut rng(seed));
    let bases = &eq.bases;
    let found = &state.multipliers;
    println!(
        "{label}: {} updates to {:.1e}",
        found.iterations, found.residual
    );

    // Λ_ii is symmetric, which no derivative below would show: t_ii is.
    for (p, x) in found.lambda.t2.iter().enumerate() {
        if bases.pairs[p][0] == bases.pairs[p][1] {
            let n = bases.pair[p].len();
            let turned = transposed(x, (n, n));
            let mut error = x.iter().zip(&turned).map(|(x, y)| (x - y).abs());
            assert!(error.all(|e| e <= 1e-14), "{label}: pair {p}");
        }
    }

    // ∂E + ⟨λ, ∂R⟩ in every set's blocks and F_ij.
    let point = Point::new(eq, &state.t);
    let keep = |to: &mut Vec<(Set, BlocksAdjoint)>, set, bar, _: &[f64]| to.push((set, bar));
    let (bar, sets) = point.adjoint(&found.lambda, Vec::new, keep).unwrap();
    let mut sets: Vec<_> = sets.into_iter().flatten().collect();
    sets.sort_by_key(|x| x.0);
    let mut unread = (AmplitudesAdjoint::zeros(bases), SpacesAdjoint::zeros(bases));
    for (p, (_, bar)) in sets[..eq.pairs.len()].iter_mut().enumerate() {
        let out = Some((bar, &mut unread.1));
        pair_energy_adjoint(eq, p, &state.t, &mut unread.0, out);
    }

    // Each element by up to its own size, one way, for a derivative of the
    // energy's own. A diagonal pair's two ends are copies of one, and stay
    // so: its t_ii is not symmetric otherwise.
    let every = eq.pairs.iter().chain(&eq.singles);
    let v: Vec<Vec<Vec<f64>>> = every
        .map(|(blocks, _)| {
            let mut v: Vec<Vec<f64>> = Vec::new();
            for x in blocks.arrays() {
                let u = random(rng, x.len(), 0.5);
                v.push(x.iter().zip(u).map(|(x, u)| x * (0.5 + u)).collect());
            }
            if blocks.pair[0] == blocks.pair[1] {
                for ends in [1, 2, 4] {
                    let half = v[ends].len() / 2;
                    v[ends].copy_within(..half, half);
                }
            }
            v
        })
        .collect();
    let bars = sets.iter().flat_map(|x| x.1.arrays()[..5].to_vec());
    let analytic = bars.zip(v.iter().flatten()).map(|(x, v)| dot(x, v)).sum();
    let along = state.along(|h| {
        let mut eq = eq.clone();
        for ((blocks, _), v) in eq.pairs.iter_mut().chain(&mut eq.singles).zip(&v) {
            for (x, v) in blocks.arrays_mut().into_iter().zip(v) {
                add(x, h, v);
            }
        }
        for (p, k) in eq
            .exchange
            .iter_mut()
            .enumerate()
            .filter(|x| eq.strong[x.0])
        {
            *k = eq.pairs[p].0.exchange();
        }
        (eq, state.t.t2.clone())
    });
    compare(state, &format!("{label}, B"), analytic, along, BAR);

    let n_lmo = bases.n_lmo;
    let mut v = symmetric(rng, n_lmo, 0.05);
    v.iter_mut().step_by(n_lmo + 1).for_each(|x| *x += 0.5);
    let along = state.along(|h| {
        let mut eq = eq.clone();
        for (blocks, fock) in eq.pairs.iter_mut().chain(&mut eq.singles) {
            let ends = fock.oo.chunks_exact_mut(blocks.occ.len());
            for (&e, x) in blocks.pair.iter().zip(ends) {
                for (&k, x) in blocks.occ.iter().zip(x) {
                    *x += h * v[k + n_lmo * e];
                }
            }
        }
        (eq, state.t.t2.clone())
    });
    compare(
        state,
        &format!("{label}, F_ij"),
        dot(&bar.lmo_fock, &v),
        along,
        BAR,
    );

    // t_w = −k / Δ along a move of k, in every weak pair at once.
    assert!((0..eq.strong.len()).all(|p| eq.strong[p] == found.weak[p].is_none()));
    let mut analytic = 0.0;
    let mut moves = vec![Vec::new(); eq.strong.len()];
    for (p, weak) in found.weak.iter().enumerate() {
        let Some(weak) = weak else { continue };
        let n = bases.pair[p].len();
        let v = random(rng, n * n, 1.0);
        analytic += dot(&weak.exchange, &v);
        let shift: f64 = bases.pairs[p].iter().map(|&i| eq.fock_diagonal[i]).sum();
        let e = |a: usize| bases.pair[p].fock[a + n * a];
        let delta = |(at, v): (usize, &f64)| -v / (e(at % n) + e(at / n) - shift);
        moves[p] = v.iter().enumerate().map(delta).collect();
    }
    if moves.iter().any(|x| !x.is_empty()) {
        let along = state.along(|h| {
            let mut t = state.t.t2.clone();
            for (t, v) in t.iter_mut().zip(&moves).filter(|x| !x.1.is_empty()) {
                add(t, h, v);
            }
            (eq.clone(), t)
        });
        compare(
            state,
            &format!("{label}, a weak pair's K"),
            analytic,
            along,
            SOURCE_BAR,
        );
    }
}

#[test]
fn at_zero_thresholds() {
    let state = State::new(CcsdThresholds::zero(), 1e-12);
    assert!(state.eq.strong.iter().all(|&s| s));
    check_energy("zero", &state, 6223);
}

#[test]
fn at_the_defaults() {
    let state = State::new(CcsdThresholds::default(), 1e-13);
    check_energy("defaults", &state, 62231);
    check_source(&state, 62232);
}

#[test]
fn with_more_weak_pairs() {
    let state = State::new(CcsdThresholds::with_pairs(1e-3), 1e-13);
    assert!(state.eq.strong.iter().any(|&s| !s));
    check_energy("1e-3", &state, 62233);
}

/// `⟨λ, b⟩` against the change of the amplitudes with b as a source.
fn check_source(state: &State, seed: u64) {
    let (eq, rng) = (&state.eq, &mut rng(seed));
    let mut b = state.multipliers.lambda.clone();
    for x in &mut b.t1 {
        *x = random(rng, x.len(), 0.05);
    }
    for (x, [i, j]) in b.t2.iter_mut().zip(&eq.bases.pairs) {
        *x = if i == j {
            symmetric(rng, x.len().isqrt(), 0.05)
        } else {
            random(rng, x.len(), 0.05)
        };
    }
    let of = |x: &Amplitudes, y: &[&Vec<f64>]| -> f64 {
        let x = x.t1.iter().chain(&x.t2);
        let both = x.zip(y).filter(|(x, _)| !x.is_empty());
        both.map(|(x, y)| dot(x, y)).sum()
    };
    let source = energy_adjoint(eq, &state.t);
    let source: Vec<_> = source.t1.iter().chain(&source.t2).collect();
    // ⟨∂E/∂t, x⟩, x = dt/dh; a weak pair's ∂E/∂t is zero.
    let along = central(STEP, |h| {
        let t = with_source(state, &b, h);
        of(&t, &source)
    });
    let analytic = of(
        &state.multipliers.lambda,
        &b.t1.iter().chain(&b.t2).collect::<Vec<_>>(),
    );
    compare(state, "a source", analytic, -along, SOURCE_BAR);
}

/// The amplitudes of `R(t) = h b`, by `Equations::solve`'s iteration.
fn with_source(state: &State, b: &Amplitudes, h: f64) -> Amplitudes {
    let (eq, mut t) = (&state.eq, state.t.clone());
    let mut history = Vec::new();
    for _ in 0..MAX_ITERATIONS {
        let mut r = eq.residual(&t);
        let both = r.t1.iter_mut().chain(&mut r.t2);
        for (r, b) in both.zip(b.t1.iter().chain(&b.t2)) {
            add(r, -h, b);
        }
        let square = r.t1.iter().chain(&r.t2).flatten().map(|x| x * x);
        if square.sum::<f64>().sqrt() <= state.residual {
            return t;
        }
        let next = eq.updated(&t, &r);
        let blocks = |x: Amplitudes| x.t1.into_iter().chain(x.t2).collect::<Vec<_>>();
        history.push((blocks(next), blocks(r)));
        if history.len() > DIIS {
            history.remove(0);
        }
        let mut new = extrapolate(&mut history);
        t.t2 = new.split_off(eq.bases.n_lmo);
        t.t1 = new;
    }
    panic!("no amplitudes with a source of {h}");
}

/// An unconverged solve is an error that says where it stopped.
#[test]
fn too_few_updates_are_an_error() {
    let system = common::System::new(62234);
    let eq = &system.equations;
    let error = solve(eq, &system.amplitudes, 1e-12, 2).unwrap_err();
    assert!(error.to_string().contains("after 2 updates"), "{error}");
}
