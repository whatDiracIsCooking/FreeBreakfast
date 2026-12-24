//! `residual`'s two passes against differences of `Equations::residual`
//! (#6221), at seeded random amplitudes and multipliers: nothing is solved.
//!
//! Along one direction in one input, the others fixed, `⟨λ, R⟩` is a
//! polynomial of degree four at most: `e^{−T1} H e^{T1}`'s in the singles,
//! two in the doubles and in the fitted blocks, one in `F_ij`, a space's
//! Fock block and the slabs, which all come in by F̃, and at most four
//! in each of the three kinds of overlap (the ring's quadratic part has four
//! between pairs, `driving` four carries of a single). So `common::central`
//! is exact and its error is rounding alone: some 1e-15 of `⟨λ, R⟩`, which
//! the step of 1/8 multiplies by ten and a derivative smaller than the value
//! by their ratio. The bar is the issue's, [`BAR`], relative to the
//! derivative itself.

mod common;

use std::time::Instant;

use common::{Arrays, STEP, System, central, dot, overlaps, random, rng, symmetric, with_overlaps};
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::residual::{Point, ResidualAdjoint, Set};
use fb_dlpno_mp2::{energy, molecules};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-9;
const AMPLITUDES: f64 = 0.05;

/// A molecule's own equations at `thresholds`, no coupling skipped.
fn equations(molecule: &str, mut thresholds: CcsdThresholds) -> Equations {
    thresholds.mp2.f_cut = 0.0;
    let orbitals = energy::orbitals(&molecules::load(molecule).unwrap()).unwrap();
    let pairs = classify(&orbitals, &thresholds).unwrap();
    let like = transform_vv(&orbitals, &pairs.domains);
    Equations::new(&orbitals, &pairs, &like, &thresholds).unwrap()
}

/// Seeded amplitudes, a diagonal pair's symmetric.
fn amplitudes(rng: &mut XorShiftRng, equations: &Equations, scale: f64) -> Amplitudes {
    let bases = &equations.bases;
    let singles = bases.single.iter().map(|s| random(rng, s.len(), scale));
    let t1 = singles.collect();
    let doubles = bases.pairs.iter().zip(&bases.pair).map(|([i, j], s)| {
        let n = s.len();
        if i == j {
            symmetric(rng, n, scale)
        } else {
            random(rng, n * n, scale)
        }
    });
    Amplitudes {
        t1,
        t2: doubles.collect(),
    }
}

/// Seeded multipliers: the residual's shape, a weak pair's empty.
fn multipliers(rng: &mut XorShiftRng, equations: &Equations) -> Amplitudes {
    let mut out = amplitudes(rng, equations, 1.0);
    for (x, _) in out.t2.iter_mut().zip(&equations.strong).filter(|x| !x.1) {
        x.clear();
    }
    out
}

fn dots<'a>(
    x: impl IntoIterator<Item = &'a Vec<f64>>,
    y: impl IntoIterator<Item = &'a Vec<f64>>,
) -> f64 {
    let (x, y): (Vec<_>, Vec<_>) = (x.into_iter().collect(), y.into_iter().collect());
    assert_eq!(x.len(), y.len());
    x.into_iter().zip(y).map(|(x, y)| dot(x, y)).sum()
}

fn move_by(x: &mut [Vec<f64>], h: f64, v: &[Vec<f64>]) {
    x.iter_mut().zip(v).for_each(|(x, v)| add(x, h, v));
}

/// One reverse pass, the undressed sets' adjoints kept, in the sets' order.
fn whole(point: &Point<'_>, lambda: &Amplitudes) -> (ResidualAdjoint, Vec<(Set, BlocksAdjoint)>) {
    let keep = |to: &mut Vec<_>, set, bar, _: &[f64]| to.push((set, bar));
    let (bar, sets) = point.adjoint(lambda, Vec::new, keep).unwrap();
    let mut sets: Vec<_> = sets.into_iter().flatten().collect();
    sets.sort_by_key(|x| x.0);
    (bar, sets)
}

/// Every input of the residual along its own direction. The largest relative
/// error is returned.
fn check_residual(label: &str, eq: &Equations, seed: u64) -> f64 {
    let rng = &mut rng(seed);
    let t = amplitudes(rng, eq, AMPLITUDES);
    let lambda = multipliers(rng, eq);
    let bases = &eq.bases;
    let value = |eq: &Equations, t: &Amplitudes| {
        let r = eq.residual(t);
        dots(&r.t1, &lambda.t1) + dots(&r.t2, &lambda.t2)
    };

    let start = Instant::now();
    value(eq, &t);
    let one = start.elapsed();
    let start = Instant::now();
    let point = Point::new(eq, &t);
    let parts = start.elapsed();
    let start = Instant::now();
    let alone = point.transpose(&lambda).unwrap();
    let transpose = start.elapsed();
    let start = Instant::now();
    let (bar, sets) = whole(&point, &lambda);
    println!(
        "{label}: residual {one:.2?}, the point {parts:.2?}, transpose {transpose:.2?}, \
         adjoint {:.2?}",
        start.elapsed()
    );

    // The iterations' path is the full one's.
    let (one, all) = (alone.arrays(), bar.amplitudes.arrays());
    for (x, y) in one.iter().zip(&all) {
        let largest = common::max_abs(y);
        assert!(
            x.iter()
                .zip(*y)
                .all(|(x, y)| (x - y).abs() <= 1e-13 * largest)
        );
    }
    // Every set once, and a rerun the same to the bit.
    let pairs = (0..eq.pairs.len()).map(Set::Pair);
    let every: Vec<Set> = pairs.chain((0..bases.n_lmo).map(Set::Single)).collect();
    assert!(sets.iter().map(|x| x.0).eq(every));
    assert_eq!(
        (&bar, &sets),
        (&whole(&point, &lambda).0, &whole(&point, &lambda).1)
    );

    let mut worst = 0.0_f64;
    let mut compare = |what: &str, analytic: f64, along: f64| {
        let error = (analytic - along).abs() / along.abs();
        println!("{label}, {what}: {analytic:.6e}, off by {error:.1e}");
        assert!(
            error <= BAR,
            "{label}, {what}: {analytic:e} against {along:e}"
        );
        worst = worst.max(error);
    };

    let v = amplitudes(rng, eq, AMPLITUDES);
    let along = central(STEP, |h| {
        let mut t = t.clone();
        move_by(&mut t.t1, h, &v.t1);
        value(eq, &t)
    });
    compare("t1", dots(&bar.amplitudes.t1, &v.t1), along);
    let strong: Vec<Vec<f64>> = scaled(&v.t2, &eq.strong, true);
    let weak: Vec<Vec<f64>> = scaled(&v.t2, &eq.strong, false);
    for (what, v) in [("t2, strong", strong), ("t2, weak", weak)] {
        if v.iter().flatten().all(|&x| x == 0.0) {
            continue;
        }
        let along = central(STEP, |h| {
            let mut t = t.clone();
            move_by(&mut t.t2, h, &v);
            value(eq, &t)
        });
        compare(what, dots(&bar.amplitudes.t2, &v), along);
    }

    // The blocks: every pair's together, then every second set's.
    let split = eq.pairs.len();
    for (what, range) in [("B, pairs", 0..split), ("B, singles", split..sets.len())] {
        let mut v = Vec::new();
        for (_, bar) in &sets[range.clone()] {
            v.push(
                bar.arrays()[..5]
                    .iter()
                    .map(|x| random(rng, x.len(), 0.05))
                    .collect::<Vec<_>>(),
            );
        }
        let bars = sets[range].iter().flat_map(|x| x.1.arrays()[..5].to_vec());
        let analytic = bars.zip(v.iter().flatten()).map(|(x, v)| dot(x, v)).sum();
        let along = central(STEP, |h| {
            let mut eq = eq.clone();
            let to = if what == "B, pairs" {
                &mut eq.pairs
            } else {
                &mut eq.singles
            };
            for ((blocks, _), v) in to.iter_mut().zip(&v) {
                for (x, v) in blocks.arrays_mut().into_iter().zip(v) {
                    add(x, h, v);
                }
            }
            value(&eq, &t)
        });
        compare(what, analytic, along);
    }

    // F_ij in every set's F_ke.
    let n_lmo = bases.n_lmo;
    let v = random(rng, n_lmo * n_lmo, 0.05);
    let along = central(STEP, |h| {
        let mut eq = eq.clone();
        for (blocks, fock) in eq.pairs.iter_mut().chain(&mut eq.singles) {
            let ends = fock.oo.chunks_exact_mut(blocks.occ.len());
            for (&e, x) in blocks.pair.iter().zip(ends) {
                for (&k, x) in blocks.occ.iter().zip(x) {
                    *x += h * v[k + n_lmo * e];
                }
            }
        }
        value(&eq, &t)
    });
    compare("F_ij", dot(&bar.lmo_fock, &v), along);

    // The slabs of the Coulomb vector.
    let v: Vec<Vec<f64>> = bar
        .slabs
        .iter()
        .map(|x| random(rng, x.len(), 0.05))
        .collect();
    let along = central(STEP, |h| {
        let mut eq = eq.clone();
        for (slab, v) in eq.slabs.iter_mut().zip(&v) {
            add(&mut slab.values, h, v);
        }
        value(&eq, &t)
    });
    compare("slabs", dots(&bar.slabs, &v), along);

    // The three kinds of overlap and the two of Fock block, each alone.
    let mut all = SpacesAdjoint::zeros(bases);
    for x in all.arrays_mut() {
        x.fill_with(|| random(rng, 1, 0.05)[0]);
    }
    for f in all.pair_fock.iter_mut().chain(&mut all.single_fock) {
        *f = symmetric(rng, f.len().isqrt(), 0.05);
    }
    let at = overlaps(eq);
    type Kind = fn(&mut SpacesAdjoint) -> Vec<&mut Vec<f64>>;
    let kinds: [(&str, Kind); 5] = [
        ("S, pair to pair", |x| x.pair_pair.values_mut().collect()),
        ("S, single to pair", |x| {
            x.single_pair.values_mut().collect()
        }),
        ("S, single to single", |x| {
            x.single_single.values_mut().collect()
        }),
        ("f, pairs", |x| x.pair_fock.iter_mut().collect()),
        ("f, singles", |x| x.single_fock.iter_mut().collect()),
    ];
    for (what, kind) in kinds {
        let mut v = SpacesAdjoint::zeros(bases);
        for (x, y) in kind(&mut v).into_iter().zip(kind(&mut all)) {
            x.clone_from(y);
        }
        let sum = |x: &SpacesAdjoint| -> f64 {
            let both = x.arrays().into_iter().zip(v.arrays());
            both.map(|(x, v)| dot(x, v)).sum()
        };
        let along = central(STEP, |h| {
            let mut x = at.clone();
            for (x, v) in x.arrays_mut().into_iter().zip(v.arrays()) {
                add(x, h, v);
            }
            value(&with_overlaps(eq, &x), &t)
        });
        compare(what, sum(&bar.spaces), along);
    }
    println!("all: {label} {worst:.1e}");
    worst
}

/// The doubles of the strong pairs, or of the weak ones, zeros for the rest.
fn scaled(x: &[Vec<f64>], strong: &[bool], which: bool) -> Vec<Vec<f64>> {
    let keep = |(x, &s): (&Vec<f64>, &bool)| {
        if s == which {
            x.clone()
        } else {
            vec![0.0; x.len()]
        }
    };
    x.iter().zip(strong).map(keep).collect()
}

/// `common`'s system: a pair missing, a weak pair of no orbital.
#[test]
fn a_seeded_system() {
    check_residual("seeded", &System::new(6221).equations, 62210);
}

/// Every pair strong, every space complete.
#[test]
fn water_at_zero_thresholds() {
    let eq = equations("h2o", CcsdThresholds::zero());
    assert!(eq.strong.iter().all(|&s| s));
    check_residual("h2o", &eq, 62211);
}

/// Strong and weak pairs mixed, truncated spaces.
#[test]
fn the_water_dimer_with_weak_pairs() {
    let eq = equations("h2o_dimer", CcsdThresholds::with_pairs(1e-3));
    let weak = eq.strong.iter().filter(|&&s| !s).count();
    assert!(weak > 0 && weak < eq.strong.len());
    check_residual("h2o_dimer", &eq, 62212);
}

/// A skipped coupling has no adjoint here.
#[test]
fn a_coupling_cutoff_is_refused() {
    let mut system = System::new(62213);
    system.equations.f_cut = 1e-5;
    let lambda = multipliers(&mut rng(62214), &system.equations);
    let point = Point::new(&system.equations, &system.amplitudes);
    assert!(point.transpose(&lambda).is_err());
}
