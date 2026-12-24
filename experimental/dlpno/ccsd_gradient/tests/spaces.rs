//! `spaces`' adjoints against exact stencils on `common`'s seeded system
//! (#6201): every carry in its argument and in every overlap, and the step
//! from the overlaps' and Fock blocks' adjoints to the orbitals, `S̃` and
//! `F̃`. The bar is `common::BAR`, 1e-10, rounding over the step: each
//! function is a polynomial, of degree two at most in any one array.

mod common;

use common::{
    Arrays, PAIR_SIZES, PAIRS, STRONG, System, check, dot, max_abs, overlaps, random, randomized,
    rng, symmetric, with_overlaps,
};
use fb_dlpno_ccsd::pno_integrals::{Bases, Space};
use fb_dlpno_ccsd::r2_ring::gathered;
use fb_dlpno_ccsd_gradient::adjoint::SpacesAdjoint;
use fb_dlpno_ccsd_gradient::spaces::{
    OrbitalsAdjoint, carried_adjoint, gathered_adjoint, orbitals_adjoint, sandwiched_adjoint,
    singles_in_pair_adjoint, singles_in_single_adjoint,
};
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;

/// Every `(p, q)` with a stored overlap, both orders, and every `(p, p)`.
fn couples(bases: &Bases) -> Vec<(usize, usize)> {
    let stored = bases.pair_pair.keys();
    let both = stored.flat_map(|&(p, q)| [(p, q), (q, p)]);
    both.chain((0..bases.pairs.len()).map(|p| (p, p))).collect()
}

#[test]
fn the_system_has_the_cases_that_matter() {
    let system = System::new(6201);
    let bases = &system.equations.bases;
    assert_eq!(bases.pairs, PAIRS);
    // A missing pair, among the (k, l) of a strong pair's list.
    assert!(bases.find(0, 3).is_none());
    let both = |p: usize| [0, 3].iter().all(|k| bases.occ[p].contains(k));
    assert!((0..PAIRS.len()).any(|p| STRONG[p] && PAIRS[p][0] != PAIRS[p][1] && both(p)));
    // A ring term, p = ij with il, kl and jk, whose four overlaps are four:
    // ij = 01, k = 2, l = 0.
    let ring = [[0, 1], [0, 0], [0, 2], [1, 2]].map(|[i, j]| bases.find(i, j).unwrap().0);
    assert!(STRONG[ring[0]] && ring.iter().all(|&p| PAIR_SIZES[p] > 0));
    let weak = |empty: bool| (0..PAIRS.len()).any(|p| !STRONG[p] && (PAIR_SIZES[p] == 0) == empty);
    assert!(weak(true) && weak(false), "a weak pair of each kind");
    let sizes = |&(p, q): &(usize, usize)| (bases.pair[p].len(), bases.pair[q].len());
    let stored: Vec<_> = bases.pair_pair.keys().map(sizes).collect();
    assert!(
        stored.iter().any(|(n, m)| n > m && *m > 0),
        "a larger space first"
    );
    assert!(stored.iter().any(|(n, m)| n < m && *n > 0), "and a smaller");
    // The denominators a weak pair's amplitudes divide by are open.
    for (space, &[i, j]) in bases.pair.iter().zip(&PAIRS) {
        let n = space.len();
        let (e, _) = fb_dlpno_ccsd::linalg::eigh(&space.fock, n).unwrap();
        let f = &system.equations.fock_diagonal;
        assert!(e.iter().all(|e| 2.0 * e - f[i] - f[j] > 1.0));
    }
    // Every overlap comes back from what `with_overlaps` put in.
    let x = system.overlap_direction(&mut rng(1));
    assert_eq!(overlaps(&with_overlaps(&system.equations, &x)), x);
}

#[test]
fn carries_between_two_pairs() {
    let system = System::new(62010);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62011);
    let point = overlaps(eq);
    let (columns, mut worst) = (3, [0.0_f64; 2]);
    let size = |p: usize| bases.pair[p].len();
    for (p, q) in couples(bases) {
        if size(p) * size(q) == 0 {
            continue;
        }
        let x = random(rng, size(q) * columns, 0.5);
        let w = random(rng, size(p) * columns, 1.0);
        let mut out = SpacesAdjoint::zeros(bases);
        let x_bar = carried_adjoint(bases, p, q, &x, columns, &w, Some(&mut out));
        let alone = carried_adjoint(bases, p, q, &x, columns, &w, None);
        assert_eq!(x_bar, alone, "to the bit");
        let value = |b: &Bases, x: &Vec<f64>| dot(&w, &b.carried(p, q, x, columns));
        let v = random(rng, x.len(), 1.0);
        let label = format!("carried {p} {q}");
        worst[0] = worst[0].max(check(&label, &x, &v, &x_bar, |x| value(bases, x)));
        worst[0] = worst[0].max(overlap_check(&system, &label, &point, &out, p != q, |b| {
            value(b, &x)
        }));

        let x = random(rng, size(q).pow(2), 0.5);
        let w = random(rng, size(p).pow(2), 1.0);
        let mut out = SpacesAdjoint::zeros(bases);
        let x_bar = sandwiched_adjoint(bases, p, q, &x, &w, Some(&mut out));
        assert_eq!(x_bar, sandwiched_adjoint(bases, p, q, &x, &w, None));
        let value = |b: &Bases, x: &Vec<f64>| dot(&w, &b.sandwiched(p, q, x));
        let v = random(rng, x.len(), 1.0);
        let label = format!("sandwiched {p} {q}");
        worst[1] = worst[1].max(check(&label, &x, &v, &x_bar, |x| value(bases, x)));
        worst[1] = worst[1].max(overlap_check(&system, &label, &point, &out, p != q, |b| {
            value(b, &x)
        }));
    }
    println!("all: carried {:.1e}, sandwiched {:.1e}", worst[0], worst[1]);
}

/// [`check`] of the overlaps' adjoints, or that a space with itself has none.
fn overlap_check(
    system: &System,
    label: &str,
    point: &SpacesAdjoint,
    out: &SpacesAdjoint,
    any: bool,
    value: impl Fn(&Bases) -> f64,
) -> f64 {
    if !any {
        assert!(out.arrays().iter().all(|x| max_abs(x) == 0.0), "{label}");
        return 0.0;
    }
    let v = system.overlap_direction(&mut rng(label.len() as u64));
    let label = format!("{label}, S");
    check(&label, point, &v, out, |x| {
        value(&with_overlaps(&system.equations, x).bases)
    })
}

/// Every p, q, r with both overlaps, among them q = r, p = q and p = r.
#[test]
fn a_block_between_two_other_spaces() {
    let system = System::new(62012);
    let bases = &system.equations.bases;
    let rng = &mut rng(62013);
    let point = overlaps(&system.equations);
    let size = |p: usize| bases.pair[p].len();
    let mut worst = 0.0_f64;
    let list = couples(bases);
    for &(p, q) in &list {
        for &(_, r) in list.iter().filter(|c| c.0 == p) {
            if size(p) * size(q) * size(r) == 0 {
                continue;
            }
            let x = random(rng, size(q) * size(r), 0.5);
            let w = random(rng, size(p).pow(2), 1.0);
            let mut out = SpacesAdjoint::zeros(bases);
            let x_bar = gathered_adjoint(bases, p, q, &x, r, &w, Some(&mut out));
            assert_eq!(x_bar, gathered_adjoint(bases, p, q, &x, r, &w, None));
            let value = |b: &Bases, x: &Vec<f64>| dot(&w, &gathered(b, p, q, x, r));
            let v = random(rng, x.len(), 1.0);
            let label = format!("gathered {p} {q} {r}");
            worst = worst.max(check(&label, &x, &v, &x_bar, |x| value(bases, x)));
            let any = p != q || p != r;
            worst = worst.max(overlap_check(&system, &label, &point, &out, any, |b| {
                value(b, &x)
            }));
        }
    }
    println!("all: gathered {worst:.1e}");
}

/// An empty space gives empty blocks both ways, and no panic.
#[test]
fn a_space_with_no_orbital_carries_nothing() {
    let system = System::new(62014);
    let bases = &system.equations.bases;
    let empty = PAIR_SIZES.iter().position(|&n| n == 0).unwrap();
    let mut out = SpacesAdjoint::zeros(bases);
    let zero = out.clone();
    let n = PAIR_SIZES[0];
    let w = vec![1.0; n * n];
    assert!(sandwiched_adjoint(bases, 0, empty, &[], &w, Some(&mut out)).is_empty());
    assert_eq!(
        sandwiched_adjoint(bases, empty, 0, &w, &[], Some(&mut out)),
        vec![0.0; n * n]
    );
    assert!(gathered_adjoint(bases, 0, empty, &[], 1, &w, Some(&mut out)).is_empty());
    assert_eq!(out, zero);
}

#[test]
fn the_singles_in_every_space() {
    let system = System::new(62015);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62016);
    let (t1, point) = (&system.amplitudes.t1, overlaps(eq));
    let zeros: Vec<Vec<f64>> = t1.iter().map(|t| vec![0.0; t.len()]).collect();
    let mut worst = [0.0_f64; 2];
    for p in (0..PAIRS.len()).filter(|&p| PAIR_SIZES[p] > 0) {
        let w = randomized(rng, &bases.singles_in_pair(p, t1), 1.0);
        let (mut bar, mut out) = (zeros.clone(), SpacesAdjoint::zeros(bases));
        singles_in_pair_adjoint(bases, p, t1, &w, &mut bar, Some(&mut out));
        let mut alone = zeros.clone();
        singles_in_pair_adjoint(bases, p, t1, &w, &mut alone, None);
        assert_eq!(bar, alone, "to the bit");
        let value = |b: &Bases, t1: &[Vec<f64>]| dot(&w, &b.singles_in_pair(p, t1));
        let (label, v) = (format!("singles in pair {p}"), randomized(rng, t1, 1.0));
        worst[0] = worst[0].max(check(&label, t1, &v, &bar, |t| value(bases, t)));
        worst[0] = worst[0].max(overlap_check(&system, &label, &point, &out, true, |b| {
            value(b, t1)
        }));
    }
    for i in 0..bases.n_lmo {
        let w = randomized(rng, &eq.singles_in_single(i, t1), 1.0);
        let (mut bar, mut out) = (zeros.clone(), SpacesAdjoint::zeros(bases));
        singles_in_single_adjoint(eq, i, t1, &w, &mut bar, Some(&mut out));
        let mut alone = zeros.clone();
        singles_in_single_adjoint(eq, i, t1, &w, &mut alone, None);
        assert_eq!(bar, alone, "to the bit");
        let (label, v) = (format!("singles in LMO {i}'s"), randomized(rng, t1, 1.0));
        worst[1] = worst[1].max(check(&label, t1, &v, &bar, |t| {
            dot(&w, &eq.singles_in_single(i, t))
        }));
        let v = system.overlap_direction(rng);
        worst[1] = worst[1].max(check(&format!("{label}, S"), &point, &v, &out, |x| {
            dot(&w, &with_overlaps(eq, x).singles_in_single(i, t1))
        }));
    }
    println!(
        "all: in a pair {:.1e}, in an LMO's {:.1e}",
        worst[0], worst[1]
    );
}

/// A seeded weight on every overlap and Fock block, back to every `Q`, `S̃`
/// and `F̃`. The weights on the Fock blocks are not symmetric.
#[test]
fn from_the_overlaps_to_the_orbitals() {
    let system = System::new(62017);
    let (paos, bases) = (&system.paos, &system.equations.bases);
    let rng = &mut rng(62018);
    let w = randomized(rng, &SpacesAdjoint::zeros(bases), 1.0);
    let (mut bar, mut paos_bar) = (OrbitalsAdjoint::zeros(bases), PaosAdjoint::zeros(paos.nao));
    orbitals_adjoint(bases, paos, &w, &mut bar, &mut paos_bar);

    // The function in the orbitals of the pairs and of the LMOs, S̃ and F̃.
    let with = |spaces: &[Space], q: &[Vec<f64>]| -> Vec<Space> {
        let of = |(s, q): (&Space, &Vec<f64>)| Space {
            q: q.clone(),
            ..s.clone()
        };
        spaces.iter().zip(q).map(of).collect()
    };
    let value = |q: &[Vec<f64>], overlap: &[f64], fock: &[f64]| {
        let mut paos = paos.clone();
        (paos.overlap, paos.fock) = (overlap.to_vec(), fock.to_vec());
        let (pair, single) = q.split_at(PAIRS.len());
        let (pair, single) = (with(&bases.pair, pair), with(&bases.single, single));
        let x = overlaps(&system.integrals.equations(&paos, &pair, &single));
        let blocks = x.arrays().into_iter().zip(w.arrays());
        blocks.map(|(x, w)| dot(x, w)).sum::<f64>()
    };
    let spaces = bases.pair.iter().chain(&bases.single);
    let q: Vec<Vec<f64>> = spaces.map(|s| s.q.clone()).collect();
    let q_bar = [bar.pair.clone(), bar.single.clone()].concat();
    let v = randomized(rng, &q, 1.0);
    let of_q = check("Q", &q, &v, &q_bar, |q| value(q, &paos.overlap, &paos.fock));
    let v = symmetric(rng, paos.nao, 1.0);
    let of_s = check("S̃", &paos.overlap, &v, &paos_bar.overlap, |s| {
        value(&q, s, &paos.fock)
    });
    let of_f = check("F̃", &paos.fock, &v, &paos_bar.fock, |f| {
        value(&q, &paos.overlap, f)
    });
    println!("all: Q {of_q:.1e}, S̃ {of_s:.1e}, F̃ {of_f:.1e}");

    // Both PAO adjoints are symmetric, and a second call adds.
    let once = bar.clone();
    for x in [&paos_bar.overlap, &paos_bar.fock] {
        let mut skew = fb_dlpno_ccsd::linalg::transposed(x, (paos.nao, paos.nao));
        fb_dlpno_ccsd::linalg::add(&mut skew, -1.0, x);
        assert!(max_abs(&skew) <= 1e-13 * max_abs(x));
    }
    orbitals_adjoint(bases, paos, &w, &mut bar, &mut paos_bar);
    for (x, y) in bar.pair.iter().flatten().zip(once.pair.iter().flatten()) {
        assert!((x - 2.0 * y).abs() <= 1e-14 * (1.0 + y.abs()));
    }
}
