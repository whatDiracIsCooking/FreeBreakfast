//! `spaces`' tangents against exact stencils on `common`'s seeded system
//! (#6576): every carry forwards and backwards, and the two steps between
//! the orbitals and the overlaps, in each input alone and in all at once.
//!
//! The functions are polynomials. Moving everything at once along v, one is
//! of degree four at most here; [`stencil`]'s eight points differentiate
//! degree eight exactly at any step, so what is left is rounding over the
//! step, 1/8: `common::BAR`, 1e-10 of the derivative's largest element.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use common::{
    Arrays, BAR, PAIR_SIZES, PAIRS, STEP, System, max_abs, overlaps, random, randomized, rng,
    symmetric, with_overlaps,
};
use fb_dlpno_ccsd::linalg::{add, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, Space};
use fb_dlpno_ccsd::r2_ring::gathered;
use fb_dlpno_ccsd_gradient::adjoint::SpacesAdjoint;
use fb_dlpno_ccsd_gradient::spaces::{
    OrbitalsAdjoint, carried_adjoint, gathered_adjoint, orbitals_adjoint, sandwiched_adjoint,
    singles_in_pair_adjoint, singles_in_single_adjoint,
};
use fb_dlpno_ccsd_hessian::spaces::{
    Moving, MovingBases, orbitals_adjoint_tangent, overlaps_tangent,
};
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;

/// The eight-point central difference of `value` at 0 in steps of
/// [`STEP`], exact but for rounding for a polynomial of degree eight.
fn stencil(value: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let mut out = vec![0.0; value(0.0).len()];
    for (steps, weight) in [
        (1.0, 0.8),
        (2.0, -0.2),
        (3.0, 4.0 / 105.0),
        (4.0, -1.0 / 280.0),
    ] {
        for sign in [1.0, -1.0] {
            add(&mut out, sign * weight / STEP, &value(sign * steps * STEP));
        }
    }
    out
}

/// The largest error of `tangent` over the largest element of the
/// difference, within [`BAR`].
fn held(label: &str, tangent: &[f64], difference: &[f64]) -> f64 {
    let mut error = difference.to_vec();
    add(&mut error, -1.0, tangent);
    let (error, size) = (max_abs(&error), max_abs(difference));
    if error == 0.0 {
        return 0.0;
    }
    let error = error / size;
    assert!(error <= BAR, "{label}: off by {error:e} of {size:e}");
    error
}

/// `x + h v`, array by array.
fn moved<X: Arrays + Clone>(x: &X, h: f64, v: &X) -> X {
    let mut out = x.clone();
    for (x, v) in out.arrays_mut().into_iter().zip(v.arrays()) {
        add(x, h, v);
    }
    out
}

fn flat(x: &impl Arrays) -> Vec<f64> {
    x.arrays().concat()
}

/// Each of `N` inputs alone, then all.
fn masks<const N: usize>() -> Vec<[bool; N]> {
    let mut out: Vec<[bool; N]> = (0..N).map(|at| std::array::from_fn(|x| x == at)).collect();
    out.push([true; N]);
    out
}

/// Every `(p, q)` with a stored overlap, both orders, and every `(p, p)`.
fn couples(bases: &Bases) -> Vec<(usize, usize)> {
    let stored = bases.pair_pair.keys();
    let both = stored.flat_map(|&(p, q)| [(p, q), (q, p)]);
    both.chain((0..bases.pairs.len()).map(|p| (p, p))).collect()
}

/// The overlaps, x and ȳ, and a direction in each, those of `on` moving.
struct Path<'a> {
    system: &'a System,
    point: SpacesAdjoint,
    s_v: SpacesAdjoint,
    x: [Vec<f64>; 2],
    y_bar: [Vec<f64>; 2],
    on: [bool; 3],
}

impl Path<'_> {
    /// The three inputs at h.
    fn at(&self, h: f64) -> (Bases, Vec<f64>, Vec<f64>) {
        let [s, x, y] = self.on.map(|on| if on { h } else { 0.0 });
        let spaces = moved(&self.point, s, &self.s_v);
        (
            with_overlaps(&self.system.equations, &spaces).bases,
            moved(&self.x[0], x, &self.x[1]),
            moved(&self.y_bar[0], y, &self.y_bar[1]),
        )
    }

    fn moving(&self) -> (MovingBases<'_>, Moving, Moving) {
        let [s, x, y] = self.on;
        let bases = MovingBases {
            bases: &self.system.equations.bases,
            spaces_v: s.then_some(&self.s_v),
        };
        let of = |[x, v]: &[Vec<f64>; 2], on: bool| Moving::new(x, on.then_some(v));
        (bases, of(&self.x, x), of(&self.y_bar, y))
    }
}

/// The derivative, or the zeros it stands for.
fn derivative(x: &Moving) -> Vec<f64> {
    x.v.clone().unwrap_or_else(|| vec![0.0; x.x.len()])
}

#[test]
fn carries_between_pairs() {
    let system = System::new(6576);
    let bases = &system.equations.bases;
    let rng = &mut rng(65760);
    let size = |p: usize| bases.pair[p].len();
    let columns = 3;
    let mut worst = [[0.0_f64; 2]; 3];
    let list = couples(bases);
    // What is carried: x by columns, a square, and a block between two.
    let mut cases: Vec<(usize, [usize; 3])> = Vec::new();
    for &(p, q) in &list {
        cases.extend([(0, [p, q, q]), (1, [p, q, q])]);
        let others = list.iter().filter(|c| c.0 == p);
        cases.extend(others.map(|&(_, r)| (2, [p, q, r])));
    }
    let any = |c: &&(usize, [usize; 3])| c.1.iter().all(|&p| size(p) > 0);
    for (kind, [p, q, r]) in cases.iter().filter(any) {
        let (kind, p, q, r) = (*kind, *p, *q, *r);
        let (x_len, y_len) = match kind {
            0 => (size(q) * columns, size(p) * columns),
            _ => (size(q) * size(r), size(p).pow(2)),
        };
        let mut path = Path {
            system: &system,
            point: overlaps(&system.equations),
            s_v: system.overlap_direction(rng),
            x: [0.5, 1.0].map(|scale| random(rng, x_len, scale)),
            y_bar: [0.5, 1.0].map(|scale| random(rng, y_len, scale)),
            on: [true; 3],
        };
        for on in masks::<3>() {
            path.on = on;
            let label = format!(
                "{} {p} {q} {r}, moving {on:?}",
                ["carried", "sandwiched", "gathered"][kind]
            );
            let (at, x, y_bar) = path.moving();
            let forward = match kind {
                0 => at.carried(p, q, &x, columns),
                1 => at.sandwiched(p, q, &x),
                _ => at.gathered(p, q, &x, r),
            };
            let value = |h: f64| {
                let (b, x, _) = path.at(h);
                match kind {
                    0 => b.carried(p, q, &x, columns),
                    1 => b.sandwiched(p, q, &x),
                    _ => gathered(&b, p, q, &x, r),
                }
            };
            assert_eq!(forward.x, value(0.0), "{label}: the value, to the bit");
            let error = held(&label, &derivative(&forward), &stencil(value));
            worst[kind][0] = worst[kind][0].max(error);

            let mut out_v = SpacesAdjoint::zeros(bases);
            let to = Some(&mut out_v);
            let back = match kind {
                0 => at.carried_adjoint(p, q, &x, columns, &y_bar, to),
                1 => at.sandwiched_adjoint(p, q, &x, &y_bar, to),
                _ => at.gathered_adjoint(p, q, &x, r, &y_bar, to),
            };
            let adjoint = |h: f64| {
                let (b, x, y_bar) = path.at(h);
                let mut out = SpacesAdjoint::zeros(&b);
                let to = Some(&mut out);
                let x_bar = match kind {
                    0 => carried_adjoint(&b, p, q, &x, columns, &y_bar, to),
                    1 => sandwiched_adjoint(&b, p, q, &x, &y_bar, to),
                    _ => gathered_adjoint(&b, p, q, &x, r, &y_bar, to),
                };
                (x_bar, flat(&out))
            };
            let error = held(&label, &derivative(&back), &stencil(|h| adjoint(h).0));
            worst[kind][1] = worst[kind][1].max(error);
            let error = held(&label, &flat(&out_v), &stencil(|h| adjoint(h).1));
            worst[kind][1] = worst[kind][1].max(error);
            // Without the overlaps' adjoint the argument's is the same.
            let alone = match kind {
                0 => at.carried_adjoint(p, q, &x, columns, &y_bar, None),
                1 => at.sandwiched_adjoint(p, q, &x, &y_bar, None),
                _ => at.gathered_adjoint(p, q, &x, r, &y_bar, None),
            };
            assert_eq!(alone, back, "{label}: to the bit");
        }
    }
    println!("all: carried, sandwiched, gathered, [forward, backward] {worst:?}");
}

/// The overlap moves both ways round, and a space's with itself does not.
#[test]
fn an_overlap() {
    let system = System::new(65761);
    let bases = &system.equations.bases;
    let s_v = system.overlap_direction(&mut rng(65762));
    let at = MovingBases {
        bases,
        spaces_v: Some(&s_v),
    };
    for (p, q) in couples(bases) {
        let s = at.overlap(p, q);
        assert_eq!(s.x, bases.overlap(p, q));
        let dims = (bases.pair[q].len(), bases.pair[p].len());
        match s.v {
            None => assert_eq!(p, q),
            Some(v) if p < q => assert_eq!(v, s_v.pair_pair[&(p, q)]),
            Some(v) => assert_eq!(v, transposed(&s_v.pair_pair[&(q, p)], dims)),
        }
    }
}

#[test]
fn the_singles_in_every_space() {
    let system = System::new(65763);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(65764);
    let t1 = &system.amplitudes.t1;
    let zeros: Vec<Vec<f64>> = t1.iter().map(|t| vec![0.0; t.len()]).collect();
    let pairs = (0..PAIRS.len()).filter(|&p| PAIR_SIZES[p] > 0);
    let sets = pairs
        .map(|p| (true, p))
        .chain((0..bases.n_lmo).map(|i| (false, i)));
    let mut worst = [[0.0_f64; 2]; 2];
    for (is_pair, of) in sets {
        let len = if is_pair {
            bases.singles_in_pair(of, t1).len()
        } else {
            eq.singles_in_single(of, t1).len()
        };
        let y = [0.5, 1.0].map(|scale| random(rng, len, scale));
        let (point, s_v) = (overlaps(eq), system.overlap_direction(rng));
        let t1_v = randomized(rng, t1, 1.0);
        for on in masks::<3>() {
            let [s_on, t_on, y_on] = on;
            let label = format!("singles in {of}, a pair {is_pair}, moving {on:?}");
            let at = MovingBases {
                bases,
                spaces_v: s_on.then_some(&s_v),
            };
            let (y_bar, t_v) = (
                Moving::new(&y[0], y_on.then_some(&y[1])),
                t_on.then_some(t1_v.as_slice()),
            );
            let along = |h: f64| {
                let [s, t, y_h] = on.map(|on| if on { h } else { 0.0 });
                (
                    with_overlaps(eq, &moved(&point, s, &s_v)),
                    moved(t1, t, &t1_v),
                    moved(&y[0], y_h, &y[1]),
                )
            };
            let forward = if is_pair {
                at.singles_in_pair(of, t1, t_v)
            } else {
                at.singles_in_single(eq, of, t1, t_v)
            };
            let value = |h: f64| {
                let (eq, t1, _) = along(h);
                if is_pair {
                    eq.bases.singles_in_pair(of, &t1)
                } else {
                    eq.singles_in_single(of, &t1)
                }
            };
            let still = if is_pair {
                bases.singles_in_pair(of, t1)
            } else {
                eq.singles_in_single(of, t1)
            };
            assert_eq!(forward.x, still, "{label}: the value, to the bit");
            let kind = usize::from(!is_pair);
            let error = held(&label, &derivative(&forward), &stencil(value));
            worst[kind][0] = worst[kind][0].max(error);

            let (mut bar_v, mut out_v) = (zeros.clone(), SpacesAdjoint::zeros(bases));
            let mut alone = zeros.clone();
            if is_pair {
                let to = Some(&mut out_v);
                at.singles_in_pair_adjoint(of, t1, t_v, &y_bar, &mut bar_v, to);
                at.singles_in_pair_adjoint(of, t1, t_v, &y_bar, &mut alone, None);
            } else {
                let to = Some(&mut out_v);
                at.singles_in_single_adjoint(eq, of, t1, t_v, &y_bar, &mut bar_v, to);
                at.singles_in_single_adjoint(eq, of, t1, t_v, &y_bar, &mut alone, None);
            }
            assert_eq!(bar_v, alone, "{label}: to the bit");
            let adjoint = |h: f64| {
                let (eq, t1, y_bar) = along(h);
                let (mut bar, mut out) = (zeros.clone(), SpacesAdjoint::zeros(bases));
                let to = Some(&mut out);
                if is_pair {
                    singles_in_pair_adjoint(&eq.bases, of, &t1, &y_bar, &mut bar, to);
                } else {
                    singles_in_single_adjoint(&eq, of, &t1, &y_bar, &mut bar, to);
                }
                (bar.concat(), flat(&out))
            };
            for (tangent, difference) in [
                (bar_v.concat(), stencil(|h| adjoint(h).0)),
                (flat(&out_v), stencil(|h| adjoint(h).1)),
            ] {
                worst[kind][1] = worst[kind][1].max(held(&label, &tangent, &difference));
            }
        }
    }
    println!("all: in a pair, in an LMO's, [forward, backward] {worst:?}");
}

/// Every space's orbitals, the pairs' first.
fn orbitals(bases: &Bases) -> Vec<Vec<f64>> {
    let spaces = bases.pair.iter().chain(&bases.single);
    spaces.map(|s| s.q.clone()).collect()
}

/// `Q`, `S̃`, `F̃` and the overlaps' adjoint, and a direction in each: the
/// overlaps and Fock blocks they give, and what `orbitals_adjoint` gives.
#[test]
fn between_the_orbitals_and_the_overlaps() {
    let system = System::new(65765);
    let (paos, bases) = (&system.paos, &system.equations.bases);
    let rng = &mut rng(65766);
    let q = orbitals(bases);
    let q_v = randomized(rng, &q, 1.0);
    let paos_v = [0, 1].map(|_| symmetric(rng, paos.nao, 1.0));
    // Not symmetric in the Fock blocks.
    let bar = [0.5, 1.0].map(|scale| randomized(rng, &SpacesAdjoint::zeros(bases), scale));
    let split = |q: &[Vec<f64>]| OrbitalsAdjoint {
        pair: q[..PAIRS.len()].to_vec(),
        single: q[PAIRS.len()..].to_vec(),
    };
    let with = |spaces: &[Space], q: &[Vec<f64>]| -> Vec<Space> {
        let of = |(s, q): (&Space, &Vec<f64>)| Space {
            q: q.clone(),
            ..s.clone()
        };
        spaces.iter().zip(q).map(of).collect()
    };
    let mut worst = [0.0_f64; 4];
    for on in masks::<4>() {
        let label = format!("moving {on:?}");
        let along = |h: f64| {
            let [of_q, s, f, of_bar] = on.map(|on| if on { h } else { 0.0 });
            let q = split(&moved(&q, of_q, &q_v));
            let paos = Paos {
                overlap: moved(&paos.overlap, s, &paos_v[0]),
                fock: moved(&paos.fock, f, &paos_v[1]),
                ..paos.clone()
            };
            let (pair, single) = (with(&bases.pair, &q.pair), with(&bases.single, &q.single));
            let equations = system.integrals.equations(&paos, &pair, &single);
            (equations, paos, moved(&bar[0], of_bar, &bar[1]))
        };
        let still = |on: bool, x: &Vec<f64>| if on { x.clone() } else { vec![0.0; x.len()] };
        let q_v = split(&q_v.iter().map(|x| still(on[0], x)).collect::<Vec<_>>());
        let (s_v, f_v) = (still(on[1], &paos_v[0]), still(on[2], &paos_v[1]));
        let mut bar_v = bar[1].clone();
        if !on[3] {
            bar_v.arrays_mut().into_iter().for_each(|x| x.fill(0.0));
        }

        let tangent = overlaps_tangent(bases, paos, &q_v, [&s_v, &f_v]);
        let difference = stencil(|h| flat(&overlaps(&along(h).0)));
        worst[0] = worst[0].max(held(&label, &flat(&tangent), &difference));
        for f in tangent.pair_fock.iter().chain(&tangent.single_fock) {
            let n = f.len().isqrt();
            let mut skew = transposed(f, (n, n));
            add(&mut skew, -1.0, f);
            assert!(max_abs(&skew) <= 1e-13 * max_abs(f));
        }

        let mut out_v = OrbitalsAdjoint::zeros(bases);
        let mut paos_bar_v = PaosAdjoint::zeros(paos.nao);
        let mut run = || {
            let (at, bar) = ([&s_v[..], &f_v[..]], [&bar[0], &bar_v]);
            orbitals_adjoint_tangent(bases, paos, &q_v, at, bar, &mut out_v, &mut paos_bar_v);
            [
                [out_v.pair.concat(), out_v.single.concat()].concat(),
                paos_bar_v.overlap.clone(),
                paos_bar_v.fock.clone(),
            ]
        };
        let once = run();
        let adjoint = |h: f64| {
            let (equations, paos, bar) = along(h);
            let mut out = OrbitalsAdjoint::zeros(bases);
            let mut paos_bar = PaosAdjoint::zeros(paos.nao);
            orbitals_adjoint(&equations.bases, &paos, &bar, &mut out, &mut paos_bar);
            let q_bar = [out.pair.concat(), out.single.concat()].concat();
            [q_bar, paos_bar.overlap, paos_bar.fock]
        };
        for (at, tangent) in once.iter().enumerate() {
            let label = format!("{label}, output {at}");
            let difference = stencil(|h| adjoint(h)[at].clone());
            // S̃ and F̃ enter Q̄ alone.
            if at > 0 && on[1] != on[2] {
                assert!(
                    max_abs(tangent) == 0.0 && max_abs(&difference) <= 1e-12,
                    "{label}"
                );
                continue;
            }
            worst[1 + at] = worst[1 + at].max(held(&label, tangent, &difference));
        }
        // S̃̄^v and F̃̄^v are symmetric, and a second call adds.
        for x in &once[1..] {
            let mut skew = transposed(x, (paos.nao, paos.nao));
            add(&mut skew, -1.0, x);
            assert!(max_abs(&skew) <= 1e-13 * max_abs(x));
        }
        for (twice, once) in run().iter().zip(&once) {
            let mut left = twice.clone();
            add(&mut left, -2.0, once);
            assert!(max_abs(&left) <= 1e-14 * max_abs(once));
        }
    }
    let [s, q, overlap, fock] = worst;
    println!("all: S and f {s:.1e}, Q̄ {q:.1e}, S̃̄ {overlap:.1e}, F̃̄ {fock:.1e}");
}

/// An empty space gives empty blocks both ways, and no panic.
#[test]
fn a_space_with_no_orbital() {
    let system = System::new(65767);
    let bases = &system.equations.bases;
    let empty = PAIR_SIZES.iter().position(|&n| n == 0).unwrap();
    let s_v = system.overlap_direction(&mut rng(65768));
    let at = MovingBases {
        bases,
        spaces_v: Some(&s_v),
    };
    let n = PAIR_SIZES[0];
    let none = Moving::new(&[], Some(&[]));
    let into = at.sandwiched(0, empty, &none);
    assert_eq!(derivative(&into), vec![0.0; n * n]);
    let w = Moving::new(&vec![1.0; n * n], Some(&vec![1.0; n * n]));
    assert!(at.sandwiched(empty, 0, &w).x.is_empty());
    let mut out_v = SpacesAdjoint::zeros(bases);
    assert!(
        at.gathered_adjoint(0, empty, &none, 1, &w, Some(&mut out_v))
            .x
            .is_empty()
    );
    assert!(out_v.arrays().iter().all(|x| max_abs(x) == 0.0));
}
