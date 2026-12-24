//! `energy`'s tangents on `common`'s seeded system (#6587).
//!
//! **A strong pair's energy partials** against the exact stencil of
//! `ccsd_gradient::energy::pair_energy_adjoint`, element by element: each
//! array of t, the pair's blocks and the overlaps moved alone, then all of
//! them. With all moving, `S L[Bᵀ B] Sᵀ t` is of degree five, which `common`'s
//! four points do not take: the stencil here has six and is exact to degree
//! six. What is left is rounding, and the bar is `common`'s, 1e-10 of the
//! output's largest element.
//!
//! **A weak pair's amplitudes and multiplier** against the same difference in
//! k, the whole f, `F_ii + F_jj` and `t̄`, each alone and all at once, the
//! forward taken in f's eigenbasis and carried back. They are fractions in Δ,
//! above 1 here, asserted: along unit directions the stencil's error at
//! [`STEP`] is of order `(2 h / Δ)⁶`, and rounding over the step 1e-13. The
//! bar is the issue's, 1e-7.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use common::{Arrays, BAR, PAIR_SIZES, PAIRS, STRONG, System, dot, max_abs, overlaps};
use common::{random, randomized, rng, symmetric, with_overlaps};
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, eigh, matmul};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::energy::{pair_energy_adjoint, weak_adjoint};
use fb_dlpno_ccsd_gradient::lambda::energy_adjoint;
use fb_dlpno_ccsd_hessian::energy::{
    WeakPoint, energy_adjoint_tangent, pair_energy_adjoint_tangent,
};
use fb_dlpno_mp2::pno::amplitudes;

const WEAK_BAR: f64 = 1e-7;
const STEP: f64 = 2e-3;

/// The six-point central difference at `h` of a family of arrays, element by
/// element: exact but for rounding for a polynomial of degree six.
fn difference(h: f64, value: impl Fn(f64) -> Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut out = value(0.0);
    out.iter_mut().for_each(|x| x.fill(0.0));
    for (k, weight) in [(1.0, 45.0), (2.0, -9.0), (3.0, 1.0)] {
        for sign in [1.0, -1.0] {
            for (out, x) in out.iter_mut().zip(value(sign * k * h)) {
                add(out, sign * weight / (60.0 * h), &x);
            }
        }
    }
    out
}

/// The largest error of an array over that array's largest element; one the
/// tangent leaves zero has a zero difference to the bit.
fn worst(got: &[Vec<f64>], want: &[Vec<f64>]) -> f64 {
    assert_eq!(got.len(), want.len());
    let of = |(got, want): (&Vec<f64>, &Vec<f64>)| {
        let mut apart = got.clone();
        add(&mut apart, -1.0, want);
        match max_abs(&apart) {
            0.0 => 0.0,
            apart => apart / max_abs(got),
        }
    };
    got.iter().zip(want).map(of).fold(0.0, f64::max)
}

/// `x + h v`, array by array, those of `only` alone if it is there.
fn moved<X: Arrays + Clone>(x: &X, h: f64, v: &impl Arrays, only: Option<usize>) -> X {
    let mut out = x.clone();
    for (at, (x, v)) in out.arrays_mut().into_iter().zip(v.arrays()).enumerate() {
        if only.is_none_or(|only| only == at) {
            add(x, h, v);
        }
    }
    out
}

/// What a pair's energy partials are functions of, or a direction in it.
#[derive(Clone)]
struct Along {
    t: Amplitudes,
    blocks: BlocksAdjoint,
    spaces: SpacesAdjoint,
}

/// `pair_energy_adjoint`'s three outputs for pair p at `eq`, its arguments
/// moved by `h v`.
fn partials(eq: &Equations, p: usize, t: &Amplitudes, h: f64, v: &Along) -> Vec<Vec<f64>> {
    let mut eq = with_overlaps(eq, &moved(&overlaps(eq), h, &v.spaces, None));
    let blocks: PairBlocks = moved(&eq.pairs[p].0, h, &v.blocks, None);
    eq.exchange[p] = blocks.exchange();
    eq.pairs[p].0 = blocks;
    let mut t_bar = AmplitudesAdjoint::zeros(&eq.bases);
    let mut bar = BlocksAdjoint::of(&eq.pairs[p].0);
    let mut out = SpacesAdjoint::zeros(&eq.bases);
    let t = moved(t, h, &v.t, None);
    pair_energy_adjoint(&eq, p, &t, &mut t_bar, Some((&mut bar, &mut out)));
    flat(&t_bar, &bar, &out)
}

fn flat(t_bar: &AmplitudesAdjoint, bar: &BlocksAdjoint, out: &SpacesAdjoint) -> Vec<Vec<f64>> {
    let arrays = [t_bar.arrays(), bar.arrays(), out.arrays()].concat();
    arrays.into_iter().map(<[f64]>::to_vec).collect()
}

/// `v` with nothing but array `at` of `x`'s kind.
fn alone<X: Arrays + Clone>(v: &X, at: usize) -> X {
    let mut out = v.clone();
    for (k, x) in out.arrays_mut().into_iter().enumerate() {
        if k != at {
            x.fill(0.0);
        }
    }
    out
}

#[test]
fn a_strong_pairs_energy_partials() {
    let system = System::new(6587);
    let eq = &system.equations;
    let rng = &mut rng(65870);
    let t = &system.amplitudes;
    let mut errors = [0.0_f64; 4];
    for (p, strong) in STRONG.into_iter().enumerate() {
        let blocks = &eq.pairs[p].0;
        let still = Along {
            t: Amplitudes {
                t1: t.t1.iter().map(|x| vec![0.0; x.len()]).collect(),
                t2: t.t2.iter().map(|x| vec![0.0; x.len()]).collect(),
            },
            blocks: BlocksAdjoint::of(blocks),
            spaces: SpacesAdjoint::zeros(&eq.bases),
        };
        let mut all = Along {
            t: randomized(rng, t, 1.0),
            blocks: randomized(rng, &still.blocks, 1.0),
            spaces: system.overlap_direction(rng),
        };
        all.t.t2 = system.doubles(rng, 1.0);

        let mut directions = vec![(3, all.clone())];
        for at in 0..still.t.arrays().len() {
            let t = alone(&all.t, at);
            directions.push((0, Along { t, ..still.clone() }));
        }
        for at in 0..still.blocks.arrays().len() {
            let blocks = alone(&all.blocks, at);
            directions.push((
                1,
                Along {
                    blocks,
                    ..still.clone()
                },
            ));
        }
        for at in 0..still.spaces.arrays().len() {
            let spaces = alone(&all.spaces, at);
            directions.push((
                2,
                Along {
                    spaces,
                    ..still.clone()
                },
            ));
        }
        let mut seen = [false; 4];
        for (kind, v) in directions {
            let mut t_bar = AmplitudesAdjoint::zeros(&eq.bases);
            let mut only = t_bar.clone();
            let mut bar = BlocksAdjoint::of(blocks);
            let mut out = SpacesAdjoint::zeros(&eq.bases);
            let (along, both) = ((&v.blocks, &v.spaces), [t, &v.t]);
            let to = Some((&mut bar, &mut out));
            pair_energy_adjoint_tangent(eq, p, along, both, &mut t_bar, to);
            pair_energy_adjoint_tangent(eq, p, along, both, &mut only, None);
            assert_eq!(t_bar, only, "to the bit");
            let got = flat(&t_bar, &bar, &out);
            seen[kind] |= got.iter().any(|x| max_abs(x) > 0.0);
            let want = difference(common::STEP, |h| partials(eq, p, t, h, &v));
            let error = worst(&got, &want);
            assert!(error <= BAR, "pair {p}, kind {kind}: {error:e}");
            errors[kind] = errors[kind].max(error);
        }
        assert_eq!(seen, [strong; 4], "a weak pair leaves nothing");
    }
    println!("partials, moving t, B, S, all: {errors:?}");
}

/// `(∂E/∂t)^v` over every pair at once.
#[test]
fn the_multipliers_source() {
    let system = System::new(65871);
    let eq = &system.equations;
    let rng = &mut rng(65872);
    let t = &system.amplitudes;
    let mut t_v = randomized(rng, t, 1.0);
    t_v.t2 = system.doubles(rng, 1.0);
    let spaces_v = system.overlap_direction(rng);
    let blocks_v: Vec<BlocksAdjoint> = (eq.pairs.iter())
        .map(|(b, _)| randomized(rng, &BlocksAdjoint::of(b), 1.0))
        .collect();
    let got = energy_adjoint_tangent(eq, (&blocks_v, &spaces_v), [t, &t_v]);
    let want = difference(common::STEP, |h| {
        let mut eq = with_overlaps(eq, &moved(&overlaps(eq), h, &spaces_v, None));
        for (p, v) in blocks_v.iter().enumerate() {
            eq.pairs[p].0 = moved(&eq.pairs[p].0, h, v, None);
            if eq.strong[p] {
                eq.exchange[p] = eq.pairs[p].0.exchange();
            }
        }
        let bar = energy_adjoint(&eq, &moved(t, h, &t_v, None));
        bar.arrays().into_iter().map(<[f64]>::to_vec).collect()
    });
    let got: Vec<Vec<f64>> = got.arrays().into_iter().map(<[f64]>::to_vec).collect();
    let error = worst(&got, &want);
    println!("the source: {error:.1e}");
    assert!(error <= BAR, "{error:e}");
}

/// `x` of `s + f x + x f − shift x = 0` for each source s, and what
/// `weak_adjoint` makes of the two, in f's eigenbasis and back: t, λ, f̄ and
/// `[−⟨λ, t⟩]`.
fn weak(k: &[f64], f: &[f64], shift: f64, t_bar: &[f64]) -> Vec<Vec<f64>> {
    let n = k.len().isqrt();
    let d = (n, n);
    let (e, u) = eigh(f, n).unwrap();
    let within = |x: &[f64], transpose: bool| {
        let half = matmul(&u, d, transpose, x, d, false);
        matmul(&half, d, false, &u, d, !transpose)
    };
    let t = amplitudes(&within(k, true), &e, 0.5 * shift, 0.5 * shift);
    let bar = weak_adjoint(&t, &e, 0.5 * shift, 0.5 * shift, &within(t_bar, true));
    vec![
        within(&t, false),
        within(&bar.exchange, false),
        within(&bar.fock, false),
        vec![bar.element],
    ]
}

/// In every pair's space, i ≠ j, whatever its class.
#[test]
fn a_weak_pairs_amplitudes_and_multiplier() {
    let system = System::new(65873);
    let eq = &system.equations;
    let rng = &mut rng(65874);
    // Per input moved, of t, λ, f̄ and the element.
    let mut errors = [[0.0_f64; 4]; 5];
    for (p, [i, j]) in PAIRS.into_iter().enumerate() {
        let n = PAIR_SIZES[p];
        if i == j || n == 0 {
            continue;
        }
        let shift = eq.fock_diagonal[i] + eq.fock_diagonal[j];
        let (e, _) = eigh(&eq.bases.pair[p].fock, n).unwrap();
        assert!(2.0 * e[0] - shift > 1.0, "the bar's Δ");
        let mut f = vec![0.0; n * n];
        (f.iter_mut().step_by(n + 1).zip(&e)).for_each(|(f, e)| *f = *e);
        let k = random(rng, n * n, 0.5);
        let t_bar = random(rng, n * n, 1.0);
        let t = amplitudes(&k, &e, 0.5 * shift, 0.5 * shift);
        let bar = weak_adjoint(&t, &e, 0.5 * shift, 0.5 * shift, &t_bar);

        let unit = |mut v: Vec<f64>| {
            let norm = dot(&v, &v).sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            v
        };
        let v = [
            unit(random(rng, n * n, 1.0)),
            unit(symmetric(rng, n, 1.0)),
            vec![1.0],
            unit(random(rng, n * n, 1.0)),
        ];
        for (moving, errors) in errors.iter_mut().enumerate() {
            let on = |at: usize| {
                if moving == at || moving == 4 {
                    1.0
                } else {
                    0.0
                }
            };
            let [k_v, f_v, shift_v, t_bar_v] =
                [0, 1, 2, 3].map(|at| -> Vec<f64> { v[at].iter().map(|x| on(at) * x).collect() });
            let at = WeakPoint {
                energies: &e,
                shift,
                fock_v: &f_v,
                shift_v: shift_v[0],
            };
            let t_v = at.amplitudes_tangent(&t, &k_v);
            let bar_v = at.adjoint_tangent([&t, &t_v], &bar, &t_bar_v);
            let got = [t_v, bar_v.exchange, bar_v.fock, vec![bar_v.element]];
            let want = difference(STEP, |h| {
                let to = |x: &[f64], v: &[f64]| {
                    let mut x = x.to_vec();
                    add(&mut x, h, v);
                    x
                };
                let shift = shift + h * shift_v[0];
                weak(&to(&k, &k_v), &to(&f, &f_v), shift, &to(&t_bar, &t_bar_v))
            });
            for ((got, want), error) in got.iter().zip(&want).zip(errors) {
                // What does not move is zero in one and rounding in the other.
                let scale = if max_abs(got) > 0.0 {
                    max_abs(got)
                } else {
                    1.0
                };
                let mut apart = got.clone();
                add(&mut apart, -1.0, want);
                *error = error.max(max_abs(&apart) / scale);
            }
        }
    }
    for (what, errors) in ["k", "f", "F", "t̄", "all"].iter().zip(errors) {
        println!("weak, {what} moving: t, λ, f̄, F̄ {errors:?}");
        assert!(errors.iter().all(|&e| e <= WEAK_BAR), "{what}: {errors:?}");
    }
}

/// A weak pair with no orbital leaves nothing.
#[test]
fn a_weak_pair_with_no_orbital() {
    let at = WeakPoint {
        energies: &[],
        shift: -2.0,
        fock_v: &[],
        shift_v: 1.0,
    };
    assert!(at.amplitudes_tangent(&[], &[]).is_empty());
    let bar = weak_adjoint(&[], &[], -1.0, -1.0, &[]);
    let bar = at.adjoint_tangent([&[], &[]], &bar, &[]);
    assert!(bar.exchange.is_empty() && bar.fock.is_empty() && bar.element == 0.0);
}
