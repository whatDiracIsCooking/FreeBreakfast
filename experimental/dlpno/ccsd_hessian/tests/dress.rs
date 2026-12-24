//! `dress`' tangents, forward and reverse, against exact stencils of the
//! functions they differentiate (#6579), over the undressed blocks of
//! `common`'s seeded system: every kept pair, i = j, i ≠ j and the one with no
//! orbital, and every LMO's second set. Each array of every input is moved
//! alone, `eo` and `vo` too though the forward's are copies, and all together.
//! The bar is `common::BAR`, 1e-10, rounding over the step; the highest degree
//! is five. The metric is at rest: `j^v` is `fitted_coulomb` of `X^v`.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;
mod moved;

use common::{System, max_abs, random, randomized, rng};
use fb_dlpno_ccsd::dress::{
    FockBlocks, SinglesSlab, coulomb, dress, fitted_coulomb, singles_slabs,
};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint};
use fb_dlpno_ccsd_gradient::dress::{coulomb_adjoint, dress_adjoint, fitted_coulomb_adjoint};
use fb_dlpno_ccsd_hessian::dress::{
    coulomb_adjoint_tangent, coulomb_tangent, dress_adjoint_tangent, dress_tangent,
};
use moved::{Both, check, owned, worst_of};
use rand_xorshift::XorShiftRng;

/// The singles' size, and the Coulomb vector's.
const SINGLES: f64 = 0.05;

/// The forward and the reverse of one undressed set at the singles `t` and
/// the vector `x`.
fn check_set(
    rng: &mut XorShiftRng,
    label: &str,
    set: &(PairBlocks, FockBlocks),
    t: &[f64],
    x: &[f64],
) -> [[f64; 2]; 2] {
    let (blocks, fock) = set;
    let dressed = dress(blocks, fock, t, x);
    let zeros = (BlocksAdjoint::of(blocks), FockAdjoint::of(blocks));
    let mut of = |scale| {
        (
            randomized(rng, &zeros.0, scale),
            randomized(rng, &zeros.1, scale),
        )
    };
    let ((b_v, f_v), w, w_v) = (of(1.0), of(1.0), of(1.0));
    // The blocks' tangent with the fitted vector's in it.
    let with_j = |b_v: &BlocksAdjoint, x_v: &[f64]| BlocksAdjoint {
        coulomb: fitted_coulomb(blocks, x_v),
        ..b_v.clone()
    };
    let t_x = Both(t.to_vec(), x.to_vec());
    let t_x_v = Both(random(rng, t.len(), 1.0), random(rng, x.len(), 1.0));
    let point = Both(Both(blocks.clone(), fock.clone()), t_x);
    let v = Both(Both(b_v, f_v), t_x_v);
    let forward = check(
        label,
        &point,
        &v,
        |Both(Both(b, f), Both(t, x))| {
            let (b, f) = dress(b, f, t, x);
            owned(&[&b, &f])
        },
        |Both(Both(b_v, f_v), Both(t_v, x_v))| {
            let blocks = (blocks, &with_j(b_v, x_v));
            let (b, f) = dress_tangent(blocks, &dressed, f_v, [t, t_v], x);
            assert_eq!(max_abs(&b.coulomb), 0.0, "a dressed set has none");
            owned(&[&b, &f])
        },
    );

    let bars = Both(w.0.clone(), w.1.clone());
    let back = check(
        &format!("{label}, back"),
        &Both(point, bars),
        &Both(v, Both(w_v.0, w_v.1)),
        |Both(Both(Both(b, f), Both(t, x)), Both(b_bar, f_bar))| {
            let (dressed, mut out) = (dress(b, f, t, x), zeros.clone());
            let (b_bar, f_bar) = (b_bar.clone(), f_bar.clone());
            let (t_bar, j_bar) = dress_adjoint(b, &dressed, t, x, b_bar, f_bar, Some(&mut out));
            let mut x_bar = vec![0.0; x.len()];
            fitted_coulomb_adjoint(b, &j_bar, &mut x_bar);
            owned(&[&t_bar, &j_bar, &x_bar, &out.0, &out.1])
        },
        |Both(Both(Both(b_v, f_v), Both(t_v, x_v)), Both(b_bar_v, f_bar_v))| {
            let (b, t) = ((blocks, &with_j(b_v, x_v)), [t, t_v]);
            let dressed_v = dress_tangent(b, &dressed, f_v, t, x);
            let run = |out| {
                let b_bar = [w.0.clone(), b_bar_v.clone()];
                let f_bar = [w.1.clone(), f_bar_v.clone()];
                dress_adjoint_tangent(b, (&dressed, &dressed_v), t, x, b_bar, f_bar, out)
            };
            let mut out = zeros.clone();
            let (t_bar, j_bar) = run(Some(&mut out));
            assert_eq!((&t_bar, &j_bar), (&run(None).0, &run(None).1), "to the bit");
            assert_eq!(out.0.coulomb, j_bar);
            let mut x_bar = vec![0.0; x.len()];
            fitted_coulomb_adjoint(blocks, &j_bar, &mut x_bar);
            owned(&[&t_bar, &j_bar, &x_bar, &out.0, &out.1])
        },
    );
    [forward, back]
}

/// Seeded singles with a seeded X; either one zero; and both zero, where the
/// forward returns its arguments.
#[test]
fn the_dressing_in_every_input() {
    let system = System::new(6579);
    let equations = &system.equations;
    let rng = &mut rng(65790);
    let naux = system.integrals.aux.n_cols();
    let named = |of: &str, p: usize| format!("{of} {p}");
    let pairs = equations.pairs.iter().enumerate();
    let singles = equations.singles.iter().enumerate();
    let sets = pairs
        .map(|(p, set)| (named("pair", p), set))
        .chain(singles.map(|(i, set)| (named("LMO", i), set)));
    let mut worst = [[[0.0_f64; 2]; 2]; 2];
    for (label, set) in sets {
        for (t_scale, x_scale) in [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
            let of = |x: Vec<f64>, scale: f64| x.iter().map(|x| x * scale).collect::<Vec<_>>();
            let t = of(random(rng, set.0.n * set.0.occ.len(), SINGLES), t_scale);
            let x = of(random(rng, naux, SINGLES), x_scale);
            let label = format!("{label}, singles {t_scale}, X {x_scale}");
            let errors = check_set(rng, &label, set, &t, &x);
            let zero = usize::from(t_scale == 0.0 && x_scale == 0.0);
            for (worst, errors) in worst[zero].iter_mut().zip(errors) {
                worst_of(worst, errors);
            }
        }
    }
    println!("all: with singles, [forward, back] {:?}", worst[0]);
    println!("all: at zero, [forward, back] {:?}", worst[1]);
}

#[test]
fn the_coulomb_vector_in_every_input() {
    let system = System::new(65791);
    let rng = &mut rng(65792);
    let naux = system.integrals.aux.n_cols();
    let slabs = singles_slabs(&system.integrals.source(), &system.equations.bases);
    assert!(slabs.iter().any(|s| s.aux.len() < naux), "a slab is cut");
    let values: Vec<Vec<f64>> = slabs.iter().map(|s| s.values.clone()).collect();
    let with = |values: &[Vec<f64>]| -> Vec<SinglesSlab> {
        let of = |(s, values): (&SinglesSlab, &Vec<f64>)| SinglesSlab {
            aux: s.aux.clone(),
            values: values.clone(),
        };
        slabs.iter().zip(values).map(of).collect()
    };
    let zeros =
        |like: &[Vec<f64>]| -> Vec<Vec<f64>> { like.iter().map(|x| vec![0.0; x.len()]).collect() };
    let small = randomized(rng, &system.amplitudes.t1, SINGLES);
    let mut worst = [[0.0_f64; 2]; 2];
    for (label, t1) in [("singles", small.clone()), ("zero singles", zeros(&small))] {
        let x = Both(values.clone(), t1.clone());
        let v = Both(randomized(rng, &values, 1.0), randomized(rng, &t1, 1.0));
        let errors = check(
            &format!("coulomb, {label}"),
            &x,
            &v,
            |Both(values, t1)| vec![coulomb(&with(values), t1, naux)],
            |Both(values_v, t1_v)| {
                let slabs = (&slabs[..], Some(&values_v[..]));
                vec![coulomb_tangent(slabs, [&t1, t1_v], naux)]
            },
        );
        worst_of(&mut worst[0], errors);
        let still = coulomb_tangent((&slabs, None), [&t1, &v.1], naux);
        let zero = zeros(&values);
        let of_zero = coulomb_tangent((&slabs, Some(&zero)), [&t1, &v.1], naux);
        assert_eq!(still, of_zero, "slabs held still");

        let x_bar = random(rng, naux, 1.0);
        let x_bar_v = random(rng, naux, 1.0);
        let errors = check(
            &format!("coulomb, {label}, back"),
            &Both(x, x_bar.clone()),
            &Both(v, x_bar_v),
            |Both(Both(values, t1), x_bar)| {
                let (mut t1_bar, mut out) = (zeros(t1), zeros(values));
                coulomb_adjoint(&with(values), t1, x_bar, &mut t1_bar, Some(&mut out));
                owned(&[&t1_bar, &out])
            },
            |Both(Both(values_v, t1_v), x_bar_v)| {
                let (slabs, t1) = ((&slabs[..], Some(&values_v[..])), [&t1[..], t1_v]);
                let x_bar = [&x_bar[..], x_bar_v];
                let (mut t1_bar, mut out) = (zeros(&small), zeros(&values));
                coulomb_adjoint_tangent(slabs, t1, x_bar, &mut t1_bar, Some(&mut out));
                let mut alone = zeros(&small);
                coulomb_adjoint_tangent(slabs, t1, x_bar, &mut alone, None);
                assert_eq!(t1_bar, alone, "to the bit");
                owned(&[&t1_bar, &out])
            },
        );
        worst_of(&mut worst[1], errors);
    }
    println!("all: coulomb, [forward, back] {worst:?}");
}
