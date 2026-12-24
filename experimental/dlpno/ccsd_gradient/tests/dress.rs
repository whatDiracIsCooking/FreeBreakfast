//! `dress`' adjoints against exact stencils (#6203), over the undressed
//! blocks of `common`'s seeded system: every kept pair with an orbital, so
//! i = j and i ≠ j, and every LMO's singles space, whose blocks are the
//! second dressed set. The bar is `common::BAR`, 1e-10, rounding over the
//! step: the dressing is a polynomial, cubic in the singles and quadratic in
//! any one block, and the Coulomb vector is bilinear.
//!
//! Each of the five blocks is moved alone, `eo` and `vo` too, though the
//! forward's are copies.

mod common;

use common::{Arrays, PAIR_SIZES, System, check, dot, random, randomized, rng};
use fb_dlpno_ccsd::dress::{
    FockBlocks, SinglesSlab, coulomb, dress, fitted_coulomb, singles_slabs,
};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint};
use fb_dlpno_ccsd_gradient::dress::{coulomb_adjoint, dress_adjoint, fitted_coulomb_adjoint};

/// The singles' size, and the Coulomb vector's.
const SINGLES: f64 = 0.05;

/// `⟨w, dress(..)⟩` over all nine dressed arrays.
fn value(
    w: &(BlocksAdjoint, FockAdjoint),
    (blocks, fock): &(PairBlocks, FockBlocks),
    t: &[f64],
    x: &[f64],
) -> f64 {
    let (b, f) = dress(blocks, fock, t, x);
    let of_b = b.arrays().into_iter().zip(w.0.arrays());
    let of_f = f.arrays().into_iter().zip(w.1.arrays());
    of_b.chain(of_f).map(|(x, w)| dot(x, w)).sum()
}

/// Every input of one undressed set at the singles `t` and the vector `x`:
/// the worst errors in the blocks, the Fock blocks, t and X.
fn check_set(
    rng: &mut rand_xorshift::XorShiftRng,
    label: &str,
    set: &(PairBlocks, FockBlocks),
    t: &Vec<f64>,
    x: &Vec<f64>,
) -> [f64; 4] {
    let (blocks, fock) = set;
    let w = (
        randomized(rng, &BlocksAdjoint::of(blocks), 1.0),
        randomized(rng, &FockAdjoint::of(blocks), 1.0),
    );
    let dressed = dress(blocks, fock, t, x);
    let mut out = (BlocksAdjoint::of(blocks), FockAdjoint::of(blocks));
    let run = |out| {
        let (b_bar, f_bar) = w.clone();
        dress_adjoint(blocks, &dressed, t, x, b_bar, f_bar, out)
    };
    let (t_bar, j_bar) = run(Some(&mut out));
    assert_eq!((&t_bar, &j_bar), (&run(None).0, &run(None).1), "to the bit");
    assert_eq!(out.0.coulomb, j_bar);
    let (b_bar, f_bar) = out;
    let mut x_bar = vec![0.0; x.len()];
    fitted_coulomb_adjoint(blocks, &j_bar, &mut x_bar);

    let v = randomized(rng, blocks, 1.0);
    let of_b = check(&format!("{label}, B"), blocks, &v, &b_bar, |b| {
        value(&w, &(b.clone(), fock.clone()), t, x)
    });
    let v = randomized(rng, fock, 1.0);
    let of_f = check(&format!("{label}, F"), fock, &v, &f_bar, |f| {
        value(&w, &(blocks.clone(), f.clone()), t, x)
    });
    let v = random(rng, t.len(), 1.0);
    let of_t = check(&format!("{label}, t"), t, &v, &t_bar, |t| {
        value(&w, set, t, x)
    });
    let v = random(rng, x.len(), 1.0);
    let of_x = check(&format!("{label}, X"), x, &v, &x_bar, |x| {
        value(&w, set, t, x)
    });
    [of_b, of_f, of_t, of_x]
}

/// Seeded singles with a seeded X; the singles alone, and X alone, zero; and
/// both zero, where the forward returns its arguments and the adjoint of t
/// and of X is still not zero (`check` refuses one that is).
#[test]
fn the_dressing_in_every_input() {
    let system = System::new(6203);
    let equations = &system.equations;
    let rng = &mut rng(62030);
    let naux = system.integrals.aux.n_cols();
    let pairs = (0..PAIR_SIZES.len()).filter(|&p| PAIR_SIZES[p] > 0);
    let sets = pairs
        .map(|p| (format!("pair {p}"), &equations.pairs[p]))
        .chain(
            (0..)
                .zip(&equations.singles)
                .map(|(i, s)| (format!("LMO {i}"), s)),
        );
    let mut kinds = [false; 2];
    let mut worst = [[0.0_f64; 4]; 2];
    for (label, set) in sets {
        let [i, j] = set.0.pair;
        kinds[usize::from(i == j)] = true;
        for (t_scale, x_scale) in [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
            let of = |x: Vec<f64>, scale: f64| x.iter().map(|x| x * scale).collect::<Vec<_>>();
            let t = of(random(rng, set.0.n * set.0.occ.len(), SINGLES), t_scale);
            let x = of(random(rng, naux, SINGLES), x_scale);
            let label = format!("{label}, singles {t_scale}, X {x_scale}");
            let errors = check_set(rng, &label, set, &t, &x);
            let zero = usize::from(t_scale == 0.0 && x_scale == 0.0);
            for (worst, error) in worst[zero].iter_mut().zip(errors) {
                *worst = worst.max(error);
            }
        }
    }
    assert_eq!(kinds, [true; 2], "i ≠ j and i = j");
    for (label, [b, f, t, x]) in ["with singles", "at zero"].iter().zip(worst) {
        println!("all, {label}: B {b:.1e}, F {f:.1e}, t {t:.1e}, X {x:.1e}");
    }
}

/// A set with no orbital gives empty blocks and no panic; what is over the
/// occupied orbitals alone comes back, the mean field's share with it.
#[test]
fn a_space_with_no_orbital() {
    let system = System::new(62031);
    let rng = &mut rng(62032);
    let p = PAIR_SIZES.iter().position(|&n| n == 0).unwrap();
    let (blocks, fock) = &system.equations.pairs[p];
    let x = random(rng, system.integrals.aux.n_cols(), SINGLES);
    let bars = (
        randomized(rng, &BlocksAdjoint::of(blocks), 1.0),
        randomized(rng, &FockAdjoint::of(blocks), 1.0),
    );
    let dressed = dress(blocks, fock, &[], &x);
    // What `out` holds already is added to.
    let mut out = bars.clone();
    let (b, f) = bars.clone();
    let (t_bar, _) = dress_adjoint(blocks, &dressed, &[], &x, b, f, Some(&mut out));
    assert!(t_bar.is_empty() && out.0.ov.is_empty() && out.0.vv.is_empty());
    let twice = |x: &[f64]| x.iter().map(|x| 2.0 * x).collect::<Vec<_>>();
    assert_eq!(
        (&out.0.eo, &out.1.oo),
        (&twice(&bars.0.eo), &twice(&bars.1.oo))
    );
    let mut b_bar = out.0;
    let less = |x: &mut Vec<f64>, y: &[f64]| fb_dlpno_ccsd::linalg::add(x, -1.0, y);
    less(&mut b_bar.oo, &bars.0.oo);
    less(&mut b_bar.eo, &bars.0.eo);
    let v = randomized(rng, blocks, 1.0);
    check("no orbital, B", blocks, &v, &b_bar, |b| {
        value(&bars, &(b.clone(), fock.clone()), &[], &x)
    });
}

#[test]
fn the_coulomb_vector_in_every_input() {
    let system = System::new(62033);
    let rng = &mut rng(62034);
    let naux = system.integrals.aux.n_cols();
    let slabs = singles_slabs(&system.integrals.source(), &system.equations.bases);
    assert!(slabs.iter().any(|s| s.aux.len() < naux), "a slab is cut");
    let w = random(rng, naux, 1.0);
    let values: Vec<Vec<f64>> = slabs.iter().map(|s| s.values.clone()).collect();
    let with = |values: &[Vec<f64>]| -> Vec<SinglesSlab> {
        let of = |(s, values): (&SinglesSlab, &Vec<f64>)| SinglesSlab {
            aux: s.aux.clone(),
            values: values.clone(),
        };
        slabs.iter().zip(values).map(of).collect()
    };
    let small = randomized(rng, &system.amplitudes.t1, SINGLES);
    let zero: Vec<Vec<f64>> = small.iter().map(|t| vec![0.0; t.len()]).collect();
    let mut worst = [0.0_f64; 2];
    for (label, t1) in [("singles", &small), ("zero singles", &zero)] {
        let mut t1_bar = zero.clone();
        let mut slabs_bar: Vec<Vec<f64>> = values.iter().map(|v| vec![0.0; v.len()]).collect();
        coulomb_adjoint(&slabs, t1, &w, &mut t1_bar, Some(&mut slabs_bar));
        let mut alone = zero.clone();
        coulomb_adjoint(&slabs, t1, &w, &mut alone, None);
        assert_eq!(t1_bar, alone, "to the bit");
        let v = randomized(rng, t1, 1.0);
        let error = check(&format!("coulomb, {label}"), t1, &v, &t1_bar, |t1| {
            dot(&w, &coulomb(&slabs, t1, naux))
        });
        worst[0] = worst[0].max(error);
        if t1.iter().flatten().all(|&t| t == 0.0) {
            assert!(slabs_bar.iter().flatten().all(|&x| x == 0.0));
        } else {
            let v = randomized(rng, &values, 1.0);
            let label = format!("coulomb, {label}, slabs");
            worst[1] = check(&label, &values, &v, &slabs_bar, |values| {
                dot(&w, &coulomb(&with(values), t1, naux))
            });
        }
        // A second call adds.
        coulomb_adjoint(&slabs, t1, &w, &mut t1_bar, None);
        for (twice, once) in t1_bar.iter().flatten().zip(alone.iter().flatten()) {
            assert!((twice - 2.0 * once).abs() <= 1e-15 * once.abs());
        }
    }
    println!("all: coulomb, t {:.1e}, slabs {:.1e}", worst[0], worst[1]);

    // One pair's j, from the whole vector, onto what is there already.
    let (blocks, _) = &system.equations.pairs[1];
    let x = random(rng, naux, SINGLES);
    let w = random(rng, blocks.naux(), 1.0);
    let mut x_bar = vec![0.0; naux];
    fitted_coulomb_adjoint(blocks, &w, &mut x_bar);
    let v = random(rng, naux, 1.0);
    check("fitted coulomb", &x, &v, &x_bar, |x| {
        dot(&w, &fitted_coulomb(blocks, x))
    });
    let once = x_bar.clone();
    fitted_coulomb_adjoint(blocks, &w, &mut x_bar);
    assert!(x_bar.iter().zip(&once).all(|(x, y)| *x == 2.0 * y));
}
