//! `singles`' adjoints against exact stencils on `common`'s seeded system
//! (#6213): each step alone, and the two composed. The bar is `common::BAR`,
//! 1e-10, rounding over the step: every function is linear in any one array,
//! each being moved alone.

mod common;

use common::{
    PAIR_SIZES, SINGLE_SIZES, System, check, dot, overlaps, random, randomized, rng, with_overlaps,
};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r1::{parts, singles_residual};
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::fock::PairOut;
use fb_dlpno_ccsd_gradient::singles::{parts_adjoint, singles_residual_adjoint};

fn zeros(like: &[Vec<f64>]) -> Vec<Vec<f64>> {
    like.iter().map(|x| vec![0.0; x.len()]).collect()
}

fn worst_of(worst: &mut [f64], errors: &[f64]) {
    for (worst, error) in worst.iter_mut().zip(errors) {
        *worst = worst.max(*error);
    }
}

#[test]
fn one_lmos_residual() {
    let system = System::new(6213);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62130);
    let (at, point) = (&system.singles_parts, overlaps(eq));
    let mut worst = [0.0_f64; 3];
    for (i, n) in SINGLE_SIZES.into_iter().enumerate() {
        let f_vo = system.dressed_singles[i].1.vo[..n].to_vec();
        let w = random(rng, n, 1.0);
        let (mut bar, mut f_bar) = (zeros(at), vec![0.0; n]);
        let (mut alone, mut f_alone) = (zeros(at), vec![0.0; n]);
        let mut out = SpacesAdjoint::zeros(bases);
        singles_residual_adjoint(bases, i, at, &w, &mut bar, &mut f_bar, Some(&mut out));
        singles_residual_adjoint(bases, i, at, &w, &mut alone, &mut f_alone, None);
        assert_eq!((&bar, &f_bar), (&alone, &f_alone), "to the bit");

        let value = |bases: &Bases, at: &[Vec<f64>], f_vo: &[f64]| {
            dot(&w, &singles_residual(bases, i, at, f_vo))
        };
        let v = randomized(rng, at, 1.0);
        let of_parts = check(&format!("residual {i}, parts"), at, &v, &bar, |x| {
            value(bases, x, &f_vo)
        });
        let v = random(rng, n, 1.0);
        let of_f = check(&format!("residual {i}, F"), &f_vo, &v, &f_bar, |x| {
            value(bases, at, x)
        });
        let v = system.overlap_direction(rng);
        let of_s = check(&format!("residual {i}, S"), &point, &v, &out, |x| {
            value(&with_overlaps(eq, x).bases, at, &f_vo)
        });
        worst_of(&mut worst, &[of_parts, of_f, of_s]);
    }
    println!("all: residual, in the parts, F, S {worst:?}");
}

/// [`parts_adjoint`] into fresh adjoints.
fn parts_back(
    (blocks, fock): (&PairBlocks, &FockBlocks),
    t: &[f64],
    bar: &[f64],
    with_ov: bool,
) -> (BlocksAdjoint, FockAdjoint, Vec<f64>) {
    let mut to = BlocksAdjoint::of(blocks);
    let mut fock_bar = FockAdjoint::of(blocks);
    let mut t_bar = vec![0.0; t.len()];
    let out = PairOut {
        blocks: &mut to,
        fock: &mut fock_bar,
        t: &mut t_bar,
        with_ov,
    };
    parts_adjoint(blocks, fock, t, bar, out);
    (to, fock_bar, t_bar)
}

/// Every pair, i = j and i ≠ j, weak ones too.
#[test]
fn one_pairs_parts() {
    let system = System::new(62131);
    let rng = &mut rng(62132);
    let mut worst = [0.0_f64; 3];
    for (p, (blocks, fock)) in system.dressed.iter().enumerate() {
        let t = &system.amplitudes.t2[p];
        let w = randomized(rng, &system.singles_parts[p], 1.0);
        let (to, fock_bar, t_bar) = parts_back((blocks, fock), t, &w, true);
        let (mut alone, fock_alone, t_alone) = parts_back((blocks, fock), t, &w, false);
        assert!(alone.ov.iter().all(|&x| x == 0.0));
        alone.ov.clone_from(&to.ov);
        assert_eq!((&alone, &fock_alone, &t_alone), (&to, &fock_bar, &t_bar));
        if PAIR_SIZES[p] == 0 {
            continue;
        }
        let v = randomized(rng, blocks, 1.0);
        let of_b = check(&format!("parts {p}, B"), blocks, &v, &to, |x| {
            dot(&w, &parts(x, fock, t))
        });
        let v = randomized(rng, fock, 1.0);
        let of_f = check(&format!("parts {p}, F"), fock, &v, &fock_bar, |x| {
            dot(&w, &parts(blocks, x, t))
        });
        let v = system.doubles(rng, 1.0).swap_remove(p);
        let of_t = check(&format!("parts {p}, t"), t, &v, &t_bar, |x| {
            dot(&w, &parts(blocks, fock, x))
        });
        worst_of(&mut worst, &[of_b, of_f, of_t]);
    }
    println!("all: parts, in B, F, t {worst:?}");
}

/// Every LMO's residual from every pair's dressed blocks and doubles.
#[test]
fn the_two_composed() {
    let system = System::new(62133);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62134);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let (blocks, focks): (Vec<_>, Vec<_>) = system.dressed.iter().cloned().unzip();
    let w = randomized(rng, &system.amplitudes.t1, 1.0);
    let every = |blocks: &[PairBlocks], focks: &[FockBlocks], t2: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let of = blocks.iter().zip(focks).zip(t2);
        of.map(|((b, f), t)| parts(b, f, t)).collect()
    };
    let f_vo = |i: usize| &system.dressed_singles[i].1.vo[..SINGLE_SIZES[i]];
    let value = |bases: &Bases, blocks: &[_], focks: &[_], t2: &[Vec<f64>]| {
        let at = every(blocks, focks, t2);
        let of = |i: usize| dot(&w[i], &singles_residual(bases, i, &at, f_vo(i)));
        (0..bases.n_lmo).map(of).sum::<f64>()
    };
    let at = every(&blocks, &focks, t2);
    let (mut bar, mut out) = (zeros(&at), SpacesAdjoint::zeros(bases));
    for (i, w) in w.iter().enumerate() {
        let mut f_bar = vec![0.0; w.len()];
        singles_residual_adjoint(bases, i, &at, w, &mut bar, &mut f_bar, Some(&mut out));
    }
    let (mut blocks_bar, mut focks_bar, mut t_bar) = (Vec::new(), Vec::new(), Vec::new());
    for (p, blocks) in blocks.iter().enumerate() {
        let (b, f, t) = parts_back((blocks, &focks[p]), &t2[p], &bar[p], true);
        blocks_bar.push(b);
        focks_bar.push(f);
        t_bar.push(t);
    }
    let v = system.doubles(rng, 1.0);
    let of_t = check("composed, t", t2, &v, &t_bar, |x| {
        value(bases, &blocks, &focks, x)
    });
    let v = randomized(rng, &blocks, 1.0);
    let of_b = check("composed, B", &blocks, &v, &blocks_bar, |x| {
        value(bases, x, &focks, t2)
    });
    let v = randomized(rng, &focks, 1.0);
    let of_f = check("composed, F", &focks, &v, &focks_bar, |x| {
        value(bases, &blocks, x, t2)
    });
    let v = system.overlap_direction(rng);
    let of_s = check("composed, S", &point, &v, &out, |x| {
        value(&with_overlaps(eq, x).bases, &blocks, &focks, t2)
    });
    println!(
        "all: composed, in t, B, F, S {:?}",
        [of_t, of_b, of_f, of_s]
    );
}
