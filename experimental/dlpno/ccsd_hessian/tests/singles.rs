//! `singles`' tangents, forward and reverse, against exact stencils of the
//! functions they differentiate on `common`'s seeded system (#6586): each
//! step alone, and the two composed. Each array of every input is moved
//! alone, and all together. The bar is `common::BAR`, 1e-10, rounding over the
//! step; the highest degree is four, the composed reverse in everything at
//! once with its multiplier.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;
mod moved;

use common::{
    PAIR_SIZES, SINGLE_SIZES, System, max_abs, overlaps, random, randomized, rng, with_overlaps,
};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r1::{parts, singles_residual};
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, FockAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::fock::PairOut;
use fb_dlpno_ccsd_gradient::singles::{parts_adjoint, singles_residual_adjoint};
use fb_dlpno_ccsd_hessian::singles::{
    parts_adjoint_tangent, parts_tangent, singles_residual_adjoint_tangent,
    singles_residual_tangent,
};
use moved::{Both, check, owned, worst_of};

fn zeros(like: &[Vec<f64>]) -> Vec<Vec<f64>> {
    like.iter().map(|x| vec![0.0; x.len()]).collect()
}

#[test]
fn one_lmos_residual() {
    let system = System::new(6586);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(65860);
    let (at, point) = (&system.singles_parts, overlaps(eq));
    let mut worst = [[0.0_f64; 2]; 2];
    for (i, n) in SINGLE_SIZES.into_iter().enumerate() {
        let f_vo = system.dressed_singles[i].1.vo[..n].to_vec();
        let v = Both(
            Both(randomized(rng, at, 1.0), random(rng, n, 1.0)),
            system.overlap_direction(rng),
        );
        let errors = check(
            &format!("residual {i}"),
            &Both(Both(at.clone(), f_vo), point.clone()),
            &v,
            |Both(Both(at, f), s)| vec![singles_residual(&with_overlaps(eq, s).bases, i, at, f)],
            |Both(Both(at_v, f_v), s_v)| {
                let bases = (bases, Some(s_v));
                vec![singles_residual_tangent(bases, i, [at, at_v], f_v)]
            },
        );
        worst_of(&mut worst[0], errors);

        let r_bar = random(rng, n, 1.0);
        let r_bar_v = random(rng, n, 1.0);
        let none = (zeros(at), vec![0.0; n], SpacesAdjoint::zeros(bases));
        let errors = check(
            &format!("residual {i}, back"),
            &Both(Both(at.clone(), point.clone()), r_bar.clone()),
            &Both(Both(v.0.0, v.1), r_bar_v),
            |Both(Both(at, s), r)| {
                let bases = &with_overlaps(eq, s).bases;
                let (mut bar, mut f_bar, mut out) = none.clone();
                singles_residual_adjoint(bases, i, at, r, &mut bar, &mut f_bar, Some(&mut out));
                owned(&[&bar, &f_bar, &out])
            },
            |Both(Both(at_v, s_v), r_v)| {
                let run = |bar: &mut [_], f_bar: &mut [f64], out: Option<&mut _>| {
                    let (bases, at) = ((bases, Some(s_v)), [&at[..], at_v]);
                    let r = [&r_bar[..], r_v];
                    singles_residual_adjoint_tangent(bases, i, at, r, bar, f_bar, out);
                };
                let (mut bar, mut f_bar, mut out) = none.clone();
                run(&mut bar, &mut f_bar, Some(&mut out));
                let (mut alone, mut f_alone, _) = none.clone();
                run(&mut alone, &mut f_alone, None);
                assert_eq!((&alone, &f_alone), (&bar, &f_bar), "to the bit");
                owned(&[&bar, &f_bar, &out])
            },
        );
        worst_of(&mut worst[1], errors);
    }
    println!("all: residual, back {worst:?}");
}

/// What a pair's parts' reverse writes on.
type PairBack = (BlocksAdjoint, FockAdjoint, Vec<f64>);

/// `run` into a pair's fresh adjoints, with and without `B̄_kc`.
fn pair_back(blocks: &PairBlocks, run: impl Fn(PairOut<'_>)) -> PairBack {
    let of = |with_ov| {
        let mut to = BlocksAdjoint::of(blocks);
        let mut fock = FockAdjoint::of(blocks);
        let mut t = vec![0.0; blocks.n * blocks.n];
        run(PairOut {
            blocks: &mut to,
            fock: &mut fock,
            t: &mut t,
            with_ov,
        });
        (to, fock, t)
    };
    let (out, mut alone) = (of(true), of(false));
    assert_eq!(max_abs(&alone.0.ov), 0.0);
    alone.0.ov.clone_from(&out.0.ov);
    assert_eq!(alone, out, "to the bit");
    out
}

/// Every pair with an orbital, i = j and i ≠ j, weak ones too.
#[test]
fn one_pairs_parts() {
    let system = System::new(65861);
    let rng = &mut rng(65862);
    let mut worst = [[0.0_f64; 2]; 2];
    for (p, (blocks, fock)) in system.dressed.iter().enumerate() {
        let t = &system.amplitudes.t2[p];
        if PAIR_SIZES[p] == 0 {
            let still = (BlocksAdjoint::of(blocks), FockAdjoint::of(blocks));
            let none = parts_tangent((blocks, &still.0), (fock, &still.1), [t, t]);
            assert!(none.is_empty());
            continue;
        }
        let x = Both(Both(blocks.clone(), fock.clone()), t.clone());
        let v = Both(
            Both(
                randomized(rng, &BlocksAdjoint::of(blocks), 1.0),
                randomized(rng, &FockAdjoint::of(blocks), 1.0),
            ),
            system.doubles(rng, 1.0).swap_remove(p),
        );
        let errors = check(
            &format!("parts {p}"),
            &x,
            &v,
            |Both(Both(b, f), t)| vec![parts(b, f, t)],
            |Both(Both(b_v, f_v), t_v)| vec![parts_tangent((blocks, b_v), (fock, f_v), [t, t_v])],
        );
        worst_of(&mut worst[0], errors);

        let bar = randomized(rng, &system.singles_parts[p], 1.0);
        let bar_v = randomized(rng, &bar, 1.0);
        let errors = check(
            &format!("parts {p}, back"),
            &Both(x, bar.clone()),
            &Both(v, bar_v),
            |Both(Both(Both(b, f), t), bar)| {
                let (b, f, t) = pair_back(b, |out| parts_adjoint(b, f, t, bar, out));
                owned(&[&b, &f, &t])
            },
            |Both(Both(Both(b_v, f_v), t_v), bar_v)| {
                let (b, f, t) = pair_back(blocks, |out| {
                    let (blocks, fock) = ((blocks, b_v), (fock, f_v));
                    parts_adjoint_tangent(blocks, fock, [t, t_v], [&bar, bar_v], out);
                });
                owned(&[&b, &f, &t])
            },
        );
        worst_of(&mut worst[1], errors);
    }
    println!("all: parts, back {worst:?}");
}

/// Every LMO's residual from every pair's dressed blocks and doubles, and all
/// of it backwards.
#[test]
fn the_two_composed() {
    let system = System::new(65863);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(65864);
    let t2 = &system.amplitudes.t2;
    let (blocks, focks): (Vec<_>, Vec<_>) = system.dressed.iter().cloned().unzip();
    let every = |blocks: &[PairBlocks], focks: &[FockBlocks], t2: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let of = blocks.iter().zip(focks).zip(t2);
        of.map(|((b, f), t)| parts(b, f, t)).collect()
    };
    let every_v = |b_v: &[BlocksAdjoint], f_v: &[FockAdjoint], t2_v: &[Vec<f64>]| -> Vec<_> {
        let of = |p: usize| {
            let (blocks, fock) = ((&blocks[p], &b_v[p]), (&focks[p], &f_v[p]));
            parts_tangent(blocks, fock, [&t2[p], &t2_v[p]])
        };
        (0..blocks.len()).map(of).collect()
    };
    let at = every(&blocks, &focks, t2);
    // F̃_ai of the second set, a constant here.
    let f_vo = |i: usize| &system.dressed_singles[i].1.vo[..SINGLE_SIZES[i]];

    let of = |b: &PairBlocks| {
        (
            randomized(rng, &BlocksAdjoint::of(b), 1.0),
            randomized(rng, &FockAdjoint::of(b), 1.0),
        )
    };
    let (blocks_v, focks_v): (Vec<_>, Vec<_>) = blocks.iter().map(of).unzip();
    let x = Both(
        Both(Both(blocks.clone(), focks.clone()), t2.clone()),
        overlaps(eq),
    );
    let v = Both(
        Both(Both(blocks_v, focks_v), system.doubles(rng, 1.0)),
        system.overlap_direction(rng),
    );
    let forward = check(
        "composed",
        &x,
        &v,
        |Both(Both(Both(b, f), t2), s)| {
            let (bases, at) = (&with_overlaps(eq, s).bases, every(b, f, t2));
            let of = |i| singles_residual(bases, i, &at, f_vo(i));
            (0..bases.n_lmo).map(of).collect()
        },
        |Both(Both(Both(b_v, f_v), t2_v), s_v)| {
            let at_v = every_v(b_v, f_v, t2_v);
            let of = |i: usize| {
                let still = vec![0.0; SINGLE_SIZES[i]];
                singles_residual_tangent((bases, Some(s_v)), i, [&at, &at_v], &still)
            };
            (0..bases.n_lmo).map(of).collect()
        },
    );

    let lambda = randomized(rng, &system.amplitudes.t1, 1.0);
    let lambda_v = randomized(rng, &lambda, 1.0);
    let onto_parts = |bases: &Bases, at: &[Vec<f64>], lambda: &[Vec<f64>]| {
        let (mut bar, mut out) = (zeros(at), SpacesAdjoint::zeros(bases));
        for (i, r) in lambda.iter().enumerate() {
            let (mut f_bar, to) = (vec![0.0; r.len()], Some(&mut out));
            singles_residual_adjoint(bases, i, at, r, &mut bar, &mut f_bar, to);
        }
        (bar, out)
    };
    let listed = |pairs: &[PairBack], out: &SpacesAdjoint| -> Vec<Vec<f64>> {
        let pairs = pairs.iter().flat_map(|(b, f, t)| owned(&[b, f, t]));
        pairs.chain(owned(&[out])).collect()
    };
    let (bar, _) = onto_parts(bases, &at, &lambda);
    let back = check(
        "composed, back",
        &Both(x, lambda.clone()),
        &Both(v, lambda_v),
        |Both(Both(Both(Both(b, f), t2), s), lambda)| {
            let (bases, at) = (&with_overlaps(eq, s).bases, every(b, f, t2));
            let (bar, out) = onto_parts(bases, &at, lambda);
            let of = |p: usize| {
                let (b, f) = (&b[p], &f[p]);
                pair_back(b, |out| parts_adjoint(b, f, &t2[p], &bar[p], out))
            };
            let pairs: Vec<PairBack> = (0..at.len()).map(of).collect();
            listed(&pairs, &out)
        },
        |Both(Both(Both(Both(b_v, f_v), t2_v), s_v), lambda_v)| {
            let at_v = every_v(b_v, f_v, t2_v);
            let (mut bar_v, mut out) = (zeros(&at), SpacesAdjoint::zeros(bases));
            for (i, (r, r_v)) in lambda.iter().zip(lambda_v).enumerate() {
                let (mut f_bar, to) = (vec![0.0; r.len()], Some(&mut out));
                let (bases, at, r) = ((bases, Some(s_v)), [&at[..], &at_v], [&r[..], r_v]);
                singles_residual_adjoint_tangent(bases, i, at, r, &mut bar_v, &mut f_bar, to);
            }
            let of = |p: usize| {
                let (b, f) = ((&blocks[p], &b_v[p]), (&focks[p], &f_v[p]));
                let (t, bar) = ([&t2[p][..], &t2_v[p]], [&bar[p][..], &bar_v[p]]);
                pair_back(b.0, |out| parts_adjoint_tangent(b, f, t, bar, out))
            };
            let pairs: Vec<PairBack> = (0..at.len()).map(of).collect();
            listed(&pairs, &out)
        },
    );
    println!("all: composed {forward:?}, back {back:?}");
}
