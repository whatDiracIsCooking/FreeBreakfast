//! `fock`'s tangents, forward and reverse, against exact stencils of the
//! functions they differentiate on `common`'s seeded system (#6583): each
//! step alone, and the three composed. Each array of every input is moved
//! alone, and all together. The bar is `common::BAR`, 1e-10, rounding over the
//! step; the highest degree is six, the composed reverse in everything at once
//! with its multiplier.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;
mod moved;

use common::{Arrays, PAIRS, STRONG, System, max_abs, overlaps, randomized, rng, with_overlaps};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_fock::{FockParts, fock_term, hole_fock, parts};
use fb_dlpno_ccsd_gradient::adjoint::{
    AmplitudesAdjoint, BlocksAdjoint, FockAdjoint, SpacesAdjoint,
};
use fb_dlpno_ccsd_gradient::fock::{
    Couplings, CouplingsAdjoint, PairOut, exchange_adjoint, fock_term_adjoint, hole_fock_adjoint,
    parts_adjoint,
};
use fb_dlpno_ccsd_hessian::fock::{
    CouplingsTangent, exchange_adjoint_tangent, fock_term_adjoint_tangent, fock_term_tangent,
    parts_adjoint_tangent, parts_tangent,
};
use moved::{Both, check, owned, worst_of};

fn strong() -> impl Iterator<Item = usize> {
    (0..STRONG.len()).filter(|&p| STRONG[p])
}

fn couplings<'a>(
    parts: &'a [FockParts],
    hole_fock: &'a [f64],
    t2: &'a [Vec<f64>],
) -> Couplings<'a> {
    Couplings {
        parts,
        hole_fock,
        t2,
        f_cut: 0.0,
    }
}

/// What the couplings' reverse writes on.
type Back = (CouplingsAdjoint, Vec<Vec<f64>>, SpacesAdjoint);

fn zeros(bases: &Bases) -> Back {
    (
        CouplingsAdjoint::zeros(bases),
        AmplitudesAdjoint::zeros(bases).t2,
        SpacesAdjoint::zeros(bases),
    )
}

fn listed((bar, t_bar, spaces): &Back) -> Vec<Vec<f64>> {
    owned(&[&bar.parts, &bar.hole_fock, t_bar, spaces])
}

#[test]
fn one_pairs_term() {
    let system = System::new(6583);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(65830);
    let (at, g) = (&system.fock_parts, &system.hole_fock);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let here = couplings(at, g, t2);
    let mut worst = [[0.0_f64; 2]; 2];
    for p in strong() {
        let x = Both(Both(Both(at.clone(), g.clone()), t2.clone()), point.clone());
        let v = Both(
            Both(
                Both(randomized(rng, at, 1.0), randomized(rng, g, 1.0)),
                system.doubles(rng, 1.0),
            ),
            system.overlap_direction(rng),
        );
        let errors = check(
            &format!("term {p}"),
            &x,
            &v,
            |Both(Both(Both(at, g), t2), s)| {
                vec![fock_term(&with_overlaps(eq, s).bases, p, at, g, t2, 0.0)]
            },
            |Both(Both(Both(parts, hole_fock), t2), s_v)| {
                let at_v = CouplingsTangent {
                    parts,
                    hole_fock,
                    t2,
                };
                vec![fock_term_tangent((bases, Some(s_v)), p, (&here, &at_v)).unwrap()]
            },
        );
        worst_of(&mut worst[0], errors);

        let r_bar = system.doubles(rng, 1.0).swap_remove(p);
        let r_bar_v = system.doubles(rng, 1.0).swap_remove(p);
        let errors = check(
            &format!("term {p}, back"),
            &Both(x, r_bar.clone()),
            &Both(v, r_bar_v),
            |Both(Both(Both(Both(at, g), t2), s), r)| {
                let (bases, at) = (&with_overlaps(eq, s).bases, couplings(at, g, t2));
                let mut out = zeros(bases);
                let (bar, t_bar, spaces) = (&mut out.0, &mut out.1, Some(&mut out.2));
                fock_term_adjoint(bases, p, &at, r, bar, t_bar, spaces).unwrap();
                listed(&out)
            },
            |Both(Both(Both(Both(parts, hole_fock), t2), s_v), r_v)| {
                let at_v = CouplingsTangent {
                    parts,
                    hole_fock,
                    t2,
                };
                let run = |bar: &mut _, t_bar: &mut [_], spaces: Option<&mut _>| {
                    let (bases, at) = ((bases, Some(s_v)), (&here, &at_v));
                    let r = [&r_bar[..], r_v];
                    fock_term_adjoint_tangent(bases, p, at, r, bar, t_bar, spaces).unwrap();
                };
                let (mut out, mut alone) = (zeros(bases), zeros(bases));
                run(&mut out.0, &mut out.1, Some(&mut out.2));
                run(&mut alone.0, &mut alone.1, None);
                alone.2.clone_from(&out.2);
                assert_eq!(listed(&alone), listed(&out), "to the bit");
                listed(&out)
            },
        );
        worst_of(&mut worst[1], errors);
    }
    println!("all: term, back {worst:?}");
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

/// Weak pairs too, the empty one among them.
#[test]
fn one_pairs_parts() {
    let system = System::new(65831);
    let rng = &mut rng(65832);
    let mut worst = [[0.0_f64; 2]; 2];
    for (p, (blocks, fock)) in system.dressed.iter().enumerate() {
        let t = &system.amplitudes.t2[p];
        let likes = (BlocksAdjoint::of(blocks), FockAdjoint::of(blocks));
        let x = Both(Both(blocks.clone(), fock.clone()), t.clone());
        let v = Both(
            Both(
                randomized(rng, &likes.0, 1.0),
                randomized(rng, &likes.1, 1.0),
            ),
            system.doubles(rng, 1.0).swap_remove(p),
        );
        let errors = check(
            &format!("parts {p}"),
            &x,
            &v,
            |Both(Both(b, f), t)| owned(&[&parts(b, f, t)]),
            |Both(Both(b_v, f_v), t_v)| owned(&[&parts_tangent((blocks, b_v), f_v, [t, t_v])]),
        );
        worst_of(&mut worst[0], errors);

        let bar = randomized(rng, &system.fock_parts[p], 1.0);
        let errors = check(
            &format!("parts {p}, back"),
            &Both(Both(blocks.clone(), t.clone()), bar.clone()),
            &Both(Both(v.0.0.clone(), v.1.clone()), randomized(rng, &bar, 1.0)),
            |Both(Both(b, t), bar)| {
                let (b, f, t) = pair_back(b, |out| parts_adjoint(b, t, bar, out));
                owned(&[&b, &f, &t])
            },
            |Both(Both(b_v, t_v), bar_v)| {
                let (b, f, t) = pair_back(blocks, |out| {
                    parts_adjoint_tangent((blocks, b_v), [t, t_v], [&bar, bar_v], out);
                });
                owned(&[&b, &f, &t])
            },
        );
        worst_of(&mut worst[1], errors);
    }
    println!("all: parts, back {worst:?}");
}

/// `(ia|jb)` backwards, which the ring's terms and the energy call alone.
#[test]
fn the_exchange_integrals_backwards() {
    let system = System::new(65833);
    let rng = &mut rng(65834);
    let mut worst = [0.0_f64; 2];
    for (p, (blocks, _)) in system.dressed.iter().enumerate() {
        let like = BlocksAdjoint::of(blocks);
        if blocks.n == 0 {
            continue;
        }
        let k_bar = system.doubles(rng, 1.0).swap_remove(p);
        let errors = check(
            &format!("exchange {p}, back"),
            &Both(blocks.clone(), k_bar.clone()),
            &Both(randomized(rng, &like, 1.0), randomized(rng, &k_bar, 1.0)),
            |Both(b, k)| {
                let mut out = like.clone();
                exchange_adjoint(b, k, &mut out);
                owned(&[&out])
            },
            |Both(b_v, k_v)| {
                let mut out = like.clone();
                exchange_adjoint_tangent((blocks, b_v), [&k_bar, k_v], &mut out);
                owned(&[&out])
            },
        );
        worst_of(&mut worst, errors);
    }
    println!("all: exchange back {worst:?}");
}

/// Every pair's dressed blocks, Fock blocks and doubles, and the overlaps.
type Point = Both<Both<Both<Vec<PairBlocks>, Vec<FockBlocks>>, Vec<Vec<f64>>>, SpacesAdjoint>;

/// `r2_fock`'s first two steps.
fn every(blocks: &[PairBlocks], focks: &[FockBlocks], t2: &[Vec<f64>]) -> Vec<FockParts> {
    let of = blocks.iter().zip(focks).zip(t2);
    of.map(|((b, f), t)| parts(b, f, t)).collect()
}

/// The reverse's outputs: every pair's, then the overlaps'.
fn pairs_listed(pairs: &[PairBack], t_bar: &[Vec<f64>], spaces: &SpacesAdjoint) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for ((b, f, t), more) in pairs.iter().zip(t_bar) {
        let mut t = t.clone();
        add(&mut t, 1.0, more);
        out.extend(owned(&[b, f, &t]));
    }
    out.extend(owned(&[spaces]));
    out
}

/// Every strong pair's term from every pair's dressed blocks and doubles,
/// and all of it backwards.
#[test]
fn the_three_composed() {
    let system = System::new(65835);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(65836);
    let t2 = &system.amplitudes.t2;
    let (blocks, focks): (Vec<_>, Vec<_>) = system.dressed.iter().cloned().unzip();
    let at = every(&blocks, &focks, t2);
    let g = hole_fock(bases, &at);
    let here = couplings(&at, &g, t2);
    let parts_v = |b_v: &[BlocksAdjoint], f_v: &[FockAdjoint], t2_v: &[Vec<f64>]| {
        let of = |p: usize| parts_tangent((&blocks[p], &b_v[p]), &f_v[p], [&t2[p], &t2_v[p]]);
        let parts_v: Vec<FockParts> = (0..PAIRS.len()).map(of).collect();
        let g_v = hole_fock(bases, &parts_v);
        (parts_v, g_v)
    };

    let x: Point = Both(
        Both(Both(blocks.clone(), focks.clone()), t2.clone()),
        overlaps(eq),
    );
    let of = |b: &PairBlocks| {
        (
            randomized(rng, &BlocksAdjoint::of(b), 1.0),
            randomized(rng, &FockAdjoint::of(b), 1.0),
        )
    };
    let (blocks_v, focks_v): (Vec<_>, Vec<_>) = blocks.iter().map(of).unzip();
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
            let g = hole_fock(bases, &at);
            strong()
                .map(|p| fock_term(bases, p, &at, &g, t2, 0.0))
                .collect()
        },
        |Both(Both(Both(b_v, f_v), t2_v), s_v)| {
            let (parts_v, g_v) = parts_v(b_v, f_v, t2_v);
            let at_v = CouplingsTangent {
                parts: &parts_v,
                hole_fock: &g_v,
                t2: t2_v,
            };
            let of = |p| fock_term_tangent((bases, Some(s_v)), p, (&here, &at_v)).unwrap();
            strong().map(of).collect()
        },
    );

    let r_bar = system.doubles(rng, 1.0);
    let r_bar_v = system.doubles(rng, 1.0);
    // The adjoint of the couplings at the point, which the parts' tangent
    // reads.
    let mut first = zeros(bases);
    for p in strong() {
        let (bar, t_bar) = (&mut first.0, &mut first.1);
        fock_term_adjoint(bases, p, &here, &r_bar[p], bar, t_bar, None).unwrap();
    }
    hole_fock_adjoint(bases, &mut first.0);
    let back = check(
        "composed, back",
        &Both(x, r_bar.clone()),
        &Both(v, r_bar_v),
        |Both(Both(Both(Both(b, f), t2), s), r_bar)| {
            let (bases, at) = (&with_overlaps(eq, s).bases, every(b, f, t2));
            let g = hole_fock(bases, &at);
            let at = couplings(&at, &g, t2);
            let (mut bar, mut t_bar, mut out) = zeros(bases);
            for p in strong() {
                let to = Some(&mut out);
                fock_term_adjoint(bases, p, &at, &r_bar[p], &mut bar, &mut t_bar, to).unwrap();
            }
            hole_fock_adjoint(bases, &mut bar);
            let of = |(p, b): (usize, &PairBlocks)| {
                pair_back(b, |out| parts_adjoint(b, &t2[p], &bar.parts[p], out))
            };
            let pairs: Vec<PairBack> = b.iter().enumerate().map(of).collect();
            pairs_listed(&pairs, &t_bar, &out)
        },
        |Both(Both(Both(Both(b_v, f_v), t2_v), s_v), r_bar_v)| {
            let (parts_v, g_v) = parts_v(b_v, f_v, t2_v);
            let at_v = CouplingsTangent {
                parts: &parts_v,
                hole_fock: &g_v,
                t2: t2_v,
            };
            let (mut bar_v, mut t_bar, mut out) = zeros(bases);
            for p in strong() {
                let (bases, at) = ((bases, Some(s_v)), (&here, &at_v));
                let (r, to) = ([&r_bar[p][..], &r_bar_v[p]], Some(&mut out));
                fock_term_adjoint_tangent(bases, p, at, r, &mut bar_v, &mut t_bar, to).unwrap();
            }
            hole_fock_adjoint(bases, &mut bar_v);
            let of = |(p, b): (usize, &PairBlocks)| {
                let (t, bar) = ([&t2[p][..], &t2_v[p]], [&first.0.parts[p], &bar_v.parts[p]]);
                pair_back(b, |out| parts_adjoint_tangent((b, &b_v[p]), t, bar, out))
            };
            let pairs: Vec<PairBack> = blocks.iter().enumerate().map(of).collect();
            pairs_listed(&pairs, &t_bar, &out)
        },
    );
    println!("all: composed {forward:?}, back {back:?}");
}

#[test]
fn a_cut_coupling_is_refused() {
    let system = System::new(65837);
    let bases = &system.equations.bases;
    let (parts, hole_fock, t2) = (&system.fock_parts, &system.hole_fock, &system.amplitudes.t2);
    let at = Couplings {
        parts,
        hole_fock,
        t2,
        f_cut: 1e-5,
    };
    let at_v = CouplingsTangent {
        parts,
        hole_fock,
        t2,
    };
    let (bases, at) = ((bases, None), (&at, &at_v));
    let forward = fock_term_tangent(bases, 0, at).unwrap_err();
    let (mut bar, mut t_bar, _) = zeros(bases.0);
    let r = [&t2[0][..], &t2[0]];
    let back = fock_term_adjoint_tangent(bases, 0, at, r, &mut bar, &mut t_bar, None);
    for error in [forward, back.unwrap_err()] {
        assert!(error.to_string().contains("f_cut"));
    }
    assert!(bar.parts.arrays().iter().all(|x| max_abs(x) == 0.0));
}
