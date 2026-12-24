//! `own_terms`' tangents, forward and reverse, against exact stencils of the
//! functions they differentiate on `common`'s seeded system (#6582), at every
//! strong pair: each array of every input moved alone, and all together. The
//! bar is `common::BAR`, 1e-10, rounding over the step; the highest degree is
//! five, the exchange part's reverse with everything moved.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;
mod moved;

use common::{STRONG, System, overlaps, randomized, rng, with_overlaps};
use fb_dlpno_ccsd::r2_ladder::ladder_term;
use fb_dlpno_ccsd::r2_ring::exchange_part;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::own_terms::{exchange_part_adjoint, ladder_adjoint};
use fb_dlpno_ccsd_hessian::own_terms::{
    exchange_part_adjoint_tangent, exchange_part_tangent, ladder_adjoint_tangent, ladder_tangent,
};
use moved::{Both, check, owned, worst_of};

fn strong() -> impl Iterator<Item = usize> {
    (0..STRONG.len()).filter(|&p| STRONG[p])
}

#[test]
fn the_ladder() {
    let system = System::new(6582);
    let rng = &mut rng(65820);
    let mut worst = [[0.0_f64; 2]; 2];
    for p in strong() {
        let (blocks, t) = (&system.dressed[p].0, &system.amplitudes.t2[p]);
        let like = BlocksAdjoint::of(blocks);
        let mut doubles = || system.doubles(rng, 1.0).swap_remove(p);
        let (r_bar, t_v, r_bar_v) = (doubles(), doubles(), doubles());
        let b_v = randomized(rng, &like, 1.0);

        let x = Both(blocks.clone(), t.clone());
        let v = Both(b_v.clone(), t_v.clone());
        let errors = check(
            &format!("ladder {p}"),
            &x,
            &v,
            |Both(b, t)| vec![ladder_term(b, t)],
            |Both(b_v, t_v)| vec![ladder_tangent((blocks, b_v), [t, t_v])],
        );
        worst_of(&mut worst[0], errors);

        let errors = check(
            &format!("ladder {p}, back"),
            &Both(x, r_bar.clone()),
            &Both(v, r_bar_v.clone()),
            |Both(Both(b, t), r)| {
                let mut bar = like.clone();
                let t_bar = ladder_adjoint(b, t, r, Some(&mut bar));
                owned(&[&t_bar, &bar])
            },
            |Both(Both(b_v, t_v), r_v)| {
                let (b, t, r, mut bar) = (
                    (blocks, b_v),
                    [&t[..], t_v],
                    [&r_bar[..], r_v],
                    like.clone(),
                );
                let t_bar = ladder_adjoint_tangent(b, t, r, Some(&mut bar));
                assert_eq!(t_bar, ladder_adjoint_tangent(b, t, r, None), "to the bit");
                owned(&[&t_bar, &bar])
            },
        );
        worst_of(&mut worst[1], errors);
    }
    println!("all: ladder, back {worst:?}");
}

#[test]
fn the_exchange_part() {
    let system = System::new(65821);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(65822);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let mut worst = [[0.0_f64; 2]; 2];
    for p in strong() {
        let blocks = &system.dressed[p].0;
        let like = BlocksAdjoint::of(blocks);
        let r_bar = system.doubles(rng, 1.0).swap_remove(p);
        let r_bar_v = system.doubles(rng, 1.0).swap_remove(p);
        let x = Both(Both(blocks.clone(), t2.clone()), point.clone());
        let v = Both(
            Both(randomized(rng, &like, 1.0), system.doubles(rng, 1.0)),
            system.overlap_direction(rng),
        );
        let errors = check(
            &format!("exchange {p}"),
            &x,
            &v,
            |Both(Both(b, t2), s)| vec![exchange_part(&with_overlaps(eq, s).bases, p, b, t2)],
            |Both(Both(b_v, t2_v), s_v)| {
                let (blocks, t2) = ((blocks, b_v), [&t2[..], t2_v]);
                vec![exchange_part_tangent((bases, Some(s_v)), p, blocks, t2)]
            },
        );
        worst_of(&mut worst[0], errors);

        let zeros = (
            AmplitudesAdjoint::zeros(bases).t2,
            like,
            SpacesAdjoint::zeros(bases),
        );
        let errors = check(
            &format!("exchange {p}, back"),
            &Both(x, r_bar.clone()),
            &Both(v, r_bar_v),
            |Both(Both(Both(b, t2), s), r)| {
                let bases = &with_overlaps(eq, s).bases;
                let (mut t_bar, mut bar, mut out) = zeros.clone();
                let to = Some((&mut bar, Some(&mut out)));
                exchange_part_adjoint(bases, p, b, t2, r, &mut t_bar, to);
                owned(&[&t_bar, &bar, &out])
            },
            |Both(Both(Both(b_v, t2_v), s_v), r_v)| {
                let (bases, blocks) = ((bases, Some(s_v)), (blocks, b_v));
                let (t2, r) = ([&t2[..], t2_v], [&r_bar[..], r_v]);
                let (mut t_bar, mut bar, mut out) = zeros.clone();
                let to = Some((&mut bar, Some(&mut out)));
                exchange_part_adjoint_tangent(bases, p, blocks, t2, r, &mut t_bar, to);
                let (mut alone, mut apart, _) = zeros.clone();
                exchange_part_adjoint_tangent(bases, p, blocks, t2, r, &mut alone, None);
                assert_eq!(t_bar, alone, "to the bit");
                let to = Some((&mut apart, None));
                exchange_part_adjoint_tangent(bases, p, blocks, t2, r, &mut alone, to);
                assert_eq!(bar, apart, "to the bit");
                owned(&[&t_bar, &bar, &out])
            },
        );
        worst_of(&mut worst[1], errors);

        // Overlaps held still are overlaps with a zero tangent.
        let v = system.doubles(rng, 1.0);
        let b_v = randomized(rng, &zeros.1, 1.0);
        let with = |s_v| exchange_part_tangent((bases, s_v), p, (blocks, &b_v), [t2, &v]);
        let (still, zero) = (with(None), with(Some(&zeros.2)));
        assert_eq!(still, zero, "overlaps held still");
    }
    println!("all: exchange, back {worst:?}");
}
