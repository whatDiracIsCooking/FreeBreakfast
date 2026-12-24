//! `own_terms`' adjoints against exact stencils on `common`'s seeded system
//! (#6207), every input of the two terms at every strong pair. The bar is
//! `common::BAR`, 1e-10, rounding over the step: each term is of degree two
//! at most in any one array.

mod common;

use common::{STRONG, System, check, dot, overlaps, randomized, rng, with_overlaps};
use fb_dlpno_ccsd::r2_ladder::ladder_term;
use fb_dlpno_ccsd::r2_ring::exchange_part;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::own_terms::{exchange_part_adjoint, ladder_adjoint};

/// The strong pairs of the seeded system, i = j and i ≠ j among them.
fn strong(system: &System) -> Vec<usize> {
    let list: Vec<usize> = (0..STRONG.len()).filter(|&p| STRONG[p]).collect();
    for diagonal in [true, false] {
        let pairs = &system.equations.bases.pairs;
        assert!(
            list.iter()
                .any(|&p| (pairs[p][0] == pairs[p][1]) == diagonal)
        );
    }
    list
}

#[test]
fn the_ladder() {
    let system = System::new(6207);
    let rng = &mut rng(62070);
    let mut worst = 0.0_f64;
    for p in strong(&system) {
        let (blocks, t) = (&system.dressed[p].0, &system.amplitudes.t2[p]);
        let w = system.doubles(rng, 1.0).swap_remove(p);
        let mut bar = BlocksAdjoint::of(blocks);
        let t_bar = ladder_adjoint(blocks, t, &w, Some(&mut bar));
        assert_eq!(t_bar, ladder_adjoint(blocks, t, &w, None), "to the bit");
        let v = system.doubles(rng, 1.0).swap_remove(p);
        worst = worst.max(check(&format!("ladder {p}, t"), t, &v, &t_bar, |t| {
            dot(&w, &ladder_term(blocks, t))
        }));
        let v = randomized(rng, blocks, 1.0);
        worst = worst.max(check(&format!("ladder {p}, B"), blocks, &v, &bar, |b| {
            dot(&w, &ladder_term(b, t))
        }));
    }
    println!("all: ladder {worst:.1e}");
}

#[test]
fn the_exchange_part() {
    let system = System::new(62071);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62072);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let mut worst = [0.0_f64; 3];
    for p in strong(&system) {
        let blocks = &system.dressed[p].0;
        let w = system.doubles(rng, 1.0).swap_remove(p);
        let mut bar = BlocksAdjoint::of(blocks);
        let mut out = SpacesAdjoint::zeros(bases);
        let zeros = AmplitudesAdjoint::zeros(bases).t2;
        let (mut t_bar, mut alone) = (zeros.clone(), zeros);
        let everything = Some((&mut bar, Some(&mut out)));
        exchange_part_adjoint(bases, p, blocks, t2, &w, &mut t_bar, everything);
        exchange_part_adjoint(bases, p, blocks, t2, &w, &mut alone, None);
        assert_eq!(t_bar, alone, "to the bit");
        // The blocks' without the overlaps', as the iterations ask.
        let mut apart = BlocksAdjoint::of(blocks);
        let no_overlap = Some((&mut apart, None));
        exchange_part_adjoint(bases, p, blocks, t2, &w, &mut alone, no_overlap);
        assert_eq!(apart, bar, "to the bit");

        let v = system.doubles(rng, 1.0);
        let of_t = check(&format!("exchange {p}, t"), t2, &v, &t_bar, |t2| {
            dot(&w, &exchange_part(bases, p, blocks, t2))
        });
        let v = randomized(rng, blocks, 1.0);
        let of_b = check(&format!("exchange {p}, B"), blocks, &v, &bar, |b| {
            dot(&w, &exchange_part(bases, p, b, t2))
        });
        let v = system.overlap_direction(rng);
        let of_s = check(&format!("exchange {p}, S"), &point, &v, &out, |x| {
            let bases = &with_overlaps(eq, x).bases;
            dot(&w, &exchange_part(bases, p, blocks, t2))
        });
        for (worst, error) in worst.iter_mut().zip([of_t, of_b, of_s]) {
            *worst = worst.max(error);
        }
    }
    println!(
        "all: exchange t {:.1e}, B {:.1e}, S {:.1e}",
        worst[0], worst[1], worst[2]
    );
}
