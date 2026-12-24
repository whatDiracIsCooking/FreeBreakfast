//! `fock`'s adjoints against exact stencils on `common`'s seeded system
//! (#6209): each step alone, and the three composed. The bar is
//! `common::BAR`, 1e-10, rounding over the step: the composed term is of
//! degree three in the doubles, and each step of degree two at most in any
//! one array.

mod common;

use common::{Arrays, STRONG, System, check, dot, overlaps, randomized, rng, with_overlaps};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_fock::{FockParts, fock_term, hole_fock, parts};
use fb_dlpno_ccsd_gradient::adjoint::{
    AmplitudesAdjoint, BlocksAdjoint, FockAdjoint, SpacesAdjoint,
};
use fb_dlpno_ccsd_gradient::fock::{
    Couplings, CouplingsAdjoint, PairOut, fock_term_adjoint, hole_fock_adjoint, parts_adjoint,
};

fn strong() -> impl Iterator<Item = usize> {
    (0..STRONG.len()).filter(|&p| STRONG[p])
}

fn worst_of(worst: &mut [f64], errors: &[f64]) {
    for (worst, error) in worst.iter_mut().zip(errors) {
        *worst = worst.max(*error);
    }
}

#[test]
fn one_pairs_term() {
    let system = System::new(6209);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62090);
    let (at, g) = (&system.fock_parts, &system.hole_fock);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let couplings = Couplings {
        parts: at,
        hole_fock: g,
        t2,
        f_cut: 0.0,
    };
    let mut worst = [0.0_f64; 4];
    for p in strong() {
        let w = system.doubles(rng, 1.0).swap_remove(p);
        let mut bar = CouplingsAdjoint::zeros(bases);
        let mut alone = bar.clone();
        let mut t_bar = AmplitudesAdjoint::zeros(bases).t2;
        let mut t_alone = t_bar.clone();
        let mut out = SpacesAdjoint::zeros(bases);
        let spaces = Some(&mut out);
        fock_term_adjoint(bases, p, &couplings, &w, &mut bar, &mut t_bar, spaces).unwrap();
        fock_term_adjoint(bases, p, &couplings, &w, &mut alone, &mut t_alone, None).unwrap();
        assert_eq!(t_bar, t_alone, "to the bit");
        assert_eq!(bar.parts.arrays(), alone.parts.arrays(), "to the bit");
        assert_eq!(bar.hole_fock, alone.hole_fock, "to the bit");

        let value = |bases: &Bases, at: &[FockParts], g: &[f64], t2: &[Vec<f64>]| {
            dot(&w, &fock_term(bases, p, at, g, t2, 0.0))
        };
        let v = randomized(rng, at, 1.0);
        let of_parts = check(&format!("term {p}, parts"), at, &v, &bar.parts, |x| {
            value(bases, x, g, t2)
        });
        let v = randomized(rng, g, 1.0);
        let of_g = check(&format!("term {p}, G"), g, &v, &bar.hole_fock, |x| {
            value(bases, at, x, t2)
        });
        let v = system.doubles(rng, 1.0);
        let of_t = check(&format!("term {p}, t"), t2, &v, &t_bar, |x| {
            value(bases, at, g, x)
        });
        let v = system.overlap_direction(rng);
        let of_s = check(&format!("term {p}, S"), &point, &v, &out, |x| {
            value(&with_overlaps(eq, x).bases, at, g, t2)
        });
        worst_of(&mut worst, &[of_parts, of_g, of_t, of_s]);
    }
    println!("all: term, in parts, G, t, S {worst:?}");
}

#[test]
fn the_hole_matrix() {
    let system = System::new(62091);
    let bases = &system.equations.bases;
    let rng = &mut rng(62092);
    let w = randomized(rng, &system.hole_fock, 1.0);
    let mut bar = CouplingsAdjoint::zeros(bases);
    bar.hole_fock.clone_from(&w);
    hole_fock_adjoint(bases, &mut bar);
    let v = randomized(rng, &system.fock_parts, 1.0);
    check("hole_fock", &system.fock_parts, &v, &bar.parts, |x| {
        dot(&w, &hole_fock(bases, x))
    });
}

/// [`parts_adjoint`] into fresh adjoints.
fn parts_back(
    blocks: &PairBlocks,
    t: &[f64],
    bar: &FockParts,
    with_ov: bool,
) -> (BlocksAdjoint, FockAdjoint, Vec<f64>) {
    let mut to = BlocksAdjoint::of(blocks);
    let mut fock = FockAdjoint::of(blocks);
    let mut t_bar = vec![0.0; t.len()];
    let out = PairOut {
        blocks: &mut to,
        fock: &mut fock,
        t: &mut t_bar,
        with_ov,
    };
    parts_adjoint(blocks, t, bar, out);
    (to, fock, t_bar)
}

fn dots(w: &FockParts, x: &FockParts) -> f64 {
    let both = w.arrays().into_iter().zip(x.arrays());
    both.map(|(w, x)| dot(w, x)).sum()
}

/// Weak pairs too, the empty one among them.
#[test]
fn one_pairs_parts() {
    let system = System::new(62093);
    let rng = &mut rng(62094);
    let mut worst = [0.0_f64; 3];
    for (p, (blocks, fock)) in system.dressed.iter().enumerate() {
        let t = &system.amplitudes.t2[p];
        let w = randomized(rng, &system.fock_parts[p], 1.0);
        let (to, fock_bar, t_bar) = parts_back(blocks, t, &w, true);
        let (mut alone, fock_alone, t_alone) = parts_back(blocks, t, &w, false);
        assert!(alone.ov.iter().all(|&x| x == 0.0));
        alone.ov.clone_from(&to.ov);
        assert_eq!((&alone, &fock_alone, &t_alone), (&to, &fock_bar, &t_bar));

        let value = |b: &PairBlocks, f: &FockBlocks, t: &[f64]| dots(&w, &parts(b, f, t));
        let v = randomized(rng, blocks, 1.0);
        let of_b = check(&format!("parts {p}, B"), blocks, &v, &to, |x| {
            value(x, fock, t)
        });
        let v = randomized(rng, fock, 1.0);
        let of_f = check(&format!("parts {p}, F"), fock, &v, &fock_bar, |x| {
            value(blocks, x, t)
        });
        let mut of_t = 0.0;
        if !t.is_empty() {
            let v = system.doubles(rng, 1.0).swap_remove(p);
            of_t = check(&format!("parts {p}, t"), t, &v, &t_bar, |x| {
                value(blocks, fock, x)
            });
        }
        worst_of(&mut worst, &[of_b, of_f, of_t]);
    }
    println!("all: parts, in B, F, t {worst:?}");
}

/// Every strong pair's term from every pair's dressed blocks and doubles.
#[test]
fn the_three_composed() {
    let system = System::new(62095);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(62096);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let (blocks, focks): (Vec<_>, Vec<_>) = system.dressed.iter().cloned().unzip();
    let w = system.doubles(rng, 1.0);
    let every = |blocks: &[PairBlocks], focks: &[FockBlocks], t2: &[Vec<f64>]| -> Vec<FockParts> {
        let of = blocks.iter().zip(focks).zip(t2);
        of.map(|((b, f), t)| parts(b, f, t)).collect()
    };
    let value = |bases: &Bases, blocks: &[_], focks: &[_], t2: &[Vec<f64>]| {
        let at = every(blocks, focks, t2);
        let g = hole_fock(bases, &at);
        let term = |p: usize| dot(&w[p], &fock_term(bases, p, &at, &g, t2, 0.0));
        strong().map(term).sum::<f64>()
    };

    let at = every(&blocks, &focks, t2);
    let couplings = Couplings {
        parts: &at,
        hole_fock: &hole_fock(bases, &at),
        t2,
        f_cut: 0.0,
    };
    let mut bar = CouplingsAdjoint::zeros(bases);
    let mut t_bar = AmplitudesAdjoint::zeros(bases).t2;
    let mut out = SpacesAdjoint::zeros(bases);
    // Two accumulators, summed as the threads' are.
    for p in strong() {
        let mut one = CouplingsAdjoint::zeros(bases);
        let spaces = Some(&mut out);
        fock_term_adjoint(bases, p, &couplings, &w[p], &mut one, &mut t_bar, spaces).unwrap();
        bar.add(&one);
    }
    hole_fock_adjoint(bases, &mut bar);
    let (mut blocks_bar, mut focks_bar) = (Vec::new(), Vec::new());
    for (p, blocks) in blocks.iter().enumerate() {
        let (b, f, t) = parts_back(blocks, &t2[p], &bar.parts[p], true);
        blocks_bar.push(b);
        focks_bar.push(f);
        fb_dlpno_ccsd::linalg::add(&mut t_bar[p], 1.0, &t);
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

#[test]
fn a_cut_coupling_is_refused() {
    let system = System::new(62097);
    let bases = &system.equations.bases;
    let couplings = Couplings {
        parts: &system.fock_parts,
        hole_fock: &system.hole_fock,
        t2: &system.amplitudes.t2,
        f_cut: 1e-5,
    };
    let mut bar = CouplingsAdjoint::zeros(bases);
    let mut t_bar = AmplitudesAdjoint::zeros(bases).t2;
    let w = &system.amplitudes.t2[0];
    let answer = fock_term_adjoint(bases, 0, &couplings, w, &mut bar, &mut t_bar, None);
    assert!(answer.unwrap_err().to_string().contains("f_cut"));
}
