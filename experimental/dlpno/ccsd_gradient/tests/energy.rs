//! `energy`'s adjoints on `common`'s seeded system (#6215).
//!
//! A strong pair's energy against the exact stencil, at `common::BAR`, 1e-10:
//! it is a polynomial, of degree two at most in any one array.
//!
//! A weak pair's amplitudes against a four-point difference in K, the whole
//! Fock block f and `F_ii`, `F_jj`, the forward taken in f's eigenbasis. They
//! are not polynomial: `t = −k / Δ`, and a move h of f along a unit direction
//! moves Δ by at most 2h. For `1 / (Δ + 2h)` the stencil's error is
//! `h⁴ f⁽⁵⁾ / 30`, `64 (h / Δ)⁴` of the derivative; every Δ is above 1,
//! asserted, so at [`STEP`] it is at most 1.1e-9, and rounding over the step
//! 1e-13. The bar is the issue's, 1e-8.

mod common;

use common::{PAIR_SIZES, PAIRS, STRONG, System, central, check, dot, max_abs, overlaps, random};
use common::{randomized, rng, symmetric, with_overlaps};
use fb_dlpno_ccsd::linalg::{add, eigh, matmul};
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::energy::{pair_energy_adjoint, weak_adjoint};
use fb_dlpno_mp2::pno::amplitudes;

const WEAK_BAR: f64 = 1e-8;
const STEP: f64 = 2e-3;

#[test]
fn a_strong_pairs_energy() {
    let system = System::new(6215);
    let eq = &system.equations;
    let rng = &mut rng(62150);
    let (t, point) = (&system.amplitudes, overlaps(eq));
    let mut worst = [0.0_f64; 3];
    for (p, strong) in STRONG.into_iter().enumerate() {
        let blocks = &eq.pairs[p].0;
        let mut t_bar = AmplitudesAdjoint::zeros(&eq.bases);
        let mut alone = t_bar.clone();
        let mut bar = BlocksAdjoint::of(blocks);
        let mut out = SpacesAdjoint::zeros(&eq.bases);
        pair_energy_adjoint(eq, p, t, &mut t_bar, Some((&mut bar, &mut out)));
        pair_energy_adjoint(eq, p, t, &mut alone, None);
        assert_eq!(t_bar, alone, "to the bit");
        if !strong {
            assert_eq!(t_bar, AmplitudesAdjoint::zeros(&eq.bases));
            assert_eq!(bar, BlocksAdjoint::of(blocks));
            continue;
        }
        let mut v = randomized(rng, t, 1.0);
        v.t2 = system.doubles(rng, 1.0);
        let of_t = check(&format!("energy {p}, t"), t, &v, &t_bar, |t| {
            eq.pair_energy(p, t)
        });
        let v = randomized(rng, blocks, 1.0);
        let of_b = check(&format!("energy {p}, B"), blocks, &v, &bar, |b| {
            let mut eq = eq.clone();
            eq.exchange[p] = b.exchange();
            eq.pair_energy(p, t)
        });
        let v = system.overlap_direction(rng);
        let of_s = check(&format!("energy {p}, S"), &point, &v, &out, |x| {
            with_overlaps(eq, x).pair_energy(p, t)
        });
        for (worst, error) in worst.iter_mut().zip([of_t, of_b, of_s]) {
            *worst = worst.max(error);
        }
    }
    println!("all: energy, in t, B, S {worst:?}");
}

/// `t` of `k + f t + t f − shift t = 0`, in f's eigenbasis and back.
fn solved(k: &[f64], f: &[f64], shift: f64) -> Vec<f64> {
    let n = k.len().isqrt();
    let d = (n, n);
    let (e, u) = eigh(f, n).unwrap();
    let within = |x: &[f64], transpose: bool| {
        let half = matmul(&u, d, transpose, x, d, false);
        matmul(&half, d, false, &u, d, !transpose)
    };
    let t = amplitudes(&within(k, true), &e, 0.5 * shift, 0.5 * shift);
    within(&t, false)
}

/// In every pair's space, i ≠ j, whatever its class: the map is the space's
/// alone, and 02's has two orbitals.
#[test]
fn a_weak_pairs_amplitudes() {
    let system = System::new(62151);
    let eq = &system.equations;
    let rng = &mut rng(62152);
    let mut worst = [0.0_f64; 3];
    for (p, [i, j]) in PAIRS.into_iter().enumerate() {
        let n = PAIR_SIZES[p];
        if i == j || n == 0 {
            continue;
        }
        let [f_ii, f_jj] = [i, j].map(|i| eq.fock_diagonal[i]);
        let shift = f_ii + f_jj;
        let (e, _) = eigh(&eq.bases.pair[p].fock, n).unwrap();
        assert!(2.0 * e[0] - shift > 1.0, "the bar's Δ");
        let mut f = vec![0.0; n * n];
        f.iter_mut()
            .step_by(n + 1)
            .zip(&e)
            .for_each(|(f, e)| *f = *e);
        let k = random(rng, n * n, 0.5);
        let w = random(rng, n * n, 1.0);
        let t = amplitudes(&k, &e, f_ii, f_jj);
        let bar = weak_adjoint(&t, &e, f_ii, f_jj, &w);

        let value = |k: &[f64], f: &[f64], shift: f64| dot(&w, &solved(k, f, shift));
        let moved = |x: &[f64], h: f64, v: &[f64]| {
            let mut x = x.to_vec();
            add(&mut x, h, v);
            x
        };
        let unit = |mut v: Vec<f64>| {
            let norm = dot(&v, &v).sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            v
        };
        let v = unit(random(rng, n * n, 1.0));
        let along = central(STEP, |h| value(&moved(&k, h, &v), &f, shift));
        let of_k = (dot(&bar.exchange, &v) - along).abs() / max_abs(&bar.exchange);
        let v = unit(symmetric(rng, n, 1.0));
        let along = central(STEP, |h| value(&k, &moved(&f, h, &v), shift));
        let of_f = (dot(&bar.fock, &v) - along).abs() / max_abs(&bar.fock);
        let along = central(STEP, |h| value(&k, &f, shift + h));
        let of_element = (bar.element - along).abs() / bar.element.abs();
        let errors = [of_k, of_f, of_element];
        assert!(
            errors.iter().all(|&e| e <= WEAK_BAR),
            "pair {p}: k, f, F {errors:?}"
        );
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
    }
    println!("all: weak, in k, f, F {worst:?}");
}

/// A weak pair with no orbital has no amplitudes and leaves nothing.
#[test]
fn a_weak_pair_with_no_orbital() {
    let bar = weak_adjoint(&[], &[], -1.0, -1.0, &[]);
    assert!(bar.exchange.is_empty() && bar.fock.is_empty());
    assert!(bar.element == 0.0);
}
