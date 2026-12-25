//! The moment integrals' second nuclear derivative at orders 1 to 3 about
//! a non-zero origin, contracted with `M_mn = 1 / (m + n + 1)` (no symmetry
//! to hide a term): water in cc-pVDZ and CO in cc-pVTZ, its f shells on
//! both atoms.
//!
//! **Against a central difference** of the crate's own gradient at that M
//! ([`moment_gradient`]) at h = 1e-4 bohr along two seeded random unit
//! directions v of all the atoms at once: `Σ_y H[x, y, c] v_y` against
//! `(8 (G(+h v) − G(−h v)) − (G(+2h v) − G(−2h v))) / 12h`, the stencil
//! `tests/host/one_electron_hessian.rs` takes. Its truncation is `h⁴ G⁽⁵⁾ /
//! 30`. A one-centre pair's term is a polynomial of degree at most the
//! order in its centre, whose fifth derivative is zero; a two-centre
//! pair's carries `exp(−μ R²)`, μ the pair's reduced exponent and R the
//! bond, at least 1.8 bohr here, so only pairs with μ below about 10
//! survive, and each derivative along a unit v brings at most about
//! `sqrt(2μ) R`, under 8: `G⁽⁵⁾` stays below `1e5 max |G|`, and the
//! truncation below `3.3e-13 max |G|`. The rounding: each entry of G is a
//! sum over the `n²` entries of M, so its absolute rounding is `ε <=
//! sqrt(n²) u max |G|`, `u` the unit roundoff, and it reaches the
//! difference as at most `18 ε / 12h`. The bar is their sum, `(1.5 n u / h
//! + 1e5 h⁴ / 30) max |G|`, about `4e-11 max |G|` in cc-pVDZ.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with G at the undisplaced geometry beside
//! it, to `tests/data/r_moment_hessian_fd.json` (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"). Each
//! check holds G to that copy first, the guard, within its rounding `ε = n
//! u max |G|`.
//!
//! **Symmetric** under `(A k) ↔ (B l)` to 1e-13 of the largest element,
//! `tests/host/one_electron_hessian.rs`' bar; by construction it is to the bit.
//!
//! **The translation identity**, exact at every order: moving every atom
//! by t is moving the origin by −t, so `Σ_B H[(A k), (B l), c(e)] = e_l
//! G[A k, c(e − 1_l)]`, the gradient one order down, the overlap's where
//! `e − 1_l` is zero, within 1e-12 of `max |H|`. **The thread count**
//! changes no bit.

use crate::common;
use fb_core::testing::fast_tests;

use std::collections::BTreeMap;

use common::{basis, displaced, fd, molecule, same_bits_on_one_and_eight_threads};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::max_abs;
use fb_integrals_host::r_moment::{MAX_ORDER, components};
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_integrals_host::r_moment_hessian::moment_hessian;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

/// The origin, bohr: `tests/host/r_moment_gradient.rs`'s.
const ORIGIN: [f64; 3] = [0.7, -0.4, 0.25];
/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bound on `G⁽⁵⁾ / max |G|` the truncation is taken at (module docs).
const FIFTH: f64 = 1e5;
/// The bar on the asymmetry, relative to the largest element.
const SYMMETRY_BAR: f64 = 1e-13;
/// The bar of the translation identity, relative to `max |H|`.
const IDENTITY_BAR: f64 = 1e-12;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2639_0001, 0x2639_0002];
/// This file's reference, `tests/data/r_moment_hessian_fd.json`.
const TEST: &str = "r_moment_hessian";
/// What the reference was taken at: M is the recipe, no random seed.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: 0,
    directions: DIRECTIONS,
};
/// The fixtures the difference is taken on: geometry, set, and the key's
/// stem.
const SYSTEMS: [(&str, &str, &str); 2] = [
    ("h2o.xyz", "cc-pvdz", "h2o_cc-pvdz"),
    ("co.xyz", "cc-pvtz", "co_cc-pvtz"),
];

/// The matrix, `1 / (m + n + 1)`, `n × n`.
fn recipe(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| 1.0 / ((i % n + i / n) as f64 + 1.0))
        .collect()
}

/// `name` placed on `m`, primitive-normalized as the pipeline does.
fn placed(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis(name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule")
}

/// The gradient of `order` about [`ORIGIN`] at the recipe.
fn gradient(basis: &BasisSet, order: usize) -> Vec<f64> {
    moment_gradient(basis, ORIGIN, order, &recipe(basis.nao_sphe() as usize))
}

/// The reference's key for `stem` at `order`.
fn key(stem: &str, order: usize) -> String {
    format!("{stem} order {order}")
}

/// `system`'s Hessians at every order, each after its guard: against the
/// committed difference of G along each direction within the module's
/// bar, symmetric within [`SYMMETRY_BAR`], and summed over the atoms to
/// the gradient one order down within [`IDENTITY_BAR`]; each printed. One
/// case a system, so each Hessian is built once.
fn check((xyz, name, stem): (&str, &str, &str)) {
    let basis = basis(xyz, name);
    let n = basis.nao_sphe() as usize;
    let n3 = 3 * basis.natoms() as usize;
    let m = recipe(n);
    // The gradient one order down, the overlap's at order 1, `3 n_atom ×
    // n_c`.
    let mut below = overlap_gradient(&basis, &m);
    for order in 1..=MAX_ORDER {
        let what = key(stem, order);
        let reference = fd::read(TEST, &TAKEN, &what);
        let g = gradient(&basis, order);
        let scale = max_abs(&g);
        let unit = n as f64 * f64::EPSILON / 2.0 * scale;
        let moved_by = fd::guard(TEST, &reference, &g, unit);
        let got = moment_hessian(&basis, ORIGIN, order, &m);
        let powers = components(order);
        let nc = powers.len();
        assert_eq!(got.len(), n3 * n3 * nc, "{what}: the length");
        let at = |x: usize, y: usize, c: usize| got[(x * n3 + y) * nc + c];

        let bar = 1.5 * unit / H + FIFTH * H.powi(4) / 30.0 * scale;
        let mut worst = 0.0_f64;
        for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
            let v = fd::direction(seed, n3);
            for x in 0..n3 {
                for c in 0..nc {
                    let hv: f64 = (0..n3).map(|y| at(x, y, c) * v[y]).sum();
                    worst = worst.max((hv - want[x * nc + c]).abs());
                }
            }
        }

        let largest = max_abs(&got);
        let mut asymmetry = 0.0_f64;
        for x in 0..n3 {
            for y in 0..n3 {
                for c in 0..nc {
                    asymmetry = asymmetry.max((at(x, y, c) - at(y, x, c)).abs());
                }
            }
        }

        // Σ_B H[x, (B l), c(e)] = e_l G[x, c(e − 1_l)].
        let lower = if order == 1 {
            vec![[0; 3]]
        } else {
            components(order - 1)
        };
        let mut drift = 0.0_f64;
        for x in 0..n3 {
            for l in 0..3 {
                for (c, e) in powers.iter().enumerate() {
                    let sum: f64 = (0..n3 / 3).map(|b| at(x, 3 * b + l, c)).sum();
                    let want = if e[l] == 0 {
                        0.0
                    } else {
                        let mut f = *e;
                        f[l] -= 1;
                        let d = lower.iter().position(|&p| p == f).unwrap();
                        e[l] as f64 * below[x * lower.len() + d]
                    };
                    drift = drift.max((sum - want).abs());
                }
            }
        }

        println!(
            "{what}: n {n}, guard moved {moved_by:.2e} of {unit:.2e}, max |G| {scale:.3e}, max \
             |H| {largest:.3e}, max |H v - five-point| = {worst:.2e}, bar {bar:.2e}; asymmetry \
             / max |H| = {:.2e}; translation identity / max |H| = {:.2e}",
            asymmetry / largest,
            drift / largest
        );
        assert!(worst <= bar, "{what}: {worst:e} > {bar:e}");
        assert!(
            asymmetry <= SYMMETRY_BAR * largest,
            "{what}: asymmetric by {asymmetry:e}"
        );
        assert!(
            drift <= IDENTITY_BAR * largest,
            "{what}: the translation identity is off by {drift:e}"
        );
        below = g;
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): water's moment Hessians against their gradients' difference"
)]
fn water_is_the_difference_symmetric_and_moves_the_origin_back() {
    check(SYSTEMS[0]);
}

/// Slow (`docs/testing.md`, "Slow cases"): the debug build's integrals; `water_is_the_difference_symmetric_and_moves_the_origin_back` is its
/// family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): CO's moment Hessians against their gradients' difference"
)]
fn co_is_the_difference_symmetric_and_moves_the_origin_back() {
    if fast_tests() {
        return;
    }
    check(SYSTEMS[1]);
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each system and order, G at the
/// undisplaced geometry, the guard's value, and its five-point central
/// difference along each direction,
/// `(8 (G(+h v) - G(-h v)) - (G(+2h v) - G(-2h v))) / 12h`, written to
/// `tests/data/r_moment_hessian_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: writes its references only under FB_WRITE_FD_REFERENCES=1, never interpreted"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let mut cases = BTreeMap::new();
    for (xyz, name, stem) in SYSTEMS {
        let m = molecule(xyz);
        for order in 1..=MAX_ORDER {
            let g = |by: f64, v: &[f64]| gradient(&placed(name, &displaced(&m, by, v)), order);
            // FIRST_5 summed as the committed reference was, not as fb_core::stencil sums.
            let difference = DIRECTIONS
                .iter()
                .map(|&seed| {
                    let v = fd::direction(seed, 3 * m.atoms().len());
                    let (plus, minus) = (g(H, &v), g(-H, &v));
                    let (plus2, minus2) = (g(2.0 * H, &v), g(-2.0 * H, &v));
                    (0..plus.len())
                        .map(|r| (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H))
                        .collect()
                })
                .collect();
            cases.insert(
                key(stem, order),
                fd::Case {
                    value: gradient(&placed(name, &m), order),
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the moment Hessians on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("h2o.xyz", "cc-pvdz");
    let m = recipe(basis.nao_sphe() as usize);
    for order in 1..=MAX_ORDER {
        assert!(same_bits_on_one_and_eight_threads(|| moment_hessian(
            &basis, ORIGIN, order, &m
        )));
    }
}
