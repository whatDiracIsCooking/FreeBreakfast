//! The moment integrals' nuclear derivative at orders 1 to 3 about a
//! non-zero origin, contracted with `M_mn = 1 / (m + n + 1)` (no symmetry
//! to hide a term): water in cc-pVDZ and CO in cc-pVTZ, its f shells on
//! both atoms.
//!
//! **Order 1 against PySCF**, libcint's `int1e_irp` under
//! `set_common_orig` (`data/r_moment/reference.py`, which checks it
//! against a central difference of `int1e_r` before it writes), within
//! [`BAR`] of the reference's largest element, 1e-12, as the integrals':
//! the same Gaussian sums in both codes, rounding apart. ZnH2 in cc-pVTZ,
//! zinc's g shell, too.
//!
//! **Orders 2 and 3 against a central difference** of the contracted
//! moments `Q_c = Σ M M^(e_c)` ([`moment_into`]) at h = 1e-4 bohr along two
//! seeded random unit directions v of all the atoms at once: `Σ_x G[x, c]
//! v_x` against `(8 (Q(+h v) − Q(−h v)) − (Q(+2h v) − Q(−2h v))) / 12h`,
//! the stencil `tests/host/one_electron_hessian.rs` takes. Its truncation is
//! `h⁴ Q⁽⁵⁾ / 30`. A one-centre pair's term is a polynomial of degree at
//! most the order in its centre, whose fifth derivative is zero; a
//! two-centre pair's carries `exp(−μ R²)`, μ the pair's reduced exponent
//! and R the bond, at least 1.8 bohr here, so only pairs with μ below
//! about 10 survive, and each derivative along a unit v brings at most
//! about `sqrt(2μ) R`: `Q⁽⁵⁾` stays below `1e4 G`, G below, and the
//! truncation below `3.3e-15 G`. The rounding: each Q is a sum over the
//! `n²` entries of M, so its absolute rounding is `ε <= sqrt(n²) u G`, `u`
//! the unit roundoff and `G = max_c Σ |M_mn M^(e_c)_mn|`, and it reaches
//! the difference as at most `18 ε / 12h`. The bar is their sum, `(1.5 n u
//! / h + 1e4 h⁴ / 30) G`, about `4e-11 G` in cc-pVDZ.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with Q at the undisplaced geometry beside
//! it, to `tests/data/r_moment_gradient_fd.json` (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"). Each
//! check holds Q to that copy first, the guard, within its rounding `ε = n
//! u G`.
//!
//! **The translation identity**, exact at every order: moving every atom
//! by t is moving the origin by −t, so `Σ_A G[3 A + k, c(e)] = e_k Σ M
//! M^(e − 1_k)`, the overlap where `e − 1_k` is zero, within 1e-12 of `max
//! |G|`. **The thread count** changes no bit.

use crate::common;

use std::collections::BTreeMap;

use common::{BAR, basis, data, displaced, fd, molecule, same_bits_on_one_and_eight_threads};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::{lower_index, max_abs};
use fb_integrals_host::r_moment::{MAX_ORDER, components, moment_into};
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_integrals_host::s_overlap::overlap;

/// The references' origin, bohr: `data/r_moment/reference.py`'s `ORIGIN`.
const ORIGIN: [f64; 3] = [0.7, -0.4, 0.25];
/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bound on `Q⁽⁵⁾ / G` the truncation is taken at (module docs).
const FIFTH: f64 = 1e4;
/// The bar of the translation identity, relative to `max |G|`.
const IDENTITY_BAR: f64 = 1e-12;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2637_0001, 0x2637_0002];
/// This file's reference, `tests/data/r_moment_gradient_fd.json`.
const TEST: &str = "r_moment_gradient";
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

/// The reference's matrix, `1 / (m + n + 1)`, `n × n`.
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

/// The moments of `order` about [`ORIGIN`], one full `n × n` matrix per
/// component.
fn moments(basis: &BasisSet, order: usize) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let mut out = vec![0.0; components(order).len() * n * n];
    moment_into(basis, ORIGIN, order, &mut out);
    out
}

/// `Q_c = Σ M M^(e_c)` for each component of `order`, and `G = max_c Σ |M
/// M^(e_c)|`, the scale of Q's rounding.
fn contracted(basis: &BasisSet, order: usize) -> (Vec<f64>, f64) {
    let n2 = (basis.nao_sphe() as usize).pow(2);
    let m = recipe(basis.nao_sphe() as usize);
    let mu = moments(basis, order);
    let mut scale = 0.0_f64;
    let q = mu
        .chunks_exact(n2)
        .map(|c| {
            scale = scale.max(c.iter().zip(&m).map(|(a, b)| (a * b).abs()).sum());
            c.iter().zip(&m).map(|(a, b)| a * b).sum()
        })
        .collect();
    (q, scale)
}

/// The reference's key for `stem` at `order`.
fn key(stem: &str, order: usize) -> String {
    format!("{stem} order {order}")
}

/// Order 1 of `xyz` in `basis_name` against `<stem>_dipole_gradient.npy`.
fn matches_pyscf(xyz: &str, basis_name: &str, stem: &str) {
    let basis = basis(xyz, basis_name);
    let n = basis.nao_sphe() as usize;
    let natom = basis.natoms() as usize;
    let g = moment_gradient(&basis, ORIGIN, 1, &recipe(n));
    let want =
        fb_io::npy::read_npy(&data("r_moment", &format!("{stem}_dipole_gradient.npy"))).unwrap();
    assert_eq!(want.shape, [3, 3 * natom], "{stem}: 3 n_atom × 3");
    let scale = max_abs(&want.data);
    let worst = g
        .iter()
        .zip(&want.data)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("{stem} order 1: max |ref| {scale:.4}, max |got - ref| {worst:.1e}");
    assert!(worst <= BAR * scale, "{stem} order 1: {worst:e}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): water's dipole derivative in cc-pVDZ against PySCF"
)]
fn order_one_in_water_matches_pyscf() {
    matches_pyscf("h2o.xyz", "cc-pvdz", "h2o_cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): CO's dipole derivative in cc-pVTZ against PySCF"
)]
fn order_one_in_co_matches_pyscf() {
    matches_pyscf("co.xyz", "cc-pvtz", "co_cc-pvtz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): ZnH2's dipole derivative in cc-pVTZ against PySCF"
)]
fn order_one_in_znh2_through_g_matches_pyscf() {
    matches_pyscf("znh2.xyz", "cc-pvtz", "znh2_cc-pvtz");
}

/// `system`'s gradient at `order`, after its guard, against the committed
/// difference of Q along each direction within the module's bar; printed.
fn against_the_difference((xyz, name, stem): (&str, &str, &str), order: usize) {
    let what = key(stem, order);
    let reference = fd::read(TEST, &TAKEN, &what);
    let basis = basis(xyz, name);
    let n = basis.nao_sphe() as usize;
    let (q, scale) = contracted(&basis, order);
    let unit = n as f64 * f64::EPSILON / 2.0 * scale;
    let moved_by = fd::guard(TEST, &reference, &q, unit);
    let g = moment_gradient(&basis, ORIGIN, order, &recipe(n));
    let nc = components(order).len();
    let n3 = 3 * basis.natoms() as usize;
    assert_eq!(g.len(), n3 * nc, "{what}: the length");
    let bar = 1.5 * unit / H + FIFTH * H.powi(4) / 30.0 * scale;
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, n3);
        for (c, want) in want.iter().enumerate() {
            let gv: f64 = (0..n3).map(|x| g[x * nc + c] * v[x]).sum();
            worst = worst.max((gv - want).abs());
        }
    }
    println!(
        "{what}: n {n}, G {scale:.3e}, guard moved {moved_by:.2e} of {unit:.2e}, max |G| \
         {:.3e}, max |G v - five-point| = {worst:.2e}, bar {bar:.2e}",
        max_abs(&g)
    );
    assert!(worst <= bar, "{what}: {worst:e} > {bar:e}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): water's quadrupole and octupole derivatives against their difference"
)]
fn orders_two_and_three_in_water_are_the_central_difference() {
    for order in 2..=MAX_ORDER {
        against_the_difference(SYSTEMS[0], order);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): CO's quadrupole and octupole derivatives against their difference"
)]
fn orders_two_and_three_in_co_are_the_central_difference() {
    for order in 2..=MAX_ORDER {
        against_the_difference(SYSTEMS[1], order);
    }
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each system and order 2 and 3, Q at
/// the undisplaced geometry, the guard's value, and its five-point central
/// difference along each direction,
/// `(8 (Q(+h v) - Q(-h v)) - (Q(+2h v) - Q(-2h v))) / 12h`, written to
/// `tests/data/r_moment_gradient_fd.json`. It runs only under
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
        for order in 2..=MAX_ORDER {
            let q = |by: f64, v: &[f64]| contracted(&placed(name, &displaced(&m, by, v)), order).0;
            // FIRST_5 summed as the committed reference was, not as fb_core::stencil sums.
            let difference = DIRECTIONS
                .iter()
                .map(|&seed| {
                    let v = fd::direction(seed, 3 * m.atoms().len());
                    let (plus, minus) = (q(H, &v), q(-H, &v));
                    let (plus2, minus2) = (q(2.0 * H, &v), q(-2.0 * H, &v));
                    (0..plus.len())
                        .map(|c| (8.0 * (plus[c] - minus[c]) - (plus2[c] - minus2[c])) / (12.0 * H))
                        .collect()
                })
                .collect();
            cases.insert(
                key(stem, order),
                fd::Case {
                    value: contracted(&placed(name, &m), order).0,
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// `Σ_A G[3 A + k, c(e)] = e_k Σ M M^(e − 1_k)` for every order and
/// component of `xyz` in `name`, the overlap where `e − 1_k` is zero.
fn translation_identity(xyz: &str, name: &str) {
    let basis = basis(xyz, name);
    let n = basis.nao_sphe() as usize;
    let natom = basis.natoms() as usize;
    let m = recipe(n);
    let s = overlap(&basis);
    let mut trace_s = 0.0;
    for p in 0..n {
        for q in 0..n {
            trace_s += m[p + n * q] * s[lower_index(p.max(q), p.min(q))];
        }
    }
    // Σ M M^f by order, the overlap's at order 0.
    let below: Vec<Vec<f64>> = std::iter::once(vec![trace_s])
        .chain((1..MAX_ORDER).map(|order| contracted(&basis, order).0))
        .collect();
    let at = |f: [usize; 3]| -> f64 {
        let order = f.iter().sum::<usize>();
        let c = if order == 0 {
            0
        } else {
            components(order).iter().position(|&p| p == f).unwrap()
        };
        below[order][c]
    };
    for order in 1..=MAX_ORDER {
        let powers = components(order);
        let nc = powers.len();
        let g = moment_gradient(&basis, ORIGIN, order, &m);
        let scale = max_abs(&g);
        let mut drift = 0.0_f64;
        for k in 0..3 {
            for (c, e) in powers.iter().enumerate() {
                let sum: f64 = (0..natom).map(|a| g[(3 * a + k) * nc + c]).sum();
                let want = if e[k] == 0 {
                    0.0
                } else {
                    let mut f = *e;
                    f[k] -= 1;
                    e[k] as f64 * at(f)
                };
                drift = drift.max((sum - want).abs());
            }
        }
        println!(
            "{xyz} {name} order {order}: max |G| {scale:.4}, translation identity {drift:.1e}"
        );
        assert!(
            drift <= IDENTITY_BAR * scale,
            "{xyz} order {order}: {drift:e}"
        );
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): water's moment derivatives summed over the atoms"
)]
fn moving_every_atom_in_water_is_moving_the_origin_back() {
    translation_identity("h2o.xyz", "cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): CO's moment derivatives summed over the atoms"
)]
fn moving_every_atom_in_co_is_moving_the_origin_back() {
    translation_identity("co.xyz", "cc-pvtz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the moment derivatives on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("co.xyz", "cc-pvtz");
    let m = recipe(basis.nao_sphe() as usize);
    for order in 1..=MAX_ORDER {
        assert!(same_bits_on_one_and_eight_threads(|| moment_gradient(
            &basis, ORIGIN, order, &m
        )));
    }
}
