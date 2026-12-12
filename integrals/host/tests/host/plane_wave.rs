//! The plane-wave integrals `<μ| exp(i s·r) |ν>`, by both routes, against
//! PySCF (`data/plane_wave/reference.py`, `ft_aopair`, whose `exp(−i
//! G·r)` flips the sin part's sign): water in cc-pVDZ and CO in cc-pVTZ, its
//! f shells on both atoms, at five `s` from 1e-3 to 8.8 bohr⁻¹, where
//! `exp(−s² / 4p)` leaves only the tight pairs. The bar is [`BAR`] of the
//! reference's largest element, 1e-12, as the other integrals': the same
//! Gaussian sums in both codes, rounding apart. Every pair of momenta
//! through i against the Obara-Saika route is the module's own test.
//!
//! **At `s = 0`** the cos part is the overlap within 1e-14 (one Gaussian
//! sum by two routes) and the sin part is exactly zero. **At small `s`**
//! the series of `exp(i s·r)` is the moments': the sin part is `s·M¹ −
//! (s·M)³ / 6` and the cos part `S − (s·M)² / 2`, `r_moment` about the
//! origin, each to its next term. **Its symmetries**: `−s` keeps the cos
//! part and negates the sin part, and moving the molecule by `R` turns
//! `(cos, sin)` through `s·R`, at fixed `s` and `R` (a seeded case, not a
//! property test: the identities hold for every `s` and `R` alike, and a
//! few off every axis reach every term). **The thread count** changes no
//! bit.

use crate::common;

use common::{BAR, basis, data, geometry, same_bits_on_one_and_eight_threads};
use fb_basis::BasisSet;
use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_core::primitives::{factorial, lower_index};
use fb_integrals_host::plane_wave::{plane_wave, plane_wave_into, plane_wave_via_cartesian};
use fb_integrals_host::r_moment::{components, moment_into};
use fb_integrals_host::s_overlap::overlap;

const DIR: &str = "plane_wave";

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the length");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The reference's scattering vectors, `reference.py`'s `S_POINTS`, which
/// the reader hands over in Fortran order.
fn s_points() -> Vec<[f64; 3]> {
    let s = fb_io::npy::read_npy(&data(DIR, "s_points.npy")).expect("the s points read");
    let n = s.shape[0];
    assert_eq!(s.shape, [n, 3], "three components per s");
    (0..n)
        .map(|i| [0, 1, 2].map(|k| s.data[i + n * k]))
        .collect()
}

/// `xyz` in `basis_name` against `<stem>.npy` by both routes.
fn check(xyz: &str, basis_name: &str, stem: &str) {
    let basis = basis(xyz, basis_name);
    let s = s_points();
    let want = fb_io::npy::read_npy(&data(DIR, &format!("{stem}.npy")))
        .expect("the reference reads")
        .data;
    let tri = lower_index(basis.nao_sphe() as usize, 0);
    assert_eq!(want.len(), 2 * s.len() * tri, "{stem}: two triangles per s");
    let scale = max_abs(&want);
    let mut out = vec![f64::NAN; want.len()];
    plane_wave_into(&basis, &s, &mut out);
    let (worst, worst_via) = (
        max_diff(&out, &want),
        max_diff(&plane_wave_via_cartesian(&basis, &s), &want),
    );
    println!(
        "{stem}: max |ref| {scale:.4}, max |got - ref| {worst:.1e}, via cartesian {worst_via:.1e}"
    );
    assert!(worst <= BAR * scale, "{stem}: {worst:e}");
    assert!(
        worst_via <= BAR * scale,
        "{stem} via cartesian: {worst_via:e}"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: water's plane-wave integrals in cc-pVDZ against PySCF"
)]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o.xyz", "cc-pvdz", "h2o_cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: CO's plane-wave integrals in cc-pVTZ against PySCF"
)]
fn co_in_cc_pvtz_matches_pyscf() {
    check("co.xyz", "cc-pvtz", "co_cc-pvtz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: CO's plane-wave integrals in cc-pVTZ at s = 0"
)]
fn at_zero_the_cos_part_is_the_overlap_and_the_sin_part_is_zero() {
    let basis = basis("co.xyz", "cc-pvtz");
    let w = plane_wave(&basis, &[[0.0; 3]]);
    let (cos, sin) = w.split_at(w.len() / 2);
    let worst = max_diff(cos, &overlap(&basis));
    assert!(worst <= 1e-14, "cos against S: {worst:e}");
    assert!(sin.iter().all(|&v| v == 0.0), "sin is zero");
}

/// `Σ_e (k; e) s^e M^e`, the packed triangle of `(s·r)^k` from the
/// moments of order `k` about the origin, `(k; e)` the multinomial.
fn power_of_s_dot_r(basis: &BasisSet, s: [f64; 3], k: usize) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let powers = components(k);
    let mut m = vec![0.0; powers.len() * n * n];
    moment_into(basis, [0.0; 3], k, &mut m);
    let mut out = vec![0.0; lower_index(n, 0)];
    for (c, e) in powers.iter().enumerate() {
        let multinomial = factorial(k as i32)
            / (factorial(e[0] as i32) * factorial(e[1] as i32) * factorial(e[2] as i32));
        let weight = multinomial * (0..3).map(|a| s[a].powi(e[a] as i32)).product::<f64>();
        for p in 0..n {
            for q in 0..=p {
                out[lower_index(p, q)] += weight * m[c * n * n + p + n * q];
            }
        }
    }
    out
}

/// At `|s| = 1e-3`, water in cc-pVDZ about the origin, its atoms within
/// 1.8 bohr of it and its most diffuse exponent 0.122. The sin part
/// against `(s·r) − (s·r)³ / 6` within 1e-14: the next term, `|s|⁵ <r⁵> /
/// 120`, is under 1e-17, and the bar is the rounding of entries of 1e-3
/// built from terms of 1. The cos part against `S − (s·r)² / 2` within
/// 1e-11: the next term is `|s|⁴ <(ŝ·r)⁴> / 24`, and `<x⁴>` of a Gaussian
/// of exponent α a distance A from the origin is `A⁴ + 6 A² σ² + 3 σ⁴`,
/// `σ² = 1 / 4α`, under 63 here, so the term is under 2.7e-12; the
/// quadratic term it is held to is about 1e-6.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: water's plane-wave integrals and moments in cc-pVDZ"
)]
fn at_small_s_the_series_is_the_moments() {
    let basis = basis("h2o.xyz", "cc-pvdz");
    let s = [0.6e-3, -0.48e-3, 0.64e-3];
    let w = plane_wave(&basis, &[s]);
    let (cos, sin) = w.split_at(w.len() / 2);
    let (r1, r2, r3) = (
        power_of_s_dot_r(&basis, s, 1),
        power_of_s_dot_r(&basis, s, 2),
        power_of_s_dot_r(&basis, s, 3),
    );
    let series_sin: Vec<f64> = r1.iter().zip(&r3).map(|(a, c)| a - c / 6.0).collect();
    let series_cos: Vec<f64> = overlap(&basis)
        .iter()
        .zip(&r2)
        .map(|(o, b)| o - b / 2.0)
        .collect();
    let (worst_sin, worst_cos) = (max_diff(sin, &series_sin), max_diff(cos, &series_cos));
    println!(
        "sin: max |s·r| {:.1e}, off {worst_sin:.1e}; cos: max |(s·r)²| / 2 {:.1e}, off {worst_cos:.1e}",
        max_abs(&r1),
        max_abs(&r2) / 2.0
    );
    assert!(worst_sin <= 1e-14, "sin: {worst_sin:e}");
    assert!(worst_cos <= 1e-11, "cos: {worst_cos:e}");
}

/// Water in cc-pVDZ at three `s` off every axis, up to 4.2 bohr⁻¹. At
/// `−s` the cos part is the same and the sin part negated, within 1e-15
/// (rounding of entries of at most 1). Moved by `R`, 2.6 bohr off every
/// axis, `(cos, sin)` turns through `s·R`, within 1e-13: the move puts
/// rounding of `ε |R|` on every centre, which the integrals, varying with
/// a centre at most as `|s|` plus the tightest pair's width, carry at
/// about 1e-14, and the phase `s·P` its own rounding, `ε |s| |P|`.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: water's plane-wave integrals in cc-pVDZ, three times"
)]
fn minus_s_and_a_translation_turn_the_parts() {
    let s = [[0.3, -0.2, 0.1], [1.2, 0.5, -0.9], [-2.5, 3.0, 1.4]];
    let basis = basis("h2o.xyz", "cc-pvdz");
    let w = plane_wave(&basis, &s);
    let tri = w.len() / (2 * s.len());

    let minus: Vec<[f64; 3]> = s.iter().map(|v| v.map(|x| -x)).collect();
    let flipped = plane_wave(&basis, &minus);
    for (i, (here, there)) in w
        .chunks_exact(2 * tri)
        .zip(flipped.chunks_exact(2 * tri))
        .enumerate()
    {
        let (cos, sin) = here.split_at(tri);
        let (cos_m, sin_m) = there.split_at(tri);
        let negated: Vec<f64> = sin_m.iter().map(|x| -x).collect();
        let (even, odd) = (max_diff(cos, cos_m), max_diff(sin, &negated));
        assert!(
            even <= 1e-15 && odd <= 1e-15,
            "s {i}: cos {even:e}, sin {odd:e}"
        );
    }

    let shift = [0.7, -0.9, 1.1];
    let text = std::fs::read_to_string(geometry("h2o.xyz")).expect("the XYZ file reads");
    let mut lines = text.lines();
    let mut moved = format!("{}\n{}\n", lines.next().unwrap(), lines.next().unwrap());
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let at: Vec<f64> = (0..3)
            .map(|k| fields[k + 1].parse::<f64>().unwrap() + shift[k])
            .collect();
        moved += &format!("{} {:.17} {:.17} {:.17}\n", fields[0], at[0], at[1], at[2]);
    }
    let molecule = fb_io::xyz::parse_xyz(&moved, 0, 1).expect("the moved water parses");
    let translated = fb_io::basis::resolve_basis("cc-pvdz")
        .expect("a carried basis")
        .primitive_normalized()
        .place(&molecule)
        .expect("the basis covers the molecule");
    let turned = plane_wave(&translated, &s);
    let r = shift.map(|x| x * BOHR_PER_ANGSTROM);
    for (i, (v, (here, there))) in s
        .iter()
        .zip(w.chunks_exact(2 * tri).zip(turned.chunks_exact(2 * tri)))
        .enumerate()
    {
        let (sin_t, cos_t) = (v[0] * r[0] + v[1] * r[1] + v[2] * r[2]).sin_cos();
        let (cos, sin) = here.split_at(tri);
        let want_cos: Vec<f64> = cos
            .iter()
            .zip(sin)
            .map(|(c, s)| c * cos_t - s * sin_t)
            .collect();
        let want_sin: Vec<f64> = cos
            .iter()
            .zip(sin)
            .map(|(c, s)| c * sin_t + s * cos_t)
            .collect();
        let (got_cos, got_sin) = there.split_at(tri);
        let (worst_cos, worst_sin) = (max_diff(got_cos, &want_cos), max_diff(got_sin, &want_sin));
        assert!(
            worst_cos <= 1e-13 && worst_sin <= 1e-13,
            "s {i}: cos {worst_cos:e}, sin {worst_sin:e}"
        );
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: water's plane-wave integrals in cc-pVDZ, twice"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("h2o.xyz", "cc-pvdz");
    let s = s_points();
    assert!(same_bits_on_one_and_eight_threads(|| plane_wave(
        &basis, &s
    )));
}
