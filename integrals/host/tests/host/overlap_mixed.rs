//! The host overlap between two bases, check (d) of
//! `cpp-final:test/gtest/overlap_mixed_gpu.cpp`: one case per cell of
//! {same, different} basis set × {same, different} geometry. Water in
//! STO-3G against 6-31G and cc-pVDZ, and against 6-31G displaced and
//! distorted, against libcint's `intor_cross('int1e_ovlp')`
//! (`tests/data/overlap_mixed/`), its Cartesian values carried to the
//! spherical layout by each basis's `U`, each read in both orientations; a
//! basis against itself against [`overlap`]'s square; s and p shells
//! against themselves translated, against the closed form. Each bar is
//! `1e-12 max |S_ref|`, the C++ one.

use serde_json::Value;

use crate::common::{self, BAR, data, molecule, moved, same_bits_on_one_and_eight_threads};
use fb_basis::{BasisSet, Shell, spherical_transform_matrix};
use fb_core::primitives::{lower_index, max_abs};
use fb_core::types::Double3;
use fb_integrals_host::s_overlap::{overlap, overlap_mixed, overlap_mixed_into};

/// `S_{bra,ket}`, built into a buffer of NaN so a value the zeroing missed
/// shows.
fn mixed(bra: &BasisSet, ket: &BasisSet) -> Vec<f64> {
    let mut s = vec![f64::NAN; bra.nao_sphe() as usize * ket.nao_sphe() as usize];
    overlap_mixed_into(bra, ket, &mut s);
    s
}

/// `got` against `want`, both row-major `n_bra × n_ket`, within
/// [`BAR`]` max |want|`; the worst error printed.
fn expect_matches(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}: the element count");
    let scale = max_abs(want);
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    println!("{label}: max |got - ref| / max |ref| = {:e}", worst / scale);
    assert!(
        worst <= BAR * scale,
        "{label}: max |got - ref| = {worst:e} > {:e}",
        BAR * scale
    );
}

/// The row-major `n × m` transpose of the row-major `m × n` `s`.
fn transpose(s: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|j| (0..m).map(move |i| s[i * n + j]))
        .collect()
}

/// The Cartesian `cart`, row-major over `bra`'s and `ket`'s Cartesian
/// functions, carried to their spherical ones, `U_braᵀ cart U_ket`.
fn to_spherical(cart: &[f64], bra: &BasisSet, ket: &BasisSet) -> Vec<f64> {
    let (cb, ck) = (bra.nao_cart() as usize, ket.nao_cart() as usize);
    let (sb, sk) = (bra.nao_sphe() as usize, ket.nao_sphe() as usize);
    let mut ub = vec![0.0; cb * sb];
    let mut uk = vec![0.0; ck * sk];
    spherical_transform_matrix(bra, &mut ub);
    spherical_transform_matrix(ket, &mut uk);
    // U is column-major, its Cartesian function by its spherical one.
    let mut half = vec![0.0; cb * sk];
    for m in 0..cb {
        for q in 0..sk {
            half[m * sk + q] = (0..ck).map(|n| cart[m * ck + n] * uk[n + q * ck]).sum();
        }
    }
    let mut out = vec![0.0; sb * sk];
    for p in 0..sb {
        for q in 0..sk {
            out[p * sk + q] = (0..cb).map(|m| ub[m + p * cb] * half[m * sk + q]).sum();
        }
    }
    out
}

/// A basis of the fixture's shells, their coefficients as libcint used them.
fn read_shells(shells: &Value) -> BasisSet {
    let numbers = |v: &Value| -> Vec<f64> {
        v.as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let shells = shells.as_array().expect("a list of shells");
    BasisSet::new(
        shells
            .iter()
            .map(|shell| {
                let c = numbers(&shell["centre"]);
                Shell::zipped(
                    shell["l"].as_i64().expect("an l") as i32,
                    &numbers(&shell["exponents"]),
                    &numbers(&shell["coefficients"]),
                    Double3 {
                        x: c[0],
                        y: c[1],
                        z: c[2],
                    },
                )
            })
            .collect(),
    )
}

/// One libcint fixture: its two bases, and `S_{rows,cols}` in their
/// spherical layout.
fn fixture(stem: &str) -> (BasisSet, BasisSet, Vec<f64>) {
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(data("overlap_mixed", &format!("{stem}.json")))
            .expect("the fixture reads"),
    )
    .expect("the fixture parses");
    let rows = read_shells(&doc["rows"]["shells"]);
    let cols = read_shells(&doc["cols"]["shells"]);
    assert_eq!(
        Some(u64::from(rows.nao_cart())),
        doc["rows"]["nao"].as_u64()
    );
    assert_eq!(
        Some(u64::from(cols.nao_cart())),
        doc["cols"]["nao"].as_u64()
    );
    let cart: Vec<f64> = doc["int1e_ovlp_cross"]["values"]
        .as_array()
        .expect("the values")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect();
    let want = to_spherical(&cart, &rows, &cols);
    (rows, cols, want)
}

/// A libcint fixture both ways: `S_{rows,cols}`, and `S_{cols,rows}`
/// transposed back.
fn check_both_ways(stem: &str) {
    let (rows, cols, want) = fixture(stem);
    let (nr, nc) = (rows.nao_sphe() as usize, cols.nao_sphe() as usize);
    expect_matches(&format!("{stem}, rows × cols"), &mixed(&rows, &cols), &want);
    let back = transpose(&mixed(&cols, &rows), nc, nr);
    expect_matches(&format!("{stem}, cols × rows"), &back, &want);
}

#[test]
fn sto_3g_against_6_31g_matches_libcint_both_ways() {
    check_both_ways("h2o_sto3g_x_631g");
}

#[test]
fn sto_3g_against_moved_6_31g_matches_libcint_both_ways() {
    check_both_ways("h2o_sto3g_x_631g_moved");
}

/// cc-pVDZ's d shells make the columns' `U` no identity.
#[test]
fn sto_3g_against_cc_pvdz_matches_libcint_both_ways() {
    check_both_ways("h2o_sto3g_x_ccpvdz");
}

/// `basis` against itself, against [`overlap`]'s square, both triangles.
fn check_square(label: &str, basis: &BasisSet) {
    let n = basis.nao_sphe() as usize;
    let packed = overlap(basis);
    let square: Vec<f64> = (0..n * n)
        .map(|i| {
            let (p, q) = (i / n, i % n);
            packed[lower_index(p.max(q), p.min(q))]
        })
        .collect();
    expect_matches(label, &mixed(basis, basis), &square);
}

/// Every fixture's two bases, water in cc-pVDZ, and CO in cc-pVTZ, f on
/// both atoms and the bond off every axis.
#[test]
fn a_basis_against_itself_is_the_square_overlap() {
    for stem in [
        "h2o_sto3g_x_631g",
        "h2o_sto3g_x_631g_moved",
        "h2o_sto3g_x_ccpvdz",
    ] {
        let (rows, cols, _) = fixture(stem);
        check_square(&format!("{stem}, rows"), &rows);
        check_square(&format!("{stem}, cols"), &cols);
    }
    check_square("water, cc-pVDZ", &common::basis("h2o.xyz", "cc-pvdz"));
    check_square("CO, cc-pVTZ", &common::basis("co.xyz", "cc-pvtz"));
}

/// `<a|b>` of two unnormalized Cartesian primitives of momentum at most 1,
/// exponent `alpha` at `a` and `beta` at `b`, `ia` and `ib` the axis of a
/// p or `None` for an s: with `zeta = alpha + beta`,
/// `S_ss = (pi / zeta)^(3/2) exp(-alpha beta / zeta |A - B|²)`,
/// `<p_i|s> = (P - A)_i S_ss`, `<s|p_j> = (P - B)_j S_ss` and
/// `<p_i|p_j> = ((P - A)_i (P - B)_j + δ_ij / (2 zeta)) S_ss`.
fn primitive_overlap(
    alpha: f64,
    a: [f64; 3],
    ia: Option<usize>,
    beta: f64,
    b: [f64; 3],
    ib: Option<usize>,
) -> f64 {
    let zeta = alpha + beta;
    let pa: [f64; 3] = std::array::from_fn(|k| beta * (b[k] - a[k]) / zeta);
    let pb: [f64; 3] = std::array::from_fn(|k| alpha * (a[k] - b[k]) / zeta);
    let r2: f64 = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum();
    let ss = (std::f64::consts::PI / zeta).powf(1.5) * (-alpha * beta / zeta * r2).exp();
    match (ia, ib) {
        (None, None) => ss,
        (Some(i), None) => pa[i] * ss,
        (None, Some(j)) => pb[j] * ss,
        (Some(i), Some(j)) => (pa[i] * pb[j] + if i == j { 0.5 / zeta } else { 0.0 }) * ss,
    }
}

/// The Cartesian `S_{bra,ket}` of two bases of s and p shells by the
/// closed form, row-major, each p's functions in x, y, z order.
fn closed_form(bra: &BasisSet, ket: &BasisSet) -> Vec<f64> {
    let nk = ket.nao_cart() as usize;
    let at = |s: &Shell| [s.center().x, s.center().y, s.center().z];
    let axes = |s: &Shell| -> Vec<Option<usize>> {
        if s.angular_momentum() == 0 {
            Vec::from([None])
        } else {
            (0..3).map(Some).collect()
        }
    };
    let mut out = vec![0.0; bra.nao_cart() as usize * nk];
    for (i, si) in (0u32..).zip(bra.shells()) {
        for (j, sj) in (0u32..).zip(ket.shells()) {
            for (ci, &ai) in axes(si).iter().enumerate() {
                for (cj, &aj) in axes(sj).iter().enumerate() {
                    let mut v = 0.0;
                    for p in si.primitives() {
                        for q in sj.primitives() {
                            v += p.coefficient
                                * q.coefficient
                                * primitive_overlap(p.exponent, at(si), ai, q.exponent, at(sj), aj);
                        }
                    }
                    let row = bra.ao_offset_cart(i) as usize + ci;
                    out[row * nk + ket.ao_offset_cart(j) as usize + cj] = v;
                }
            }
        }
    }
    out
}

/// Water-like s and p shells, the p shell between the s shells, every
/// shell moved by `shift`.
fn sp_basis(shift: [f64; 3]) -> BasisSet {
    let at = |x: f64, y: f64, z: f64| Double3 {
        x: x + shift[0],
        y: y + shift[1],
        z: z + shift[2],
    };
    let hydrogen = |center| Shell::zipped(0, &[3.43, 0.62, 0.17], &[0.15, 0.53, 0.44], center);
    BasisSet::new(Vec::from([
        Shell::zipped(
            0,
            &[130.7, 23.8, 6.44],
            &[0.15, 0.53, 0.44],
            at(0.0, 0.0, 0.0),
        ),
        Shell::zipped(
            1,
            &[5.03, 1.17, 0.38],
            &[0.16, 0.61, 0.39],
            at(0.0, 0.0, 0.0),
        ),
        hydrogen(at(1.43, 0.21, -1.07)),
        hydrogen(at(-1.38, 0.35, -1.12)),
    ]))
}

/// One basis against itself translated: no shell of the columns on a
/// center of the rows, classes (0, 1) and (1, 0) both reached.
#[test]
fn a_basis_against_itself_translated_is_the_closed_form() {
    let rows = sp_basis([0.0; 3]);
    let cols = sp_basis([0.31, -0.22, 0.47]);
    let want = to_spherical(&closed_form(&rows, &cols), &rows, &cols);
    expect_matches("s and p translated", &mixed(&rows, &cols), &want);
    expect_matches("fresh", &overlap_mixed(&rows, &cols), &want);
}

/// No functions on one side: nothing to build, and no panic.
#[test]
fn an_empty_basis_builds_nothing() {
    let empty = BasisSet::new(Vec::new());
    assert!(overlap_mixed(&sp_basis([0.0; 3]), &empty).is_empty());
    assert!(overlap_mixed(&empty, &sp_basis([0.0; 3])).is_empty());
}

/// The matrix carries the same bits on one thread as on eight: CO in
/// cc-pVTZ against CO in cc-pVDZ at a stretched, bent geometry.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: S between CO's two bases on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let co = molecule("co.xyz");
    let bent = moved(&co, &[[0.1, -0.2, 0.05], [1.2, 1.1, -1.4]]);
    let bra = common::basis("co.xyz", "cc-pvtz");
    let ket = fb_io::basis::resolve_basis("cc-pvdz")
        .expect("a carried basis")
        .primitive_normalized()
        .place(&bent)
        .expect("the basis covers CO");
    assert!(same_bits_on_one_and_eight_threads(|| overlap_mixed(
        &bra, &ket
    )));
}
