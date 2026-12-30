use std::f64::consts::PI;

use super::*;
use crate::moments_tests::row_of;

/// The block for momentum `l` against libcint's (PySCF's) cart2sph
/// block, given row by row (rows in `cartesian_powers` order, columns
/// `m = -l ..= l`). They differ only in the overall normalization, so
/// one positive scalar, read off the entry at (`row`, `col`), maps every
/// column of libcint's onto ours, at 1e-14.
fn expect_matches_libcint_up_to_one_scale(l: i32, libcint: &[f64], row: [i32; 3], col: usize) {
    let block = solid_harmonic_block(l);
    let ncart = function_count_cart(l) as usize;
    let nsph = function_count_sphe(l) as usize;
    assert_eq!(block.len(), libcint.len());
    let r0 = row_of(l, row);
    let scale = block[r0 + col * ncart] / libcint[r0 * nsph + col];
    assert!(scale > 0.0, "{scale}");
    for r in 0..ncart {
        for c in 0..nsph {
            let (ours, theirs) = (block[r + c * ncart], scale * libcint[r * nsph + c]);
            assert!(
                (ours - theirs).abs() <= 1e-14,
                "l = {l} {r},{c}: {ours} vs {theirs}"
            );
        }
    }
}

/// `BasisHarmonics.SolidHarmonicFMatchesLibcintUpToOneScale`: libcint's
/// f block, columns `m = -3 ..= 3`, in closed form.
#[test]
fn solid_harmonic_f_matches_libcint_up_to_one_scale() {
    let a = (35.0 / (32.0 * PI)).sqrt();
    let b = (105.0 / (4.0 * PI)).sqrt();
    let c = (21.0 / (32.0 * PI)).sqrt();
    let d = (7.0 / (16.0 * PI)).sqrt();
    let e = (105.0 / (16.0 * PI)).sqrt();
    // Rows xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
    #[rustfmt::skip]
    let libcint = [
        0.0,     0.0, 0.0,     0.0,      -c,      0.0, a,
        3.0 * a, 0.0, -c,      0.0,      0.0,     0.0, 0.0,
        0.0,     0.0, 0.0,     -3.0 * d, 0.0,     e,   0.0,
        0.0,     0.0, 0.0,     0.0,      -c,      0.0, -3.0 * a,
        0.0,     b,   0.0,     0.0,      0.0,     0.0, 0.0,
        0.0,     0.0, 0.0,     0.0,      4.0 * c, 0.0, 0.0,
        -a,      0.0, -c,      0.0,      0.0,     0.0, 0.0,
        0.0,     0.0, 0.0,     -3.0 * d, 0.0,     -e,  0.0,
        0.0,     0.0, 4.0 * c, 0.0,      0.0,     0.0, 0.0,
        0.0,     0.0, 0.0,     2.0 * d,  0.0,     0.0, 0.0,
    ];
    expect_matches_libcint_up_to_one_scale(3, &libcint, [1, 1, 1], 1);
}
