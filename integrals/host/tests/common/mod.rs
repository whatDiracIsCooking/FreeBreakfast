//! What the host integrals' tests share: a file of a fixture directory of
//! `tests/data`, a geometry of the workspace's `tests/data`, a basis
//! or an aux basis placed on it, and the comparison of a packed lower
//! triangle with a PySCF reference at the bar.

#![allow(
    dead_code,
    reason = "each test binary uses its own part of what the tests share"
)]

use std::path::{Path, PathBuf};

use fb_core::primitives::lower_index;

/// The bar, relative to the reference's largest magnitude.
pub const BAR: f64 = 1e-12;

/// `file` of the fixture directory `tests/data/<dir>/`.
pub fn data(dir: &str, file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(dir)
        .join(file)
}

/// A geometry of the workspace's `tests/data/`, shared by the crates' tests.
pub fn geometry(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(file)
}

/// The molecule of the geometry `xyz`, neutral and a singlet.
pub fn molecule(xyz: &str) -> fb_basis::molecule::Molecule {
    fb_io::xyz::read_xyz(&geometry(xyz), 0, 1).expect("the XYZ file reads")
}

/// `basis_name` placed on `xyz`, primitive-normalized as the pipeline does.
pub fn basis(xyz: &str, basis_name: &str) -> fb_basis::BasisSet {
    fb_io::basis::resolve_basis(basis_name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(&molecule(xyz))
        .expect("the basis covers the molecule")
}

/// The aux basis `aux_name` placed on `xyz`, primitive-normalized as the
/// pipeline does.
pub fn aux_basis(xyz: &str, aux_name: &str) -> fb_basis::BasisSet {
    fb_io::basis::resolve_aux_basis(aux_name)
        .expect("a carried aux basis")
        .primitive_normalized()
        .place(&molecule(xyz))
        .expect("the aux basis covers the molecule")
}

/// Whether `build` returns the same bits on a pool of one thread as on a
/// pool of eight: what each integral's `the_thread_count_does_not_change_a_bit`
/// asserts, since a shell pair's block depends on nothing another task
/// computes.
pub fn same_bits_on_one_and_eight_threads(build: impl Fn() -> Vec<f64> + Sync) -> bool {
    let on = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool")
            .install(&build)
    };
    let (one, many) = (on(1), on(8));
    one.len() == many.len()
        && one
            .iter()
            .zip(&many)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// `got`, a packed lower triangle, against the lower triangle of the full
/// `n × n` `reference`, at [`BAR`] relative to `max |reference|`; the size
/// and the largest error printed.
pub fn compare(label: &str, got: &[f64], reference: &Path, n: usize) {
    let want = fb_io::npy::read_npy(reference).expect("the reference reads");
    assert_eq!(want.shape, [n, n], "{label}: the function count");
    assert_eq!(got.len(), lower_index(n, 0), "{label}: the packed length");
    let scale = want.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    for p in 0..n {
        for q in 0..=p {
            worst = worst.max((got[lower_index(p, q)] - want.data[p + q * n]).abs());
        }
    }
    println!(
        "{label}: n {n}, max |ref| {scale:.6}, \
         max |got - ref| / max |ref| = {:e}, bar {BAR:e}",
        worst / scale
    );
    assert!(
        worst <= BAR * scale,
        "{label}: max |got - ref| = {worst:e} > {:e}",
        BAR * scale
    );
}
