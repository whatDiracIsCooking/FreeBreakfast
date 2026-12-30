//! `fb-mrpt`'s cubic harness point, `mcscf/gpu/tests/data/nevpt2_cubic_point/`,
//! as the NEVPT2 cubic's device binaries read it: a file of it, an array of
//! it, and a cube along three of its directions.

use std::path::{Path, PathBuf};

/// `fb-mrpt`'s harness point's file `file`.
pub(crate) fn point(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_cubic_point")
        .join(file)
}

/// The harness array `name` in C order, and its shape.
pub(crate) fn array(name: &str) -> (Vec<usize>, Vec<f64>) {
    let file = point(name);
    let shape = fb_io::npy::read_npy_shape(&file).unwrap();
    let mut a = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&file, &shape, &mut a).unwrap();
    (shape, a)
}

/// Σ_ABC a_A b_B c_C t_ABC.
pub(crate) fn along_cube(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64])) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            for (k, z) in c.iter().enumerate() {
                sum += x * y * z * t[(i * n + j) * n + k];
            }
        }
    }
    sum
}
