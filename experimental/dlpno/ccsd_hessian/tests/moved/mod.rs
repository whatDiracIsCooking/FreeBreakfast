//! What the checks of `own_terms`, `fock`, `singles` and `dress` share
//! (#6582): a tangent held against an exact stencil of the function it
//! differentiates, element by element.
//!
//! [`check`] takes the function's inputs as one [`Arrays`], a direction in
//! them and two closures: the function's outputs at an input, and their
//! tangent along a direction. It moves **each array of the input alone**, the
//! others' directions zero, then **all of them together**, where the terms of
//! the product rule that two moved factors share show up. The stencil has
//! eight points, exact for a polynomial of degree eight, which no function
//! here passes. An error is over the largest element of the output array it is
//! in, and the bar `common::BAR`. An array whose two derivatives are both
//! under [`ROUNDING`] of its own value's size is zero in both: terms that
//! cancel, as `W` and a `G` of a diagonal pair with symmetric doubles do.

#![allow(dead_code)] // Each test file uses its own part.

use fb_dlpno_ccsd::linalg::add;

use crate::common::{Arrays, BAR, STEP, max_abs};

/// The central weights of eight points, `h` times the derivative: `±c_m` at
/// `±m h`.
const WEIGHTS: [f64; 4] = [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0];

/// The rounding of a function over the step, `common`'s count: 1e-12 of its
/// size.
const ROUNDING: f64 = 1e-12;

/// The derivative at 0 of `value`'s arrays.
fn stencil(value: impl Fn(f64) -> Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for (m, weight) in (1..).zip(WEIGHTS) {
        for sign in [1.0, -1.0] {
            let at = value(sign * f64::from(m) * STEP);
            if out.is_empty() {
                out = at.iter().map(|x| vec![0.0; x.len()]).collect();
            }
            for (sum, x) in out.iter_mut().zip(&at) {
                add(sum, sign * weight / STEP, x);
            }
        }
    }
    out
}

/// Two inputs moved as one.
#[derive(Clone)]
pub struct Both<A, B>(pub A, pub B);

impl<A: Arrays, B: Arrays> Arrays for Both<A, B> {
    fn arrays(&self) -> Vec<&[f64]> {
        [self.0.arrays(), self.1.arrays()].concat()
    }
    fn arrays_mut(&mut self) -> Vec<&mut [f64]> {
        let mut out = self.0.arrays_mut();
        out.extend(self.1.arrays_mut());
        out
    }
}

/// The outputs' arrays, owned: a function's or a tangent's, in one order.
pub fn owned(of: &[&dyn Arrays]) -> Vec<Vec<f64>> {
    let arrays = of.iter().flat_map(|x| x.arrays());
    arrays.map(<[f64]>::to_vec).collect()
}

/// `tangent` along `v` at `x` against the stencil of `value`: each array of
/// `x` moved alone, then all together. The largest error of each is printed
/// and returned.
///
/// # Panics
///
/// At an error above [`BAR`], outputs that do not line up, or a tangent that
/// is zero along the whole of `v`.
pub fn check<X: Arrays + Clone, V: Arrays + Clone>(
    label: &str,
    x: &X,
    v: &V,
    value: impl Fn(&X) -> Vec<Vec<f64>>,
    tangent: impl Fn(&V) -> Vec<Vec<f64>>,
) -> [f64; 2] {
    let count = v.arrays().len();
    let here = value(x);
    assert_eq!(x.arrays().len(), count, "{label}: the arrays");
    let error = |v: &V, what: &str| -> f64 {
        let analytic = tangent(v);
        let along = stencil(|h| {
            let mut moved = x.clone();
            for (x, v) in moved.arrays_mut().into_iter().zip(v.arrays()) {
                add(x, h, v);
            }
            value(&moved)
        });
        assert_eq!(analytic.len(), along.len(), "{label}: the outputs");
        let mut worst = 0.0_f64;
        for (at, (a, b)) in analytic.iter().zip(&along).enumerate() {
            assert_eq!(a.len(), b.len(), "{label}: output {at}");
            let off: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
            let size = max_abs(a).max(max_abs(b));
            let error = if size <= ROUNDING * max_abs(&here[at]) {
                0.0
            } else {
                max_abs(&off) / size
            };
            assert!(
                error <= BAR,
                "{label}, {what}, output {at}: off by {error:e}"
            );
            worst = worst.max(error);
        }
        worst
    };
    let mut alone = 0.0_f64;
    for at in 0..count {
        let mut one = v.clone();
        for (other, array) in one.arrays_mut().into_iter().enumerate() {
            if other != at {
                array.fill(0.0);
            }
        }
        alone = alone.max(error(&one, &format!("array {at} of {count}")));
    }
    let together = error(v, "all together");
    assert!(
        tangent(v).iter().any(|x| max_abs(x) > 0.0),
        "{label}: the tangent is zero"
    );
    println!("{label}: alone {alone:.1e} over {count} arrays, together {together:.1e}");
    [alone, together]
}

/// The largest of `errors` so far, into `worst`.
pub fn worst_of(worst: &mut [f64; 2], errors: [f64; 2]) {
    for (worst, error) in worst.iter_mut().zip(errors) {
        *worst = worst.max(error);
    }
}
