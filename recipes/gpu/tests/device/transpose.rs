//! `fb_recipes::symmetrize`, `symmetrize_in_place` and `transpose` on
//! GPU 0 (tier 4), against host loops on seeded inputs. At an α a power
//! of two each entry of `α (A ± Aᵀ)` is one rounding of an exact sum on
//! either side, so the two are within `2u |exact|` of each other, and the
//! sum of a pair is the same sum whichever way round, so the result is
//! exactly symmetric or antisymmetric; a transpose rounds nothing, so it
//! is the host's bit for bit.

use crate::common;

use common::gpu0;
use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, assert_within, bits};
use fb_core_gpu::testing::{download, ledger, upload};
use fb_recipes::{Parity, symmetrize, symmetrize_in_place, transpose};

/// The unit roundoff of `f64`.
const U: f64 = f64::EPSILON / 2.0;

/// The host's `α (a_ij ± a_ji)` of a column-major `n × n`.
fn reference(a: &[f64], n: usize, alpha: f64, parity: Parity) -> Vec<f64> {
    let sign = match parity {
        Parity::Symmetric => 1.0,
        Parity::Antisymmetric => -1.0,
    };
    (0..n * n)
        .map(|k| {
            let (i, j) = (k % n, k / n);
            alpha * a[i + n * j] + sign * alpha * a[j + n * i]
        })
        .collect()
}

/// Both parities, out of place and in place: within the one-rounding bar
/// of the host's, the antisymmetric diagonal zero, the result exactly
/// symmetric or antisymmetric, and the in-place form the out-of-place
/// one's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn either_parity_is_the_hosts_out_of_place_and_in_place() {
    let n = 9;
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let mut seeded = Seeded::splitmix64(0x6864);
    for (alpha, parity) in [(0.5, Parity::Symmetric), (-2.0, Parity::Antisymmetric)] {
        let a = seeded.uniform(n * n);
        let want = reference(&a, n, alpha, parity);
        let d_a = upload(&budget, 0, stream, &a).unwrap();
        let mut out = budget.device::<f64>(0, n * n);
        symmetrize(&held, n, (alpha, parity), &d_a, &mut out).unwrap();
        let got = download(&budget, 0, stream, &out).unwrap();
        let bar = 2.0 * U * max_abs(&want) / (1.0 - U);
        assert_within(&format!("{parity:?}"), &got, &want, bar);
        for i in 0..n {
            for j in 0..n {
                let (x, y) = (got[i + n * j], got[j + n * i]);
                let mirror = match parity {
                    Parity::Symmetric => y,
                    Parity::Antisymmetric => -y,
                };
                assert!(
                    x == mirror,
                    "{parity:?}: ({i}, {j}) is {x:e}, its mirror {mirror:e}"
                );
            }
        }

        let mut in_place = upload(&budget, 0, stream, &a).unwrap();
        let mut scratch = budget.device::<f64>(0, n * n);
        symmetrize_in_place(&held, n, (alpha, parity), &mut in_place, &mut scratch).unwrap();
        let again = download(&budget, 0, stream, &in_place).unwrap();
        assert_eq!(bits(&again), bits(&got), "{parity:?} in place");
    }
}

/// A stack of three `7 × 5`s into an output two elements longer: each
/// `5 × 7` the host's transpose bit for bit, and the tail past the stack
/// never written.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_rectangular_stack_is_the_hosts_transpose() {
    let (rows, cols, batch) = (7, 5, 3);
    let size = rows * cols;
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let a = Seeded::splitmix64(0x6864_0001).uniform(size * batch);
    let mut want = vec![f64::NAN; size * batch + 2];
    for k in 0..batch {
        for j in 0..cols {
            for i in 0..rows {
                want[k * size + j + cols * i] = a[k * size + i + rows * j];
            }
        }
    }
    let d_a = upload(&budget, 0, stream, &a).unwrap();
    let mut out = upload(&budget, 0, stream, &vec![f64::NAN; want.len()]).unwrap();
    transpose(&held, (rows, cols, batch), &d_a, &mut out).unwrap();
    let got = download(&budget, 0, stream, &out).unwrap();
    assert_eq!(bits(&got), bits(&want));
}
