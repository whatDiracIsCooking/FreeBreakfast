//! `fb_recipes::orient_columns` on GPU 0 (tier 4): the sign convention
//! on a block whose answer is known, and on syevd's eigenvectors of a
//! symmetry-blocked matrix whose symmetry zeros carry round-off, where
//! syevd's own signs follow that round-off.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use std::collections::BTreeSet;

use common::{device, gpu0, host, ledger};
use fb_core::testing::Seeded;
use fb_recipes::orient_columns;

/// The tie window `orient_columns` documents, relative to a column's
/// largest magnitude.
const TIE: f64 = 1e-6;

/// The sign element of a column by the documented rule: its first row
/// whose magnitude is at least `1 − TIE` of the largest.
fn sign_element(column: &[f64]) -> usize {
    let largest = column.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    column
        .iter()
        .position(|x| x.abs() >= largest * (1.0 - TIE))
        .unwrap()
}

/// A 3 × 4 block at leading dimension 5, whose answer is known: a column
/// whose largest is negative, one whose largest is positive, a tie of
/// opposite signs inside the window with the earlier row negative, and a
/// column of zeros. Each column comes back negated where its sign element
/// was negative and bitwise as it was where not; the two rows past m,
/// NaN, are neither read nor written, and an m or n of 0 is no launch.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_column_takes_its_sign_elements_sign() {
    let (m, n, lda) = (3, 4, 5);
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let columns: [[f64; 3]; 4] = [
        [0.1, -0.9, 0.3],
        [-0.2, 0.8, -0.5],
        [-0.6, 0.6 + 1e-9, 0.1],
        [0.0, -0.0, 0.0],
    ];
    let mut a = vec![f64::NAN; lda * n];
    for (j, column) in columns.iter().enumerate() {
        a[j * lda..j * lda + m].copy_from_slice(column);
    }
    let mut d = device(&budget, held.stream(), &a);
    orient_columns(&held, m as i32, n as i32, &mut d, lda as i32).unwrap();
    orient_columns(&held, 0, n as i32, &mut d, lda as i32).unwrap();
    orient_columns(&held, m as i32, 0, &mut d, lda as i32).unwrap();
    let got = host(&budget, held.stream(), &d, lda * n);
    let flipped = [true, false, true, false];
    for (j, column) in columns.iter().enumerate() {
        for i in 0..m {
            let want = if flipped[j] { -column[i] } else { column[i] };
            assert_eq!(
                got[i + j * lda].to_bits(),
                want.to_bits(),
                "column {j}, row {i}: {} against {want}",
                got[i + j * lda]
            );
        }
        for i in m..lda {
            assert!(got[i + j * lda].is_nan(), "column {j}: row {i} past m");
        }
    }
}

/// The issue's case: a 12 × 12 symmetric matrix of three interleaved
/// 4 × 4 blocks (rows `k`, `k + 3`, `k + 6`, `k + 9` of block `k`), each
/// eigenvector inside one block and zero elsewhere, the zeros between the
/// blocks drawn afresh each call as ±1e-17. The third block is symmetric
/// under the exchange of its first two rows, so one of its eigenvectors is
/// `(1, −1, 0, 0)/√2` on them: a tie of opposite signs that syevd's
/// round-off breaks either way. syevd's eigenvectors of 20 such draws,
/// each through `orient_columns`, have one sign pattern (the sign of every
/// element over 1e-8), and each column's sign element by the documented
/// rule is positive. syevd's own patterns over the same draws are counted
/// and printed, not held: they are what the issue saw vary.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn syevds_vectors_of_noisy_symmetry_zeros_take_one_sign_pattern() {
    const N: usize = 12;
    const DRAWS: usize = 20;
    const NOISE: f64 = 1e-17;
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let lwork = held.syevd_lwork(N).unwrap();
    let mut w = budget.device::<f64>(0, N);
    let mut work = budget.device::<f64>(0, lwork);
    let mut info = budget.device::<i32>(0, 1);

    // The three blocks, fixed: block k's diagonal near 4k to 4k + 3, its
    // off-diagonal at most 0.2, keeps every eigenvalue apart (the gap is
    // held below).
    let mut state = Seeded::splitmix64(1144);
    let mut blocks = [[0.0; 16]; 3];
    for (k, block) in blocks.iter_mut().enumerate() {
        for j in 0..4 {
            for i in 0..=j {
                let x = if i == j {
                    (4 * k + i) as f64 + 0.25 * state.next_f64()
                } else {
                    0.2 * state.next_f64()
                };
                block[i + 4 * j] = x;
                block[j + 4 * i] = x;
            }
        }
    }
    // The third: rows 0 and 1 exchangeable, B = P B P.
    let b = &mut blocks[2];
    b[1 + 4] = b[0];
    for r in 2..4 {
        b[1 + 4 * r] = b[4 * r];
        b[r + 4] = b[r];
    }

    let mut oriented = BTreeSet::new();
    let mut raw = BTreeSet::new();
    let mut noise = Seeded::splitmix64(9001);
    for _ in 0..DRAWS {
        let mut a = [0.0; N * N];
        for j in 0..N {
            for i in 0..j {
                let x = if i % 3 == j % 3 {
                    blocks[i % 3][i / 3 + 4 * (j / 3)]
                } else {
                    NOISE * noise.next_f64().signum()
                };
                a[i + N * j] = x;
                a[j + N * i] = x;
            }
            a[j + N * j] = blocks[j % 3][(j / 3) * 5];
        }
        let mut d = device(&budget, held.stream(), &a);
        held.syevd(N, &mut d, &mut w, &mut work, &mut info).unwrap();
        let before = host(&budget, held.stream(), &d, N * N);
        orient_columns(&held, N as i32, N as i32, &mut d, N as i32).unwrap();
        let v = host(&budget, held.stream(), &d, N * N);
        assert_eq!(host(&budget, held.stream(), &info, 1), [0], "syevd's flag");
        let values = host(&budget, held.stream(), &w, N);
        let gap = values
            .windows(2)
            .map(|p| p[1] - p[0])
            .fold(f64::MAX, f64::min);
        assert!(gap > 1e-3, "the eigenvalues are apart: a gap of {gap:e}");

        for (j, column) in v.chunks(N).enumerate() {
            let at = sign_element(column);
            assert!(
                column[at] > 0.0,
                "column {j}: its sign element, row {at}, is {}",
                column[at]
            );
        }
        let pattern = |v: &[f64]| -> Vec<i8> {
            v.iter()
                .map(|x| if x.abs() > 1e-8 { x.signum() as i8 } else { 0 })
                .collect()
        };
        oriented.insert(pattern(&v));
        raw.insert(pattern(&before));
    }
    println!(
        "{} sign pattern(s) oriented, syevd's own {} in {DRAWS} draws",
        oriented.len(),
        raw.len()
    );
    assert_eq!(oriented.len(), 1, "the oriented sign patterns");
}
