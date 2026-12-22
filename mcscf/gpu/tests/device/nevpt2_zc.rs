//! `fb_mcscf::nevpt2::zc::multipliers` on constructed (A, ε): the division
//! on the core–core and virtual–virtual pairs and nothing else, and each
//! branch of the degenerate-pair rule under the 1e-6 Eh gap
//! (`docs/nevpt2_gradient.md`, "The inactive multipliers z^c"). On the
//! host: nothing here needs a GPU.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host arrays, a few dozen doubles"
)]

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::zc::multipliers;

/// Three core orbitals, the first frozen, one active and three virtuals.
const F: Functional = Functional {
    counts: Counts {
        aux: 1,
        core: 2,
        act: 1,
        virt: 3,
    },
    frozen: 1,
    electrons: 2,
    tile_bytes: TILE_BYTES,
};
const M: usize = 7;

/// A antisymmetric, `A_pq = value = −A_qp` at `(p, q)` for each entry, and
/// one large entry on an active–virtual pair that sets A's largest.
fn source(entries: &[(usize, usize, f64)]) -> Vec<f64> {
    let mut a = vec![0.0; M * M];
    for &(p, q, v) in entries.iter().chain(&[(5, 3, 1.0)]) {
        a[p + M * q] = v;
        a[q + M * p] = -v;
    }
    a
}

/// Well-separated energies, the active 0 (not read).
const EPSILON: [f64; M] = [-20.0, -1.3, -0.7, 0.0, 0.2, 0.5, 1.1];

/// Off the floor, z_pq = z_qp = −A_pq / (2 (ε_p − ε_q)) on every core–core
/// pair, the frozen orbital's included, and every virtual–virtual one,
/// bitwise the division; zero on the diagonal, on the active row and
/// column and across the spaces, whatever A holds there; and `max_z` and
/// `min_gap` the largest quotient and the smallest gap.
#[test]
fn off_the_floor_each_inactive_pair_is_one_division_and_nothing_else_is_written() {
    let mut a = vec![0.0; M * M];
    for q in 0..M {
        for p in q + 1..M {
            let v = 0.01 * (1 + p + M * q) as f64;
            a[p + M * q] = v;
            a[q + M * p] = -v;
        }
    }
    let mut z = vec![f64::NAN; M * M];
    let got = multipliers(&F, &a, &EPSILON, &mut z).unwrap();
    let (mut max_z, mut min_gap) = (0.0_f64, f64::INFINITY);
    for q in 0..M {
        for p in 0..M {
            let space = |x: usize| match x {
                0..3 => 0,
                3 => 1,
                _ => 2,
            };
            let paired = p != q && space(p) == space(q) && space(p) != 1;
            let want = match paired {
                true => {
                    let (hi, lo) = (p.max(q), p.min(q));
                    let gap = EPSILON[hi] - EPSILON[lo];
                    let value = -a[hi + M * lo] / (2.0 * gap);
                    max_z = max_z.max(value.abs());
                    min_gap = min_gap.min(gap.abs());
                    value
                }
                false => 0.0,
            };
            assert_eq!(z[p + M * q].to_bits(), want.to_bits(), "z at ({p}, {q})");
        }
    }
    assert_eq!(got.max_z, max_z);
    assert_eq!(got.min_gap, min_gap);
}

/// The rule's three branches, each on a pair under the 1e-6 Eh floor, A's
/// largest 1 (its rounding bound 49 unit roundoffs, 5.4e-15):
///
/// - |A_pq| = 2e-8, past 1e-8: refused `Numerical`, naming both orbitals;
/// - |A_pq| = 1e-15, under the bound: z = 0;
/// - |A_pq| = 1e-12 at a gap of 5e-7: the division, −1e-6; and on the
///   corner, the same A at a gap of 1e-12 or of exactly 0, a quotient past
///   1e-8 / (2 · 1e-6): z = 0.
///
/// `min_gap` counts the degenerate pair.
#[test]
fn under_the_gap_floor_a_pair_is_refused_zeroed_or_divided_by_its_a() {
    let degenerate = |gap: f64| {
        let mut e = EPSILON;
        e[5] = e[4] + gap;
        e
    };
    let mut z = vec![0.0; M * M];

    let refused = multipliers(&F, &source(&[(5, 4, 2e-8)]), &degenerate(5e-7), &mut z)
        .expect_err("|A| past 1e-8 under the floor is refused");
    assert_eq!(refused.kind, ErrorKind::Numerical, "{refused}");
    assert!(
        refused.message.contains("orbitals 5 and 4"),
        "names both orbitals: {refused}"
    );
    // A core pair, the frozen orbital in it.
    let refused = multipliers(
        &F,
        &source(&[(1, 0, -3e-8)]),
        &{
            let mut e = EPSILON;
            e[0] = e[1] - 2e-7;
            e
        },
        &mut z,
    )
    .expect_err("a core pair too");
    assert!(refused.message.contains("orbitals 1 and 0"), "{refused}");

    let got = multipliers(&F, &source(&[(5, 4, 1e-15)]), &degenerate(5e-7), &mut z).unwrap();
    assert_eq!(
        (z[5 + M * 4], z[4 + M * 5]),
        (0.0, 0.0),
        "under A's rounding"
    );
    assert!(
        (got.min_gap - 5e-7).abs() < 1e-15,
        "min_gap {}",
        got.min_gap
    );

    multipliers(&F, &source(&[(5, 4, 1e-12)]), &degenerate(5e-7), &mut z).unwrap();
    let want = -1e-12 / (2.0 * (degenerate(5e-7)[5] - degenerate(5e-7)[4]));
    assert_eq!(z[5 + M * 4], want, "divided under the floor");
    assert_eq!(z[4 + M * 5], want);
    assert!((want + 1e-6).abs() < 1e-14, "{want}");

    for gap in [1e-12, 0.0] {
        let got = multipliers(&F, &source(&[(5, 4, 1e-12)]), &degenerate(gap), &mut z).unwrap();
        assert_eq!(z[5 + M * 4], 0.0, "the corner at a gap of {gap:e}");
        assert!(got.max_z.is_finite());
    }
}
