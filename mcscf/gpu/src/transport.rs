//! Carries λ from one MD step's geometry to the next by the MO overlap, the
//! block solve's start ([`crate::zvector::BlockTenants::solve`],
//! `docs/casscf_gradient.md`, "The state-averaged Lagrangian").
//!
//! The rows of λ are pair rotations and CI vectors in the step's own MO
//! frame, so they carry by the overlap of the two frames, not by an AO
//! density:
//!
//! - **The orbital rows** through `U = C_fromᵀ S_to C_to`, κ' = Uᵀ κ U
//!   read back at the non-redundant pairs (κ_pq = x_pq, κ_qp = −x_pq,
//!   p > q).
//! - **The CI rows** root by root, times the sign s_r of the root's
//!   overlap `c_r^fromᵀ c_r^to` (a root's sign is its solver's, and it
//!   flips between steps), then projected off every root at `to`.
//! - **The rotation rows** Θ_sr times s_r s_s.
//! - **A column bilinear in two roots**, a coupling's g^(IJ), flips with
//!   their signs: the whole column is then times s_I s_J.
//!
//! From a frame to itself it is the identity to rounding. Host
//! arithmetic once a step: S C_to's `n_ao² m`, then `m³` a column.

use contracts::debug_requires;
use fb_core::{eq, le};

use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;

/// The host work [`transport`] takes for `n_ao` AOs and `n_mo` orbitals:
/// a column of S C_to, U, κ and κ U.
#[must_use]
pub fn work_len(n_ao: usize, n_mo: usize) -> usize {
    n_ao + 3 * n_mo * n_mo
}

/// Carries λ's columns in place from the frame of the orbitals `orbitals.0`
/// and the roots `roots.0` to that of `orbitals.1` and `roots.1`.
///
/// The columns are `lambda`'s orbital, CI and rotation stacks, a column
/// after another, as [`crate::zvector::Lambda`] holds them; `overlap` the AO
/// overlap at the new geometry; each column's pair of roots its right-hand
/// side is bilinear in, if any, in `columns`. The pairs and the rotating
/// pairs are `pairs`' and `weights`'. The orbitals are `n_ao × m`
/// column-major, the roots side by side in the full layout. The roots'
/// overlaps `c_r^fromᵀ c_r^to` into `overlaps`, near ±1 for roots that
/// carried in order: a caller reads a swap off them. In `work`, [`work_len`]
/// long.
#[debug_requires(
    eq!(overlap.len().isqrt().pow(2), overlap.len())
        && le!(1, overlap.len())
        && eq!(orbitals.0.len(), orbitals.1.len())
        && eq!(orbitals.0.len() % overlap.len().isqrt(), 0),
    "the orbitals are n_ao × m, S n_ao × n_ao"
)]
#[debug_requires(
    le!(1, weights.len())
        && eq!(overlaps.len(), weights.len())
        && eq!(roots.0.len(), roots.1.len())
        && eq!(roots.0.len() % weights.len(), 0),
    "a root a weight, both frames' alike"
)]
#[debug_requires(
    eq!(lambda.0.len(), columns.len() * pairs.count())
        && eq!(lambda.1.len(), columns.len() * roots.1.len())
        && eq!(
            lambda.2.len(),
            columns.len() * rotating_pairs(weights).filter(|&p| p).count()
        ),
    "λ is laid out a column after another"
)]
#[debug_requires(
    columns.iter().flatten().all(|&(i, j)| i < weights.len() && j < weights.len()),
    "a column's pair is of the roots"
)]
#[debug_requires(
    eq!(
        work.len(),
        work_len(overlap.len().isqrt(), orbitals.0.len() / overlap.len().isqrt())
    ),
    "the work is work_len's"
)]
pub fn transport(
    orbitals: (&[f64], &[f64]),
    overlap: &[f64],
    roots: (&[f64], &[f64]),
    (pairs, weights): (&Pairs, &[f64]),
    columns: &[Option<(usize, usize)>],
    lambda: (&mut [f64], &mut [f64], &mut [f64]),
    (work, overlaps): (&mut [f64], &mut [f64]),
) {
    let n = overlap.len().isqrt();
    let m = orbitals.0.len() / n;
    let (from, to) = orbitals;
    let count = pairs.count();
    let r = weights.len();
    let dim = roots.0.len() / r;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    let (t, rest) = work.split_at_mut(n);
    let (u, rest) = rest.split_at_mut(m * m);
    let (kappa, v) = rest.split_at_mut(m * m);

    // U = C_fromᵀ S_to C_to, a column of S_to C_to at a time.
    for (j, c_to) in to.chunks(n).enumerate() {
        t.fill(0.0);
        for (s, c) in overlap.chunks(n).zip(c_to) {
            if *c != 0.0 {
                for (x, s) in t.iter_mut().zip(s) {
                    *x += s * c;
                }
            }
        }
        for (i, c_from) in from.chunks(n).enumerate() {
            u[i + m * j] = dot(c_from, t);
        }
    }

    // The roots' overlaps, whose signs align them, and the rotating pairs
    // (r, s), r < s.
    for (o, (a, b)) in overlaps
        .iter_mut()
        .zip(roots.0.chunks(dim).zip(roots.1.chunks(dim)))
    {
        *o = dot(a, b);
    }
    let sign = |root: usize| overlaps[root].signum();
    let rotating = || {
        (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .zip(rotating_pairs(weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair))
    };
    let p = rotating().count();

    for (x, parity) in columns.iter().enumerate() {
        let parity = parity.map_or(1.0, |(i, j)| sign(i) * sign(j));
        // κ, then V = κ U and κ'_pq = Σ_i U_ip V_iq at the pairs.
        let orbital = &mut lambda.0[x * count..][..count];
        kappa.fill(0.0);
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    kappa[p + m * q] = orbital[at];
                    kappa[q + m * p] = -orbital[at];
                }
            }
        }
        v.fill(0.0);
        for (column, u) in v.chunks_mut(m).zip(u.chunks(m)) {
            for (k, x) in kappa.chunks(m).zip(u) {
                if *x != 0.0 {
                    for (y, k) in column.iter_mut().zip(k) {
                        *y += k * x;
                    }
                }
            }
        }
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    orbital[at] = parity * dot(&u[p * m..][..m], &v[q * m..][..m]);
                }
            }
        }
        // The CI rows root by root, signs aligned, then off every root at
        // `to`.
        let ci = &mut lambda.1[x * r * dim..][..r * dim];
        for (root, block) in ci.chunks_mut(dim).enumerate() {
            for y in block.iter_mut() {
                *y *= parity * sign(root);
            }
            for c in roots.1.chunks(dim) {
                let along = dot(block, c);
                for (y, c) in block.iter_mut().zip(c) {
                    *y -= along * c;
                }
            }
        }
        for (theta, (low, high)) in lambda.2[x * p..][..p].iter_mut().zip(rotating()) {
            *theta *= parity * sign(low) * sign(high);
        }
    }
}

#[cfg(test)]
#[expect(clippy::disallowed_macros, reason = "a test's own host arrays")]
mod tests {
    use super::*;

    /// A frame: orbitals over four AOs, m = 4 (one core, two active, one
    /// virtual), S the identity, and two roots of four determinants.
    struct Frame {
        c: Vec<f64>,
        roots: Vec<f64>,
    }

    /// λ's orbital, CI and rotation stacks.
    type Stacks = (Vec<f64>, Vec<f64>, Vec<f64>);

    const M: usize = 4;
    const DIM: usize = 4;
    const WEIGHTS: [f64; 2] = [0.6, 0.4];

    fn pairs() -> Pairs {
        Pairs::new(M, 1, 2).unwrap()
    }

    /// An orthogonal C over M AOs: a rotation of the identity by `angle`
    /// in each plane (i, i + 1), so S = 1 and Cᵀ S C = 1.
    fn frame(angle: f64, signs: [f64; 2]) -> Frame {
        let mut c: Vec<f64> = (0..M * M)
            .map(|at| f64::from(u8::from(at % M == at / M)))
            .collect();
        for i in 0..M - 1 {
            let (cos, sin) = (angle.cos(), angle.sin());
            for row in 0..M {
                let (a, b) = (c[row + M * i], c[row + M * (i + 1)]);
                c[row + M * i] = cos * a - sin * b;
                c[row + M * (i + 1)] = sin * a + cos * b;
            }
        }
        let root = |at: usize, sign: f64| {
            let mut x = vec![0.0; DIM];
            x[at] = sign;
            x
        };
        let roots = [root(0, signs[0]), root(1, signs[1])].concat();
        Frame { c, roots }
    }

    fn identity() -> Vec<f64> {
        (0..M * M)
            .map(|at| f64::from(u8::from(at % M == at / M)))
            .collect()
    }

    /// λ's three stacks, one column: every pair, CI rows off both roots
    /// at the frame of `frame(.., [1, 1])`, and Θ.
    fn lambda() -> Stacks {
        let count = pairs().count();
        let orbital = (0..count).map(|i| 0.1 * (i as f64 + 1.0)).collect();
        let ci = vec![0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.5, 0.7];
        (orbital, ci, vec![0.25])
    }

    fn carried(from: &Frame, to: &Frame, column: Option<(usize, usize)>) -> (Stacks, Vec<f64>) {
        let (mut o, mut c, mut t) = lambda();
        let (mut work, mut overlaps) = (vec![0.0; work_len(M, M)], vec![0.0; 2]);
        transport(
            (&from.c, &to.c),
            &identity(),
            (&from.roots, &to.roots),
            (&pairs(), &WEIGHTS),
            &[column],
            (&mut o, &mut c, &mut t),
            (&mut work, &mut overlaps),
        );
        ((o, c, t), overlaps)
    }

    fn close(what: &str, got: &[f64], want: &[f64]) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-14, "{what}: {got:?} against {want:?}");
        }
    }

    /// From a frame to itself λ is unchanged, and the roots' overlaps are 1.
    #[test]
    fn a_frame_to_itself_is_the_identity() {
        let a = frame(0.3, [1.0, 1.0]);
        let ((o, c, t), overlaps) = carried(&a, &a, None);
        let (o0, c0, t0) = lambda();
        close("λ_o", &o, &o0);
        close("λ_c", &c, &c0);
        close("Θ", &t, &t0);
        close("overlaps", &overlaps, &[1.0, 1.0]);
    }

    /// A root whose sign flipped flips its CI rows and every Θ it is in,
    /// and a column of that root and another flips whole.
    #[test]
    fn a_flipped_root_flips_its_rows_and_its_pairs_columns() {
        let (a, b) = (frame(0.3, [1.0, 1.0]), frame(0.3, [1.0, -1.0]));
        let (o0, c0, t0) = lambda();
        let ((o, c, t), overlaps) = carried(&a, &b, None);
        close("overlaps", &overlaps, &[1.0, -1.0]);
        close("λ_o", &o, &o0);
        close("λ_c root 0", &c[..DIM], &c0[..DIM]);
        let flipped: Vec<f64> = c0[DIM..].iter().map(|v| -v).collect();
        close("λ_c root 1", &c[DIM..], &flipped);
        close("Θ", &t, &[-t0[0]]);
        let ((o, c, t), _) = carried(&a, &b, Some((0, 1)));
        let minus = |x: &[f64]| x.iter().map(|v| -v).collect::<Vec<f64>>();
        close("the pair's λ_o", &o, &minus(&o0));
        close("the pair's λ_c root 0", &c[..DIM], &minus(&c0[..DIM]));
        close("the pair's λ_c root 1", &c[DIM..], &c0[DIM..]);
        close("the pair's Θ", &t, &t0);
    }

    /// κ' = Uᵀ κ U at the pairs: from the AO frame C = 1 to an
    /// orthogonal C = R, U = R, against Rᵀ κ R by hand.
    #[test]
    fn the_orbital_rows_rotate_by_the_overlap() {
        let (a, b) = (frame(0.0, [1.0, 1.0]), frame(0.2, [1.0, 1.0]));
        let r = b.c.clone();
        let ((o, _, _), _) = carried(&a, &b, None);
        let pairs = pairs();
        let (o0, _, _) = lambda();
        let mut kappa = vec![0.0; M * M];
        for q in 0..M {
            for p in q + 1..M {
                if let Some(at) = pairs.position(p, q) {
                    kappa[p + M * q] = o0[at];
                    kappa[q + M * p] = -o0[at];
                }
            }
        }
        // Rᵀ κ R by hand.
        let at = |x: &[f64], i: usize, j: usize| x[i + M * j];
        let mut want = vec![0.0; pairs.count()];
        for q in 0..M {
            for p in q + 1..M {
                if let Some(to) = pairs.position(p, q) {
                    want[to] = (0..M)
                        .flat_map(|i| (0..M).map(move |j| (i, j)))
                        .map(|(i, j)| at(&r, i, p) * at(&kappa, i, j) * at(&r, j, q))
                        .sum();
                }
            }
        }
        close("λ_o", &o, &want);
    }
}
