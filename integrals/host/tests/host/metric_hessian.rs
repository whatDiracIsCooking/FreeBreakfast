//! The metric's derivatives the Hessian reads, on a skew water (no
//! symmetry to hide a sign) in cc-pVDZ-JKFIT and cc-pVTZ-JKFIT, each
//! contracted with a random symmetric W.
//!
//! **The second derivative** against a central difference, at
//! h = 1e-4 bohr, of the crate's own `metric_gradient` at that W, along
//! two seeded random unit directions v of all the atoms at once: `H v`
//! against the difference of the gradient along v. The three-point
//! difference's truncation, `h² f‴ / 6`, is about 1e-7 here, so the
//! five-point one at the same h is taken,
//! `(8 (g(+h v) - g(-h v)) - (g(+2h v) - g(-2h v))) / 12h`. Its truncation
//! is `h⁴ f⁽⁵⁾ / 30`, under 1e-17 for any fifth derivative below 1e2 times
//! the third's, and what is left is rounding: each gradient's absolute
//! rounding `ε` reaches the difference as at most `18 ε / 12h`. A gradient
//! entry is a sum over the `n²` entries of W, each meeting its pair's
//! derivative, so `ε <= sqrt(n²) u max |g|`, `u` the unit roundoff, and
//! the bar is `1.5 n u max |g| / h`: 4e-9 and 1.3e-8 for these sets.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with the gradient at the undisplaced
//! geometry beside it, to `tests/data/metric_hessian_fd.json`
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"). The check holds the gradient to that copy first, the
//! guard, within its rounding `ε = n u max |g|` above.
//!
//! **M¹**, contracted with W as `metric_gradient` contracts it, against
//! `metric_gradient`: the same primitives, summed in another order, so
//! within 1e-12 of the largest entry.

use crate::common;

use std::collections::BTreeMap;

use common::{displaced, fd, random_symmetric, same_bits_on_one_and_eight_threads, skew_water};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::max_abs;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar of M¹ against the gradient, relative to its largest entry.
const SAME_BAR: f64 = 1e-12;
/// The fitting sets.
const SETS: [&str; 2] = ["cc-pvdz-jkfit", "cc-pvtz-jkfit"];
/// The seed of W.
const SEED: u64 = 0x2145;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/metric_hessian_fd.json`.
const TEST: &str = "metric_hessian";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// The fitting set `name` on `m`, primitive-normalized as the DF steps do.
fn aux(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_aux_basis(name)
        .expect("a carried aux basis")
        .primitive_normalized()
        .place(m)
        .expect("the aux basis covers the molecule")
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the metric's Hessian against its gradient's central difference"
)]
fn the_metric_hessian_is_the_gradients_central_difference() {
    let m = skew_water();
    let n3 = 3 * m.atoms().len();
    for name in SETS {
        let reference = fd::read(TEST, &TAKEN, name);
        let basis = aux(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(SEED, n);
        let g = metric_gradient(&basis, &w);
        let unit = n as f64 * f64::EPSILON / 2.0 * max_abs(&g);
        let moved_by = fd::guard(TEST, &reference, &g, unit);
        let got = metric_hessian(&basis, &w);
        assert_eq!(got.len(), n3 * n3, "{name}: the length");
        let bar = 1.5 * unit / H;
        let mut worst = 0.0_f64;
        for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
            let v = fd::direction(seed, n3);
            for r in 0..n3 {
                // Column c is the derivative by coordinate c.
                let hv: f64 = (0..n3).map(|c| got[r * n3 + c] * v[c]).sum();
                worst = worst.max((hv - want[r]).abs());
            }
        }
        println!(
            "{name}: n {n}, seed {SEED:#x}, directions {DIRECTIONS:#x?}, guard moved \
             {moved_by:.2e} of {unit:.2e}, max |H| {:.3e}, max |H v - five-point| = \
             {worst:.2e}, bar {bar:.2e}",
            max_abs(&got)
        );
        assert!(worst <= bar, "{name}: {worst:e} > {bar:e}");
    }
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each set, the gradient at the skew
/// water, the guard's value, and its five-point central difference along
/// each direction,
/// `(8 (g(+h v) - g(-h v)) - (g(+2h v) - g(-2h v))) / 12h`, written to
/// `tests/data/metric_hessian_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: writes its references only under FB_WRITE_FD_REFERENCES=1, never interpreted"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let m = skew_water();
    let mut cases = BTreeMap::new();
    for name in SETS {
        let w = random_symmetric(SEED, aux(name, &m).nao_sphe() as usize);
        let g = |by: f64, v: &[f64]| metric_gradient(&aux(name, &displaced(&m, by, v)), &w);
        // FIRST_5 summed as the committed reference was, not as fb_core::stencil sums.
        let difference = DIRECTIONS
            .iter()
            .map(|&seed| {
                let v = fd::direction(seed, 3 * m.atoms().len());
                let (plus, minus) = (g(H, &v), g(-H, &v));
                let (plus2, minus2) = (g(2.0 * H, &v), g(-2.0 * H, &v));
                (0..plus.len())
                    .map(|r| (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H))
                    .collect()
            })
            .collect();
        cases.insert(
            name.to_owned(),
            fd::Case {
                value: metric_gradient(&aux(name, &m), &w),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): M1 contracted against the metric's gradient"
)]
fn m1_contracted_is_the_metric_gradient() {
    let m = skew_water();
    for name in SETS {
        let basis = aux(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(SEED, n);
        let mut m1 = vec![0.0; 3 * n * n];
        metric_derivative_into(&basis, &mut m1);
        // Each atom's spherical rows.
        let rows = |atom: u32| {
            let first = basis.atom_shell_offset(atom);
            let last = first + basis.atom_shell_count(atom);
            let end = if last < basis.nshells() {
                basis.ao_offset_sphe(last) as usize
            } else {
                n
            };
            basis.ao_offset_sphe(first) as usize..end
        };
        // Σ_PQ W_PQ ([P on A] M¹[k][P][Q] + [Q on A] M¹[k][Q][P]), W
        // symmetric: twice the rows of A.
        let mut contracted = Vec::new();
        for atom in 0..basis.natoms() {
            for k in 0..3 {
                let mut sum = 0.0;
                for p in rows(atom) {
                    for q in 0..n {
                        sum += w[p + n * q] * m1[k * n * n + p + n * q];
                    }
                }
                contracted.push(2.0 * sum);
            }
        }
        let want = metric_gradient(&basis, &w);
        let scale = max_abs(&want);
        let worst = contracted
            .iter()
            .zip(&want)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "{name}: n {n}, max |g| {scale:.3e}, max |M¹ W - g| / max |g| = {:.2e}",
            worst / scale
        );
        assert!(
            worst <= SAME_BAR * scale,
            "{name}: {contracted:?} against {want:?}"
        );
    }
}

/// Both carry the same bits on one thread as on eight: each task writes
/// its own atom's pairs or its own shell's columns, and the Hessian's
/// diagonal blocks are summed in the atoms' order.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the metric's Hessian on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = aux(SETS[0], &skew_water());
    let n = basis.nao_sphe() as usize;
    let w = random_symmetric(SEED, n);
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut out = metric_hessian(&basis, &w);
        let mut m1 = vec![0.0; 3 * n * n];
        metric_derivative_into(&basis, &mut m1);
        out.extend(m1);
        out
    }));
}
