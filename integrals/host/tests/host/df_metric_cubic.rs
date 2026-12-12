//! The metric's third derivative, and its second at a run of weights, on
//! a skew ZnH2 (no symmetry to hide a sign) in cc-pVTZ-acCD-6-6, whose
//! zinc carries aux shells through l = 8, the Boys tables' reach three
//! orders up, and on the skew water in cc-pVTZ-JKFIT, the same code at a
//! fraction of the cost; each contracted with a random symmetric W.
//!
//! **Against a central difference**, at h = 4e-4 bohr, of the crate's own
//! `metric_hessian` at that W, along two seeded random unit directions v
//! of all the atoms at once: the tensor contracted with v on its first
//! index, `Σ_x C[x, y, z] v_x`, against the five-point difference of the
//! Hessian along v,
//! `(8 (H(+h v) - H(-h v)) - (H(+2h v) - H(-2h v))) / 12h`.
//!
//! **Rounding.** Each Hessian's absolute rounding `ε` reaches the
//! difference as at most `18 ε / 12h = 1.5 ε / h`. A Hessian entry is a
//! sum over the `n²` entries of W, each meeting its pair's derivative, a
//! random walk of `n²` terms, so `n u G`, `u` the unit roundoff and `G`
//! the Hessian's largest entry, as `metric_hessian.rs`; but each pair's
//! derivative is itself a sum over its Cartesian functions, each rounded
//! at its own size, carried to the solid harmonics by columns whose
//! 2-norm `κ_l` grows with l: 1 at s and p, 6.9 at g, 64 at l = 7 and 140
//! at l = 8. A Cartesian term's rounding reaches the harmonic value
//! weighted by the two shells' columns, so
//! `ε = n u G κ_la κ_lb`, at the largest such product over the pairs
//! that contribute, those on two atoms (`harmonic_growth`): Zn's l = 8
//! against H's g here, `κ ≈ 960` and `ε ≈ 8.6e-10`. The first estimate
//! of this test, `n u G` (9e-13) alone, left `κ` out, which the sets
//! through g of the sibling tests afford; it is cross-checked by the
//! Hessian's own noise, its jump under a 1e-13 bohr step, measured at
//! 9.2e-11, under `ε` and two orders over `n u G`.
//!
//! **Truncation.** `h⁴ H⁽⁵⁾ / 30`, the Hessian's fifth derivative along
//! v, the metric's seventh. A primitive pair on two atoms enters through
//! `R_tuv` at `μ = ab / (a + b)`, below the smaller exponent, and each
//! derivative by a center reads one order up, a factor of at most about
//! `2 sqrt(μ)` past the order's own; the largest H exponent of the set,
//! 67.7, bounds `μ` of every pair on two atoms (a pair on one atom adds
//! nothing), so `H⁽⁵⁾` is below `16.5⁵ ≈ 1.2e6` times the Hessian's scale
//! `G` (11.9), and the truncation at h = 4e-4 under `1e-8`.
//!
//! **The step** balances the two: the rounding bound `1.5 ε / h` falls as
//! h grows and the truncation rises as `h⁴`; at 4e-4 they are about
//! 3.2e-6 and 1e-8, the truncation under a tenth of the bar, while 1e-3
//! would bring it to about 5e-7, past that tenth. The difference's own
//! error bound is `1.5 ε / h` plus that truncation, and the bar is twice
//! the rounding part, `3 ε / h`, which also covers the truncation.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with the Hessian at the undisplaced
//! geometry beside it, to `tests/data/df_metric_cubic_fd.json`
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"). The check holds the Hessian to that copy first, the
//! guard, within its rounding `ε` above.
//!
//! **Symmetric under every permutation of the three indices, and summing
//! to zero over the atoms on each index**, each within 1e-12 of the
//! tensor's largest element: the first is exact by construction, every
//! order of the indices written from one value, and the second the
//! rounding of a sum of `n_atom` blocks equal but for sign by
//! construction, a few units of `u` of the largest. The ZnH2's tensor is
//! held to both beside its difference, the one evaluation serving the
//! two; the water's alone, its family's fast case.
//!
//! **The batched second derivative**, `metric_second_into` at a run of
//! three weights, bitwise `metric_hessian` called once a weight: the same
//! arithmetic for each weight, the pair's Hermite sums shared. And the
//! thread count changes no bit of either. Both are the same code at any
//! l, so both run on the water.
//!
//! The ZnH2's case is slow (`docs/testing.md`, "Slow cases"): one Hessian
//! and one third derivative through l = 8, about 7 s in the nightly's
//! debug build.

use crate::common;

use std::collections::BTreeMap;

use common::{
    displaced, fd, moved, random_symmetric, same_bits_on_one_and_eight_threads, skew_water,
};
use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_integrals_host::df_metric_cubic::metric_cubic;
use fb_integrals_host::df_metric_hessian::{metric_hessian, metric_second_into};

/// The step of the central difference, bohr.
const H: f64 = 4e-4;
/// The bar on the asymmetry and on the sums over the atoms, relative to the
/// tensor's largest element.
const INVARIANCE_BAR: f64 = 1e-12;
/// The fitting set: through l = 8 on zinc.
const SET: &str = "cc-pvtz-accd-6-6";
/// The water's fitting set.
const WATER_SET: &str = "cc-pvtz-jkfit";
/// The seed of W.
const SEED: u64 = 0x2794;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2794_0001, 0x2794_0002];
/// This file's reference, `tests/data/df_metric_cubic_fd.json`.
const TEST: &str = "df_metric_cubic";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// A ZnH2 with no symmetry, bohr: bent, and the two Zn-H bonds unequal.
fn skew_znh2() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nZn 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [0.31, -0.42, 2.87], [-0.55, 0.38, -2.79]],
    )
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0` (`docs/testing.md`, "Slow cases").
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// The fitting set on `m`, primitive-normalized as the DF steps do.
fn aux(m: &Molecule) -> BasisSet {
    aux_in(SET, m)
}

/// The fitting set `set` on `m`, primitive-normalized.
fn aux_in(set: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_aux_basis(set)
        .expect("a carried aux basis")
        .primitive_normalized()
        .place(m)
        .expect("the aux basis covers the molecule")
}

/// The largest magnitude of `v`.
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `κ_la κ_lb`, the largest over the pairs of atoms of the product of
/// their highest momenta's `κ_l`, the largest 2-norm of a column of the
/// solid harmonics at l over its Cartesian functions (module docs): the
/// pairs on one atom add nothing, and `κ_l` grows with l.
fn harmonic_growth(basis: &BasisSet) -> f64 {
    let kappa: Vec<f64> = (0..basis.natoms())
        .map(|atom| {
            let first = basis.atom_shell_offset(atom) as usize;
            let shells = &basis.shells()[first..first + basis.atom_shell_count(atom) as usize];
            let l = shells
                .iter()
                .map(|s| s.angular_momentum())
                .max()
                .unwrap_or(0);
            let v = SolidHarmonics::new(l);
            (0..v.nsph())
                .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
                .fold(0.0_f64, f64::max)
        })
        .collect();
    let mut growth = 0.0_f64;
    for (a, ka) in kappa.iter().enumerate() {
        for kb in &kappa[..a] {
            growth = growth.max(ka * kb);
        }
    }
    growth
}

/// The random symmetric W of the skew ZnH2.
fn weight() -> Vec<f64> {
    random_symmetric(SEED, aux(&skew_znh2()).nao_sphe() as usize)
}

/// The ZnH2's tensor against the difference, then its symmetry and its
/// sums over the atoms ([`holds_its_symmetry`]).
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: the metric's third derivative against its Hessian's central difference"
)]
fn the_metric_cubic_is_the_hessians_central_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = fd::read(TEST, &TAKEN, SET);
    let m = skew_znh2();
    let basis = aux(&m);
    let n = basis.nao_sphe() as usize;
    let w = weight();
    let hessian = metric_hessian(&basis, &w);
    let unit = n as f64 * f64::EPSILON / 2.0 * max_abs(&hessian) * harmonic_growth(&basis);
    let moved_by = fd::guard(TEST, &reference, &hessian, unit);
    let got = metric_cubic(&basis, &w);
    let n3 = 3 * m.atoms().len();
    assert_eq!(got.len(), n3 * n3 * n3, "the length");
    let bar = 3.0 * unit / H;
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, n3);
        for yz in 0..n3 * n3 {
            let cv: f64 = (0..n3).map(|x| got[x * n3 * n3 + yz] * v[x]).sum();
            worst = worst.max((cv - want[yz]).abs());
        }
    }
    println!(
        "{SET}: n {n}, seed {SEED:#x}, directions {DIRECTIONS:#x?}, guard moved {moved_by:.2e} \
         of {unit:.2e}, max |C| {:.3e}, max |C v - five-point| = {worst:.2e}, bar {bar:.2e}",
        max_abs(&got)
    );
    assert!(worst <= bar, "{SET}: {worst:e} > {bar:e}");
    holds_its_symmetry(SET, &got, m.atoms().len());
}

/// The tensor `got` of `natom` atoms symmetric under every permutation
/// of its indices and summing to zero over the atoms on each, at the bar.
fn holds_its_symmetry(set: &str, got: &[f64], natom: usize) {
    let n3 = 3 * natom;
    let at = |i: [usize; 3]| (i[0] * n3 + i[1]) * n3 + i[2];
    let (mut asymmetry, mut drift) = (0.0_f64, 0.0_f64);
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let v = got[at([x, y, z])];
                for p in [[x, z, y], [y, x, z], [y, z, x], [z, x, y], [z, y, x]] {
                    asymmetry = asymmetry.max((v - got[at(p)]).abs());
                }
                // The sum over the atoms on the first index, axis x % 3;
                // with the symmetry it covers the other two.
                if x < 3 {
                    let sum: f64 = (0..natom).map(|a| got[at([3 * a + x, y, z])]).sum();
                    drift = drift.max(sum.abs());
                }
            }
        }
    }
    let largest = max_abs(got);
    println!(
        "{set}: max |C| {largest:.3e}, asymmetry / max |C| = {:.2e}, \
         max |Σ_A C| / max |C| = {:.2e}, bar {INVARIANCE_BAR:e}",
        asymmetry / largest,
        drift / largest
    );
    assert!(
        asymmetry <= INVARIANCE_BAR * largest,
        "{set}: asymmetric by {asymmetry:e}"
    );
    assert!(
        drift <= INVARIANCE_BAR * largest,
        "{set}: sums over the atoms to {drift:e}"
    );
}

/// The water's tensor: its symmetry and its sums over the atoms.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: the metric's third derivative's symmetry and translational sums"
)]
fn the_metric_cubic_is_symmetric_and_translationally_invariant() {
    let m = skew_water();
    let basis = aux_in(WATER_SET, &m);
    let w = random_symmetric(SEED, basis.nao_sphe() as usize);
    holds_its_symmetry(WATER_SET, &metric_cubic(&basis, &w), m.atoms().len());
}

/// The water's batched second derivative at three weights, each its own
/// one-weight call's bits.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: the batched second derivative against one weight at a time"
)]
fn the_batched_second_derivative_is_each_weights_bitwise() {
    let m = skew_water();
    let basis = aux_in(WATER_SET, &m);
    let n = basis.nao_sphe() as usize;
    let n3 = 3 * m.atoms().len();
    let seeds = [SEED, SEED + 1, SEED + 2];
    let w: Vec<f64> = seeds
        .iter()
        .flat_map(|&seed| random_symmetric(seed, n))
        .collect();
    let mut out = vec![0.0; seeds.len() * n3 * n3];
    metric_second_into(&basis, &w, &mut out);
    for (z, (wz, got)) in w
        .chunks_exact(n * n)
        .zip(out.chunks_exact(n3 * n3))
        .enumerate()
    {
        let want = metric_hessian(&basis, wz);
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "weight {z}: the batch is not the one-weight contraction's bits"
        );
    }
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): the Hessian at the skew ZnH2, the guard's
/// value, and its five-point central difference along each direction,
/// `(8 (H(+h v) - H(-h v)) - (H(+2h v) - H(-2h v))) / 12h`, written to
/// `tests/data/df_metric_cubic_fd.json`. It runs only under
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
    let m = skew_znh2();
    let w = weight();
    let h = |by: f64, v: &[f64]| metric_hessian(&aux(&displaced(&m, by, v)), &w);
    let difference = DIRECTIONS
        .iter()
        .map(|&seed| {
            let v = fd::direction(seed, 3 * m.atoms().len());
            let (plus, minus) = (h(H, &v), h(-H, &v));
            let (plus2, minus2) = (h(2.0 * H, &v), h(-2.0 * H, &v));
            (0..plus.len())
                .map(|r| (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H))
                .collect()
        })
        .collect();
    let mut cases = BTreeMap::new();
    cases.insert(
        SET.to_owned(),
        fd::Case {
            value: metric_hessian(&aux(&m), &w),
            difference,
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}

/// The water's third derivative and batched second carry the same bits on one
/// thread as on eight: each task folds its own atom's pairs, and the
/// tasks' accumulators are folded in the atoms' order.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: the third derivative on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = aux_in(WATER_SET, &skew_water());
    let n = basis.nao_sphe() as usize;
    let w = random_symmetric(SEED, n);
    let w2: Vec<f64> = w
        .iter()
        .chain(&random_symmetric(SEED + 1, n))
        .copied()
        .collect();
    let n3 = 3 * basis.natoms() as usize;
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut out = metric_cubic(&basis, &w);
        let mut second = vec![0.0; 2 * n3 * n3];
        metric_second_into(&basis, &w2, &mut second);
        out.extend(second);
        out
    }));
}
