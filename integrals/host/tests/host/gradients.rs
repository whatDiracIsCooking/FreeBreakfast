//! The four gradients, S, T and V over the orbital set and (P|Q) over the
//! aux set, on a skew water (no symmetry to hide a sign) in cc-pVDZ and
//! cc-pVDZ-JKFIT, each contracted with a fixed symmetric W of no
//! structure, its entries falling off as `1 / (i + j + 1)`, against a
//! central difference (h = 1e-4 bohr) of the crate's own integral
//! contracted with W, `f = Σ W_ij X_ij`, along two seeded random unit
//! directions v of all the atoms at once: `g · v` against
//! `(f(+h v) - f(-h v)) / 2h`. The bar is the difference's truncation
//! error, `h² f‴(v, v, v) / 6`, about 1e-8 times an O(1) third derivative
//! along a unit direction, and the analytic side's rounding is far below
//! it: 1e-7 hartree/bohr. Then the translation sum: each gradient summed
//! over the atoms, per axis, is zero to the rounding of the pair sum,
//! under 1e-12.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with `f` at the undisplaced geometry
//! beside it, to `tests/data/gradients_fd.json` (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"). Each
//! check holds `f` to that copy first, the guard: `f` is a sum over `n²`
//! terms, so its rounding is about `√(n²) u Σ |W_ij X_ij|`, `u` the unit
//! roundoff, and a change to the integral that moves it further is a
//! change the reference has not seen.

use crate::common;

use std::collections::BTreeMap;

use common::{displaced, fd, same_bits_on_one_and_eight_threads, skew_water};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::lower_index;
use fb_integrals_host::df_metric::metric;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar against the difference, hartree/bohr.
const BAR: f64 = 1e-7;
/// The bar on the sum over the atoms.
const SUM_BAR: f64 = 1e-12;
/// The seed of W: none, [`matrix`] is fixed.
const SEED: u64 = 0;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/gradients_fd.json`.
const TEST: &str = "gradients";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// The four contracted integrals, each a key into the reference.
#[derive(Clone, Copy)]
enum Integral {
    S,
    T,
    V,
    Metric,
}

const INTEGRALS: [Integral; 4] = [Integral::S, Integral::T, Integral::V, Integral::Metric];

impl Integral {
    /// The key and the label it prints.
    fn key(self) -> &'static str {
        match self {
            Self::S => "dS",
            Self::T => "dT",
            Self::V => "dV",
            Self::Metric => "d(P|Q)",
        }
    }

    /// Its set on `m`: the orbital set, or the aux set for the metric.
    fn basis(self, m: &Molecule) -> BasisSet {
        match self {
            Self::Metric => aux(m),
            _ => orbital(m),
        }
    }

    /// W, the set's [`matrix`].
    fn w(self, m: &Molecule) -> Vec<f64> {
        matrix(self.basis(m).nao_sphe() as usize)
    }

    /// `f = Σ W_ij X_ij` at `m`, and `Σ |W_ij X_ij|`, its rounding's scale.
    fn value(self, m: &Molecule, w: &[f64]) -> (f64, f64) {
        let basis = self.basis(m);
        let n = basis.nao_sphe() as usize;
        let x = match self {
            Self::S => overlap(&basis),
            Self::T => kinetic(&basis),
            Self::V => potential_en(&basis, &point_charges(m)),
            Self::Metric => metric(&basis),
        };
        let (mut sum, mut scale) = (0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                let term = w[i + n * j] * x[lower_index(i.max(j), i.min(j))];
                sum += term;
                scale += term.abs();
            }
        }
        (sum, scale)
    }

    /// Its gradient at `m`, `n_atom × 3` at `3 A + k`.
    fn gradient(self, m: &Molecule, w: &[f64]) -> Vec<f64> {
        let basis = self.basis(m);
        match self {
            Self::S => overlap_gradient(&basis, w),
            Self::T => kinetic_gradient(&basis, w),
            Self::V => potential_en_gradient(&basis, &point_charges(m), w),
            Self::Metric => metric_gradient(&basis, w),
        }
    }
}

/// A symmetric `n × n` matrix with no structure: what the gradients are
/// contracted with. A random one of O(1) entries throughout has third
/// derivatives of V's `f` near 1e2 along a direction (1.4e-7 against the
/// second-order difference), past the bar's O(1); this one's entries fall
/// off with the index, as a density's do.
fn matrix(n: usize) -> Vec<f64> {
    let entry = |i: usize, j: usize| {
        1.0 / (i + j + 1) as f64 + 0.01 * ((i * j) % 7) as f64 + 0.003 * ((2 * i + j) % 5) as f64
    };
    let mut w = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            w[i + n * j] = 0.5 * (entry(i, j) + entry(j, i));
        }
    }
    w
}

/// cc-pVDZ on `m`, primitive-normalized as the pipeline does.
fn orbital(m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis("cc-pvdz")
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule")
}

/// cc-pVDZ-JKFIT on `m`, primitive-normalized as the DF steps do.
fn aux(m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .expect("a carried aux basis")
        .primitive_normalized()
        .place(m)
        .expect("the aux basis covers the molecule")
}

/// `integral`'s gradient against the committed difference along each
/// direction within [`BAR`], after its guard, and its sum over the atoms
/// within [`SUM_BAR`] of zero, each printed.
fn check(integral: Integral) {
    let what = integral.key();
    let reference = fd::read(TEST, &TAKEN, what);
    let m = skew_water();
    let w = integral.w(&m);
    let n = integral.basis(&m).nao_sphe() as usize;
    let (f, scale) = integral.value(&m, &w);
    let guard_bar = n as f64 * f64::EPSILON * scale;
    let moved_by = fd::guard(TEST, &reference, &[f], guard_bar);
    let got = integral.gradient(&m, &w);
    assert_eq!(got.len(), 3 * m.atoms().len(), "{what}: the length");
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, got.len());
        let along: f64 = got.iter().zip(&v).map(|(g, x)| g * x).sum();
        worst = worst.max((along - want[0]).abs());
    }
    let sums: Vec<f64> = (0..3)
        .map(|k| got.iter().skip(k).step_by(3).sum())
        .collect();
    let largest_sum = sums.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
    println!(
        "{what}: directions {DIRECTIONS:#x?}, guard moved {moved_by:.2e} of \
         {guard_bar:.2e}, max |g · v - difference| = {worst:.2e}, max |Σ_A| = {largest_sum:.2e}"
    );
    assert!(
        worst <= BAR,
        "{what}: g · v misses the difference by {worst:e}"
    );
    assert!(largest_sum <= SUM_BAR, "{what}: the atoms sum to {sums:?}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): S's gradient against its central difference"
)]
fn the_overlap_gradient_is_its_central_difference() {
    check(Integral::S);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): T's gradient against its central difference"
)]
fn the_kinetic_gradient_is_its_central_difference() {
    check(Integral::T);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): V's gradient against its central difference"
)]
fn the_potential_gradient_is_its_central_difference() {
    check(Integral::V);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the metric's gradient against its central difference"
)]
fn the_metric_gradient_is_its_central_difference() {
    check(Integral::Metric);
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each integral, `f` at the skew water,
/// the guard's value, and its central difference along each direction,
/// `(f(+h v) - f(-h v)) / 2h`, written to `tests/data/gradients_fd.json`.
/// It runs only under `FB_WRITE_FD_REFERENCES=1` (`fd::command`);
/// otherwise it returns at once, so no gate takes a difference.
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
    for integral in INTEGRALS {
        let w = integral.w(&m);
        let f = |by: f64, v: &[f64]| integral.value(&displaced(&m, by, v), &w).0;
        let difference = DIRECTIONS
            .iter()
            .map(|&seed| {
                let v = fd::direction(seed, 3 * m.atoms().len());
                Vec::from([(f(H, &v) - f(-H, &v)) / (2.0 * H)])
            })
            .collect();
        cases.insert(
            integral.key().to_owned(),
            fd::Case {
                value: Vec::from([integral.value(&m, &w).0]),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// Each gradient carries the same bits on one thread as on eight: each
/// task folds its own atom's pairs, and the tasks' sums are added in the
/// atoms' order.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): each gradient on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let m = skew_water();
    let (basis, aux) = (orbital(&m), aux(&m));
    let (w, wx) = (
        matrix(basis.nao_sphe() as usize),
        matrix(aux.nao_sphe() as usize),
    );
    let charges = point_charges(&m);
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut g = overlap_gradient(&basis, &w);
        g.extend(kinetic_gradient(&basis, &w));
        g.extend(potential_en_gradient(&basis, &charges, &w));
        g.extend(metric_gradient(&aux, &wx));
        g
    }));
}
