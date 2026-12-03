//! The four gradients, each against a central difference (h = 1e-4 bohr)
//! of the crate's own integral contracted with a fixed symmetric matrix,
//! on a skew water (no symmetry to hide a sign) in cc-pVDZ and
//! cc-pVDZ-JKFIT: S, T and V over the orbital set, (P|Q) over the aux set.
//! The bar is the difference's truncation error, `h² f‴ / 6`, about 1e-8
//! times an O(1) third derivative, and the analytic side's rounding is far
//! below it: 1e-7 hartree/bohr. Then the translation sum: each gradient
//! summed over the atoms, per axis, is zero to the rounding of the pair
//! sum, under 1e-12.

mod common;

use common::same_bits_on_one_and_eight_threads;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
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

/// A water with no symmetry, bohr.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
    )
}

/// `m` with its atoms at `at`, bohr.
fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
    let atoms = m
        .atoms()
        .iter()
        .zip(at)
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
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

/// A symmetric `n × n` matrix with no structure: what the gradients are
/// contracted with.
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

/// `Σ W_ij X_ij` for the packed lower triangle `x` of a symmetric `X`.
fn contract(w: &[f64], x: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            sum += w[i + n * j] * x[lower_index(i.max(j), i.min(j))];
        }
    }
    sum
}

/// The central difference of `f` over every coordinate of `m`,
/// `n_atom × 3` at `3 A + k`.
fn central(m: &Molecule, f: impl Fn(&Molecule) -> f64) -> Vec<f64> {
    let at: Vec<[f64; 3]> = m
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let mut g = Vec::new();
    for a in 0..at.len() {
        for k in 0..3 {
            let (mut plus, mut minus) = (at.clone(), at.clone());
            plus[a][k] += H;
            minus[a][k] -= H;
            g.push((f(&moved(m, &plus)) - f(&moved(m, &minus))) / (2.0 * H));
        }
    }
    g
}

/// `got` against the difference `want` within [`BAR`], and its sum over
/// the atoms within [`SUM_BAR`] of zero, each printed.
fn check(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: the length");
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let sums: Vec<f64> = (0..3)
        .map(|k| got.iter().skip(k).step_by(3).sum())
        .collect();
    let largest_sum = sums.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
    println!("{what}: max |analytic - difference| = {worst:.2e}, max |Σ_A| = {largest_sum:.2e}");
    assert!(worst <= BAR, "{what}: {got:?} against {want:?}");
    assert!(largest_sum <= SUM_BAR, "{what}: the atoms sum to {sums:?}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): S's gradient against its central difference"
)]
fn the_overlap_gradient_is_its_central_difference() {
    let m = water();
    let n = orbital(&m).nao_sphe() as usize;
    let w = matrix(n);
    let want = central(&m, |x| contract(&w, &overlap(&orbital(x)), n));
    check("dS", &overlap_gradient(&orbital(&m), &w), &want);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): T's gradient against its central difference"
)]
fn the_kinetic_gradient_is_its_central_difference() {
    let m = water();
    let n = orbital(&m).nao_sphe() as usize;
    let w = matrix(n);
    let want = central(&m, |x| contract(&w, &kinetic(&orbital(x)), n));
    check("dT", &kinetic_gradient(&orbital(&m), &w), &want);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): V's gradient against its central difference"
)]
fn the_potential_gradient_is_its_central_difference() {
    let m = water();
    let n = orbital(&m).nao_sphe() as usize;
    let w = matrix(n);
    let want = central(&m, |x| {
        contract(&w, &potential_en(&orbital(x), &point_charges(x)), n)
    });
    let got = potential_en_gradient(&orbital(&m), &point_charges(&m), &w);
    check("dV", &got, &want);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the metric's gradient against its central difference"
)]
fn the_metric_gradient_is_its_central_difference() {
    let m = water();
    let n = aux(&m).nao_sphe() as usize;
    let w = matrix(n);
    let want = central(&m, |x| contract(&w, &metric(&aux(x)), n));
    check("d(P|Q)", &metric_gradient(&aux(&m), &w), &want);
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
    let m = water();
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
