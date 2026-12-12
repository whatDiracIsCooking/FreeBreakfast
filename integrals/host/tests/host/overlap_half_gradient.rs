//! The overlap's half derivative, `G[a][A, k] = Σ_{m on A} Σ_n a_mn
//! ⟨∂m/∂A_k | n⟩`, on formaldehyde in cc-pVDZ (no symmetry: its atoms off
//! every axis and plane), at a random non-symmetric `a`.
//!
//! **The two halves are the whole**: `G[a] + G[aᵀ]` is the overlap
//! gradient's `Σ a ∂S`, the same integrals summed in another order, within
//! 1e-12 of its largest element (rounding of the two sums alone), and at a
//! symmetric `a` that is `2 G[a]`.
//!
//! **Against PySCF**, its `−int1e_ipovlp` contracted over the bra's AOs
//! (`data/s_overlap_half_gradient/reference.py`, which checks `G[a] +
//! G[aᵀ]` against a central difference of `int1e_ovlp` before it writes),
//! within 1e-10 of the reference's largest element: the same Gaussian sums
//! in both codes, each element a sum of `n² ≈ 1.4e3` products of the
//! integrals' 1e-12 rounding.
//!
//! **Not translation-invariant**: at the antisymmetric `a − aᵀ`, the atoms'
//! sum is `2 Σ_A G_ref[a][A]` (the whole's sum is zero), which the test
//! asserts at the same bar and finds far from zero. **The thread count**
//! changes no bit.

use crate::common;

use common::{basis, data, random_symmetric, same_bits_on_one_and_eight_threads};
use fb_basis::BasisSet;
use fb_integrals_host::s_overlap_gradient::{overlap_gradient, overlap_half_gradient};

const DIR: &str = "s_overlap_half_gradient";
const STEM: &str = "h2co_cc-pvdz";
/// PySCF's bar, relative to the reference's largest element.
const PYSCF_BAR: f64 = 1e-10;
/// The two halves' bar against the whole, relative to its largest element.
const SPLIT_BAR: f64 = 1e-12;

fn h2co() -> BasisSet {
    let xyz = format!("../../integrals/host/tests/data/{DIR}/h2co.xyz");
    basis(&xyz, "cc-pvdz")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data(DIR, &format!("{STEM}_{file}.npy")))
        .expect("the reference reads")
        .data
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|i| a[(i % n) * n + i / n]).collect()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `got` against `want` within `bar` of `max |want|`, the error printed.
fn within(label: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{label}: the length");
    let scale = max_abs(want);
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    println!(
        "{label}: max |want| {scale:.6}, max |got - want| / max = {:e}, bar {bar:e}",
        worst / scale
    );
    assert!(
        worst <= bar * scale,
        "{label}: {worst:e} > {:e}",
        bar * scale
    );
}

#[test]
fn the_bra_and_the_ket_halves_are_the_whole() {
    let basis = h2co();
    let n = basis.nao_sphe() as usize;
    let a = read("a");
    let split: Vec<f64> = overlap_half_gradient(&basis, &a)
        .iter()
        .zip(overlap_half_gradient(&basis, &transpose(&a, n)))
        .map(|(bra, ket)| bra + ket)
        .collect();
    within(
        "G[a] + G[aᵀ]",
        &split,
        &overlap_gradient(&basis, &a),
        SPLIT_BAR,
    );

    let w = random_symmetric(3082, n);
    let twice: Vec<f64> = overlap_half_gradient(&basis, &w)
        .iter()
        .map(|g| 2.0 * g)
        .collect();
    within(
        "2 G[w], w symmetric",
        &twice,
        &overlap_gradient(&basis, &w),
        SPLIT_BAR,
    );
}

#[test]
fn h2co_matches_pyscf() {
    let basis = h2co();
    let want = read("g");
    assert_eq!(want.len(), 3 * basis.natoms() as usize, "3 n_atom");
    within(
        "G[a] against PySCF",
        &overlap_half_gradient(&basis, &read("a")),
        &want,
        PYSCF_BAR,
    );
}

#[test]
fn the_atoms_sum_is_not_zero_at_an_antisymmetric_a() {
    let basis = h2co();
    let n = basis.nao_sphe() as usize;
    let a = read("a");
    let antisymmetric: Vec<f64> = a.iter().zip(transpose(&a, n)).map(|(x, y)| x - y).collect();
    let g = overlap_half_gradient(&basis, &antisymmetric);
    let reference = read("g");
    let sum = |g: &[f64], k: usize| g.iter().skip(k).step_by(3).sum::<f64>();
    let got: Vec<f64> = (0..3).map(|k| sum(&g, k)).collect();
    let want: Vec<f64> = (0..3).map(|k| 2.0 * sum(&reference, k)).collect();
    within("Σ_A G[a − aᵀ][A]", &got, &want, PYSCF_BAR);
    assert!(
        max_abs(&want) > 0.1 * max_abs(&reference),
        "the sum is far from zero: {want:?}"
    );
}

#[test]
fn the_thread_count_does_not_change_a_bit() {
    let basis = h2co();
    let a = read("a");
    assert!(same_bits_on_one_and_eight_threads(
        || overlap_half_gradient(&basis, &a)
    ));
}
