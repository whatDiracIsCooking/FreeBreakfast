//! The metric's derivatives the Hessian reads, on a skew water (no
//! symmetry to hide a sign) in cc-pVDZ-JKFIT and cc-pVTZ-JKFIT, each
//! contracted with a random symmetric W.
//!
//! **The second derivative** against a central difference, at
//! h = 1e-4 bohr, of the crate's own `metric_gradient` at that W. The
//! three-point difference's truncation, `h² f‴ / 6`, is about 1e-7 here
//! (the case prints it), so the five-point one at the same h is taken,
//! `(8 (g(+h) - g(-h)) - (g(+2h) - g(-2h))) / 12h`. Its truncation is
//! `h⁴ f⁽⁵⁾ / 30`, under 1e-17 for any fifth derivative below 1e2 times the
//! third's, and what is left is rounding: each gradient's absolute
//! rounding `ε` reaches the difference as at most `18 ε / 12h`. A gradient
//! entry is a sum over the `n²` entries of W, each meeting its pair's
//! derivative, so `ε <= sqrt(n²) u max |g|`, `u` the unit roundoff, and
//! the bar is `1.5 n u max |g| / h`: 4e-9 and 1.3e-8 for these sets.
//!
//! **M¹**, contracted with W as `metric_gradient` contracts it, against
//! `metric_gradient`: the same primitives, summed in another order, so
//! within 1e-12 of the largest entry.

mod common;

use common::same_bits_on_one_and_eight_threads;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar of M¹ against the gradient, relative to its largest entry.
const SAME_BAR: f64 = 1e-12;
/// The fitting sets.
const SETS: [&str; 2] = ["cc-pvdz-jkfit", "cc-pvtz-jkfit"];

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

/// The fitting set `name` on `m`, primitive-normalized as the DF steps do.
fn aux(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_aux_basis(name)
        .expect("a carried aux basis")
        .primitive_normalized()
        .place(m)
        .expect("the aux basis covers the molecule")
}

/// A symmetric `n × n` matrix of uniform entries in [-1, 1), from a fixed
/// seed (splitmix64).
fn random_symmetric(n: usize) -> Vec<f64> {
    let mut state: u64 = 0x2145;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
    };
    let mut w = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let v = next();
            w[i + n * j] = v;
            w[j + n * i] = v;
        }
    }
    w
}

/// The largest magnitude of `v`.
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the metric's Hessian against its gradient's central difference"
)]
fn the_metric_hessian_is_the_gradients_central_difference() {
    let m = water();
    let at: Vec<[f64; 3]> = m
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let n3 = 3 * at.len();
    for name in SETS {
        let n = aux(name, &m).nao_sphe() as usize;
        let w = random_symmetric(n);
        let got = metric_hessian(&aux(name, &m), &w);
        assert_eq!(got.len(), n3 * n3, "{name}: the length");
        let gradient_at = |c: usize, step: f64| {
            let mut p = at.clone();
            p[c / 3][c % 3] += step;
            metric_gradient(&aux(name, &moved(&m, &p)), &w)
        };
        let bar =
            1.5 * n as f64 * f64::EPSILON / 2.0 * max_abs(&metric_gradient(&aux(name, &m), &w)) / H;
        let (mut worst, mut three_point) = (0.0_f64, 0.0_f64);
        for c in 0..n3 {
            let (plus, minus) = (gradient_at(c, H), gradient_at(c, -H));
            let (plus2, minus2) = (gradient_at(c, 2.0 * H), gradient_at(c, -2.0 * H));
            for r in 0..n3 {
                let five = (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H);
                let three = (plus[r] - minus[r]) / (2.0 * H);
                // Column c is the derivative by coordinate c.
                let analytic = got[r * n3 + c];
                worst = worst.max((analytic - five).abs());
                three_point = three_point.max((analytic - three).abs());
            }
        }
        println!(
            "{name}: n {n}, max |H| {:.3e}, max |analytic - five-point| = {worst:.2e}, \
             bar {bar:.2e}; the three-point difference's {three_point:.2e}",
            max_abs(&got)
        );
        assert!(worst <= bar, "{name}: {worst:e} > {bar:e}");
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): M1 contracted against the metric's gradient"
)]
fn m1_contracted_is_the_metric_gradient() {
    let m = water();
    for name in SETS {
        let basis = aux(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(n);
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
    let basis = aux(SETS[0], &water());
    let n = basis.nao_sphe() as usize;
    let w = random_symmetric(n);
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut out = metric_hessian(&basis, &w);
        let mut m1 = vec![0.0; 3 * n * n];
        metric_derivative_into(&basis, &mut m1);
        out.extend(m1);
        out
    }));
}
