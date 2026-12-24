//! The Fock matrix's contraction to second order (#6106), at seeded random
//! symmetric D and M on h2o and h2o_dimer.
//!
//! - **(a)**: `fock_gradient_tangent` against the four-point difference of
//!   `../../mp2_gradient`'s `fock_gradient` along a seeded direction, with D
//!   and M moved along seeded tangents, [`DIFFERENCE_BAR`].
//! - **(c)**: `fock_hessian` is symmetric and its rows sum over the atoms to
//!   zero, [`MATRIX_BAR`]; its two-electron part is the same with D and M
//!   exchanged, [`EXCHANGE_BAR`].

use fb_dlpno_mp2_gradient::fock_gradient::fock_gradient;
use fb_dlpno_mp2_gradient::harness::OFFSETS;
use fb_dlpno_mp2_hessian::fock::{fock_gradient_tangent, fock_hessian, two_electron_part};
use fb_dlpno_mp2_hessian::harness::{STEP, TestMolecule, difference, direction, load, moved};
use fb_host_scf::jk::Fit;
use fb_host_scf::jk_derivative::JkDerivative;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Of the derivative's largest element. The stencil truncates at
/// `h⁴ = 1e-12` times a thirtieth of the fifth derivative, and a gradient's
/// rounding, 1e-13 of its largest element, is divided by h, 1e-3.
const DIFFERENCE_BAR: f64 = 1e-8;
/// Of the matrix's largest element: rounding over the sums, as the next.
const MATRIX_BAR: f64 = 1e-10;
const EXCHANGE_BAR: f64 = 1e-11;

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn max_abs(a: impl IntoIterator<Item = f64>) -> f64 {
    a.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `a + h b`.
fn shifted(a: &[f64], h: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| b.mul_add(h, *a)).collect()
}

/// `T^(x) + V^(x)` for every coordinate.
fn one_electron(molecule: &TestMolecule, nao: usize) -> Vec<f64> {
    let basis = molecule.basis().unwrap();
    let atoms = basis.natoms() as usize;
    let mut t = vec![0.0; 3 * atoms * nao * nao];
    let mut v = t.clone();
    kinetic_derivative_into(&basis, 0..atoms, &mut t);
    let charges = point_charges(&molecule.molecule);
    potential_en_derivative_into(&basis, &charges, 0..atoms, &mut v);
    shifted(&t, 1.0, &v)
}

fn check(name: &str, seed: u64) {
    let molecule = load(name).unwrap();
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    let fit = Fit::new(&basis, &aux).unwrap();
    let nao = fit.nao();
    let n3 = 3 * basis.natoms() as usize;
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let [d, m] = [(); 2].map(|()| symmetric(&mut rng, nao));

    let hessian = fock_hessian(&molecule.molecule, &basis, &aux, &fit, &d, &m);
    let scale = max_abs(hessian.iter().copied());
    let skew = max_abs((0..n3 * n3).map(|at| hessian[at] - hessian[at / n3 + n3 * (at % n3)]));
    let sum = max_abs(
        hessian
            .chunks_exact(n3)
            .flat_map(|row| [0, 1, 2].map(|k| row.iter().skip(k).step_by(3).sum::<f64>())),
    );
    let two = two_electron_part(&basis, &aux, &fit, &d, &m);
    let swapped = two_electron_part(&basis, &aux, &fit, &m, &d);
    let exchanged =
        max_abs(two.iter().zip(&swapped).map(|(a, b)| a - b)) / max_abs(two.iter().copied());
    println!(
        "{name:10} max {scale:.1e}: symmetry {:.1e}, row sums {:.1e}, D and M exchanged {exchanged:.1e}",
        skew / scale,
        sum / scale
    );
    assert!(skew <= MATRIX_BAR * scale, "{name}: {skew:e}");
    assert!(sum <= MATRIX_BAR * scale, "{name}: {sum:e}");
    assert!(exchanged <= EXCHANGE_BAR, "{name}: {exchanged:e}");

    let two_electron = |x: &[f64]| -> Vec<f64> {
        let mut jk = JkDerivative::new(&basis, &aux, &fit, x, 1.0);
        (0..n3)
            .flat_map(|coordinate| {
                let at = jk.at(coordinate);
                shifted(&at.j, -0.5, &at.k.unwrap())
            })
            .collect()
    };
    let fock_derivatives = shifted(&one_electron(&molecule, nao), 1.0, &two_electron(&d));
    let of_m = two_electron(&m);
    for seed in [1, 2] {
        let v = direction(&molecule, seed);
        let [d_v, m_v] = [(); 2].map(|()| symmetric(&mut rng, nao));
        let got = fock_gradient_tangent(&hessian, &fock_derivatives, &of_m, &d_v, &m_v, &v);
        let at = |h: f64| {
            let (d, m) = (shifted(&d, h, &d_v), shifted(&m, h, &m_v));
            fock_gradient(&moved(&molecule, &v, h), &d, &m).unwrap()
        };
        let want = difference(&OFFSETS.map(|offset| at(f64::from(offset) * STEP)), STEP);
        let top = max_abs(want.iter().copied());
        let error = max_abs(got.iter().zip(&want).map(|(a, b)| a - b)) / top;
        println!("{name:10} {seed}: {error:.1e} of {top:.1e}");
        assert!(error <= DIFFERENCE_BAR, "{name} {seed}: {error:e}");
    }
}

#[test]
fn h2o() {
    check("h2o", 61060);
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer", 61061);
}
