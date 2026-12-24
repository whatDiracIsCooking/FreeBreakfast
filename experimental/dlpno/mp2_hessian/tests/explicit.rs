//! The integrals' second derivatives contracted with seeded random adjoints
//! (#6105), about an origin off the atoms, term by term.
//!
//! - **(a)**: each term's matrix against the four-point difference of
//!   `explicit_gradient` at the same adjoint, every coordinate of h2o and
//!   two seeded directions of h2o_dimer; and there `explicit_gradient`'s
//!   whole derivative, the adjoint moving too. [`DIFFERENCE_BAR`], 1e-8 of
//!   the largest element: the stencil truncates at `h⁴/30`, 3e-14 at
//!   [`STEP`], of the fifth derivative, and the rounding of a gradient, a
//!   few 1e-14 of it, is divided by the step: near 1e-11.
//! - **(c)**: each matrix is symmetric, and its rows sum over the atoms to
//!   zero for the overlap, the three-centre tensor and the metric, which do
//!   not see a translation, and to `S^(x)` contracted with the dipole's
//!   adjoint for the dipoles, whose origin stays. [`IDENTITY_BAR`], 1e-10 of
//!   the largest element: rounding over the sums.
//!
//! Integrals alone: no SCF is run.

use fb_dlpno_mp2_gradient::explicit::{ExplicitGradient, explicit_gradient};
use fb_dlpno_mp2_gradient::frozen::Integrals;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_hessian::explicit::{explicit_gradient_tangent, explicit_hessian};
use fb_dlpno_mp2_hessian::harness::{
    OFFSETS, STEP, TestMolecule, difference, direction, load, moved, stencil,
};
use fb_host_scf::three_center::pair_count;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const DIFFERENCE_BAR: f64 = 1e-8;
const IDENTITY_BAR: f64 = 1e-10;

/// Off the atoms, as a centre of charge is, and fixed.
const ORIGIN: [f64; 3] = [0.3, -0.2, 0.7];

fn integrals(molecule: &TestMolecule) -> Integrals {
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    Integrals::new(basis, aux, ORIGIN)
}

/// Seeded adjoints of the four integrals, the square ones symmetric, as
/// `FrozenAdjoint`'s are; the orbitals' three are not read.
fn seeded(integrals: &Integrals, seed: u64) -> FrozenAdjoint {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let (nao, naux) = (integrals.eri.nao(), integrals.eri.naux());
    let mut random =
        |n: usize| -> Vec<f64> { (0..n).map(|_| rng.random_range(-1.0..1.0)).collect() };
    let mut symmetric = || {
        let a = random(nao * nao);
        let at = |x: usize| (x % nao).max(x / nao) + (x % nao).min(x / nao) * nao;
        (0..nao * nao).map(|x| a[at(x)]).collect::<Vec<f64>>()
    };
    FrozenAdjoint {
        c_core: Vec::new(),
        c_val: Vec::new(),
        f_ao: Vec::new(),
        overlap: symmetric(),
        dipoles: [symmetric(), symmetric(), symmetric()].concat(),
        gamma: random(pair_count(nao) * naux),
        metric: random(integrals.metric.len()),
    }
}

/// `a + h a_v`, field by field.
fn along(a: &FrozenAdjoint, h: f64, a_v: &FrozenAdjoint) -> FrozenAdjoint {
    let plus = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x + h * y).collect();
    FrozenAdjoint {
        c_core: Vec::new(),
        c_val: Vec::new(),
        f_ao: Vec::new(),
        overlap: plus(&a.overlap, &a_v.overlap),
        dipoles: plus(&a.dipoles, &a_v.dipoles),
        gamma: plus(&a.gamma, &a_v.gamma),
        metric: plus(&a.metric, &a_v.metric),
    }
}

/// The four terms one after another.
fn flat(gradient: &ExplicitGradient) -> Vec<f64> {
    gradient.terms().map(|(_, term)| term).concat()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The largest error over the largest element of `want`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let errors: Vec<f64> = got.iter().zip(want).map(|(g, w)| g - w).collect();
    largest(&errors) / largest(want)
}

#[test]
fn each_matrix_is_the_gradients_difference_on_water() {
    let molecule = load("h2o").unwrap();
    let here = integrals(&molecule);
    let adjoint = seeded(&here, 1);
    let hessian = explicit_hessian(&here, ORIGIN, &adjoint);
    let n = 3 * molecule.molecule.natoms() as usize;
    let mut want = vec![Vec::new(); 4];
    for y in 0..n {
        let v: Vec<f64> = (0..n).map(|x| f64::from(u8::from(x == y))).collect();
        let columns = stencil(&molecule, &v, STEP, |m| {
            Ok(flat(&explicit_gradient(&integrals(m), ORIGIN, &adjoint)))
        })
        .unwrap();
        for (want, column) in want.iter_mut().zip(columns.chunks_exact(n)) {
            want.extend_from_slice(column);
        }
    }
    for ((what, got), want) in hessian.terms().into_iter().zip(&want) {
        let error = relative(got, want);
        println!("h2o {what:12} {error:.1e} of {:.1e}", largest(want));
        assert!(error <= DIFFERENCE_BAR, "h2o, {what}: {error:e}");
    }
}

/// `H v`, and the whole derivative with the adjoint moving too.
#[test]
fn the_tangent_is_the_gradients_difference_on_the_dimer() {
    let molecule = load("h2o_dimer").unwrap();
    let here = integrals(&molecule);
    let (adjoint, adjoint_v) = (seeded(&here, 2), seeded(&here, 3));
    let still = along(&adjoint_v, -1.0, &adjoint_v);
    let hessian = explicit_hessian(&here, ORIGIN, &adjoint);
    for seed in [1, 2] {
        let v = direction(&molecule, seed);
        for (label, adjoint_v) in [("held", &still), ("moved", &adjoint_v)] {
            let got = explicit_gradient_tangent(&here, ORIGIN, adjoint_v, &hessian, &v);
            let four = OFFSETS.map(|offset| {
                let h = f64::from(offset) * STEP;
                let at = integrals(&moved(&molecule, &v, h));
                flat(&explicit_gradient(
                    &at,
                    ORIGIN,
                    &along(&adjoint, h, adjoint_v),
                ))
            });
            let want = difference(&four, STEP);
            for ((what, got), want) in got.terms().into_iter().zip(want.chunks_exact(v.len())) {
                let error = relative(got, want);
                println!(
                    "h2o_dimer {seed}, adjoint {label}, {what:12} {error:.1e} of {:.1e}",
                    largest(want)
                );
                assert!(error <= DIFFERENCE_BAR, "{seed} {label}, {what}: {error:e}");
            }
        }
    }
}

#[test]
fn each_matrix_is_symmetric_and_obeys_the_translations() {
    for name in ["h2o", "h2o_dimer"] {
        let molecule = load(name).unwrap();
        let here = integrals(&molecule);
        let adjoint = seeded(&here, 4);
        let hessian = explicit_hessian(&here, ORIGIN, &adjoint);
        let n = 3 * molecule.molecule.natoms() as usize;
        let nn = here.overlap.len();
        // ∂/∂t of the dipole along k is S as the atoms move by t along k.
        let still: Vec<f64> = (0..3)
            .flat_map(|k| overlap_gradient(&here.basis, &adjoint.dipoles[k * nn..(k + 1) * nn]))
            .collect();
        for (what, h) in hessian.terms() {
            let scale = largest(h);
            let mut asymmetry = 0.0_f64;
            let mut translation = 0.0_f64;
            for x in 0..n {
                for y in 0..n {
                    asymmetry = asymmetry.max((h[x + n * y] - h[y + n * x]).abs());
                }
                for k in 0..3 {
                    let sum: f64 = (k..n).step_by(3).map(|y| h[x + n * y]).sum();
                    let want = if what == "dipoles" {
                        still[x + n * k]
                    } else {
                        0.0
                    };
                    translation = translation.max((sum - want).abs());
                }
            }
            let (asymmetry, translation) = (asymmetry / scale, translation / scale);
            println!(
                "{name:10} {what:12} asymmetry {asymmetry:.1e}, translation {translation:.1e}"
            );
            assert!(asymmetry <= IDENTITY_BAR, "{name}, {what}: {asymmetry:e}");
            assert!(
                translation <= IDENTITY_BAR,
                "{name}, {what}: {translation:e}"
            );
        }
        let sum: Vec<f64> = (0..n * n)
            .map(|x| hessian.terms().iter().map(|(_, term)| term[x]).sum())
            .collect();
        assert!(relative(&hessian.total(), &sum) <= IDENTITY_BAR);
    }
}
