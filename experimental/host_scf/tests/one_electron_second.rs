//! `fb_host_scf::one_electron_second` (#6520): the second derivatives of `S`
//! and `h` along two seeded random directions, at seeded geometries of the
//! three molecules, against the five-point central difference of
//! `fb_integrals_host`'s first-derivative matrices, and traced with a seeded
//! random matrix against its contracted Hessians. No reference file is read
//! but the molecules.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;

use std::time::Instant;

use common::{STEP, distance, largest};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::one_electron_second::one_electron_second;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    direction, displaced_along, dot, element_rounding, five_point, inputs, rounding, steepest,
    times, truncation,
};

/// `S`'s and `h`'s first derivatives along `b`, one after the other.
fn first(test: &TestMolecule, b: &[f64]) -> Vec<f64> {
    let basis = test.basis().unwrap();
    let nn = (basis.nao_sphe() as usize).pow(2);
    let atoms = 0..test.molecule.atoms().len();
    let zero = || vec![0.0; b.len() * nn];
    let (mut s, mut t, mut v) = (zero(), zero(), zero());
    overlap_derivative_into(&basis, atoms.clone(), &mut s);
    kinetic_derivative_into(&basis, atoms.clone(), &mut t);
    let charges = point_charges(&test.molecule);
    potential_en_derivative_into(&basis, &charges, atoms, &mut v);
    let mut out = vec![0.0; 2 * nn];
    for (x, b) in b.iter().enumerate() {
        for at in 0..nn {
            out[at] += b * s[x * nn + at];
            out[nn + at] += b * (t[x * nn + at] + v[x * nn + at]);
        }
    }
    out
}

/// The difference's bar, by analysis, is truncation plus rounding,
/// `h⁴ / (30 ℓ⁴) max |X_ab| + 1.5 δ / h`: `ℓ` by [`truncation`], whose two
/// ways a separation enters are the overlap of a pair and the attraction to
/// a point; `δ` an element of the first derivative's rounding,
/// [`element_rounding`] of the largest element of `S`, or of `T` and `V`,
/// times the steepest shell's `‖∇φ‖`.
///
/// The traces are of the same integrals summed in another order, to 1e-12
/// (the issue's bar) of the trace's terms' size, `‖M ∘ X_ab‖_F`, `M`'s signs
/// being random.
#[test]
fn the_matrices_match_the_difference_and_the_contracted_hessians() {
    const TRACES: f64 = 1e-12;
    let mut rng = ChaCha8Rng::seed_from_u64(6520);
    for test in molecules::all().unwrap() {
        let natoms = test.molecule.atoms().len();
        let test = displaced_along(&test, &direction(&mut rng, natoms), 0.1);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let n = basis.nao_sphe() as usize;
        let (a, b) = (direction(&mut rng, natoms), direction(&mut rng, natoms));
        let start = Instant::now();
        let (s, h) = one_electron_second(&test.molecule, &basis, &a, &b);
        let seconds = start.elapsed().as_secs_f64();

        let want = five_point(STEP, |by| first(&displaced_along(&test, &a, by), &b));
        let charges = point_charges(&test.molecule);
        let core = [kinetic(&basis), potential_en(&basis, &charges)];
        let sizes = [1.0, core.iter().map(|x| largest(x.iter().copied())).sum()];
        let eta = element_rounding(&test, &basis, &aux) * steepest(&basis, 0);
        for (label, got, want, size) in [
            ("S", &s, &want[..n * n], sizes[0]),
            ("h", &h, &want[n * n..], sizes[1]),
        ] {
            assert!((0..n * n).all(|at| got[at].to_bits() == got[at % n * n + at / n].to_bits()));
            let top = largest(want.iter().copied());
            let bar = truncation(STEP, top) + rounding(STEP, eta * size);
            let error = distance(got, want);
            println!(
                "{:13} {label} max {top:.2e}  worst {error:.2e}, bar {bar:.2e}  {seconds:.3} s",
                test.name
            );
            assert!(
                error <= bar,
                "{}, {label}: {error:e} over {bar:e}",
                test.name
            );
        }

        let (m, _, _) = inputs(&mut rng, n, 0);
        let along = |hessian: &[f64]| dot(&a, &times(hessian, &b));
        let t = along(&kinetic_hessian(&basis, &m));
        let v = along(&potential_en_hessian(&basis, &charges, &m));
        let traces = [
            ("S", &s, along(&overlap_hessian(&basis, &m))),
            ("h", &h, t + v),
        ];
        for (label, got, want) in traces {
            let terms = m.iter().zip(got).map(|(m, x)| (m * x).powi(2));
            let size = terms.sum::<f64>().sqrt().max(want.abs());
            let error = (dot(&m, got) - want).abs() / size;
            println!("{:13} tr(M {label}) {error:.1e}", test.name);
            assert!(error <= TRACES, "{}, {label}: {error:e}", test.name);
        }
    }
}
