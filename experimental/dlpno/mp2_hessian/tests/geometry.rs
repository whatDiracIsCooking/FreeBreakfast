//! The four integrals' derivatives along a direction (#6104).
//!
//! - **(a)**: each field against the four-point difference of
//!   `Integrals::new`'s along two seeded directions, on h2o and h2o_dimer,
//!   [`DIFFERENCE_BAR`].
//! - **(b)**: each contracted with a seeded matrix against that integral's
//!   gradient, contracted by its own code, paired with v,
//!   [`CONTRACTED_BAR`].
//! - A translation of the whole molecule: zero, and S for the dipole along
//!   it, [`TRANSLATION_BAR`].
//!
//! Integrals alone: no SCF is run.

use fb_core::primitives::lower_index;
use fb_dlpno_mp2_gradient::frozen::Integrals;
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::{STEP, TestMolecule, direction, load, stencil};
use fb_host_scf::three_center_gradient::{atoms_of, contract_gamma};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Atomic units, absolute. The stencil truncates at `h⁴ = 1e-12` times a
/// thirtieth of the fifth derivative, and the integrals' rounding, 1e-13,
/// is divided by h, 1e-3.
const DIFFERENCE_BAR: f64 = 1e-9;
/// Of the contraction's size: rounding over the sums.
const CONTRACTED_BAR: f64 = 1e-11;
/// Atomic units, absolute.
const TRANSLATION_BAR: f64 = 1e-11;

/// Off the atoms, as a centre of charge is, and fixed.
const ORIGIN: [f64; 3] = [0.3, -0.2, 0.7];

const NAMES: [&str; 2] = ["h2o", "h2o_dimer"];

fn integrals(molecule: &TestMolecule) -> Integrals {
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    Integrals::new(basis, aux, ORIGIN)
}

/// `(μν|K)` over the pairs `ν <= μ`, the tangent's layout, from the
/// evaluator `Integrals` carries.
fn packed_eri(integrals: &Integrals) -> Vec<f64> {
    let (nao, naux) = (integrals.eri.nao(), integrals.eri.naux());
    let dense = integrals.eri.dense();
    let mut out = Vec::with_capacity(lower_index(nao, 0) * naux);
    for mu in 0..nao {
        for nu in 0..=mu {
            out.extend((0..naux).map(|k| dense[mu + nao * (nu + nao * k)]));
        }
    }
    out
}

fn fields(t: &IntegralsTangent) -> [(&'static str, &[f64]); 4] {
    [
        ("overlap", &t.overlap),
        ("dipoles", &t.dipoles),
        ("metric", &t.metric),
        ("eri", &t.eri),
    ]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn seeded(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

#[test]
fn each_is_the_integrals_difference() {
    for name in NAMES {
        let molecule = load(name).unwrap();
        let here = integrals(&molecule);
        for seed in [1, 2] {
            let v = direction(&molecule, seed);
            let tangent = IntegralsTangent::new(&here, ORIGIN, &v);
            let difference = stencil(&molecule, &v, STEP, |m| {
                let at = integrals(m);
                let eri = packed_eri(&at);
                Ok([at.overlap, at.dipoles, at.metric, eri].concat())
            })
            .unwrap();
            let mut rest = &difference[..];
            for (field, got) in fields(&tangent) {
                let (want, tail) = rest.split_at(got.len());
                rest = tail;
                let error = max_difference(got, want);
                println!(
                    "{name:10} {seed} {field:8} {error:.1e} of {:.1e}",
                    max_abs(got)
                );
                assert!(error <= DIFFERENCE_BAR, "{name} {field}: {error:e}");
            }
            assert!(rest.is_empty());
        }
    }
}

#[test]
fn each_contracted_is_its_gradient() {
    for name in NAMES {
        let molecule = load(name).unwrap();
        let here = integrals(&molecule);
        let (nao, naux) = (here.eri.nao(), here.eri.naux());
        let v = direction(&molecule, 3);
        let tangent = IntegralsTangent::new(&here, ORIGIN, &v);
        let mut rng = XorShiftRng::seed_from_u64(6104);
        let check = |what: &str, matrix: &[f64], x_v: &[f64], gradient: &[f64]| {
            let (got, want) = (dot(matrix, x_v), dot(gradient, &v));
            let error = (got - want).abs() / want.abs();
            println!("{name:10} {what:8} {want:+.6e} error {error:.1e}");
            assert!(error <= CONTRACTED_BAR, "{name} {what}: {error:e}");
        };

        let m = seeded(&mut rng, nao * nao);
        check(
            "overlap",
            &m,
            &tangent.overlap,
            &overlap_gradient(&here.basis, &m),
        );

        // All three components' gradients of one matrix, c fastest.
        let all = moment_gradient(&here.basis, ORIGIN, 1, &m);
        for (c, m_v) in tangent.dipoles.chunks_exact(nao * nao).enumerate() {
            let own: Vec<f64> = all.iter().skip(c).step_by(3).copied().collect();
            check(["x", "y", "z"][c], &m, m_v, &own);
        }

        // The packed triangle's elements once each: the full matrix's own
        // off-diagonal pairs summed.
        let w = seeded(&mut rng, naux * naux);
        let mut packed = vec![0.0; lower_index(naux, 0)];
        for k in 0..naux {
            for l in 0..naux {
                packed[lower_index(k.max(l), k.min(l))] += w[k + naux * l];
            }
        }
        check(
            "metric",
            &packed,
            &tangent.metric,
            &metric_gradient(&here.aux, &w),
        );

        let gamma = seeded(&mut rng, tangent.eri.len());
        let atoms = atoms_of(&here.aux);
        let gradient = contract_gamma(&here.basis, &here.aux, &atoms, &gamma).atoms;
        check("eri", &gamma, &tangent.eri, &gradient);
    }
}

/// The dipoles' origin stays where it is, so moving every atom along axis k
/// adds S to component k and nothing to the others.
#[test]
fn a_translation_moves_the_dipoles_alone() {
    for name in NAMES {
        let molecule = load(name).unwrap();
        let here = integrals(&molecule);
        for axis in 0..3 {
            let v: Vec<f64> = (0..3 * molecule.molecule.natoms() as usize)
                .map(|x| if x % 3 == axis { 1.0 } else { 0.0 })
                .collect();
            let mut tangent = IntegralsTangent::new(&here, ORIGIN, &v);
            let nn = here.overlap.len();
            let along = &mut tangent.dipoles[axis * nn..(axis + 1) * nn];
            along
                .iter_mut()
                .zip(&here.overlap)
                .for_each(|(m, s)| *m -= s);
            for (field, left) in fields(&tangent) {
                let left = max_abs(left);
                println!("{name:10} {axis} {field:8} {left:.1e}");
                assert!(left <= TRANSLATION_BAR, "{name} {field}: {left:e}");
            }
        }
    }
}
