//! The 2n+1 form of the Hessian (#6119).
//!
//! - **The matrix**, on h2o_dimer at the default and at zero thresholds:
//!   [`interchange`]'s columns against [`Hessian::at`]'s, neither
//!   symmetrized, [`FORMS_BAR`]; its own asymmetry, [`SYMMETRY_BAR`]; and
//!   the orbital equations solved, counted by the reference that solves
//!   them, `3N` against `6N`.
//! - **The two right-hand sides** it is made from, on h2o: each form that
//!   stops before its solve, and what the solution would have added.

use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::Frozen;
use fb_dlpno_mp2_gradient::gradient::Z_TOLERANCE;
use fb_dlpno_mp2_gradient::localize::LocalizeAdjoint;
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::{direction, load};
use fb_dlpno_mp2_hessian::hessian::Hessian;
use fb_dlpno_mp2_hessian::hessian_vector::HessianReference;
use fb_dlpno_mp2_hessian::interchange::interchange;
use fb_dlpno_mp2_hessian::localize::{LocalizeInputTangent, localize_tangent};
use fb_dlpno_mp2_hessian::localize_adjoint::{
    LocalizedAdjoint, localize_adjoint_right_hand_side, localize_adjoint_tangent,
};
use fb_dlpno_mp2_hessian::orbital_response::{OrbitalResponse, orbital_response};
use fb_dlpno_mp2_hessian::relax::{relax_right_hand_side, relax_tangent};
use fb_host_scf::cphf;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree/bohr²: each response equation is solved to 1e-10, an error of
/// first order in either form.
const FORMS_BAR: f64 = 1e-8;
/// Hartree/bohr², the milestone's.
const SYMMETRY_BAR: f64 = 1e-7;
/// Relative to the largest term: the solves' 1e-10 and 1e-11.
const SHARE_BAR: f64 = 1e-8;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: impl IntoIterator<Item = f64>) -> f64 {
    a.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn apart(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn the_two_forms_are_one(name: &str, thresholds: &Thresholds) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, thresholds).unwrap();
    let reference = HessianReference::new(&molecule, &frozen, &frozen.reference).unwrap();
    let n = reference.coordinates();
    assert_eq!(reference.scf.solves(), 0);

    let got = interchange(&reference).unwrap();
    println!(
        "{name:10} {} solves; s: {:.2?}",
        got.orbital_solves, got.seconds
    );
    assert_eq!(got.orbital_solves, n, "{name}: one solve a coordinate");
    assert_eq!(reference.scf.solves(), n);

    let want = Hessian::at(&reference).unwrap();
    assert_eq!(reference.scf.solves(), 3 * n, "{name}: and two there");

    let (error, skew) = (
        max_abs(apart(&got.hessian.columns, &want.columns)),
        got.hessian.asymmetry,
    );
    println!(
        "{name:10} apart {error:.1e} of {:.1e}, asymmetry {skew:.1e} against {:.1e}",
        max_abs(want.columns.iter().copied()),
        want.asymmetry
    );
    assert!(error <= FORMS_BAR, "{name}: {error:e}");
    assert!(skew <= SYMMETRY_BAR, "{name}: {skew:e}");
}

#[test]
fn h2o_dimer_at_the_defaults() {
    the_two_forms_are_one("h2o_dimer", &Thresholds::default());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    the_two_forms_are_one("h2o_dimer", &Thresholds::zero());
}

/// Along y, seeded adjoints' tangents: the solved form less the stopped one
/// is the multipliers' share. The orbital multipliers' is `−¼ δD` of the
/// solution of the right-hand side returned; and each share, contracted with
/// what moves along another direction x, is that right-hand side against x's
/// first-order orbitals, or less that against x's turn.
#[test]
fn a_multipliers_share_is_its_right_hand_side_against_the_orbitals() {
    let molecule = load("h2o").unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let reference = HessianReference::new(&molecule, &frozen, &frozen.reference).unwrap();
    let (scf, integrals, stage) = (&reference.scf, &reference.integrals, &reference.stage);
    let (nao, nmo, nocc) = (scf.nao(), scf.scf.nmo(), scf.scf.occupied);
    let orbitals = reference.orbitals();
    let mut rng = XorShiftRng::seed_from_u64(6119);
    let [y, x] = [1, 2].map(|seed| direction(&molecule, seed));
    let [along_y, along_x] = [&y, &x].map(|v| {
        let integrals_v = IntegralsTangent::new(integrals, frozen.origin, v);
        let response = orbital_response(scf, &integrals_v.overlap, v).unwrap();
        (integrals_v, response)
    });

    // The orbital multipliers.
    let c_bar_v = uniform(&mut rng, nao * nocc);
    let f_bar_v = symmetric(&mut rng, nao);
    let solved = relax_tangent(scf, &reference.relax, &along_y.1, &c_bar_v, &f_bar_v, &y).unwrap();
    let stopped = relax_right_hand_side(scf, &reference.relax, &along_y.1, &c_bar_v, &f_bar_v, &y);
    let options = cphf::Options {
        tolerance: Z_TOLERANCE,
        ..cphf::Options::default()
    };
    let z = cphf::solve_right_hand_sides(&scf.scf, &[&stopped.right], None, &options).unwrap();
    let fock = apart(&solved.fock_response, &stopped.fock_response);
    let share: Vec<f64> = z.densities[0].iter().map(|d| -0.25 * d).collect();
    let error = max_abs(apart(&fock, &share)) / max_abs(share);
    println!("−¼ δD(z): {error:.1e}");
    assert!(error <= SHARE_BAR, "−¼ δD(z): {error:e}");

    let overlap = apart(&solved.overlap, &stopped.overlap);
    let turn: Vec<f64> = (0..nocc)
        .flat_map(|i| &along_x.1.turn[nmo * i + nocc..nmo * (i + 1)])
        .copied()
        .collect();
    check(
        "orbitals",
        &[
            dot(&fock, &scf.fock_derivative(&x)),
            dot(&overlap_gradient(&integrals.basis, &overlap), &x),
        ],
        dot(&stopped.right, &turn),
    );

    // The localization's.
    let (inputs_y, inputs_x) = (inputs_along(&along_y), inputs_along(&along_x));
    let lmos = &stage.localized;
    let [lmos_y, lmos_x] = [&inputs_y, &inputs_x].map(|inputs_v| {
        localize_tangent(lmos, &integrals.dipoles, nao, orbitals.f_ao, inputs_v).unwrap()
    });
    let [bar, bar_v] = [(); 2].map(|()| {
        let c_loc = uniform(&mut rng, lmos.coefficients.len());
        (c_loc, uniform(&mut rng, lmos.fock.len()))
    });
    let [bar, bar_v] = [&bar, &bar_v].map(|(c_loc, fock)| LocalizedAdjoint { c_loc, fock });
    let zeros = || {
        let square = nao * nao;
        [bar.c_loc.len(), 3 * square, square].map(|len| vec![0.0; len])
    };
    let (mut solved, mut stopped) = (zeros(), zeros());
    let right = {
        let run = |out: &mut [Vec<f64>; 3], solve: bool| {
            let [c_val, dipoles, f_ao] = out;
            let mut out = LocalizeAdjoint {
                c_val,
                dipoles,
                f_ao,
            };
            let m = &integrals.dipoles;
            let f = orbitals.f_ao;
            if solve {
                localize_adjoint_tangent(
                    lmos, m, nao, f, &inputs_y, &lmos_y, &bar, &bar_v, &mut out,
                )
                .map(|()| Vec::new())
            } else {
                localize_adjoint_right_hand_side(
                    lmos, m, nao, f, &inputs_y, &lmos_y, &bar, &bar_v, &mut out,
                )
            }
            .unwrap()
        };
        run(&mut solved, true);
        run(&mut stopped, false)
    };
    assert_eq!(solved[2], stopped[2], "F̄_ao has no multiplier in it");
    check(
        "LMOs",
        &[
            dot(&apart(&solved[0], &stopped[0]), inputs_x.c_val),
            dot(&apart(&solved[1], &stopped[1]), inputs_x.dipoles),
        ],
        -dot(&right, &lmos_x.turn),
    );
}

/// The localization's inputs along one direction.
fn inputs_along<'a>(
    (integrals_v, response): &'a (IntegralsTangent, OrbitalResponse),
) -> LocalizeInputTangent<'a> {
    LocalizeInputTangent {
        c_val: &response.c_val,
        dipoles: &integrals_v.dipoles,
        f_ao: &response.f_ao,
    }
}

/// The sum of `terms` against `want`, relative to the largest.
fn check(what: &str, terms: &[f64], want: f64) {
    let error = (terms.iter().sum::<f64>() - want).abs();
    let error = error / max_abs(terms.iter().copied()).max(want.abs());
    println!("{what}: {want:.3e}, {error:.1e}");
    assert!(want != 0.0 && error <= SHARE_BAR, "{what}: {error:e}");
}
