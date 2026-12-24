//! The frozen energy (#6199).
//!
//! - **At the reference**, on h2o and h2o_dimer at zero thresholds and at the
//!   milestone's three points: with the pipeline's own orbitals it equals
//!   `correlate`'s `E_CCSD + E_weak + ΔE_PNO`, part by part, to
//!   [`ENERGY_BAR`], and every space has the pipeline's size. `correlate`
//!   stops at a residual of 1e-9, to which `E_CCSD` is linear, so its
//!   equations are first solved on to [`SOLVER`]'s 1e-12; what is left is
//!   that and the `f_cut` of 0. The two stages composed are
//!   [`frozen_energy`] to the bit.
//! - **A weak pair with no PNO** goes through every stage.
//! - **It is smooth where the unfrozen energy is not**: along a seeded
//!   direction of h2o_dimer's atoms, the SCF solved again at each point, two
//!   four-point differences at steps a factor of two apart agree to
//!   [`SMOOTH_BAR`]. The seed is one along which a pair loses a PNO 4e-3 bohr
//!   away, so the same two differences of `dlpno_ccsd` miss that bar.

mod points;

use fb_dlpno_ccsd::energy::{converge, dlpno_ccsd};
use fb_dlpno_ccsd::thresholds::{CcsdThresholds, Thresholds};
use fb_dlpno_ccsd_gradient::frozen::{Frozen, SOLVER, frozen_energy, orbital_stage, pair_stage};
use fb_dlpno_mp2::{energy, molecules};
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs, ao_fock};
use fb_dlpno_mp2_gradient::harness::central_difference;
use points::Point;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree: the solver's 1e-12 and the decision that `f_cut` is 0.
const ENERGY_BAR: f64 = 1e-10;
/// Hartree per bohr.
const SMOOTH_BAR: f64 = 1e-8;

/// The pairs `name` must have at `thresholds`: strong, weak, dropped.
/// Returns the weak pairs with no PNO.
fn equals_the_pipeline(name: &str, thresholds: &CcsdThresholds, classes: [usize; 3]) -> usize {
    let molecule = molecules::load(name).unwrap();
    let orbitals = energy::orbitals(&molecule).unwrap();
    let state = converge(&orbitals, thresholds).unwrap();
    let frozen = Frozen::of(&orbitals, &state.pairs, thresholds).unwrap();
    let further = state.equations.solve(state.amplitudes, &SOLVER).unwrap();
    let e_strong = state.equations.energy(&further.amplitudes);
    let e = &state.energy;
    assert_eq!(
        [e.count(true), e.count(false), e.pairs_dropped],
        classes,
        "{name}"
    );

    let scf = &frozen.mp2.reference;
    let integrals = Integrals::new(
        molecule.basis().unwrap(),
        molecule.aux_basis().unwrap(),
        frozen.mp2.origin,
    );
    let f_ao = ao_fock(scf);
    let at = OrbitalInputs {
        c_core: &scf.c[..scf.nao * scf.n_frozen],
        c_val: scf.valence(),
        f_ao: &f_ao,
    };
    let stage = orbital_stage(&frozen, &integrals, &at).unwrap();
    let got = pair_stage(&frozen, &stage.mp2.inputs, &stage.like, &SOLVER).unwrap();
    let parts = [
        (got.e_strong, e_strong),
        (got.e_weak, e.e_weak),
        (got.delta_e_pno, e.delta_e_pno),
        (got.energy(), e_strong + e.e_weak + e.delta_e_pno),
    ];
    let errors = parts.map(|(a, b)| (a - b).abs());
    println!(
        "{name}: E {:.12}; |Δ| strong {:.1e}, weak {:.1e}, ΔE_PNO {:.1e}, all {:.1e}, bar \
         {ENERGY_BAR:e}; residual {:.1e} in {} updates",
        got.energy(),
        errors[0],
        errors[1],
        errors[2],
        errors[3],
        got.solution.residual,
        got.solution.iterations
    );
    assert!(errors.iter().all(|&x| x <= ENERGY_BAR), "{name}");
    assert!(got.solution.residual <= SOLVER.residual);

    assert_eq!(got.equations.strong, state.equations.strong);
    let sizes = |e: &fb_dlpno_ccsd::energy::Equations| -> Vec<usize> {
        let spaces = e.bases.pair.iter().chain(&e.bases.single);
        spaces.map(|s| s.len()).collect()
    };
    assert_eq!(sizes(&got.equations), sizes(&state.equations), "{name}");

    let whole = frozen_energy(&frozen, &integrals, &at, &SOLVER).unwrap();
    assert_eq!(got.energy().to_bits(), whole.to_bits(), "{name}");
    let weak = got.pairs.iter().zip(&frozen.strong).filter(|(_, s)| !**s);
    weak.filter(|(p, _)| p.pno.pnos.is_empty()).count()
}

#[test]
fn h2o_at_zero_thresholds() {
    equals_the_pipeline("h2o", &CcsdThresholds::zero(), [10, 0, 0]);
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    equals_the_pipeline("h2o_dimer", &CcsdThresholds::zero(), [36, 0, 0]);
}

#[test]
fn h2o_dimer_at_the_defaults() {
    equals_the_pipeline("h2o_dimer", &CcsdThresholds::default(), [27, 9, 0]);
}

#[test]
fn h2o_dimer_with_every_class() {
    equals_the_pipeline("h2o_dimer", &CcsdThresholds::with_pairs(1e-3), [20, 7, 9]);
}

#[test]
fn butane_at_the_defaults() {
    equals_the_pipeline("butane", &CcsdThresholds::default(), [82, 9, 0]);
}

/// A PNO cutoff loose enough that weak pairs keep nothing: they have no
/// amplitude to couple, and `E_weak`, in their whole domains, all the same.
#[test]
fn a_weak_pair_may_have_no_pno() {
    let defaults = CcsdThresholds::default();
    let thresholds = CcsdThresholds {
        mp2: Thresholds {
            t_cut_pno: 1e-5,
            ..defaults.mp2
        },
        ..defaults
    };
    let empty = equals_the_pipeline("h2o_dimer", &thresholds, [27, 9, 0]);
    println!("{empty} weak pairs with no PNO");
    assert!(empty > 0);
}

#[test]
fn the_energy_is_smooth() {
    let point = Point::dimer();
    let mut rng = XorShiftRng::seed_from_u64(1);
    let n = 3 * point.molecule.molecule.atoms().len();
    let mut direction: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    direction.iter_mut().for_each(|x| *x /= norm);

    // At -4, -2, -1, 1, 2 and 4 of the smaller step.
    let step = 1e-3;
    let at = |k: f64| point.moved(&direction, k * step);
    let pair = |f: &dyn Fn(f64) -> f64| {
        let [m4, m2, m1, p1, p2, p4] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(f);
        [
            central_difference([m2, m1, p1, p2], step),
            central_difference([m4, m2, p2, p4], 2.0 * step),
        ]
    };
    let [small, large] = pair(&|k| point.energy_at(&at(k)));
    let error = (small - large).abs();
    println!("frozen {small:.12} and {large:.12}, |Δ| {error:.1e}, bar {SMOOTH_BAR:e}");
    let [a, b] = pair(&|k| {
        let e = dlpno_ccsd(&at(k), &point.thresholds).unwrap();
        e.e_strong + e.e_weak + e.delta_e_pno
    });
    let steps = (a - b).abs();
    println!("unfrozen {a:.9} and {b:.9}, |Δ| {steps:.1e}");
    assert!(error <= SMOOTH_BAR);
    assert!(steps > SMOOTH_BAR, "the direction crosses no count");
}
