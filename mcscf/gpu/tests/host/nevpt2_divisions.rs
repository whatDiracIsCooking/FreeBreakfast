//! `fb_mcscf::nevpt2::divisions`, the QD Hessian's table of divisions
//! (`docs/nevpt2_hessian.md`, "The QD Hessian", its table "What divides,
//! and each one's refusal") and the QD cubic's (`docs/nevpt2_cubic.md`,
//! "The divisions"), at constructed inputs: a host function with no derivative
//! to check, so each case puts one gap either side of the 1e-8 Eh floor,
//! at 5e-9 and 2e-8, or one rate either side of the cubic's bound, and holds the refusal's kind and the names it gives.

use fb_core::error_handling::{Error, ErrorKind};
use fb_mcscf::nevpt2::divisions::{Divisions, Order, divisions, mixing, rotations};

/// Three CASSCF roots, gaps of 0.1 and 0.15 Eh.
const ROOTS: [f64; 3] = [-1.0, -0.9, -0.75];
/// H_eff's eigenvalues, gaps of 0.08 and 0.2 Eh.
const QD: [f64; 3] = [-1.02, -0.94, -0.74];
/// The edge root, 0.2 Eh past the last.
const EDGE: f64 = -0.55;
/// The reported inactive gap and denominator.
const GIVEN: (f64, f64) = (0.25, 0.4);

/// The table at `roots`, `edge` and `qd`, QD state 0.
fn table(roots: &[f64], edge: Option<f64>, qd: &[f64]) -> Result<Divisions, Error> {
    divisions(Order::Cubic, roots, edge, qd, 0, GIVEN)
}

/// `what`'s refusal: `Numerical`, naming `names`.
fn refused(got: Result<Divisions, Error>, what: &str, names: &str) {
    let e = got.expect_err(what);
    assert_eq!(e.kind, ErrorKind::Numerical, "{what}: {e}");
    assert!(e.to_string().contains(names), "{what} names {names}: {e}");
}

#[test]
fn two_casscf_roots_under_the_floor_are_refused_naming_both() {
    let mut roots = ROOTS;
    roots[2] = roots[1] + 5e-9;
    refused(
        table(&roots, Some(EDGE), &QD),
        "two roots 5e-9 apart",
        "roots 1 and 2",
    );
    roots[2] = roots[1] + 2e-8;
    let got = table(&roots, Some(EDGE), &QD).expect("two roots 2e-8 apart");
    assert!((got.root_gap - 2e-8).abs() < 1e-15, "{got:?}");
}

#[test]
fn the_ensembles_edge_under_the_floor_is_refused_naming_both_roots() {
    let last = ROOTS[2];
    refused(
        table(&ROOTS, Some(last + 5e-9), &QD),
        "the edge 5e-9 past",
        "roots 2 and 3",
    );
    // Below the last root is no gap at all.
    refused(
        table(&ROOTS, Some(last - 1e-3), &QD),
        "the edge below",
        "roots 2 and 3",
    );
    let got = table(&ROOTS, Some(last + 2e-8), &QD).expect("the edge 2e-8 past");
    assert!((got.edge_gap - 2e-8).abs() < 1e-15, "{got:?}");
    let none = table(&ROOTS, None, &QD).expect("no further root");
    assert_eq!(none.edge_gap, f64::INFINITY);
}

#[test]
fn a_qd_gap_under_the_floor_is_reported_not_refused() {
    let mut qd = QD;
    qd[1] = qd[0] + 5e-9;
    let got = table(&ROOTS, Some(EDGE), &qd).expect("a QD gap is reported");
    assert!((got.qd_gap - 5e-9).abs() < 1e-15, "{got:?}");
    // State 2's own gap: to state 1, 0.2 Eh, the closer pair not its.
    let far = divisions(Order::Hessian, &ROOTS, Some(EDGE), &QD, 2, GIVEN).unwrap();
    assert!((far.qd_gap - 0.2).abs() < 1e-14, "{far:?}");
}

#[test]
fn a_nan_energy_is_refused() {
    let mut roots = ROOTS;
    roots[1] = f64::NAN;
    refused(table(&roots, Some(EDGE), &QD), "a NaN root", "root 1");
    let mut qd = QD;
    qd[2] = f64::NAN;
    refused(
        table(&ROOTS, Some(EDGE), &qd),
        "a NaN QD state",
        "QD state 2",
    );
    refused(
        table(&ROOTS, Some(f64::NAN), &QD),
        "a NaN edge",
        "edge root 3",
    );
}

#[test]
fn the_inactive_gap_and_the_denominator_are_reported_as_given() {
    let got = table(&ROOTS, Some(EDGE), &QD).unwrap();
    assert_eq!((got.min_inactive_gap, got.min_denominator), GIVEN);
    assert!((got.root_gap - 0.1).abs() < 1e-14, "{got:?}");
    assert!((got.edge_gap - 0.2).abs() < 1e-14, "{got:?}");
    assert!((got.qd_gap - 0.08).abs() < 1e-14, "{got:?}");
    // A tiny inactive gap is not this table's to refuse.
    let tiny = divisions(Order::Hessian, &ROOTS, Some(EDGE), &QD, 0, (1e-12, 1e-9)).unwrap();
    assert_eq!((tiny.min_inactive_gap, tiny.min_denominator), (1e-12, 1e-9));
}

#[test]
fn a_rate_past_the_cubics_bound_is_refused_naming_the_pair_and_the_coordinate() {
    // Three roots' pairs along atoms 0 and 1; (1, 2) turns fast along
    // atom 1's z.
    let mut theta = [0.2; 18];
    theta[17] = -0.99;
    assert_eq!(rotations(&theta, 3).expect("within 1 per bohr"), 0.99);
    for past in [-1.01, f64::NAN] {
        theta[17] = past;
        let e = rotations(&theta, 3).expect_err("past 1 per bohr");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        let text = e.to_string();
        assert!(text.contains("roots 1 and 2"), "{text}");
        assert!(text.contains("atom 1's z"), "{text}");
    }
    // State 1's gaps are 0.08 and 0.2 Eh: state 0 is the pair past it.
    let h = |scale: f64| move |q: usize, a: usize| [0.08, f64::NAN, 0.02][q] * scale * a as f64;
    let phi = mixing(&QD, 1, 6, h(0.0998)).expect("within 0.5 per bohr");
    assert!((phi - 0.499).abs() < 1e-12, "{phi}");
    let e = mixing(&QD, 1, 6, h(0.1002)).expect_err("past 0.5 per bohr");
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
    let text = e.to_string();
    assert!(text.contains("QD state 1 mixes into state 0"), "{text}");
    assert!(text.contains("atom 1's z"), "{text}");
}

#[test]
fn one_root_has_no_rotation_and_no_mixing() {
    assert_eq!(rotations(&[], 1).unwrap(), 0.0);
    assert_eq!(mixing(&[-1.0], 0, 3, |_, _| f64::NAN).unwrap(), 0.0);
}
