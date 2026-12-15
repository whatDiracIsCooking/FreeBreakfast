//! `fb_mcscf::nevpt2::divisions::divisions`, the QD Hessian's table of
//! divisions (`docs/nevpt2_hessian.md`, "The QD Hessian", its table
//! "What divides, and each one's refusal"), at constructed inputs: a host function with no derivative
//! to check, so each case puts one gap either side of the 1e-8 Eh floor,
//! at 5e-9 and 2e-8, and holds the refusal's kind and the names it gives.

use fb_core::error_handling::{Error, ErrorKind};
use fb_mcscf::nevpt2::divisions::{Divisions, divisions};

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
    divisions(roots, edge, qd, 0, GIVEN)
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
    let far = divisions(&ROOTS, Some(EDGE), &QD, 2, GIVEN).unwrap();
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
    let tiny = divisions(&ROOTS, Some(EDGE), &QD, 0, (1e-12, 1e-9)).unwrap();
    assert_eq!((tiny.min_inactive_gap, tiny.min_denominator), (1e-12, 1e-9));
}
