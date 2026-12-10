//! `fb_mcscf::ras::Spec`'s refusals (`docs/rasscf.md`, "The refusals"),
//! each `InvalidConfig` naming its key, and the limits it keeps: host
//! arithmetic, no device.

use fb_core::error_handling::ErrorKind;
use fb_mcscf::ras::Spec;

/// The refusal of `spec`, which must be `InvalidConfig` naming `key`.
#[track_caller]
fn refused(spec: fb_core::error_handling::Result<Spec>, key: &str) {
    let e = spec.unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
    assert!(e.to_string().contains(key), "{e} does not name {key}");
}

/// A limit of 0 is a subspace always full or always empty.
#[test]
fn a_zero_limit_is_refused() {
    refused(Spec::new([2, 3, 2], (3, 3), Some(0), Some(1)), "max_holes");
    refused(
        Spec::new([2, 3, 2], (3, 3), Some(1), Some(0)),
        "max_electrons",
    );
}

/// A limit at or above the most its subspace can hold, Σ_σ min(n1,
/// n_cas − N_σ) holes and Σ_σ min(n3, N_σ) electrons, restricts nothing;
/// one below it is kept, open shells included.
#[test]
fn a_limit_that_restricts_nothing_is_refused() {
    // [2, 3, 2] at (3, 3): 2 + 2 holes, 2 + 2 electrons.
    refused(Spec::new([2, 3, 2], (3, 3), Some(4), Some(1)), "max_holes");
    refused(Spec::new([2, 3, 2], (3, 3), Some(5), Some(1)), "max_holes");
    refused(
        Spec::new([2, 3, 2], (3, 3), Some(1), Some(4)),
        "max_electrons",
    );
    assert!(Spec::new([2, 3, 2], (3, 3), Some(3), Some(3)).is_ok());
    // [3, 1, 3] at (5, 1): RAS1 holds min(3, 2) + min(3, 6) = 5 holes, not
    // the min(2 n1, 2 n_cas − N) = 6 of a closed shell; RAS3
    // min(3, 5) + min(3, 1) = 4 electrons, not min(2 n3, N) = 6.
    refused(Spec::new([3, 1, 3], (5, 1), Some(5), Some(1)), "max_holes");
    refused(
        Spec::new([3, 1, 3], (5, 1), Some(1), Some(4)),
        "max_electrons",
    );
    let open = Spec::new([3, 1, 3], (5, 1), Some(4), Some(3)).unwrap();
    assert_eq!((open.max_holes(), open.max_electrons()), (4, 3));
    // A full active space leaves no hole to restrict.
    refused(Spec::new([2, 1, 1], (4, 4), Some(1), Some(1)), "max_holes");
}

/// n1 = n3 = 0 is a CAS.
#[test]
fn a_cas_is_refused() {
    refused(Spec::new([0, 4, 0], (2, 2), None, None), "ras");
}

/// A limit given for an empty subspace, or left out for a non-empty one.
#[test]
fn a_limit_must_match_its_subspace() {
    refused(Spec::new([0, 3, 2], (2, 2), Some(1), Some(1)), "max_holes");
    refused(
        Spec::new([2, 3, 0], (3, 3), Some(1), Some(1)),
        "max_electrons",
    );
    refused(Spec::new([2, 3, 2], (3, 3), None, Some(1)), "max_holes");
    refused(Spec::new([2, 3, 2], (3, 3), Some(1), None), "max_electrons");
    let ras1 = Spec::new([2, 3, 0], (3, 3), Some(1), None).unwrap();
    assert_eq!((ras1.max_holes(), ras1.max_electrons()), (1, 0));
    let ras3 = Spec::new([0, 3, 2], (2, 2), None, Some(1)).unwrap();
    assert_eq!((ras3.max_holes(), ras3.max_electrons()), (0, 1));
    assert_eq!((ras3.ras(), ras3.nelec()), ([0, 3, 2], (2, 2)));
}

/// A space with no determinant at the sector's electrons, and electrons
/// past the active orbitals.
#[test]
fn a_space_with_no_determinant_is_refused() {
    // One electron a spin over RAS1 of 3: each spin has at least 2 holes,
    // so at most 3 holes leaves no determinant (the most is 3 + 3 = 6).
    refused(
        Spec::new([3, 1, 1], (1, 1), Some(3), Some(1)),
        "ras = [3, 1, 1]",
    );
    assert!(Spec::new([3, 1, 1], (1, 1), Some(4), Some(1)).is_ok());
    refused(Spec::new([2, 1, 1], (5, 1), Some(1), Some(1)), "nelecas");
}
