//! `cpp-final:test/io/molden_host.cpp`: the writer's sections, its
//! per-shell reordering into Molden's `m = 0, +1, -1, …` order and the two
//! normalizations it undoes, each case named after the C++ one. The
//! C++'s `RejectsSizesThatDisagree` and `RejectsABasisWithoutTheAtomsGrouping`
//! are [`write`]'s contracts here, the caller's to keep, so they have no
//! case; `WriteMoldenWritesTheSameText` has none either, since one
//! function writes into any `Write`.
//!
//! The strings the C++ cases find are found here as they are: the numbers
//! are written in the C++'s `{:.15e}` form, so the text is the C++ writer's
//! for the same orbitals.

#![expect(clippy::unwrap_used, reason = "a test binary")]

use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::{BasisSet, Primitive, ShellStamp};
use fb_core::error_handling::ErrorKind;
use fb_core::types::Double3;
use fb_io::molden::write;

const OXYGEN: Double3 = Double3 {
    x: 0.0,
    y: 0.0,
    z: 0.25,
};
const HYDROGEN: Double3 = Double3 {
    x: 0.0,
    y: 1.5,
    z: -0.75,
};

/// A shell as a run makes one: its basis-file coefficients with the
/// primitive normalization folded in, placed at `center`.
fn placed(l: i32, raw: &[(f64, f64)], center: Double3) -> fb_basis::Shell {
    let primitives = (raw.iter())
        .map(|&(exponent, coefficient)| Primitive {
            exponent,
            coefficient,
        })
        .collect();
    ShellStamp::new(l, primitives)
        .primitive_normalized()
        .place(center)
}

/// O carrying a contracted s, a p and a d; H a single s. The spherical
/// AOs: O s 0, O p 1..3, O d 4..8, H s 9.
fn fixture() -> (Vec<Atom>, BasisSet) {
    let atoms = Vec::from([
        Atom {
            position: OXYGEN,
            element: Element::O,
        },
        Atom {
            position: HYDROGEN,
            element: Element::H,
        },
    ]);
    let shells = Vec::from([
        placed(0, &[(130.7, 0.300), (23.81, 0.535), (6.444, 0.445)], OXYGEN),
        placed(1, &[(5.033, 1.0)], OXYGEN),
        placed(2, &[(1.2, 1.0)], OXYGEN),
        placed(0, &[(0.5, 1.0)], HYDROGEN),
    ]);
    (
        atoms,
        BasisSet::with_atoms(shells, Vec::from([0, 3, 4]), ""),
    )
}

const NAO: usize = 10;

/// The text of `c`'s orbitals over the fixture.
fn text(c: &[f64], energies: &[f64], occupations: &[f64]) -> String {
    let (atoms, basis) = fixture();
    let mut out = Vec::new();
    write(&mut out, &atoms, &basis, c, energies, occupations).unwrap();
    String::from_utf8(out).unwrap()
}

/// The `[MO]` section read back as a column-major `NAO × n_mo` matrix, in
/// Molden's row order.
fn mo_block(text: &str) -> Vec<f64> {
    let c: Vec<f64> = text[text.find("[MO]").unwrap()..]
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            fields.next()?.parse::<usize>().ok()?;
            fields.next()?.parse().ok()
        })
        .collect();
    assert_eq!(c.len() % NAO, 0, "whole columns");
    c
}

/// C = I: orbital j is AO j.
fn identity() -> Vec<f64> {
    let mut c = Vec::from([0.0; NAO * NAO]);
    for i in 0..NAO {
        c[i + i * NAO] = 1.0;
    }
    c
}

/// `IoMolden.WritesTheSectionsInOrder`.
#[test]
fn writes_the_sections_in_order() {
    let text = text(&[0.0; NAO * 2], &[-20.5, 0.4], &[2.0, 0.0]);
    let mut at = 0;
    for section in [
        "[Molden Format]",
        "[Atoms] AU",
        "[GTO]",
        "[5D7F]",
        "[9G]",
        "[MO]",
    ] {
        at += text[at..]
            .find(section)
            .unwrap_or_else(|| panic!("{section}"));
    }
    for line in [
        "O      1   8",
        "H      2   1",
        " s 3 1.00\n",
        " d 1 1.00\n",
        "Ene= -2.050000000000000e+01",
        "Occup= 2.000000",
    ] {
        assert!(text.contains(line), "{line}");
    }
}

/// `IoMolden.GtoCarriesTheBasisFileCoefficients`: the folded `N(α, l)` is
/// divided back out, so the file's own numbers come back.
#[test]
fn gto_carries_the_basis_file_coefficients() {
    let text = text(&[0.0; NAO], &[0.0], &[0.0]);
    for line in [
        " 1.307000000000000e+02  3.000000000000000e-01",
        " 2.381000000000000e+01  5.350000000000000e-01",
        " 1.200000000000000e+00  1.000000000000000e+00",
    ] {
        assert!(text.contains(line), "{line}");
    }
}

/// `IoMolden.ReordersEachShellToMoldenOrder`: with C = I, Molden row i of
/// orbital j is nonzero exactly where row i reads AO j. s, p `(x, y, z)`
/// and the H s stay put; the d block, AOs 4..8 at `m = -2..+2`, is written
/// `m = 0, +1, -1, +2, -2`.
#[test]
fn reorders_each_shell_to_molden_order() {
    let m = mo_block(&text(&identity(), &[0.0; NAO], &[0.0; NAO]));
    assert_eq!(m.len(), NAO * NAO);
    let reads = [0, 1, 2, 3, 6, 7, 5, 8, 4, 9];
    for i in 0..NAO {
        for j in 0..NAO {
            let value = m[i + j * NAO];
            assert_eq!(value != 0.0, j == reads[i], "row {i}, orbital {j}: {value}");
        }
    }
}

/// `IoMolden.ScalesEachRowByItsContractionNorm`.
#[test]
fn scales_each_row_by_its_contraction_norm() {
    let m = mo_block(&text(&identity(), &[0.0; NAO], &[0.0; NAO]));
    // A single primitive of coefficient 1 is a unit AO at any l: the two
    // normalizations cancel, to the formatting's 16 digits.
    for ao in [1, 2, 3, 9] {
        assert!((m[ao + ao * NAO] - 1.0).abs() < 1e-14, "{ao}");
    }
    assert!((m[4 + 6 * NAO] - 1.0).abs() < 1e-14, "the d's m = 0");

    // The three-primitive O s, its norm written out pair by pair.
    let pair = |x: f64, y: f64| (2.0 * (x * y).sqrt() / (x + y)).powf(1.5);
    let (a, b, g) = (130.7, 23.81, 6.444);
    let (ca, cb, cg) = (0.300, 0.535, 0.445);
    let norm2 = ca * ca
        + cb * cb
        + cg * cg
        + 2.0 * ca * cb * pair(a, b)
        + 2.0 * ca * cg * pair(a, g)
        + 2.0 * cb * cg * pair(b, g);
    assert!((m[0] - norm2.sqrt()).abs() < 1e-14, "{}", m[0]);
    assert!(
        (m[0] - 1.0).abs() > 1e-3,
        "the fixture's contraction is not unit"
    );
}

/// `IoMolden.RefusesAShellAboveG`, before anything is written.
#[test]
fn refuses_a_shell_above_g() {
    let atoms = [Atom {
        position: OXYGEN,
        element: Element::O,
    }];
    let basis = BasisSet::with_atoms(
        Vec::from([placed(5, &[(1.0, 1.0)], OXYGEN)]),
        Vec::from([0, 1]),
        "",
    );
    let mut out = Vec::new();
    let error = write(&mut out, &atoms, &basis, &[0.0; 11], &[0.0], &[0.0]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    assert!(out.is_empty(), "nothing is written");
}
