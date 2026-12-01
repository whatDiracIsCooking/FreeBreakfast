//! Each second derivative against a central difference (h = 1e-4 bohr) of
//! `one_electron_gradients`' analytic first derivative, contracted with a
//! fixed matrix that is not symmetric, on a skew water in cc-pVDZ and
//! cc-pVTZ (f on O). Then each Hessian's symmetry, and the translation
//! sum rules: S, T and V sum to zero over either atom, and the moments to
//! the gradient of what moving the whole molecule adds to `(r - O)`. The
//! metric's Hessian is checked the same way, over three aux sets.

use fb_basis::BasisSet;
use fb_core::types::Double3;
use fb_integrals_host::v_potential_en::point_charges;
use fb_basis::molecule::Molecule;
use fb_one_electron_gradients as grad;
use fb_one_electron_hessians as hess;

/// The skew water of `one_electron_gradients`' tests, bohr.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).unwrap();
    let at = [[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]];
    moved(&m, &at)
}

/// `m` with its atoms at `at`, bohr.
fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
    let atoms = m
        .atoms()
        .iter()
        .zip(at)
        .map(|(a, p)| {
            let mut a = *a;
            a.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            a
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

fn positions(m: &Molecule) -> Vec<[f64; 3]> {
    m.atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

fn basis(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis(name)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap()
}

/// An `n²` matrix with no structure and no symmetry.
fn recipe(n: usize) -> Vec<f64> {
    let mut w = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            w[i + n * j] = 1.0 / (i + j + 1) as f64
                + 0.01 * ((i * j) % 7) as f64
                + 0.003 * ((2 * i + j) % 5) as f64;
        }
    }
    w
}

/// The central difference, h bohr, of the gradient `f` (`n_atom × 3 × nc`
/// at `[(3 A + k) nc + c]`) over every coordinate, laid out as a Hessian:
/// `[((3 A + k) 3 n_atom + (3 B + l)) nc + c]`, B l the moved coordinate.
fn central(m: &Molecule, h: f64, nc: usize, f: impl Fn(&Molecule) -> Vec<f64>) -> Vec<f64> {
    let at = positions(m);
    let n3 = 3 * at.len();
    let mut out = vec![0.0; n3 * n3 * nc];
    for col in 0..n3 {
        let mut plus = at.clone();
        plus[col / 3][col % 3] += h;
        let mut minus = at.clone();
        minus[col / 3][col % 3] -= h;
        let (fp, fm) = (f(&moved(m, &plus)), f(&moved(m, &minus)));
        for row in 0..n3 {
            for c in 0..nc {
                out[(row * n3 + col) * nc + c] = (fp[row * nc + c] - fm[row * nc + c]) / (2.0 * h);
            }
        }
    }
    out
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn assert_close(what: &str, got: &[f64], want: &[f64], bar: f64) {
    let worst = worst(got, want);
    println!("{what}: max |analytic - reference| = {worst:.2e}");
    assert!(worst < bar, "{what}: {worst:e} is past {bar:e}");
}

/// The Hessian `g` with its two coordinates exchanged.
fn transposed(g: &[f64], n3: usize, nc: usize) -> Vec<f64> {
    let mut t = vec![0.0; g.len()];
    for row in 0..n3 {
        for col in 0..n3 {
            let (from, to) = ((row * n3 + col) * nc, (col * n3 + row) * nc);
            t[to..to + nc].copy_from_slice(&g[from..from + nc]);
        }
    }
    t
}

/// The Hessian `g` summed over its second atom: `n_atom × 3 × 3 × nc` at
/// `[((3 A + k) 3 + l) nc + c]`.
fn over_second_atom(g: &[f64], n3: usize, nc: usize) -> Vec<f64> {
    let mut s = vec![0.0; n3 * 3 * nc];
    for row in 0..n3 {
        for col in 0..n3 {
            for c in 0..nc {
                s[(row * 3 + col % 3) * nc + c] += g[(row * n3 + col) * nc + c];
            }
        }
    }
    s
}

const H: f64 = 1e-4;
const BAR: f64 = 2e-7;
const ORIGIN: [f64; 3] = [0.3, -0.2, 0.5];
const BASES: [&str; 2] = ["cc-pvdz", "cc-pvtz"];

/// The checks every Hessian shares: against the difference of `gradient`,
/// against its own transpose, and its sum over the second atom against
/// `sum` (`[((3 A + k) 3 + l) nc + c]`).
fn check(
    what: &str,
    m: &Molecule,
    nc: usize,
    bar: f64,
    got: &[f64],
    gradient: impl Fn(&Molecule) -> Vec<f64>,
    sum: &[f64],
) {
    let n3 = 3 * m.atoms().len();
    assert_close(what, got, &central(m, H, nc, gradient), bar);
    let t = transposed(got, n3, nc);
    assert_close(&format!("{what}, transposed"), got, &t, 1e-10);
    let s = over_second_atom(got, n3, nc);
    assert_close(&format!("{what}, summed over atoms"), &s, sum, 1e-10);
}

#[test]
fn the_overlap_hessian_is_its_gradients_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = hess::overlap_hessian(&b, &w);
        let gradient = |x: &Molecule| grad::overlap_gradient(&basis(name, x), &w);
        check(
            &format!("{name} d²S"),
            &m,
            1,
            BAR,
            &got,
            gradient,
            &[0.0; 27],
        );
    }
}

#[test]
fn the_kinetic_hessian_is_its_gradients_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = hess::kinetic_hessian(&b, &w);
        let gradient = |x: &Molecule| grad::kinetic_gradient(&basis(name, x), &w);
        check(
            &format!("{name} d²T"),
            &m,
            1,
            BAR,
            &got,
            gradient,
            &[0.0; 27],
        );
    }
}

#[test]
fn the_potential_hessian_is_its_gradients_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = hess::potential_hessian(&b, &point_charges(&m), &w);
        let gradient =
            |x: &Molecule| grad::potential_gradient(&basis(name, x), &point_charges(x), &w);
        let what = format!("{name} d²V");
        check(&what, &m, 1, BAR * 10.0, &got, gradient, &[0.0; 27]);
    }
}

/// cc-pVTZ-JKFIT reaches g on O, and def2-universal-JKFIT h.
#[test]
fn the_metric_hessian_is_its_gradients_difference() {
    let m = water();
    for name in ["cc-pvdz-jkfit", "cc-pvtz-jkfit", "def2-universal-jkfit"] {
        let aux = |x: &Molecule| {
            fb_io::basis::resolve_aux_basis(name)
                .unwrap()
                .primitive_normalized()
                .place(x)
                .unwrap()
        };
        let b = aux(&m);
        let w = recipe(b.nao_sphe() as usize);
        let got = hess::metric_hessian(&b, &w);
        let gradient = |x: &Molecule| grad::metric_gradient(&aux(x), &w);
        let what = format!("{name} d²(P|Q)");
        check(&what, &m, 1, BAR * 10.0, &got, gradient, &[0.0; 27]);
    }
}

/// Moving every atom by δ is `(r - O) → (r - O + δ)`, so a moment's
/// derivative summed over the atoms along `l` is `e_l` times the moment
/// one power of `l` down, and the Hessian summed over its second atom is
/// that moment's gradient: `sum[((3 A + k) 3 + l) nc + c]`.
fn translated(b: &BasisSet, powers: &[[usize; 3]], w: &[f64]) -> Vec<f64> {
    let nc = powers.len();
    let n3 = 3 * b.natoms() as usize;
    let mut sum = vec![0.0; n3 * 3 * nc];
    for (c, e) in powers.iter().enumerate() {
        for l in 0..3 {
            if e[l] == 0 {
                continue;
            }
            let mut lower = *e;
            lower[l] -= 1;
            let g = grad::moments_gradient(b, ORIGIN, &[lower], w);
            for row in 0..n3 {
                sum[(row * 3 + l) * nc + c] = e[l] as f64 * g[row];
            }
        }
    }
    sum
}

#[test]
fn the_dipole_hessian_is_its_gradients_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = hess::dipole_hessian(&b, ORIGIN, &w);
        let gradient = |x: &Molecule| grad::dipole_gradient(&basis(name, x), ORIGIN, &w);
        let sum = translated(&b, &grad::DIPOLE, &w);
        check(&format!("{name} d²μ"), &m, 3, BAR, &got, gradient, &sum);
    }
}

#[test]
fn the_quadrupole_hessian_is_its_gradients_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = hess::quadrupole_hessian(&b, ORIGIN, &w);
        let gradient = |x: &Molecule| grad::quadrupole_gradient(&basis(name, x), ORIGIN, &w);
        let sum = translated(&b, &grad::QUADRUPOLE, &w);
        check(&format!("{name} d²Q"), &m, 6, BAR, &got, gradient, &sum);
    }
}
