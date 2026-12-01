//! Each third derivative against a central difference (h = 1e-4 bohr) of
//! `one_electron_hessians`' analytic second derivative, contracted with a
//! fixed matrix that is not symmetric, on a skew water in cc-pVDZ and
//! cc-pVTZ (f on O). Then each tensor's symmetry under every exchange of
//! its coordinates, and the translation sum rules: S, T and V sum to zero
//! over any atom, and the moments to the Hessian of what moving the whole
//! molecule adds to `(r - O)`.

use fb_basis::BasisSet;
use fb_core::types::Double3;
use fb_integrals_host::v_potential_en::point_charges;
use fb_basis::molecule::Molecule;
use fb_one_electron_d3 as d3;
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

/// The central difference, h bohr, of the Hessian `f`
/// (`[(row 3 n_atom + col) nc + c]`) over every coordinate, laid out as a
/// third derivative: `[((row 3 n_atom + col) 3 n_atom + moved) nc + c]`.
fn central(m: &Molecule, h: f64, nc: usize, f: impl Fn(&Molecule) -> Vec<f64>) -> Vec<f64> {
    let at = positions(m);
    let n3 = 3 * at.len();
    let mut out = vec![0.0; n3 * n3 * n3 * nc];
    for moved_at in 0..n3 {
        let mut plus = at.clone();
        plus[moved_at / 3][moved_at % 3] += h;
        let mut minus = at.clone();
        minus[moved_at / 3][moved_at % 3] -= h;
        let (fp, fm) = (f(&moved(m, &plus)), f(&moved(m, &minus)));
        for pair in 0..n3 * n3 {
            for c in 0..nc {
                out[(pair * n3 + moved_at) * nc + c] =
                    (fp[pair * nc + c] - fm[pair * nc + c]) / (2.0 * h);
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

/// The tensor `g` with its three coordinates taken in `order`: the entry
/// at `r` comes from `[r[order[0]], r[order[1]], r[order[2]]]`.
fn reordered(g: &[f64], n3: usize, nc: usize, order: [usize; 3]) -> Vec<f64> {
    let mut t = vec![0.0; g.len()];
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let r = [x, y, z];
                let from = ((r[order[0]] * n3 + r[order[1]]) * n3 + r[order[2]]) * nc;
                let to = ((x * n3 + y) * n3 + z) * nc;
                t[to..to + nc].copy_from_slice(&g[from..from + nc]);
            }
        }
    }
    t
}

/// The tensor `g` summed over its third atom: `(3 n_atom)² × 3 × nc` at
/// `[((row 3 n_atom + col) 3 + m) nc + c]`.
fn over_third_atom(g: &[f64], n3: usize, nc: usize) -> Vec<f64> {
    let mut s = vec![0.0; n3 * n3 * 3 * nc];
    for pair in 0..n3 * n3 {
        for last in 0..n3 {
            for c in 0..nc {
                s[(pair * 3 + last % 3) * nc + c] += g[(pair * n3 + last) * nc + c];
            }
        }
    }
    s
}

const H: f64 = 1e-4;
const BAR: f64 = 2e-6;
const ORIGIN: [f64; 3] = [0.3, -0.2, 0.5];
const BASES: [&str; 2] = ["cc-pvdz", "cc-pvtz"];

/// The checks every tensor shares: against the difference of `hessian`,
/// against itself with two coordinates exchanged (the first two, then the
/// last two, which generate every order), and its sum over the third atom
/// against `sum` (`[((row 3 n_atom + col) 3 + m) nc + c]`).
fn check(
    what: &str,
    m: &Molecule,
    nc: usize,
    bar: f64,
    got: &[f64],
    hessian: impl Fn(&Molecule) -> Vec<f64>,
    sum: &[f64],
) {
    let n3 = 3 * m.atoms().len();
    assert_close(what, got, &central(m, H, nc, hessian), bar);
    for order in [[1, 0, 2], [0, 2, 1]] {
        let t = reordered(got, n3, nc, order);
        assert_close(&format!("{what}, reordered {order:?}"), got, &t, 1e-10);
    }
    let s = over_third_atom(got, n3, nc);
    assert_close(&format!("{what}, summed over atoms"), &s, sum, 1e-10);
}

#[test]
fn the_overlap_third_is_its_hessians_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = d3::overlap_third(&b, &w);
        let hessian = |x: &Molecule| hess::overlap_hessian(&basis(name, x), &w);
        check(
            &format!("{name} d³S"),
            &m,
            1,
            BAR,
            &got,
            hessian,
            &[0.0; 243],
        );
    }
}

#[test]
fn the_kinetic_third_is_its_hessians_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = d3::kinetic_third(&b, &w);
        let hessian = |x: &Molecule| hess::kinetic_hessian(&basis(name, x), &w);
        check(
            &format!("{name} d³T"),
            &m,
            1,
            BAR,
            &got,
            hessian,
            &[0.0; 243],
        );
    }
}

#[test]
fn the_potential_third_is_its_hessians_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = d3::potential_third(&b, &point_charges(&m), &w);
        let hessian =
            |x: &Molecule| hess::potential_hessian(&basis(name, x), &point_charges(x), &w);
        check(
            &format!("{name} d³V"),
            &m,
            1,
            BAR,
            &got,
            hessian,
            &[0.0; 243],
        );
    }
}

/// Moving every atom by δ is `(r - O) → (r - O + δ)`, so a moment's
/// derivative summed over the atoms along `m` is `e_m` times the moment
/// one power of `m` down, and the tensor summed over its third atom is
/// that moment's Hessian: `sum[((row 3 n_atom + col) 3 + m) nc + c]`.
fn translated(b: &BasisSet, powers: &[[usize; 3]], w: &[f64]) -> Vec<f64> {
    let nc = powers.len();
    let n3 = 3 * b.natoms() as usize;
    let mut sum = vec![0.0; n3 * n3 * 3 * nc];
    for (c, e) in powers.iter().enumerate() {
        for l in 0..3 {
            if e[l] == 0 {
                continue;
            }
            let mut lower = *e;
            lower[l] -= 1;
            let g = hess::moments_hessian(b, ORIGIN, &[lower], w);
            for pair in 0..n3 * n3 {
                sum[(pair * 3 + l) * nc + c] = e[l] as f64 * g[pair];
            }
        }
    }
    sum
}

/// The dipole's and the quadrupole's components as powers of `(r - O)`.
const DIPOLE: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const QUADRUPOLE: [[usize; 3]; 6] = [
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
];

#[test]
fn the_dipole_third_is_its_hessians_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = d3::dipole_third(&b, ORIGIN, &w);
        let hessian = |x: &Molecule| hess::dipole_hessian(&basis(name, x), ORIGIN, &w);
        let sum = translated(&b, &DIPOLE, &w);
        check(&format!("{name} d³μ"), &m, 3, BAR, &got, hessian, &sum);
    }
}

#[test]
fn the_quadrupole_third_is_its_hessians_difference() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let w = recipe(b.nao_sphe() as usize);
        let got = d3::quadrupole_third(&b, ORIGIN, &w);
        let hessian = |x: &Molecule| hess::quadrupole_hessian(&basis(name, x), ORIGIN, &w);
        let sum = translated(&b, &QUADRUPOLE, &w);
        check(&format!("{name} d³Q"), &m, 6, BAR, &got, hessian, &sum);
    }
}
