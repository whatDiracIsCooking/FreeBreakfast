//! The host half, with no GPU: the Cartesian metric carried to the solid
//! harmonics against `fb-integrals-host`'s, and each derivative against a
//! central difference of `fb-integrals-host`'s own integrals, contracted
//! with a fixed symmetric matrix, on a skew water.

use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_integrals_host::{df_metric, s_overlap, t_kinetic, v_potential_en};
use fb_molecule::Molecule;
use fb_rhf_gradient::host;

/// The skew water of `gradient.json`'s `density_fitting` cases, bohr.
fn water() -> Molecule {
    let m = fb_io_xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).unwrap();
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

fn orbital(m: &Molecule) -> BasisSet {
    fb_io_basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap()
}

fn auxiliary(m: &Molecule) -> BasisSet {
    fb_io_basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap()
}

/// A symmetric `n²` matrix with no structure, `1 / (i + j + 1)` shifted.
fn recipe(n: usize) -> Vec<f64> {
    let mut w = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            w[i + n * j] = 1.0 / (i + j + 1) as f64 + 0.01 * ((i * j) % 7) as f64;
        }
    }
    w
}

/// `Σ W_ij X_ij` for the packed lower triangle `x`.
fn contract(w: &[f64], x: &[f64], n: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..n {
        for j in 0..n {
            let (p, q) = if i >= j { (i, j) } else { (j, i) };
            s += w[i + n * j] * x[lower_index(p, q)];
        }
    }
    s
}

/// The central difference, h bohr, of `f` over every coordinate.
fn central(m: &Molecule, h: f64, f: impl Fn(&Molecule) -> f64) -> Vec<f64> {
    let at = positions(m);
    let mut g = vec![0.0; 3 * at.len()];
    for a in 0..at.len() {
        for k in 0..3 {
            let mut plus = at.clone();
            plus[a][k] += h;
            let mut minus = at.clone();
            minus[a][k] -= h;
            g[3 * a + k] = (f(&moved(m, &plus)) - f(&moved(m, &minus))) / (2.0 * h);
        }
    }
    g
}

fn assert_close(what: &str, got: &[f64], want: &[f64], bar: f64) {
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("{what}: max |analytic - difference| = {worst:.2e}");
    assert!(worst < bar, "{what}: {got:?} against {want:?}");
}

const H: f64 = 1e-4;
const BAR: f64 = 2e-7;

#[test]
fn the_cartesian_metric_is_the_host_metric() {
    let m = water();
    let aux = auxiliary(&m);
    let n = aux.nao_sphe() as usize;
    let mine = host::to_spherical(&aux, &host::metric_cartesian(&aux));
    let theirs = df_metric::metric(&aux);
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..=i {
            worst = worst.max((mine[i + n * j] - theirs[lower_index(i, j)]).abs());
        }
    }
    assert!(worst < 1e-11, "max |M - M_host| = {worst:e}");
}

#[test]
fn the_overlap_and_kinetic_derivatives_are_their_differences() {
    let m = water();
    let basis = orbital(&m);
    let n = basis.nao_sphe() as usize;
    let w = recipe(n);
    let wc = host::to_cartesian(&basis, &w);
    let (gs, gt) = host::overlap_kinetic_gradient(&basis, &wc, &wc);
    let fs = central(&m, H, |x| contract(&w, &s_overlap::overlap(&orbital(x)), n));
    let ft = central(&m, H, |x| contract(&w, &t_kinetic::kinetic(&orbital(x)), n));
    assert_close("dS", &gs, &fs, BAR);
    assert_close("dT", &gt, &ft, BAR);
}

#[test]
fn the_potential_derivative_is_its_difference() {
    let m = water();
    let basis = orbital(&m);
    let n = basis.nao_sphe() as usize;
    let w = recipe(n);
    let wc = host::to_cartesian(&basis, &w);
    let g = host::potential_gradient(&basis, &v_potential_en::point_charges(&m), &wc);
    let f = central(&m, H, |x| {
        let v = v_potential_en::potential_en(&orbital(x), &v_potential_en::point_charges(x));
        contract(&w, &v, n)
    });
    assert_close("dV", &g, &f, BAR * 10.0);
}

#[test]
fn the_metric_derivative_is_its_difference() {
    let m = water();
    let aux = auxiliary(&m);
    let n = aux.nao_sphe() as usize;
    let w = recipe(n);
    let wc = host::to_cartesian(&aux, &w);
    let g = host::metric_gradient(&aux, &[&wc]).remove(0);
    let f = central(&m, H, |x| {
        contract(&w, &df_metric::metric(&auxiliary(x)), n)
    });
    assert_close("d(P|Q)", &g, &f, BAR * 10.0);
}
