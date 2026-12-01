//! Each derivative against a central difference (h = 1e-4 bohr) of its own
//! integrals, contracted with a fixed matrix that is not symmetric, on a
//! skew water in cc-pVDZ and cc-pVTZ (f on O): S, T and V against
//! `fb-integrals-host`'s, the dipole and the quadrupole against this
//! crate's own moment matrices, which are checked through the overlap
//! (`e = 0` is S) and the one-dimensional moments' quadrature (the unit
//! test in `src/multipole.rs`). Then the translation sum rules: S, T and V
//! sum to zero over the atoms, and the moments to what moving the whole
//! molecule adds to `(r - O)`. The metric's derivative is checked the same
//! way against `fb-integrals-host`'s `(P|Q)`, over three aux sets.

use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_integrals_host::{df_metric, s_overlap, t_kinetic, v_potential_en};
use fb_basis::molecule::Molecule;
use fb_one_electron_gradients as grad;

/// The skew water of the DF-RHF gradient prototype's host tests, bohr.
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

/// `Σ W_ij X_ij` for the packed lower triangle `x` of a symmetric `X`.
fn contract_packed(w: &[f64], x: &[f64], n: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..n {
        for j in 0..n {
            let (p, q) = if i >= j { (i, j) } else { (j, i) };
            s += w[i + n * j] * x[lower_index(p, q)];
        }
    }
    s
}

/// `Σ W_ij X_ij` for the column-major `x`.
fn contract(w: &[f64], x: &[f64]) -> f64 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

/// The central difference, h bohr, of each of `f`'s values over every
/// coordinate, `[(3 A + k) n + c]`.
fn central(m: &Molecule, h: f64, f: impl Fn(&Molecule) -> Vec<f64>) -> Vec<f64> {
    let at = positions(m);
    let mut g = Vec::new();
    for a in 0..at.len() {
        for k in 0..3 {
            let mut plus = at.clone();
            plus[a][k] += h;
            let mut minus = at.clone();
            minus[a][k] -= h;
            let (fp, fm) = (f(&moved(m, &plus)), f(&moved(m, &minus)));
            g.extend(fp.iter().zip(&fm).map(|(p, q)| (p - q) / (2.0 * h)));
        }
    }
    g
}

fn assert_close(what: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("{what}: max |analytic - reference| = {worst:.2e}");
    assert!(worst < bar, "{what}: {got:?} against {want:?}");
}

/// Each atom's `n` values summed, `3 × n` at `[k n + c]`.
fn over_atoms(g: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0; 3 * n];
    for (i, v) in g.iter().enumerate() {
        s[i % (3 * n)] += v;
    }
    s
}

const H: f64 = 1e-4;
const BAR: f64 = 2e-7;
const ORIGIN: [f64; 3] = [0.3, -0.2, 0.5];
const BASES: [&str; 2] = ["cc-pvdz", "cc-pvtz"];

#[test]
fn the_zeroth_moment_is_the_host_overlap() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let n = b.nao_sphe() as usize;
        let mine = grad::moments(&b, ORIGIN, &[[0, 0, 0]]).remove(0);
        let theirs = s_overlap::overlap(&b);
        let mut worst: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let (p, q) = if i >= j { (i, j) } else { (j, i) };
                worst = worst.max((mine[i + n * j] - theirs[lower_index(p, q)]).abs());
            }
        }
        println!("{name}: max |S - S_host| = {worst:.2e}");
        assert!(worst < 1e-12, "{name}: max |S - S_host| = {worst:e}");
    }
}

#[test]
fn the_overlap_derivative_is_its_difference() {
    let m = water();
    for name in BASES {
        let n = basis(name, &m).nao_sphe() as usize;
        let w = recipe(n);
        let g = grad::overlap_gradient(&basis(name, &m), &w);
        let f = central(&m, H, |x| {
            vec![contract_packed(&w, &s_overlap::overlap(&basis(name, x)), n)]
        });
        assert_close(&format!("{name} dS"), &g, &f, BAR);
        assert_close(
            &format!("{name} Σ_A dS"),
            &over_atoms(&g, 1),
            &[0.0; 3],
            1e-12,
        );
    }
}

#[test]
fn the_kinetic_derivative_is_its_difference() {
    let m = water();
    for name in BASES {
        let n = basis(name, &m).nao_sphe() as usize;
        let w = recipe(n);
        let g = grad::kinetic_gradient(&basis(name, &m), &w);
        let f = central(&m, H, |x| {
            vec![contract_packed(&w, &t_kinetic::kinetic(&basis(name, x)), n)]
        });
        assert_close(&format!("{name} dT"), &g, &f, BAR);
        assert_close(
            &format!("{name} Σ_A dT"),
            &over_atoms(&g, 1),
            &[0.0; 3],
            1e-11,
        );
    }
}

#[test]
fn the_potential_derivative_is_its_difference() {
    let m = water();
    for name in BASES {
        let n = basis(name, &m).nao_sphe() as usize;
        let w = recipe(n);
        let g = grad::potential_gradient(&basis(name, &m), &v_potential_en::point_charges(&m), &w);
        let f = central(&m, H, |x| {
            let v =
                v_potential_en::potential_en(&basis(name, x), &v_potential_en::point_charges(x));
            vec![contract_packed(&w, &v, n)]
        });
        assert_close(&format!("{name} dV"), &g, &f, BAR * 10.0);
        assert_close(
            &format!("{name} Σ_A dV"),
            &over_atoms(&g, 1),
            &[0.0; 3],
            1e-10,
        );
    }
}

/// cc-pVTZ-JKFIT reaches g on O, and def2-universal-JKFIT h.
#[test]
fn the_metric_derivative_is_its_difference() {
    let m = water();
    for name in ["cc-pvdz-jkfit", "cc-pvtz-jkfit", "def2-universal-jkfit"] {
        let aux = |x: &Molecule| {
            fb_io::basis::resolve_aux_basis(name)
                .unwrap()
                .primitive_normalized()
                .place(x)
                .unwrap()
        };
        let n = aux(&m).nao_sphe() as usize;
        let w = recipe(n);
        let g = grad::metric_gradient(&aux(&m), &w);
        let f = central(&m, H, |x| {
            vec![contract_packed(&w, &df_metric::metric(&aux(x)), n)]
        });
        assert_close(&format!("{name} d(P|Q)"), &g, &f, BAR * 10.0);
        assert_close(
            &format!("{name} Σ_A d(P|Q)"),
            &over_atoms(&g, 1),
            &[0.0; 3],
            1e-10,
        );
    }
}

#[test]
fn the_dipole_derivative_is_its_difference() {
    let m = water();
    for name in BASES {
        let n = basis(name, &m).nao_sphe() as usize;
        let w = recipe(n);
        let g = grad::dipole_gradient(&basis(name, &m), ORIGIN, &w);
        let f = central(&m, H, |x| {
            grad::dipole(&basis(name, x), ORIGIN)
                .iter()
                .map(|mu| contract(&w, mu))
                .collect()
        });
        assert_close(&format!("{name} dμ"), &g, &f, BAR);
    }
}

#[test]
fn the_quadrupole_derivative_is_its_difference() {
    let m = water();
    for name in BASES {
        let n = basis(name, &m).nao_sphe() as usize;
        let w = recipe(n);
        let g = grad::quadrupole_gradient(&basis(name, &m), ORIGIN, &w);
        let f = central(&m, H, |x| {
            grad::quadrupole(&basis(name, x), ORIGIN)
                .iter()
                .map(|q| contract(&w, q))
                .collect()
        });
        assert_close(&format!("{name} dQ"), &g, &f, BAR);
    }
}

/// Moving every atom by δ moves the basis against a fixed O, which is
/// `(r - O) → (r - O + δ)`: `Σ_A dμ_c/dR_Ak = δ_kc Σ M S` and
/// `Σ_A dQ_cd/dR_Ak = δ_kc Σ M μ_d + δ_kd Σ M μ_c`.
#[test]
fn the_moments_sum_over_atoms_to_the_translation() {
    let m = water();
    for name in BASES {
        let b = basis(name, &m);
        let n = b.nao_sphe() as usize;
        let w = recipe(n);
        let s = contract_packed(&w, &s_overlap::overlap(&b), n);
        let mu: Vec<f64> = grad::dipole(&b, ORIGIN)
            .iter()
            .map(|x| contract(&w, x))
            .collect();

        let dipole = over_atoms(&grad::dipole_gradient(&b, ORIGIN, &w), 3);
        let want: Vec<f64> = (0..3)
            .flat_map(|k| (0..3).map(move |c| if k == c { s } else { 0.0 }))
            .collect();
        assert_close(&format!("{name} Σ_A dμ"), &dipole, &want, 1e-11);

        let quadrupole = over_atoms(&grad::quadrupole_gradient(&b, ORIGIN, &w), 6);
        let want: Vec<f64> = (0..3)
            .flat_map(|k| {
                let mu = &mu;
                grad::QUADRUPOLE.iter().map(move |e| {
                    // Q_cd's derivative by the translation along k: e less one
                    // power of k, times that power.
                    if e[k] == 0 {
                        return 0.0;
                    }
                    let mut lower = *e;
                    lower[k] -= 1;
                    let c = lower.iter().position(|&p| p == 1).expect("one power left");
                    e[k] as f64 * mu[c]
                })
            })
            .collect();
        assert_close(&format!("{name} Σ_A dQ"), &quadrupole, &want, 1e-11);
    }
}
