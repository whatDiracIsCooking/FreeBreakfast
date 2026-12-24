//! `fb_relativistic::spinor_ci` (#6173) on HBr (cc-pVDZ, cc-pVDZ-JKFIT):
//! 32 core spinors and the 6 of the two π pairs and σ*, PySCF's GHF over
//! its two-component X2C core Hamiltonian (`reference/spinor_ci.py`).
//!
//! - Every level of 0 to 6 electrons against the explicit Jordan-Wigner
//!   Fock-space Hamiltonian over PySCF's fitted integrals, at the GHF's
//!   spinors and at a seeded unitary of the active six, whose integrals
//!   keep no symmetry but a complex basis's: 1e-10 hartree. A total energy
//!   is 2.6e3 hartree, so this is 4e-14 of it, about 170 ε.
//! - 5 electrons in 6 are one hole: `E(6)` less the eigenvalues of the
//!   filled set's Fock matrix, 1e-10 hartree.
//! - Over a spin-free core and orbitals the levels of 4 electrons are
//!   `spin_states`' six singlets and three triplets, 1e-10 hartree, each
//!   triplet three times.
//! - One electron's vectors are the core Fock matrix's eigenvectors, and
//!   every count's are unitary, 1e-12.

use std::sync::LazyLock;

use faer::c64;
use fb_host_scf::jk::Fit;
use fb_relativistic::linalg::eigh_hermitian;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::spinor_ci::{ActiveSpace, active_space, spinor_ci};
use serde_json::Value;

const M: usize = 6;
const CORE: usize = 32;
const LEVEL_BAR: f64 = 1e-10;
const VECTOR_BAR: f64 = 1e-12;
/// Between the spin-free levels' rounding and their closest pair, 2.6e-2.
const DEGENERATE: f64 = 1e-8;
const ZERO: c64 = c64::new(0.0, 0.0);

static FIT: LazyLock<Fit> = LazyLock::new(|| {
    let test = molecules::load("hbr").unwrap();
    let basis = test.basis(Contraction::Contracted).unwrap();
    Fit::new(&basis, &test.aux_in(BasisName::CcPvdz).unwrap()).unwrap()
});
static SUMMARY: LazyLock<Value> =
    LazyLock::new(|| molecules::read_json("spinor_ci/summary.json").unwrap());

fn read(what: &str) -> Vec<f64> {
    molecules::read_reference(&format!("spinor_ci/hbr_contracted_{what}"))
        .unwrap()
        .data
}

fn read_complex(what: &str) -> Vec<c64> {
    read(&format!("{what}_re"))
        .into_iter()
        .zip(read(&format!("{what}_im")))
        .map(|(re, im)| c64::new(re, im))
        .collect()
}

fn floats(value: &Value) -> Vec<f64> {
    let list = value.as_array().unwrap();
    list.iter().map(|x| x.as_f64().unwrap()).collect()
}

fn nuclear_repulsion() -> f64 {
    SUMMARY["nuclear_repulsion"].as_f64().unwrap()
}

/// The two active spaces of the reference, by their names there.
static SPACES: LazyLock<[(&str, ActiveSpace); 2]> = LazyLock::new(|| {
    let rows = 2 * FIT.nao();
    let (h, c, u) = (read_complex("h"), read_complex("c"), read_complex("u"));
    let (core, active) = c.split_at(rows * CORE);
    let rotated: Vec<c64> = (0..rows * M)
        .map(|at| {
            (0..M).fold(ZERO, |sum, k| {
                sum + active[at % rows + rows * k] * u[k + M * (at / rows)]
            })
        })
        .collect();
    let space = |active: &[c64]| active_space(&FIT, &h, nuclear_repulsion(), core, active);
    [("ghf", space(active)), ("rotated", space(&rotated))]
});

/// `max |got − want|`, hartree.
fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()))
}

#[test]
fn levels_match_the_fock_space_hamiltonian() {
    for (label, space) in SPACES.iter() {
        for electrons in 0..=M {
            let want = floats(&SUMMARY["levels"][label][electrons]);
            let error = worst(&spinor_ci(space, electrons).unwrap().energies, &want);
            println!(
                "{label:8} {electrons} in {M}: {:2} levels, {error:.1e}",
                want.len()
            );
            assert!(
                error <= LEVEL_BAR,
                "{label}, {electrons}: {error:e} hartree"
            );
        }
    }
}

#[test]
fn five_electrons_are_one_hole() {
    for (label, space) in SPACES.iter() {
        let filled = spinor_ci(space, M).unwrap().energies[0];
        let two = |p: usize, q: usize, r: usize, s: usize| space.two[p + M * (q + M * (r + M * s))];
        let fock: Vec<c64> = (0..M * M)
            .map(|at| {
                let (p, q) = (at % M, at / M);
                (0..M).fold(space.one[at], |sum, j| {
                    sum + two(p, q, j, j) - two(p, j, j, q)
                })
            })
            .collect();
        let (values, _) = eigh_hermitian(&fock, M).unwrap();
        let holes: Vec<f64> = values.iter().rev().map(|e| filled - e).collect();
        let error = worst(&spinor_ci(space, M - 1).unwrap().energies, &holes);
        println!("{label:8} {error:.1e}");
        assert!(error <= LEVEL_BAR, "{label}: {error:e} hartree");
    }
}

#[test]
fn a_spin_free_space_has_the_singlets_and_triplets() {
    let n = FIT.nao();
    let (h, c) = (read("h_sf"), read("c_sf"));
    let mut core = vec![ZERO; 4 * n * n];
    for at in 0..n * n {
        for spin in [0, n] {
            core[(spin + at % n) + 2 * n * (spin + at / n)] = c64::new(h[at], 0.0);
        }
    }
    // Each orbital's alpha spinor, then its beta one.
    let mut spinors = vec![ZERO; 2 * n * 2 * (c.len() / n)];
    for (at, &x) in c.iter().enumerate() {
        let (mu, p) = (at % n, at / n);
        for spin in 0..2 {
            spinors[(spin * n + mu) + 2 * n * (2 * p + spin)] = c64::new(x, 0.0);
        }
    }
    let (closed, active) = spinors.split_at(2 * n * CORE);
    let space = active_space(&FIT, &core, nuclear_repulsion(), closed, active);
    let ci = spinor_ci(&space, 4).unwrap();

    // (energy, states) of each multiplet, degenerate ones merged.
    let mut multiplets: Vec<(f64, usize)> = [("singlets", 1), ("triplets", 3)]
        .into_iter()
        .flat_map(|(label, states)| {
            floats(&SUMMARY["spin_free"][label])
                .into_iter()
                .map(move |e| (e, states))
        })
        .collect();
    multiplets.sort_by(|a, b| a.0.total_cmp(&b.0));
    multiplets.dedup_by(|next, kept| {
        let same = next.0 - kept.0 <= DEGENERATE;
        if same {
            kept.1 += next.1;
        }
        same
    });
    let levels = ci.levels(DEGENERATE);
    assert_eq!(levels.len(), multiplets.len());
    for (level, (energy, states)) in levels.iter().zip(&multiplets) {
        let error = ci.energies[level.states.clone()]
            .iter()
            .fold((level.energy - energy).abs(), |m, e| {
                m.max((e - energy).abs())
            });
        println!("{energy:.9}  {states} states  {error:.1e}");
        assert_eq!(level.degeneracy(), *states, "{energy}");
        assert!(error <= LEVEL_BAR, "{energy}: {error:e} hartree");
    }
}

#[test]
fn the_vectors_are_the_eigenvectors() {
    for (label, space) in SPACES.iter() {
        let one = spinor_ci(space, 1).unwrap();
        // Determinant k is spinor k alone.
        assert_eq!(one.determinants, [1, 2, 4, 8, 16, 32]);
        let mut residual = 0.0_f64;
        for (state, energy) in one.energies.iter().enumerate() {
            let v = &one.vectors[M * state..][..M];
            for p in 0..M {
                let fv = (0..M).fold(ZERO, |sum, q| sum + space.one[p + M * q] * v[q]);
                residual = residual.max((fv - v[p] * (energy - space.core_energy)).norm());
            }
        }
        // E − E_c loses E's rounding, ε of 2.6e3 hartree, 5.8e-13.
        println!("{label:8} one electron's residual {residual:.1e}");
        assert!(residual <= VECTOR_BAR, "{label}: {residual:e}");
        for electrons in 0..=M {
            let ci = spinor_ci(space, electrons).unwrap();
            let dim = ci.determinants.len();
            let column = |i: usize| &ci.vectors[dim * i..][..dim];
            for i in 0..dim {
                for j in 0..dim {
                    let overlap = column(i)
                        .iter()
                        .zip(column(j))
                        .fold(ZERO, |sum, (a, b)| sum + a.conj() * b);
                    let error = (overlap - c64::new(f64::from(i == j), 0.0)).norm();
                    assert!(error <= VECTOR_BAR, "{label}, {electrons}: {error:e}");
                }
            }
        }
    }
}
