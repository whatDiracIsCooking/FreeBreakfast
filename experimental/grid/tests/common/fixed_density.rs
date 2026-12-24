//! The inputs a check at a fixed, seeded random density matrix takes. A test
//! takes this file by path:
//!
//! ```ignore
//! #[path = "common/fixed_density.rs"]
//! mod fixed_density;
//! let (z, nuclei) = fixed_density::molecule("water");
//! let basis = fixed_density::basis(&z, &nuclei);
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The charges and nuclei (bohr) of `fb_host_scf::molecules`' `name`.
pub fn molecule(name: &str) -> (Vec<u32>, Vec<[f64; 3]>) {
    let test = fb_host_scf::molecules::load(name).expect("the molecule loads");
    test.molecule
        .atoms()
        .iter()
        .map(|atom| {
            let r = &atom.position;
            (u32::from(atom.element.z()), [r.x, r.y, r.z])
        })
        .unzip()
}

/// The tree's cc-pVDZ placed on the nuclei, primitive-normalised as the
/// tree places it.
pub fn basis(charges: &[u32], nuclei: &[[f64; 3]]) -> BasisSet {
    let atoms = charges
        .iter()
        .zip(nuclei)
        .map(|(&charge, &[x, y, z])| Atom {
            position: Double3 { x, y, z },
            element: Element::from_z(charge as u8).expect("an element"),
        })
        .collect();
    fb_io::basis::resolve_basis("cc-pVDZ")
        .expect("cc-pVDZ is compiled in")
        .primitive_normalized()
        .place(&Molecule::new(atoms, 0, 1))
        .expect("the basis places")
}

/// A seeded random `D = C Cᵀ`, C `nao × 2 nao` with entries uniform in
/// [−1, 1] over `sqrt(2 nao)`, as `tests/ks.rs`'s check (a) draws it: D
/// positive definite, so ρ > 0 wherever an AO does not underflow.
pub fn density_matrix(seed: u64, nao: usize) -> Vec<f64> {
    gram(seed, nao, 2 * nao)
}

/// Seeded random spin densities `[D_a, D_b]`, `D_s = C_s C_sᵀ`, of unequal
/// occupations: `C_a` is `nao × 3 nao` and `C_b` `nao × 2 nao`, entries of
/// both uniform in [−1, 1] over `sqrt(2 nao)`, so `tr D_a : tr D_b` is about
/// 3 : 2 and both are positive definite, their eigenvalues roughly in
/// [0.09, 1.24] and [0.03, 0.97] (Marchenko-Pastur, variance 1/3).
pub fn spin_densities(seed: u64, nao: usize) -> [Vec<f64>; 2] {
    [gram(seed, nao, 3 * nao), gram(seed + 1, nao, 2 * nao)]
}

/// `C Cᵀ`, C `nao × m` with seeded entries uniform in [−1, 1] over
/// `sqrt(2 nao)`.
fn gram(seed: u64, nao: usize, m: usize) -> Vec<f64> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let c: Vec<f64> = (0..nao * m)
        .map(|_| rng.random_range(-1.0..1.0) / ((2 * nao) as f64).sqrt())
        .collect();
    let mut dm = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..nao {
            dm[mu + nao * nu] = (0..m).map(|i| c[mu + nao * i] * c[nu + nao * i]).sum();
        }
    }
    dm
}

/// A seeded random symmetric δD, entries uniform in [−1, 1] over
/// `sqrt(nao)`, so `||δD|| ≲ 2`: neither sign definite.
pub fn symmetric(seed: u64, nao: usize) -> Vec<f64> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut dd = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..=mu {
            let x = rng.random_range(-1.0..1.0) / (nao as f64).sqrt();
            dd[mu + nao * nu] = x;
            dd[nu + nao * mu] = x;
        }
    }
    dd
}
