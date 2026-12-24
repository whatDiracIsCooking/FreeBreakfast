//! Grimme's D3 dispersion with Becke-Johnson damping, two-body only: a
//! correction to a functional's energy that depends on the nuclei alone.
//!
//! **The energy** (S. Grimme, S. Ehrlich and L. Goerigk, J. Comput. Chem. 32,
//! 1456 (2011)), over the pairs of atoms at distance `R`:
//!
//! ```text
//! E = −Σ_{A<B} C6 [ s6 / (R⁶ + f⁶) + s8 · 3 q_A q_B / (R⁸ + f⁸) ],
//! f = a1 √(3 q_A q_B) + a2,
//! ```
//!
//! `C8 = 3 C6 q_A q_B` and `q = √(√Z ⟨r⁴⟩/⟨r²⟩ / 2)` a number per element.
//! `s6`, `s8`, `a1` and `a2` are the functional's ([`Parameters`]). The
//! three-body term is not here, nor any cutoff: every pair is summed.
//!
//! **The C6** (S. Grimme, J. Antony, S. Ehrlich and H. Krieg, J. Chem. Phys.
//! 132, 154104 (2010)) of a pair follows its atoms' surroundings through
//! their coordination numbers, each a count of the neighbours within reach of
//! a bond, `r` the covalent radii:
//!
//! ```text
//! CN_A = Σ_{B≠A} 1 / (1 + exp(−16 ((r_A + r_B) / R − 1))),
//! C6_AB = Σ_ij w_i^A w_j^B C6ref_ij,
//! w_i^A = exp(−4 (CN_A − CN_i)²) / Σ_k exp(−4 (CN_A − CN_k)²),
//! ```
//!
//! i over A's reference systems, at most five of them, each with its own
//! coordination number `CN_i`, and `C6ref_ij` from the paper's table. Far
//! from every reference all of an atom's exponentials underflow, so the
//! nearest one's exponent is taken out of numerator and denominator alike.
//!
//! **The numbers**, `dispersion/tables.rs`, are the `dftd3` package's
//! (simple-dftd3), copied by `tools/grid/d3_reference.py`, H to Kr.

use crate::radial::MAX_Z;

mod tables;

use tables::{COVALENT_RADII, R4_OVER_R2, REFERENCE_C6, REFERENCE_CN};

/// The steepness of the coordination number's counting function, the papers'
/// k1.
const COUNTING: f64 = 16.0;
/// The exponent of the references' weights, the papers' k3.
const WEIGHTING: f64 = 4.0;

const _: () = {
    assert!(COVALENT_RADII.len() == MAX_Z as usize);
    // Each pair's block has a row a reference of Z, a column one of Y.
    let mut z = 0;
    while z < REFERENCE_CN.len() {
        let mut y = 0;
        while y <= z {
            let block = REFERENCE_C6[z * (z + 1) / 2 + y];
            assert!(block.len() == REFERENCE_CN[z].len() * REFERENCE_CN[y].len());
            y += 1;
        }
        z += 1;
    }
};

/// The damping's parameters, one functional's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    /// The fraction of the `C6 / R⁶` term.
    pub s6: f64,
    /// The fraction of the `C8 / R⁸` term.
    pub s8: f64,
    /// The damping radius over `√(C8 / C6)`.
    pub a1: f64,
    /// What is added to it, bohr.
    pub a2: f64,
}

impl Parameters {
    /// B3LYP's, of the 2011 paper.
    #[must_use]
    pub const fn b3lyp() -> Self {
        Self {
            s6: 1.0,
            s8: 1.9889,
            a1: 0.3981,
            a2: 4.4211,
        }
    }

    /// PBE's, of the 2011 paper.
    #[must_use]
    pub const fn pbe() -> Self {
        Self {
            s6: 1.0,
            s8: 0.7875,
            a1: 0.4289,
            a2: 4.4407,
        }
    }
}

/// The D3(BJ) energy of the nuclei `charges` at `nuclei` (bohr), hartree
/// (module doc).
///
/// # Panics
///
/// [`coordination_numbers`]'.
#[must_use]
pub fn d3bj(charges: &[u32], nuclei: &[[f64; 3]], parameters: &Parameters) -> f64 {
    let c6 = pair_c6(charges, &coordination_numbers(charges, nuclei));
    let n = charges.len();
    let mut energy = 0.0;
    for a in 0..n {
        for b in 0..a {
            let r = distance(nuclei[a], nuclei[b]);
            energy -=
                c6[a * n + b] * damped(element(charges[a]), element(charges[b]), r, parameters);
        }
    }
    energy
}

/// Each atom's coordination number `CN_A` (module doc).
///
/// # Panics
///
/// If there is not one nucleus a charge, or a charge is not 1 to
/// [`MAX_Z`].
#[must_use]
pub fn coordination_numbers(charges: &[u32], nuclei: &[[f64; 3]]) -> Vec<f64> {
    assert_eq!(charges.len(), nuclei.len(), "one charge per nucleus");
    let mut cn = vec![0.0; charges.len()];
    for a in 0..charges.len() {
        for b in 0..a {
            let r = distance(nuclei[a], nuclei[b]);
            let count = bonded(element(charges[a]), element(charges[b]), r);
            cn[a] += count;
            cn[b] += count;
        }
    }
    cn
}

/// Every pair's C6 at the coordination numbers `cn`, a.u., `natm × natm`,
/// symmetric. An atom's with itself, which the energy never reads, is on the
/// diagonal.
///
/// # Panics
///
/// If there is not one coordination number a charge, or a charge is not 1 to
/// [`MAX_Z`].
#[must_use]
pub fn pair_c6(charges: &[u32], cn: &[f64]) -> Vec<f64> {
    assert_eq!(
        charges.len(),
        cn.len(),
        "one charge per coordination number"
    );
    let n = charges.len();
    let weights: Vec<Vec<f64>> = (charges.iter().zip(cn))
        .map(|(&z, &cn)| weights(element(z), cn))
        .collect();
    let mut c6 = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..=a {
            let value = contract(
                (element(charges[a]), &weights[a]),
                (element(charges[b]), &weights[b]),
            );
            c6[a * n + b] = value;
            c6[b * n + a] = value;
        }
    }
    c6
}

/// The tables' index of the element of charge `z`.
fn element(z: u32) -> usize {
    assert!(
        (1..=MAX_Z).contains(&z),
        "D3 is carried for H to Kr: Z = {z}"
    );
    z as usize - 1
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// What elements a and b at distance `r` add to each other's coordination
/// number.
fn bonded(a: usize, b: usize, r: f64) -> f64 {
    let reach = COVALENT_RADII[a] + COVALENT_RADII[b];
    1.0 / (1.0 + (-COUNTING * (reach / r - 1.0)).exp())
}

/// The normalised weights of `element`'s references at `cn`.
fn weights(element: usize, cn: f64) -> Vec<f64> {
    let references = REFERENCE_CN[element];
    let exponent = |reference: &f64| WEIGHTING * (cn - reference).powi(2);
    let nearest = references
        .iter()
        .map(exponent)
        .fold(f64::INFINITY, f64::min);
    let mut weights: Vec<f64> = (references.iter())
        .map(|reference| (nearest - exponent(reference)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= sum);
    weights
}

/// `Σ_ij u_i v_j C6ref_ij` of the references of elements a and b.
fn contract((a, u): (usize, &[f64]), (b, v): (usize, &[f64])) -> f64 {
    if a < b {
        return contract((b, v), (a, u));
    }
    let block = REFERENCE_C6[a * (a + 1) / 2 + b];
    (u.iter().zip(block.chunks_exact(v.len())))
        .map(|(u, row)| u * row.iter().zip(v).map(|(c, v)| c * v).sum::<f64>())
        .sum()
}

/// `−E / C6` of elements a and b at distance `r`.
fn damped(a: usize, b: usize, r: f64, p: &Parameters) -> f64 {
    let c8 = 3.0 * R4_OVER_R2[a] * R4_OVER_R2[b];
    let f = p.a1 * c8.sqrt() + p.a2;
    p.s6 / (r.powi(6) + f.powi(6)) + p.s8 * c8 / (r.powi(8) + f.powi(8))
}
